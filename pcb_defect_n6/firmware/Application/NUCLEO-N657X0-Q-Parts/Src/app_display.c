/*
 * Display: the preview sent to the PC as a USB camera ("STM32 uvc"), with the component boxes and
 * the tile map drawn on top.
 *
 * The screen library (Middlewares/screenl) blends two layers with the DMA2D and sends the result
 * over USB video class:
 *
 *   layer 0  camera preview, RGB565, written continuously by pipe 1 of the DCMIPP
 *   layer 1  overlay, ARGB4444, drawn by the display task; two buffers, so that a frame under
 *            construction is never on screen
 *
 * The display task waits for a result in the mailbox of the inference task, draws a thin box and the
 * name of every component, the flagged tiles, the outline and label of every defect group and a
 * status line, swaps the overlay buffers and asks the screen library for a new frame.
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "app.h"
#include "components_thresholds.h"
#include "main.h"
#include "scrl.h"
#include "stm32_lcd.h"
#include "stm32_lcd_ex.h"

#define DISPLAY_BYTES       (DISPLAY_SIZE * DISPLAY_SIZE * 2)
#define TILE_PIXELS         (DISPLAY_SIZE / TILEMAP_GRID)
#define STATUS_HEIGHT       14
#define OUTLINE_THICKNESS   2
#define TINT_ALPHA          0x5000U   /* ARGB4444 alpha of a flagged tile: one third */
#define OPAQUE              0xF000U
#define LABEL_BACKGROUND    0xC000U   /* black, three quarters opaque */
#define NO_RESULT_TIMEOUT   pdMS_TO_TICKS(500)

_Static_assert(DISPLAY_SIZE % TILEMAP_GRID == 0, "DISPLAY_SIZE must be a multiple of the tile map size");
_Static_assert(DISPLAY_BYTES % 32 == 0, "display buffers must be a multiple of the cache line");

/* Colour of each class, 0xRGB */
static const uint16_t class_colors[] = {
  0xFF0, /* insufficient solder: yellow */
  0xF80, /* excess solder: orange */
  0xF00, /* solder bridge: red */
  0x0FF, /* solder void: cyan */
  0xF0F, /* missing component: magenta */
  0x48F, /* shifted component: light blue */
  0xA40, /* burn: brown */
  0xFFF, /* physical damage: white */
  0x4F4, /* oxidation: green */
};
#define COLOR_COUNT (sizeof(class_colors) / sizeof(class_colors[0]))

/* Colour of each component class, 0xRGB, in the order of the classes of the component detector */
static const uint16_t component_colors[COMPONENTS_CLASS_COUNT] = {
  0x6CF, /* Resistor: sky blue */
  0xFC6, /* Capacitor: light orange */
  0xFE0, /* Electrolytic Capacitor: yellow */
  0x6F6, /* IC: light green */
  0xC8F, /* Inductor: violet */
  0xF84, /* Diode: orange red */
  0xFFF, /* LED: white */
  0x0DD, /* Transistor: teal */
  0xF7C, /* Oscillator: pink */
  0xAF4, /* Connector: lime */
  0xFDA, /* Switch/Button: peach */
  0xAAA, /* Other: grey */
  0x88F, /* Marker: periwinkle */
};

__attribute__((aligned(32)))
static uint8_t preview_buffer[DISPLAY_BYTES];
__attribute__((aligned(32), section(".npuram_buffers")))
static uint8_t overlay_buffers[2][DISPLAY_BYTES];
__attribute__((aligned(32)))
static uint8_t screen_buffer[DISPLAY_BYTES];

static DetectionResult_t shown_result;
static uint32_t focus_best;   /* largest sharpness since the focus aid was switched on */
static bool focus_was_on;
static StaticTask_t display_task_control;
static StackType_t display_task_stack[TASK_STACK_DISPLAY];

static uint32_t argb8888(uint16_t rgb444)
{
  uint32_t red = ((rgb444 >> 8) & 0xFU) * 17U;
  uint32_t green = ((rgb444 >> 4) & 0xFU) * 17U;
  uint32_t blue = (rgb444 & 0xFU) * 17U;

  return 0xFF000000UL | (red << 16) | (green << 8) | blue;
}

/**
  * @brief Fill a rectangle of an ARGB4444 overlay, clipped to the display
  */
static void fill_rect(uint16_t *pixels, int32_t x, int32_t y, int32_t width, int32_t height, uint16_t color)
{
  int32_t x_end = x + width;
  int32_t y_end = y + height;

  x = (x < 0) ? 0 : x;
  y = (y < 0) ? 0 : y;
  x_end = (x_end > DISPLAY_SIZE) ? DISPLAY_SIZE : x_end;
  y_end = (y_end > DISPLAY_SIZE) ? DISPLAY_SIZE : y_end;
  for (int32_t row = y; row < y_end; row++)
  {
    uint16_t *line = &pixels[row * DISPLAY_SIZE];

    for (int32_t column = x; column < x_end; column++)
    {
      line[column] = color;
    }
  }
}

static void draw_outline(uint16_t *pixels, int32_t x, int32_t y, int32_t width, int32_t height, uint16_t color)
{
  fill_rect(pixels, x, y, width, OUTLINE_THICKNESS, color);
  fill_rect(pixels, x, y + height - OUTLINE_THICKNESS, width, OUTLINE_THICKNESS, color);
  fill_rect(pixels, x, y, OUTLINE_THICKNESS, height, color);
  fill_rect(pixels, x + width - OUTLINE_THICKNESS, y, OUTLINE_THICKNESS, height, color);
}

/**
  * @brief Text in the small font (5 x 8 pixels per character) on a dark background, clipped to the display
  *
  * Written straight into the overlay: a frame can carry a few hundred of these labels, and the
  * character routine of the LCD utility is too slow for that.
  */
static void draw_small_text(uint16_t *pixels, int32_t x, int32_t y, const char *text, uint16_t color)
{
  int32_t width = (int32_t) strlen(text) * Font8.Width + 1;

  fill_rect(pixels, x - 1, y, width + 1, Font8.Height, LABEL_BACKGROUND);
  for (; *text != '\0'; text++, x += Font8.Width)
  {
    uint32_t character = (uint8_t) *text;
    const uint8_t *rows;

    if (character < 32U || character > 126U)
    {
      continue;
    }
    rows = &Font8.table[(character - 32U) * Font8.Height];
    for (int32_t row = 0; row < Font8.Height; row++)
    {
      int32_t pixel_y = y + row;
      uint32_t bits = rows[row];

      if (pixel_y < 0 || pixel_y >= DISPLAY_SIZE)
      {
        continue;
      }
      for (int32_t column = 0; column < Font8.Width; column++)
      {
        int32_t pixel_x = x + column;

        if ((bits & (0x80U >> column)) != 0U && pixel_x >= 0 && pixel_x < DISPLAY_SIZE)
        {
          pixels[pixel_y * DISPLAY_SIZE + pixel_x] = color;
        }
      }
    }
  }
}

/**
  * @brief Thin box and, if wanted, the name of every component
  *
  * The name stands above the box. It is written in full where the box is wide enough for it and as
  * the short form otherwise (R, C, IC, ...), so that names of neighbouring parts do not run into
  * each other more than necessary.
  */
static void draw_components(uint16_t *pixels, const DetectionResult_t *result)
{
  for (uint32_t i = 0; i < result->component_count; i++)
  {
    const ComponentBox_t *component = &result->components[i];
    uint32_t class_index = component->class_index % COMPONENTS_CLASS_COUNT;
    uint16_t color = (uint16_t) (OPAQUE | component_colors[class_index]);
    int32_t x0 = (int32_t) component->x0 * DISPLAY_SIZE / TILEMAP_INPUT_SIZE;
    int32_t y0 = (int32_t) component->y0 * DISPLAY_SIZE / TILEMAP_INPUT_SIZE;
    int32_t x1 = (int32_t) component->x1 * DISPLAY_SIZE / TILEMAP_INPUT_SIZE;
    int32_t y1 = (int32_t) component->y1 * DISPLAY_SIZE / TILEMAP_INPUT_SIZE;
    int32_t width = x1 - x0;
    int32_t height = y1 - y0;

    if (width < 2 || height < 2)
    {
      continue;
    }
    fill_rect(pixels, x0, y0, width, 1, color);
    fill_rect(pixels, x0, y1 - 1, width, 1, color);
    fill_rect(pixels, x0, y0, 1, height, color);
    fill_rect(pixels, x1 - 1, y0, 1, height, color);

    if (result->components_mode == COMPONENTS_SHOW_NAMES)
    {
      const char *name = components_class_names[class_index];
      int32_t label_width;
      int32_t label_x;
      int32_t label_y;

      if ((int32_t) strlen(name) * Font8.Width > width + 2)
      {
        name = components_short_names[class_index];
      }
      label_width = (int32_t) strlen(name) * Font8.Width;
      label_x = (x0 + label_width > DISPLAY_SIZE) ? (DISPLAY_SIZE - label_width) : x0;
      label_x = (label_x < 1) ? 1 : label_x;
      label_y = (y0 >= Font8.Height) ? (y0 - Font8.Height) : (y0 + 1);
      draw_small_text(pixels, label_x, label_y, name, color);
    }
  }
}

/**
  * @brief Draw one result into the overlay that is currently selected for drawing
  * @param pixels the overlay buffer
  * @param result result to show, or NULL when the inference task delivered nothing
  * @param fps_x10 analysed frames per second, times ten
  */
static void draw_overlay(uint16_t *pixels, const DetectionResult_t *result, uint32_t fps_x10)
{
  sFONT *font = UTIL_LCD_GetFont();
  int32_t status_y = DISPLAY_SIZE - STATUS_HEIGHT;

  memset(pixels, 0, DISPLAY_BYTES); /* fully transparent */

  if (result != NULL)
  {
    /* Components first: the defect tiles and their labels are drawn over them */
    if (result->components_valid)
    {
      draw_components(pixels, result);
    }

    /* Flagged tiles, tinted with the colour of their strongest class */
    for (uint32_t tile = 0; tile < TILEMAP_TILES; tile++)
    {
      uint8_t class_index = result->tile_class[tile];

      if (class_index != TILEMAP_NO_CLASS)
      {
        fill_rect(pixels, (int32_t) (tile % TILEMAP_GRID) * TILE_PIXELS, (int32_t) (tile / TILEMAP_GRID) * TILE_PIXELS,
                  TILE_PIXELS, TILE_PIXELS, (uint16_t) (TINT_ALPHA | class_colors[class_index % COLOR_COUNT]));
      }
    }

    /* Outline and label of every group */
    UTIL_LCD_SetBackColor(0xC0000000UL);
    for (uint32_t i = 0; i < result->group_count; i++)
    {
      const TileGroup_t *group = &result->groups[i];
      uint16_t color = class_colors[group->class_index % COLOR_COUNT];
      int32_t x = group->x0 * TILE_PIXELS;
      int32_t y = group->y0 * TILE_PIXELS;
      int32_t width = (group->x1 - group->x0 + 1) * TILE_PIXELS;
      int32_t height = (group->y1 - group->y0 + 1) * TILE_PIXELS;
      char label[24];
      int32_t label_width;
      int32_t label_x;
      int32_t label_y;

      draw_outline(pixels, x, y, width, height, (uint16_t) (OPAQUE | color));

      snprintf(label, sizeof(label), "%s %u%%", app_class_names[group->class_index], (unsigned) group->score_percent);
      label_width = (int32_t) strlen(label) * font->Width;
      label_x = (x + label_width > DISPLAY_SIZE) ? (DISPLAY_SIZE - label_width) : x;
      label_x = (label_x < 0) ? 0 : label_x;
      label_y = (y >= font->Height) ? (y - font->Height) : (y + height);
      if (label_y + font->Height > status_y)
      {
        label_y = y;
      }
      UTIL_LCD_SetTextColor(argb8888(color));
      UTIL_LCD_DisplayStringAt((uint32_t) label_x, (uint32_t) label_y, (uint8_t *) label, LEFT_MODE);
    }
  }

  /* Focus aid: the sharpness of this frame and the best value since the aid was switched on */
  if (result != NULL)
  {
    if (result->focus_valid)
    {
      focus_best = (!focus_was_on || result->focus > focus_best) ? result->focus : focus_best;
      fill_rect(pixels, 0, 0, DISPLAY_SIZE, STATUS_HEIGHT, 0xC000U);
      UTIL_LCD_SetBackColor(0xC0000000UL);
      UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_YELLOW);
      UTIL_LCDEx_PrintfAt(2, 1, LEFT_MODE, "focus %lu  best %lu", (unsigned long) result->focus, (unsigned long) focus_best);
    }
    focus_was_on = result->focus_valid;
  }

  /* Status line */
  fill_rect(pixels, 0, status_y, DISPLAY_SIZE, STATUS_HEIGHT, 0xC000U);
  UTIL_LCD_SetBackColor(0xC0000000UL); /* same as the band: characters are drawn with their background */
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);
  if (result == NULL)
  {
    UTIL_LCDEx_PrintfAt(2, (uint32_t) status_y + 1, LEFT_MODE, "waiting for the camera");
  }
  else
  {
    CameraView_t view;
    char parts[16] = "";

    Camera_GetView(&view);
    if (result->components_valid)
    {
      /* NPU time of the tile map + of the component detector */
      UTIL_LCDEx_PrintfAt(2, (uint32_t) status_y + 1, LEFT_MODE, "%lu+%lums %lu.%lufps x%u.%u",
                          (unsigned long) ((result->inference_us + 500U) / 1000U),
                          (unsigned long) ((result->components_inference_us + 500U) / 1000U),
                          (unsigned long) (fps_x10 / 10U), (unsigned long) (fps_x10 % 10U),
                          (unsigned) (view.zoom_percent / 100U), (unsigned) ((view.zoom_percent % 100U) / 10U));
      snprintf(parts, sizeof(parts), "%u parts ", (unsigned) result->component_count);
    }
    else
    {
      UTIL_LCDEx_PrintfAt(2, (uint32_t) status_y + 1, LEFT_MODE, "NPU %lu.%lums %lu.%lufps x%u.%u",
                          (unsigned long) (result->inference_us / 1000U), (unsigned long) ((result->inference_us % 1000U) / 100U),
                          (unsigned long) (fps_x10 / 10U), (unsigned long) (fps_x10 % 10U),
                          (unsigned) (view.zoom_percent / 100U), (unsigned) ((view.zoom_percent % 100U) / 10U));
    }
    if (result->group_count == 0)
    {
      UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_GREEN);
      UTIL_LCDEx_PrintfAt(2, (uint32_t) status_y + 1, RIGHT_MODE, "%sno defect", parts);
    }
    else
    {
      UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_RED);
      UTIL_LCDEx_PrintfAt(2, (uint32_t) status_y + 1, RIGHT_MODE, "%s%u defect%s", parts, (unsigned) result->group_count,
                          (result->group_count == 1) ? "" : "s");
    }
  }
}

/**
  * @brief Display task
  */
static void display_task(void *argument)
{
  uint32_t back = 1;        /* overlay buffer to draw next; buffer 0 is shown first */
  uint32_t period_us = 0;   /* smoothed time between two results */
  int ret;

  (void) argument;

  xEventGroupWaitBits(app_events, APP_EVENT_ALL_READY, pdFALSE, pdTRUE, portMAX_DELAY);

  for (;;)
  {
    bool fresh = xQueueReceive(app_result_mailbox, &shown_result, NO_RESULT_TIMEOUT) == pdTRUE;
    uint32_t fps_x10 = 0;

    if (fresh && shown_result.period_us != 0)
    {
      period_us = (period_us == 0) ? shown_result.period_us : (period_us * 7U + shown_result.period_us) / 8U;
    }
    if (period_us != 0)
    {
      fps_x10 = (10000000U + period_us / 2U) / period_us;
    }

    ret = SCRL_SetAddress_NoReload(overlay_buffers[back], SCRL_LAYER_1);
    assert(ret == 0);
    draw_overlay((uint16_t *) overlay_buffers[back], fresh ? &shown_result : NULL, fps_x10);
    SCB_CleanDCache_by_Addr(overlay_buffers[back], DISPLAY_BYTES); /* read by the DMA2D */
    ret = SCRL_ReloadLayer(SCRL_LAYER_1);
    assert(ret == 0);
    back = 1U - back;

    ret = SRCL_Update();
    assert(ret == 0);
  }
}

/**
  * @brief Start the screen library: USB video device and the two layers
  */
void Display_Init(void)
{
  SCRL_LayerConfig layers_config[2] = {
    {
      .origin = {0, 0},
      .size = {DISPLAY_SIZE, DISPLAY_SIZE},
      .format = SCRL_RGB565,
      .address = preview_buffer,
    },
    {
      .origin = {0, 0},
      .size = {DISPLAY_SIZE, DISPLAY_SIZE},
      .format = SCRL_ARGB4444,
      .address = overlay_buffers[0],
    },
  };
  SCRL_ScreenConfig screen_config = {
    .size = {DISPLAY_SIZE, DISPLAY_SIZE},
    .format = SCRL_YUV422,
    .address = screen_buffer,
    .fps = CAMERA_FPS,
  };
  uint32_t *screen_words = (uint32_t *) screen_buffer;
  int ret;

  /* Black screen (YUV422), black preview, transparent overlays */
  for (uint32_t i = 0; i < DISPLAY_BYTES / 4U; i++)
  {
    screen_words[i] = 0x80108010UL;
  }
  SCB_CleanDCache_by_Addr(screen_buffer, DISPLAY_BYTES);
  memset(preview_buffer, 0, DISPLAY_BYTES);
  SCB_CleanDCache_by_Addr(preview_buffer, DISPLAY_BYTES);
  memset(overlay_buffers, 0, sizeof(overlay_buffers));
  SCB_CleanDCache_by_Addr(overlay_buffers, sizeof(overlay_buffers));

  ret = SCRL_Init((SCRL_LayerConfig *[2]){&layers_config[0], &layers_config[1]}, &screen_config);
  assert(ret == 0);

  UTIL_LCD_SetLayer(SCRL_LAYER_1);
  UTIL_LCD_SetFont(&Font12);
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);

  App_Log("display: USB video %d x %d YUY2, %d pixels per tile\r\n", DISPLAY_SIZE, DISPLAY_SIZE, TILE_PIXELS);
  xEventGroupSetBits(app_events, APP_EVENT_DISPLAY_READY);
}

uint8_t *Display_PreviewBuffer(void)
{
  return preview_buffer;
}

void Display_CreateTask(void)
{
  TaskHandle_t handle;

  handle = xTaskCreateStatic(display_task, "display", TASK_STACK_DISPLAY, NULL, tskIDLE_PRIORITY + TASK_PRIORITY_DISPLAY,
                             display_task_stack, &display_task_control);
  assert(handle != NULL);
}
