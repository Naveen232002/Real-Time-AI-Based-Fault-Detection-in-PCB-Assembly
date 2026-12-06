/*
 * Console input: single keys typed in the serial terminal (ST-LINK virtual COM port, 115200 8N1)
 * move the window of the sensor that is analysed.
 *
 *   + / -      zoom in / out
 *   w a s d    move the window up / left / down / right by a quarter of its size
 *   1 .. 9     one of 3 x 3 sections of the picture, laid out like a numeric keypad (7 8 9 on top)
 *   0          the whole picture
 *   c          component boxes: with names -> boxes only -> off -> with names ...
 *   , / .      component detector less / more sensitive (also < and >): half a logit per step
 *   l          list the components of the newest frame: name, score and box of each
 *   f          focus aid on / off: a sharpness number in the top left corner of the preview
 *   ?          show the keys and the current view
 *
 * The USART receive interrupt puts every character into a queue; the console task takes them out,
 * works out the new view and hands it to the camera task (Camera_RequestView), which applies it at
 * the next start of frame. Output still goes through printf / App_Log; only reception is
 * interrupt driven.
 */

#include <assert.h>

#include "app.h"
#include "main.h"

#define RX_QUEUE_LENGTH    32
#define ZOOM_STEP_PERCENT  125  /* each + multiplies the zoom by 1.25 */
#define USART_IRQ_PRIORITY 10   /* may call FreeRTOS: numerically above configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY */

static QueueHandle_t rx_queue;
static StaticQueue_t rx_queue_memory;
static uint8_t rx_queue_storage[RX_QUEUE_LENGTH];
static StaticTask_t console_task_control;
static StackType_t console_task_stack[TASK_STACK_CONSOLE];
static DetectionResult_t listed_result;   /* console task only */

static void print_help(void)
{
  static const char *const mode_names[COMPONENTS_MODE_COUNT] = {"off", "boxes with names", "boxes only"};
  CameraView_t view;

  Camera_GetView(&view);
  App_Log("keys: + - zoom | w a s d move | 1..9 section (7 8 9 = top row) | 0 whole picture | ? this help\r\n");
  App_Log("      c components on/off/names | , . fewer / more component boxes | l list the components | f focus aid\r\n");
  App_Log("view: zoom %u %% (maximum %lu %%), centre at %u.%u %% / %u.%u %% of the sensor width / height\r\n",
          (unsigned) view.zoom_percent, (unsigned long) Camera_MaxZoomPercent(), (unsigned) (view.centre_x_permille / 10U),
          (unsigned) (view.centre_x_permille % 10U), (unsigned) (view.centre_y_permille / 10U),
          (unsigned) (view.centre_y_permille % 10U));
  App_Log("components: %s, sensitivity %+ld%s\r\n", mode_names[Components_GetMode()], (long) Components_Sensitivity(),
          Components_Available() ? "" : " (the weights of the component detector are not in the flash)");
}

/**
  * @brief Step to the next way of showing components: names -> boxes -> off -> names
  */
static void next_components_mode(void)
{
  static const char *const messages[COMPONENTS_MODE_COUNT] = {
    "components: off, the tile map analyses every camera frame",
    "components: boxes with names",
    "components: boxes only",
  };
  ComponentsMode_t mode = Components_GetMode();

  if (!Components_Available())
  {
    App_Log("components: not available, the weights of the component detector are not in the flash\r\n");
    return;
  }
  mode = (mode == COMPONENTS_SHOW_NAMES) ? COMPONENTS_SHOW_BOXES : ((mode == COMPONENTS_SHOW_BOXES) ? COMPONENTS_OFF : COMPONENTS_SHOW_NAMES);
  Components_SetMode(mode);
  App_Log("%s\r\n", messages[mode]);
}

/**
  * @brief Print the components of the newest frame, one line each
  *
  * The lines start with "part" and are easy to pick out of a console log: number, name, score in
  * percent and the box as left, top, right, bottom in pixels of the 384 x 384 picture that was
  * analysed. With the view printed in the first line a program on the PC can place the boxes on
  * the sensor and so on the board.
  */
static void list_components(void)
{
  CameraView_t view;

  App_GetLatestResult(&listed_result);
  Camera_GetView(&view);
  if (!listed_result.components_valid)
  {
    App_Log("parts: the component detector is off (key c)\r\n");
    return;
  }
  App_Log("parts: %u in frame %lu, view zoom %u %% centre %u / %u permille, picture %d x %d\r\n",
          (unsigned) listed_result.component_count, (unsigned long) listed_result.frame_sequence, (unsigned) view.zoom_percent,
          (unsigned) view.centre_x_permille, (unsigned) view.centre_y_permille, TILEMAP_INPUT_SIZE, TILEMAP_INPUT_SIZE);
  for (uint32_t i = 0; i < listed_result.component_count; i++)
  {
    const ComponentBox_t *component = &listed_result.components[i];

    App_Log("part %3lu %-22s %3u %%  %3u %3u %3u %3u\r\n", (unsigned long) (i + 1U),
            components_class_names[component->class_index], (unsigned) component->score_percent, (unsigned) component->x0,
            (unsigned) component->y0, (unsigned) component->x1, (unsigned) component->y1);
  }
}

/**
  * @brief Work out the view a key asks for
  * @return true when the key changes the view
  */
static bool apply_key(uint8_t key, CameraView_t *view)
{
  uint32_t max_zoom = Camera_MaxZoomPercent();
  int32_t zoom = view->zoom_percent;
  int32_t centre_x = view->centre_x_permille;
  int32_t centre_y = view->centre_y_permille;
  /* A quarter of the window, in thousandths of the sensor height (the window is square, the
   * sensor is 4:3, so the same distance is 3/4 of that in thousandths of the width) */
  int32_t step_y = 25000 / zoom;
  int32_t step_x = (step_y * 3) / 4;
  int32_t half_x;
  int32_t half_y;

  switch (key)
  {
    case '+':
    case '=':
      zoom = (zoom * ZOOM_STEP_PERCENT) / 100;
      break;
    case '-':
    case '_':
      zoom = (zoom * 100) / ZOOM_STEP_PERCENT;
      break;
    case 'w':
    case 'W':
      centre_y -= step_y;
      break;
    case 's':
    case 'S':
      centre_y += step_y;
      break;
    case 'a':
    case 'A':
      centre_x -= step_x;
      break;
    case 'd':
    case 'D':
      centre_x += step_x;
      break;
    case '0':
      zoom = 100;
      centre_x = 500;
      centre_y = 500;
      break;
    default:
      if (key >= '1' && key <= '9')
      {
        /* Keypad layout: 1 2 3 is the bottom row. Section centres at 1/6, 3/6, 5/6 of the largest
         * square, which spans the whole height and the middle three quarters of the width. */
        int32_t column = (key - '1') % 3;
        int32_t row = 2 - (key - '1') / 3;

        zoom = CAMERA_SECTION_ZOOM_PERCENT;
        centre_y = (1000 * (2 * row + 1)) / 6;
        centre_x = 125 + (750 * (2 * column + 1)) / 6;
      }
      else
      {
        return false;
      }
      break;
  }

  zoom = (zoom < 100) ? 100 : zoom;
  zoom = (zoom > (int32_t) max_zoom) ? (int32_t) max_zoom : zoom;
  /* Keep the whole window on the sensor: half a window is 50000 / zoom thousandths of the height
   * and three quarters of that in thousandths of the width */
  half_y = 50000 / zoom;
  half_x = 37500 / zoom;
  centre_x = (centre_x < half_x) ? half_x : ((centre_x > 1000 - half_x) ? (1000 - half_x) : centre_x);
  centre_y = (centre_y < half_y) ? half_y : ((centre_y > 1000 - half_y) ? (1000 - half_y) : centre_y);
  view->zoom_percent = (uint16_t) zoom;
  view->centre_x_permille = (uint16_t) centre_x;
  view->centre_y_permille = (uint16_t) centre_y;

  return true;
}

/**
  * @brief Console task: one key at a time
  */
static void console_task(void *argument)
{
  CameraView_t view;

  (void) argument;

  xEventGroupWaitBits(app_events, APP_EVENT_ALL_READY, pdFALSE, pdTRUE, portMAX_DELAY);
  Camera_GetView(&view);

  for (;;)
  {
    uint8_t key;

    xQueueReceive(rx_queue, &key, portMAX_DELAY);
    if (key == '?' || key == 'h' || key == 'H')
    {
      print_help();
    }
    else if (key == 'c' || key == 'C')
    {
      next_components_mode();
    }
    else if (key == 'l' || key == 'L')
    {
      list_components();
    }
    else if (key == 'f' || key == 'F')
    {
      Inference_SetFocusAid(!Inference_FocusAid());
      App_Log(Inference_FocusAid()
              ? "focus aid on: turn the lens until the number in the top left corner of the preview is largest\r\n"
              : "focus aid off\r\n");
    }
    else if (key == ',' || key == '<' || key == '.' || key == '>')
    {
      int32_t setting = Components_AdjustSensitivity((key == '.' || key == '>') ? 1 : -1);

      App_Log("components: sensitivity %+ld (class thresholds %s by %ld.%ld logit)\r\n", (long) setting,
              (setting >= 0) ? "lowered" : "raised", (long) (((setting < 0) ? -setting : setting) / 2),
              (long) ((((setting < 0) ? -setting : setting) % 2) * 5));
    }
    else if (apply_key(key, &view))
    {
      /* The camera task clamps the window to the sensor and reports what it applied */
      Camera_RequestView(&view);
    }
  }
}

/**
  * @brief Start the reception of keys and the console task
  */
void Console_Start(void)
{
  TaskHandle_t handle;

  rx_queue = xQueueCreateStatic(RX_QUEUE_LENGTH, sizeof(uint8_t), rx_queue_storage, &rx_queue_memory);
  assert(rx_queue != NULL);
  vQueueAddToRegistry(rx_queue, "keys");

  handle = xTaskCreateStatic(console_task, "console", TASK_STACK_CONSOLE, NULL, tskIDLE_PRIORITY + TASK_PRIORITY_CONSOLE,
                             console_task_stack, &console_task_control);
  assert(handle != NULL);

  /* Receive with an interrupt per character; transmission stays as it is (polling in _write) */
  __HAL_UART_CLEAR_FLAG(&huart1, UART_CLEAR_OREF | UART_CLEAR_NEF | UART_CLEAR_FEF | UART_CLEAR_PEF);
  (void) huart1.Instance->RDR;
  HAL_NVIC_SetPriority(USART1_IRQn, USART_IRQ_PRIORITY, 0);
  HAL_NVIC_EnableIRQ(USART1_IRQn);
  SET_BIT(huart1.Instance->CR1, USART_CR1_RXNEIE_RXFNEIE);
}

/**
  * @brief USART1 interrupt: a character was received
  */
void USART1_IRQHandler(void)
{
  BaseType_t higher_priority_task_woken = pdFALSE;
  uint32_t status = huart1.Instance->ISR;

  if ((status & (USART_ISR_ORE | USART_ISR_NE | USART_ISR_FE | USART_ISR_PE)) != 0U)
  {
    huart1.Instance->ICR = USART_ICR_ORECF | USART_ICR_NECF | USART_ICR_FECF | USART_ICR_PECF;
  }
  if ((status & USART_ISR_RXNE_RXFNE) != 0U)
  {
    uint8_t key = (uint8_t) huart1.Instance->RDR;

    /* A full queue drops the key: nobody types that fast */
    (void) xQueueSendFromISR(rx_queue, &key, &higher_priority_task_woken);
  }
  portYIELD_FROM_ISR(higher_priority_task_woken);
}
