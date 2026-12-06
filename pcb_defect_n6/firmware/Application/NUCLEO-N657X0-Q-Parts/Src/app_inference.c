/*
 * Inference: network set-up, the inference task and the post-processing of the tile map.
 *
 * The network (Model/NUCLEO-N657X0-Q-TileMap) takes one RGB picture and returns one int8 logit per
 * tile and defect class. Everything after the network is integer arithmetic on that small map:
 *
 *   1. temporal filter: each logit is blended with its value in the previous frames;
 *   2. threshold: a tile is flagged for a class when its filtered logit reaches the class threshold
 *      (Model/NUCLEO-N657X0-Q-TileMap/tilemap_thresholds.h);
 *   3. grouping: flagged tiles of the same class that touch (also diagonally) form one group, which
 *      is reported with its bounding rectangle, size and highest score.
 *
 * The task is driven by the camera: the frame interrupt notifies it, it copies the newest complete
 * frame into the network input and starts the NPU. While the NPU works the task sleeps on the
 * NPU interrupt, so the other tasks use the processor.
 *
 * In this application the task runs a second network right after the tile map, the component
 * detector (app_components.c), unless it is switched off. One cycle then takes longer than a camera
 * frame; the task does not wait for the next frame but continues at once with the newest one.
 */

#include <assert.h>
#include <math.h>
#include <string.h>

#include "app.h"
#include "main.h"
#include "stai.h"
#include "stm32n6xx_nucleo.h"
#include "tilemap_thresholds.h"
#include "tilemap_weights.h"

/* The filtered logits keep four fractional bits */
#define FILTER_FRACTION_BITS 4

/* Period of the console message when the weights are not those of this build */
#define WEIGHTS_ERROR_PERIOD_MS 2000

_Static_assert(STAI_NETWORK_IN_NUM == 1 && STAI_NETWORK_OUT_NUM == 1, "one input and one output expected");
_Static_assert(STAI_NETWORK_IN_1_FORMAT == STAI_FORMAT_U8, "uint8 input expected");
_Static_assert(STAI_NETWORK_IN_1_HEIGHT == STAI_NETWORK_IN_1_WIDTH, "square input expected");
_Static_assert(STAI_NETWORK_OUT_1_FORMAT == STAI_FORMAT_S8, "int8 output expected");
_Static_assert(STAI_NETWORK_OUT_1_HEIGHT == STAI_NETWORK_OUT_1_WIDTH, "square tile map expected");
_Static_assert((STAI_NETWORK_OUT_1_FLAGS & STAI_FLAG_CHANNEL_LAST) != 0, "tile map must be channel last");
_Static_assert(TILEMAP_TILES <= 65535, "tile index must fit in 16 bits");

STAI_NETWORK_CONTEXT_DECLARE(network_context, STAI_NETWORK_CONTEXT_SIZE)

static const float logit_thresholds[TILEMAP_CLASSES] = TILEMAP_LOGIT_THRESHOLDS;
static const float output_scales[] = STAI_NETWORK_OUT_1_SCALES;
static const int16_t output_offsets[] = STAI_NETWORK_OUT_1_OFFSETS;

static uint8_t *network_input;
static const int8_t *network_output;
static int16_t filtered_logits[TILEMAP_TILES * TILEMAP_CLASSES];  /* int8 logits << FILTER_FRACTION_BITS */
static int16_t filtered_thresholds[TILEMAP_CLASSES];              /* same unit */
static bool filter_primed;

static uint8_t class_mask[TILEMAP_TILES];   /* working mask of one class while grouping */
static uint16_t fill_stack[TILEMAP_TILES];
static DetectionResult_t working_result;
static volatile bool focus_aid;             /* written by the console task */

static StaticTask_t inference_task_control;
static StackType_t inference_task_stack[TASK_STACK_INFERENCE];

/**
  * @brief Copy a buffer one cache line (32 bytes) per step
  *
  * The C library of this build is the size-optimised one, whose memcpy moves single bytes; for a
  * whole camera frame that takes three times as long as this loop.
  *
  * @param destination 32-byte aligned
  * @param source 32-byte aligned
  * @param bytes multiple of 32
  */
__attribute__((optimize("O2")))
static void copy_cache_lines(uint8_t *destination, const uint8_t *source, uint32_t bytes)
{
  uint32_t *out = (uint32_t *) destination;
  const uint32_t *in = (const uint32_t *) source;

  for (uint32_t lines = bytes / 32U; lines != 0U; lines--)
  {
    uint32_t word0 = in[0];
    uint32_t word1 = in[1];
    uint32_t word2 = in[2];
    uint32_t word3 = in[3];
    uint32_t word4 = in[4];
    uint32_t word5 = in[5];
    uint32_t word6 = in[6];
    uint32_t word7 = in[7];

    out[0] = word0;
    out[1] = word1;
    out[2] = word2;
    out[3] = word3;
    out[4] = word4;
    out[5] = word5;
    out[6] = word6;
    out[7] = word7;
    in += 8;
    out += 8;
  }
}

/**
  * @brief Private copy of the newest camera frame into the input of a network
  *
  * The camera keeps writing into its other buffer meanwhile; if a newer frame was completed during
  * the copy, that one is taken, so that the picture can never be a mix of two frames.
  *
  * @param destination network input, 32-byte aligned, TILEMAP_INPUT_BYTES long
  * @param frame receives the description of the frame that was copied
  */
void Inference_GrabFrame(uint8_t *destination, CameraFrame_t *frame)
{
  CameraFrame_t check;

  do
  {
    Camera_GetLatestFrame(frame);
    SCB_InvalidateDCache_by_Addr(frame->pixels, TILEMAP_INPUT_BYTES);   /* written by the DCMIPP, not by the CPU */
    copy_cache_lines(destination, frame->pixels, TILEMAP_INPUT_BYTES);
    SCB_CleanInvalidateDCache_by_Addr(destination, TILEMAP_INPUT_BYTES); /* read by the NPU */
    Camera_GetLatestFrame(&check);
  } while (check.sequence != frame->sequence);
}

bool Inference_FocusAid(void)
{
  return focus_aid;
}

void Inference_SetFocusAid(bool on)
{
  focus_aid = on;
}

/**
  * @brief How sharp the middle of a picture is
  *
  * Mean squared second difference of the green channel over the middle half of the picture, every
  * second pixel, with neighbours two pixels away (one pixel away the sensor noise would count as
  * much as the picture). The number has no unit: it is largest when the lens is in focus, and it
  * can only be compared between pictures of the same scene and view.
  */
__attribute__((optimize("O2")))
static uint32_t focus_measure(const uint8_t *pixels)
{
  const int32_t size = TILEMAP_INPUT_SIZE;
  const int32_t first = size / 4;
  const int32_t last = size - size / 4;
  const int32_t line_step = 2 * size * 3;
  uint64_t sum = 0;
  uint32_t count = 0;

  for (int32_t y = first; y < last; y += 2)
  {
    const uint8_t *green = &pixels[(y * size + first) * 3 + 1];

    for (int32_t x = first; x < last; x += 2, green += 6)
    {
      int32_t value = 4 * green[0] - green[-6] - green[6] - green[-line_step] - green[line_step];

      sum += (uint32_t) (value * value);
      count++;
    }
  }

  return (uint32_t) (sum / count);
}

/**
  * @brief Score in percent of a filtered logit
  */
static uint8_t score_percent(int16_t filtered)
{
  float logit = ((float) filtered / (float) (1 << FILTER_FRACTION_BITS) - (float) output_offsets[0]) * output_scales[0];
  float score = 1.0f / (1.0f + expf(-logit));

  return (uint8_t) (score * 100.0f + 0.5f);
}

/**
  * @brief Collect the group of flagged tiles that contains a start tile (8-connected flood fill)
  * @param start index of a tile that is set in class_mask; the tiles of the group are cleared
  * @param class_index class the mask belongs to
  * @param group filled with the bounding rectangle, the size and the highest score
  */
static void collect_group(uint16_t start, uint32_t class_index, TileGroup_t *group)
{
  int32_t depth = 0;
  int32_t x_min = TILEMAP_GRID;
  int32_t y_min = TILEMAP_GRID;
  int32_t x_max = -1;
  int32_t y_max = -1;
  int16_t peak = INT16_MIN;
  uint32_t tiles = 0;

  class_mask[start] = 0;
  fill_stack[depth++] = start;
  while (depth > 0)
  {
    uint16_t tile = fill_stack[--depth];
    int32_t x = tile % TILEMAP_GRID;
    int32_t y = tile / TILEMAP_GRID;
    int16_t value = filtered_logits[tile * TILEMAP_CLASSES + class_index];

    tiles++;
    peak = (value > peak) ? value : peak;
    x_min = (x < x_min) ? x : x_min;
    x_max = (x > x_max) ? x : x_max;
    y_min = (y < y_min) ? y : y_min;
    y_max = (y > y_max) ? y : y_max;

    for (int32_t ny = y - 1; ny <= y + 1; ny++)
    {
      for (int32_t nx = x - 1; nx <= x + 1; nx++)
      {
        if (nx >= 0 && nx < TILEMAP_GRID && ny >= 0 && ny < TILEMAP_GRID)
        {
          uint16_t neighbour = (uint16_t) (ny * TILEMAP_GRID + nx);

          if (class_mask[neighbour] != 0)
          {
            class_mask[neighbour] = 0;
            fill_stack[depth++] = neighbour;
          }
        }
      }
    }
  }

  group->class_index = (uint8_t) class_index;
  group->score_percent = score_percent(peak);
  group->x0 = (uint8_t) x_min;
  group->y0 = (uint8_t) y_min;
  group->x1 = (uint8_t) x_max;
  group->y1 = (uint8_t) y_max;
  group->tiles = (uint16_t) tiles;
}

/**
  * @brief Turn the int8 logits of the network into flagged tiles and groups
  */
static void postprocess(DetectionResult_t *result)
{
  const int8_t *logits = network_output;
  uint32_t flagged_per_class[TILEMAP_CLASSES] = {0};
  uint32_t flagged_tiles = 0;

  /* 1. temporal filter and 2. thresholds; remember the strongest flagged class of every tile */
  for (uint32_t tile = 0; tile < TILEMAP_TILES; tile++)
  {
    int16_t *filtered = &filtered_logits[tile * TILEMAP_CLASSES];
    const int8_t *current = &logits[tile * TILEMAP_CLASSES];
    uint8_t best_class = TILEMAP_NO_CLASS;
    int16_t best_margin = 0;

    for (uint32_t class_index = 0; class_index < TILEMAP_CLASSES; class_index++)
    {
      int16_t sample = (int16_t) ((int16_t) current[class_index] << FILTER_FRACTION_BITS);
      int16_t margin;

      if (filter_primed)
      {
        filtered[class_index] = (int16_t) (filtered[class_index] + ((sample - filtered[class_index]) >> TILEMAP_FILTER_SHIFT));
      }
      else
      {
        filtered[class_index] = sample;
      }

      margin = (int16_t) (filtered[class_index] - filtered_thresholds[class_index]);
      if (margin >= 0)
      {
        flagged_per_class[class_index]++;
        if (best_class == TILEMAP_NO_CLASS || margin > best_margin)
        {
          best_class = (uint8_t) class_index;
          best_margin = margin;
        }
      }
    }
    result->tile_class[tile] = best_class;
    flagged_tiles += (best_class != TILEMAP_NO_CLASS) ? 1U : 0U;
  }
  filter_primed = true;

  /* 3. groups of connected tiles, class by class */
  result->group_count = 0;
  result->flagged_tiles = (uint16_t) flagged_tiles;
  for (uint32_t class_index = 0; class_index < TILEMAP_CLASSES; class_index++)
  {
    if (flagged_per_class[class_index] == 0)
    {
      continue;
    }
    for (uint32_t tile = 0; tile < TILEMAP_TILES; tile++)
    {
      class_mask[tile] = (filtered_logits[tile * TILEMAP_CLASSES + class_index] >= filtered_thresholds[class_index]) ? 1U : 0U;
    }
    for (uint32_t tile = 0; tile < TILEMAP_TILES; tile++)
    {
      if (class_mask[tile] != 0 && result->group_count < TILEMAP_MAX_GROUPS)
      {
        collect_group((uint16_t) tile, class_index, &result->groups[result->group_count]);
        result->group_count++;
      }
    }
  }
}

/**
  * @brief Inference task
  */
static void inference_task(void *argument)
{
  DetectionResult_t *result = &working_result;
  uint32_t last_sequence = 0;
  uint32_t last_done = 0;
  uint32_t last_view = 0;
  bool first = true;

  (void) argument;

  /* Wait until the display, the network and the camera are up, then ask for frame notifications */
  xEventGroupWaitBits(app_events, APP_EVENT_ALL_READY, pdFALSE, pdTRUE, portMAX_DELAY);
  Camera_SetFrameListener(xTaskGetCurrentTaskHandle());

  for (;;)
  {
    CameraFrame_t frame;
    uint32_t started;
    uint32_t copied;
    uint32_t inferred;
    uint32_t done;
    uint32_t view;
    stai_return_code ret;

    /* Sleep until the camera has completed a frame that was not analysed yet. After a cycle with
     * both networks such a frame is waiting already, and the task continues without a pause. */
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    Camera_GetLatestFrame(&frame);
    if (!first && frame.sequence == last_sequence)
    {
      continue;
    }

    started = App_Micros();
    Inference_GrabFrame(network_input, &frame);
    result->focus_valid = focus_aid;
    result->focus = focus_aid ? focus_measure(network_input) : 0U;
    copied = App_Micros();

    /* Network pass on the NPU; the task blocks on the NPU interrupt between the steps */
    ret = stai_network_run(network_context, STAI_MODE_SYNC);
    assert(ret == STAI_SUCCESS);
    inferred = App_Micros();

    /* The tiles of another view are other places on the board: do not blend them with the old ones */
    view = Camera_GetView(&(CameraView_t) {0});
    if (view != last_view)
    {
      filter_primed = false;
      last_view = view;
    }

    SCB_InvalidateDCache_by_Addr((void *) network_output, STAI_NETWORK_OUT_1_SIZE_BYTES); /* written by the NPU */
    postprocess(result);
    done = App_Micros();

    result->frame_sequence = frame.sequence;
    result->skipped_frames = first ? 0U : (frame.sequence - last_sequence - 1U);
    result->copy_us = copied - started;
    result->inference_us = inferred - copied;
    result->postprocess_us = done - inferred;
    result->latency_us = done - frame.end_time_us;

    /* Second network: boxes and names of the components, on the newest frame */
    result->components_mode = (uint8_t) Components_GetMode();
    if (result->components_mode != COMPONENTS_OFF)
    {
      Components_Run(result, view);
      done = App_Micros();
    }
    else
    {
      Components_Skip(result);
    }

    result->period_us = first ? 0U : (done - last_done);
    last_sequence = frame.sequence;
    last_done = done;
    first = false;

    /* Hand the result over: newest value only for the display, statistics for the monitor */
    xQueueOverwrite(app_result_mailbox, result);
    App_PublishResult(result);

    if (result->group_count > 0)
    {
      xEventGroupSetBits(app_events, APP_EVENT_DEFECT_PRESENT);
      BSP_LED_On(LED_RED);
    }
    else
    {
      xEventGroupClearBits(app_events, APP_EVENT_DEFECT_PRESENT);
      BSP_LED_Off(LED_RED);
    }
  }
}

/**
  * @brief CRC-32 as computed by zlib (Python: zlib.crc32), four bits per table step
  */
__attribute__((optimize("O2")))
uint32_t Inference_Crc32(const uint8_t *data, uint32_t bytes)
{
  static const uint32_t table[16] =
  {
    0x00000000U, 0x1DB71064U, 0x3B6E20C8U, 0x26D930ACU, 0x76DC4190U, 0x6B6B51F4U, 0x4DB26158U, 0x5005713CU,
    0xEDB88320U, 0xF00F9344U, 0xD6D6A3E8U, 0xCB61B38CU, 0x9B64C2B0U, 0x86D3D2D4U, 0xA00AE278U, 0xBDBDF21CU
  };
  uint32_t crc = 0xFFFFFFFFU;

  for (; bytes != 0U; bytes--)
  {
    crc ^= *data++;
    crc = table[crc & 0x0FU] ^ (crc >> 4);
    crc = table[crc & 0x0FU] ^ (crc >> 4);
  }

  return ~crc;
}

/**
  * @brief Make sure that the weights the NPU is going to read are those of the network of this build
  *
  * The weights are not part of the application image: tools\tilemap_flash_weights.ps1 writes them
  * to the flash once per compiled network (Model/NUCLEO-N657X0-Q-TileMap/tilemap_weights.h says
  * where they are and what their CRC-32 is). With the weights of another network in their place
  * the NPU would run as usual and deliver tile maps without any meaning, so the start-up stops
  * here instead and says what to do.
  */
static void check_weights(void)
{
  uint32_t started = App_Micros();
  uint32_t crc = Inference_Crc32((const uint8_t *) TILEMAP_WEIGHTS_ADDRESS, TILEMAP_WEIGHTS_BYTES);
  uint32_t elapsed_ms = (App_Micros() - started) / 1000U;

  if (crc == TILEMAP_WEIGHTS_CRC32)
  {
    App_Log("network: weights at 0x%08lX, %lu bytes, CRC-32 %08lX: checked in %lu ms\r\n",
            (unsigned long) TILEMAP_WEIGHTS_ADDRESS, (unsigned long) TILEMAP_WEIGHTS_BYTES, (unsigned long) crc,
            (unsigned long) elapsed_ms);
    return;
  }

  for (;;)
  {
    App_Log("network: THE WEIGHTS AT 0x%08lX ARE NOT THOSE OF THIS BUILD (CRC-32 %08lX, expected %08lX).\r\n"
            "         Write them with tools\\tilemap_flash_weights.ps1, then start the application again.\r\n",
            (unsigned long) TILEMAP_WEIGHTS_ADDRESS, (unsigned long) crc, (unsigned long) TILEMAP_WEIGHTS_CRC32);
    BSP_LED_Toggle(LED_RED);
    vTaskDelay(pdMS_TO_TICKS(WEIGHTS_ERROR_PERIOD_MS));
  }
}

/**
  * @brief Initialise the NPU runtime and the network, convert the thresholds to the output format
  */
void Inference_Init(void)
{
  stai_network_info info;
  stai_ptr inputs[STAI_NETWORK_IN_NUM];
  stai_ptr outputs[STAI_NETWORK_OUT_NUM];
  stai_size count;
  stai_return_code ret;

  check_weights();

  ret = stai_runtime_init();
  assert(ret == STAI_SUCCESS);
  ret = stai_network_init(network_context);
  assert(ret == STAI_SUCCESS);
  ret = stai_network_get_info(network_context, &info);
  assert(ret == STAI_SUCCESS);
  assert(info.n_inputs == STAI_NETWORK_IN_NUM && info.n_outputs == STAI_NETWORK_OUT_NUM);

  count = STAI_NETWORK_IN_NUM;
  ret = stai_network_get_inputs(network_context, inputs, &count);
  assert(ret == STAI_SUCCESS);
  network_input = (uint8_t *) inputs[0];
  count = STAI_NETWORK_OUT_NUM;
  ret = stai_network_get_outputs(network_context, outputs, &count);
  assert(ret == STAI_SUCCESS);
  network_output = (const int8_t *) outputs[0];
  assert(((uintptr_t) network_input % 32U) == 0U && ((uintptr_t) network_output % 32U) == 0U);

  App_Log("network: %s (%s)\r\n", STAI_NETWORK_ORIGIN_MODEL_NAME, TILEMAP_MODEL_DESCRIPTION);
  App_Log("network: input %d x %d RGB at %p, output %d x %d tiles x %d classes at %p, logit step %.4f\r\n",
          TILEMAP_INPUT_SIZE, TILEMAP_INPUT_SIZE, (void *) network_input, TILEMAP_GRID, TILEMAP_GRID, TILEMAP_CLASSES,
          (void *) network_output, (double) output_scales[0]);

  for (uint32_t class_index = 0; class_index < TILEMAP_CLASSES; class_index++)
  {
    float quantised = ceilf(logit_thresholds[class_index] / output_scales[0]) + (float) output_offsets[0];

    quantised = (quantised > 127.0f) ? 127.0f : quantised;
    quantised = (quantised < -127.0f) ? -127.0f : quantised;
    filtered_thresholds[class_index] = (int16_t) ((int16_t) quantised << FILTER_FRACTION_BITS);
    App_Log("network: class %lu %-12s flagged from logit %+.2f (score %2.0f %%)\r\n", (unsigned long) class_index,
            app_class_names[class_index], (double) logit_thresholds[class_index],
            100.0 / (1.0 + exp(-(double) logit_thresholds[class_index])));
  }

  xEventGroupSetBits(app_events, APP_EVENT_NETWORK_READY);
}

TaskHandle_t Inference_CreateTask(void)
{
  TaskHandle_t handle;

  handle = xTaskCreateStatic(inference_task, "inference", TASK_STACK_INFERENCE, NULL,
                             tskIDLE_PRIORITY + TASK_PRIORITY_INFERENCE, inference_task_stack, &inference_task_control);
  assert(handle != NULL);

  return handle;
}
