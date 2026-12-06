/*
 * Component detector: the second network of the application (Model/NUCLEO-N657X0-Q-Components).
 *
 * It takes the same 384 x 384 picture as the tile map and returns six int8 maps, a class map and a
 * box map for cells of 8, 16 and 32 pixels. components_postprocess.c turns them into boxes. The
 * inference task calls Components_Run right after the tile map; the two networks use the same
 * activation memory, so they can only run one after the other.
 *
 * The weights are read by the NPU from the flash, behind those of the tile map
 * (tools\components_flash_weights.ps1 writes them). If they are not there, the detector stays
 * switched off and the application works as the tile-map-only one.
 */

#include <assert.h>
#include <string.h>

#include "app.h"
#include "main.h"
#include "stai.h"
#include "stai_components.h"
#include "components_thresholds.h"
#include "components_weights.h"

#define OUTPUT_FLAGS_OK(flags)  (((flags) & STAI_FLAG_CHANNEL_LAST) != 0)

_Static_assert(STAI_COMPONENTS_IN_NUM == 1 && STAI_COMPONENTS_OUT_NUM == 6, "one input and six outputs expected");
_Static_assert(STAI_COMPONENTS_IN_1_FORMAT == STAI_FORMAT_U8, "uint8 input expected");
_Static_assert(STAI_COMPONENTS_IN_1_SIZE_BYTES == TILEMAP_INPUT_BYTES, "both networks must take the same picture");
_Static_assert(STAI_COMPONENTS_IN_1_HEIGHT == STAI_COMPONENTS_IN_1_WIDTH, "square input expected");
_Static_assert(STAI_COMPONENTS_OUT_1_FORMAT == STAI_FORMAT_S8 && STAI_COMPONENTS_OUT_2_FORMAT == STAI_FORMAT_S8 &&
               STAI_COMPONENTS_OUT_3_FORMAT == STAI_FORMAT_S8 && STAI_COMPONENTS_OUT_4_FORMAT == STAI_FORMAT_S8 &&
               STAI_COMPONENTS_OUT_5_FORMAT == STAI_FORMAT_S8 && STAI_COMPONENTS_OUT_6_FORMAT == STAI_FORMAT_S8,
               "int8 outputs expected");
_Static_assert(OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_1_FLAGS) && OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_2_FLAGS) &&
               OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_3_FLAGS) && OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_4_FLAGS) &&
               OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_5_FLAGS) && OUTPUT_FLAGS_OK(STAI_COMPONENTS_OUT_6_FLAGS),
               "the output maps must be channel last");
_Static_assert(STAI_COMPONENTS_OUT_1_CHANNEL == COMPONENTS_BOX_CHANNELS && STAI_COMPONENTS_OUT_3_CHANNEL == COMPONENTS_BOX_CHANNELS &&
               STAI_COMPONENTS_OUT_5_CHANNEL == COMPONENTS_BOX_CHANNELS, "outputs 1, 3 and 5 must be the box maps");
_Static_assert(STAI_COMPONENTS_OUT_2_CHANNEL == COMPONENTS_CLASS_COUNT && STAI_COMPONENTS_OUT_4_CHANNEL == COMPONENTS_CLASS_COUNT &&
               STAI_COMPONENTS_OUT_6_CHANNEL == COMPONENTS_CLASS_COUNT, "outputs 2, 4 and 6 must be the class maps");
_Static_assert(STAI_COMPONENTS_OUT_1_HEIGHT == STAI_COMPONENTS_OUT_2_HEIGHT && STAI_COMPONENTS_OUT_3_HEIGHT == STAI_COMPONENTS_OUT_4_HEIGHT &&
               STAI_COMPONENTS_OUT_5_HEIGHT == STAI_COMPONENTS_OUT_6_HEIGHT, "box and class map of a level must have the same size");
_Static_assert(COMPONENTS_CLASS_COUNT <= COMPONENTS_MAX_CLASSES, "too many classes for components_postprocess.c");
_Static_assert(STAI_COMPONENTS_OUT_1_HEIGHT * STAI_COMPONENTS_OUT_1_WIDTH + STAI_COMPONENTS_OUT_3_HEIGHT * STAI_COMPONENTS_OUT_3_WIDTH +
               STAI_COMPONENTS_OUT_5_HEIGHT * STAI_COMPONENTS_OUT_5_WIDTH <= COMPONENTS_MAX_CELLS,
               "too many cells for components_postprocess.c");

STAI_NETWORK_CONTEXT_DECLARE(components_context, STAI_COMPONENTS_CONTEXT_SIZE)

const char *const components_class_names[COMPONENTS_CLASS_COUNT] = COMPONENTS_CLASS_NAMES;
const char *const components_short_names[COMPONENTS_CLASS_COUNT] = COMPONENTS_SHORT_NAMES;

static const float logit_thresholds[COMPONENTS_CLASS_COUNT] = COMPONENTS_LOGIT_THRESHOLDS;
static const float box_scales[COMPONENTS_LEVELS][1] = {STAI_COMPONENTS_OUT_1_SCALES, STAI_COMPONENTS_OUT_3_SCALES, STAI_COMPONENTS_OUT_5_SCALES};
static const int16_t box_offsets[COMPONENTS_LEVELS][1] = {STAI_COMPONENTS_OUT_1_OFFSETS, STAI_COMPONENTS_OUT_3_OFFSETS, STAI_COMPONENTS_OUT_5_OFFSETS};
static const float class_scales[COMPONENTS_LEVELS][1] = {STAI_COMPONENTS_OUT_2_SCALES, STAI_COMPONENTS_OUT_4_SCALES, STAI_COMPONENTS_OUT_6_SCALES};
static const int16_t class_offsets[COMPONENTS_LEVELS][1] = {STAI_COMPONENTS_OUT_2_OFFSETS, STAI_COMPONENTS_OUT_4_OFFSETS, STAI_COMPONENTS_OUT_6_OFFSETS};
static const uint16_t grids[COMPONENTS_LEVELS] = {STAI_COMPONENTS_OUT_1_HEIGHT, STAI_COMPONENTS_OUT_3_HEIGHT, STAI_COMPONENTS_OUT_5_HEIGHT};
static const uint32_t output_bytes[STAI_COMPONENTS_OUT_NUM] = {
  STAI_COMPONENTS_OUT_1_SIZE_BYTES, STAI_COMPONENTS_OUT_2_SIZE_BYTES, STAI_COMPONENTS_OUT_3_SIZE_BYTES,
  STAI_COMPONENTS_OUT_4_SIZE_BYTES, STAI_COMPONENTS_OUT_5_SIZE_BYTES, STAI_COMPONENTS_OUT_6_SIZE_BYTES,
};

static ComponentsDecoder_t decoder;
static uint8_t *components_input;
static stai_ptr components_outputs[STAI_COMPONENTS_OUT_NUM];
static bool available;
static volatile uint8_t mode = COMPONENTS_OFF;  /* written by the console task, read by the inference task */
static volatile int8_t wanted_sensitivity;      /* written by the console task, read by the inference task */
static uint32_t last_view;
static bool restart_filter = true;

bool Components_Available(void)
{
  return available;
}

ComponentsMode_t Components_GetMode(void)
{
  return (ComponentsMode_t) mode;
}

void Components_SetMode(ComponentsMode_t new_mode)
{
  mode = (uint8_t) (available ? new_mode : COMPONENTS_OFF);
}

int32_t Components_Sensitivity(void)
{
  return wanted_sensitivity;
}

/**
  * @brief Make the detector more (positive) or less (negative) sensitive; applied with the next frame
  * @return the new setting, -COMPONENTS_SENSITIVITY_RANGE .. +COMPONENTS_SENSITIVITY_RANGE
  */
int32_t Components_AdjustSensitivity(int32_t change)
{
  int32_t setting = wanted_sensitivity + change;

  setting = (setting > COMPONENTS_SENSITIVITY_RANGE) ? COMPONENTS_SENSITIVITY_RANGE : setting;
  setting = (setting < -COMPONENTS_SENSITIVITY_RANGE) ? -COMPONENTS_SENSITIVITY_RANGE : setting;
  wanted_sensitivity = (int8_t) setting;

  return setting;
}

/**
  * @brief Run the component detector on the newest camera frame and fill in its part of the result
  * @param result the result of this cycle; the tile-map part is already there
  * @param view number of the camera view (Camera_GetView): after a change the cells show other places
  */
void Components_Run(DetectionResult_t *result, uint32_t view)
{
  CameraFrame_t frame;
  uint32_t candidates = 0;
  uint32_t started;
  uint32_t copied;
  uint32_t inferred;
  uint32_t done;
  stai_return_code ret;

  started = App_Micros();
  Inference_GrabFrame(components_input, &frame);
  copied = App_Micros();

  ret = stai_components_run(components_context, STAI_MODE_SYNC);
  assert(ret == STAI_SUCCESS);
  inferred = App_Micros();

  for (uint32_t i = 0; i < STAI_COMPONENTS_OUT_NUM; i++)
  {
    SCB_InvalidateDCache_by_Addr((void *) components_outputs[i], (int32_t) output_bytes[i]); /* written by the NPU */
  }
  if (restart_filter || view != last_view)
  {
    Components_ResetFilter(&decoder);
    restart_filter = false;
    last_view = view;
  }
  if (decoder.sensitivity != wanted_sensitivity)
  {
    Components_SetSensitivity(&decoder, wanted_sensitivity);
  }
  result->component_count = (uint16_t) Components_Decode(&decoder, result->components, COMPONENTS_MAX_BOXES, &candidates);
  done = App_Micros();

  result->components_valid = true;
  result->component_candidates = (uint16_t) candidates;
  result->components_copy_us = copied - started;
  result->components_inference_us = inferred - copied;
  result->components_postprocess_us = done - inferred;
}

/**
  * @brief Called by the inference task for a cycle without the component detector
  */
void Components_Skip(DetectionResult_t *result)
{
  result->components_valid = false;
  result->component_count = 0;
  result->component_candidates = 0;
  result->components_copy_us = 0;
  result->components_inference_us = 0;
  result->components_postprocess_us = 0;
  restart_filter = true;  /* the filter would blend with an old picture when the detector comes back */
}

/**
  * @brief Check the weights, initialise the network and prepare the post-processing
  *
  * The NPU runtime must be initialised already (Inference_Init).
  */
void Components_Init(void)
{
  stai_network_info info;
  stai_ptr inputs[STAI_COMPONENTS_IN_NUM];
  stai_size count;
  stai_return_code ret;
  uint32_t started = App_Micros();
  uint32_t crc = Inference_Crc32((const uint8_t *) COMPONENTS_WEIGHTS_ADDRESS, COMPONENTS_WEIGHTS_BYTES);
  uint32_t elapsed_ms = (App_Micros() - started) / 1000U;
  bool prepared;

  if (crc != COMPONENTS_WEIGHTS_CRC32)
  {
    App_Log("components: the weights at 0x%08lX are not those of this build (CRC-32 %08lX, expected %08lX).\r\n"
            "            The component detector stays off. Write the weights with tools\\components_flash_weights.ps1\r\n"
            "            and start the application again.\r\n",
            (unsigned long) COMPONENTS_WEIGHTS_ADDRESS, (unsigned long) crc, (unsigned long) COMPONENTS_WEIGHTS_CRC32);
    return;
  }
  App_Log("components: weights at 0x%08lX, %lu bytes, CRC-32 %08lX: checked in %lu ms\r\n",
          (unsigned long) COMPONENTS_WEIGHTS_ADDRESS, (unsigned long) COMPONENTS_WEIGHTS_BYTES, (unsigned long) crc,
          (unsigned long) elapsed_ms);

  ret = stai_components_init(components_context);
  assert(ret == STAI_SUCCESS);
  ret = stai_components_get_info(components_context, &info);
  assert(ret == STAI_SUCCESS);
  assert(info.n_inputs == STAI_COMPONENTS_IN_NUM && info.n_outputs == STAI_COMPONENTS_OUT_NUM);

  count = STAI_COMPONENTS_IN_NUM;
  ret = stai_components_get_inputs(components_context, inputs, &count);
  assert(ret == STAI_SUCCESS);
  components_input = (uint8_t *) inputs[0];
  count = STAI_COMPONENTS_OUT_NUM;
  ret = stai_components_get_outputs(components_context, components_outputs, &count);
  assert(ret == STAI_SUCCESS);
  assert(((uintptr_t) components_input % 32U) == 0U);

  memset(&decoder, 0, sizeof(decoder));
  for (uint32_t level = 0; level < COMPONENTS_LEVELS; level++)
  {
    ComponentsLevel_t *description = &decoder.levels[level];

    assert(((uintptr_t) components_outputs[2U * level] % 32U) == 0U && ((uintptr_t) components_outputs[2U * level + 1U] % 32U) == 0U);
    assert(class_scales[level][0] == class_scales[0][0] && class_offsets[level][0] == class_offsets[0][0]);
    description->box_map = (const int8_t *) components_outputs[2U * level];
    description->class_map = (const int8_t *) components_outputs[2U * level + 1U];
    description->grid = grids[level];
    description->stride = (uint16_t) (STAI_COMPONENTS_IN_1_WIDTH / grids[level]);
    description->box_step = box_scales[level][0];
    description->box_zero = box_offsets[level][0];
  }
  decoder.input_size = STAI_COMPONENTS_IN_1_WIDTH;
  decoder.classes = COMPONENTS_CLASS_COUNT;
  decoder.class_step = class_scales[0][0];
  decoder.class_zero = class_offsets[0][0];
  decoder.filter_shift = COMPONENTS_FILTER_SHIFT;
  decoder.overlap_percent = COMPONENTS_OVERLAP_PERCENT;
  memcpy(decoder.logit_thresholds, logit_thresholds, sizeof(logit_thresholds));
  prepared = Components_Prepare(&decoder);
  assert(prepared);
  (void) prepared;

  App_Log("components: %s (%s)\r\n", STAI_COMPONENTS_ORIGIN_MODEL_NAME, COMPONENTS_MODEL_DESCRIPTION);
  App_Log("components: input %d x %d RGB at %p, cells of %u, %u and %u pixels, %d classes, class logit step %.4f\r\n",
          STAI_COMPONENTS_IN_1_WIDTH, STAI_COMPONENTS_IN_1_HEIGHT, (void *) components_input,
          (unsigned) decoder.levels[0].stride, (unsigned) decoder.levels[1].stride, (unsigned) decoder.levels[2].stride,
          COMPONENTS_CLASS_COUNT, (double) decoder.class_step);
  for (uint32_t class_index = 0; class_index < COMPONENTS_CLASS_COUNT; class_index++)
  {
    App_Log("components: class %-22s (%-3s) logit threshold %6.2f -> int8 %4d\r\n", components_class_names[class_index],
            components_short_names[class_index], (double) logit_thresholds[class_index],
            decoder.thresholds[class_index] / (1 << COMPONENTS_FRACTION_BITS));
  }

  available = true;
  mode = (uint8_t) COMPONENTS_MODE_AT_START;
}
