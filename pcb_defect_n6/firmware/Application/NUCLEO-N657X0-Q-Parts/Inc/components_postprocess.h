/*
 * From the output maps of the component detector to boxes.
 *
 * This file and components_postprocess.c use nothing of the board or of the kernel, so that the same
 * code can be compiled on the PC and compared with the Python reference
 * (pcb_defect_n6\components\postprocess.py, checked by components\host_check.py).
 *
 * The network (Model/NUCLEO-N657X0-Q-Components) has three output levels with cells of 8, 16 and 32
 * pixels. Each level gives two int8 maps, channel last:
 *
 *   class map  [grid][grid][classes]   one logit per class; score = sigmoid(logit)
 *   box map    [grid][grid][4 x 16]    for the left, top, right and bottom side of the box: 16 logits
 *                                      over the distance from the cell centre, 0..15 cell sizes
 */

#ifndef COMPONENTS_POSTPROCESS_H
#define COMPONENTS_POSTPROCESS_H

#include <stdbool.h>
#include <stdint.h>

#define COMPONENTS_LEVELS            3
#define COMPONENTS_BOX_BINS          16
#define COMPONENTS_BOX_CHANNELS      (4 * COMPONENTS_BOX_BINS)
#define COMPONENTS_MAX_CLASSES       16
#define COMPONENTS_MAX_CELLS         3024   /* 48 x 48 + 24 x 24 + 12 x 12 */
#define COMPONENTS_MAX_CANDIDATES    400    /* best cells that enter the suppression of double boxes */
#define COMPONENTS_FRACTION_BITS     4      /* the filtered logits keep four fractional bits */
#define COMPONENTS_SENSITIVITY_RANGE 4      /* the sensitivity can be set from -4 to +4 */
#define COMPONENTS_SENSITIVITY_STEP  8      /* int8 logit steps per sensitivity step (8 x 1/16 = half a logit) */

/* One detected component, in pixels of the network input (left/top inclusive, right/bottom exclusive) */
typedef struct
{
  uint16_t x0;
  uint16_t y0;
  uint16_t x1;
  uint16_t y1;
  uint8_t class_index;
  uint8_t score_percent;
} ComponentBox_t;

/* One output level of the network */
typedef struct
{
  const int8_t *class_map;
  const int8_t *box_map;
  uint16_t grid;        /* cells per side */
  uint16_t stride;      /* cell size in pixels */
  float box_step;       /* quantisation of the box map: logit = (value - box_zero) * box_step */
  int16_t box_zero;
} ComponentsLevel_t;

typedef struct
{
  /* Description of the network outputs; filled in by the caller before Components_Prepare */
  ComponentsLevel_t levels[COMPONENTS_LEVELS];
  uint16_t input_size;                              /* side of the network input in pixels */
  uint8_t classes;
  float class_step;                                 /* quantisation of the class maps, the same on all levels */
  int16_t class_zero;
  float logit_thresholds[COMPONENTS_MAX_CLASSES];   /* a box needs at least this class logit */
  uint8_t filter_shift;                             /* temporal filter: 0 = off, 1 = two frames, 2 = four */
  uint8_t overlap_percent;                          /* boxes overlapping a better one by more are dropped */

  /* Working data, owned by this module */
  int16_t base_thresholds[COMPONENTS_MAX_CLASSES];  /* thresholds as filtered int8 logits, sensitivity 0 */
  int16_t thresholds[COMPONENTS_MAX_CLASSES];       /* thresholds in use */
  int8_t sensitivity;
  float exp_table[COMPONENTS_LEVELS][256];          /* exp(logit) of every int8 value of a box map */
  bool primed;                                      /* the filter holds the values of earlier frames */
} ComponentsDecoder_t;

/**
  * @brief Convert thresholds and build the tables; call once after filling in the description
  * @return false when the description does not fit the limits of this module
  */
bool Components_Prepare(ComponentsDecoder_t *decoder);

/**
  * @brief Lower (positive values) or raise (negative values) all class thresholds by half a logit per step
  *
  * The thresholds of the build were chosen on the pictures of the dataset. A camera picture can call
  * for others: with more sensitivity more parts get a box, and more boxes are wrong. A class whose
  * threshold is above every possible score (a class that is not shown) stays that way.
  *
  * @param steps -COMPONENTS_SENSITIVITY_RANGE .. +COMPONENTS_SENSITIVITY_RANGE, 0 = thresholds of the build
  */
void Components_SetSensitivity(ComponentsDecoder_t *decoder, int32_t steps);

/**
  * @brief Forget the previous frames (after a change of view the cells show other places)
  */
void Components_ResetFilter(ComponentsDecoder_t *decoder);

/**
  * @brief Turn the output maps of one network pass into boxes
  * @param boxes receives the boxes, best score first
  * @param max_boxes room in boxes
  * @param candidates receives the number of cells that passed their class threshold (may be NULL)
  * @return number of boxes
  */
uint32_t Components_Decode(ComponentsDecoder_t *decoder, ComponentBox_t *boxes, uint32_t max_boxes, uint32_t *candidates);

#endif /* COMPONENTS_POSTPROCESS_H */
