/*
 * From the output maps of the component detector to boxes (see components_postprocess.h).
 *
 *   1. every cell: blend the class logits with those of the previous frames, then take the class with
 *      the highest logit among those that reach their threshold; such a cell is a candidate;
 *   2. sort the candidates by that logit, best first (counting sort, so equal scores keep the order
 *      level 8, 16, 32 and row by row, like the Python reference);
 *   3. box of each of the best candidates: per side, the mean of the 16 distances weighted with
 *      exp(logit), times the cell size, measured from the cell centre;
 *   4. walk down the list and drop every box that overlaps an accepted one by more than the limit,
 *      whatever its class.
 */

#include <math.h>
#include <string.h>

#include "components_postprocess.h"

#define SCORE_SPAN      (256 << COMPONENTS_FRACTION_BITS)  /* number of different filtered logits */
#define NO_CLASS        0xFFU
#define HIGHEST_LOGIT   (127 * (1 << COMPONENTS_FRACTION_BITS))
#define LOWEST_LOGIT    (-127 * (1 << COMPONENTS_FRACTION_BITS))

typedef struct
{
  uint16_t cell;      /* number of the cell, counted through the levels */
  int16_t score;      /* filtered logit of the chosen class */
  uint8_t class_index;
} Candidate_t;

typedef struct
{
  float left;
  float top;
  float right;
  float bottom;
  float area;
} Box_t;

static int16_t filtered_logits[COMPONENTS_MAX_CELLS * COMPONENTS_MAX_CLASSES];
static Candidate_t candidates[COMPONENTS_MAX_CELLS];
static uint16_t score_counts[SCORE_SPAN];
static uint16_t order[COMPONENTS_MAX_CANDIDATES];
static Box_t candidate_boxes[COMPONENTS_MAX_CANDIDATES];
static uint16_t kept[COMPONENTS_MAX_CANDIDATES];

bool Components_Prepare(ComponentsDecoder_t *decoder)
{
  uint32_t cells = 0;

  if (decoder->classes == 0 || decoder->classes > COMPONENTS_MAX_CLASSES)
  {
    return false;
  }
  for (uint32_t level = 0; level < COMPONENTS_LEVELS; level++)
  {
    const ComponentsLevel_t *description = &decoder->levels[level];

    cells += (uint32_t) description->grid * description->grid;
    for (int32_t value = -128; value <= 127; value++)
    {
      decoder->exp_table[level][value + 128] = expf((float) (value - description->box_zero) * description->box_step);
    }
  }
  if (cells > COMPONENTS_MAX_CELLS)
  {
    return false;
  }

  for (uint32_t class_index = 0; class_index < decoder->classes; class_index++)
  {
    float quantised = ceilf(decoder->logit_thresholds[class_index] / decoder->class_step) + (float) decoder->class_zero;

    quantised = (quantised > 127.0f) ? 127.0f : quantised;
    quantised = (quantised < -127.0f) ? -127.0f : quantised;
    decoder->base_thresholds[class_index] = (int16_t) ((int16_t) quantised * (1 << COMPONENTS_FRACTION_BITS));
  }
  Components_SetSensitivity(decoder, 0);
  decoder->primed = false;

  return true;
}

void Components_SetSensitivity(ComponentsDecoder_t *decoder, int32_t steps)
{
  int32_t shift;

  steps = (steps > COMPONENTS_SENSITIVITY_RANGE) ? COMPONENTS_SENSITIVITY_RANGE : steps;
  steps = (steps < -COMPONENTS_SENSITIVITY_RANGE) ? -COMPONENTS_SENSITIVITY_RANGE : steps;
  shift = steps * COMPONENTS_SENSITIVITY_STEP * (1 << COMPONENTS_FRACTION_BITS);
  for (uint32_t class_index = 0; class_index < decoder->classes; class_index++)
  {
    int32_t threshold = decoder->base_thresholds[class_index];

    if (threshold < HIGHEST_LOGIT)  /* a class at the highest threshold is hidden and stays hidden */
    {
      threshold -= shift;
      threshold = (threshold > HIGHEST_LOGIT - 1) ? (HIGHEST_LOGIT - 1) : threshold;
      threshold = (threshold < LOWEST_LOGIT) ? LOWEST_LOGIT : threshold;
    }
    decoder->thresholds[class_index] = (int16_t) threshold;
  }
  decoder->sensitivity = (int8_t) steps;
}

void Components_ResetFilter(ComponentsDecoder_t *decoder)
{
  decoder->primed = false;
}

/**
  * @brief Step 1: filter the class logits and collect the cells that pass a threshold
  * @return number of candidates
  */
__attribute__((optimize("O2")))
static uint32_t collect_candidates(ComponentsDecoder_t *decoder)
{
  const uint32_t classes = decoder->classes;
  const uint32_t shift = decoder->filter_shift;
  const bool blend = decoder->primed && shift != 0U;
  int16_t *filtered = filtered_logits;
  uint32_t count = 0;
  uint32_t cell_number = 0;

  for (uint32_t level = 0; level < COMPONENTS_LEVELS; level++)
  {
    const int8_t *current = decoder->levels[level].class_map;
    uint32_t cells = (uint32_t) decoder->levels[level].grid * decoder->levels[level].grid;

    for (uint32_t cell = 0; cell < cells; cell++, cell_number++, current += classes, filtered += classes)
    {
      uint32_t best_class = NO_CLASS;
      int16_t best_score = 0;

      for (uint32_t class_index = 0; class_index < classes; class_index++)
      {
        int16_t sample = (int16_t) ((int16_t) current[class_index] * (1 << COMPONENTS_FRACTION_BITS));
        int16_t value = blend ? (int16_t) (filtered[class_index] + ((sample - filtered[class_index]) >> shift)) : sample;

        filtered[class_index] = value;
        if (value >= decoder->thresholds[class_index] && (best_class == NO_CLASS || value > best_score))
        {
          best_class = class_index;
          best_score = value;
        }
      }
      if (best_class != NO_CLASS)
      {
        candidates[count].cell = (uint16_t) cell_number;
        candidates[count].score = best_score;
        candidates[count].class_index = (uint8_t) best_class;
        count++;
      }
    }
  }
  decoder->primed = true;

  return count;
}

/**
  * @brief Step 2: indices of the best candidates in order[], best score first
  * @return number of entries in order[]
  */
static uint32_t sort_candidates(uint32_t count)
{
  const int32_t lowest = -(SCORE_SPAN / 2);
  uint32_t wanted = (count < COMPONENTS_MAX_CANDIDATES) ? count : COMPONENTS_MAX_CANDIDATES;
  uint32_t position = 0;

  memset(score_counts, 0, sizeof(score_counts));
  for (uint32_t i = 0; i < count; i++)
  {
    score_counts[candidates[i].score - lowest]++;
  }
  /* score_counts[s] becomes the place of the first candidate with score s, counted from the best */
  for (int32_t score = SCORE_SPAN - 1; score >= 0; score--)
  {
    uint32_t members = score_counts[score];

    score_counts[score] = (uint16_t) position;
    position += members;
  }
  for (uint32_t i = 0; i < count; i++)
  {
    uint32_t place = score_counts[candidates[i].score - lowest]++;

    if (place < wanted)
    {
      order[place] = (uint16_t) i;
    }
  }

  return wanted;
}

/**
  * @brief Step 3: box of one candidate
  */
__attribute__((optimize("O2")))
static void decode_box(const ComponentsDecoder_t *decoder, uint32_t cell_number, Box_t *box)
{
  uint32_t level = 0;
  uint32_t cell = cell_number;
  const ComponentsLevel_t *description;
  const int8_t *logits;
  const float *table;
  float distance[4];
  float centre_x;
  float centre_y;
  float limit = (float) decoder->input_size;

  while (cell >= (uint32_t) decoder->levels[level].grid * decoder->levels[level].grid)
  {
    cell -= (uint32_t) decoder->levels[level].grid * decoder->levels[level].grid;
    level++;
  }
  description = &decoder->levels[level];
  logits = &description->box_map[cell * COMPONENTS_BOX_CHANNELS];
  table = decoder->exp_table[level];

  for (uint32_t side = 0; side < 4U; side++)
  {
    float weight_sum = 0.0f;
    float weighted_bins = 0.0f;

    for (uint32_t bin = 0; bin < COMPONENTS_BOX_BINS; bin++)
    {
      float weight = table[logits[side * COMPONENTS_BOX_BINS + bin] + 128];

      weight_sum += weight;
      weighted_bins += weight * (float) bin;
    }
    distance[side] = weighted_bins / weight_sum * (float) description->stride;
  }

  centre_x = ((float) (cell % description->grid) + 0.5f) * (float) description->stride;
  centre_y = ((float) (cell / description->grid) + 0.5f) * (float) description->stride;
  box->left = centre_x - distance[0];
  box->top = centre_y - distance[1];
  box->right = centre_x + distance[2];
  box->bottom = centre_y + distance[3];
  box->left = (box->left < 0.0f) ? 0.0f : ((box->left > limit) ? limit : box->left);
  box->top = (box->top < 0.0f) ? 0.0f : ((box->top > limit) ? limit : box->top);
  box->right = (box->right < 0.0f) ? 0.0f : ((box->right > limit) ? limit : box->right);
  box->bottom = (box->bottom < 0.0f) ? 0.0f : ((box->bottom > limit) ? limit : box->bottom);
  box->area = (box->right - box->left) * (box->bottom - box->top);
}

/**
  * @brief Does box a overlap box b by more than the limit (intersection over union)?
  */
static inline bool overlaps(const Box_t *a, const Box_t *b, float limit)
{
  float left = (a->left > b->left) ? a->left : b->left;
  float top = (a->top > b->top) ? a->top : b->top;
  float right = (a->right < b->right) ? a->right : b->right;
  float bottom = (a->bottom < b->bottom) ? a->bottom : b->bottom;
  float intersection;
  float joined;

  if (right <= left || bottom <= top)
  {
    return false;
  }
  intersection = (right - left) * (bottom - top);
  joined = a->area + b->area - intersection;

  return intersection > limit * ((joined > 1e-9f) ? joined : 1e-9f);
}

__attribute__((optimize("O2")))
uint32_t Components_Decode(ComponentsDecoder_t *decoder, ComponentBox_t *boxes, uint32_t max_boxes, uint32_t *candidate_count)
{
  uint32_t count = collect_candidates(decoder);
  uint32_t sorted = sort_candidates(count);
  float limit = (float) decoder->overlap_percent / 100.0f;
  uint32_t accepted = 0;

  if (candidate_count != NULL)
  {
    *candidate_count = count;
  }

  for (uint32_t i = 0; i < sorted && accepted < max_boxes; i++)
  {
    const Candidate_t *candidate = &candidates[order[i]];
    Box_t *box = &candidate_boxes[i];
    bool suppressed = false;

    decode_box(decoder, candidate->cell, box);
    for (uint32_t k = 0; k < accepted; k++)
    {
      if (overlaps(box, &candidate_boxes[kept[k]], limit))
      {
        suppressed = true;
        break;
      }
    }
    if (!suppressed)
    {
      float logit = ((float) candidate->score / (float) (1 << COMPONENTS_FRACTION_BITS) - (float) decoder->class_zero) * decoder->class_step;
      ComponentBox_t *result = &boxes[accepted];

      kept[accepted] = (uint16_t) i;
      result->x0 = (uint16_t) (box->left + 0.5f);
      result->y0 = (uint16_t) (box->top + 0.5f);
      result->x1 = (uint16_t) (box->right + 0.5f);
      result->y1 = (uint16_t) (box->bottom + 0.5f);
      result->class_index = candidate->class_index;
      result->score_percent = (uint8_t) (100.0f / (1.0f + expf(-logit)) + 0.5f);
      accepted++;
    }
  }

  return accepted;
}
