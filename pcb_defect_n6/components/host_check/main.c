/*
 * PC program around the post-processing of the firmware (components_postprocess.c), used by
 * components\host_check.py: reads the output maps of one network pass from a file, prints the boxes.
 *
 * File layout (little endian):
 *   int32  classes, input size, filter shift, overlap percent, zero point of the class maps
 *   float  step of the class maps
 *   float  logit threshold of each class
 *   per level (3):  int32 grid, stride, zero point of the box map;  float step of the box map
 *   per level (3):  class map [grid * grid * classes] int8, box map [grid * grid * 64] int8
 */
#include <stdio.h>
#include <stdlib.h>

#include "components_postprocess.h"

#define MAX_BOXES 200

static ComponentsDecoder_t decoder;
static ComponentBox_t boxes[MAX_BOXES];

static void read_or_exit(void *destination, size_t size, FILE *file)
{
  if (fread(destination, 1, size, file) != size)
  {
    fprintf(stderr, "file too short\n");
    exit(2);
  }
}

int main(int argc, char **argv)
{
  FILE *file;
  int32_t header[5];
  uint32_t candidates = 0;
  uint32_t count;

  if (argc != 2 || (file = fopen(argv[1], "rb")) == NULL)
  {
    fprintf(stderr, "usage: host_check <maps file>\n");
    return 1;
  }
  read_or_exit(header, sizeof(header), file);
  decoder.classes = (uint8_t) header[0];
  decoder.input_size = (uint16_t) header[1];
  decoder.filter_shift = (uint8_t) header[2];
  decoder.overlap_percent = (uint8_t) header[3];
  decoder.class_zero = (int16_t) header[4];
  read_or_exit(&decoder.class_step, sizeof(float), file);
  read_or_exit(decoder.logit_thresholds, sizeof(float) * decoder.classes, file);
  for (int level = 0; level < COMPONENTS_LEVELS; level++)
  {
    int32_t numbers[3];

    read_or_exit(numbers, sizeof(numbers), file);
    decoder.levels[level].grid = (uint16_t) numbers[0];
    decoder.levels[level].stride = (uint16_t) numbers[1];
    decoder.levels[level].box_zero = (int16_t) numbers[2];
    read_or_exit(&decoder.levels[level].box_step, sizeof(float), file);
  }
  for (int level = 0; level < COMPONENTS_LEVELS; level++)
  {
    size_t cells = (size_t) decoder.levels[level].grid * decoder.levels[level].grid;
    int8_t *class_map = malloc(cells * decoder.classes);
    int8_t *box_map = malloc(cells * COMPONENTS_BOX_CHANNELS);

    read_or_exit(class_map, cells * decoder.classes, file);
    read_or_exit(box_map, cells * COMPONENTS_BOX_CHANNELS, file);
    decoder.levels[level].class_map = class_map;
    decoder.levels[level].box_map = box_map;
  }
  fclose(file);

  if (!Components_Prepare(&decoder))
  {
    fprintf(stderr, "description rejected\n");
    return 3;
  }
  count = Components_Decode(&decoder, boxes, MAX_BOXES, &candidates);
  printf("%u %u\n", (unsigned) count, (unsigned) candidates);
  for (uint32_t i = 0; i < count; i++)
  {
    printf("%u %u %u %u %u %u\n", (unsigned) boxes[i].x0, (unsigned) boxes[i].y0, (unsigned) boxes[i].x1, (unsigned) boxes[i].y1,
           (unsigned) boxes[i].class_index, (unsigned) boxes[i].score_percent);
  }

  return 0;
}
