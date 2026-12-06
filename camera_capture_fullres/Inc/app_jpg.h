 /**
 ******************************************************************************
 * @file    app_jpg.h
 * @author  GPM Application Team
 *
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2024 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */

#ifndef APP_JPG_H
#define APP_JPG_H

#include "stdint.h"

#define JPG_SRC_YUV422 0
#define JPG_SRC_RGB888 1

#define JPG_ERROR -1
/* Encoded picture does not fit in destination buffer */
#define JPG_ERROR_OVERFLOW -2

typedef struct {
  int width;
  int height;
  int fmt_src;
  /* From 1 to 100. Zero selects default quality */
  int quality;
} JPG_conf_t;

/* Callback of JPG_EncodeStream(). It must set p_data to next block of the picture and return its length in bytes.
 * Block is made of YUV 4:2:2 MCUs (256 bytes for 16x8 pixels : two luma blocks followed by Cb and Cr blocks) in
 * raster order and its length must be a multiple of 4 bytes. It must stay valid up to next call.
 * Return zero once the whole picture has been given.
 */
typedef int (*JPG_GetData_t)(void *arg, uint8_t **p_data);

int JPG_Init(JPG_conf_t *conf);
void JPG_Deinit(void);
/* return encoded bytes or negative in case of error */
int JPG_Encode(uint8_t *p_dst, uint8_t *p_src, int dst_size, int src_size);
/* Change quality of next encoded pictures. return zero on success */
int JPG_SetQuality(int quality);
/* Encode a picture given block by block by get_data so that source picture does not have to be fully stored.
 * get_data is called from JPG_EncodeStream() context and may block.
 * return encoded bytes, JPG_ERROR_OVERFLOW if p_dst is too small or JPG_ERROR.
 */
int JPG_EncodeStream(uint8_t *p_dst, int dst_size, JPG_GetData_t get_data, void *arg, uint32_t timeout_ms);

#endif