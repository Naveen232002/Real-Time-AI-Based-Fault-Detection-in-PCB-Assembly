 /**
 ******************************************************************************
 * @file    app_jpg.c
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

#include "app_jpg.h"

#include <assert.h>
#include <stdio.h>

#include "app_config.h"
#include "stm32n6xx_hal.h"
#include "stm32n6xx_hal_def.h"
#include "app_cvt.h"
#include "utils.h"

#define JPG_DEFAULT_QUALITY 90

typedef struct {
  JPEG_HandleTypeDef hjpeg;
  JPG_conf_t conf;
  int jpg_encode_len;
  /* number of times encoder gave back output buffer */
  int jpg_encode_nb;
  /* only used by JPG_EncodeStream() */
  JPG_GetData_t get_data;
  void *get_data_arg;
} jpg_ctx_t;

static jpg_ctx_t jpg_ctx;
static uint8_t mcu_buffer[MAX_IMG_FRAME_SIZE] ALIGN_32 IN_PSRAM;


static int JPG_ConfigEncoding(jpg_ctx_t *ctx)
{
  JPEG_ConfTypeDef jpeg_conf = { 0 };

  jpeg_conf.ColorSpace        = JPEG_YCBCR_COLORSPACE;
  jpeg_conf.ChromaSubsampling = JPEG_422_SUBSAMPLING;
  jpeg_conf.ImageWidth        = ctx->conf.width;
  jpeg_conf.ImageHeight       = ctx->conf.height;
  jpeg_conf.ImageQuality      = ctx->conf.quality;

  return HAL_JPEG_ConfigEncoding(&ctx->hjpeg, &jpeg_conf);
}

/* Public API */
int JPG_Init(JPG_conf_t *conf)
{
  jpg_ctx_t *ctx = &jpg_ctx;
  int ret;

  CVT_FormatInit();

  ctx->hjpeg.Instance = JPEG;
  ret = HAL_JPEG_Init(&ctx->hjpeg);
  if (ret)
    return ret;

  ctx->conf = *conf;
  if (ctx->conf.quality <= 0)
    ctx->conf.quality = JPG_DEFAULT_QUALITY;
  ctx->get_data = NULL;
  ret = JPG_ConfigEncoding(ctx);
  if (ret)
    return ret;

  return 0;
}

void JPG_Deinit()
{
  jpg_ctx_t *ctx = &jpg_ctx;
  int ret;

  ret = HAL_JPEG_DeInit(&ctx->hjpeg);
  assert(ret == HAL_OK);
}

int JPG_Encode(uint8_t *p_dst, uint8_t *p_src, int dst_size, int src_size)
{
  jpg_ctx_t *ctx = &jpg_ctx;
  int ret;

  switch (ctx->conf.fmt_src) {
  case JPG_SRC_YUV422:
    CVT_FormatYuv422ToYuv422Jpeg(mcu_buffer, p_src, ctx->conf.width, ctx->conf.height);
    break;
  case JPG_SRC_RGB888:
    CVT_FormatRgb888ToYuv422Jpeg(mcu_buffer, p_src, ctx->conf.width, ctx->conf.height);
    break;
  default:
    assert(0);
  }

  ret = HAL_JPEG_Encode(&ctx->hjpeg, mcu_buffer, sizeof(mcu_buffer), p_dst, dst_size, 1000);
  assert(ret == HAL_OK);
  if (ret)
    return -1;

  return ctx->jpg_encode_len;
}

int JPG_SetQuality(int quality)
{
  jpg_ctx_t *ctx = &jpg_ctx;

  ctx->conf.quality = quality;

  return JPG_ConfigEncoding(ctx);
}

int JPG_EncodeStream(uint8_t *p_dst, int dst_size, JPG_GetData_t get_data, void *arg, uint32_t timeout_ms)
{
  jpg_ctx_t *ctx = &jpg_ctx;
  uint8_t *p_data = NULL;
  int ret;
  int len;

  assert(get_data);
  assert(ctx->conf.fmt_src == JPG_SRC_YUV422);

  /* Encoder is started with first block. Following ones are requested by HAL_JPEG_GetDataCallback() */
  len = get_data(arg, &p_data);
  if (len <= 0)
    return JPG_ERROR;

  ctx->get_data = get_data;
  ctx->get_data_arg = arg;
  ctx->jpg_encode_nb = 0;
  ret = HAL_JPEG_Encode(&ctx->hjpeg, p_data, len, p_dst, dst_size, timeout_ms);
  ctx->get_data = NULL;
  if (ret)
    return JPG_ERROR;

  /* Encoder gives back output buffer once when picture fits in it. Else it restarts from buffer start each time
   * buffer is full.
   */
  if (ctx->jpg_encode_nb != 1)
    return ctx->jpg_encode_nb ? JPG_ERROR_OVERFLOW : JPG_ERROR;

  return ctx->jpg_encode_len;
}

void HAL_JPEG_GetDataCallback(JPEG_HandleTypeDef *hjpeg, uint32_t NbDecodedData)
{
  jpg_ctx_t *ctx = &jpg_ctx;
  uint8_t *p_data = NULL;
  int len;

  /* JPG_Encode() gives the whole picture at once */
  if (!ctx->get_data)
    return ;

  len = ctx->get_data(ctx->get_data_arg, &p_data);
  if (len > 0)
    HAL_JPEG_ConfigInputBuffer(hjpeg, p_data, len);
  else
    /* No more data */
    HAL_JPEG_ConfigInputBuffer(hjpeg, hjpeg->pJpegInBuffPtr, 0);
}

void HAL_JPEG_DataReadyCallback(JPEG_HandleTypeDef *hjpeg, uint8_t *pDataOut, uint32_t OutDataLength)
{
  jpg_ctx_t *ctx = &jpg_ctx;

  /* Uncomment below if you want to avoid dummy 0 bytes due to 4 bytes output fifo */
  /*while (pDataOut[OutDataLength - 1] == 0)
    OutDataLength--;*/

  ctx->jpg_encode_len = OutDataLength;
  ctx->jpg_encode_nb++;
}

void HAL_JPEG_MspInit(JPEG_HandleTypeDef *hjpeg)
{
  __HAL_RCC_JPEG_CLK_ENABLE();
}

void HAL_JPEG_MspDeInit(JPEG_HandleTypeDef *hjpeg)
{
  __HAL_RCC_JPEG_CLK_DISABLE();
}
