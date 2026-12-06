 /**
 ******************************************************************************
 * @file    app.c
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

#include "app.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "app_cam.h"
#include "app_config.h"
#include "app_cvt.h"
#include "app_jpg.h"
#include "cmw_camera.h"
#include "stm32n6xx_hal.h"
#include "ulist.h"
#ifdef STM32N6570_DK_REV
#include "stm32n6570_discovery.h"
#else
#include "stm32n6xx_nucleo.h"
#endif
#include "FreeRTOS.h"
#include "task.h"
#include "semphr.h"
#include "utils.h"
#include "uvcl.h"

/* Disable jpeg support for nucleo due to lack of memory */
#ifdef STM32N6570_NUCLEO_REV
#define DISABLE_JPEG 1
#endif

#ifndef APP_VERSION_STRING
#define APP_VERSION_STRING "dev"
#endif

#define CAPT_BUFFER_NB                2
#define JPEG_BUFFER_NB                CAPT_BUFFER_NB

#define FREERTOS_PRIORITY(p) ((UBaseType_t)((int)tskIDLE_PRIORITY + configMAX_PRIORITIES / 2 + (p)))

#if APP_FULLRES_ENABLE
/* Full resolution stream. A YUV 4:2:2 jpeg MCU is 16x8 pixels stored in 256 bytes */
#define FULLRES_MCU_ROW_NB            (FULLRES_HEIGHT / 8)
#define FULLRES_MCU_ROW_SIZE          ((FULLRES_WIDTH / 16) * 256)
#define FULLRES_LINE_SIZE             (FULLRES_WIDTH * 2)
/* Capture buffers are used as a single area where a band of the sensor is captured. Band height is a multiple
 * of MCU height.
 */
#define FULLRES_BAND_MEM_SIZE         (CAPT_BUFFER_NB * MAX_IMG_FRAME_SIZE)
#define FULLRES_BAND_MAX_LINES        ((FULLRES_BAND_MEM_SIZE / FULLRES_LINE_SIZE) & ~7)
#define FULLRES_BAND_LINES            MIN(FULLRES_BAND_MAX_LINES, FULLRES_HEIGHT)
#define FULLRES_BAND_SIZE             (FULLRES_BAND_LINES * FULLRES_LINE_SIZE)
#define FULLRES_BAND_MCU_ROW_NB       (FULLRES_BAND_LINES / 8)

/* Period of a sensor frame rounded up */
#define FULLRES_FRAME_PERIOD_MS       (1000 / FULLRES_SENSOR_FPS + 1)
#define FULLRES_BAND_TIMEOUT_MS       (8 * FULLRES_FRAME_PERIOD_MS)
/* Sensor and isp are started by first capture */
#define FULLRES_FIRST_BAND_TIMEOUT_MS 1000
#define FULLRES_BAND_ERROR_MAX        4
#define FULLRES_BAND_OVERRUN_MAX      2
#define FULLRES_BAND_MISMATCH_MAX     3
#define FULLRES_CAM_RESTART_MAX       3
/* A picture is captured when exposure, gain and colors did not change for this duration. Else bands of the picture
 * would not have the same exposure or colors. Must be longer than time needed by a sensor setting to be applied.
 */
#define FULLRES_ISP_STABLE_MS         400
/* Capture picture anyway when settings are not stable after this duration */
#define FULLRES_ISP_SETTLE_TIMEOUT_MS 2000
#define FULLRES_ENCODE_TIMEOUT_MS     10000
#define FULLRES_JPEG_QUALITY_STEP     10
/* Room kept at buffer end to pad picture. See fullres_pad_picture() */
#define FULLRES_JPEG_PAD_SIZE         8
/* A log is displayed each FULLRES_LOG_PERIOD pictures */
#define FULLRES_LOG_PERIOD            16
/* Value of is_jpeg of struct buffer for full resolution picture */
#define FULLRES_IS_JPEG               2

_Static_assert(FULLRES_WIDTH % 16 == 0, "FULLRES_WIDTH must be a multiple of 16");
_Static_assert(FULLRES_HEIGHT % 8 == 0, "FULLRES_HEIGHT must be a multiple of 8");
_Static_assert(FULLRES_BAND_LINES >= 8, "Capture buffers are too small to capture a band");
_Static_assert(FULLRES_BAND_SIZE % 32 == 0, "Band size must be a multiple of cache line size");
_Static_assert(FULLRES_JPEG_BUFFER_SIZE % 4 == 0, "FULLRES_JPEG_BUFFER_SIZE must be a multiple of 4");
#endif

struct list_protected {
  struct ulist head;
  SemaphoreHandle_t lock;
  StaticSemaphore_t lock_buffer;
  SemaphoreHandle_t sem;
  StaticSemaphore_t sem_buffer;
  int level_dbg;
};

struct buffer {
  struct ulist list;
  uint8_t *buffer;
  int size;
  int len;
  int is_jpeg;
};

struct streaming_ctx {
  int counter;
  int is_streaming;
  UVCL_StreamConf_t stream;
};

struct streaming_req {
  struct streaming_ctx ctx;
  SemaphoreHandle_t lock;
  StaticSemaphore_t lock_buffer;
};

#if APP_FULLRES_ENABLE
struct fullres_ctx {
  struct streaming_ctx *stream;
  /* Where bands are captured */
  uint8_t *band;
  /* Sensor line of first line stored in band. -1 when band content is not valid */
  int band_first_line;
  /* Sensor line where camera starts to capture a band and when it has been set. -1 when unknown */
  int cam_first_line;
  uint32_t cam_first_line_tick;
  /* Next row of MCUs to give to jpeg encoder */
  int mcu_row;
  int is_aborted;
  int quality;
};
#endif

/* threads */
 /* uvc thread */
static StaticTask_t uvc_thread;
static StackType_t uvc_thread_stack[2 * configMINIMAL_STACK_SIZE];
  /* isp thread */
static StaticTask_t isp_thread;
static StackType_t isp_thread_stack[2 * configMINIMAL_STACK_SIZE];
static SemaphoreHandle_t isp_sem;
static StaticSemaphore_t isp_sem_buffer;
/* isp is only updated when camera is running and enabled. lock is hold while isp is updated */
static SemaphoreHandle_t isp_lock;
static StaticSemaphore_t isp_lock_buffer;
static int isp_is_enabled;
/* capture thread */
static StaticTask_t capture_thread;
static StackType_t capture_thread_stack[configMINIMAL_STACK_SIZE];
static SemaphoreHandle_t capture_sem;
static StaticSemaphore_t capture_sem_buffer;

/* capture buffers */
static uint8_t capture_buffer[CAPT_BUFFER_NB][MAX_IMG_FRAME_SIZE] ALIGN_32 IN_PSRAM;
static struct buffer capture[CAPT_BUFFER_NB];
#ifndef DISABLE_JPEG
/* jpg */
static uint8_t jpeg_buffer[JPEG_BUFFER_NB][MAX_IMG_FRAME_SIZE] ALIGN_32 IN_PSRAM;
static struct buffer jpeg[JPEG_BUFFER_NB];
#endif

#if APP_FULLRES_ENABLE
/* full resolution stream */
 /* row of MCUs given to jpeg encoder */
static uint8_t fullres_mcu_row[FULLRES_MCU_ROW_SIZE] ALIGN_32;
 /* compressed picture */
static struct buffer fullres_jpeg;
 /* signaled when a band has been captured */
static SemaphoreHandle_t fullres_band_sem;
static StaticSemaphore_t fullres_band_sem_buffer;
static volatile int fullres_is_active;
 /* use position reported by dcmipp to double check captured band is the expected one */
static int fullres_is_band_checked = 1;
static int fullres_is_overrun_ignored;
 /* isp monitoring: number of updates, settings signature and tick of last settings change */
static volatile uint32_t fullres_isp_update_nb;
static volatile uint32_t fullres_isp_change_tick;
static uint32_t fullres_isp_signature;
#endif

/* uvc */
static struct uvcl_callbacks uvcl_cbs;

/* list heads */
struct list_protected capt_free_buffers;
struct list_protected capt_capturing_buffers;
struct list_protected capt_ready_buffers;
struct list_protected uvc_in_use_buffers;
struct list_protected jpeg_free_buffers;
#if APP_FULLRES_ENABLE
struct list_protected fullres_free_buffers;
#endif

static struct streaming_req streaming_req;

static int sr_init(struct streaming_req *sr)
{
  sr->ctx.counter = 0;
  sr->ctx.is_streaming = 0;
  sr->lock = xSemaphoreCreateMutexStatic(&sr->lock_buffer);
  assert(sr->lock);

  return 0;
}

static void sr_lock(struct streaming_req *sr)
{
  int ret;

  ret = xSemaphoreTake(sr->lock, portMAX_DELAY);
  assert(ret == pdTRUE);
}

static void sr_unlock(struct streaming_req *sr)
{
  int ret;

  ret = xSemaphoreGive(sr->lock);
  assert(ret == pdTRUE);
}

static void sr_set_streaming_active(struct streaming_req *sr, UVCL_StreamConf_t *stream)
{
  sr_lock(sr);
  sr->ctx.counter++;
  sr->ctx.is_streaming = 1;
  sr->ctx.stream = *stream;
  sr_unlock(sr);
}

static void sr_set_streaming_inactive(struct streaming_req *sr)
{
  sr_lock(sr);
  sr->ctx.counter++;
  sr->ctx.is_streaming = 0;
  sr_unlock(sr);
}

static int sr_is_streaming(struct streaming_req *sr, struct streaming_ctx *ctx)
{
  int res;

  sr_lock(sr);
  res = sr->ctx.is_streaming;
  if (res)
    *ctx = sr->ctx;
  sr_unlock(sr);

  return res;
}

static int sr_is_valid(struct streaming_req *sr, struct streaming_ctx *ctx)
{
  return sr->ctx.counter == ctx->counter;
}

static int lp_init(struct list_protected *lp)
{
  ulist_init_head(&lp->head);
  lp->lock = xSemaphoreCreateMutexStatic(&lp->lock_buffer);
  assert(lp->lock);
  lp->sem = xSemaphoreCreateCountingStatic(CAPT_BUFFER_NB, 0, &lp->sem_buffer);
  assert(lp->sem);
  lp->level_dbg = 0;

  return 0;
}

static void lp_lock(struct list_protected *lp)
{
  int ret;

  ret = xSemaphoreTake(lp->lock, portMAX_DELAY);
  assert(ret == pdTRUE);
}

static void lp_unlock(struct list_protected *lp)
{
  int ret;

  ret = xSemaphoreGive(lp->lock);
  assert(ret == pdTRUE);
}

static int lp_push(struct list_protected *lp, struct buffer *buffer)
{
  int ret;

  assert(!xPortIsInsideInterrupt());

  lp_lock(lp);
  ulist_add_tail(&buffer->list, &lp->head);
  lp->level_dbg++;
  lp_unlock(lp);

  ret = xSemaphoreGive(lp->sem);
  assert(ret == pdTRUE);

  return 0;
}

static struct buffer *lp_pop(struct list_protected *lp, int is_blocking)
{
  struct buffer *res;
  int ret;

  assert(!xPortIsInsideInterrupt());

  ret = xSemaphoreTake(lp->sem, is_blocking ? portMAX_DELAY : 0);
  if (ret == pdFALSE)
    return NULL;

  lp_lock(lp);
  res = ulist_entry(lp->head.next, struct buffer, list);
  lp->level_dbg--;
  assert(res);
  ulist_del(&res->list);
  lp_unlock(lp);

  return res;
}

static struct buffer *lp_remove_buffer(struct list_protected *lp, uint8_t *buffer)
{
  struct buffer *res = NULL;
  struct buffer *current;
  struct buffer *tmp;
  int ret;

  assert(!xPortIsInsideInterrupt());

  ret = xSemaphoreTake(lp->sem, 0);
  assert(ret == pdTRUE);

  lp_lock(lp);
  ulist_for_each_entry_safe(current, tmp, &lp->head, list) {
    if (current->buffer != buffer)
      continue;
    res = current;
    assert(res);
    ulist_del(&res->list);
    break;
  }
  lp->level_dbg--;
  lp_unlock(lp);

  return res;
}

static int uvcl_payload_to_dcmipp_type(int payload_type)
{
  switch (payload_type) {
  case UVCL_PAYLOAD_UNCOMPRESSED_YUY2:
    return DCMIPP_PIXEL_PACKER_FORMAT_YUV422_1;
    break;
  case UVCL_PAYLOAD_FB_JPEG:
  case UVCL_PAYLOAD_JPEG:
    return DCMIPP_PIXEL_PACKER_FORMAT_YUV422_1;
    break;
  case UVCL_PAYLOAD_FB_RGB565:
    return DCMIPP_PIXEL_PACKER_FORMAT_RGB565_1;
    break;
  case UVCL_PAYLOAD_FB_BGR3:
    return DCMIPP_PIXEL_PACKER_FORMAT_RGB888_YUV444_1;
    break;
  case UVCL_PAYLOAD_FB_GREY:
    return DCMIPP_PIXEL_PACKER_FORMAT_MONO_Y8_G8_1;
    break;
  case UVCL_PAYLOAD_FB_GREY_D3DFMT_L8:
    return DCMIPP_PIXEL_PACKER_FORMAT_MONO_Y8_G8_1;
    break;
  default:
    assert(0);
  }

  return DCMIPP_PIXEL_PACKER_FORMAT_YUV422_1;
}

static int uvcl_payload_to_bpp(int payload_type)
{
  switch (payload_type) {
  case UVCL_PAYLOAD_UNCOMPRESSED_YUY2:
    return 2;
    break;
  case UVCL_PAYLOAD_FB_JPEG:
  case UVCL_PAYLOAD_JPEG:
    return 1;
    break;
  case UVCL_PAYLOAD_FB_RGB565:
    return 2;
    break;
  case UVCL_PAYLOAD_FB_BGR3:
    return 3;
    break;
  case UVCL_PAYLOAD_FB_GREY:
    return 1;
    break;
  case UVCL_PAYLOAD_FB_GREY_D3DFMT_L8:
    return 1;
    break;
  default:
    assert(0);
  }

  return DCMIPP_PIXEL_PACKER_FORMAT_YUV422_1;
}

static const char *uvcl_payload_to_name(int payload_type)
{
  switch (payload_type) {
  case UVCL_PAYLOAD_UNCOMPRESSED_YUY2:
    return "YUV2";
    break;
  case UVCL_PAYLOAD_FB_JPEG:
    return "JPEG_FB";
    break;
  case UVCL_PAYLOAD_JPEG:
    return "JPEG";
    break;
  case UVCL_PAYLOAD_FB_RGB565:
    return "RGB565";
    break;
  case UVCL_PAYLOAD_FB_BGR3:
    return "BGR3";
    break;
  case UVCL_PAYLOAD_FB_GREY:
    return "GREY";
    break;
  case UVCL_PAYLOAD_FB_GREY_D3DFMT_L8:
    return "GREY_L8";
    break;
  default:
    assert(0);
  }

  return "UNKNOWN";
}

static void app_main_pipe_vsync_event()
{
  BaseType_t xHigherPriorityTaskWoken = pdFALSE;
  int ret;

  ret = xSemaphoreGiveFromISR(isp_sem, &xHigherPriorityTaskWoken);
  if (ret == pdTRUE)
    portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
}

/* On return isp is no more updated when is_enabled is zero. So camera settings are frozen and camera can be stopped */
static void isp_set_enabled(int is_enabled)
{
  int ret;

  ret = xSemaphoreTake(isp_lock, portMAX_DELAY);
  assert(ret == pdTRUE);
  isp_is_enabled = is_enabled;
  ret = xSemaphoreGive(isp_lock);
  assert(ret == pdTRUE);
}

static void isp_thread_fct(void *arg)
{
  int ret;

  while (1) {
    ret = xSemaphoreTake(isp_sem, portMAX_DELAY);
    assert(ret == pdTRUE);

    ret = xSemaphoreTake(isp_lock, portMAX_DELAY);
    assert(ret == pdTRUE);
    if (isp_is_enabled) {
      CAM_IspUpdate();
#if APP_FULLRES_ENABLE
      if (fullres_is_active) {
        uint32_t signature = CAM_IspGetSignature();

        if (signature != fullres_isp_signature) {
          fullres_isp_signature = signature;
          fullres_isp_change_tick = HAL_GetTick();
        }
        fullres_isp_update_nb++;
      }
#endif
    }
    ret = xSemaphoreGive(isp_lock);
    assert(ret == pdTRUE);
  }
}

static void app_main_pipe_frame_event()
{
  BaseType_t xHigherPriorityTaskWoken = pdFALSE;
  SemaphoreHandle_t sem = capture_sem;
  int ret;

#if APP_FULLRES_ENABLE
  if (fullres_is_active) {
    /* A band of full resolution stream has been captured */
    CAM_BandFrameEventFromISR();
    sem = fullres_band_sem;
  }
#endif

  ret = xSemaphoreGiveFromISR(sem, &xHigherPriorityTaskWoken);
  if (ret == pdTRUE)
    portYIELD_FROM_ISR(xHigherPriorityTaskWoken);
}

static void capture_thread_fct(void *arg)
{
  struct buffer *current_buffer;
  struct buffer *next_buffer;
  int ret;

  while (1) {
    ret = xSemaphoreTake(capture_sem, portMAX_DELAY);
    assert(ret == pdTRUE);

    next_buffer = lp_pop(&capt_free_buffers, 0);
    if (next_buffer) {
      ret = HAL_DCMIPP_PIPE_SetMemoryAddress(CMW_CAMERA_GetDCMIPPHandle(), DCMIPP_PIPE1,
                                             DCMIPP_MEMORY_ADDRESS_0, (uint32_t) next_buffer->buffer);
      assert(ret == HAL_OK);
      current_buffer = lp_pop(&capt_capturing_buffers, 0);
      assert(current_buffer);
      lp_push(&capt_capturing_buffers, next_buffer);
      lp_push(&capt_ready_buffers, current_buffer);
    }
  }
}

static void app_uvc_streaming_active(struct uvcl_callbacks *cbs, UVCL_StreamConf_t stream)
{
  sr_set_streaming_active(&streaming_req, &stream);

  BSP_LED_On(LED_RED);
}

static void app_uvc_streaming_inactive(struct uvcl_callbacks *cbs)
{
  sr_set_streaming_inactive(&streaming_req);

  BSP_LED_Off(LED_RED);
}

static void app_uvc_frame_release(struct uvcl_callbacks *cbs, void *frame)
{
  struct buffer *buffer;

  buffer = lp_remove_buffer(&uvc_in_use_buffers, frame);
  assert(buffer);

#if APP_FULLRES_ENABLE
  if (buffer->is_jpeg == FULLRES_IS_JPEG) {
    lp_push(&fullres_free_buffers, buffer);
    return ;
  }
#endif

  if (buffer->is_jpeg)
    lp_push(&jpeg_free_buffers, buffer);
  else
    lp_push(&capt_free_buffers, buffer);
}

static void UVC_Init()
{
  const UVCL_StreamConf_t streams[] = IMG_STREAMS;
  UVCL_Conf_t uvcl_conf = { 0 };
  int ret;
  int i;

  for (i = 0; i < ARRAY_NB(streams); i++)
    uvcl_conf.streams[i] = streams[i];
  uvcl_conf.streams_nb = ARRAY_NB(streams);
  uvcl_conf.is_immediate_mode = 1;
  uvcl_cbs.streaming_active = app_uvc_streaming_active;
  uvcl_cbs.streaming_inactive = app_uvc_streaming_inactive;
  uvcl_cbs.frame_release = app_uvc_frame_release;
  ret = UVCL_Init(USB1_OTG_HS, &uvcl_conf, &uvcl_cbs);
  assert(ret == 0);
}

static void send_raw_frame(struct buffer *buffer)
{
  int ret;

  ret = lp_push(&uvc_in_use_buffers, buffer);
  assert(ret == 0);
  ret = UVCL_ShowFrame(buffer->buffer, buffer->len);
  if (ret) {
    buffer = lp_remove_buffer(&uvc_in_use_buffers, buffer->buffer);
    assert(buffer);
    lp_push(&capt_free_buffers, buffer);
  }
}

static void send_jpg_frame(struct buffer *buffer)
{
#ifndef DISABLE_JPEG
  struct buffer *jpeg_buffer;
  int ret;

  jpeg_buffer = lp_pop(&jpeg_free_buffers, 0);
  if (!jpeg_buffer) {
    ret = lp_push(&capt_free_buffers, buffer);
    assert(ret == 0);
    return ;
  }

  ret = JPG_Encode(jpeg_buffer->buffer, buffer->buffer, jpeg_buffer->size, buffer->len);
  assert(ret > 0);
  jpeg_buffer->len = ret;

  ret = lp_push(&capt_free_buffers, buffer);
  assert(ret == 0);
  ret = lp_push(&uvc_in_use_buffers, jpeg_buffer);
  assert(ret == 0);

  ret = UVCL_ShowFrame(jpeg_buffer->buffer, jpeg_buffer->len);
  if (ret) {
    jpeg_buffer = lp_remove_buffer(&uvc_in_use_buffers, jpeg_buffer->buffer);
    assert(jpeg_buffer);
    lp_push(&jpeg_free_buffers, jpeg_buffer);
  }
#else
  assert(0);
#endif
}

static void JPEG_Init(UVCL_StreamConf_t *stream)
{
#ifndef DISABLE_JPEG
  JPG_conf_t jpg_conf = { 0 };
  int ret;

  jpg_conf.width = stream->width;
  jpg_conf.height = stream->height;
  jpg_conf.fmt_src = JPG_SRC_YUV422;

  ret = JPG_Init(&jpg_conf);
  assert(ret == 0);
#else
  assert(0);
#endif
}

static void capture_init(UVCL_StreamConf_t *current, int is_jpeg)
{
  CAM_conf_t cam_conf = { 0 };
  struct buffer *buffer;
  int bpp;
  int ret;
  int i;

  if (is_jpeg)
    JPEG_Init(current);

  /* start camera pipeline */
   /* init */
  cam_conf.capture_width = current->width;
  cam_conf.capture_height = current->height;
  cam_conf.fps = current->fps;
  cam_conf.dcmipp_output_format = uvcl_payload_to_dcmipp_type(current->payload_type);
  cam_conf.is_rgb_swap = 0;
  CAM_Init(&cam_conf);

  bpp = uvcl_payload_to_bpp(current->payload_type);
  for (i = 0; i < CAPT_BUFFER_NB; i++)
    capture[i].len = current->width * current->height * bpp;
  buffer = lp_pop(&capt_free_buffers, 1);
  assert(buffer);
  ret = lp_push(&capt_capturing_buffers, buffer);
  assert(ret == 0);

  CAM_CapturePipe_Start(buffer->buffer, CMW_MODE_CONTINUOUS);
  isp_set_enabled(1);
}

static void capture_deinit(int is_jpeg)
{
  struct buffer *buffer;

  isp_set_enabled(0);
  CAM_Deinit();
  if (is_jpeg)
    JPG_Deinit();

  do {
    buffer = lp_pop(&capt_capturing_buffers, 0);
    if (buffer) {
      lp_push(&capt_free_buffers, buffer);
    }
  } while (buffer);

  do {
    buffer = lp_pop(&capt_ready_buffers, 0);
    if (buffer) {
      lp_push(&capt_free_buffers, buffer);
    }
  } while (buffer);
}

#if APP_FULLRES_ENABLE
static int fullres_is_stream(UVCL_StreamConf_t *stream)
{
  return stream->payload_type == UVCL_PAYLOAD_JPEG && stream->width == FULLRES_WIDTH &&
         stream->height == FULLRES_HEIGHT;
}

/* Power up AXISRAM3 to AXISRAM6 where compressed picture is stored */
static void fullres_ram_enable()
{
  RAMCFG_HandleTypeDef hramcfg = { 0 };

  __HAL_RCC_AXISRAM3_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM4_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM5_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM6_MEM_CLK_ENABLE();
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  hramcfg.Instance = RAMCFG_SRAM3_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance = RAMCFG_SRAM4_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance = RAMCFG_SRAM5_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
  hramcfg.Instance = RAMCFG_SRAM6_AXI;
  HAL_RAMCFG_EnableAXISRAM(&hramcfg);
}

/* Sensor line where starts the band that contains mcu_row */
static int fullres_band_first_line(int mcu_row)
{
  int first_line = (mcu_row / FULLRES_BAND_MCU_ROW_NB) * FULLRES_BAND_LINES;

  /* All bands have the same size so last one overlaps previous one when sensor height is not a multiple of
   * band height.
   */
  return MIN(first_line, FULLRES_HEIGHT - FULLRES_BAND_LINES);
}

/* Sensor line where starts the band that follows the one that contains mcu_row. Zero after last band */
static int fullres_next_band_first_line(int mcu_row)
{
  int next_mcu_row = (mcu_row / FULLRES_BAND_MCU_ROW_NB + 1) * FULLRES_BAND_MCU_ROW_NB;

  return next_mcu_row < FULLRES_MCU_ROW_NB ? fullres_band_first_line(next_mcu_row) : 0;
}

/* Select sensor line where next captured bands start. It is used by camera from next sensor frame */
static void fullres_set_cam_first_line(struct fullres_ctx *ctx, int first_line)
{
  if (ctx->cam_first_line == first_line)
    return ;

  CAM_BandSetFirstLine(first_line);
  ctx->cam_first_line = first_line;
  ctx->cam_first_line_tick = HAL_GetTick();
}

/* Capture sensor lines first_line to first_line + FULLRES_BAND_LINES - 1 in ctx->band. It takes one or two sensor
 * frames. return zero on success.
 */
static int fullres_capture_band(struct fullres_ctx *ctx, int first_line, uint32_t timeout_ms)
{
  int mismatch_nb = 0;
  int overrun_nb = 0;
  int error_nb = 0;
  uint32_t elapsed;
  int ret;

  /* Previous band is overwritten */
  ctx->band_first_line = -1;

  while (error_nb < FULLRES_BAND_ERROR_MAX && sr_is_valid(&streaming_req, ctx->stream)) {
    fullres_set_cam_first_line(ctx, first_line);
    /* Camera uses a new position from next sensor frame. Be sure one started since position was set */
    elapsed = HAL_GetTick() - ctx->cam_first_line_tick;
    if (elapsed <= FULLRES_FRAME_PERIOD_MS)
      HAL_Delay(FULLRES_FRAME_PERIOD_MS + 1 - elapsed);

    /* Flush event of a previous capture */
    xSemaphoreTake(fullres_band_sem, 0);
    ret = CAM_BandStart(ctx->band);
    if (ret == 0)
      ret = xSemaphoreTake(fullres_band_sem, pdMS_TO_TICKS(timeout_ms)) == pdTRUE ? 0 : -1;
    if (ret) {
      /* Capture can't be started or band is not received */
      CAM_BandAbort();
      error_nb++;
      continue;
    }

    if (CAM_BandHasError()) {
      /* Camera lost data (overrun). Recover and capture band again */
      CAM_BandAbort();
      if (!fullres_is_overrun_ignored) {
        if (overrun_nb++ < FULLRES_BAND_OVERRUN_MAX)
          continue;
        /* It always happens. It is better to use bands as they are than to have no picture */
        fullres_is_overrun_ignored = 1;
        printf("Full resolution: camera overruns are now ignored\n");
      }
    }

    if (fullres_is_band_checked && CAM_BandGetCapturedFirstLine() != first_line) {
      /* Camera reports that band was not captured at requested position. Capture again */
      if (++mismatch_nb < FULLRES_BAND_MISMATCH_MAX)
        continue;
      /* Position has been set several sensor frames ago so band is the expected one: position reported by camera
       * can't be trusted. No more use it.
       */
      fullres_is_band_checked = 0;
      printf("Full resolution: band position check is now disabled\n");
    }

    /* Band has been written by dcmipp. Be sure cpu does not read previous band from its data cache */
    SCB_InvalidateDCache_by_Addr(ctx->band, FULLRES_BAND_SIZE);
    ctx->band_first_line = first_line;

    return 0;
  }

  return -1;
}

/* JPG_GetData_t implementation. Give next row of MCUs to jpeg encoder. Band of the sensor that contains it is
 * captured first when it is not the one in memory.
 */
static int fullres_get_mcu_row(void *arg, uint8_t **p_data)
{
  struct fullres_ctx *ctx = arg;
  int first_line;
  int line;

  if (ctx->mcu_row >= FULLRES_MCU_ROW_NB)
    return 0;

  first_line = fullres_band_first_line(ctx->mcu_row);
  if (!ctx->is_aborted && first_line != ctx->band_first_line) {
    if (fullres_capture_band(ctx, first_line, FULLRES_BAND_TIMEOUT_MS))
      ctx->is_aborted = 1;
    else
      /* Next band is captured once this one is encoded. Set its position now so camera uses it by then */
      fullres_set_cam_first_line(ctx, fullres_next_band_first_line(ctx->mcu_row));
  }

  /* Once aborted, previous row is given again up to picture end so encoder terminates quickly. Picture is dropped
   * by caller.
   */
  if (!ctx->is_aborted) {
    line = ctx->mcu_row * 8 - first_line;
    CVT_FormatYuv422ToYuv422Jpeg(fullres_mcu_row, &ctx->band[line * FULLRES_LINE_SIZE], FULLRES_WIDTH, 8);
  }
  ctx->mcu_row++;
  *p_data = fullres_mcu_row;

  return FULLRES_MCU_ROW_SIZE;
}

/* Run auto exposure and white balance until camera settings are stable then freeze them. So all the bands of next
 * picture have the same exposure and colors. Also wait for the buffer where picture is stored.
 * Bands are captured meanwhile so isp is still updated. They start at first sensor line so last one is also the
 * first band of the picture.
 * return zero when picture can be captured.
 */
static int fullres_prepare_picture(struct fullres_ctx *ctx, struct buffer **jpeg_buffer)
{
  const uint32_t update_nb = fullres_isp_update_nb;
  const uint32_t start = HAL_GetTick();
  int is_settled;
  uint32_t now;

  while (sr_is_valid(&streaming_req, ctx->stream)) {
    isp_set_enabled(1);
    if (fullres_capture_band(ctx, 0, FULLRES_BAND_TIMEOUT_MS))
      break;
    isp_set_enabled(0);

    if (!*jpeg_buffer)
      *jpeg_buffer = lp_pop(&fullres_free_buffers, 0);

    /* isp is frozen so below values can't change while they are checked */
    now = HAL_GetTick();
    is_settled = fullres_isp_update_nb != update_nb && now - fullres_isp_change_tick >= FULLRES_ISP_STABLE_MS;
    if (*jpeg_buffer && (is_settled || now - start >= FULLRES_ISP_SETTLE_TIMEOUT_MS)) {
      /* Band in memory is first one of the picture. Camera can already move to second one */
      fullres_set_cam_first_line(ctx, fullres_next_band_first_line(0));
      return 0;
    }
  }
  isp_set_enabled(0);

  return -1;
}

/* uvcl sends one packet too much, and so reads after picture end, when picture length modulo packet payload length
 * is payload length minus one. Append null bytes to picture, they are ignored by jpeg decoders, so its length is
 * fine for all possible packet sizes (full speed and high speed with one to three transactions per micro frame).
 */
static int fullres_pad_picture(uint8_t *picture, int len)
{
  static const int payload_lens[] = { 1023 - 2, 1024 - 2, 2 * 1024 - 2, 3 * 1024 - 2 };
  int pad_nb = 0;
  int i = 0;

  while (i < ARRAY_NB(payload_lens) && pad_nb < FULLRES_JPEG_PAD_SIZE) {
    if (len % payload_lens[i] != payload_lens[i] - 1) {
      i++;
      continue;
    }
    picture[len++] = 0;
    pad_nb++;
    /* Check again all packet sizes with new length */
    i = 0;
  }

  return len;
}

static void fullres_send_picture(struct buffer *jpeg_buffer)
{
  int ret;

  ret = lp_push(&uvc_in_use_buffers, jpeg_buffer);
  assert(ret == 0);
  ret = UVCL_ShowFrame(jpeg_buffer->buffer, jpeg_buffer->len);
  if (ret) {
    jpeg_buffer = lp_remove_buffer(&uvc_in_use_buffers, jpeg_buffer->buffer);
    assert(jpeg_buffer);
    lp_push(&fullres_free_buffers, jpeg_buffer);
  }
}

static int fullres_cam_start(struct fullres_ctx *ctx)
{
  CAM_conf_t cam_conf = { 0 };

  cam_conf.capture_width = FULLRES_WIDTH;
  cam_conf.capture_height = FULLRES_BAND_LINES;
  cam_conf.fps = FULLRES_SENSOR_FPS;
  cam_conf.dcmipp_output_format = DCMIPP_PIXEL_PACKER_FORMAT_YUV422_1;
  cam_conf.is_rgb_swap = 0;
  CAM_BandInit(&cam_conf, FULLRES_HEIGHT);

  ctx->band_first_line = -1;
  ctx->cam_first_line = -1;
  fullres_isp_change_tick = HAL_GetTick();
  fullres_is_active = 1;

  /* Sensor and isp are started by first capture */
  return fullres_capture_band(ctx, 0, FULLRES_FIRST_BAND_TIMEOUT_MS);
}

static void fullres_cam_stop()
{
  isp_set_enabled(0);
  CAM_Deinit();
  fullres_is_active = 0;
}

/* Stream full resolution pictures until streaming is stopped by host */
static void fullres_run(struct streaming_ctx *current)
{
  struct buffer *band_buffers[CAPT_BUFFER_NB];
  struct buffer *jpeg_buffer = NULL;
  struct fullres_ctx ctx = { 0 };
  JPG_conf_t jpg_conf = { 0 };
  uint32_t picture_nb = 0;
  int restart_nb = 0;
  uint32_t start;
  int is_cam_ok;
  int ret;
  int len;
  int i;

  /* No frame is stored by this stream. Whole memory of capture buffers is used to capture bands */
  for (i = 0; i < CAPT_BUFFER_NB; i++) {
    band_buffers[i] = lp_pop(&capt_free_buffers, 1);
    assert(band_buffers[i]);
  }
  ctx.stream = current;
  ctx.band = (uint8_t *) capture_buffer;
  ctx.quality = FULLRES_JPEG_QUALITY;

  jpg_conf.width = FULLRES_WIDTH;
  jpg_conf.height = FULLRES_HEIGHT;
  jpg_conf.fmt_src = JPG_SRC_YUV422;
  jpg_conf.quality = ctx.quality;
  ret = JPG_Init(&jpg_conf);
  assert(ret == 0);

  is_cam_ok = fullres_cam_start(&ctx) == 0;
  start = HAL_GetTick();
  while (sr_is_valid(&streaming_req, current)) {
    if (!is_cam_ok) {
      /* Bands are not received */
      if (restart_nb++ >= FULLRES_CAM_RESTART_MAX) {
        printf("Full resolution: camera failure\n");
        while (sr_is_valid(&streaming_req, current))
          HAL_Delay(10);
        break;
      }
      printf("Full resolution: restart camera\n");
      fullres_cam_stop();
      is_cam_ok = fullres_cam_start(&ctx) == 0;
      continue;
    }

    if (fullres_prepare_picture(&ctx, &jpeg_buffer)) {
      is_cam_ok = 0;
      continue;
    }

    /* Capture and encode picture. Bands are captured by fullres_get_mcu_row() when encoder needs them */
    ctx.mcu_row = 0;
    ctx.is_aborted = 0;
    len = JPG_EncodeStream(jpeg_buffer->buffer, jpeg_buffer->size - FULLRES_JPEG_PAD_SIZE, fullres_get_mcu_row, &ctx,
                           FULLRES_ENCODE_TIMEOUT_MS);
    if (ctx.is_aborted) {
      /* Streaming stopped or band not received */
      is_cam_ok = 0;
      continue;
    }
    if (len == JPG_ERROR_OVERFLOW) {
      /* Picture does not fit in buffer. Decrease quality so next ones are smaller */
      if (ctx.quality > FULLRES_JPEG_QUALITY_MIN) {
        ctx.quality = MAX(ctx.quality - FULLRES_JPEG_QUALITY_STEP, FULLRES_JPEG_QUALITY_MIN);
        ret = JPG_SetQuality(ctx.quality);
        assert(ret == 0);
      }
      printf("Full resolution: picture is too big. Jpeg quality is now %d\n", ctx.quality);
      continue;
    }
    if (len <= 0) {
      printf("Full resolution: jpeg encoder failure\n");
      continue;
    }

    jpeg_buffer->len = fullres_pad_picture(jpeg_buffer->buffer, len);
    if (picture_nb++ % FULLRES_LOG_PERIOD == 0)
      printf("Full resolution: picture %lu | %d bytes | jpeg quality %d | %lu ms\n", (unsigned long)picture_nb,
             jpeg_buffer->len, ctx.quality, (unsigned long)(HAL_GetTick() - start));
    start = HAL_GetTick();
    fullres_send_picture(jpeg_buffer);
    jpeg_buffer = NULL;
    restart_nb = 0;
  }

  fullres_cam_stop();
  JPG_Deinit();
  if (jpeg_buffer)
    lp_push(&fullres_free_buffers, jpeg_buffer);
  for (i = 0; i < CAPT_BUFFER_NB; i++)
    lp_push(&capt_free_buffers, band_buffers[i]);
}
#endif

static void uvc_thread_fct(void *arg)
{
  struct streaming_ctx current = { 0 };
  struct buffer *buffer;
  int is_jpeg;

  while (1) {
    /* wait for stream request */
    while (!sr_is_streaming(&streaming_req, &current)) {
      HAL_Delay(1);
    }

    /* copy request */
    is_jpeg = current.stream.payload_type == UVCL_PAYLOAD_JPEG || current.stream.payload_type == UVCL_PAYLOAD_FB_JPEG;
    printf("Start streaming %s | %dx%d@%dfps\n", uvcl_payload_to_name(current.stream.payload_type), current.stream.width,
           current.stream.height, current.stream.fps);

#if APP_FULLRES_ENABLE
    if (fullres_is_stream(&current.stream)) {
      fullres_run(&current);
      printf("End streaming\n");
      continue;
    }
#endif

    capture_init(&current.stream, is_jpeg);
    /* looping until no more streaming */
    while (1) {
      do {
        buffer = lp_pop(&capt_ready_buffers, 0);
        if (!buffer)
          HAL_Delay(1);
      } while (!buffer && sr_is_valid(&streaming_req, &current));

      if (!buffer)
        break;

      if (is_jpeg)
        send_jpg_frame(buffer);
      else
        send_raw_frame(buffer);
    }

    printf("End streaming\n");
    capture_deinit(is_jpeg);
  }
}

static void LIST_Init()
{
  int ret;
  int i;

  ret = lp_init(&capt_free_buffers);
  assert(ret == 0);
  ret = lp_init(&capt_capturing_buffers);
  assert(ret == 0);
  ret = lp_init(&capt_ready_buffers);
  assert(ret == 0);
  ret = lp_init(&uvc_in_use_buffers);
  assert(ret == 0);
  ret = lp_init(&jpeg_free_buffers);
  assert(ret == 0);

  for (i = 0; i < CAPT_BUFFER_NB; i++) {
    capture[i].buffer = capture_buffer[i];
    capture[i].size = MAX_IMG_FRAME_SIZE;
    capture[i].is_jpeg = 0;
    ret = lp_push(&capt_free_buffers, &capture[i]);
    assert(ret == 0);
  }

#ifndef DISABLE_JPEG
  for (i = 0; i < JPEG_BUFFER_NB; i++) {
    jpeg[i].buffer = jpeg_buffer[i];
    jpeg[i].size = MAX_IMG_FRAME_SIZE;
    jpeg[i].is_jpeg = 1;
    ret = lp_push(&jpeg_free_buffers, &jpeg[i]);
    assert(ret == 0);
  }
#endif

#if APP_FULLRES_ENABLE
  ret = lp_init(&fullres_free_buffers);
  assert(ret == 0);
  fullres_jpeg.buffer = (uint8_t *) FULLRES_JPEG_BUFFER_ADDR;
  fullres_jpeg.size = FULLRES_JPEG_BUFFER_SIZE;
  fullres_jpeg.is_jpeg = FULLRES_IS_JPEG;
  ret = lp_push(&fullres_free_buffers, &fullres_jpeg);
  assert(ret == 0);
#endif
}

static void app_display_info_header()
{
  printf("========================================\n");
  printf("x-cube-n6-camera-capture v2.0.0 (%s)\n", APP_VERSION_STRING);
  printf("Build date & time: %s %s\n", __DATE__, __TIME__);
#if defined(__GNUC__)
  printf("Compiler: GCC %d.%d.%d\n", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(__ICCARM__)
  printf("Compiler: IAR EWARM %d.%d.%d\n", __VER__ / 1000000, (__VER__ / 1000) % 1000 ,__VER__ % 1000);
#else
  printf("Compiler: Unknown\n");
#endif
  printf("HAL: %lu.%lu.%lu\n", __STM32N6xx_HAL_VERSION_MAIN, __STM32N6xx_HAL_VERSION_SUB1, __STM32N6xx_HAL_VERSION_SUB2);
  printf("========================================\n");
}

void app_run()
{
  UBaseType_t capture_priority = FREERTOS_PRIORITY(3);
  UBaseType_t isp_priority = FREERTOS_PRIORITY(2);
  UBaseType_t uvc_priority = FREERTOS_PRIORITY(0);
  TaskHandle_t hdl;

  app_display_info_header();
  /* Enable DWT so DWT_CYCCNT works when debugger not attached */
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;

#if APP_FULLRES_ENABLE
  fullres_ram_enable();
  printf("Full resolution stream: %dx%d JPEG, %d bands of %d lines\n", FULLRES_WIDTH, FULLRES_HEIGHT,
         (FULLRES_HEIGHT + FULLRES_BAND_LINES - 1) / FULLRES_BAND_LINES, FULLRES_BAND_LINES);
#endif

  LIST_Init();
  sr_init(&streaming_req);

  /* UVC ss */
  UVC_Init();

  /* sems + mutex init */
  isp_sem = xSemaphoreCreateCountingStatic(1, 0, &isp_sem_buffer);
  assert(isp_sem);
  capture_sem = xSemaphoreCreateCountingStatic(1, 0, &capture_sem_buffer);
  assert(capture_sem);
  isp_lock = xSemaphoreCreateMutexStatic(&isp_lock_buffer);
  assert(isp_lock);
#if APP_FULLRES_ENABLE
  fullres_band_sem = xSemaphoreCreateCountingStatic(1, 0, &fullres_band_sem_buffer);
  assert(fullres_band_sem);
#endif

  /* threads init */
  hdl = xTaskCreateStatic(uvc_thread_fct, "uvc", configMINIMAL_STACK_SIZE * 2, NULL, uvc_priority, uvc_thread_stack,
                          &uvc_thread);
  assert(hdl != NULL);
  hdl = xTaskCreateStatic(isp_thread_fct, "isp", configMINIMAL_STACK_SIZE * 2, NULL, isp_priority, isp_thread_stack,
                          &isp_thread);
  assert(hdl != NULL);
  hdl = xTaskCreateStatic(capture_thread_fct, "capture", configMINIMAL_STACK_SIZE, NULL, capture_priority, capture_thread_stack,
                          &capture_thread);
  assert(hdl != NULL);

  BSP_LED_On(LED_GREEN);
}

int CMW_CAMERA_PIPE_FrameEventCallback(uint32_t pipe)
{
  if (pipe == DCMIPP_PIPE1)
    app_main_pipe_frame_event();

  return HAL_OK;
}

int CMW_CAMERA_PIPE_VsyncEventCallback(uint32_t pipe)
{
  if (pipe == DCMIPP_PIPE1)
    app_main_pipe_vsync_event();

  return HAL_OK;
}
