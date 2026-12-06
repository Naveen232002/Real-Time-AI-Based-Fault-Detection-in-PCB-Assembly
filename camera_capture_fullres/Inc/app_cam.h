 /**
 ******************************************************************************
 * @file    app_cam.h
 * @author  GPM Application Team
 *
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2023 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */
#ifndef APP_CAM
#define APP_CAM

#include <stdint.h>

typedef struct {
  int capture_width;
  int capture_height;
  int fps;
  int dcmipp_output_format;
  int is_rgb_swap;
} CAM_conf_t;

void CAM_Init(CAM_conf_t *conf);
void CAM_CapturePipe_Start(uint8_t *capture_pipe_dst, uint32_t cam_mode);
void CAM_IspUpdate(void);
void CAM_Deinit(void);

/* Band capture: sensor is captured at scale 1 by bands of conf->capture_width x conf->capture_height pixels. A band
 * is captured in one sensor frame. It allows to get the full sensor resolution without storing a full frame.
 */
/* Same as CAM_Init() for band capture. conf->capture_width x frame_height must be the sensor resolution */
void CAM_BandInit(CAM_conf_t *conf, int frame_height);
/* Select sensor line where next captured bands start */
void CAM_BandSetFirstLine(int first_line);
/* Start capture of one band. CMW_CAMERA_PIPE_FrameEventCallback() is called when done. return zero on success */
int CAM_BandStart(uint8_t *band_dst);
/* Cancel on going capture and recover from capture error */
void CAM_BandAbort(void);
/* Must be called by CMW_CAMERA_PIPE_FrameEventCallback() when a band has been captured */
void CAM_BandFrameEventFromISR(void);
/* Sensor line where last captured band starts */
int CAM_BandGetCapturedFirstLine(void);
/* Not zero when data were lost (overrun) since CAM_BandStart() */
int CAM_BandHasError(void);
/* Value that changes when exposure, gain or color settings are modified by CAM_IspUpdate() */
uint32_t CAM_IspGetSignature(void);

#endif
