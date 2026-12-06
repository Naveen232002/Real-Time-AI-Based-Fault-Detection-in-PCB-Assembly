/**
 ******************************************************************************
 * @file    app_config.h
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
#ifndef APP_CONFIG
#define APP_CONFIG

/* Full resolution stream of the sensor (2592x1944 for IMX335 of B-CAMS-IMX).
 *
 * NUCLEO-N657X0-Q has no external ram: a full resolution frame (10MB in YUV422) can't be stored in
 * its 4MB of internal ram. So the sensor is captured band by band at scale 1 (one band per sensor
 * frame) and each band is compressed on the fly by the hardware jpeg encoder. Only the compressed
 * picture is stored. This stream is exposed as MJPEG in IMG_STREAMS.
 *
 * As a picture is made of several sensor frames, the scene must not move while it is captured.
 */
#ifndef APP_FULLRES_ENABLE
#ifdef STM32N6570_NUCLEO_REV
#define APP_FULLRES_ENABLE 1
#else
#define APP_FULLRES_ENABLE 0
#endif
#endif

#if APP_FULLRES_ENABLE
/* Stream resolution. It must be the native resolution of the sensor */
#define FULLRES_WIDTH 2592
#define FULLRES_HEIGHT 1944
/* Frame rate announced to usb host. Real one depends on the scene and is around 2 pictures per second */
#define FULLRES_UVC_FPS 2
/* Sensor frame rate. Each band of the picture needs one or two sensor frames */
#define FULLRES_SENSOR_FPS 30
/* Jpeg quality (1 to 100). It is automatically decreased down to FULLRES_JPEG_QUALITY_MIN when a compressed
 * picture does not fit in FULLRES_JPEG_BUFFER_SIZE bytes.
 */
#define FULLRES_JPEG_QUALITY 90
#define FULLRES_JPEG_QUALITY_MIN 50
/* Compressed picture is stored in AXISRAM3 to AXISRAM6 (4 x 448KB). This memory is not used by the linker
 * scripts of this application. It is powered up by app.c.
 */
#ifndef FULLRES_JPEG_BUFFER_ADDR
#define FULLRES_JPEG_BUFFER_ADDR 0x34200000UL
#define FULLRES_JPEG_BUFFER_SIZE (4 * 448 * 1024)
#endif
#endif

/* ifndef so you can change below without code modification */
#ifndef IMG_STREAMS
#ifdef STM32N6570_DK_REV
#define IMG_STREAMS {{UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 224, 224, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 256, 256, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 480, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 640, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 800, 480, 30}};
#define MAX_IMG_FRAME_SIZE (800 * 480 * 2)
#else
#if APP_FULLRES_ENABLE
#define IMG_STREAMS {{UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 224, 224, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 256, 256, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 480, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 640, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 800, 480, 30}, \
                     {UVCL_PAYLOAD_JPEG, FULLRES_WIDTH, FULLRES_HEIGHT, FULLRES_UVC_FPS, FULLRES_JPEG_BUFFER_SIZE}};
#else
#define IMG_STREAMS {{UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 224, 224, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 256, 256, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 480, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 640, 480, 30}, \
                     {UVCL_PAYLOAD_UNCOMPRESSED_YUY2, 800, 480, 30}};
#endif
/* Size of a capture buffer. Internal ram can't store bigger uncompressed frames. Full resolution stream uses
 * the capture buffers as a single area to capture a band of the sensor.
 */
#define MAX_IMG_FRAME_SIZE (800 * 480 * 2)
#endif
#else
#ifndef MAX_IMG_FRAME_SIZE
#error MAX_IMG_FRAME_SIZE must be define
#endif
#endif

#endif
