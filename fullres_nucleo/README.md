# Full sensor resolution (2592x1944) on NUCLEO-N657X0-Q + B-CAMS-IMX

Changes for `x-cube-n6-camera-capture` (v2.0.x). Six files, same names and folders as in the project:

    Inc/app_config.h   Inc/app_cam.h   Inc/app_jpg.h
    Src/app.c          Src/app_cam.c   Src/app_jpg.c

No linker script, makefile, project or library change.

## Install

1. Copy `Inc` and `Src` over the ones of your `x-cube-n6-camera-capture` folder (keep a backup or use git).
2. Rebuild the `STM32CubeIDE/NUCLEO-N657X0-Q` project (or `make BOARD=NUCLEO-N657X0-Q`) and load it as before.

## What you get

The USB camera keeps its five YUY2 streams (224x224 to 800x480 at 30 fps) and has one more:

    MJPEG 2592x1944, about 2 pictures per second

Select it in your webcam application, or with OpenCV:

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2592)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1944)

## Why it is not just a bigger number in app_config.h

A 2592x1944 frame is 10 MB in YUV422 (5 MB even in 8-bit grey). The Nucleo board has no external RAM, only the
4 MB inside the STM32N6, of which the stock application gives 1.5 MB to frames. That is exactly why it stops at
800x480 (2 x 768 KB). A full resolution frame can't be stored, whatever the settings.

## How it works

* The sensor always runs at full resolution. DCMIPP captures it at scale 1 (crop only, no decimation, downsize
  bypassed) by bands of 2592x296 pixels, one band per sensor frame, into the 1.5 MB of the capture buffers.
* Each band is immediately converted and pushed to the hardware JPEG encoder (4:2:2). The encoder is fed row of
  MCUs by row of MCUs, so the source picture never has to exist in memory.
* Only the compressed picture is stored, in AXISRAM3..6 (0x34200000, 4 x 448 KB) which the stock application
  does not use. app.c powers this RAM up at start.
* 7 bands make a picture: lines 0, 296, 592, 888, 1184, 1480 and 1648 (the last one overlaps to end on line 1943).
* Auto exposure / white balance run between pictures and are frozen while the bands of a picture are captured,
  so all bands have the same exposure and colors. A picture is only started once these settings are stable.

## Limits

* A picture is built from about 14 sensor frames (0.5 s): the board and the camera must not move meanwhile, else
  the bands do not line up. Fine for a board on a fixture, not for moving objects.
* Light must not flicker (use DC powered LED light): the bands are not exposed at the same instant.
* JPEG, not raw pixels. Quality is 90 by default.
* The uncompressed streams are still limited to 800x480 by the RAM.
* The full resolution stream needs the IMX335 (the stream size must be the sensor size).

## Settings (Inc/app_config.h)

| define | default | |
|---|---|---|
| `APP_FULLRES_ENABLE` | 1 on Nucleo, 0 on DK | set to 0 to get the stock application |
| `FULLRES_JPEG_QUALITY` | 90 | 1..100. Lowered by steps of 10 when a picture does not fit in the buffer |
| `FULLRES_JPEG_QUALITY_MIN` | 50 | |
| `FULLRES_UVC_FPS` | 2 | rate announced to the host |
| `FULLRES_SENSOR_FPS` | 30 | 10, 15, 20, 25 or 30 |
| `FULLRES_JPEG_BUFFER_ADDR` / `_SIZE` | 0x34200000 / 1792 KB | AXISRAM3..6 |

## Console messages (ST-Link virtual COM port, 115200)

    Full resolution stream: 2592x1944 JPEG, 7 bands of 296 lines        at boot
    Full resolution: picture 17 | <bytes> bytes | jpeg quality 90 | <ms> ms  every 16 pictures (size, time per picture)
    Full resolution: picture is too big. Jpeg quality is now 80         compressed picture bigger than the buffer
    Full resolution: camera overruns are now ignored                    DCMIPP reported lost data on every capture
    Full resolution: band position check is now disabled                DCMIPP crop status can't be used on this chip
    Full resolution: restart camera / camera failure                    no band received from the sensor

The last four should not appear in normal use; each one names the part that needs attention.

## Verification status

* Built and linked for NUCLEO-N657X0-Q with the GCC 14.3.1 of STM32CubeIDE, with the flags and linker script of
  the CubeIDE project, no warning. RAM use: frame memory unchanged (1500 of 1536 KB), application region 81 % of
  447 KB. The Discovery kit configuration of the three C files still compiles (feature disabled there).
* The USB descriptors built by the uvcl library for the six streams: 354 bytes of 512.
* The real app.c / app_cam.c / app_jpg.c / app_cvt.c have been run on a PC against a simulated sensor, DCMIPP,
  ISP, JPEG codec and USB host: pictures rebuilt from bands are identical to the ones ST's full frame converter
  gives, exposure is constant inside a picture, and stopping the stream at any time gives back all buffers.
* NOT run on a board. Things only the hardware can tell: real picture rate, JPEG size of your scenes at quality
  90, and whether DCMIPP reports overruns when it writes 2592 pixel wide lines at full sensor speed.
