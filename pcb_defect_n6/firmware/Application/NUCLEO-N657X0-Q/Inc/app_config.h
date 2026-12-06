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

/*
 * Configuration for the PCB solder defect detector
 * https://huggingface.co/ParsaVictor/pcb-solder-defect-detection-yolo26 (YOLO26m, 9 classes),
 * exported at 256x256, quantised to int8 and compiled for the Neural-ART with ST Edge AI.
 * The model files in Model/NUCLEO-N657X0-Q are produced by pcb_defect_n6/tools/generate_n6_model.ps1.
 */

#ifndef APP_CONFIG
#define APP_CONFIG

#include "arm_math.h"

#define USE_DCACHE

/*Defines: CMW_MIRRORFLIP_NONE; CMW_MIRRORFLIP_FLIP; CMW_MIRRORFLIP_MIRROR; CMW_MIRRORFLIP_FLIP_MIRROR;*/
#define CAMERA_FLIP CMW_MIRRORFLIP_NONE

#define ASPECT_RATIO_CROP       (1) /* Crop both pipes to nn input aspect ratio; Original aspect ratio kept */
#define ASPECT_RATIO_FIT        (2) /* Resize both pipe to NN input aspect ratio; Original aspect ratio not kept */
#define ASPECT_RATIO_FULLSCREEN (3) /* Resize camera image to NN input size and display a maximized image. See Doc/Build-Options.md#aspect-ratio-mode */
/* The detector was trained on undistorted square images: keep the aspect ratio (centre square of the sensor). */
#define ASPECT_RATIO_MODE ASPECT_RATIO_CROP

/*
 * Digital zoom, in percent, applied to the network and to the preview (ASPECT_RATIO_CROP only).
 * 100 = the whole centre square of the sensor (1944x1944 pixels of the IMX335) scaled to the 256x256
 * network input. 300 = the centre 648x648 pixels, and so on up to 759 (256 sensor pixels, no scaling).
 * With the lens of the B-CAMS-IMX (3.24 mm, 2 um pixels) the side of the square seen by the network is
 *     1.2 x distance x 100 / CAMERA_ZOOM_PERCENT        (300 % at 10 cm: 4 cm x 4 cm of board)
 * The network was trained on close-up views in which a solder joint or a small component spans
 * roughly 5 to 15 % of the picture width; smaller defects are missed. Refocus the lens for close work.
 */
#define CAMERA_ZOOM_PERCENT (300)

/* Model Related Info */
#define POSTPROCESS_TYPE POSTPROCESS_OD_YOLO_V8_UF

#define COLOR_BGR (0)
#define COLOR_RGB (1)
#define COLOR_MODE COLOR_RGB

/* Classes, in the order of the model. The short names are what is drawn on the preview. */
#define NB_CLASSES 9
#define CLASSES_TABLE const char* classes_table[NB_CLASSES] = {\
"insufficient", "excess", "bridge", "void", "missing", "shifted", "burn", "damage", "oxidation"}
/* insufficient_solder, excess_solder, solder_bridge, solder_void, missing_component,
 * shifted_component, burn, physical_damage, oxidation */

/* I/O configuration: output tensor (1, 4 + classes, boxes) = (1, 13, 1344) float32 for a 256x256 input */
#define AI_OD_YOLOV8_PP_NB_CLASSES        (NB_CLASSES)
#define AI_OD_YOLOV8_PP_TOTAL_BOXES       (1344)

/* --------  Tuning below can be modified by the application --------- */
/*
 * Minimum confidence per class. The values maximise F1 for the compiled 256x256 int8 network on the
 * test split of the training dataset (pcb_defect_n6/tools/tune_thresholds.py). Raise a value to get
 * fewer false alarms for that class, lower it to miss fewer defects. The dataset has no oxidation
 * example outside the training split, so that class uses the value found for all classes together.
 */
#define CLASS_CONF_THRESHOLDS {\
  0.37f, /* insufficient_solder */ \
  0.32f, /* excess_solder */ \
  0.45f, /* solder_bridge */ \
  0.28f, /* solder_void */ \
  0.46f, /* missing_component */ \
  0.26f, /* shifted_component */ \
  0.30f, /* burn */ \
  0.26f, /* physical_damage */ \
  0.37f  /* oxidation */ }
/* Threshold of the generic post-processing: the lowest of the per-class values above */
#define AI_OD_YOLOV8_PP_CONF_THRESHOLD    (0.26f)
#define AI_OD_YOLOV8_PP_IOU_THRESHOLD     (0.5f)
#define AI_OD_YOLOV8_PP_MAX_BOXES_LIMIT   (20)  /* per class */

/* Print every detection on the ST-LINK virtual COM port (115200 baud, 8N1) */
#define LOG_DETECTIONS (1)

/* Display */
#define WELCOME_MSG_1         "PCB solder defects"
#define WELCOME_MSG_2         ((char *[2]) {"YOLO26m 256x256 int8", "weights in external flash"})

#endif
