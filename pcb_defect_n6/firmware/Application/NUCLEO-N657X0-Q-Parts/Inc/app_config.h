/*
 * Settings of the PCB defect tile-map detector with component boxes (NUCLEO-N657X0-Q + B-CAMS-IMX,
 * FreeRTOS).
 *
 * Two networks look at the same square view of the board, one after the other:
 *   - the tile map gives, for every 16 x 16 pixel tile of the 384 x 384 picture, one score per defect
 *     class (24 x 24 tiles x 9 classes), exactly as in Application/NUCLEO-N657X0-Q-TileMap;
 *   - the component detector gives a box and a name for every component it recognises.
 */

#ifndef APP_CONFIG_H
#define APP_CONFIG_H

#define USE_DCACHE

/* ---------------------------------------------------------------- camera */
/* CMW_MIRRORFLIP_NONE, CMW_MIRRORFLIP_FLIP, CMW_MIRRORFLIP_MIRROR or CMW_MIRRORFLIP_FLIP_MIRROR */
#define CAMERA_FLIP                 CMW_MIRRORFLIP_NONE
#define CAMERA_FPS                  30

/*
 * View at start-up: digital zoom in percent and centre of the window. 100 = the largest square of
 * the sensor (1944 x 1944 pixels of the IMX335) scaled down to the network input; 200 = a window
 * of 972 x 972 pixels, and so on up to 506 (384 sensor pixels, no scaling). With the lens of the
 * B-CAMS-IMX the side of the square that is analysed is about
 *     1.2 x distance x 100 / zoom      (100 % at 13 cm: 15.6 cm x 15.6 cm of board)
 * and one tile covers 1/24 of that side. The view can be changed while the application runs with
 * single keys on the console (see app_console.c): + - zoom, w a s d move, 1..9 sections, 0 whole view.
 */
#define CAMERA_ZOOM_PERCENT         100
#define CAMERA_CENTRE_X_PERMILLE    500
#define CAMERA_CENTRE_Y_PERMILLE    500

/* Zoom of the nine sections selected with the keys 1..9 (3 x 3 sections of the largest square) */
#define CAMERA_SECTION_ZOOM_PERCENT 300

/* ---------------------------------------------------------------- preview (USB video class) */
/* Square preview sent to the PC, in pixels: 12 pixels per tile. Must be a multiple of 16. */
#define DISPLAY_SIZE                288

/* ---------------------------------------------------------------- detection */
/*
 * Temporal filter of the tile scores: each new map is blended with the previous ones,
 *     filtered += (new - filtered) / 2^TILEMAP_FILTER_SHIFT
 * 0 switches the filter off, 1 averages over about two frames, 2 over about four. A defect has to
 * persist for a few frames to be reported, which removes single-frame flicker caused by sensor noise.
 */
#define TILEMAP_FILTER_SHIFT        1

/* Most groups of connected flagged tiles reported per frame */
#define TILEMAP_MAX_GROUPS          24

/* ---------------------------------------------------------------- component boxes */
/*
 * What is shown at start-up; the key c steps through the three settings while the application runs:
 *   COMPONENTS_SHOW_NAMES   a box around every recognised component with its name above it
 *   COMPONENTS_SHOW_BOXES   boxes in the colour of the class, no names
 *   COMPONENTS_OFF          the component detector does not run; the tile map then analyses every
 *                           camera frame as in the tile-map-only application
 */
#define COMPONENTS_MODE_AT_START    COMPONENTS_SHOW_NAMES

/* Most boxes reported per frame */
#define COMPONENTS_MAX_BOXES        200

/* Temporal filter of the class scores of every cell, as TILEMAP_FILTER_SHIFT: keeps boxes of
 * components whose score is close to the threshold from flickering. 0 switches it off. */
#define COMPONENTS_FILTER_SHIFT     1

/* Two boxes that overlap by more than this (intersection over union, in percent) are taken for the
 * same component; the one with the lower score is dropped */
#define COMPONENTS_OVERLAP_PERCENT  50

/* ---------------------------------------------------------------- tasks */
/* FreeRTOS priorities: a larger number is a higher priority (configMAX_PRIORITIES is 56).
 * The display library creates two more tasks: "irq" (USB, priority 28) and "ud" (screen
 * composition, priority 18). */
#define TASK_PRIORITY_CAMERA        30  /* exposure and white balance update, once per frame */
#define TASK_PRIORITY_INFERENCE     26  /* frame hand-over, NPU inference, tile post-processing */
#define TASK_PRIORITY_DISPLAY       16  /* overlay drawing */
#define TASK_PRIORITY_CONSOLE       6   /* key commands from the console */
#define TASK_PRIORITY_MONITOR       4   /* console report, statistics */
#define TASK_PRIORITY_INIT          8   /* start-up sequence, deletes itself */

/* Stack sizes in words (4 bytes) */
#define TASK_STACK_CAMERA           2048
#define TASK_STACK_INFERENCE        2048
#define TASK_STACK_DISPLAY          2048
#define TASK_STACK_MONITOR          2048
#define TASK_STACK_CONSOLE          1024
#define TASK_STACK_INIT             2048

/* Console report period and number of reports between two task tables */
#define MONITOR_PERIOD_MS           1000
#define MONITOR_TASK_TABLE_EVERY    10

#endif /* APP_CONFIG_H */
