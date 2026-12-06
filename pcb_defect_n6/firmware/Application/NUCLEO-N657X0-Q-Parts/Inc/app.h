/*
 * Shared declarations of the PCB defect tile-map detector with component boxes.
 *
 * Tasks and how they talk to each other:
 *
 *   DCMIPP interrupt --(binary semaphore)--------> camera task     exposure / white balance update
 *   DCMIPP interrupt --(task notification)-------> inference task  newest complete frame -> NPU:
 *                                                                  tile map, then component detector
 *   inference task   --(mailbox queue, length 1)-> display task    tiles and boxes -> overlay
 *   inference task   --(mutex-protected record)--> monitor task    statistics -> console
 *   USART interrupt  --(queue of characters)-----> console task    view commands -> camera task,
 *                                                                  component display mode
 *   software timer   ----------------------------> heartbeat LED
 *   event group      start-up synchronisation and "defect present" state
 */

#ifndef APP_H
#define APP_H

#include <stdbool.h>
#include <stdint.h>

#include "FreeRTOS.h"
#include "event_groups.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"
#include "timers.h"

#include "app_config.h"
#include "components_postprocess.h"
#include "stai_network.h"

/* Tile map geometry, taken from the compiled network */
#define TILEMAP_INPUT_SIZE          STAI_NETWORK_IN_1_WIDTH
#define TILEMAP_INPUT_BYTES         STAI_NETWORK_IN_1_SIZE_BYTES
#define TILEMAP_GRID                STAI_NETWORK_OUT_1_WIDTH
#define TILEMAP_TILES               (TILEMAP_GRID * TILEMAP_GRID)
#define TILEMAP_CLASSES             STAI_NETWORK_OUT_1_CHANNEL
#define TILEMAP_NO_CLASS            0xFFU

/* Bits of the application event group */
#define APP_EVENT_DISPLAY_READY     (1U << 0)
#define APP_EVENT_NETWORK_READY     (1U << 1)
#define APP_EVENT_CAMERA_RUNNING    (1U << 2)
#define APP_EVENT_DEFECT_PRESENT    (1U << 3)
#define APP_EVENT_ALL_READY         (APP_EVENT_DISPLAY_READY | APP_EVENT_NETWORK_READY | APP_EVENT_CAMERA_RUNNING)

/* One frame of the network pipe of the camera */
typedef struct
{
  uint8_t *pixels;       /* RGB888, TILEMAP_INPUT_SIZE x TILEMAP_INPUT_SIZE */
  uint32_t sequence;     /* number of the frame, counts every frame the camera delivered */
  uint32_t end_time_us;  /* App_Micros() when the last line of the frame was received */
} CameraFrame_t;

/* The part of the sensor that is analysed and shown: a square window */
typedef struct
{
  uint16_t zoom_percent;       /* 100 = the largest square of the sensor */
  uint16_t centre_x_permille;  /* centre of the window, in thousandths of the sensor width */
  uint16_t centre_y_permille;  /* ... and height */
} CameraView_t;

/* A group of connected tiles flagged with the same class */
typedef struct
{
  uint8_t class_index;
  uint8_t score_percent; /* highest score in the group */
  uint8_t x0;            /* bounding rectangle in tiles, inclusive */
  uint8_t y0;
  uint8_t x1;
  uint8_t y1;
  uint16_t tiles;
} TileGroup_t;

/* Result of one inference, as passed from the inference task to the display and monitor tasks */
typedef struct
{
  uint32_t frame_sequence;                /* camera frame that was analysed */
  uint32_t skipped_frames;                /* camera frames that were not analysed since the previous result */
  uint32_t copy_us;                       /* frame hand-over into the network input */
  uint32_t inference_us;                  /* network pass (NPU) */
  uint32_t postprocess_us;                /* tile filter, thresholds, grouping */
  uint32_t latency_us;                    /* end of the camera frame -> result available */
  uint32_t period_us;                     /* time since the previous result */
  uint16_t group_count;
  uint16_t flagged_tiles;
  TileGroup_t groups[TILEMAP_MAX_GROUPS];
  uint8_t tile_class[TILEMAP_TILES];      /* class shown for each tile, or TILEMAP_NO_CLASS */

  /* Component detector; all zero when it did not run for this result */
  bool components_valid;                  /* the component detector ran */
  uint8_t components_mode;                /* ComponentsMode_t at the time of the pass */
  uint16_t component_count;
  uint16_t component_candidates;          /* cells that passed their class threshold */
  uint32_t components_copy_us;            /* frame hand-over into the input of the component network */
  uint32_t components_inference_us;       /* network pass (NPU) */
  uint32_t components_postprocess_us;     /* thresholds, boxes, suppression of double boxes */
  ComponentBox_t components[COMPONENTS_MAX_BOXES];

  /* Focus aid (key f) */
  bool focus_valid;                       /* the sharpness of this frame was measured */
  uint32_t focus;                         /* larger = sharper; only comparable for one scene and view */
} DetectionResult_t;

/* What the component detector does and shows; the key c steps through these */
typedef enum
{
  COMPONENTS_OFF = 0,
  COMPONENTS_SHOW_NAMES,
  COMPONENTS_SHOW_BOXES,
  COMPONENTS_MODE_COUNT
} ComponentsMode_t;

/* ---------------------------------------------------------------- app.c */
extern EventGroupHandle_t app_events;
extern QueueHandle_t app_result_mailbox;
extern const char *const app_class_names[TILEMAP_CLASSES];

void App_Start(void);
void App_Log(const char *format, ...) __attribute__((format(printf, 1, 2)));
uint32_t App_Micros(void);
void App_PublishResult(const DetectionResult_t *result);
void App_GetLatestResult(DetectionResult_t *result);

/* ---------------------------------------------------------------- app_camera.c */
void Camera_Init(void);
void Camera_Start(uint8_t *preview_buffer);
void Camera_SetFrameListener(TaskHandle_t task);
void Camera_GetLatestFrame(CameraFrame_t *frame);
void Camera_RequestView(const CameraView_t *view);
uint32_t Camera_GetView(CameraView_t *view);
uint32_t Camera_MaxZoomPercent(void);
uint32_t Camera_FrameCount(void);
uint32_t Camera_ErrorCount(void);

/* ---------------------------------------------------------------- app_inference.c */
void Inference_Init(void);
TaskHandle_t Inference_CreateTask(void);
void Inference_GrabFrame(uint8_t *destination, CameraFrame_t *frame);
uint32_t Inference_Crc32(const uint8_t *data, uint32_t bytes);
bool Inference_FocusAid(void);
void Inference_SetFocusAid(bool on);

/* ---------------------------------------------------------------- app_components.c */
extern const char *const components_class_names[];
extern const char *const components_short_names[];

void Components_Init(void);
bool Components_Available(void);
ComponentsMode_t Components_GetMode(void);
void Components_SetMode(ComponentsMode_t mode);
void Components_Run(DetectionResult_t *result, uint32_t view);
void Components_Skip(DetectionResult_t *result);
int32_t Components_Sensitivity(void);
int32_t Components_AdjustSensitivity(int32_t change);

/* ---------------------------------------------------------------- app_console.c */
void Console_Start(void);

/* ---------------------------------------------------------------- app_display.c */
void Display_Init(void);
uint8_t *Display_PreviewBuffer(void);
void Display_CreateTask(void);

#endif /* APP_H */
