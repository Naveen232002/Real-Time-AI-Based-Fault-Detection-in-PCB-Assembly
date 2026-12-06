/*
 * Camera: sensor and ISP set-up, the two DCMIPP pipes, the view window and the hand-over of frames.
 *
 *   pipe 1 (preview)  DISPLAY_SIZE x DISPLAY_SIZE, RGB565, written continuously into the preview
 *                     layer of the display
 *   pipe 2 (network)  TILEMAP_INPUT_SIZE x TILEMAP_INPUT_SIZE, RGB888, written continuously and
 *                     alternately into two buffers (double-buffer mode of the DCMIPP)
 *
 * Both pipes look at the same square window of the sensor (the "view"): the DCMIPP crops it out of
 * the full-resolution picture and scales it down. The window can be moved and resized while the
 * camera runs; the new crop and scaling values are written right after a start of frame and take
 * effect together at the next one. Exposure and white balance are measured on the same window, so
 * that a zoomed view is exposed for what it shows and not for the middle of the sensor.
 *
 * The capture never waits for the network: while the NPU works on frame n, the camera is already
 * delivering frame n+1 into the other buffer. At the end of every frame the interrupt handler
 * records which buffer holds the newest complete picture and notifies the inference task, which
 * takes a private copy (about 1.4 ms) when it is ready for a new picture. A buffer is only
 * overwritten one full frame period after its picture became the newest, so the copy cannot tear.
 *
 * The camera task runs the exposure and white balance algorithms of the ISP library once per
 * frame and applies view changes.
 */

#include <assert.h>
#include <stdio.h>

#include "app.h"
#include "cmw_camera.h"
#include "cmw_io.h"
#include "main.h"
#include "stm32n6xx_nucleo_bus.h"

/* Leave the driver use the default resolution of the sensor */
#define CAMERA_WIDTH  0
#define CAMERA_HEIGHT 0

#define TRACE_LENGTH  8
#define CAMERA_START_ATTEMPTS 4   /* then the application goes on with the test picture */
#define MIN(a, b)     (((a) < (b)) ? (a) : (b))
#define MAX(a, b)     (((a) > (b)) ? (a) : (b))

/* The DCMIPP writes lines whose length in bytes is a multiple of 16 */
_Static_assert((TILEMAP_INPUT_SIZE * STAI_NETWORK_IN_1_CHANNEL) % 16 == 0, "network input width needs a line crop");
_Static_assert((DISPLAY_SIZE * 2) % 16 == 0, "DISPLAY_SIZE must be a multiple of 8");
_Static_assert(TILEMAP_INPUT_BYTES % 32 == 0, "capture buffers must be a multiple of the cache line");

/* The two buffers of the network pipe. The second one lives in the unused part of the NPU RAMs. */
__attribute__((aligned(32)))
static uint8_t capture_buffer_a[TILEMAP_INPUT_BYTES];
__attribute__((aligned(32), section(".npuram_buffers")))
static uint8_t capture_buffer_b[TILEMAP_INPUT_BYTES];

static CameraFrame_t latest_frame;          /* written by the frame interrupt */
static TaskHandle_t frame_listener;         /* task notified at the end of every network frame */
static volatile uint32_t error_count;
static volatile uint32_t trace_count;
static uint8_t trace_buffer[TRACE_LENGTH];  /* which buffer the first frames went to */

static CMW_CameraInit_t camera_conf;        /* sensor resolution, filled in by the driver */
static CameraView_t current_view = {CAMERA_ZOOM_PERCENT, CAMERA_CENTRE_X_PERMILLE, CAMERA_CENTRE_Y_PERMILLE};
static CameraView_t requested_view;         /* protected by a critical section */
static bool view_request_pending;
static uint32_t view_generation;            /* counts the view changes */

static bool camera_missing;                 /* the sensor did not answer: the test picture source runs instead */
static uint8_t *test_preview;               /* preview buffer, filled from the test picture */

static SemaphoreHandle_t isp_semaphore;
static StaticSemaphore_t isp_semaphore_memory;
static StaticTask_t camera_task_control;
static StackType_t camera_task_stack[TASK_STACK_CAMERA];

/**
  * @brief Window of the sensor that corresponds to a view
  *
  * The window is square, never larger than the sensor and never smaller than the largest pipe
  * output (the DCMIPP can only scale down); its position is clamped to the sensor.
  */
static void view_window(const CameraView_t *view, uint32_t *side, uint32_t *offset_x, uint32_t *offset_y)
{
  uint32_t full_side = MIN(camera_conf.width, camera_conf.height);
  uint32_t min_side = MAX(TILEMAP_INPUT_SIZE, DISPLAY_SIZE);
  uint32_t zoom = MAX(view->zoom_percent, 100U);
  uint32_t window = (full_side * 100U) / zoom;
  int32_t x;
  int32_t y;

  window = MAX(window, min_side);
  window = MIN(window, full_side) & ~1U;
  x = (int32_t) ((camera_conf.width * view->centre_x_permille) / 1000U) - (int32_t) (window / 2U);
  y = (int32_t) ((camera_conf.height * view->centre_y_permille) / 1000U) - (int32_t) (window / 2U);
  x = MAX(x, 0);
  y = MAX(y, 0);
  x = MIN(x, (int32_t) (camera_conf.width - window));
  y = MIN(y, (int32_t) (camera_conf.height - window));

  *side = window;
  *offset_x = (uint32_t) x & ~1U;
  *offset_y = (uint32_t) y & ~1U;
}

/**
  * @brief Crop and scaling of one pipe for a view. Also used while the pipe is running.
  */
static void configure_pipe(uint32_t pipe, const CameraView_t *view)
{
  CMW_DCMIPP_Conf_t pipe_conf = {0};
  uint32_t side;
  uint32_t offset_x;
  uint32_t offset_y;
  uint32_t pitch;
  int ret;

  if (pipe == DCMIPP_PIPE1)
  {
    pipe_conf.output_width = DISPLAY_SIZE;
    pipe_conf.output_height = DISPLAY_SIZE;
    pipe_conf.output_format = DCMIPP_PIXEL_PACKER_FORMAT_RGB565_1;
    pipe_conf.output_bpp = 2;
  }
  else
  {
    pipe_conf.output_width = TILEMAP_INPUT_SIZE;
    pipe_conf.output_height = TILEMAP_INPUT_SIZE;
    pipe_conf.output_format = DCMIPP_PIXEL_PACKER_FORMAT_RGB888_YUV444_1;
    pipe_conf.output_bpp = STAI_NETWORK_IN_1_CHANNEL;
    pipe_conf.enable_swap = 1; /* red first, as the network was trained */
  }
  pipe_conf.enable_gamma_conversion = 0;

  view_window(view, &side, &offset_x, &offset_y);
  pipe_conf.mode = CMW_Aspect_ratio_manual_roi;
  pipe_conf.manual_conf.width = side;
  pipe_conf.manual_conf.height = side;
  pipe_conf.manual_conf.offset_x = offset_x;
  pipe_conf.manual_conf.offset_y = offset_y;

  ret = CMW_CAMERA_SetPipeConfig(pipe, &pipe_conf, &pitch);
  assert(ret == HAL_OK);
  assert(pitch == pipe_conf.output_width * pipe_conf.output_bpp);
}

/**
  * @brief Measure exposure and white balance on the window of a view
  *
  * The ISP library takes its statistics from a fixed area in the middle of the sensor
  * (statAreaStatic of the sensor tuning file, set when the sensor starts). The statistics block of
  * the DCMIPP sits before the crop of the pipes and counts in sensor pixels like the crop does; the
  * library reads the area back from the DCMIPP for every measurement, so changing it here is enough.
  */
static void set_statistics_area(const CameraView_t *view)
{
  DCMIPP_StatisticExtractionAreaConfTypeDef area = {0};
  uint32_t side;
  uint32_t offset_x;
  uint32_t offset_y;
  HAL_StatusTypeDef status;

  view_window(view, &side, &offset_x, &offset_y);
  area.HStart = offset_x;
  area.VStart = offset_y;
  area.HSize = side;
  area.VSize = side;
  status = HAL_DCMIPP_PIPE_SetISPAreaStatisticExtractionConfig(CMW_CAMERA_GetDCMIPPHandle(), DCMIPP_PIPE1, &area);
  assert(status == HAL_OK);
}

static void log_view(const CameraView_t *view)
{
  uint32_t side;
  uint32_t offset_x;
  uint32_t offset_y;

  view_window(view, &side, &offset_x, &offset_y);
  App_Log("camera: view %lu x %lu sensor pixels at (%lu, %lu), zoom %lu %%, %lu.%02lu sensor pixels per network pixel\r\n",
          (unsigned long) side, (unsigned long) side, (unsigned long) offset_x, (unsigned long) offset_y,
          (unsigned long) ((MIN(camera_conf.width, camera_conf.height) * 100U) / side),
          (unsigned long) (side / TILEMAP_INPUT_SIZE), (unsigned long) (((side % TILEMAP_INPUT_SIZE) * 100U) / TILEMAP_INPUT_SIZE));
}

/**
  * @brief Camera task: one ISP update (auto exposure, auto white balance) per frame, view changes
  */
static void camera_task(void *argument)
{
  bool trace_printed = false;
  int ret;

  (void) argument;

  for (;;)
  {
    CameraView_t view;
    bool change;

    /* Given by the start-of-frame interrupt of the preview pipe */
    if (xSemaphoreTake(isp_semaphore, pdMS_TO_TICKS(1000)) != pdTRUE)
    {
      App_Log("camera: no frame received for 1 s (%lu pipe errors)\r\n", (unsigned long) error_count);
      continue;
    }

    /* A new view is written now, at the very beginning of a frame: the DCMIPP takes all of it
     * into account together at the next start of frame */
    taskENTER_CRITICAL();
    change = view_request_pending;
    view = requested_view;
    view_request_pending = false;
    taskEXIT_CRITICAL();
    if (change)
    {
      configure_pipe(DCMIPP_PIPE1, &view);
      configure_pipe(DCMIPP_PIPE2, &view);
      set_statistics_area(&view);
      taskENTER_CRITICAL();
      current_view = view;
      view_generation++;
      taskEXIT_CRITICAL();
      log_view(&view);
    }

    ret = CMW_CAMERA_Run();
    assert(ret == CMW_ERROR_NONE);

    if (!trace_printed && trace_count >= TRACE_LENGTH)
    {
      char order[TRACE_LENGTH + 1];

      for (int i = 0; i < TRACE_LENGTH; i++)
      {
        order[i] = (char) trace_buffer[i];
      }
      order[TRACE_LENGTH] = '\0';
      App_Log("camera: network pipe buffers of the first frames: %s (A=%p, B=%p)\r\n", order,
              (void *) capture_buffer_a, (void *) capture_buffer_b);
      trace_printed = true;
    }
  }
}

/**
  * @brief Say what the camera connection looks like when the sensor did not answer
  *
  * The two I2C lines of the camera connector are read three ways: left alone, with the weak pull-ups
  * of the processor, and then the bus is searched for devices. The IMX335 answers at 0x1A.
  *
  *   high when left alone                      the bus has its pull-ups: wiring and supply are there
  *   low alone, high with the weak pull-ups    nothing is connected to the lines (flat cable)
  *   low even with the weak pull-ups           something holds the lines down, typically a camera
  *                                             module that is connected but has no supply
  */
static void report_camera_bus(void)
{
  GPIO_InitTypeDef pins = {0};
  char answers[64] = "";
  int used = 0;
  int devices = 0;
  int alone[2];
  int pulled[2];

  /* Camera module switched on and out of reset, whatever the last probe of the middleware left */
  HAL_GPIO_WritePin(EN_CAM_PORT, EN_CAM_PIN, GPIO_PIN_SET);
  HAL_GPIO_WritePin(NRST_CAM_PORT, NRST_CAM_PIN, GPIO_PIN_RESET);
  vTaskDelay(pdMS_TO_TICKS(5));
  HAL_GPIO_WritePin(NRST_CAM_PORT, NRST_CAM_PIN, GPIO_PIN_SET);
  vTaskDelay(pdMS_TO_TICKS(30));

  BUS_I2C2_SCL_GPIO_CLK_ENABLE();
  pins.Pin = BUS_I2C2_SCL_PIN | BUS_I2C2_SDA_PIN;
  pins.Mode = GPIO_MODE_INPUT;
  pins.Pull = GPIO_NOPULL;
  pins.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(BUS_I2C2_SCL_GPIO_PORT, &pins);
  vTaskDelay(pdMS_TO_TICKS(5));
  alone[0] = (int) HAL_GPIO_ReadPin(BUS_I2C2_SCL_GPIO_PORT, BUS_I2C2_SCL_PIN);
  alone[1] = (int) HAL_GPIO_ReadPin(BUS_I2C2_SDA_GPIO_PORT, BUS_I2C2_SDA_PIN);
  pins.Pull = GPIO_PULLUP;
  HAL_GPIO_Init(BUS_I2C2_SCL_GPIO_PORT, &pins);
  vTaskDelay(pdMS_TO_TICKS(5));
  pulled[0] = (int) HAL_GPIO_ReadPin(BUS_I2C2_SCL_GPIO_PORT, BUS_I2C2_SCL_PIN);
  pulled[1] = (int) HAL_GPIO_ReadPin(BUS_I2C2_SDA_GPIO_PORT, BUS_I2C2_SDA_PIN);

  /* Back to the I2C function, as the board support package sets the pins up */
  pins.Mode = GPIO_MODE_AF_OD;
  pins.Pull = GPIO_NOPULL;
  pins.Speed = GPIO_SPEED_FREQ_HIGH;
  pins.Alternate = BUS_I2C2_SCL_AF;
  HAL_GPIO_Init(BUS_I2C2_SCL_GPIO_PORT, &pins);
  (void) BSP_I2C2_Init();
  for (uint16_t address = 0x08; address <= 0x77; address++)
  {
    if (BSP_I2C2_IsReady((uint16_t) (address << 1), 2) == BSP_ERROR_NONE)
    {
      devices++;
      if (used < (int) sizeof(answers) - 6)
      {
        used += snprintf(&answers[used], sizeof(answers) - (size_t) used, " 0x%02X", (unsigned) address);
      }
    }
  }
  App_Log("camera: module switched on (enable pin reads %d, reset pin %d); I2C lines SCL/SDA left alone %d/%d, with weak "
          "pull-ups %d/%d (1 = high); %d device(s) answer:%s\r\n",
          (int) HAL_GPIO_ReadPin(EN_CAM_PORT, EN_CAM_PIN), (int) HAL_GPIO_ReadPin(NRST_CAM_PORT, NRST_CAM_PIN), alone[0], alone[1],
          pulled[0], pulled[1], devices, (devices == 0) ? " none" : answers);
  if (alone[0] != 0 && alone[1] != 0)
  {
    App_Log("camera: the bus is powered%s\r\n", (devices == 0) ? " but no sensor answers" : "");
  }
  else if (pulled[0] != 0 && pulled[1] != 0)
  {
    App_Log("camera: nothing is connected to the I2C lines: the flat cable is out or not making contact\r\n");
  }
  else
  {
    App_Log("camera: the I2C lines are held low: the camera module is connected but has no supply, or the cable is in askew\r\n");
  }
}

/**
  * @brief Sensor, ISP and the two DCMIPP pipes
  */
void Camera_Init(void)
{
  int ret;

  camera_conf.width = CAMERA_WIDTH;
  camera_conf.height = CAMERA_HEIGHT;
  camera_conf.fps = CAMERA_FPS;
  camera_conf.mirror_flip = CAMERA_FLIP;

  /* The start of the sensor can fail, for example when the flat cable of the camera module is not
   * seated properly (seen during bring-up: both I2C lines held low). Say so on the console, report
   * what the bus looks like and try again instead of stopping the application. */
  for (uint32_t attempt = 1; attempt <= CAMERA_START_ATTEMPTS; attempt++)
  {
    ret = CMW_CAMERA_Init(&camera_conf, NULL);
    if (ret == CMW_ERROR_NONE)
    {
      break;
    }
    App_Log("camera: start failed with error %d (attempt %lu of %d)\r\n", ret, (unsigned long) attempt, CAMERA_START_ATTEMPTS);
    if (attempt == 1U)
    {
      report_camera_bus();
    }
    (void) CMW_CAMERA_DeInit();
    vTaskDelay(pdMS_TO_TICKS(300));
  }
  if (ret != CMW_ERROR_NONE)
  {
    /* Go on without the camera: Camera_Start sets up the test picture source */
    camera_missing = true;
    camera_conf.width = 2592;
    camera_conf.height = 1944;
    App_Log("camera: NOT AVAILABLE. The application runs without it: both networks analyse, 30 times per second, the\r\n"
            "        picture in the camera buffer at %p (%d x %d RGB; black until tools\\parts_inject.py writes one)\r\n",
            (void *) capture_buffer_a, TILEMAP_INPUT_SIZE, TILEMAP_INPUT_SIZE);
    return;
  }
  App_Log("camera: sensor %lu x %lu at %d frames/s\r\n", (unsigned long) camera_conf.width,
          (unsigned long) camera_conf.height, CAMERA_FPS);

  configure_pipe(DCMIPP_PIPE1, &current_view);
  configure_pipe(DCMIPP_PIPE2, &current_view);
  log_view(&current_view);
}

/**
  * @brief Stand-in for the camera when the sensor does not answer
  *
  * Delivers the content of camera buffer A as a new frame every 33 ms and shows it in the preview.
  * The buffer is black after start-up; tools\parts_inject.py writes a picture into it through the
  * debugger. With this the two networks, the post-processing and the overlay can be run and
  * checked on the board without a camera. View keys are accepted and change nothing.
  */
static void test_picture_task(void *argument)
{
  TickType_t wake_time = xTaskGetTickCount();
  uint16_t *preview = (uint16_t *) test_preview;
  uint32_t frames = 0;

  (void) argument;

  for (;;)
  {
    bool change;

    vTaskDelayUntil(&wake_time, pdMS_TO_TICKS(1000 / CAMERA_FPS));

    /* Preview a few times per second: nearest pixel of the picture, RGB888 to RGB565 */
    if (frames % 6U == 0U)
    {
      SCB_InvalidateDCache_by_Addr(capture_buffer_a, TILEMAP_INPUT_BYTES);  /* the debugger may have written it */
      for (uint32_t y = 0; y < DISPLAY_SIZE; y++)
      {
        const uint8_t *line = &capture_buffer_a[((y * TILEMAP_INPUT_SIZE) / DISPLAY_SIZE) * TILEMAP_INPUT_SIZE * 3U];

        for (uint32_t x = 0; x < DISPLAY_SIZE; x++)
        {
          const uint8_t *pixel = &line[((x * TILEMAP_INPUT_SIZE) / DISPLAY_SIZE) * 3U];

          preview[y * DISPLAY_SIZE + x] = (uint16_t) (((pixel[0] & 0xF8U) << 8) | ((pixel[1] & 0xFCU) << 3) | (pixel[2] >> 3));
        }
      }
      SCB_CleanDCache_by_Addr(preview, DISPLAY_SIZE * DISPLAY_SIZE * 2);    /* read by the DMA2D */
    }
    frames++;

    taskENTER_CRITICAL();
    latest_frame.pixels = capture_buffer_a;
    latest_frame.sequence++;
    latest_frame.end_time_us = App_Micros();
    change = view_request_pending;
    if (change)
    {
      current_view = requested_view;
      view_request_pending = false;
      view_generation++;
    }
    taskEXIT_CRITICAL();
    if (change)
    {
      App_Log("camera: view keys change nothing while the test picture is shown\r\n");
    }
    if (frame_listener != NULL)
    {
      xTaskNotifyGive(frame_listener);
    }
  }
}

/**
  * @brief Create the camera task and start both pipes in continuous mode
  * @param preview_buffer destination of the preview pipe (DISPLAY_SIZE x DISPLAY_SIZE RGB565)
  */
void Camera_Start(uint8_t *preview_buffer)
{
  TaskHandle_t handle;
  int ret;

  if (camera_missing)
  {
    test_preview = preview_buffer;
    handle = xTaskCreateStatic(test_picture_task, "camera", TASK_STACK_CAMERA, NULL, tskIDLE_PRIORITY + TASK_PRIORITY_CAMERA,
                               camera_task_stack, &camera_task_control);
    assert(handle != NULL);
    xEventGroupSetBits(app_events, APP_EVENT_CAMERA_RUNNING);
    return;
  }

  isp_semaphore = xSemaphoreCreateBinaryStatic(&isp_semaphore_memory);
  assert(isp_semaphore != NULL);

  handle = xTaskCreateStatic(camera_task, "camera", TASK_STACK_CAMERA, NULL, tskIDLE_PRIORITY + TASK_PRIORITY_CAMERA,
                             camera_task_stack, &camera_task_control);
  assert(handle != NULL);

  ret = CMW_CAMERA_Start(DCMIPP_PIPE1, preview_buffer, CMW_MODE_CONTINUOUS);
  assert(ret == CMW_ERROR_NONE);

  ret = CMW_CAMERA_DoubleBufferStart(DCMIPP_PIPE2, capture_buffer_a, capture_buffer_b, CMW_MODE_CONTINUOUS);
  assert(ret == CMW_ERROR_NONE);

  /* The sensor start above has set the statistics area of the tuning file: replace it */
  set_statistics_area(&current_view);

  xEventGroupSetBits(app_events, APP_EVENT_CAMERA_RUNNING);
}

/**
  * @brief Task to notify (task notification) at the end of every frame of the network pipe
  */
void Camera_SetFrameListener(TaskHandle_t task)
{
  frame_listener = task;
}

/**
  * @brief Newest complete frame of the network pipe
  *
  * The pixels stay valid until the frame after the next one starts, that is for at least one
  * frame period after the frame became the newest.
  */
void Camera_GetLatestFrame(CameraFrame_t *frame)
{
  taskENTER_CRITICAL();
  *frame = latest_frame;
  taskEXIT_CRITICAL();
}

/**
  * @brief Ask for another view; the camera task applies it at the next start of frame
  */
void Camera_RequestView(const CameraView_t *view)
{
  taskENTER_CRITICAL();
  requested_view = *view;
  view_request_pending = true;
  taskEXIT_CRITICAL();
}

/**
  * @brief View in use
  * @return number of view changes so far: a different value means the pictures show another window
  */
uint32_t Camera_GetView(CameraView_t *view)
{
  uint32_t generation;

  taskENTER_CRITICAL();
  *view = current_view;
  generation = view_generation;
  taskEXIT_CRITICAL();

  return generation;
}

/**
  * @brief Largest useful zoom: the window is then as small as the network input
  */
uint32_t Camera_MaxZoomPercent(void)
{
  return (MIN(camera_conf.width, camera_conf.height) * 100U) / MAX(TILEMAP_INPUT_SIZE, DISPLAY_SIZE);
}

uint32_t Camera_FrameCount(void)
{
  return latest_frame.sequence;
}

uint32_t Camera_ErrorCount(void)
{
  return error_count;
}

/**
  * @brief End of frame, called from the DCMIPP interrupt handler
  */
int CMW_CAMERA_PIPE_FrameEventCallback(uint32_t pipe)
{
  if (pipe == DCMIPP_PIPE2)
  {
    BaseType_t higher_priority_task_woken = pdFALSE;
    uint32_t address = HAL_DCMIPP_PIPE_GetMemoryAddress(CMW_CAMERA_GetDCMIPPHandle(), DCMIPP_PIPE2,
                                                        DCMIPP_MEMORY_ADDRESS_0);

    if (address == (uint32_t) capture_buffer_a || address == (uint32_t) capture_buffer_b)
    {
      latest_frame.pixels = (uint8_t *) address;
      latest_frame.sequence++;
      latest_frame.end_time_us = App_Micros();
      if (trace_count < TRACE_LENGTH)
      {
        trace_buffer[trace_count] = (address == (uint32_t) capture_buffer_a) ? 'A' : 'B';
        trace_count++;
      }
      if (frame_listener != NULL)
      {
        vTaskNotifyGiveFromISR(frame_listener, &higher_priority_task_woken);
      }
    }
    else
    {
      error_count++;
    }
    portYIELD_FROM_ISR(higher_priority_task_woken);
  }

  return HAL_OK;
}

/**
  * @brief Start of frame, called from the DCMIPP interrupt handler
  */
int CMW_CAMERA_PIPE_VsyncEventCallback(uint32_t pipe)
{
  if (pipe == DCMIPP_PIPE1 && isp_semaphore != NULL)
  {
    BaseType_t higher_priority_task_woken = pdFALSE;

    xSemaphoreGiveFromISR(isp_semaphore, &higher_priority_task_woken);
    portYIELD_FROM_ISR(higher_priority_task_woken);
  }

  return HAL_OK;
}

void CMW_CAMERA_PIPE_ErrorCallback(uint32_t pipe)
{
  (void) pipe;

  error_count++;
}
