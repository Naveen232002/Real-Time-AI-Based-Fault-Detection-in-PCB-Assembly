/*
 * System part of the PCB defect tile-map detector with component boxes: kernel objects shared by the
 * tasks, the start-up sequence, the console, the monitor task and the heartbeat timer.
 *
 * See app.h for the list of tasks and how they communicate.
 */

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "app.h"
#include "main.h"
#include "stm32n6xx_nucleo.h"
#include "components_thresholds.h"
#include "tilemap_thresholds.h"

#define HEARTBEAT_PERIOD_MS   500
#define MAX_TASKS             16
#define MAX_LISTED_GROUPS     6

/* Statistics collected by the inference task between two console reports */
typedef struct
{
  uint32_t results;
  uint32_t skipped_frames;
  uint32_t copy_us;
  uint32_t inference_us;
  uint32_t inference_us_max;
  uint32_t postprocess_us;
  uint32_t latency_us;
  uint32_t components_results;
  uint32_t components_copy_us;
  uint32_t components_inference_us;
  uint32_t components_inference_us_max;
  uint32_t components_postprocess_us;
} StatisticsWindow_t;

void TIM4_Config(void);
uint32_t TIM4_Get_Value(void);

EventGroupHandle_t app_events;
QueueHandle_t app_result_mailbox;
const char *const app_class_names[TILEMAP_CLASSES] = TILEMAP_CLASS_NAMES;

static StaticEventGroup_t events_memory;
static StaticQueue_t mailbox_memory;
static uint8_t mailbox_storage[sizeof(DetectionResult_t)];
static SemaphoreHandle_t console_mutex;
static StaticSemaphore_t console_mutex_memory;
static SemaphoreHandle_t statistics_mutex;
static StaticSemaphore_t statistics_mutex_memory;
static TimerHandle_t heartbeat_timer;
static StaticTimer_t heartbeat_timer_memory;
static StaticTask_t monitor_task_control;
static StackType_t monitor_task_stack[TASK_STACK_MONITOR];

static StatisticsWindow_t statistics;       /* protected by statistics_mutex */
static DetectionResult_t latest_result;     /* protected by statistics_mutex */
static DetectionResult_t reported_result;   /* monitor task only */
static TaskStatus_t task_status[MAX_TASKS]; /* monitor task only */
static uint32_t previous_run_time[MAX_TASKS];
static uint32_t previous_task_number[MAX_TASKS];
static uint32_t previous_total_run_time;
static uint32_t previous_task_count;

/**
  * @brief Microsecond time stamp (32-bit free-running counter, wraps after 71 minutes)
  */
uint32_t App_Micros(void)
{
  return TIM4_Get_Value();
}

/**
  * @brief printf on the console, one whole message at a time whichever task writes
  */
void App_Log(const char *format, ...)
{
  va_list arguments;

  xSemaphoreTake(console_mutex, portMAX_DELAY);
  va_start(arguments, format);
  vprintf(format, arguments);
  va_end(arguments);
  fflush(stdout);
  xSemaphoreGive(console_mutex);
}

/**
  * @brief Called by the inference task after every frame: accumulate the statistics
  */
void App_PublishResult(const DetectionResult_t *result)
{
  xSemaphoreTake(statistics_mutex, portMAX_DELAY);
  statistics.results++;
  statistics.skipped_frames += result->skipped_frames;
  statistics.copy_us += result->copy_us;
  statistics.inference_us += result->inference_us;
  statistics.postprocess_us += result->postprocess_us;
  statistics.latency_us += result->latency_us;
  if (result->inference_us > statistics.inference_us_max)
  {
    statistics.inference_us_max = result->inference_us;
  }
  if (result->components_valid)
  {
    statistics.components_results++;
    statistics.components_copy_us += result->components_copy_us;
    statistics.components_inference_us += result->components_inference_us;
    statistics.components_postprocess_us += result->components_postprocess_us;
    if (result->components_inference_us > statistics.components_inference_us_max)
    {
      statistics.components_inference_us_max = result->components_inference_us;
    }
  }
  latest_result = *result;
  xSemaphoreGive(statistics_mutex);
}

/**
  * @brief Copy of the newest result, for the console task (list of components)
  */
void App_GetLatestResult(DetectionResult_t *result)
{
  xSemaphoreTake(statistics_mutex, portMAX_DELAY);
  *result = latest_result;
  xSemaphoreGive(statistics_mutex);
}

static void heartbeat_callback(TimerHandle_t timer)
{
  (void) timer;

  BSP_LED_Toggle(LED_GREEN);
}

static const char *task_state_name(eTaskState state)
{
  switch (state)
  {
    case eRunning:
      return "running";
    case eReady:
      return "ready";
    case eBlocked:
      return "blocked";
    case eSuspended:
      return "suspended";
    case eDeleted:
      return "deleted";
    default:
      return "?";
  }
}

/**
  * @brief Read the kernel's task table and work out the processor share of every task since the
  *        previous call
  * @param print_table print one line per task
  * @return processor load in tenths of a percent (everything except the idle task)
  */
static uint32_t survey_tasks(bool print_table)
{
  uint32_t total_run_time;
  uint32_t count = uxTaskGetSystemState(task_status, MAX_TASKS, &total_run_time);
  uint32_t elapsed = total_run_time - previous_total_run_time;
  uint32_t idle_time = 0;
  TaskHandle_t idle_task = xTaskGetIdleTaskHandle();

  if (print_table)
  {
    App_Log("  task          prio  state      cpu %%   stack free (words)\r\n");
  }
  for (uint32_t i = 0; i < count; i++)
  {
    uint32_t run_time = task_status[i].ulRunTimeCounter;
    uint32_t delta = run_time;

    for (uint32_t j = 0; j < previous_task_count; j++)
    {
      if (previous_task_number[j] == task_status[i].xTaskNumber)
      {
        delta = run_time - previous_run_time[j];
        break;
      }
    }
    if (task_status[i].xHandle == idle_task)
    {
      idle_time = delta;
    }
    if (print_table && elapsed != 0)
    {
      uint32_t share_x10 = (uint32_t) (((uint64_t) delta * 1000U) / elapsed);

      App_Log("  %-12s  %4lu  %-9s  %3lu.%lu   %lu\r\n", task_status[i].pcTaskName,
              (unsigned long) task_status[i].uxCurrentPriority, task_state_name(task_status[i].eCurrentState),
              (unsigned long) (share_x10 / 10U), (unsigned long) (share_x10 % 10U),
              (unsigned long) task_status[i].usStackHighWaterMark);
    }
  }
  for (uint32_t i = 0; i < count; i++)
  {
    previous_task_number[i] = task_status[i].xTaskNumber;
    previous_run_time[i] = task_status[i].ulRunTimeCounter;
  }
  previous_task_count = count;
  previous_total_run_time = total_run_time;

  if (elapsed == 0)
  {
    return 0;
  }
  return 1000U - (uint32_t) (((uint64_t) idle_time * 1000U) / elapsed);
}

/**
  * @brief Monitor task: one console line per period, and the task table every few periods
  */
static void monitor_task(void *argument)
{
  TickType_t wake_time;
  uint32_t camera_frames_before;
  uint32_t time_before;
  uint32_t report = 0;

  (void) argument;

  xEventGroupWaitBits(app_events, APP_EVENT_ALL_READY, pdFALSE, pdTRUE, portMAX_DELAY);
  wake_time = xTaskGetTickCount();
  camera_frames_before = Camera_FrameCount();
  time_before = App_Micros();
  survey_tasks(false);

  for (;;)
  {
    StatisticsWindow_t window;
    uint32_t camera_frames;
    uint32_t now;
    uint32_t elapsed_us;
    uint32_t load_x10;
    uint32_t results;

    vTaskDelayUntil(&wake_time, pdMS_TO_TICKS(MONITOR_PERIOD_MS));
    report++;

    xSemaphoreTake(statistics_mutex, portMAX_DELAY);
    window = statistics;
    memset(&statistics, 0, sizeof(statistics));
    reported_result = latest_result;
    xSemaphoreGive(statistics_mutex);

    now = App_Micros();
    elapsed_us = now - time_before;
    time_before = now;
    camera_frames = Camera_FrameCount();
    load_x10 = survey_tasks(false);
    results = (window.results == 0) ? 1U : window.results;

    App_Log("[%4lu s] camera %.1f fps, analysed %.1f fps (%lu skipped) | copy %.2f ms, NPU %.2f ms (max %.2f), "
            "post %.2f ms, frame to result %.1f ms | cpu %lu.%lu %% | %u defect group(s), %u tile(s)\r\n",
            (unsigned long) (xTaskGetTickCount() / configTICK_RATE_HZ),
            (double) (camera_frames - camera_frames_before) * 1e6 / (double) elapsed_us,
            (double) window.results * 1e6 / (double) elapsed_us, (unsigned long) window.skipped_frames,
            (double) window.copy_us / (double) results / 1000.0, (double) window.inference_us / (double) results / 1000.0,
            (double) window.inference_us_max / 1000.0, (double) window.postprocess_us / (double) results / 1000.0,
            (double) window.latency_us / (double) results / 1000.0, (unsigned long) (load_x10 / 10U),
            (unsigned long) (load_x10 % 10U), (unsigned) reported_result.group_count,
            (unsigned) reported_result.flagged_tiles);
    camera_frames_before = camera_frames;

    if (window.components_results != 0)
    {
      uint16_t per_class[COMPONENTS_CLASS_COUNT] = {0};
      char list[160];
      int used = 0;

      for (uint32_t i = 0; i < reported_result.component_count; i++)
      {
        per_class[reported_result.components[i].class_index % COMPONENTS_CLASS_COUNT]++;
      }
      list[0] = '\0';
      for (uint32_t class_index = 0; class_index < COMPONENTS_CLASS_COUNT && used < (int) sizeof(list) - 24; class_index++)
      {
        if (per_class[class_index] != 0)
        {
          used += snprintf(&list[used], sizeof(list) - (size_t) used, "%s%u %s", (used == 0) ? "" : ", ",
                           (unsigned) per_class[class_index], components_short_names[class_index]);
        }
      }
      App_Log("          components %.1f fps | copy %.2f ms, NPU %.2f ms (max %.2f), post %.2f ms | %u box(es) from %u cell(s): %s\r\n",
              (double) window.components_results * 1e6 / (double) elapsed_us,
              (double) window.components_copy_us / (double) window.components_results / 1000.0,
              (double) window.components_inference_us / (double) window.components_results / 1000.0,
              (double) window.components_inference_us_max / 1000.0,
              (double) window.components_postprocess_us / (double) window.components_results / 1000.0,
              (unsigned) reported_result.component_count, (unsigned) reported_result.component_candidates, list);
    }

    if (reported_result.focus_valid)
    {
      App_Log("          focus %lu\r\n", (unsigned long) reported_result.focus);
    }

    for (uint32_t i = 0; i < reported_result.group_count && i < MAX_LISTED_GROUPS; i++)
    {
      const TileGroup_t *group = &reported_result.groups[i];

      App_Log("          %-12s %3u %%  tiles x %u..%u, y %u..%u (%u)\r\n", app_class_names[group->class_index],
              (unsigned) group->score_percent, (unsigned) group->x0, (unsigned) group->x1, (unsigned) group->y0,
              (unsigned) group->y1, (unsigned) group->tiles);
    }

    if (report % MONITOR_TASK_TABLE_EVERY == 0)
    {
      /* The shares printed here cover the time since the survey a few lines above (the report itself) */
      vTaskDelay(pdMS_TO_TICKS(MONITOR_PERIOD_MS / 2));
      survey_tasks(true);
      App_Log("  camera pipe errors: %lu\r\n", (unsigned long) Camera_ErrorCount());
    }
  }
}

/**
  * @brief Create the kernel objects and the tasks, bring up display, network and camera.
  *        Runs in the start-up task.
  */
void App_Start(void)
{
  TaskHandle_t handle;
  uint32_t timer_before;
  uint32_t timer_after;
  BaseType_t started;

  console_mutex = xSemaphoreCreateMutexStatic(&console_mutex_memory);
  assert(console_mutex != NULL);
  statistics_mutex = xSemaphoreCreateMutexStatic(&statistics_mutex_memory);
  assert(statistics_mutex != NULL);
  app_events = xEventGroupCreateStatic(&events_memory);
  assert(app_events != NULL);
  app_result_mailbox = xQueueCreateStatic(1, sizeof(DetectionResult_t), mailbox_storage, &mailbox_memory);
  assert(app_result_mailbox != NULL);
  vQueueAddToRegistry(app_result_mailbox, "result");

  /* The microsecond counter was started on the reset clock; program it again for the final clocks
   * and compare it with the kernel tick */
  TIM4_Config();
  timer_before = App_Micros();
  vTaskDelay(pdMS_TO_TICKS(100));
  timer_after = App_Micros();

  App_Log("\r\n========================================\r\n");
  App_Log("PCB defect tile-map detector with component boxes (FreeRTOS %s)\r\n", tskKERNEL_VERSION_NUMBER);
  App_Log("Build: %s %s, GCC %d.%d.%d, HAL %lu.%lu.%lu, ST Edge AI %d.%d.%d\r\n", __DATE__, __TIME__, __GNUC__,
          __GNUC_MINOR__, __GNUC_PATCHLEVEL__, __STM32N6xx_HAL_VERSION_MAIN, __STM32N6xx_HAL_VERSION_SUB1,
          __STM32N6xx_HAL_VERSION_SUB2, STAI_TOOLS_VERSION_MAJOR, STAI_TOOLS_VERSION_MINOR, STAI_TOOLS_VERSION_MICRO);
  App_Log("CPU %lu MHz, 100 ms of kernel ticks = %lu us of TIM4\r\n", (unsigned long) (SystemCoreClock / 1000000U),
          (unsigned long) (timer_after - timer_before));
  App_Log("Resets since the last start:%s%s%s%s%s\r\n",
          (boot_reset_flags & RCC_RSR_PORRSTF) ? " power-on" : "", (boot_reset_flags & RCC_RSR_PINRSTF) ? " reset-pin" : "",
          (boot_reset_flags & RCC_RSR_SFTRSTF) ? " software" : "", (boot_reset_flags & RCC_RSR_IWDGRSTF) ? " watchdog" : "",
          (boot_reset_flags & RCC_RSR_BORRSTF) ? " brown-out" : "");
  App_Log("========================================\r\n");

  /* The worker tasks start by waiting for the three "ready" events set below */
  handle = Inference_CreateTask();
  (void) handle;
  Display_CreateTask();
  handle = xTaskCreateStatic(monitor_task, "monitor", TASK_STACK_MONITOR, NULL, tskIDLE_PRIORITY + TASK_PRIORITY_MONITOR,
                             monitor_task_stack, &monitor_task_control);
  assert(handle != NULL);

  heartbeat_timer = xTimerCreateStatic("heartbeat", pdMS_TO_TICKS(HEARTBEAT_PERIOD_MS), pdTRUE, NULL, heartbeat_callback,
                                       &heartbeat_timer_memory);
  assert(heartbeat_timer != NULL);
  started = xTimerStart(heartbeat_timer, portMAX_DELAY);
  assert(started == pdPASS);

  Display_Init();
  Inference_Init();
  Components_Init();
  Camera_Init();
  Camera_Start(Display_PreviewBuffer());
  Console_Start();

  App_Log("start-up complete; keys: + - zoom, w a s d move, 1..9 section, 0 whole picture, c components, ? help\r\n");
}
