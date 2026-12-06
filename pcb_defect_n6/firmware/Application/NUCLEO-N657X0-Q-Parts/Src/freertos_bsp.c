/*
 * Glue between FreeRTOS, the STM32 HAL and the board.
 *
 *  - the HAL time base (HAL_GetTick, HAL_Delay) is the RTOS tick;
 *  - TIM4 is a free-running 32-bit microsecond counter, used by the kernel for the per-task run-time
 *    statistics and by the application for its time stamps;
 *  - memory of the idle and timer tasks (the kernel is built without dynamic allocation);
 *  - idle hook (processor sleep) and stack overflow hook.
 *
 * Derived from freertos_bsp.c of ST's x-cube-n6-camera-capture example.
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "cmsis_compiler.h"
#include "FreeRTOS.h"
#include "stm32n6xx_hal.h"
#include "stm32n6xx_ll_rcc.h"
#include "task.h"

#define IS_IRQ_MODE()     (__get_IPSR() != 0U)
#define TIMEBASE_HZ       1000000U

static TIM_HandleTypeDef tim4;

uint32_t HAL_GetTick(void)
{
  return xTaskGetTickCount() * portTICK_PERIOD_MS;
}

void HAL_Delay(uint32_t Delay)
{
  assert(!IS_IRQ_MODE());
  assert(xTaskGetSchedulerState() == taskSCHEDULER_RUNNING);

  vTaskDelay(pdMS_TO_TICKS(Delay) + 1);
}

HAL_StatusTypeDef HAL_InitTick(uint32_t TickPriority)
{
  /* SysTick belongs to the kernel */
  (void) TickPriority;

  return HAL_OK;
}

/**
  * @brief  Start (or re-program, after a change of the clock tree) the microsecond counter.
  *         Called by the kernel when the scheduler starts and by the start-up task once the
  *         final clocks are running.
  */
void TIM4_Config(void)
{
  uint32_t timer_clock = LL_RCC_CALC_TIMG_FREQ(HAL_RCC_GetSysClockFreq(), LL_RCC_GetTIMPrescaler());
  int ret;

  __HAL_RCC_TIM4_CLK_ENABLE();
  __HAL_RCC_TIM4_CLK_SLEEP_ENABLE();

  tim4.Instance = TIM4;
  tim4.Init.Period = 0xFFFFFFFFU;
  tim4.Init.Prescaler = (timer_clock / TIMEBASE_HZ) - 1U;
  tim4.Init.ClockDivision = 0;
  tim4.Init.CounterMode = TIM_COUNTERMODE_UP;
  tim4.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  ret = HAL_TIM_Base_Init(&tim4);
  assert(ret == HAL_OK);

  ret = HAL_TIM_Base_Start(&tim4);
  assert(ret == HAL_OK);
}

uint32_t TIM4_Get_Value(void)
{
  return __HAL_TIM_GET_COUNTER(&tim4);
}

void vApplicationGetIdleTaskMemory(StaticTask_t **ppxIdleTaskTCBBuffer, StackType_t **ppxIdleTaskStackBuffer,
                                   uint32_t *pulIdleTaskStackSize)
{
  static StaticTask_t idle_control;
  static StackType_t idle_stack[configMINIMAL_STACK_SIZE];

  *ppxIdleTaskTCBBuffer = &idle_control;
  *ppxIdleTaskStackBuffer = &idle_stack[0];
  *pulIdleTaskStackSize = (uint32_t) configMINIMAL_STACK_SIZE;
}

void vApplicationGetTimerTaskMemory(StaticTask_t **ppxTimerTaskTCBBuffer, StackType_t **ppxTimerTaskStackBuffer,
                                    uint32_t *pulTimerTaskStackSize)
{
  static StaticTask_t timer_control;
  static StackType_t timer_stack[configTIMER_TASK_STACK_DEPTH];

  *ppxTimerTaskTCBBuffer = &timer_control;
  *ppxTimerTaskStackBuffer = &timer_stack[0];
  *pulTimerTaskStackSize = (uint32_t) configTIMER_TASK_STACK_DEPTH;
}

/**
  * @brief  Called by the idle task: nothing to do, so stop the processor clock until the next
  *         interrupt. The peripherals keep running (their clocks stay enabled in sleep mode, see
  *         set_clk_sleep_mode() in main.c); this only saves the power of a processor spinning at 800 MHz.
  */
void vApplicationIdleHook(void)
{
  __WFI();
}

void vApplicationStackOverflowHook(TaskHandle_t xTask, char *pcTaskName)
{
  (void) xTask;

  taskDISABLE_INTERRUPTS();
  printf("\r\nstack overflow in task %s\r\n", pcTaskName);
  __BKPT(0);
  while (1)
  {
  }
}
