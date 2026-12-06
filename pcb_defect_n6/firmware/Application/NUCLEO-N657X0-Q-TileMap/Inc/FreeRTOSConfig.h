/*
 * FreeRTOS configuration of the PCB defect tile-map detector (NUCLEO-N657X0-Q, Cortex-M55, secure only).
 *
 * Derived from the configuration of ST's x-cube-n6-camera-capture example:
 *  - every kernel object is statically allocated (no FreeRTOS heap);
 *  - the kernel owns SysTick, PendSV and SVC; the HAL time base is the RTOS tick (freertos_bsp.c);
 *  - TIM4 counts microseconds for the run-time statistics and for the application's time stamps;
 *  - interrupt handlers that call FreeRTOS functions use priority 5 or a larger number.
 */

#ifndef FREERTOS_CONFIG_H
#define FREERTOS_CONFIG_H

/* Ensure definitions are only used by the compiler, and not by the assembler. */
#if defined(__ICCARM__) || defined(__ARMCC_VERSION) || defined(__GNUC__)
#include <assert.h>
#include <stdint.h>
extern uint32_t SystemCoreClock;
void TIM4_Config(void);
uint32_t TIM4_Get_Value(void);
#endif
#ifndef CMSIS_device_header
#define CMSIS_device_header "stm32n6xx.h"
#endif /* CMSIS_device_header */

/*-------------------- STM32N6 specific defines -------------------*/
#define configENABLE_TRUSTZONE                   0
#define configRUN_FREERTOS_SECURE_ONLY           1
#define configENABLE_FPU                         1
#define configENABLE_MPU                         0
#define configENABLE_MVE                         0

/*-------------------- Scheduler -------------------*/
#define configUSE_PREEMPTION                     1
#define configUSE_TIME_SLICING                   1
#define configSUPPORT_STATIC_ALLOCATION          1
#define configSUPPORT_DYNAMIC_ALLOCATION         0
#define configUSE_IDLE_HOOK                      1 /* the processor sleeps when no task is ready (freertos_bsp.c) */
#define configUSE_TICK_HOOK                      0
#define configCPU_CLOCK_HZ                       ( SystemCoreClock )
#define configTICK_RATE_HZ                       ((TickType_t)1000)
#define configMAX_PRIORITIES                     ( 56 )
#define configMINIMAL_STACK_SIZE                 ((uint16_t)1024) /* words; also the stack of the display library tasks */
#define configTOTAL_HEAP_SIZE                    ((size_t)10 * 1024)
#define configSTACK_ALLOCATION_FROM_SEPARATE_HEAP 0
#define configMAX_TASK_NAME_LEN                  ( 16 )
#define configUSE_16_BIT_TICKS                   0
#define configUSE_PORT_OPTIMISED_TASK_SELECTION  0
#define configENABLE_BACKWARD_COMPATIBILITY      0
#define configUSE_MINI_LIST_ITEM                 1
#define configHEAP_CLEAR_MEMORY_ON_FREE          0

/*-------------------- Kernel objects used by the application -------------------*/
#define configUSE_MUTEXES                        1
#define configUSE_RECURSIVE_MUTEXES              1
#define configUSE_COUNTING_SEMAPHORES            1
#define configUSE_TASK_NOTIFICATIONS             1
#define configQUEUE_REGISTRY_SIZE                8
#define configUSE_SB_COMPLETED_CALLBACK          0
#define configMESSAGE_BUFFER_LENGTH_TYPE         size_t

/* Co-routine definitions. */
#define configUSE_CO_ROUTINES                    0
#define configMAX_CO_ROUTINE_PRIORITIES          ( 2 )

/* Software timer definitions. */
#define configUSE_TIMERS                         1
#define configTIMER_TASK_PRIORITY                ( 2 )
#define configTIMER_QUEUE_LENGTH                 10
#define configTIMER_TASK_STACK_DEPTH             512

/*-------------------- Diagnostics -------------------*/
#define configUSE_TRACE_FACILITY                 1 /* uxTaskGetSystemState(), used by the monitor task */
#define configCHECK_FOR_STACK_OVERFLOW           2 /* vApplicationStackOverflowHook() in freertos_bsp.c */
#define configGENERATE_RUN_TIME_STATS            1
#define configRUN_TIME_COUNTER_TYPE              uint32_t
#define portCONFIGURE_TIMER_FOR_RUN_TIME_STATS() TIM4_Config()
#define portGET_RUN_TIME_COUNTER_VALUE()         TIM4_Get_Value()

/* Set the following definitions to 1 to include the API function, or zero
to exclude the API function. */
#define INCLUDE_vTaskPrioritySet             1
#define INCLUDE_uxTaskPriorityGet            1
#define INCLUDE_vTaskDelete                  1
#define INCLUDE_vTaskCleanUpResources        0
#define INCLUDE_vTaskSuspend                 1
#define INCLUDE_vTaskDelayUntil              1
#define INCLUDE_vTaskDelay                   1
#define INCLUDE_xTaskGetSchedulerState       1
#define INCLUDE_xTimerPendFunctionCall       1
#define INCLUDE_xQueueGetMutexHolder         1
#define INCLUDE_xSemaphoreGetMutexHolder     1
#define INCLUDE_uxTaskGetStackHighWaterMark  1
#define INCLUDE_xTaskGetCurrentTaskHandle    1
#define INCLUDE_eTaskGetState                1
#define INCLUDE_xTaskGetIdleTaskHandle       1

/* Cortex-M specific definitions. */
#ifdef __NVIC_PRIO_BITS
 #define configPRIO_BITS         __NVIC_PRIO_BITS
#else
 #define configPRIO_BITS         4
#endif

/* The lowest interrupt priority that can be used in a call to a "set priority" function. */
#define configLIBRARY_LOWEST_INTERRUPT_PRIORITY   15

/* The highest interrupt priority that can be used by any interrupt service
routine that makes calls to interrupt safe FreeRTOS API functions.  DO NOT CALL
INTERRUPT SAFE FREERTOS API FUNCTIONS FROM ANY INTERRUPT THAT HAS A HIGHER
PRIORITY THAN THIS! (higher priorities are lower numeric values. */
#define configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY 5

/* Interrupt priorities used by the kernel port layer itself. */
#define configKERNEL_INTERRUPT_PRIORITY 		( configLIBRARY_LOWEST_INTERRUPT_PRIORITY << (8 - configPRIO_BITS) )
/* !!!! configMAX_SYSCALL_INTERRUPT_PRIORITY must not be set to zero !!!! */
#define configMAX_SYSCALL_INTERRUPT_PRIORITY 	( configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY << (8 - configPRIO_BITS) )

/* A failed kernel assertion stops the system with the usual C library message on the console. */
#define configASSERT( x ) if ((x) == 0) {taskDISABLE_INTERRUPTS(); assert(0);}

/* Let the kernel create the C library lock once the scheduler exists (freertos_libc.c) */
#define configINCLUDE_FREERTOS_TASK_C_ADDITIONS_H 1
#define FREERTOS_TASKS_C_ADDITIONS_INIT freertos_libc_init

#endif /* FREERTOS_CONFIG_H */
