/*
 * Interrupt handlers of the PCB defect tile-map detector.
 *
 * SVC, PendSV and SysTick are provided by the FreeRTOS port. The handlers of the USB device, of the
 * DMA2D (screen composition) and of the NPU live in the libraries that own those peripherals
 * (Middlewares/screenl and Middlewares/stedgeai-lib).
 */

#include <stdio.h>

#include "stm32n6xx_hal.h"
#include "stm32n6xx_it.h"

#include "cmw_camera.h"

/* A fault stops the system; the message helps when only the console is connected */
static void fault_stop(const char *name)
{
  __disable_irq();
  printf("\r\n*** %s, CFSR=0x%08lx HFSR=0x%08lx BFAR=0x%08lx MMFAR=0x%08lx\r\n", name, (unsigned long) SCB->CFSR,
         (unsigned long) SCB->HFSR, (unsigned long) SCB->BFAR, (unsigned long) SCB->MMFAR);
  while (1)
  {
  }
}

void NMI_Handler(void)
{
}

void HardFault_Handler(void)
{
  fault_stop("HardFault");
}

void MemManage_Handler(void)
{
  fault_stop("MemManage fault");
}

void BusFault_Handler(void)
{
  fault_stop("BusFault");
}

void UsageFault_Handler(void)
{
  fault_stop("UsageFault");
}

void SecureFault_Handler(void)
{
  fault_stop("SecureFault");
}

void DebugMon_Handler(void)
{
  while (1)
  {
  }
}

/******************************************************************************/
/*                 STM32N6xx Peripherals Interrupt Handlers                   */
/******************************************************************************/
void CSI_IRQHandler(void)
{
  HAL_DCMIPP_CSI_IRQHandler(CMW_CAMERA_GetDCMIPPHandle());
}

void DCMIPP_IRQHandler(void)
{
  HAL_DCMIPP_IRQHandler(CMW_CAMERA_GetDCMIPPHandle());
}
