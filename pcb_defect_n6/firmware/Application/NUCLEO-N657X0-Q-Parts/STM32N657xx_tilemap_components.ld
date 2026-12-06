/* Entry Point */
ENTRY(Reset_Handler)

/* Highest address of the main stack (used before the scheduler starts and by interrupts) */
_estack = ORIGIN(RAM) + LENGTH(RAM);
_sstack = _estack - _Min_Stack_Size;

_Min_Heap_Size = 0x8000;  /* C library heap (printf with floats), grows up from "end" */
_Min_Stack_Size = 0x4000; /* main stack */

/* Memories definition
 *
 * PCB defect tile-map detector with component boxes (FreeRTOS). The whole application runs from
 * internal RAM:
 *
 *   RAM         0x34000400 .. 0x341D0000  FLEXRAM + AXISRAM1 + AXISRAM2: code, data, task stacks,
 *                                         preview and screen buffers, one camera buffer
 *   (network)   0x341D0000 .. 0x34200000  activations of the component detector that do not fit
 *                                         into the 1 MB below
 *                                         (Model/my_mpools/stm32n6-app2_NUCLEO-N657X0-Q_components.mpool)
 *   (network)   0x34200000 .. 0x34300000  activations of both networks, owned by the NPU. The two
 *                                         networks run one after the other and share this memory
 *                                         (..._tilemap.mpool and ..._components.mpool)
 *   NPURAM_APP  0x34300000 .. 0x343C0000  rest of the NPU RAMs (AXISRAM3..6): the second camera
 *                                         buffer and the two overlay buffers. Not initialised by
 *                                         the startup code and only usable once the application
 *                                         has switched the NPU RAMs on.
 *
 * The weights are read in place from the external flash: tile map at 0x70380000, component
 * detector at 0x70600000. Keep the boundaries in step with the .mpool files.
 */
MEMORY
{
  RAM (xrw)             : ORIGIN = 0x34000400, LENGTH = 0x1CFC00
  NPURAM_APP (rw)       : ORIGIN = 0x34300000, LENGTH = 0xC0000
}

/* Sections */
SECTIONS
{
  /* The startup code into "RAM" Ram type memory */
  .isr_vector :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector)) /* Startup code */
    . = ALIGN(4);
  } >RAM

  /* The program code and other data into "RAM" Ram type memory */
  .text :
  {
    . = ALIGN(4);
    *(.text)           /* .text sections (code) */
    *(.text*)          /* .text* sections (code) */
    *(.glue_7)         /* glue arm to thumb code */
    *(.glue_7t)        /* glue thumb to arm code */
    *(.eh_frame)
    *(.RamFunc)        /* .RamFunc sections */
    *(.RamFunc*)       /* .RamFunc* sections */

    KEEP (*(.init))
    KEEP (*(.fini))
    KEEP (*(.keep_me))

    . = ALIGN(4);
    _etext = .;        /* define a global symbols at end of code */
  } >RAM

  .gnu.sgstubs :
  {
    . = ALIGN(4);
    *(.gnu.sgstubs*)   /* Secure Gateway stubs */
    . = ALIGN(4);
  } >RAM

  /* Constant data into "RAM" Ram type memory */
  .rodata :
  {
    . = ALIGN(4);
    *(.rodata)         /* .rodata sections (constants, strings, etc.) */
    *(.rodata*)        /* .rodata* sections (constants, strings, etc.) */
    . = ALIGN(4);
  } >RAM

  .ARM.extab   : {
    . = ALIGN(4);
    *(.ARM.extab* .gnu.linkonce.armextab.*)
    . = ALIGN(4);
  } >RAM

  .ARM : {
    . = ALIGN(4);
    __exidx_start = .;
    *(.ARM.exidx*)
    __exidx_end = .;
    . = ALIGN(4);
  } >RAM

  .preinit_array     :
  {
    . = ALIGN(4);
    PROVIDE_HIDDEN (__preinit_array_start = .);
    KEEP (*(.preinit_array*))
    PROVIDE_HIDDEN (__preinit_array_end = .);
    . = ALIGN(4);
  } >RAM

  .init_array :
  {
    . = ALIGN(4);
    PROVIDE_HIDDEN (__init_array_start = .);
    KEEP (*(SORT(.init_array.*)))
    KEEP (*(.init_array*))
    PROVIDE_HIDDEN (__init_array_end = .);
    . = ALIGN(4);
  } >RAM

  .fini_array :
  {
    . = ALIGN(4);
    PROVIDE_HIDDEN (__fini_array_start = .);
    KEEP (*(SORT(.fini_array.*)))
    KEEP (*(.fini_array*))
    PROVIDE_HIDDEN (__fini_array_end = .);
    . = ALIGN(4);
  } >RAM

  /* Used by the startup to initialize data */
  _sidata = LOADADDR(.data);

  /* Initialized data sections into "RAM" Ram type memory */
  .data :
  {
    . = ALIGN(4);
    _sdata = .;        /* create a global symbol at data start */
    *(.data)           /* .data sections */
    *(.data*)          /* .data* sections */

    . = ALIGN(4);
    _edata = .;        /* define a global symbol at data end */

  } >RAM

  /* Uninitialized data section into "RAM" Ram type memory */
  . = ALIGN(4);
  .bss :
  {
    /* This is used by the startup in order to initialize the .bss section */
    _sbss = .;         /* define a global symbol at bss start */
    __bss_start__ = _sbss;
    *(.bss)
    *(.bss*)
    *(COMMON)

    . = ALIGN(4);
    _ebss = .;         /* define a global symbol at bss end */
    __bss_end__ = _ebss;
  } >RAM

  /* User_heap_stack section, used to check that there is enough "RAM" Ram  type memory left */
  ._user_heap_stack :
  {
    . = ALIGN(8);
    PROVIDE ( end = . );
    PROVIDE ( _end = . );
    . = . + _Min_Heap_Size;
    . = . + _Min_Stack_Size;
    . = ALIGN(8);
  } >RAM

  /* Large buffers placed above the network activations in the NPU RAMs */
  .npuram_buffers (NOLOAD) :
  {
    . = ALIGN(32);
    *(.npuram_buffers)
    *(.npuram_buffers.*)
    . = ALIGN(32);
  } >NPURAM_APP

  /* Remove information from the compiler libraries */
  /DISCARD/ :
  {
    libc.a ( * )
    libm.a ( * )
    libgcc.a ( * )
  }

  .ARM.attributes 0 : { *(.ARM.attributes) }
}
