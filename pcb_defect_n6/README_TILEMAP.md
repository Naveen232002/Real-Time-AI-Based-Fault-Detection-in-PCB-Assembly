# PCB defect tile map: 30 frames per second on the NUCLEO-N657X0-Q (FreeRTOS)

A second detector for the same board and camera as `README.md`, built for speed and to run
entirely on the STM32N6. Instead of the published YOLO26m (20 MB of weights at 256x256), a small
network trained here on the same dataset answers one question per tile: the 384x384 view is cut
into 24 x 24 tiles of 16 pixels, and for each tile the network gives a score for each of the nine
defect classes. One pass takes 16 ms on the NPU, so every camera frame is analysed.

**Status: runs on the board and was measured there**, loaded into RAM in development boot mode
(JP2 on 2-3). Only the network weights were written to the flash (0x70380000 and above); the
program the board starts from flash was not touched. Booting this application from flash is
prepared (`release_tilemap\`) but has not been tried.

## Measured on the board

| | |
|---|---|
| Camera | 30 frames/s (IMX335, 2592x1944, centre square scaled to 384x384) |
| Analysed | 30 frames/s, no frame skipped |
| Frame hand-over to the network (442 KB) | 1.4 ms |
| Network pass on the NPU | 16.1 ms |
| Tile filter, thresholds, grouping | 0.2 ms |
| End of camera frame to result | 17.6 ms |
| Processor load, all tasks | 29 % |
| RAM | application 1.3 MB, network 1.0 MB, camera and overlay buffers 0.74 MB, of 3.75 MB |

The camera is the limit: one frame takes 33.3 ms to arrive, the analysis 17.6 ms of it.

## Accuracy

Measured with the 687 pictures of the dataset's val split, which took no part in the training,
in the choice of the thresholds or in the calibration of the quantisation (both use the test
split). Every picture is looked at in two ways: as a **whole picture** scaled to 384x384, and as
its four **quarters**, each scaled to 384x384. The quarters show everything twice as large, which
is what zooming in with the camera does.

A labelled defect counts as *found* when at least one tile inside its box is flagged with its
class. A *false alarm* is a group of connected flagged tiles that touches no box of its class.

### Measured on the board

Every view was written into the network input of the running application through the debugger,
computed by the NPU, and the tile map read back (`tools\board_inject.py`, 0.7 s per view; the
thresholds of the firmware were then applied to the board's maps on the PC). These figures
therefore contain everything the board does to the numbers. They do not contain the camera, the
lens and the light, and not the firmware's temporal filter, which needs a sequence of frames.

|  | Whole picture | Quarters (2x closer) |
|---|---:|---:|
| Labelled defects found, with the right class | 489 of 734 (67 %) | 601 of 771 (78 %) |
| False alarms (groups of tiles on no label of their class) | 32 in 687 views | 160 in 2748 views |
| Views with a defect that raise an alarm | 194 of 254 (76 %) | 357 of 413 (86 %) |
| Views without a defect that raise an alarm | 8 of 433 (2 %) | 60 of 2222 (3 %) |

Per class, defects found of those labelled:

| Class | Whole picture | false alarms | Quarters (2x closer) | false alarms |
|---|---:|---:|---:|---:|
| insufficient solder | 172 of 187 (92 %) | 14 | 187 of 199 (94 %) | 31 |
| excess solder | 74 of 111 (67 %) | 7 | 92 of 112 (82 %) | 42 |
| solder bridge | 138 of 181 (76 %) | 5 | 175 of 200 (88 %) | 38 |
| solder void | 7 of 104 (7 %) | 5 | 41 of 104 (39 %) | 11 |
| missing component | 45 of 74 (61 %) | 0 | 51 of 76 (67 %) | 2 |
| shifted component | 25 of 31 (81 %) | 1 | 23 of 29 (79 %) | 13 |
| burn | 17 of 31 (55 %) | 0 | 20 of 36 (56 %) | 19 |
| damage | 11 of 15 (73 %) | 0 | 12 of 15 (80 %) | 4 |
| oxidation | no example | 0 | no example | 0 |

`solder_void` is only found when it is large in the picture, `burn` and `missing_component` in
about six cases out of ten. `oxidation` cannot be judged: the dataset has no example of it
outside the training split, and its threshold is set high for that reason.

![Tile maps computed by the board for eight quarter views](tilemap/results/board_val_zoom2_examples.png)

Tile maps computed by the board for eight quarter views of the val split: tinted tiles and
coloured frames are the board's result, thin white frames the labels of the dataset.
(`tools\board_map_figure.py board_val_zoom2` draws this sheet.)

### The same views through the other forms of the network

| Network | Whole picture: found | false alarms | tile mAP | Quarters (2x closer): found | false alarms | tile mAP |
|---|---:|---:|---:|---:|---:|---:|
| float network on the PC | 493 (67.2 %) | 34 | 0.801 | 603 (78.2 %) | 163 | 0.687 |
| int8 graph compiled for the NPU, run on the PC | 485 (66.1 %) | 30 | 0.778 | 593 (76.9 %) | 152 | 0.687 |
| **NPU on the board** | 489 (66.6 %) | 32 | - | 601 (78.0 %) | 160 | - |

int8 tile maps, board against PC (1 step = 1/16 logit):

| Views | identical | within 1 step | within 4 steps | largest difference | mean difference |
|---|---:|---:|---:|---:|---:|
| Whole picture | 14 % | 40 % | 83 % | 24 steps | +0.07 logit |
| Quarters (2x closer) | 13 % | 38 % | 80 % | 31 steps | +0.08 logit |

Quantisation and the NPU cost next to nothing in detections. The board's int8 maps are not
bit-identical to those of the compiled graph run on the PC (different rounding inside the NPU),
but four values out of five are within a quarter of a logit, the numbers of defects found agree
within 2 % and the false alarms within 8 groups.

### Next to the YOLO26m of `README.md`

| | YOLO26m at 256x256 (`README.md`) | Tile map at 384x384 (this file) |
|---|---:|---:|
| Weights | 19.5 MB | 1.49 MB |
| One picture on the board | not run on the board; a few hundred ms expected | 16.1 ms, measured |
| Whole picture: defects found / alarms that are right | 59 % / 91 % | 67 % / 94 % |
| Quarters (2x closer): defects found / alarms that are right | 87 % / 81 % | 78 % / 79 % |
| Where the defect is | box | tiles of 16 x 16 pixels (1/24 of the view) |

The two columns are not measured with the same yardstick: a YOLO box must overlap the labelled
box by half to count, a tile only has to lie inside it; and the YOLO figures come from the
compiled graph on the PC, the tile-map figures from the board. As a rule of thumb: the small
network sees about as much as the large one on whole pictures, less on close-ups, and it answers
thirty times per second.

## Run it

Board in development boot mode (JP2 / BOOT1 on 2-3), ST-LINK (CN10) and user USB (CN8) connected.
From `pcb_defect_n6`:

```
powershell -ExecutionPolicy Bypass -File tools\tilemap_build_run.ps1 -Run -Seconds 20
```

builds the application, loads it into RAM through the ST-LINK, starts it and prints its console
for 20 s. The application stays running until the next reset or power cycle. The network weights
are already in the flash; `tools\tilemap_flash_weights.ps1` writes them again after the network
was changed. The application compares the CRC-32 of the weights it finds there with the one of
its build and refuses to start with other weights (the console says so every two seconds).

- **Preview**: the board is the USB camera "STM32 uvc", 288x288. Open it with the Windows Camera
  app, VLC or OBS. Flagged tiles are tinted in the colour of their class, each group of tiles is
  outlined and labelled with class and score, the bottom line shows the NPU time, the analysed
  frames per second, the zoom and the number of defect groups.
- **Console**: ST-LINK virtual COM port, 115200 8N1 (MobaXterm: Session > Serial). One line per
  second with the measured times, the groups found, and every ten seconds the FreeRTOS task table.
- **Keys** typed in that terminal move the window of the sensor that is analysed:

| Key | Effect |
|-----|--------|
| `+` `-` | zoom in / out in steps of 1.25, from 100 % (largest square, 1944 sensor pixels) to 506 % (384 sensor pixels, no scaling) |
| `w` `a` `s` `d` | move the window by a quarter of its size |
| `1` .. `9` | one of 3 x 3 sections of the picture at 300 %, laid out like a numeric keypad (`7 8 9` is the top row) |
| `0` | back to the whole picture |
| `?` | list the keys and show the current view |

- **LEDs**: green blinks (heartbeat timer), red is on while a defect group is reported.

### Framing decides the result

The network was trained on close-up pictures in which a solder joint or a small part spans
roughly 5 to 15 % of the picture width. With the lens of the B-CAMS-IMX (3.24 mm, 2 um pixels) the
side of the analysed square on the board is about `1.2 x distance x 100 / zoom`:

| Distance | Zoom 100 % | Zoom 300 % (keys 1..9) | Zoom 506 % |
|---------:|-----------:|-----------------------:|-----------:|
| 13 cm | 15.6 cm, 0.41 mm per network pixel | 5.2 cm, 0.14 mm | 3.1 cm, 0.08 mm |
| 8 cm | 9.6 cm, 0.25 mm | 3.2 cm, 0.08 mm | 1.9 cm, 0.05 mm |

A 0.5 mm solder joint is one pixel at 13 cm and zoom 100 %: nothing to find. Zoom in until the
joints are 10 to 40 network pixels wide, and refocus the lens for the working distance (turn the
M12 lens until the preview is sharp; set for a distant scene it blurs a board at 10 to 13 cm).
Even, diffuse light helps. Exposure and white balance are measured on the window that is
analysed, so a zoomed view is exposed for what it shows; after a change of view the exposure
settles within about ten frames (0.3 s, measured between a dark and a bright section).

![Six views of the same scene](bringup/tilemap/tour/tour.png)

Six views of one scene, taken from the USB preview with `tools\board_tour.py` (an Arduino Mega
standing 13 cm in front of the camera in dim light, lens not refocused): the whole picture, three
sections at 300 %, 469 % and a section of the wall behind. Every view is analysed at 30 frames per
second. This shows the views and the exposure at work, not the accuracy: the board is blurred and
has no known defect.

## How it is built

### Tasks

| Task | Priority | Woken by | Job |
|------|---------:|----------|-----|
| `camera` | 30 | start of frame (binary semaphore from the DCMIPP interrupt) | exposure and white balance update; applies a new view |
| `irq` (screen library) | 28 | USB interrupt | USB device stack |
| `inference` | 26 | end of frame (task notification from the DCMIPP interrupt) | copy the newest frame, run the NPU, filter/threshold/group the tile map |
| `ud` (screen library) | 18 | display task | blend preview and overlay (DMA2D), convert to YUV, hand to USB |
| `display` | 16 | result in the mailbox (queue of length 1) | draw the overlay into the back buffer, swap |
| `console` | 6 | key in the queue filled by the USART interrupt | view commands |
| `monitor` | 4 | every second (`vTaskDelayUntil`) | statistics, console report, task table |
| `Tmr Svc` | 2 | software timer | heartbeat LED |
| `IDLE` | 0 | | puts the processor to sleep (WFI) |

Other kernel objects: an event group for the start-up order (display, network and camera ready)
and the "defect present" state, a mutex around the console, a mutex around the statistics shared
by the inference and monitor tasks. Everything is statically allocated; the kernel has no heap.
The NPU runtime uses its FreeRTOS port: the inference task sleeps on a semaphore while the NPU
works, so the 16 ms of the network pass cost no processor time.

### Capture pipeline

The network pipe of the DCMIPP runs continuously and writes alternately into two buffers
(hardware double-buffer mode). The capture therefore never waits for the network: while the NPU
works on frame n, frame n+1 is already arriving in the other buffer. At the end of each frame the
interrupt handler records which buffer holds the newest complete picture and notifies the
inference task, which copies it into the network input (1.4 ms) and starts the NPU. A buffer is
overwritten one frame period after its picture became the newest, and the task takes the newer
picture if one was completed during the copy, so a picture is never a mix of two frames. If the
network were slower than the camera, frames would be skipped (counted in the console report)
instead of queueing up.

The preview pipe writes 288x288 RGB565 directly into the preview layer. Both pipes look at the
same window of the sensor; a view change rewrites crop and scaling right after a start of frame,
and the DCMIPP applies it at the next one. The area on which the ISP measures exposure and white
balance moves with the window.

### Memory

| Region | Range | Use |
|--------|-------|-----|
| application | 0x34000400 - 0x34180000 | code, data, task stacks, preview and screen buffers, camera buffer A; 1.3 MB used of 1.5 MB |
| (reserved) | 0x34180000 - 0x34200000 | weights of networks compiled with the profile `tilemap_ram` (weights in RAM, nothing in flash) |
| network | 0x34200000 - 0x34300000 | activations, 1008 KB |
| buffers | 0x34300000 - 0x343C0000 | camera buffer B and the two overlay buffers, 756 KB |
| flash | 0x70380000 - 0x704FE000 | network weights, 1.49 MB, read in place by the NPU |

`STM32N657xx_tilemap.ld` and `Model\my_mpools\stm32n6-app2_NUCLEO-N657X0-Q_tilemap.mpool` must
agree on these boundaries. Reading the weights from flash costs nothing measurable here: 11.04 ms
against 11.01 ms from RAM for the smaller network variant.

### The network

YOLOv8n backbone (COCO weights from Ultralytics) with the first step of its feature pyramid: the
stride-32 features go through the pooling block, are upsampled and merged with the stride-16
features; a 3x3 block and a 1x1 convolution give 9 logits per tile. 1.57 million parameters,
0.83 GMAC, all of it on the NPU (60 steps, one of them with a little CPU help for the upsampling).
Trained for 160 epochs at 384x384 on the 3836 training pictures with random zoom (30 to 100 % of
the picture side), mirror and rotation, lighting, colour, blur and noise changes, focal loss on
the tile labels derived from the boxes. Quantised to int8 with onnxruntime (QDQ, per-channel,
99.999 % percentile calibration on 300 test-split pictures); the output logits are quantised over
-8..8 and compared with int8 thresholds, so there is no floating-point tail.

## Files

| Path | Content |
|------|---------|
| `firmware\Application\NUCLEO-N657X0-Q-TileMap\` | the FreeRTOS application: `Src\main.c` (board), `app.c` (system, monitor), `app_camera.c`, `app_inference.c`, `app_display.c`, `app_console.c`, `freertos_bsp.c`; settings in `Inc\app_config.h` |
| `firmware\Model\NUCLEO-N657X0-Q-TileMap\` | compiled network, weights, `tilemap_thresholds.h`, `tilemap_weights.h` (address, size and CRC-32 of the weights) |
| `firmware\Middlewares\FreeRTOS\` | kernel 10.6.2, Cortex-M55 port (from ST's x-cube-n6-camera-capture) |
| `tilemap\` | training, evaluation, quantisation and deployment scripts; `runs\` checkpoints, `onnx\` models, `results\` measurements (`accuracy_tables.py` prints the tables of this file from them) |
| `tools\tilemap_build_run.ps1`, `tilemap_flash_weights.ps1`, `tilemap_release.ps1` | build and load, write the weights, prepare the standalone files |
| `tools\board_run.py`, `board_console.py`, `board_gdb.py`, `board_debug.py` | load into RAM, console with keys, look at a running or a starting application |
| `tools\board_inject.py`, `board_map_figure.py` | run dataset pictures through the network on the board, draw the result |
| `tools\board_tour.py` | type view keys, save the USB preview and the console report of every view in one sheet |
| `bringup\tilemap\` | console log of the final build, preview pictures |
| `release_tilemap\` | boot loader, signed application, weights and `flash_board.ps1` for a standalone board |

Changes outside the new folders: `Middlewares\screenl\Src\scrl_usb.c` is used as it is (its
FreeRTOS mode); `Model\user_neuralart_NUCLEO-N657X0-Q.json` has the two new profiles.

## Train or change the network

From `pcb_defect_n6\tilemap`, with `..\.venv\Scripts\python.exe` (uses the GPU):

```
python train.py --name fpn_384_e160 --arch fpn --epochs 160     # about 90 minutes on an RTX 3060
powershell -ExecutionPolicy Bypass -File deploy.ps1 -Run fpn_384_e160
powershell -ExecutionPolicy Bypass -File ..\tools\tilemap_flash_weights.ps1
powershell -ExecutionPolicy Bypass -File ..\tools\tilemap_build_run.ps1 -Run
python ..\tools\board_inject.py --split val --zoom 2 --count 0   # accuracy measured on the board
```

`deploy.ps1` exports and quantises the run, compiles it for the NPU, measures the compiled graph on
the PC and writes the class thresholds for the firmware (`-Beta 0.5` for fewer false alarms,
`-Beta 2` for fewer missed defects). `--arch p4` is the backbone without the pyramid step: 11 ms
instead of 16 ms on the NPU, less accurate.

ST Edge AI maps a SiLU activation to the NPU only if it can fit its lookup table; when it cannot,
that layer runs in float on the CPU and costs many milliseconds. `build_for_n6.py` reports such a
layer with the option for `export_quantize.py` that widens its output range a little, which cures it.

## Standalone board

`tools\tilemap_release.ps1` builds and signs the application and fills `release_tilemap\`;
`release_tilemap\flash_board.ps1` programs boot loader, application and weights. **This replaces
the program the board starts from flash today** and has not been tried; afterwards JP2 goes back
to 1-2 and the board is power-cycled. The YOLO26m detector of `README.md` (`release\`) uses the
same flash addresses, 0x70380000 for its weights included: only one of the two can be in the
flash, and after programming the other one `tools\tilemap_flash_weights.ps1` has to run again
before this application starts.

## Good to know

- **After the flash was programmed** through the debugger, the flash controller of an application
  that is loaded without a power cycle gets no answer (every application, ST's included), and a
  reset does not help. The application detects this, powers the core domain down once through
  Standby mode with the watchdog as alarm clock, and `board_run.py` loads it a second time. The
  console shows `external flash: no answer (-5), restarting through Standby`. Unplugging the board
  for a moment does the same.
- A debugger connection "under reset" with the processor's access port selected
  (`STM32_Programmer_CLI -c port=SWD mode=UR ap=1`) leaves the debug port closed until
  `-c port=SWD mode=UR -hardRst`. `board_run.py` handles both cases.
- The dataset has no `oxidation` example outside its training split: that class is untested.
- The dataset is licensed for research and education; the backbone weights are Ultralytics'
  YOLOv8n (AGPL-3.0).
