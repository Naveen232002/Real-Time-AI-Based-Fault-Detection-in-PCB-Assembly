# Tile map + component boxes on the NUCLEO-N657X0-Q (second project)

A second application for the same board and camera as `README_TILEMAP.md`. It runs the unchanged
tile-map network for the solder defects and, right after it on the same view, a second network that
puts a box around every component it recognises and writes the name of the component above the box.

**Status: runs on the board, measured there, and is the program in the flash since 29 November; the
look through the camera is still poor.** Both networks run at 20 to 21 cycles per second on the live
camera, and for pictures written into the camera buffer through the debugger the board draws the
boxes the PC computes. See *Standalone board* for what was checked of the start from flash. Through
the camera the only scene tried so far was an Arduino Mega about 11 cm away in room
light, out of focus (the lens is set for 4 to 5 cm): there the detector finds next to nothing at its
normal sensitivity. A sharp, well lit picture is the next thing to get (key `f` helps with the lens).

## Separate from the tile-map project

Nothing of the tile-map project was changed, and going back to it needs no work:

| | Tile map only (as before) | Tile map + components (this file) |
|---|---|---|
| Application | `firmware\Application\NUCLEO-N657X0-Q-TileMap\` | `firmware\Application\NUCLEO-N657X0-Q-Parts\` |
| Networks | `firmware\Model\NUCLEO-N657X0-Q-TileMap\` | the same tile-map network, plus `firmware\Model\NUCLEO-N657X0-Q-Components\` |
| Training | `tilemap\` | `components\` |
| Weights in the flash | 0x70380000 (tile map) | the same, plus 0x70600000 (components) |
| In the flash (0x70100000) | until 29 November; `release_tilemap\flash_board.ps1 -AppOnly` puts it back | since 29 November, `release_components\` |
| Tools | `tools\tilemap_*.ps1` | `tools\components_*.ps1` |

The application the board starts by itself (JP2 on 1-2) is this one since 29 November. Only the
application slot at 0x70100000 was rewritten for that: the boot loader and the weights of both
networks are shared, so either application is in place again after one programming step of
640 KB. In this application the key `c` switches the component detector off; it then analyses every
camera frame like the tile-map-only application.

## What the component network is

YOLOv8n (COCO weights from Ultralytics, 3.0 million parameters) trained here at 384 x 384 on the
dataset [ParsaVictor/pcb-component-detection](https://huggingface.co/datasets/ParsaVictor/pcb-component-detection)
(the same author as the solder-defect dataset; 458 boards, 108 000 labelled components, for research
and development use, see `components\cards\dataset\LICENSE.md`). 13 classes:

Resistor, Capacitor, Electrolytic Capacitor, IC, Inductor, Diode, LED, Transistor, Oscillator,
Connector, Switch/Button, Other, Marker.

The names are component *types*. The network does not read designators (R12) or part numbers.
`Marker` is not shown: it is not a component and the network finds it badly.

## Accuracy on the PC

Measured with the quantised network (int8) and the post-processing of the firmware on the 46 boards
of the dataset's test split, which took no part in the training or in the choice of the thresholds.
Three view scales: the whole 1024-pixel tile scaled to 384 x 384 (parts small, like the whole board
under the camera), a quarter of it, and a sixteenth (parts large, like a zoomed view).

A labelled part is *found* when a box overlaps it by at least half, and *named* when that box also
carries its class. A box is *on nothing* when it overlaps no labelled part by half.

| View | Labelled parts | Found | Found and named right | Boxes drawn | on a part, right name | on a part, wrong name | on nothing |
|---|---:|---:|---:|---:|---:|---:|---:|
| whole tile (parts small) | 10 244 | 42 % | 33 % | 7 579 | 45 % | 11 % | 43 % |
| quarter | 10 418 | 59 % | 48 % | 11 705 | 42 % | 10 % | 48 % |
| sixteenth (parts large) | 5 609 | 66 % | 54 % | 6 534 | 46 % | 11 % | 43 % |

Per class, quarter and sixteenth views together:

| Class | Labelled | Found | Named right | Boxes with this name | of them right |
|---|---:|---:|---:|---:|---:|
| IC | 1 485 | 83 % | 80 % | 1 604 | 74 % |
| Electrolytic Capacitor | 1 315 | 95 % | 64 % | 1 290 | 65 % |
| Capacitor | 4 349 | 64 % | 53 % | 5 606 | 41 % |
| Resistor | 6 735 | 53 % | 48 % | 8 112 | 40 % |
| Connector | 434 | 38 % | 36 % | 410 | 38 % |
| Transistor | 328 | 55 % | 35 % | 413 | 28 % |
| Oscillator | 36 | 97 % | 33 % | 46 | 26 % |
| Other | 176 | 65 % | 27 % | 166 | 28 % |
| Diode | 404 | 44 % | 17 % | 427 | 16 % |
| LED | 57 | 91 % | 12 % | 29 | 24 % |
| Inductor | 422 | 39 % | 4 % | 60 | 25 % |
| Switch/Button | 17 | 41 % | 18 % | 76 | 4 % |

In words: ICs and electrolytic capacitors are found and named reliably; resistors and capacitors
are found in about half to two thirds of the cases when they are large enough in the picture, and
sometimes take each other's name; the names of the other classes cannot be trusted. Many of the
boxes "on nothing" are real parts that the dataset does not label or that are cut by the edge of
the view, so the picture on the screen is better than that column suggests. On the val split,
on which the thresholds were chosen, all figures are about five points higher.

![Boxes on six views of boards the network has not seen](components/results/examples_test.jpg)

Six views of test-split boards with the boxes of the quantised network (R resistor, C capacitor,
IC, X oscillator, J connector, D diode).

### On pictures of the board camera

The only camera pictures available while this was written are those of the earlier board check
(`bringup\tilemap\verify\board_1`, an NXP FRDM board in dim light, lens 4 to 5 cm above the board).
They are darker, noisier and more slanted than anything in the dataset, and they carry no labels,
so there is no figure, only this picture:

![Boxes on three pictures of the board camera](components/results/examples_camera.jpg)

The whole view and two sections at 300 %: the ICs, the jumper positions, several capacitors and
resistors get a box with the right name; most of the smallest parts (0402) get none, and a voltage
regulator is called a connector. More light, a camera looking straight down and a sharp picture
help; the keys `,` and `.` make the detector less or more sensitive while it runs.

A second training round on views that imitate such pictures (`components\make_camera_views.py`,
run `v8n_384_camera`) did not find more on these pictures and lost two points on the dataset, so
the first network (`v8n_384`) is the one that is installed.

## Measured on the board

| | Tile map | Component detector |
|---|---:|---:|
| Operations per pass | 0.83 GMAC | 1.69 GMAC |
| NPU steps | 60, one with CPU help | 97, four with CPU help, none on the CPU alone |
| Frame hand-over | 1.3 ms | 1.3 ms |
| Network pass on the NPU | 16.1 ms | 27.2 ms (largest 30.2 ms) |
| After the network | 0.2 ms | 2.0 ms (thresholds, boxes, double boxes) |
| Weights in the flash | 1.49 MB at 0x70380000 | 2.99 MB at 0x70600000 |
| Activations | 1008 KB at 0x34200000 | the same 1008 KB, plus 162 KB at 0x341D0000 |

One cycle is tile map, then component detector: 48 to 50 ms, so both are evaluated 20 to 21 times per
second while the camera delivers 30 frames (the console counts the frames the tile map did not see as
"skipped"). Processor load 30 %. With the component detector switched off (key `c`) the tile map is
back at 30 frames per second and 17.6 ms from frame to result, as in the tile-map-only application.
The two networks share the activation memory, which is why they cannot run at the same time. The
application uses 1.76 MB of its 1.90 MB of RAM (92.7 %); there is no room for a preview larger than 288 x 288.

### The board against the PC

36 views of the val split were written into the camera buffer of the running application
(`tools\parts_inject.py`), and the list of components the board printed was compared with the boxes
of the quantised network on the PC: the board drew 402 boxes, the PC 433; 95.5 % of the board's boxes
have a twin on the PC (overlap 0.7 or more) and 97.4 % of those carry the same name. The NPU rounds
a little differently from the PC, and boxes whose score sits at the threshold come and go with that.

![USB preview of the board for six dataset views](bringup/components/inject/sheet.jpg)

The USB preview of the board for six of these views, as drawn by the firmware (enlarged twice).

![USB preview with defects and components](bringup/components/inject_defects/sheet.jpg)

Pictures of the solder-defect dataset shown the same way: the tile map marks the defects as before
(orange: excess solder), the component detector adds its boxes where there are components.

## Run it

Board in development boot mode (JP2 / BOOT1 on 2-3, then unplug and replug), ST-LINK (CN10) and
user USB (CN8) connected. From `pcb_defect_n6`:

```
powershell -ExecutionPolicy Bypass -File tools\components_flash_weights.ps1
powershell -ExecutionPolicy Bypass -File tools\components_build_run.ps1 -Run -Seconds 20
```

The first line writes the weights of the component network to 0x70600000 (once per compiled
network; the tile-map weights and the application in the flash are not touched). The second builds
the application, loads it into RAM and prints its console for 20 s. If the component weights are
missing or belong to another build, the application says so and runs as the tile-map-only one.

- **Preview**: USB camera "STM32 uvc", 288 x 288. Every component has a thin box in the colour of its
  class; the name stands above the box, written in full where the box is wide enough and as R, C,
  EC, IC, L, D, LED, Q, X, J, SW or ? otherwise. Defect tiles and their labels are drawn over the
  boxes as before. Status line: NPU times of the two networks, cycles per second, zoom, number of
  parts, defects.
- **Console** (ST-LINK virtual COM port, 115200 8N1): the line of the tile map every second, and
  below it the times of the component detector and the number of boxes per class.
- **Keys**, in addition to those of the tile-map application (`+ - w a s d 1..9 0 ?`):

| Key | Effect |
|-----|--------|
| `c` | component boxes with names -> boxes only -> off -> with names |
| `,` `.` | fewer / more boxes: all class thresholds up / down by half a logit per step (-4 .. +4) |
| `l` | list the components of the newest frame: name, score, box in pixels of the 384 x 384 picture |
| `f` | focus aid on / off: a sharpness number and its best value so far in the top left corner of the preview; turn the lens until the number is largest |

Back to the tile-map-only version: `release_tilemap\flash_board.ps1 -AppOnly` (JP2 on 2-3 for
that), then JP2 on 1-2, unplug and replug.

### If the camera does not start

The application tries four times, prints what the connection looks like and then runs without the
camera on a *test picture*: the content of its camera buffer, black at first, shown and analysed 30
times per second. `tools\parts_inject.py picture.jpg --previews folder --compare` writes a picture
into that buffer through the debugger, asks the board for its list of components and saves the USB
preview. This is how the figures above were measured.

The report on the console reads the two I2C lines of the camera connector left alone and with the
weak pull-ups of the processor, and searches the bus:

| Lines left alone | with weak pull-ups | Meaning |
|---|---|---|
| high | high | the bus is powered; if no device answers at 0x1A the sensor itself is silent |
| low | high | nothing is connected to the lines: flat cable out or without contact |
| low | low | the lines are held down: module connected but without supply, or the cable in askew |

On 29 November the result was low / low and no device, with this application and with the tile-map
one, after a power cycle. Reseating the flat cable at both ends (power off, open both latches, push
the cable in straight, close the latches) brought the camera back.

### First look through the camera

`tools\parts_live.py 0 5 4 6 2 8 --output bringup\components\live\mega_default` types view keys, takes
the picture the networks see out of the running application and draws the board's own list of
components on it:

![An Arduino Mega through the camera, out of focus](bringup/components/live/mega_default.jpg)

The whole view and five sections at 300 % of an Arduino Mega 11 cm below the lens, in room light,
with the lens focused for 4 to 5 cm. At the normal sensitivity the board reports 0 to 2 parts per
view; the microcontroller in the middle scores 48 % where an IC needs 62 %. Two steps more sensitive
(key `.` twice) it gets its box together with a few resistors and capacitors; four steps more, 31
boxes appear and several of them are wrong. This says more about the picture than about the
network: the lens has to be focused for the working distance and the board needs more light.

## Standalone board

```
powershell -ExecutionPolicy Bypass -File tools\components_release.ps1
powershell -ExecutionPolicy Bypass -File release_components\flash_board.ps1 -AppOnly
```

The first line builds and signs the application, checks the memory map (application RAM against the
memory of the networks, the image against the boot loader that copies it, the three areas of the
flash against each other) and fills `release_components\`. The second writes the application to
0x70100000 (JP2 on 2-3, ST-LINK connected); without `-AppOnly` it also writes the boot loader and the
weights of both networks, which is what an empty board needs.

Done on 29 November, and checked as far as it goes without moving the jumper:

- All four areas were read back from the flash and are identical to the files of
  `release_components\`: boot loader (0x70000000), application (0x70100000, 645 184 bytes with its
  header), tile-map weights (0x70380000), component weights (0x70600000).
- `tools\board_boot_check.py` fills the place of the application in the RAM with a pattern, puts the
  boot loader into the RAM and starts it, as the boot ROM does in flash boot mode. The boot loader
  copied the application out of the flash and it ran: both networks at 21 cycles per second on the
  live camera, the RAM identical to the signed file up to the variables of the application
  (`bringup\components\release_boot_check.log`, preview `release_boot_check_preview.png`).
- Not yet seen: the power-up with JP2 on 1-2, in which the boot ROM reads the boot loader out of the
  flash. The same boot loader at the same address started the tile-map application that way.

What was in the application slot before (the tile-map application, identical to
`release_tilemap\2_application_sign.bin`) is also kept as
`release_components\backup_before_standalone\flash_0x70100000_640KB.bin`.

### Showing it

1. Once: unplug the board, move JP2 (BOOT1) from 2-3 to 1-2. JP1 stays on 1-2.
2. Camera module on its flat cable, seated straight at both ends (plug it with the board unpowered).
3. ST-LINK connector CN10 to the PC: this powers the board, the application starts within two
   seconds and the green LED blinks. User USB connector CN8 to the PC: this carries the picture.
4. Windows Camera app, switch to the camera "STM32 uvc" (the button for changing the camera, if the
   PC has a camera of its own). Only one program can have the camera open.
5. Optional, for the keys: a serial terminal on the "STLink Virtual COM Port", 115200 8N1.

The board has to lie component side up, in good light, with the lens focused for its distance (key
`f`). Development builds need JP2 on 2-3 again: with JP2 on 1-2 the debugger cannot load anything.

## How it is built

- **Schedule**: the inference task copies the newest camera frame into the tile-map network, runs
  it and evaluates the tile map as before; then it copies the newest frame into the component
  network, runs it and decodes the boxes. It does not wait for the next camera frame after that: a
  newer one is always waiting.
- **Network output**: the graph ends at the last convolutions of the YOLOv8 head, six int8 maps for
  cells of 8, 16 and 32 pixels (class logits and box logits). Everything behind them runs in
  `Src\components_postprocess.c` on the few cells that carry a component: class thresholds as int8
  comparisons, a temporal filter of the class scores, box sides from the 16-bin distributions,
  suppression of double boxes.
- **Checked on the PC**: `components\host_check.py` compiles that C file with the PC's gcc and
  compares its boxes with those of the Python reference used for all accuracy figures
  (`components\postprocess.py`): 300 views, 2689 boxes, no difference.
- **Quantisation**: as for the tile map. The box logits get the range that cells with a component
  need (`components\box_ranges.py`); left to the calibration it would be six times coarser.
- **Camera start**: tries again when the sensor does not answer, reports the state of the bus and goes
  on with the test picture, where the tile-map application stops with an assertion.

## Files

| Path | Content |
|------|---------|
| `firmware\Application\NUCLEO-N657X0-Q-Parts\` | the application: as the tile-map one, plus `Src\app_components.c` (second network), `Src\components_postprocess.c` (boxes), changes in `app_inference.c`, `app_display.c`, `app_console.c`, `app.c`, `app_camera.c`; linker script `STM32N657xx_tilemap_components.ld` |
| `firmware\Model\NUCLEO-N657X0-Q-Components\` | compiled component network, weights, `components_thresholds.h`, `components_weights.h` |
| `firmware\Model\my_mpools\stm32n6-app2_NUCLEO-N657X0-Q_components.mpool`, `firmware\Model\user_neuralart_components.json` | memory layout and compiler profile of the component network |
| `components\` | dataset download, views, training, quantisation, evaluation, compilation, PC check of the firmware post-processing; `results\` measurements and pictures; `runs\` the trained networks |
| `tools\components_build_run.ps1`, `tools\components_flash_weights.ps1` | build and load, write the component weights |
| `tools\components_release.ps1`, `release_components\` | build, sign and check the application for the start from flash; the files for the flash and `flash_board.ps1` |
| `tools\board_boot_check.py` | try the start from flash without moving the jumper: the boot loader started by the debugger |
| `tools\parts_inject.py` | show pictures to the running application through the debugger, collect its list and preview |
| `tools\parts_live.py` | type view keys, take the camera picture out of the running application, draw the board's list on it |
| `bringup\components\` | console logs and previews of the board runs |

The folder name of the application is short on purpose: with the paths of the USB library the build
is at the 260-character limit of Windows.

## Train and deploy again

From `pcb_defect_n6\components`, with `..\.venv\Scripts\python.exe`:

```
python download_dataset.py                       the published tiles (860 MB)
python make_views.py                             384 x 384 views at the scales of the camera
python train.py --name v8n_384                   45 epochs, about 95 minutes on an RTX 3060
python export_quantize.py --run v8n_384 --name components_v8n_384
python build_for_n6.py --model onnx\components_v8n_384_int8.onnx
python evaluate.py --model onnx\components_v8n_384_int8.onnx --choose-thresholds --install
python evaluate.py --model onnx\components_v8n_384_int8.onnx --split test
python host_check.py --model onnx\components_v8n_384_int8.onnx
```

then `tools\components_flash_weights.ps1` and `tools\components_build_run.ps1 -Run`.
