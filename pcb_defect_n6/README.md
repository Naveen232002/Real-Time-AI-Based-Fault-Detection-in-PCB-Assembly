# PCB solder defect detection on NUCLEO-N657X0-Q + B-CAMS-IMX

> **A second, much faster detector for the same board and camera is described in
> `README_TILEMAP.md`:** a small tile-map network under FreeRTOS that analyses all 30 camera frames
> per second and was measured on the board. This file is about the original YOLO26m port, which
> has not run on the board. Both use the same flash addresses, so only one of them can be
> programmed at a time.
>
> **A third project adds labelled boxes around the components to the tile map; it is described in
> `README_COMPONENTS.md`.** It is a separate application next to the tile-map one, which stays as
> it is.

Runs the Hugging Face model
[ParsaVictor/pcb-solder-defect-detection-yolo26](https://huggingface.co/ParsaVictor/pcb-solder-defect-detection-yolo26)
(YOLO26m, 9 classes) on the STM32N6 Neural-ART NPU, with the IMX335 camera as input and a USB
webcam stream (boxes, class, confidence, inference time) as output. The firmware is ST's
`STM32N6-GettingStarted-ObjectDetection` v2.3.1, adapted for this model.

**Status: built, signed and checked on the PC. It has not run on a board yet** (no ST-LINK was
connected while this was prepared), so the first power-up is the real test. See "First run".

## What had to give

The model was trained and published for 800x800 pictures. The Nucleo has no external RAM: 3.75 MB of
internal RAM must hold the application and every intermediate result of the network (MB and KB are
binary units throughout, as in ST's tools).

| Input size | Activation RAM needed | Fits on the Nucleo | mAP50 (float, val split) |
|-----------:|----------------------:|--------------------|-------------------------:|
| 800 (as published) | about 22 MB (scaled from 256) | no | 0.911 (Ultralytics validator) |
| 320 | about 3.5 MB (scaled from 256) | no | 0.828 |
| 288 | 2.85 MB | no (0.9 MB would be left for a 1.2 MB application) | 0.759 |
| **256** | **2.25 MB** | **yes, with the memory layout of this project** | **0.701** |
| 224 | 1.67 MB | yes | 0.552 |

So the board runs the original weights at 256x256. Everything else in this project is about losing as
little as possible on top of that.

## Accuracy to expect

Measured on the PC with the graph that ST Edge AI compiled (`firmware/Model/st_ai_output/*_OE_*.onnx`),
fed with uint8 RGB pictures the way the camera feeds the board, on the 687 pictures of the dataset's
val split. The NPU does not compute bit-identical numbers, so treat these as estimates.

| Network | View | mAP50 | mAP50-95 |
|---------|------|------:|---------:|
| float, 256x256 | whole dataset picture | 0.701 | 0.379 |
| int8 as compiled for the board | whole dataset picture | 0.668 | 0.351 |
| float, 256x256 | 2x closer (each quarter of the picture) | 0.794 | 0.527 |
| int8 as compiled for the board | 2x closer | 0.788 | 0.502 |

With the per-class thresholds of `app_config.h` and the firmware's own post-processing:

| View | Precision | Recall | F1 |
|------|----------:|-------:|---:|
| whole dataset picture | 0.905 | 0.586 | 0.711 |
| 2x closer | 0.810 | 0.874 | 0.841 |

Getting closer is what recovers the small defects: recall of `solder_void` goes from 0.14 to 0.65 and
of `solder_bridge` from 0.53 to 0.89. Large-area classes suffer when they no longer fit in the view
(`burn`: AP50 0.45 -> 0.27). The dataset contains no `oxidation` example in its val and test splits,
so that class is untested here.

## Flash and run

Files are in `release/`. Program them with `release/flash_board.ps1`:

1. Move jumper **JP2 (BOOT1) to 2-3** (development boot). JP1 (BOOT0) stays on 1-2.
2. Connect the ST-LINK USB-C connector **CN10** to the PC, press reset.
3. From `pcb_defect_n6`: `powershell -ExecutionPolicy Bypass -File release\flash_board.ps1`
   (about 20 MB, a few minutes; each file is verified after writing; `-DryRun` only prints the
   programmer commands).
4. Move **JP2 back to 1-2** (boot from flash) and power-cycle the board.
5. Connect the user USB-C connector **CN8** to the PC. The board appears as a webcam (320x240):
   open it with the Windows Camera app, VLC or OBS.

After changing only `app_config.h`: rebuild, then `flash_board.ps1 -AppOnly` (seconds).

| File | Address | Content |
|------|---------|---------|
| `1_ai_fsbl.hex` | 0x70000000 | ST's first stage boot loader (unchanged) |
| `2_application_sign.bin` | 0x70100000 | application, copied to RAM at boot |
| `3_network_ecblobs.hex` | 0x72380000 | NPU programs ("epoch-controller blobs"), read in place |
| `4_network_weights.hex` | 0x70380000 | 19.5 MB of int8 weights |

### First run

- The preview shows the ST logo for 4 s, then the camera picture (the centre square), with
  `Inference <n>ms` in the top left corner. Expect a few hundred milliseconds per inference: the
  network is about 6 GMAC, ST's 27 ms Nucleo demo is about 1 GMAC. The preview is refreshed once per
  inference.
- A serial terminal on the ST-LINK virtual COM port (115200 8N1) shows the start-up banner and one
  line per detection (`LOG_DETECTIONS` in `app_config.h`).
- No webcam and no banner: check JP2 is back on 1-2 and that all four files were programmed.
  Banner but no webcam: check the cable on CN8 (not CN10) and that the camera flat cable is seated.

## Framing, zoom and focus: the part that decides the result

The network sees 256x256 pixels. It finds a defect when the defect is about as large in that picture as
in the training pictures: a solder joint or small component spanning roughly 5 to 15 % of the width.

- `CAMERA_ZOOM_PERCENT` in `app_config.h` selects the square window of the sensor that is scaled to the
  network input and to the preview: 100 = the full 1944x1944 centre square, 300 (default) = the centre
  648x648 pixels, 759 = 256 sensor pixels without scaling.
- With the supplied lens (3.24 mm focal length, 87 degree field of view) and the 2 um pixels of the
  IMX335, the side of the square on the board is about
  `1.2 x distance x 100 / CAMERA_ZOOM_PERCENT`. Default zoom at 10 cm: 4 cm x 4 cm.
- The lens has manual focus. Set for a distant scene, it blurs a board at 10 cm over roughly 15 to 20
  sensor pixels (calculated, not measured): turn the M12 lens outwards, about a fifth of a turn from
  the far setting, until the preview is sharp. The preview has about the resolution of the network
  input, so a sharp preview is sharp enough.
- Even, diffuse light works best. Exposure and white balance are computed on a fixed window in the
  centre of the sensor (1296x972 pixels), which contains the zoomed view from 200 % on.

## Settings (`firmware/Application/NUCLEO-N657X0-Q/Inc/app_config.h`)

| Define | Meaning |
|--------|---------|
| `CAMERA_ZOOM_PERCENT` | digital zoom, see above |
| `CLASS_CONF_THRESHOLDS` | minimum confidence per class; raise for fewer false alarms |
| `AI_OD_YOLOV8_PP_CONF_THRESHOLD` | keep equal to the lowest per-class value |
| `AI_OD_YOLOV8_PP_IOU_THRESHOLD` | overlap above which the weaker of two boxes of a class is dropped |
| `CAMERA_FLIP` | mirror/flip if the camera is mounted upside down |
| `LOG_DETECTIONS` | 1 = print every detection on the serial port |

## Rebuild from scratch

All commands from `pcb_defect_n6/`, with Python 3.10 (ultralytics, onnx, onnxruntime, opencv),
ST Edge AI Core 4.0.1, GCC 14.3 for Arm, make and STM32CubeProgrammer 2.24 (paths are parameters at the
top of the PowerShell scripts).

```
python tools\prepare_checkpoint.py                      # hf_model\best.pt -> best_clean.pt (no albumentations needed)
python tools\export_onnx.py 256                         # onnx\pcb_yolo26m_256_float.onnx, boxes as fractions
python tools\quantize_qdq.py 256 --method percentile --float-tail --logit-range -8 6 --output onnx\pcb_yolo26m_256_int8.onnx
powershell -ExecutionPolicy Bypass -File tools\generate_n6_model.ps1      # ST Edge AI -> firmware\Model\NUCLEO-N657X0-Q
python tools\check_oe_model.py                          # compiled graph vs quantised model
python tools\tune_thresholds.py firmware\Model\st_ai_output\pcb_yolo26m_256_int8_OE_3_3_1.onnx   # thresholds for app_config.h
powershell -ExecutionPolicy Bypass -File tools\build_firmware.ps1 -Clean  # make, sign, memory check, release\
```

`tools\eval_onnx.py <model> [--zoom N] [--split val|test]` gives the mAP of any of the ONNX files;
`tools\try_quantisation.ps1` compares quantisation settings through the compiled graph.

### Why the quantisation is done this way

- **Box decoding and class sigmoid stay in float32** (`--float-tail`): 19 small operations on 17 472
  values, executed by the CPU. With everything in int8 the boxes and the scores share one scale and
  mAP50 drops to 0.545; with the float tail it is 0.675 (both min/max calibrated, float model 0.701).
- **Percentile calibration** (99.999 %) instead of min/max: 0.664 against 0.621 mAP50 on the test
  split, through the compiled graph.
- **Class logits quantised over -8..6** instead of the calibrated -80..2: confidence steps of about
  0.014 around 0.5 instead of 0.05 to 0.08.
- Calibration uses 300 pictures of the test split, a third of them as close-up crops.

## Memory layout

| Region | Range | Use |
|--------|-------|-----|
| application RAM | 0x34000400 - 0x34150000 | code, data, stack; 1201 KB used of 1343 KB |
| network RAM | 0x34150000 - 0x343C0000 | one pool across AXISRAM2 and AXISRAM3-6; 2304 KB used of 2496 KB |
| flash: application | 0x70100000 | 492 KB |
| flash: weights | 0x70380000 - 0x716F4B30 | 19.5 MB, 32 MB reserved |
| flash: NPU blobs | 0x72380000 | 466 KB, 2 MB reserved |

The split is set in two places that must agree:
`firmware/Application/NUCLEO-N657X0-Q/STM32CubeIDE/STM32N657xx.ld` and
`firmware/Model/my_mpools/stm32n6-app2_NUCLEO-N657X0-Q_pcb.mpool`. `build_firmware.ps1` stops if they
overlap.

## Changes to ST's application

- `Application/NUCLEO-N657X0-Q/Inc/app_config.h`: model, classes, thresholds, zoom, crop mode.
- `Application/NUCLEO-N657X0-Q/Src/main.c`: float YOLOv8 post-processing type, per-class thresholds,
  serial log, compile-time checks that the configuration matches the network.
- `Application/NUCLEO-N657X0-Q/Src/app_camerapipeline.c`: digital zoom (sensor window).
- `Application/NUCLEO-N657X0-Q/STM32CubeIDE/STM32N657xx.ld`: RAM split, blob region in flash.
- `Application/NUCLEO-N657X0-Q/Makefile`: blobs in flash (ST's own `ECBLOB_CONST_SECTION` mechanism),
  separate blob file, runtime library `NetworkRuntime1201`, `--align` for the signing tool.
- `Middlewares/stedgeai-lib`: runtime of ST Edge AI Core 4.0.1, the version that compiled the model
  (the generated `network.c` refuses to build against another one; the application shipped 4.0.0).
  Six files differ, plus `NetworkRuntime1201_CM55_GCC.a`.
- `Model/NUCLEO-N657X0-Q/*`: generated network. ST's tiny YOLOv2 files are kept in
  `Model/NUCLEO-N657X0-Q_stock_tiny_yolo_v2/`.
- `Model/my_mpools/*_pcb.mpool`, `Model/user_neuralart_NUCLEO-N657X0-Q.json`: memory pool profile `pcb`
  (also `merged`: ST's layout with AXISRAM3-6 as one pool, and `probe`: unlimited RAM, to read what a
  model needs).

Build with the Makefile (`tools\build_firmware.ps1`). The STM32CubeIDE project file was not updated.

## If more accuracy or speed is needed

The same compiler checks were run on untrained YOLO26 variants: YOLO26n fits at 416x416 (1.5 MB of
activations, 2.4 MB of weights) and YOLO26s at 320x320 (1.8 MB, 9 MB) with the `merged` profile and
ST's stock application memory. A model of that size trained on the same dataset at its own input size
would see defects 1.25 to 1.6 times larger than this one does, with 2 to 5 times fewer operations.
Nothing was trained here. The dataset is in `dataset/` (train split still zipped). The published
model at its full resolution needs a board with external RAM (the STM32N6570-DK has 32 MB of PSRAM;
not checked here) or a PC/Raspberry Pi with the Nucleo as camera.

## Licences

Model and dataset are released by their author for research, educational and internal engineering use;
contact the author for commercial use (`dataset/LICENSE.md`, model card). ST's application code is under
ST's licence terms (`firmware/LICENSE.md` and the licence files next to each component); Ultralytics
YOLO is AGPL-3.0.
