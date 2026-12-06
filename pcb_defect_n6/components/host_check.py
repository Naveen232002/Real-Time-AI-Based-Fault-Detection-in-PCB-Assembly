"""Check the post-processing of the firmware against the Python reference, on the PC.

    python host_check.py --model onnx\\components_v8n_384_int8.onnx [--views 300]

Compiles firmware\\Application\\NUCLEO-N657X0-Q-Parts\\Src\\components_postprocess.c (the file the board runs)
with the PC's gcc, feeds it the int8 output maps of the quantised network for views of the val split and
compares its boxes with those of postprocess.py, which evaluate.py uses for all accuracy figures.
"""
import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from common import HERE, INPUT_SIZE, NUM_CLASSES, PROJECT, RESULTS, VIEWS_DATASET
from evaluate import Network
from postprocess import MAX_DETECTIONS, NMS_OVERLAP, STRIDES, candidate_cells, detections, quantise_outputs, score_of

GCC = Path(r"C:\win64devkit\w64devkit\bin\gcc.exe")
FIRMWARE = PROJECT / "firmware" / "Application" / "NUCLEO-N657X0-Q-Parts"
PROGRAM = HERE / "host_check" / "host_check.exe"


def build():
    command = [
        str(GCC), "-O2", "-Wall", "-std=gnu11",
        f"-I{FIRMWARE / 'Inc'}",
        str(HERE / "host_check" / "main.c"),
        str(FIRMWARE / "Src" / "components_postprocess.c"),
        "-o", str(PROGRAM), "-lm",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(result.stdout + result.stderr)
    if result.stderr.strip():
        print(result.stderr.strip())


def write_maps(path, outputs, network, logits):
    with open(path, "wb") as file:
        file.write(struct.pack("<5i", NUM_CLASSES, INPUT_SIZE, 0, int(round(NMS_OVERLAP * 100)), network.class_zero))
        file.write(struct.pack("<f", network.class_step))
        file.write(struct.pack(f"<{NUM_CLASSES}f", *logits))
        for stride in STRIDES:
            step, zero_point = network.quantisation[f"box_s{stride}"]
            file.write(struct.pack("<3i", INPUT_SIZE // stride, stride, zero_point))
            file.write(struct.pack("<f", step))
        for stride in STRIDES:
            file.write(outputs[f"cls_s{stride}"].tobytes())
            file.write(outputs[f"box_s{stride}"].tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--views", type=int, default=300)
    arguments = parser.parse_args()

    build()
    network = Network(arguments.model)
    logits = json.loads((RESULTS / "thresholds.json").read_text())["logits"]
    thresholds = network.thresholds_int8(logits)
    paths = []
    for scale in ("s1024", "s512", "s256"):
        folder = sorted((VIEWS_DATASET / "images" / f"val_{scale}").glob("*.jpg"))
        paths += folder[:: max(1, len(folder) // (arguments.views // 3))][: arguments.views // 3]

    views = boxes_total = count_differences = class_differences = score_differences = 0
    largest_shift = 0
    with tempfile.TemporaryDirectory() as folder:
        maps_path = Path(folder) / "maps.bin"
        for path in paths:
            picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
            tensor = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            values = network.session.run(network.output_names, {network.input_name: tensor[np.newaxis]})
            outputs = quantise_outputs(dict(zip(network.output_names, values)), network.quantisation)
            expected_boxes, expected_classes, expected_scores = detections(
                candidate_cells(outputs, -128), network.quantisation, thresholds, INPUT_SIZE
            )
            write_maps(maps_path, outputs, network, logits)
            printed = subprocess.run([str(PROGRAM), str(maps_path)], capture_output=True, text=True, check=True).stdout.split("\n")
            count = int(printed[0].split()[0])
            rows = np.array([[int(value) for value in line.split()] for line in printed[1:1 + count]], dtype=np.int64).reshape(-1, 6)
            views += 1
            boxes_total += len(expected_boxes)
            if count != len(expected_boxes):
                count_differences += 1
                continue
            if count == 0:
                continue
            rounded = np.floor(expected_boxes + 0.5).astype(np.int64)
            largest_shift = max(largest_shift, int(np.abs(rows[:, :4] - rounded).max()))
            class_differences += int((rows[:, 4] != expected_classes).sum())
            percent = np.floor(100.0 * score_of(expected_scores, network.class_step, network.class_zero) + 0.5).astype(np.int64)
            score_differences += int((np.abs(rows[:, 5] - percent) > 1).sum())
    print(f"{views} views, {boxes_total} boxes of the reference (at most {MAX_DETECTIONS} per view)")
    print(f"views with another number of boxes: {count_differences}")
    print(f"boxes with another class: {class_differences}, with another score: {score_differences}")
    print(f"largest difference of a box edge: {largest_shift} pixel(s)")
    if count_differences or class_differences or score_differences or largest_shift > 1:
        raise SystemExit("the firmware post-processing differs from the reference")
    print("the firmware post-processing agrees with the reference")


if __name__ == "__main__":
    main()
