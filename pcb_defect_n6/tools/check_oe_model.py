"""Check the graph that ST Edge AI actually compiled against the quantised model it was given.

`stedgeai generate` writes its own optimised copy of the model to st_ai_output/<name>_OE_*.onnx. Its
input is what the firmware supplies: one uint8 RGB picture, height x width x channel, values 0..255,
straight from the camera pipeline. Feeding both models the same pictures shows whether the input
layout, the colour order, the scaling and the output layout survived the conversion: the detections
(after the firmware's post-processing) must be the same objects with nearly the same boxes.

The two graphs do not compute bit-identical numbers (ST Edge AI evaluates each activation function as
one lookup, the quantised ONNX model rounds in between), so individual scores differ by a few percent
and a detection close to the threshold can appear in one and not in the other.

Usage: python check_oe_model.py [pictures]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from eval_onnx import run_model
from tune_thresholds import firmware_postprocess, iou_one_to_many

ROOT = Path(__file__).resolve().parents[1]
QUANTISED = ROOT / "onnx" / "pcb_yolo26m_256_int8.onnx"
OE_DIR = ROOT / "firmware" / "Model" / "st_ai_output"
IMAGES = ROOT / "dataset" / "final_solder" / "images" / "val"
THRESHOLD = 0.3


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    oe_path = next(OE_DIR.glob(QUANTISED.stem + "_OE_*.onnx"))
    reference = onnxruntime.InferenceSession(str(QUANTISED), providers=["CPUExecutionProvider"])
    compiled = onnxruntime.InferenceSession(str(oe_path), providers=["CPUExecutionProvider"])
    reference_input, compiled_input = reference.get_inputs()[0], compiled.get_inputs()[0]
    size = reference_input.shape[2]
    print("quantised model :", QUANTISED.name, reference_input.shape, reference_input.type)
    print("compiled graph  :", oe_path.name, compiled_input.shape, compiled_input.type,
          "->", compiled.get_outputs()[0].shape, compiled.get_outputs()[0].type)

    all_paths = sorted(IMAGES.glob("*"))
    paths = all_paths[:: max(1, len(all_paths) // count)][:count]
    totals = {"reference": 0, "compiled": 0, "common": 0}
    overlaps, score_gaps = [], []
    for path in paths:
        picture = cv2.resize(cv2.imread(str(path)), (size, size), interpolation=cv2.INTER_AREA)
        expected = firmware_postprocess(run_model(reference, picture), size)
        actual = firmware_postprocess(run_model(compiled, picture), size)
        expected = expected[expected[:, 4] >= THRESHOLD]
        actual = actual[actual[:, 4] >= THRESHOLD]
        totals["reference"] += len(expected)
        totals["compiled"] += len(actual)
        used = np.zeros(len(actual), dtype=bool)
        for detection in expected:
            same_class = (actual[:, 5] == detection[5]) & ~used
            if not same_class.any():
                continue
            candidates = np.flatnonzero(same_class)
            ious = iou_one_to_many(detection[:4], actual[candidates, :4])
            best = int(ious.argmax())
            if ious[best] >= 0.5:
                used[candidates[best]] = True
                totals["common"] += 1
                overlaps.append(float(ious[best]))
                score_gaps.append(abs(float(detection[4] - actual[candidates[best], 4])))

    print(f"{len(paths)} pictures, detections with confidence >= {THRESHOLD}: quantised model {totals['reference']}, "
          f"compiled graph {totals['compiled']}, same object in both {totals['common']}")
    if overlaps:
        print(f"for the common detections: mean box overlap (IoU) {np.mean(overlaps):.3f}, "
              f"mean confidence difference {np.mean(score_gaps):.3f}, largest {np.max(score_gaps):.3f}")


if __name__ == "__main__":
    main()
