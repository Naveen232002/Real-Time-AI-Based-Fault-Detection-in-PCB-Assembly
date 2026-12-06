"""Which range do the box logits need in int8?

The calibration of the quantiser looks at all cells, but the firmware reads the box logits only of cells that
carry a component. On empty cells the logits are whatever the training left there, with much larger values,
and a range that covers them wastes most of the 256 steps. This script measures, on calibration views and
with the float network, the box logits of the cells that matter and the box error of candidate ranges.

    python box_ranges.py --model onnx\\components_look_float.onnx
"""
import argparse
import random

import cv2
import numpy as np
import onnxruntime

from common import VIEWS_DATASET
from postprocess import BINS, STRIDES

FOREGROUND_LOGIT = -2.0  # cells with a class score above 0.12 count as carrying a component


def foreground_box_logits(model_path, samples):
    """{stride: box logits [n, 4, 16]} of the foreground cells of calibration views (float network)."""
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    names = [output.name for output in session.get_outputs()]
    paths = sorted((VIEWS_DATASET / "images" / "train").glob("*.jpg"))
    random.Random(1).shuffle(paths)
    collected = {stride: [] for stride in STRIDES}
    for path in paths[:samples]:
        picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        tensor = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        outputs = dict(zip(names, session.run(names, {input_name: tensor[np.newaxis]})))
        for stride in STRIDES:
            classes = outputs[f"cls_s{stride}"][0]
            boxes = outputs[f"box_s{stride}"][0]
            rows, columns = np.nonzero(classes.max(axis=0) >= FOREGROUND_LOGIT)
            collected[stride].append(boxes[:, rows, columns].T.reshape(-1, 4, BINS))
    return {stride: np.concatenate(parts) for stride, parts in collected.items()}


def expected_bin(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return (weights * np.arange(BINS)).sum(axis=-1) / weights.sum(axis=-1)


def needed_range(logits, margin=14.0, upper_percentile=99.99, lower_percentile=0.1):
    """Range that keeps, for every side, the largest logit and everything within `margin` below it.

    A logit 14 below the largest of its side has a weight of exp(-14) = 8e-7: cutting it off moves the
    distance by less than a hundred-thousandth of a cell.
    """
    largest = logits.max(axis=-1).ravel()
    high = float(np.percentile(largest, upper_percentile))
    low = float(np.percentile(largest, lower_percentile)) - margin
    return low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="float ONNX model written by export_quantize.py")
    parser.add_argument("--samples", type=int, default=120)
    arguments = parser.parse_args()

    for stride, logits in foreground_box_logits(arguments.model, arguments.samples).items():
        exact = expected_bin(logits)
        largest = logits.max(axis=-1)
        print(f"stride {stride}: {len(logits)} foreground cells; all logits {np.percentile(logits, [0.01, 1, 50, 99, 99.99]).round(1)}, "
              f"largest per side {np.percentile(largest, [0.1, 1, 50, 99, 99.99]).round(1)}")
        low, high = needed_range(logits)
        for name, (range_low, range_high) in {
            "needed": (low, high),
            "smallest to largest": (float(logits.min()), float(logits.max())),
        }.items():
            step = (range_high - range_low) / 255.0
            quantised = np.clip(np.rint((logits - range_low) / step), 0, 255) * step + range_low
            error = np.abs(expected_bin(quantised) - exact) * stride
            print(f"    {name:22s} {range_low:7.2f} .. {range_high:6.2f}, step {step:.3f}: box edge error mean {error.mean():.3f} px, "
                  f"99 % {np.percentile(error, 99):.2f} px, largest {error.max():.2f} px")


if __name__ == "__main__":
    main()
