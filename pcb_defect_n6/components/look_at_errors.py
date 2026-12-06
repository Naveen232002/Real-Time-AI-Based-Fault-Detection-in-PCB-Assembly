"""What are the boxes that count as "on nothing"? A sheet with labels and boxes, and the counts at a looser overlap.

    python look_at_errors.py --model onnx\\components_v8n_384_int8.onnx --output results\\errors_val.jpg

White frames are the labels of the dataset; coloured frames are the boxes of the network: thick when they
overlap a label by at least half, thin when they do not.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import INPUT_SIZE, RESULTS
from evaluate import COLOURS, SCALES, SHORT_NAMES, Network, load_views, overlaps, save_sheet
from postprocess import detections


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--output", default=str(RESULTS / "errors_val.jpg"))
    arguments = parser.parse_args()

    network = Network(arguments.model)
    thresholds = network.thresholds_int8(json.loads((RESULTS / "thresholds.json").read_text())["logits"])
    pictures = []
    for scale in SCALES:
        views = load_views(network, f"val_{scale}", arguments.limit)
        totals = {0.5: [0, 0], 0.3: [0, 0], 0.1: [0, 0]}
        drawn = labelled = 0
        for view in views:
            boxes, classes, _ = detections(view["cells"], network.quantisation, thresholds, INPUT_SIZE)
            table = overlaps(boxes, view["boxes"])
            drawn += len(boxes)
            labelled += len(view["boxes"])
            for limit, total in totals.items():
                if len(boxes) and len(view["boxes"]):
                    total[0] += int((table.max(axis=1) >= limit).sum())  # boxes that touch a label
                    total[1] += int((table.max(axis=0) >= limit).sum())  # labels that are touched by a box
            view["result"] = (boxes, classes, table)
        print(f"{scale}: {labelled} labelled parts, {drawn} boxes")
        for limit, (boxes_on_label, labels_with_box) in totals.items():
            print(f"    overlap >= {limit}: {100 * boxes_on_label / drawn:5.1f} % of the boxes lie on a label, "
                  f"{100 * labels_with_box / labelled:5.1f} % of the labels have a box")
        busy = sorted(views, key=lambda view: -len(view["boxes"]))
        for view in busy[len(busy) // 6:len(busy) // 6 + 4]:
            boxes, classes, table = view["result"]
            canvas = cv2.resize(cv2.imread(str(view["path"]), cv2.IMREAD_COLOR), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for left, top, right, bottom in view["boxes"] * 2:
                cv2.rectangle(canvas, (int(left), int(top)), (int(right), int(bottom)), (255, 255, 255), 1)
            for index, (box, class_index) in enumerate(zip(boxes * 2, classes)):
                on_label = len(view["boxes"]) and table[index].max() >= 0.5
                left, top, right, bottom = (int(value) for value in box)
                cv2.rectangle(canvas, (left, top), (right, bottom), COLOURS[class_index], 2 if on_label else 1)
                cv2.putText(canvas, SHORT_NAMES[class_index], (left + 1, max(top - 2, 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                            COLOURS[class_index], 1, cv2.LINE_AA)
            pictures.append(canvas)
    save_sheet(Path(arguments.output), pictures, 4)


if __name__ == "__main__":
    main()
