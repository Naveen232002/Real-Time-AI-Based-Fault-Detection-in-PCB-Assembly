"""Draw tile maps that the board computed for dataset pictures (results of board_inject.py).

For each chosen view: the 384 x 384 picture that was written into the network input, the tiles the
board flagged (tinted with the class colour, groups outlined and labelled like the firmware does on
its preview) and the boxes of the dataset labels (thin white rectangles).

Usage: python board_map_figure.py <tag> [--count 8] [--columns 4] [--scale 2]
       <tag> is the name used with board_inject.py --tag (files tilemap\\results\\<tag>_maps.npz)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tilemap"))

from dataset import EvaluationViews  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "tilemap" / "results"
SHORT_NAMES = ["insufficient", "excess", "bridge", "void", "missing", "shifted", "burn", "damage", "oxidation"]
# Same colours as the firmware (app_display.c), here as BGR
COLOURS = [
    (0, 255, 255), (0, 136, 255), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (255, 136, 68), (0, 68, 170), (255, 255, 255), (68, 255, 68),
]
LOGIT_STEP = 16.0 / 255.0
TILE = 16


def draw_view(picture, tile_map, thresholds, boxes, scale):
    logits = tile_map.astype(np.float32) * LOGIT_STEP
    flagged = logits >= thresholds
    canvas = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    tint = canvas.copy()
    margin = np.where(flagged, logits - thresholds, -np.inf)
    best = margin.argmax(axis=2)
    step = TILE * scale
    for row, column in zip(*np.nonzero(flagged.any(axis=2))):
        colour = COLOURS[best[row, column]]
        cv2.rectangle(tint, (column * step, row * step), ((column + 1) * step - 1, (row + 1) * step - 1), colour, -1)
    canvas = cv2.addWeighted(canvas, 0.67, tint, 0.33, 0.0)
    for _, x1, y1, x2, y2 in boxes:
        cv2.rectangle(canvas, (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale)), (255, 255, 255), 1)
    for class_id in range(flagged.shape[2]):
        groups, count = ndimage.label(flagged[:, :, class_id], structure=np.ones((3, 3)))
        for group in range(1, count + 1):
            rows, columns = np.nonzero(groups == group)
            x1, y1 = columns.min() * step, rows.min() * step
            x2, y2 = (columns.max() + 1) * step - 1, (rows.max() + 1) * step - 1
            peak = logits[:, :, class_id][groups == group].max()
            label = f"{SHORT_NAMES[class_id]} {100.0 / (1.0 + np.exp(-peak)):.0f}%"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOURS[class_id], 2)
            (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            text_x = min(x1, canvas.shape[1] - width - 2)
            text_y = y1 - 4 if y1 >= height + 6 else min(y2 + height + 4, canvas.shape[0] - 3)
            cv2.rectangle(canvas, (text_x - 1, text_y - height - 2), (text_x + width + 1, text_y + 3), (0, 0, 0), -1)
            cv2.putText(canvas, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOURS[class_id], 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--scale", type=int, default=2)
    arguments = parser.parse_args()

    results = json.loads((RESULTS_DIR / f"{arguments.tag}.json").read_text())
    maps = np.load(RESULTS_DIR / f"{arguments.tag}_maps.npz")
    thresholds = np.asarray(results["thresholds"], dtype=np.float32)
    views = EvaluationViews(results["split"], zoom=results["zoom"])
    items = maps["items"]
    with_boxes = [position for position, item in enumerate(items) if len(views.view_boxes(int(item))[0])]
    chosen = with_boxes[:: max(1, len(with_boxes) // arguments.count)][: arguments.count]

    side = views.size * arguments.scale
    rows = (len(chosen) + arguments.columns - 1) // arguments.columns
    sheet = np.full((rows * side + (rows - 1) * 6, arguments.columns * side + (arguments.columns - 1) * 6, 3), 255, dtype=np.uint8)
    for cell, position in enumerate(chosen):
        item = int(items[position])
        clear, _ = views.view_boxes(item)
        tile = draw_view(views.picture(item), maps["board"][position], thresholds, clear, arguments.scale)
        top = (cell // arguments.columns) * (side + 6)
        left = (cell % arguments.columns) * (side + 6)
        sheet[top:top + side, left:left + side] = tile
    output = RESULTS_DIR / f"{arguments.tag}_examples.png"
    cv2.imwrite(str(output), sheet)
    print("WROTE", output)


if __name__ == "__main__":
    main()
