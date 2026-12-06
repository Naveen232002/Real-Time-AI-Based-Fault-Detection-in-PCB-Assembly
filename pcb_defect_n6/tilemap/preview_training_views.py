"""Draw a sheet of augmented training views with their tile labels, to check the label geometry by eye.

Green tiles are positive for some class, grey tiles are skipped (they touch a box without being a clear
positive). Usage: python preview_training_views.py [count] [seed]
"""
import random
import sys
import time

import cv2
import numpy as np

from common import RUNS_DIR, STRIDE
from dataset import TrainingViews

COLUMNS = 6


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    views = TrainingViews()
    views.generator = random.Random(seed)
    views.numpy_generator = np.random.default_rng(seed)
    with_boxes = [index for index, boxes in enumerate(views.boxes) if len(boxes)]
    chosen = random.Random(seed).sample(with_boxes, count)
    size = views.size
    rows = (count + COLUMNS - 1) // COLUMNS
    sheet = np.zeros((rows * size, COLUMNS * size, 3), dtype=np.uint8)
    start = time.perf_counter()
    for position, index in enumerate(chosen):
        picture, target, valid = views[index]
        bgr = np.ascontiguousarray(picture.numpy().transpose(1, 2, 0)[:, :, ::-1])
        positive = target.numpy().max(axis=0)
        skipped = 1 - valid.numpy().min(axis=0)
        overlay = bgr.copy()
        for row, column in zip(*np.nonzero(skipped)):
            cv2.rectangle(overlay, (column * STRIDE, row * STRIDE), ((column + 1) * STRIDE - 1, (row + 1) * STRIDE - 1), (160, 160, 160), -1)
        for row, column in zip(*np.nonzero(positive)):
            cv2.rectangle(overlay, (column * STRIDE, row * STRIDE), ((column + 1) * STRIDE - 1, (row + 1) * STRIDE - 1), (0, 255, 0), -1)
        blended = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0.0)
        for row, column in zip(*np.nonzero(positive)):
            cv2.rectangle(blended, (column * STRIDE, row * STRIDE), ((column + 1) * STRIDE - 1, (row + 1) * STRIDE - 1), (0, 255, 0), 1)
        top, left = (position // COLUMNS) * size, (position % COLUMNS) * size
        sheet[top:top + size, left:left + size] = blended
    elapsed = (time.perf_counter() - start) / count
    output = RUNS_DIR / "preview_training_views.png"
    cv2.imwrite(str(output), sheet)
    print(f"{count} views, {elapsed * 1000:.1f} ms each -> {output}")


if __name__ == "__main__":
    main()
