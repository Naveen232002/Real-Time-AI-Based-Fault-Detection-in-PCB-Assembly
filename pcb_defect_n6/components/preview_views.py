"""Sheet of training views with their labels drawn, to judge the windows and the picture treatment.

    python preview_views.py --folder views_camera --count 12 --output results\\camera_views_examples.jpg
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from common import HERE, INPUT_SIZE, RESULTS, read_labels
from evaluate import COLOURS, save_sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="views")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--columns", type=int, default=6)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--output", default=str(RESULTS / "views_examples.jpg"))
    arguments = parser.parse_args()

    root = HERE / arguments.folder
    paths = sorted((root / "images" / "train").glob("*.jpg"))
    random.Random(arguments.seed).shuffle(paths)
    pictures = []
    for path in paths[: arguments.count]:
        picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        for class_id, x, y, width, height in read_labels(root / "labels" / "train" / (path.stem + ".txt")):
            left, top = int((x - width / 2) * INPUT_SIZE), int((y - height / 2) * INPUT_SIZE)
            right, bottom = int((x + width / 2) * INPUT_SIZE), int((y + height / 2) * INPUT_SIZE)
            cv2.rectangle(picture, (left, top), (right, bottom), COLOURS[class_id], 1)
        pictures.append(picture)
    save_sheet(Path(arguments.output), pictures, arguments.columns)


if __name__ == "__main__":
    main()
