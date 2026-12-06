"""Check that the tile labels follow the picture through every geometric augmentation.

Synthetic pictures are black with one white rectangle per box. After the augmentation every tile
that is mostly white must be labelled (positive or skipped), and every positive tile must contain
white. Appearance changes are switched off for the test.

Usage: python test_label_geometry.py [views]
"""
import random
import sys

import cv2
import numpy as np

import dataset
from common import INPUT_SIZE, STRIDE
from dataset import TrainingViews

SIDE = 1280


class SyntheticPictures(dict):
    """Pictures drawn on first use from the boxes of the data set entry."""

    def __init__(self, views):
        super().__init__()
        self.views = views
        self.position = {str(path): index for index, path in enumerate(views.paths)}

    def __missing__(self, key):
        picture = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
        for _, x1, y1, x2, y2 in self.views.boxes[self.position[key]]:
            cv2.rectangle(picture, (int(x1 * SIDE), int(y1 * SIDE)), (int(x2 * SIDE) - 1, int(y2 * SIDE) - 1), (255, 255, 255), -1)
        self[key] = picture
        return picture


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    generator = random.Random(7)
    views = TrainingViews()
    for index in range(len(views.paths)):
        boxes = []
        for _ in range(generator.randint(1, 3)):
            width, height = generator.uniform(0.05, 0.3), generator.uniform(0.05, 0.3)
            left, top = generator.uniform(0.0, 1.0 - width), generator.uniform(0.0, 1.0 - height)
            boxes.append([generator.randrange(9), left, top, left + width, top + height])
        views.boxes[index] = np.asarray(boxes, dtype=np.float32)
    pictures = SyntheticPictures(views)

    def load_synthetic_view(path, picture_size, view, out_size):
        left, top, right, bottom = view
        picture = pictures[str(path)]
        region = picture[int(round(top * SIDE)):int(round(bottom * SIDE)), int(round(left * SIDE)):int(round(right * SIDE))]
        return cv2.resize(region, (out_size, out_size), interpolation=cv2.INTER_AREA)

    dataset.load_view = load_synthetic_view
    dataset.change_appearance = lambda picture, generator, numpy_generator: picture

    grid = INPUT_SIZE // STRIDE
    unlabelled_white = 0
    white_tiles = 0
    empty_positive = 0
    positive_tiles = 0
    for _ in range(count):
        picture, target, valid = views[generator.randrange(len(views.paths))]
        white = picture.numpy()[0] > 127
        white_share = white.reshape(grid, STRIDE, grid, STRIDE).mean(axis=(1, 3))
        positive = target.numpy().max(axis=0) > 0
        labelled = positive | (valid.numpy().min(axis=0) == 0)
        white_tiles += int((white_share > 0.6).sum())
        unlabelled_white += int(((white_share > 0.6) & ~labelled).sum())
        positive_tiles += int(positive.sum())
        empty_positive += int((positive & (white_share < 0.02)).sum())
    print(f"{count} augmented views")
    print(f"  tiles mostly covered by a box : {white_tiles}, of which without any label: {unlabelled_white}")
    print(f"  positive tiles                : {positive_tiles}, of which without box pixels: {empty_positive}")


if __name__ == "__main__":
    main()
