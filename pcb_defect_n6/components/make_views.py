"""Cut the published 1024 px tiles into 384 x 384 views at the scales the camera will see.

A part in the tiles is drawn at about 0.06 mm per pixel. The board camera shows 0.14 mm per network pixel
with the whole picture and 0.05 mm at 300 % zoom, so a view is a square window of the tile with a side between
200 px (enlarged 1.9 x) and 1024 px (reduced to 0.375), scaled to 384 x 384.

  train        random windows, random quarter turns and mirrors, some of them blurred and noisy like a
               camera picture
  val, test    fixed windows at three scales: whole tile (s1024), quarters (s512), sixteenths (s256)
"""
import argparse
import math
import random
from multiprocessing import Pool

import cv2
import numpy as np

from common import INPUT_SIZE, CLASS_NAMES, SOURCE_DATASET, VIEWS_DATASET, read_labels

MIN_VISIBLE = 0.4  # a part cut by the window edge stays labelled when this share of its box is inside
MIN_SIDE = 4.0  # shorter long side than this in the view, in pixels: the label is dropped
SMALLEST_WINDOW = 200
EVAL_SCALES = {"s1024": 1, "s512": 2, "s256": 4}  # windows per tile side
MAX_SMALL_EVAL_VIEWS = 4  # of the sixteen 256 px windows of a tile, keep this many that show a part


def load_tile(split, stem):
    picture = cv2.imread(str(SOURCE_DATASET / "images" / split / f"{stem}.jpg"), cv2.IMREAD_COLOR)
    height, width = picture.shape[:2]
    boxes = []
    for class_id, x, y, box_width, box_height in read_labels(SOURCE_DATASET / "labels" / split / f"{stem}.txt"):
        boxes.append((
            class_id,
            (x - box_width / 2) * width,
            (y - box_height / 2) * height,
            (x + box_width / 2) * width,
            (y + box_height / 2) * height,
        ))
    return picture, boxes


def cut_view(picture, boxes, left, top, side):
    """Window [left, top, side, side] of the tile scaled to the network size, with the labels that survive."""
    window = picture[top:top + side, left:left + side]
    interpolation = cv2.INTER_AREA if side > INPUT_SIZE else cv2.INTER_CUBIC
    view = cv2.resize(window, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation)
    factor = INPUT_SIZE / side
    labels = []
    for class_id, x1, y1, x2, y2 in boxes:
        clipped_x1, clipped_y1 = max(x1, left), max(y1, top)
        clipped_x2, clipped_y2 = min(x2, left + side), min(y2, top + side)
        if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
            continue
        full_area = max((x2 - x1) * (y2 - y1), 1e-6)
        visible = (clipped_x2 - clipped_x1) * (clipped_y2 - clipped_y1) / full_area
        view_width = (clipped_x2 - clipped_x1) * factor
        view_height = (clipped_y2 - clipped_y1) * factor
        if visible < MIN_VISIBLE or max(view_width, view_height) < MIN_SIDE:
            continue
        labels.append((
            class_id,
            (clipped_x1 - left) * factor,
            (clipped_y1 - top) * factor,
            (clipped_x2 - left) * factor,
            (clipped_y2 - top) * factor,
        ))
    return view, labels


def turn_and_mirror(view, labels, quarter_turns, mirror):
    size = INPUT_SIZE
    for _ in range(quarter_turns):  # each step turns the picture a quarter turn anticlockwise
        view = np.ascontiguousarray(np.rot90(view))
        labels = [(class_id, y1, size - x2, y2, size - x1) for class_id, x1, y1, x2, y2 in labels]
    if mirror:
        view = np.ascontiguousarray(view[:, ::-1])
        labels = [(class_id, size - x2, y1, size - x1, y2) for class_id, x1, y1, x2, y2 in labels]
    return view, labels


def like_a_camera(view, generator):
    """Blur, colour cast and noise of a small sensor behind a small lens, each applied to part of the views."""
    if generator.random() < 0.6:
        sigma = generator.uniform(0.3, 1.4)
        view = cv2.GaussianBlur(view, (0, 0), sigma)
    values = view.astype(np.float32)
    if generator.random() < 0.5:
        gains = np.array([generator.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32)
        values *= gains
    if generator.random() < 0.5:
        noise_generator = np.random.default_rng(generator.getrandbits(32))
        values += noise_generator.normal(0.0, generator.uniform(1.0, 6.0), values.shape).astype(np.float32)
    return np.clip(values, 0, 255).astype(np.uint8)


def save_view(folder, name, view, labels, quality=92, root=VIEWS_DATASET):
    cv2.imwrite(str(root / "images" / folder / f"{name}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, quality])
    lines = []
    for class_id, x1, y1, x2, y2 in labels:
        lines.append(
            f"{class_id} {(x1 + x2) / 2 / INPUT_SIZE:.6f} {(y1 + y2) / 2 / INPUT_SIZE:.6f} "
            f"{(x2 - x1) / INPUT_SIZE:.6f} {(y2 - y1) / INPUT_SIZE:.6f}"
        )
    (root / "labels" / folder / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def train_views(job):
    stem, per_tile, seed = job
    generator = random.Random(f"{seed}:{stem}")
    picture, boxes = load_tile("train", stem)
    height, width = picture.shape[:2]
    largest = min(width, height)
    smallest = min(SMALLEST_WINDOW, largest)
    counts = [0, 0]
    for index in range(per_tile):
        side = int(round(math.exp(generator.uniform(math.log(smallest), math.log(largest)))))
        if boxes and generator.random() < 0.8:
            # put a randomly chosen part somewhere inside the window, so that small windows are not all empty
            _, x1, y1, x2, y2 = generator.choice(boxes)
            centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2
            left = int(round(centre_x - generator.uniform(0.15, 0.85) * side))
            top = int(round(centre_y - generator.uniform(0.15, 0.85) * side))
        else:
            left = generator.randint(0, width - side)
            top = generator.randint(0, height - side)
        left = min(max(left, 0), width - side)
        top = min(max(top, 0), height - side)
        view, labels = cut_view(picture, boxes, left, top, side)
        view, labels = turn_and_mirror(view, labels, generator.randrange(4), generator.random() < 0.5)
        view = like_a_camera(view, generator)
        save_view("train", f"{stem}_v{index}", view, labels, quality=generator.randint(80, 95))
        counts[0] += 1
        counts[1] += len(labels)
    return counts


def eval_views(job):
    split, stem, seed = job
    generator = random.Random(f"{seed}:{split}:{stem}")
    picture, boxes = load_tile(split, stem)
    height, width = picture.shape[:2]
    counts = {}
    for scale_name, per_side in EVAL_SCALES.items():
        side = min(1024 // per_side, width, height)
        columns = max(1, round(width / side))
        rows = max(1, round(height / side))
        windows = []
        for row in range(rows):
            for column in range(columns):
                left = min(column * side, width - side)
                top = min(row * side, height - side)
                windows.append((row * columns + column, left, top))
        candidates = []
        for number, left, top in windows:
            view, labels = cut_view(picture, boxes, left, top, side)
            candidates.append((number, view, labels))
        if per_side == 4:
            with_parts = [candidate for candidate in candidates if candidate[2]]
            generator.shuffle(with_parts)
            candidates = with_parts[:MAX_SMALL_EVAL_VIEWS]
        folder = f"{split}_{scale_name}"
        for number, view, labels in candidates:
            save_view(folder, f"{stem}_{scale_name}_{number}", view, labels)
        counts[folder] = (len(candidates), sum(len(labels) for _, _, labels in candidates))
    return counts


def write_data_files():
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    root = VIEWS_DATASET.as_posix()
    for split in ["val", "test"]:
        listed = []
        for scale_name in EVAL_SCALES:
            folder = f"{split}_{scale_name}"
            listed += sorted(path.as_posix() for path in (VIEWS_DATASET / "images" / folder).glob("*.jpg"))
            (VIEWS_DATASET / f"{folder}.yaml").write_text(
                f"path: {root}\ntrain: images/train\nval: images/{folder}\nnc: {len(CLASS_NAMES)}\nnames:\n{names}\n"
            )
        (VIEWS_DATASET / f"{split}_all.txt").write_text("\n".join(listed) + "\n")
    (VIEWS_DATASET / "views.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: val_all.txt\ntest: test_all.txt\nnc: {len(CLASS_NAMES)}\nnames:\n{names}\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-tile", type=int, default=8, help="training views cut from every tile")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()

    folders = ["train"] + [f"{split}_{scale}" for split in ["val", "test"] for scale in EVAL_SCALES]
    for folder in folders:
        (VIEWS_DATASET / "images" / folder).mkdir(parents=True, exist_ok=True)
        (VIEWS_DATASET / "labels" / folder).mkdir(parents=True, exist_ok=True)

    train_jobs = [
        (path.stem, arguments.per_tile, arguments.seed)
        for path in sorted((SOURCE_DATASET / "images" / "train").glob("*.jpg"))
    ]
    eval_jobs = [
        (split, path.stem, arguments.seed)
        for split in ["val", "test"]
        for path in sorted((SOURCE_DATASET / "images" / split).glob("*.jpg"))
    ]
    with Pool(arguments.workers) as pool:
        views = boxes = 0
        for view_count, box_count in pool.imap_unordered(train_views, train_jobs, chunksize=16):
            views += view_count
            boxes += box_count
        print(f"train: {views} views, {boxes} labelled parts", flush=True)
        totals = {}
        for counts in pool.imap_unordered(eval_views, eval_jobs, chunksize=8):
            for folder, (view_count, box_count) in counts.items():
                previous = totals.get(folder, (0, 0))
                totals[folder] = (previous[0] + view_count, previous[1] + box_count)
        for folder in sorted(totals):
            print(f"{folder}: {totals[folder][0]} views, {totals[folder][1]} labelled parts", flush=True)
    write_data_files()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
