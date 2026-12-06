"""A second set of training views that look like pictures of the board camera in poor conditions.

The published tiles are sharp, evenly lit photographs taken from straight above. The B-CAMS-IMX a few
centimetres above a board in room light gives something else: a slanted, partly blurred, dark picture with
noise and bright specks. Views of this set get, on top of the window, turn and mirror of make_views.py:

  - a perspective warp (the corners of the picture move by up to 7 % of its side),
  - less light (gain 0.35..1.1, gamma 0.7..1.6),
  - blur (0.5..2.2 pixels), sensor noise and scattered bright specks.

A share of the views (--plain) keeps the mild treatment of make_views.py, so that the network does not
forget good pictures. The set is used to continue the training (train.py --data views_camera\\views.yaml);
validation stays on the unchanged views of make_views.py.

    python make_camera_views.py [--per-tile 6] [--seed 7]
"""
import argparse
import math
import random
from multiprocessing import Pool

import cv2
import numpy as np

from common import CLASS_NAMES, HERE, INPUT_SIZE, SOURCE_DATASET, VIEWS_DATASET
from make_views import MIN_SIDE, SMALLEST_WINDOW, cut_view, like_a_camera, load_tile, save_view, turn_and_mirror

CAMERA_VIEWS = HERE / "views_camera"
LARGEST_CORNER_SHIFT = 0.07  # of the picture side


def warp(view, labels, generator):
    """Perspective warp; every box becomes the upright rectangle around its four warped corners."""
    size = INPUT_SIZE
    reach = LARGEST_CORNER_SHIFT * size
    corners = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    moved = corners + np.float32([[generator.uniform(-reach, reach), generator.uniform(-reach, reach)] for _ in range(4)])
    matrix = cv2.getPerspectiveTransform(corners, moved)
    warped = cv2.warpPerspective(view, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    result = []
    for class_id, x1, y1, x2, y2 in labels:
        points = np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]])
        mapped = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
        left, top = mapped.min(axis=0)
        right, bottom = mapped.max(axis=0)
        clipped = (max(left, 0.0), max(top, 0.0), min(right, float(size)), min(bottom, float(size)))
        full_area = max((right - left) * (bottom - top), 1e-6)
        visible = max(clipped[2] - clipped[0], 0.0) * max(clipped[3] - clipped[1], 0.0) / full_area
        if visible >= 0.4 and max(clipped[2] - clipped[0], clipped[3] - clipped[1]) >= MIN_SIDE:
            result.append((class_id, *clipped))
    return warped, result


def poor_conditions(view, generator):
    """Less light, blur, noise and bright specks."""
    values = view.astype(np.float32) / 255.0
    values = np.power(values, generator.uniform(0.7, 1.6)) * generator.uniform(0.35, 1.1)
    values *= np.array([generator.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
    values = np.clip(values * 255.0, 0, 255)
    if generator.random() < 0.7:
        values = cv2.GaussianBlur(values, (0, 0), generator.uniform(0.5, 2.2))
    noise_generator = np.random.default_rng(generator.getrandbits(32))
    if generator.random() < 0.8:
        values += noise_generator.normal(0.0, generator.uniform(3.0, 14.0), values.shape).astype(np.float32)
    if generator.random() < 0.5:
        specks = noise_generator.random(values.shape[:2]) < generator.uniform(0.0005, 0.006)
        brightness = noise_generator.uniform(150.0, 255.0, size=(int(specks.sum()), 1)).astype(np.float32)
        tint = noise_generator.uniform(0.75, 1.0, size=(int(specks.sum()), 3)).astype(np.float32)
        layer = np.zeros_like(values)
        layer[specks] = brightness * tint
        layer = cv2.GaussianBlur(layer, (0, 0), 0.6) * 2.0
        values = np.maximum(values, layer)
    return np.clip(values, 0, 255).astype(np.uint8)


def camera_views(job):
    stem, per_tile, seed, plain_share = job
    generator = random.Random(f"camera:{seed}:{stem}")
    picture, boxes = load_tile("train", stem)
    height, width = picture.shape[:2]
    largest = min(width, height)
    smallest = min(SMALLEST_WINDOW, largest)
    counts = [0, 0]
    for index in range(per_tile):
        side = int(round(math.exp(generator.uniform(math.log(smallest), math.log(largest)))))
        if boxes and generator.random() < 0.8:
            _, x1, y1, x2, y2 = generator.choice(boxes)
            left = int(round((x1 + x2) / 2 - generator.uniform(0.15, 0.85) * side))
            top = int(round((y1 + y2) / 2 - generator.uniform(0.15, 0.85) * side))
        else:
            left = generator.randint(0, width - side)
            top = generator.randint(0, height - side)
        left = min(max(left, 0), width - side)
        top = min(max(top, 0), height - side)
        view, labels = cut_view(picture, boxes, left, top, side)
        view, labels = turn_and_mirror(view, labels, generator.randrange(4), generator.random() < 0.5)
        if generator.random() < plain_share:
            view = like_a_camera(view, generator)
        else:
            if generator.random() < 0.7:
                view, labels = warp(view, labels, generator)
            view = poor_conditions(view, generator)
        save_view("train", f"{stem}_c{index}", view, labels, quality=generator.randint(70, 95), root=CAMERA_VIEWS)
        counts[0] += 1
        counts[1] += len(labels)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-tile", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--plain", type=float, default=0.35, help="share of views with the mild treatment only")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()

    for kind in ("images", "labels"):
        (CAMERA_VIEWS / kind / "train").mkdir(parents=True, exist_ok=True)
    jobs = [
        (path.stem, arguments.per_tile, arguments.seed, arguments.plain)
        for path in sorted((SOURCE_DATASET / "images" / "train").glob("*.jpg"))
    ]
    views = boxes = 0
    with Pool(arguments.workers) as pool:
        for view_count, box_count in pool.imap_unordered(camera_views, jobs, chunksize=16):
            views += view_count
            boxes += box_count
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    (CAMERA_VIEWS / "views.yaml").write_text(
        f"path: {CAMERA_VIEWS.as_posix()}\ntrain: images/train\nval: {(VIEWS_DATASET / 'val_all.txt').as_posix()}\n"
        f"nc: {len(CLASS_NAMES)}\nnames:\n{names}\n"
    )
    print(f"train: {views} views, {boxes} labelled parts in {CAMERA_VIEWS}")
    print("DONE")


if __name__ == "__main__":
    main()
