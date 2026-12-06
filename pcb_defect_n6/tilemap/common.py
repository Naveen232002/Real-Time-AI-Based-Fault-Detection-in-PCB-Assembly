"""Shared definitions of the tile-map PCB defect classifier.

The network looks at one square RGB picture and answers, for every 16 x 16 pixel tile of it, which of
the nine defect classes is visible there. A 384 x 384 picture gives a 24 x 24 map with nine scores per
tile. Training labels are derived from the bounding boxes of the detection dataset.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TILEMAP_DIR = ROOT / "tilemap"
DATASET_DIR = ROOT / "dataset" / "final_solder"
WEIGHTS_DIR = TILEMAP_DIR / "weights"
RUNS_DIR = TILEMAP_DIR / "runs"
CACHE_DIR = TILEMAP_DIR / "cache"

CLASS_NAMES = [
    "insufficient_solder",
    "excess_solder",
    "solder_bridge",
    "solder_void",
    "missing_component",
    "shifted_component",
    "burn",
    "physical_damage",
    "oxidation",
]
NUM_CLASSES = len(CLASS_NAMES)
INPUT_SIZE = 384
STRIDE = 16

# A tile is a positive example of a class when a box of that class covers at least this share of the
# tile, or the tile holds at least this share of the box, or the tile contains the box centre.
POSITIVE_TILE_SHARE = 0.25
POSITIVE_BOX_SHARE = 0.25


def read_boxes(image_path):
    """Boxes of one dataset picture as an array of rows (class, x1, y1, x2, y2), coordinates 0..1."""
    label_path = DATASET_DIR / "labels" / image_path.parent.name / (image_path.stem + ".txt")
    rows = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            centre_x, centre_y, width, height = (float(value) for value in parts[1:5])
            rows.append([
                class_id,
                centre_x - width / 2,
                centre_y - height / 2,
                centre_x + width / 2,
                centre_y + height / 2,
            ])
    boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    boxes[:, 1:] = np.clip(boxes[:, 1:], 0.0, 1.0)
    return boxes


def list_split(split):
    """Sorted picture paths of a dataset split (train, val or test)."""
    return sorted((DATASET_DIR / "images" / split).glob("*.jpg"))


def box_tile_overlap(box, size, stride):
    """Tiles touched by one pixel box and the overlap area of each.

    Returns (row slice, column slice, overlap areas [rows, columns]) or None when the box is empty.
    """
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    x2, y2 = min(x2, float(size)), min(y2, float(size))
    if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
        return None
    grid = size // stride
    first_column = min(int(x1 // stride), grid - 1)
    last_column = min(int(np.ceil(x2 / stride)) - 1, grid - 1)
    first_row = min(int(y1 // stride), grid - 1)
    last_row = min(int(np.ceil(y2 / stride)) - 1, grid - 1)
    last_column = max(last_column, first_column)
    last_row = max(last_row, first_row)
    column_edges = np.arange(first_column, last_column + 2, dtype=np.float32) * stride
    row_edges = np.arange(first_row, last_row + 2, dtype=np.float32) * stride
    overlap_x = np.clip(np.minimum(column_edges[1:], x2) - np.maximum(column_edges[:-1], x1), 0.0, None)
    overlap_y = np.clip(np.minimum(row_edges[1:], y2) - np.maximum(row_edges[:-1], y1), 0.0, None)
    areas = overlap_y[:, None] * overlap_x[None, :]
    return slice(first_row, last_row + 1), slice(first_column, last_column + 1), areas


def box_tiles(box, size, stride):
    """Positive and touched tiles of one pixel box: (rows, columns, positive mask, touched mask)."""
    overlap = box_tile_overlap(box, size, stride)
    if overlap is None:
        return None
    rows, columns, areas = overlap
    x1, y1, x2, y2 = (float(value) for value in box)
    box_area = max((min(x2, size) - max(x1, 0.0)) * (min(y2, size) - max(y1, 0.0)), 1e-6)
    positive = (areas >= POSITIVE_TILE_SHARE * stride * stride) | (areas >= POSITIVE_BOX_SHARE * box_area)
    grid = size // stride
    centre_row = min(max(int(((y1 + y2) / 2) // stride), 0), grid - 1) - rows.start
    centre_column = min(max(int(((x1 + x2) / 2) // stride), 0), grid - 1) - columns.start
    if 0 <= centre_row < positive.shape[0] and 0 <= centre_column < positive.shape[1]:
        positive[centre_row, centre_column] = True
    return rows, columns, positive, areas > 0.0


def make_targets(boxes, size=INPUT_SIZE, stride=STRIDE, uncertain_boxes=None):
    """Tile labels of one picture.

    boxes            rows (class, x1, y1, x2, y2) in pixels of the size x size picture
    uncertain_boxes  same layout; boxes that are mostly cut off by the picture border. Their tiles are
                     neither positive nor negative.

    Returns (target, valid): two uint8 arrays [classes, grid, grid]. valid is 0 for tiles that touch a
    box of the class without being a clear positive; the loss and the metrics skip those.
    """
    grid = size // stride
    target = np.zeros((NUM_CLASSES, grid, grid), dtype=np.uint8)
    touched = np.zeros((NUM_CLASSES, grid, grid), dtype=np.uint8)
    for row in boxes:
        tiles = box_tiles(row[1:5], size, stride)
        if tiles is None:
            continue
        rows, columns, positive, any_overlap = tiles
        class_id = int(row[0])
        target[class_id, rows, columns] |= positive.astype(np.uint8)
        touched[class_id, rows, columns] |= any_overlap.astype(np.uint8)
    if uncertain_boxes is not None:
        for row in uncertain_boxes:
            overlap = box_tile_overlap(row[1:5], size, stride)
            if overlap is None:
                continue
            rows, columns, areas = overlap
            touched[int(row[0]), rows, columns] |= (areas > 0.0).astype(np.uint8)
    valid = ((touched == 0) | (target == 1)).astype(np.uint8)
    return target, valid
