"""Training pictures with augmentation, and the fixed views used for evaluation and calibration.

The camera on the board delivers a square view of the PCB scaled to the network input, at whatever
magnification, focus, lighting and colour rendering the set-up happens to have. The training views
imitate that: random zoom and position, flips and rotations, changes of brightness, contrast, colour
balance and sharpness, sensor noise.
"""
import math
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from common import CACHE_DIR, INPUT_SIZE, NUM_CLASSES, STRIDE, list_split, make_targets, read_boxes

cv2.setNumThreads(0)  # the data loader already runs one process per core

MIN_VIEW_SIDE = 0.3  # smallest training view, as a fraction of the picture side
MIN_VISIBLE_SHARE = 0.4  # share of a box that must be inside the view to label its tiles
LARGE_BOX_VIEW_SHARE = 0.25  # ... or the visible part fills this much of the view
FULL_PICTURE_PROBABILITY = 0.2
BOX_CENTRED_PROBABILITY = 0.7
MOSAIC_PROBABILITY = 0.25
ROTATION_PROBABILITY = 0.4
MAX_ROTATION_DEGREES = 12.0


def picture_sizes(paths, split):
    """(width, height) of every picture, read once from the file headers and cached."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sizes_{split}.npy"
    if cache_path.exists():
        sizes = np.load(cache_path)
        if len(sizes) == len(paths):
            return sizes
    sizes = np.zeros((len(paths), 2), dtype=np.int32)
    for index, path in enumerate(paths):
        with Image.open(path) as picture:
            sizes[index] = picture.size
    np.save(cache_path, sizes)
    return sizes


def load_view(path, picture_size, view, out_size):
    """Region `view` (left, top, right, bottom in 0..1) of a picture, resized to out_size, BGR uint8."""
    left, top, right, bottom = view
    width, height = int(picture_size[0]), int(picture_size[1])
    source_side = min((right - left) * width, (bottom - top) * height)
    if source_side >= 2.2 * out_size:
        picture = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    else:
        picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rows, columns = picture.shape[:2]
    x1 = min(max(int(round(left * columns)), 0), columns - 1)
    y1 = min(max(int(round(top * rows)), 0), rows - 1)
    x2 = min(max(int(round(right * columns)), x1 + 1), columns)
    y2 = min(max(int(round(bottom * rows)), y1 + 1), rows)
    region = picture[y1:y2, x1:x2]
    shrinking = region.shape[0] > out_size or region.shape[1] > out_size
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(region, (out_size, out_size), interpolation=interpolation)


def boxes_in_view(boxes, view, out_size):
    """Split normalised picture boxes into (clear, uncertain) pixel boxes of a view.

    A box is clear when enough of it is inside the view; a box that is mostly cut off is uncertain.
    """
    if len(boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)
    left, top, right, bottom = view
    scaled = boxes.copy()
    scaled[:, [1, 3]] = (boxes[:, [1, 3]] - left) / (right - left) * out_size
    scaled[:, [2, 4]] = (boxes[:, [2, 4]] - top) / (bottom - top) * out_size
    return split_clipped(scaled, out_size)


def split_clipped(pixel_boxes, out_size):
    """Clip pixel boxes to the view and sort them into clear and uncertain ones."""
    if len(pixel_boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)
    full_area = (pixel_boxes[:, 3] - pixel_boxes[:, 1]) * (pixel_boxes[:, 4] - pixel_boxes[:, 2])
    clipped = pixel_boxes.copy()
    clipped[:, 1:] = np.clip(clipped[:, 1:], 0.0, float(out_size))
    visible_area = (clipped[:, 3] - clipped[:, 1]) * (clipped[:, 4] - clipped[:, 2])
    share = visible_area / np.maximum(full_area, 1e-6)
    inside = visible_area > 1.0
    clear = inside & ((share >= MIN_VISIBLE_SHARE) | (visible_area >= LARGE_BOX_VIEW_SHARE * out_size * out_size))
    return clipped[clear], clipped[inside & ~clear]


def clip_to_view(pixel_boxes, out_size):
    """Clip pixel boxes to the view and drop the ones that end up outside."""
    if len(pixel_boxes) == 0:
        return pixel_boxes
    clipped = pixel_boxes.copy()
    clipped[:, 1:] = np.clip(clipped[:, 1:], 0.0, float(out_size))
    area = (clipped[:, 3] - clipped[:, 1]) * (clipped[:, 4] - clipped[:, 2])
    return clipped[area > 1.0]


def sample_view(boxes, generator, min_side=MIN_VIEW_SIDE):
    """Random region of a picture as (left, top, right, bottom) in 0..1."""
    if generator.random() < FULL_PICTURE_PROBABILITY:
        side = 1.0
    else:
        side = math.exp(generator.uniform(math.log(min_side), 0.0))
    aspect = math.exp(generator.uniform(-0.15, 0.15))
    width = min(side * aspect, 1.0)
    height = min(side / aspect, 1.0)
    if len(boxes) and generator.random() < BOX_CENTRED_PROBABILITY:
        box = boxes[generator.randrange(len(boxes))]
        left = (box[1] + box[3]) / 2 - generator.uniform(0.1, 0.9) * width
        top = (box[2] + box[4]) / 2 - generator.uniform(0.1, 0.9) * height
    else:
        left = generator.uniform(0.0, 1.0 - width)
        top = generator.uniform(0.0, 1.0 - height)
    left = min(max(left, 0.0), 1.0 - width)
    top = min(max(top, 0.0), 1.0 - height)
    return left, top, left + width, top + height


def flip_and_turn(picture, box_sets, generator):
    """Random mirror and quarter turns: the eight orientations of a board lying flat."""
    size = picture.shape[0]
    if generator.random() < 0.5:
        picture = picture[:, ::-1]
        for boxes in box_sets:
            boxes[:, [1, 3]] = size - boxes[:, [3, 1]]
    if generator.random() < 0.5:
        picture = picture[::-1]
        for boxes in box_sets:
            boxes[:, [2, 4]] = size - boxes[:, [4, 2]]
    if generator.random() < 0.5:
        picture = picture.transpose(1, 0, 2)
        for boxes in box_sets:
            boxes[:, [1, 2, 3, 4]] = boxes[:, [2, 1, 4, 3]]
    return np.ascontiguousarray(picture), box_sets


def rotate_slightly(picture, box_sets, generator):
    """Rotate by a few degrees, as when the board does not lie square to the camera."""
    size = picture.shape[0]
    angle = generator.uniform(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES)
    radians = math.radians(angle)
    growth = abs(math.cos(radians)) + abs(math.sin(radians))
    # Zoom in just enough that no corner of the rotated picture shows a mirrored border.
    scale = growth * generator.uniform(1.0, 1.05)
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    picture = cv2.warpAffine(picture, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # The upright box around a rotated box is larger than the defect; take part of the growth back.
    shrink = 1.0 - 0.5 * (1.0 - 1.0 / growth)
    rotated_sets = []
    for boxes in box_sets:
        if len(boxes) == 0:
            rotated_sets.append(boxes)
            continue
        corners_x = boxes[:, [1, 3, 3, 1]]
        corners_y = boxes[:, [2, 2, 4, 4]]
        new_x = matrix[0, 0] * corners_x + matrix[0, 1] * corners_y + matrix[0, 2]
        new_y = matrix[1, 0] * corners_x + matrix[1, 1] * corners_y + matrix[1, 2]
        centre_x = (new_x.min(axis=1) + new_x.max(axis=1)) / 2
        centre_y = (new_y.min(axis=1) + new_y.max(axis=1)) / 2
        half_width = (new_x.max(axis=1) - new_x.min(axis=1)) / 2 * shrink
        half_height = (new_y.max(axis=1) - new_y.min(axis=1)) / 2 * shrink
        rotated = boxes.copy()
        rotated[:, 1] = centre_x - half_width
        rotated[:, 2] = centre_y - half_height
        rotated[:, 3] = centre_x + half_width
        rotated[:, 4] = centre_y + half_height
        rotated_sets.append(rotated)
    return picture, rotated_sets


def change_appearance(picture, generator, numpy_generator):
    """Lighting, colour, sharpness and noise changes on a BGR uint8 picture."""
    image = picture.astype(np.float32) / 255.0
    if generator.random() < 0.8:
        gain = generator.uniform(0.6, 1.4)
        contrast = generator.uniform(0.7, 1.3)
        mean = float(image.mean())
        image = (image - mean) * contrast + mean * gain
    if generator.random() < 0.5:
        balance = np.array([generator.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
        image = image * balance
    if generator.random() < 0.5:
        saturation = generator.uniform(0.5, 1.4)
        grey = image.mean(axis=2, keepdims=True)
        image = grey + (image - grey) * saturation
    image = np.clip(image, 0.0, 1.0)
    if generator.random() < 0.5:
        image = image ** generator.uniform(0.67, 1.5)
    if generator.random() < 0.15:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + generator.uniform(-30.0, 30.0)) % 360.0
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if generator.random() < 0.1:
        size = image.shape[0]
        angle = generator.uniform(0.0, 2 * math.pi)
        ramp = np.linspace(-0.5, 0.5, size, dtype=np.float32)
        shade = 1.0 + generator.uniform(0.1, 0.4) * (math.cos(angle) * ramp[None, :] + math.sin(angle) * ramp[:, None])
        image = image * shade[..., None]
    sharpness = generator.random()
    if sharpness < 0.4:
        image = cv2.GaussianBlur(image, (0, 0), generator.uniform(0.3, 1.8))
    elif sharpness < 0.6:
        soft = cv2.GaussianBlur(image, (0, 0), 1.0)
        image = image + generator.uniform(0.3, 1.0) * (image - soft)
    if generator.random() < 0.4:
        sigma = generator.uniform(1.0, 10.0) / 255.0
        if generator.random() < 0.5:
            noise = numpy_generator.normal(0.0, sigma, image.shape).astype(np.float32)
        else:
            noise = numpy_generator.normal(0.0, sigma, image.shape[:2] + (1,)).astype(np.float32)
        image = image + noise
    result = np.clip(image * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if generator.random() < 0.2:
        quality = generator.randint(35, 90)
        encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return result


def to_tensors(picture_bgr, clear_boxes, uncertain_boxes, size):
    target, valid = make_targets(clear_boxes, size, STRIDE, uncertain_boxes)
    rgb = np.ascontiguousarray(picture_bgr[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb), torch.from_numpy(target), torch.from_numpy(valid)


class TrainingViews(Dataset):
    """Augmented views of the training split: (picture uint8 [3, S, S] RGB, target, valid)."""

    def __init__(self, size=INPUT_SIZE, split="train", augment=True):
        self.size = size
        self.paths = list_split(split)
        self.sizes = picture_sizes(self.paths, split)
        self.boxes = [read_boxes(path) for path in self.paths]
        self.augment = augment
        self.generator = random.Random()
        self.numpy_generator = np.random.default_rng()

    def __len__(self):
        return len(self.paths)

    def sampling_weights(self):
        """Per-picture weights that show the rare classes somewhat more often."""
        counts = np.zeros(NUM_CLASSES)
        for boxes in self.boxes:
            for class_id in np.unique(boxes[:, 0]).astype(int):
                counts[class_id] += 1
        class_weight = (counts.max() / np.maximum(counts, 1.0)) ** 0.5
        weights = np.ones(len(self.boxes))
        for index, boxes in enumerate(self.boxes):
            if len(boxes):
                weights[index] = class_weight[np.unique(boxes[:, 0]).astype(int)].max()
        return weights

    def one_view(self, index, out_size, min_side):
        boxes = self.boxes[index]
        view = sample_view(boxes, self.generator, min_side)
        picture = load_view(self.paths[index], self.sizes[index], view, out_size)
        clear, uncertain = boxes_in_view(boxes, view, out_size)
        picture, (clear, uncertain) = flip_and_turn(picture, [clear, uncertain], self.generator)
        return picture, clear, uncertain

    def __getitem__(self, index):
        size = self.size
        if not self.augment:
            view = (0.0, 0.0, 1.0, 1.0)
            picture = load_view(self.paths[index], self.sizes[index], view, size)
            clear, uncertain = boxes_in_view(self.boxes[index], view, size)
            return to_tensors(picture, clear, uncertain, size)

        if self.generator.random() < MOSAIC_PROBABILITY:
            half = size // 2
            picture = np.zeros((size, size, 3), dtype=np.uint8)
            clear_parts, uncertain_parts = [], []
            indices = [index] + [self.generator.randrange(len(self.paths)) for _ in range(3)]
            for position, source in enumerate(indices):
                part, clear, uncertain = self.one_view(source, half, 0.5)
                offset_x, offset_y = (position % 2) * half, (position // 2) * half
                picture[offset_y:offset_y + half, offset_x:offset_x + half] = part
                for boxes, parts in ((clear, clear_parts), (uncertain, uncertain_parts)):
                    boxes[:, [1, 3]] += offset_x
                    boxes[:, [2, 4]] += offset_y
                    parts.append(boxes)
            clear = np.concatenate(clear_parts)
            uncertain = np.concatenate(uncertain_parts)
        else:
            picture, clear, uncertain = self.one_view(index, size, MIN_VIEW_SIDE)

        if self.generator.random() < ROTATION_PROBABILITY:
            picture, (clear, uncertain) = rotate_slightly(picture, [clear, uncertain], self.generator)
            clear, cut_off = split_clipped(clear, size)
            uncertain = np.concatenate([clip_to_view(uncertain, size), cut_off])
        picture = change_appearance(picture, self.generator, self.numpy_generator)
        return to_tensors(picture, clear, uncertain, size)


def seed_worker(worker_id):
    """Give every data loader process its own random stream."""
    info = torch.utils.data.get_worker_info()
    seed = (torch.initial_seed() + worker_id) % (2 ** 31)
    info.dataset.generator = random.Random(seed)
    info.dataset.numpy_generator = np.random.default_rng(seed)


def zoom_views(zoom):
    """Views that cover a picture at an integer zoom: 1 -> the whole picture, 2 -> its four quarters."""
    step = 1.0 / zoom
    return [(column * step, row * step, (column + 1) * step, (row + 1) * step) for row in range(zoom) for column in range(zoom)]


class EvaluationViews(Dataset):
    """Unaugmented views of a split: (picture, target, valid, picture index, view index)."""

    def __init__(self, split, size=INPUT_SIZE, zoom=1, blur_sigma=0.0):
        self.split = split
        self.size = size
        self.paths = list_split(split)
        self.sizes = picture_sizes(self.paths, split)
        self.boxes = [read_boxes(path) for path in self.paths]
        self.views = zoom_views(zoom)
        self.blur_sigma = blur_sigma

    def __len__(self):
        return len(self.paths) * len(self.views)

    def view_boxes(self, item):
        """(clear, uncertain) pixel boxes of an item."""
        index, view_index = divmod(item, len(self.views))
        return boxes_in_view(self.boxes[index], self.views[view_index], self.size)

    def picture(self, item):
        index, view_index = divmod(item, len(self.views))
        picture = load_view(self.paths[index], self.sizes[index], self.views[view_index], self.size)
        if self.blur_sigma > 0.0:
            picture = cv2.GaussianBlur(picture, (0, 0), self.blur_sigma)
        return picture

    def __getitem__(self, item):
        clear, uncertain = self.view_boxes(item)
        return to_tensors(self.picture(item), clear, uncertain, self.size)


def cached_views(split, size=INPUT_SIZE, zoom=1, workers=8):
    """All evaluation views of a split as tensors, decoded once and kept on disk.

    Returns (pictures uint8 [views, 3, S, S], targets, valid, EvaluationViews).
    """
    views = EvaluationViews(split, size, zoom)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{split}_{size}_zoom{zoom}.npy"
    if cache_path.exists():
        pictures = torch.from_numpy(np.load(cache_path))
    else:
        loader = torch.utils.data.DataLoader(views, batch_size=32, num_workers=workers, shuffle=False)
        pictures = torch.cat([batch[0] for batch in loader])
        np.save(cache_path, pictures.numpy())
    labels = [make_targets(*views.view_boxes(item)[:1], size, STRIDE, views.view_boxes(item)[1]) for item in range(len(views))]
    targets = torch.from_numpy(np.stack([target for target, _ in labels]))
    valid = torch.from_numpy(np.stack([mask for _, mask in labels]))
    return pictures, targets, valid, views
