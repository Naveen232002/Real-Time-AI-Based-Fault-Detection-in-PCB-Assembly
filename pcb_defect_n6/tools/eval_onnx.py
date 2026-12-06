"""mAP of an exported ONNX model (float or int8 QDQ) on the dataset, as the STM32N6 firmware sees it.

The model output is (1, 4 + classes, boxes) with centre/size normalised to 0..1, exactly what the firmware
post-processing receives. Scoring follows the Ultralytics validator (IoU 0.5..0.95, confidence 0.001).

Usage: python eval_onnx.py <model.onnx> [--filter area|linear|nearest] [--zoom N] [--split val|test] [--max N]

--zoom 1 (default) feeds the whole image resized to the network input: the camera frames the same area
as the dataset pictures. --zoom N resizes the image to N times the network input and feeds the N x N
tiles one by one: the camera is N times closer (or CAMERA_ZOOM_PERCENT = N * 100 in app_config.h), so
every defect is N times larger for the network. A defect counts for a tile when at least half of it is
inside the tile.

The resize filter matters: "area" averages the source pixels (what Ultralytics uses when shrinking),
"linear" and "nearest" skip pixels the way a simple hardware decimator does.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "final_solder"
onnxruntime.set_default_logger_severity(3)  # the graphs written by ST Edge AI trigger harmless shape warnings
NAMES = [
    "insufficient_solder", "excess_solder", "solder_bridge", "solder_void", "missing_component",
    "shifted_component", "burn", "physical_damage", "oxidation",
]
IOU_LEVELS = torch.linspace(0.5, 0.95, 10)
FILTERS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}
MIN_VISIBLE = 0.5  # share of a labelled box that must lie inside a tile


def load_labels(split, stem):
    """Labels of one image as rows of (class, x1, y1, x2, y2), coordinates as fractions of the image."""
    label_path = DATASET / "labels" / split / (stem + ".txt")
    rows = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if line.strip():
                class_index, x, y, w, h = map(float, line.split()[:5])
                rows.append([class_index, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def views(image, labels, size, zoom, filter_name):
    """Yield (network input picture, labels in input pixels) for every tile of the zoomed image."""
    full = size * zoom
    resized = cv2.resize(image, (full, full), interpolation=FILTERS[filter_name])
    boxes = labels.copy()
    boxes[:, 1:] *= full
    for row in range(zoom):
        for column in range(zoom):
            left, top = column * size, row * size
            tile = resized[top:top + size, left:left + size]
            if not len(boxes):
                yield tile, boxes
                continue
            clipped = boxes.copy()
            clipped[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - left, 0, size)
            clipped[:, [2, 4]] = np.clip(boxes[:, [2, 4]] - top, 0, size)
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])
            visible = (clipped[:, 3] - clipped[:, 1]) * (clipped[:, 4] - clipped[:, 2])
            yield tile, clipped[visible >= MIN_VISIBLE * np.maximum(area, 1e-6)]


def run_model(session, tile):
    """Raw network output (4 + classes, boxes) for one BGR picture of the network input size.

    Exported models take float32 RGB, channel first, 0..1. The copy that ST Edge AI compiles
    (st_ai_output/*_OE_*.onnx) takes what the camera delivers: uint8 RGB, channel last, 0..255.
    """
    model_input = session.get_inputs()[0]
    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    if "uint8" in model_input.type:
        tensor = rgb
    else:
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return session.run(None, {model_input.name: np.ascontiguousarray(tensor[np.newaxis])})[0][0]


def match(detections, labels):
    """True-positive matrix (detections x IoU levels), same greedy rule as the Ultralytics validator."""
    correct = np.zeros((detections.shape[0], len(IOU_LEVELS)), dtype=bool)
    if not len(labels) or not len(detections):
        return correct
    iou = box_iou(labels[:, 1:], detections[:, :4])
    same_class = labels[:, 0:1] == detections[:, 5]
    iou = (iou * same_class).numpy()
    for level_index, threshold in enumerate(IOU_LEVELS.tolist()):
        pairs = np.nonzero(iou >= threshold)
        pairs = np.array(pairs).T
        if pairs.shape[0]:
            if pairs.shape[0] > 1:
                pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
                pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
                pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
            correct[pairs[:, 1].astype(int), level_index] = True
    return correct


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("legacy_filter", nargs="?", choices=list(FILTERS), help=argparse.SUPPRESS)
    parser.add_argument("--filter", choices=list(FILTERS), default="area")
    parser.add_argument("--zoom", type=int, default=1)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--max", type=int, default=None, help="only the first N images")
    arguments = parser.parse_args()
    filter_name = arguments.legacy_filter or arguments.filter

    model_path = Path(arguments.model)
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    size = session.get_inputs()[0].shape[2]

    image_paths = sorted((DATASET / "images" / arguments.split).glob("*"))[:arguments.max]
    true_positives, confidences, predicted_classes, target_classes = [], [], [], []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        labels = load_labels(arguments.split, image_path.stem)
        for tile, tile_labels in views(image, labels, size, arguments.zoom, filter_name):
            prediction = torch.from_numpy(run_model(session, tile).copy())[None]
            prediction[:, :4] *= size  # back to input pixels for NMS
            detections = non_max_suppression(prediction, conf_thres=0.001, iou_thres=0.7, max_det=300)[0]
            tile_labels = torch.from_numpy(tile_labels)

            true_positives.append(match(detections, tile_labels))
            confidences.append(detections[:, 4].numpy())
            predicted_classes.append(detections[:, 5].numpy())
            target_classes.append(tile_labels[:, 0].numpy())

    results = ap_per_class(
        np.concatenate(true_positives),
        np.concatenate(confidences),
        np.concatenate(predicted_classes),
        np.concatenate(target_classes),
        names=dict(enumerate(NAMES)),
    )
    average_precision, class_indices = results[5], results[6]
    ap50 = average_precision[:, 0]
    views_count = len(image_paths) * arguments.zoom ** 2
    print(
        f"RESULT {model_path.name} @ {size}px zoom {arguments.zoom} ({filter_name} resize) on {len(image_paths)} "
        f"{arguments.split} images, {views_count} views, {int(sum(len(t) for t in target_classes))} labelled defects: "
        f"mAP50={ap50.mean():.3f} mAP50-95={average_precision.mean():.3f}"
    )
    print("   per-class AP50:", {NAMES[int(index)]: round(float(value), 3) for index, value in zip(class_indices, ap50)})


if __name__ == "__main__":
    main()
