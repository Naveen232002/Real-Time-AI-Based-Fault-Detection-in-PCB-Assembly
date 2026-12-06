"""Per-class confidence thresholds for the model that runs on the board, and what they deliver.

The detections are produced the way the firmware produces them: best class per box, confidence floor,
per-class non-maximum suppression at IoU 0.5, at most 20 boxes per class
(Middlewares/stm32-vision-models-postprocessing, od_pp_yolov8.c), then the per-class threshold of
main.c. For every class the threshold that maximises F1 is searched on the *test* split; precision and
recall with those thresholds are then measured on the *val* split, which was not used for anything else.

Usage: python tune_thresholds.py <model.onnx> [--zooms 1 2] [--max N]

Writes <model>_thresholds.json next to the model and prints the block to paste into app_config.h.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from eval_onnx import DATASET, NAMES, load_labels, run_model, views

FLOOR = 0.05  # lowest confidence considered
IOU_NMS = 0.5  # AI_OD_YOLOV8_PP_IOU_THRESHOLD
MAX_PER_CLASS = 20  # AI_OD_YOLOV8_PP_MAX_BOXES_LIMIT
IOU_MATCH = 0.5  # a detection is correct when it overlaps a labelled defect of its class this much
MIN_INSTANCES = 20  # classes with fewer test instances get the threshold tuned over all classes
CANDIDATES = np.round(np.arange(0.10, 0.81, 0.01), 2)


def iou_one_to_many(box, boxes):
    left = np.maximum(box[0], boxes[:, 0])
    top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2])
    bottom = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - intersection
    return intersection / np.maximum(union, 1e-9)


def firmware_postprocess(raw, size):
    """Detections (x1, y1, x2, y2 in input pixels, confidence, class) as computed on the board."""
    centres, scores = raw[:4].T, raw[4:].T
    classes = scores.argmax(axis=1)
    confidences = scores.max(axis=1)
    selected = confidences >= FLOOR
    centres, classes, confidences = centres[selected], classes[selected], confidences[selected]
    corners = np.stack(
        [
            centres[:, 0] - centres[:, 2] / 2,
            centres[:, 1] - centres[:, 3] / 2,
            centres[:, 0] + centres[:, 2] / 2,
            centres[:, 1] + centres[:, 3] / 2,
        ],
        axis=1,
    ) * size

    kept = []
    for class_index in np.unique(classes):
        indices = np.flatnonzero(classes == class_index)
        indices = indices[np.argsort(-confidences[indices], kind="stable")]
        survivors = []
        for index in indices:
            if survivors and (iou_one_to_many(corners[index], corners[survivors]) > IOU_NMS).any():
                continue
            survivors.append(index)
            if len(survivors) == MAX_PER_CLASS:
                break
        kept.extend(survivors)
    kept = np.array(kept, dtype=int)
    return np.column_stack([corners[kept], confidences[kept], classes[kept]]) if len(kept) else np.zeros((0, 6))


def collect(session, split, zooms, limit):
    """Per class: confidences of the detections, whether each one is correct, and the number of defects."""
    size = session.get_inputs()[0].shape[2]
    confidences = {index: [] for index in range(len(NAMES))}
    correct = {index: [] for index in range(len(NAMES))}
    instances = np.zeros(len(NAMES), dtype=int)
    image_paths = sorted((DATASET / "images" / split).glob("*"))[:limit]
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        labels = load_labels(split, image_path.stem)
        for zoom in zooms:
            for tile, tile_labels in views(image, labels, size, zoom, "area"):
                detections = firmware_postprocess(run_model(session, tile), size)
                for class_index in range(len(NAMES)):
                    targets = tile_labels[tile_labels[:, 0] == class_index][:, 1:]
                    instances[class_index] += len(targets)
                    candidates = detections[detections[:, 5] == class_index]
                    candidates = candidates[np.argsort(-candidates[:, 4], kind="stable")]
                    used = np.zeros(len(targets), dtype=bool)
                    for detection in candidates:
                        hit = False
                        if len(targets):
                            overlaps = iou_one_to_many(detection[:4], targets)
                            overlaps[used] = 0
                            best = int(overlaps.argmax())
                            if overlaps[best] >= IOU_MATCH:
                                used[best] = True
                                hit = True
                        confidences[class_index].append(detection[4])
                        correct[class_index].append(hit)
    return (
        {index: np.array(values) for index, values in confidences.items()},
        {index: np.array(values, dtype=bool) for index, values in correct.items()},
        instances,
        len(image_paths),
    )


def scores_at(confidence, correct, instances, threshold):
    selected = confidence >= threshold
    true_positives = int(correct[selected].sum())
    false_positives = int(selected.sum()) - true_positives
    false_negatives = int(instances) - true_positives
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(instances, 1)
    f1 = 2 * true_positives / max(2 * true_positives + false_positives + false_negatives, 1)
    return precision, recall, f1


def best_threshold(confidence, correct, instances):
    f1_values = [scores_at(confidence, correct, instances, threshold)[2] for threshold in CANDIDATES]
    return float(CANDIDATES[int(np.argmax(f1_values))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--zooms", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--max", type=int, default=None, help="only the first N images of each split")
    arguments = parser.parse_args()

    model_path = Path(arguments.model)
    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    confidences, correct, instances, images = collect(session, "test", arguments.zooms, arguments.max)
    all_confidences = np.concatenate(list(confidences.values()))
    all_correct = np.concatenate(list(correct.values()))
    overall = best_threshold(all_confidences, all_correct, instances.sum())
    thresholds = {}
    for class_index, name in enumerate(NAMES):
        if instances[class_index] >= MIN_INSTANCES:
            thresholds[name] = best_threshold(confidences[class_index], correct[class_index], instances[class_index])
        else:
            thresholds[name] = overall
    print(f"tuned on {images} test images, zoom {arguments.zooms}; single threshold for all classes would be {overall:.2f}")
    print("test instances per class:", dict(zip(NAMES, instances.tolist())))

    report = {"model": model_path.name, "tuned_on": "test split", "zooms": arguments.zooms, "global": overall,
              "per_class": thresholds, "validation": {}}
    for zoom in arguments.zooms:
        confidences, correct, instances, images = collect(session, "val", [zoom], arguments.max)
        print(f"\nval split, zoom {zoom} ({images} images, {int(instances.sum())} labelled defects)")
        print(f"  {'class':22s} {'defects':>7s} {'threshold':>9s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
        totals = np.zeros(3)
        rows = {}
        for class_index, name in enumerate(NAMES):
            if not instances[class_index]:
                continue
            threshold = thresholds[name]
            precision, recall, f1 = scores_at(confidences[class_index], correct[class_index], instances[class_index], threshold)
            selected = confidences[class_index] >= threshold
            true_positives = int(correct[class_index][selected].sum())
            totals += [true_positives, int(selected.sum()) - true_positives, instances[class_index] - true_positives]
            rows[name] = {"defects": int(instances[class_index]), "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
            print(f"  {name:22s} {instances[class_index]:7d} {threshold:9.2f} {precision:9.3f} {recall:7.3f} {f1:6.3f}")
        precision = totals[0] / max(totals[0] + totals[1], 1)
        recall = totals[0] / max(totals[0] + totals[2], 1)
        f1 = 2 * totals[0] / max(2 * totals[0] + totals[1] + totals[2], 1)
        rows["all"] = {"defects": int(instances.sum()), "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
        report["validation"][f"zoom_{zoom}"] = rows
        print(f"  {'all classes':22s} {int(instances.sum()):7d} {'':>9s} {precision:9.3f} {recall:7.3f} {f1:6.3f}")

    output_path = model_path.with_name(model_path.stem + "_thresholds.json")
    output_path.write_text(json.dumps(report, indent=2))
    print("\nwritten:", output_path)

    print("\n/* app_config.h */")
    print("#define CLASS_CONF_THRESHOLDS {\\")
    for class_index, name in enumerate(NAMES):
        separator = "," if class_index < len(NAMES) - 1 else " "
        closing = " \\" if class_index < len(NAMES) - 1 else " }"
        print(f"  {thresholds[name]:.2f}f{separator} /* {name} */{closing}")
    print(f"#define AI_OD_YOLOV8_PP_CONF_THRESHOLD    ({min(thresholds.values()):.2f}f)")


if __name__ == "__main__":
    main()
