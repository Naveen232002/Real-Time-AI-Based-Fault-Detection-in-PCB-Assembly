"""Measure the quantised component detector on the PC the way the firmware uses it.

    python evaluate.py --model onnx\\components_v8n_384_int8.onnx --choose-thresholds [--install]
    python evaluate.py --model onnx\\components_v8n_384_int8.onnx --split test
    python evaluate.py --model ... --pictures ..\\bringup\\tilemap\\verify\\board_1\\view_*.png --sheet results\\camera.jpg

--choose-thresholds   picks one score threshold per class on the val views and stores them in
                      results\\thresholds.json; --install also writes components_thresholds.h into
                      firmware\\Model\\NUCLEO-N657X0-Q-Components. Per class: the threshold with the best
                      F-beta among those at which at least --min-precision of the boxes of that class lie
                      on a labelled part of that class; a class that never gets there takes the threshold
                      with the best precision. Classes named with --hide are never shown.
otherwise             the thresholds of results\\thresholds.json are used

Counting, per view scale (s1024 = whole tile, parts small; s512; s256 = parts large):
  a labelled part is *found* when a box overlaps it by at least half (intersection over union 0.5), and found
  *with the right name* when that box carries its class; a box is *on nothing* when it overlaps no labelled
  part by half.
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime

from common import CLASS_NAMES, INPUT_SIZE, NUM_CLASSES, PROJECT, RESULTS, VIEWS_DATASET, read_labels
from export_quantize import output_quantisation
from postprocess import candidate_cells, detections, logit_to_int8, quantise_outputs, score_of

SCALES = ("s1024", "s512", "s256")
FLOOR_LOGIT = -3.0  # cells below this score (0.047) are never looked at
SHORT_NAMES = ["R", "C", "EC", "IC", "L", "D", "LED", "Q", "X", "J", "SW", "?", "M"]
COLOURS = [
    (80, 80, 255), (255, 160, 80), (0, 200, 255), (120, 220, 0), (255, 120, 200), (0, 140, 255), (255, 255, 255),
    (220, 220, 0), (200, 100, 255), (60, 255, 160), (160, 220, 255), (150, 150, 150), (255, 90, 90),
]  # BGR


class Network:
    def __init__(self, path):
        model = onnx.load(str(path))
        self.quantisation = output_quantisation(model)
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.class_step, self.class_zero = self.quantisation["cls_s8"]
        for stride in (16, 32):
            assert self.quantisation[f"cls_s{stride}"] == (self.class_step, self.class_zero), "class maps differ"
        self.floor = logit_to_int8(FLOOR_LOGIT, self.class_step, self.class_zero)

    def cells(self, picture_bgr):
        tensor = cv2.cvtColor(picture_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        values = self.session.run(self.output_names, {self.input_name: tensor[np.newaxis]})
        outputs = quantise_outputs(dict(zip(self.output_names, values)), self.quantisation)
        return candidate_cells(outputs, self.floor)

    def thresholds_int8(self, logits):
        return np.array([logit_to_int8(value, self.class_step, self.class_zero) for value in logits], dtype=np.int32)


def labelled_boxes(label_path):
    rows = read_labels(label_path)
    classes = np.array([row[0] for row in rows], dtype=np.int32)
    boxes = np.array(
        [[(x - w / 2), (y - h / 2), (x + w / 2), (y + h / 2)] for _, x, y, w, h in rows], dtype=np.float32
    ).reshape(-1, 4) * INPUT_SIZE
    return boxes, classes


def overlaps(boxes_a, boxes_b):
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), np.float32)
    left = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    top = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    right = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    bottom = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-9)


def load_views(network, folder, limit=None):
    """Candidate cells and labels of every view of a folder of the views dataset."""
    paths = sorted((VIEWS_DATASET / "images" / folder).glob("*.jpg"))
    if limit:
        paths = paths[:: max(1, len(paths) // limit)][:limit]
    views = []
    for path in paths:
        picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        boxes, classes = labelled_boxes(VIEWS_DATASET / "labels" / folder / (path.stem + ".txt"))
        views.append({"path": path, "cells": network.cells(picture), "boxes": boxes, "classes": classes})
    return views


def precision_recall_curves(network, views):
    """Per class: detections at the floor threshold sorted by score, with a flag 'matches a part of its class'."""
    floor = np.full(NUM_CLASSES, network.floor, dtype=np.int32)
    scores = [[] for _ in range(NUM_CLASSES)]
    hits = [[] for _ in range(NUM_CLASSES)]
    labelled = np.zeros(NUM_CLASSES, dtype=np.int64)
    for view in views:
        boxes, classes, values = detections(view["cells"], network.quantisation, floor, INPUT_SIZE)
        labelled += np.bincount(view["classes"], minlength=NUM_CLASSES)
        table = overlaps(boxes, view["boxes"])
        for class_index in np.unique(classes):
            columns = np.nonzero(view["classes"] == class_index)[0]
            taken = np.zeros(len(columns), dtype=bool)
            for row in np.nonzero(classes == class_index)[0]:  # already sorted by score
                hit = False
                if len(columns):
                    candidates = np.where(taken, 0.0, table[row, columns])
                    best = int(candidates.argmax())
                    if candidates[best] >= 0.5:
                        taken[best] = True
                        hit = True
                scores[class_index].append(int(values[row]))
                hits[class_index].append(hit)
    return scores, hits, labelled


def average_precision(scores, hits, labelled):
    if labelled == 0 or not scores:
        return float("nan")
    order = np.argsort(-np.array(scores), kind="stable")
    hit = np.array(hits)[order]
    true_positives = np.cumsum(hit)
    false_positives = np.cumsum(~hit)
    recall = np.concatenate([[0.0], true_positives / labelled, [1.0]])
    precision = np.concatenate([[1.0], true_positives / np.maximum(true_positives + false_positives, 1), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.trapz(precision, recall))


def best_thresholds(network, scores, hits, labelled, beta, lowest, highest, min_precision):
    """One logit threshold per class: best F-beta among the thresholds that reach the wanted precision."""
    logits = []
    for class_index in range(NUM_CLASSES):
        values = np.array(scores[class_index], dtype=np.int32)
        hit = np.array(hits[class_index], dtype=bool)
        best = (-1.0, highest)          # (F-beta, logit) among the thresholds with enough precision
        most_precise = (-1.0, highest)  # (precision, logit) if no threshold has enough
        for threshold in range(network.floor, 128):
            logit = (threshold - network.class_zero) * network.class_step
            if not lowest <= logit <= highest:
                continue
            chosen = values >= threshold
            true_positives = int(hit[chosen].sum())
            found = int(chosen.sum())
            if found == 0 or labelled[class_index] == 0:
                continue
            precision = true_positives / found
            recall = true_positives / labelled[class_index]
            if precision + recall == 0:
                continue
            f_beta = (1 + beta * beta) * precision * recall / (beta * beta * precision + recall)
            if precision > most_precise[0]:
                most_precise = (precision, logit)
            if precision >= min_precision and f_beta > best[0]:
                best = (f_beta, logit)
        logits.append(round(float(best[1] if best[0] >= 0 else most_precise[1]), 4))
    return logits


def operating_point(network, views, thresholds):
    """Counts at the thresholds of the firmware."""
    labelled = np.zeros(NUM_CLASSES, dtype=np.int64)
    found_right = np.zeros(NUM_CLASSES, dtype=np.int64)
    found_any = np.zeros(NUM_CLASSES, dtype=np.int64)
    drawn = np.zeros(NUM_CLASSES, dtype=np.int64)
    right = np.zeros(NUM_CLASSES, dtype=np.int64)
    wrong_name = np.zeros(NUM_CLASSES, dtype=np.int64)
    on_nothing = np.zeros(NUM_CLASSES, dtype=np.int64)
    most = 0
    for view in views:
        boxes, classes, _ = detections(view["cells"], network.quantisation, thresholds, INPUT_SIZE)
        most = max(most, len(boxes))
        labelled += np.bincount(view["classes"], minlength=NUM_CLASSES)
        drawn += np.bincount(classes, minlength=NUM_CLASSES)
        table = overlaps(boxes, view["boxes"])
        taken = np.zeros(len(view["boxes"]), dtype=bool)
        for row in range(len(boxes)):
            if len(view["boxes"]) == 0:
                on_nothing[classes[row]] += 1
                continue
            candidates = np.where(taken, 0.0, table[row])
            best = int(candidates.argmax())
            if candidates[best] < 0.5:
                on_nothing[classes[row]] += 1
                continue
            taken[best] = True
            part_class = view["classes"][best]
            found_any[part_class] += 1
            if part_class == classes[row]:
                found_right[part_class] += 1
                right[classes[row]] += 1
            else:
                wrong_name[classes[row]] += 1
    return {
        "labelled": labelled, "found_right": found_right, "found_any": found_any, "drawn": drawn,
        "right": right, "wrong_name": wrong_name, "on_nothing": on_nothing, "most_boxes": most,
    }


def percent(part, whole):
    return f"{100.0 * part / whole:5.1f} %" if whole else "    -  "


def print_operating_point(title, counts):
    labelled, drawn = counts["labelled"].sum(), counts["drawn"].sum()
    print(f"{title}: {labelled} labelled parts, {drawn} boxes drawn (most in one view: {counts['most_boxes']})")
    print(f"    parts found: {counts['found_any'].sum()} ({percent(counts['found_any'].sum(), labelled)}), "
          f"with the right name: {counts['found_right'].sum()} ({percent(counts['found_right'].sum(), labelled)})")
    print(f"    boxes: right {counts['right'].sum()} ({percent(counts['right'].sum(), drawn)}), wrong name "
          f"{counts['wrong_name'].sum()} ({percent(counts['wrong_name'].sum(), drawn)}), on nothing "
          f"{counts['on_nothing'].sum()} ({percent(counts['on_nothing'].sum(), drawn)})")
    print(f"    {'class':24s} {'parts':>6s} {'found':>8s} {'named':>8s} | {'boxes':>6s} {'right':>8s} {'wrong':>6s} {'nothing':>7s}")
    for index, name in enumerate(CLASS_NAMES):
        print(f"    {name:24s} {counts['labelled'][index]:6d} {percent(counts['found_any'][index], counts['labelled'][index]):>8s} "
              f"{percent(counts['found_right'][index], counts['labelled'][index]):>8s} | {counts['drawn'][index]:6d} "
              f"{percent(counts['right'][index], counts['drawn'][index]):>8s} {counts['wrong_name'][index]:6d} {counts['on_nothing'][index]:7d}")


def draw(picture, boxes, classes, values, network, enlarge=2):
    canvas = cv2.resize(picture, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    for box, class_index, value in zip(boxes, classes, values):
        left, top, right, bottom = (int(round(coordinate * enlarge)) for coordinate in box)
        colour = COLOURS[class_index]
        cv2.rectangle(canvas, (left, top), (right, bottom), colour, 1)
        text = SHORT_NAMES[class_index]
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        y = top - 2 if top - height - 3 >= 0 else bottom + height + 2
        cv2.rectangle(canvas, (left, y - height - 1), (left + width + 1, y + 1), (0, 0, 0), -1)
        cv2.putText(canvas, text, (left + 1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
    return canvas


def save_sheet(path, pictures, columns):
    rows = (len(pictures) + columns - 1) // columns
    height, width = pictures[0].shape[:2]
    sheet = np.zeros((rows * height, columns * width, 3), np.uint8)
    for index, picture in enumerate(pictures):
        sheet[(index // columns) * height:(index // columns + 1) * height, (index % columns) * width:(index % columns + 1) * width] = picture
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", path)


def write_header(logits, model_name, description):
    install_dir = PROJECT / "firmware" / "Model" / "NUCLEO-N657X0-Q-Components"
    install_dir.mkdir(parents=True, exist_ok=True)
    names = ", ".join(f'"{name}"' for name in CLASS_NAMES)
    short = ", ".join(f'"{name}"' for name in SHORT_NAMES)
    values = ", ".join(f"{value:.4f}f" for value in logits)
    scores = ", ".join(f"{1 / (1 + np.exp(-value)):.2f}" for value in logits)
    (install_dir / "components_thresholds.h").write_text(
        "/*\n"
        " * Classes of the component detector and the score a box needs to be shown, per class.\n"
        f" * Generated by pcb_defect_n6\\components\\evaluate.py for {model_name}; do not edit by hand.\n"
        " * The thresholds are logits (score = 1 / (1 + exp(-logit))); as scores they are\n"
        f" *   {scores}\n"
        " */\n\n"
        "#ifndef COMPONENTS_THRESHOLDS_H\n#define COMPONENTS_THRESHOLDS_H\n\n"
        f'#define COMPONENTS_MODEL_DESCRIPTION "{description}"\n'
        f"#define COMPONENTS_CLASS_COUNT {NUM_CLASSES}\n"
        f"#define COMPONENTS_CLASS_NAMES {{{names}}}\n"
        f"#define COMPONENTS_SHORT_NAMES {{{short}}}\n"
        f"#define COMPONENTS_LOGIT_THRESHOLDS {{{values}}}\n\n"
        "#endif /* COMPONENTS_THRESHOLDS_H */\n",
        encoding="utf-8",
    )
    print("installed", install_dir / "components_thresholds.h")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=None, help="views per scale (default: all)")
    parser.add_argument("--choose-thresholds", action="store_true")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lowest", type=float, default=-1.4, help="lowest logit threshold allowed (score 0.20)")
    parser.add_argument("--highest", type=float, default=1.4, help="highest logit threshold allowed (score 0.80)")
    parser.add_argument("--min-precision", type=float, default=0.45)
    parser.add_argument("--hide", nargs="*", default=["Marker"], help="classes that are never shown")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--description", default="YOLOv8n 384x384 int8, 13 classes")
    parser.add_argument("--pictures", nargs="+", help="run on these pictures instead of the dataset views")
    parser.add_argument("--sheet", help="save a sheet with the boxes drawn")
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--tag", default=None, help="name of the result file in results\\")
    arguments = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    network = Network(arguments.model)
    thresholds_file = RESULTS / "thresholds.json"

    if arguments.pictures:
        logits = json.loads(thresholds_file.read_text())["logits"]
        thresholds = network.thresholds_int8(logits)
        drawn = []
        for pattern in arguments.pictures:
            for name in sorted(glob.glob(pattern)):
                picture = cv2.imread(name, cv2.IMREAD_COLOR)
                if picture.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                    picture = cv2.resize(picture, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
                boxes, classes, values = detections(network.cells(picture), network.quantisation, thresholds, INPUT_SIZE)
                counts = np.bincount(classes, minlength=NUM_CLASSES)
                summary = ", ".join(f"{SHORT_NAMES[index]} {count}" for index, count in enumerate(counts) if count)
                print(f"{Path(name).name}: {len(boxes)} boxes ({summary})")
                drawn.append(draw(picture, boxes, classes, values, network))
        if arguments.sheet and drawn:
            save_sheet(Path(arguments.sheet), drawn, arguments.columns)
        return

    all_views = {scale: load_views(network, f"{arguments.split}_{scale}", arguments.limit) for scale in SCALES}
    merged = [view for scale in SCALES for view in all_views[scale]]
    scores, hits, labelled = precision_recall_curves(network, merged)
    precisions = [average_precision(scores[index], hits[index], labelled[index]) for index in range(NUM_CLASSES)]
    print(f"{arguments.split}: {len(merged)} views, {labelled.sum()} labelled parts; average precision at overlap 0.5, "
          f"mean over classes {np.nanmean(precisions):.3f}")
    print("    " + ", ".join(f"{CLASS_NAMES[index]} {precisions[index]:.2f}" for index in range(NUM_CLASSES)))

    if arguments.choose_thresholds:
        logits = best_thresholds(
            network, scores, hits, labelled, arguments.beta, arguments.lowest, arguments.highest, arguments.min_precision
        )
        for name in arguments.hide:
            logits[CLASS_NAMES.index(name)] = 8.0  # above every int8 logit: the class is never shown
        thresholds_file.write_text(json.dumps({"model": Path(arguments.model).name, "beta": arguments.beta, "logits": logits}, indent=1))
        print("thresholds chosen on", arguments.split, "(scores):",
              ", ".join(f"{SHORT_NAMES[index]} {1 / (1 + np.exp(-logits[index])):.2f}" for index in range(NUM_CLASSES)))
        if arguments.install:
            write_header(logits, Path(arguments.model).name, arguments.description)
    else:
        logits = json.loads(thresholds_file.read_text())["logits"]
    thresholds = network.thresholds_int8(logits)

    summary = {"model": Path(arguments.model).name, "split": arguments.split, "logits": logits,
               "average_precision": dict(zip(CLASS_NAMES, precisions)), "scales": {}}
    for scale in SCALES:
        counts = operating_point(network, all_views[scale], thresholds)
        print_operating_point(f"{arguments.split} {scale} ({len(all_views[scale])} views)", counts)
        summary["scales"][scale] = {key: (value.tolist() if hasattr(value, "tolist") else value) for key, value in counts.items()}
    tag = arguments.tag or f"{Path(arguments.model).stem}_{arguments.split}"
    (RESULTS / f"{tag}.json").write_text(json.dumps(summary, indent=1))

    if arguments.sheet:
        drawn = []
        for scale in SCALES:
            views = all_views[scale]
            busy = sorted(views, key=lambda view: -len(view["boxes"]))[: max(1, arguments.columns)]
            for view in busy:
                picture = cv2.imread(str(view["path"]), cv2.IMREAD_COLOR)
                boxes, classes, values = detections(view["cells"], network.quantisation, thresholds, INPUT_SIZE)
                drawn.append(draw(picture, boxes, classes, values, network))
        save_sheet(Path(arguments.sheet), drawn, arguments.columns)


if __name__ == "__main__":
    main()
