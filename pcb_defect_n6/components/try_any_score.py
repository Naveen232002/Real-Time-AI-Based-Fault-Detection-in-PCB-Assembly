"""Experiment: decide "is there a component" from the sum of all class scores of a cell.

The class of a small part is often uncertain (resistor 0.3, capacitor 0.3), although the network is sure
that something is there. This compares, on val views,

  A  a cell is a candidate when one class reaches its own threshold (what evaluate.py measures so far);
  B  a cell is a candidate when the sum of its class scores reaches one threshold; the box takes the class
     with the highest score, and counts as named only when that score reaches a naming threshold.

    python try_any_score.py --model onnx\\components_v8n_384_int8.onnx [--limit 300]
"""
import argparse
import json

import numpy as np

from common import INPUT_SIZE, NUM_CLASSES, RESULTS
from evaluate import SCALES, Network, load_views, operating_point, overlaps
from postprocess import MAX_CANDIDATES, MAX_DETECTIONS, NMS_OVERLAP, STRIDES, distances, overlap


def any_detections(cells, quantisation, class_step, class_zero, threshold):
    """Boxes from the summed class scores: boxes, best class, summed score, score of the best class."""
    strides, centres_x, centres_y, class_logits, box_logits = cells
    if len(strides) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    scores = 1.0 / (1.0 + np.exp(-(class_logits.astype(np.float32) - class_zero) * class_step))
    summed = scores.sum(axis=1)
    keep = summed >= threshold
    strides, centres_x, centres_y = strides[keep], centres_x[keep], centres_y[keep]
    scores, summed, box_logits = scores[keep], summed[keep], box_logits[keep]
    order = np.argsort(-summed, kind="stable")[:MAX_CANDIDATES]
    strides, centres_x, centres_y = strides[order], centres_x[order], centres_y[order]
    scores, summed, box_logits = scores[order], summed[order], box_logits[order]
    boxes = np.zeros((len(order), 4), np.float32)
    for stride in STRIDES:
        chosen = strides == stride
        if chosen.any():
            step, zero_point = quantisation[f"box_s{stride}"]
            sides = distances(box_logits[chosen], step, zero_point) * stride
            boxes[chosen, 0] = centres_x[chosen] - sides[:, 0]
            boxes[chosen, 1] = centres_y[chosen] - sides[:, 1]
            boxes[chosen, 2] = centres_x[chosen] + sides[:, 2]
            boxes[chosen, 3] = centres_y[chosen] + sides[:, 3]
    boxes = np.clip(boxes, 0, INPUT_SIZE)
    kept = []
    for index in range(len(boxes)):
        if kept and (overlap(boxes[index], boxes[kept]) > NMS_OVERLAP).any():
            continue
        kept.append(index)
        if len(kept) == MAX_DETECTIONS:
            break
    kept = np.array(kept, dtype=np.int64)
    return boxes[kept], scores[kept].argmax(axis=1).astype(np.int32), summed[kept], scores[kept].max(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=300)
    arguments = parser.parse_args()

    network = Network(arguments.model)
    logits = json.loads((RESULTS / "thresholds.json").read_text())["logits"]
    thresholds = network.thresholds_int8(logits)
    for scale in SCALES:
        views = load_views(network, f"val_{scale}", arguments.limit)
        counts = operating_point(network, views, thresholds)
        labelled = counts["labelled"].sum()
        drawn = counts["drawn"].sum()
        print(f"{scale}: {labelled} labelled parts in {len(views)} views")
        print(f"   A  class thresholds: found {100 * counts['found_any'].sum() / labelled:5.1f} %, right name "
              f"{100 * counts['found_right'].sum() / labelled:5.1f} %, boxes {drawn}, on nothing {100 * counts['on_nothing'].sum() / drawn:5.1f} %")

        # B: everything above a low sum, then count per threshold
        records = []  # (summed score, found a part, best class right, score of the best class)
        for view in views:
            boxes, classes, summed, best = any_detections(view["cells"], network.quantisation, network.class_step, network.class_zero, 0.10)
            table = overlaps(boxes, view["boxes"])
            taken = np.zeros(len(view["boxes"]), dtype=bool)
            for row in range(len(boxes)):
                hit = right = False
                if len(view["boxes"]):
                    candidates = np.where(taken, 0.0, table[row])
                    part = int(candidates.argmax())
                    if candidates[part] >= 0.5:
                        taken[part] = True
                        hit = True
                        right = view["classes"][part] == classes[row]
                records.append((summed[row], hit, right, best[row]))
        records = np.array(records, dtype=np.float32)
        order = np.argsort(-records[:, 0])
        hits = np.cumsum(records[order, 1])
        precision = hits / np.arange(1, len(order) + 1)
        recall = hits / labelled
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        average = float(np.trapz(np.concatenate([[1.0], envelope]), np.concatenate([[0.0], recall])))
        print(f"   B  summed score: average precision of 'a part is here' {average:.3f}")
        for threshold in (0.25, 0.30, 0.35, 0.40, 0.50):
            chosen = records[:, 0] >= threshold
            found = records[chosen, 1].sum()
            boxes_drawn = chosen.sum()
            right = records[chosen, 2].sum()
            print(f"      sum >= {threshold:.2f}: found {100 * found / labelled:5.1f} %, right class {100 * right / labelled:5.1f} %, "
                  f"boxes {boxes_drawn}, on nothing {100 * (boxes_drawn - found) / boxes_drawn:5.1f} %")
        chosen = records[:, 0] >= 0.35
        for naming in (0.3, 0.4, 0.5, 0.6):
            named = chosen & (records[:, 3] >= naming)
            on_part = named & (records[:, 1] > 0)
            print(f"      sum >= 0.35, named when best class >= {naming:.1f}: {named.sum()} of {chosen.sum()} boxes named, "
                  f"{100 * records[named, 2].sum() / max(named.sum(), 1):5.1f} % of the names right "
                  f"({100 * records[on_part, 2].sum() / max(on_part.sum(), 1):5.1f} % of those on a labelled part)")


if __name__ == "__main__":
    main()
