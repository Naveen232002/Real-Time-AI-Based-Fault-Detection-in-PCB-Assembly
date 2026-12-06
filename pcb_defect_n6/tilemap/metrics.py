"""Accuracy measures for the tile map.

Three levels are reported:

  tiles    average precision of every class over all labelled tiles (threshold-free)
  defects  a ground-truth box is found when one of its tiles is flagged with the right class; a
           group of connected flagged tiles that touches no box of its class is a false alarm
  views    a view is flagged when any tile is flagged; clean views should not be, defective ones should
"""
import numpy as np
import torch
from scipy import ndimage

from common import NUM_CLASSES, STRIDE, box_tile_overlap, box_tiles

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def average_precision(scores, labels):
    """Area under the precision/recall curve of one class; nan when there is no positive."""
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order].astype(np.float64)
    precision = np.cumsum(sorted_labels) / np.arange(1, len(sorted_labels) + 1)
    return float((precision * sorted_labels).sum() / positives)


def tile_average_precision(logits, targets, valid):
    """Per-class average precision over the labelled tiles. Arrays are [views, classes, grid, grid]."""
    results = []
    for class_id in range(NUM_CLASSES):
        keep = valid[:, class_id].reshape(-1) > 0
        scores = logits[:, class_id].reshape(-1)[keep]
        labels = targets[:, class_id].reshape(-1)[keep]
        results.append(average_precision(scores, labels))
    return np.asarray(results)


class DefectIndex:
    """Per-box tile masks of a set of views, prepared once so that thresholds can be swept quickly."""

    def __init__(self, view_boxes, size, stride=STRIDE):
        """view_boxes: one (clear boxes, uncertain boxes) pair per view, pixel coordinates."""
        grid = size // stride
        count = len(view_boxes)
        self.grid = grid
        self.count = count
        self.touched = np.zeros((count, NUM_CLASSES, grid, grid), dtype=bool)
        self.box_view = []
        self.box_class = []
        self.box_masks = []
        self.has_clear = np.zeros(count, dtype=bool)
        self.has_any = np.zeros(count, dtype=bool)
        for view, (clear, uncertain) in enumerate(view_boxes):
            self.has_clear[view] = len(clear) > 0
            self.has_any[view] = len(clear) + len(uncertain) > 0
            for row in clear:
                tiles = box_tiles(row[1:5], size, stride)
                if tiles is None:
                    continue
                rows, columns, positive, any_overlap = tiles
                class_id = int(row[0])
                mask = np.zeros((grid, grid), dtype=bool)
                mask[rows, columns] = positive
                self.touched[view, class_id, rows, columns] |= any_overlap
                self.box_view.append(view)
                self.box_class.append(class_id)
                self.box_masks.append(mask)
            for row in uncertain:
                overlap = box_tile_overlap(row[1:5], size, stride)
                if overlap is None:
                    continue
                rows, columns, areas = overlap
                self.touched[view, int(row[0]), rows, columns] |= areas > 0.0
        self.box_view = np.asarray(self.box_view, dtype=np.int64)
        self.box_class = np.asarray(self.box_class, dtype=np.int64)
        self.touched_any = self.touched.any(axis=1)

    def box_scores(self, logits):
        """For every box: the highest logit of its own class, and of any class, over its tiles."""
        own = np.full(len(self.box_view), -np.inf, dtype=np.float32)
        best = np.full((len(self.box_view), NUM_CLASSES), -np.inf, dtype=np.float32)
        for index, (view, class_id, mask) in enumerate(zip(self.box_view, self.box_class, self.box_masks)):
            values = logits[view][:, mask]
            best[index] = values.max(axis=1)
            own[index] = best[index, class_id]
        return own, best

    def false_groups(self, logits, class_id, threshold):
        """Groups of connected flagged tiles of a class that touch no box of that class, per view."""
        counts = np.zeros(self.count, dtype=np.int32)
        flagged = logits[:, class_id] >= threshold
        for view in np.flatnonzero(flagged.any(axis=(1, 2))):
            groups, number = ndimage.label(flagged[view], structure=EIGHT_CONNECTED)
            justified = np.unique(groups[self.touched[view, class_id]])
            counts[view] = number - int((justified > 0).sum())
        return counts

    def summary(self, logits, thresholds):
        """All defect and view level numbers at the given per-class logit thresholds."""
        thresholds = np.asarray(thresholds, dtype=np.float32)
        own, best = self.box_scores(logits)
        found = own >= thresholds[self.box_class]
        found_any = (best >= thresholds[None, :]).any(axis=1)
        per_class = []
        false_total = np.zeros(self.count, dtype=np.int32)
        for class_id in range(NUM_CLASSES):
            selected = self.box_class == class_id
            false_counts = self.false_groups(logits, class_id, thresholds[class_id])
            false_total += false_counts
            boxes = int(selected.sum())
            hits = int(found[selected].sum())
            alarms = int(false_counts.sum())
            per_class.append({
                "boxes": boxes,
                "found": hits,
                "found_any_class": int(found_any[selected].sum()),
                "false_groups": alarms,
                "recall": hits / boxes if boxes else float("nan"),
                "precision": hits / (hits + alarms) if hits + alarms else float("nan"),
            })
        flagged = (logits >= thresholds[None, :, None, None]).any(axis=(1, 2, 3))
        clean = ~self.has_any
        defective = self.has_clear
        return {
            "per_class": per_class,
            "boxes": int(len(found)),
            "found": int(found.sum()),
            "found_any_class": int(found_any.sum()),
            "false_groups": int(false_total.sum()),
            "views": int(self.count),
            "clean_views": int(clean.sum()),
            "clean_views_flagged": int((flagged & clean).sum()),
            "defective_views": int(defective.sum()),
            "defective_views_flagged": int((flagged & defective).sum()),
        }

    def tune_thresholds(self, logits, candidates=None, minimum=-2.0, beta=1.0):
        """Per-class logit threshold with the best defect-level F score.

        beta weighs missed defects against false alarms: 1 gives the usual F1, 0.5 counts a false
        alarm like two missed defects (fewer alarms), 2 the other way round.
        """
        if candidates is None:
            candidates = np.arange(minimum, 6.01, 0.25)
        own, _ = self.box_scores(logits)
        chosen = np.zeros(NUM_CLASSES, dtype=np.float32)
        for class_id in range(NUM_CLASSES):
            selected = self.box_class == class_id
            boxes = int(selected.sum())
            best_score, best_threshold = -1.0, 0.0
            for threshold in candidates:
                hits = int((own[selected] >= threshold).sum())
                alarms = int(self.false_groups(logits, class_id, threshold).sum())
                if boxes:
                    weight = beta * beta
                    score = (1 + weight) * hits / ((1 + weight) * hits + weight * (boxes - hits) + alarms) if hits else 0.0
                else:
                    score = -float(alarms)  # no example to find: the fewest false alarms wins
                if score > best_score + 1e-9:
                    best_score, best_threshold = score, float(threshold)
            chosen[class_id] = best_threshold
        return chosen


@torch.no_grad()
def predict(model, pictures, device, batch_size=64):
    """Logits [views, classes, grid, grid] (float32 numpy) for uint8 pictures [views, 3, S, S]."""
    outputs = []
    for start in range(0, len(pictures), batch_size):
        batch = pictures[start:start + batch_size].to(device, non_blocking=True).float().div_(255.0)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            logits = model(batch)
        outputs.append(logits.float().cpu())
    return torch.cat(outputs).numpy()


def format_summary(summary, class_names):
    lines = []
    for name, entry in zip(class_names, summary["per_class"]):
        recall = f"{entry['recall']:.3f}" if entry["boxes"] else "  -  "
        lines.append(
            f"  {name:20s} boxes {entry['boxes']:4d}  found {entry['found']:4d}  recall {recall}  "
            f"false groups {entry['false_groups']:4d}"
        )
    boxes = max(summary["boxes"], 1)
    lines.append(
        f"  all classes: {summary['found']}/{summary['boxes']} boxes found with the right class "
        f"({summary['found'] / boxes:.3f}), {summary['found_any_class']} with any class "
        f"({summary['found_any_class'] / boxes:.3f}); {summary['false_groups']} false groups in {summary['views']} views"
    )
    lines.append(
        f"  views: {summary['defective_views_flagged']}/{summary['defective_views']} defective views flagged, "
        f"{summary['clean_views_flagged']}/{summary['clean_views']} clean views flagged"
    )
    return "\n".join(lines)
