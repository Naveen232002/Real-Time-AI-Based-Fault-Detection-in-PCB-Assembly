"""What the firmware does behind the component network, written with numpy on the same int8 numbers.

The network gives, for each of the strides 8, 16 and 32, a map of class logits [H, W, 13] and a map of box
logits [H, W, 64], all int8. The firmware (app_components.c)

  1. looks at every cell: the class with the highest logit among those that reach their class threshold makes
     the cell a candidate (int8 comparisons only);
  2. computes the box of each candidate: for each of the four sides the 16 logits are turned into a
     distance (softmax, then the mean bin number), in units of the stride, from the cell centre;
  3. sorts the candidates by score and drops every candidate that overlaps a better one by more than
     NMS_OVERLAP (intersection over union), whatever its class.

evaluate.py uses these functions to measure exactly that behaviour; the C code is checked against them.
"""
import numpy as np

STRIDES = (8, 16, 32)
BINS = 16
NMS_OVERLAP = 0.5
MAX_CANDIDATES = 400  # best candidates that enter the suppression step
MAX_DETECTIONS = 200  # boxes reported per picture


def quantise_outputs(float_outputs, quantisation):
    """Outputs of the QDQ model as onnxruntime returns them (float, [1, C, H, W]) -> int8 [H, W, C]."""
    result = {}
    for name, values in float_outputs.items():
        step, zero_point = quantisation[name]
        quantised = np.clip(np.rint(values[0] / step) + zero_point, -128, 127).astype(np.int8)
        result[name] = np.ascontiguousarray(quantised.transpose(1, 2, 0))
    return result


def candidate_cells(outputs, floor):
    """Cells with at least one class logit >= floor (int8), from all strides.

    Returns (stride, centre x, centre y, class logits [n, classes], box logits [n, 64]).
    """
    strides, centres_x, centres_y, class_logits, box_logits = [], [], [], [], []
    for stride in STRIDES:
        classes = outputs[f"cls_s{stride}"]
        boxes = outputs[f"box_s{stride}"]
        rows, columns = np.nonzero(classes.max(axis=2) >= floor)
        strides.append(np.full(len(rows), stride, dtype=np.int32))
        centres_x.append((columns + 0.5) * stride)
        centres_y.append((rows + 0.5) * stride)
        class_logits.append(classes[rows, columns])
        box_logits.append(boxes[rows, columns])
    return (
        np.concatenate(strides),
        np.concatenate(centres_x).astype(np.float32),
        np.concatenate(centres_y).astype(np.float32),
        np.concatenate(class_logits),
        np.concatenate(box_logits),
    )


def distances(box_logits, step, zero_point):
    """int8 box logits [n, 64] -> distances to the four sides in units of the stride [n, 4]."""
    logits = (box_logits.astype(np.float32) - zero_point) * step
    logits = logits.reshape(-1, 4, BINS)
    logits -= logits.max(axis=2, keepdims=True)
    weights = np.exp(logits)
    return (weights * np.arange(BINS, dtype=np.float32)).sum(axis=2) / weights.sum(axis=2)


def overlap(box, others):
    left = np.maximum(box[0], others[:, 0])
    top = np.maximum(box[1], others[:, 1])
    right = np.minimum(box[2], others[:, 2])
    bottom = np.minimum(box[3], others[:, 3])
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return intersection / np.maximum(area + areas - intersection, 1e-9)


def detections(cells, quantisation, thresholds, size):
    """Candidate cells -> boxes [m, 4] (left, top, right, bottom in pixels), classes [m], int8 scores [m].

    thresholds: int8 threshold per class, in the quantisation of the class maps.
    """
    strides, centres_x, centres_y, class_logits, box_logits = cells
    if len(strides) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int32), np.zeros(0, np.int32)
    passing = class_logits.astype(np.int32) >= thresholds[np.newaxis, :]
    masked = np.where(passing, class_logits.astype(np.int32), -1000)
    best_class = masked.argmax(axis=1)
    best_score = masked.max(axis=1)
    keep = best_score > -1000
    strides, centres_x, centres_y = strides[keep], centres_x[keep], centres_y[keep]
    best_class, best_score, box_logits = best_class[keep], best_score[keep], box_logits[keep]

    order = np.argsort(-best_score, kind="stable")[:MAX_CANDIDATES]
    strides, centres_x, centres_y = strides[order], centres_x[order], centres_y[order]
    best_class, best_score, box_logits = best_class[order], best_score[order], box_logits[order]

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
    boxes = np.clip(boxes, 0, size)

    kept = []
    for index in range(len(boxes)):
        if kept and (overlap(boxes[index], boxes[kept]) > NMS_OVERLAP).any():
            continue
        kept.append(index)
        if len(kept) == MAX_DETECTIONS:
            break
    kept = np.array(kept, dtype=np.int64)
    return boxes[kept], best_class[kept].astype(np.int32), best_score[kept].astype(np.int32)


def logit_to_int8(logit, step, zero_point):
    """Smallest int8 value whose logit is at least `logit` (how the firmware converts its thresholds)."""
    return int(np.clip(np.ceil(logit / step) + zero_point, -127, 127))


def score_of(value, step, zero_point):
    """Score 0..1 of an int8 class logit."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(value, dtype=np.float32) - zero_point) * step))
