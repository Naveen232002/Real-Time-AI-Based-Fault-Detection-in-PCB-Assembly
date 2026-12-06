"""Measure a tile-map network, choose the class thresholds, and write them for the firmware.

Usage (from pcb_defect_n6\\tilemap, with the project's Python):
    python evaluate.py --run fpn_384                       trained network (float, on the GPU)
    python evaluate.py --onnx onnx\\<name>_int8.onnx        quantised model (onnxruntime, CPU)
    python evaluate.py --compiled                          the graph ST Edge AI compiled last
                                                           (firmware\\Model\\st_ai_output_tilemap)
    options:  --thresholds file.json   use these thresholds instead of tuning them
              --beta 0.5               tune for fewer false alarms (F0.5 instead of F1)
              --install                write the thresholds header into the firmware model folder
              --name text              description stored with the thresholds

Data: the dataset's test split is used to choose the thresholds, the val split to report accuracy
(neither is used for training). Every picture is looked at twice: whole (zoom 1) and as four
quarters (zoom 2), which is how a closer or zoomed camera sees the same board.

The thresholds are logits (score = sigmoid(logit)), one per class, chosen to maximise the F1 score
on defects: a ground-truth box counts as found when one of its tiles is flagged with the right
class, a group of connected flagged tiles that touches no box of its class is a false alarm.
With --beta the F-beta score is used instead, to trade missed defects against false alarms.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import CLASS_NAMES, INPUT_SIZE, NUM_CLASSES, ROOT, RUNS_DIR, STRIDE, TILEMAP_DIR, make_targets
from dataset import EvaluationViews
from metrics import DefectIndex, format_summary, tile_average_precision

COMPILED_DIR = ROOT / "firmware" / "Model" / "st_ai_output_tilemap"
THRESHOLDS_HEADER = ROOT / "firmware" / "Model" / "NUCLEO-N657X0-Q-TileMap" / "tilemap_thresholds.h"
SHORT_NAMES = ["insufficient", "excess", "bridge", "void", "missing", "shifted", "burn", "damage", "oxidation"]
MIN_THRESHOLD = -1.0  # never flag below a score of 27 %
ZOOMS = (1, 2)


def torch_predictor(run):
    from model import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(RUNS_DIR / run / "last.pt", device)
    size = checkpoint["size"]

    @torch.no_grad()
    def predict(pictures):
        batch = pictures.to(device).float().div_(255.0)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            return model(batch).float().cpu().numpy()

    return predict, size, f"{run}, epoch {checkpoint['epoch']}, float"


def onnx_predictor(path):
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    size = model_input.shape[2]

    def predict(pictures):
        outputs = []
        for picture in pictures.numpy():
            tensor = picture[np.newaxis].astype(np.float32) / 255.0
            outputs.append(session.run(None, {model_input.name: tensor})[0])
        return np.concatenate(outputs)

    return predict, size, f"{Path(path).name}, quantised model"


def compiled_predictor():
    """The optimised graph that ST Edge AI generated code for: uint8 pictures in, int8 logits out."""
    import onnx
    import onnxruntime

    path = next(COMPILED_DIR.glob("*_OE_*.onnx"))
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    assert model_input.type == "tensor(uint8)" and model_input.shape[3] == 3, (model_input.type, model_input.shape)
    size = model_input.shape[1]
    quantisation = json.loads(next(COMPILED_DIR.glob("*_OE_*_Q.json")).read_text())
    output_name = session.get_outputs()[0].name
    scale, zero_point = output_quantisation(onnx.load(str(path)), quantisation, output_name)

    def predict(pictures):
        outputs = []
        for picture in pictures.numpy():
            tensor = np.ascontiguousarray(picture.transpose(1, 2, 0)[np.newaxis])
            raw = session.run(None, {model_input.name: tensor})[0]
            logits = (raw.astype(np.float32) - zero_point) * scale
            outputs.append(logits.transpose(0, 3, 1, 2))
        return np.concatenate(outputs)

    return predict, size, f"{path.name}, as compiled for the NPU (logit step {scale:.4f})"


def output_quantisation(model, quantisation, output_name):
    """Scale and zero point of the int8 output of the compiled graph."""
    from onnx import numpy_helper

    initialisers = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    node = producers[output_name]
    while node.op_type != "QuantizeLinear":
        node = producers[node.input[0]]
    return float(initialisers[node.input[1]]), int(initialisers[node.input[2]])


def collect(predict, split, size, zoom, workers):
    """Logits, labels and box index of every view of a split at one zoom."""
    views = EvaluationViews(split, size, zoom)
    loader = DataLoader(views, batch_size=32, num_workers=workers, shuffle=False)
    logits, targets, valid = [], [], []
    for pictures, batch_targets, batch_valid in loader:
        logits.append(predict(pictures))
        targets.append(batch_targets.numpy())
        valid.append(batch_valid.numpy())
    boxes = [views.view_boxes(item) for item in range(len(views))]
    return np.concatenate(logits), np.concatenate(targets), np.concatenate(valid), boxes


def labels_only(split, size, zoom):
    """Labels and box index of every view of a split, without decoding any picture."""
    views = EvaluationViews(split, size, zoom)
    boxes = [views.view_boxes(item) for item in range(len(views))]
    labels = [make_targets(clear, size, STRIDE, uncertain) for clear, uncertain in boxes]
    return np.stack([target for target, _ in labels]), np.stack([valid for _, valid in labels]), boxes


def choose_thresholds(logits, boxes, size, beta):
    index = DefectIndex(boxes, size)
    thresholds = index.tune_thresholds(logits, minimum=MIN_THRESHOLD, beta=beta)
    present = np.bincount(index.box_class, minlength=NUM_CLASSES) > 0
    if (~present).any() and present.any():
        # No example of the class outside the training split (oxidation): be at least as strict as
        # the typical class, and strict enough to give no false alarm on the tuning pictures.
        typical = float(np.median(thresholds[present]))
        for class_id in np.flatnonzero(~present):
            thresholds[class_id] = max(thresholds[class_id], typical)
    return thresholds


def write_header(thresholds, description):
    names = ", ".join(f'"{name}"' for name in SHORT_NAMES)
    values = ", ".join(f"{value:.2f}f" for value in thresholds)
    comments = "\n".join(
        f" *   {name:20s} logit {value:+.2f}  (score {100.0 / (1.0 + np.exp(-value)):2.0f} %)"
        for name, value in zip(CLASS_NAMES, thresholds)
    )
    THRESHOLDS_HEADER.write_text(
        f"""/*
 * Classes and decision thresholds of the tile-map network in this folder.
 * Generated by pcb_defect_n6\\tilemap\\evaluate.py --install; do not edit by hand, run it again.
 *
 * Network: {description}
 *
 * A tile is flagged for a class when its logit reaches the threshold of that class
 * (score = 1 / (1 + exp(-logit)); a logit of 0 is a score of 50 %). The values maximise the F1
 * score on the defects of the dataset's test split. Raise a value for fewer false alarms of that
 * class, lower it to miss fewer defects.
 *
{comments}
 */

#ifndef TILEMAP_THRESHOLDS_H
#define TILEMAP_THRESHOLDS_H

#define TILEMAP_MODEL_DESCRIPTION "{description}"

/* Short names, in the order of the network outputs */
#define TILEMAP_CLASS_NAMES \\
  {{ {names} }}

#define TILEMAP_LOGIT_THRESHOLDS \\
  {{ {values} }}

#endif /* TILEMAP_THRESHOLDS_H */
""",
        encoding="utf-8",
    )
    print("WROTE", THRESHOLDS_HEADER)
    installed = TILEMAP_DIR / "results" / "installed_thresholds.json"
    installed.write_text(
        json.dumps({"description": description, "thresholds": [round(float(value), 2) for value in thresholds]}, indent=1),
        encoding="utf-8",
    )
    print("WROTE", installed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run")
    source.add_argument("--onnx")
    source.add_argument("--compiled", action="store_true")
    source.add_argument("--from-logits", help="results\\logits_<tag>.npz written earlier with --save-logits")
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="F-beta used to choose the thresholds: 1 = F1, 0.5 = fewer false alarms, 2 = fewer misses")
    parser.add_argument("--save-logits", action="store_true", help="keep the logits of all views in results\\logits_<tag>.npz")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()

    saved = None
    if arguments.run:
        predict, size, description = torch_predictor(arguments.run)
        tag = arguments.run + "_float"
    elif arguments.onnx:
        predict, size, description = onnx_predictor(arguments.onnx)
        tag = Path(arguments.onnx).stem
    elif arguments.compiled:
        predict, size, description = compiled_predictor()
        tag = "compiled"
    else:
        saved = np.load(arguments.from_logits)
        size = INPUT_SIZE
        tag = Path(arguments.from_logits).stem.removeprefix("logits_")
        description = f"logits of {tag}"
    description = arguments.name or description
    print("model:", description)

    results = {"description": description, "size": size, "class_names": CLASS_NAMES, "beta": arguments.beta}
    data = {}
    for split in ("test", "val"):
        for zoom in ZOOMS:
            if saved is not None:
                data[split, zoom] = (saved[f"{split}_zoom{zoom}"].astype(np.float32), *labels_only(split, size, zoom))
            else:
                data[split, zoom] = collect(predict, split, size, zoom, arguments.workers)

    if arguments.save_logits:
        np.savez_compressed(
            TILEMAP_DIR / "results" / f"logits_{tag}.npz",
            **{f"{split}_zoom{zoom}": data[split, zoom][0].astype(np.float16) for split in ("test", "val") for zoom in ZOOMS},
        )

    if arguments.thresholds:
        thresholds = np.asarray(json.loads(Path(arguments.thresholds).read_text())["thresholds"], dtype=np.float32)
        print("thresholds read from", arguments.thresholds)
    else:
        tuning_logits = np.concatenate([data["test", zoom][0] for zoom in ZOOMS])
        tuning_boxes = [boxes for zoom in ZOOMS for boxes in data["test", zoom][3]]
        thresholds = choose_thresholds(tuning_logits, tuning_boxes, size, arguments.beta)
    results["thresholds"] = [round(float(value), 2) for value in thresholds]
    print("thresholds (logit):", ", ".join(f"{name} {value:+.2f}" for name, value in zip(SHORT_NAMES, thresholds)))

    for split in ("test", "val"):
        for zoom in ZOOMS:
            logits, targets, valid, boxes = data[split, zoom]
            precision = tile_average_precision(logits, targets, valid)
            summary = DefectIndex(boxes, size).summary(logits, thresholds)
            summary["tile_average_precision"] = [None if np.isnan(value) else round(float(value), 4) for value in precision]
            summary["tile_map"] = round(float(np.nanmean(precision)), 4)
            results[f"{split}_zoom{zoom}"] = summary
            role = "threshold tuning" if split == "test" else "REPORT"
            print(f"\n{split} split, zoom {zoom} ({role}): {summary['views']} views, tile mAP {summary['tile_map']:.3f}")
            print(format_summary(summary, CLASS_NAMES))

    if arguments.beta != 1.0:
        tag += f"_beta{arguments.beta:g}"
    output = TILEMAP_DIR / "results" / f"evaluation_{tag}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("\nWROTE", output)
    if arguments.install:
        write_header(thresholds, description)


if __name__ == "__main__":
    main()
