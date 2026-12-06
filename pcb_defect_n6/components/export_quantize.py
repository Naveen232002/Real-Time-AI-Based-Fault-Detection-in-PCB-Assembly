"""Export the component detector to ONNX and quantise it to int8 for the STM32N6 Neural-ART.

Usage (from pcb_defect_n6\\components, with the project's Python):
    python export_quantize.py --run v8n_384 [--weights last|best] [--name components_v8n_384]

The exported graph ends at the last convolutions of the YOLOv8 head. Everything behind them (the
distribution-to-distance step, the box arithmetic and the suppression of double detections) would run on the
processor in any case; here it is left out of the network and done by the firmware only for the few cells
whose class score passes the threshold.

  input    "image"    [1, 3, 384, 384] RGB, 0..1 (quantised with a step of 1/255: the camera bytes fit directly)
  outputs  for the strides 8, 16 and 32 (48 x 48, 24 x 24 and 12 x 12 cells):
           "box_sN"   [1, 64, H, W]  four sides x 16 bins: logits of the distance from the cell centre to the
                                     left, top, right and bottom edge of the box, in units of the stride
           "cls_sN"   [1, 13, H, W]  one logit per class; score = sigmoid(logit)

Quantisation as for the tile map: static, QDQ, per-channel int8 weights, activation ranges from the 99.999th
percentile of calibration views (training views). The class logits use the fixed range -8..8 on all three
strides, so that the firmware compares raw int8 values with one int8 threshold per class.

The box logits get the range that the cells with a component need (box_ranges.py). Left to the calibration,
their range would be set by the empty cells, where the training leaves values of -80..80 that nobody reads,
and the boxes would be drawn with a step six times coarser.
"""
import argparse
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from ultralytics import YOLO

from box_ranges import foreground_box_logits, needed_range
from common import INPUT_SIZE, ONNX_DIR, RUNS, VIEWS_DATASET

OPSET = 17
HISTOGRAM_CHUNK = 10
STRIDES = (8, 16, 32)
OUTPUT_NAMES = [f"{kind}_s{stride}" for stride in STRIDES for kind in ("box", "cls")]


class RawHeads(nn.Module):
    """The detector up to the last convolutions of its head, without decoding."""

    def __init__(self, detection_model):
        super().__init__()
        self.layers = detection_model.model
        self.saved = set(detection_model.save)

    def forward(self, x):
        outputs = []
        for layer in self.layers[:-1]:
            if layer.f != -1:
                x = outputs[layer.f] if isinstance(layer.f, int) else [x if index == -1 else outputs[index] for index in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.saved else None)
        head = self.layers[-1]
        features = [x if index == -1 else outputs[index] for index in head.f]
        results = []
        for level, feature in enumerate(features):
            results.append(head.cv2[level](feature))
            results.append(head.cv3[level](feature))
        return tuple(results)


def snapshot_of(run, which):
    """Copy the checkpoint first: the trainer may be rewriting it while this script runs."""
    source = RUNS / run / "weights" / f"{which}.pt"
    target = ONNX_DIR / f"{run}_{which}_snapshot.pt"
    for _ in range(5):
        try:
            shutil.copyfile(source, target)
            torch.load(str(target), map_location="cpu", weights_only=False)
            return target
        except Exception as error:  # half-written file: try again shortly
            last_error = error
            time.sleep(3)
    raise SystemExit(f"cannot read {source}: {last_error}")


def export_float(checkpoint, path):
    yolo = YOLO(str(checkpoint))
    detection_model = yolo.model.float().eval()
    detection_model.fuse()
    wrapper = RawHeads(detection_model).eval()
    picture = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        shapes = [tuple(tensor.shape) for tensor in wrapper(picture)]
    torch.onnx.export(
        wrapper,
        (picture,),
        str(path),
        opset_version=OPSET,
        input_names=["image"],
        output_names=OUTPUT_NAMES,
        do_constant_folding=True,
        dynamo=False,
    )
    exported = onnx.load(str(path))
    onnx.checker.check_model(exported)
    return exported, shapes, dict(yolo.names)


class CalibrationViews(CalibrationDataReader):
    def __init__(self, input_name, samples):
        paths = sorted((VIEWS_DATASET / "images" / "train").glob("*.jpg"))
        random.Random(0).shuffle(paths)
        self.paths = paths[:samples]
        self.input_name = input_name
        self.index = 0
        self.end = len(self.paths)

    def __len__(self):
        return len(self.paths)

    def set_range(self, start_index, end_index):
        self.index = start_index
        self.end = end_index

    def get_next(self):
        if self.index >= self.end:
            return None
        picture = cv2.imread(str(self.paths[self.index]), cv2.IMREAD_COLOR)
        self.index += 1
        tensor = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return {self.input_name: np.ascontiguousarray(tensor[np.newaxis])}

    def rewind(self):
        self.index = 0
        self.end = len(self.paths)


def silu_ranges(model):
    """Quantisation ranges around every SiLU of a QDQ model: (output tensor, input step, output step, output minimum)."""
    graph = model.graph
    initialisers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    found = []
    for node in graph.node:
        if node.op_type != "Sigmoid":
            continue
        source = producers.get(node.input[0])
        if source is None or source.op_type != "DequantizeLinear":
            continue
        input_scale = float(initialisers[source.input[1]])
        multiply = None
        for user in consumers.get(node.output[0], []):
            if user.op_type == "Mul":
                multiply = user
            elif user.op_type == "QuantizeLinear":
                for dequantise in consumers.get(user.output[0], []):
                    for later in consumers.get(dequantise.output[0], []):
                        if later.op_type == "Mul":
                            multiply = later
        if multiply is None:
            continue
        for user in consumers.get(multiply.output[0], []):
            if user.op_type == "QuantizeLinear":
                output_scale = float(initialisers[user.input[1]])
                zero_point = int(initialisers[user.input[2]])
                found.append((multiply.output[0], input_scale, output_scale, (-128 - zero_point) * output_scale))
    return found


def quantise(float_path, output_path, samples, percentile, logit_range, widen=None, max_silu_gain=None):
    """Calibrate and quantise; a second pass widens the SiLU output ranges that were asked for (see the tile map)."""
    prepared_path = float_path.with_name(float_path.stem + "_prepared.onnx")
    quant_pre_process(str(float_path), str(prepared_path), skip_symbolic_shape=True)
    prepared = onnx.load(str(prepared_path))
    input_name = prepared.graph.input[0].name
    low, high = (np.float32(value) for value in logit_range)
    samples -= samples % HISTOGRAM_CHUNK
    overrides = {input_name: [{"rmin": np.float32(0.0), "rmax": np.float32(1.0)}]}
    for output in prepared.graph.output:
        if output.name.startswith("cls_"):
            overrides[output.name] = [{"rmin": low, "rmax": high}]
    for stride, logits in foreground_box_logits(float_path, min(samples, 120)).items():
        box_low, box_high = needed_range(logits)
        overrides[f"box_s{stride}"] = [{"rmin": np.float32(box_low), "rmax": np.float32(box_high)}]
        print(f"box logits, stride {stride}: range {box_low:.2f} .. {box_high:.2f} from {len(logits)} cells with a component")

    def run():
        quantize_static(
            model_input=str(prepared_path),
            model_output=str(output_path),
            calibration_data_reader=CalibrationViews(input_name, samples),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "CalibPercentile": percentile,
                "CalibStridedMinMax": HISTOGRAM_CHUNK,
                "TensorQuantOverrides": overrides,
            },
        )
        return onnx.load(str(output_path))

    quantised = run()
    widen = dict(widen or {})
    known = {tensor for tensor, _, _, _ in silu_ranges(quantised)}
    unknown = sorted(set(widen) - known)
    if unknown:
        raise SystemExit(f"--widen: not a SiLU output of this model: {unknown}")
    changed = False
    for tensor, input_scale, output_scale, output_minimum in silu_ranges(quantised):
        new_scale = output_scale * widen.get(tensor, 1.0)
        if max_silu_gain is not None:
            new_scale = max(new_scale, input_scale / max_silu_gain)
        if new_scale > output_scale * 1.0001:
            overrides[tensor] = [{"rmin": np.float32(output_minimum), "rmax": np.float32(output_minimum + 255.0 * new_scale)}]
            print(f"SiLU output range widened by {new_scale / output_scale:.3f}: {tensor}")
            changed = True
    if changed:
        quantised = run()
    prepared_path.unlink()
    onnx.checker.check_model(quantised)
    return quantised


def output_quantisation(model):
    """{output name: (step, zero point)} of a QDQ model, and the same for its input."""
    initialisers = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    found = {}
    for output in model.graph.output:
        node = producers[output.name]
        if node.op_type == "DequantizeLinear":
            found[output.name] = (float(initialisers[node.input[1]]), int(initialisers[node.input[2]]))
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.input[0] == model.graph.input[0].name:
            found[model.graph.input[0].name] = (float(initialisers[node.input[1]]), int(initialisers[node.input[2]]))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="name of a training run in components\\runs")
    parser.add_argument("--weights", choices=["last", "best"], default="best")
    parser.add_argument("--samples", type=int, default=300, help="calibration views")
    parser.add_argument("--percentile", type=float, default=99.999)
    parser.add_argument("--logit-range", type=float, nargs=2, default=(-8.0, 8.0), metavar=("MIN", "MAX"))
    parser.add_argument("--widen", action="append", default=[], metavar="TENSOR=FACTOR")
    parser.add_argument("--max-silu-gain", type=float, default=None)
    parser.add_argument("--name", default=None, help="base name of the output files")
    arguments = parser.parse_args()

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    name = arguments.name or f"components_{arguments.run}"
    checkpoint = snapshot_of(arguments.run, arguments.weights)
    float_path = ONNX_DIR / f"{name}_float.onnx"
    int8_path = ONNX_DIR / f"{name}_int8.onnx"
    exported, shapes, names = export_float(checkpoint, float_path)
    operators = {}
    for node in exported.graph.node:
        operators[node.op_type] = operators.get(node.op_type, 0) + 1
    print(f"FLOAT {float_path} ({float_path.stat().st_size / 1e6:.2f} MB): {operators}")
    print("outputs:", dict(zip(OUTPUT_NAMES, shapes)))
    print("classes:", names)
    widen = {}
    for item in arguments.widen:
        tensor, _, factor = item.rpartition("=")
        widen[tensor] = float(factor)
    quantised = quantise(
        float_path, int8_path, arguments.samples, arguments.percentile, arguments.logit_range,
        widen=widen, max_silu_gain=arguments.max_silu_gain,
    )
    print(f"INT8 {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")
    for tensor, (step, zero_point) in output_quantisation(quantised).items():
        print(f"    {tensor:8s} step {step:.6f}  zero point {zero_point:4d}  range {(-128 - zero_point) * step:8.3f} .. {(127 - zero_point) * step:8.3f}")


if __name__ == "__main__":
    main()
