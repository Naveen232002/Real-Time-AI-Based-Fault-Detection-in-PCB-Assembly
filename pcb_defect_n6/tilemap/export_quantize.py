"""Export the tile-map network to ONNX and quantise it to int8 for the STM32N6 Neural-ART.

Usage (from pcb_defect_n6\\tilemap, with the project's Python):
    python export_quantize.py --run p4_384                      trained network of runs\\p4_384
    python export_quantize.py --untrained fpn --size 384 --samples 20
                                                                untrained head, to try memory and speed

Outputs, in tilemap\\onnx: <name>_float.onnx and <name>_int8.onnx.

  input   "image"        [1, 3, S, S] RGB, 0..1 (the quantised model takes the camera's 0..255 bytes: the
                         input scale is 1/255, so ST Edge AI is told to feed uint8 directly)
  output  "tile_logits"  [1, 9, S/16, S/16], one logit per class and tile; score = sigmoid(logit)

Quantisation is static, QDQ format, per-channel int8 weights, activation ranges from the 99.999th
percentile of calibration pictures taken from the dataset's test split (whole pictures and zoomed
views). The output logits are quantised over a fixed range (default -8..8, a step of 1/16): everything
outside is a score below 0.0004 or above 0.9996 and the firmware compares raw int8 logits against
int8 thresholds, so there is no floating-point tail at all.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics.nn.modules import Conv
from ultralytics.utils.torch_utils import fuse_conv_and_bn

from common import INPUT_SIZE, RUNS_DIR, TILEMAP_DIR, list_split
from dataset import load_view, picture_sizes
from model import TileMapNet, load_checkpoint

ONNX_DIR = TILEMAP_DIR / "onnx"
OPSET = 17
HISTOGRAM_CHUNK = 10  # calibration pictures whose activations are held in memory at once
CALIBRATION_ZOOMS = (1.0, 1.0, 1.5, 2.0, 1.0, 3.0)  # magnification of successive calibration views


def fuse_normalisation(model):
    """Fold every batch normalisation into the convolution in front of it."""
    for module in model.modules():
        if isinstance(module, Conv) and hasattr(module, "bn"):
            module.conv = fuse_conv_and_bn(module.conv, module.bn)
            delattr(module, "bn")
            module.forward = module.forward_fuse
    return model


class CalibrationViews(CalibrationDataReader):
    """Calibration pictures as the camera pipeline would deliver them, in chunks."""

    def __init__(self, input_name, size, samples, split="test"):
        paths = list_split(split)
        sizes = picture_sizes(paths, split)
        order = list(range(len(paths)))
        random.Random(0).shuffle(order)
        self.items = [(paths[index], sizes[index]) for index in order[:samples]]
        self.input_name = input_name
        self.size = size
        self.index = 0
        self.end = len(self.items)

    def __len__(self):
        return len(self.items)

    def set_range(self, start_index, end_index):
        self.index = start_index
        self.end = end_index

    def view(self, index):
        path, picture_size = self.items[index]
        side = 1.0 / CALIBRATION_ZOOMS[index % len(CALIBRATION_ZOOMS)]
        generator = random.Random(index)
        left = generator.uniform(0.0, 1.0 - side)
        top = generator.uniform(0.0, 1.0 - side)
        return load_view(path, picture_size, (left, top, left + side, top + side), self.size)

    def get_next(self):
        if self.index >= self.end:
            return None
        picture = self.view(self.index)
        self.index += 1
        tensor = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return {self.input_name: np.ascontiguousarray(tensor[np.newaxis])}

    def rewind(self):
        self.index = 0
        self.end = len(self.items)


def export_float(model, size, path):
    model = fuse_normalisation(model.cpu().eval())
    picture = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        model,
        (picture,),
        str(path),
        opset_version=OPSET,
        input_names=["image"],
        output_names=["tile_logits"],
        do_constant_folding=True,
        dynamo=False,
    )
    exported = onnx.load(str(path))
    onnx.checker.check_model(exported)
    return exported


def silu_ranges(model):
    """Quantisation ranges around every SiLU of a QDQ model.

    Returns a list of (output tensor name, input scale, output scale, output minimum).
    """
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


def quantise(float_path, output_path, size, samples, percentile, logit_range, widen=None, max_silu_gain=None):
    """Calibrate and quantise; a second pass widens the SiLU output ranges that were asked for.

    The Neural-ART activation unit evaluates SiLU on int8 values from a small table that ST Edge AI
    fits to the input and output ranges. For some combinations of ranges the fit fails and ST Edge AI
    runs that layer in float on the CPU instead ("Swish(float)" in its report), which costs many
    milliseconds. A slightly wider output range (a slightly coarser output step) makes the fit succeed.

    widen          {SiLU output tensor: factor}: multiply the calibrated output range by the factor
    max_silu_gain  widen every SiLU output until input step / output step is at most this value
    """
    prepared_path = float_path.with_name(float_path.stem + "_prepared.onnx")
    quant_pre_process(str(float_path), str(prepared_path), skip_symbolic_shape=True)
    prepared = onnx.load(str(prepared_path))
    input_name = prepared.graph.input[0].name
    output_name = prepared.graph.output[0].name
    low, high = (np.float32(value) for value in logit_range)
    samples -= samples % HISTOGRAM_CHUNK
    overrides = {output_name: [{"rmin": low, "rmax": high}]}

    def run():
        quantize_static(
            model_input=str(prepared_path),
            model_output=str(output_path),
            calibration_data_reader=CalibrationViews(input_name, size, samples),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="name of a training run in tilemap\\runs")
    source.add_argument("--untrained", choices=["p4", "fpn"], help="export this architecture before any training")
    parser.add_argument("--size", type=int, default=None, help="input size (default: the size the run was trained at)")
    parser.add_argument("--samples", type=int, default=300, help="calibration pictures")
    parser.add_argument("--percentile", type=float, default=99.999)
    parser.add_argument("--logit-range", type=float, nargs=2, default=(-8.0, 8.0), metavar=("MIN", "MAX"))
    parser.add_argument(
        "--widen", action="append", default=[], metavar="TENSOR=FACTOR",
        help="widen the output range of this SiLU (name reported by build_for_n6.py); may be repeated",
    )
    parser.add_argument("--max-silu-gain", type=float, default=None, help="largest SiLU input/output step ratio")
    parser.add_argument("--name", default=None, help="base name of the output files")
    arguments = parser.parse_args()

    if arguments.run:
        model, checkpoint = load_checkpoint(RUNS_DIR / arguments.run / "last.pt")
        size = arguments.size or checkpoint["size"]
        name = arguments.name or f"pcb_tilemap_{arguments.run}"
        print(f"run {arguments.run}: {checkpoint['model']}, epoch {checkpoint['epoch']}, exported at {size} px")
    else:
        torch.manual_seed(0)
        # Placeholder for memory and speed trials: the COCO backbone with an untrained head. The
        # training start value of the last layer gives almost constant logits, which the calibration
        # histogram cannot handle, so the head is given ordinary random weights here.
        model = TileMapNet(arguments.untrained, pretrained=True).eval()
        torch.nn.init.normal_(model.head[1].weight, std=0.5)
        torch.nn.init.normal_(model.head[1].bias, std=1.0)
        size = arguments.size or INPUT_SIZE
        name = arguments.name or f"untrained_{arguments.untrained}_{size}"

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    float_path = ONNX_DIR / f"{name}_float.onnx"
    int8_path = ONNX_DIR / f"{name}_int8.onnx"
    exported = export_float(model, size, float_path)
    operators = {}
    for node in exported.graph.node:
        operators[node.op_type] = operators.get(node.op_type, 0) + 1
    print(f"FLOAT {float_path} ({float_path.stat().st_size / 1e6:.2f} MB): {operators}")
    widen = {}
    for item in arguments.widen:
        tensor, _, factor = item.rpartition("=")
        widen[tensor] = float(factor)
    quantise(
        float_path, int8_path, size, arguments.samples, arguments.percentile, arguments.logit_range,
        widen=widen, max_silu_gain=arguments.max_silu_gain,
    )
    print(f"INT8 {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
