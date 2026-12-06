"""Static int8 quantisation (QDQ, per-channel weights) of the exported ONNX model for ST Edge AI / Neural-ART.

Calibration uses the dataset's *test* split so that the *val* split stays untouched for accuracy checks.
Two kinds of calibration views are mixed: the whole image resized to the network input (what the camera
pipeline delivers by default) and tighter crops (what a zoomed camera view delivers).

Usage:
    python quantize_qdq.py <input size> [--method minmax|average|percentile|entropy] [--samples 300]
                           [--float-tail] [--float-attention] [--logit-range MIN MAX]
                           [--tag name] [--model path.onnx] [--output path.onnx]

The model that runs on the board (onnx/pcb_yolo26m_256_int8.onnx) is produced, from pcb_defect_n6, with:
    python tools/quantize_qdq.py 256 --method percentile --float-tail --logit-range -8 6
                                 --output onnx/pcb_yolo26m_256_int8.onnx

--float-tail       keeps the box decoding and the class sigmoid after the last head convolutions in
                   float32. They are a few thousand values, so the CPU cost is negligible, and the int8
                   rounding of box coordinates disappears. The network output is then float32.
--float-attention  keeps the MatMul/Softmax of the attention block in float32.
--logit-range      quantisation range of the class logits (outputs of the last class convolutions).
                   Calibration finds logits down to -80 for background, which leaves steps of 0.2-0.3
                   where it matters (a confidence of 0.5 is a logit of 0). Everything below -8 is a
                   confidence under 0.0004 anyway, so "--logit-range -8 6" gives 5 times finer scores.

A handful of calibration images is enough for a quick "does it fit in memory" trial; use the default
300 for the model that is actually deployed.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / "dataset" / "final_solder" / "images" / "test"
ONNX_DIR = ROOT / "onnx"
DEFAULT_SAMPLES = 300
CROP_SCALE = 512  # crops are taken from the image resized to this size
HEAD_PREFIX = "/model.23/"  # detection head of the exported YOLO26 graph
HISTOGRAM_CHUNK = 10  # images whose activations are held in memory at once (percentile and entropy)


def whole_view(image, size):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def crop_view(image, size, generator):
    scaled = cv2.resize(image, (CROP_SCALE, CROP_SCALE), interpolation=cv2.INTER_AREA)
    left = generator.randrange(0, CROP_SCALE - size + 1)
    top = generator.randrange(0, CROP_SCALE - size + 1)
    return scaled[top:top + size, left:left + size]


class Reader(CalibrationDataReader):
    def __init__(self, input_name, size, samples):
        generator = random.Random(0)
        paths = sorted(CALIBRATION_DIR.glob("*"))
        generator.shuffle(paths)
        self.paths = paths[:samples]
        self.input_name = input_name
        self.size = size
        self.index = 0
        self.end = len(self.paths)
        print("calibration images:", len(self.paths))

    def __len__(self):
        return len(self.paths)

    def set_range(self, start_index, end_index):
        """Lets the quantiser walk through the images in chunks instead of holding all activations."""
        self.index = start_index
        self.end = end_index

    def get_next(self):
        if self.index >= self.end:
            return None
        image = cv2.imread(str(self.paths[self.index]))
        if self.index % 3 == 2:
            view = crop_view(image, self.size, random.Random(self.index))
        else:
            view = whole_view(image, self.size)
        self.index += 1
        tensor = cv2.cvtColor(view, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return {self.input_name: np.ascontiguousarray(tensor[np.newaxis])}

    def rewind(self):
        self.index = 0
        self.end = len(self.paths)


def tail_nodes(model):
    """Names of the head nodes that only reshape/decode the outputs of the last convolutions."""
    return [
        node.name
        for node in model.graph.node
        if node.name.startswith(HEAD_PREFIX) and node.op_type != "Conv" and node.name.count("/") == 2
    ]


def attention_nodes(model):
    return [
        node.name
        for node in model.graph.node
        if "/attn/" in node.name and node.op_type in ("MatMul", "Softmax", "Transpose", "Mul")
    ]


def class_logit_tensors(model):
    """Outputs of the last class convolution of each detection scale (/model.23/cv3.N/cv3.N.2/Conv)."""
    return [
        node.output[0]
        for node in model.graph.node
        if node.op_type == "Conv" and node.name.startswith(HEAD_PREFIX + "cv3.") and node.name.endswith(".2/Conv")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size", type=int, nargs="?", default=256)
    parser.add_argument("--method", choices=["minmax", "average", "percentile", "entropy"], default="minmax")
    parser.add_argument("--percentile", type=float, default=99.999)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--float-tail", action="store_true")
    parser.add_argument("--float-attention", action="store_true")
    parser.add_argument("--logit-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None)
    parser.add_argument("--tag", default=None, help="suffix of the output file name")
    parser.add_argument("--model", default=None, help="float ONNX model (default: the exported YOLO26m of that size)")
    parser.add_argument("--output", default=None, help="quantised model to write (default: next to the float model)")
    arguments = parser.parse_args()

    size = arguments.size
    samples = arguments.samples
    if arguments.method in ("percentile", "entropy"):
        samples -= samples % HISTOGRAM_CHUNK
    float_path = Path(arguments.model) if arguments.model else ONNX_DIR / f"pcb_yolo26m_{size}_float.onnx"
    stem = float_path.stem.removesuffix("_float")
    tag = arguments.tag
    if tag is None:
        tag = arguments.method
        if arguments.method == "percentile":
            tag += str(arguments.percentile).replace(".", "p")
        tag += "_ftail" if arguments.float_tail else ""
        tag += "_fattn" if arguments.float_attention else ""
        tag += "_logits" if arguments.logit_range else ""
        tag += "" if arguments.samples == DEFAULT_SAMPLES else f"_trial{arguments.samples}"
    prepared_path = float_path.with_name(f"{stem}_prepared_{tag}.onnx")
    output_path = Path(arguments.output).resolve() if arguments.output else float_path.with_name(f"{stem}_qdq_{tag}.onnx")

    quant_pre_process(str(float_path), str(prepared_path), skip_symbolic_shape=True)
    prepared = onnx.load(str(prepared_path))
    input_name = prepared.graph.input[0].name

    excluded = []
    if arguments.float_tail:
        excluded += tail_nodes(prepared)
    if arguments.float_attention:
        excluded += attention_nodes(prepared)
    if excluded:
        print(f"kept in float32: {len(excluded)} nodes, e.g. {excluded[:4]}")

    extra_options = {
        "ActivationSymmetric": False,
        "WeightSymmetric": True,
    }
    if arguments.logit_range:
        tensors = class_logit_tensors(prepared)
        low, high = (np.float32(value) for value in arguments.logit_range)
        extra_options["TensorQuantOverrides"] = {name: [{"rmin": low, "rmax": high}] for name in tensors}
        print(f"class logits quantised over [{low}, {high}]: {tensors}")
    method = CalibrationMethod.MinMax
    if arguments.method == "average":
        extra_options["CalibMovingAverage"] = True
        extra_options["CalibMovingAverageConstant"] = 0.01
    elif arguments.method == "percentile":
        method = CalibrationMethod.Percentile
        extra_options["CalibPercentile"] = arguments.percentile
        extra_options["CalibStridedMinMax"] = HISTOGRAM_CHUNK
    elif arguments.method == "entropy":
        method = CalibrationMethod.Entropy
        extra_options["CalibStridedMinMax"] = HISTOGRAM_CHUNK

    quantize_static(
        model_input=str(prepared_path),
        model_output=str(output_path),
        calibration_data_reader=Reader(input_name, size, samples),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=method,
        nodes_to_exclude=excluded,
        extra_options=extra_options,
    )
    prepared_path.unlink()

    quantised = onnx.load(str(output_path))
    onnx.checker.check_model(quantised)
    counts = {}
    for node in quantised.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    print(f"{output_path.name}: {output_path.stat().st_size / 1e6:.1f} MB")
    print("  QuantizeLinear:", counts.get("QuantizeLinear"), "DequantizeLinear:", counts.get("DequantizeLinear"))
    print("OUTPUT", output_path)


if __name__ == "__main__":
    main()
