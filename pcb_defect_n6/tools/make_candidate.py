"""Build an untrained YOLO of a given family, scale and input size, export and quick-quantise it.

Only used to answer "would this architecture fit in the Nucleo's RAM, and how much of it runs on the NPU"
before spending GPU time on training. Weights are random, so the result says nothing about accuracy.
The stock 80-class head is kept; nine classes only make the last layers slightly smaller.

Usage: python make_candidate.py <model> <input size> [more sizes...]
       <model> is n, s or m (YOLO26) or a full name such as yolov8n, yolo11n, yolo26s
"""
import shutil
import sys
from pathlib import Path

import onnx
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import OPSET, normalise_boxes  # noqa: E402
from quantize_qdq import Reader  # noqa: E402

from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static  # noqa: E402
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "onnx" / "candidates"


def main():
    name = sys.argv[1] if len(sys.argv[1]) > 1 else f"yolo26{sys.argv[1]}"
    sizes = [int(argument) for argument in sys.argv[2:]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        yolo = YOLO(f"{name}.yaml")
        exported = Path(
            yolo.export(format="onnx", imgsz=size, opset=OPSET, simplify=True, dynamic=False, nms=False, end2end=False, batch=1)
        )
        float_path = OUT_DIR / f"{name}_{size}_float.onnx"
        shutil.move(str(exported), float_path)
        onnx.save(normalise_boxes(float_path, size), str(float_path))

        prepared = OUT_DIR / f"{name}_{size}_prepared.onnx"
        quant_pre_process(str(float_path), str(prepared), skip_symbolic_shape=True)
        input_name = onnx.load(str(prepared)).graph.input[0].name
        qdq_path = OUT_DIR / f"{name}_{size}_qdq.onnx"
        quantize_static(
            model_input=str(prepared),
            model_output=str(qdq_path),
            calibration_data_reader=Reader(input_name, size, 8),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        prepared.unlink()
        float_path.unlink()
        parameters = sum(p.numel() for p in yolo.model.parameters())
        print(f"CANDIDATE {qdq_path.name}: {parameters:,} parameters, {qdq_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
