"""Export the checkpoint to float ONNX at a fixed square input size, with boxes normalised to 0..1.

ST's YOLOv8 post-processing reads one tensor (1, 4 + classes, boxes) in which box centre and size are
fractions of the picture, like the class scores. Ultralytics' ONNX export leaves them in pixels; the
stride constant that converts grid units to pixels is rescaled here to give 0..1 instead.

Usage: python export_onnx.py 256 [224 ...]
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "hf_model" / "best_clean.pt"
OUT_DIR = ROOT / "onnx"
OPSET = 17


def normalise_boxes(model_path, image_size):
    """Divide the stride constant of the decode step by the image size; returns the edited model."""
    model = onnx.load(str(model_path))
    graph = model.graph
    initialisers = {item.name: item for item in graph.initializer}
    constants = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    constants[node.output[0]] = (node, attribute)

    output_name = graph.output[0].name
    final_concat = next(node for node in graph.node if output_name in node.output)
    assert final_concat.op_type == "Concat", final_concat.op_type
    box_tensor = final_concat.input[0]
    box_mul = next(node for node in graph.node if box_tensor in node.output)
    assert box_mul.op_type == "Mul", box_mul.op_type

    edited = False
    for name in box_mul.input:
        if name in initialisers:
            values = numpy_helper.to_array(initialisers[name])
            target = initialisers[name]
        elif name in constants:
            values = numpy_helper.to_array(constants[name][1].t)
            target = None
        else:
            continue
        unique = sorted(set(np.unique(values).tolist()))
        assert unique == [8.0, 16.0, 32.0], f"unexpected stride constant: {unique}"
        scaled = numpy_helper.from_array((values / float(image_size)).astype(np.float32), name)
        if target is not None:
            target.CopyFrom(scaled)
        else:
            constants[name][1].t.CopyFrom(scaled)
        edited = True
    assert edited, "stride constant not found"
    onnx.checker.check_model(model)
    return model


def main():
    sizes = [int(argument) for argument in sys.argv[1:]] or [256]
    OUT_DIR.mkdir(exist_ok=True)
    for image_size in sizes:
        yolo = YOLO(str(WEIGHTS))
        # end2end=False keeps the classic head output (1, 4 + classes, boxes) that ST's post-processing expects,
        # instead of YOLO26's built-in top-k selection (1, 300, 6)
        exported = Path(
            yolo.export(
                format="onnx",
                imgsz=image_size,
                opset=OPSET,
                simplify=True,
                dynamic=False,
                nms=False,
                end2end=False,
                batch=1,
            )
        )
        pixels_path = OUT_DIR / f"pcb_yolo26m_{image_size}_pixels.onnx"
        shutil.move(str(exported), pixels_path)
        model = normalise_boxes(pixels_path, image_size)
        normalised_path = OUT_DIR / f"pcb_yolo26m_{image_size}_float.onnx"
        onnx.save(model, str(normalised_path))
        pixels_path.unlink()

        graph = model.graph
        ops = {}
        for node in graph.node:
            ops[node.op_type] = ops.get(node.op_type, 0) + 1
        dims = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
        print(f"{normalised_path.name}: output {dims}, {normalised_path.stat().st_size / 1e6:.1f} MB")
        print("  operators:", dict(sorted(ops.items())))


if __name__ == "__main__":
    main()
