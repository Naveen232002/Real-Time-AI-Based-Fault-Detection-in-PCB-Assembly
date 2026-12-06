"""Find where the graph compiled by ST Edge AI starts to differ from the quantised model it was given.

Both graphs keep their convolutions in the same order, so the output of the n-th convolution can be
compared directly. The script prints the relative difference per convolution for one picture.

Usage: python compare_graphs.py <quantised.onnx> <st_ai_output/..._OE_....onnx> [image]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime

ROOT = Path(__file__).resolve().parents[1]
onnxruntime.set_default_logger_severity(3)


def conv_outputs(path):
    """Session that also returns the output of every Conv node, plus the node names in graph order."""
    model = onnx.load(str(path))
    names = []
    for node in model.graph.node:
        if node.op_type == "Conv":
            names.append(node.name)
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(node.output[0]))
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session, names


def feed(session, picture):
    model_input = session.get_inputs()[0]
    rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    tensor = rgb if "uint8" in model_input.type else rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return session.run(None, {model_input.name: np.ascontiguousarray(tensor[np.newaxis])})


def main():
    reference_path, compiled_path = Path(sys.argv[1]), Path(sys.argv[2])
    if len(sys.argv) > 3:
        image_path = Path(sys.argv[3])
    else:
        image_path = sorted((ROOT / "dataset" / "final_solder" / "images" / "val").glob("*"))[40]
    reference, reference_names = conv_outputs(reference_path)
    compiled, compiled_names = conv_outputs(compiled_path)
    size = reference.get_inputs()[0].shape[2]
    picture = cv2.resize(cv2.imread(str(image_path)), (size, size), interpolation=cv2.INTER_AREA)
    expected = feed(reference, picture)[1:]
    actual = feed(compiled, picture)[1:]
    print(f"{len(expected)} / {len(actual)} convolutions, picture {image_path.name}")
    for index, (a, b) in enumerate(zip(expected, actual)):
        if a.shape != b.shape:
            print(f"{index:3d} shapes differ {a.shape} {b.shape}  {reference_names[index]} | {compiled_names[index]}")
            continue
        error = float(np.abs(a - b).mean() / max(float(np.abs(a).mean()), 1e-9))
        flag = "  <--" if error > 0.05 else ""
        print(f"{index:3d} {str(a.shape):20s} relative difference {error:7.4f}  {reference_names[index][-44:]:44s}{flag}")


if __name__ == "__main__":
    main()
