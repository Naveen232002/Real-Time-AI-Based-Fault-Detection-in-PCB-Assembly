"""Find operators of a QDQ model that still exchange float tensors (not quantised), largest tensors first.

Usage: python float_islands.py <model.onnx>
"""
import sys
from pathlib import Path

import numpy as np
import onnx


def main():
    model = onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1]))
    graph = model.graph
    shapes = {}
    for value in list(graph.value_info) + list(graph.output) + list(graph.input):
        dims = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        shapes[value.name] = dims
    producers = {}
    for node in graph.node:
        for output in node.output:
            producers[output] = node
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    initialisers = {item.name for item in graph.initializer}

    rows = []
    for node in graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        for output in node.output:
            users = consumers.get(output, [])
            direct_float_users = [user for user in users if user.op_type != "QuantizeLinear"]
            if direct_float_users or not users:
                elements = int(np.prod(shapes.get(output, [0]))) if shapes.get(output) else 0
                rows.append((elements, node.op_type, node.name, shapes.get(output), [user.op_type for user in direct_float_users]))
        float_inputs = [
            name for name in node.input
            if name and name not in initialisers and name in producers and producers[name].op_type != "DequantizeLinear"
        ]
        if float_inputs:
            for name in float_inputs:
                elements = int(np.prod(shapes.get(name, [0]))) if shapes.get(name) else 0
                rows.append((elements, node.op_type, node.name + " <- " + producers[name].op_type, shapes.get(name), ["(input edge)"]))

    rows.sort(key=lambda row: -row[0])
    seen = set()
    print("float (unquantised) edges:")
    for elements, op_type, name, shape, users in rows:
        key = (op_type, name)
        if key in seen:
            continue
        seen.add(key)
        print(f"  {elements * 4 / 1024:9.0f} KiB as float32  {op_type:10s} {name}  shape={shape} -> {users}")
    print("count:", len(seen))


if __name__ == "__main__":
    main()
