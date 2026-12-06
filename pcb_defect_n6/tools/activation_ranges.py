"""List the quantisation range in front of and behind every SiLU of a QDQ model.

ST Edge AI maps a SiLU (x * sigmoid(x)) to the NPU's activation unit only when its int8 input and
output ranges allow it; otherwise the layer is computed in float on the CPU ("Swish(float)" in the
generation report), which costs tens of milliseconds for a large feature map. This prints the
ranges so that the odd one can be found.

Usage: python activation_ranges.py <qdq model.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    model = onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1]))
    graph = model.graph
    initialisers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in list(graph.value_info) + list(graph.output) + list(graph.input)
    }

    def quantisation(tensor_name):
        """(scale, zero point) of the QuantizeLinear that consumes a float tensor, if any."""
        for user in consumers.get(tensor_name, []):
            if user.op_type == "QuantizeLinear":
                return float(initialisers[user.input[1]]), int(initialisers[user.input[2]])
        return None

    def dequantised_from(tensor_name):
        """(scale, zero point) of the DequantizeLinear that produces a float tensor, if any."""
        node = producers.get(tensor_name)
        if node is not None and node.op_type == "DequantizeLinear":
            return float(initialisers[node.input[1]]), int(initialisers[node.input[2]])
        return None

    def as_range(parameters):
        if parameters is None:
            return "   (not quantised)   "
        scale, zero_point = parameters
        return f"[{(-128 - zero_point) * scale:8.3f}, {(127 - zero_point) * scale:8.3f}] step {scale:.5f}"

    print(f"{'SiLU (Mul node)':34s} {'shape':18s} {'input range':40s} {'sigmoid range':40s} output range")
    for node in graph.node:
        if node.op_type != "Mul":
            continue
        sources = [producers.get(name) for name in node.input]
        sigmoid = None
        for name in node.input:
            source = producers.get(name)
            if source is not None and source.op_type == "Sigmoid":
                sigmoid = source
            elif source is not None and source.op_type == "DequantizeLinear":
                quantise = producers.get(source.input[0])
                if quantise is not None and quantise.op_type == "QuantizeLinear":
                    inner = producers.get(quantise.input[0])
                    if inner is not None and inner.op_type == "Sigmoid":
                        sigmoid = inner
        if sigmoid is None:
            continue
        input_parameters = dequantised_from(sigmoid.input[0])
        sigmoid_parameters = quantisation(sigmoid.output[0])
        output_parameters = quantisation(node.output[0])
        shape = "x".join(str(value) for value in shapes.get(node.output[0], []))
        print(
            f"{node.name:34s} {shape:18s} {as_range(input_parameters):40s} {as_range(sigmoid_parameters):40s} "
            f"{as_range(output_parameters)}"
        )


if __name__ == "__main__":
    main()
