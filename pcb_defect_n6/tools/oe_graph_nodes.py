"""Print the nodes of the graph ST Edge AI compiled (st_ai_output/*_OE_*.onnx), optionally around one node.

Usage: python oe_graph_nodes.py <OE model.onnx> [node name] [nodes before and after]
"""
import sys

import onnx


def main():
    model = onnx.load(sys.argv[1])
    nodes = list(model.graph.node)
    focus = sys.argv[2] if len(sys.argv) > 2 else None
    margin = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    counts = {}
    for node in nodes:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    print("operators:", dict(sorted(counts.items())))
    if focus is None:
        selected = range(len(nodes))
    else:
        position = next(index for index, node in enumerate(nodes) if node.name == focus)
        selected = range(max(0, position - margin), min(len(nodes), position + margin + 1))
    for index in selected:
        node = nodes[index]
        attributes = ", ".join(attribute.name for attribute in node.attribute)
        print(f"{index:4d} {node.op_type:18s} {node.name:28s} in={list(node.input)} out={list(node.output)} [{attributes}]")


if __name__ == "__main__":
    main()
