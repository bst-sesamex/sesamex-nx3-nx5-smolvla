#!/usr/bin/env python3
"""Partition SmolVLA prefix MLPs for A1000B0 while preserving gated products."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def split_mlp(model):
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    nodes, removed = [], set()
    ops = iter(graph.node)
    for op in ops:
        if not (op.op_type == "MatMul" and op.name.startswith("/mlp/g")):
            nodes.append(op)
            continue
        block = [op] + [next(ops) for _ in range(5)]
        if [n.op_type for n in block] != ["MatMul", "Sigmoid", "Mul", "MatMul", "Mul", "MatMul"]:
            raise ValueError(f"Unexpected gated MLP at {op.name}")
        gate, up, down = (block[i].input[1] for i in (0, 3, 5))
        g, u, d = (numpy_helper.to_array(weights[name]) for name in (gate, up, down))
        if g.shape != u.shape or g.shape != d.T.shape or g.shape[1] != 2560:
            raise ValueError(f"Unexpected weight shapes at {op.name}")
        removed.update((gate, up, down))
        # Each branch consumes the same input and computes its share of the
        # down projection. Only the final sum crosses the branch boundaries.
        partials = []
        for i, start in enumerate(range(0, g.shape[1], 1024)):
            end = min(start + 1024, g.shape[1])
            suffix = f"_part{i}"
            names = {}
            for key, value in ((gate, g[:, start:end]), (up, u[:, start:end]), (down, d[start:end])):
                names[key] = key + suffix
                graph.initializer.append(numpy_helper.from_array(value, names[key]))
            for node in block:
                output = node.output[0] + suffix
                inputs = [names.get(v, v) for v in node.input]
                nodes.append(helper.make_node(node.op_type, inputs, [output], name=node.name + suffix))
                names[node.output[0]] = output
            partials.append(output)
        stem = block[-1].name
        temp = stem + "_partial"
        nodes.append(helper.make_node("Add", partials[:2], [temp], name=stem + "_add"))
        nodes.append(helper.make_node("Add", [temp, partials[2]], list(block[-1].output), name=stem + "_sum"))
    if not removed:
        raise ValueError("No prefix MLP found")
    used = {v for n in nodes for v in n.input}
    for key in sorted(removed - used):
        graph.initializer.remove(weights[key])
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    if args.src.resolve() == args.dst.resolve():
        parser.error("Choose a separate output file")
    onnx.save(split_mlp(onnx.load(str(args.src))), str(args.dst))
