#!/usr/bin/env python3
"""Keep SmolVLA's f2 projections on the GEMM engine of NX-3000-D008-M (A1000B0)."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def split_projections(model):
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    nodes = []
    f1_count = f2_count = 0
    for op in graph.node:
        stem = op.name
        if op.op_type == "Add" and stem.startswith("/f1"):
            # Apply the pointwise GELU to three contiguous groups. On A1000B0
            # the full 3072-wide activation diverges after the first 1024 values.
            f1_count += 1
            x, shape, rows = op.output[0], stem + "_shape", stem + "_rows"
            op.output[0] = x + "_wide"
            dims = np.array([1024, 3, 1024], dtype=np.int64)
            graph.initializer.append(numpy_helper.from_array(dims, shape))
            nodes.append(op)
            nodes.append(helper.make_node("Reshape", [op.output[0], shape], [rows],
                                          name=stem + "_reshape"))
            nodes.append(helper.make_node("Transpose", [rows], [x], name=stem + "_pack",
                                          perm=[1, 0, 2]))
        elif op.op_type == "MatMul" and stem.startswith("/f2"):
            # Sum the three GEMMs, then let the original Add apply the bias once.
            f2_count += 1
            x, w = op.input
            matrix = numpy_helper.to_array(weights[w])
            if matrix.shape != (3072, 768):
                raise ValueError(f"Unexpected {stem} weight shape {matrix.shape}")
            parts = [f"{stem}_x{i}" for i in range(3)]
            nodes.append(helper.make_node("Split", [x], parts, name=stem + "_split", axis=0))
            outputs = []
            for i, value in enumerate(np.split(matrix, 3, axis=0)):
                param, result = f"{stem}_w{i}", f"{stem}_y{i}"
                graph.initializer.append(numpy_helper.from_array(value, param))
                nodes.append(helper.make_node("MatMul", [parts[i], param], [result],
                                              name=f"{stem}_part{i}"))
                outputs.append(result)
            partial = stem + "_partial"
            nodes.append(helper.make_node("Add", outputs[:2], [partial], name=stem + "_add"))
            nodes.append(helper.make_node("Add", [partial, outputs[2]], list(op.output),
                                          name=stem + "_sum"))
            graph.initializer.remove(weights[w])
        else:
            nodes.append(op)

    if (f1_count, f2_count) != (6, 6):
        raise ValueError("Expected six SmolVLA vision blocks")
    del graph.value_info[:]  # Intermediate shapes changed. Preserve the graph I/O.
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    if args.src.resolve() == args.dst.resolve():
        parser.error("Choose a separate output file")
    onnx.save(split_projections(onnx.load(str(args.src))), str(args.dst))


if __name__ == "__main__":
    main()
