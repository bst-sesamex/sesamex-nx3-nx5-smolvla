#!/usr/bin/env python3
"""Equalize SmolVLA F2 activations using power-of-two input and output scales."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def ranges(profile, name, count):
    row = profile[name]
    lo = np.asarray(row['channel_min'], dtype=np.float32)
    hi = np.asarray(row['channel_max'], dtype=np.float32)
    if lo.shape != (count,) or hi.shape != (count,):
        raise ValueError('Unexpected profile shape: ' + name)
    return np.maximum(np.abs(lo), np.abs(hi))


def scale_table(profile):
    """Use only the calibration tensors from a split vision graph."""
    table = {}
    for i in range(6):
        stem = 'f2' + (f'_{i}' if i else '') + '_MatMul'
        x = ranges(profile, stem + '_x_nchw', 3072)
        y = np.maximum(*[ranges(profile, stem + f'_conv_p{j}', 768) for j in range(2)])
        # Scale the large activations towards the bulk without flattening the
        # weight range. Restrict to powers of two to keep FP32 products exact.
        sx = np.maximum(x, 0.25)
        sx = np.exp2(np.clip(np.rint(0.55 * np.log2(sx / np.median(sx))), -1, 4))
        sy = np.exp2(np.ceil(np.log2(np.maximum(y, 0.0625))))
        table[stem + '_xscale'] = sx.astype(np.float32)
        table[stem + '_yscale'] = sy.astype(np.float32)
    return table


def balance(model, table):
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    constants = {w.name: w for w in graph.initializer}
    sources = {name: n for n in graph.node for name in n.output}
    post = {}
    for i in range(6):
        prefix = '/f2' + (f'_{i}' if i else '') + '/MatMul'
        base = prefix.strip('/').replace('/', '_')
        sx = table[base + '_xscale']
        sy = table[base + '_yscale']
        if sx.shape != (3072,) or sy.shape != (768,) or not np.all(np.r_[sx,sy] > 0):
            raise ValueError('Invalid scale table for ' + prefix)
        # GELU(x) = (x * 0.5) * (1 + tanh(...)). Apply scaling to the first,
        # linear branch only, without changing the argument of tanh.
        last = sources[nodes[prefix + '_in_reshape'].input[0]]
        half = sources[last.input[0]]
        c = constants[half.input[1]]
        if (last.op_type != 'Mul' or half.op_type != 'Mul'
                or numpy_helper.to_array(c).item() != .5):
            raise ValueError('Unexpected GELU expression ' + prefix)
        half.input[1] = base + '_balanced_half'
        graph.initializer.append(numpy_helper.from_array(0.5 / sx, half.input[1]))
        for j in range(2):
            name = nodes[prefix + f'_conv_p{j}'].input[1]
            w = numpy_helper.to_array(constants[name]).copy()
            w *= np.split(sx, 2)[j][None, :, None, None]
            w /= sy[:, None, None, None]
            constants[name].CopyFrom(numpy_helper.from_array(w, name))
        # Both branches have the same output scale, so undo it once, before
        # applying the original bias and residual connection.
        reshape = nodes[prefix + '_out_reshape']
        result = reshape.output[0]
        reshape.output[0] = base + '_balanced_out'
        graph.initializer.append(numpy_helper.from_array(sy, base + '_restore_scale'))
        post[reshape.name] = helper.make_node('Mul', [reshape.output[0], base + '_restore_scale'],
                                             [result], name=prefix + '_restore')
    used = {name for n in graph.node for name in n.input}
    for name, t in constants.items():
        if name not in used:
            graph.initializer.remove(t)
    rebuilt = []
    for n in graph.node:
        if n.op_type == 'Constant' and n.output[0] not in used:
            continue
        rebuilt.append(n)
        if n.name in post:
            rebuilt.append(post[n.name])
    del graph.node[:]
    graph.node.extend(rebuilt)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--dst', required=True, type=Path)
    ap.add_argument('--scales', required=True, type=Path)
    ap.add_argument('--profile', type=Path, help='Refresh scales with 300_QuantizationStage/profiling.json')
    args = ap.parse_args()
    if args.src.resolve() == args.dst.resolve():
        ap.error('Choose a separate destination')
    if args.profile:
        np.savez(args.scales, **scale_table(json.loads(args.profile.read_text())))
    with np.load(args.scales, allow_pickle=False) as table:
        out = balance(onnx.load(str(args.src)), table)
    onnx.save(out, str(args.dst))


if __name__ == '__main__':
    main()
