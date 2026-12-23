#!/usr/bin/env python3
"""Per-channel power-of-two equalization of SmolVLA vision LayerNorm and patch outputs.

For every LayerNorm that feeds only MatMuls (ln1 -> q/k/v, ln2 -> f1) the
channel scale s is divided out of gamma and beta and multiplied into the
matching weight rows, so the INT8 activation between LN and the projections
has a flatter channel range. The FP32 function is unchanged (powers of two).
With --patch the patch-embedding conv output channels are scaled the same way
and restored by one elementwise Mul before the position embedding is added.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def pow2_scale(act, wgt, alpha, lo, hi):
    act = np.maximum(act, 1e-6)
    wgt = np.maximum(wgt, 1e-6)
    s = act ** alpha / wgt ** (1 - alpha)
    s = s / np.median(s)
    return np.exp2(np.clip(np.rint(np.log2(s)), lo, hi)).astype(np.float32)


def equalize(model, stats, alpha, lo, hi, patch, palpha, outs=(), valpha=1.0, tail=False):
    g = model.graph
    init = {w.name: w for w in g.initializer}
    users = {}
    for n in g.node:
        for t in n.input:
            users.setdefault(t, []).append(n)
    arr = lambda k: numpy_helper.to_array(init[k]).astype(np.float32)
    put = lambda k, v: init[k].CopyFrom(numpy_helper.from_array(v.astype(np.float32), k))
    report = []
    for n in list(g.node):
        if n.op_type != 'LayerNormalization' or n.name == '/post/LayerNormalization':
            continue
        out = n.output[0]
        cons = users[out]
        if not all(c.op_type == 'MatMul' and c.input[0] == out and c.input[1] in init for c in cons):
            raise ValueError('Unexpected LayerNorm consumer for ' + n.name)
        ws = [arr(c.input[1]) for c in cons]
        wmax = np.max([np.abs(w).max(axis=1) for w in ws], axis=0)
        s = pow2_scale(stats[out], wmax, alpha, lo, hi)
        put(n.input[1], arr(n.input[1]) / s)
        put(n.input[2], arr(n.input[2]) / s)
        for c, w in zip(cons, ws):
            if sum(1 for x in g.node for i in x.input if i == c.input[1]) != 1:
                raise ValueError('Shared weight ' + c.input[1])
            put(c.input[1], w * s[:, None])
        report.append((out, float((stats[out] / s).max()), float(stats[out].max())))
    if patch:
        conv = next(n for n in g.node if n.name == '/patch/Conv')
        w, b = arr(conv.input[1]), arr(conv.input[2])
        a = stats['/patch/Conv_output_0']
        s = pow2_scale(a, np.ones_like(a), palpha, lo, hi)
        put(conv.input[1], w / s[:, None, None, None])
        put(conv.input[2], b / s)
        add = next(n for n in g.node if n.name == '/Add')
        if add.input[0] != '/Transpose_output_0':
            raise ValueError('Unexpected patch add')
        g.initializer.append(numpy_helper.from_array(s, 'patch_restore_scale'))
        mul = helper.make_node('Mul', ['/Transpose_output_0', 'patch_restore_scale'],
                               ['patch_restored'], name='/patch/restore')
        add.input[0] = 'patch_restored'
        nodes = []
        for n in g.node:
            nodes.append(n)
            if n.name == '/Transpose':
                nodes.append(mul)
        del g.node[:]
        g.node.extend(nodes)
        report.append(('patch', float((a / s).max()), float(a.max())))
    report += project(g, init, stats, lo, hi, outs, valpha)
    if tail:
        report += connector(g, init, stats, alpha, lo, hi)
    del g.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, report


def project(g, init, stats, lo, hi, outs, alpha):
    """Equalize projection outputs. v folds into the o weight rows (exact, no
    extra op); o and f1 are restored by one Mul right after the bias Add."""
    arr = lambda k: numpy_helper.to_array(init[k]).astype(np.float32)
    put = lambda k, v: init[k].CopyFrom(numpy_helper.from_array(v.astype(np.float32), k))
    nodes = {n.name: n for n in g.node}
    post, report = {}, []
    for kind in outs:
        for i in range(6):
            sfx = f'_{i}' if i else ''
            mm, add = nodes[f'/{kind}{sfx}/MatMul'], nodes[f'/{kind}{sfx}/Add']
            bias = next(t for t in add.input if t in init)
            out = add.output[0]
            a = stats[out]
            s = pow2_scale(a, np.ones_like(a), alpha, lo, hi)
            put(mm.input[1], arr(mm.input[1]) / s[None, :])
            put(bias, arr(bias) / s)
            if kind == 'v':
                o = nodes[f'/o{sfx}/MatMul']
                put(o.input[1], arr(o.input[1]) * s[:, None])
            else:
                name = out.strip('/').replace('/', '_') + '_restore'
                g.initializer.append(numpy_helper.from_array(s, name + '_scale'))
                add.output[0] = name + '_in'
                post[add.name] = helper.make_node('Mul', [add.output[0], name + '_scale'], [out],
                                                  name=f'/{kind}{sfx}/restore')
            report.append((out, float((a / s).max()), float(a.max())))
    rebuilt = []
    for n in g.node:
        rebuilt.append(n)
        if n.name in post:
            rebuilt.append(post[n.name])
    del g.node[:]
    g.node.extend(rebuilt)
    return report


def connector(g, init, stats, alpha, lo, hi):
    """vision2 tail: post LN -> pixel-shuffle conv (conn) -> img_emb."""
    arr = lambda k: numpy_helper.to_array(init[k]).astype(np.float32)
    put = lambda k, v: init[k].CopyFrom(numpy_helper.from_array(v.astype(np.float32), k))
    nodes = {n.name: n for n in g.node}
    ln, conv = nodes['/post/LayerNormalization'], nodes['/conn/Conv']
    if len(conv.input) != 2 or conv.input[0] != '/Reshape_24_output_0':
        raise ValueError('Unexpected connector')
    w = arr(conv.input[1])  # (960, 768, 4, 4), input channel == LN channel
    a = stats['/Reshape_24_output_0']
    s = pow2_scale(a, np.abs(w).max(axis=(0, 2, 3)), alpha, lo, hi)
    put(ln.input[1], arr(ln.input[1]) / s)
    put(ln.input[2], arr(ln.input[2]) / s)
    w = w * s[None, :, None, None]
    c = stats['/conn/Conv_output_0']
    t = pow2_scale(c, np.ones_like(c), 1.0, lo, hi)
    put(conv.input[1], w / t[:, None, None, None])
    out = g.output[0].name
    last = next(n for n in g.node if out in n.output)
    last.output[0] = 'conn_restore_in'
    g.initializer.append(numpy_helper.from_array(t, 'conn_restore_scale'))
    g.node.append(helper.make_node('Mul', ['conn_restore_in', 'conn_restore_scale'], [out],
                                   name='/conn/restore'))
    return [('post', float((a / s).max()), float(a.max())), ('conn', float((c / t).max()), float(c.max()))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--dst', required=True, type=Path)
    ap.add_argument('--stats', required=True, help='per-channel absmax npz (chanstats.py)')
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--lo', type=float, default=-2)
    ap.add_argument('--hi', type=float, default=3)
    ap.add_argument('--patch', action='store_true')
    ap.add_argument('--palpha', type=float, default=1.0)
    ap.add_argument('--outs', default='', help='comma list of v,o,f1 projection outputs to equalize')
    ap.add_argument('--valpha', type=float, default=1.0)
    ap.add_argument('--tail', action='store_true', help='vision2 post LN and connector')
    a = ap.parse_args()
    if a.src.resolve() == a.dst.resolve():
        ap.error('Choose a separate destination')
    stats = {}
    for f in a.stats.split(','):
        stats.update(dict(np.load(f)))
    model, report = equalize(onnx.load(str(a.src)), stats, a.alpha, a.lo, a.hi, a.patch, a.palpha,
                             [k for k in a.outs.split(',') if k], a.valpha, a.tail)
    for r in report:
        print('%s max %.2f (was %.2f)' % r)
    onnx.save(model, str(a.dst))


if __name__ == '__main__':
    main()
