#!/usr/bin/env python3
"""Collect per-channel absolute maxima of selected Vision tensors on the calibration set.

Input is the F2-balanced graph (equalize_f2.py output). The result feeds equalize_ln.py.
Only the calibration inputs are used, never the evaluation set.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

PATTERNS = {
    'ln': r'^/ln[12](_\d)?/LayerNormalization_output_0$',
    'patch': r'^/patch/Conv_output_0$',
    'qkv': r'^/[qkv](_\d)?/Add_output_0$',
    'o': r'^/o(_\d)?/Add_output_0$',
    'f1': r'^/f1(_\d)?/Add_output_0$',
    'post': r'^/Reshape_24_output_0$',
    'conn': r'^/conn/Conv_output_0$',
}
# Tensors whose channel axis is 1 (NCHW). All others have channels last.
NCHW = {'/patch/Conv_output_0', '/Reshape_24_output_0', '/conn/Conv_output_0'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--onnx', required=True, type=Path)
    ap.add_argument('--calib', required=True, type=Path, help='folder of NNN.npy inputs')
    ap.add_argument('--groups', required=True, help='comma list: ' + ','.join(PATTERNS))
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    model = onnx.load(str(a.onnx))
    names = [t for n in model.graph.node for t in n.output
             if any(re.match(PATTERNS[g], t) for g in a.groups.split(','))]
    for t in names:
        model.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 8
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(model.SerializeToString(), opt, providers=['CPUExecutionProvider'])
    key = sess.get_inputs()[0].name
    stats = {}
    for f in sorted(a.calib.glob('*.npy')):
        for t, v in zip(names, sess.run(names, {key: np.load(f)})):
            v = np.moveaxis(v, 1 if t in NCHW else -1, -1)
            m = np.abs(v.reshape(-1, v.shape[-1])).max(axis=0)
            stats[t] = np.maximum(stats.get(t, 0), m)
    np.savez(a.out, **stats)
    print(f'{len(stats)} tensors from {len(list(a.calib.glob("*.npy")))} samples -> {a.out}')


if __name__ == '__main__':
    main()
