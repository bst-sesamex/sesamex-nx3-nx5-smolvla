"""PyBSNN runner for the SmolVLA part packages: tensor packing from the .meta (dtype, scale, dorder, pitch),
one BSNNLite per part, the `run(name, feeds)` callable expected by smolvla_glue.sample_actions.

Layout rules (from the compiled .meta): the last three ONNX dims are (D, H, W) (missing ones = 1);
  dorder WHD: memory [D][H][W], W fastest;  dorder DWH: memory [H][W][D], D fastest.
  Dim.size / Dim.pitch list the dims fastest-first; pitch >= size pads the row.
PyBSNN takes raw uint8 bytes and returns de-quantised float32 per output (in the output's memory order)."""
import glob
import json
import os
import time

import numpy as np

_RANGE = {"INT8": (-128, 127, np.int8), "INT16": (-32768, 32767, np.int16), "UINT8": (0, 255, np.uint8)}


def read_meta(model_dir):
    m = glob.glob(os.path.join(model_dir, "*.meta"))
    if not m:
        raise FileNotFoundError("no .meta in " + model_dir)
    with open(m[0], encoding="utf-8") as f:
        info = json.load(f)

    def tensors(group):
        values = info[group]
        keys = [k for k in values if k.startswith("tensor_")]
        return [values[f"tensor_{i}"] for i in range(len(keys))]

    return info, tensors("in_tensors"), tensors("out_tensors")


def _dhw(shape):
    s = [1, 1, 1] + list(shape)
    return s[-3], s[-2], s[-1]


def pack(x, t):
    """float array (ONNX shape) -> uint8 bytes for BSNN input tensor t"""
    lo, hi, dt = _RANGE[t["dtype"]]
    s = float(t["dequant_scale"][0])
    q = np.clip(np.floor(np.asarray(x, np.float32) / s + 0.5), lo, hi).astype(dt)
    D, H, W = _dhw(q.shape)
    q = q.reshape(D, H, W)
    p = t["Dim"]["pitch"]
    if t["dorder"] == "WHD":
        if list(p[:3]) == [W, H, D]:
            return np.ascontiguousarray(q).reshape(-1).view(np.uint8)
        out = np.zeros((p[2], p[1], p[0]), dt)
        out[:D, :H, :W] = q
    elif t["dorder"] == "DWH":
        out = np.zeros((p[2], p[1], p[0]), dt)
        out[:H, :W, :D] = q.transpose(1, 2, 0)
    else:
        raise RuntimeError("unsupported dorder " + t["dorder"])
    return out.reshape(-1).view(np.uint8)


def unpack(y, t, shape):
    """Restore ONNX dimensions from the native PyBSNN output layout."""
    D, H, W = _dhw(shape)
    y = np.asarray(y, np.float32)
    if y.shape == (H, W, D) and y.shape != (D, H, W):
        return y.transpose(2, 0, 1).reshape(shape)
    # Compact WHD outputs already have channel-first order. Some bindings
    # expose a flat buffer or retain the row pitch.
    p = t["Dim"]["pitch"] if y.size != D * H * W else t["Dim"]["size"]
    if t["dorder"] == "WHD":
        return y.reshape(p[2], p[1], p[0])[:D, :H, :W].reshape(shape)
    if t["dorder"] == "DWH":
        return y.reshape(p[2], p[1], p[0])[:H, :W, :D].transpose(2, 0, 1).reshape(shape)
    raise RuntimeError("unsupported dorder " + t["dorder"])


DEVICE = {"a1000": "A1000B0", "c1200": "C1200"}
class BsnnParts:
    """Load one vision or prefix part at a time. Share expert parts within one denoising loop."""

    def __init__(self, model_root, io, chip="c1200", verbose=False):
        self.io = io
        self.dirs, self.m, self.tin, self.tout = {}, {}, {}, {}
        self.times, self.load_ms = {}, []
        self.loads = 0
        self.verbose = verbose
        self.written = 0
        self.internal_sizes = {}
        for name in io:
            d = os.path.join(model_root, "smolvla-base-%s-%s" % (name.split("_", 1)[1], chip))
            meta, self.tin[name], self.tout[name] = read_meta(d)
            if meta["device"] != DEVICE[chip] or not meta["comp_version"].startswith("8.4.2-"):
                raise ValueError(f"Expected a BSTNNX 8.4.2 {DEVICE[chip]} model in {d}")
            self.internal_sizes[name] = meta["activation"]["size"]
            self.dirs[name] = d

    def begin(self):
        self.times, self.load_ms = {}, []
        self.loads = 0
        self.written = 0

    def close(self):
        while self.m:
            self.m.popitem()[1].destroy()

    @staticmethod
    def _group(name):
        return name.split("_", 1)[1].rstrip("0123456789")

    def _ensure(self, name):
        from pybsnn import BSNNLite
        # Release all experts before loading the next chunk's large vision buffers.
        for n in list(self.m):
            if n != name and not (self._group(n) == self._group(name) == "expert"):
                self.m.pop(n).destroy()
        if name not in self.m:
            t0 = time.perf_counter()
            self.m[name] = BSNNLite(self.dirs[name])
            self.loads += 1
            self.load_ms.append(1e3 * (time.perf_counter() - t0))

    def run(self, name, feeds):
        self._ensure(name)
        ins = [pack(feeds[t["tensor_name"]], t) for t in self.tin[name]]
        self.written += sum(x.nbytes for x in ins)
        t0 = time.perf_counter()
        outs = self.m[name].inference(ins)
        self.times.setdefault(name, []).append(1e3 * (time.perf_counter() - t0))
        if isinstance(outs, np.ndarray):
            outs = [outs]
        sh = self.io[name]["shapes"]
        return {t["tensor_name"]: unpack(o, t, sh[t["tensor_name"]]) for o, t in zip(outs, self.tout[name])}
