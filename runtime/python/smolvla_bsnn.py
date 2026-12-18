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
    info = json.load(open(m[0], "r", encoding="utf-8"))
    tin = [t for k, t in sorted(info["in_tensors"].items(), key=lambda x: x[0]) if k.startswith("tensor_")]
    tout = [t for k, t in sorted(info["out_tensors"].items(), key=lambda x: x[0]) if k.startswith("tensor_")]
    key = lambda t: int(t["_k"].split("_")[1])
    for lst, src in ((tin, info["in_tensors"]), (tout, info["out_tensors"])):
        for k, t in src.items():
            if k.startswith("tensor_"):
                t["_k"] = k
        lst.sort(key=key)
    return info, tin, tout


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
    """PyBSNN float output -> array of ONNX shape.
    PyBSNN returns de-quantised outputs without pitch padding in H,W,D order (D fastest) whatever the .meta dorder
    (checked on the board: prefix kt1 [1,5,64,241] equals ref_output (D,H,W) transposed to (H,W,D))."""
    D, H, W = _dhw(shape)
    p = t["Dim"]["pitch"]
    y = np.asarray(y, np.float32).reshape(-1)
    if y.size == D * H * W:
        return y.reshape(H, W, D).transpose(2, 0, 1).reshape(shape)
    if t["dorder"] == "WHD":
        return y.reshape(p[2], p[1], p[0])[:D, :H, :W].reshape(shape)
    if t["dorder"] == "DWH":
        if y.size == D * H * W:
            return y.reshape(H, W, D).transpose(2, 0, 1).reshape(shape)
        return y.reshape(p[2], p[1], p[0])[:H, :W, :D].transpose(2, 0, 1).reshape(shape)
    raise RuntimeError("unsupported dorder " + t["dorder"])


class BsnnParts:
    """model_root/<part>-c1200/ packages; io_json: dict part -> {inputs:[..], outputs:[..], shapes:{name:shape}}"""

    """All 10 parts do not fit the C1200 CMA at once with PyBSNN (each BSNNLite allocates its own scratch memory;
    on the board the prefix5 load failed with "Failed to dma alloc, size = 0x8e00000" even after the vision group was
    released).  So only the expert group (run 10x per chunk) stays loaded; every vision / prefix part is loaded right
    before it runs and released before the next part loads.  shortcut: model load time is part of every chunk here;
    the C++ runtime shares one scratch buffer and keeps all 10 parts loaded."""

    RESIDENT = ("expert",)

    def __init__(self, model_root, io, chip="c1200", verbose=False):
        self.io = io
        self.dirs, self.m, self.tin, self.tout = {}, {}, {}, {}
        self.times, self.load_ms = {}, []
        self.verbose = verbose
        for name in io:
            d = os.path.join(model_root, "smolvla-base-%s-%s" % (name.split("_", 1)[1], chip))
            _, self.tin[name], self.tout[name] = read_meta(d)
            self.dirs[name] = d

    @staticmethod
    def _group(name):
        return name.split("_", 1)[1].rstrip("0123456789")

    def _ensure(self, name):
        from pybsnn import BSNNLite
        # keep only the resident group + the part about to run (holding a whole group still failed to allocate)
        for n in list(self.m):
            if n != name and self._group(n) not in self.RESIDENT:
                self.m.pop(n).destroy()
        if name not in self.m:
            t0 = time.perf_counter()
            self.m[name] = BSNNLite(self.dirs[name])
            self.load_ms.append(1e3 * (time.perf_counter() - t0))

    def run(self, name, feeds):
        self._ensure(name)
        ins = [pack(feeds[t["tensor_name"]], t) for t in self.tin[name]]
        t0 = time.perf_counter()
        outs = self.m[name].inference(ins)
        self.times.setdefault(name, []).append(1e3 * (time.perf_counter() - t0))
        if isinstance(outs, np.ndarray):
            outs = [outs]
        sh = self.io[name]["shapes"]
        return {t["tensor_name"]: unpack(o, t, sh[t["tensor_name"]]) for o, t in zip(outs, self.tout[name])}
