"""Optional vision graphs on the Mali GPU (MNN 3.2.5 OpenCL, FP16) that run concurrently with the NPU.

The assignment names a vision graph and the cameras it serves on the GPU: "vision1:1" runs the wrist
camera's first vision graph on the GPU while the NPU encodes the top camera; "none" keeps all graphs on
the NPU. Cameras are 0 = top, 1 = wrist. The GPU takes its jobs stage by stage, the NPU camera by camera,
and every job waits for the previous stage of its own camera. runtime/cpp uses the same order.
"""
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np

DEFAULT = "auto"
def resolve(spec, chip):
    """auto: the wrist vision1 on the GPU of NX-5000-D016-M (c1200); NPU only on NX-3000-D008-M (a1000)."""
    if spec == "auto":
        return "vision1:1" if chip == "c1200" else "none"
    if parse(spec) and chip != "c1200":
        raise ValueError("GPU vision needs NX-5000-D016-M (c1200); use --gpu-vision none")
    return spec
ROOT = Path(__file__).resolve().parents[2]


def parse(spec):
    """'vision1:1,vision2:0' -> {'vision1': {1}, 'vision2': {0}}; a stage without cameras means both."""
    out = {}
    for item in filter(None, (spec or "none").replace(" ", "").split(",")):
        if item == "none":
            continue
        stage, _, cams = item.partition(":")
        if stage not in ("vision1", "vision2") or not set(cams or "01") <= {"0", "1"}:
            raise ValueError("Expected --gpu-vision like vision1:1 or none, got " + spec)
        out.setdefault(stage, set()).update(int(c) for c in (cams or "01"))
    return out


def library():
    cpp = ROOT / "runtime/cpp/src"
    include = ROOT / "runtime/third_party/MNN-3.2.5/include"
    key = hashlib.sha256()
    for f in [cpp / "gpu_bridge.cpp", cpp / "gpu_part.h", *sorted((include / "MNN").glob("*"))]:
        key.update(f.read_bytes())
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    path = cache / ("gpu-" + key.hexdigest()[:16] + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / path.name
            subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", str(include),
                            str(cpp / "gpu_bridge.cpp"), "-l:libMNN.so", "-o", str(tmp)], check=True)
            tmp.replace(path)
    lib = C.CDLL(str(path))
    ptr = C.c_void_p
    lib.gpu_open.argtypes = [C.c_char_p, C.c_char_p]
    lib.gpu_open.restype = ptr
    lib.gpu_size.argtypes = [ptr, C.c_bool]
    lib.gpu_size.restype = C.c_size_t
    lib.gpu_run.argtypes = [ptr, ptr, ptr]
    lib.gpu_run.restype = C.c_bool
    lib.gpu_free.argtypes = [ptr]
    lib.gpu_free.restype = None
    return lib


def package(model_root, stage):
    return Path(model_root) / f"smolvla-base-{stage}-gpu" / f"smolvla-base-{stage}.mnn"


class GpuVision:
    """Vision graphs assigned to the GPU. Use close() to release the OpenCL sessions."""

    def __init__(self, model_root, io, spec=DEFAULT):
        self.assign = parse(spec)
        self.io = io
        self.root = model_root
        self.models = {stage: package(model_root, stage) for stage in self.assign}
        for model in self.models.values():
            if not model.is_file():
                raise FileNotFoundError(f"{model} is missing; use --gpu-vision none for the NPU only")
        self.lib = library() if self.assign else None
        self.handles = {}
        self.times = {}
        self.load_ms = 0.0

    def _open(self):
        """Lazy, like the NPU graphs, so the first chunk includes the GPU initialization."""
        t0 = time.perf_counter()
        cache = Path(self.root).resolve().parents[1] / ".cache/mnn"
        cache.mkdir(parents=True, exist_ok=True)
        try:
            for stage, model in self.models.items():
                st = model.stat()  # the kernel tuning cache name is shared with runtime/cpp
                tuned = cache / f"{stage}-{st.st_size}-{st.st_mtime_ns}.cl"
                handle = self.lib.gpu_open(str(model).encode(), str(tuned).encode())
                if not handle:
                    raise RuntimeError(f"Cannot open {model} on the OpenCL GPU; use --gpu-vision none")
                name = "smolvla_" + stage
                shapes = self.io[name]["shapes"]
                spec_io = self.io[name]
                sizes = [int(np.prod(shapes[spec_io[k][0]])) for k in ("inputs", "outputs")]
                self.handles[name] = handle
                if [self.lib.gpu_size(handle, False), self.lib.gpu_size(handle, True)] != sizes:
                    raise RuntimeError("Unexpected GPU tensor sizes in " + str(model))
        except Exception:
            self.close()
            raise
        self.load_ms = 1e3 * (time.perf_counter() - t0)

    def close(self):
        while self.handles:
            self.lib.gpu_free(self.handles.popitem()[1])

    def begin(self):
        self.times = {}
        self.load_ms = 0.0

    def on_gpu(self, name, cam):
        return cam in self.assign.get(name.split("_", 1)[1], ())

    def _gpu(self, name, x):
        x = np.ascontiguousarray(x.floats() if hasattr(x, "floats") else x, np.float32)
        y = np.empty(self.io[name]["shapes"][self.io[name]["outputs"][0]], np.float32)
        t0 = time.perf_counter()
        if not self.lib.gpu_run(self.handles[name], x.ctypes.data, y.ctypes.data):
            raise RuntimeError("GPU inference failed: " + name)
        self.times.setdefault(name, []).append(1e3 * (time.perf_counter() - t0))
        return y

    def run_vision(self, run, specs, embs, valid):
        """run: NPU callable of smolvla_glue; specs: cfg['vision']; embs: per-camera patches."""
        if not self.handles:
            self._open()
        x = list(embs)
        jobs = [(s, c) for s in range(len(specs)) for c in range(len(x)) if valid[c]]
        gpu = [j for j in jobs if self.on_gpu(specs[j[0]]["name"], j[1])]
        npu = sorted((j for j in jobs if j not in gpu), key=lambda j: (j[1], j[0]))
        done = {j: threading.Event() for j in jobs}
        errors = []

        def wait(s, c):
            while s and not done[(s - 1, c)].wait(0.01):
                if errors:
                    raise RuntimeError("GPU worker failed") from errors[0]

        def worker():
            try:
                for s, c in gpu:
                    while s and not done[(s - 1, c)].wait(0.01):
                        if errors:
                            return
                    x[c] = self._gpu(specs[s]["name"], x[c])
                    done[(s, c)].set()
            except BaseException as exc:  # reported by the NPU thread
                errors.append(exc)

        thread = threading.Thread(target=worker, daemon=True) if gpu else None
        if thread:
            thread.start()
        try:
            for s, c in npu:
                wait(s, c)
                spec = specs[s]
                x[c] = run(spec["name"], {spec["in"]: x[c]})[spec["out"]].copy()
                done[(s, c)].set()
        except BaseException:
            errors.append(RuntimeError("NPU vision failed"))
            raise
        finally:
            if thread:
                thread.join()
        if errors:
            raise RuntimeError("GPU vision failed") from errors[0]
        return [v.floats() if hasattr(v, "floats") else v for v in x]
