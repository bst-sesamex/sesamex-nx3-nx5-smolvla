"""Single-stream BSNN runner with resident contexts and shared device buffers."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from smolvla_bsnn import BsnnParts, _RANGE, pack, unpack


def library():
    root = Path(__file__).resolve().parents[2]
    cpp = root / "runtime/cpp"
    source = cpp / "src/policy_bridge.cpp"
    include = Path("/userdata/new_bsnn/include")
    key = hashlib.sha256()
    for f in [source, cpp / "src/bsnn_part.h", include / "bsnn.h"]:
        key.update(f.read_bytes())
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    path = cache / ("policy-" + key.hexdigest()[:16] + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / path.name
            subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-pthread", "-fPIC", "-I", str(include),
                            str(source), "-l:libbsnnrt.so.1", "-o", str(tmp)], check=True)
            tmp.replace(path)
    lib = C.CDLL(str(path))
    ptr = C.c_void_p
    lib.policy_load.argtypes = [C.POINTER(C.c_char_p), C.c_size_t, C.c_size_t, C.POINTER(ptr)]
    lib.policy_load.restype = ptr
    lib.policy_buffer.argtypes = [ptr, C.c_bool, C.c_size_t, C.c_char_p, C.c_size_t]
    lib.policy_buffer.restype = ptr
    lib.policy_run.argtypes = [ptr, C.c_uint64]
    lib.policy_run.restype = C.c_bool
    lib.policy_free.argtypes = [ptr]
    lib.policy_free.restype = None
    return lib


class Packed:
    """Own the quantized output across model eviction and camera buffer reuse."""
    def __init__(self, data, meta, shape):
        self.data = data.copy()
        self.meta = meta
        self.shape = shape

    def copy(self):
        return self  # already independent of the device buffer

    def floats(self):
        values = self.data.view(_RANGE[self.meta["dtype"]][2]).astype(np.float32)
        values *= np.float32(self.meta["dequant_scale"][0])
        return unpack(values, self.meta, self.shape)

    def convert(self, target):
        if all(self.meta[k] == target[k] for k in ("dtype", "dorder", "Dim", "dequant_scale")):
            return self.data
        return pack(self.floats(), target)


class NativeParts(BsnnParts):
    def __init__(self, model_root, io, chip, verbose=False, staged=False):
        super().__init__(model_root, io, chip, verbose)
        # libbsnnrt can abort on DMA allocation failure. Avoid the high-memory
        # path on busy boards. Free CMA does not guarantee contiguous pages.
        # Resident mode: one weight slot for Vision and Prefix, dedicated Expert
        # weights, one shared scratch area, plus tensors and runtime overhead
        # (about 50 MiB measured on NX-3000-D008-M).
        weights = {n: os.path.getsize(os.path.join(self.dirs[n], "weights.bin")) for n in self.dirs}
        experts = [weights[n] for n in self.dirs if self._group(n) == "expert"]
        slot = max(weights[n] for n in self.dirs if self._group(n) != "expert")
        need = max(max(weights.values()), sum(experts)) if staged else slot + sum(experts)
        required_mib = (need + max(self.internal_sizes.values())) // 2**20 + 96
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("CmaFree:") and int(line.split()[1]) < required_mib * 1024:
                raise OSError(f"Low free CMA for {chip}: {required_mib} MiB required")
        self.lib = library()
        self.group = None
        self.buffers = {}
        self.staged = staged
        # Within each group the graph with the largest scratch buffer owns it.
        self.experts = [n for n in self.dirs if self._group(n) == "expert"]
        self.shared = [n for n in self.dirs if n not in self.experts]
        self.experts.sort(key=self.internal_sizes.get, reverse=True)
        self.shared.sort(key=self.internal_sizes.get, reverse=True)
        self.begin()

    def begin(self):
        super().begin()
        self.constants = set()
        self.loads = 0

    def close(self):
        self.buffers.clear()
        self.m.clear()
        if self.group:
            self.lib.policy_free(self.group)
            self.group = None

    def __del__(self):
        if getattr(self, "group", None):
            self.close()

    def _load(self, names):
        t0 = time.perf_counter()
        self.close()
        count = len(names)
        paths = (C.c_char_p * count)(*(os.fsencode(next(Path(self.dirs[n]).glob("*.meta")))
                                       for n in names))
        handles = (C.c_void_p * count)()
        self.group = self.lib.policy_load(paths, count, 0 if self.staged else len(self.shared), handles)
        if not self.group:
            raise RuntimeError("Failed to load BSNN graphs: " + ", ".join(names))
        try:
            for name, handle in zip(names, handles):
                self.m[name] = handle
                self._map_buffers(name, handle)
        except Exception:
            self.close()
            raise
        self.loads += count
        self.load_ms.append((time.perf_counter() - t0) * 1000)

    def _map_buffers(self, name, handle):
        buffers = []
        for is_input, tensors in ((True, self.tin[name]), (False, self.tout[name])):
            arrays = []
            for i, t in enumerate(tensors):
                size = int(np.prod(t["Dim"]["pitch"])) * np.dtype(_RANGE[t["dtype"]][2]).itemsize
                addr = self.lib.policy_buffer(handle, is_input, i, t["tensor_name"].encode(), size)
                if not addr:
                    raise RuntimeError("Tensor layout mismatch: " + name + "/" + t["tensor_name"])
                arrays.append(np.ctypeslib.as_array((C.c_uint8 * size).from_address(addr)))
            buffers.append(arrays)
        self.buffers[name] = buffers

    def run(self, name, feeds):
        if name not in self.m:
            if self.staged:
                self._load(self.experts if name in self.experts else [name])
            else:
                self._load(self.shared + self.experts)
        inputs, outputs = self.buffers[name]
        dirty = 0
        expert = self._group(name) == "expert"
        for i, (t, buf) in enumerate(zip(self.tin[name], inputs)):
            k = t["tensor_name"]
            # KV, rotary tables and masks are constant only within this chunk.
            if name in self.constants and k not in ("x_t", "hid", "temb"):
                continue
            x = feeds[k]
            buf[:] = x.convert(t) if isinstance(x, Packed) else pack(x, t)
            self.written += buf.nbytes
            dirty |= 1 << i
        t0 = time.perf_counter()
        if not self.lib.policy_run(self.m[name], dirty):
            raise RuntimeError("NPU inference failed: " + name)
        self.times.setdefault(name, []).append(1000 * (time.perf_counter() - t0))
        if expert:
            self.constants.add(name)
        result = {}
        for t, buf in zip(self.tout[name], outputs):
            k = t["tensor_name"]
            value = Packed(buf, t, self.io[name]["shapes"][k])
            result[k] = value.floats() if k in ("img_emb", "v_t") else value
        return result
