"""Single-stream BSNN runner. Only a policy's internal scratch is shared."""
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
    key = hashlib.sha256()
    for f in [source, cpp / "src/bsnn_part.h", cpp / "include/bsnn.h"]:
        key.update(f.read_bytes())
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    path = cache / ("policy-" + key.hexdigest()[:16] + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / path.name
            subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", str(cpp / "include"),
                            str(source), "-lbsnnrt", "-o", str(tmp)], check=True)
            tmp.replace(path)
    lib = C.CDLL(str(path))
    ptr = C.c_void_p
    lib.policy_load.argtypes = [C.c_char_p, C.POINTER(ptr), C.POINTER(C.c_size_t)]
    lib.policy_load.restype = ptr
    lib.policy_buffer.argtypes = [ptr, C.c_bool, C.c_size_t, C.c_char_p, C.c_size_t]
    lib.policy_buffer.restype = ptr
    lib.policy_clear.argtypes = [ptr]
    lib.policy_clear.restype = C.c_bool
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
    def __init__(self, model_root, io, chip, verbose=False):
        super().__init__(model_root, io, chip, verbose)
        # libbsnnrt can abort on DMA allocation failure. Avoid the high-memory
        # path on busy boards. Free CMA does not guarantee contiguous pages.
        required_mib = 880 if chip == "a1000" else 1450
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("CmaFree:") and int(line.split()[1]) < required_mib * 1024:
                raise OSError(f"Low free CMA for {chip} resident policy")
        self.lib = library()
        self.scratch = C.c_void_p()
        self.capacity = C.c_size_t()
        self.buffers = {}
        # Load the owner before creating smaller views into its scratch buffer.
        self.owner = max(self.internal_sizes, key=self.internal_sizes.get)
        # NX3000 holds Prefix and Expert plus one vision stage at a time.
        self.stage_vision = chip == "a1000"
        if self.stage_vision and self._group(self.owner) == "vision":
            raise OSError("Shared scratch requires a resident owner")
        self.begin()

    def begin(self):
        super().begin()
        self.constants = set()

    def _free(self, name):
        self.buffers.pop(name, None)
        self.lib.policy_free(self.m.pop(name))

    def close(self):
        for name in reversed(list(self.m)):
            self._free(name)
        self.scratch = C.c_void_p()

    def __del__(self):
        if getattr(self, "m", None):
            self.close()

    def _load(self, name):
        t0 = time.perf_counter()
        meta = next(Path(self.dirs[name]).glob("*.meta"))
        handle = self.lib.policy_load(os.fsencode(meta), C.byref(self.scratch), C.byref(self.capacity))
        if not handle:
            self.close()
            raise RuntimeError("Failed to load " + name + " with shared scratch")
        self.m[name] = handle
        buffers = []
        for is_input, tensors in ((True, self.tin[name]), (False, self.tout[name])):
            arrays = []
            for i, t in enumerate(tensors):
                size = int(np.prod(t["Dim"]["pitch"])) * np.dtype(_RANGE[t["dtype"]][2]).itemsize
                addr = self.lib.policy_buffer(handle, is_input, i, t["tensor_name"].encode(), size)
                if not addr:
                    self.close()
                    raise RuntimeError("Tensor layout mismatch: " + name + "/" + t["tensor_name"])
                arrays.append(np.ctypeslib.as_array((C.c_uint8 * size).from_address(addr)))
            buffers.append(arrays)
        self.buffers[name] = buffers
        self.load_ms.append((time.perf_counter() - t0) * 1000)

    def run(self, name, feeds):
        if not self.m:
            self._load(self.owner)
            if self.stage_vision:
                for part in self.dirs:
                    if part != self.owner and self._group(part) != "vision":
                        self._load(part)
        if name not in self.m:
            if self.stage_vision:
                for part in list(self.m):
                    if self._group(part) == "vision":
                        self._free(part)
            self._load(name)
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
