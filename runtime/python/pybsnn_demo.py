"""SmolVLA (smolvla_base) with libbsnnrt or PyBSNN: 10 NPU parts chained by the CPU glue.

Usage (on board, from runtime/python):
  python3 pybsnn_demo.py [--model-root ../../model/<a1000|c1200>] [--cpu-assets ../../model/cpu]
                         [--top ../../test_data/sample_0_top.png] [--wrist ../../test_data/sample_0_wrist.png]
                         [--state ../../test_data/sample_0_state.txt] [--prompt "Pick up the cube and place it in the box."]
                         [--steps 10] [--seed 0] [--out pybsnn_result.jpg] [--dump actions.txt]
CPU: tokenizer, token-embedding lookup, state normalisation + state_proj, image resize-with-pad, patchify,
     attention masks / RoPE tables, flow-matching Euler loop (10 x expert parts), action de-normalisation.
"""
import argparse
import os
import time
import subprocess
import warnings

import cv2
import numpy as np

import smolvla_glue as G
from bpe_tokenizer import BpeTokenizer
from smolvla_bsnn import BsnnParts
from smolvla_gpu import DEFAULT as GPU_DEFAULT, GpuVision, parse as parse_gpu, resolve as resolve_gpu

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.join(HERE, "../../test_data")


DEFAULT_PROMPT = "Pick up the cube and place it in the box."


def load_norm(path):
    d = {}
    for line in open(path, "r", encoding="utf-8"):
        p = line.split()
        if p:
            d[p[0]] = np.array([float(x) for x in p[1:]], np.float32)
    return d


class EmbedTable:
    """bf16 token embedding table [49280,960] memory-mapped, rows converted to float32 on lookup"""

    def __init__(self, path, dim=960):
        self.u = np.memmap(path, np.uint16, "r").reshape(-1, dim)

    def __getitem__(self, ids):
        return (self.u[np.asarray(ids)].astype(np.uint32) << 16).view(np.float32)


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    raise RuntimeError("Unknown board: expected NX-3000-D008-M (a1000) or NX-5000-D016-M (c1200)")


def make_runner(model_root, io, chip, verbose, backend):
    if chip not in ("a1000", "c1200"):
        raise ValueError("This release targets NX-3000-D008-M (a1000) and NX-5000-D016-M (c1200)")
    if backend not in ("auto", "native", "staged", "pybsnn"):
        raise ValueError("Unknown backend: " + backend)
    if backend != "pybsnn":
        try:
            from smolvla_native import NativeParts
            return NativeParts(model_root, io, chip, verbose, staged=backend == "staged")
        except (ImportError, OSError, subprocess.CalledProcessError) as exc:
            if backend != "auto":
                raise
            warnings.warn(f"Native runner unavailable ({exc}), using PyBSNN")
    return BsnnParts(model_root, io, chip=chip, verbose=verbose)


def bundled_prompt():
    ids, mask = np.loadtxt(os.path.join(TD, "prompt_ids.txt"), dtype=np.int64)
    with np.load(os.path.join(TD, "prompt_policy.npz"), allow_pickle=False) as data:
        indices = np.searchsorted(data["ids"], ids)
        if np.any(indices >= len(data["ids"])) or not np.array_equal(data["ids"][indices], ids):
            raise ValueError("prompt_ids.txt does not match the bundled prompt")
        rows = (data["rows"].astype(np.uint32) << 16).view(np.float32)
        tables = dict(embed=rows, state_w=data["state_w"], state_b=data["state_b"])
    return indices, mask, tables


class Policy:
    """One policy per inference stream. Use as a context manager to release device memory."""
    def __init__(self, model_root, cpu_dir, norm_path, chip=None, verbose=False, backend="auto",
                 gpu_vision=GPU_DEFAULT):
        self.cfg, self.io = G.pipeline()
        if chip is None:
            base = os.path.basename(os.path.normpath(model_root)).lower()
            chip = base if base in ("a1000", "c1200") else detect_chip()
        self.chip = chip
        self.tok = None
        if cpu_dir:
            self.tok = BpeTokenizer(os.path.join(cpu_dir, "tokenizer.json"))
            self.tables = dict(embed=EmbedTable(os.path.join(cpu_dir, "embed_tokens_bf16.bin")),
                               state_w=np.fromfile(os.path.join(cpu_dir, "state_proj_w.bin"), np.float32).reshape(960, 32),
                               state_b=np.fromfile(os.path.join(cpu_dir, "state_proj_b.bin"), np.float32))
        else:
            # Compact lookup for the supplied instruction only. Images and state are live inputs.
            self.ids, self.mask, self.tables = bundled_prompt()
        self.ns = load_norm(norm_path)
        gpu_vision = self.gpu_vision = resolve_gpu(gpu_vision, chip)
        self.gpu = GpuVision(model_root, self.io, gpu_vision) if parse_gpu(gpu_vision) else None
        try:
            self.parts = make_runner(model_root, self.io, chip, verbose, backend)
        except Exception:
            if self.gpu:
                self.gpu.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.parts.close()
        if self.gpu:
            self.gpu.close()

    def predict(self, rgb_top, rgb_wrist, state, prompt, noise, steps=G.STEPS):
        """returns raw action chunk [50,6] and timing dict"""
        if steps < 1:
            raise ValueError("steps must be positive")
        t0 = time.perf_counter()
        text = prompt if prompt.endswith("\n") else prompt + "\n"   # smolvla_new_line_processor
        if self.tok is None:
            if text != DEFAULT_PROMPT + "\n":
                raise ValueError("Custom prompts require --cpu-assets with the full tokenizer and weights")
            ids, mask = self.ids, self.mask
        else:
            ids, mask = self.tok.encode_padded(text, 48, pad_id=2)
        imgs = [G.preprocess_image(rgb_top), G.preprocess_image(rgb_wrist), None]
        st = (np.asarray(state, np.float32) - self.ns["state_mean"]) / (self.ns["state_std"] + 1e-8)
        t1 = time.perf_counter()
        self.parts.begin()
        vision = None
        if self.gpu:
            self.gpu.begin()
            vision = lambda specs, embs, valid: self.gpu.run_vision(self.parts.run, specs, embs, valid)  # noqa: E731
        x = G.sample_actions(self.parts.run, self.cfg, imgs, [True, True, False], np.array(ids), np.array(mask), st,
                             noise, self.tables, steps, vision=vision)
        t2 = time.perf_counter()
        a = x[0, :, :6] * self.ns["action_std"] + self.ns["action_mean"]
        npu = sum(sum(v) for v in self.parts.times.values())
        gpu = self.gpu.times if self.gpu else {}
        runs = {k: self.parts.times.get(k, []) + gpu.get(k, []) for k in {*self.parts.times, *gpu}}
        return a, dict(pre_ms=1e3 * (t1 - t0), chunk_ms=1e3 * (t2 - t1), npu_ms=npu,
                       gpu_ms=sum(sum(v) for v in gpu.values()), load_ms=sum(self.parts.load_ms) + (self.gpu.load_ms if self.gpu else 0.0),
                       loads=self.parts.loads, input_bytes=self.parts.written,
                       per_part={k: float(np.median(v)) for k, v in self.parts.times.items()},
                       gpu_per_part={k: float(np.median(v)) for k, v in gpu.items()},
                       calls={k: len(v) for k, v in runs.items()},
                       gpu_calls={k: len(v) for k, v in gpu.items()}), x


def draw(top_bgr, wrist_bgr, actions, title):
    h = 240
    a = cv2.resize(top_bgr, (320, 240)); b = cv2.resize(wrist_bgr, (320, 240))
    img = np.hstack([a, b])
    plot = np.full((260, img.shape[1], 3), 255, np.uint8)
    cols = [(200, 0, 0), (0, 150, 0), (0, 0, 200), (180, 120, 0), (150, 0, 150), (0, 140, 160)]
    n = actions.shape[0]
    for j in range(actions.shape[1]):
        y = actions[:, j]
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        pts = np.stack([np.linspace(10, plot.shape[1] - 10, n), 250 - y * 210], 1).astype(np.int32)
        cv2.polylines(plot, [pts.reshape(-1, 1, 2)], False, cols[j % 6], 1, cv2.LINE_AA)
    cv2.putText(plot, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([img, plot])


def main():
    chip = detect_chip()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", default=os.path.join(HERE, f"../../model/{chip}"))
    ap.add_argument("--cpu-assets", help="Full CPU assets directory for arbitrary instructions")
    ap.add_argument("--norm", default=os.path.join(TD, "norm_stats.txt"))
    ap.add_argument("--top", default=os.path.join(TD, "sample_0_top.png"))
    ap.add_argument("--wrist", default=os.path.join(TD, "sample_0_wrist.png"))
    ap.add_argument("--state", default=os.path.join(TD, "sample_0_state.txt"))
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", default=os.path.join(TD, "sample_0_noise.txt"),
                    help="initial noise, text 50x32 (same file as the C++ demo); empty string -> RandomState(--seed)")
    ap.add_argument("--out", default=os.path.join(HERE, "../../output/smolvla.jpg"))
    ap.add_argument("--dump", help="write the 50x6 raw action chunk here")
    ap.add_argument("--backend", choices=("auto", "native", "staged", "pybsnn"), default="auto")
    ap.add_argument("--gpu-vision", default=GPU_DEFAULT,
                    help="vision graphs on the Mali GPU (NX-5000-D016-M), e.g. vision1:1 (wrist camera) or none; auto: vision1:1 on c1200, none on a1000")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--loops", type=int, default=1)
    a = ap.parse_args()

    if a.steps < 1 or a.loops < 1 or a.warmup < 0:
        ap.error("--steps and --loops must be positive and --warmup nonnegative")
    cpu = os.path.join(HERE, "../../model/cpu")
    if a.cpu_assets is None and os.path.isfile(os.path.join(cpu, "tokenizer.json")):
        a.cpu_assets = cpu
    top, wrist = cv2.imread(a.top), cv2.imread(a.wrist)
    if top is None or wrist is None:
        raise FileNotFoundError(a.top + " / " + a.wrist)
    state = np.loadtxt(a.state, dtype=np.float32).reshape(-1)
    noise = (np.loadtxt(a.noise, dtype=np.float32).reshape(1, 50, 32) if a.noise
             else np.random.RandomState(a.seed).randn(1, 50, 32).astype(np.float32))
    rt, rw = top[:, :, ::-1], wrist[:, :, ::-1]
    with Policy(a.model_root, a.cpu_assets, a.norm, backend=a.backend, gpu_vision=a.gpu_vision) as pol:
        print("backend:", type(pol.parts).__name__, "| GPU vision:", pol.gpu_vision)
        for _ in range(a.warmup):
            pol.predict(rt, rw, state, a.prompt, noise, a.steps)
        start = time.perf_counter()
        for _ in range(a.loops):
            act, t, _ = pol.predict(rt, rw, state, a.prompt, noise, a.steps)
        elapsed = time.perf_counter() - start
    print(f"policy (decoded images to actions): {elapsed / a.loops:.4f} s/chunk, "
          f"{a.loops / elapsed:.4f} chunks/s over {a.loops} measured chunks")
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    if act.shape != (50, 6) or not np.isfinite(act).all():
        raise ValueError("Invalid predicted action chunk")
    print("action chunk", act.shape, "(raw SO-100 joint targets), first 5 steps:")
    print(act[:5])
    print("last chunk per-part runtime median ms:", {k: round(v, 2) for k, v in t["per_part"].items()},
          "GPU:", {k: round(v, 2) for k, v in t["gpu_per_part"].items()})
    print("calls per chunk:", t["calls"], "of which on the GPU:", t["gpu_calls"])
    print("preprocess %.1f ms, chunk (NPU + GPU + CPU glue + model loads) %.1f ms, of which NPU calls %.1f ms, "
          "GPU calls %.1f ms, %d model loads %.1f ms" % (t["pre_ms"], t["chunk_ms"], t["npu_ms"], t["gpu_ms"],
                                                         t["loads"], t["load_ms"]))
    if a.dump:
        os.makedirs(os.path.dirname(os.path.abspath(a.dump)), exist_ok=True)
        np.savetxt(a.dump, act, fmt="%.5f")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if not cv2.imwrite(a.out, draw(top, wrist, act, f"SmolVLA {pol.chip.upper()}: 50-step action chunk (6 joints, per-joint scaled)")):
        raise OSError("Cannot write " + a.out)
    print("result:", a.out)


if __name__ == "__main__":
    main()
