"""SmolVLA (smolvla_base) on C1200 with PyBSNN: 8 NPU parts chained by the CPU glue.

Usage (on board, from runtime/python):
  python3 pybsnn_demo.py [--model-root ../../model/c1200] [--cpu-assets ../../model/cpu]
                         [--top ../../test_data/sample_0_top.png] [--wrist ../../test_data/sample_0_wrist.png]
                         [--state ../../test_data/sample_0_state.txt] [--prompt "Pick up the cube and place it in the box."]
                         [--steps 10] [--seed 0] [--out pybsnn_result.jpg] [--dump actions.txt]
CPU: tokenizer, token-embedding lookup, state normalisation + state_proj, image resize-with-pad, patchify,
     attention masks / RoPE tables, flow-matching Euler loop (10 x expert parts), action de-normalisation.
"""
import argparse
import os
import time

import cv2
import numpy as np

import smolvla_glue as G
from bpe_tokenizer import BpeTokenizer
from smolvla_bsnn import BsnnParts

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.join(HERE, "../../test_data")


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
    return "c1200"


class Policy:
    def __init__(self, model_root, cpu_dir, norm_path, chip=None, verbose=False):
        self.cfg, self.io = G.pipeline()
        if chip is None:
            base = os.path.basename(os.path.normpath(model_root)).lower()
            chip = base if base in ("a1000", "c1200") else detect_chip()
        self.chip = chip
        self.parts = BsnnParts(model_root, self.io, chip=chip, verbose=verbose)
        self.tok = BpeTokenizer(os.path.join(cpu_dir, "tokenizer.json"))
        self.tables = dict(embed=EmbedTable(os.path.join(cpu_dir, "embed_tokens_bf16.bin")),
                           state_w=np.fromfile(os.path.join(cpu_dir, "state_proj_w.bin"), np.float32).reshape(960, 32),
                           state_b=np.fromfile(os.path.join(cpu_dir, "state_proj_b.bin"), np.float32))
        self.ns = load_norm(norm_path)

    def predict(self, rgb_top, rgb_wrist, state, prompt, noise, steps=G.STEPS):
        """returns raw action chunk [50,6] and timing dict"""
        t0 = time.perf_counter()
        text = prompt if prompt.endswith("\n") else prompt + "\n"   # smolvla_new_line_processor
        ids, mask = self.tok.encode_padded(text, 48, pad_id=2)
        imgs = [G.preprocess_image(rgb_top), G.preprocess_image(rgb_wrist), np.full((1, 3, 512, 512), -1, np.float32)]
        st = (np.asarray(state, np.float32) - self.ns["state_mean"]) / (self.ns["state_std"] + 1e-8)
        t1 = time.perf_counter()
        self.parts.times, self.parts.load_ms = {}, []
        x = G.sample_actions(self.parts.run, self.cfg, imgs, [True, True, False], np.array(ids), np.array(mask), st,
                             noise, self.tables, steps)
        t2 = time.perf_counter()
        a = x[0, :, :6] * self.ns["action_std"] + self.ns["action_mean"]
        npu = sum(sum(v) for v in self.parts.times.values())
        return a, dict(pre_ms=1e3 * (t1 - t0), chunk_ms=1e3 * (t2 - t1), npu_ms=npu, load_ms=sum(self.parts.load_ms),
                       loads=len(self.parts.load_ms),
                       per_part={k: float(np.median(v)) for k, v in self.parts.times.items()},
                       calls={k: len(v) for k, v in self.parts.times.items()}), x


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
    ap.add_argument("--cpu-assets", default=os.path.join(HERE, "../../model/cpu"))
    ap.add_argument("--norm", default=os.path.join(TD, "norm_stats.txt"))
    ap.add_argument("--top", default=os.path.join(TD, "sample_0_top.png"))
    ap.add_argument("--wrist", default=os.path.join(TD, "sample_0_wrist.png"))
    ap.add_argument("--state", default=os.path.join(TD, "sample_0_state.txt"))
    ap.add_argument("--prompt", default="Pick up the cube and place it in the box.")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", default=os.path.join(TD, "sample_0_noise.txt"),
                    help="initial noise, text 50x32 (same file as the C++ demo); empty string -> RandomState(--seed)")
    ap.add_argument("--out", default=os.path.join(HERE, "pybsnn_result.jpg"))
    ap.add_argument("--dump", help="write the 50x6 raw action chunk here")
    ap.add_argument("--loops", type=int, default=1)
    a = ap.parse_args()

    pol = Policy(a.model_root, a.cpu_assets, a.norm)
    top, wrist = cv2.imread(a.top), cv2.imread(a.wrist)
    if top is None or wrist is None:
        raise FileNotFoundError(a.top + " / " + a.wrist)
    state = np.loadtxt(a.state, dtype=np.float32).reshape(-1)
    noise = (np.loadtxt(a.noise, dtype=np.float32).reshape(1, 50, 32) if a.noise
             else np.random.RandomState(a.seed).randn(1, 50, 32).astype(np.float32))
    rt, rw = top[:, :, ::-1], wrist[:, :, ::-1]
    res = []
    for _ in range(a.loops):
        act, t, _ = pol.predict(rt, rw, state, a.prompt, noise, a.steps)
        res.append(t)
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print("action chunk", act.shape, "(raw SO-100 joint targets), first 5 steps:")
    print(act[:5])
    t = res[-1]
    print("per-part PyBSNN inference median ms:", {k: round(v, 2) for k, v in t["per_part"].items()})
    print("calls per chunk:", t["calls"])
    print("preprocess %.1f ms, chunk (NPU + CPU glue + model loads) %.1f ms, of which PyBSNN calls %.1f ms, %d model loads %.1f ms" % (t["pre_ms"], t["chunk_ms"], t["npu_ms"], t["loads"], t["load_ms"]))
    if a.dump:
        np.savetxt(a.dump, act, fmt="%.5f")
    cv2.imwrite(a.out, draw(top, wrist, act, "SmolVLA C1200: 50-step action chunk (6 joints, per-joint scaled)"))
    print("result:", a.out)


if __name__ == "__main__":
    main()
