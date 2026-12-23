"""Held-out evaluation of SmolVLA (smolvla_base) on NX-3000-D008-M / NX-5000-D016-M: float ONNX chain vs on-board chain vs data set ground truth.

Data set: lerobot/svla_so100_pickplace (SO-100, top + wrist 640x480, 6-DoF).
For a selected set, export an NPZ containing n (global frame IDs), top and wrist (RGB),
state, gt [N,50,6], episode, and noise [N,50,32] or [N,1,50,32]. Each row needs a
full action chunk unless valid is supplied. With no noise field, use every fourth row
starting at index 1 of the original data and seed the noise with 1000 + i.
Errors are in raw SO-100 units (the data set's joint values; gripper = channel 5).

  python3 eval_heldout.py export  --npz DATA.npz --data HELDOUT_DIR        (host / server, writes PNG frames)
  python3 eval_heldout.py float   --data HELDOUT_DIR --onnx ONNX_DIR --out OUT   (onnxruntime)
  python3 eval_heldout.py board   --data HELDOUT_DIR --out OUT                    (board, native BSNNRT)
  python3 eval_heldout.py compare --data HELDOUT_DIR --out OUT
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../runtime/python"))
import smolvla_glue as G  # noqa: E402

TD = os.path.join(HERE, "../test_data")


def export(a):
    import cv2
    d = np.load(a.npz, allow_pickle=False)
    ks = np.arange(len(d["n"]))
    if "noise" in d:
        noise = d["noise"].reshape(len(ks), 50, 32).astype(np.float32)
    else:
        ks = ks[1::4]
        noise = np.stack([np.random.RandomState(1000 + i).randn(50, 32).astype(np.float32) for i in range(len(ks))])
    valid = d.get("valid", np.ones(len(d["n"]), dtype=bool))[ks]
    os.makedirs(os.path.join(a.data, "frames"), exist_ok=True)
    for camera in ("top", "wrist"):
        images = d[camera]
        for i, k in enumerate(ks):
            path = os.path.join(a.data, "frames", f"{i:03d}_{camera}.png")
            if not cv2.imwrite(path, images[k][:, :, ::-1]):
                raise OSError(f"Could not write {path}")
    np.savez(os.path.join(a.data, "heldout.npz"), n=d["n"][ks], state=d["state"][ks], gt=d["gt"][ks],
             valid=valid, episode=d["episode"][ks], noise=noise)
    print(len(ks), "frames,", int(valid.sum()), "with a full 50-step GT chunk")


def frames(a, h, i):
    import cv2
    t = cv2.imread(os.path.join(a.data, "frames/%03d_top.png" % i))
    w = cv2.imread(os.path.join(a.data, "frames/%03d_wrist.png" % i))
    return t[:, :, ::-1], w[:, :, ::-1]


def common(a):
    from pybsnn_demo import bundled_prompt, load_norm
    h = np.load(os.path.join(a.data, "heldout.npz"))
    ns = load_norm(os.path.join(TD, "norm_stats.txt"))
    return h, ns, *bundled_prompt()


def run_all(a, run, tag, begin=None, vision=None):
    h, ns, ids, mask, tables = common(a)
    cfg, _ = G.pipeline()
    N = len(h["n"]) if a.limit <= 0 else min(a.limit, len(h["n"]))
    frames_sel = [int(x) for x in a.frames.split(",")] if a.frames else list(range(N))
    out, ts = [], []
    for i in frames_sel:
        one = os.path.join(a.out, "%s_frame%03d.npy" % (tag, i))
        if a.frames and os.path.exists(one):
            continue
        t, w = frames(a, h, i)
        imgs = [G.preprocess_image(t), G.preprocess_image(w), np.full((1, 3, 512, 512), -1, np.float32)]
        st = (h["state"][i] - ns["state_mean"]) / (ns["state_std"] + 1e-8)
        t0 = time.perf_counter()
        if begin is not None:
            begin()
        x = G.sample_actions(run, cfg, imgs, [True, True, False], ids, mask, st, h["noise"][i][None], tables,
                             vision=vision)
        ts.append(1e3 * (time.perf_counter() - t0))
        out.append(x[0])
        os.makedirs(a.out, exist_ok=True)
        if a.frames:  # per-frame result (parallel / resumable runs)
            np.save(one, x[0])
        if i % 10 == 0 or a.frames:
            print(tag, i, "%.0f ms" % ts[-1], flush=True)
    if a.frames:
        return
    np.save(os.path.join(a.out, tag + "_norm.npy"), np.stack(out))
    print(tag, "median chunk time (incl. CPU glue) %.1f ms" % float(np.median(ts)))


def run_float(a):
    """float ONNX chain; with --quant ROOT every part uses ROOT/out_<part>/300_QuantizationStage/quant_model.onnx
    (bstnnx fake-quant model, needs that folder's bstnnx_cpp2py_export*.so custom-op library)"""
    import glob
    import onnxruntime as ort
    _, io = G.pipeline()
    sess = {}
    for n in io:
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.log_severity_level = 3
        f = os.path.join(a.onnx, n + ".onnx")
        if not os.path.exists(f):  # delivery layout: conversion/assets/smolvla-base-<part>/smolvla-base-<part>.onnx
            v = "smolvla-base-" + n.split("_", 1)[1]
            f = os.path.join(a.onnx, v, v + ".onnx")
        if a.quant and (not a.quant_parts or any(k in n for k in a.quant_parts.split(","))):
            qd = os.path.join(a.quant, "out_" + n, "300_QuantizationStage")
            f = os.path.join(qd, "quant_model.onnx")
            so.register_custom_ops_library(glob.glob(os.path.join(qd, "bstnnx_cpp2py_export*.so"))[0])
        sess[n] = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
    names = {n: [i.name for i in s.get_inputs()] for n, s in sess.items()}

    def run(n, feeds):
        o = sess[n].run(None, {k: np.ascontiguousarray(feeds[k]) for k in names[n]})
        return dict(zip([x.name for x in sess[n].get_outputs()], o))

    run_all(a, run, a.tag or ("fakequant" if a.quant else "float"))


def run_board(a):
    from smolvla_native import NativeParts
    from smolvla_gpu import GpuVision, parse, resolve
    _, io = G.pipeline()
    from pybsnn_demo import detect_chip
    chip = detect_chip()
    root = a.model_root or os.path.join(HERE, "../model", chip)
    spec = resolve(a.gpu_vision, chip)
    gpu = GpuVision(root, io, spec) if parse(spec) else None
    parts = NativeParts(root, io, chip)
    times = {}

    def run(name, inputs):
        output = parts.run(name, inputs)
        times.setdefault(name, []).append(parts.times[name][-1])
        return output

    def begin():
        parts.begin()
        if gpu:
            for k, v in gpu.times.items():
                times.setdefault(k + "_gpu", []).extend(v)
            gpu.begin()

    vision = None
    if gpu:
        def vision(specs, embs, valid):
            return gpu.run_vision(run, specs, embs, valid)
    try:
        run_all(a, run, "board", begin=begin, vision=vision)
        begin()
    finally:
        parts.close()
        if gpu:
            gpu.close()
    json.dump({k: float(np.median(v)) for k, v in times.items()},
              open(os.path.join(a.out, "board_part_ms.json"), "w"), indent=1)


def compare(a):
    h, ns, _, _, _ = common(a)
    f = np.load(os.path.join(a.out, a.ref + "_norm.npy"))
    b = np.load(os.path.join(a.out, a.test + "_norm.npy"))
    if f.shape != b.shape or not len(f) or not np.isfinite(f).all() or not np.isfinite(b).all():
        raise ValueError("Expected matching finite action arrays")
    n = len(f)
    raw = lambda x: x[:n, :, :6] * ns["action_std"] + ns["action_mean"]
    F, B = raw(f), raw(b)
    gt, valid = h["gt"][:n], h["valid"][:n].astype(bool)
    cos = [float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y)))
           for x, y in zip(f[:n, :, :6], b[:n, :, :6])]
    cos_raw = [float(np.dot(x.ravel(), y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(F, B)]
    r = dict(frames=n, gt_frames=int(valid.sum()), ref=a.ref, test=a.test,
             action_std_per_joint=gt[valid].std((0, 1)).round(2).tolist(),
             board_vs_float=dict(mean_abs=float(np.abs(F - B).mean()), max_abs=float(np.abs(F - B).max()),
                                 per_joint_mean_abs=np.abs(F - B).mean((0, 1)).round(4).tolist(),
                                 cosine_normalised_mean=float(np.mean(cos)), cosine_normalised_min=float(np.min(cos)),
                                 cosine_raw_mean=float(np.mean(cos_raw))),
             float_vs_gt=dict(mean_abs=float(np.abs(F[valid] - gt[valid]).mean()),
                              per_joint_mean_abs=np.abs(F[valid] - gt[valid]).mean((0, 1)).round(3).tolist()),
             board_vs_gt=dict(mean_abs=float(np.abs(B[valid] - gt[valid]).mean()),
                              per_joint_mean_abs=np.abs(B[valid] - gt[valid]).mean((0, 1)).round(3).tolist()),
             first_step_float_vs_gt=float(np.abs(F[valid][:, 0] - gt[valid][:, 0]).mean()),
             first_step_board_vs_gt=float(np.abs(B[valid][:, 0] - gt[valid][:, 0]).mean()))
    print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(a.out, "results_%s_vs_%s.json" % (a.test, a.ref)), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "float", "board", "compare"])
    ap.add_argument("--npz")
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx")
    ap.add_argument("--model-root", help="chip package directory (default: auto-detect board)")
    ap.add_argument("--gpu-vision", default="auto", help="board: vision graphs on the Mali GPU (c1200), none, or auto")
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--quant-parts", help="with --quant: only parts whose name contains one of these (comma list)")
    ap.add_argument("--frames", help="comma list of held-out indices; saves <tag>_frameNNN.npy per frame")
    ap.add_argument("--quant", help="compile root with out_<part>/300_QuantizationStage (fake-quant chain)")
    ap.add_argument("--tag", help="output name prefix (default float / fakequant)")
    ap.add_argument("--ref", default="float", help="compare: reference tag")
    ap.add_argument("--test", default="board", help="compare: tested tag")
    a = ap.parse_args()
    dict(export=export, float=run_float, board=run_board, compare=compare)[a.cmd](a)


if __name__ == "__main__":
    main()
