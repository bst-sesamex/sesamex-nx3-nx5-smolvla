"""Capture calibration tensors on NX-3000-D008-M or NX-5000-D016-M using paired RGB frames and SO-100 states."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime/python"))
from pybsnn_demo import DEFAULT_PROMPT, Policy, detect_chip  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="NPZ containing top, wrist and state")
    parser.add_argument("--out", type=Path, default=ROOT / "conversion/calibration_npy")
    args = parser.parse_args()
    with np.load(args.samples, allow_pickle=False) as data:
        top, wrist, states = data["top"], data["wrist"], data["state"]
    if (top.shape != wrist.shape or top.ndim != 4 or top.shape[3] != 3 or
            top.dtype != np.uint8 or wrist.dtype != np.uint8 or states.shape != (len(top), 6)
            or not np.isfinite(states).all()):
        parser.error("Expected two uint8 RGB arrays [N,H,W,3] and finite states [N,6]")
    chip = detect_chip()
    limits = {}
    for path in (ROOT / "conversion/configs" / chip).glob("*/policy.yaml"):
        config = yaml.safe_load(path.read_text())
        part = "smolvla_" + config["model_name"].split("-")[-1]
        limits[part] = (config["size_limit"], [t["name"] for t in config["inputs"]])
    if len(top) < max((n + 1) // 2 if "vision" in part else (n + 9) // 10 if "expert" in part else n
                      for part, (n, _) in limits.items()):
        parser.error("Too few samples for the configured calibration sizes")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    counts = Counter()
    with Policy(str(ROOT / "model" / chip), None, ROOT / "test_data/norm_stats.txt",
                chip=chip, backend="native", gpu_vision="none") as policy:
        run = policy.parts.run

        def capture(part, feeds):
            limit, names = limits[part]
            if counts[part] < limit:
                for name in names:
                    value = feeds[name]
                    if hasattr(value, "floats"):
                        value = value.floats()
                    array = np.ascontiguousarray(value, dtype=np.float32)
                    if not np.isfinite(array).all():
                        raise ValueError(f"Non-finite input for {part}/{name}")
                    folder = args.out / part / name
                    folder.mkdir(parents=True, exist_ok=True)
                    np.save(folder / f"{counts[part]:03d}.npy", array)
                counts[part] += 1
            return run(part, feeds)

        policy.parts.run = capture
        for i, state in enumerate(states):
            noise = np.random.RandomState(42 + i).randn(1, 50, 32).astype(np.float32)
            policy.predict(top[i], wrist[i], state, DEFAULT_PROMPT, noise, steps=10)
            if all(counts[k] == limits[k][0] for k in limits):
                print(dict(counts))
                return
    raise RuntimeError(f"Incomplete calibration set: {dict(counts)}")


if __name__ == "__main__":
    main()
