"""Time two PNGs + state + fixed noise to a 50x6 action chunk on the bundled samples."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "test_data"
sys.path.insert(0, str(ROOT / "runtime/python"))
from pybsnn_demo import DEFAULT_PROMPT, Policy, detect_chip
from smolvla_glue import STEPS
from smolvla_gpu import DEFAULT as GPU_DEFAULT


EXPECTED_CALLS = {
    f"smolvla_{part}{i + 1}": calls
    for part, count, calls in (("vision", 2, 2), ("prefix", 5, 1), ("expert", 3, STEPS))
    for i in range(count)
}


def predict(policy, sample):
    start = time.perf_counter()
    prefix = str(DATA / f"sample_{sample}_")
    top, wrist = (cv2.imread(prefix + name + ".png") for name in ("top", "wrist"))
    if top is None or wrist is None:
        raise FileNotFoundError(f"Cannot read both cameras for sample {sample}")
    state = np.loadtxt(prefix + "state.txt", dtype=np.float32)
    noise = np.loadtxt(prefix + "noise.txt", dtype=np.float32).reshape(1, 50, 32)
    actions, timing, _ = policy.predict(top[:, :, ::-1], wrist[:, :, ::-1], state,
                                        DEFAULT_PROMPT, noise, STEPS)
    timing["e2e_ms"] = 1000 * (time.perf_counter() - start)
    timing["sample"] = sample
    if actions.shape != (50, 6) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    if timing["calls"] != EXPECTED_CALLS:
        raise RuntimeError("Unexpected number of NPU calls")
    return actions, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["native", "staged", "pybsnn"], default="native")
    parser.add_argument("--rounds", type=int, default=3, help="passes through samples 0, 1 and 2")
    parser.add_argument("--output", type=Path, help="save timings and unrounded actions as JSON")
    parser.add_argument("--gpu-vision", default=GPU_DEFAULT, help="vision graphs on the Mali GPU (c1200), none, or auto")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    cv2.setNumThreads(1)
    chip = detect_chip()
    rows, outputs = [], []
    with Policy(str(ROOT / "model" / chip), None, DATA / "norm_stats.txt", chip, backend=args.backend,
                gpu_vision=args.gpu_vision) as model:
        first, warmup = predict(model, 0)
        if warmup["loads"] != len(EXPECTED_CALLS):
            raise RuntimeError("Unexpected initial graph load count")
        for i in range(3 * args.rounds):
            actions, timing = predict(model, i % 3)
            if timing["loads"] != (0 if args.backend == "native" else len(EXPECTED_CALLS)):
                raise RuntimeError("Unexpected graph reload count")
            outputs.append(actions)
            rows.append(timing)
    if not np.array_equal(first, outputs[0]) or any(
            not np.array_equal(a, outputs[i % 3]) for i, a in enumerate(outputs)):
        raise RuntimeError("Outputs changed on repeated inputs")
    gt = np.stack([np.loadtxt(DATA / f"sample_{i}_gt_chunk.txt") for i in range(3)])
    mae = np.abs(np.stack(outputs[:3]) - gt).mean()
    seconds = sum(row["e2e_ms"] for row in rows) / (1000 * len(rows))
    print(f"First chunk {warmup['e2e_ms'] / 1000:.4f} s including "
          f"{warmup['load_ms'] / 1000:.4f} s loading {warmup['loads']} graphs")
    print(f"{chip} {args.backend}, GPU vision {model.gpu_vision}, {STEPS} steps, {len(rows)} measured chunks, "
          f"{seconds:.4f} s/chunk, {1 / seconds:.4f} chunks/s, GT MAE {mae:.5f}")
    if args.output:
        args.output.write_text(json.dumps(dict(chip=chip, backend=args.backend, gpu_vision=model.gpu_vision, steps=STEPS,
                                               warmup=warmup, timings=rows,
                                               actions=np.stack(outputs[:3]).tolist()), indent=2) + "\n")


if __name__ == "__main__":
    main()
