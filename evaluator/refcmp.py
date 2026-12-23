"""Compare raw PyBSNN outputs to a BSTNNX perf_test_config on NX-3000-D008-M or NX-5000-D016-M."""
import argparse
from pathlib import Path
import sys

import numpy as np
from pybsnn import BSNNLite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/python"))
from smolvla_bsnn import read_meta  # noqa: E402


def one(folder, name):
    exact = folder / (name + ".bin")
    if exact.is_file():
        return exact
    files = sorted(folder.glob(name + "_*.bin"))
    if len(files) != 1:
        raise ValueError(f"Expected one file for {name} in {folder}, found {len(files)}")
    return files[0]


def compact(data, tensor):
    size, pitch = (tensor["Dim"][k] for k in ("size", "pitch"))
    shape = tuple(reversed(size))
    if data.size == np.prod(size):
        return data.reshape(shape)
    padded = data.reshape(tuple(reversed(pitch)))
    return padded[tuple(slice(d) for d in shape)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-diff", type=int, default=0, help="allowed difference in quantized codes")
    args = parser.parse_args()
    _, inputs, outputs = read_meta(args.model_dir)
    buffers = [np.fromfile(one(args.config / "input", t["name"]), np.uint8) for t in inputs]
    model = BSNNLite(str(args.model_dir))
    try:
        predictions = model.inference(buffers, dequant=False)
        if isinstance(predictions, np.ndarray):
            predictions = [predictions]
        if len(predictions) != len(outputs) or not outputs:
            raise ValueError("Unexpected number of output tensors")
        worst = 0
        for out, t in zip(predictions, outputs):
            ref = np.fromfile(one(args.config / "ref_output", t["name"]), np.dtype(t["dtype"].lower()))
            diff = np.abs(compact(out, t).astype(np.int64) - compact(ref, t).astype(np.int64))
            worst = max(worst, int(diff.max()))
            print(t["tensor_name"], "max", diff.max(), "differing", np.count_nonzero(diff), "/", diff.size)
        print("Max code difference", worst)
        return int(worst > args.max_diff)
    finally:
        model.destroy()


if __name__ == "__main__":
    sys.exit(main())
