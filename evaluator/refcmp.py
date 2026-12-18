"""Reference consistency check of one SmolVLA part (on board): run the packaged input/ through PyBSNN and compare
every output with ref_output/ in raw quantised codes.

Usage: python3 refcmp.py <model_dir> <perf_test_config_dir>
  <model_dir>            ../model/c1200/smolvla-base-<part>-c1200
  <perf_test_config_dir> the 1500_UserlandStage/*.perf_test_config folder of that part (input/*.bin, ref_output/*.bin)
"""
import glob
import os
import sys

import numpy as np
from pybsnn import BSNNLite

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../runtime/python"))
from smolvla_bsnn import read_meta  # noqa: E402

_DT = {"INT8": np.int8, "INT16": np.int16, "UINT8": np.uint8}


def one(folder, dma_name):
    fs = sorted(glob.glob(os.path.join(folder, dma_name + "_*.bin"))) or sorted(glob.glob(os.path.join(folder, dma_name + "*.bin")))
    if not fs:
        raise FileNotFoundError("%s*.bin in %s" % (dma_name, folder))
    return fs[0]


def main():
    model_dir, cfg = sys.argv[1], sys.argv[2]
    _, tin, tout = read_meta(model_dir)
    ins = [np.fromfile(one(os.path.join(cfg, "input"), t["name"]), np.uint8) for t in tin]
    outs = BSNNLite(model_dir).inference(ins)
    if isinstance(outs, np.ndarray):
        outs = [outs]
    worst = 0
    for o, t in zip(outs, tout):
        ref = np.fromfile(one(os.path.join(cfg, "ref_output"), t["name"]), _DT[t["dtype"]]).astype(np.int64)
        codes = np.rint(np.asarray(o, np.float64).reshape(-1) / float(t["dequant_scale"][0])).astype(np.int64)
        # PyBSNN returns (H,W,D) order; ref_output is the .meta order (WHD = D,H,W planes, W fastest)
        W, H, D = t["Dim"]["size"][:3]
        if D > 1 and codes.size == W * H * D and ref.size == codes.size:
            codes = codes.reshape(H, W, D).transpose(2, 0, 1).reshape(-1)
        n = min(ref.size, codes.size)
        d = np.abs(codes[:n] - ref[:n])
        worst = max(worst, int(d.max()))
        print("%-10s %-5s elems ref %d board %d  max|diff| %d codes  mean %.5f  differing %d" % (
            t["tensor_name"], t["dtype"], ref.size, codes.size, int(d.max()), float(d.mean()), int((d > 0).sum())))
    print("RESULT max code diff over all outputs:", worst)


if __name__ == "__main__":
    main()
