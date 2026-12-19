English | [简体中文](./README_cn.md)

# SmolVLA Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

One set counts each of the ten graphs once. A full two-camera action chunk takes 39 graph calls. The rate applies to this unit of work. Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. The equivalent rate is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / sets/s) | NX-5000-D016-M (ms / sets/s) |
|---|---:|---:|---:|
| `smolvla-base` | 10 | 855.926 / 1.17 ([1](../benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](../benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](../benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](../benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](../benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](../benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](../benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](../benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](../benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](../benchmarks/a1000/smolvla-base-expert3-a1000/policy.md)) | 1152.279 / 0.87 ([1](../benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](../benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](../benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](../benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](../benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](../benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](../benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](../benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](../benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](../benchmarks/c1200/smolvla-base-expert3-c1200/policy.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/benchmark.sh smolvla-base --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | sample_0 / 12-frame subset | Action cosine vs GT / FP32 | 1.000 | 0.9896 (MAE 7.97° vs GT) | 0.9866 (MAE 8.09° vs GT; 0.989 vs FP32) |

Inspect the evaluation options from the repository root. Prepare the held-out data described in the script. Use the host for float references and scoring, and the board for PyBSNN inference.

```bash
python3 evaluator/eval_heldout.py --help
```

Use identical inputs for `float` and `board`. Copy the board outputs to the same host results directory before running `compare`.
