English | [简体中文](./README_cn.md)

# SmolVLA Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

| Model | Packages | NX-3000-D008-M (ms / sets/s) | NX-5000-D016-M (ms / sets/s) |
|---|---:|---:|---:|
| `smolvla-base` | 10 | 1737.016 / 0.58 | 1153.517 / 0.87 |

One set counts each of the ten subgraphs once. For each subgraph, take the median of its `per_part` values across nine steady-state chunks. Sum the ten medians in milliseconds and divide 1000 by this sum to get sets/s.

### Two-camera end-to-end performance

Two cameras and ten denoising steps require 39 NPU calls per chunk. The first chunk is timed separately. Steady-state latency averages three passes over the three bundled samples, from reading images, state and initial noise to producing denormalized actions.

Run from the repository root on the board.

```bash
OPENBLAS_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output native.json
```

## Accuracy

`lerobot/svla_so100_pickplace` · 37 paired camera inputs and 10 denoising steps. MAE uses all six denormalized action channels. Cosine similarity is averaged over normalized action chunks. Values closer to 1 indicate closer alignment with FP32 actions.

| Platform | MAE vs FP32 ↓ | Cosine vs FP32 ↑ | MAE vs recorded actions ↓ |
|-|-:|-:|-:|
| NX-3000-D008-M | 2.8336 | 0.97694 | 15.7518 |
| NX-5000-D016-M | 2.7832 | 0.97861 | 15.5435 |

The [evaluation record](./results_heldout.json) lists the dataset revision, frame IDs and noise seeds. Prepare `DATA.npz` as described in the script. The evaluation uses the bundled prompt and 10 denoising steps.

Run from the repository root on the host.

```bash
python3 evaluator/eval_heldout.py export --npz DATA.npz --data heldout
python3 evaluator/eval_heldout.py float --data heldout --onnx conversion/assets --out eval_out
```

Copy `heldout/` to the repository root on the board and run the following command there.

```bash
python3 evaluator/eval_heldout.py board --data heldout --out eval_out
```

Copy `eval_out/board_norm.npy` back to `eval_out/` on the host and compare the results there.

```bash
python3 evaluator/eval_heldout.py compare --data heldout --out eval_out
```
