# SmolVLA · `smolvla-base-prefix3-c1200`

Robotic policy · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `smolvla-base`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **56.173 ms** (rounds: 56.176, 56.173, 56.145 ms, 20 inferences per round) |
| Equivalent rate | **17.80 FPS** |
| Probe latency | 56.202 ms |
| NPU memory | 170.7 MiB (weights 57.0 MiB, internal 108.3 MiB, I/O 5.4 MiB) |
| Stability | 88 inferences in 5.02 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x6b6857f3` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `xi` | 1x1x192x960 | INT16 | DEFAULT | WHD |
| input `xt` | 1x1x49x960 | INT16 | DEFAULT | WHD |
| input `cos` | 1x1x241x64 | INT8 | DEFAULT | DWH |
| input `sin` | 1x1x241x64 | INT8 | DEFAULT | DWH |
| input `bias` | 1x1x723x241 | INT8 | DEFAULT | DWH |
| input `cosT` | 1x1x64x241 | INT8 | DEFAULT | DWH |
| input `sinT` | 1x1x64x241 | INT8 | DEFAULT | DWH |
| outputs | 8 tensors | | | |

## Package

Directory `model/c1200/smolvla-base-prefix3-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix3.ModelGraph.bin` | 1,388 | `1118e5e39e60e626b75e5a53d85fe2673e97619c8fde3f881990ff52fdcfbdc0` |
| `smolvla-base-prefix3.ModelGraph.bin.txt` | 24,379 | `46e9258986d6199484ee912a545f8bfe1552dfe03e243b6adad406be160088eb` |
| `smolvla-base-prefix3.meta` | 8,794 | `7d45244726eacbd1f8a6314184eaf9f9dcf99694535f4c42ed19d15df7d86e8f` |
| `smolvla-base-prefix3.sdag.bin` | 136,704 | `5148ecce896ffee537d8c7f06875ce2beef5089523ea79d42a2c9ebf238ee00b` |
| `weights.bin` | 59,776,640 | `be32478474fc06ddc0090dec18c20e7d9b41d6ddbb5366b670b22c1c041979dd` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
