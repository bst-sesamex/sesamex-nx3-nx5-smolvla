# SmolVLA · `smolvla-base-vision2-c1200`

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
| Latency (median) | **399.827 ms** (rounds: 399.795, 399.879, 399.827 ms, 3 inferences per round) |
| Equivalent rate | **2.50 FPS** |
| Probe latency | 399.714 ms |
| NPU memory | 230.8 MiB (weights 173.7 MiB, internal 55.5 MiB, I/O 1.6 MiB) |
| Stability | 13 inferences in 5.20 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0xe5d5090f` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `hid` | 1x1x1024x768 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/smolvla-base-vision2-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-vision2.ModelGraph.bin` | 1,328 | `466dd9419b46874307a25cb51d96d604e19da0595743d4f866d94bbb80af6283` |
| `smolvla-base-vision2.ModelGraph.bin.txt` | 23,828 | `9e9ca740d7af199c2c11eb05b7fb1e278c688780b1f28fd5af51cee16b0d2d16` |
| `smolvla-base-vision2.meta` | 1,561 | `bc4c98b43e80d7ad882194deb998edf69e6562d22aba84fdde993ada15bb70cc` |
| `smolvla-base-vision2.sdag.bin` | 264,960 | `d1f5737d08154287c30f920122be0f2d6b33f5e88d60e307600b308d7cfb0589` |
| `weights.bin` | 182,150,848 | `74a5708e87e0ce2718d2cf8735da14637318f9f216ce0e61b36d1afeceb67ff9` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
