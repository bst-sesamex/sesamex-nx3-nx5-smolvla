# SmolVLA · `smolvla-base-prefix2-c1200`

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
| Latency (median) | **59.481 ms** (rounds: 59.481, 59.474, 59.486 ms, 20 inferences per round) |
| Equivalent rate | **16.81 FPS** |
| Probe latency | 59.656 ms |
| NPU memory | 183.9 MiB (weights 57.4 MiB, internal 121.1 MiB, I/O 5.4 MiB) |
| Stability | 83 inferences in 5.00 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0xa6be54df` |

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

Directory `model/c1200/smolvla-base-prefix2-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix2.ModelGraph.bin` | 1,400 | `934db1761b7ddd403b3c948d6c6cf5f12b4a71a9908db692e545618a3565e942` |
| `smolvla-base-prefix2.ModelGraph.bin.txt` | 24,498 | `0e14328fac417cc218e6a73074022feec470fd433caa5c018b21eeaba272117d` |
| `smolvla-base-prefix2.meta` | 8,811 | `02739be40e7bd6d4d478dcccc812f5d9c0e5dc1ac64c2638088716c3bbe37a2d` |
| `smolvla-base-prefix2.sdag.bin` | 135,680 | `8fa52c39bf95a43c592e0f509c39a09020ae4d28624070a15b0e2f493b06bc94` |
| `weights.bin` | 60,177,664 | `e28a80486b45df03afaa682282eefe515d1101bee809d4dfaccab99bd49a3d94` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
