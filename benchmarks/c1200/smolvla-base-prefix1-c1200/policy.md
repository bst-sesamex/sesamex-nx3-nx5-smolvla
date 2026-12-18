# SmolVLA · `smolvla-base-prefix1-c1200`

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
| Latency (median) | **61.283 ms** (rounds: 61.283, 61.280, 61.292 ms, 20 inferences per round) |
| Equivalent rate | **16.32 FPS** |
| Probe latency | 61.535 ms |
| NPU memory | 198.9 MiB (weights 57.0 MiB, internal 136.5 MiB, I/O 5.4 MiB) |
| Stability | 81 inferences in 5.03 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x67c27625` |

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

Directory `model/c1200/smolvla-base-prefix1-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix1.ModelGraph.bin` | 1,420 | `9f04ea40251ec0eeee7f09112377fba9752218513b6aefd0eae7bb6139a47065` |
| `smolvla-base-prefix1.ModelGraph.bin.txt` | 24,959 | `4adf1bff54d481d3161af9fa886354cb06a9ad7e2c7597ebf283f4e6a53064fe` |
| `smolvla-base-prefix1.meta` | 8,805 | `f4155330f1d3e6e289716bc1510784c1a91fdaf63c5291af1a70983011387d6b` |
| `smolvla-base-prefix1.sdag.bin` | 139,264 | `2fa20796abbf04f75a4a80aaad0f2667694a0a6aa78281374e0ff9e05df7c03d` |
| `weights.bin` | 59,776,640 | `e60080b0fc830e3da299a17887baddab390877d777686c1e3bf8d0716f786f65` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
