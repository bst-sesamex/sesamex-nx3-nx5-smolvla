# SmolVLA · `smolvla-base-prefix4-c1200`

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
| Latency (median) | **59.496 ms** (rounds: 59.488, 59.496, 59.542 ms, 20 inferences per round) |
| Equivalent rate | **16.81 FPS** |
| Probe latency | 59.646 ms |
| NPU memory | 183.9 MiB (weights 57.4 MiB, internal 121.1 MiB, I/O 5.4 MiB) |
| Stability | 83 inferences in 5.00 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x4af9a1ef` |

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

Directory `model/c1200/smolvla-base-prefix4-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix4.ModelGraph.bin` | 1,400 | `a5d00a3eef94c4602cd7537964e53d7a5267e22280daf764ceed52a0eed5a55e` |
| `smolvla-base-prefix4.ModelGraph.bin.txt` | 24,498 | `221771dcf134907b89769779e8b916793ebde72de07ea1290fac0aa964b64994` |
| `smolvla-base-prefix4.meta` | 8,812 | `f23844b992db9dd5b8a8c3a98857a512a7f00561a9e8aaea97544e1edc9ee655` |
| `smolvla-base-prefix4.sdag.bin` | 135,424 | `cca6d3b56d82845ec74017129fadf5992d2d41948c2108594a90e95c267e3115` |
| `weights.bin` | 60,177,664 | `0fab2d5054e0934cfbdad292565a04e8d499298e6d1b14cd48eb3b95ab5901ae` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
