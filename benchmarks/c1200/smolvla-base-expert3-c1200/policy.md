# SmolVLA · `smolvla-base-expert3-c1200`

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
| Latency (median) | **13.806 ms** (rounds: 13.812, 13.805, 13.806 ms, 50 inferences per round) |
| Equivalent rate | **72.43 FPS** |
| Probe latency | 13.796 ms |
| NPU memory | 72.9 MiB (weights 48.8 MiB, internal 21.5 MiB, I/O 2.6 MiB) |
| Stability | 350 inferences in 5.01 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x77d1bc83` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `hid` | 1x1x50x720 | INT16 | DEFAULT | WHD |
| input `cosE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `sinE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `maskS` | 1x1x150x291 | INT8 | DEFAULT | DWH |
| input `maskC` | 1x1x150x241 | INT8 | DEFAULT | DWH |
| input `kt12` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v12` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt13` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v13` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt14` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v14` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt15` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v15` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/smolvla-base-expert3-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert3.ModelGraph.bin` | 1,056 | `33b2be5363e6d83a5b59175730d23942a9f7f0fe952b08fb69ac804c881b1737` |
| `smolvla-base-expert3.ModelGraph.bin.txt` | 18,617 | `b11edb59782bc2f1c6d9114c3394894c5ff3655f58faf86c3c0cdeda760d54cf` |
| `smolvla-base-expert3.meta` | 8,285 | `453e2e82ed98eb793c624f255a2e45ea1a23e248f6009d9f554c4295014aaa71` |
| `smolvla-base-expert3.sdag.bin` | 110,080 | `c099772aae55e4003192d6074547769690514baf68bfb7e920db0a89b0ad6d91` |
| `weights.bin` | 51,182,464 | `9ee70822ec54e2b2caeb6b07ec2891f854c4dbe76d6ccb2e87e120a907b1a838` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
