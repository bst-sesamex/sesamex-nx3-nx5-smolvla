# SmolVLA · `smolvla-base-expert1-c1200`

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
| Latency (median) | **20.701 ms** (rounds: 20.693, 20.701, 20.707 ms, 20 inferences per round) |
| Equivalent rate | **48.31 FPS** |
| Probe latency | 20.678 ms |
| NPU memory | 111.8 MiB (weights 76.6 MiB, internal 32.0 MiB, I/O 3.2 MiB) |
| Stability | 234 inferences in 5.01 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x8faa9dd1` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `x_t` | 1x1x50x32 | INT16 | DEFAULT | WHD |
| input `temb` | 1x1x1x720 | INT16 | DEFAULT | WHD |
| input `cosE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `sinE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `maskS` | 1x1x150x291 | INT8 | DEFAULT | DWH |
| input `maskC` | 1x1x150x241 | INT8 | DEFAULT | DWH |
| input `kt0` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v0` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt1` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v1` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt2` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v2` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt3` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v3` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt4` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v4` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt5` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v5` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/smolvla-base-expert1-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert1.ModelGraph.bin` | 1,556 | `4cf7578b8a0db8cbe33428a9fc811460272bd28489a5a905ad769527d89647c7` |
| `smolvla-base-expert1.ModelGraph.bin.txt` | 27,614 | `4d441376726524a68b2c778739a27fc9bb450584b4d290d6742e36729a7af7b3` |
| `smolvla-base-expert1.meta` | 11,109 | `9abb6dee23920c86cea7a2cebacb89856532d4cda2e04ff5c44b4d12b4ba6d11` |
| `smolvla-base-expert1.sdag.bin` | 163,584 | `fd355c348dfdd82c9cde3fa8e27231bd09a9a7156d2f5008b435acc0c4fe4531` |
| `weights.bin` | 80,323,200 | `650dee682a42ac540fdee028706b53e672bf2e746e979c802bfcd06e342253a1` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
