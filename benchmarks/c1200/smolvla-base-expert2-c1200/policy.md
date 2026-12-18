# SmolVLA · `smolvla-base-expert2-c1200`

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
| Latency (median) | **20.228 ms** (rounds: 20.224, 20.239, 20.228 ms, 20 inferences per round) |
| Equivalent rate | **49.44 FPS** |
| Probe latency | 20.245 ms |
| NPU memory | 108.0 MiB (weights 73.1 MiB, internal 31.6 MiB, I/O 3.3 MiB) |
| Stability | 239 inferences in 5.02 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x247781ca` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `hid` | 1x1x50x720 | INT16 | DEFAULT | WHD |
| input `cosE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `sinE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `maskS` | 1x1x150x291 | INT8 | DEFAULT | DWH |
| input `maskC` | 1x1x150x241 | INT8 | DEFAULT | DWH |
| input `kt6` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v6` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt7` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v7` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt8` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v8` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt9` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v9` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt10` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v10` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt11` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v11` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/smolvla-base-expert2-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert2.ModelGraph.bin` | 1,492 | `c8cae80cb8f9b52bb23e45be24aff9c537df8a673526df753f30b63bbdc5cfea` |
| `smolvla-base-expert2.ModelGraph.bin.txt` | 26,455 | `0f9f21db8b6bd79fe893a94659d992b58c65c48621df599ca380815c859e141a` |
| `smolvla-base-expert2.meta` | 10,549 | `92d6d205220ce28606978a519d1b21985cc5a3965b66db750da5a6eb7c533fa2` |
| `smolvla-base-expert2.sdag.bin` | 158,464 | `94addb1d600f8a6507ebd12d3851ca396f1a5d751578d51007c6aad2678a3df1` |
| `weights.bin` | 76,682,880 | `5f2dba49278a3c054a448fdb73ecc687b15b5a64be29e7d02b52425b11510f15` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
