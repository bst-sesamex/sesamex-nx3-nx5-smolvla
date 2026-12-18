# SmolVLA · `smolvla-base-expert2-a1000`

Robotic policy · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `smolvla-base`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **22.646 ms** (rounds: 22.636, 22.646, 22.653 ms, 20 inferences per round) |
| Equivalent rate | **44.16 FPS** |
| Probe latency | 22.645 ms |
| NPU memory | 70.6 MiB (weights 35.9 MiB, internal 31.7 MiB, I/O 3.1 MiB) |
| Stability | 212 inferences in 5.02 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xcd201d08` |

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
| input `v6` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt7` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v7` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt8` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v8` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt9` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v9` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt10` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v10` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt11` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v11` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/smolvla-base-expert2-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert2.ModelGraph.bin` | 1,504 | `64123d0d1414e0534384c0014a6ae2ac74b57103e35ee448af98b8206a89cd5c` |
| `smolvla-base-expert2.ModelGraph.bin.txt` | 26,416 | `c4c7f15b663c8b2ed87ef609988a5bcd1c8082eb1f9edc2ee5452e1975cd99a2` |
| `smolvla-base-expert2.meta` | 10,525 | `e83c932ddde24013dd6c660691d347063d19f857cd62d19490d2846684cce7d1` |
| `smolvla-base-expert2.sdag.bin` | 228,096 | `c8284a8e7c1430599e4f8c3774bd78e032a080b96f9a2fa212e63bacac622d71` |
| `weights.bin` | 37,662,528 | `342bf141b16c1b8906414eab412151aaf3173fb0256c5d3b6b8d488acef65bdc` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
