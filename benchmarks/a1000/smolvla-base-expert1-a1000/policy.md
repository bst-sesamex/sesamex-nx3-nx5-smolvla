# SmolVLA · `smolvla-base-expert1-a1000`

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
| Latency (median) | **22.964 ms** (rounds: 22.949, 22.964, 22.971 ms, 20 inferences per round) |
| Equivalent rate | **43.55 FPS** |
| Probe latency | 22.939 ms |
| NPU memory | 72.3 MiB (weights 37.4 MiB, internal 31.8 MiB, I/O 3.0 MiB) |
| Stability | 209 inferences in 5.02 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xd3e772f9` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `x_t` | 1x1x50x32 | INT8 | DEFAULT | WHD |
| input `temb` | 1x1x1x720 | INT8 | DEFAULT | WHD |
| input `cosE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `sinE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `maskS` | 1x1x150x291 | INT8 | DEFAULT | DWH |
| input `maskC` | 1x1x150x241 | INT8 | DEFAULT | DWH |
| input `kt0` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v0` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt1` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v1` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt2` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v2` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt3` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v3` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt4` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v4` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt5` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v5` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/smolvla-base-expert1-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert1.ModelGraph.bin` | 1,528 | `5dc48f5f39c5549f3344cec84f11cf671cf7e3d00d01055c3f993b76e8ef86a0` |
| `smolvla-base-expert1.ModelGraph.bin.txt` | 26,855 | `dcafa11c485a92121a418b0796fc208226f8be6bdf6283a26185a58f23e94e86` |
| `smolvla-base-expert1.meta` | 11,068 | `2dd0f5479aa3c39784a0f9b5841be1bdd7d53fa7a804ce0c3a19545729da4b73` |
| `smolvla-base-expert1.sdag.bin` | 230,400 | `7d5ebf4477d2ddc94d9bf9d2faaa0624352040e1849f4b586d86f29aa987ee26` |
| `weights.bin` | 39,260,928 | `f4f7ab8a84284762a22261826da9a078e8ccc8a0cb73434b38c8fc373c6c28a2` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
