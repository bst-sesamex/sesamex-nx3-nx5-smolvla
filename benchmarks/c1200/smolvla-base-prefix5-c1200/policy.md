# SmolVLA · `smolvla-base-prefix5-c1200`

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
| Latency (median) | **64.245 ms** (rounds: 64.223, 64.247, 64.245 ms, 20 inferences per round) |
| Equivalent rate | **15.57 FPS** |
| Probe latency | 64.149 ms |
| NPU memory | 204.9 MiB (weights 58.6 MiB, internal 141.0 MiB, I/O 5.3 MiB) |
| Stability | 77 inferences in 5.01 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x360608fe` |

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

Directory `model/c1200/smolvla-base-prefix5-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix5.ModelGraph.bin` | 1,564 | `9270c5aa7541600e61f11f63ec57ee35a07917f4e9ad2157ec1b4b1f7e758ce8` |
| `smolvla-base-prefix5.ModelGraph.bin.txt` | 27,607 | `708eb035d8c7a4a29480ee4b2ff7387e0803201ad5b2a44435ea1c5b767a1ffc` |
| `smolvla-base-prefix5.meta` | 8,811 | `431070b87995376c284f5054a84eb069c51e37cbe563b2f401b7a9317a2114aa` |
| `smolvla-base-prefix5.sdag.bin` | 151,808 | `3fed95a9efcdac0168c3d23f099c05202ef5afd40e8933284a6c16cdb03a26e5` |
| `weights.bin` | 61,443,072 | `2b7bb143d70a1f0007f0e7f93b9042d847d8754291102e401be8e8695f5271e5` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
