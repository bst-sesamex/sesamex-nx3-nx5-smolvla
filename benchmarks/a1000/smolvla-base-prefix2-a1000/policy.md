# SmolVLA · `smolvla-base-prefix2-a1000`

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
| Latency (median) | **46.411 ms** (rounds: 46.321, 46.510, 46.411 ms, 20 inferences per round) |
| Equivalent rate | **21.55 FPS** |
| Probe latency | 46.291 ms |
| NPU memory | 110.5 MiB (weights 29.3 MiB, internal 76.2 MiB, I/O 5.0 MiB) |
| Stability | 105 inferences in 5.01 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xe2c69806` |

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

Directory `model/a1000/smolvla-base-prefix2-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix2.ModelGraph.bin` | 1,316 | `ce5163213a8fe08a573cdf2158952d80514f1ca18a294abc10ce16214cd6904c` |
| `smolvla-base-prefix2.ModelGraph.bin.txt` | 23,054 | `a2a49ad7cb77c6e508a782842c521df148569fa4763d4f3489aec1ce6ee6a894` |
| `smolvla-base-prefix2.meta` | 8,769 | `9e2e8ecb618d849f4869290587145e0510d85cf2344de379a118956e14a3b963` |
| `smolvla-base-prefix2.sdag.bin` | 191,232 | `5044e38a49b8073f1cc17b234ac44b700e011ce7c8ac4fbc804250e07738ccd8` |
| `weights.bin` | 30,716,416 | `68e02b9c596e77437b839eaa1ed8d2194a1aa072c47999ede13b0307700ea5ce` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
