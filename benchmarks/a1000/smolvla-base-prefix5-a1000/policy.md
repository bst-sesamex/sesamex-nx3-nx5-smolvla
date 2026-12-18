# SmolVLA · `smolvla-base-prefix5-a1000`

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
| Latency (median) | **48.130 ms** (rounds: 48.289, 48.130, 48.130 ms, 20 inferences per round) |
| Equivalent rate | **20.78 FPS** |
| Probe latency | 48.120 ms |
| NPU memory | 116.1 MiB (weights 29.9 MiB, internal 81.4 MiB, I/O 4.8 MiB) |
| Stability | 102 inferences in 5.05 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xc762a5aa` |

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

Directory `model/a1000/smolvla-base-prefix5-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix5.ModelGraph.bin` | 1,460 | `a4cd117b8d41522ef8ddaee8029b6f5b148d23cffbbcaf8c8d5e115cd5749dce` |
| `smolvla-base-prefix5.ModelGraph.bin.txt` | 25,716 | `595ecd94632ed94355e8e1e665e0e27e6a36beda500b8b8825eba2a040269cd5` |
| `smolvla-base-prefix5.meta` | 8,760 | `e0a69e66a8e37aac2ae4092285fff9cb673ba32620d465fda241017df840bd3e` |
| `smolvla-base-prefix5.sdag.bin` | 205,568 | `4c02d96478d4589965af86fd4b9070ee09b3ba0c55dfad11d351904e9a0349e0` |
| `weights.bin` | 31,359,040 | `545336e069995406e4077a5e8c69cc31cd259f2104c897550184fbad2bec0150` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
