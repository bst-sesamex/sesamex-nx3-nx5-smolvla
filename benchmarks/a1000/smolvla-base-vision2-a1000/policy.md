# SmolVLA · `smolvla-base-vision2-a1000`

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
| Latency (median) | **282.799 ms** (rounds: 282.801, 282.799, 282.788 ms, 8 inferences per round) |
| Equivalent rate | **3.54 FPS** |
| Probe latency | 283.192 ms |
| NPU memory | 665.8 MiB (weights 61.5 MiB, internal 602.7 MiB, I/O 1.6 MiB) |
| Stability | 18 inferences in 5.10 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xfff8a2ce` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `hid` | 1x1x1024x768 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/smolvla-base-vision2-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-vision2.ModelGraph.bin` | 1,040 | `0809c58a3b51ba3ef63a84cd457420955b14a77bbbd76a9287d1f2644fa453ff` |
| `smolvla-base-vision2.ModelGraph.bin.txt` | 18,542 | `3b6aa64d67d08feebda12f5aec4e47ee98821ed6d1377378b9e55d028f4116bc` |
| `smolvla-base-vision2.meta` | 1,563 | `8188199360537f8c2bee291c157981545ea28a673ad55682d7305d2cd9c9830c` |
| `smolvla-base-vision2.sdag.bin` | 154,368 | `19ebd0435b9fba11297b377f88bc689ef14b2060c3b207290102783c01301f4b` |
| `weights.bin` | 64,517,824 | `36d41e18e1e75653e2b347fc2e3cd0f8dc5eb6441192f87d069617d5a1257ce9` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
