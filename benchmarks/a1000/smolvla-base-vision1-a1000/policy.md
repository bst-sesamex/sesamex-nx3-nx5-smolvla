# SmolVLA · `smolvla-base-vision1-a1000`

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
| Latency (median) | **278.843 ms** (rounds: 278.842, 278.843, 278.850 ms, 8 inferences per round) |
| Equivalent rate | **3.59 FPS** |
| Probe latency | 278.888 ms |
| NPU memory | 653.1 MiB (weights 52.3 MiB, internal 598.5 MiB, I/O 2.2 MiB) |
| Stability | 18 inferences in 5.03 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xeaa01f42` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `patches` | 1x768x32x32 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/smolvla-base-vision1-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-vision1.ModelGraph.bin` | 1,008 | `c0c0f4092160387b5e08bd69a16bb33741eed318adb9b22ce4dbc7efcd93067c` |
| `smolvla-base-vision1.ModelGraph.bin.txt` | 17,967 | `3fcd1792e9c1f64869e4724ed20b3668589656912fcfcc66591b8a46dfe24e58` |
| `smolvla-base-vision1.meta` | 1,581 | `3fb8763173d94f95f727585b10524a063d539015b2be0569296a02a188fb009a` |
| `smolvla-base-vision1.sdag.bin` | 150,016 | `12c3c952f2b998c27950cec6275983f4688d643769586f7b50fe315a32977232` |
| `weights.bin` | 54,864,768 | `7517435a650df2930ab6105cdb1f088a7449756d141ebe7f61114dbbfe526548` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
