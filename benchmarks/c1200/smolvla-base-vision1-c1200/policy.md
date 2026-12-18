# SmolVLA · `smolvla-base-vision1-c1200`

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
| Latency (median) | **397.039 ms** (rounds: 397.047, 396.999, 397.039 ms, 3 inferences per round) |
| Equivalent rate | **2.52 FPS** |
| Probe latency | 397.033 ms |
| NPU memory | 220.8 MiB (weights 164.5 MiB, internal 54.0 MiB, I/O 2.2 MiB) |
| Stability | 13 inferences in 5.16 s, 0 failures |
| `smolvla-base` (each package once) | **1152.279 ms / 0.87 FPS** |
| Model UID | `0x04aa1a45` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `patches` | 1x768x32x32 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/smolvla-base-vision1-c1200/`, compiled from [`conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml`](../../../conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-vision1.ModelGraph.bin` | 1,296 | `cea1f876351ac63bf2f158c073c389ed8a6146ccbc4579c4ea286280550204d1` |
| `smolvla-base-vision1.ModelGraph.bin.txt` | 23,252 | `2596aef3f780b1372a218e391e65754698d066f4009b3fc6d3ada70b37d9d417` |
| `smolvla-base-vision1.meta` | 1,577 | `ddc09631aeaa721c9a96fd7296c6e5b29722a874732d5c94b7e1f679ada1bf95` |
| `smolvla-base-vision1.sdag.bin` | 260,608 | `f36c0807f9774e4d0c62f1544da6c81f2839f5618e6bc0284efdde26105818b2` |
| `weights.bin` | 172,497,792 | `61d411b3b97009b4ad011b7d648608c4d434ed2121b5f964c4b72b78aab9deab` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/benchmark.sh smolvla-base --chip c1200
```
