# SmolVLA · `smolvla-base-prefix3-a1000`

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
| Latency (median) | **46.117 ms** (rounds: 46.111, 46.117, 46.127 ms, 20 inferences per round) |
| Equivalent rate | **21.68 FPS** |
| Probe latency | 46.066 ms |
| NPU memory | 111.8 MiB (weights 29.1 MiB, internal 77.6 MiB, I/O 5.1 MiB) |
| Stability | 106 inferences in 5.04 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0x752cad04` |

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

Directory `model/a1000/smolvla-base-prefix3-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-prefix3.ModelGraph.bin` | 1,340 | `71724f566fa9ce6ff0e4d1991ba399d7dc7a9e3d9bba23309836f963d07ab034` |
| `smolvla-base-prefix3.ModelGraph.bin.txt` | 23,503 | `bde6474a13164a1516433973b0af2451573e0cc1604b5bbf5214e8746f5871ff` |
| `smolvla-base-prefix3.meta` | 8,760 | `df400ada7a901b7837752887daa89aa678ea2cc14df30abcf84c934ce2e8333a` |
| `smolvla-base-prefix3.sdag.bin` | 192,768 | `eb98fb4cde0e3d1afa7315b73b05296a8991cb8ec12cb36c6796ef88cc91ca65` |
| `weights.bin` | 30,513,536 | `ac0227a58c3d1eaeb661aab9e79547121a4c6d5a601efaff033f9e64e6caa95d` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
