# SmolVLA · `smolvla-base-expert3-a1000`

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
| Latency (median) | **15.813 ms** (rounds: 15.787, 15.813, 15.814 ms, 20 inferences per round) |
| Equivalent rate | **63.24 FPS** |
| Probe latency | 15.775 ms |
| NPU memory | 48.1 MiB (weights 24.0 MiB, internal 21.6 MiB, I/O 2.5 MiB) |
| Stability | 302 inferences in 5.01 s, 0 failures |
| `smolvla-base` (each package once) | **855.926 ms / 1.17 FPS** |
| Model UID | `0xcfcac3ce` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `hid` | 1x1x50x720 | INT16 | DEFAULT | WHD |
| input `cosE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `sinE` | 1x1x50x64 | INT8 | DEFAULT | DWH |
| input `maskS` | 1x1x150x291 | INT8 | DEFAULT | DWH |
| input `maskC` | 1x1x150x241 | INT8 | DEFAULT | DWH |
| input `kt12` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v12` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt13` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v13` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| input `kt14` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v14` | 1x5x241x64 | INT8 | DEFAULT | WHD |
| input `kt15` | 1x5x64x241 | INT16 | DEFAULT | WHD |
| input `v15` | 1x5x241x64 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/smolvla-base-expert3-a1000/`, compiled from [`conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml`](../../../conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `smolvla-base-expert3.ModelGraph.bin` | 1,060 | `8a5e36aadeb887f9ac5200dd8d03986b018e513ec31dfcf42df32122c712abea` |
| `smolvla-base-expert3.ModelGraph.bin.txt` | 18,453 | `1bf1e13b764d7e63579fd9770c44e040953ea5df46a2588336e9af988bf3fd8f` |
| `smolvla-base-expert3.meta` | 8,260 | `5281b12a64f830869c104981775570ebe63cac4b7ba5fd22b92cb6ebdf07e36f` |
| `smolvla-base-expert3.sdag.bin` | 156,416 | `0cdd471db5c7fa7289b5d032045d2e5646acf14304506be303a1f592967be78e` |
| `weights.bin` | 25,139,456 | `1c9f097e1b32ce211d21199a0cfaa7302ef1e02ad6bb07f37f205938328121ef` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/benchmark.sh smolvla-base --chip a1000
```
