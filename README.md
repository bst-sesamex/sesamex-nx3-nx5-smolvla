English | [简体中文](./README_cn.md)
# SmolVLA
Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.
Vision-Language-Action (VLA) policy SmolVLA (`lerobot/smolvla_base`) partitioned into 10 NPU parts (2 vision + 5 VLM prefix + 3 flow-matching action expert) for both NX-3000-D008-M and NX-5000-D016-M. Models are compiled with BSTNNX 8.4.2 for both platforms. On NX-5000-D016-M the first vision graph of the wrist camera runs on the Mali-G78AE GPU by default, in parallel with the NPU. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.
## Overview
- **Task**: Vision-Language-Action policy
- **Paper / Reference**: https://arxiv.org/abs/2506.01844
- **Upstream**: [huggingface/lerobot (SmolVLA)](https://github.com/huggingface/lerobot)
- **Toolchain**: BSTNNX 8.4.2 (`8.4.2-11e8eb58`)
- **Board runtime**: NX-3000-D008-M: libbsnnrt 1.6.1, bstnpu 0.4.5, PyBSNN 0.2.0+1.6.1. NX-5000-D016-M: libbsnnrt 1.6.0, bstnpu 0.3.0, PyBSNN 0.2.0+1.6.0, and MNN 3.2.5 with OpenCL from the system image (`/usr/lib/libMNN.so`). PyBSNN targets CPython 3.10 on AArch64.

Training code is not part of this repository.
### Deployment notes
- 10 NPU subgraphs executed sequentially with CPU data conversion and scheduling (`runtime/python/smolvla_native.py`, `runtime/cpp/`): `vision1` + `vision2` (x2 cameras), `prefix1`..`prefix5` (x1), `expert1`..`expert3` (x10 denoising steps).
- Prefix and Expert retain matrix multiplication on both platforms, with INT16 priority and per-channel weight quantization. On NX-3000-D008-M the vision encoder also retains matrix multiplication, with the feed-forward layers split into 1024 + 1024 + 1024 and the Prefix MLP into 1024 + 1024 + 512. On NX-5000-D016-M the vision feed-forward projections run as split convolutions, with per-channel power-of-two equalization to keep the INT8 activations accurate. See [conversion/README.md](./conversion/README.md).
- On NX-5000-D016-M the default `--gpu-vision auto` (`vision1:1`) runs `vision1` of the wrist camera as an FP16 MNN graph on the GPU (`model/c1200/smolvla-base-vision1-gpu`, `runtime/python/smolvla_gpu.py`, `runtime/cpp/src/gpu_part.h`). It overlaps with `vision1` and `vision2` of the top camera on the NPU, so one chunk takes 38 NPU calls and 1 GPU call. `--gpu-vision none` keeps all 39 calls on the NPU. NX-3000-D008-M uses the NPU only.
- All ten subgraphs are initialized once per process. Vision and Prefix share device weight memory and swap weights between calls. The three Expert stages keep their own weights.
## Supported models
| Model | Task | Input | Parts | NX-3000-D008-M (sets/s) | NX-5000-D016-M (sets/s) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | Robotic policy | 1x768x32x32 | 10 | 0.59 | 1.13 |

One set counts each of the ten subgraphs once. A full action chunk with two cameras and ten denoising steps takes 39 graph calls.
### Two-camera end-to-end performance (E2E)
The native runner uses two camera inputs and ten denoising steps. Each action chunk contains 50 steps with six joint targets per step. Chunks per second measure the policy update rate. The robot controller determines the execution rate.
| Platform | First chunk | Steady-state s/chunk | Chunks/s | Steady-state model loads/chunk |
|---|---:|---:|---:|---:|
| NX-3000-D008-M | 6.25 s | 3.775 | 0.265 | 0 |
| NX-5000-D016-M | 2.84 s | 1.764 | 0.567 | 0 |
| NX-5000-D016-M, `--gpu-vision none` | 2.69 s | 2.001 | 0.500 | 0 |

Both platforms keep all ten subgraphs resident. The first chunk includes loading them: 2.32 s on NX-3000-D008-M, 1.09 s on NX-5000-D016-M including the GPU graph (0.68 s without the GPU). On NX-5000-D016-M the first run after a checkout also tunes the OpenCL kernels for about 20 s and caches them in `.cache/mnn`. Steady-state latency averages nine chunks and includes input reads, weight swaps, inference and action denormalization.
## Accuracy
`lerobot/svla_so100_pickplace` · 37 paired camera inputs and 10 denoising steps. MAE uses all six denormalized action channels. Cosine similarity is averaged over normalized action chunks. Values closer to 1 indicate closer alignment with FP32 actions.
| Platform | MAE vs FP32 ↓ | Cosine vs FP32 ↑ | MAE vs recorded actions ↓ |
|-|-:|-:|-:|
| NX-3000-D008-M | 2.6973 | 0.97850 | 16.0953 |
| NX-5000-D016-M | 1.9815 | 0.98995 | 15.9254 |
| NX-5000-D016-M, `--gpu-vision none` | 2.3853 | 0.98451 | 15.9564 |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).
## Model packages
| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `smolvla-base` | `smolvla-base-vision1-a1000`, `smolvla-base-vision2-a1000`, `smolvla-base-prefix1-a1000`, `smolvla-base-prefix2-a1000`, `smolvla-base-prefix3-a1000`, `smolvla-base-prefix4-a1000`, `smolvla-base-prefix5-a1000`, `smolvla-base-expert1-a1000`, `smolvla-base-expert2-a1000`, `smolvla-base-expert3-a1000` | 829.1 MiB | [1](conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml) [2](conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml) [3](conversion/configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) [4](conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) [5](conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) [6](conversion/configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) [7](conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) [8](conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml) [9](conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml) [10](conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | [1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md) |
| NX-5000-D016-M | `smolvla-base` | `smolvla-base-vision1-c1200`, `smolvla-base-vision2-c1200`, `smolvla-base-prefix1-c1200`, `smolvla-base-prefix2-c1200`, `smolvla-base-prefix3-c1200`, `smolvla-base-prefix4-c1200`, `smolvla-base-prefix5-c1200`, `smolvla-base-expert1-c1200`, `smolvla-base-expert2-c1200`, `smolvla-base-expert3-c1200` | 783.5 MiB | [1](conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml) [2](conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml) [3](conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) [4](conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) [5](conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) [6](conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) [7](conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) [8](conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml) [9](conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml) [10](conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | [1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. The NX-5000-D016-M GPU graph `smolvla-base-vision1-gpu` (83.9 MiB, listed under `gpu_parts` in `manifest.yaml`) is converted from the FP32 ONNX graph as described in [conversion/README.md](./conversion/README.md). Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.
## Layout
```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp,python}/           # Python and C++ samples, shared headers
├── runtime/third_party/MNN-3.2.5/         # MNN public headers for the GPU graph (Apache-2.0)
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
├── deps/                                  # PyBSNN wheels for both platforms
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```
## Quick start
The system images provide libbsnnrt (1.6.1 on NX-3000-D008-M, 1.6.0 on NX-5000-D016-M). The NX-5000-D016-M image also provides MNN 3.2.5 (`/usr/lib/libMNN.so`, package `bst-hanhai-coreip-net-dev`). Python 3.10, NumPy, OpenCV and PyYAML are also required on the board. The native backend, the GPU bridge and the C++ demo require g++ with C++17 support and the SDK header `/userdata/new_bsnn/include/bsnn.h`.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, use the wheels bundled in `deps/`. The script picks the wheel for the board, checks its SHA256 and installs it offline. To leave the system Python untouched, add `--target DIR` and set `PYTHONPATH=DIR` afterwards.
```bash
sh tools/install_pybsnn.sh
```
Start at the repository root on the board. The C++ demo requires CMake and OpenCV development files. The build directory uses the chip suffix expected by the launcher. Use `CHIP=a1000` on NX-3000-D008-M or `CHIP=c1200` on NX-5000-D016-M.
```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D008-M)
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/run.sh smolvla-base --chip "$CHIP"
OPENBLAS_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output native.json
```
The Python demo uses the bundled camera images and the prompt “Pick up the cube and place it in the box.” It saves the 50×6 action sequence to `runtime/python/actions.txt` and the plot to `output/smolvla.jpg`. On NX-5000-D016-M, add `--gpu-vision none` to any Python or C++ command to run all graphs on the NPU. The C++ demo builds `runtime/cpp/build-$CHIP` and writes `output/actions_cpp.txt` and `output/smolvla_cpp.jpg`.
```bash
(cd runtime/python && python3 pybsnn_demo.py --dump actions.txt)
CHIP=c1200  # a1000 on NX-3000-D008-M
sh runtime/cpp/run_demo.sh "$CHIP"
```
`test_data/prompt_policy.npz` contains 12 BF16 token rows selected by `prompt_ids.txt` and the FP32 state projection weight and bias, extracted and repackaged from [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) under [Apache-2.0](./test_data/LICENSE-Apache-2.0.txt). The C++ demo derives its CPU weight files from it. To export full CPU weights from the same checkpoint, run the command below at the repository root. For a custom Python prompt, also put the matching `tokenizer.json` there and use `--cpu-assets ../../model/cpu --prompt "…"` from `runtime/python`.
```bash
python3 conversion/scripts/prepare_cpu_assets.py model.safetensors model/cpu
```
To compile the models yourself, see [conversion/README.md](./conversion/README.md).
## License
The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).
The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:
| Component | Source | License |
|-|-|-|
| Model code and weights | [huggingface/lerobot (`lerobot/smolvla_base`)](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0 |
| MNN headers (`runtime/third_party/MNN-3.2.5`) | [alibaba/MNN](https://github.com/alibaba/MNN) | Apache-2.0 |
