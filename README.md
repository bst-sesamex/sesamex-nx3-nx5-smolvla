English | [简体中文](./README_cn.md)

# SmolVLA

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

Vision-Language-Action (VLA) policy SmolVLA (`lerobot/smolvla_base`) partitioned into 10 NPU parts (2 vision + 5 VLM prefix + 3 flow-matching action expert) for both NX-3000-D008-M and NX-5000-D016-M. Models are compiled with BSTNNX 8.3.1 for both platforms. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Vision-Language-Action policy
- **Paper / Reference**: https://arxiv.org/abs/2506.01844
- **Upstream**: [huggingface/lerobot (SmolVLA)](https://github.com/huggingface/lerobot)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0

Training code is not part of this repository.

### Deployment notes

- 10 NPU subgraphs executed sequentially with CPU data conversion and scheduling (`runtime/python/smolvla_bsnn.py`, `runtime/cpp/`): `vision1` + `vision2` (x2 cameras), `prefix1`..`prefix5` (x1), `expert1`..`expert3` (x10 denoising steps).
- On NX-3000-D008-M (928 MiB CMA), `vision1` and `vision2` use equivalent 4D tiled 1×1 convolutions (`conversion/scripts/split_f2_matmul_onnx.py`). The C++ runtime in `runtime/cpp/` automatically loads the model in stages, with peak CMA usage of at most 0.65 GB.

## Supported models

| Model | Task | Input | Parts | NX-3000-D008-M (sets/s) | NX-5000-D016-M (sets/s) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | Robotic policy | 1x768x32x32 | 10 | 1.17 ([1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) + [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) + [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) + [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) + [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) + [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) + [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) + [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) + [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) + [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md)) | 0.87 ([1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) + [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) + [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) + [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) + [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) + [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) + [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) + [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) + [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) + [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md)) |

The table counts each of the ten packages once. Generating one action chunk with two cameras and ten denoising steps requires 39 calls. The table does not time an action chunk.

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. The equivalent rate is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | sample_0 / 12-frame subset | Action cosine vs GT / FP32 | 1.000 | 0.9896 (MAE 7.97° vs GT) | 0.9866 (MAE 8.09° vs GT; 0.989 vs FP32) |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).

## Model packages

| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `smolvla-base` | `smolvla-base-vision1-a1000`, `smolvla-base-vision2-a1000`, `smolvla-base-prefix1-a1000`, `smolvla-base-prefix2-a1000`, `smolvla-base-prefix3-a1000`, `smolvla-base-prefix4-a1000`, `smolvla-base-prefix5-a1000`, `smolvla-base-expert1-a1000`, `smolvla-base-expert2-a1000`, `smolvla-base-expert3-a1000` | 360.0 MiB | [1](conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml) [2](conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml) [3](conversion/configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) [4](conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) [5](conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) [6](conversion/configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) [7](conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) [8](conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml) [9](conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml) [10](conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | [1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md) |
| NX-5000-D016-M | `smolvla-base` | `smolvla-base-vision1-c1200`, `smolvla-base-vision2-c1200`, `smolvla-base-prefix1-c1200`, `smolvla-base-prefix2-c1200`, `smolvla-base-prefix3-c1200`, `smolvla-base-prefix4-c1200`, `smolvla-base-prefix5-c1200`, `smolvla-base-expert1-c1200`, `smolvla-base-expert2-c1200`, `smolvla-base-expert3-c1200` | 826.1 MiB | [1](conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml) [2](conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml) [3](conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) [4](conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) [5](conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) [6](conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) [7](conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) [8](conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml) [9](conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml) [10](conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | [1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp*,python}/          # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

Start at the repository root on the board. The C++ demo requires CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc. The build directory uses the chip suffix expected by the launcher. Use `CHIP=a1000` on NX-3000-D008-M or `CHIP=c1200` on NX-5000-D016-M.

```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D008-M where supported)
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/run.sh smolvla-base --chip "$CHIP"
sh tools/benchmark.sh smolvla-base --chip "$CHIP"

```

The commands above exercise each NPU package. A complete policy run also needs matching `embed_tokens_bf16.bin`, `state_proj_w.bin` and `state_proj_b.bin` under `model/cpu/`. Python also needs `tokenizer.json`. These four files are not included. Skip the following examples until the matching files are available.

```bash
CHIP=c1200  # a1000 on NX-3000-D008-M
# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Model code and weights | [huggingface/lerobot (`lerobot/smolvla_base`)](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0 |
