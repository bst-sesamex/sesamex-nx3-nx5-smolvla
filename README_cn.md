[English](./README.md) | 简体中文
# SmolVLA
适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。
视觉-语言-动作（VLA）具身策略模型 SmolVLA（`lerobot/smolvla_base`），拆分为 10 个 NPU 子图（2 段视觉编码器 + 5 段 VLM Prefix + 3 段流匹配动作专家），提供 NX-3000-D008-M 与 NX-5000-D016-M 两套子图。模型由 BSTNNX 8.4.2 为这两个平台编译。NX-5000-D016-M 默认将腕部相机的第一段视觉编码放到 Mali-G78AE GPU 上，与 NPU 并行执行。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。
## 概述
- **任务**：视觉-语言-动作具身策略
- **论文 / 参考**：https://arxiv.org/abs/2506.01844
- **上游实现**：[huggingface/lerobot (SmolVLA)](https://github.com/huggingface/lerobot)
- **工具链**：BSTNNX 8.4.2 (`8.4.2-11e8eb58`)
- **板端运行时**：NX-3000-D008-M 为 libbsnnrt 1.6.1、bstnpu 0.4.5、PyBSNN 0.2.0+1.6.1；NX-5000-D016-M 为 libbsnnrt 1.6.0、bstnpu 0.3.0、PyBSNN 0.2.0+1.6.0，及系统镜像自带的 MNN 3.2.5 OpenCL（`/usr/lib/libMNN.so`）。PyBSNN 均为 CPython 3.10、AArch64。

训练代码不包含在本仓库中。
### 部署说明
- CPU 负责数据转换和调度，10 个 NPU 子图依次执行：`vision1` + `vision2`（2 路相机各 1 次）、`prefix1`..`prefix5`（1 次）、`expert1`..`expert3`（10 步流匹配去噪）。
- 两个平台的 Prefix 和 Expert 均保留矩阵乘法，优先使用 INT16，权重按通道量化。NX-3000-D008-M 的视觉编码器也保留矩阵乘法，前馈层按 1024 + 1024 + 1024 分块，Prefix 按 1024 + 1024 + 512 分块。NX-5000-D016-M 的视觉前馈投影拆分为卷积，并做 2 的幂次通道均衡，保证 INT8 激活精度。详见 [conversion/README_cn.md](./conversion/README_cn.md)。
- NX-5000-D016-M 默认参数 `--gpu-vision auto`（即 `vision1:1`）把腕部相机的 `vision1` 以 FP16 MNN 图放到 GPU 上执行（`model/c1200/smolvla-base-vision1-gpu`、`runtime/python/smolvla_gpu.py`、`runtime/cpp/src/gpu_part.h`），与 NPU 上顶部相机的 `vision1`、`vision2` 重叠，每个动作块为 38 次 NPU 调用加 1 次 GPU 调用。`--gpu-vision none` 时 39 次调用全部在 NPU 上。NX-3000-D008-M 只使用 NPU。
- 每个进程只初始化一次 10 个子图。视觉与 Prefix 共享设备权重内存，调用之间切换权重；3 段 Expert 各自独占权重。
## 支持的模型
| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (组/秒) | NX-5000-D016-M (组/秒) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | 具身/运控策略 | 1x768x32x32 | 10 | 0.59 | 1.13 |

每组按 10 个子图各执行一次折算。双相机、10 步去噪的完整动作块需要 39 次子图调用。
### 双相机端到端性能（E2E）
使用原生后端，双相机输入，去噪 10 步。每个动作块包含 50 步，每步输出 6 个关节目标。每秒动作块数表示策略更新速度，机械臂控制频率由执行端决定。
| 平台 | 首块耗时 | 稳态耗时（秒/块） | 吞吐量（块/秒） | 稳态模型加载次数/块 |
|---|---:|---:|---:|---:|
| NX-3000-D008-M | 6.25 秒 | 3.775 | 0.265 | 0 |
| NX-5000-D016-M | 2.84 秒 | 1.764 | 0.567 | 0 |
| NX-5000-D016-M，`--gpu-vision none` | 2.69 秒 | 2.001 | 0.500 | 0 |

两个平台都常驻全部 10 个子图。首块包含加载子图的时间：NX-3000-D008-M 为 2.32 秒；NX-5000-D016-M 为 1.09 秒（含打开 GPU 图，不用 GPU 时为 0.68 秒）。NX-5000-D016-M 克隆后首次运行还会花约 20 秒调优 OpenCL 内核，结果缓存在 `.cache/mnn`。稳态耗时为 9 个动作块的平均值，包含输入读取、权重切换、推理和动作反归一化。
## 精度
`lerobot/svla_so100_pickplace` · 37 组双相机输入，10 步去噪。MAE 按 6 个反归一化动作通道计算，余弦相似度按归一化动作块计算并取平均值，越接近 1 表示与 FP32 的动作方向越一致。
| 平台 | 对 FP32 的 MAE ↓ | 对 FP32 的余弦相似度 ↑ | 对实录动作的 MAE ↓ |
|-|-:|-:|-:|
| NX-3000-D008-M | 2.6973 | 0.97850 | 16.0953 |
| NX-5000-D016-M | 1.9815 | 0.98995 | 15.9254 |
| NX-5000-D016-M，`--gpu-vision none` | 2.3853 | 0.98451 | 15.9564 |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。
## 模型包
| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `smolvla-base` | `smolvla-base-vision1-a1000`, `smolvla-base-vision2-a1000`, `smolvla-base-prefix1-a1000`, `smolvla-base-prefix2-a1000`, `smolvla-base-prefix3-a1000`, `smolvla-base-prefix4-a1000`, `smolvla-base-prefix5-a1000`, `smolvla-base-expert1-a1000`, `smolvla-base-expert2-a1000`, `smolvla-base-expert3-a1000` | 829.1 MiB | [1](conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml) [2](conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml) [3](conversion/configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) [4](conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) [5](conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) [6](conversion/configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) [7](conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) [8](conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml) [9](conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml) [10](conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | [1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md) |
| NX-5000-D016-M | `smolvla-base` | `smolvla-base-vision1-c1200`, `smolvla-base-vision2-c1200`, `smolvla-base-prefix1-c1200`, `smolvla-base-prefix2-c1200`, `smolvla-base-prefix3-c1200`, `smolvla-base-prefix4-c1200`, `smolvla-base-prefix5-c1200`, `smolvla-base-expert1-c1200`, `smolvla-base-expert2-c1200`, `smolvla-base-expert3-c1200` | 783.5 MiB | [1](conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml) [2](conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml) [3](conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) [4](conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) [5](conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) [6](conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) [7](conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) [8](conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml) [9](conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml) [10](conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | [1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。NX-5000-D016-M 的 GPU 图 `smolvla-base-vision1-gpu`（83.9 MiB，列在 `manifest.yaml` 的 `gpu_parts` 下）由 FP32 ONNX 图转换得到，方法见 [conversion/README_cn.md](./conversion/README_cn.md)。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。
## 目录结构
```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp,python}/           # Python 与 C++ 示例、公共头文件
├── runtime/third_party/MNN-3.2.5/         # GPU 图所需的 MNN 公开头文件（Apache-2.0）
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
├── deps/                                  # 两个平台的 PyBSNN wheel
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```
## 快速开始
系统镜像已提供 libbsnnrt（NX-3000-D008-M 为 1.6.1，NX-5000-D016-M 为 1.6.0）；NX-5000-D016-M 镜像还提供 MNN 3.2.5（`/usr/lib/libMNN.so`，软件包 `bst-hanhai-coreip-net-dev`）。板端另需 Python 3.10、NumPy、OpenCV 和 PyYAML。原生后端、GPU 桥接和 C++ 示例还需 g++（支持 C++17）及 SDK 头文件 `/userdata/new_bsnn/include/bsnn.h`。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，使用 `deps/` 中随仓的 wheel。脚本按板型选择匹配的 wheel，先校验 SHA256，再离线安装。不便改动系统 Python 时，可加 `--target DIR` 安装到指定目录，之后设置 `PYTHONPATH=DIR`。
```bash
sh tools/install_pybsnn.sh
```
在目标板从仓库根目录执行。C++ 示例需要 CMake 和 OpenCV 开发文件。构建目录与启动脚本使用相同的芯片后缀。NX-3000-D008-M 上设 `CHIP=a1000`，NX-5000-D016-M 上设 `CHIP=c1200`。
```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/run.sh smolvla-base --chip "$CHIP"
OPENBLAS_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output native.json
```
Python 示例使用随仓的双相机图像和指令 “Pick up the cube and place it in the box.”，将 50×6 动作序列保存到 `runtime/python/actions.txt`，曲线图保存到 `output/smolvla.jpg`。在 NX-5000-D016-M 上，向任一 Python 或 C++ 命令追加 `--gpu-vision none` 即全部子图在 NPU 上运行。C++ 示例会构建 `runtime/cpp/build-$CHIP`，输出 `output/actions_cpp.txt` 和 `output/smolvla_cpp.jpg`。
```bash
(cd runtime/python && python3 pybsnn_demo.py --dump actions.txt)
CHIP=c1200  # a1000 on NX-3000-D008-M
sh runtime/cpp/run_demo.sh "$CHIP"
```
`test_data/prompt_policy.npz` 从 [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) 中提取并重新打包了 `prompt_ids.txt` 所需的 12 行 BF16 词向量及 FP32 状态投影权重、偏置，遵循 [Apache-2.0](./test_data/LICENSE-Apache-2.0.txt)。C++ 示例由它生成所需的 CPU 权重文件。如需导出完整 CPU 权重，在仓库根目录用同一版本的模型文件执行下列命令。Python 自定义指令还需补入匹配的 `tokenizer.json`，在 `runtime/python` 下追加 `--cpu-assets ../../model/cpu --prompt "…"`。
```bash
python3 conversion/scripts/prepare_cpu_assets.py model.safetensors model/cpu
```
自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。
## 许可
本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。
模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：
| 组件 | 来源 | 许可 |
|-|-|-|
| Model code and weights | [huggingface/lerobot (`lerobot/smolvla_base`)](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0 |
| MNN headers (`runtime/third_party/MNN-3.2.5`) | [alibaba/MNN](https://github.com/alibaba/MNN) | Apache-2.0 |
