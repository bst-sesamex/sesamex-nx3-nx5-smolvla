[English](./README.md) | 简体中文

# SmolVLA

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

视觉-语言-动作（VLA）具身策略模型 SmolVLA（`lerobot/smolvla_base`），拆分为 10 个 NPU 子图（2 段视觉编码器 + 5 段 VLM Prefix + 3 段流匹配动作专家），提供 NX-3000-D008-M 与 NX-5000-D016-M 两套子图。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：视觉-语言-动作具身策略
- **论文 / 参考**：https://arxiv.org/abs/2506.01844
- **上游实现**：[huggingface/lerobot (SmolVLA)](https://github.com/huggingface/lerobot)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- CPU 负责数据转换和调度，10 个 NPU 子图依次执行：`vision1` + `vision2`（2 路相机各 1 次）、`prefix1`..`prefix5`（1 次）、`expert1`..`expert3`（10 步流匹配去噪）。
- NX-3000-D008-M（928 MiB CMA）上的 `vision1` 和 `vision2` 使用等价的四维分块 1×1 卷积（`conversion/scripts/split_f2_matmul_onnx.py`）。`runtime/cpp/` 自动按段加载模型，CMA 峰值不超过 0.65 GB。

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (组/秒) | NX-5000-D016-M (组/秒) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | 具身/运控策略 | 1x768x32x32 | 10 | 1.17 ([1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) + [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) + [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) + [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) + [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) + [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) + [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) + [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) + [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) + [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md)) | 0.87 ([1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) + [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) + [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) + [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) + [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) + [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) + [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) + [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) + [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) + [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md)) |

表中速度按 10 个包各执行一次换算。双相机、10 步去噪生成一个动作块需要 39 次调用，表中未测动作块生成时间。

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。每秒折算组数为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。 [测试方法](./evaluator/README_cn.md)

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | sample_0 / 12-frame subset | Action cosine vs GT / FP32 | 1.000 | 0.9896 (MAE 7.97° vs GT) | 0.9866 (MAE 8.09° vs GT; 0.989 vs FP32) |

评测方法见 [evaluator/README_cn.md](./evaluator/README_cn.md)。

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `smolvla-base` | `smolvla-base-vision1-a1000`, `smolvla-base-vision2-a1000`, `smolvla-base-prefix1-a1000`, `smolvla-base-prefix2-a1000`, `smolvla-base-prefix3-a1000`, `smolvla-base-prefix4-a1000`, `smolvla-base-prefix5-a1000`, `smolvla-base-expert1-a1000`, `smolvla-base-expert2-a1000`, `smolvla-base-expert3-a1000` | 360.0 MiB | [1](conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml) [2](conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml) [3](conversion/configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) [4](conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) [5](conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) [6](conversion/configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) [7](conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) [8](conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml) [9](conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml) [10](conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | [1](benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](benchmarks/a1000/smolvla-base-expert3-a1000/policy.md) |
| NX-5000-D016-M | `smolvla-base` | `smolvla-base-vision1-c1200`, `smolvla-base-vision2-c1200`, `smolvla-base-prefix1-c1200`, `smolvla-base-prefix2-c1200`, `smolvla-base-prefix3-c1200`, `smolvla-base-prefix4-c1200`, `smolvla-base-prefix5-c1200`, `smolvla-base-expert1-c1200`, `smolvla-base-expert2-c1200`, `smolvla-base-expert3-c1200` | 826.1 MiB | [1](conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml) [2](conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml) [3](conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) [4](conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) [5](conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) [6](conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) [7](conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) [8](conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml) [9](conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml) [10](conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | [1](benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](benchmarks/c1200/smolvla-base-expert3-c1200/policy.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 浮点资产与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp*,python}/          # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
└── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

在目标板从仓库根目录执行。C++ 示例需要 CMake、C++17 编译器及 OpenCV、libbsnnrt 和 libbsrpc 开发文件。构建目录与启动脚本使用相同的芯片后缀。NX-3000-D008-M 上设 `CHIP=a1000`，NX-5000-D016-M 上设 `CHIP=c1200`。

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/run.sh smolvla-base --chip "$CHIP"
sh tools/benchmark.sh smolvla-base --chip "$CHIP"

```

上面的命令逐包验证 NPU 执行。完整动作示例还需要在 `model/cpu/` 放置匹配的 `embed_tokens_bf16.bin`、`state_proj_w.bin`、`state_proj_b.bin`，Python 还需 `tokenizer.json`。本仓库未随附这四个文件，未取得配套文件时请跳过以下示例。

```bash
CHIP=c1200  # a1000 on NX-3000-D008-M
# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

自行编译模型请参考 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库中的代码与文档遵循 MIT 许可，见 [LICENSE](./LICENSE)。

模型衍生自以下第三方项目与数据集，使用和分发编译后的模型同样须遵守其对应许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| Model code and weights | [huggingface/lerobot (`lerobot/smolvla_base`)](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0 |
