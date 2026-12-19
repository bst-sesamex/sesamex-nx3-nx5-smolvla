[English](./README.md) | 简体中文

# SmolVLA 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt `0.13.0` 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每组指 10 个子图各调用一次。完整双相机动作块需要 39 次子图调用。折算速率仅描述上述计算量。每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。每秒折算组数为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / 组/秒) | NX-5000-D016-M (ms / 组/秒) |
|---|---:|---:|---:|
| `smolvla-base` | 10 | 855.926 / 1.17 ([1](../benchmarks/a1000/smolvla-base-vision1-a1000/policy.md) [2](../benchmarks/a1000/smolvla-base-vision2-a1000/policy.md) [3](../benchmarks/a1000/smolvla-base-prefix1-a1000/policy.md) [4](../benchmarks/a1000/smolvla-base-prefix2-a1000/policy.md) [5](../benchmarks/a1000/smolvla-base-prefix3-a1000/policy.md) [6](../benchmarks/a1000/smolvla-base-prefix4-a1000/policy.md) [7](../benchmarks/a1000/smolvla-base-prefix5-a1000/policy.md) [8](../benchmarks/a1000/smolvla-base-expert1-a1000/policy.md) [9](../benchmarks/a1000/smolvla-base-expert2-a1000/policy.md) [10](../benchmarks/a1000/smolvla-base-expert3-a1000/policy.md)) | 1152.279 / 0.87 ([1](../benchmarks/c1200/smolvla-base-vision1-c1200/policy.md) [2](../benchmarks/c1200/smolvla-base-vision2-c1200/policy.md) [3](../benchmarks/c1200/smolvla-base-prefix1-c1200/policy.md) [4](../benchmarks/c1200/smolvla-base-prefix2-c1200/policy.md) [5](../benchmarks/c1200/smolvla-base-prefix3-c1200/policy.md) [6](../benchmarks/c1200/smolvla-base-prefix4-c1200/policy.md) [7](../benchmarks/c1200/smolvla-base-prefix5-c1200/policy.md) [8](../benchmarks/c1200/smolvla-base-expert1-c1200/policy.md) [9](../benchmarks/c1200/smolvla-base-expert2-c1200/policy.md) [10](../benchmarks/c1200/smolvla-base-expert3-c1200/policy.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" smolvla-base
sh tools/benchmark.sh smolvla-base --chip "$CHIP"
```

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `smolvla-base` | sample_0 / 12-frame subset | Action cosine vs GT / FP32 | 1.000 | 0.9896 (MAE 7.97° vs GT) | 0.9866 (MAE 8.09° vs GT; 0.989 vs FP32) |

从仓库根目录查看评测参数。请按脚本说明准备独立评测数据，浮点参考与计分在主机执行，PyBSNN 推理在板端执行。

```bash
python3 evaluator/eval_heldout.py --help
```

`float` 与 `board` 应使用相同的输入。将板端输出复制到主机的同一结果目录，再运行 `compare`。
