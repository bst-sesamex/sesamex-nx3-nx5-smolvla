[English](./README.md) | 简体中文

# SmolVLA 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt `0.13.0` 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

| 模型 | 包数 | NX-3000-D008-M (ms / 组/秒) | NX-5000-D016-M (ms / 组/秒) |
|---|---:|---:|---:|
| `smolvla-base` | 10 | 1737.016 / 0.58 | 1153.517 / 0.87 |

每组按 10 个子图各调用一次折算。取 9 个稳态动作块中每个子图的单次调用耗时中位数（`per_part`），求和得到每组耗时。组/秒 = 1000 ÷ 每组耗时（毫秒）。

### 双相机端到端性能

双相机输入、10 步去噪，共调用 NPU 39 次。首块单独计时，稳态取随仓 3 组样例各运行 3 次的平均值。计时从读取图像、状态和初始噪声开始，到输出反归一化动作结束。

在板端仓库根目录执行

```bash
OPENBLAS_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output native.json
```

## 精度

`lerobot/svla_so100_pickplace` · 37 组双相机输入，10 步去噪。MAE 按 6 个反归一化动作通道计算，余弦相似度按归一化动作块计算并取平均值，越接近 1 表示与 FP32 的动作方向越一致。

| 平台 | 对 FP32 的 MAE ↓ | 对 FP32 的余弦相似度 ↑ | 对实录动作的 MAE ↓ |
|-|-:|-:|-:|
| NX-3000-D008-M | 2.8336 | 0.97694 | 15.7518 |
| NX-5000-D016-M | 2.7832 | 0.97861 | 15.5435 |

[评测记录](./results_heldout.json) 列出数据版本、帧号和随机种子。按脚本说明准备双相机数据 `DATA.npz`，使用随仓指令和 10 步去噪。

在主机仓库根目录执行

```bash
python3 evaluator/eval_heldout.py export --npz DATA.npz --data heldout
python3 evaluator/eval_heldout.py float --data heldout --onnx conversion/assets --out eval_out
```

将 `heldout/` 复制到板端仓库根目录，在板端执行

```bash
python3 evaluator/eval_heldout.py board --data heldout --out eval_out
```

将板端的 `eval_out/board_norm.npy` 复制回主机的 `eval_out/`，在主机执行

```bash
python3 evaluator/eval_heldout.py compare --data heldout --out eval_out
```
