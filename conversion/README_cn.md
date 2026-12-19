[English](./README.md) | 简体中文

# SmolVLA 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

## 步骤

1. **浮点模型**　`assets/` 随附原始视觉编码器及其他各段 ONNX。NX-3000-D008-M 的两个视觉编译输入需先生成。在装有 NumPy、ONNX 和 ONNX Runtime 的主机上，从仓库根目录执行以下命令。NX-5000-D016-M 跳过此步。

```bash
(
  set -e
  cd conversion
  for part in vision1 vision2; do
    base="assets/smolvla-base-${part}/smolvla-base-${part}"
    python3 scripts/split_f2_matmul_onnx.py --src "${base}.onnx" --dst "${base}_a1000_f2conv2.onnx"
  done
)
```

2. **校准数据**：校准数据集不随仓库提供，请按目标配置中 `input_data_set_path` 指定路径准备。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/a1000/smolvla-base-vision1-a1000/policy.yaml
bstnnx_run --config configs/a1000/smolvla-base-vision2-a1000/policy.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D008-M | `smolvla-base-vision1-a1000` | [configs/a1000/smolvla-base-vision1-a1000/policy.yaml](configs/a1000/smolvla-base-vision1-a1000/policy.yaml) | `./assets/smolvla-base-vision1/smolvla-base-vision1_a1000_f2conv2.onnx` | 由源文件生成 | `./calibration_npy/smolvla_vision1/patches` |
| NX-3000-D008-M | `smolvla-base-vision2-a1000` | [configs/a1000/smolvla-base-vision2-a1000/policy.yaml](configs/a1000/smolvla-base-vision2-a1000/policy.yaml) | `./assets/smolvla-base-vision2/smolvla-base-vision2_a1000_f2conv2.onnx` | 由源文件生成 | `./calibration_npy/smolvla_vision2/hid` |
| NX-3000-D008-M | `smolvla-base-prefix1-a1000` | [configs/a1000/smolvla-base-prefix1-a1000/policy.yaml](configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) | `./assets/smolvla-base-prefix1/smolvla-base-prefix1.onnx` | 是 | `./calibration_npy/smolvla_prefix1/xi` |
| NX-3000-D008-M | `smolvla-base-prefix2-a1000` | [configs/a1000/smolvla-base-prefix2-a1000/policy.yaml](configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) | `./assets/smolvla-base-prefix2/smolvla-base-prefix2.onnx` | 是 | `./calibration_npy/smolvla_prefix2/xi` |
| NX-3000-D008-M | `smolvla-base-prefix3-a1000` | [configs/a1000/smolvla-base-prefix3-a1000/policy.yaml](configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) | `./assets/smolvla-base-prefix3/smolvla-base-prefix3.onnx` | 是 | `./calibration_npy/smolvla_prefix3/xi` |
| NX-3000-D008-M | `smolvla-base-prefix4-a1000` | [configs/a1000/smolvla-base-prefix4-a1000/policy.yaml](configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) | `./assets/smolvla-base-prefix4/smolvla-base-prefix4.onnx` | 是 | `./calibration_npy/smolvla_prefix4/xi` |
| NX-3000-D008-M | `smolvla-base-prefix5-a1000` | [configs/a1000/smolvla-base-prefix5-a1000/policy.yaml](configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) | `./assets/smolvla-base-prefix5/smolvla-base-prefix5.onnx` | 是 | `./calibration_npy/smolvla_prefix5/xi` |
| NX-3000-D008-M | `smolvla-base-expert1-a1000` | [configs/a1000/smolvla-base-expert1-a1000/policy.yaml](configs/a1000/smolvla-base-expert1-a1000/policy.yaml) | `./assets/smolvla-base-expert1/smolvla-base-expert1.onnx` | 是 | `./calibration_npy/smolvla_expert1/x_t` |
| NX-3000-D008-M | `smolvla-base-expert2-a1000` | [configs/a1000/smolvla-base-expert2-a1000/policy.yaml](configs/a1000/smolvla-base-expert2-a1000/policy.yaml) | `./assets/smolvla-base-expert2/smolvla-base-expert2.onnx` | 是 | `./calibration_npy/smolvla_expert2/hid` |
| NX-3000-D008-M | `smolvla-base-expert3-a1000` | [configs/a1000/smolvla-base-expert3-a1000/policy.yaml](configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | `./assets/smolvla-base-expert3/smolvla-base-expert3.onnx` | 是 | `./calibration_npy/smolvla_expert3/hid` |
| NX-5000-D016-M | `smolvla-base-vision1-c1200` | [configs/c1200/smolvla-base-vision1-c1200/policy.yaml](configs/c1200/smolvla-base-vision1-c1200/policy.yaml) | `./assets/smolvla-base-vision1/smolvla-base-vision1.onnx` | 是 | `./calibration_npy/smolvla_vision1/patches` |
| NX-5000-D016-M | `smolvla-base-vision2-c1200` | [configs/c1200/smolvla-base-vision2-c1200/policy.yaml](configs/c1200/smolvla-base-vision2-c1200/policy.yaml) | `./assets/smolvla-base-vision2/smolvla-base-vision2.onnx` | 是 | `./calibration_npy/smolvla_vision2/hid` |
| NX-5000-D016-M | `smolvla-base-prefix1-c1200` | [configs/c1200/smolvla-base-prefix1-c1200/policy.yaml](configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) | `./assets/smolvla-base-prefix1/smolvla-base-prefix1.onnx` | 是 | `./calibration_npy/smolvla_prefix1/xi` |
| NX-5000-D016-M | `smolvla-base-prefix2-c1200` | [configs/c1200/smolvla-base-prefix2-c1200/policy.yaml](configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) | `./assets/smolvla-base-prefix2/smolvla-base-prefix2.onnx` | 是 | `./calibration_npy/smolvla_prefix2/xi` |
| NX-5000-D016-M | `smolvla-base-prefix3-c1200` | [configs/c1200/smolvla-base-prefix3-c1200/policy.yaml](configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) | `./assets/smolvla-base-prefix3/smolvla-base-prefix3.onnx` | 是 | `./calibration_npy/smolvla_prefix3/xi` |
| NX-5000-D016-M | `smolvla-base-prefix4-c1200` | [configs/c1200/smolvla-base-prefix4-c1200/policy.yaml](configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) | `./assets/smolvla-base-prefix4/smolvla-base-prefix4.onnx` | 是 | `./calibration_npy/smolvla_prefix4/xi` |
| NX-5000-D016-M | `smolvla-base-prefix5-c1200` | [configs/c1200/smolvla-base-prefix5-c1200/policy.yaml](configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) | `./assets/smolvla-base-prefix5/smolvla-base-prefix5.onnx` | 是 | `./calibration_npy/smolvla_prefix5/xi` |
| NX-5000-D016-M | `smolvla-base-expert1-c1200` | [configs/c1200/smolvla-base-expert1-c1200/policy.yaml](configs/c1200/smolvla-base-expert1-c1200/policy.yaml) | `./assets/smolvla-base-expert1/smolvla-base-expert1.onnx` | 是 | `./calibration_npy/smolvla_expert1/x_t` |
| NX-5000-D016-M | `smolvla-base-expert2-c1200` | [configs/c1200/smolvla-base-expert2-c1200/policy.yaml](configs/c1200/smolvla-base-expert2-c1200/policy.yaml) | `./assets/smolvla-base-expert2/smolvla-base-expert2.onnx` | 是 | `./calibration_npy/smolvla_expert2/hid` |
| NX-5000-D016-M | `smolvla-base-expert3-c1200` | [configs/c1200/smolvla-base-expert3-c1200/policy.yaml](configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | `./assets/smolvla-base-expert3/smolvla-base-expert3.onnx` | 是 | `./calibration_npy/smolvla_expert3/hid` |
