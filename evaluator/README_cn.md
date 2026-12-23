[English](README.md) | 简体中文

# NX-3000-D008-M / NX-5000-D016-M 策略评测

## 端到端速度

在板端仓库根目录运行。脚本预热 1 次，再按顺序运行 3 个样例，共 3 轮。每次读取两张 PNG、状态和噪声，执行预处理、39 次子图调用（NX-3000-D008-M 全部在 NPU；NX-5000-D016-M 默认 38 次在 NPU，腕部相机的 `vision1` 在 GPU 上与 NPU 并行）和 CPU 计算，输出 50×6 动作。预热块加载 10 个子图（NX-5000-D016-M 还打开 GPU 图），单独报告，计时不含绘图和写文件。脚本检查动作形状、有限值、重复输入一致性，以及原生后端预热块加载 10 次、之后不再加载。

```bash
mkdir -p output
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output output/native.json
# NX-5000-D016-M：全部子图在 NPU 上
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --gpu-vision none --output output/native_npu.json
```

## 动作精度

[评测结果](results_heldout.json)使用 [SO-100 Pick & Place](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) 的 37 段独立录像，每段取一帧和连续 50 步实录动作。校准和评测的录像不重叠。浮点模型和板端使用相同的双摄画面、提示词、状态和初始噪声。MAE 为反归一化后的六通道平均绝对误差。归一化余弦相似度对每组 50×6 动作展平计算后取均值。

复测时自备 samples.npz。字段为帧号 n、录像编号 episode、RGB 图像 top 和 wrist（uint8）、原始状态 state [N,6]、实录动作 gt [N,50,6] 和初始噪声 noise [N,50,32]。所有命令都在仓库根目录运行。

主机需安装 NumPy、OpenCV 和 ONNX Runtime。

```bash
python3 evaluator/eval_heldout.py export --npz samples.npz --data held
python3 evaluator/eval_heldout.py float --data held --onnx conversion/assets --out output
```

把 held 目录复制到板端仓库根目录后运行

```bash
python3 evaluator/eval_heldout.py board --data held --out output
```
`board` 默认使用 `--gpu-vision auto`：NX-5000-D016-M 为 `vision1:1`，NX-3000-D008-M 为 `none`。NX-5000-D016-M 仅 NPU 的一行来自 `--gpu-vision none`。

将板端 output/board_norm.npy 复制到主机 output 目录后运行

```bash
python3 evaluator/eval_heldout.py compare --data held --out output
```

## 单段输出校验

安装随仓 PyBSNN 后，将编译产物中某个 .perf_test_config 目录完整复制到板端并重命名为 check。在仓库根目录运行以下命令，逐个张量比较原始量化值。默认要求完全一致。

```bash
python3 evaluator/refcmp.py check/model check
```
