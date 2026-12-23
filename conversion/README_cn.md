[English](README.md) | 简体中文
# 在 NX-3000-D008-M 和 NX-5000-D016-M 上部署 SmolVLA
运行示例可直接使用 [A1000 模型包](../model/a1000)（NX-3000-D008-M）和 [C1200 模型包](../model/c1200)（NX-5000-D016-M）。重新编译时使用 BSTNNX 8.4.2（编译器版本 `8.4.2-11e8eb58`）、[10 个 ONNX 子图](assets)和逐段配置（[a1000](configs/a1000)、[c1200](configs/c1200)）。
## 校准输入
| 子图 | 每段输入数 | 校准方法 |
|---|---:|---|
| Vision 1–2 | 20 | MinMax |
| Prefix 1–5 | 20 | MinMax |
| Expert 1–3 | 200 | 99.99% 分位数 |

视觉校准取自 [SO-100 Pick & Place](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) 的 10 对相机帧。第二段视觉输入由第一段 ONNX 输出按 1/256 的步长取整得到。Prefix 和 Expert 使用 20 组双摄观测的板端中间张量，每组记录 10 步去噪。NX-3000-D008-M 随仓 Prefix 包的输入在该板上采集，其 Expert 输入与 NX-5000-D016-M 共用同一次采集。原始校准数据不随仓库分发。

使用自己的数据时，在目标板的仓库根目录执行下列命令。准备至少 20 组同步观测，按顺序写入 samples.npz。top 和 wrist 为形状 [N,H,W,3] 的 RGB uint8 图像，state 为 [N,6] 的 SO-100 原始关节状态。脚本按板型选择模型包，使用前 20 组采集 Prefix 和 Expert 输入，前 10 组采集视觉输入。需要 PyYAML 和原生后端。新数据及板端特征会改变校准结果。
```bash
python3 conversion/scripts/calibrate.py samples.npz
```
## 编译
将板端生成的 calibration_npy 目录放到主机的 conversion 目录下，在主机仓库根目录执行对应平台的命令。每个子图的输出位于 output/smolvla-base-子图名-芯片/1500_UserlandStage/ 下。将各自的 .perf_test_config 目录复制到板端，使用 [参考输出校验](../evaluator/README_cn.md) 检查。将其 model 目录下的文件放入对应的模型包，再运行完整策略评测。
### NX-3000-D008-M（a1000）
视觉编码器、Prefix 和 Expert 均保留矩阵乘法，采用 INT16 优先和逐通道权重量化。原始 ONNX 保留用于 FP32 评测。编译前对视觉编码器和 Prefix 做两项处理。

1. `split_f2_gemm_onnx.py` 将视觉编码器每层 3072 通道的第二个前馈投影按 1024 + 1024 + 1024 拆成 3 个 GEMM，再把部分和相加，使其留在 A1000 的 GEMM 引擎上。

2. `split_prefix_mlp.py` 将 Prefix 每层 MLP 按 1024 + 1024 + 512 分块，保留门控乘积。

两段视觉配置显式设置 `memory_auto_management: true`。视觉编码器激活超过 640 MB，未设置时编译器自动回退到旧式激活复用，板端输出与编译器参考严重不符（实测输出余弦约 0.07）。设置后改用离线激活分配器，余弦恢复到 0.99 以上。

在主机仓库根目录执行以下命令。

```bash
docker run --rm -v "$PWD/conversion:/work" -w /work --entrypoint /bin/bash bsnn_tools:8.4.2 -ec '
  for part in vision1 vision2; do
    base="assets/smolvla-base-${part}/smolvla-base-${part}"
    python3 scripts/split_f2_gemm_onnx.py --src "${base}.onnx" --dst "${base}_a1000.onnx"
  done
  for part in prefix1 prefix2 prefix3 prefix4 prefix5; do
    base="assets/smolvla-base-${part}/smolvla-base-${part}"
    python3 scripts/split_prefix_mlp.py --src "${base}.onnx" --dst "${base}_a1000.onnx"
  done
  for part in vision{1..2} prefix{1..5} expert{1..3}; do
    bstnnx_run --config "configs/a1000/smolvla-base-${part}-a1000/policy.yaml"
  done'
```


Prefix 和 Expert 的板端输出与编译器参考逐码一致。两段视觉编码器在 NX-3000-D008-M 上不能逐码一致：Vision 1 最大码差 39，对参考余弦 0.99999；Vision 2 最大码差 1，对参考余弦 0.99770。只含第 2–3 层的单独测试图（不复用激活内存）同样有码差，第 0–1 层逐码一致，第一个出现差异的输出是第 2 层末端残差相加的结果，说明这是该层算子（LayerNorm、注意力 MatMul/Softmax、tanh 近似 GELU 和拆分后的 GEMM）在 A1000 上硬件与编译器参考之间的数值差异，与内存复用无关。端到端精度以上表的 37 组评测为准。
### NX-5000-D016-M（c1200）
编译时对两个视觉子图做三项处理，保持 INT8 激活精度。原始 ONNX 保留用于 FP32 评测。
1. `split_f2_matmul_onnx.py` 将 3072 通道前馈层拆成两组，每组 1536 通道。
2. `equalize_f2.py` 对 GELU 和第二个投影按通道做 2 的幂次缩放，在偏置和残差前恢复幅度。
3. `equalize_ln.py` 对每个 LayerNorm 输出、patch 嵌入以及 v、o、f1 投影输出做 2 的幂次通道缩放。Vision 2 另外处理末端 LayerNorm 和连接层输出。缩放系数折叠到相邻权重，必要时用一次逐元素乘法恢复幅度，FP32 输出保持不变。
缩放表 f2_scales_v1/2.npz 与 ln_stats_v1/2.npz 只使用 20 组校准输入。`collect_channel_stats.py` 可用均衡后的图和校准目录重新生成 ln_stats，Vision 1 使用 `--groups ln,patch,qkv,o,f1`，Vision 2 使用 `--groups ln,qkv,o,f1,post,conn`。

在主机仓库根目录执行以下命令。

```bash
docker run --rm -v "$PWD/conversion:/work" -w /work --entrypoint /bin/bash bsnn_tools:8.4.2 -ec '
  for i in 1 2; do
    base="assets/smolvla-base-vision$i/smolvla-base-vision$i"
    python3 scripts/split_f2_matmul_onnx.py --src "$base.onnx" --dst "${base}_split.onnx"
    python3 scripts/equalize_f2.py --src "${base}_split.onnx" --dst "${base}_balanced.onnx" --scales "scripts/f2_scales_v$i.npz"
  done
  python3 scripts/equalize_ln.py --src assets/smolvla-base-vision1/smolvla-base-vision1_balanced.onnx \
    --dst assets/smolvla-base-vision1/smolvla-base-vision1_ln.onnx --stats scripts/ln_stats_v1.npz \
    --alpha 1 --lo -3 --hi 5 --patch --outs v,o,f1
  python3 scripts/equalize_ln.py --src assets/smolvla-base-vision2/smolvla-base-vision2_balanced.onnx \
    --dst assets/smolvla-base-vision2/smolvla-base-vision2_ln.onnx --stats scripts/ln_stats_v2.npz \
    --alpha 1 --lo -3 --hi 5 --outs v,o,f1 --tail
  for part in vision{1..2} prefix{1..5} expert{1..3}; do
    bstnnx_run --config "configs/c1200/smolvla-base-${part}-c1200/policy.yaml"
  done'
```
## NX-5000-D016-M 的 GPU 图
`model/c1200/smolvla-base-vision1-gpu/smolvla-base-vision1.mnn` 由未修改的 FP32 ONNX 图 `assets/smolvla-base-vision1/smolvla-base-vision1.onnx` 经 MNN 3.2.0 转换器生成，权重为 FP16。板端用系统自带的 MNN 3.2.5 OpenCL 后端以 FP16 精度运行。在主机执行
```bash
python3 -m pip install MNN==3.2.0
mnnconvert -f ONNX --modelFile conversion/assets/smolvla-base-vision1/smolvla-base-vision1.onnx \
  --MNNModel model/c1200/smolvla-base-vision1-gpu/smolvla-base-vision1.mnn --bizCode MNN --fp16
```
使用其他 `--gpu-vision` 分配时，用同样方法把 `smolvla-base-vision2.onnx` 转换为 `model/c1200/smolvla-base-vision2-gpu/smolvla-base-vision2.mnn`。
