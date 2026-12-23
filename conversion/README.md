English | [简体中文](README_cn.md)
# SmolVLA conversion for NX-3000-D008-M and NX-5000-D016-M
The demos use the supplied [A1000 packages](../model/a1000) (NX-3000-D008-M) and [C1200 packages](../model/c1200) (NX-5000-D016-M). To rebuild them, use BSTNNX 8.4.2 (compiler `8.4.2-11e8eb58`) with the [ten ONNX graphs](assets) and the per-graph configurations ([a1000](configs/a1000), [c1200](configs/c1200)).
## Calibration
| Graphs | Inputs per graph | Method |
|---|---:|---|
| Vision 1–2 | 20 | MinMax |
| Prefix 1–5 | 20 | MinMax |
| Expert 1–3 | 200 | 99.99th percentile |

Vision calibration uses 10 camera pairs from [SO-100 Pick & Place](https://huggingface.co/datasets/lerobot/svla_so100_pickplace). Vision 2 uses the Vision 1 ONNX output rounded to multiples of 1/256. Prefix and Expert use intermediate tensors captured on the board for 20 observations with ten denoising steps each. The Prefix inputs of the NX-3000-D008-M packages were captured on that board; its Expert inputs share one capture with NX-5000-D016-M. The raw calibration set is external.

For a new calibration set, prepare samples.npz with at least 20 synchronized observations. Use uint8 RGB top and wrist arrays of shape [N,H,W,3] and raw SO-100 joint states in state [N,6]. From the repository root on the target board, run the command below with PyYAML and the native backend. It selects the packages for the board, collects Prefix and Expert inputs for the first 20 samples and Vision inputs for the first 10. New samples and on-board features change calibration results.
```bash
python3 conversion/scripts/calibrate.py samples.npz
```
## Compilation
Copy the resulting calibration_npy directory into conversion on the host and run the commands for the platform from the repository root. Under each output/smolvla-base-*-<chip>/1500_UserlandStage/ directory, copy the .perf_test_config directory to the board for [reference checks](../evaluator/README.md). Install the contents of its model directory into the corresponding package and evaluate the full policy.
### NX-3000-D008-M (a1000)
Vision, Prefix and Expert keep their matrix multiplications, with INT16 priority and per-channel weight quantization. The original ONNX graphs stay unchanged for FP32 evaluation. Two graph changes run before compilation.

1. `split_f2_gemm_onnx.py` splits the 3,072-channel second feed-forward projection of every vision layer into three 1,024-channel GEMMs and adds the partial sums, which keeps it on the A1000 GEMM engine.

2. `split_prefix_mlp.py` splits every Prefix MLP into 1,024 + 1,024 + 512 channel blocks and keeps the gated products.

Both vision configurations set `memory_auto_management: true`. Vision activations exceed 640 MB. Without the flag, the compiler falls back to the legacy activation reuse and the board output no longer matches the compiler reference (measured output cosine about 0.07). With the flag, the offline activation planner is used and the cosine returns above 0.99.

From the repository root run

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


Prefix and Expert board outputs match the compiler reference code for code. The two vision graphs do not on NX-3000-D008-M: Vision 1 has a largest quantized-code difference of 39 and an output cosine of 0.99999 against the reference, Vision 2 a difference of 1 and a cosine of 0.99770. A standalone graph with only encoder layers 2–3 and no activation reuse also differs, while layers 0–1 match exactly. The first differing output is the residual add at the end of layer 2, so the gap is a numeric difference between the A1000 hardware and the compiler reference in that layer (LayerNorm, attention MatMul/Softmax, tanh GELU and the split GEMMs), not a memory-reuse problem. End-to-end accuracy is given by the 37-sample evaluation.
### NX-5000-D016-M (c1200)
The compiler uses two vision graphs with three changes that keep INT8 activations accurate. The original ONNX graphs stay unchanged for FP32 evaluation.
1. `split_f2_matmul_onnx.py` splits each 3,072-channel feed-forward projection into two groups of 1,536.
2. `equalize_f2.py` applies per-channel power-of-two scales around the GELU and the second projection, then restores the amplitude before the bias and residual.
3. `equalize_ln.py` applies per-channel power-of-two scales to each LayerNorm output, the patch embedding, and the v, o and f1 projection outputs. Vision 2 also scales the post LayerNorm and the connector output. The scales are folded into neighboring weights, with one elementwise multiplication restoring the original amplitude where needed. FP32 outputs stay identical.
The scale tables f2_scales_v1/2.npz and ln_stats_v1/2.npz come from the 20 calibration inputs only. `collect_channel_stats.py` regenerates ln_stats from a balanced graph and the calibration folder, for example `--groups ln,patch,qkv,o,f1` for Vision 1 and `--groups ln,qkv,o,f1,post,conn` for Vision 2.

From the repository root run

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
## GPU graph for NX-5000-D016-M
`model/c1200/smolvla-base-vision1-gpu/smolvla-base-vision1.mnn` is the unmodified FP32 ONNX graph `assets/smolvla-base-vision1/smolvla-base-vision1.onnx` converted with the MNN 3.2.0 converter and FP16 weights. The board runs it with the system MNN 3.2.5 OpenCL backend in FP16 precision. On the host run
```bash
python3 -m pip install MNN==3.2.0
mnnconvert -f ONNX --modelFile conversion/assets/smolvla-base-vision1/smolvla-base-vision1.onnx \
  --MNNModel model/c1200/smolvla-base-vision1-gpu/smolvla-base-vision1.mnn --bizCode MNN --fp16
```
For other `--gpu-vision` assignments, convert `smolvla-base-vision2.onnx` the same way into `model/c1200/smolvla-base-vision2-gpu/smolvla-base-vision2.mnn`.
