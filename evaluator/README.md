English | [简体中文](README_cn.md)

# NX-3000-D008-M / NX-5000-D016-M policy evaluation

## End-to-end speed

Run from the repository root on the board. After one warmup, the benchmark cycles through three samples three times. Timing includes reading two PNGs, state and noise, preprocessing, 39 graph calls (all on the NPU on NX-3000-D008-M; on NX-5000-D016-M by default 38 on the NPU and the wrist camera's `vision1` on the GPU, overlapped with the NPU), CPU work and generation of 50×6 actions. The warmup chunk loads the ten graphs (and opens the GPU graph on NX-5000-D016-M) and is reported separately. Visualization and file writes are excluded. It checks finite outputs, action shape, repeatability, ten loads in the warmup chunk and none afterwards with the native backend.

```bash
mkdir -p output
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --output output/native.json
# NX-5000-D016-M: all graphs on the NPU
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 evaluator/benchmark_policy.py --backend native --gpu-vision none --output output/native_npu.json
```

## Action accuracy

The [evaluation results](results_heldout.json) use one frame and 50 consecutive recorded actions from each of 37 [SO-100 Pick & Place](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) episodes held out from calibration. The board and FP32 ONNX policy share camera frames, instruction, state and noise. MAE averages absolute errors across the six raw action channels. Normalized cosine similarity is averaged over flattened 50×6 action chunks.

Provide samples.npz with frame IDs n, episode IDs episode, uint8 RGB top and wrist frames, raw state [N,6], recorded actions gt [N,50,6] and initial noise [N,50,32]. Run all commands from the repository root.

On the host with NumPy, OpenCV and ONNX Runtime installed, run

```bash
python3 evaluator/eval_heldout.py export --npz samples.npz --data held
python3 evaluator/eval_heldout.py float --data held --onnx conversion/assets --out output
```

Copy held to the board repository root and run

```bash
python3 evaluator/eval_heldout.py board --data held --out output
```
`board` uses the default `--gpu-vision auto`: `vision1:1` on NX-5000-D016-M and `none` on NX-3000-D008-M. The NX-5000-D016-M NPU-only row comes from `--gpu-vision none`.

Copy output/board_norm.npy back into output on the host and run

```bash
python3 evaluator/eval_heldout.py compare --data held --out output
```

## Per-graph checks

Install the bundled PyBSNN wheel on the board. Copy a full .perf_test_config directory from the compiler output into the repository root as check. The command below compares raw quantized outputs tensor by tensor and requires an exact match by default.

```bash
python3 evaluator/refcmp.py check/model check
```
