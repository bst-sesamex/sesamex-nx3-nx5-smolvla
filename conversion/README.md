English | [简体中文](./README_cn.md)

# SmolVLA Model Conversion

The packages under `model/` are compiled from the configs under `configs/` with BSTNNX 8.3.1 (`bstnnx_run`, compiler `8.3.1-de1720ad`). Training code is not part of this repository.

## Steps

1. **Float models**　The original ONNX files are under `assets/`. For NX-3000-D008-M, generate the partitioned vision and Prefix graphs from the repository root with NumPy and ONNX installed. NX-5000-D016-M uses the original graphs directly.

```bash
(
  set -e
  cd conversion
  for part in vision1 vision2; do
    base="assets/smolvla-base-${part}/smolvla-base-${part}"
    python3 scripts/split_f2_matmul_onnx.py --src "${base}.onnx" --dst "${base}_a1000.onnx"
  done
  for part in prefix1 prefix2 prefix3 prefix4 prefix5; do
    base="assets/smolvla-base-${part}/smolvla-base-${part}"
    python3 scripts/split_prefix_mlp.py --src "${base}.onnx" --dst "${base}_a1000.onnx"
  done
)
```

Both platforms retain matrix multiplication in the vision encoder, Prefix and Expert, with INT16 priority and per-channel weight quantization. NX-3000-D008-M partitions feed-forward layers on the NPU into 1024 + 1024 + 1024 channels for vision and 1024 + 1024 + 512 for Prefix.

2. **Calibration data**: Calibration datasets are not bundled; prepare the folder referenced by `input_data_set_path` in the target YAML. For NX-3000-D008-M, use 20 input sets per vision and Prefix stage with MinMax calibration. Each Expert stage uses all 10 denoising steps from 20 camera pairs for 200 input sets with 99.99th percentile calibration.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
for part in vision1 vision2 prefix1 prefix2 prefix3 prefix4 prefix5 expert1 expert2 expert3; do
  bstnnx_run --config "configs/a1000/smolvla-base-${part}-a1000/policy.yaml"
done
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

## Compile configs

| Platform | Package | Config | Float model (`model_path`) | Included | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `smolvla-base-vision1-a1000` | [configs/a1000/smolvla-base-vision1-a1000/policy.yaml](configs/a1000/smolvla-base-vision1-a1000/policy.yaml) | `./assets/smolvla-base-vision1/smolvla-base-vision1_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_vision1/patches` |
| NX-3000-D008-M | `smolvla-base-vision2-a1000` | [configs/a1000/smolvla-base-vision2-a1000/policy.yaml](configs/a1000/smolvla-base-vision2-a1000/policy.yaml) | `./assets/smolvla-base-vision2/smolvla-base-vision2_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_vision2/hid` |
| NX-3000-D008-M | `smolvla-base-prefix1-a1000` | [configs/a1000/smolvla-base-prefix1-a1000/policy.yaml](configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) | `./assets/smolvla-base-prefix1/smolvla-base-prefix1_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_prefix1/xi` |
| NX-3000-D008-M | `smolvla-base-prefix2-a1000` | [configs/a1000/smolvla-base-prefix2-a1000/policy.yaml](configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) | `./assets/smolvla-base-prefix2/smolvla-base-prefix2_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_prefix2/xi` |
| NX-3000-D008-M | `smolvla-base-prefix3-a1000` | [configs/a1000/smolvla-base-prefix3-a1000/policy.yaml](configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) | `./assets/smolvla-base-prefix3/smolvla-base-prefix3_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_prefix3/xi` |
| NX-3000-D008-M | `smolvla-base-prefix4-a1000` | [configs/a1000/smolvla-base-prefix4-a1000/policy.yaml](configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) | `./assets/smolvla-base-prefix4/smolvla-base-prefix4_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_prefix4/xi` |
| NX-3000-D008-M | `smolvla-base-prefix5-a1000` | [configs/a1000/smolvla-base-prefix5-a1000/policy.yaml](configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) | `./assets/smolvla-base-prefix5/smolvla-base-prefix5_a1000.onnx` | Generate from source | `./calibration_npy/smolvla_prefix5/xi` |
| NX-3000-D008-M | `smolvla-base-expert1-a1000` | [configs/a1000/smolvla-base-expert1-a1000/policy.yaml](configs/a1000/smolvla-base-expert1-a1000/policy.yaml) | `./assets/smolvla-base-expert1/smolvla-base-expert1.onnx` | Yes | `./calibration_npy/smolvla_expert1/x_t` |
| NX-3000-D008-M | `smolvla-base-expert2-a1000` | [configs/a1000/smolvla-base-expert2-a1000/policy.yaml](configs/a1000/smolvla-base-expert2-a1000/policy.yaml) | `./assets/smolvla-base-expert2/smolvla-base-expert2.onnx` | Yes | `./calibration_npy/smolvla_expert2/hid` |
| NX-3000-D008-M | `smolvla-base-expert3-a1000` | [configs/a1000/smolvla-base-expert3-a1000/policy.yaml](configs/a1000/smolvla-base-expert3-a1000/policy.yaml) | `./assets/smolvla-base-expert3/smolvla-base-expert3.onnx` | Yes | `./calibration_npy/smolvla_expert3/hid` |
| NX-5000-D016-M | `smolvla-base-vision1-c1200` | [configs/c1200/smolvla-base-vision1-c1200/policy.yaml](configs/c1200/smolvla-base-vision1-c1200/policy.yaml) | `./assets/smolvla-base-vision1/smolvla-base-vision1.onnx` | Yes | `./calibration_npy/smolvla_vision1/patches` |
| NX-5000-D016-M | `smolvla-base-vision2-c1200` | [configs/c1200/smolvla-base-vision2-c1200/policy.yaml](configs/c1200/smolvla-base-vision2-c1200/policy.yaml) | `./assets/smolvla-base-vision2/smolvla-base-vision2.onnx` | Yes | `./calibration_npy/smolvla_vision2/hid` |
| NX-5000-D016-M | `smolvla-base-prefix1-c1200` | [configs/c1200/smolvla-base-prefix1-c1200/policy.yaml](configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) | `./assets/smolvla-base-prefix1/smolvla-base-prefix1.onnx` | Yes | `./calibration_npy/smolvla_prefix1/xi` |
| NX-5000-D016-M | `smolvla-base-prefix2-c1200` | [configs/c1200/smolvla-base-prefix2-c1200/policy.yaml](configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) | `./assets/smolvla-base-prefix2/smolvla-base-prefix2.onnx` | Yes | `./calibration_npy/smolvla_prefix2/xi` |
| NX-5000-D016-M | `smolvla-base-prefix3-c1200` | [configs/c1200/smolvla-base-prefix3-c1200/policy.yaml](configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) | `./assets/smolvla-base-prefix3/smolvla-base-prefix3.onnx` | Yes | `./calibration_npy/smolvla_prefix3/xi` |
| NX-5000-D016-M | `smolvla-base-prefix4-c1200` | [configs/c1200/smolvla-base-prefix4-c1200/policy.yaml](configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) | `./assets/smolvla-base-prefix4/smolvla-base-prefix4.onnx` | Yes | `./calibration_npy/smolvla_prefix4/xi` |
| NX-5000-D016-M | `smolvla-base-prefix5-c1200` | [configs/c1200/smolvla-base-prefix5-c1200/policy.yaml](configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) | `./assets/smolvla-base-prefix5/smolvla-base-prefix5.onnx` | Yes | `./calibration_npy/smolvla_prefix5/xi` |
| NX-5000-D016-M | `smolvla-base-expert1-c1200` | [configs/c1200/smolvla-base-expert1-c1200/policy.yaml](configs/c1200/smolvla-base-expert1-c1200/policy.yaml) | `./assets/smolvla-base-expert1/smolvla-base-expert1.onnx` | Yes | `./calibration_npy/smolvla_expert1/x_t` |
| NX-5000-D016-M | `smolvla-base-expert2-c1200` | [configs/c1200/smolvla-base-expert2-c1200/policy.yaml](configs/c1200/smolvla-base-expert2-c1200/policy.yaml) | `./assets/smolvla-base-expert2/smolvla-base-expert2.onnx` | Yes | `./calibration_npy/smolvla_expert2/hid` |
| NX-5000-D016-M | `smolvla-base-expert3-c1200` | [configs/c1200/smolvla-base-expert3-c1200/policy.yaml](configs/c1200/smolvla-base-expert3-c1200/policy.yaml) | `./assets/smolvla-base-expert3/smolvla-base-expert3.onnx` | Yes | `./calibration_npy/smolvla_expert3/hid` |
