English | [简体中文](./README_cn.md)

# SmolVLA Model Conversion

The packages under `model/` are compiled from the configs under `configs/` with BSTNNX 8.3.1 (`bstnnx_run`, compiler `8.3.1-de1720ad`). Training code is not part of this repository.

## Steps

1. **Float models**　The original vision graphs and other ONNX parts are under `assets/`. Generate both NX-3000-D008-M vision inputs before compilation. Run from the repository root on a host with NumPy, ONNX and ONNX Runtime. Skip this step for NX-5000-D016-M.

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

2. **Calibration data**: Calibration datasets are not bundled; prepare the folder referenced by `input_data_set_path` in the target YAML.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/a1000/smolvla-base-vision1-a1000/policy.yaml
bstnnx_run --config configs/a1000/smolvla-base-vision2-a1000/policy.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

## Compile configs

| Platform | Package | Config | Float model (`model_path`) | Included | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `smolvla-base-vision1-a1000` | [configs/a1000/smolvla-base-vision1-a1000/policy.yaml](configs/a1000/smolvla-base-vision1-a1000/policy.yaml) | `./assets/smolvla-base-vision1/smolvla-base-vision1_a1000_f2conv2.onnx` | Generate from source | `./calibration_npy/smolvla_vision1/patches` |
| NX-3000-D008-M | `smolvla-base-vision2-a1000` | [configs/a1000/smolvla-base-vision2-a1000/policy.yaml](configs/a1000/smolvla-base-vision2-a1000/policy.yaml) | `./assets/smolvla-base-vision2/smolvla-base-vision2_a1000_f2conv2.onnx` | Generate from source | `./calibration_npy/smolvla_vision2/hid` |
| NX-3000-D008-M | `smolvla-base-prefix1-a1000` | [configs/a1000/smolvla-base-prefix1-a1000/policy.yaml](configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) | `./assets/smolvla-base-prefix1/smolvla-base-prefix1.onnx` | Yes | `./calibration_npy/smolvla_prefix1/xi` |
| NX-3000-D008-M | `smolvla-base-prefix2-a1000` | [configs/a1000/smolvla-base-prefix2-a1000/policy.yaml](configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) | `./assets/smolvla-base-prefix2/smolvla-base-prefix2.onnx` | Yes | `./calibration_npy/smolvla_prefix2/xi` |
| NX-3000-D008-M | `smolvla-base-prefix3-a1000` | [configs/a1000/smolvla-base-prefix3-a1000/policy.yaml](configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) | `./assets/smolvla-base-prefix3/smolvla-base-prefix3.onnx` | Yes | `./calibration_npy/smolvla_prefix3/xi` |
| NX-3000-D008-M | `smolvla-base-prefix4-a1000` | [configs/a1000/smolvla-base-prefix4-a1000/policy.yaml](configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) | `./assets/smolvla-base-prefix4/smolvla-base-prefix4.onnx` | Yes | `./calibration_npy/smolvla_prefix4/xi` |
| NX-3000-D008-M | `smolvla-base-prefix5-a1000` | [configs/a1000/smolvla-base-prefix5-a1000/policy.yaml](configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) | `./assets/smolvla-base-prefix5/smolvla-base-prefix5.onnx` | Yes | `./calibration_npy/smolvla_prefix5/xi` |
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
