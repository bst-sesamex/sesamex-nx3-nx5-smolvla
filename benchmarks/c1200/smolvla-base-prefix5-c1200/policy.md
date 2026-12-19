# SmolVLA · `smolvla-base-prefix5-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix5` call | 64.438 ms |
| Calls to `prefix5` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x360608fe` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-prefix5-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix5.ModelGraph.bin` | 1,564 | `9270c5aa7541600e61f11f63ec57ee35a07917f4e9ad2157ec1b4b1f7e758ce8` |
| `smolvla-base-prefix5.ModelGraph.bin.txt` | 27,607 | `708eb035d8c7a4a29480ee4b2ff7387e0803201ad5b2a44435ea1c5b767a1ffc` |
| `smolvla-base-prefix5.meta` | 8,811 | `431070b87995376c284f5054a84eb069c51e37cbe563b2f401b7a9317a2114aa` |
| `smolvla-base-prefix5.sdag.bin` | 151,808 | `3fed95a9efcdac0168c3d23f099c05202ef5afd40e8933284a6c16cdb03a26e5` |
| `weights.bin` | 61,443,072 | `2b7bb143d70a1f0007f0e7f93b9042d847d8754291102e401be8e8695f5271e5` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
