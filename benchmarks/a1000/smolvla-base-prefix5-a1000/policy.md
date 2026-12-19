# SmolVLA · `smolvla-base-prefix5-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix5` call | 97.368 ms |
| Calls to `prefix5` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x2583819e` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-prefix5-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix5.ModelGraph.bin` | 1,824 | `341d7e1c70f6781a196438eaaf5e16eb8c38ed7797ea688fe55d5804bf18c4ad` |
| `smolvla-base-prefix5.ModelGraph.bin.txt` | 32,221 | `7e18988ff7cdf9c95511e76af8bffa06c64ff5ac450bf9f614cc8c79c314784e` |
| `smolvla-base-prefix5.meta` | 8,813 | `26b736e9f094e54918d402482abdf12083252a856c452d0c8079525e2ea1c052` |
| `smolvla-base-prefix5.sdag.bin` | 224,512 | `dae297995f194f90cac632dc71d842f8adf84e4601ab1db10ddaa4b2f1d22d4b` |
| `weights.bin` | 61,819,008 | `6b6169072b6cda4b9c0bbf86c2a41708284aa5af52e026af8e6934a2fd015d54` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
