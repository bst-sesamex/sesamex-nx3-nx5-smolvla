# SmolVLA · `smolvla-base-prefix1-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix1` call | 114.517 ms |
| Calls to `prefix1` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x1ed50b21` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-prefix1-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix1.ModelGraph.bin` | 1,744 | `b1dfc68573ea24d7fb9d62744ef319499c98488625f08529992d2aeff325fa21` |
| `smolvla-base-prefix1.ModelGraph.bin.txt` | 30,737 | `36fa5947ebdf418c32bcad4ac6c805c5b1340f8d59af7ec3306b66627d577736` |
| `smolvla-base-prefix1.meta` | 8,807 | `9b3b04188e19af9df1d4226f6a17626bc9108c9574449df73fa7f2afce098964` |
| `smolvla-base-prefix1.sdag.bin` | 217,088 | `868d02d46f3ea44c6ee558f4edffcdee11daa37a9cf6b53f7a87f55cfccbe011` |
| `weights.bin` | 60,152,576 | `b064e22613abd30e6bf934aca95110786bd36802e30a22113a6d6d2a3a48606a` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
