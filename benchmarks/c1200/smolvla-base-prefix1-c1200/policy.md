# SmolVLA · `smolvla-base-prefix1-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix1` call | 61.395 ms |
| Calls to `prefix1` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x67c27625` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix1.ModelGraph.bin` | 1,420 | `9f04ea40251ec0eeee7f09112377fba9752218513b6aefd0eae7bb6139a47065` |
| `smolvla-base-prefix1.ModelGraph.bin.txt` | 24,959 | `4adf1bff54d481d3161af9fa886354cb06a9ad7e2c7597ebf283f4e6a53064fe` |
| `smolvla-base-prefix1.meta` | 8,805 | `f4155330f1d3e6e289716bc1510784c1a91fdaf63c5291af1a70983011387d6b` |
| `smolvla-base-prefix1.sdag.bin` | 139,264 | `2fa20796abbf04f75a4a80aaad0f2667694a0a6aa78281374e0ff9e05df7c03d` |
| `weights.bin` | 59,776,640 | `e60080b0fc830e3da299a17887baddab390877d777686c1e3bf8d0716f786f65` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
