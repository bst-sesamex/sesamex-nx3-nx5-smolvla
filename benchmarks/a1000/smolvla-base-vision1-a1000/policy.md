# SmolVLA · `smolvla-base-vision1-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `vision1` call | 569.803 ms |
| Calls to `vision1` per action chunk | 2 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x37d78997` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-vision1-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-vision1.ModelGraph.bin` | 1,532 | `bc9fb7e2bbd79defe6b7aaea329bb1b002ee5e85e03d9b630673710e90fbb8a0` |
| `smolvla-base-vision1.ModelGraph.bin.txt` | 26,856 | `d52074a120c310f172ff5ce59ea372ae7b16f9c9895cc2528c084fddfa6f6ab0` |
| `smolvla-base-vision1.meta` | 1,580 | `95def0fb0408de94e8ba54b23867048c17b810239add8458cf63da4a23345bf0` |
| `smolvla-base-vision1.sdag.bin` | 252,928 | `264544b74a3ff0840091f1ba165ea8b5ac98de18e60a3fd7cc23bafafc938404` |
| `weights.bin` | 172,497,792 | `f68c0caf05d0bbbfd7c48eca3f9d5b3da3e257aed9ed1abc14a2edb9aa84c9b8` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
