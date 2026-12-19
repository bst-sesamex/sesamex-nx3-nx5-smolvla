# SmolVLA · `smolvla-base-prefix4-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix4` call | 59.713 ms |
| Calls to `prefix4` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x4af9a1ef` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-prefix4-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix4.ModelGraph.bin` | 1,400 | `a5d00a3eef94c4602cd7537964e53d7a5267e22280daf764ceed52a0eed5a55e` |
| `smolvla-base-prefix4.ModelGraph.bin.txt` | 24,498 | `221771dcf134907b89769779e8b916793ebde72de07ea1290fac0aa964b64994` |
| `smolvla-base-prefix4.meta` | 8,812 | `f23844b992db9dd5b8a8c3a98857a512a7f00561a9e8aaea97544e1edc9ee655` |
| `smolvla-base-prefix4.sdag.bin` | 135,424 | `cca6d3b56d82845ec74017129fadf5992d2d41948c2108594a90e95c267e3115` |
| `weights.bin` | 60,177,664 | `0fab2d5054e0934cfbdad292565a04e8d499298e6d1b14cd48eb3b95ab5901ae` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
