# SmolVLA · `smolvla-base-expert3-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert3` call | 13.862 ms |
| Calls to `expert3` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x77d1bc83` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-expert3-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert3.ModelGraph.bin` | 1,056 | `33b2be5363e6d83a5b59175730d23942a9f7f0fe952b08fb69ac804c881b1737` |
| `smolvla-base-expert3.ModelGraph.bin.txt` | 18,617 | `b11edb59782bc2f1c6d9114c3394894c5ff3655f58faf86c3c0cdeda760d54cf` |
| `smolvla-base-expert3.meta` | 8,285 | `453e2e82ed98eb793c624f255a2e45ea1a23e248f6009d9f554c4295014aaa71` |
| `smolvla-base-expert3.sdag.bin` | 110,080 | `c099772aae55e4003192d6074547769690514baf68bfb7e920db0a89b0ad6d91` |
| `weights.bin` | 51,182,464 | `9ee70822ec54e2b2caeb6b07ec2891f854c4dbe76d6ccb2e87e120a907b1a838` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
