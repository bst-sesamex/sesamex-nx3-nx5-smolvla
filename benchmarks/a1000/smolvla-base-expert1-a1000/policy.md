# SmolVLA · `smolvla-base-expert1-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert1` call | 32.656 ms |
| Calls to `expert1` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xff0cb26b` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert1.ModelGraph.bin` | 1,604 | `bd691c1ef123eaf81cae2c840e3d0aaf01c8dd4604271886b41d4ca6091c8d0e` |
| `smolvla-base-expert1.ModelGraph.bin.txt` | 28,485 | `290f3933e3f01b25ae16879fba9eb4688744cb67e4b751321219bea97ffc914c` |
| `smolvla-base-expert1.meta` | 11,111 | `939fe67d1a131e81acb667805b065aabfc21258a67f17eb13c58454c30ce03bb` |
| `smolvla-base-expert1.sdag.bin` | 201,216 | `771558f917f79616c566fc9084b8288fd95e5171b59adbf1791dda5588d70ef5` |
| `weights.bin` | 80,501,952 | `9f4df6ebf3d2d75723ca09ac2b0d73da8f0d677ebd58b06fdb4ecc366b827606` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
