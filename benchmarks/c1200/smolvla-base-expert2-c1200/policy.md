# SmolVLA · `smolvla-base-expert2-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert2` call | 20.258 ms |
| Calls to `expert2` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x247781ca` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-expert2-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert2.ModelGraph.bin` | 1,492 | `c8cae80cb8f9b52bb23e45be24aff9c537df8a673526df753f30b63bbdc5cfea` |
| `smolvla-base-expert2.ModelGraph.bin.txt` | 26,455 | `0f9f21db8b6bd79fe893a94659d992b58c65c48621df599ca380815c859e141a` |
| `smolvla-base-expert2.meta` | 10,549 | `92d6d205220ce28606978a519d1b21985cc5a3965b66db750da5a6eb7c533fa2` |
| `smolvla-base-expert2.sdag.bin` | 158,464 | `94addb1d600f8a6507ebd12d3851ca396f1a5d751578d51007c6aad2678a3df1` |
| `weights.bin` | 76,682,880 | `5f2dba49278a3c054a448fdb73ecc687b15b5a64be29e7d02b52425b11510f15` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
