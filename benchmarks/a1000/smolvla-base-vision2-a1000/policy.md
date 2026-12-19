# SmolVLA · `smolvla-base-vision2-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `vision2` call | 573.909 ms |
| Calls to `vision2` per action chunk | 2 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x83e334db` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-vision2-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-vision2.ModelGraph.bin` | 1,564 | `cc1b01111fd4304697afdb7fae619cb4ff8336ebccdf802d4226270551db396f` |
| `smolvla-base-vision2.ModelGraph.bin.txt` | 27,433 | `5a172ceeca26ce57e7a539f6751f952767d9c51e88e67810d431770f23ef08d8` |
| `smolvla-base-vision2.meta` | 1,563 | `3aad531190451e3216c39f7860166e661a78166444d8aab042cccfcaa38b79da` |
| `smolvla-base-vision2.sdag.bin` | 257,280 | `babf8bd0df233ab9d7ede3276c067db6e81da1fdca265af60b169f48c38194e8` |
| `weights.bin` | 182,150,848 | `51601cf68b2b6643c742ac0b6ef27b1b279f671554a1a1d22c69930b423c0886` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
