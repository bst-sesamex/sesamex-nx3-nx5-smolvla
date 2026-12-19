# SmolVLA · `smolvla-base-vision2-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `vision2` call | 399.836 ms |
| Calls to `vision2` per action chunk | 2 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xe5d5090f` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-vision2-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-vision2.ModelGraph.bin` | 1,328 | `466dd9419b46874307a25cb51d96d604e19da0595743d4f866d94bbb80af6283` |
| `smolvla-base-vision2.ModelGraph.bin.txt` | 23,828 | `9e9ca740d7af199c2c11eb05b7fb1e278c688780b1f28fd5af51cee16b0d2d16` |
| `smolvla-base-vision2.meta` | 1,561 | `bc4c98b43e80d7ad882194deb998edf69e6562d22aba84fdde993ada15bb70cc` |
| `smolvla-base-vision2.sdag.bin` | 264,960 | `d1f5737d08154287c30f920122be0f2d6b33f5e88d60e307600b308d7cfb0589` |
| `weights.bin` | 182,150,848 | `74a5708e87e0ce2718d2cf8735da14637318f9f216ce0e61b36d1afeceb67ff9` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
