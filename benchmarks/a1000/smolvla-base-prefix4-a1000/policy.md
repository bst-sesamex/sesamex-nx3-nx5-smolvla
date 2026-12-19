# SmolVLA · `smolvla-base-prefix4-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix4` call | 92.935 ms |
| Calls to `prefix4` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x13e932f7` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-prefix4-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix4.ModelGraph.bin` | 1,676 | `4dd62386b1eff9faa5d8d132a24addb2721ef4aeaebe24da0ebd8b70d1ff19d5` |
| `smolvla-base-prefix4.ModelGraph.bin.txt` | 29,403 | `95cf723d7733b30f84750b688b0671b1eda046e8ce121120228c26ac3f503525` |
| `smolvla-base-prefix4.meta` | 8,813 | `5723e6a187638a3c4c18d920c8fec7fa411202f138557bf5f9240a7117039134` |
| `smolvla-base-prefix4.sdag.bin` | 209,408 | `af198434ae66b72b5b3054ad86af3d352661b0b77820b3a7d47f61be36f011b5` |
| `weights.bin` | 60,553,600 | `2ed7a1a155d79e6d27433b4167fb454af12b8973246860cbf338b58fde2c204c` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
