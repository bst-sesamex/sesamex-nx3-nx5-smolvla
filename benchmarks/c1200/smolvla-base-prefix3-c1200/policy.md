# SmolVLA · `smolvla-base-prefix3-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix3` call | 56.370 ms |
| Calls to `prefix3` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x6b6857f3` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-prefix3-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix3.ModelGraph.bin` | 1,388 | `1118e5e39e60e626b75e5a53d85fe2673e97619c8fde3f881990ff52fdcfbdc0` |
| `smolvla-base-prefix3.ModelGraph.bin.txt` | 24,379 | `46e9258986d6199484ee912a545f8bfe1552dfe03e243b6adad406be160088eb` |
| `smolvla-base-prefix3.meta` | 8,794 | `7d45244726eacbd1f8a6314184eaf9f9dcf99694535f4c42ed19d15df7d86e8f` |
| `smolvla-base-prefix3.sdag.bin` | 136,704 | `5148ecce896ffee537d8c7f06875ce2beef5089523ea79d42a2c9ebf238ee00b` |
| `weights.bin` | 59,776,640 | `be32478474fc06ddc0090dec18c20e7d9b41d6ddbb5366b670b22c1c041979dd` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
