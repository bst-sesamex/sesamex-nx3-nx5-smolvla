# SmolVLA · `smolvla-base-prefix2-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix2` call | 59.669 ms |
| Calls to `prefix2` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xa6be54df` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-prefix2-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix2.ModelGraph.bin` | 1,400 | `934db1761b7ddd403b3c948d6c6cf5f12b4a71a9908db692e545618a3565e942` |
| `smolvla-base-prefix2.ModelGraph.bin.txt` | 24,498 | `0e14328fac417cc218e6a73074022feec470fd433caa5c018b21eeaba272117d` |
| `smolvla-base-prefix2.meta` | 8,811 | `02739be40e7bd6d4d478dcccc812f5d9c0e5dc1ac64c2638088716c3bbe37a2d` |
| `smolvla-base-prefix2.sdag.bin` | 135,680 | `8fa52c39bf95a43c592e0f509c39a09020ae4d28624070a15b0e2f493b06bc94` |
| `weights.bin` | 60,177,664 | `e28a80486b45df03afaa682282eefe515d1101bee809d4dfaccab99bd49a3d94` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
