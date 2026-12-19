# SmolVLA · `smolvla-base-expert1-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert1` call | 20.731 ms |
| Calls to `expert1` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x8faa9dd1` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-expert1-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert1.ModelGraph.bin` | 1,556 | `4cf7578b8a0db8cbe33428a9fc811460272bd28489a5a905ad769527d89647c7` |
| `smolvla-base-expert1.ModelGraph.bin.txt` | 27,614 | `4d441376726524a68b2c778739a27fc9bb450584b4d290d6742e36729a7af7b3` |
| `smolvla-base-expert1.meta` | 11,109 | `9abb6dee23920c86cea7a2cebacb89856532d4cda2e04ff5c44b4d12b4ba6d11` |
| `smolvla-base-expert1.sdag.bin` | 163,584 | `fd355c348dfdd82c9cde3fa8e27231bd09a9a7156d2f5008b435acc0c4fe4531` |
| `weights.bin` | 80,323,200 | `650dee682a42ac540fdee028706b53e672bf2e746e979c802bfcd06e342253a1` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
