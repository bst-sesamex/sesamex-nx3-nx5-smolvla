# SmolVLA · `smolvla-base-vision1-c1200`

NX-5000-D016-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.2.3`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `vision1` call | 397.245 ms |
| Calls to `vision1` per action chunk | 2 |
| End-to-end time per chunk (39 NPU calls) | 2.527 s |
| Action chunks per second | 0.396 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x04aa1a45` · [Compile configuration](../../../conversion/configs/c1200/smolvla-base-vision1-c1200/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-vision1.ModelGraph.bin` | 1,296 | `cea1f876351ac63bf2f158c073c389ed8a6146ccbc4579c4ea286280550204d1` |
| `smolvla-base-vision1.ModelGraph.bin.txt` | 23,252 | `2596aef3f780b1372a218e391e65754698d066f4009b3fc6d3ada70b37d9d417` |
| `smolvla-base-vision1.meta` | 1,577 | `ddc09631aeaa721c9a96fd7296c6e5b29722a874732d5c94b7e1f679ada1bf95` |
| `smolvla-base-vision1.sdag.bin` | 260,608 | `f36c0807f9774e4d0c62f1544da6c81f2839f5618e6bc0284efdde26105818b2` |
| `weights.bin` | 172,497,792 | `61d411b3b97009b4ad011b7d648608c4d434ed2121b5f964c4b72b78aab9deab` |

```bash
sh tools/verify.sh --chip c1200 smolvla-base
sh tools/run.sh smolvla-base --chip c1200
```
