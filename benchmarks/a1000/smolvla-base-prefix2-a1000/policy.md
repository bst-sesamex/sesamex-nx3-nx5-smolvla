# SmolVLA · `smolvla-base-prefix2-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix2` call | 108.502 ms |
| Calls to `prefix2` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xbb5d71b7` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-prefix2-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix2.ModelGraph.bin` | 1,724 | `e152e482ad1e1913c6732b32cdca452a7a71295b94446d2300247ae98484882c` |
| `smolvla-base-prefix2.ModelGraph.bin.txt` | 30,276 | `494f94b827bad9232d0f6fee786c4826ce43947903a40af1b14be3031ea45328` |
| `smolvla-base-prefix2.meta` | 8,814 | `2151bf3617c8fe355bbc0884672829a28dc7d7034071aa8fa72266da48d2b982` |
| `smolvla-base-prefix2.sdag.bin` | 213,248 | `1aae11eaf5e6a6959be27d5b3db4cb45adf9af789ac07fa5526efd5297214cb4` |
| `weights.bin` | 60,553,600 | `3f6bd42672666a80a6e227017cca1ab1532bb8db374f0c0daaaeb53f54fddeea` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
