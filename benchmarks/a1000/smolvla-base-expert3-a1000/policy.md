# SmolVLA · `smolvla-base-expert3-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert3` call | 21.955 ms |
| Calls to `expert3` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xb57c4667` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-expert3-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert3.ModelGraph.bin` | 1,088 | `14dbdf812129f825692cd73a2036f0cc8193ef1c8ec053e7ddb7282e7c311352` |
| `smolvla-base-expert3.ModelGraph.bin.txt` | 19,197 | `e170f99882033cdcd90c4c712d4eb429bcfe5636d4e952755285f718066cb48f` |
| `smolvla-base-expert3.meta` | 8,287 | `346d90cc0a104244e7f8239156055179b07384b5e842083ac14332e9850096d2` |
| `smolvla-base-expert3.sdag.bin` | 135,168 | `ed623036fdea9b511f8fd60a716e6b541fb91a38816eb5b667f30cca8e99df64` |
| `weights.bin` | 51,310,848 | `9940bdf0dc3ea1e933f4c31ab270cb8ceddab327d33214104801097676223b42` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
