# SmolVLA · `smolvla-base-prefix3-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `prefix3` call | 93.561 ms |
| Calls to `prefix3` per action chunk | 1 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0xf51318f0` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-prefix3-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-prefix3.ModelGraph.bin` | 1,680 | `c4906a43ea42fca7fd97833a55c9c81cb2873ef13a22af6240524977c433deb7` |
| `smolvla-base-prefix3.ModelGraph.bin.txt` | 29,573 | `5bd778ede98617ac970272f7d9d585f8174aca1b832e017d7f3fee4df80a791d` |
| `smolvla-base-prefix3.meta` | 8,796 | `b6481c25853fb7cf1e62e5b8e05ba20ae5bc518d455f21bfe32529b2a523148d` |
| `smolvla-base-prefix3.sdag.bin` | 211,968 | `9c7d6faea1f09cc312a9a367dafd14e1cf57a4dd5b57e6e96d9906882083b173` |
| `weights.bin` | 60,152,576 | `7f7dc566010599077fab539584bfa641fba82062ffdb4d0e09ae5c28797ee499` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
