# SmolVLA · `smolvla-base-expert2-a1000`

NX-3000-D008-M · BSTNNX `8.3.1-de1720ad` · libbsnnrt `0.13.0` · bstnpu `0.1.5`

## Two-camera policy

| Metric | Value |
|---|---:|
| Median time per `expert2` call | 31.809 ms |
| Calls to `expert2` per action chunk | 10 |
| End-to-end time per chunk (39 NPU calls) | 4.603 s |
| Action chunks per second | 0.217 |

The [native benchmark](../../../evaluator/README.md) runs ten denoising steps. The per-call time is the median of the per-chunk medians over nine steady-state chunks. End-to-end time is the mean over those chunks.

## Package

Model UID `0x589230b1` · [Compile configuration](../../../conversion/configs/a1000/smolvla-base-expert2-a1000/policy.yaml) · [Manifest](../../../manifest.yaml)

| File | Bytes | SHA256 |
|---|---:|---|
| `smolvla-base-expert2.ModelGraph.bin` | 1,540 | `75dd2275de2710d1fd0b9aaa9cb14d7aa6e060681acc107a6fcfe8cb8ea7d9b1` |
| `smolvla-base-expert2.ModelGraph.bin.txt` | 27,325 | `c2eacb66975f4117ddbb3ea51dad517792750ca9875ee4800e8ec010d9961cf0` |
| `smolvla-base-expert2.meta` | 10,552 | `5390aafceb9f6703d679b6885d20cca4df3561c273ec10f793442dc9d14d0881` |
| `smolvla-base-expert2.sdag.bin` | 196,096 | `c6e87e4d55addc148e641b4563d2829d85652f9345abbcad14236b09182662db` |
| `weights.bin` | 76,876,032 | `4dcfd674197f55325f77dcf1fea7342bc335a484b5569c1adece9108417b97a5` |

```bash
sh tools/verify.sh --chip a1000 smolvla-base
sh tools/run.sh smolvla-base --chip a1000
```
