# SmolVLA · `smolvla-base-expert3-a1000`

NX-3000-D008-M · BSTNNX `8.4.2-11e8eb58` · libbsnnrt `1.6.1` · bstnpu `0.4.5`

| Metric | Value |
|---|---:|
| Median time per call | 19.272 ms |
| Calls per action chunk | 10 |
| End-to-end time per chunk | 3.775 s |
| Action chunks per second | 0.265 |
| Exact matches against compiler outputs over three runs | 3/3 |
| Maximum absolute PyBSNN error in quantized codes | 0 |
| Lowest output cosine against compiler outputs | 1.00000 |

The [native benchmark](../../../evaluator/README.md) uses two camera frames and ten denoising steps. Each graph's call time is the median of its per-chunk medians over nine measured chunks. End-to-end time is the mean of the nine full policy calls, after one warmup. Call times include buffer synchronization and any weight transfer.
