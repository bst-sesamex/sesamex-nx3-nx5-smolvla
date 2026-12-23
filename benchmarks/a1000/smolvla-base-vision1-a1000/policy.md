# SmolVLA · `smolvla-base-vision1-a1000`

NX-3000-D008-M · BSTNNX `8.4.2-11e8eb58` · libbsnnrt `1.6.1` · bstnpu `0.4.5`

| Metric | Value |
|---|---:|
| Median time per call | 562.635 ms |
| Calls per action chunk | 2 |
| End-to-end time per chunk | 3.775 s |
| Action chunks per second | 0.265 |
| Exact matches against compiler outputs over three runs | 0/3 |
| Maximum absolute PyBSNN error in quantized codes | 39 |
| Lowest output cosine against compiler outputs | 0.99999 |

The [native benchmark](../../../evaluator/README.md) uses two camera frames and ten denoising steps. Each graph's call time is the median of its per-chunk medians over nine measured chunks. End-to-end time is the mean of the nine full policy calls, after one warmup. Call times include buffer synchronization and any weight transfer.

The board output of this graph is not bit-exact with the compiler reference on NX-3000-D008-M: the largest quantized-code difference is 39 and the lowest output cosine against the reference is 0.99999. See [conversion/README.md](../../../conversion/README.md#compile).
