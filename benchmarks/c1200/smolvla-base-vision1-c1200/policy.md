# SmolVLA · `smolvla-base-vision1-c1200`

NX-5000-D016-M (C1200) · BSTNNX `8.4.2-11e8eb58` · libbsnnrt `1.6.0` · bstnpu `0.3.0`

| Metric | Value |
|---|---:|
| Median time per call | 278.444 ms |
| Calls per action chunk | 1 |
| GPU calls per action chunk (`--gpu-vision vision1:1`) | 1 |
| Median GPU time per call (FP16 MNN, overlapped with the NPU) | 578.052 ms |
| End-to-end time per chunk | 1.764 s |
| Action chunks per second | 0.567 |
| Exact matches against compiler outputs over three runs | 3/3 |
| Maximum absolute PyBSNN error in quantized codes | 0 |

The [native benchmark](../../../evaluator/README.md) uses two camera frames and ten denoising steps. Each graph's call time is the median of its per-chunk medians over nine measured chunks. End-to-end time is the mean of the nine full policy calls, after one warmup. Call times include buffer synchronization and any weight transfer. The benchmark uses the default `--gpu-vision vision1:1`.
