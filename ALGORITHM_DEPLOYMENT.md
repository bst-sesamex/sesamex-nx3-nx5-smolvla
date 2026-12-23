English | [简体中文](./算法部署说明.md)
# SmolVLA Algorithm Principles and NX-3000-D008-M / NX-5000-D016-M Deployment Guide
This document is written for embodied AI / robotics engineers and embedded NPU developers. It explains the core algorithmic principles of **SmolVLA** ([`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)) and the engineering rationale behind its deployment on **NX-3000-D008-M (A1000)** and **NX-5000-D016-M (C1200)**, covering graph partitioning, heterogeneous scheduling, CMA memory reuse, and quantization equalization.

> **Key Takeaways**: Using **BSTNNX 8.4.2**, this deployment splits SmolVLA into **10 static NPU subgraphs**. For a two-camera, 10-step flow-matching action chunk (50 steps × 6 joints), each chunk takes **39 graph calls** with **0 steady-state model reloads**.
> - **NX-3000-D008-M** (`libbsnnrt 1.6.1`, NPU only): **3.775 s/chunk steady state (0.265 chunks/s)** and **0.97850 cosine similarity** against FP32 normalized action chunks.
> - **NX-5000-D016-M** (`libbsnnrt 1.6.0`): the wrist camera's first vision graph runs on the Mali GPU in parallel with the NPU by default, giving **1.764 s/chunk (0.567 chunks/s)** and **0.98995 cosine similarity**; NPU only, 2.001 s/chunk and 0.98451.

---
## 1. SmolVLA Algorithm Principles

### 1.1 High-Level Overview

SmolVLA is a lightweight Vision-Language-Action (VLA) policy released by Hugging Face LeRobot (~450M parameters; paper: [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)). Intuitively, it acts as a compact robot "brain" that combines vision, language, and proprioception:

- **Inputs**: Multi-view camera images + a natural-language instruction (e.g., *"Pick up the cube and place it in the box."*) + current robot joint angles;
- **Output**: A continuous trajectory of the next **50 time steps** (`50 × 6` joint targets) generated in one policy update.

The end-to-end dataflow is illustrated below:

```mermaid
flowchart LR
    IMG["Camera images (512×512 RGB)"] --> VIS["1. Vision Encoder (12-layer SigLIP ViT + Connector)"]
    VIS -->|"64 visual tokens/cam (dim=960)"| CAT["Sequence concat (fixed 241 tokens)"]
    TXT["Language prompt (48 tokens)"] --> EMB["BF16 token embedding lookup"] --> CAT
    ST["Robot joint state (6 joints)"] --> PROJ["Linear projection (1 token)"] --> CAT
    CAT --> VLM["2. VLM Prefix (first 16 layers)"]
    VLM -->|"16-layer KV Cache"| EXP["3. Action Expert (16 layers, dim=720)"]
    NOISE["Gaussian noise x_1 (50×32)"] --> EXP
    T["Time embedding temb (t: 1.0 → 0.0)"] --> EXP
    EXP -->|"10-step Euler denoising"| ACT["Future 50×6 joint action chunk"]
```

### 1.2 Three Core Components

#### 1) Vision Encoder: Compressing Images into Semantic Tokens
- Built on a **12-layer SigLIP ViT**: each `512×512` RGB frame is split into `32×32 = 1024` patches of size `16×16` to extract visual semantics.
- **Pixel Shuffle / Connector Compression**: Passing all 1024 visual tokens per camera directly into the VLM would blow up attention cost. A trailing connector convolution compresses them spatially into **64 visual tokens** (hidden dim `960`), preserving manipulation-relevant semantics while dramatically reducing downstream compute.

#### 2) VLM Prefix: Building a One-Shot Scene Memory
- Concatenates three modalities into a fixed **241-token** sequence:
  - **Camera slots**: up to 3 cameras × 64 = `192` tokens;
  - **Prompt slots**: `48` language tokens;
  - **State slot**: `1` robot joint-state token (linearly projected to dim `960`).
- **Keeping Only the First 16 Layers**: A key finding of SmolVLA is that low-level robotic control does not need the upper layers of a large language model designed for high-level reasoning. Truncating the VLM to its first 16 layers cuts roughly half the compute and memory with negligible policy degradation.
- **Producing KV Cache Instead of Text**: After encoding the scene, instruction, and robot state, the Prefix outputs 16 layers of **KV Cache** (Grouped-Query Attention with 5 KV heads, `head_dim = 64`) for repeated lookup by the Action Expert. Attention masks prevent image and prompt tokens from attending to the state token.

#### 3) Flow-Matching Action Expert: Sculpting Smooth Trajectories from Noise
The Action Expert is a narrower **16-layer Transformer** (hidden dim `720`, 75% of the VLM's `960`), alternating cross-attention to the VLM KV Cache and causal self-attention over the action tokens. It combines two core ideas in embodied AI:

1. **Action Chunking**
   Rather than predicting a single next action per frame, the policy outputs a **50-step** trajectory chunk (internally padded to `32` action dims; the first 6 channels control SO-100's 6 joints). This smooths execution jitter and decouples the policy update rate from the low-level robot control frequency.
2. **Flow Matching**
   Instead of regressing a single mean action (which can fail on multimodal tasks by averaging conflicting trajectories), flow matching models continuous, multimodal action distributions. As implemented in [`runtime/python/smolvla_glue.py`](./runtime/python/smolvla_glue.py):
   - Start from Gaussian noise $x_1$ of shape `[1, 50, 32]` at time $t = 1.0$, stepping toward $t = 0.0$ with step size $\Delta t = -0.1$ (**10 Euler steps**);
   - At each step, feed the current noisy action $x_t$, sinusoidal time embedding `temb`, and the cached Prefix KV Cache into the Action Expert to predict a velocity field $v_t$;
   - Update the action sequence via Euler integration:
     $$x \leftarrow x + \Delta t \cdot v_t$$
   - After 10 iterations, the noise converges into a smooth 50-step action chunk, which is then denormalized for the robot controller.
---
## 2. Edge Deployment Architecture and Design Rationale
Deploying SmolVLA onto NX-3000-D008-M and NX-5000-D016-M revolves around one core engineering tension: **fitting a multimodal iterative generative policy within finite contiguous DMA memory (CMA), static-graph compiler limits, and fixed-point quantization, while keeping both accuracy and steady-state latency practical.** Both platforms share the same partitioning and runtime. They differ in how the vision encoder is compiled and in the GPU co-execution on NX-5000-D016-M.
### 2.1 Why Split into 3 Stages and 10 NPU Subgraphs?
#### (1) Stage-Level Decoupling by Call Frequency
During a single action chunk (two cameras, 10 denoising steps), the three stages execute at very different rates:
- **Vision**: shares one set of weights across cameras, running once per camera (`4` subgraph calls total);
- **Prefix**: runs once per chunk to populate the 16-layer KV Cache (`5` subgraph calls total);
- **Expert**: iterates 10 times inside the flow-matching loop (`30` subgraph calls total).

Without decoupling these stages, every denoising step would redundantly recompute the heavy Vision and Prefix networks, multiplying latency.
#### (2) Layer-Wise Splitting for Compiler Limits and CMA Feasibility
The model packages total about **829.1 MiB (NX-3000-D008-M) / 783.5 MiB (NX-5000-D016-M)**, and a single Prefix subgraph already needs **118–137 MiB** of intermediate scratch memory. Compiling as one monolith risks exceeding toolchain limits and failing contiguous CMA allocation on board. NX-3000-D008-M has about 0.9 GiB of free CMA and NX-5000-D016-M about 1.6 GiB. Splitting each stage by Transformer layers yields **2 + 5 + 3 = 10 subgraphs**:

| Subgraph | Layer range | Calls / chunk | NX-3000-D008-M weights / scratch / call | NX-5000-D016-M weights / scratch / call |
|---|---:|---:|---:|---:|
| `vision1` | Layers 0–6 | 2 | 165 MiB / 54.00 MiB / 562.635 ms | 144 MiB / 52.50 MiB / 278.444 ms |
| `vision2` | Layers 6–12 | 2 | 174 MiB / 54.00 MiB / 567.921 ms | 152 MiB / 52.50 MiB / 268.298 ms |
| `prefix1` | Layers 0–3 | 1 | 57 MiB / 118.34 MiB / 109.194 ms | 57 MiB / 137.48 MiB / 66.259 ms |
| `prefix2` | Layers 3–6 | 1 | 58 MiB / 110.47 MiB / 103.485 ms | 57 MiB / 122.08 MiB / 63.419 ms |
| `prefix3` | Layers 6–9 | 1 | 57 MiB / 90.09 MiB / 88.474 ms | 57 MiB / 80.99 MiB / 55.938 ms |
| `prefix4` | Layers 9–12 | 1 | 58 MiB / 89.28 MiB / 87.872 ms | 57 MiB / 79.71 MiB / 55.878 ms |
| `prefix5` | Layers 12–16 | 1 | 59 MiB / 94.37 MiB / 92.210 ms | 59 MiB / 85.43 MiB / 58.836 ms |
| `expert1` | Layers 0–6 | 10 | 77 MiB / 33.41 MiB / 29.442 ms | 77 MiB / 32.09 MiB / 21.015 ms |
| `expert2` | Layers 6–12 | 10 | 73 MiB / 32.99 MiB / 28.475 ms | 73 MiB / 31.64 MiB / 20.432 ms |
| `expert3` | Layers 12–16 | 10 | 49 MiB / 22.37 MiB / 19.272 ms | 49 MiB / 21.50 MiB / 13.926 ms |

> Source: compiled model metadata and the [`benchmarks/a1000/`](./benchmarks/a1000/) and [`benchmarks/c1200/`](./benchmarks/c1200/) reports. Package directories are `smolvla-base-<part>-a1000` and `smolvla-base-<part>-c1200`. NX-5000-D016-M vision times are the NPU-side medians in the default GPU co-execution mode.
### 2.2 CPU–NPU Heterogeneous Co-Execution and Static-Graph Adaptation
All subgraphs on both platforms compile with `enable_static_dag: true`, favoring fixed-shape dense tensor ops rather than dynamic control flow or large embedding tables. The runtime ([`runtime/python/smolvla_glue.py`](./runtime/python/smolvla_glue.py) and [`runtime/cpp/src/smolvla_pipeline.h`](./runtime/cpp/src/smolvla_pipeline.h)) splits responsibilities cleanly:
- **Lightweight CPU Glue**:
  - Image resize-with-pad (top/left zero padding) and `patchify` into `[1, 768, 32, 32]` for Vision's first conv layer;
  - BF16 token embedding table lookup (keeping the large vocabulary table off NPU weight memory) and 6-DoF joint state projection;
  - RoPE `cos`/`sin` tables (plus transposed `cosT`/`sinT`) and sinusoidal time embedding `sinusoid_time`;
  - 10-step Euler updates `x += dt * v` and final action denormalization.
- **Fixed Slots + `-100` Attention Masks for Variable Inputs**:
  - The static NPU graph reserves 3 camera slots (192) + 48 prompt slots + 1 state token (`241` total).
  - Unused cameras or padded prompt tokens are zero-filled and masked out with additive `-100` bias (`pbias`, `maskS`, `maskC`), while RoPE position IDs follow the cumulative sum of the valid mask. This lets **one compiled model package support 1–3 cameras and variable prompt lengths without recompiling**.
- **Board detection**: [`tools/chip.sh`](./tools/chip.sh) reads `/proc/device-tree/model`, and the Python and C++ runtimes load `model/a1000` or `model/c1200` accordingly.
### 2.3 CMA-Aware Runtime Memory and Transfer Optimizations
The native runtime ([`runtime/cpp/src/bsnn_part.h`](./runtime/cpp/src/bsnn_part.h) and [`runtime/python/smolvla_native.py`](./runtime/python/smolvla_native.py)) implements four key optimizations for contiguous device memory and DMA overhead:
1. **Global Scratch Sharing (Saving Hundreds of MiB of CMA)**
   Because the 10 subgraphs execute strictly sequentially on one stream, the graph with the largest scratch requirement (`prefix1` on both platforms) binds first and allocates the contiguous internal DMA buffer. The other 9 subgraphs attach views of that same buffer via `bsnn_mem_create_from_mem`.
2. **Tiered Weight Residency + CMA Guardrails**
   - **Hot subgraphs pinned in device memory (`expert1`–`expert3`, ~`199 MiB` total)**: called 10× per chunk, so each owns a dedicated device weight buffer to eliminate weight swaps inside the denoising loop.
   - **Cold subgraphs sharing one weight slot (`vision1`–`2` + `prefix1`–`5`)**: called only 1–2× per chunk; weights stay in host RAM and swap via `memcpy + sync` into **a single shared device slot sized for the largest part** (~`174 MiB` on NX-3000-D008-M, ~`152 MiB` on NX-5000-D016-M).
   - **Result**: all 10 subgraphs initialize once per process, yielding **`0` steady-state model reloads**. Loading them takes about 2.32 s on NX-3000-D008-M and 0.68 s on NX-5000-D016-M (NPU only), once, in the first chunk. Before loading, the runner computes the required CMA from the package sizes (shared weight slot + Expert weights + largest scratch + about 96 MiB headroom) and compares it with `CmaFree` in `/proc/meminfo` to avoid DMA allocation aborts.
3. **Incremental Sync in the Denoising Loop (`dirty` Bitmask)**
   During the 10 Euler steps, KV Cache, RoPE tables, and attention masks remain constant within a chunk. A `dirty` bitmask skips redundant re-packing and DMA syncs, updating only `x_t` / `hid` and `temb`.
4. **Zero-Dequantization Byte Copies and Pooled I/O Buffers**
   - When adjacent subgraphs share identical dtype, `dorder`, `pitch`, and quantization scale (`same_layout` in C++ / `Packed.convert` in Python), tensors pass via raw quantized `memcpy` without round-tripping through FP32.
   - All I/O tensors of a subgraph are packed into a single 4 KiB-aligned `pool_` DMA allocation, preventing small tensors from rounding up to 2 MiB each and fragmenting CMA.
### 2.4 Differentiated Quantization and Equivalent Vision Graph Rewrites
VLA policies are sensitive to quantization error; applying uniform INT8 quantization across the whole network often degrades action smoothness and accuracy. Each stage therefore uses a tailored compilation recipe (see [`conversion/README.md`](./conversion/README.md)):
#### (1) Prefix & Expert: Accuracy-First (Retained MatMul + INT16 + Dual Residual Streams)
- **Operator & Precision Config**: The Prefix and Expert configurations on both platforms (for example [`prefix1-c1200`](./conversion/configs/c1200/smolvla-base-prefix1-c1200/policy.yaml) and [`expert1-a1000`](./conversion/configs/a1000/smolvla-base-expert1-a1000/policy.yaml)) keep native matrix multiplications (`no_convert_matmul_gemm_to_conv: all`), enable `GEMM/DSP/EDP_int16_priority: true`, force INT16 input/output for `DspLayerNormalization`, and apply `weight_perchannel` quantization. On NX-3000-D008-M, [`split_prefix_mlp.py`](./conversion/scripts/split_prefix_mlp.py) also splits every Prefix MLP into 1024 + 1024 + 512 channel blocks.
- **Dual Residual Streams for Independent Scaling**: Prefix splits its residual stream into `xi` (`192` image tokens) and `xt` (`49` text + state tokens). Giving each modality its own INT16 quantization scale prevents high-magnitude activations in one modality from squeezing the dynamic range of the other.
- **Percentile Calibration for the Expert**: Because the Expert runs 10 iterative denoising steps where outliers amplify, calibration uses 200 multi-step intermediate tensors with **`percentile_0.9999`** (instead of MinMax) to suppress outlier distortion.
#### (2) Vision 1–2 on NX-3000-D008-M: Retained GEMM
1. **Three-Way FFN Split** ([`split_f2_gemm_onnx.py`](./conversion/scripts/split_f2_gemm_onnx.py)): splits each `3072 → 768` F2 projection into three 1024-channel GEMMs and sums the partial results, which keeps it on the A1000 GEMM engine.
2. **Offline Activation Planning**: vision activations exceed 640 MB, so both configurations set `memory_auto_management: true`. Without it the compiler falls back to the legacy activation reuse and the board output no longer matches the compiler reference (measured output cosine about 0.07).
#### (3) Vision 1–2 on NX-5000-D016-M: Balancing Conv Throughput and INT8 Activation Accuracy
The Vision encoder processes `1024` tokens with `3072`-channel FFN projections, where NPU convolution engines and INT8 activations deliver major speedups. Three **FP32-equivalent** ONNX rewrites run prior to BSTNNX compilation:
1. **Split Large FFN Projection** ([`split_f2_matmul_onnx.py`](./conversion/scripts/split_f2_matmul_onnx.py))
   Rewrites each `3072 → 768` F2 `MatMul` into **two `1536 → 768` 4D NCHW `1×1` convolutions** summed together, avoiding large-channel mapping limits and utilizing the convolution array efficiently.
2. **Power-of-Two F2 Equalization** ([`equalize_f2.py`](./conversion/scripts/equalize_f2.py))
   Using 20 calibration inputs, applies **power-of-two ($2^k$)** per-channel scales to the GELU linear branch and split F2 conv weights, restoring output magnitude before bias addition and residual connection.
3. **Power-of-Two LayerNorm & Projection Equalization** ([`equalize_ln.py`](./conversion/scripts/equalize_ln.py))
   Equalizes every `LayerNormalization` output, patch embedding conv, and `v` / `o` / `f1` projection output (plus Vision 2's trailing `post` LN and `conn` connector). Inverse scales are folded into adjacent weights whenever possible, or restored with one elementwise `Mul`.

> **Why power-of-two ($2^k$) scales?** In IEEE 754 floating-point arithmetic, multiplying or dividing by $2^k$ only adjusts the exponent bits without altering the mantissa, so it introduces **zero rounding error and keeps FP32 outputs identical**, while flattening extreme outlier channels to improve per-tensor INT8 activation precision.
### 2.5 NX-5000-D016-M: Vision on the GPU in Parallel with the NPU
NX-5000-D016-M has a Mali-G78AE GPU. The default `--gpu-vision auto` (`vision1:1`) runs `vision1` of the wrist camera as an FP16 MNN graph (`model/c1200/smolvla-base-vision1-gpu`, converted from the unmodified FP32 ONNX) with the system MNN 3.2.5 OpenCL backend ([`runtime/python/smolvla_gpu.py`](./runtime/python/smolvla_gpu.py), [`runtime/cpp/src/gpu_part.h`](./runtime/cpp/src/gpu_part.h)).
- **Scheduling**: the GPU thread takes its jobs stage by stage and the NPU camera by camera; each job waits for the previous stage of its own camera. While the GPU encodes the wrist camera's `vision1`, the NPU runs `vision1` and `vision2` of the top camera, so one chunk takes 38 NPU calls and 1 GPU call.
- **Benefit**: the GPU `vision1` output reaches a cosine of 0.99983 against FP32. With the overlap, steady state drops from 2.001 s to 1.764 s per chunk, and the MAE against FP32 from 2.3853 to 1.9815.
- **Cost**: the first chunk takes about 0.4 s more to open the GPU graph, and the first run after a checkout tunes the OpenCL kernels for about 20 s (cached in `.cache/mnn`). Moving more vision stages to the GPU is more accurate but slower than the NPU-only path, so it is not the default. `--gpu-vision none` keeps everything on the NPU. NX-3000-D008-M uses the NPU only.

---
## 3. Measured Performance and Accuracy
### 3.1 Two-Camera End-to-End Performance (E2E)
Measured with the native backend using two camera inputs and 10 denoising steps (`50 × 6` action chunk). Steady-state latency averages 9 chunks after 1 warmup and includes input reads, weight swaps, inference, and action denormalization.

| Platform | First chunk | Steady-state s/chunk | Chunks/s | Steady-state model loads/chunk |
|---|---:|---:|---:|---:|
| NX-3000-D008-M | 6.25 s | 3.775 | 0.265 | 0 |
| NX-5000-D016-M | 2.84 s | 1.764 | 0.567 | 0 |
| NX-5000-D016-M, `--gpu-vision none` | 2.69 s | 2.001 | 0.500 | 0 |

### 3.2 Accuracy Evaluation
Dataset: [`lerobot/svla_so100_pickplace`](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) (37 paired camera inputs, 10 denoising steps). MAE is computed across all 6 denormalized action channels; cosine similarity is averaged over normalized action chunks (closer to 1 means tighter directional alignment with FP32).

| Platform | MAE vs FP32 ↓ | Cosine vs FP32 ↑ | MAE vs recorded actions ↓ |
|---|---:|---:|---:|
| NX-3000-D008-M | 2.6973 | 0.97850 | 16.0953 |
| NX-5000-D016-M | 1.9815 | 0.98995 | 15.9254 |
| NX-5000-D016-M, `--gpu-vision none` | 2.3853 | 0.98451 | 15.9564 |

Reference checks: all 10 NX-5000-D016-M subgraphs match the compiler reference code for code (largest quantized-code difference 0). On NX-3000-D008-M, Prefix and Expert match exactly. The two vision graphs do not: Vision 1 differs by up to 39 codes (cosine 0.99999 against the reference) and Vision 2 by 1 code (cosine 0.99770), a numeric difference between the A1000 hardware and the compiler reference; see [`benchmarks/a1000/`](./benchmarks/a1000/). End-to-end accuracy is given by the table above. Offline action error does not measure robot grasp success.

---
## 4. Related Documentation and References
- **Repository Overview & Quick Start**: [`README.md`](./README.md)
- **Calibration, Graph Rewrites & Compilation**: [`conversion/README.md`](./conversion/README.md)
- **Benchmarking & Accuracy Evaluation**: [`evaluator/README.md`](./evaluator/README.md)
- **SmolVLA Paper**: <https://arxiv.org/abs/2506.01844>
- **Upstream Code & Weights**: [huggingface/lerobot (SmolVLA)](https://github.com/huggingface/lerobot)
