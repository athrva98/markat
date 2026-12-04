# Markat (`v0.2`)

**Markat** is a target-aware algebraic, symbolic, structural, and mixed-precision PyTorch-to-ONNX/QDQ model simplifier designed for latency-critical **Robotics (VLAs, Diffusion/Flow-Matching Policies)** and **Autonomous Vehicles (Multi-Camera ViTs, BEV, DiT Planners)**.

## Core Capabilities

1. **Robotics, Multi-Camera & Diffusion/Flow-Matching Graph Passes (`v0.2`)**
   - **Denoising Loop-Invariant Hoisting (`hoist_loop_invariant_conditioning`)**: Automatically decomposes cross-attention (`MultiheadAttention(q_action, k_scene, v_scene)`) and slices a $K$-step Flow-Matching / Diffusion Policy into a $1\times$/tick `scene_encoder` and a $K\times$/tick `denoise_step`—cutting redundant multi-camera/BEV & cross-attention $K, V$ compute by up to $K\times$.
   - **Isomorphic Multi-Camera Stream Vectorization (`vectorize_isomorphic_streams`)**: Zippers $N$ parallel camera/sensor invocations (`[stem(cam_0), ..., stem(cam_{N-1})]`) into a single `[N*B, ...]` batched execution across `Conv2d`/`BatchNorm`/`ReLU`/`Linear` stages, enabling downstream `Conv+BN` fusion and single-kernel execution.
   - **Global AdaLN Conditioning Fusion**: Merges sibling `AdaLN-Zero` / `FiLM` projections across DiT blocks into a single batched GEMM per denoising step.

2. **Local Equality Saturation (E-Graph) & Target-Guarded Structure Exploitation**
   - Roofline cost-guided e-graph exploring `matmul` associativity, multi-branch / LoRA compile-time merging, scale absorption, and `transpose`/`permute`/`reshape` cancellations.
   - Specializes `nn.MultiheadAttention` and decomposed ATen attention into `BlockSparseAttention` or fast-path `DecomposedFastAttention`—guarded by `TargetBackendProfile` FlashAttention (`FMHA`) break-even thresholds (e.g., $\ge 65\%$ sparsity on Orin/Thor) and TensorCore tile-aligned SVD ranks (`32`/`64`).

3. **Outlier Algebra (`SmoothQuant` + `Walsh-Hadamard`) & Kinematic-Safe QDQ**
   - Zero-overhead per-channel **SmoothQuant** migration across `LayerNorm`/`ReLU` $\to$ `Linear` and orthonormal **Walsh-Hadamard** bottleneck rotations.
   - Calibrated `StaticINT8QDQLinear`, `StaticINT8QDQConv2d`, and `FP8E4M3QDQLinear` alongside `BF16`/`FP16`/`INT8_DYNAMIC`/`INT4_GROUPWISE`, with safety-critical head protection (`action_head`, `steer`, `pose_head`, `depth_head` locked to `FP16`/`FP32`).

4. **Target-Aware ONNX + QDQ Export, Surgical Plugins & EP Validator (`v0.2`)**
   - Exports standard ONNX + target-specific QDQ (`tensorrt_orin`, `tensorrt_thor`, `qnn_htp`, `openvino_cpu`), optional `markat::BlockSparseAttention` custom plugin nodes, zero-fallback single-EP partition verification, ONNX Runtime numerical parity checks, and multi-rate C++20 static-arena runner headers (`markat_runner.hpp`).

## Quick Start

```python
import markat

cfg = markat.SimplificationConfig(
    target_backend=markat.TargetBackendProfile.tensorrt_orin(),
)
rollout, hoist_rep = markat.hoist_loop_invariant_conditioning(
    policy,
    example_step_inputs=(noisy_action, t, cam0, cam1, cam2, cam3),
    varying_inputs=(0, 1),
    num_steps=10,
    config=cfg,
)
bundle = markat.export_hoisted_bundle(
    rollout, act0, [cam0, cam1, cam2, cam3], output_dir="./orin_bundle", target_backend=cfg.target_backend
)
```

## CLI Benchmarks

```powershell
.\.venv\Scripts\python.exe -m markat.cli --demo-robotics --steps 10
.\.venv\Scripts\python.exe -m markat.cli --demo --seq-len 512
```

## Testing & Coverage

The suite runs on CPU-only PyTorch (no GPU required) and exercises TorchScript, `torch.fx`, and `torch.export` ingestion; E-graph rewrites; structural specialization; mixed-precision quantization; multi-camera vectorization; DiT loop hoisting; and ONNX/QDQ export with ONNX Runtime numerical parity.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
```

Coverage is branch coverage, configured in `pyproject.toml`:

- `[tool.coverage.report] fail_under` is the ratchet floor. Raise it as tests are added; CI fails below it.
- CI (`.github/workflows/ci.yml`) runs the suite on Linux (Python 3.10 and 3.12) and Windows (Python 3.12), writes the per-module table to the job summary, and uploads `coverage.xml` as a build artifact.
- `markat.cli` is excluded from measurement because it is the interactive demo shell; its demo models are imported by the tests.

Test scope note: the suite uses small synthetically constructed modules that reproduce the relevant graph patterns (Transformer/LoRA/FFN, 4-camera conv stems, DiT cross-attention, ViT outlier channels, block-sparse and causal attention). It does not yet run full pretrained VLA/DiT/BEV checkpoints, and it runs on CPU only.
