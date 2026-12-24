<p align="center">
  <img src="docs/assets/markat-mark.png" alt="Markat" width="132" />
</p>

<h1 align="center">Markat</h1>

<p align="center"><strong>Target-aware PyTorch-to-ONNX compiler for latency-critical robotics and automotive inference.</strong></p>

<p align="center">
  <a href="https://github.com/athrva98/markat/actions/workflows/ci.yml"><img src="https://github.com/athrva98/markat/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://markat.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/markat/badge/?version=latest" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#targets-and-precision">Targets & Precision</a> ·
  <a href="#model-registry">Model Registry</a> ·
  <a href="#examples">Examples</a> ·
  <a href="https://markat.readthedocs.io/">Docs</a> ·
  <a href="#contributing">Contributing</a>
</p>

Markat compiles PyTorch models for specific edge inference targets using the **`.ponnx` ChoiceGraph compiler** as its primary and only forward path. It lifts models into the Rust e-graph (`markat._egraph_rs`), emits Pareto-optimal `ai.markat.choice::ChoiceSite` candidates with zero-duplication weight recipes, resolves target-optimal graphs with hard monotonicity fallback (`L(c*) <= L(c_base)`), and exports verified ONNX artifacts for GPU, CPU, and TPU/XLA targets. Legacy pre-`.ponnx` passes are deprecated and scheduled for removal.

| | |
|---|---|
| **Frontends** | `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, `torch.export.ExportedProgram`, `meta`-device `safetensors` shards |
| **Outputs** | `.ponnx` ChoiceGraph, resolved ONNX + QDQ, lockfiles, optional `markat::BlockSparseAttention` custom nodes, external `.onnx.data` weights |
| **Targets** | NVIDIA GPUs (`T4`, `L4`, `A100`, `H100`, `G4`, Jetson Orin `SM87` / Thor `SM100`), Google TPUs (`v5e1`, `v6e1` via JAX/XLA), Qualcomm QNN HTP, OpenVINO / ORT CPU |
| **Verification** | SQNR & relative-L2 fidelity reports, ORT executed-form diagnostics, Stage-2 unprofiled monotonicity guard, EP & fusion audits, binary-search fault bisection |

**Status:** v0.5.0 (beta). APIs may change before `1.0.0`.

## Key Capabilities

- **Multi-frontend ingestion:** Normalizes `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, and `torch.export.ExportedProgram` into an eval-mode `GraphModule`. `ingest_from_safetensors` hydrates `meta`-device modules by streaming shards via `safetensors` memory mapping.
- **Algebraic & e-graph optimization:** Performs constant folding, Conv/ConvTranspose + BatchNorm fusion, LayerNorm/RMSNorm affine absorption, horizontal Linear fusion, CSE, and cost-guarded local e-graph saturation (powered by the Rust `markat._egraph_rs` extension) with hierarchical block-template deduplication and single-payment DAG extraction.
- **Attention & weight specialization:** Recognizes `nn.MultiheadAttention`, functional SDPA, and decomposed `baddbmm → softmax → bmm` patterns to lower into `BlockSparseAttention`, causal SDPA, or unmasked fast paths; specializes block-diagonal and low-rank Linear layers.
- **Target-aware mixed-precision quantization:** Selects per-layer precision across `FP32`, `FP16`, `BF16`, `FP8_E4M3_QDQ`, `INT8_STATIC_QDQ`, `INT8_DYNAMIC`, `INT8_WEIGHT_ONLY`, and `INT4_GROUPWISE` using a deterministic byte-savings knapsack under an SQNR budget, with SmoothQuant migration, Hadamard/QuaRot rotations, optional AWQ scaling, and optional GPTQ. Safety-critical module patterns (e.g. `action_head`, `pose_head`, `steer`, `bbox_head`, `depth_head`) stay in floating point by default.
- **Multi-sensor & diffusion robotics:** `vectorize_isomorphic_streams` packs identical camera/sensor stems into batched execution, and `hoist_loop_invariant_conditioning` splits K-step denoising rollouts into a 1× `scene_encoder.onnx`, K× `denoise_step.onnx`, `markat_schedule.json`, and a C++20 `markat_runner.hpp`.
- **Provenance, bisection & benchmarking:** Tracks per-node `NodeLineage`, isolates metric regressions in $O(\log N)$ evaluations via `bisect_regression`, and measures real ONNX Runtime CPU latency via `benchmark_onnx_artifact`.

## Installation

**Requirements:** Python 3.10+, PyTorch 2.4+, ONNX 1.16+, and ONNX Runtime 1.18+.

```shell
git clone https://github.com/athrva98/markat.git
cd markat
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

### Rust E-Graph Extension

The e-graph saturation and DAG extraction engine lives in the compiled Rust extension (`markat._egraph_rs`). Without it, `import markat` and all non-e-graph passes still run, while the e-graph pass declines with `egraph_declined_missing_extension` and leaves the graph unchanged.

Build the extension in place with `maturin` (one `abi3` build targets Python 3.10+):

```shell
pip install maturin
maturin develop --release
```

CI builds `abi3` wheels as workflow artifacts for `linux-x86_64`, `linux-aarch64` (both requiring glibc >= 2.39), `windows-x86_64`, and `macos-arm64`. On older Linux hosts such as Jetson Orin/Thor (glibc 2.35), build from source with `maturin develop --release`.

## Quick Start

```python
import torch
import torch.nn as nn
import markat

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
).eval()
calibration = [torch.randn(8, 256) for _ in range(4)]

config = markat.SimplificationConfig(
    quantization=markat.QuantizationConfig(min_sqnr_db=30.0),
)
graph, report = markat.simplify(
    model,
    example_inputs=calibration[0],
    calibration_data=calibration,
    config=config,
)
print(report.summary())

proto, export_report = markat.export_onnx(graph, calibration[0])
print(export_report.summary())
```

For symbolic batch/sequence dimensions (`torch.export.Dim`), `meta`-device `safetensors` hydration, automatic external-data sidecars (> 1.8 GiB), provenance lineage, and fault bisection, see the [Quick Start & User Guide](https://markat.readthedocs.io/).

## Targets and Precision

Hardware targets are passed explicitly via `TargetBackendProfile` (default `None` resolves via `resolve_profile(None)` to generic ONNX Runtime CPU):

| Profile | Runtime | QDQ Dialect | Highlights |
|---|---|---|---|
| `TargetBackendProfile.tensorrt_orin()` | TensorRT EP | Symmetric INT8 | 32-element tile alignment, FMHA sparse break-even 65%, bounded static `scan` unrolled |
| `TargetBackendProfile.tensorrt_thor()` | TensorRT EP | INT8 + FP8 | 64-element tile alignment, `FP8_E4M3_QDQ` and `BF16` matmul admitted |
| `TargetBackendProfile.qnn_htp()` | QNN EP | Asymmetric UINT8 | 32-element tile alignment, static QDQ only, strict single-partition checks |
| `TargetBackendProfile.openvino_cpu()` | OpenVINO / ORT CPU | Dynamic + static | 8-element tile alignment, `INT8_DYNAMIC` admitted, ONNX `Scan` preserved |
| `resolve_profile(None)` | Generic ORT CPU | Dynamic + static | `FP32`/`FP16` compute, portable QDQ export with host-ISA fusion audit |

Supported `QuantScheme` values: `FP32`, `FP16`, `BF16`, `FP8_E4M3_QDQ`, `INT8_STATIC_QDQ`, `INT8_DYNAMIC`, `INT8_WEIGHT_ONLY`, and `INT4_GROUPWISE`.

## Two-Stage `.ponnx` Polymorphic Compilation

For hardware-in-the-loop schedule selection without re-tracing PyTorch, Markat provides a two-stage `.ponnx` workflow:

1. **Export `.ponnx` (`export_ponnx`):** Captures the e-graph Pareto frontier per fusion-clean choice site as `ai.markat.choice::ChoiceSite` nodes with shared base weights (`candidates[0]` is always the unmodified baseline).
   ```python
   ponnx_model, report = markat.export_ponnx(model, example_inputs, max_k=4, output_path="model.ponnx")
   ```
2. **Validate `.ponnx` (`markat verify-ponnx` / `validate_ponnx`):** Checks `.ponnx` version properties, choice-site candidate IO signatures, and weight-recipe integrity before target deployment.
   ```python
   validation = markat.ponnx.validate_ponnx(ponnx_model)
   assert validation.valid
   ```
3. **Resolve on Target (`markat resolve` / `resolve_ponnx` / `resolve_regimes`):** Screens choice groups via Stage-1 successive halving and runs Stage-2 whole-graph coordinate descent against a live runtime oracle (`OrtEpOracle`, `TrtexecOracle`, etc.), enforcing a monotonicity floor (`resolved_p50 <= baseline_p50`) and emitting a locked `.onnx` + `.ponnx.lock.json`.
   ```shell
   markat resolve model.ponnx --backend cpu --budget 20 --output model.resolved.onnx
   ```

> **Note:** The `.ponnx` ChoiceGraph pipeline powered by the stratified Rust e-graph engine (`crates/markat-egraph`) is the single compiler path.

## Examples

Interactive Colab notebooks and standalone scripts live under [`examples/`](examples/):

| Example | Script | Notebook |
|---|---|---|
| ResNet-18 Static INT8 QDQ + ORT parity | [`examples/resnet_int8_demo.py`](examples/resnet_int8_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/01_resnet18_int8.ipynb) |
| ViT Static INT8 + AWQ scaling + GPTQ | [`examples/vit_demo.py`](examples/vit_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/02_vit_awq_gptq.ipynb) |
| Diffusion policy scene-hoisted multi-rate bundle | [`examples/diffusion_demo.py`](examples/diffusion_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/03_diffusion_bundle.ipynb) |

## Command-Line Interface

```shell
markat --demo --seq-len 512
markat --demo-robotics --steps 10
markat bisect policy.pt --threshold 30 --example-inputs 1,16,7
markat benchmark model.onnx --warmup 10 --iters 50
markat verify-ponnx model.ponnx
markat resolve model.ponnx --backend cpu --budget 20 --output model.resolved.onnx
```

(`python -m markat.cli ...` is equivalent.)

## Model Registry

All measured `.ponnx` ChoiceGraph speedups, numerical parity metrics, and known gaps across AV, robotics, and vision models are tracked in the living **[Model Registry (`docs/model_registry.md`)](docs/model_registry.md)**.

### Autonomous Vehicle Perception, Prediction & ML Planning (Tesla T4)

| Model / Module | Domain | Baseline → Resolved `p50` | Speedup | SQNR | Cosine | Finite |
|---|---|---|---:|---:|---:|---|
| `WayFormer` Perceiver IO *(real `GALLERVICH/WayFormer-head` weights)* | Trajectory Prediction | `18.389 → 8.318 ms` | **2.21x** | 62.42 dB | 1.000000 | `True` |
| `hous-lab/sparsedrive_backbone.onnx` | E2E AV Backbone | `159.168 → 84.534 ms` | **1.88x** | 51.81 dB | 0.999997 | `True` |
| `ZikangZhou/HiVT` `MLPDecoder` (`N=512, C=256`) | Trajectory Prediction | `3.715 → 1.993 ms` | **1.86x** | 65.27 dB | 1.000000 | `True` |
| `ZikangZhou/HiVT` `TemporalEncoder` stack (`L=4`) | Trajectory Prediction | `6.792 → 3.796 ms` | **1.79x** | 63.04 dB | 1.000000 | `True` |
| `ZikangZhou/QCNet` `MLPLayer` (`N=4096, 256→1024→256`) | Trajectory Prediction | `4.360 → 2.453 ms` | **1.78x** | 65.86 dB | 1.000000 | `True` |
| `AutowareFoundation/diffusion_planner_encoder.onnx` | ML Motion Planner | `27.277 → 17.347 ms` | **1.57x** | 45.02 dB | 0.999984 | `True` |
| `AXERA-TECH/bevformer/bevformer_tiny_fixed.onnx` *(23 sites)* | BEV Perception | `216.004 → 140.829 ms` | **1.53x** | 68.49 dB | 1.000000 | `True` |
| `PeterBaker/uniad-trt-model/engines/stage6.onnx` | E2E AV Planning | `41.166 → 30.655 ms` | **1.34x** | 75.50 dB | 1.000000 | `True` |

## Verified `.ponnx` ChoiceGraph Benchmarks

Measured end-to-end on real pretrained HuggingFace weights (unprofiled `p50` latency and executed numerical parity vs PyTorch FP32 reference, `.ponnx` baseline candidate `0` vs `resolve_ponnx()` winning graph):

| Model | Input | Hardware | Baseline → Resolved `p50` | Speedup | SQNR | Cosine | Max Abs Diff | Rel L2 | ORT Opt Nodes (Casts) |
|---|---|---|---|---|---|---|---|---|---|
| `facebook/dinov2-base` | 224×224 | Tesla T4 | 18.89 → 6.17 ms | **3.06x** | 39.50 dB | 0.999963 | 6.32e-03 | 1.06e-02 | 526 → 530 (2 casts) |
| `google/vit-base-patch16-224` | 224×224 | Tesla T4 | 14.46 → 4.98 ms | **2.91x** | 59.86 dB | 0.999999 | 5.24e-03 | 1.02e-03 | 499 → 503 (2 casts) |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 448×448 | Tesla T4 | 77.71 → 29.84 ms | **2.60x** | 51.93 dB | 0.999997 | 1.28e-02 | 2.53e-03 | 789 → 791 (2 casts) |
| `nvidia/segformer-b2-finetuned-ade-512-512` | 512×512 | Tesla T4 | 55.89 → 27.07 ms | **2.06x** | 65.69 dB | 1.000000 | 3.56e-02 | 5.19e-04 | 848 → 874 (26 casts) |
| `depth-anything/Depth-Anything-V2-Small-hf` | 518×518 | Tesla T4 | 60.50 → 31.57 ms | **1.92x** | 65.70 dB | 1.000000 | 6.16e-03 | 5.19e-04 | 600 → 624 (22 casts) |
| `timm/repvit_m1.dist_in1k` | 224×224 | Tesla T4 | 5.47 → 3.82 ms | **1.43x** | 50.55 dB | 0.999996 | 1.02e-02 | 2.97e-03 | 380 → 414 (34 casts) |
| `microsoft/swinv2-tiny-patch4-window16-256` | 256×256 | Tesla T4 | 10.88 → 8.38 ms | **1.30x** | 53.50 dB | 0.999998 | 7.48e-04 | 2.11e-03 | 733 → 880 (50 casts) |
| `timm/fastvit_t8.apple_in1k` | 256×256 | Tesla T4 | 3.48 → 3.29 ms | **1.06x** | 60.50 dB | 1.000000 | 4.08e-03 | 9.44e-04 | 254 → 261 (7 casts) |

See [`docs/model_registry.md`](docs/model_registry.md) for the single consolidated living registry, including additional vision/dense-prediction rows (`bench_10_matrix_t4.json`, `bench_verify_743.json`), NVIDIA L4, and Google TPU `v5e1` latency measurements.

## Documentation

Full documentation — including the compilation pipeline, target capability matrix, multi-rate robotics export, API reference, benchmarks, and limitations — is configured for Read the Docs in [`.readthedocs.yaml`](.readthedocs.yaml) and [`docs/`](docs/).

To build the documentation locally:

```shell
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

## Testing

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
python scripts/policy_check.py
```

CI enforces the 95.0% branch coverage floor (`pyproject.toml`), 95% patch coverage (`diff-cover`), policy checks (`scripts/policy_check.py`), Rust `cargo fmt`/`clippy`/`test`, and `abi3` wheel verification across Linux, Windows, and macOS.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before opening a pull request.

If you use Markat in academic work, see [CITATION.cff](CITATION.cff).

## License

Markat is licensed under the [Apache License, Version 2.0](LICENSE). Attribution notices are in [NOTICE](NOTICE).

Copyright 2026 Athrva Pandhare.
