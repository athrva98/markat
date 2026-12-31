<p align="center">
  <img src="docs/assets/markat-mark.png" alt="Markat" width="132" />
</p>

<h1 align="center">Markat</h1>

<p align="center"><strong>Target-aware PyTorch/ONNX-to-<code>.ponnx</code> compiler powered by a Rust e-graph engine.</strong></p>

<p align="center">
  <a href="https://github.com/athrva98/markat/actions/workflows/ci.yml"><img src="https://github.com/athrva98/markat/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://markat.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/markat/badge/?version=latest" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20No--Claude-orange.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#targets">Targets</a> ·
  <a href="docs/model_registry.md">Model Registry</a> ·
  <a href="#contributing">Contributing</a>
</p>

Markat lifts PyTorch models (or imports existing `.onnx` models) through a pure safe Rust e-graph engine (`crates/markat-egraph`, `markat._egraph_rs`), emits validated **`.ponnx` ChoiceGraphs** with zero weight duplication, and resolves the fastest numerically safe graph on your live target runtime with hard monotonicity (`L(c*) <= L(c_base)`) and finiteness (`check_output_finite=True`) gates.

| | |
|---|---|
| **Frontends** | `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, `torch.export.ExportedProgram`, `meta`-device `safetensors`, existing `.onnx` (`import_onnx_to_ponnx`) |
| **Core Engine** | Rust equality-saturation engine (`crates/markat-egraph`, zero `unsafe`): rewrite rules, cost model, slot algebra, lazy weight recipes, Pareto-K DAG extraction |
| **Outputs** | `.ponnx` ChoiceGraph, resolved `.onnx` + `.ponnx.lock.json`, optional external `.onnx.data` weights (> 1.8 GiB) |
| **Measured Targets** | NVIDIA Tesla T4 (`TensorrtExecutionProvider` FP16 & `CUDAExecutionProvider`), NVIDIA L4 (`CUDAExecutionProvider`), Google TPU `v5e1` (JAX/XLA), Intel OpenVINO (`OpenVINOExecutionProvider` CPU), CPU (`CPUExecutionProvider` / MLAS) |
| **Safety Gates** | Default-on `check_output_finite=True`, optional `min_sqnr_db` / `min_cosine` floors, Stage-2 monotonicity fallback, `O(log N)` binary-search fault bisection |

**Status:** v1.2.0 (stable) — verified across **74 models / 298 exact-EP pairs** (`CUDA` `74/74`, `TensorRT` `73/73`, `OpenVINO` `73/73`, `CPU/MLAS` `74/74`, `TPU v5e1` `4/4`; `0` fallbacks, `0` emulation). See [docs/model_registry.md Section 10](docs/model_registry.md#10-release-verified-model-matrix-auto-rendered).

## Key Capabilities

- **Zero-emulation exact-EP `.ponnx` compilation:** Captures Pareto-optimal rewrite and precision candidates (`fp16`, `bf16`, weight-only `int8_qdq`, CPU-native `int8_dynamic`, and calibrated `int8_static_qdq`) per fusion-clean choice site driven by declarative EP capability YAMLs (`src/markat/backends/targets/*.yaml`) and optional live micro-probing (`probe_ep=True`), with shared base weights and lazy weight recipes (`w_transpose`, `w_matmul`, `w_neg`, `w_quant_int8`, `w_quant_int8_scale`; `candidates[0]` is always the unmodified baseline), resolving strictly on the target Execution Provider (`emulated=False`, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`). Controlled 5-EP `.yaml` ablations and the 297-pair exact-EP re-benchmark baseline (74/80 manifest models exported; `212 ok`, `76 failed`, `4 error`, `5 timeout`, including raw `<1.00x`/SQNR/OOM/timeout gaps and `TPU_MATMUL_DIAG` live proof) are recorded in [docs/model_registry.md Section 9](docs/model_registry.md#9-exact-ep-zero-emulation-re-benchmark--controlled-yaml-ablations-develop-779). Supports deterministic parallel per-site Rust e-graph search via `export_ponnx(..., num_workers=...)` or `MARKAT_EGRAPH_THREADS`, emitting byte-identical `.ponnx` artifacts across worker counts.
- **Structural e-graph depth (`crates/markat-egraph`, `v1.2-dev` measurements):** Lifts `torch.ops.aten.*` and `timm.BatchNormAct2d` ops directly inside `export_ponnx()` (`0 -> 140/140` structural Pareto sites lowered with `0` lowering errors across our 6-model HF audit), adds `50` unified ported rules including horizontal `swiglu_horizontal_fuse` / `geglu_horizontal_fuse` and linear `layernorm`/`rmsnorm` affine absorption, lowers `decomposed_attn` cleanly in FX, reserves precision candidate slots + `c_uniform_base_prec` seeding inside `resolve_ponnx()` (`1.45x–3.04x` Tesla T4 CUDA EP across `mobilenetv3_large_100`, `yolos_tiny`, `deit_small_224`, `clip_vit_base_16`, and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` with `rejected_for_parity=0`; `1.01x–1.25x` interleaved CPU MLAS on vision backbones), spills `>2 GiB` graphs automatically to external `.onnx.data` sidecars (enabling export/validate/spill for `Qwen/Qwen2.5-0.5B-Instruct`, though full multi-eval `resolve_ponnx()` still hits ORT `bad allocation` on a 16 GB laptop and is **not** yet resolved), and fences FP16 RMSNorm reductions in FP32 (`SmolLM2-135M-Instruct` CUDA EP FP16 SQNR: `-5.80 dB -> 70.39 dB`). Known `v1.2-dev` regressions and limits: cross-EP TRT10 evaluations of the CUDA-resolved graph regress below `1.00x` on `yolos-tiny` (`0.480x`), `deit-small` (`0.707x`), `mobilenetv3_large_100` (`0.993x`), and `SmolVLM2-500M-Video-Instruct` (`0.978x`); `hustvl/yolos-tiny` regresses on cross-EP OpenVINO (`0.961x`); `SmolLM2-135M-Instruct` regresses on CPU MLAS (`0.980x`) and cross-EP OpenVINO (`0.983x`), hits Colab T4 12.7 GB CPU RAM (`rc=-9`) during full `resolve_ponnx()`, and collapses to `0.19 dB` under TRT10 global `trt_fp16_enable=True` (which overrides the FP32 RMSNorm fence). See [docs/model_registry.md](docs/model_registry.md#8-v12-e-graph-structural-depth--blocker-fixes-mkt-1836-mkt-1850).
- **Direct ONNX import (`import_onnx_to_ponnx`):** Wraps pre-exported production `.onnx` graphs (such as autonomous-vehicle planners and BEV perception models) into multi-stage `.ponnx` ChoiceGraphs while isolating control-flow, QDQ, and custom-domain plugin ops into singleton chunks.
- **Hardware-in-the-loop resolution (`resolve_ponnx`):** Screens choice groups with Stage-1 successive halving and runs Stage-2 whole-graph coordinate descent on a live runtime oracle, rejecting non-finite outputs and falling back to baseline if slower.
- **Fault bisection & diagnostics (`markat bisect`, `markat benchmark`):** Isolates SQNR/parity regressions in $O(\log N)$ evaluations and measures ONNX Runtime latency directly.
- **Additional utilities (`markat.simplify`):** Calibration-driven static INT8/FP8/INT4 quantization (`SmoothQuant`, `AWQ`, `GPTQ`, `QuaRot`), symbolic dynamic shapes (`torch.export.Dim`), and `meta`-device `safetensors` streaming remain available. Experimental robotics/diffusion helpers (`vectorize_isomorphic_streams`, `hoist_loop_invariant_conditioning`) are synthetic-tested only and not yet benchmarked on real checkpoints. The legacy `unified_egraph_mode=False` setting and direct external calls to legacy `markat.passes.*` functions are deprecated and emit `DeprecationWarning`; see [Deprecations & Migration](docs/user-guide/pipeline.md#deprecations--migration).

## Installation

**Requirements:** Python 3.10+, PyTorch 2.4+, ONNX 1.16+, and ONNX Runtime 1.18+.

```shell
pip install markat-compiler
```

PyPI publishes prebuilt `abi3` wheels bundling the compiled Rust e-graph extension (`markat._egraph_rs`) for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, and `macos-arm64`. Verify the install:

```shell
python -c "import markat; from markat.egraph._rs_bridge import rust_extension_available; print(markat.__version__, rust_extension_available())"
```

### Install from Source (Development)

For development or older Linux distributions without matching prebuilt wheels (e.g., Jetson Orin / Thor on glibc 2.35):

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

The e-graph saturation, rewrite rules, cost model, and Pareto-K DAG extraction engine live in the compiled Rust extension (`markat._egraph_rs`). When installing from source, build it in place with `maturin` (`abi3`, Python 3.10+):

```shell
pip install maturin
maturin develop --release
```

## Quick Start

### 1. PyTorch → `.ponnx` ChoiceGraph → Resolved `.onnx`

```python
import torch
from transformers import AutoModelForImageClassification
import markat
from markat.ponnx import validate_ponnx
from markat.resolve import resolve_ponnx

model = AutoModelForImageClassification.from_pretrained("facebook/deit-small-patch16-224").eval()
x = torch.randn(1, 3, 224, 224)

ponnx_model, report = markat.export_ponnx(
    model,
    (x,),
    enable_precision_choices=True,
    precision_choices=("fp16",),
    output_path="deit.ponnx",
)
assert validate_ponnx(ponnx_model).valid

resolved = resolve_ponnx(
    ponnx_model,
    backend="cuda",  # or "cpu"
    input_feed={"input": x.numpy()},
    budget=20,
    check_output_finite=True,
    output_path="deit.resolved.onnx",
)
print(
    resolved.stage2_result.baseline_stats.p50_ms,
    "->",
    resolved.stage2_result.winning_stats.p50_ms,
)
```

### 2. Existing `.onnx` → Multi-Stage `.ponnx` → Resolved `.onnx`

```python
from markat.ponnx.onnx_importer import import_onnx_to_ponnx
from markat.resolve import resolve_ponnx

ponnx_model, _ = import_onnx_to_ponnx(
    "bevformer_tiny_fixed.onnx",
    precision_choices=("fp16",),
    max_chunk_nodes=64,
)
resolved = resolve_ponnx(
    ponnx_model,
    backend="cuda",
    input_feed=feeds,
    budget=12,
    check_output_finite=True,
    output_path="bevformer.resolved.onnx",
)
```

## Benchmarks

All numbers below are **real runtime measurements** recorded in the living **[Model Registry (`docs/model_registry.md`)](docs/model_registry.md)**. See **[Section 10 (`v1.2.0` Release-Verified Matrix)](docs/model_registry.md#10-release-verified-model-matrix-auto-rendered)** for the current **74-model / 298-pair** zero-emulation, exact-EP release proof (`CUDA` `74/74`, `TRT` `73/73`, `OpenVINO` `73/73`, `CPU/MLAS` `74/74`, `TPU v5e1` `4/4`). Tables below preserve historical `v0.5.0`–`v1.2-dev` measurements and the `develop` `#779` baseline.

### TensorRT EP FP16 (Myelin) vs Markat FP16 on Tesla T4 (`v1.0.0`–`v1.1.0`)

Measured with `onnxruntime-gpu 1.32.0` + TensorRT 10 (`libnvinfer.so.10`, `trt_fp16_enable=True` verified active on all runs):

| Model | Sites | CUDA EP Base | TRT EP FP16 (Myelin) Base | Markat FP16 on TRT EP FP16 | vs Myelin FP16 | vs CUDA Base | SQNR | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `facebook/deit-small-patch16-224` | 15 | `9.717 ms` | `3.346 ms` | **`2.533 ms`** | **1.32x** | **3.84x** | 46.80 dB | 0.999990 |
| `facebook/dinov2-base` | 15 | `18.804 ms` | `6.943 ms` | **`5.813 ms`** | **1.19x** | **3.23x** | 35.59 dB | 0.999910 |
| `facebook/convnext-tiny-224` | 25 | `9.958 ms` | `3.245 ms` | **`2.863 ms`** | **1.13x** | **3.48x** | 45.22 dB | 0.999985 |
| `microsoft/swin-tiny-patch4-window7-224` | 21 | `12.176 ms` | `2.503 ms` | **`2.234 ms`** | **1.12x** | **5.45x** | 50.49 dB | 0.999996 |
| `nvidia/mit-b2` (`512×512`) | 29 | `31.752 ms` | `8.196 ms` | **`7.793 ms`** | **1.05x** | **4.07x** | 42.82 dB | 0.999974 |
| `timm/poolformerv2_s12.sail_in1k` | 45 | `6.497 ms` | `2.530 ms` | **`2.519 ms`** | 1.00x | **2.58x** | 48.20 dB | 0.999994 |
| `WayFormer` Perceiver IO (`B=16`, real weights) | 7 | `23.452 ms` | `5.420 ms` | `5.600 ms` | 0.97x | **4.19x** | 56.68 dB | 0.999999 |

### Head-to-Head vs `onnx/optimizer 0.4.2` (Tesla T4, `CUDAExecutionProvider`, `v0.5.0`–`v1.0.0` Era)

| Model | Baseline `p50` | `onnx/optimizer` `p50` | Markat `p50` | Markat vs `onnx/optimizer` | SQNR | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| `facebook/dinov2-base` | `18.451 ms` | `18.456 ms` (1.00x) | **`6.521 ms`** | **2.83x** | 49.22 dB | 0.999995 |
| `nvidia/mit-b2` (`512×512`) | `29.947 ms` | `30.047 ms` (1.00x) | **`15.603 ms`** | **1.93x** | 43.03 dB | 0.999975 |
| `AXERA-TECH/bevformer_tiny_fixed.onnx` (23 sites) | `211.158 ms` | `212.353 ms` (0.99x) | **`134.762 ms`** | **1.58x** | 68.55 dB | 1.000000 |
| `facebook/convnext-tiny-224` | `10.526 ms` | `7.373 ms` (1.43x) | **`4.636 ms`** | **1.59x** | 45.08 dB | 0.999984 |
| `microsoft/swin-tiny-patch4-window7-224` | `12.076 ms` | `6.819 ms` (1.77x) | **`5.414 ms`** | **1.26x** | 54.72 dB | 0.999998 |

### Autonomous Vehicle Perception, Prediction & Planning (Tesla T4, `CUDAExecutionProvider`, `v0.5.0`–`v1.0.0` Era)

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

### OpenVINO EP (CPU) & MLAS (Windows Local CPU)

**CPU-native INT8 diagnostic `cand_last` candidates (`v1.1.0`)** measured locally with `onnxruntime-openvino 1.24.1` + `openvino 2025.4.1` (`OpenVINOExecutionProvider` with `device_type="CPU"` verified active), comparing FP32 baseline candidate `0` against pinned **`cand_last`** `int8_dynamic` (`DynamicQuantizeLinear + MatMulInteger`) on ORT MLAS and calibrated **`cand_last`** `int8_static_qdq` (`uint8` asymmetric activation + `int8` per-channel weight, depthwise `Conv` kept FP32) on OpenVINO EP (**not** monotonic `resolve_ponnx()` Stage-2 winners):

| Model | MLAS Base | MLAS `int8_dynamic` | MLAS SQNR | OpenVINO Base | OpenVINO `int8_static_qdq` | OV SQNR | OV Cosine | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `facebook/convnext-tiny-224` | `40.574 ms` | **`35.817 ms` (1.13x)** | 16.87 dB | `21.040 ms` | **`9.530 ms` (2.21x)** | 17.36 dB | 0.991054 | `True` |
| `microsoft/swin-tiny-patch4-window7-224` | `56.523 ms` | **`34.992 ms` (1.62x)** | 13.26 dB | `19.859 ms` | **`10.751 ms` (1.85x)** | 13.79 dB | 0.980671 | `True` |
| `facebook/deit-small-patch16-224` | `32.315 ms` | `38.857 ms` (0.83x) | 17.22 dB | `65.500 ms` | **`45.162 ms` (1.45x)** | 18.37 dB | 0.992925 | `True` |
| `facebook/dinov2-base`* | `145.951 ms` | **`76.969 ms` (1.90x)** | 0.54 dB | `516.991 ms` | **`131.569 ms` (3.93x)** | 0.57 dB | 0.533053 | `True` |

*(For reference, unconstrained all-FP16 regresses on MLAS x86 CPU at `0.51x–0.90x`; on OpenVINO EP it reached `1.13x` on `swin-tiny` and `0.92x–1.01x` on the other three. `int8_dynamic` enforces `qdq_safe=True` so adjacent weight pairs satisfy `|w_q[2k]|+|w_q[2k+1]| <= 128` for AVX2 `vpmaddubsw` safety. \*`dinov2-base` low SQNR is inherent to per-tensor activation quantization on outlier channels; enforce `min_sqnr_db` in `resolve_ponnx()` to fall back to FP32. On ORT `1.32.0` MLAS via `examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep cpu`, Markat FP16 measured `67.059 -> 45.960 ms` (`1.46x`, `53.26 dB`, `cos=0.999999`, `True`).)*

### Expanded Robotics, Detection, SLAM, Audio & Edge Highlights (EPIC 20, `v1.1.x` / `epic20-dev`)

Across object detection, embodied manipulation policies (`lerobot`), visual SLAM matchers, 3D metric depth, segmentation, human pose, compact VLMs, audio/speech, time-series telemetry, and on-device SLMs, **38 unique real-weight Hugging Face models** verified `valid_ponnx=True` (ORT MLAS CPU), **35 unique** verified on OpenVINO EP CPU (`ov_active=True`), and **34 unique** verified on Tesla T4 CUDA EP + TensorRT 10 EP FP16 (`trt_active_base=True`, `trt_active_markat=True`):

| Model | Domain | T4 TRT vs Myelin / vs CUDA | OpenVINO EP (`int8_static_qdq`) | MLAS (`int8_dynamic`) |
|---|---|---:|---:|---:|
| `hustvl/yolos-tiny` | Object Detection | **1.66x / 5.43x** (`50.88 dB`) | **1.67x** (`29.15 dB`) | **1.63x** (`30.38 dB`) |
| `lerobot/smolvla_base` (`vision_model`) | Embodied VLA | **1.38x / 4.29x** (`40.46 dB`) | **1.18x** (`10.94 dB`) | **2.03x** (`12.96 dB`) |
| `openai/clip-vit-base-patch16` (`vision_model`) | Vision-Language | **1.16x / 3.39x** (`32.65 dB`) | **2.88x** (`9.20 dB`) | **2.34x** (`9.51 dB`) |
| `timm/mobilenetv3_large_100.ra_in1k` | Mobile CNN | **1.17x / 2.34x** (`47.49 dB`) | **1.52x** (`19.74 dB`) | `0.82x` (`40.67 dB`) |
| `ETH-CVG/lightglue_superpoint` (matcher, `N=128`) | Visual SLAM | **1.00x / 2.23x** (`29.07 dB`) | **3.73x** (`18.94 dB`) | **2.13x** (`21.73 dB`) |
| `lerobot/act_aloha_sim_transfer_cube_human` | Manipulation Policy | `0.88x` / **2.76x** (`54.07 dB`) | **2.52x** (`28.64 dB`) | **2.02x** (`35.85 dB`) |
| `lerobot/act_aloha_sim_insertion_human` | Manipulation Policy | `0.96x` / **3.10x** (`44.65 dB`) | **2.93x** (`18.17 dB`) | `0.82x` (`31.85 dB`) |
| `laion/clap-htsat-unfused` (`audio_model`) | Edge Audio | **1.03x / 4.68x** (`39.30 dB`) | **2.19x** (`16.40 dB`) | **1.95x** (`17.81 dB`) |
| `amazon/chronos-t5-tiny` (`encoder`) | Time-Series | **1.02x / 2.60x** (`55.45 dB`) | **8.92x** (`33.87 dB`) | `0.99x` (`34.07 dB`) |
| `facebook/mask2former-swin-tiny-coco-panoptic` | Panoptic Seg. | `0.94x` / **3.73x** (`47.59 dB`) | **1.14x** (`26.71 dB`) | `0.86x` (`26.39 dB`) |

See **[`docs/model_registry.md`](docs/model_registry.md)** for the full living registry including all 38 EPIC 20 models, the 22+ vision/dense-prediction matrix, NVIDIA L4, Google TPU `v5e1` (JAX/XLA), and known open gaps.

## Examples

Runnable scripts live under [`examples/`](examples/):

| Example | Script | Notes |
|---|---|---|
| **`.ponnx` Vision Benchmark** (TensorRT EP FP16, CUDA EP, or CPU/MLAS) | [`examples/ponnx_vision_demo.py`](examples/ponnx_vision_demo.py) | `--model facebook/deit-small-patch16-224 --ep trt-fp16 \| cuda \| cpu` |
| **`.ponnx` AV ONNX Import & Resolve** (BEVFormer / Diffusion Planner) | [`examples/ponnx_av_onnx_demo.py`](examples/ponnx_av_onnx_demo.py) | `--repo AXERA-TECH/bevformer --file bevformer_tiny_fixed.onnx --backend cuda` |
| ResNet-18 Static INT8 QDQ (`markat.simplify`) | [`examples/resnet_int8_demo.py`](examples/resnet_int8_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/01_resnet18_int8.ipynb) |
| ViT Static INT8 + AWQ & GPTQ (`markat.simplify`) | [`examples/vit_demo.py`](examples/vit_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/02_vit_awq_gptq.ipynb) |
| Diffusion policy hoisting (experimental synthetic demo) | [`examples/diffusion_demo.py`](examples/diffusion_demo.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/03_diffusion_bundle.ipynb) |

## Command-Line Interface

```shell
markat verify-ponnx model.ponnx
markat resolve model.ponnx --backend cuda --budget 20 --output model.resolved.onnx
markat benchmark model.onnx --warmup 10 --iters 50
markat bisect policy.pt --threshold 30 --example-inputs 1,16,7
```

(`python -m markat.cli ...` is equivalent.)

## Targets

| Target | Execution Provider | Status |
|---|---|---|
| NVIDIA Tesla T4 / L4 | `TensorrtExecutionProvider` FP16 & `CUDAExecutionProvider` | **Measured** (see `docs/model_registry.md`) |
| Google TPU `v5e1` | JAX / XLA | **Measured** (see `docs/model_registry.md`) |
| Intel OpenVINO (CPU) | `OpenVINOExecutionProvider` (`openvino 2025.4.1`) | **Measured** (see `docs/model_registry.md`) |
| CPU | `CPUExecutionProvider` (MLAS) | **Measured** (see `docs/model_registry.md`) |
| Jetson Orin (`SM87`) / Thor (`SM100`), Qualcomm QNN HTP | `TargetBackendProfile` static priors | Unmeasured on physical hardware |

## Documentation

Full documentation is configured for Read the Docs in [`.readthedocs.yaml`](.readthedocs.yaml) and [`docs/`](docs/).

```shell
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

## Testing

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
python scripts/policy_check.py
```

CI enforces the 95.0% branch coverage floor (`pyproject.toml`), 95% patch coverage (`diff-cover`), policy checks (`scripts/policy_check.py`), mandatory `## Docs & README Check` and `## Phase 5 Review` PR-body gates, Rust `cargo fmt`/`clippy`/`test`, and `abi3` wheel builds.

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md) before opening a pull request. If you use Markat in academic work, see [CITATION.cff](CITATION.cff).

## License

Markat is licensed under **Apache-2.0 for everyone except Anthropic, PBC / Claude** (see the **No-Claude Addendum (Version 1.0)** in [LICENSE](LICENSE); source-available, not OSI-approved). Attribution notices are in [NOTICE](NOTICE).

Copyright 2026 Athrva Pandhare.
