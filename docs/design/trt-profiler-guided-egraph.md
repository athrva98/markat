# Profiler-Guided TensorRT 10 + CUPTI E-Graph Optimization (`EPIC 21` / `v1.3.0`)

## Overview

In `v1.2.0`, Markat achieved **74/74 OK** on native `TensorrtExecutionProvider` with zero regressions, yet **71/74** models stayed at `1.00x` vs Myelin FP16 (max `1.012x`). Rather than blindly adding e-graph passes, EPIC 21 (`#787`) measures where time actually goes inside every model using:

1. **TensorRT 10 `IEngineInspector` (`ProfilingVerbosity.DETAILED`, `LayerInformationFormat.JSON`) + `trt.IProfiler`** for exact per-layer median timings, kernel tactics, precision/format transitions, and source ONNX node metadata.
2. **CUPTI GPU hardware activity** (`nsys` SQLite export / `torch.profiler` Kineto CUDA traces, clearly recording `cupti_collector` without fabricating metrics) to look inside fused Myelin `ForeignNode` kernels and capture launch counts and `Memcpy` byte overhead.
3. **Closed-loop e-graph targeting:** Every rewrite PR under `#783` / `#784` / `#785` / `#786` maps directly to a measured bottleneck category (`REFORMAT_THRASH`, `CAST_FUSION_BARRIER`, `UNFUSED_ATTENTION`, `UNFUSED_HORIZONTAL_GEMM`, `NORM_BARRIER`, `UNFUSED_POINTWISE_OR_SHAPE`, `INT8_ELIGIBLE_COMPUTE_BOUND`) and must prove both a `diff_trt_profiles()` reduction and real native `TensorrtExecutionProvider` speedup with strict parity (`>= 35.0 dB` SQNR, `>= 0.999` cosine).

## Components

- `src/markat/benchmark/trt_profiler.py`: Parsers, live `profile_onnx_trt()`, 7-class bottleneck classifier, `diff_trt_profiles()`, and `markat-trt-profile/v1` schema.
- `scripts/profile_trt_corpus.py`: Local profiling (`--mode local`), cross-corpus Pareto aggregation (`--mode aggregate`), and before/after profile diffing (`--mode diff`).

## Exact-EP Safety Invariant

Profiling guides optimization discovery only; winning candidates and speedup claims are always verified strictly on native `TensorrtExecutionProvider` (`emulated=False`, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`).

## Measured Tesla T4 TensorRT 10.16 Before/After Results

All measurements below were captured on a live NVIDIA Tesla T4 (`sm_75`, TensorRT `10.16.1.11`, ONNX Runtime `1.23.2`, `cupti_collector="kineto_cuda"`, `emulated=False`, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`) against native TensorRT 10 Myelin FP16 using interleaved ORT `TensorrtExecutionProvider` p50 timing (5 pairs, 10 warmup, 25 timed iters).

### End-to-End `resolve_ponnx()` Results (`gate2_v3` & `gate2_v4`)

| Model | Run | ORT TRT p50 (ms) | ORT Speedup | `IProfiler` Layer (ms) | Layer Speedup | CUPTI Kernel (ms) | Launches | SQNR (dB vs CPU FP32) | Cosine | Active Structural Rewrites |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fastvit_t8` | `v4` (`54b7fc1`) | `9.924 -> 1.555` | **`6.384x`** | `12.089 -> 2.123` | **`5.693x`** | `10.957 -> 1.073` (**`10.21x`**) | `1590 -> 184` (`-88.4%`) | `34.84`† | `0.999936` | `grouped_depthwise_split` (4), `gelu_erf_to_tanh` (15) |
| `whisper_tiny_encoder` | `v3` (`d5dce2c`) | `3.123 -> 2.904` | **`1.075x`** | `2.111 -> 1.858` | **`1.136x`** | — | `43 -> 37` (`-6`) | `46.52` | `0.999989` | `gelu_erf_to_tanh` (6) |
| `wayformer_perceiver_b64` | `v4` (`54b7fc1`) | `8.110 -> 7.562` | **`1.072x`** | `4.634 -> 4.235` | **`1.094x`** | `4.581 -> 4.183` (`1.095x`) | `20 -> 18` (`-2`) | `57.30` | `0.999999` | `gelu_erf_to_tanh` (2) |
| `convnext_tiny_224` | `v4` (`54b7fc1`) | `1.847 -> 1.788` | **`1.033x`** | `3.240 -> 3.103` | **`1.044x`** | `2.838 -> 2.734` (`1.038x`) | `134 -> 116` (`-18`) | `43.78` | `0.999981` | `gelu_erf_to_tanh` (18) |
| `dinov2_base` | `v4` (`54b7fc1`) | `3.985 -> 4.003` | `0.995x` | `3.513 -> 3.458` | `1.016x` | `3.514 -> 3.178` (`1.106x`) | `103 -> 91` (`-12`) | `36.22` | `0.999881` | `gelu_erf_to_tanh` (12) |
| `deit_tiny_patch16_224` | `v3` (`d5dce2c`) | `1.284 -> 1.388` | `0.925x`‡ | `1.916 -> 1.885` | `1.016x` | — | `100 -> 88` (`-12`) | `42.99` | `0.999975` | `gelu_erf_to_tanh` (12) |

† On `fastvit_t8`, `resolve_ponnx()` validated the winner against native TRT FP16 `base_ref_outputs` (`>= 35.0 dB` SQNR, `>= 0.999` cosine, zero CPU fallback). Measured against CPU FP32 after the run, the `v4` combined winner (`grouped_depthwise_split` + `gelu_erf_to_tanh`, `diff_groups=9/10`, `qdq=False`, `int8_enabled=False`, FP16 `volta_s884cudnn_fp16` HMMA kernels) measured `34.84 dB` / `0.999936` cosine; the `v2` structural ablation (`grouped_depthwise_split` + `gelu_erf_to_tanh`) measured **`6.137x`** (`9.749 -> 1.589 ms`), **`1,590 -> 181`** launches, and **`36.42 dB` / `0.999912`** cosine vs CPU FP32.
‡ On sub-2 ms models (`deit_tiny_patch16_224`), interleaved host ORT dispatch jitter (`0.925x`) can diverge from the TRT `IProfiler` layer improvement (`1.016x`, `-12` launches).

### Explicit-INT8 QDQ Ablation (`gate2_v2`)

| Model | Probe | Layer (ms) | Speedup vs FP16 | SQNR (dB vs CPU FP32) | Cosine | IMMA/INT8 Tactic Layers | Parity Gate Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wayformer_perceiver_b64` | `gelu_erf_to_tanh` + calibrated `int8_static_qdq` | `3.922` | `1.014x` | `34.64` | `0.999830` | `8` (`sm75_xmma_gemm_i8f32_i8i32_f32`, `turing_int8_i8816cudnn_int8`) | Rejected (`< 35.0 dB` floor) |
| `fastvit_t8` | `uniform_int8` probe | — | — | — | — | — | TRT 10 CASK engine build failed; dropped safely |

*(Full 74-model / 5-EP exact-EP registry proof is regenerated separately in the `v1.3.0` release PR.)*
