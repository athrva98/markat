# Profiler-Guided TensorRT 10 + CUPTI E-Graph Optimization (`EPIC 21` / `v1.3.0`)

## Overview

In `v1.2.0`, Markat achieved **74/74 OK** on native `TensorrtExecutionProvider` with zero regressions, yet **71/74** models stayed at `1.00x` vs Myelin FP16 (max `1.012x`). Rather than blindly adding e-graph passes, EPIC 21 (`#787`) measures where time actually goes inside every model using:

1. **TensorRT 10 `IEngineInspector` (`ProfilingVerbosity.DETAILED`, `LayerInformationFormat.JSON`) + `trt.IProfiler`** for exact per-layer median timings, kernel tactics, precision/format transitions, and source ONNX node metadata.
2. **CUPTI GPU hardware activity** (`nsys` SQLite export / `torch.profiler` Kineto CUDA traces, clearly recording `cupti_collector` without fabricating metrics) to look inside fused Myelin `ForeignNode` kernels and capture launch counts and `Memcpy` byte overhead.
3. **Closed-loop native Rust e-graph targeting:** Every rewrite PR under `#783` / `#784` / `#785` / `#786` lives directly inside `crates/markat-egraph` (so `.ponnx` `resolve_ponnx()` auto-tunes over structural and precision candidates jointly), maps to a measured bottleneck category (`REFORMAT_THRASH`, `CAST_FUSION_BARRIER`, `GELU_ERF_CAST_BARRIER`, `FP32_FALLBACK_CONV`, `UNFUSED_ATTENTION`, `UNFUSED_HORIZONTAL_GEMM`, `NORM_BARRIER`, `UNFUSED_POINTWISE_OR_SHAPE`, `INT8_ELIGIBLE_COMPUTE_BOUND`), and must prove both a `diff_trt_profiles()` reduction and real native `TensorrtExecutionProvider` speedup with strict parity (`>= 35.0 dB` SQNR, `>= 0.999` cosine).

## Components

- `src/markat/benchmark/trt_profiler.py`: Parsers, live `profile_onnx_trt()`, 9-class bottleneck classifier, `diff_trt_profiles()`, and `markat-trt-profile/v1` schema.
- `scripts/profile_trt_corpus.py`: Local profiling (`--mode local`), cross-corpus Pareto aggregation (`--mode aggregate`), and before/after profile diffing (`--mode diff`).
- `crates/markat-egraph/src/rules.rs` (`TRT_STRUCTURAL_RULE_NAMES`): Five native Rust e-graph rules discovered during saturation and exposed through `.ponnx` `ChoiceSite`s:
  - `gelu_exact_to_gelu_tanh` (bridge rule; lowered as pure FP16-safe `Mul + Add + Tanh` with zero `Pow` in `src/markat/ponnx/exporter.py` and `src/markat/egraph/pass_runner.py` to avoid TensorRT 10 PWN `Pow` fusion failures on `sm_75`).
  - `grouped_depthwise_multiplier_split` and `grouped_depthwise_multiplier_split_bias` (bridge rules splitting `out = G * M, groups = G` grouped convolutions into `M` pure depthwise convolutions plus channel interleave).
  - `parallel_conv2d_reparam` (shrinking rule folding same-stride/dilation/groups parallel conv branches into one kernel and composing with `conv_bn_fold` and `grouped_depthwise_multiplier_split_bias`).
  - `conv2d_identity_skip_reparam` (shrinking rule folding stride-1 same-padding `Conv(x) + x` identity skips into the center kernel tap).
- `crates/markat-egraph/src/lazy_weights.rs` & `src/markat/egraph/lazy_weights.py`: Three matching symbolic lazy weight ops (`w_dw_slice`, `w_conv_pad_sum`, `w_conv_add_identity`), expanding `SYMBOLIC_WEIGHT_OPS` from 20 to 23 with exact Rust/Python metadata and materializer parity.
- `crates/markat-egraph/src/cost.rs` & `src/markat/ponnx/exporter.py`: 5-axis `CostVec` pricing for `gelu`, `gelu_tanh`, and multiplier `conv2d` so Pareto-K extraction surfaces baseline and lower-launch/zero-cast-barrier structural alternatives into `.ponnx`.

## Exact-EP Safety Invariant

Profiling guides optimization discovery only; winning candidates and speedup claims are always verified strictly on native `TensorrtExecutionProvider` (`emulated=False`, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`).

## Measured Tesla T4 TensorRT 10.16 Before/After Results

All measurements below were captured on a live NVIDIA Tesla T4 (`sm_75`, TensorRT `10.16.1.11`, ONNX Runtime `1.23.2`, `cupti_collector="kineto_cuda"`, `emulated=False`, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`) against native TensorRT 10 Myelin FP16 using interleaved ORT `TensorrtExecutionProvider` p50 timing (5 pairs, 10 warmup, 25 timed iters).

### End-to-End Native Rust E-Graph `resolve_ponnx()` Results (`gate2_v5` & `gate2_v6`)

| Model | Run | ORT TRT p50 (ms) | ORT Speedup | `IProfiler` Layer (ms) | Layer Speedup | CUPTI Kernel (ms) | Launches | SQNR (dB vs CPU FP32) | Cosine | Active Native E-Graph Rewrites |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fastvit_t8` | `v6` (`20760ff`) | `10.787 -> 2.115` | **`5.100x`** | `16.370 -> 1.435` | **`11.408x`** | `8.963 -> 1.017` (**`8.813x`**) | `1590 -> 168` (`-89.4%`) | `35.85` | `0.999941` | `grouped_depthwise_split+parallel_conv_reparam+gelu_erf_to_tanh` (3), `grouped_depthwise_split+gelu_erf_to_tanh` (1), `gelu_erf_to_tanh` (11) |
| `convnext_tiny_224` | `v5` (`536b701`) | `2.047 -> 1.744` | **`1.174x`** | `3.220 -> 3.138` | **`1.026x`** | `2.786 -> 2.744` (`1.015x`) | `137 -> 125` (`-12`) | `43.93` | `0.999981` | `gelu_erf_to_tanh` (18) |
| `wayformer_perceiver_b64` | `v6` (`20760ff`) | `8.112 -> 7.720` | **`1.051x`** | `4.644 -> 4.255` | **`1.091x`** | `4.581 -> 4.172` (`1.098x`) | `20 -> 18` (`-2`) | `57.30` | `0.999999` | `gelu_erf_to_tanh` (2) |

All three native Rust e-graph winners ran strictly FP16 (`qdq=False`, `int8_layers=0`), passed `>= 35.0 dB` SQNR and `>= 0.999` cosine directly against CPU FP32, and achieved zero CPU fallback.

### Explicit-INT8 QDQ Ablation (`gate2_v2`)

| Model | Probe | Layer (ms) | Speedup vs FP16 | SQNR (dB vs CPU FP32) | Cosine | IMMA/INT8 Tactic Layers | Parity Gate Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wayformer_perceiver_b64` | `gelu_erf_to_tanh` + calibrated `int8_static_qdq` | `3.922` | `1.014x` | `34.64` | `0.999830` | `8` (`sm75_xmma_gemm_i8f32_i8i32_f32`, `turing_int8_i8816cudnn_int8`) | Rejected (`< 35.0 dB` floor) |
| `fastvit_t8` | `uniform_int8` probe | — | — | — | — | — | TRT 10 serialized engine build failed (`fastvit_t8_uniform_int8.onnx`); dropped safely |

*(Full 74-model / 5-EP exact-EP registry proof is regenerated separately in the `v1.3.0` release PR.)*
