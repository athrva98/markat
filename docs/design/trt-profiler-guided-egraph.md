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
