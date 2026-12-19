# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Measured ONNX Runtime benchmark harness.

Every number produced here is measured on the machine that runs the
benchmark: the artifact is loaded by ONNX Runtime, warmed up, and timed with
:func:`time.perf_counter`. Nothing is estimated from the cost model.
"""

from markat.benchmark.oracle import (
    ORACLE_PRESETS,
    JaxXlaOracle,
    LatencyComparison,
    LatencyStats,
    MockRuntimeOracle,
    OraclePreset,
    OrtEpOracle,
    RemoteHilOracle,
    RuntimeOracle,
    TrtexecOracle,
    compare_latencies,
    compute_latency_stats,
    create_oracle,
)
from markat.benchmark.profiler_attribution import (
    CostVec,
    KernelTiming,
    OnlineCostSurrogate,
    attribute_timings_to_sites,
    fallback_stage1_latency_ordering,
    parse_ort_profile_trace,
    parse_trtexec_profile_trace,
    rank_groups_with_optional_profile,
)
from markat.benchmark.runner import (
    BenchmarkResult,
    benchmark_onnx_artifact,
    benchmark_simplified,
)

__all__ = [
    "BenchmarkResult",
    "CostVec",
    "JaxXlaOracle",
    "KernelTiming",
    "LatencyComparison",
    "LatencyStats",
    "MockRuntimeOracle",
    "ORACLE_PRESETS",
    "OnlineCostSurrogate",
    "OraclePreset",
    "OrtEpOracle",
    "RemoteHilOracle",
    "RuntimeOracle",
    "TrtexecOracle",
    "attribute_timings_to_sites",
    "benchmark_onnx_artifact",
    "benchmark_simplified",
    "compare_latencies",
    "compute_latency_stats",
    "create_oracle",
    "fallback_stage1_latency_ordering",
    "parse_ort_profile_trace",
    "parse_trtexec_profile_trace",
    "rank_groups_with_optional_profile",
]
