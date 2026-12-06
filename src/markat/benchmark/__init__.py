# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Measured ONNX Runtime benchmark harness.

Every number produced here is measured on the machine that runs the
benchmark: the artifact is loaded by ONNX Runtime, warmed up, and timed with
:func:`time.perf_counter`. Nothing is estimated from the cost model.
"""

from markat.benchmark.runner import (
    BenchmarkResult,
    benchmark_onnx_artifact,
    benchmark_simplified,
)

__all__ = [
    "BenchmarkResult",
    "benchmark_onnx_artifact",
    "benchmark_simplified",
]
