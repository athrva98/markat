"""Tests for the deterministic simplification report surface."""

from __future__ import annotations

import pytest

from markat.report import FidelityMetrics, GraphStats, SimplificationReport


def test_summary_reports_only_deterministic_counts() -> None:
    report = SimplificationReport(
        before=GraphStats(
            num_nodes=10,
            num_call_ops=6,
            estimated_flops=1_000_000.0,
            estimated_mem_bytes=4096.0,
            parameter_bytes=8192.0,
        ),
        after=GraphStats(
            num_nodes=4,
            num_call_ops=2,
            estimated_flops=250_000.0,
            estimated_mem_bytes=2048.0,
            parameter_bytes=2048.0,
        ),
        fidelity=FidelityMetrics(
            max_abs_error=0.0,
            mean_abs_error=0.0,
            relative_l2_error=0.0,
            cosine_similarity=1.0,
            sqnr_db=120.0,
        ),
    )

    summary = report.summary()
    assert "Call Ops:        6 -> 2" in summary
    assert "FLOPs:" in summary and "75.0% reduction" in summary
    assert "Param Memory:" in summary and "4.00x compression" in summary
    assert "Fidelity:" in summary
    # No fabricated latency or speedup line of any kind.
    assert "Latency" not in summary
    assert "speedup" not in summary.lower()
    assert " ms" not in summary


def test_report_ratios_handle_zero_baselines() -> None:
    report = SimplificationReport(
        before=GraphStats(estimated_flops=0.0, parameter_bytes=1024.0),
        after=GraphStats(estimated_flops=10.0, parameter_bytes=0.0),
    )
    # A zero baseline cannot report a reduction or a compression ratio.
    assert report.flop_reduction_ratio == 0.0
    assert report.memory_compression_ratio == 1.0


def test_report_has_no_latency_or_speedup_channel() -> None:
    assert not hasattr(GraphStats(), "estimated_latency_ms")
    assert not hasattr(SimplificationReport(), "estimated_speedup")
    with pytest.raises(TypeError):
        GraphStats(estimated_latency_ms=1.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SimplificationReport(estimated_speedup=2.0)  # type: ignore[call-arg]
