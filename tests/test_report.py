"""Tests for the deterministic simplification report surface."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

import markat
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


def test_fidelity_metrics_preserve_finite_and_cap_conventions() -> None:
    exact = FidelityMetrics.compute(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
    assert exact.sqnr_db == 120.0
    assert exact.cosine_similarity == pytest.approx(1.0, abs=1e-6)
    assert exact.max_abs_error == 0.0

    ordinary = FidelityMetrics.compute(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.1]))
    assert ordinary.sqnr_db == pytest.approx(20.0, abs=1e-4)
    assert ordinary.relative_l2_error == pytest.approx(0.1, abs=1e-6)

    zero_ref = FidelityMetrics.compute(torch.tensor([0.0]), torch.tensor([1.0]))
    assert zero_ref.sqnr_db == 0.0
    assert zero_ref.cosine_similarity == 0.0

    # Identical large finite tensors: the float32 norm overflows to inf,
    # but the diff is exactly zero, so the exact-match cap still applies.
    large_exact = FidelityMetrics.compute(
        torch.tensor([3e38, 3e38]), torch.tensor([3e38, 3e38])
    )
    assert large_exact.sqnr_db == 120.0
    assert large_exact.relative_l2_error == 0.0


def test_fidelity_metrics_nonfinite_diff_reports_failure_without_raising() -> None:
    """Overflow/NaN diffs must fail closed as -inf SQNR, never raise or leak NaN.

    ``-inf`` is the codebase's existing failure sentinel (the comparison
    gates default to it for missing fidelity): it fails the planner's
    ``>= min_sqnr_db`` check and the corpus ``< floor`` check, whereas a
    NaN SQNR would silently pass the latter.
    """
    inf = float("inf")
    cases = {
        # Finite reference, overflowing approximation: diff_norm is inf and
        # the pre-fix ratio ``ref_norm / diff_norm`` is 0.0, so
        # ``math.log10(0.0)`` raised ValueError out of ``simplify()``.
        "inf_approx": (torch.tensor([1.0, 2.0]), torch.tensor([inf, 2.0])),
        # NaN approximation: diff_norm is NaN and the ratio is NaN.
        "nan_approx": (torch.tensor([1.0, 2.0]), torch.tensor([float("nan"), 2.0])),
        # Infinite reference against a finite approximation.
        "inf_ref": (torch.tensor([inf, 2.0]), torch.tensor([1.0, 2.0])),
        # Identical infinite tensors: inf - inf is NaN, not an exact match.
        "both_inf": (torch.tensor([inf, 2.0]), torch.tensor([inf, 2.0])),
        # NaN reference against a finite approximation.
        "nan_ref": (torch.tensor([float("nan"), 2.0]), torch.tensor([1.0, 2.0])),
    }
    for name, (ref, approx) in cases.items():
        metrics = FidelityMetrics.compute(ref, approx)
        assert metrics.sqnr_db == float("-inf"), name
        assert metrics.relative_l2_error == inf, name
        assert metrics.cosine_similarity == 0.0, name
        assert not math.isnan(metrics.sqnr_db), name
        summary = SimplificationReport(fidelity=metrics).summary()
        assert "SQNR=-inf dB" in summary, name


def test_fidelity_metrics_overflow_ref_norm_reports_failure_without_raising() -> None:
    """A float32-overflowed ref_norm (inf) with a finite diff must fail closed.

    Here ``ref_norm`` overflows to inf in the float32 norm while
    ``diff_norm`` stays finite, so the SQNR ratio is +inf: unguarded, that
    reported ``sqnr_db=+inf`` with ``relative_l2_error=0.0`` and passed
    every downstream ``>=`` / ``< floor`` gate despite a true SQNR of ~6 dB.
    """
    metrics = FidelityMetrics.compute(
        torch.tensor([2e19, 0.0]), torch.tensor([1e19, 0.0])
    )
    assert metrics.sqnr_db == float("-inf")
    assert metrics.relative_l2_error == float("inf")


class _Fp16OverflowFold(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("c1", torch.tensor(300.0, dtype=torch.float16))
        self.register_buffer("c2", torch.tensor(300.0, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.c1) * self.c2


def test_simplify_preserves_finite_fp16_overflow_chain() -> None:
    """Cross-defect interaction (MKT-1303 x MKT-1304): simplify completes.

    Pre-D2, constant folding reassociated 300*300 in fp16 to an inf
    constant, the simplified output overflowed to inf, and the MKT-1304
    metric guard reported -inf. MKT-1303's ``mul_const_assoc`` refusal now
    keeps the sequential fp16 evaluation (0.1*300=30, *300=9000), which is
    finite and bit-exact vs eager, so fidelity reports the 120 dB
    exact-match cap. The crash path itself remains pinned by the direct
    ``FidelityMetrics.compute`` unit cases above.
    """
    x = torch.tensor([[0.1, 0.2]], dtype=torch.float16)
    config = markat.SimplificationConfig(
        quantization=markat.QuantizationConfig(enabled=False)
    )
    model = _Fp16OverflowFold().eval()
    gm, report = markat.simplify(model, example_inputs=x, config=config)

    assert report is not None
    assert report.fidelity is not None
    assert report.fidelity.sqnr_db == 120.0
    assert report.fidelity.max_abs_error == 0.0
    with torch.no_grad():
        out = gm(x)
    assert torch.isfinite(out).all().item()
    assert out.tolist() == [[9000.0, 18000.0]]
    assert torch.equal(out, model(x))
