"""Tests for streaming histogram calibration and MSE/KL activation ranges (MKT-304)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import (
    ActivationCalibrator,
    CalibrationProfiler,
    StreamingHistogram,
)
from markat.quantization.ops import StaticINT8QDQLinear


def _sqnr_db(x: torch.Tensor, clip: float) -> float:
    scale = clip / 127.0
    q = torch.clamp(torch.round(x / scale), -128, 127) * scale
    mse = float((x - q).pow(2).mean())
    return 10.0 * math.log10(float(x.pow(2).mean()) / mse) if mse > 0 else float("inf")


def _laplace(gen: torch.Generator, n: int = 200_000) -> torch.Tensor:
    u = torch.rand(n, generator=gen) - 0.5
    return -torch.sign(u) * torch.log(1.0 - 2.0 * u.abs())


def _swiglu(gen: torch.Generator, n: int = 200_000) -> torch.Tensor:
    return F.silu(torch.randn(n, generator=gen) * 2.0) * torch.randn(n, generator=gen)


def _hist(x: torch.Tensor) -> StreamingHistogram:
    h = StreamingHistogram()
    h.update(x)
    return h


def test_mse_grid_beats_percentile_on_heavy_tails() -> None:
    for make in (_laplace, _swiglu):
        gen = torch.Generator().manual_seed(0)
        x = make(gen)
        h = _hist(x)
        mse_range = h.finalize(ActivationCalibrator.MSE_GRID)
        pct_range = h.finalize(ActivationCalibrator.PERCENTILE, percentile=0.9995)
        delta = _sqnr_db(x, mse_range.amax) - _sqnr_db(x, pct_range.amax)
        assert delta >= 1.5, f"MSE_GRID delta {delta:.2f} dB < 1.5 dB"


def test_mse_grid_no_regression_on_light_tail() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(200_000, generator=gen)
    h = _hist(x)
    mse_range = h.finalize(ActivationCalibrator.MSE_GRID)
    pct_range = h.finalize(ActivationCalibrator.PERCENTILE, percentile=0.9995)
    assert _sqnr_db(x, mse_range.amax) >= _sqnr_db(x, pct_range.amax) - 0.5


def test_streaming_constant_memory_and_welford() -> None:
    gen = torch.Generator().manual_seed(7)
    h = StreamingHistogram()
    batches = [torch.randn(64, 32, generator=gen) for _ in range(1000)]
    h.update(batches[0])
    size_after_one = h.state_nbytes
    for batch in batches[1:]:
        h.update(batch)
    assert h.num_bins == 2048
    assert h.counts.shape == (2048,)
    assert h.state_nbytes == size_after_one
    assert h.count == 1000 * 64 * 32
    all_x = torch.cat([b.reshape(-1) for b in batches])
    # Welford batch-combine order differs from one-shot torch summation;
    # documented float tolerance is absolute for the (near-zero) mean.
    assert h.mean == pytest.approx(float(all_x.double().mean()), abs=1e-9)
    assert h.variance == pytest.approx(float(all_x.double().var(unbiased=False)), rel=1e-9, abs=1e-12)


def test_chunking_determinism_exact_ranges() -> None:
    gen = torch.Generator().manual_seed(11)
    x = _laplace(gen, 50_000)
    one = _hist(x)
    chunked = StreamingHistogram()
    for chunk in x.chunk(17):
        chunked.update(chunk)
    shuffled = StreamingHistogram()
    perm = torch.randperm(x.numel(), generator=gen)
    for chunk in x[perm].chunk(13):
        shuffled.update(chunk.reshape(-1))
    for calibrator in (
        ActivationCalibrator.MSE_GRID,
        ActivationCalibrator.ENTROPY_KL,
        ActivationCalibrator.PERCENTILE,
    ):
        for asymmetric in (False, True):
            r1 = one.finalize(calibrator, asymmetric=asymmetric)
            for other in (chunked.finalize(calibrator, asymmetric=asymmetric),
                          shuffled.finalize(calibrator, asymmetric=asymmetric)):
                # Histogram-derived range fields are exactly chunk-invariant;
                # Welford mean/variance carry float summation tolerance.
                assert (other.lo, other.hi, other.amax, other.count) == (r1.lo, r1.hi, r1.amax, r1.count)
                assert other.mean == pytest.approx(r1.mean, abs=1e-12)
                assert other.variance == pytest.approx(r1.variance, rel=1e-9, abs=1e-12)
    assert one.mean == pytest.approx(chunked.mean, abs=1e-12)
    assert one.variance == pytest.approx(chunked.variance, rel=1e-9, abs=1e-12)


def test_finalize_empty_zero_constant_and_nonfinite() -> None:
    empty = StreamingHistogram().finalize(ActivationCalibrator.MSE_GRID)
    assert (empty.lo, empty.hi, empty.amax, empty.count) == (0.0, 0.0, 0.0, 0)
    assert StreamingHistogram().quantile(0.5) == 0.0
    assert StreamingHistogram().quantile_abs(0.5) == 0.0
    assert _hist(torch.tensor([3.0, -1.0])).quantile_abs(0.0) == pytest.approx(1.0)

    zeros = _hist(torch.zeros(100)).finalize(ActivationCalibrator.ENTROPY_KL)
    assert zeros.amax == 0.0 and zeros.count == 100

    const = _hist(torch.full((1000,), 3.0)).finalize(ActivationCalibrator.MSE_GRID)
    assert const.amax == pytest.approx(3.0, rel=0.15)

    mixed = torch.tensor([1.0, -2.0, float("inf"), float("nan"), 4.0])
    h = _hist(mixed)
    assert h.count == 3
    assert math.isfinite(h.mean) and math.isfinite(h.variance)
    assert h.min_value == -2.0 and h.max_value == 4.0


def test_constant_stream_all_calibrators_symmetric_and_asymmetric() -> None:
    # Degenerate min == max stream: every calibrator must return the exact
    # constant magnitude, never a near-zero clip (round-1 review blocking:
    # symmetric ENTROPY_KL collapsed to amax_obs/65536 on c8d923b).
    for value in (3.0, -2.5):
        hist = _hist(torch.full((1000,), value))
        for calibrator in ActivationCalibrator:
            sym = hist.finalize(calibrator, asymmetric=False)
            assert sym.amax == pytest.approx(abs(value))
            assert sym.lo == pytest.approx(-abs(value))
            assert sym.hi == pytest.approx(abs(value))
            asym = hist.finalize(calibrator, asymmetric=True)
            assert asym.amax == pytest.approx(abs(value))
            assert asym.lo == pytest.approx(value)
            assert asym.hi == pytest.approx(value)


def test_percentile_and_kl_ranges() -> None:
    gen = torch.Generator().manual_seed(3)
    x = _laplace(gen, 100_000)
    h = _hist(x)
    pct = h.finalize(ActivationCalibrator.PERCENTILE, percentile=0.9995)
    exact = float(torch.quantile(x.abs(), 0.9995))
    assert pct.amax == pytest.approx(exact, rel=0.05)
    assert h.quantile_abs(1.0) == pytest.approx(float(x.abs().max()))
    assert h.quantile(0.0) == pytest.approx(float(x.min()))

    kl = h.finalize(ActivationCalibrator.ENTROPY_KL)
    assert 0.0 < kl.amax <= float(x.abs().max()) * 1.01
    kl_asym = h.finalize(ActivationCalibrator.ENTROPY_KL, asymmetric=True)
    assert kl_asym.lo < 0.0 < kl_asym.hi
    pct_asym = h.finalize(ActivationCalibrator.PERCENTILE, asymmetric=True)
    assert pct_asym.lo < pct_asym.hi

    relu_like = x.abs() * 0.001
    asym = _hist(relu_like).finalize(ActivationCalibrator.MSE_GRID, asymmetric=True)
    assert 0.0 <= asym.lo < 0.01 * asym.hi


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        StreamingHistogram(num_bins=3)
    with pytest.raises(ValueError):
        StreamingHistogram(num_bins=0)
    h = StreamingHistogram()
    with pytest.raises(TypeError):
        h.update([1.0, 2.0])  # type: ignore[arg-type]
    h.update(torch.randn(16))
    with pytest.raises(TypeError):
        h.finalize("mse")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        h.finalize(ActivationCalibrator.PERCENTILE, percentile=1.5)
    with pytest.raises(ValueError):
        h.quantile(-0.1)
    with pytest.raises(ValueError):
        h.quantile_abs(1.1)


def test_edge_branches_overflow_degenerate_and_full_range() -> None:
    # Values beyond the fixed geometric edges exercise overflow-bin centres.
    big = _hist(torch.tensor([-3.0e6, 1.0, -1.0, 2.0e6]))
    assert big.finalize(ActivationCalibrator.MSE_GRID).amax > 0.0
    assert big.finalize(ActivationCalibrator.ENTROPY_KL).amax > 0.0

    # Constant data: asymmetric candidate ranges degenerate (scale == 0).
    const = _hist(torch.full((500,), -2.5))
    assert const.finalize(ActivationCalibrator.ENTROPY_KL, asymmetric=True).amax > 0.0
    assert const.finalize(ActivationCalibrator.MSE_GRID, asymmetric=True).amax > 0.0

    # Uniform data: the asymmetric MSE optimum is the full observed range
    # up to one histogram bin width at the extremes.
    gen = torch.Generator().manual_seed(9)
    uni = _hist(torch.rand(20_000, generator=gen) * 4.0 - 2.0)
    full = uni.finalize(ActivationCalibrator.MSE_GRID, asymmetric=True)
    assert full.lo == pytest.approx(uni.min_value, rel=0.02)
    assert full.hi == pytest.approx(uni.max_value, rel=0.02)

    empty_updates = StreamingHistogram()
    empty_updates.update(torch.empty(0))
    empty_updates.update(torch.tensor([float("nan"), float("inf")]))
    assert empty_updates.count == 0

    with pytest.raises(TypeError):
        CalibrationProfiler(calibrator="mse")  # type: ignore[arg-type]


def test_profiler_streams_all_batches_and_wires_ops() -> None:
    torch.manual_seed(150)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)).eval())
    gen = torch.Generator().manual_seed(5)
    # First 8 batches fill the 512-row retained-sample cap at scale 1; the
    # remaining 12 batches at scale 10 are beyond the cap. Calibrated ranges
    # and Welford moments must reflect ALL batches (streaming histogram),
    # while the legacy scalar fields stay exact on the retained sample.
    batches = [(torch.randn(64, 16, generator=gen),) for _ in range(8)] + [
        (torch.randn(64, 16, generator=gen) * 10.0,) for _ in range(12)
    ]
    profile = CalibrationProfiler(calibrator=ActivationCalibrator.MSE_GRID).collect_layer_activations_and_sensitivity(
        gm, batches
    )
    stats = profile.layer_stats["0"]
    flat = torch.cat([b[0].reshape(-1) for b in batches])
    capped = torch.cat([b[0].reshape(-1) for b in batches[:8]])
    assert stats.sample_inputs.shape[0] == 512
    assert stats.min_activation == pytest.approx(float(capped.min()))
    assert stats.max_activation == pytest.approx(float(capped.max()))
    assert stats.max_abs_activation == pytest.approx(float(capped.abs().max()))
    assert stats.percentile_999_abs == pytest.approx(
        float(torch.quantile(capped.abs(), 0.9995)), rel=1e-9
    )
    assert stats.calibrated_amax_activation > stats.max_abs_activation
    assert stats.calibrated_amax_activation <= float(flat.abs().max())
    assert stats.calibrated_min_activation == pytest.approx(-stats.calibrated_amax_activation)
    assert stats.calibrated_max_activation == pytest.approx(stats.calibrated_amax_activation)
    assert stats.activation_variance == pytest.approx(
        float(flat.double().var(unbiased=False)), rel=1e-6
    )

    linear = nn.Linear(16, 8)
    qmod = StaticINT8QDQLinear(linear, stats=stats)
    assert float(qmod.act_scale) == pytest.approx(stats.calibrated_amax_activation / 127.0)
    if stats.out_calibrated_amax_activation > 0:
        assert float(qmod.out_scale) == pytest.approx(stats.out_calibrated_amax_activation / 127.0)

    qmod_asym = StaticINT8QDQLinear(linear, stats=stats, asymmetric_activation=True)
    expected = (stats.calibrated_asym_max_activation - stats.calibrated_asym_min_activation) / 255.0
    assert float(qmod_asym.act_scale) == pytest.approx(expected)

    pct_profile = CalibrationProfiler(calibrator=ActivationCalibrator.PERCENTILE).collect_layer_activations_and_sensitivity(
        gm, batches
    )
    pct_stats = pct_profile.layer_stats["0"]
    # The PERCENTILE calibrated range is the pure histogram quantile over ALL
    # batches (distinct from the legacy exact capped-sample field above).
    assert pct_stats.calibrated_amax_activation == pytest.approx(
        _hist(flat.float()).quantile_abs(0.9995), rel=1e-9
    )
    # PERCENTILE is the legacy-compatible default: ops keeps the historical
    # max(p9995, 0.98*max) grid instead of the pure quantile clip, in both
    # symmetric and asymmetric modes. MSE/KL stats (above) use their range.
    legacy_amax = max(pct_stats.percentile_999_abs, pct_stats.max_abs_activation * 0.98)
    assert float(StaticINT8QDQLinear(linear, stats=pct_stats).act_scale) == pytest.approx(
        legacy_amax / 127.0
    )
    legacy_asym = StaticINT8QDQLinear(linear, stats=pct_stats, asymmetric_activation=True)
    assert float(legacy_asym.act_scale) == pytest.approx(
        (pct_stats.max_activation - pct_stats.min_activation) / 255.0
    )

    kl_profile = CalibrationProfiler(calibrator=ActivationCalibrator.ENTROPY_KL).collect_layer_activations_and_sensitivity(
        gm, batches
    )
    assert 0.0 < kl_profile.layer_stats["0"].calibrated_amax_activation <= float(flat.abs().max())
