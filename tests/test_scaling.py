"""Unit tests for grid-searched AWQ activation-aware scaling (MKT-303)."""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import QuantScheme, QuantizationConfig
from markat.quantization.planner import run_mixed_precision_quantization
from markat.quantization.scaling import (
    apply_awq_scaling,
    migration_scales,
    quantized_output_mse,
    search_activation_scaling,
)


def _config(**kwargs) -> QuantizationConfig:
    defaults = dict(enable_smoothquant=False, enable_awq_scaling=True)
    defaults.update(kwargs)
    return QuantizationConfig(**defaults)


def _linear_stats(sample: torch.Tensor, outlier_ratio: float = 8.0) -> LayerActivationStats:
    sample = sample.detach()
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=float(sample.abs().max()),
        percentile_999_abs=float(torch.quantile(sample.abs().reshape(-1), 0.999)),
        min_activation=float(sample.min()),
        max_activation=float(sample.max()),
        outlier_ratio=outlier_ratio,
    )


def _outlier_fixture() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(303)
    x = torch.randn(256, 32, generator=gen)
    x[:, 0] *= 50.0
    x[:, 1] *= 20.0
    w = torch.randn(16, 32, generator=gen) * 0.5
    w[:, 0] *= 0.2
    bias = torch.randn(16, generator=gen) * 0.1
    return x, w, bias


def test_search_reduces_quantized_output_error_on_outlier_fixture() -> None:
    x, w, bias = _outlier_fixture()
    result = search_activation_scaling(x, w, bias)
    assert result.alpha > 0.0
    # Measured on this seeded fixture: 0.889 -> 0.0121 (73x); pin a 10x floor.
    assert result.scaled_mse < result.baseline_mse * 0.1
    assert torch.isfinite(result.scales).all()
    # The searched point must beat the unscaled baseline measured independently.
    independent = quantized_output_mse(x, w, bias, torch.ones(w.shape[1]))
    assert result.baseline_mse == pytest.approx(independent)
    assert result.scaled_mse < independent


def test_search_outperforms_fixed_half_alpha_on_outlier_fixture() -> None:
    x, w, bias = _outlier_fixture()
    result = search_activation_scaling(x, w, bias)
    act_max = x.abs().amax(dim=0)
    w_max = w.abs().amax(dim=0)
    half = migration_scales(act_max, w_max, 0.5)
    half_mse = quantized_output_mse(x, w, bias, half)
    assert result.scaled_mse <= half_mse
    assert result.scaled_mse < result.baseline_mse


def test_migration_scales_alpha_boundaries() -> None:
    act = torch.tensor([40.0, 2.0, 1.0, 0.5])
    wth = torch.tensor([0.5, 1.0, 2.0, 4.0])
    identity = migration_scales(act, wth, 0.0)
    assert torch.equal(identity, torch.ones(4))
    full = migration_scales(act, wth, 1.0)
    ratio = act / wth
    expected = ratio / ratio.log().mean().exp()
    assert torch.allclose(full, expected, atol=1e-6)
    # Geometric mean stays 1 (no global drift of the numerical range).
    assert float(full.log().mean()) == pytest.approx(0.0, abs=1e-6)


def test_search_with_two_point_grid_covers_both_boundaries() -> None:
    x, w, bias = _outlier_fixture()
    result = search_activation_scaling(x, w, bias, grid_points=2)
    assert result.alpha in (0.0, 1.0)
    if result.alpha == 0.0:
        assert torch.equal(result.scales, torch.ones(w.shape[1]))


def test_degenerate_constant_and_zero_channels_are_safe() -> None:
    gen = torch.Generator().manual_seed(304)
    x = torch.randn(64, 8, generator=gen)
    x[:, 2] = 0.0  # dead activation channel
    x[:, 3] = 3.0  # constant channel
    x[:, 0] *= 30.0
    w = torch.randn(8, 8, generator=gen)
    w[:, 4] = 0.0  # dead weight column
    result = search_activation_scaling(x, w, None)
    assert torch.isfinite(result.scales).all()
    assert result.scales[2] == 1.0
    assert result.scales[4] == 1.0
    assert result.scaled_mse == result.scaled_mse  # not NaN
    assert result.scaled_mse <= result.baseline_mse


def test_all_zero_inputs_search_is_identity() -> None:
    result = search_activation_scaling(torch.zeros(16, 4), torch.randn(4, 4), None)
    assert result.alpha == 0.0
    assert torch.equal(result.scales, torch.ones(4))
    assert result.baseline_mse == 0.0
    assert result.scaled_mse == 0.0


def test_search_is_deterministic() -> None:
    x, w, bias = _outlier_fixture()
    first = search_activation_scaling(x, w, bias)
    second = search_activation_scaling(x, w, bias)
    assert first.alpha == second.alpha
    assert torch.equal(first.scales, second.scales)
    assert first.scaled_mse == second.scaled_mse


def test_search_rejects_invalid_inputs() -> None:
    x, w, bias = _outlier_fixture()
    with pytest.raises(ValueError, match="alpha"):
        migration_scales(torch.ones(4), torch.ones(4), -0.1)
    with pytest.raises(ValueError, match="alpha"):
        migration_scales(torch.ones(4), torch.ones(4), 1.1)
    with pytest.raises(ValueError, match="grid_points"):
        search_activation_scaling(x, w, bias, grid_points=1)
    with pytest.raises(ValueError, match="feature"):
        search_activation_scaling(x[:, :16], w, bias)
    bad = x.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        search_activation_scaling(bad, w, bias)
    with pytest.raises(ValueError, match="shape"):
        migration_scales(torch.ones(4), torch.ones(5), 0.5)


def test_awq_migrates_layernorm_outliers_and_preserves_output() -> None:
    torch.manual_seed(310)

    class ViTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.fc = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = ViTBlock().eval()
    with torch.no_grad():
        model.ln.weight[0] = 40.0
        model.fc.weight[:, 0] *= 0.01
    cal = torch.randn(8, 16, 64)
    cal[:, :, 0] = 60.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
        before_gamma = gm.ln.weight.detach().clone()
    sample = gm.ln(cal).reshape(-1, 64)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(sample)})
    events = apply_awq_scaling(gm, profile, _config())
    assert [e.rule_name for e in events] == ["awq_grid_searched_scaling"]
    assert not torch.allclose(before_gamma, gm.ln.weight)
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)
    # Calibration stats recorded for the quantizer must reflect the division.
    assert profile.layer_stats["fc"].max_abs_activation < float(sample.detach().abs().max())


def test_awq_migrates_relu_linear_upstream_and_preserves_output() -> None:
    torch.manual_seed(311)

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(64, 64)
            self.head_a = nn.Linear(64, 16)
            self.head_b = nn.Linear(64, 16)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = F.relu(self.up(x))
            return self.head_a(h), self.head_b(h)

    model = Head().eval()
    with torch.no_grad():
        model.up.weight[0] *= 0.01
    cal = torch.randn(8, 64)
    cal[:, 0] = 50.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref_a, ref_b = gm(cal)
        up_out = F.relu(gm.up(cal))
    profile = CalibrationProfile(
        layer_stats={"head_a": _linear_stats(up_out), "head_b": _linear_stats(up_out)}
    )
    events = apply_awq_scaling(gm, profile, _config())
    assert [e.rule_name for e in events] == ["awq_grid_searched_scaling"]
    with torch.no_grad():
        out_a, out_b = gm(cal)
    assert torch.allclose(ref_a, out_a, atol=1e-5)
    assert torch.allclose(ref_b, out_b, atol=1e-5)


def test_awq_migrates_rmsnorm_without_bias() -> None:
    torch.manual_seed(312)

    class RMSBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.norm(x))

    model = RMSBlock().eval()
    with torch.no_grad():
        assert model.norm.weight is not None
        model.norm.weight[0] = 40.0
        model.fc.weight[:, 0] *= 0.01
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
        sample = gm.norm(cal)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(sample)})
    events = apply_awq_scaling(gm, profile, _config())
    assert [e.rule_name for e in events] == ["awq_grid_searched_scaling"]
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_awq_layernorm_without_affine_parameters() -> None:
    torch.manual_seed(313)

    class NoAffineBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32, elementwise_affine=False)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = NoAffineBlock().eval()
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    events = apply_awq_scaling(gm, profile, _config())
    assert events
    assert gm.ln.elementwise_affine is True
    assert gm.ln.bias is not None
    assert torch.allclose(gm.ln.bias, torch.zeros(32))
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_awq_skips_when_disabled_or_no_profile() -> None:
    class LNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    gm = fx.symbolic_trace(LNBlock().eval())
    cal = torch.randn(4, 32)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config(enable_awq_scaling=False)) == []
    assert apply_awq_scaling(gm, None, _config()) == []
    # Default config keeps AWQ off (opt-in).
    assert QuantizationConfig().enable_awq_scaling is False


def test_awq_skips_shared_producer_and_no_improvement_group() -> None:
    torch.manual_seed(314)

    class SharedConsumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.fc(h) + h

    gm = fx.symbolic_trace(SharedConsumer().eval())
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config()) == []

    # Constant ratio act/w makes every alpha the identity: no migration.
    class Flat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(8)
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    flat = Flat().eval()
    with torch.no_grad():
        flat.fc.weight.zero_()
        flat.fc.weight[0] = torch.tensor([8.0, 4.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    sample = flat.ln(torch.ones(16, 8))
    # ln(ones) is zero; use a direct sample whose per-channel max equals the
    # weight-column max so act/w is constant across channels.
    sample = torch.tensor([[8.0, 4.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 16)
    fgm = fx.symbolic_trace(flat)
    profile2 = CalibrationProfile(layer_stats={"fc": _linear_stats(sample)})
    assert apply_awq_scaling(fgm, profile2, _config()) == []


def test_awq_composes_with_planner() -> None:
    torch.manual_seed(315)

    class ViTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.fc = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = ViTBlock().eval()
    with torch.no_grad():
        model.ln.weight[0] = 40.0
        model.fc.weight[:, 0] *= 0.01
    cal = torch.randn(64, 64)
    cal[:, 0] = 60.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
        sample = gm.ln(cal)
    profile = CalibrationProfile(
        layer_stats={"fc": _linear_stats(sample)}, reference_outputs=[ref]
    )
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32],
        enable_smoothquant=False,
        enable_awq_scaling=True,
        protected_module_patterns=[],
        min_weight_elements=0,
        verify_end_to_end=False,
    )
    events = run_mixed_precision_quantization(gm, config, profile=profile)
    assert "awq_grid_searched_scaling" in [e.rule_name for e in events]
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_search_subsamples_large_calibration_deterministically() -> None:
    gen = torch.Generator().manual_seed(320)
    x = torch.randn(512, 16, generator=gen)
    x[:, 0] *= 40.0
    w = torch.randn(8, 16, generator=gen) * 0.5
    w[:, 0] *= 0.2
    first = search_activation_scaling(x, w, None)
    second = search_activation_scaling(x, w, None)
    assert first.alpha == second.alpha
    assert torch.equal(first.scales, second.scales)
    assert first.scaled_mse < first.baseline_mse


def test_migration_scales_clamps_extreme_ratios() -> None:
    act = torch.tensor([1e6, 1.0, 1.0])
    wth = torch.tensor([1.0, 1.0, 1.0])
    scales = migration_scales(act, wth, 1.0)
    assert torch.isfinite(scales).all()
    assert float(scales.max()) <= 1e3
    assert float(scales.max()) == 1000.0


def test_search_rejects_bias_mismatch_and_nonfinite_bias() -> None:
    x, w, bias = _outlier_fixture()
    with pytest.raises(ValueError, match="shape mismatch"):
        search_activation_scaling(x, w, torch.zeros(3))
    bad_bias = bias.clone()
    bad_bias[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        search_activation_scaling(x, w, bad_bias)
    with pytest.raises(ValueError, match="shape mismatch"):
        search_activation_scaling(x.reshape(-1), w, bias)


def test_awq_direct_linear_producer_without_bias() -> None:
    torch.manual_seed(321)

    class Chain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(32, 32, bias=False)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.up(x))

    model = Chain().eval()
    with torch.no_grad():
        model.up.weight[0] *= 0.01
    cal = torch.randn(64, 32)
    cal[:, 0] = 50.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
        sample = gm.up(cal)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(sample)})
    events = apply_awq_scaling(gm, profile, _config())
    assert [e.rule_name for e in events] == ["awq_grid_searched_scaling"]
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_awq_skips_placeholder_producer_and_relu_shared_upstream() -> None:
    torch.manual_seed(322)

    class Direct(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    gm = fx.symbolic_trace(Direct().eval())
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config()) == []

    class ReluShared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(32, 32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pre = self.up(x)
            return self.fc(F.relu(pre)) + pre[:, :16]

    gm2 = fx.symbolic_trace(ReluShared().eval())
    profile2 = CalibrationProfile(layer_stats={"fc": _linear_stats(F.relu(gm2.up(cal)))})
    assert apply_awq_scaling(gm2, profile2, _config()) == []


def test_awq_skips_repeated_consumers_and_repeated_producers() -> None:
    torch.manual_seed(323)

    class RepeatedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.fc(h) * self.fc(h)

    gm = fx.symbolic_trace(RepeatedLinear().eval())
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config()) == []

    class RepeatedProducer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc_a = nn.Linear(32, 16)
            self.fc_b = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc_a(self.ln(x)) + self.fc_b(self.ln(x))

    gm2 = fx.symbolic_trace(RepeatedProducer().eval())
    profile2 = CalibrationProfile(
        layer_stats={"fc_a": _linear_stats(cal), "fc_b": _linear_stats(cal)}
    )
    assert apply_awq_scaling(gm2, profile2, _config()) == []


def test_awq_skips_missing_or_mismatched_stats() -> None:
    torch.manual_seed(324)

    class LNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    # No stats recorded for the consumer.
    gm = fx.symbolic_trace(LNBlock().eval())
    assert apply_awq_scaling(gm, CalibrationProfile(), _config()) == []
    # Stats recorded at the wrong feature width.
    gm = fx.symbolic_trace(LNBlock().eval())
    wrong = CalibrationProfile(layer_stats={"fc": _linear_stats(torch.randn(8, 16))})
    assert apply_awq_scaling(gm, wrong, _config()) == []


def test_awq_skips_feature_mismatched_siblings_and_2d_layernorm() -> None:
    torch.manual_seed(325)

    class MismatchedSiblings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc_a = nn.Linear(32, 16)
            self.fc_b = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Proxy tracing never shape-checks, so fc_b accepts the 32-dim
            # activation syntactically; the AWQ guard must refuse the group.
            h = self.ln(x)
            return self.fc_a(h).sum() + self.fc_b(h).sum()

    gm = fx.symbolic_trace(MismatchedSiblings().eval())
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    profile = CalibrationProfile(layer_stats={"fc_a": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config()) == []

    class TwoDimNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm((2, 16))
            self.fc = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    gm2 = fx.symbolic_trace(TwoDimNorm().eval())
    cal2 = torch.randn(8, 2, 16)
    stats2 = _linear_stats(cal2.reshape(-1, 16))
    # Recorded last-dim width is 16, matching the Linear; the 2-D norm shape
    # guard is what refuses the group.
    profile2 = CalibrationProfile(layer_stats={"fc": stats2})
    assert apply_awq_scaling(gm2, profile2, _config()) == []


def test_awq_skips_rmsnorm_without_weight() -> None:
    torch.manual_seed(326)

    class RMSBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(32, elementwise_affine=False)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.norm(x))

    gm = fx.symbolic_trace(RMSBlock().eval())
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    with torch.no_grad():
        sample = gm.norm(cal)
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(sample)})
    assert apply_awq_scaling(gm, profile, _config()) == []


def test_awq_respects_skip_rewrites() -> None:
    torch.manual_seed(327)

    class LNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    gm = fx.symbolic_trace(LNBlock().eval())
    key = "outlier_smoothing:awq_grid_searched_scaling:0"
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal)})
    assert apply_awq_scaling(gm, profile, _config(), skip_rewrites={key}) == []


def test_awq_second_consumer_without_stats_still_migrates_once() -> None:
    torch.manual_seed(328)

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(64, 64)
            self.head_a = nn.Linear(64, 16)
            self.head_b = nn.Linear(64, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.up(x))
            return self.head_a(h), self.head_b(h)

    model = Head().eval()
    with torch.no_grad():
        model.up.weight[0] *= 0.01
    cal = torch.randn(8, 64)
    cal[:, 0] = 50.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref_a, ref_b = gm(cal)
        up_out = F.relu(gm.up(cal))
    # Only head_a carries stats; head_b must not be refreshed or crash.
    profile = CalibrationProfile(layer_stats={"head_a": _linear_stats(up_out)})
    events = apply_awq_scaling(gm, profile, _config())
    assert [e.rule_name for e in events] == ["awq_grid_searched_scaling"]
    with torch.no_grad():
        out_a, out_b = gm(cal)
    assert torch.allclose(ref_a, out_a, atol=1e-5)
    assert torch.allclose(ref_b, out_b, atol=1e-5)



def test_awq_corpus_outlier_fixture_sqnr_improvement() -> None:
    """Measured pin on the corpus SmoothQuant-outlier builder (MKT-303).

    Same seeded model and example inputs through the Orin pipeline, AWQ off
    vs on (SmoothQuant off in both to isolate the searched scaling). Measured
    locally at the forced INT8 policy below: 28.884445312688758 dB unscaled
    -> 33.434245322859915 dB searched (+4.5498 dB); the pin requires at
    least half that margin (+2.0 dB), unchanged.

    MKT-1345: at production-default pricing both arms now plan FP16 for
    all 3 layers (MKT-1338 QDQ overhead + MKT-1339 INT8-static x150), and
    the comparison inverts (measured 71.74036638082745 dB unscaled ->
    61.993092476047366 dB searched): with no INT8 grid to improve, the
    scaling's requantisation noise is all that remains. Calibration is
    undisturbed — identical FP16 selections in both arms, AWQ event fires
    only in the scaled arm, cosine 1.0 both arms. As in MKT-1339's
    forced-INT8 comparison scenarios, both arms therefore widen the
    planner budget (min_sqnr_db=-100 / max_relative_l2_error=1e9) so they
    measure the same INT8 policy symmetrically; the +2.0 dB assertion
    below is unchanged.
    """
    import markat
    from corpus.builders import awq_orin_config, entry

    corpus_entry = entry("optimization_smoothquant_outlier")

    def run(enable_awq: bool):
        torch.manual_seed(corpus_entry.seed)
        model = corpus_entry.build()
        gen = torch.Generator().manual_seed(corpus_entry.seed)
        inputs = tuple(torch.randn(shape, generator=gen) for shape in corpus_entry.input_shapes)
        config = awq_orin_config()
        # MKT-1345 forcing idiom (see docstring): symmetric INT8 arms.
        config.quantization.min_sqnr_db = -100.0
        config.quantization.max_relative_l2_error = 1e9
        config.quantization.verify_end_to_end = False
        config.quantization.enable_awq_scaling = enable_awq
        _gm, report = markat.simplify(model, example_inputs=inputs, config=config)
        rules = [e.rule_name for e in report.rewrites]
        assert report.fidelity is not None
        # Premise pin: both arms plan the identical all-INT8 assignment, so
        # the SQNR delta measures AWQ scaling, not planner drift.
        assert report.quantization_map, "forced arms planned no layers"
        assert all(
            decision.scheme == QuantScheme.INT8_STATIC_QDQ
            for decision in report.quantization_map.values()
        ), f"forced arm left the INT8 policy: {report.quantization_map}"
        return report.fidelity.sqnr_db, rules

    baseline_sqnr, baseline_rules = run(False)
    scaled_sqnr, scaled_rules = run(True)
    assert "awq_grid_searched_scaling" not in baseline_rules
    assert "awq_grid_searched_scaling" in scaled_rules
    assert scaled_sqnr >= baseline_sqnr + 2.0
