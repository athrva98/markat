"""MKT-1372: cross-graph budget-split pricing for hoisted bundles.

Two independently planned graphs compose serially (scene cache feeds every
denoise step), so their quantization errors add in *energy* into the one
rollout output while each graph is priced against the full bundle floor.
Each graph can therefore meet ``min_sqnr_db`` on its own outputs while the
combined rollout misses it. The energy-additive split prices every graph
in the bundle at ``floor + 10*log10(G)`` (``G`` = number of
error-contributing graphs), which halves the per-graph distortion budget
at ``G = 2``; a single graph (``G = 1``) is priced exactly as before.

Fixture: one INT8-weight-only priced Linear per graph whose measured
SQNR sits in the window between the bundle floor (26 dB) and the split
floor (29.01 dB). Planned at ``G = 1`` each graph keeps INT8 and meets
26 dB alone, but the composed rollout lands at ~25.2 dB. The hoister
derives ``G`` from the split structure and both graphs are repriced.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfiler
from markat.config import (
    AlgebraicConfig,
    QuantScheme,
    QuantizationConfig,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.quantization.planner import run_mixed_precision_quantization
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import hoist_loop_invariant_conditioning


def _spiked_linear(d_in: int, d_out: int, sigma: float, seed: int) -> nn.Linear:
    """Linear whose per-row INT8 weight-only SQNR is tuned by ``sigma``.

    One unit spike per row sets the per-channel scale; the small Gaussian
    remainder then rounds coarsely, so the measured SQNR falls as
    ``sigma`` shrinks toward the spike-dominated limit.
    """
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(d_out, d_in, generator=gen) * sigma
    cols = torch.randint(0, d_in, (d_out,), generator=gen)
    weight[torch.arange(d_out), cols] += 1.0
    lin = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        lin.weight.copy_(weight)
    return lin.eval()


class _SerialRollout(nn.Module):
    """Scene Linear (invariant obs) feeding a step Linear over [action, cache]."""

    def __init__(self) -> None:
        super().__init__()
        self.scene_lin = _spiked_linear(512, 512, 0.0303, seed=11)
        self.step_lin = _spiked_linear(1024, 512, 0.0435, seed=22)

    def forward(
        self, action: torch.Tensor, t: torch.Tensor, obs: torch.Tensor
    ) -> torch.Tensor:
        cache = self.scene_lin(obs)
        h = torch.cat([action, cache], dim=1)
        return self.step_lin(h) * (1.0 + 0.01 * t.reshape(-1, 1).float())


def _serial_inputs():
    gen = torch.Generator().manual_seed(5)
    return (
        torch.randn(2, 512, generator=gen),
        torch.rand(2, generator=gen),
        torch.randn(2, 512, generator=gen),
    )


def _hoist_config(**quant_overrides) -> SimplificationConfig:
    quant = dict(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        protected_module_patterns=[],
        min_weight_elements=0,
        enable_smoothquant=False,
        verify_end_to_end=True,
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
    )
    quant.update(quant_overrides)
    return SimplificationConfig(
        quantization=QuantizationConfig(**quant),
        algebraic=AlgebraicConfig(enable_egraph=False, enable_horizontal_fusion=False),
        structural=StructuralConfig(enabled=False),
        robotics=RoboticsConfig(enabled=False),
    )


def _schemes(report) -> dict[str, str]:
    return {k: v.scheme.value for k, v in (report.quantization_map or {}).items()}


def _hoist(config: SimplificationConfig):
    model = _SerialRollout().eval()
    with torch.no_grad():
        return hoist_loop_invariant_conditioning(
            model,
            example_step_inputs=_serial_inputs(),
            varying_inputs=(0, 1),
            num_steps=10,
            config=config,
            convention="noise_at_zero",
        )


# --- hoist level: energy-additive miss at G=1, split floor restored at G=2 ---


def test_hoist_explicit_single_count_each_graph_passes_but_rollout_misses() -> None:
    """Legacy (unsplit) pricing: both graphs meet 26 dB alone; rollout misses."""
    _, report = _hoist(_hoist_config(cross_graph_count=1))

    scene_fid = report.scene_encoder_report.fidelity
    step_fid = report.denoise_step_report.fidelity
    assert scene_fid is not None and scene_fid.sqnr_db >= 26.0
    assert step_fid is not None and step_fid.sqnr_db >= 26.0
    assert _schemes(report.scene_encoder_report)["scene_lin"] == "int8_weight_only"
    assert _schemes(report.denoise_step_report)["step_lin"] == "int8_weight_only"

    rollout_fid = report.rollout_fidelity
    assert rollout_fid is not None
    assert rollout_fid.sqnr_db < 26.0
    assert rollout_fid.relative_l2_error > 0.05


def test_hoist_default_derives_bundle_split_and_rollout_meets_floor() -> None:
    """Unset count: the hoister derives G from the split and reprices both."""
    cfg = _hoist_config()
    _, report = _hoist(cfg)

    # The caller's config object is never mutated by the derivation.
    assert cfg.quantization.cross_graph_count is None

    assert _schemes(report.scene_encoder_report)["scene_lin"] != "int8_weight_only"
    assert _schemes(report.denoise_step_report)["step_lin"] != "int8_weight_only"

    rollout_fid = report.rollout_fidelity
    assert rollout_fid is not None
    assert rollout_fid.sqnr_db >= 26.0
    assert rollout_fid.relative_l2_error <= 0.05


def test_hoist_split_recorded_in_planner_event() -> None:
    _, report = _hoist(_hoist_config())
    descriptions = [
        e.description
        for e in report.scene_encoder_report.rewrites
        if e.rule_name == "sensitivity_knapsack_mixed_precision"
    ]
    assert descriptions, "scene planner event missing"
    expected = 26.0 + 10.0 * math.log10(2)
    assert f"target min_sqnr={expected:.1f} dB" in descriptions[0]
    assert "split across 2 graph(s)" in descriptions[0]


def test_hoist_quantization_disabled_rollout_exact() -> None:
    """Disabled quantization: derivation is inert, rollout stays exact."""
    _, report = _hoist(_hoist_config(enabled=False))
    assert report.scene_encoder_report.quantization_map == {}
    rollout_fid = report.rollout_fidelity
    assert rollout_fid is not None
    assert rollout_fid.sqnr_db >= 26.0
    assert rollout_fid.relative_l2_error <= 0.05


# --- planner level: split pricing on one tuned graph -------------------------


class _SingleLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = _spiked_linear(512, 512, 0.0303, seed=11)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def _single_graph():
    torch.manual_seed(1372)
    model = _SingleLinear().eval()
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(4, 512, generator=gen)
    return model, x


def _planner_config(**overrides) -> QuantizationConfig:
    quant = dict(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        protected_module_patterns=[],
        min_weight_elements=0,
        enable_smoothquant=False,
        verify_end_to_end=True,
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
    )
    quant.update(overrides)
    return QuantizationConfig(**quant)


def _plan(config: QuantizationConfig):
    model, x = _single_graph()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        fx.symbolic_trace(copy.deepcopy(model)), [(x.clone(),)]
    )
    qmap: dict = {}
    events = run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        verification_batches=[(x.clone(),)],
        quantization_map=qmap,
    )
    with torch.no_grad():
        fid = FidelityMetrics.compute(model(x), gm(x))
    return qmap, fid, events


def test_planner_g1_keeps_int8_in_window_and_g2_reprices() -> None:
    qmap1, fid1, _ = _plan(_planner_config(cross_graph_count=1))
    assert qmap1["lin"].scheme == QuantScheme.INT8_WEIGHT_ONLY
    # Individually meets the bundle floor but misses the split floor.
    assert 26.0 <= fid1.sqnr_db < 26.0 + 10.0 * math.log10(2)
    assert fid1.relative_l2_error <= 0.05

    qmap2, fid2, events2 = _plan(_planner_config(cross_graph_count=2))
    assert qmap2["lin"].scheme != QuantScheme.INT8_WEIGHT_ONLY
    assert fid2.sqnr_db >= 26.0 + 10.0 * math.log10(2) - 0.25
    assert fid2.sqnr_db > fid1.sqnr_db
    descriptions = [
        e.description
        for e in events2
        if e.rule_name == "sensitivity_knapsack_mixed_precision"
    ]
    assert descriptions and "split across 2 graph(s)" in descriptions[0]


def test_planner_unset_count_identical_to_explicit_one() -> None:
    """Single-graph default must be byte-identical pricing to explicit G=1."""
    qmap_default, fid_default, _ = _plan(_planner_config())
    qmap_one, fid_one, _ = _plan(_planner_config(cross_graph_count=1))
    assert qmap_default["lin"].scheme == qmap_one["lin"].scheme
    assert qmap_default["lin"].estimated_error == qmap_one["lin"].estimated_error
    assert fid_default == fid_one


def test_planner_g3_budget_is_one_third() -> None:
    qmap3, fid3, _ = _plan(_planner_config(cross_graph_count=3))
    assert qmap3["lin"].scheme != QuantScheme.INT8_WEIGHT_ONLY
    assert fid3.sqnr_db >= 26.0 + 10.0 * math.log10(3) - 0.25


def test_effective_floors_arithmetic_and_identity_at_g1() -> None:
    """The pricing helper is the single source for budget + guardrail floors."""
    from markat.quantization.planner import _effective_floors

    eff1 = _effective_floors(_planner_config())
    assert eff1 == (26.0, 0.05, 1)
    eff2 = _effective_floors(_planner_config(cross_graph_count=2))
    assert eff2[2] == 2
    assert eff2[0] == pytest.approx(26.0 + 10.0 * math.log10(2))
    assert eff2[1] == pytest.approx(0.05 / math.sqrt(2))
    eff3 = _effective_floors(_planner_config(cross_graph_count=3))
    assert eff3[0] == pytest.approx(26.0 + 10.0 * math.log10(3))
    assert eff3[1] == pytest.approx(0.05 / math.sqrt(3))


# --- hoister derivation helper branches ----------------------------------------


def test_bundle_derivation_helper_branches() -> None:
    from markat.robotics.loop_hoister import (
        _derive_bundle_error_graph_count,
        _graph_may_contribute_quantization_error,
    )

    class _PlainAdd(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    class _BufferMatmul(nn.Module):
        """Exported-style graph: weight buffer feeding addmm, no Linear leaf."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(8, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.addmm(x, self.w, self.w.t())

    enabled = QuantizationConfig(min_weight_elements=0, quantize_conv2d=True)
    disabled = QuantizationConfig(enabled=False, min_weight_elements=0)

    plain_gm = fx.symbolic_trace(_PlainAdd())
    buffer_gm = fx.symbolic_trace(_BufferMatmul())
    linear_gm = fx.symbolic_trace(_SingleLinear())

    # Disabled quantization never contributes, whatever the graph holds.
    assert _graph_may_contribute_quantization_error(linear_gm, disabled) is False
    assert _derive_bundle_error_graph_count(linear_gm, buffer_gm, disabled) == 0
    # No eligible leaf and no matmul weight: does not contribute.
    assert _graph_may_contribute_quantization_error(plain_gm, enabled) is False
    # Matmul-weight fallback (decomposed/exported spelling) contributes.
    assert _graph_may_contribute_quantization_error(buffer_gm, enabled) is True
    # Eligible Linear leaf contributes.
    assert _graph_may_contribute_quantization_error(linear_gm, enabled) is True
    assert _derive_bundle_error_graph_count(linear_gm, plain_gm, enabled) == 1
    assert _derive_bundle_error_graph_count(linear_gm, buffer_gm, enabled) == 2


# --- validation: invalid counts fail closed -----------------------------------


def test_invalid_cross_graph_count_rejected_at_construction() -> None:
    for bad in (0, -1, -2):
        with pytest.raises(ValueError):
            _planner_config(cross_graph_count=bad)


def test_invalid_cross_graph_count_rejected_by_planner_after_mutation() -> None:
    config = _planner_config()
    config.cross_graph_count = 0
    model, x = _single_graph()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    with pytest.raises(ValueError):
        run_mixed_precision_quantization(
            gm,
            config,
            profile=None,
            verification_batches=[(x.clone(),)],
        )
