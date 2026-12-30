# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1372: energy-additive budget-split pricing and pre-guardrail diagnostics."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    QuantScheme,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.report import FidelityMetrics, LayerQuantDecision, SimplificationReport
from markat.robotics.loop_hoister import (
    BundleBudgetSplitDiagnostics,
    _build_pre_guardrail_diagnostics,
    _bundle_budget_split_config,
    _energy_additive_combined_sqnr_db,
    _energy_additive_effective_floor_db,
    _energy_additive_floor_delta_db,
    hoist_loop_invariant_conditioning,
)


def _spiked_linear(d_in: int, d_out: int, sigma: float, seed: int) -> nn.Linear:
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(d_out, d_in, generator=gen) * sigma
    cols = torch.randint(0, d_in, (d_out,), generator=gen)
    weight[torch.arange(d_out), cols] += 1.0
    lin = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        lin.weight.copy_(weight)
    return lin.eval()


class _SerialRollout(nn.Module):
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


def _serial_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


# --- pure energy-additive floor math ----------------------------------------


def test_energy_additive_floor_delta_happy_path() -> None:
    assert _energy_additive_floor_delta_db(1) == 0.0
    assert _energy_additive_floor_delta_db(2) == pytest.approx(
        10.0 * math.log10(2.0), abs=1e-12
    )
    assert _energy_additive_floor_delta_db(10) == pytest.approx(10.0, abs=1e-12)


@pytest.mark.parametrize("bad_g", [0, -1, -10, False, True])
def test_energy_additive_floor_rejects_invalid_graph_count(bad_g: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        _energy_additive_floor_delta_db(bad_g)
    with pytest.raises(ValueError, match="positive integer"):
        _energy_additive_effective_floor_db(26.0, bad_g)
    with pytest.raises(ValueError, match="positive integer"):
        _energy_additive_effective_floor_db(None, bad_g)
    with pytest.raises(ValueError, match="positive integer"):
        _bundle_budget_split_config(_hoist_config(), bad_g)


def test_energy_additive_effective_floor_handles_finite_none_and_nonfinite() -> None:
    assert _energy_additive_effective_floor_db(26.0, 1) == 26.0
    assert _energy_additive_effective_floor_db(26.0, 2) == pytest.approx(
        26.0 + 10.0 * math.log10(2.0), abs=1e-12
    )
    assert _energy_additive_effective_floor_db(26.0, 10) == pytest.approx(
        36.0, abs=1e-12
    )
    assert _energy_additive_effective_floor_db(None, 2) is None
    assert _energy_additive_effective_floor_db(float("inf"), 2) == float("inf")
    assert _energy_additive_effective_floor_db(float("-inf"), 2) == float("-inf")
    assert math.isnan(_energy_additive_effective_floor_db(float("nan"), 2))


def test_bundle_budget_split_config_copy_and_identity_guards() -> None:
    cfg = _hoist_config(min_sqnr_db=26.0, max_relative_l2_error=0.05)
    snapshot = copy.deepcopy(vars(cfg.quantization))

    assert _bundle_budget_split_config(cfg, 1) is cfg

    split2 = _bundle_budget_split_config(cfg, 2)
    assert split2 is not cfg
    expected_delta = 10.0 * math.log10(2.0)
    assert split2.quantization.min_sqnr_db == pytest.approx(26.0 + expected_delta)
    assert split2.quantization.max_relative_l2_error == pytest.approx(
        0.05 / math.sqrt(2.0)
    )
    assert vars(cfg.quantization) == snapshot

    cfg_disabled = _hoist_config(enabled=False)
    assert _bundle_budget_split_config(cfg_disabled, 2) is cfg_disabled

    cfg_inf = _hoist_config(min_sqnr_db=float("inf"))
    assert _bundle_budget_split_config(cfg_inf, 2) is cfg_inf


def test_energy_additive_combined_sqnr_db_cases() -> None:
    assert _energy_additive_combined_sqnr_db([]) is None
    assert _energy_additive_combined_sqnr_db([None, None]) is None
    assert _energy_additive_combined_sqnr_db([20.0, 20.0]) == pytest.approx(
        20.0 - 10.0 * math.log10(2.0), abs=1e-12
    )
    assert _energy_additive_combined_sqnr_db([26.0, None]) == pytest.approx(
        26.0, abs=1e-12
    )
    assert _energy_additive_combined_sqnr_db([float("inf"), float("inf")]) == float(
        "inf"
    )
    assert _energy_additive_combined_sqnr_db([26.0, float("-inf")]) == float("-inf")
    assert math.isnan(_energy_additive_combined_sqnr_db([26.0, float("nan")]))
    assert _energy_additive_combined_sqnr_db([10000.0, 10000.0]) == pytest.approx(
        10000.0 - 10.0 * math.log10(2.0), abs=1e-9
    )
    assert _energy_additive_combined_sqnr_db([-10000.0, -10000.0]) == pytest.approx(
        -10000.0 - 10.0 * math.log10(2.0), abs=1e-9
    )


def test_build_pre_guardrail_diagnostics_sums_error_and_sqnr() -> None:
    scene_rep = SimplificationReport(
        quantization_map={
            "s1": LayerQuantDecision("s1", "Linear", QuantScheme.INT8_WEIGHT_ONLY, (2, 2), 16, 4, 0.25, 28.0)
        },
        fidelity=FidelityMetrics(sqnr_db=28.0),
    )
    step_rep = SimplificationReport(
        quantization_map={
            "t1": LayerQuantDecision("t1", "Linear", QuantScheme.INT8_WEIGHT_ONLY, (2, 2), 16, 4, 0.75, 26.0)
        },
        fidelity=FidelityMetrics(sqnr_db=26.0),
    )
    cfg = _hoist_config(enabled=False)
    diag = _build_pre_guardrail_diagnostics(
        error_graph_count=2,
        configured_floor_db=26.0,
        budget_split_delta_db=0.0,
        scene_cfg=cfg,
        step_cfg=cfg,
        scene_rep=scene_rep,
        step_rep=step_rep,
        pre_guardrail_rollout_fid=None,
    )
    assert diag.scene_effective_floor_db is None
    assert diag.step_effective_floor_db is None
    assert diag.scene_estimated_error_sum == pytest.approx(0.25)
    assert diag.step_estimated_error_sum == pytest.approx(0.75)
    assert diag.total_estimated_error_sum == pytest.approx(1.0)
    assert diag.pre_guardrail_rollout_sqnr_db is None


# --- integration with hoist_loop_invariant_conditioning ---------------------


def test_hoist_budget_split_opt_in_raises_rung0_floor_and_records_diagnostics() -> None:
    cfg = _hoist_config(energy_additive_budget_split=True)
    snapshot = copy.deepcopy(vars(cfg.quantization))
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
        convention="noise_at_zero",
    )

    diag = report.bundle_budget_split
    assert isinstance(diag, BundleBudgetSplitDiagnostics)
    expected_delta = 10.0 * math.log10(2.0)
    assert diag.error_graph_count == 2
    assert diag.configured_floor_db == 26.0
    assert diag.budget_split_delta_db == pytest.approx(expected_delta, abs=1e-12)
    assert diag.scene_effective_floor_db == pytest.approx(
        26.0 + expected_delta, abs=1e-12
    )
    assert diag.step_effective_floor_db == pytest.approx(
        26.0 + expected_delta, abs=1e-12
    )
    assert diag.total_estimated_error_sum == pytest.approx(
        diag.scene_estimated_error_sum + diag.step_estimated_error_sum
    )
    assert diag.pre_guardrail_rollout_sqnr_db is not None
    assert diag.energy_additive_sqnr_db is not None
    assert report.bundle_rollout_guardrail_events
    assert "scene +3.0dB, step +3.0dB" in report.bundle_rollout_guardrail_events[0].description
    # Caller config is never mutated.
    assert vars(cfg.quantization) == snapshot

    summary = report.summary()
    assert "Budget Split (MKT-1372):" in summary
    assert "Pre-Guardrail Sums:" in summary
    assert "G=2" in summary
    assert "delta=+3.01 dB" in summary
    assert "total_err=" in summary


def test_hoist_budget_split_default_preserves_zero_delta_and_reports_sums() -> None:
    cfg = _hoist_config()
    assert cfg.quantization.energy_additive_budget_split is False
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
        convention="noise_at_zero",
    )
    diag = report.bundle_budget_split
    assert diag is not None
    assert diag.error_graph_count == 2
    assert diag.budget_split_delta_db == 0.0
    assert diag.scene_effective_floor_db == 26.0
    assert diag.step_effective_floor_db == 26.0
    assert diag.pre_guardrail_rollout_sqnr_db is not None
    assert "Pre-Guardrail Sums:" in report.summary()
    assert "scene +0.0dB, step +0.0dB" in report.bundle_rollout_guardrail_events[0].description
    # Rung 0 still misses on default path (MKT-1378 baseline intact).
    assert "miss" in report.bundle_rollout_guardrail_events[0].description
    assert "pass" in report.bundle_rollout_guardrail_events[-1].description


def test_hoist_budget_split_disabled_quant_leaves_diagnostics_none() -> None:
    cfg = _hoist_config(enabled=False, energy_additive_budget_split=True)
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
        convention="noise_at_zero",
    )
    assert report.bundle_budget_split is None
    assert "Budget Split (MKT-1372):" not in report.summary()


def test_hoist_budget_split_without_verify_numerics_prices_once() -> None:
    cfg = _hoist_config(energy_additive_budget_split=True)
    cfg.verify_numerics = False
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
        convention="noise_at_zero",
    )
    diag = report.bundle_budget_split
    assert diag is not None
    assert diag.budget_split_delta_db == pytest.approx(10.0 * math.log10(2.0))
    assert diag.pre_guardrail_rollout_sqnr_db is None
    assert diag.energy_additive_sqnr_db is None
    assert report.bundle_rollout_guardrail_events == ()
    assert "Pre-Guardrail Sums:" in report.summary()
