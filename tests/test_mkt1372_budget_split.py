# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1372: cross-graph budget-split pricing in the loop hoister."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from markat.config import (
    AlgebraicConfig,
    QuantScheme,
    QuantizationConfig,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.robotics.loop_hoister import (
    _budget_split_delta_db,
    _bundle_rung_config,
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


class _TwoGraphRollout(nn.Module):
    """Two-graph serial bundle (scene 26.89 dB, step 27.23 dB, joint 25.23 dB)."""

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


class _SingleGraphRollout(nn.Module):
    """Only the step graph carries a quantizable Linear (G = 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.step_lin = _spiked_linear(1024, 512, 0.0435, seed=22)

    def forward(
        self, action: torch.Tensor, t: torch.Tensor, obs: torch.Tensor
    ) -> torch.Tensor:
        cache = obs * 2.0 + obs
        h = torch.cat([action, cache], dim=1)
        return self.step_lin(h) * (1.0 + 0.01 * t.reshape(-1, 1).float())


def _config(**quant_overrides) -> SimplificationConfig:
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


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(5)
    return (
        torch.randn(2, 512, generator=gen),
        torch.rand(2, generator=gen),
        torch.randn(2, 512, generator=gen),
    )


def test_budget_split_delta_happy_path_and_boundary_guards() -> None:
    cfg = _config()
    assert _budget_split_delta_db(cfg, 2) == pytest.approx(10.0 * math.log10(2.0))
    assert _budget_split_delta_db(cfg, 3) == pytest.approx(10.0 * math.log10(3.0))

    # G <= 1 or disabled quantization produces zero uplift.
    assert _budget_split_delta_db(cfg, 1) == 0.0
    assert _budget_split_delta_db(cfg, 0) == 0.0
    assert _budget_split_delta_db(cfg, -2) == 0.0
    assert _budget_split_delta_db(_config(enabled=False), 2) == 0.0

    # Non-positive or non-finite floor guards.
    assert _budget_split_delta_db(_config(min_sqnr_db=0.0), 2) == 0.0
    assert _budget_split_delta_db(_config(min_sqnr_db=-5.0), 2) == 0.0
    assert _budget_split_delta_db(_config(min_sqnr_db=float("nan")), 2) == 0.0
    assert _budget_split_delta_db(_config(min_sqnr_db=float("inf")), 2) == 0.0

    # Non-positive max_relative_l2_error is left untouched by _bundle_rung_config.
    bad_l2_cfg = _config(max_relative_l2_error=0.0)
    raised = _bundle_rung_config(bad_l2_cfg, 10.0 * math.log10(2.0))
    assert raised.quantization.min_sqnr_db == pytest.approx(26.0 + 10.0 * math.log10(2.0))
    assert raised.quantization.max_relative_l2_error == 0.0


def test_budget_split_pricing_applies_without_rollout_evaluation() -> None:
    """G=2 bundle with verify_numerics=False applies +10*log10(2) in planner pricing only."""
    cfg = _config()
    cfg.verify_numerics = False
    inputs = _inputs()

    with torch.no_grad():
        rollout, report = hoist_loop_invariant_conditioning(
            _TwoGraphRollout().eval(),
            example_step_inputs=inputs,
            varying_inputs=(0, 1),
            num_steps=10,
            config=cfg,
        )

    assert report.fidelity_rollout_forwards == 0
    assert report.rollout_fidelity is None
    assert report.bundle_rollout_guardrail_events == ()
    assert cfg.quantization.min_sqnr_db == 26.0
    assert cfg.quantization.max_relative_l2_error == 0.05

    # Both subgraphs saw ~29.01 dB effective floor (above their 26.89 / 27.23 dB INT8 SQNR)
    # and stepped up to FP16 in planner pricing alone, preserving scene -> step order.
    scene_scheme = report.scene_encoder_report.quantization_map["scene_lin"].scheme
    step_scheme = report.denoise_step_report.quantization_map["step_lin"].scheme
    assert scene_scheme == QuantScheme.FP16
    assert step_scheme == QuantScheme.FP16

    # Single-graph (G=1) keeps the unsplit 26.0 dB floor so step_lin stays INT8.
    with torch.no_grad():
        _, single_report = hoist_loop_invariant_conditioning(
            _SingleGraphRollout().eval(),
            example_step_inputs=inputs,
            varying_inputs=(0, 1),
            num_steps=10,
            config=cfg,
        )
    assert (
        single_report.denoise_step_report.quantization_map["step_lin"].scheme
        == QuantScheme.INT8_WEIGHT_ONLY
    )
    assert rollout is not None
