# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MKT-1394 calibration cache reuse and adaptive guardrail ladder."""

from __future__ import annotations

import torch
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfiler
from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    QuantScheme,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.robotics.loop_hoister import (
    _BUNDLE_ROLLOUT_GUARDRAIL_LADDER,
    _next_adaptive_rung_index,
    hoist_loop_invariant_conditioning,
)
from markat.simplifier import MarkatSimplifier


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
    gen = torch.Generator().manual_seed(77)
    return (
        torch.randn(4, 512, generator=gen),
        torch.tensor(0.5),
        torch.randn(4, 512, generator=gen),
    )


def _hoist_config(**quant_overrides) -> SimplificationConfig:
    quant = dict(
        enabled=True,
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
        enable_smoothquant=False,
    )
    quant.update(quant_overrides)
    return SimplificationConfig(
        quantization=QuantizationConfig(**quant),
        algebraic=AlgebraicConfig(enable_egraph=False, enable_horizontal_fusion=False),
        structural=StructuralConfig(enabled=False),
        robotics=RoboticsConfig(enabled=False),
    )


def test_next_adaptive_rung_index_monotonic_and_bounded() -> None:
    ladder = _BUNDLE_ROLLOUT_GUARDRAIL_LADDER
    # Non-adaptive or non-positive gap always steps by 1.
    assert _next_adaptive_rung_index(ladder, 0, 20.0, adaptive=False) == 1
    assert _next_adaptive_rung_index(ladder, 0, 0.0, adaptive=True) == 1
    assert _next_adaptive_rung_index(ladder, 0, -2.0, adaptive=True) == 1
    # Small gap (<= 3.0 dB) does not skip (3.0, 0.0).
    assert _next_adaptive_rung_index(ladder, 0, 3.0, adaptive=True) == 1
    # Gap 5.0 dB skips (3.0, 0.0) [3.0 < 5.0] -> lands on (3.0, 3.0) [6.0 >= 5.0].
    assert _next_adaptive_rung_index(ladder, 0, 5.0, adaptive=True) == 2
    # Gap 8.0 dB skips (3.0, 0.0) and (3.0, 3.0) -> lands on (10.0, 3.0).
    assert _next_adaptive_rung_index(ladder, 0, 8.0, adaptive=True) == 3
    # Huge gap skips finite rungs but stops at (None, 10.0) [index 5], never skipping None rungs.
    assert _next_adaptive_rung_index(ladder, 0, 200.0, adaptive=True) == 5
    # From index 5, advances monotonically to terminal (None, None) [index 6].
    assert _next_adaptive_rung_index(ladder, 5, 200.0, adaptive=True) == 6
    # Bounded at terminal rung.
    assert _next_adaptive_rung_index(ladder, 6, 200.0, adaptive=True) == 7


def test_adaptive_ladder_skips_insufficient_rungs_and_reaches_fp32_terminal() -> None:
    cfg = _hoist_config(min_sqnr_db=200.0, adaptive_guardrail_ladder=True)
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
    )
    events = report.bundle_rollout_guardrail_events
    # Rung 0 -> skips finite rungs 1..4 -> rung 5 (None, 10.0) -> rung 6 (None, None).
    assert len(events) == 3
    assert "Matched rollout rung 0" in events[0].description
    assert "Matched rollout rung 5" in events[1].description
    assert "Matched rollout rung 6" in events[2].description
    assert events[-1].description.count("FP32/no-quant") == 2
    assert report.scene_encoder_report.quantization_map == {}
    assert report.denoise_step_report.quantization_map == {}


def test_calibration_cache_reuses_profile_across_guardrail_rungs(monkeypatch) -> None:
    calls = 0
    orig = CalibrationProfiler.collect_layer_activations_and_sensitivity

    def _counting_collect(self, gm, batches, output_channel_weights=None):
        nonlocal calls
        calls += 1
        return orig(self, gm, batches, output_channel_weights=output_channel_weights)

    monkeypatch.setattr(
        CalibrationProfiler,
        "collect_layer_activations_and_sensitivity",
        _counting_collect,
    )

    # Exhaust all 7 rungs without adaptive skipping: scene is calibrated 3 times
    # (0.0, 3.0, 10.0) and step is calibrated once per distinct scene_key (3 times:
    # rung 0, rung 1/2 shared, rung 3/4 shared, plus rung 5 where scene=None) ->
    # 5 calls instead of 10+ uncached calls (scene at 0/3/10 + step at 0/1/2/3/4/5).
    cfg = _hoist_config(min_sqnr_db=200.0, adaptive_guardrail_ladder=False)
    _, report = hoist_loop_invariant_conditioning(
        _SerialRollout().eval(),
        example_step_inputs=_serial_inputs(),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
    )
    assert len(report.bundle_rollout_guardrail_events) == len(
        _BUNDLE_ROLLOUT_GUARDRAIL_LADDER
    )
    # Scene (0.0, 3.0, 10.0) reuses the cached profile across all 3 scene rungs (1 call);
    # step reuses the cached profile whenever scene_cache is unchanged (2 calls total vs 9 uncached).
    assert calls == 2


def test_simplifier_calibration_cache_key_invalidates_on_weights_and_inputs() -> None:
    cache: dict = {}
    cfg = _hoist_config(min_sqnr_db=20.0)
    m1 = nn.Sequential(nn.Linear(64, 64), nn.ReLU()).eval()
    m2 = nn.Sequential(nn.Linear(64, 64), nn.ReLU()).eval()
    with torch.no_grad():
        m2[0].weight.copy_(m1[0].weight + 1.0)
    x1 = torch.randn(2, 64)
    x2 = torch.randn(2, 64)

    s1 = MarkatSimplifier(config=cfg, calibration_cache=cache)
    s1.simplify(m1, example_inputs=(x1,))
    assert len(cache) == 1

    # Same model + same input tensor reuses cache.
    s2 = MarkatSimplifier(config=cfg, calibration_cache=cache)
    s2.simplify(m1, example_inputs=(x1,))
    assert len(cache) == 1

    # Different weights -> cache miss (new entry).
    s3 = MarkatSimplifier(config=cfg, calibration_cache=cache)
    s3.simplify(m2, example_inputs=(x1,))
    assert len(cache) == 2

    # Different input tensor -> cache miss (new entry).
    s4 = MarkatSimplifier(config=cfg, calibration_cache=cache)
    s4.simplify(m1, example_inputs=(x2,))
    assert len(cache) == 3

    # Empty parameter tensor + large parameter tensor (>4096 elements) key branch coverage.
    m_large = nn.Sequential(nn.Linear(128, 64, bias=False)).eval()
    s5 = MarkatSimplifier(config=cfg, calibration_cache=cache)
    s5.simplify(m_large, example_inputs=(torch.randn(2, 128),))
    assert len(cache) == 4
