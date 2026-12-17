"""MKT-1378: bundle-level matched-rollout guardrail in the loop hoister.

Per-graph planner acceptance cannot see the matched composition: the
step graph's activation scales are calibrated on the post-quant scene
cache, so per-graph energies do not add independently into the rollout
(measured on the real SmolVLA bundle by MKT-1372: both graphs improved
per-graph while the matched rollout degraded 25.54 -> 21.39 dB). The
hoister therefore evaluates the matched bundle rollout against the
eager joint reference after planning, and on a floor miss escalates one
graph's effective fidelity target at a time along a bounded ladder
terminating at FP32/no-quant for both graphs.

Fixture: the tuned serial two-Linear bundle from MKT-1372. At the
configured 26.0 dB floor each graph passes alone (scene 26.89 dB, step
27.23 dB) but the matched rollout misses (25.23 dB, rel-L2 0.0547).
The guardrail must recover >= floor, record every rung's measured
SQNR, terminate deterministically at FP32/no-quant when the floor is
unreachable, and leave single-graph / disabled / unverified planning
exactly on the historical single-pass path.
"""

from __future__ import annotations

import copy
import math
import re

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
    _BUNDLE_ROLLOUT_GUARDRAIL_LADDER,
    _bundle_rung_config,
    _derive_bundle_error_graph_count,
    hoist_loop_invariant_conditioning,
)


def _spiked_linear(d_in: int, d_out: int, sigma: float, seed: int) -> nn.Linear:
    """Linear whose per-row INT8 weight-only SQNR is tuned by ``sigma``."""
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
        self.scene_lin = _spiked_linear(512, 512, 0.055, seed=11)
        self.step_lin = _spiked_linear(1024, 512, 0.055, seed=22)

    def forward(
        self, action: torch.Tensor, t: torch.Tensor, obs: torch.Tensor
    ) -> torch.Tensor:
        cache = self.scene_lin(obs)
        h = torch.cat([action * 3.0, cache], dim=1)
        return self.step_lin(h) * (1.0 + 0.01 * t.reshape(-1, 1).float())


class _SingleErrorGraph(nn.Module):
    """Only the step graph carries an eligible Linear (G = 1 bundle)."""

    def __init__(self) -> None:
        super().__init__()
        self.step_lin = _spiked_linear(1024, 512, 0.0435, seed=22)

    def forward(
        self, action: torch.Tensor, t: torch.Tensor, obs: torch.Tensor
    ) -> torch.Tensor:
        cache = obs * 2.0 + obs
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


def _hoist(config: SimplificationConfig, model=None, **kwargs):
    model = model if model is not None else _SerialRollout().eval()
    with torch.no_grad():
        return hoist_loop_invariant_conditioning(
            model,
            example_step_inputs=_serial_inputs(),
            varying_inputs=(0, 1),
            num_steps=10,
            config=config,
            **kwargs,
        )


def _rung_sqnr(description: str) -> float:
    match = re.search(r"SQNR=(-?[\d.]+) dB", description)
    assert match is not None, description
    return float(match.group(1))


def _quant_snapshot(cfg: SimplificationConfig) -> dict:
    return copy.deepcopy(vars(cfg.quantization))


# --- rung config channel: identity at delta 0, copy-only escalation ---------


def test_rung_config_zero_delta_is_caller_object_and_fp32_is_copy() -> None:
    cfg = _hoist_config()
    assert _bundle_rung_config(cfg, 0.0) is cfg

    raised = _bundle_rung_config(cfg, 3.0)
    assert raised is not cfg
    assert raised.quantization.min_sqnr_db == pytest.approx(29.0)
    assert raised.quantization.max_relative_l2_error == pytest.approx(
        0.05 * 10.0 ** (-3.0 / 20.0)
    )
    # Caller config untouched by the copy.
    assert cfg.quantization.min_sqnr_db == 26.0
    assert cfg.quantization.max_relative_l2_error == 0.05

    fp32 = _bundle_rung_config(cfg, None)
    assert fp32 is not cfg
    assert fp32.quantization.enabled is False
    assert cfg.quantization.enabled is True

    # Already-disabled quantization: the FP32 rung is the base itself.
    cfg.quantization.enabled = False
    assert _bundle_rung_config(cfg, None) is cfg


def test_ladder_is_bounded_and_terminates_at_fp32_both() -> None:
    ladder = _BUNDLE_ROLLOUT_GUARDRAIL_LADDER
    assert ladder[0] == (0.0, 0.0)
    assert ladder[-1] == (None, None)
    # One graph's target changes per rung (scene changes also force the
    # matched step replan at its current target, never a step change too).
    for prev, cur in zip(ladder, ladder[1:]):
        changed = [a != b for a, b in zip(prev, cur)]
        assert changed[0] or changed[1]
        assert not (changed[0] and changed[1]), (prev, cur)


# --- matched-rollout miss at rung 0, escalation recovers ---------------------


def test_guardrail_recovers_matched_rollout_miss() -> None:
    cfg = _hoist_config()
    snapshot = _quant_snapshot(cfg)
    _, report = _hoist(cfg, convention="noise_at_zero")

    events = report.bundle_rollout_guardrail_events
    assert events, "guardrail must record at least the initial rung"
    assert all(e.phase == "bundle_rollout_guardrail" for e in events)
    assert len(events) <= len(_BUNDLE_ROLLOUT_GUARDRAIL_LADDER)
    # Rung indices are sequential deterministic observables.
    for idx, event in enumerate(events):
        assert f"rung {idx}" in event.description

    # Rung 0 is the historical single-pass bundle: each graph meets the
    # floor alone, the matched rollout misses it.
    assert _rung_sqnr(events[0].description) < 26.0
    assert "miss" in events[0].description
    # The final rung passes and its recorded SQNR is the report fidelity.
    assert "pass" in events[-1].description
    rollout_fid = report.rollout_fidelity
    assert rollout_fid is not None
    assert rollout_fid.sqnr_db >= 26.0
    assert rollout_fid.relative_l2_error <= 0.05
    assert _rung_sqnr(events[-1].description) == pytest.approx(
        rollout_fid.sqnr_db, abs=0.01
    )
    assert len(events) >= 2, "recovery required at least one escalation"

    # Forward accounting: one eager reference rollout (10 forwards) plus
    # one scene encode + 10 step forwards per evaluated rung.
    assert report.fidelity_rollout_forwards == 10 + len(events) * 11

    # The caller's config was never mutated by any rung.
    assert _quant_snapshot(cfg) == snapshot

    summary = report.summary()
    assert "Bundle Rollout Guardrail" in summary
    assert events[-1].description in summary


def test_guardrail_honours_noise_at_one_convention() -> None:
    _, report = _hoist(_hoist_config(), convention="noise_at_one")
    events = report.bundle_rollout_guardrail_events
    assert events and _rung_sqnr(events[0].description) < 26.0
    assert report.rollout_fidelity is not None
    assert report.rollout_fidelity.sqnr_db >= 26.0
    assert "pass" in events[-1].description


def test_guardrail_uses_live_configured_floor() -> None:
    """Floor is read from the config, not invented: a 20 dB floor passes rung 0."""
    cfg = _hoist_config(min_sqnr_db=20.0, max_relative_l2_error=0.10)
    _, report = _hoist(cfg, convention="noise_at_zero")
    events = report.bundle_rollout_guardrail_events
    assert len(events) == 1
    assert "vs floor 20.00 dB" in events[0].description
    assert "pass" in events[0].description


# --- ladder exhaustion: FP32 terminal rung pinned ----------------------------


def test_unreachable_floor_exhausts_ladder_to_fp32_both_graphs() -> None:
    cfg = _hoist_config(min_sqnr_db=200.0, adaptive_guardrail_ladder=False)
    snapshot = _quant_snapshot(cfg)
    _, report = _hoist(cfg, convention="noise_at_zero")

    events = report.bundle_rollout_guardrail_events
    assert len(events) == len(_BUNDLE_ROLLOUT_GUARDRAIL_LADDER)
    assert all("miss" in e.description for e in events)
    assert events[-1].description.count("FP32/no-quant") == 2
    # Terminal bundle is planned with quantization disabled for both
    # graphs: no planner decisions survive on either graph.
    assert report.scene_encoder_report.quantization_map == {}
    assert report.denoise_step_report.quantization_map == {}
    assert _quant_snapshot(cfg) == snapshot


# --- inert branches: behaviour unchanged --------------------------------------


def test_quantization_disabled_guardrail_inert_and_exact() -> None:
    _, report = _hoist(_hoist_config(enabled=False), convention="noise_at_zero")
    assert report.bundle_rollout_guardrail_events == ()
    assert report.scene_encoder_report.quantization_map == {}
    rollout_fid = report.rollout_fidelity
    assert rollout_fid is not None
    assert rollout_fid.sqnr_db >= 26.0


def test_verify_numerics_off_guardrail_inert_legacy_selection() -> None:
    cfg = _hoist_config()
    cfg.verify_numerics = False
    _, report = _hoist(cfg, convention="noise_at_zero")
    assert report.bundle_rollout_guardrail_events == ()
    assert report.rollout_fidelity is None
    # Historical single-pass selection (both graphs keep INT8).
    assert _schemes(report.scene_encoder_report)["scene_lin"] == "int8_weight_only"
    assert _schemes(report.denoise_step_report)["step_lin"] == "int8_weight_only"


def test_single_error_graph_bundle_guardrail_inert_byte_identical() -> None:
    """G = 1 bundle: no escalation; outputs identical to the unverified pass."""
    cfg = _hoist_config()
    rollout, report = _hoist(cfg, model=_SingleErrorGraph().eval())
    assert report.bundle_rollout_guardrail_events == ()

    cfg_off = _hoist_config()
    cfg_off.verify_numerics = False
    rollout_off, _ = _hoist(cfg_off, model=_SingleErrorGraph().eval())

    action, _t, obs = _serial_inputs()
    with torch.no_grad():
        out = rollout.rollout_euler(action, obs)
        out_off = rollout_off.rollout_euler(action, obs)
    assert torch.equal(out, out_off)
    assert _schemes(report.denoise_step_report)["step_lin"] == "int8_weight_only"


def test_derive_count_single_and_multi_graph() -> None:
    import torch.fx as fx

    from markat.robotics.loop_hoister import (
        _graph_may_contribute_quantization_error,
    )

    qconfig = QuantizationConfig(min_weight_elements=0, quantize_conv2d=True)
    disabled = QuantizationConfig(enabled=False, min_weight_elements=0)

    class _Plain(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    plain_gm = fx.symbolic_trace(_Plain())
    serial_gm = fx.symbolic_trace(_SerialRollout().eval())
    assert _graph_may_contribute_quantization_error(plain_gm, qconfig) is False
    assert _graph_may_contribute_quantization_error(serial_gm, disabled) is False
    assert _derive_bundle_error_graph_count(serial_gm, plain_gm, qconfig) == 1
    assert _derive_bundle_error_graph_count(serial_gm, serial_gm, qconfig) == 2
    assert math.isfinite(_rung_sqnr("SQNR=25.23 dB"))


def test_non_euler_varying_signature_skips_guardrail() -> None:
    """varying != (action, t): no fidelity rollout today, no guardrail either."""

    class _ThreeVarying(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene_lin = _spiked_linear(512, 512, 0.0303, seed=11)
            self.step_lin = _spiked_linear(1536, 512, 0.0435, seed=22)

        def forward(
            self,
            action: torch.Tensor,
            t: torch.Tensor,
            aux: torch.Tensor,
            obs: torch.Tensor,
        ) -> torch.Tensor:
            cache = self.scene_lin(obs)
            h = torch.cat([action, aux, cache], dim=1)
            return self.step_lin(h)

    gen = torch.Generator().manual_seed(5)
    ex = (
        torch.randn(2, 512, generator=gen),
        torch.rand(2, generator=gen),
        torch.randn(2, 512, generator=gen),
        torch.randn(2, 512, generator=gen),
    )
    with torch.no_grad():
        _, report = hoist_loop_invariant_conditioning(
            _ThreeVarying().eval(),
            example_step_inputs=ex,
            varying_inputs=(0, 1, 2),
            num_steps=10,
            config=_hoist_config(),
            convention="noise_at_zero",
        )
    assert report.rollout_fidelity is None
    assert report.bundle_rollout_guardrail_events == ()
