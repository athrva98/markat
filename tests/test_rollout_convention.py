"""Tests for the explicit rollout time convention (MKT-1314).

A velocity model ``v(x, t, scene) = 1 + t`` (scene cache of ones, ``x``
independent) has a closed-form Euler trajectory at K=4, so both conventions
are pinned against hand-computed values, not against the implementation:

* ``noise_at_zero``: t = 0, .25, .5, .75, dt = +.25 ->
  x = .25 * (1 + 1.25 + 1.5 + 1.75) = 1.375
* ``noise_at_one``: t = 1, .75, .5, .25, dt = -.25 ->
  x = -.25 * (2 + 1.75 + 1.5 + 1.25) = -1.625

All quantities are exact binary fractions, so equality is exact.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.exporter.onnx_export import _generate_cpp20_runner_header, export_hoisted_bundle
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    _rollout_time_grid,
    hoist_loop_invariant_conditioning,
)


class _SceneIdentity(nn.Module):
    def forward(self, scene: torch.Tensor) -> torch.Tensor:
        return scene


class _AnalyticVelocity(nn.Module):
    """``v(x, t, cache) = cache + t`` broadcast over the feature axis."""

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return cache + t.unsqueeze(1)


class _TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
        self.head = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return self.head(act + self.scene(scene) + t.unsqueeze(1))


def _analytic_rollout(convention: str = "noise_at_zero") -> HoistedDiffusionRollout:
    scene = fx.symbolic_trace(_SceneIdentity().eval())
    step = fx.symbolic_trace(_AnalyticVelocity().eval())
    return HoistedDiffusionRollout(
        scene_encoder=scene,
        denoise_step=step,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=4,
        convention=convention,
    ).eval()


def _host_loop(convention: str) -> torch.Tensor:
    """Manual host-convention Euler loop for ``v = 1 + t`` from ``x0 = 0``."""
    x = torch.zeros(2, 3)
    if convention == "noise_at_zero":
        t_start, dt = 0.0, 0.25
    else:
        t_start, dt = 1.0, -0.25
    for k in range(4):
        t_val = t_start + float(k) * dt
        x = x + dt * (1.0 + t_val)
    return x


def test_noise_at_zero_rollout_analytic_pin_and_default_backcompat() -> None:
    x0 = torch.zeros(2, 3)
    scene = torch.ones(2, 3)
    expected = torch.full((2, 3), 1.375)

    explicit = _analytic_rollout("noise_at_zero")
    assert explicit.convention == "noise_at_zero"

    # A rollout built without the argument keeps the historical default.
    scene_gm = fx.symbolic_trace(_SceneIdentity().eval())
    step_gm = fx.symbolic_trace(_AnalyticVelocity().eval())
    default = HoistedDiffusionRollout(
        scene_encoder=scene_gm,
        denoise_step=step_gm,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=4,
    ).eval()
    assert default.convention == "noise_at_zero"

    with torch.no_grad():
        assert torch.equal(explicit.rollout_euler(x0.clone(), scene), expected)
        assert torch.equal(default.rollout_euler(x0.clone(), scene), expected)
        assert torch.equal(
            default.rollout_euler(x0.clone(), scene, convention="noise_at_zero"), expected
        )
        assert torch.equal(default.forward(x0.clone(), scene), expected)
    assert torch.equal(_host_loop("noise_at_zero"), expected)


def test_noise_at_one_rollout_matches_host_loop_and_analytic() -> None:
    x0 = torch.zeros(2, 3)
    scene = torch.ones(2, 3)
    expected = torch.full((2, 3), -1.625)

    rollout = _analytic_rollout("noise_at_one")
    assert rollout.convention == "noise_at_one"
    with torch.no_grad():
        assert torch.equal(rollout.rollout_euler(x0.clone(), scene), expected)
        assert torch.equal(rollout.forward(x0.clone(), scene), expected)
        # Per-call override on a default instance, without mutating it.
        default = _analytic_rollout("noise_at_zero")
        assert torch.equal(
            default.rollout_euler(x0.clone(), scene, convention="noise_at_one"), expected
        )
        assert default.convention == "noise_at_zero"
        assert torch.equal(default.rollout_euler(x0.clone(), scene), _host_loop("noise_at_zero"))
    assert torch.equal(_host_loop("noise_at_one"), expected)


def test_rollout_time_grid_both_conventions_and_boundaries() -> None:
    assert _rollout_time_grid(4, "noise_at_zero") == (0.0, 1.0, 0.25)
    assert _rollout_time_grid(4, "noise_at_one") == (1.0, 0.0, -0.25)
    assert _rollout_time_grid(0, "noise_at_zero") == (0.0, 0.0, 1.0)
    assert _rollout_time_grid(0, "noise_at_one") == (1.0, 1.0, -1.0)
    t_start, t_end, dt = _rollout_time_grid(3, "noise_at_zero")
    assert (t_start, t_end) == (0.0, 1.0)
    assert dt == pytest.approx(1.0 / 3.0)
    t_start, t_end, dt = _rollout_time_grid(4, "noise_at_one")
    assert [t_start + float(k) * dt for k in range(4)] == [1.0, 0.75, 0.5, 0.25]


def test_invalid_convention_rejected_at_every_entry_point(tmp_path: Path) -> None:
    x0 = torch.zeros(2, 3)
    scene = torch.ones(2, 3)
    rollout = _analytic_rollout()

    with pytest.raises(ValueError, match="unknown rollout convention"):
        _analytic_rollout("NOISE_AT_ONE")
    with torch.no_grad(), pytest.raises(ValueError, match="unknown rollout convention"):
        rollout.rollout_euler(x0.clone(), scene, convention="bogus")
    with pytest.raises(ValueError, match="unknown rollout convention"):
        _rollout_time_grid(4, "bogus")

    torch.manual_seed(1314)
    policy = _TinyPolicy().eval()
    with pytest.raises(ValueError, match="unknown rollout convention"):
        hoist_loop_invariant_conditioning(
            policy,
            example_step_inputs=(torch.randn(2, 4), torch.zeros(2), torch.randn(2, 4)),
            varying_inputs=(0, 1),
            num_steps=4,
            convention="bogus",
        )

    out_dir = tmp_path / "bundle"
    with pytest.raises(ValueError, match="unknown rollout convention"):
        export_hoisted_bundle(
            rollout,
            x0.clone(),
            [scene],
            output_dir=out_dir,
            convention="bogus",
        )
    # Validation happens before any artifact is written.
    assert not (out_dir / "markat_schedule.json").exists()


def test_hoist_noise_at_one_fidelity_and_rollout_match_host_oracle() -> None:
    torch.manual_seed(1314)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=True,
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene),
        varying_inputs=(0, 1),
        num_steps=4,
        config=cfg,
        convention="noise_at_one",
    )
    assert rollout.convention == "noise_at_one"
    # Internal fidelity is exact-vs-hoisted under the declared convention: a
    # wrong-convention reference loop would make this mismatch measurably.
    assert report.rollout_fidelity is not None
    assert report.rollout_fidelity.max_abs_error <= 1e-6

    def oracle(t_start: float, dt: float) -> torch.Tensor:
        x = act.clone()
        with torch.no_grad():
            for k in range(4):
                t_k = torch.full((2,), t_start + float(k) * dt)
                x = x + dt * policy(x, t_k, scene)
        return x

    with torch.no_grad():
        out = rollout.rollout_euler(act.clone(), scene, num_steps=4)
    expected_one = oracle(1.0, -0.25)
    expected_zero = oracle(0.0, 0.25)
    torch.testing.assert_close(out, expected_one, rtol=0.0, atol=1e-6)
    # The conventions genuinely diverge on this policy, so the match above
    # cannot be satisfied by the historical hardcoded grid.
    divergence = float((expected_one - expected_zero).abs().max())
    assert divergence > 0.1


def _runner_constants(header: str) -> dict[str, float]:
    constants: dict[str, float] = {}
    for name in ("kStartTime", "kEndTime", "kStepDt"):
        match = re.search(rf"{name} = (-?[\d.]+)f;", header)
        assert match is not None, name
        constants[name] = float(match.group(1))
    return constants


def _simulate_from_constants(t_start: float, dt: float, num_steps: int) -> float:
    x = 0.0
    for k in range(num_steps):
        t_val = t_start + float(k) * dt
        x += dt * (1.0 + t_val)
    return x


def _export_and_check(
    tmp_path: Path,
    name: str,
    rollout: HoistedDiffusionRollout,
    convention: str | None,
    expected: float,
) -> dict[str, object]:
    x0 = torch.zeros(2, 3)
    scene = torch.ones(2, 3)
    kwargs: dict[str, object] = {}
    if convention is not None:
        kwargs["convention"] = convention
    report = export_hoisted_bundle(
        rollout, x0.clone(), [scene], output_dir=tmp_path / name, **kwargs
    )
    assert report.ort_rollout_fidelity is not None
    assert report.ort_rollout_fidelity.sqnr_db >= 40.0

    schedule = json.loads(report.schedule_json_path.read_text(encoding="utf-8"))
    if expected > 0:
        assert schedule["convention"] == "noise_at_zero"
        assert schedule["t_start"] == 0.0
        assert schedule["t_end"] == 1.0
        assert schedule["dt"] == 0.25
    else:
        assert schedule["convention"] == "noise_at_one"
        assert schedule["t_start"] == 1.0
        assert schedule["t_end"] == 0.0
        assert schedule["dt"] == -0.25
    assert schedule["num_steps"] == 4
    # A runner-side simulation driven only by the schedule fields lands on
    # the analytic trajectory for the declared convention.
    assert _simulate_from_constants(schedule["t_start"], schedule["dt"], schedule["num_steps"]) == expected

    header = report.cpp_runner_header_path.read_text(encoding="utf-8")
    constants = _runner_constants(header)
    assert constants["kStepDt"] == schedule["dt"]
    assert constants["kStartTime"] == schedule["t_start"]
    assert constants["kEndTime"] == schedule["t_end"]
    assert "kStartTime + static_cast<float>(k) * ControlLoopSchedule::kStepDt" in header
    assert "action_buffer[i] += ControlLoopSchedule::kStepDt * velocity_scratch[i];" in header
    assert _simulate_from_constants(constants["kStartTime"], constants["kStepDt"], 4) == expected
    return schedule


def test_exported_schedule_and_runner_follow_declared_convention(tmp_path: Path) -> None:
    # Declared on the rollout instance; export inherits it.
    sched_one = _export_and_check(tmp_path, "one", _analytic_rollout("noise_at_one"), None, -1.625)
    assert sched_one["convention"] == "noise_at_one"
    # Historical default is unchanged, including the positive signed dt.
    sched_zero = _export_and_check(tmp_path, "zero", _analytic_rollout("noise_at_zero"), None, 1.375)
    assert sched_zero["convention"] == "noise_at_zero"
    # Explicit export-time declaration overrides the instance default and
    # the ORT verification loop follows it (its fidelity stays high).
    sched_override = _export_and_check(
        tmp_path, "override", _analytic_rollout("noise_at_zero"), "noise_at_one", -1.625
    )
    assert sched_override["convention"] == "noise_at_one"


def test_runner_header_legacy_schedules_and_inconsistent_fields() -> None:
    with pytest.raises(ValueError, match="scene_cache_tensors entry must define a non-None 'shape'"):
        _generate_cpp20_runner_header(
            {"num_steps": 4, "dt": 0.25, "scene_cache_tensors": [{}]}
        )

    legacy_zero = _generate_cpp20_runner_header(
        {"num_steps": 4, "dt": 0.25, "scene_cache_tensors": [{"shape": [1, 4]}]}
    )
    constants = _runner_constants(legacy_zero)
    assert constants == {"kStartTime": 0.0, "kEndTime": 1.0, "kStepDt": 0.25}
    assert "kNumSceneCacheBuffers = 1" in legacy_zero

    # MKT-1328: promoted step-initializer entries are recorded distinctly in
    # the schedule and never counted as scene-cache buffers; a schedule
    # without the promoted field (legacy) keeps working unchanged.
    promoted_header = _generate_cpp20_runner_header(
        {
            "num_steps": 4,
            "dt": 0.25,
            "scene_cache_tensors": [{"shape": [1, 4]}],
            "promoted_constant_tensors": [
                {"step_initializer": "cached_scene_0", "shape": [4], "source": "step_initializer"},
                {"step_initializer": "cached_scene_2", "shape": [4], "source": "step_initializer"},
            ],
        }
    )
    assert "kNumSceneCacheBuffers = 1" in promoted_header

    legacy_one = _generate_cpp20_runner_header(
        {"num_steps": 4, "dt": -0.25, "scene_cache_tensors": [{"shape": [1, 4]}]}
    )
    constants = _runner_constants(legacy_one)
    assert constants == {"kStartTime": 1.0, "kEndTime": 0.0, "kStepDt": -0.25}

    explicit = _generate_cpp20_runner_header(
        {
            "num_steps": 4,
            "dt": -0.25,
            "convention": "noise_at_one",
            "t_start": 1.0,
            "t_end": 0.0,
            "scene_cache_tensors": [],
        }
    )
    assert _runner_constants(explicit)["kStartTime"] == 1.0

    # Declared convention with the t fields absent: the convention's exact
    # grid is emitted as the default.
    declared_no_t = _generate_cpp20_runner_header(
        {"num_steps": 4, "dt": -0.25, "convention": "noise_at_one", "scene_cache_tensors": []}
    )
    assert _runner_constants(declared_no_t) == {
        "kStartTime": 1.0,
        "kEndTime": 0.0,
        "kStepDt": -0.25,
    }

    # Reviewer probe (MKT-1314 follow-up): the dt sign agrees with the
    # convention but t_start does not -- emitting this runner would run
    # the t: 0 -> -0.75 grid under a noise_at_one declaration.
    with pytest.raises(ValueError, match="t_start/t_end disagree"):
        _generate_cpp20_runner_header(
            {
                "num_steps": 4,
                "dt": -0.25,
                "convention": "noise_at_one",
                "t_start": 0.0,
                "t_end": 0.0,
                "scene_cache_tensors": [],
            }
        )
    with pytest.raises(ValueError, match="t_start/t_end disagree"):
        _generate_cpp20_runner_header(
            {
                "num_steps": 4,
                "dt": 0.25,
                "convention": "noise_at_zero",
                "t_start": 0.0,
                "t_end": 0.0,
                "scene_cache_tensors": [],
            }
        )
    with pytest.raises(ValueError, match="t_start/t_end disagree"):
        _generate_cpp20_runner_header(
            {
                "num_steps": 4,
                "dt": -0.25,
                "convention": "noise_at_one",
                "t_start": 1.0,
                "t_end": 1.0,
                "scene_cache_tensors": [],
            }
        )

    with pytest.raises(ValueError, match="unknown rollout convention"):
        _generate_cpp20_runner_header(
            {"num_steps": 4, "dt": 0.25, "convention": "bogus", "scene_cache_tensors": []}
        )
    with pytest.raises(ValueError, match="sign disagrees"):
        _generate_cpp20_runner_header(
            {
                "num_steps": 4,
                "dt": 0.25,
                "convention": "noise_at_one",
                "t_start": 1.0,
                "t_end": 0.0,
                "scene_cache_tensors": [],
            }
        )
    with pytest.raises(ValueError, match="sign disagrees"):
        _generate_cpp20_runner_header(
            {
                "num_steps": 4,
                "dt": -0.25,
                "convention": "noise_at_zero",
                "t_start": 0.0,
                "t_end": 1.0,
                "scene_cache_tensors": [],
            }
        )
