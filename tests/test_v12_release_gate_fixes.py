# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for v1.2.0 release-registry gate timing, Stage-2 budgets, and TRT fallback."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from markat.benchmark.oracle import LatencyStats, compute_latency_stats
from markat.ponnx import export_ponnx
from markat.resolve.screener import Stage1ScreeningResult, screen_choice_groups
from markat.resolve.stage2 import _paired_interleaved_accept, resolve_whole_graph

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_release_registry_gate_v12_test",
    ROOT / "scripts" / "release_registry_gate.py",
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class _StepClock:
    """Deterministic fake clock advancing by *step* on every call (MKT-217)."""

    def __init__(self, start: float = 0.0, step: float = 1.0) -> None:
        self.now = float(start)
        self.step = float(step)

    def __call__(self) -> float:
        val = self.now
        self.now += self.step
        return val


def _two_cand_ponnx() -> onnx.ModelProto:
    mod = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    return pm


def _write_single_model_fixture(tmp_path: Path, key: str = "tiny_lin") -> tuple[Path, Path, dict[str, np.ndarray]]:
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        f"  - key: {key}\n"
        "    repo: dummy/tiny\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: v1.2 regression fixture\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    (ponnx_dir / f"{key}.ponnx").write_bytes(pm.SerializeToString())
    feed = {"input_1": x.numpy()}
    np.savez(ponnx_dir / f"{key}_feed.npz", **feed)
    return manifest_path, ponnx_dir, feed


def test_resolve_whole_graph_paired_confirm_pairs_and_validation() -> None:
    pm = _two_cand_ponnx()
    group_ids = [
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert group_ids

    class _FasterSecondOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, model: Any, feed: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False) -> LatencyStats:
            self.calls += 1
            if self.calls == 1:
                self._base_key = model.SerializeToString()
                lat = 10.0
            else:
                lat = 10.0 if model.SerializeToString() == self._base_key else 2.0
            return compute_latency_stats([lat] * max(1, timed_iters))

    s1_pick = Stage1ScreeningResult(
        winner_choices={gid: (1 if i == 0 else 0) for i, gid in enumerate(group_ids)},
        rankings={gid: [0] for gid in group_ids},
        relative_latency_shares={gid: 1.0 / len(group_ids) for gid in group_ids},
    )
    feed = {"input_1": np.ones((1, 4), dtype=np.float32)}
    raw = _FasterSecondOracle()
    res = resolve_whole_graph(
        pm,
        s1_pick,
        raw,
        feed,
        max_evaluations=2,
        warmup_iters=0,
        timed_iters=2,
        check_output_finite=False,
        paired_confirm_pairs=5,
    )
    assert res.evaluations_used == 2
    assert res.winning_choices == s1_pick.winner_choices
    # 2 budgeted evals + 5 interleaved pairs (10 fresh calls) = 12 oracle calls.
    assert raw.calls == 12

    for bad_pairs in (0, -1, True):
        with pytest.raises(ValueError, match="paired_confirm_pairs"):
            resolve_whole_graph(pm, s1_pick, raw, feed, paired_confirm_pairs=bad_pairs)


def test_cmd_local_identical_baseline_avoids_jitter_regression(tmp_path: Path) -> None:
    """When winning_choices == base_choices (no overrides), speedup must be exactly 1.0."""
    manifest_path, ponnx_dir, _feed = _write_single_model_fixture(tmp_path)
    pm = onnx.load(str(ponnx_dir / "tiny_lin.ponnx"), load_external_data=False)
    base_choices = gate._collect_base_choices(pm)
    from markat.ponnx import materialize_onnx

    base_onnx, _ = materialize_onnx(pm, base_choices, base_dir=ponnx_dir)

    seen_paired_calls = 0

    def _forbidden_paired(*_args: Any, **_kwargs: Any) -> tuple[float, float]:
        nonlocal seen_paired_calls
        seen_paired_calls += 1
        return (10.0, 12.0)

    class _FakeLiveOracle:
        providers = ["CPUExecutionProvider"]

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            self.calls += 1
            return compute_latency_stats([10.0 + 0.1 * self.calls] * 5)

    fake_oracle = _FakeLiveOracle()

    def _fake_resolve(*_a: Any, **kwargs: Any) -> Any:
        assert kwargs.get("budget") == 12
        assert kwargs.get("paired_confirm_pairs") == 5
        assert kwargs.get("time_budget_s") == 45.0
        return types.SimpleNamespace(
            winning_model=base_onnx,
            stage2_result=types.SimpleNamespace(
                winning_choices=dict(base_choices),
                winning_site_overrides={},
                fell_back_to_baseline=True,
            ),
        )

    out_json = tmp_path / "shard.json"
    with (
        patch("markat.resolve.resolve_ponnx", side_effect=_fake_resolve),
        patch("markat.benchmark.oracle.create_oracle", return_value=fake_oracle),
        patch.object(gate, "_paired_interleaved_p50", side_effect=_forbidden_paired),
    ):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "cpu",
                    "--budget",
                    "12",
                    "--time-budget-s",
                    "45.0",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 0
    assert seen_paired_calls == 0
    assert fake_oracle.calls == 5
    row = json.loads(out_json.read_text(encoding="utf-8"))["results"][0]
    assert row["status"] == "ok"
    assert row["speedup"] == 1.0
    assert row["baseline_p50_ms"] == row["resolved_p50_ms"]


def test_stage2_and_screener_respect_deterministic_step_clock_time_budget() -> None:
    pm = _two_cand_ponnx()
    group_ids = [
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert group_ids

    class _CpuMockOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, _m: Any, _f: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False) -> LatencyStats:
            self.calls += 1
            return compute_latency_stats([10.0] * max(1, timed_iters))

    # Stage-1: budget expires immediately after first tick, leaving remaining groups unscreened with choice 0.
    s1_oracle = _CpuMockOracle()
    s1 = screen_choice_groups(
        pm,
        s1_oracle,
        None,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        time_budget_s=0.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert s1.winner_choices[group_ids[0]] == 0
    assert s1_oracle.calls == 0

    # Stage-2: budget expires before evaluating non-baseline candidates; returns baseline cleanly.
    s1_fake = Stage1ScreeningResult(
        winner_choices={gid: 0 for gid in group_ids},
        rankings={gid: [0] for gid in group_ids},
        relative_latency_shares={gid: 1.0 / len(group_ids) for gid in group_ids},
    )
    s2_oracle = _CpuMockOracle()
    feed = {"input_1": np.ones((1, 4), dtype=np.float32)}
    s2 = resolve_whole_graph(
        pm,
        s1_fake,
        s2_oracle,
        feed,
        max_evaluations=20,
        warmup_iters=0,
        timed_iters=1,
        check_output_finite=False,
        time_budget_s=0.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert s2.winning_choices == {gid: 0 for gid in group_ids}
    assert s2.evaluations_used == 1

    # Invalid time_budget_s / budget CLI args rejected cleanly.
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="time_budget_s"):
            resolve_whole_graph(pm, s1_fake, s2_oracle, feed, time_budget_s=bad)
        with pytest.raises(ValueError, match="time_budget_s"):
            screen_choice_groups(pm, s1_oracle, None, time_budget_s=bad)
