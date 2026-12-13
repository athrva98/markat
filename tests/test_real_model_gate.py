# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/real_model_gate.py (MKT-1369) with synthetic cell runners.

No checkpoint is needed: matrix enumeration, census counting, per-cell
pass/fail evaluation, and failure aggregation are exercised on synthetic
inputs. The gate itself (real checkpoint) is a CI job, not this suite.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from markat.backends.profiles import TargetBackendProfile
from markat.config import QuantizationConfig, QuantScheme

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "real_model_gate.py"
_spec = importlib.util.spec_from_file_location("real_model_gate", _SCRIPT)
gate = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)


def _passing_raw(floor_db: float) -> dict:
    return {
        "sqnr_db": floor_db + 10.0,
        "checker_ok": True,
        "checker_error": None,
        "step_scatternd": 0,
        "scene_scatternd": 0,
        "fusion_events": 92,
        "ep": ["CPUExecutionProvider"],
        "ort_skip_reason": None,
        "exception": None,
        "latency_ms": 12.5,
    }


def test_matrix_enumeration_matches_thor_profile_exactly():
    profile = TargetBackendProfile.tensorrt_thor()
    cells = gate.enumerate_matrix(profile)
    assert cells[0].scheme is None
    assert cells[0].label == "baseline_noquant"
    assert cells[0].quantization_enabled is False
    assert [c.scheme for c in cells[1:]] == list(profile.allowed_schemes)
    assert len(cells) == len(profile.allowed_schemes) + 1
    assert all(c.quantization_enabled for c in cells[1:])
    assert [c.label for c in cells[1:]] == [s.value for s in profile.allowed_schemes]
    assert len({c.label for c in cells}) == len(cells)


def test_matrix_enumeration_is_programmatic_from_profile():
    profile = dataclasses.replace(
        TargetBackendProfile.tensorrt_thor(),
        allowed_schemes=[QuantScheme.INT8_DYNAMIC, QuantScheme.FP16],
    )
    cells = gate.enumerate_matrix(profile)
    assert [c.scheme for c in cells] == [None, QuantScheme.INT8_DYNAMIC, QuantScheme.FP16]


def test_empty_profile_schemes_fail_loudly():
    profile = dataclasses.replace(
        TargetBackendProfile.tensorrt_thor(), allowed_schemes=[]
    )
    with pytest.raises(ValueError, match="empty"):
        gate.enumerate_matrix(profile)


def test_empty_matrix_run_fails_loudly_and_runner_never_called():
    calls: list[str] = []

    def runner(cell):
        calls.append(cell.label)
        return _passing_raw(gate.default_sqnr_floor_db())

    with pytest.raises(ValueError, match="empty"):
        gate.run_matrix([], runner)
    assert calls == []


def test_sqnr_floor_is_read_from_config_code():
    assert gate.default_sqnr_floor_db() == QuantizationConfig().min_sqnr_db


def test_build_cell_config_uses_defaults_with_single_scheme_forced():
    profile = TargetBackendProfile.tensorrt_thor()
    baseline = gate.build_cell_config(gate.MatrixCell(None), profile)
    assert baseline.quantization.enabled is False
    assert baseline.algebraic.enabled is True
    assert baseline.algebraic.enable_egraph is True
    assert baseline.structural.enabled is True
    assert baseline.robotics.enabled is True
    assert baseline.quantization.min_sqnr_db == QuantizationConfig().min_sqnr_db

    forced = gate.build_cell_config(
        gate.MatrixCell(QuantScheme.FP8_E4M3_QDQ), profile
    )
    assert forced.quantization.enabled is True
    assert forced.quantization.candidate_schemes == [QuantScheme.FP8_E4M3_QDQ]
    assert forced.quantization.min_sqnr_db == QuantizationConfig().min_sqnr_db
    assert forced.quantization.max_relative_l2_error == (
        QuantizationConfig().max_relative_l2_error
    )
    assert forced.algebraic.enabled is True
    assert forced.algebraic.enable_egraph is True
    assert forced.structural.enabled is True
    assert forced.target_backend is profile


def test_happy_path_all_cells_pass_and_exit_zero():
    profile = dataclasses.replace(
        TargetBackendProfile.tensorrt_thor(),
        allowed_schemes=[QuantScheme.FP32, QuantScheme.FP16],
    )
    cells = gate.enumerate_matrix(profile)
    floor = gate.default_sqnr_floor_db()
    calls: list[str] = []

    def runner(cell):
        calls.append(cell.label)
        return _passing_raw(floor)

    results = gate.run_matrix(cells, runner, floor_db=floor)
    assert calls == [c.label for c in cells]
    assert [r["cell"] for r in results] == [c.label for c in cells]
    assert all(r["passed"] for r in results)
    assert all(r["reasons"] == [] for r in results)
    assert gate.aggregate_exit_code(results) == 0
    table = gate.format_table(results)
    assert "PASS" in table
    assert "baseline_noquant" in table
    for r in results:
        json.dumps(r)


def test_failing_cell_aggregation_continues_and_exit_one():
    cells = [
        gate.MatrixCell(None),
        gate.MatrixCell(QuantScheme.FP16),
        gate.MatrixCell(QuantScheme.FP8_E4M3_QDQ),
    ]
    floor = gate.default_sqnr_floor_db()
    calls: list[str] = []

    def runner(cell):
        calls.append(cell.label)
        if cell.scheme == QuantScheme.FP16:
            raise RuntimeError("synthetic cell boom")
        raw = _passing_raw(floor)
        if cell.scheme == QuantScheme.FP8_E4M3_QDQ:
            raw["sqnr_db"] = floor - 4.3
        return raw

    results = gate.run_matrix(cells, runner, floor_db=floor)
    assert calls == [c.label for c in cells]
    assert results[0]["passed"] is True
    assert results[1]["passed"] is False
    assert "synthetic cell boom" in results[1]["exception"]
    assert "synthetic cell boom" in results[1]["reasons"][0]
    assert results[2]["passed"] is False
    assert any("SQNR" in reason and "below floor" in reason for reason in results[2]["reasons"])
    assert results[2]["sqnr_db"] == pytest.approx(floor - 4.3)
    assert gate.aggregate_exit_code(results) == 1
    table = gate.format_table(results)
    assert "FAIL" in table
    assert "cells passed: 1/3" in table


def test_evaluate_cell_census_and_checker_reasons():
    floor = gate.default_sqnr_floor_db()

    raw = _passing_raw(floor)
    raw["step_scatternd"] = 78
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("ScatterND" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["fusion_events"] = 0
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("fusion" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["checker_ok"] = False
    raw["checker_error"] = "ValidationError: synthetic"
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("ValidationError: synthetic" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["sqnr_db"] = None
    raw["ort_skip_reason"] = "op_not_implemented: synthetic skip"
    result = gate.evaluate_cell("bf16", raw, floor)
    assert result["passed"] is False
    assert any("fidelity unavailable" in reason for reason in result["reasons"])
    assert "op_not_implemented: synthetic skip" in result["reasons"][0]


def test_census_counts_scatternd_on_synthetic_onnx_proto():
    import onnx
    from onnx import helper

    nodes = [
        helper.make_node("MatMul", ["a", "b"], ["c"]),
        helper.make_node("ScatterND", ["c", "i", "u"], ["d"]),
        helper.make_node("ScatterND", ["d", "i", "u"], ["e"]),
        helper.make_node("Identity", ["e"], ["f"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic",
        [helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("f", onnx.TensorProto.FLOAT, [1, 2])],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    census = gate.census_onnx_proto(proto)
    assert census == {"nodes": 4, "scatternd": 2}


def test_census_counts_zero_scatternd_on_synthetic_clean_proto():
    import onnx
    from onnx import helper

    nodes = [helper.make_node("Relu", ["a"], ["f"])]
    graph = helper.make_graph(
        nodes,
        "synthetic_clean",
        [helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("f", onnx.TensorProto.FLOAT, [1, 2])],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    assert gate.census_onnx_proto(proto)["scatternd"] == 0


def test_aggregate_exit_code_empty_results_is_one():
    assert gate.aggregate_exit_code([]) == 1
