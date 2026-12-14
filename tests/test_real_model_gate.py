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
from types import SimpleNamespace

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
        "egraph_events": 14,
        "egraph_extractions": 12,
        "egraph_triggered_total": 40,
        "egraph_distinct_rules": ["div_const_to_mul_recip", "layout_pushdown_reshape_mul"],
        "egraph_node_delta": 25,
        "egraph_parity": None,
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
    # Fusion is structural evidence, never presented as e-graph evidence.
    assert any("structural" in reason for reason in result["reasons"])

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


def _report_with_rewrites(scene_events, step_events):
    return SimpleNamespace(
        scene_encoder_report=SimpleNamespace(rewrites=list(scene_events)),
        denoise_step_report=SimpleNamespace(rewrites=list(step_events)),
    )


def _extraction_event(total, rules, nodes_before, nodes_after):
    return SimpleNamespace(
        phase="algebraic_egraph",
        rule_name="+".join(rules[:5]),
        description=(
            f"Equality saturation applied {total} rule(s) ({', '.join(rules)}), "
            f"reducing subgraph cost 1.000 us -> 0.500 us"
        ),
        nodes_before=nodes_before,
        nodes_after=nodes_after,
    )


def test_egraph_census_parses_extractions_and_excludes_template_delta():
    template_event = SimpleNamespace(
        phase="algebraic_egraph",
        rule_name="block_template_instantiation",
        description=(
            "Saturated structural template abcdef012345 once and instantiated "
            "its rewrite recipe across 4 isomorphic instance(s) (3 op step(s))"
        ),
        nodes_before=100,
        nodes_after=90,
    )
    other_event = SimpleNamespace(
        phase="horizontal_fusion",
        rule_name="sibling_linear_fusion",
        description="fused",
        nodes_before=50,
        nodes_after=40,
    )
    report = _report_with_rewrites(
        [
            _extraction_event(3, ["rule_a", "rule_b", "rule_a"], 10, 7),
            template_event,
            other_event,
        ],
        [_extraction_event(2, ["rule_b", "rule_c"], 20, 18)],
    )
    census = gate.egraph_census(report)
    assert census["events"] == 3
    assert census["extractions"] == 2
    assert census["triggered_total"] == 5
    assert census["distinct_rules"] == ["rule_a", "rule_b", "rule_c"]
    assert census["distinct_rule_count"] == 3
    # Extraction deltas only: (10-7) + (20-18); the template event's
    # whole-graph 100->90 repeat must not be summed in.
    assert census["node_delta"] == 5


def test_parse_triggered_rules_non_extraction_returns_none():
    assert gate.parse_triggered_rules("Saturated structural template x") is None
    assert gate.parse_triggered_rules("") is None


def test_interim_egraph_floor_noop_extraction_cannot_pass():
    floor = gate.default_sqnr_floor_db()

    raw = _passing_raw(floor)
    raw["egraph_extractions"] = 9
    raw["egraph_triggered_total"] = 9
    raw["egraph_node_delta"] = 0
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("node delta" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["egraph_extractions"] = gate.INTERIM_MIN_EGRAPH_EXTRACTIONS
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("extractions" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["egraph_triggered_total"] = gate.INTERIM_MIN_EGRAPH_TRIGGERED
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("triggered-rule total" in reason for reason in result["reasons"])

    raw = _passing_raw(floor)
    raw["egraph_extractions"] = None
    result = gate.evaluate_cell("fp16", raw, floor)
    assert result["passed"] is False
    assert any("e-graph census unavailable" in reason for reason in result["reasons"])


def test_egraph_parity_record_structure_for_baseline_cell():
    census = {
        "events": 3,
        "extractions": 2,
        "triggered_total": 5,
        "distinct_rules": ["rule_a"],
        "distinct_rule_count": 1,
        "node_delta": 4,
    }
    rust_record = gate.egraph_parity_record(census, "rust", True)
    assert rust_record["is_baseline_cell"] is True
    assert rust_record["rust"] == census
    assert rust_record["python"] is None
    assert "post-#316 measurement slice" in rust_record["status"]

    python_record = gate.egraph_parity_record(census, "python", True)
    assert python_record["python"] == census
    assert python_record["rust"] is None


def test_checkpoint_revision_is_pinned():
    assert gate.CHECKPOINT_REVISION == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert gate.revision_for_model(gate.DEFAULT_MODEL) == gate.CHECKPOINT_REVISION
    assert gate.revision_for_model("some/other-checkpoint") is None


# --- MKT-1396 GPU proof text (--proof-out) ---------------------------------

_PROOF_SHA = "0123456789abcdef0123456789abcdef01234567"


def _proof_results(specs):
    """Evaluate synthetic cells at the live config-default floor.

    The floor is read from ``gate.default_sqnr_floor_db()`` (which reads
    ``QuantizationConfig().min_sqnr_db``) rather than a hand-written
    number, so these fixtures track the generator contract (MKT-1398).
    """
    floor = gate.default_sqnr_floor_db()
    results = []
    for label, overrides in specs:
        raw = _passing_raw(floor)
        raw.update(overrides)
        results.append(gate.evaluate_cell(label, raw, floor))
    return results


def _format_proof(results, exit_code, **header):
    # Real emitted values, read live: the profile NAME the gate emits is
    # TargetBackendProfile.tensorrt_thor().name (not the factory name),
    # and the floor is the config default (MKT-1398).
    defaults = {
        "git_sha": _PROOF_SHA,
        "model": gate.DEFAULT_MODEL,
        "checkpoint_revision": gate.CHECKPOINT_REVISION,
        "profile": TargetBackendProfile.tensorrt_thor().name,
        "device": "CUDA",
        "gpu_name": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "compute_capability": "12.0",
        "python_version": "3.12.7",
        "torch_version": "2.11.0+cu128",
        "onnxruntime_version": "1.23.2",
        "sqnr_floor_db": gate.default_sqnr_floor_db(),
    }
    defaults.update(header)
    return gate.format_proof(results, exit_code, **defaults)


def test_proof_format_exact_text_pass_cuda():
    results = _proof_results([("baseline_noquant", {}), ("fp16", {})])
    expected = (
        "markat-gpu-proof/v1\n"
        "git_sha: 0123456789abcdef0123456789abcdef01234567\n"
        "model: lerobot/smolvla_base\n"
        "checkpoint_revision: 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6\n"
        "profile: tensorrt_thor_sm100\n"
        "device: CUDA\n"
        "gpu_name: NVIDIA GeForce RTX 5060 Laptop GPU\n"
        "compute_capability: 12.0\n"
        "python_version: 3.12.7\n"
        "torch_version: 2.11.0+cu128\n"
        "onnxruntime_version: 1.23.2\n"
        "sqnr_floor_db: 26.00\n"
        "cell: baseline_noquant result: PASS sqnr_db=36.00 floor_db=26.00 "
        "scatternd_step=0 scatternd_scene=0 fusion_events=92 "
        "egraph_extractions=12 egraph_triggered_total=40 egraph_node_delta=25\n"
        "cell: fp16 result: PASS sqnr_db=36.00 floor_db=26.00 "
        "scatternd_step=0 scatternd_scene=0 fusion_events=92 "
        "egraph_extractions=12 egraph_triggered_total=40 egraph_node_delta=25\n"
        "cells passed: 2/2\n"
        "exit_code=0\n"
    )
    assert _format_proof(results, 0) == expected
    # Deterministic: formatting the same results again is byte-identical.
    assert _format_proof(results, 0) == expected


def test_proof_format_exact_text_fail_cpu():
    results = _proof_results([("baseline_noquant", {"sqnr_db": 20.0})])
    assert results[0]["passed"] is False
    expected = (
        "markat-gpu-proof/v1\n"
        "git_sha: 0123456789abcdef0123456789abcdef01234567\n"
        "model: lerobot/smolvla_base\n"
        "checkpoint_revision: 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6\n"
        "profile: tensorrt_thor_sm100\n"
        "device: CPU\n"
        "gpu_name: n/a\n"
        "compute_capability: n/a\n"
        "python_version: 3.12.7\n"
        "torch_version: 2.11.0+cu128\n"
        "onnxruntime_version: 1.23.2\n"
        "sqnr_floor_db: 26.00\n"
        "cell: baseline_noquant result: FAIL sqnr_db=20.00 floor_db=26.00 "
        "scatternd_step=0 scatternd_scene=0 fusion_events=92 "
        "egraph_extractions=12 egraph_triggered_total=40 egraph_node_delta=25\n"
        "cells passed: 0/1\n"
        "exit_code=1\n"
    )
    text = _format_proof(
        results,
        1,
        device="CPU",
        gpu_name="n/a",
        compute_capability=None,
    )
    assert text == expected


def test_proof_format_empty_results_boundary():
    text = _format_proof([], 1)
    assert text.endswith("cells passed: 0/0\nexit_code=1\n")
    assert "cell:" not in text


def test_proof_git_sha_resolution_precedence():
    # git output wins; env is the fallback; neither means unknown.
    assert gate._git_sha_from("  abc123  ", "envsha") == "abc123"
    assert gate._git_sha_from(None, "envsha") == "envsha"
    assert gate._git_sha_from("  ", "envsha") == "envsha"
    assert gate._git_sha_from(None, None) == "unknown"
    assert gate._git_sha_from("", "") == "unknown"


def test_proof_device_info_cpu_branch():
    assert gate._proof_device_info("cpu") == ("CPU", "n/a", None)


def test_proof_onnxruntime_version_matches_installed():
    import onnxruntime as ort

    assert gate._onnxruntime_proof_version() == ort.__version__


def test_write_proof_writes_cpu_proof_file(tmp_path):
    results = _proof_results([("baseline_noquant", {})])
    path = tmp_path / "nested" / "proof.txt"
    written = gate.write_proof(
        path,
        results,
        0,
        model=gate.DEFAULT_MODEL,
        profile_name=TargetBackendProfile.tensorrt_thor().name,
        sqnr_floor_db=gate.default_sqnr_floor_db(),
        device="cpu",
    )
    assert written is True
    text = path.read_text(encoding="utf-8")
    assert text.startswith("markat-gpu-proof/v1\n")
    assert f"git_sha: {gate._probe_git_sha()}\n" in text
    assert f"profile: {TargetBackendProfile.tensorrt_thor().name}\n" in text
    assert f"sqnr_floor_db: {gate.default_sqnr_floor_db():.2f}\n" in text
    assert "device: CPU\n" in text
    assert "cells passed: 1/1\n" in text
    assert text.endswith("exit_code=0\n")


def test_write_proof_oserror_warns_and_returns_false(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    results = _proof_results([("baseline_noquant", {})])
    written = gate.write_proof(
        blocker / "proof.txt",
        results,
        0,
        model=gate.DEFAULT_MODEL,
        profile_name=TargetBackendProfile.tensorrt_thor().name,
        sqnr_floor_db=gate.default_sqnr_floor_db(),
        device="cpu",
    )
    assert written is False
    assert "WARNING: could not write GPU proof" in capsys.readouterr().out


def test_write_proof_round_trip_through_parser_passes(tmp_path):
    # MKT-1398 round trip: a proof built by the REAL generator path
    # (write_proof with the real emitted profile name and the live
    # config-default floor, synthetic passing cells) must be ACCEPTED
    # by the CI parser. Before the fix the parser rejected every such
    # proof ("unexpected profile 'tensorrt_thor_sm100' (expected
    # 'tensorrt_thor')"); hand-written fixtures masked the mismatch.
    parser_script = (
        Path(__file__).resolve().parents[1] / "scripts" / "parse_gpu_proof.py"
    )
    parser_spec = importlib.util.spec_from_file_location(
        "parse_gpu_proof_rt", parser_script
    )
    assert parser_spec is not None and parser_spec.loader is not None
    proof_parser = importlib.util.module_from_spec(parser_spec)
    sys.modules[parser_spec.name] = proof_parser
    parser_spec.loader.exec_module(proof_parser)

    profile = TargetBackendProfile.tensorrt_thor()
    floor = gate.default_sqnr_floor_db()
    assert floor == QuantizationConfig().min_sqnr_db
    assert proof_parser.EXPECTED_PROFILE == profile.name
    assert proof_parser.EXPECTED_SQNR_FLOOR_DB == floor

    results = _proof_results([("baseline_noquant", {}), ("fp16", {})])
    assert all(result["passed"] for result in results)
    path = tmp_path / "proof.txt"
    written = gate.write_proof(
        path,
        results,
        0,
        model=gate.DEFAULT_MODEL,
        profile_name=profile.name,
        sqnr_floor_db=floor,
        device="cpu",
    )
    assert written is True
    text = path.read_text(encoding="utf-8")
    assert f"profile: {profile.name}\n" in text
    parsed = proof_parser.parse_proof(text, expected_sha=gate._probe_git_sha())
    assert parsed.profile == profile.name
    assert parsed.sqnr_floor_db == floor
    assert parsed.git_sha == gate._probe_git_sha()
    assert parsed.cells_passed == 2
    assert parsed.exit_code == 0
    assert [cell.cell for cell in parsed.cells] == ["baseline_noquant", "fp16"]
    assert all(cell.result == "PASS" for cell in parsed.cells)
    assert all(cell.floor_db == floor for cell in parsed.cells)
