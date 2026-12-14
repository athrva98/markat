# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/parse_gpu_proof.py (MKT-1396).

The canonical valid proof below is byte-identical to the output pinned by
test_real_model_gate.py::test_proof_format_exact_text_pass_cuda -- the
generator and this parser are two sides of one contract. Every failure
mode must fail loudly with its own named reason.
"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "parse_gpu_proof.py"
_spec = importlib.util.spec_from_file_location("parse_gpu_proof", _SCRIPT)
parser = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
sys.modules[_spec.name] = parser
_spec.loader.exec_module(parser)

_SHA = "0123456789abcdef0123456789abcdef01234567"
_OTHER_SHA = "f" * 40

_VALID_PROOF = (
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


def _mutate(text: str, old: str, new: str) -> str:
    assert old in text, f"mutation anchor missing: {old!r}"
    return text.replace(old, new, 1)


def _assert_proof_error(text: str, *substrings: str, expected_sha=None) -> str:
    with pytest.raises(parser.ProofError) as excinfo:
        parser.parse_proof(text, expected_sha=expected_sha)
    message = str(excinfo.value)
    for substring in substrings:
        assert substring in message, f"{substring!r} not in {message!r}"
    return message


# --- happy paths -----------------------------------------------------------


def test_valid_proof_parses_with_expected_fields():
    proof = parser.parse_proof(_VALID_PROOF, expected_sha=_SHA)
    assert proof.git_sha == _SHA
    assert proof.model == "lerobot/smolvla_base"
    assert proof.checkpoint_revision == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert proof.profile == "tensorrt_thor_sm100"
    assert proof.device == "CUDA"
    assert proof.gpu_name == "NVIDIA GeForce RTX 5060 Laptop GPU"
    assert proof.compute_capability == "12.0"
    assert proof.sqnr_floor_db == 26.0
    assert proof.cells_passed == 2
    assert proof.exit_code == 0
    assert [cell.cell for cell in proof.cells] == ["baseline_noquant", "fp16"]
    first = proof.cells[0]
    assert first.result == "PASS"
    assert first.sqnr_db == 36.0
    assert first.floor_db == 26.0
    assert first.scatternd_step == 0
    assert first.scatternd_scene == 0
    assert first.fusion_events == 92
    assert first.egraph_extractions == 12
    assert first.egraph_triggered_total == 40
    assert first.egraph_node_delta == 25


def test_valid_proof_file_main_exit_zero(tmp_path, capsys):
    path = tmp_path / "proof.txt"
    path.write_text(_VALID_PROOF, encoding="utf-8")
    assert parser.main([str(path), "--expected-sha", _SHA]) == 0
    assert "OK: GPU proof valid: 2/2 cells passed" in capsys.readouterr().out


def test_valid_proof_stdin_main_exit_zero(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(_VALID_PROOF))
    assert parser.main(["--expected-sha", _SHA]) == 0
    assert "OK: GPU proof valid: 2/2 cells passed" in capsys.readouterr().out


def test_valid_cpu_proof_parses():
    text = _VALID_PROOF.replace("device: CUDA\n", "device: CPU\n")
    text = _mutate(
        text, "gpu_name: NVIDIA GeForce RTX 5060 Laptop GPU", "gpu_name: n/a"
    )
    text = _mutate(text, "compute_capability: 12.0", "compute_capability: n/a")
    # Single-cell CPU proof: drop the fp16 line and fix the summary.
    text = _mutate(
        text,
        "cell: fp16 result: PASS sqnr_db=36.00 floor_db=26.00 "
        "scatternd_step=0 scatternd_scene=0 fusion_events=92 "
        "egraph_extractions=12 egraph_triggered_total=40 egraph_node_delta=25\n",
        "",
    )
    text = _mutate(text, "cells passed: 2/2", "cells passed: 1/1")
    proof = parser.parse_proof(text, expected_sha=_SHA)
    assert proof.device == "CPU"
    assert proof.gpu_name == "n/a"
    assert proof.compute_capability == "n/a"
    assert proof.cells_passed == 1


# --- structural failures ---------------------------------------------------


def test_bad_magic_header_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "markat-gpu-proof/v1", "markat-gpu-proof/v2"),
        "bad magic header",
    )


def test_empty_proof_fails():
    _assert_proof_error("", "empty proof text")


def test_missing_header_field_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "torch_version: 2.11.0+cu128\n", ""),
        "missing header field 'torch_version'",
    )


def test_unknown_header_field_fails():
    _assert_proof_error(
        _mutate(
            _VALID_PROOF,
            "profile: tensorrt_thor_sm100\n",
            "profile: tensorrt_thor_sm100\nbogus: x\n",
        ),
        "unknown header field 'bogus'",
    )


def test_duplicate_header_field_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "torch_version: 2.11.0+cu128\n", "torch_version: 2.11.0+cu128\ntorch_version: 2.11.0+cu128\n"),
        "duplicate header field 'torch_version'",
    )


def test_truncated_before_summary_fails():
    text = _VALID_PROOF[: _VALID_PROOF.index("cells passed:")]
    _assert_proof_error(text, "truncated proof", "missing 'cells passed: X/Y' summary")


def test_truncated_before_exit_code_fails():
    text = _VALID_PROOF[: _VALID_PROOF.index("exit_code=")]
    _assert_proof_error(text, "truncated proof", "missing 'exit_code=N'")


def test_bad_cell_line_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "cell: fp16 result: PASS", "cell: fp16 result: MAYBE"),
        "bad cell line",
    )


def test_trailing_content_after_exit_fails():
    _assert_proof_error(_VALID_PROOF + "extra line\n", "trailing content")


# --- semantic failures (each named) ----------------------------------------


def test_exit_code_nonzero_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "exit_code=0", "exit_code=1"),
        "exit_code=1 != 0",
    )


def test_fail_cell_fails():
    text = _mutate(_VALID_PROOF, "cell: fp16 result: PASS", "cell: fp16 result: FAIL")
    text = _mutate(text, "cells passed: 2/2", "cells passed: 1/2")
    _assert_proof_error(text, "cell fp16: FAIL", "cells passed 1/2")


def test_cells_passed_not_all_passed_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "cells passed: 2/2", "cells passed: 2/3"),
        "cells passed 2/3",
        "summary mismatch: cells passed total 3 != 2 cell lines",
    )


def test_summary_pass_count_mismatch_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "cells passed: 2/2", "cells passed: 1/2"),
        "summary mismatch: cells passed 1 != 2 PASS cells",
    )


def test_sqnr_below_floor_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "sqnr_db=36.00", "sqnr_db=25.99"),
        "cell baseline_noquant: sqnr_db 25.99 below floor 26.00",
    )


def test_cell_floor_mismatch_header_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "floor_db=26.00", "floor_db=27.00"),
        "floor_db 27.00 != header sqnr_floor_db 26.00",
    )


def test_scatternd_step_nonzero_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "scatternd_step=0", "scatternd_step=3"),
        "cell baseline_noquant: scatternd_step != 0 (3)",
    )


def test_fusion_zero_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "fusion_events=92", "fusion_events=0"),
        "cell baseline_noquant: fusion_events <= 0 (0)",
    )


def test_egraph_interim_floors_fail_each_dimension():
    cases = [
        ("egraph_extractions=12", "egraph_extractions=3", "egraph_extractions 3 <= 3"),
        (
            "egraph_triggered_total=40",
            "egraph_triggered_total=3",
            "egraph_triggered_total 3 <= 3",
        ),
        ("egraph_node_delta=25", "egraph_node_delta=0", "egraph_node_delta 0 <= 0"),
    ]
    for anchor, replacement, substring in cases:
        _assert_proof_error(_mutate(_VALID_PROOF, anchor, replacement), substring)


def test_sqnr_non_finite_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "sqnr_db=36.00", "sqnr_db=nan"),
        "cell baseline_noquant field sqnr_db='nan' is not a finite number",
    )


def test_sqnr_unavailable_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "sqnr_db=36.00", "sqnr_db=n/a"),
        "cell baseline_noquant: sqnr_db unavailable (n/a)",
    )


def test_unexpected_profile_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, "profile: tensorrt_thor_sm100", "profile: onnx_cpu"),
        "unexpected profile 'onnx_cpu' (expected 'tensorrt_thor_sm100')",
    )


def test_expected_profile_matches_real_thor_profile_name():
    # Dynamic pin (MKT-1398): read the emitted name live from profiles.py
    # so a future rename breaks here loudly instead of silently rejecting
    # every legitimately generated proof in CI.
    from markat.backends.profiles import TargetBackendProfile

    real_name = TargetBackendProfile.tensorrt_thor().name
    assert parser.EXPECTED_PROFILE == real_name
    assert parser.parse_proof(_VALID_PROOF, expected_sha=_SHA).profile == real_name


def test_expected_sqnr_floor_matches_config_default():
    # Dynamic pin (MKT-1398): the parser mirror must equal the live
    # QuantizationConfig default the generator reads at runtime.
    from markat.config import QuantizationConfig

    assert parser.EXPECTED_SQNR_FLOOR_DB == QuantizationConfig().min_sqnr_db


def test_lowered_header_sqnr_floor_fails_with_matching_sha():
    # A hand-written proof that lowers the header floor AND every cell
    # floor to match (so cell-vs-header checks pass) and carries the
    # expected SHA must still fail: the header floor is pinned to the
    # config default the generator actually emits.
    text = _VALID_PROOF.replace("sqnr_floor_db: 26.00", "sqnr_floor_db: 10.00")
    text = text.replace("floor_db=26.00", "floor_db=10.00")
    _assert_proof_error(
        text,
        "unexpected sqnr_floor_db 10.00 (expected 26.00)",
        expected_sha=_SHA,
    )


def test_cuda_proof_missing_gpu_name_fails():
    _assert_proof_error(
        _mutate(
            _VALID_PROOF,
            "gpu_name: NVIDIA GeForce RTX 5060 Laptop GPU",
            "gpu_name: n/a",
        ),
        "missing GPU name in CUDA proof header",
    )


def test_malformed_git_sha_fails():
    _assert_proof_error(
        _mutate(_VALID_PROOF, f"git_sha: {_SHA}", "git_sha: unknown"),
        "malformed git_sha 'unknown'",
    )


def test_git_sha_mismatch_fails():
    _assert_proof_error(
        _VALID_PROOF,
        "git_sha mismatch",
        "stale proof; regenerate it at the head commit",
        expected_sha=_OTHER_SHA,
    )


# --- PR-body extraction ----------------------------------------------------


def _body_with_proof(fence: str) -> str:
    return (
        "## Change Summary\n\nSome changes.\n\n"
        "## GPU Proof\n\n"
        f"{fence}\n{_VALID_PROOF}```\n\n"
        "## Coverage Delta\n"
    )


def test_extract_text_fence_and_bare_fence():
    for fence in ("```text", "```"):
        extracted = parser.extract_proof_block(_body_with_proof(fence))
        assert extracted == _VALID_PROOF
        assert parser.parse_proof(extracted, expected_sha=_SHA).cells_passed == 2


def test_extract_missing_section_fails_with_generation_hint():
    with pytest.raises(parser.ProofError) as excinfo:
        parser.extract_proof_block("## Change Summary\n\nNo proof here.\n")
    message = str(excinfo.value)
    assert "missing '## GPU Proof' section" in message
    assert "--proof-out proof.txt" in message


def test_extract_heading_without_fence_fails():
    body = "## GPU Proof\n\nJust a sentence, no fence.\n\n## Coverage\n"
    with pytest.raises(parser.ProofError) as excinfo:
        parser.extract_proof_block(body)
    assert "missing fenced GPU proof block" in str(excinfo.value)


def test_extract_unterminated_fence_fails():
    body = "## GPU Proof\n\n```text\n" + _VALID_PROOF
    with pytest.raises(parser.ProofError) as excinfo:
        parser.extract_proof_block(body)
    assert "unterminated fenced GPU proof block" in str(excinfo.value)


def test_extract_wrong_fence_language_fails():
    with pytest.raises(parser.ProofError) as excinfo:
        parser.extract_proof_block(_body_with_proof("```python"))
    assert "unsupported GPU proof fence language 'python'" in str(excinfo.value)


def test_pr_body_main_valid_exit_zero(tmp_path, capsys):
    body = tmp_path / "pr-body.txt"
    body.write_text(_body_with_proof("```text"), encoding="utf-8")
    assert parser.main(["--pr-body", str(body), "--expected-sha", _SHA]) == 0
    assert "OK: GPU proof valid: 2/2" in capsys.readouterr().out


def test_pr_body_main_missing_proof_exit_one(tmp_path, capsys):
    body = tmp_path / "pr-body.txt"
    body.write_text("## Change Summary\n\nNothing.\n", encoding="utf-8")
    assert parser.main(["--pr-body", str(body), "--expected-sha", _SHA]) == 1
    err = capsys.readouterr().err
    assert "FAIL: GPU proof invalid: missing '## GPU Proof' section" in err
    assert "--proof-out proof.txt" in err


def test_pr_body_main_wrong_sha_exit_one(tmp_path, capsys):
    body = tmp_path / "pr-body.txt"
    body.write_text(_body_with_proof("```text"), encoding="utf-8")
    assert parser.main(["--pr-body", str(body), "--expected-sha", _OTHER_SHA]) == 1
    assert "git_sha mismatch" in capsys.readouterr().err


def test_pr_body_main_sqnr_below_floor_exit_one(tmp_path, capsys):
    body_text = _body_with_proof("```text").replace("sqnr_db=36.00", "sqnr_db=10.00", 1)
    body = tmp_path / "pr-body.txt"
    body.write_text(body_text, encoding="utf-8")
    assert parser.main(["--pr-body", str(body), "--expected-sha", _SHA]) == 1
    assert "sqnr_db 10.00 below floor 26.00" in capsys.readouterr().err
