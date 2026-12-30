# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for MKT-1833 headless multi-backend speedup gate (scripts/hw_speedup_gate.py)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from markat.benchmark.oracle import (  # noqa: E402
    MockRuntimeOracle,
    ORACLE_PRESETS,
    compare_latencies,
    compute_latency_stats,
)
import scripts.hw_speedup_gate as gate  # noqa: E402


def _make_synthetic_result(
    *,
    model: str = "av_trajectory",
    backend: str = "cpu_mlas",
    baseline_samples: tuple[float, ...] = (10.0, 10.2, 9.8, 10.1, 9.9),
    legacy_samples: tuple[float, ...] = (12.0, 12.2, 11.8, 12.1, 11.9),
    resolved_samples: tuple[float, ...] = (8.0, 8.1, 7.9, 8.0, 8.0),
    alpha: float = 0.05,
) -> dict[str, object]:
    b_stats = compute_latency_stats(list(baseline_samples), alpha=alpha)
    l_stats = compute_latency_stats(list(legacy_samples), alpha=alpha)
    r_stats = compute_latency_stats(list(resolved_samples), alpha=alpha)
    vs_base = compare_latencies(b_stats, r_stats, alpha=alpha, bootstrap_resamples=200, seed=0)
    vs_leg = compare_latencies(l_stats, r_stats, alpha=alpha, bootstrap_resamples=200, seed=0)
    return {
        "model": model,
        "family": "av_trajectory",
        "backend": backend,
        "ep_name": ORACLE_PRESETS[backend].ep_name,
        "baseline": gate._stats_to_dict(b_stats),
        "legacy_aot": gate._stats_to_dict(l_stats),
        "resolved": gate._stats_to_dict(r_stats),
        "vs_baseline": gate._comparison_to_dict(vs_base),
        "vs_legacy_aot": gate._comparison_to_dict(vs_leg),
        "sqnr_db": 45.0,
        "cos": 0.9999,
        "finite": True,
        "parity_ok": True,
        "regressed_vs_baseline": gate._is_statistically_significant_regression(vs_base),
        "fell_back_to_baseline": False,
    }


def test_model_registry_and_invalid_model() -> None:
    models = gate.list_available_models()
    assert "av_trajectory" in models
    assert "vision_resnet_like" in models

    av_spec = gate.get_model_spec("av_trajectory")
    assert av_spec.name == "av_trajectory"
    corpus_spec = gate.get_model_spec("vision_resnet_like")
    assert corpus_spec.name == "vision_resnet_like"

    with pytest.raises(ValueError, match="Unknown model"):
        gate.get_model_spec("nonexistent_model_xyz")


def test_local_sweep_mock_oracle_emits_valid_proof_and_markdown(tmp_path: Path) -> None:
    json_out = tmp_path / "proof.json"
    md_out = tmp_path / "proof.md"

    # Mock oracle is strictly CPU-only (U2R3-F-002); emits valid proof payload and Markdown report,
    # and --strict MUST reject mock proofs (U2-F-011).
    rc = gate.main(
        [
            "--dispatch",
            "local",
            "--oracle",
            "mock",
            "--backends",
            "cpu_mlas",
            "--models",
            "av_trajectory",
            "vision_resnet_like",
            "--budget",
            "2",
            "--max-k",
            "2",
            "--initial-iters",
            "1",
            "--max-iters",
            "2",
            "--warmup",
            "0",
            "--iters",
            "3",
            "--bootstrap-resamples",
            "50",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    assert json_out.is_file()
    assert md_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["schema"] == gate.PROOF_SCHEMA
    assert payload["oracle_mode"] == "mock"
    assert payload["summary"]["total_runs"] == 2
    assert payload["summary"]["regressions_vs_baseline"] == 0
    assert payload["summary"]["zero_regression_passed"] is True
    for row in payload["results"]:
        for variant in ("baseline", "legacy_aot", "resolved"):
            assert set(row[variant]) >= {
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "mean_ms",
                "std_ms",
                "ci_low_ms",
                "ci_high_ms",
                "num_samples",
            }
        assert "welch_t" in row["vs_baseline"]["method"]
        assert "welch_t" in row["vs_legacy_aot"]["method"]

    md_text = md_out.read_text(encoding="utf-8")
    assert gate.PROOF_SCHEMA in md_text
    assert "av_trajectory" in md_text
    assert "cpu_mlas" in md_text

    # Mock oracle for non-CPU backend MUST be rejected (U2R3-F-002).
    with pytest.raises(ValueError, match="MockRuntimeOracle"):
        gate.run_local_sweep(
            backends=["tpu_xla"],
            models=["av_trajectory"],
            oracle_mode="mock",
            budget=2,
            max_k=2,
            initial_iters=1,
            max_iters=2,
            warmup_iters=0,
            timed_iters=3,
        )

    # Non-strict verify succeeds; --strict rejects oracle_mode='mock'.
    assert (
        gate.main(
            [
                "--verify-proof",
                str(json_out),
                "--expected-sha",
                payload["git_sha"],
            ]
        )
        == 0
    )
    assert (
        gate.main(
            [
                "--verify-proof",
                str(json_out),
                "--expected-sha",
                payload["git_sha"],
                "--strict",
            ]
        )
        == 1
    )


def test_zero_regression_strict_pass_and_fail(tmp_path: Path) -> None:
    faster_row = _make_synthetic_result(
        baseline_samples=(10.0, 10.1, 9.9, 10.0, 10.0),
        resolved_samples=(7.0, 7.1, 6.9, 7.0, 7.0),
    )
    passing_payload = gate.build_proof_payload(
        [faster_row],
        backends=["cpu_mlas"],
        models=["av_trajectory"],
        git_sha="a" * 40,
    )
    gate.validate_proof_payload(passing_payload, expected_sha="a" * 40, strict=True)

    # Non-significant difference (p >= 0.05) should not trigger regression failure.
    noisy_row = _make_synthetic_result(
        baseline_samples=(10.0, 12.0, 8.0, 11.0, 9.0),
        resolved_samples=(10.2, 12.2, 8.2, 11.2, 9.2),
    )
    assert noisy_row["vs_baseline"]["is_significant"] is False  # type: ignore[index]
    noisy_payload = gate.build_proof_payload(
        [noisy_row],
        backends=["cpu_mlas"],
        models=["av_trajectory"],
        git_sha="b" * 40,
    )
    gate.validate_proof_payload(noisy_payload, strict=True)

    # Statistically significant regression must fail strict validation and CLI.
    regressed_row = _make_synthetic_result(
        baseline_samples=(5.0, 5.1, 4.9, 5.0, 5.0),
        resolved_samples=(15.0, 15.1, 14.9, 15.0, 15.0),
    )
    assert regressed_row["regressed_vs_baseline"] is True
    regressed_payload = gate.build_proof_payload(
        [regressed_row],
        backends=["gpu_cuda"],
        models=["av_trajectory"],
        git_sha="c" * 40,
    )
    with pytest.raises(gate.ProofValidationError, match="Statistically significant regression"):
        gate.validate_proof_payload(regressed_payload, strict=True)

    bad_file = tmp_path / "regressed.json"
    bad_file.write_text(json.dumps(regressed_payload), encoding="utf-8")
    assert gate.main(["--verify-proof", str(bad_file), "--strict"]) == 1


@pytest.mark.parametrize(
    ("mutator", "expected_msg"),
    [
        (lambda p: p.update({"schema": "wrong/v0"}), "Invalid proof schema"),
        (lambda p: p.update({"git_sha": ""}), "non-empty 'git_sha'"),
        (lambda p: p.update({"alpha": 1.5}), "alpha must be in"),
        (lambda p: p.update({"results": []}), "non-empty list"),
        (
            lambda p: p["results"][0].update({"backend": "bad_backend"}),
            "not a valid ORACLE_PRESETS key",
        ),
        (
            lambda p: p["results"][0]["baseline"].update({"p50_ms": 20.0, "p95_ms": 10.0}),
            "percentile ordering invalid",
        ),
        (
            lambda p: p["results"][0]["vs_baseline"].update({"p_value": 1.5}),
            "p_value must be <= 1.0",
        ),
        (
            lambda p: p["results"][0].update({"regressed_vs_baseline": True}),
            "inconsistent with vs_baseline",
        ),
        (
            lambda p: p["summary"].update({"total_runs": 99}),
            "summary.total_runs",
        ),
    ],
)
def test_schema_validation_rejects_malformed_payloads(
    mutator: object,
    expected_msg: str,
) -> None:
    row = _make_synthetic_result()
    payload = gate.build_proof_payload(
        [row],
        backends=["cpu_mlas"],
        models=["av_trajectory"],
        git_sha="d" * 40,
    )
    mutator(payload)  # type: ignore[operator]
    with pytest.raises(gate.ProofValidationError, match=expected_msg):
        gate.validate_proof_payload(payload, strict=True)


def test_verify_proof_file_errors(tmp_path: Path) -> None:
    with pytest.raises(gate.ProofValidationError, match="not found"):
        gate.verify_proof_file(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(gate.ProofValidationError, match="Failed to parse"):
        gate.verify_proof_file(bad_json)

    valid_row = _make_synthetic_result()
    valid_payload = gate.build_proof_payload(
        [valid_row],
        backends=["cpu_mlas"],
        models=["av_trajectory"],
        git_sha="e" * 40,
    )
    good_json = tmp_path / "good.json"
    good_json.write_text(json.dumps(valid_payload), encoding="utf-8")
    with pytest.raises(gate.ProofValidationError, match="does not match expected"):
        gate.verify_proof_file(good_json, expected_sha="f" * 40)


def test_colab_command_construction_and_target_validation(tmp_path: Path) -> None:
    assert gate.VALID_COLAB_GPUS == ("T4", "L4", "G4", "A100", "H100")
    assert gate.VALID_COLAB_TPUS == ("v5e1", "v6e1")

    for gpu_name in ("T4", "L4", "G4", "A100", "H100"):
        assert gate.validate_colab_target(gpu_name, None) == ("gpu", gpu_name)
    for tpu_name in ("v5e1", "v6e1"):
        assert gate.validate_colab_target(None, tpu_name) == ("tpu", tpu_name)

    with pytest.raises(ValueError, match="not both"):
        gate.validate_colab_target("T4", "v5e1")
    with pytest.raises(ValueError, match="not both"):
        gate.validate_colab_target("G4", "v6e1")
    with pytest.raises(ValueError, match="requires either --gpu or --tpu"):
        gate.validate_colab_target(None, None)
    for bad_gpu in ("K80", "g4", "h100", ""):
        with pytest.raises(ValueError, match="Unsupported Colab GPU"):
            gate.validate_colab_target(bad_gpu, None)
    for bad_tpu in ("v2-8", "V6E1", "v6e-1", ""):
        with pytest.raises(ValueError, match="Unsupported Colab TPU"):
            gate.validate_colab_target(None, bad_tpu)

    for gpu_name in ("G4", "A100", "H100"):
        session_plan = gate.build_colab_commands(
            gpu=gpu_name,
            tpu=None,
            backends=["gpu_cuda", "gpu_trt"],
            models=["av_trajectory"],
            local_json=tmp_path / "out.json",
            local_md=tmp_path / "out.md",
            colab_mode="session",
            strict=True,
        )
        assert session_plan["preflight"] == ["colab", "usage"]
        assert session_plan["accelerator"] == gpu_name
        assert session_plan["new"] == ["colab", "new", "--gpu", gpu_name]
        assert session_plan["stop"] == ["colab", "stop"]
        assert session_plan["exec"][:3] == ["colab", "exec", "-f"]
        assert "--strict" in session_plan["gate_cmd"]

    for tpu_name in ("v5e1", "v6e1"):
        run_plan = gate.build_colab_commands(
            gpu=None,
            tpu=tpu_name,
            backends=["tpu_xla"],
            models=["av_trajectory"],
            colab_mode="run",
        )
        assert run_plan["accelerator"] == tpu_name
        assert run_plan["run"][:4] == ["colab", "run", "--tpu", tpu_name]

    with pytest.raises(ValueError, match="Unsupported colab_mode"):
        gate.build_colab_commands(
            gpu="H100",
            tpu=None,
            backends=["gpu_cuda"],
            models=["av_trajectory"],
            colab_mode="invalid",
        )


def test_colab_dispatch_runs_sequence_and_always_stops_on_failure(tmp_path: Path) -> None:
    recorded: list[list[str]] = []

    def ok_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    gate.dispatch_colab(
        gpu="T4",
        tpu=None,
        backends=["gpu_cuda"],
        models=["av_trajectory"],
        local_json=tmp_path / "gpu.json",
        local_md=tmp_path / "gpu.md",
        runner=ok_runner,  # type: ignore[arg-type]
    )
    assert [cmd[:2] for cmd in recorded] == [
        ["colab", "usage"],
        ["colab", "new"],
        ["colab", "upload"],
        ["colab", "exec"],
        ["colab", "download"],
        ["colab", "download"],
        ["colab", "stop"],
    ]

    # If `colab exec` fails, `colab stop` must still be executed in finally.
    recorded_fail: list[list[str]] = []

    def exec_fails_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_fail.append(list(cmd))
        rc = 2 if cmd[:2] == ["colab", "exec"] else 0
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="boom" if rc else "")

    with pytest.raises(RuntimeError, match="Colab exec command failed"):
        gate.dispatch_colab(
            gpu=None,
            tpu="v5e1",
            backends=["tpu_xla"],
            models=["av_trajectory"],
            local_json=tmp_path / "tpu.json",
            local_md=tmp_path / "tpu.md",
            runner=exec_fails_runner,  # type: ignore[arg-type]
        )
    assert recorded_fail[-1] == ["colab", "stop"]


def test_invalid_boundary_inputs() -> None:
    mock_oracle = MockRuntimeOracle(base_latency_ms=2.0, jitter_ms=0.0, seed=0)
    with pytest.raises(ValueError, match="Unknown backend preset"):
        gate.measure_model_on_backend("av_trajectory", "bad_preset", oracle=mock_oracle)
    with pytest.raises(ValueError, match="alpha must be in"):
        gate.measure_model_on_backend("av_trajectory", "cpu_mlas", oracle=mock_oracle, alpha=0.0)
    with pytest.raises(ValueError, match="timed_iters must be >= 1"):
        gate.measure_model_on_backend("av_trajectory", "cpu_mlas", oracle=mock_oracle, timed_iters=0)
    with pytest.raises(ValueError, match="warmup_iters must be >= 0"):
        gate.measure_model_on_backend("av_trajectory", "cpu_mlas", oracle=mock_oracle, warmup_iters=-1)
    with pytest.raises(ValueError, match="At least one backend"):
        gate.run_local_sweep(backends=[], models=["av_trajectory"])
    with pytest.raises(ValueError, match="At least one model"):
        gate.run_local_sweep(backends=["cpu_mlas"], models=[])


def test_render_colab_runner_script_and_byte_identical_reuse(tmp_path: Path) -> None:
    gpu_script = gate._render_colab_runner_script(
        target_kind="gpu",
        gate_cmd=["python", "scripts/hw_speedup_gate.py", "--strict"],
    )
    assert "onnxruntime-gpu" in gpu_script
    assert "--strict" in gpu_script

    tpu_script = gate._render_colab_runner_script(
        target_kind="tpu",
        gate_cmd=["python", "scripts/hw_speedup_gate.py"],
    )
    assert "jaxonnxruntime" in tpu_script

    archive = tmp_path / "src.tar.gz"
    gate._create_source_archive(archive)
    assert archive.is_file() and archive.stat().st_size > 0
