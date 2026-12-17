# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts/ci_scope.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_scope  # noqa: E402


def test_docs_and_release_notes_skip_all_heavy_jobs() -> None:
    scope = ci_scope.compute_ci_scope(
        ["docs/index.md", "release-notes/MKT-123.md", "AGENTS.md", "CHANGELOG.md"]
    )
    assert scope == {"run_test": False, "run_cargo": False, "run_wheels": False}


def test_non_wheel_python_test_runs_test_but_skips_cargo_and_wheels() -> None:
    scope = ci_scope.compute_ci_scope(["tests/test_config.py"])
    assert scope == {"run_test": True, "run_cargo": False, "run_wheels": False}


def test_src_markat_and_corpus_trigger_wheels_without_cargo() -> None:
    for path in (
        "src/markat/config.py",
        "tests/corpus/manifests.py",
        "tests/test_optimization_corpus.py",
        "tests/test_egraph_algebra.py",
        "tests/test_rules_guards.py",
        "tests/test_egraph_version.py",
        "tests/test_egraph_rs_bridge.py",
    ):
        assert ci_scope.compute_ci_scope([path]) == {
            "run_test": True,
            "run_cargo": False,
            "run_wheels": True,
        }


def test_rust_changes_run_all_jobs() -> None:
    scope = ci_scope.compute_ci_scope(["crates/markat-egraph/src/cost.rs"])
    assert scope == {"run_test": True, "run_cargo": True, "run_wheels": True}


def test_ci_yml_runs_all_jobs() -> None:
    scope = ci_scope.compute_ci_scope([".github/workflows/ci.yml"])
    assert scope == {"run_test": True, "run_cargo": True, "run_wheels": True}


def test_empty_files_and_cli_main(tmp_path: Path, capsys) -> None:
    assert ci_scope.compute_ci_scope([]) == {
        "run_test": False,
        "run_cargo": False,
        "run_wheels": False,
    }
    f = tmp_path / "changed.txt"
    f.write_text("README.md\n", encoding="utf-8")
    assert ci_scope.main(["--files", str(f)]) == 0
    out = capsys.readouterr().out
    assert "run_test=true" in out
    assert "run_cargo=false" in out
    assert "run_wheels=false" in out
