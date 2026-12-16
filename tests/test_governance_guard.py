"""Behavioral tests for scripts/governance_guard.py (HALT 0.1/0.2/0.7)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_governance_guard", ROOT / "scripts" / "governance_guard.py"
)
assert _SPEC is not None and _SPEC.loader is not None
guard = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = guard
_SPEC.loader.exec_module(guard)


def test_protected_path_matching() -> None:
    assert guard.is_protected_path("AGENTS.md")
    assert guard.is_protected_path("./AGENTS.md")
    assert guard.is_protected_path(".github/workflows/ci.yml")
    assert guard.is_protected_path(".github\\CODEOWNERS")
    assert guard.is_protected_path("scripts/policy_check.py")
    assert guard.is_protected_path("scripts/governance_guard.py")
    assert guard.is_protected_path("scripts/preflight.py")
    assert guard.is_protected_path("scripts/gpu_scope.py")
    assert guard.is_protected_path("scripts/parse_gpu_proof.py")
    assert guard.is_protected_path("pyproject.toml")
    assert guard.is_protected_path("coverage_baseline.json")
    assert guard.is_protected_path("crates/markat-egraph/Cargo.toml")

    assert not guard.is_protected_path("src/markat/simplifier.py")
    assert not guard.is_protected_path("crates/markat-egraph/src/rules.rs")
    assert not guard.is_protected_path("tests/test_simplifier.py")
    assert not guard.is_protected_path("CHANGELOG.md")


def test_scoped_file_count_excludes_changelog_and_lockfiles() -> None:
    files = [
        *(f"src/markat/mod_{i}.py" for i in range(10)),
        "CHANGELOG.md",
        "Cargo.lock",
        "crates/markat-egraph/Cargo.lock",
    ]
    assert guard.scoped_file_count(files) == 10

    files_over = [*files, "tests/test_extra.py"]
    assert guard.scoped_file_count(files_over) == 11


def test_numerical_threshold_detection_ignores_comments_and_docs() -> None:
    diff = (
        "diff --git a/src/markat/quantization/calibration.py b/src/markat/quantization/calibration.py\n"
        "--- a/src/markat/quantization/calibration.py\n"
        "+++ b/src/markat/quantization/calibration.py\n"
        "@@ -10,4 +10,4 @@\n"
        "-# rtol = 1e-3 comment only\n"
        "+# rtol = 1e-2 comment only\n"
        "-SQNR_FLOOR = 40.0\n"
        "+SQNR_FLOOR = 35.0\n"
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,1 +1,1 @@\n"
        "+rtol = 1e-2\n"
    )
    hits = guard.find_numerical_threshold_changes(diff)
    assert len(hits) == 2
    assert all("calibration.py" in hit for hit in hits)
    assert any("SQNR_FLOOR = 40.0" in hit for hit in hits)
    assert any("SQNR_FLOOR = 35.0" in hit for hit in hits)


def test_normal_code_pr_passes_without_human_approval() -> None:
    passed, messages = guard.evaluate_guard(
        ["src/markat/simplifier.py", "tests/test_simplifier.py", "CHANGELOG.md"],
        diff_text="+++ b/src/markat/simplifier.py\n+x = 1\n",
        reviews=[],
        expected_sha="abc1234567890",
    )
    assert passed is True
    assert any("autonomous merge permitted" in msg for msg in messages)


def test_governance_file_pr_blocked_without_exact_sha_approval() -> None:
    sha = "deadbeef1234567890"
    stale_reviews = [
        {"user": {"login": "athrva98"}, "state": "APPROVED", "commit_id": "older_sha"},
        {"user": {"login": "other-user"}, "state": "APPROVED", "commit_id": sha},
    ]
    passed, messages = guard.evaluate_guard(
        [".github/workflows/ci.yml", "CHANGELOG.md"],
        reviews=stale_reviews,
        expected_sha=sha,
    )
    assert passed is False
    assert any("HALT 0.1" in msg for msg in messages)
    assert any("@athrva98" in msg for msg in messages)


def test_governance_file_pr_passes_with_exact_sha_approval_and_revokes_on_changes_requested() -> None:
    sha = "deadbeef1234567890"
    approved = [
        {"user": {"login": "athrva98"}, "state": "APPROVED", "commit_id": sha},
    ]
    passed, messages = guard.evaluate_guard(
        ["scripts/policy_check.py", "CHANGELOG.md"],
        reviews=approved,
        expected_sha=sha,
    )
    assert passed is True
    assert any("verified APPROVED by @athrva98" in msg for msg in messages)

    revoked = [
        {"user": {"login": "athrva98"}, "state": "APPROVED", "commit_id": sha},
        {"user": {"login": "athrva98"}, "state": "CHANGES_REQUESTED", "commit_id": sha},
    ]
    passed_after_revoke, _ = guard.evaluate_guard(
        ["scripts/policy_check.py", "CHANGELOG.md"],
        reviews=revoked,
        expected_sha=sha,
    )
    assert passed_after_revoke is False


def test_scope_creep_and_numerical_threshold_triggers_block_without_approval() -> None:
    many_files = [f"src/markat/file_{i}.py" for i in range(11)]
    diff = "+++ b/tests/test_quant.py\n+assert rtol <= 1e-2\n"
    passed, messages = guard.evaluate_guard(
        many_files,
        diff_text=diff,
        reviews=[],
        expected_sha="1234567890abcdef",
    )
    assert passed is False
    assert any("HALT 0.7" in msg for msg in messages)
    assert any("HALT 0.2" in msg for msg in messages)


def test_cli_happy_path_and_invalid_reviews_json(tmp_path: Path) -> None:
    files_path = tmp_path / "files.txt"
    files_path.write_text("src/markat/foo.py\nCHANGELOG.md\n", encoding="utf-8")

    reviews_ok = tmp_path / "reviews.json"
    reviews_ok.write_text(json.dumps([]), encoding="utf-8")
    assert guard.main(["--files", str(files_path), "--reviews-json", str(reviews_ok)]) == 0

    reviews_bad = tmp_path / "bad.json"
    reviews_bad.write_text("{not valid json", encoding="utf-8")
    assert guard.main(["--files", str(files_path), "--reviews-json", str(reviews_bad)]) == 1

    reviews_not_list = tmp_path / "obj.json"
    reviews_not_list.write_text(json.dumps({"state": "APPROVED"}), encoding="utf-8")
    assert guard.main(["--files", str(files_path), "--reviews-json", str(reviews_not_list)]) == 1

    gov_files = tmp_path / "gov.txt"
    gov_files.write_text("AGENTS.md\n", encoding="utf-8")
    assert (
        guard.main(
            [
                "--files",
                str(gov_files),
                "--reviews-json",
                str(reviews_ok),
                "--expected-sha",
                "abc123",
            ]
        )
        == 1
    )


def test_edge_cases_malformed_reviews_empty_sha_and_cli_diff_file(tmp_path: Path) -> None:
    assert guard.has_valid_human_approval([], expected_sha="", approver="athrva98") is False
    assert guard.has_valid_human_approval([], expected_sha="abc", approver="") is False

    malformed = [
        {"user": None, "state": "APPROVED", "commit_id": "abc"},
        {"user": {"login": 123}, "state": "APPROVED", "commit_id": "abc"},
        {"user": {"login": "athrva98"}, "state": "COMMENTED", "commit_id": "abc"},
    ]
    assert guard.has_valid_human_approval(malformed, expected_sha="abc") is False

    files_path = tmp_path / "code.txt"
    files_path.write_text("src/markat/quantization/x.py\n", encoding="utf-8")
    diff_path = tmp_path / "pr.diff"
    diff_path.write_text(
        "+++ b/src/markat/quantization/x.py\n+rtol = 1e-1\n",
        encoding="utf-8",
    )
    assert guard.main(["--files", str(files_path), "--diff-file", str(diff_path)]) == 1
