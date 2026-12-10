"""Tests for the repository policy checker used by CI."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_policy_check", ROOT / "scripts" / "policy_check.py"
)
assert _SPEC is not None and _SPEC.loader is not None
policy = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = policy
_SPEC.loader.exec_module(policy)


def test_coverage_settings_are_parsed() -> None:
    text = """
[tool.coverage.run]
branch = true

[tool.coverage.report]
fail_under = 95.0
"""
    assert policy.parse_coverage_settings(text) == (95.0, True)
    assert policy.parse_fail_under(text) == 95.0
    assert policy.branch_coverage_enabled(text) is True
    assert policy.parse_fail_under("[project]\nname = 'x'\n") is None


def test_diff_line_parsing() -> None:
    diff = (
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old = 1\n"
        "+new = 2\n"
    )
    assert list(policy.added_lines(diff)) == ["new = 2"]
    assert list(policy.changed_lines(diff)) == ["old = 1", "new = 2"]


def test_comment_and_docstring_lines_are_ignorable() -> None:
    assert policy.is_ignorable("")
    assert policy.is_ignorable("   # SPDX-License-Identifier: Apache-2.0")
    assert policy.is_ignorable('"""A module docstring."""')
    assert policy.is_ignorable("r'''raw docstring'''")
    assert not policy.is_ignorable("x = 1")
    assert not policy.is_ignorable("@torch.no_grad()")


def test_skip_marker_detection() -> None:
    sample = "pytest." + "mark.skip"
    sample_if = "pytest." + "mark.skipif"
    sample_xfail = "pytest." + "mark.xfail"
    assert policy.matches_skip(sample)
    assert policy.matches_skip(sample_if)
    assert policy.matches_skip(sample_xfail)
    assert not policy.matches_skip("x = 1")


def test_workflow_bypass_patterns() -> None:
    bypass = "continue-on-" + "error: true"
    assert any(
        re.search(pattern, bypass, re.IGNORECASE)
        for pattern in policy.WORKFLOW_BYPASS_PATTERNS
    )
    assert not any(
        re.search(pattern, "continue-on-error: false", re.IGNORECASE)
        for pattern in policy.WORKFLOW_BYPASS_PATTERNS
    )


def test_wall_clock_assertions_are_flagged() -> None:
    """MKT-217: a clock read compared on the same line is a banned assertion.

    The fixtures are assembled from pieces defined on separate lines so this
    self-test file does not trip the scan it exercises (the same trick the
    skip-marker test uses for its own markers).
    """
    budget = " " + "<= 0.02"
    floor = " " + ">= deadline"
    above = " " + "> before"
    under = " " + "< budget_s"
    message = " " + "< BUDGET, f'took {elapsed:.1f} ms'"
    process = "time." + "process_time()"
    perf = "time." + "perf_counter()"

    assert policy.matches_timing_assertion("assert " + process + " - start" + budget)
    assert policy.matches_timing_assertion("assert " + "time.time()" + above)
    assert policy.matches_timing_assertion("assert " + "perf_counter()" + floor)
    assert policy.matches_timing_assertion("assert " + "monotonic() - start" + under)
    assert policy.matches_timing_assertion("assert " + perf + " - start" + message)


def test_non_asserting_clock_lines_are_not_flagged() -> None:
    """Measurement scaffolding without a same-line comparison stays allowed."""
    assert not policy.matches_timing_assertion("started = time." + "perf_counter()")
    assert not policy.matches_timing_assertion(
        'monkey.setattr(module.time, "process_' + 'time", step_clock)'
    )
    assert not policy.matches_timing_assertion("def step_clock() -> float:")
    assert not policy.matches_timing_assertion(
        "deadline = time." + "process_time() + 1.0"
    )
    assert not policy.matches_timing_assertion("return calls[0] * 0.01")
    assert not policy.matches_timing_assertion("assert solution.expansions == 6")
    # Deliberate scan limit (low false positives over full coverage): a
    # comparison over a timing *variable* carries no clock-call name, so it is
    # not flagged here and stays a review obligation.


def test_benchmark_test_paths_are_exempt() -> None:
    assert policy.is_benchmark_test_path("tests/test_egraph_rs_benchmark.py")
    assert not policy.is_benchmark_test_path("tests/test_egraph_extract_dag.py")
    assert not policy.is_benchmark_test_path("src/markat/benchmark/runner.py")


# --- CHANGELOG discipline (every PR must edit CHANGELOG.md) -----------------


def test_changelog_rule_unit() -> None:
    assert policy.changelog_error([]) == policy.CHANGELOG_RULE_MESSAGE
    assert policy.changelog_error(["scripts/preflight.py"]) == policy.CHANGELOG_RULE_MESSAGE
    assert policy.changelog_error(["CHANGELOG.md", "scripts/preflight.py"]) is None


def _completed(returncode: int, stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def _fake_git(changed: list[str]):
    """A scripted _git for main(): merge-base resolves, every diff is empty
    except --name-only, which reports `changed`."""

    def fake(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "merge-base":
            return _completed(0, "b" * 40)
        if args[0] == "show":
            return _completed(1, "")
        if args[0] == "diff" and "--name-only" in args:
            return _completed(0, "\n".join(changed) + "\n")
        if args[0] == "diff":
            return _completed(0, "")
        raise AssertionError(f"unexpected git invocation: {args}")

    return fake


def test_main_fails_when_changelog_is_not_edited(monkeypatch, capsys) -> None:
    monkeypatch.setattr(policy, "_git", _fake_git(["scripts/preflight.py"]))
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    assert policy.main(["--base-ref", "origin/main"]) == 1
    output = capsys.readouterr().out
    assert f"FAIL: {policy.CHANGELOG_RULE_MESSAGE}" in output


def test_main_passes_when_changelog_is_edited(monkeypatch, capsys) -> None:
    monkeypatch.setattr(policy, "_git", _fake_git(["CHANGELOG.md", "scripts/preflight.py"]))
    monkeypatch.delenv("PR_BODY", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    assert policy.main(["--base-ref", "origin/main"]) == 0
    output = capsys.readouterr().out
    assert "policy: OK" in output
    assert "FAIL:" not in output
