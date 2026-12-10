#!/usr/bin/env python3
"""Enforce the repository merge policy described in AGENTS.md.

The check runs in CI and locally. It uses only the Python standard library.

The policy's "NEVER CUT CORNERS" rule is the principle behind every check
below: a silently weakened gate is a corner cut. The checks that can be applied
mechanically are:

1. Branch coverage is enabled and ``fail_under`` is at least 95 and not lower
   than the base commit's floor. A lowered floor would hide lost coverage, so
   the ratchet is enforced rather than trusted.
2. No skip or xfail marker is added to tests or source files. A skipped check
   is a corner cut, and none is permitted by AGENTS.md.
3. No workflow gains ``continue-on-error: true`` or an ``if: false`` guard.
4. Executable changes under ``src/markat`` include a test-file change.
5. No wall-clock/time-budget assertion is added to a correctness test: a
   bound or ratio over a real clock as pass/fail has failed CI repeatedly
   through scheduler and spin-wait noise (MKT-217). Deterministic pins (node
   counts, expansion counts, rule-fire multisets) make time checks
   unnecessary; measurements belong only in benchmark files, which record
   per-run artifacts for the MKT-406 tracked trend without pass/fail.
6. Every PR diff edits ``CHANGELOG.md`` -- governance changes included -- so
   the human-facing change history never skips a change.

Rules that need judgment (root-caused fixes, measured thresholds, real-runtime
measurements) cannot be machine-checked and stay a review obligation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
MIN_TOTAL_COVERAGE = 95.0

# Diff budget (AGENTS.md Phase 3): the maximum number of changed lines outside
# test files in one PR.
MAX_NON_TEST_DIFF_LINES = 500

SKIP_PATTERNS = (
    r"pytest\.mark\.skip\b",
    r"pytest\.mark\.skipif\b",
    r"pytest\.mark\.xfail\b",
    r"pytest\.skip\(",
    r"pytest\.xfail\(",
    r"pytest\.importorskip\(",
    r"unittest\.skip",
    r"@skip\(",
    r"@skipIf\(",
)

WORKFLOW_BYPASS_PATTERNS = (
    r"continue-on-error\s*:\s*true",
    r"if\s*:\s*false\b",
    r"--runxfail",
    r"--deselect\b",
    r"--ignore\b",
)

# MKT-217: a wall-clock bound or ratio must never be a test's pass/fail.
# Deliberately simple and low-false-positive: flag an added test line only
# when a clock-call name AND a comparison operator share the line.
TIMING_CLOCK_CALLS = re.compile(r"process_time|perf_counter|time\.time|monotonic")
TIMING_COMPARISON_OPS = ("<=", ">=", "<", ">")

# CHANGELOG discipline: the human-facing history must record every change,
# governance changes included, so no PR can silently alter the contract.
CHANGELOG_PATH = "CHANGELOG.md"
CHANGELOG_RULE_MESSAGE = (
    "CHANGELOG.md is not among the changed paths: every PR must edit "
    "CHANGELOG.md - add an entry under [Unreleased] describing the change; "
    "no exceptions (governance changes included)"
)


def changelog_error(changed_paths: list[str]) -> str | None:
    """The CHANGELOG-discipline error for a PR diff, or None when it complies."""
    if CHANGELOG_PATH not in changed_paths:
        return CHANGELOG_RULE_MESSAGE
    return None


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=check,
    )


def resolve_base(ref: str, head: str = "HEAD") -> str | None:
    """Resolve the merge base, falling back to the ref's commit."""
    for args in (("merge-base", ref, head), ("rev-parse", f"{ref}^{{commit}}"), ("rev-parse", ref)):
        result = _git(*args, check=False)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return None


def parse_coverage_settings(text: str) -> tuple[float | None, bool]:
    data = tomllib.loads(text)
    coverage = data.get("tool", {}).get("coverage", {})
    floor = coverage.get("report", {}).get("fail_under")
    branch = bool(coverage.get("run", {}).get("branch", False))
    return (float(floor) if floor is not None else None, branch)


def parse_fail_under(text: str) -> float | None:
    return parse_coverage_settings(text)[0]


def branch_coverage_enabled(text: str) -> bool:
    return parse_coverage_settings(text)[1]


def added_lines(diff_text: str):
    for raw in diff_text.splitlines():
        if raw.startswith(("+++ ", "--- ")):
            continue
        if raw.startswith("+"):
            yield raw[1:]


def changed_lines(diff_text: str):
    for raw in diff_text.splitlines():
        if raw.startswith(("+++ ", "--- ")):
            continue
        if raw.startswith(("+", "-")):
            yield raw[1:]


def is_ignorable(line: str) -> bool:
    """True for blank/comment/docstring-delimiter lines that carry no behaviour."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith("#"):
        return True
    if re.match(r"^[rRbBuU]{0,2}(\"\"\"|''')", stripped):
        return True
    return False


def matches_skip(line: str) -> bool:
    return any(re.search(pattern, line) for pattern in SKIP_PATTERNS)


def is_benchmark_test_path(path: str) -> bool:
    """True for test files that record benchmark measurements for the trend."""
    return "benchmark" in Path(path).name


def matches_timing_assertion(line: str) -> bool:
    """True when a test line reads a real clock and compares the reading.

    Both must appear on the same line so measurement scaffolding (a clock
    call, or a comparison far from any clock) never trips the scan alone;
    ``->`` is stripped first so return annotations are not read as ``>``.
    """
    scanned = line.replace("->", "")
    if not TIMING_CLOCK_CALLS.search(scanned):
        return False
    return any(op in scanned for op in TIMING_COMPARISON_OPS)


def _diff(base: str, head: str, paths: list[str]) -> str:
    return _git("diff", "--unified=0", base, head, "--", *paths).stdout


def pr_body() -> str | None:
    """Return the PR body when running in a pull-request context, else None.

    `PR_BODY` overrides (tests/local); otherwise the GitHub Actions event
    payload carries the pull request for `pull_request` runs.
    """
    override = os.environ.get("PR_BODY")
    if override:
        return override
    event = os.environ.get("GITHUB_EVENT_PATH")
    if not event:
        return None
    try:
        payload = json.loads(Path(event).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (payload.get("pull_request") or {}).get("body") or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce the repository merge policy.")
    parser.add_argument("--base-ref", default="origin/main", help="Base ref to compare against")
    parser.add_argument("--head-ref", default="HEAD", help="Head ref to check")
    args = parser.parse_args(argv)

    errors: list[str] = []
    notes: list[str] = []
    head = args.head_ref
    base = resolve_base(args.base_ref, head)

    current_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    floor, branch = parse_coverage_settings(current_text)
    # Coverage floor: AGENTS.md forbids lowering it (a relaxed floor is a
    # diagnosis, never a remedy) and requires at least 95%, so both the
    # absolute minimum and the base-commit ratchet are enforced here.
    if floor is None:
        errors.append("pyproject.toml does not set [tool.coverage.report] fail_under")
    elif floor < MIN_TOTAL_COVERAGE:
        errors.append(f"coverage floor {floor:.1f} is below the required {MIN_TOTAL_COVERAGE:.1f}")
    if not branch:
        errors.append("branch coverage is disabled in [tool.coverage.run]")

    if base is not None:
        base_pyproject = _git("show", f"{base}:pyproject.toml", check=False)
        if base_pyproject.returncode == 0:
            base_floor = parse_fail_under(base_pyproject.stdout)
            if base_floor is not None and floor is not None and floor < base_floor:
                errors.append(
                    f"coverage floor was lowered from {base_floor:.1f} to {floor:.1f}"
                )

        skip_diff = _diff(base, head, ["tests", "src"])
        for line in added_lines(skip_diff):
            if not is_ignorable(line) and matches_skip(line):
                errors.append(f"skip/xfail marker added: {line.strip()}")

        # MKT-217 (AGENTS.md Section 3, Test Integrity): a wall-clock bound or
        # ratio may not be a correctness test's pass/fail. Benchmark files are
        # the exception by design: they record per-run measurements for the
        # MKT-406 tracked trend without gating on them.
        test_paths = [
            path
            for path in _git("diff", "--name-only", base, head).stdout.splitlines()
            if path.startswith("tests/") and path.endswith(".py")
        ]
        for path in test_paths:
            if is_benchmark_test_path(path):
                continue
            path_diff = _diff(base, head, [path])
            for line in added_lines(path_diff):
                if not is_ignorable(line) and matches_timing_assertion(line):
                    errors.append(
                        f"wall-clock assertion added in {path}: {line.strip()}"
                    )

        workflow_diff = _diff(base, head, [".github/workflows"])
        for line in added_lines(workflow_diff):
            if is_ignorable(line):
                continue
            for pattern in WORKFLOW_BYPASS_PATTERNS:
                if re.search(pattern, line, re.IGNORECASE):
                    errors.append(f"workflow bypass added: {line.strip()}")
                    break

        changed = [
            path
            for path in _git("diff", "--name-only", base, head).stdout.splitlines()
            if path
        ]
        # CHANGELOG discipline (AGENTS.md Section 3): every PR must edit
        # CHANGELOG.md, governance changes included, so the human-facing
        # history never skips a change.
        changelog = changelog_error(changed)
        if changelog is not None:
            errors.append(changelog)
        # Single-concern guidance (AGENTS.md Phase 3): the non-test diff size is
        # measured and reported; ~500 lines is a review-tractability guideline,
        # not a hard cap — features that cannot be decomposed may exceed it.
        # Test files are uncapped. Workflows and governance files count.
        non_test_paths = [
            path
            for path in changed
            if not path.startswith("tests/")
            and not path.endswith("test")
            and not path.endswith("_test.py")
            and not path.endswith("test.py")
        ]
        non_test_lines = sum(
            sum(1 for _ in changed_lines(_diff(base, head, [path])))
            for path in non_test_paths
        )
        if non_test_lines > MAX_NON_TEST_DIFF_LINES:
            notes.append(
                f"diff guideline: {non_test_lines} non-test changed lines "
                f"exceeds the ~{MAX_NON_TEST_DIFF_LINES}-line review guideline "
                f"(fine when the PR is single-concern)"
            )
        source_paths = [
            path
            for path in changed
            if path.startswith("src/markat/") and path.endswith(".py")
        ]
        executable_sources: list[str] = []
        for path in source_paths:
            path_diff = _diff(base, head, [path])
            if any(not is_ignorable(line) for line in changed_lines(path_diff)):
                executable_sources.append(path)

        if executable_sources:
            tests_changed = any(
                path.startswith("tests/") and path.endswith(".py") for path in changed
            )
            if not tests_changed:
                joined = ", ".join(executable_sources)
                errors.append(f"executable source changes without a test change: {joined}")

    print(f"policy: base={base or 'none'} head={head}")
    print(f"policy: floor={floor if floor is not None else 'missing'} branch={branch}")
    # Traceability (AGENTS.md Section 4): every PR names its plan ticket and
    # links the tracking issue, so the epic's Delivered-in ledger links
    # automatically. Checked only where a PR body exists (CI pull_request run
    # or PR_BODY override); local diff-only runs cannot.
    body = pr_body()
    if body is not None and not re.search(r"Plan ticket:[*\s]*MKT-\d+", body, re.IGNORECASE):
        errors.append(
            "PR body is missing its plan-ticket reference: add a line like "
            "'Plan ticket: MKT-xxx' (and a Fixes/link to the tracking issue)"
        )
    for note in notes:
        print(f"policy note: {note}")
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("policy: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
