#!/usr/bin/env python3
"""Enforce the repository merge policy described in AGENTS.md.

The check runs in CI (from the base ref checkout so a PR cannot weaken its own
policy gate) and locally. It uses only the Python standard library.

Mechanically enforced invariants:
1. Branch coverage is enabled and ``fail_under`` is >= 95.0 and not lower than
   the base commit's floor.
2. No skip/xfail marker is added to Python tests/src or ``#[ignore]`` to Rust.
3. No coverage/linter suppression is added (``# pragma: no cover``, bare
   ``# noqa`` or ``# type: ignore``, ``# pylint: disable``, unfiltered
   ``warnings.filterwarnings("ignore")`` / ``warnings.simplefilter("ignore")``
   including ``action="ignore"``, Rust ``#[coverage(off)]`` /
   ``#[allow(warnings|clippy::all|clippy::unwrap_used|dead_code|unused)]``).
4. No deferral/stub markers (``TODO``, ``FIXME``, ``HACK``, ``XXX``,
   ``NotImplementedError``, Rust ``todo!()`` / ``unimplemented!()`` /
   ``dbg!()``), ``unsafe`` blocks, or ``.unwrap()`` / ``.expect()`` /
   ``panic!()`` calls in production source.
5. Python test AST integrity: every added/modified ``def test_*`` function must
   contain a real assertion (no assertionless tests, no tautological
   ``assert True`` / sole ``assert x is not None``, no ``except ...: pass``).
6. No wall-clock/time-budget assertions in non-benchmark Python or Rust tests.
7. No workflow bypasses (``continue-on-error: true``, ``if: false``,
   ``--deselect``, ``--ignore``, ``--runxfail``).
8. Executable changes under ``src/markat/`` or ``crates/**/src/`` require a
   corresponding test-file change.
9. Every PR adds a ``release-notes/*.md`` fragment or edits ``CHANGELOG.md`` with a substantive entry.
10. No local planning files (``plan/``, ``.preflight_base_stamp``) in commits.
11. No banned attribution wording (``owner-directed``, ``per owner``, etc.) or
    AI tool / co-author trailers in diffs, commit messages, PR title, or body.
12. Complete Section-4 PR body schema + ``Plan ticket: MKT-<n>`` + real GitHub
    issue link (verified against the GitHub API when ``GITHUB_TOKEN`` is set).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
MIN_TOTAL_COVERAGE = 95.0

# Diff budget (AGENTS.md Phase 3): review-tractability guideline for non-test lines.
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

CI_JOB_STEP_GUARDS: tuple[tuple[str, str], ...] = (
    ("cargo", "needs.policy.outputs.run_cargo == 'true'"),
    ("wheels", "needs.policy.outputs.run_wheels == 'true'"),
)


def _extract_ci_job_steps(ci_text: str, job_name: str) -> list[tuple[str, str | None]] | None:
    """Return ``[(step_label, if_expr), ...]`` for *job_name* in ``ci.yml``, or ``None``."""
    lines = ci_text.splitlines()
    in_jobs = False
    in_job = False
    in_steps = False
    steps: list[tuple[str, str | None]] = []
    cur_label: str | None = None
    cur_if: str | None = None

    def _flush() -> None:
        nonlocal cur_label, cur_if
        if cur_label is not None or cur_if is not None:
            steps.append((cur_label or f"step #{len(steps) + 1}", cur_if))
        cur_label = None
        cur_if = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if not in_jobs:
            if indent == 0 and stripped == "jobs:":
                in_jobs = True
            continue
        if not in_job:
            if indent == 2 and stripped == f"{job_name}:":
                in_job = True
            continue
        if indent == 2 and re.match(r"^[A-Za-z0-9_-]+\s*:", stripped):
            break
        if indent == 4 and re.match(r"^[A-Za-z0-9_-]+\s*:", stripped):
            if in_steps:
                break
            in_steps = stripped == "steps:"
            continue
        if not in_steps:
            continue
        if indent == 6 and stripped.startswith("- "):
            _flush()
            rest = stripped[2:].strip()
            if rest.startswith("if:"):
                cur_if = rest[3:].strip()
            elif rest.startswith(("name:", "uses:")):
                cur_label = rest.split(":", 1)[1].strip()
        elif indent == 8:
            if stripped.startswith("if:"):
                cur_if = stripped[3:].strip()
            elif cur_label is None and stripped.startswith(("name:", "uses:")):
                cur_label = stripped.split(":", 1)[1].strip()

    if not in_job:
        return None
    _flush()
    return steps


def check_ci_step_guards(ci_text: str) -> list[str]:
    """Ensure every post-skip step in ``rust-ci`` and ``wheels`` carries its policy guard."""
    errors: list[str] = []
    for job_name, expected_guard in CI_JOB_STEP_GUARDS:
        steps = _extract_ci_job_steps(ci_text, job_name)
        if steps is None:
            errors.append(f"ci.yml missing required job '{job_name}'")
            continue
        if len(steps) < 2:
            errors.append(f"ci.yml job '{job_name}' has no guarded steps after skip step")
            continue
        for label, if_expr in steps[1:]:
            if if_expr is None or not (
                if_expr == expected_guard
                or if_expr.startswith(f"{expected_guard} &&")
            ):
                errors.append(
                    f"ci.yml job '{job_name}' step '{label}' missing required guard 'if: {expected_guard}'"
                )
    return errors

# Banned coverage and linter suppressions in Python (AGENTS.md Section 3).
# Tuples are (pattern, label, regex_flags).
PYTHON_SUPPRESSION_PATTERNS: tuple[tuple[str, str, int], ...] = (
    (r"#\s*pragma\s*:\s*no\s+cover\b", "pragma: no cover added", re.IGNORECASE),
    (
        r"#\s*(?i:noqa)\b(?!\s*:\s*[A-Z][A-Z0-9]*(?:\s*,\s*[A-Z][A-Z0-9]*)*(?:\s*$|\s+#))",
        "bare # noqa without rule code added",
        0,
    ),
    (
        r"#\s*type\s*:\s*ignore\b(?!\s*\[[^\]]+\])",
        "bare # type: ignore without rule code added",
        re.IGNORECASE,
    ),
    (r"#\s*pylint\s*:\s*disable\b", "pylint: disable added", re.IGNORECASE),
)

_WARNINGS_FILTER_CALL_RE = re.compile(r"\bwarnings\.(?:filterwarnings|simplefilter)\s*\(")
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

# Banned deferral / stub markers in production Python source (src/markat/).
PYTHON_STUB_PATTERNS = (
    r"\b(?:TODO|FIXME|HACK|XXX)\b",
    r"\bNotImplementedError\b",
)

_RUST_STUB_COMMENT_RE = re.compile(r"\b(?:TODO|FIXME|HACK|XXX)\b")
_RUST_TEST_ATTR_RE = re.compile(r"#\[\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*test\s*\]")
_RUST_ASSERT_MACRO_RE = re.compile(
    r"\b(?:debug_)?assert(?:_eq|_ne|_matches)?!\s*\(|#\[\s*should_panic\b"
)

# Banned Rust patterns in crates/**/src/**/*.rs.
RUST_PROD_BANNED_PATTERNS = (
    (r"#\[\s*coverage\s*\(\s*off\s*\)\s*\]", "Rust #[coverage(off)] added"),
    (r"tarpaulin_include|LCOV_EXCL|grcov-excl", "Rust coverage exclusion added"),
    (r"\b(?:todo|unimplemented|dbg)!\s*\(", "Rust todo!/unimplemented!/dbg! added"),
    (
        r"#!?\s*\[\s*allow\s*\([^)]*\b(?:warnings|clippy::all|clippy::unwrap_used|dead_code|unused[a-z_]*)\b[^)]*\)\s*\]",
        "Rust blanket #[allow(...)] suppression added",
    ),
    (r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b)", "Rust unsafe block/item added"),
    (r"\.unwrap\s*\(\s*\)", "Rust .unwrap() added in production source"),
    (r"\.expect\s*\(", "Rust .expect() added in production source"),
    (r"\bpanic!\s*\(", "Rust panic!() added in production source"),
)

RUST_TEST_SKIP_RE = re.compile(r"#\[\s*ignore(?:\s*=\s*\"[^\"]*\")?\s*\]")
RUST_TIMING_CLOCK_RE = re.compile(r"\b(?:Instant|SystemTime)::now\b|\.elapsed\(\)")

# MKT-217: wall-clock bound or ratio must never be a test's pass/fail.
TIMING_CLOCK_CALLS = re.compile(
    r"process_time(?:_ns)?|perf_counter(?:_ns)?|time\.(?:time|time_ns)\b|monotonic(?:_ns)?|\btime_ns\b"
)
TIMING_COMPARISON_OPS = ("<=", ">=", "<", ">")

# Banned attribution wording and AI tool trailers (AGENTS.md Phase 3).
BANNED_WORDING_PATTERNS = (
    (
        r"\b(?:owner[- ]directed|per owner|owner directive|owner decision|"
        r"owner flags|owner approved|by owner)\b",
        "banned 'owner-directed' / third-party owner wording",
    ),
    (
        r"co-authored-by\s*:.*\b(?:claude|chatgpt|gpt-?4|gpt-?5|gemini|copilot|"
        r"cursor|openai|anthropic|antigravity|aider|muse\s*ember|opencode)\b",
        "banned AI Co-authored-by trailer",
    ),
    (
        r"\b(?:generated by|authored by)\s+(?:ai|claude|chatgpt|gemini|copilot|cursor|antigravity)\b",
        "banned AI generation note",
    ),
)

# Local-only planning paths forbidden in commits.
FORBIDDEN_COMMIT_PATHS = (
    "plan/",
    ".preflight_base_stamp",
    "scripts/.preflight_base_stamp",
)

# Explicit allowlist of benchmark-only test files exempt from MKT-217 timing checks.
BENCHMARK_TEST_PATHS: frozenset[str] = frozenset(
    {
        "tests/test_egraph_rs_benchmark.py",
        "crates/markat-egraph/tests/benchmark.rs",
    }
)

# Release Model Registry Gate paths (AGENTS.md Sections 1, 5, 6).
REGISTRY_MANIFEST_PATH = "benchmarks/registry_manifest.yaml"
RELEASE_PROOF_PATH = "benchmarks/release_registry_proof.json"
MODEL_REGISTRY_DOC_PATH = "docs/model_registry.md"
RELEASE_DOCS_START_MARKER = "<!-- RELEASE_REGISTRY_START -->"
RELEASE_DOCS_END_MARKER = "<!-- RELEASE_REGISTRY_END -->"
VERSION_FILE_SECTIONS: tuple[tuple[str, str], ...] = (
    ("pyproject.toml", "project"),
    ("crates/markat-egraph/Cargo.toml", "package"),
)
_VERSION_LINE_RE = re.compile(r'^\s*version\s*=\s*["\']([^"\']+)["\']\s*$')

# CHANGELOG discipline.
CHANGELOG_PATH = "CHANGELOG.md"
RELEASE_NOTES_PREFIX = "release-notes/"
CHANGELOG_RULE_MESSAGE = (
    "Neither release-notes/*.md nor CHANGELOG.md is among the changed paths: "
    "every PR must add a release-notes/<ticket-or-slug>.md fragment (or edit "
    "CHANGELOG.md under [Unreleased]); no exceptions (governance changes included)"
)

# Mandatory Section-4 PR body headers (AGENTS.md Section 4).
REQUIRED_PR_HEADERS = (
    "## Change Summary",
    "## Scope & Blast Radius",
    "## RCA Proof",
    "## Local Verification Output",
    "## Coverage Delta",
    "## Docs & README Check",
    "## Phase 5 Review",
    "## Governance Checklist",
)

PR_PLACEHOLDER_PATTERNS = (
    r"<paste raw output",
    r"<1-3 concrete sentences>",
    r"<list of files>",
    r"<exact README.md",
    r"<what was updated",
    r"<independent reviewer",
    r"<7-40 hex commit SHA>",
    r"<concrete findings",
    r"<64-hex sha256",
    r"<concrete adversarial",
    r"XX\.XX%",
    r"MKT-<xxx>",
)

REVIEW_FIELD_PLACEHOLDERS = frozenset({"", "tbd", "todo", "n/a", "none", "pending", "self"})
ADVERSARIAL_BOILERPLATE = REVIEW_FIELD_PLACEHOLDERS | frozenset(
    {
        "na",
        "skip",
        "skipped",
        "pass",
        "passed",
        "ok",
        "okay",
        "fine",
        "good",
        "done",
        "checked",
        "verified",
        "clean",
        "approved",
        "approve",
        "lgtm",
        "looks good",
        "looks good to me",
        "looks fine",
        "seems fine",
        "all good",
        "no issues",
        "no issues found",
        "no findings",
        "no blocking findings",
        "nothing found",
        "same as above",
        "see above",
        "see comments",
    }
)
PLACEHOLDER_ANGLE_RE = re.compile(r"<(?:[A-Za-z][^>\n]*|\.\.\.)>")
SUB_BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+\.)\s+(.*)$")
HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
REVIEW_PROMPT_PATH = "docs/policy/review_agent_prompt.md"
ALL_COMMENTS_RESOLVED_RE = re.compile(r"^yes\s*\(\s*0\s+open\s*\)$", re.IGNORECASE)

ISSUE_LINK_RE = re.compile(r"\b(?:Fixes|Closes|Resolves|Refs)\s+#(\d+)\b", re.IGNORECASE)
TICKET_RE = re.compile(r"Plan ticket:[*\s]*(MKT-\d+)", re.IGNORECASE)

ASSERT_HELPER_NAMES = frozenset(
    {
        "raises",
        "warns",
        "assert_close",
        "assert_allclose",
        "assert_array_equal",
        "assert_array_almost_equal",
        "assert_almost_equal",
        "assert_equal",
    }
)


def release_note_paths(changed_paths: list[str]) -> list[str]:
    """Return changed ``release-notes/*.md`` fragment paths (excluding README.md)."""
    return [
        p
        for p in changed_paths
        if p.startswith(RELEASE_NOTES_PREFIX)
        and p.endswith(".md")
        and Path(p).name.lower() != "readme.md"
    ]


def changelog_error(changed_paths: list[str]) -> str | None:
    """The CHANGELOG-discipline error for a PR diff, or None when it complies."""
    if CHANGELOG_PATH in changed_paths or release_note_paths(changed_paths):
        return None
    return CHANGELOG_RULE_MESSAGE


def _load_registry_gate_module(root: Path = ROOT):
    """Load ``scripts/release_registry_gate.py`` without requiring third-party deps."""
    import importlib.util

    candidates = (
        Path(__file__).resolve().parent / "release_registry_gate.py",
        root / "scripts" / "release_registry_gate.py",
        ROOT / "scripts" / "release_registry_gate.py",
    )
    for candidate in candidates:
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location(
                "markat_release_registry_gate", candidate
            )
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    raise FileNotFoundError("scripts/release_registry_gate.py not found")


def _parse_version_from_toml(text: str, section: str) -> str | None:
    try:
        data = tomllib.loads(text)
    except ValueError:
        return None
    value = data.get(section, {}).get("version")
    return value.strip() if isinstance(value, str) and value.strip() else None


def detect_release_version_bump(base: str, head: str, changed: list[str]) -> str | None:
    """Return the new version string when ``pyproject.toml`` or Cargo version is bumped.

    Checks ``pyproject.toml`` ``[project].version`` first, then
    ``crates/markat-egraph/Cargo.toml`` ``[package].version``. Returns ``None``
    when neither file bumps its version.
    """
    norm_changed = {p.replace("\\", "/") for p in changed}
    for rel_path, section in VERSION_FILE_SECTIONS:
        if rel_path not in norm_changed:
            continue
        base_show = _git("show", f"{base}:{rel_path}", check=False)
        head_show = _git("show", f"{head}:{rel_path}", check=False)
        base_ver = (
            _parse_version_from_toml(base_show.stdout, section)
            if base_show.returncode == 0
            else None
        )
        head_ver = (
            _parse_version_from_toml(head_show.stdout, section)
            if head_show.returncode == 0
            else None
        )
        if base_ver is not None and head_ver is not None:
            if head_ver != base_ver:
                return head_ver
            continue

        # Fallback for diff-only mocks/contexts without full git blobs.
        diff_text = _diff(base, head, [rel_path])
        removed_ver: str | None = None
        added_ver: str | None = None
        for raw in diff_text.splitlines():
            if raw.startswith(("+++ ", "--- ")):
                continue
            if raw.startswith("-"):
                match = _VERSION_LINE_RE.match(raw[1:])
                if match:
                    removed_ver = match.group(1).strip()
            elif raw.startswith("+"):
                match = _VERSION_LINE_RE.match(raw[1:])
                if match:
                    added_ver = match.group(1).strip()
        if added_ver is not None and added_ver != removed_ver:
            return added_ver
    return None


def _check_manifest_no_regression(
    base: str,
    manifest_path: Path,
    gate,
) -> list[str]:
    """Reject manifest changes that lower floors or silently drop backends/models."""
    errors: list[str] = []
    base_show = _git("show", f"{base}:{REGISTRY_MANIFEST_PATH}", check=False)
    if base_show.returncode != 0 or not base_show.stdout.strip():
        return errors
    try:
        base_raw = gate._load_yaml_document(base_show.stdout)
        head_manifest = gate.load_manifest(manifest_path)
    except ValueError as exc:
        return [f"registry manifest regression check failed: {exc}"]

    if not isinstance(base_raw, dict) or not isinstance(base_raw.get("models"), list):
        return errors

    head_by_key = {m["key"]: m for m in head_manifest["models"]}
    excluded_by_key = {
        b["key"]: b for b in head_manifest.get("excluded_known_blockers", [])
    }
    for entry in base_raw["models"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            continue
        key = entry["key"]
        if key not in head_by_key:
            blocker = excluded_by_key.get(key)
            reason = str(blocker.get("reason", "")).strip() if blocker else ""
            if not blocker or not reason:
                errors.append(
                    f"registry manifest dropped model '{key}' without a tracked "
                    f"excluded_known_blockers entry and reason"
                )
            elif not re.search(r"#\d+\b", reason):
                errors.append(
                    f"registry manifest moved model '{key}' to excluded_known_blockers "
                    f"without a tracking issue reference (#<n>) in reason"
                )
            continue
        cur = head_by_key[key]
        base_sqnr = entry.get("min_sqnr_db")
        if isinstance(base_sqnr, (int, float)) and not isinstance(base_sqnr, bool):
            if float(cur["min_sqnr_db"]) < float(base_sqnr):
                errors.append(
                    f"registry manifest lowered min_sqnr_db for '{key}' from "
                    f"{float(base_sqnr):.2f} to {float(cur['min_sqnr_db']):.2f}"
                )
        base_cos = entry.get("min_cosine")
        if isinstance(base_cos, (int, float)) and not isinstance(base_cos, bool):
            if float(cur["min_cosine"]) < float(base_cos):
                errors.append(
                    f"registry manifest lowered min_cosine for '{key}' from "
                    f"{float(base_cos):.6f} to {float(cur['min_cosine']):.6f}"
                )
        base_be = entry.get("required_backends")
        if isinstance(base_be, list):
            dropped = sorted(set(base_be) - set(cur["required_backends"]))
            if dropped:
                errors.append(
                    f"registry manifest dropped required_backends {dropped} for '{key}'"
                )
    return errors


def _check_docs_release_markers(docs_path: Path) -> list[str]:
    if not docs_path.is_file():
        return [f"docs file missing required release markers: {MODEL_REGISTRY_DOC_PATH}"]
    text = docs_path.read_text(encoding="utf-8")
    start = text.find(RELEASE_DOCS_START_MARKER)
    end = text.find(RELEASE_DOCS_END_MARKER)
    if start == -1 or end == -1 or start >= end:
        return [
            f"{MODEL_REGISTRY_DOC_PATH} missing ordered {RELEASE_DOCS_START_MARKER} / "
            f"{RELEASE_DOCS_END_MARKER} markers"
        ]
    return []


def _check_version_files_match(root: Path) -> list[str]:
    versions: dict[str, str | None] = {}
    missing: list[str] = []
    for rel_path, section in VERSION_FILE_SECTIONS:
        file_path = root / rel_path
        if not file_path.is_file():
            missing.append(rel_path)
            continue
        versions[rel_path] = _parse_version_from_toml(
            file_path.read_text(encoding="utf-8"), section
        )
    if missing:
        return [
            f"missing required version file(s) on release bump: {', '.join(missing)}"
        ]
    py_ver = versions["pyproject.toml"]
    rs_ver = versions["crates/markat-egraph/Cargo.toml"]
    if py_ver is None or rs_ver is None:
        return [
            f"unable to parse versions from pyproject.toml ({py_ver!r}) or "
            f"crates/markat-egraph/Cargo.toml ({rs_ver!r})"
        ]
    if py_ver != rs_ver:
        return [
            f"version mismatch on release bump: pyproject.toml={py_ver!r} != "
            f"crates/markat-egraph/Cargo.toml={rs_ver!r}"
        ]
    return []


def check_release_registry_gate(
    base: str,
    head: str,
    changed: list[str],
    root: Path = ROOT,
) -> list[str]:
    """Enforce the Mandatory Release Model Registry Gate on release and registry PRs."""
    errors: list[str] = []
    norm_changed = {p.replace("\\", "/") for p in changed}
    bumped_version = detect_release_version_bump(base, head, changed)
    touches_manifest = REGISTRY_MANIFEST_PATH in norm_changed
    touches_proof = RELEASE_PROOF_PATH in norm_changed

    if bumped_version is None and not touches_manifest and not touches_proof:
        return errors

    try:
        gate = _load_registry_gate_module(root)
    except FileNotFoundError as exc:
        return [f"release registry gate unavailable: {exc}"]

    manifest_path = root / REGISTRY_MANIFEST_PATH
    proof_path = root / RELEASE_PROOF_PATH
    docs_path = root / MODEL_REGISTRY_DOC_PATH

    if touches_manifest and manifest_path.is_file():
        errors.extend(_check_manifest_no_regression(base, manifest_path, gate))

    if bumped_version is not None:
        errors.extend(_check_version_files_match(root))
        if not touches_proof:
            errors.append(
                f"release version bump to {bumped_version} must update "
                f"{RELEASE_PROOF_PATH} with a full verified proof"
            )
        if MODEL_REGISTRY_DOC_PATH not in norm_changed:
            errors.append(
                f"release version bump to {bumped_version} must update "
                f"{MODEL_REGISTRY_DOC_PATH} from the verified proof"
            )
        errors.extend(_check_docs_release_markers(docs_path))
        if touches_proof:
            if not proof_path.is_file():
                errors.append(f"release proof file missing: {RELEASE_PROOF_PATH}")
            elif not manifest_path.is_file():
                errors.append(f"registry manifest missing: {REGISTRY_MANIFEST_PATH}")
            else:
                try:
                    gate.verify_release_registry_proof(
                        proof_path,
                        manifest_path=manifest_path,
                        expected_version=bumped_version,
                        strict=True,
                    )
                except ValueError as exc:
                    errors.append(
                        f"release registry proof validation failed for v{bumped_version}: {exc}"
                    )
        return errors

    if touches_manifest:
        try:
            gate.load_manifest(manifest_path)
        except ValueError as exc:
            errors.append(f"registry manifest validation failed: {exc}")

    if touches_proof:
        errors.extend(_check_docs_release_markers(docs_path))
        try:
            proof = gate.verify_release_registry_proof(
                proof_path,
                manifest_path=manifest_path,
                strict=True,
            )
            if not isinstance(proof.get("markat_version"), str) or not proof["markat_version"].strip():
                errors.append("release proof missing non-empty 'markat_version'")
        except ValueError as exc:
            errors.append(f"release registry proof validation failed: {exc}")

    return errors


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


def added_lines_with_lineno(diff_text: str):
    """Yield ``(new_lineno, line)`` for every added line in a unified diff."""
    new_lineno = 0
    for raw in diff_text.splitlines():
        hunk = _HUNK_HEADER_RE.match(raw)
        if hunk:
            new_lineno = int(hunk.group(1))
            continue
        if raw.startswith(("+++ ", "--- ")):
            continue
        if raw.startswith("+"):
            yield new_lineno, raw[1:]
            new_lineno += 1
        elif not raw.startswith("-"):
            new_lineno += 1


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


def is_rust_ignorable(line: str) -> bool:
    """True for blank or comment-only Rust lines."""
    stripped = line.strip()
    return not stripped or stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")


def matches_skip(line: str) -> bool:
    return any(re.search(pattern, line) for pattern in SKIP_PATTERNS)


def is_benchmark_test_path(path: str) -> bool:
    """True only for explicitly allowlisted benchmark-only test files."""
    return path.replace("\\", "/") in BENCHMARK_TEST_PATHS


def matches_timing_assertion(line: str) -> bool:
    """True when a test line reads a real clock and compares the reading."""
    scanned = line.replace("->", "")
    if not TIMING_CLOCK_CALLS.search(scanned):
        return False
    return any(op in scanned for op in TIMING_COMPARISON_OPS)


def matches_rust_timing_assertion(line: str) -> bool:
    """True when a Rust test line reads a wall clock and compares it."""
    scanned = line.replace("->", "")
    if not RUST_TIMING_CLOCK_RE.search(scanned):
        return False
    return any(op in scanned for op in TIMING_COMPARISON_OPS)


def check_forbidden_paths(changed: list[str]) -> list[str]:
    """Reject local-only planning artifacts from being committed."""
    errors: list[str] = []
    for path in changed:
        norm = path.replace("\\", "/")
        for forbidden in FORBIDDEN_COMMIT_PATHS:
            if forbidden.endswith("/"):
                if norm.startswith(forbidden):
                    errors.append(f"forbidden local planning artifact committed: {path}")
                    break
            elif norm == forbidden:
                errors.append(f"forbidden local state file committed: {path}")
                break
    return errors


def check_banned_wording(text: str, *, context: str) -> list[str]:
    """Scan *text* for banned attribution wording or AI tool trailers."""
    errors: list[str] = []
    for line in text.splitlines():
        for pattern, label in BANNED_WORDING_PATTERNS:
            if re.search(pattern, line, re.IGNORECASE):
                errors.append(f"{label} in {context}: {line.strip()[:120]}")
                break
    return errors


def _extract_balanced_call(line: str, open_paren_idx: int) -> str | None:
    depth = 0
    quote: str | None = None
    escaped = False
    for idx in range(open_paren_idx, len(line)):
        ch = line[idx]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return line[: idx + 1]
    return None


def _has_unfiltered_warnings_ignore(line: str) -> str | None:
    for match in _WARNINGS_FILTER_CALL_RE.finditer(line):
        open_idx = match.end() - 1
        expr = _extract_balanced_call(line[match.start() :], open_idx - match.start())
        if expr is not None:
            try:
                node = ast.parse(expr, mode="eval").body
            except SyntaxError:
                node = None
            if isinstance(node, ast.Call):
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.lower() == "ignore"
                ):
                    return "unfiltered warnings filter('ignore') added"
                for kw in node.keywords:
                    if (
                        kw.arg == "action"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                        and kw.value.value.lower() == "ignore"
                    ):
                        return "unfiltered warnings filter(action='ignore') added"
                continue
        tail = line[open_idx:]
        if re.match(r"^\(\s*[\"']ignore[\"']\s*(?:,|\)|$)", tail, re.IGNORECASE):
            return "unfiltered warnings filter('ignore') added"
        if re.search(r"\baction\s*=\s*[\"']ignore[\"']", tail, re.IGNORECASE):
            return "unfiltered warnings filter(action='ignore') added"
    return None


def _warnings_call_label(
    node: ast.Call,
    warnings_mods: set[str],
    filter_funcs: set[str],
    star_import: bool,
) -> str | None:
    target = node.func
    is_filter_call = False
    if isinstance(target, ast.Attribute):
        if (
            target.attr in {"filterwarnings", "simplefilter"}
            and isinstance(target.value, ast.Name)
            and target.value.id in warnings_mods
        ):
            is_filter_call = True
    elif isinstance(target, ast.Name):
        if target.id in filter_funcs or (
            star_import and target.id in {"filterwarnings", "simplefilter"}
        ):
            is_filter_call = True
    if not is_filter_call:
        return None
    if (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.lower() == "ignore"
    ):
        return "unfiltered warnings filter('ignore') added"
    for kw in node.keywords:
        if (
            kw.arg == "action"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
            and kw.value.value.lower() == "ignore"
        ):
            return "unfiltered warnings filter(action='ignore') added"
    return None


def _collect_scope_warnings_imports(
    node: ast.AST,
    warnings_mods: set[str],
    filter_funcs: set[str],
    star_import: bool,
) -> bool:
    """Collect warnings imports/aliases visible in a single scope before recursion."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.Import):
            for alias in child.names:
                if alias.name == "warnings":
                    warnings_mods.add(alias.asname or alias.name)
        elif isinstance(child, ast.ImportFrom) and child.module == "warnings":
            for alias in child.names:
                if alias.name == "*":
                    star_import = True
                elif alias.name in {"filterwarnings", "simplefilter"}:
                    filter_funcs.add(alias.asname or alias.name)
        else:
            star_import = _collect_scope_warnings_imports(
                child, warnings_mods, filter_funcs, star_import
            )
    return star_import


def _walk_warnings_scope(
    node: ast.AST,
    warnings_mods: set[str],
    filter_funcs: set[str],
    star_import: bool,
    *,
    path: str,
    added_linenos: set[int] | None,
    errors: list[str],
) -> bool:
    """Walk statements/expressions in a single scope tracking warnings imports."""
    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        star_import = _collect_scope_warnings_imports(
            node, warnings_mods, filter_funcs, star_import
        )
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            for alias in child.names:
                if alias.name == "warnings":
                    warnings_mods.add(alias.asname or alias.name)
        elif isinstance(child, ast.ImportFrom) and child.module == "warnings":
            for alias in child.names:
                if alias.name == "*":
                    star_import = True
                elif alias.name in {"filterwarnings", "simplefilter"}:
                    filter_funcs.add(alias.asname or alias.name)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _walk_warnings_scope(
                child,
                set(warnings_mods),
                set(filter_funcs),
                star_import,
                path=path,
                added_linenos=added_linenos,
                errors=errors,
            )
            continue
        if isinstance(child, ast.Call):
            label = _warnings_call_label(child, warnings_mods, filter_funcs, star_import)
            if label is not None:
                start_ln = child.lineno
                end_ln = getattr(child, "end_lineno", None) or start_ln
                if added_linenos is None or any(
                    ln in added_linenos for ln in range(start_ln, end_ln + 1)
                ):
                    errors.append(f"{label} in {path}:{start_ln}")
        star_import = _walk_warnings_scope(
            child,
            warnings_mods,
            filter_funcs,
            star_import,
            path=path,
            added_linenos=added_linenos,
            errors=errors,
        )
    return star_import


def check_python_warnings_filters(
    source: str,
    *,
    path: str,
    added_linenos: set[int] | None = None,
) -> list[str]:
    """Detect warnings.filterwarnings/simplefilter('ignore') via full-file AST."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return []
    errors: list[str] = []
    _walk_warnings_scope(
        tree,
        set(),
        set(),
        False,
        path=path,
        added_linenos=added_linenos,
        errors=errors,
    )
    return errors


def check_python_suppressions(diff_text: str, *, path: str) -> list[str]:
    """Detect banned coverage/linter suppressions added in Python files."""
    errors: list[str] = []
    for line in added_lines(diff_text):
        matched = False
        for pattern, label, flags in PYTHON_SUPPRESSION_PATTERNS:
            if re.search(pattern, line, flags):
                errors.append(f"{label} in {path}: {line.strip()}")
                matched = True
                break
        if not matched:
            warn_label = _has_unfiltered_warnings_ignore(line)
            if warn_label is not None:
                errors.append(f"{warn_label} in {path}: {line.strip()}")
    return errors


_BASE_CLOCK_FUNCS: frozenset[str] = frozenset(
    {
        "process_time",
        "process_time_ns",
        "perf_counter",
        "perf_counter_ns",
        "monotonic",
        "monotonic_ns",
        "time_ns",
    }
)


def _record_clock_imports(
    stmt: ast.stmt, time_modules: set[str], clock_funcs: set[str]
) -> None:
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            if alias.name == "time":
                time_modules.add(alias.asname or alias.name)
    elif isinstance(stmt, ast.ImportFrom) and stmt.module == "time":
        for alias in stmt.names:
            if alias.name in _BASE_CLOCK_FUNCS or alias.name == "time":
                clock_funcs.add(alias.asname or alias.name)


def _expr_uses_clock(
    node: ast.AST,
    clock_vars: set[str],
    time_modules: set[str] | None = None,
    clock_funcs: set[str] | None = None,
) -> bool:
    mods = time_modules if time_modules is not None else {"time"}
    funcs = clock_funcs if clock_funcs is not None else set(_BASE_CLOCK_FUNCS)
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in clock_vars:
            return True
        if isinstance(child, ast.Call):
            target = child.func
            if isinstance(target, ast.Attribute):
                if target.attr in _BASE_CLOCK_FUNCS:
                    return True
                if (
                    target.attr == "time"
                    and isinstance(target.value, ast.Name)
                    and target.value.id in mods
                ):
                    return True
            elif isinstance(target, ast.Name) and target.id in funcs:
                return True
    return False


def _expr_has_clock_compare(
    expr: ast.AST,
    clock_vars: set[str],
    clock_cmp_vars: set[str],
    time_modules: set[str],
    clock_funcs: set[str],
) -> bool:
    for child in ast.walk(expr):
        if isinstance(child, ast.Name) and child.id in clock_cmp_vars:
            return True
        if isinstance(child, ast.Compare) and any(
            isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in child.ops
        ):
            operands = [child.left, *child.comparators]
            if any(
                _expr_uses_clock(op_expr, clock_vars, time_modules, clock_funcs)
                for op_expr in operands
            ):
                return True
    return False


def _record_clock_targets(
    target: ast.expr,
    value: ast.expr,
    clock_vars: set[str],
    clock_cmp_vars: set[str],
    time_modules: set[str],
    clock_funcs: set[str],
    *,
    preserve_existing: bool = False,
) -> None:
    if isinstance(target, ast.Name):
        if _expr_has_clock_compare(value, clock_vars, clock_cmp_vars, time_modules, clock_funcs):
            clock_cmp_vars.add(target.id)
        elif not preserve_existing:
            clock_cmp_vars.discard(target.id)
        if _expr_uses_clock(value, clock_vars, time_modules, clock_funcs):
            clock_vars.add(target.id)
        elif not preserve_existing:
            clock_vars.discard(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        if isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
            for sub_t, sub_v in zip(target.elts, value.elts):
                _record_clock_targets(
                    sub_t,
                    sub_v,
                    clock_vars,
                    clock_cmp_vars,
                    time_modules,
                    clock_funcs,
                    preserve_existing=preserve_existing,
                )
        else:
            has_cmp = _expr_has_clock_compare(
                value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            has_clk = _expr_uses_clock(value, clock_vars, time_modules, clock_funcs)
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    if has_cmp:
                        clock_cmp_vars.add(sub.id)
                    if has_clk:
                        clock_vars.add(sub.id)


def _record_named_exprs(
    expr: ast.AST,
    clock_vars: set[str],
    clock_cmp_vars: set[str],
    time_modules: set[str],
    clock_funcs: set[str],
) -> None:
    for child in ast.walk(expr):
        if isinstance(child, ast.NamedExpr):
            _record_clock_targets(
                child.target, child.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )


def _assert_has_clock_compare(
    test: ast.expr,
    clock_vars: set[str],
    clock_cmp_vars: set[str],
    time_modules: set[str],
    clock_funcs: set[str],
) -> bool:
    return _expr_has_clock_compare(test, clock_vars, clock_cmp_vars, time_modules, clock_funcs)


def _walk_timing_stmts(
    stmts: list[ast.stmt],
    clock_vars: set[str],
    clock_cmp_vars: set[str],
    time_modules: set[str],
    clock_funcs: set[str],
    *,
    path: str,
    func_name: str,
    errors: list[str],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            _record_clock_imports(stmt, time_modules, clock_funcs)
        elif isinstance(stmt, ast.Assign):
            _record_named_exprs(
                stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            for tgt in stmt.targets:
                _record_clock_targets(
                    tgt, stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
                )
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            _record_named_exprs(
                stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _record_clock_targets(
                stmt.target, stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
        elif isinstance(stmt, ast.AugAssign):
            _record_named_exprs(
                stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _record_clock_targets(
                stmt.target,
                stmt.value,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                preserve_existing=True,
            )
        elif isinstance(stmt, ast.Assert):
            _record_named_exprs(
                stmt.test, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            if _assert_has_clock_compare(
                stmt.test, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            ):
                errors.append(
                    f"multi-line wall-clock assertion in {path}:{stmt.lineno} ({func_name})"
                )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _record_named_exprs(
                    item.context_expr, clock_vars, clock_cmp_vars, time_modules, clock_funcs
                )
                if item.optional_vars is not None:
                    _record_clock_targets(
                        item.optional_vars,
                        item.context_expr,
                        clock_vars,
                        clock_cmp_vars,
                        time_modules,
                        clock_funcs,
                    )
            _walk_timing_stmts(
                stmt.body,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
        elif isinstance(stmt, ast.If):
            _record_named_exprs(
                stmt.test, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _walk_timing_stmts(
                stmt.body,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
            _walk_timing_stmts(
                stmt.orelse,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _record_named_exprs(
                stmt.iter, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _record_clock_targets(
                stmt.target, stmt.iter, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _walk_timing_stmts(
                stmt.body,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
            _walk_timing_stmts(
                stmt.orelse,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
        elif isinstance(stmt, ast.While):
            _record_named_exprs(
                stmt.test, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )
            _walk_timing_stmts(
                stmt.body,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
            _walk_timing_stmts(
                stmt.orelse,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
        elif isinstance(stmt, ast.Try):
            _walk_timing_stmts(
                stmt.body,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
            for handler in stmt.handlers:
                _walk_timing_stmts(
                    handler.body,
                    clock_vars,
                    clock_cmp_vars,
                    time_modules,
                    clock_funcs,
                    path=path,
                    func_name=func_name,
                    errors=errors,
                )
            _walk_timing_stmts(
                stmt.orelse,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
            _walk_timing_stmts(
                stmt.finalbody,
                clock_vars,
                clock_cmp_vars,
                time_modules,
                clock_funcs,
                path=path,
                func_name=func_name,
                errors=errors,
            )
        elif isinstance(stmt, ast.Expr):
            _record_named_exprs(
                stmt.value, clock_vars, clock_cmp_vars, time_modules, clock_funcs
            )


def check_python_multiline_timing_assertions(source: str, *, path: str) -> list[str]:
    """Detect multi-line wall-clock assertions inside Python test functions (MKT-217)."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return []
    module_time_mods: set[str] = {"time"}
    module_clock_funcs: set[str] = set(_BASE_CLOCK_FUNCS)
    for stmt in tree.body:
        _record_clock_imports(stmt, module_time_mods, module_clock_funcs)
    errors: list[str] = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not func.name.startswith("test_"):
            continue
        _walk_timing_stmts(
            func.body,
            set(),
            set(),
            set(module_time_mods),
            set(module_clock_funcs),
            path=path,
            func_name=func.name,
            errors=errors,
        )
    return errors


def _strip_policy_regex_literals(source: str) -> str:
    """Return *source* with only string literals inside BANNED_WORDING_PATTERNS blanked."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    raw_lines = source.splitlines()
    spans: list[tuple[int, int, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "BANNED_WORDING_PATTERNS":
                    for child in ast.walk(node.value):
                        if isinstance(child, ast.Constant) and isinstance(child.value, str):
                            spans.append(
                                (
                                    child.lineno,
                                    child.col_offset,
                                    child.end_lineno or child.lineno,
                                    child.end_col_offset or child.col_offset,
                                )
                            )
    if not spans:
        return source
    byte_lines = [bytearray(ln.encode("utf-8")) for ln in raw_lines]
    for s_line, s_col, e_line, e_col in spans:
        for ln_idx in range(s_line - 1, min(e_line, len(byte_lines))):
            buf = byte_lines[ln_idx]
            lo = s_col if ln_idx == s_line - 1 else 0
            hi = e_col if ln_idx == e_line - 1 else len(buf)
            for pos in range(max(0, lo), min(len(buf), hi)):
                buf[pos] = ord(" ")
    return "\n".join(buf.decode("utf-8") for buf in byte_lines)


def check_python_stubs(diff_text: str, *, path: str) -> list[str]:
    """Detect TODO/FIXME/HACK/XXX or NotImplementedError added in src/markat/."""
    errors: list[str] = []
    for line in added_lines(diff_text):
        for pattern in PYTHON_STUB_PATTERNS:
            if re.search(pattern, line):
                errors.append(f"stub/deferral marker added in {path}: {line.strip()}")
                break
    return errors


class _RustLexState:
    """Mutable cross-line lexer state for Rust comments and string literals."""

    def __init__(self) -> None:
        self.block_comment_depth = 0
        self.in_str = False
        self.raw_hashes: int | None = None
        self.escaped = False

    def is_normal(self) -> bool:
        return (
            self.block_comment_depth == 0
            and not self.in_str
            and self.raw_hashes is None
        )

    def copy(self) -> "_RustLexState":
        dup = _RustLexState()
        dup.block_comment_depth = self.block_comment_depth
        dup.in_str = self.in_str
        dup.raw_hashes = self.raw_hashes
        dup.escaped = self.escaped
        return dup


def _rust_raw_string_start(line: str, idx: int) -> tuple[int, int] | None:
    """Return ``(quote_idx, hash_count)`` if a Rust raw string starts at *idx*."""
    prev_is_ident = idx > 0 and (line[idx - 1].isalnum() or line[idx - 1] == "_")
    if prev_is_ident:
        return None
    length = len(line)
    if line[idx] == "r":
        prefix_end = idx + 1
    elif line[idx] in ("b", "c") and idx + 1 < length and line[idx + 1] == "r":
        prefix_end = idx + 2
    else:
        return None
    h_idx = prefix_end
    while h_idx < length and line[h_idx] == "#":
        h_idx += 1
    if h_idx < length and line[h_idx] == '"':
        return h_idx, h_idx - prefix_end
    return None


def _rust_char_literal_end(line: str, idx: int) -> int | None:
    """Return index right after a Rust char literal starting at *idx*, else ``None``.

    Distinguishes char literals (``'{'``, ``'}'``, ``'\\''``, ``'\\x41'``,
    ``'\\u{1234}'``) from lifetimes and loop labels (``'a``, ``'static``).
    """
    length = len(line)
    if idx + 2 >= length or line[idx] != "'":
        return None
    if line[idx + 1] == "\\":
        esc = line[idx + 2]
        if esc == "u" and idx + 3 < length and line[idx + 3] == "{":
            close_brace = line.find("}", idx + 4)
            if close_brace != -1 and close_brace + 1 < length and line[close_brace + 1] == "'":
                return close_brace + 2
            return None
        if esc == "x" and idx + 5 < length and line[idx + 5] == "'":
            return idx + 6
        if idx + 3 < length and line[idx + 3] == "'":
            return idx + 4
        return None
    if line[idx + 1] != "'" and line[idx + 2] == "'":
        return idx + 3
    return None


def _scan_rust_line(line: str, state: _RustLexState) -> tuple[str, str, str]:
    """Scan a single Rust line updating *state*.

    Returns ``(code_with_strings, code_tokens, comment_text)`` where:
    - *code_with_strings* excludes ``//`` and ``/* ... */`` comments while
      keeping string/raw-string/char literals intact.
    - *code_tokens* excludes comments AND string/raw-string/char literal bodies
      (safe for brace/semicolon/attribute scanning).
    - *comment_text* contains the text inside ``//`` and ``/* ... */`` comments.
    """
    code_with_str: list[str] = []
    code_tokens: list[str] = []
    comments: list[str] = []
    idx = 0
    length = len(line)
    while idx < length:
        ch = line[idx]
        nxt = line[idx + 1] if idx + 1 < length else ""
        if state.block_comment_depth > 0:
            if ch == "/" and nxt == "*":
                state.block_comment_depth += 1
                comments.append("/*")
                idx += 2
                continue
            if ch == "*" and nxt == "/":
                state.block_comment_depth -= 1
                comments.append("*/")
                code_with_str.append(" ")
                code_tokens.append(" ")
                idx += 2
                continue
            comments.append(ch)
            idx += 1
            continue
        if state.raw_hashes is not None:
            hashes = "#" * state.raw_hashes
            if ch == '"' and line[idx + 1 : idx + 1 + state.raw_hashes] == hashes:
                end_tok = line[idx : idx + 1 + state.raw_hashes]
                code_with_str.append(end_tok)
                code_tokens.append('""')
                idx += 1 + state.raw_hashes
                state.raw_hashes = None
                continue
            code_with_str.append(ch)
            idx += 1
            continue
        if state.in_str:
            code_with_str.append(ch)
            if state.escaped:
                state.escaped = False
            elif ch == "\\":
                state.escaped = True
            elif ch == '"':
                state.in_str = False
                code_tokens.append('"')
            idx += 1
            continue
        if ch == "/" and nxt == "/":
            comments.append(line[idx:])
            break
        if ch == "/" and nxt == "*":
            state.block_comment_depth += 1
            comments.append("/*")
            idx += 2
            continue
        raw_start = _rust_raw_string_start(line, idx)
        if raw_start is not None:
            quote_idx, h_count = raw_start
            code_with_str.append(line[idx : quote_idx + 1])
            state.raw_hashes = h_count
            idx = quote_idx + 1
            continue
        if ch == '"':
            state.in_str = True
            code_with_str.append(ch)
            code_tokens.append(ch)
            idx += 1
            continue
        if ch == "'":
            char_end = _rust_char_literal_end(line, idx)
            if char_end is not None:
                code_with_str.append(line[idx:char_end])
                code_tokens.append("''")
                idx = char_end
                continue
            code_with_str.append(ch)
            code_tokens.append(ch)
            idx += 1
            continue
        code_with_str.append(ch)
        code_tokens.append(ch)
        idx += 1
    return "".join(code_with_str), "".join(code_tokens), "".join(comments)


def _strip_rust_line_comment(line: str) -> str:
    """Strip Rust comments from *line* outside string, raw-string, and char literals."""
    code_with_str, _, _ = _scan_rust_line(line, _RustLexState())
    return code_with_str


def _rust_cfg_test_lines(source: str) -> set[int]:
    """Return 1-indexed line numbers lying inside inline ``#[cfg(test)]`` blocks."""
    test_lines: set[int] = set()
    state = _RustLexState()
    pending_cfg_test = False
    brace_depth = 0
    test_brace_depth: int | None = None

    for lineno, raw in enumerate(source.splitlines(), start=1):
        was_normal = state.is_normal()
        if test_brace_depth is not None:
            test_lines.add(lineno)
        _, code_tokens, _ = _scan_rust_line(raw, state)
        if test_brace_depth is None and was_normal:
            if re.search(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]", code_tokens):
                pending_cfg_test = True
                test_lines.add(lineno)

        for ch in code_tokens:
            if ch == "{":
                brace_depth += 1
                if pending_cfg_test and test_brace_depth is None:
                    test_brace_depth = brace_depth
                    pending_cfg_test = False
                    test_lines.add(lineno)
            elif ch == "}":
                if test_brace_depth is not None and brace_depth == test_brace_depth:
                    test_brace_depth = None
                brace_depth = max(0, brace_depth - 1)
            elif ch == ";" and pending_cfg_test and test_brace_depth is None:
                pending_cfg_test = False
                test_lines.add(lineno)
    return test_lines


def _has_substantive_inline_rust_test(diff_text: str, source: str | None) -> bool:
    """True when *diff_text* adds an actual ``#[test]`` fn containing an assertion."""
    added_map = {lineno: line for lineno, line in added_lines_with_lineno(diff_text)}
    if not added_map:
        return False
    if source is None:
        state = _RustLexState()
        added_code_lines = [_scan_rust_line(line, state)[1] for line in added_map.values()]
        joined_code = "\n".join(added_code_lines)
        return bool(
            _RUST_TEST_ATTR_RE.search(joined_code)
            and re.search(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", joined_code)
            and _RUST_ASSERT_MACRO_RE.search(joined_code)
        )
    state = _RustLexState()
    token_lines: list[str] = []
    for raw in source.splitlines():
        _, code_tokens, _ = _scan_rust_line(raw, state)
        token_lines.append(code_tokens)

    idx = 0
    total = len(token_lines)
    while idx < total:
        if not _RUST_TEST_ATTR_RE.search(token_lines[idx]):
            idx += 1
            continue
        attr_lineno = idx + 1
        fn_start = idx
        brace_depth = 0
        saw_open = False
        saw_fn = False
        end_idx = idx
        has_should_panic = bool(re.search(r"#\[\s*should_panic\b", token_lines[idx]))
        prev = idx - 1
        while prev >= 0:
            stripped_prev = token_lines[prev].strip()
            if not stripped_prev or not stripped_prev.startswith("#["):
                break
            attr_lineno = prev + 1
            fn_start = prev
            if re.search(r"#\[\s*should_panic\b", stripped_prev):
                has_should_panic = True
            prev -= 1
        while end_idx < total:
            tline = token_lines[end_idx]
            if re.search(r"#\[\s*should_panic\b", tline):
                has_should_panic = True
            if re.search(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", tline):
                saw_fn = True
            for ch in tline:
                if ch == "{":
                    brace_depth += 1
                    saw_open = True
                elif ch == "}" and saw_open:
                    brace_depth -= 1
                    if brace_depth == 0:
                        break
            if saw_open and brace_depth == 0:
                break
            if not saw_open and saw_fn and ";" in tline:
                break
            end_idx += 1
        end_lineno = min(end_idx + 1, total)
        if saw_fn and saw_open:
            span_lines = range(attr_lineno, end_lineno + 1)
            fn_header_added = any(
                ln in added_map
                and (
                    _RUST_TEST_ATTR_RE.search(token_lines[ln - 1])
                    or re.search(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", token_lines[ln - 1])
                )
                for ln in span_lines
            )
            if fn_header_added:
                body_text = "\n".join(token_lines[fn_start : end_lineno])
                if has_should_panic or _RUST_ASSERT_MACRO_RE.search(body_text):
                    return True
        idx = max(idx + 1, end_idx + 1)
    return False


def check_rust_diff(
    diff_text: str,
    *,
    path: str,
    is_prod: bool,
    source: str | None = None,
) -> list[str]:
    """Enforce Rust parity rules on added lines, ignoring comments and inline ``#[cfg(test)]``."""
    errors: list[str] = []
    cfg_test_lines = _rust_cfg_test_lines(source) if (is_prod and source is not None) else set()
    entry_state_by_lineno: dict[int, _RustLexState] = {}
    if source is not None:
        file_state = _RustLexState()
        for src_lineno, src_line in enumerate(source.splitlines(), start=1):
            entry_state_by_lineno[src_lineno] = file_state.copy()
            _scan_rust_line(src_line, file_state)
    for lineno, line in added_lines_with_lineno(diff_text):
        start_state = (
            entry_state_by_lineno[lineno].copy()
            if lineno in entry_state_by_lineno
            else _RustLexState()
        )
        code_line, _, comment_text = _scan_rust_line(line, start_state)
        if RUST_TEST_SKIP_RE.search(code_line):
            errors.append(f"Rust #[ignore] marker added in {path}: {line.strip()}")
        if not is_benchmark_test_path(path) and matches_rust_timing_assertion(code_line):
            errors.append(f"Rust wall-clock assertion added in {path}: {line.strip()}")
        if is_prod and lineno not in cfg_test_lines:
            if _RUST_STUB_COMMENT_RE.search(comment_text):
                errors.append(f"Rust TODO/FIXME/HACK/XXX added in {path}: {line.strip()}")
            for pattern, label in RUST_PROD_BANNED_PATTERNS:
                if re.search(pattern, code_line):
                    errors.append(f"{label} in {path}: {line.strip()}")
                    break
    return errors


def _is_tautological_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant) and bool(test.value) is True:
        return True
    return False


def _is_not_none_only_assert(node: ast.Assert) -> bool:
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _has_assert_helper_call(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            target = node.func
            name = (
                target.attr
                if isinstance(target, ast.Attribute)
                else target.id
                if isinstance(target, ast.Name)
                else ""
            )
            if name in ASSERT_HELPER_NAMES or name.startswith("assert_"):
                return True
    return False


def _is_broad_except_type(exc_type: ast.expr | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name) and exc_type.id in {"Exception", "BaseException"}:
        return True
    if isinstance(exc_type, ast.Tuple):
        return any(_is_broad_except_type(elt) for elt in exc_type.elts)
    return False


def _is_noop_except_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Pass, ast.Continue)):
        return True
    if isinstance(stmt, ast.Return) and (
        stmt.value is None or isinstance(stmt.value, ast.Constant)
    ):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return True
    if isinstance(stmt, ast.Assign):
        return all(isinstance(t, ast.Name) and t.id == "_" for t in stmt.targets)
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id == "_"
    return False


def _is_swallowed_except(handler: ast.ExceptHandler) -> bool:
    # Bare except:, except Exception:, or except (Exception, ...): with trivial no-op body.
    if not _is_broad_except_type(handler.type) or not handler.body:
        return False
    if isinstance(handler.body[-1], ast.Pass):
        return True
    return all(_is_noop_except_stmt(s) for s in handler.body)


def check_test_file_ast(source: str, *, path: str) -> list[str]:
    """Validate Python test functions via AST for real assertions and no swallowed exceptions."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [f"syntax error parsing test file {path}: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and _is_swallowed_except(node):
            errors.append(
                f"swallowed exception in test {path}:{node.lineno} (bare except or except Exception: pass)"
            )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            asserts = [child for child in ast.walk(node) if isinstance(child, ast.Assert)]
            has_helper = _has_assert_helper_call(node)
            if not asserts and not has_helper:
                errors.append(f"assertionless test function {path}:{node.lineno} ({node.name})")
                continue
            for assertion in asserts:
                if _is_tautological_assert(assertion):
                    errors.append(
                        f"tautological assertion in {path}:{assertion.lineno} ({node.name})"
                    )
            if asserts and not has_helper and all(_is_not_none_only_assert(a) for a in asserts):
                errors.append(
                    f"crash-only 'assert x is not None' test in {path}:{node.lineno} ({node.name})"
                )
    return errors


def _extract_section(body: str, header: str) -> str | None:
    pattern = re.compile(rf"^{re.escape(header)}[^\n]*\n(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
    match = pattern.search(body)
    return match.group(1).strip() if match else None


def fetch_github_issue(repo: str, issue_number: int, token: str) -> dict[str, object]:
    """Fetch a GitHub issue payload via REST API (stdlib only)."""
    url = f"https://api.github.com/repos/{repo}/issues/{issue_number}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "markat-policy-check",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_review_field(section: str, label: str) -> str | None:
    pattern = re.compile(
        rf"^\s*-\s*(?:\*\*)?{re.escape(label)}:(?:\*\*)?\s*(.+?)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(section)
    if not match:
        return None
    return match.group(1).strip().strip("`")


def _extract_adversarial_findings(section: str) -> str | None:
    """Extract single-line or multiline content for '- **Adversarial findings checked:**'."""
    header_re = re.compile(
        r"^([ \t]*)-\s*(?:\*\*)?Adversarial findings checked:(?:\*\*)?[ \t]*(.*)$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = header_re.search(section)
    if not match:
        return None
    header_indent = len(match.group(1).expandtabs(4))
    collected: list[str] = []
    first = match.group(2).strip()
    if first:
        collected.append(first)
    saw_blank = False
    for line in section[match.end() :].splitlines():
        if not line.strip():
            saw_blank = True
            continue
        indent = len(line[: len(line) - len(line.lstrip(" \t"))].expandtabs(4))
        if indent <= header_indent and (saw_blank or line.lstrip().startswith("-")):
            break
        saw_blank = False
        collected.append(line.strip())
    return "\n".join(collected)


def _normalize_audit_text(text: str) -> str:
    cleaned = text.strip().strip("`").strip()
    cleaned = re.sub(r"[.!?,;:]+$", "", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned).lower()


def _is_concrete_audit_item(text: str) -> bool:
    normalized = _normalize_audit_text(text)
    if not normalized or normalized in ADVERSARIAL_BOILERPLATE:
        return False
    if PLACEHOLDER_ANGLE_RE.search(text):
        return False
    return len(normalized.split()) >= 2


def _has_concrete_adversarial_findings(value: str | None) -> bool:
    if value is None:
        return False
    stripped = value.strip()
    if not stripped or PLACEHOLDER_ANGLE_RE.search(stripped):
        return False
    raw_lines = [ln for ln in stripped.splitlines() if ln.strip()]
    sub_bullets = [m.group(1) for ln in raw_lines if (m := SUB_BULLET_RE.match(ln))]
    if sub_bullets:
        return all(_is_concrete_audit_item(item) for item in sub_bullets)
    return _is_concrete_audit_item(" ".join(raw_lines))


def _pr_head_sha() -> str | None:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        return None
    path = Path(event_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pr = payload.get("pull_request")
    if not isinstance(pr, dict):
        return None
    head = pr.get("head")
    if not isinstance(head, dict):
        return None
    sha = head.get("sha")
    return sha.strip() if isinstance(sha, str) and sha.strip() else None


def validate_pr_body(
    body: str,
    *,
    repo: str | None = None,
    token: str | None = None,
    head_sha: str | None = None,
    issue_fetcher: Callable[[str, int, str], dict[str, object]] = fetch_github_issue,
) -> list[str]:
    """Validate AGENTS.md Section-4 PR body schema, ticket link, and live GitHub issue."""
    errors: list[str] = []

    ticket_match = TICKET_RE.search(body)
    if not ticket_match:
        errors.append(
            "PR body is missing its plan-ticket reference: add a line like "
            "'Plan ticket: MKT-xxx' (and a Fixes/link to the tracking issue)"
        )
    ticket_id = ticket_match.group(1).upper() if ticket_match else None

    issue_match = ISSUE_LINK_RE.search(body)
    if not issue_match:
        errors.append(
            "PR body is missing a GitHub issue link (e.g. 'Fixes #123' or 'Refs #123')"
        )
    issue_number = int(issue_match.group(1)) if issue_match else None

    for header in REQUIRED_PR_HEADERS:
        section = _extract_section(body, header)
        if not section:
            errors.append(f"PR body is missing or has empty required section: '{header}'")

    for pattern in PR_PLACEHOLDER_PATTERNS:
        if re.search(pattern, body, re.IGNORECASE):
            errors.append(f"PR body still contains unedited template placeholder matching '{pattern}'")

    checklist = _extract_section(body, "## Governance Checklist")
    if checklist and re.search(r"^\s*-\s*\[\s*\]", checklist, re.MULTILINE):
        errors.append("PR body has unchecked item(s) in '## Governance Checklist'")

    summary = _extract_section(body, "## Change Summary") or ""
    rca = _extract_section(body, "## RCA Proof") or ""
    if re.search(r"Type:[*\s]*bugfix\b", summary, re.IGNORECASE):
        if re.search(r"N/A\s*-\s*not a bugfix", rca, re.IGNORECASE):
            errors.append("bugfix PR cannot mark '## RCA Proof' as 'N/A - not a bugfix'")
        for field in (
            "Reproduction command:",
            "Observed failure before fix:",
            "Executed-form inspection:",
            "Adversarial worst-case probe:",
        ):
            if field.lower() not in rca.lower():
                errors.append(f"bugfix PR is missing required RCA field '{field}'")

    docs_check = _extract_section(body, "## Docs & README Check") or ""
    if docs_check:
        docs_read = _extract_review_field(docs_check, "README & docs read")
        if docs_read is None or docs_read.lower() in REVIEW_FIELD_PLACEHOLDERS:
            errors.append(
                "PR body '## Docs & README Check' must list the exact files read in '- **README & docs read:**'"
            )
        updates_needed = _extract_review_field(docs_check, "Updates needed")
        if updates_needed is None or not re.match(r"^(?:yes|no)\b", updates_needed.strip(), re.IGNORECASE):
            errors.append(
                "PR body '## Docs & README Check' must specify '- **Updates needed:** yes ...' or 'no ...'"
            )
        docs_details = _extract_review_field(docs_check, "Details")
        if docs_details is None or docs_details.lower() in REVIEW_FIELD_PLACEHOLDERS:
            errors.append(
                "PR body '## Docs & README Check' must include concrete '- **Details:**'"
            )

    review = _extract_section(body, "## Phase 5 Review") or ""
    if review:
        reviewer = _extract_review_field(review, "Reviewer")
        if reviewer is None or reviewer.lower() in REVIEW_FIELD_PLACEHOLDERS:
            errors.append(
                "PR body '## Phase 5 Review' must specify a non-placeholder '- **Reviewer:**' value"
            )
        reviewed_sha = _extract_review_field(review, "Reviewed SHA")
        if reviewed_sha is None or not HEX_SHA_RE.match(reviewed_sha):
            errors.append(
                "PR body '## Phase 5 Review' must specify a valid 7-40 hex '- **Reviewed SHA:**'"
            )
        elif head_sha and not head_sha.lower().startswith(reviewed_sha.lower()):
            errors.append(
                f"PR body '## Phase 5 Review' Reviewed SHA '{reviewed_sha}' does not match PR head SHA '{head_sha}'"
            )
        verdict = _extract_review_field(review, "Verdict")
        if verdict is None or verdict.lower() != "approve":
            errors.append(
                "PR body '## Phase 5 Review' must record '- **Verdict:** approve'"
            )
        prompt_path_val = _extract_review_field(review, "Review prompt path")
        if prompt_path_val != REVIEW_PROMPT_PATH:
            errors.append(
                f"PR body '## Phase 5 Review' must specify '- **Review prompt path:** {REVIEW_PROMPT_PATH}'"
            )
        prompt_sha_val = _extract_review_field(review, "Review prompt SHA-256")
        prompt_file = ROOT / REVIEW_PROMPT_PATH
        if prompt_sha_val is None or not SHA256_HEX_RE.match(prompt_sha_val):
            errors.append(
                "PR body '## Phase 5 Review' must specify a valid 64-hex '- **Review prompt SHA-256:**'"
            )
        elif prompt_file.is_file():
            expected_sha = hashlib.sha256(
                prompt_file.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            if prompt_sha_val.lower() != expected_sha.lower():
                errors.append(
                    f"PR body '## Phase 5 Review' Review prompt SHA-256 '{prompt_sha_val}' "
                    f"does not match {REVIEW_PROMPT_PATH} ('{expected_sha}')"
                )
        resolved_val = _extract_review_field(review, "All comments & nits resolved")
        if resolved_val is None or not ALL_COMMENTS_RESOLVED_RE.match(resolved_val.strip()):
            errors.append(
                "PR body '## Phase 5 Review' must confirm '- **All comments & nits resolved:** yes (0 open)'"
            )
        adversarial = _extract_adversarial_findings(review)
        if not _has_concrete_adversarial_findings(adversarial):
            errors.append(
                "PR body '## Phase 5 Review' must include concrete '- **Adversarial findings checked:**' "
                "audit items (rejects missing, empty, placeholder, or boilerplate values)"
            )
        comments = _extract_review_field(review, "Review comments")
        if comments is None or comments.lower() in REVIEW_FIELD_PLACEHOLDERS:
            errors.append(
                "PR body '## Phase 5 Review' must include concrete '- **Review comments:**' findings"
            )

    errors.extend(check_banned_wording(body, context="PR body"))

    # Live GitHub API issue verification when running in CI with token + repo.
    if issue_number is not None:
        if repo and token:
            try:
                payload = issue_fetcher(repo, issue_number, token)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                errors.append(
                    f"failed to verify linked GitHub issue #{issue_number} via API: {exc}"
                )
            else:
                if "pull_request" in payload:
                    errors.append(
                        f"linked reference #{issue_number} is a pull request, not a GitHub issue"
                    )
                title = str(payload.get("title") or "")
                issue_body = str(payload.get("body") or "")
                if ticket_id and ticket_id not in f"{title}\n{issue_body}".upper():
                    errors.append(
                        f"linked GitHub issue #{issue_number} ('{title}') does not reference {ticket_id}"
                    )
        elif os.environ.get("GITHUB_ACTIONS") == "true":
            errors.append(
                f"live GitHub issue verification for #{issue_number} requires "
                "GITHUB_TOKEN and GITHUB_REPOSITORY in CI"
            )
        else:
            print(
                f"WARNING: skipping live GitHub issue verification for #{issue_number} "
                "(GITHUB_TOKEN or GITHUB_REPOSITORY not set)",
                file=sys.stderr,
            )

    return errors


def _read_head_text(head: str, rel_path: str) -> str | None:
    """Read *rel_path* from the working tree when *head* is ``HEAD``, else ``git show``."""
    if head == "HEAD":
        file_path = ROOT / rel_path
        return file_path.read_text(encoding="utf-8") if file_path.is_file() else None
    proc = _git("show", f"{head}:{rel_path}", check=False)
    if proc.returncode == 0:
        return proc.stdout
    return None


def _diff(base: str, head: str, paths: list[str]) -> str:
    return _git("diff", "--unified=0", base, head, "--", *paths).stdout


def pr_body() -> str | None:
    """Return the PR body when running in a pull-request context, else None."""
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


def pr_title() -> str | None:
    event = os.environ.get("GITHUB_EVENT_PATH")
    if not event:
        return None
    try:
        payload = json.loads(Path(event).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (payload.get("pull_request") or {}).get("title") or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce the repository merge policy.")
    parser.add_argument("--base-ref", default="origin/main", help="Base ref to compare against")
    parser.add_argument("--head-ref", default="HEAD", help="Head ref to check")
    parser.add_argument(
        "--allow-no-base",
        action="store_true",
        help="Allow running without a resolvable base ref (fails closed by default)",
    )
    args = parser.parse_args(argv)

    errors: list[str] = []
    notes: list[str] = []
    head = args.head_ref
    base = resolve_base(args.base_ref, head)

    if base is None and not args.allow_no_base:
        errors.append(
            f"unable to resolve base ref '{args.base_ref}' (pass --allow-no-base to bypass)"
        )

    current_text = _read_head_text(head, "pyproject.toml")
    if current_text is None:
        errors.append(f"unable to read pyproject.toml at ref '{head}'")
        floor, branch = None, False
    else:
        floor, branch = parse_coverage_settings(current_text)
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

        changed = [
            path
            for path in _git("diff", "--name-only", base, head).stdout.splitlines()
            if path
        ]

        # Forbidden local planning / scratch state.
        errors.extend(check_forbidden_paths(changed))

        # Python skip/xfail markers.
        skip_diff = _diff(base, head, ["tests", "src"])
        for line in added_lines(skip_diff):
            if not is_ignorable(line) and matches_skip(line):
                errors.append(f"skip/xfail marker added: {line.strip()}")

        # Python timing assertions, suppressions, stubs, and AST test integrity.
        for path in changed:
            if path.startswith("tests/") and path.endswith(".py"):
                path_diff = _diff(base, head, [path])
                if not is_benchmark_test_path(path):
                    for line in added_lines(path_diff):
                        if not is_ignorable(line) and matches_timing_assertion(line):
                            errors.append(
                                f"wall-clock assertion added in {path}: {line.strip()}"
                            )
                errors.extend(check_python_suppressions(path_diff, path=path))
                source = _read_head_text(head, path)
                if source is not None:
                    added_linenos = {ln for ln, _ in added_lines_with_lineno(path_diff)}
                    errors.extend(
                        check_python_warnings_filters(
                            source, path=path, added_linenos=added_linenos
                        )
                    )
                    errors.extend(check_test_file_ast(source, path=path))
                    if not is_benchmark_test_path(path):
                        errors.extend(
                            check_python_multiline_timing_assertions(source, path=path)
                        )
            elif path.startswith("src/markat/") and path.endswith(".py"):
                path_diff = _diff(base, head, [path])
                errors.extend(check_python_suppressions(path_diff, path=path))
                errors.extend(check_python_stubs(path_diff, path=path))
                source = _read_head_text(head, path)
                if source is not None:
                    added_linenos = {ln for ln, _ in added_lines_with_lineno(path_diff)}
                    errors.extend(
                        check_python_warnings_filters(
                            source, path=path, added_linenos=added_linenos
                        )
                    )
            elif path.startswith("crates/") and path.endswith(".rs"):
                path_diff = _diff(base, head, [path])
                is_prod_rs = "/src/" in path.replace("\\", "/")
                rs_source = _read_head_text(head, path)
                errors.extend(
                    check_rust_diff(path_diff, path=path, is_prod=is_prod_rs, source=rs_source)
                )

        # Workflow bypass patterns and guarded rust-ci/wheels step invariant.
        workflow_diff = _diff(base, head, [".github/workflows"])
        for line in added_lines(workflow_diff):
            if is_ignorable(line):
                continue
            for pattern in WORKFLOW_BYPASS_PATTERNS:
                if re.search(pattern, line, re.IGNORECASE):
                    errors.append(f"workflow bypass added: {line.strip()}")
                    break
        ci_text = _read_head_text(head, ".github/workflows/ci.yml")
        if ci_text is None:
            errors.append(f"unable to read .github/workflows/ci.yml at ref '{head}'")
        else:
            errors.extend(check_ci_step_guards(ci_text))

        # Banned wording / AI attribution scan on added diff lines, including
        # scripts/policy_check.py outside its BANNED_WORDING_PATTERNS literals.
        wording_paths = [p for p in changed if p != "scripts/policy_check.py"]
        if wording_paths:
            wording_diff = _diff(base, head, wording_paths)
            added_text = "\n".join(added_lines(wording_diff))
            errors.extend(check_banned_wording(added_text, context="diff"))
        if "scripts/policy_check.py" in changed:
            pc_text = _read_head_text(head, "scripts/policy_check.py")
            if pc_text is not None:
                stripped_lines = _strip_policy_regex_literals(pc_text).splitlines()
                pc_added = [
                    stripped_lines[lineno - 1]
                    if 1 <= lineno <= len(stripped_lines)
                    else line
                    for lineno, line in added_lines_with_lineno(
                        _diff(base, head, ["scripts/policy_check.py"])
                    )
                ]
                if pc_added:
                    errors.extend(
                        check_banned_wording(
                            "\n".join(pc_added), context="scripts/policy_check.py"
                        )
                    )

        # Banned wording / AI trailers in commit messages.
        log_proc = _git("log", "--format=%B", f"{base}..{head}", check=False)
        if log_proc.returncode == 0 and log_proc.stdout.strip():
            errors.extend(check_banned_wording(log_proc.stdout, context="commit messages"))

        # CHANGELOG discipline.
        changelog = changelog_error(changed)
        if changelog is not None:
            errors.append(changelog)
        else:
            note_paths = release_note_paths(changed)
            if CHANGELOG_PATH in changed:
                cl_diff = _diff(base, head, [CHANGELOG_PATH])
                if cl_diff.strip() and not any(
                    line.lstrip().startswith(("-", "*")) for line in added_lines(cl_diff)
                ):
                    errors.append(
                        "CHANGELOG.md diff contains no added bullet entry under [Unreleased]"
                    )
            if note_paths:
                rn_diff = _diff(base, head, note_paths)
                rn_added = list(added_lines(rn_diff))
                if (rn_added or CHANGELOG_PATH not in changed) and not any(
                    line.lstrip().startswith(("-", "*")) for line in rn_added
                ):
                    errors.append(
                        "release-notes/*.md diff contains no added bullet entry"
                    )

        # Non-test diff guideline note.
        non_test_paths = [
            path
            for path in changed
            if not path.startswith("tests/")
            and not path.endswith("test")
            and not path.endswith("_test.py")
            and not path.endswith("test.py")
            and "/tests/" not in path.replace("\\", "/")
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

        # Executable Python source changes require a test change.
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
            py_tests_substantive = any(
                path.startswith("tests/")
                and path.endswith(".py")
                and any(
                    not is_ignorable(line)
                    for line in added_lines(_diff(base, head, [path]))
                )
                for path in changed
            )
            if not py_tests_substantive:
                joined = ", ".join(executable_sources)
                errors.append(f"executable source changes without a test change: {joined}")

        # Executable Rust source changes require a Rust test change (matching language).
        rust_sources = [
            path
            for path in changed
            if path.startswith("crates/")
            and "/src/" in path.replace("\\", "/")
            and path.endswith(".rs")
        ]
        executable_rust: list[str] = []
        for path in rust_sources:
            path_diff = _diff(base, head, [path])
            if any(not is_rust_ignorable(line) for line in changed_lines(path_diff)):
                executable_rust.append(path)

        if executable_rust:
            rust_tests_changed = any(
                path.startswith("crates/")
                and "/tests/" in path.replace("\\", "/")
                and path.endswith(".rs")
                and any(
                    not is_rust_ignorable(line)
                    for line in added_lines(_diff(base, head, [path]))
                )
                for path in changed
            )
            inline_rust_tests = any(
                _has_substantive_inline_rust_test(
                    _diff(base, head, [path]),
                    _read_head_text(head, path),
                )
                for path in executable_rust
            )
            if not rust_tests_changed and not inline_rust_tests:
                joined = ", ".join(executable_rust)
                errors.append(f"executable Rust changes without a Rust test change: {joined}")

        # Changes to examples/ or docs/examples/ must update README.md in the same PR.
        examples_changed = any(
            path.startswith("examples/") or path.startswith("docs/examples/")
            for path in changed
        )
        if examples_changed and "README.md" not in changed:
            errors.append(
                "changes under examples/ or docs/examples/ must update README.md in the same PR"
            )

        # Mandatory Release Model Registry Gate (AGENTS.md Sections 1, 5, 6).
        errors.extend(check_release_registry_gate(base, head, changed, ROOT))

    print(f"policy: base={base or 'none'} head={head}")
    print(f"policy: floor={floor if floor is not None else 'missing'} branch={branch}")

    title = pr_title()
    if title:
        errors.extend(check_banned_wording(title, context="PR title"))

    body = pr_body()
    if body is not None:
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        repo = os.environ.get("GITHUB_REPOSITORY")
        errors.extend(validate_pr_body(body, repo=repo, token=token, head_sha=_pr_head_sha()))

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
