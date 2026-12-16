#!/usr/bin/env python3
"""Mechanical HALT guard for governance, scope, and numerical-threshold PRs.

This script enforces AGENTS.md Section 0 (HALT 0.1, 0.2, 0.7) mechanically in
CI so normal feature/bugfix PRs can merge autonomously when all CI gates pass,
while any PR that touches governance files, weakens/alters numerical tolerance
constants, or exceeds the 10-file scope limit is strictly blocked until the
designated maintainer (@athrva98) submits an APPROVED review bound to the exact
current PR head SHA.

Trust boundary: CI executes this script from the BASE ref checkout
(``.base-check``), never from the PR head, so a PR cannot weaken its own guard.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable

DEFAULT_APPROVER = "athrva98"
MAX_AUTONOMOUS_FILES = 10

# Protected governance and gate-definition paths (AGENTS.md HALT 0.1).
# Patterns ending in "/" match directory prefixes; patterns containing "*"
# match repo-relative POSIX paths via glob-style regex; all others are exact.
PROTECTED_PATH_PATTERNS = (
    "AGENTS.md",
    ".github/",
    "scripts/policy_check.py",
    "scripts/governance_guard.py",
    "scripts/preflight.py",
    "scripts/gpu_scope.py",
    "scripts/parse_gpu_proof.py",
    "pyproject.toml",
    "coverage_baseline.json",
    "Cargo.toml",
    "crates/*/Cargo.toml",
)

# Files excluded from the HALT 0.7 10-file scope count (mandatory bookkeeping
# and generated lockfiles).
SCOPE_COUNT_EXEMPT = (
    "CHANGELOG.md",
    "Cargo.lock",
    "crates/markat-egraph/Cargo.lock",
)

# Numerical tolerance / error-bound identifiers (AGENTS.md HALT 0.2).
# Any added or removed non-comment line in src/ or tests/ that assigns or
# compares one of these identifiers requires explicit human review on head.sha.
NUMERICAL_THRESHOLD_RE = re.compile(
    r"\b("
    r"rtol|atol|"
    r"sqnr(?:_min|_floor|_db|_threshold)?|"
    r"min_sqnr|sqnr_floor|"
    r"cosine(?:_min|_floor|_sim(?:ilarity)?_min|_threshold)?|"
    r"min_cosine|"
    r"rel_l2(?:_max|_bound|_threshold)?|"
    r"max_rel_l2|"
    r"fail_under"
    r")\b\s*(=|<=|>=|<|>|:)",
    re.IGNORECASE,
)


def _normalize_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def is_protected_path(path: str) -> bool:
    """True when *path* is a governance/policy/config file (HALT 0.1)."""
    normalized = _normalize_path(path)
    for pattern in PROTECTED_PATH_PATTERNS:
        if pattern.endswith("/"):
            if normalized.startswith(pattern):
                return True
        elif "*" in pattern:
            regex = "^" + re.escape(pattern).replace(r"\*", "[^/]+") + "$"
            if re.match(regex, normalized):
                return True
        elif normalized == pattern:
            return True
    return False


def protected_paths(paths: Iterable[str]) -> list[str]:
    """Return the protected subset of *paths* in input order."""
    return [path for path in paths if is_protected_path(path)]


def scoped_file_count(paths: Iterable[str]) -> int:
    """Count changed files subject to the HALT 0.7 scope limit."""
    exempt = set(SCOPE_COUNT_EXEMPT)
    return sum(1 for path in paths if _normalize_path(path) not in exempt)


def _is_comment_line(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("#")
        or stripped.startswith("//")
        or stripped.startswith("/*")
        or stripped.startswith("*")
    )


def find_numerical_threshold_changes(diff_text: str) -> list[str]:
    """Return diff lines in src/ or tests/ that modify numerical thresholds."""
    hits: list[str] = []
    current_file: str | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_file = _normalize_path(raw[6:])
            continue
        if raw.startswith(("+++ ", "--- ", "@@ ")):
            continue
        if current_file is None:
            continue
        if not (
            current_file.startswith("src/")
            or current_file.startswith("tests/")
            or current_file.startswith("crates/")
        ):
            continue
        if raw.startswith(("+", "-")):
            content = raw[1:]
            if _is_comment_line(content):
                continue
            if NUMERICAL_THRESHOLD_RE.search(content):
                hits.append(f"{current_file}: {raw}")
    return hits


def has_valid_human_approval(
    reviews: list[dict[str, object]],
    *,
    expected_sha: str,
    approver: str = DEFAULT_APPROVER,
) -> bool:
    """True iff *approver* has an active APPROVED review on *expected_sha*.

    Reviews are evaluated in order (GitHub API returns them chronologically).
    Only reviews matching ``commit_id == expected_sha`` count; a subsequent
    ``CHANGES_REQUESTED`` or ``DISMISSED`` review on the same SHA revokes an
    earlier approval.
    """
    if not expected_sha or not approver:
        return False
    target = approver.lower()
    latest_state: str | None = None
    for review in reviews:
        user = review.get("user")
        if not isinstance(user, dict):
            continue
        login = user.get("login")
        if not isinstance(login, str) or login.lower() != target:
            continue
        commit_id = review.get("commit_id")
        if commit_id != expected_sha:
            continue
        state = review.get("state")
        if isinstance(state, str) and state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            latest_state = state
    return latest_state == "APPROVED"


def evaluate_guard(
    changed_files: list[str],
    *,
    diff_text: str = "",
    reviews: list[dict[str, object]] | None = None,
    expected_sha: str = "",
    approver: str = DEFAULT_APPROVER,
    max_files: int = MAX_AUTONOMOUS_FILES,
) -> tuple[bool, list[str]]:
    """Evaluate all HALT triggers and return ``(passed, messages)``."""
    triggers: list[str] = []

    gov_hits = protected_paths(changed_files)
    if gov_hits:
        triggers.append(
            "HALT 0.1 (governance/config files modified): " + ", ".join(gov_hits)
        )

    count = scoped_file_count(changed_files)
    if count > max_files:
        triggers.append(
            f"HALT 0.7 (scope limit exceeded: {count} files changed, max {max_files} without human approval)"
        )

    num_hits = find_numerical_threshold_changes(diff_text)
    if num_hits:
        preview = "; ".join(num_hits[:5])
        suffix = f" (+{len(num_hits) - 5} more)" if len(num_hits) > 5 else ""
        triggers.append(
            f"HALT 0.2 (numerical threshold/tolerance modified): {preview}{suffix}"
        )

    if not triggers:
        return True, ["governance-guard: no HALT triggers detected; autonomous merge permitted"]

    if has_valid_human_approval(reviews or [], expected_sha=expected_sha, approver=approver):
        return True, [
            f"governance-guard: HALT triggers present but verified APPROVED by @{approver} on {expected_sha[:12]}",
            *triggers,
        ]

    messages = [
        f"FAIL: governance-guard blocked PR — explicit @{approver} APPROVED review required on exact head SHA {expected_sha or '<missing>'}",
        *triggers,
    ]
    return False, messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce HALT 0.1/0.2/0.7 human-approval gates mechanically."
    )
    parser.add_argument(
        "--files",
        required=True,
        help="Path to file containing one changed repo-relative path per line.",
    )
    parser.add_argument(
        "--diff-file",
        default=None,
        help="Optional path to unified diff file for HALT 0.2 numerical threshold scanning.",
    )
    parser.add_argument(
        "--reviews-json",
        default=None,
        help="Optional path to JSON array from GitHub pulls/{n}/reviews API.",
    )
    parser.add_argument(
        "--expected-sha",
        default="",
        help="Exact PR head commit SHA that human approval must bind to.",
    )
    parser.add_argument(
        "--approver",
        default=DEFAULT_APPROVER,
        help=f"GitHub login authorized to approve HALT-gated PRs (default: {DEFAULT_APPROVER}).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=MAX_AUTONOMOUS_FILES,
        help=f"Max non-exempt changed files allowed without human approval (default: {MAX_AUTONOMOUS_FILES}).",
    )
    args = parser.parse_args(argv)

    files_text = Path(args.files).read_text(encoding="utf-8")
    changed_files = [line.strip() for line in files_text.splitlines() if line.strip()]

    diff_text = ""
    if args.diff_file is not None:
        diff_text = Path(args.diff_file).read_text(encoding="utf-8", errors="replace")

    reviews: list[dict[str, object]] = []
    if args.reviews_json is not None:
        try:
            loaded = json.loads(Path(args.reviews_json).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"FAIL: could not parse reviews JSON: {exc}")
            return 1
        if not isinstance(loaded, list):
            print("FAIL: reviews JSON must be a JSON array")
            return 1
        reviews = loaded

    passed, messages = evaluate_guard(
        changed_files,
        diff_text=diff_text,
        reviews=reviews,
        expected_sha=args.expected_sha,
        approver=args.approver,
        max_files=args.max_files,
    )
    for line in messages:
        print(line)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
