# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Determine which CI jobs (test, cargo, wheels) are needed for a PR's changed files."""

from __future__ import annotations

import argparse
from pathlib import Path

DOC_ONLY_PREFIXES = ("docs/", "release-notes/")
DOC_ONLY_FILES = frozenset(
    {
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        ".readthedocs.yaml",
        "AGENTS.md",
        ".github/CODEOWNERS",
        ".github/workflows/release-notes.yml",
        "LICENSE",
        "NOTICE",
    }
)
CARGO_TRIGGER_FILES = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        ".github/workflows/ci.yml",
        "scripts/ci_scope.py",
    }
)
WHEELS_TRIGGER_FILES = frozenset(
    {
        "pyproject.toml",
        "Cargo.toml",
        "Cargo.lock",
        ".github/workflows/ci.yml",
        "scripts/ci_scope.py",
        "tests/test_egraph_version.py",
        "tests/test_egraph_algebra.py",
        "tests/test_rules_guards.py",
        "tests/test_optimization_corpus.py",
    }
)


def compute_ci_scope(changed_files: list[str]) -> dict[str, bool]:
    """Return ``{"run_test": bool, "run_cargo": bool, "run_wheels": bool}``."""
    norm = [p.replace("\\", "/").strip() for p in changed_files if p.strip()]
    if not norm:
        return {"run_test": False, "run_cargo": False, "run_wheels": False}

    run_test = any(
        not p.startswith(DOC_ONLY_PREFIXES) and p not in DOC_ONLY_FILES
        for p in norm
    )
    run_cargo = any(
        p.startswith("crates/") or p in CARGO_TRIGGER_FILES
        for p in norm
    )
    run_wheels = any(
        p.startswith("crates/")
        or p.startswith("src/markat/")
        or p.startswith("tests/corpus/")
        or p.startswith("tests/test_egraph_rs_")
        or p in WHEELS_TRIGGER_FILES
        for p in norm
    )
    return {
        "run_test": run_test,
        "run_cargo": run_cargo,
        "run_wheels": run_wheels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, required=True, help="File listing changed paths.")
    args = parser.parse_args(argv)
    lines = args.files.read_text(encoding="utf-8").splitlines()
    scope = compute_ci_scope(lines)
    for key, val in scope.items():
        print(f"{key}={'true' if val else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
