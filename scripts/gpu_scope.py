#!/usr/bin/env python3
"""Single source of truth for the GPU-affecting path scope (MKT-1400).

Both CI jobs that gate GPU-affecting changes use this module to decide
scope from a PR's changed-file list:

- ``gpu-proof-check`` imports it from the BASE ref checkout (the proof
  parser trust boundary: a PR cannot shrink its own scope), and
- ``graph-pin-check`` likewise imports it from the BASE ref checkout
  for the scope decision (the verify tool itself still executes from
  the PR head checkout on the GitHub-hosted runner -- normal CI trust
  model for execution, base-ref trust for the decision).

A pattern ending in ``/`` is a directory prefix; any other pattern is an
exact path. The list is the original MKT-1396 scope plus, deliberately:

- ``scripts/gpu_scope.py`` -- this file defines the scope, so editing it
  must itself require a GPU proof (otherwise a PR could remove paths
  from the list and skip both gates).
- ``scripts/capture_model_goldens.py`` / ``scripts/verify_model_goldens.py``
  -- the golden capture/verify tooling is gate machinery; weakening it
  must not land without the same evidence as weakening a production path.
- ``tests/goldens/`` -- a golden update is by definition an intentional
  production-graph change (see docs/gpu-proof.md), so it requires both
  the GPU proof and the CPU graph-pin verification.

Standard library only: ``gpu-proof-check`` runs this before any PR-head
code is trusted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

GPU_AFFECTING_PATTERNS = (
    "src/markat/egraph/",
    "src/markat/quantization/",
    "src/markat/robotics/loop_hoister.py",
    "src/markat/exporter/",
    "src/markat/structure/",
    "src/markat/calibration/",
    "src/markat/simplifier.py",
    "scripts/real_model_gate.py",
    "scripts/parse_gpu_proof.py",
    "scripts/gpu_scope.py",
    "scripts/capture_model_goldens.py",
    "scripts/verify_model_goldens.py",
    "tests/goldens/",
    ".github/workflows/ci.yml",
)


# Paths requiring a manual SHA-bound GPU proof (MKT-1418).
# Compiler paths remain gated automatically by `graph-pin-check` in CI; only
# golden updates (actual production-graph changes) or edits to the GPU proof
# gate scripts themselves require a fresh manual GPU proof.
GPU_PROOF_PATTERNS = (
    "tests/goldens/",
    "scripts/real_model_gate.py",
    "scripts/parse_gpu_proof.py",
    "scripts/gpu_scope.py",
)


def _matches_any(path: str, patterns: tuple[str, ...]) -> bool:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    for pattern in patterns:
        if pattern.endswith("/"):
            if normalized.startswith(pattern):
                return True
        elif normalized == pattern:
            return True
    return False


def is_gpu_affecting_path(path: str) -> bool:
    """True when *path* (repo-relative, forward slashes) is GPU-affecting."""
    return _matches_any(path, GPU_AFFECTING_PATTERNS)


def is_gpu_proof_path(path: str) -> bool:
    """True when *path* requires a fresh manual GPU proof (MKT-1418)."""
    return _matches_any(path, GPU_PROOF_PATTERNS)


def gpu_affecting_paths(paths) -> list[str]:
    """The GPU-affecting subset of *paths*, in input order."""
    return [path for path in paths if is_gpu_affecting_path(path)]


def gpu_proof_paths(paths) -> list[str]:
    """The manual-GPU-proof subset of *paths*, in input order."""
    return [path for path in paths if is_gpu_proof_path(path)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decide GPU scope from a changed-files list (MKT-1400 / MKT-1418)."
    )
    parser.add_argument(
        "--files",
        default=None,
        help="file with one changed path per line (default: stdin)",
    )
    parser.add_argument(
        "--mode",
        choices=("graph-pin", "proof"),
        default="graph-pin",
        help="graph-pin (all compiler/golden paths) or proof (golden updates and gate scripts only)",
    )
    args = parser.parse_args(argv)
    if args.files is not None:
        text = Path(args.files).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    paths = [line.strip() for line in text.splitlines() if line.strip()]
    hits = gpu_proof_paths(paths) if args.mode == "proof" else gpu_affecting_paths(paths)
    for path in hits:
        print(f"gpu-affecting: {path}")
    print(f"gpu_affecting={'true' if hits else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
