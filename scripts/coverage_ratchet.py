#!/usr/bin/env python3
"""Monotonic coverage ratchet for Python (branch) and Rust (line + region).

Enforces two simultaneous invariants (AGENTS.md Phase 4 & Section 5):
1. Hard floor: Python total branch coverage, Rust total line coverage, and
   Rust total region coverage must each be >= 95.0%.
2. Monotonic ratchet: none of the three metrics may drop below the baseline
   recorded in ``coverage_baseline.json`` on the base ref (``origin/main``).

Trust boundary: CI executes this script and reads ``coverage_baseline.json``
from the base ref checkout (``.base-check``), so a PR cannot lower its own
baseline.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HARD_FLOOR = 95.0


def parse_python_coverage_xml(path: Path) -> float:
    """Compute combined line+branch coverage percentage from coverage.xml.

    Matches coverage.py's ``branch = true`` total percentage:
    ``100 * (lines_covered + branches_covered) / (lines_valid + branches_valid)``.
    """
    root = ET.parse(path).getroot()
    lines_valid = int(root.attrib["lines-valid"])
    lines_covered = int(root.attrib["lines-covered"])
    branches_valid = int(root.attrib["branches-valid"])
    branches_covered = int(root.attrib["branches-covered"])
    total = lines_valid + branches_valid
    if total <= 0:
        raise ValueError("coverage.xml reports zero measurable lines/branches")
    return round(100.0 * (lines_covered + branches_covered) / total, 2)


def parse_rust_llvm_cov_json(path: Path) -> tuple[float, float]:
    """Return ``(line_percent, region_percent)`` from ``cargo llvm-cov --json``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    totals = payload["data"][0]["totals"]
    line_pct = round(float(totals["lines"]["percent"]), 2)
    region_pct = round(float(totals["regions"]["percent"]), 2)
    return line_pct, region_pct


def load_baseline(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("coverage_baseline.json must be a JSON object")
    required = ("python_branch_coverage", "rust_line_coverage", "rust_region_coverage")
    baseline: dict[str, float] = {}
    for key in required:
        if key not in data:
            raise ValueError(f"coverage_baseline.json missing required key '{key}'")
        baseline[key] = float(data[key])
    return baseline


def check_ratchet(
    baseline: dict[str, float],
    *,
    python_cov: float,
    rust_line_cov: float,
    rust_region_cov: float,
    hard_floor: float = HARD_FLOOR,
) -> list[str]:
    """Return a list of violation messages (empty when all checks pass)."""
    errors: list[str] = []
    checks = (
        ("Python branch coverage", python_cov, baseline["python_branch_coverage"]),
        ("Rust line coverage", rust_line_cov, baseline["rust_line_coverage"]),
        ("Rust region coverage", rust_region_cov, baseline["rust_region_coverage"]),
    )
    for label, measured, base_val in checks:
        required = max(hard_floor, base_val)
        if measured < required:
            errors.append(
                f"{label} {measured:.2f}% is below required {required:.2f}% "
                f"(hard floor {hard_floor:.2f}%, origin/main baseline {base_val:.2f}%)"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce monotonic Python + Rust coverage ratchet.")
    parser.add_argument("--baseline", required=True, help="Path to base-ref coverage_baseline.json")
    parser.add_argument("--python-xml", required=True, help="Path to Python coverage.xml")
    parser.add_argument("--rust-json", required=True, help="Path to cargo llvm-cov --json output")
    args = parser.parse_args(argv)

    try:
        baseline = load_baseline(Path(args.baseline))
        python_cov = parse_python_coverage_xml(Path(args.python_xml))
        rust_line_cov, rust_region_cov = parse_rust_llvm_cov_json(Path(args.rust_json))
    except (OSError, ValueError, KeyError, IndexError, ET.ParseError) as exc:
        print(f"FAIL: could not parse coverage inputs: {exc}")
        return 1

    print(
        f"coverage-ratchet: python={python_cov:.2f}% (base={baseline['python_branch_coverage']:.2f}%), "
        f"rust_lines={rust_line_cov:.2f}% (base={baseline['rust_line_coverage']:.2f}%), "
        f"rust_regions={rust_region_cov:.2f}% (base={baseline['rust_region_coverage']:.2f}%)"
    )

    errors = check_ratchet(
        baseline,
        python_cov=python_cov,
        rust_line_cov=rust_line_cov,
        rust_region_cov=rust_region_cov,
    )
    if errors:
        for err in errors:
            print(f"FAIL: {err}")
        return 1
    print("coverage-ratchet: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
