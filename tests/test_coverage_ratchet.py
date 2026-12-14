"""Behavioral tests for scripts/coverage_ratchet.py (MKT-1413)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_coverage_ratchet", ROOT / "scripts" / "coverage_ratchet.py"
)
assert _SPEC is not None and _SPEC.loader is not None
ratchet = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ratchet
_SPEC.loader.exec_module(ratchet)


def _write_inputs(
    tmp_path: Path,
    *,
    base_py: float = 98.3,
    base_rs_line: float = 95.0,
    base_rs_region: float = 95.0,
    py_lines_valid: int = 1000,
    py_lines_cov: int = 990,
    py_br_valid: int = 1000,
    py_br_cov: int = 980,
    rs_line: float = 95.5,
    rs_region: float = 95.2,
) -> tuple[Path, Path, Path]:
    baseline = tmp_path / "coverage_baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "python_branch_coverage": base_py,
                "rust_line_coverage": base_rs_line,
                "rust_region_coverage": base_rs_region,
            }
        ),
        encoding="utf-8",
    )
    py_xml = tmp_path / "coverage.xml"
    py_xml.write_text(
        f'<coverage lines-valid="{py_lines_valid}" lines-covered="{py_lines_cov}" '
        f'branches-valid="{py_br_valid}" branches-covered="{py_br_cov}"/>',
        encoding="utf-8",
    )
    rs_json = tmp_path / "rust-cov.json"
    rs_json.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "totals": {
                            "lines": {"percent": rs_line},
                            "regions": {"percent": rs_region},
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return baseline, py_xml, rs_json


def test_ratchet_passes_when_all_metrics_meet_floor_and_baseline(tmp_path: Path) -> None:
    baseline, py_xml, rs_json = _write_inputs(tmp_path)
    assert (
        ratchet.main(
            [
                "--baseline",
                str(baseline),
                "--python-xml",
                str(py_xml),
                "--rust-json",
                str(rs_json),
            ]
        )
        == 0
    )


def test_ratchet_fails_when_python_drops_below_main_baseline_even_above_95(tmp_path: Path) -> None:
    # 97.0% is above 95.0% hard floor, but below 98.3% origin/main baseline.
    baseline, py_xml, rs_json = _write_inputs(
        tmp_path, py_lines_cov=970, py_br_cov=970
    )
    assert (
        ratchet.main(
            [
                "--baseline",
                str(baseline),
                "--python-xml",
                str(py_xml),
                "--rust-json",
                str(rs_json),
            ]
        )
        == 1
    )


def test_ratchet_fails_when_rust_is_below_95_even_if_baseline_lower(tmp_path: Path) -> None:
    baseline, py_xml, rs_json = _write_inputs(
        tmp_path, base_rs_line=70.0, base_rs_region=70.0, rs_line=94.9, rs_region=95.0
    )
    assert (
        ratchet.main(
            [
                "--baseline",
                str(baseline),
                "--python-xml",
                str(py_xml),
                "--rust-json",
                str(rs_json),
            ]
        )
        == 1
    )


def test_ratchet_fails_closed_on_malformed_or_missing_inputs(tmp_path: Path) -> None:
    baseline, py_xml, rs_json = _write_inputs(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{invalid", encoding="utf-8")
    assert (
        ratchet.main(
            [
                "--baseline",
                str(bad),
                "--python-xml",
                str(py_xml),
                "--rust-json",
                str(rs_json),
            ]
        )
        == 1
    )

    zero_xml = tmp_path / "zero.xml"
    zero_xml.write_text(
        '<coverage lines-valid="0" lines-covered="0" branches-valid="0" branches-covered="0"/>',
        encoding="utf-8",
    )
    assert (
        ratchet.main(
            [
                "--baseline",
                str(baseline),
                "--python-xml",
                str(zero_xml),
                "--rust-json",
                str(rs_json),
            ]
        )
        == 1
    )
