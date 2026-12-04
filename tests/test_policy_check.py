"""Tests for the repository policy checker used by CI."""

from __future__ import annotations

import importlib.util
import re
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
