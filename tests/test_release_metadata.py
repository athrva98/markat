"""Release consistency: the distribution name, version, and metadata stay in sync."""

from __future__ import annotations

import re
from pathlib import Path

import markat


def test_package_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    assert version == markat.__version__


def test_distribution_name_is_markat_compiler():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^name\s*=\s*"markat-compiler"$', text, re.M)
