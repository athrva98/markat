"""Pin release-version consistency across the package definition files.

The release workflow hard-fails when the git tag does not match
``pyproject.toml``, ``src/markat/__init__.py`` and
``crates/markat-egraph/Cargo.toml``; this test pins the same invariant on
every commit, so a version edited in one place only fails fast in CI before
a release is ever cut.
"""

from __future__ import annotations

import re
from pathlib import Path

import markat

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert m, "pyproject.toml is missing its version"
    return m.group(1)


def _cargo_version() -> str:
    text = (ROOT / "crates/markat-egraph/Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert m, "crates/markat-egraph/Cargo.toml is missing its version"
    return m.group(1)


def test_package_version_matches_pyproject() -> None:
    assert markat.__version__ == _pyproject_version()


def test_extension_crate_version_matches_package() -> None:
    assert _cargo_version() == _pyproject_version()


def test_version_is_a_valid_semver_release() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", markat.__version__), markat.__version__
