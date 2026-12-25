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
    assert tuple(int(p) for p in markat.__version__.split(".")) >= (1, 0, 1)

def test_changelog_documents_the_current_release() -> None:
    """The CHANGELOG's newest dated section must match the package version.

    Release hygiene: a version bump without a dated CHANGELOG section ships
    with a changelog that misquotes what was released.
    """
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})$", changelog, re.M)
    assert m, "CHANGELOG.md has no dated release section"
    assert m.group(1) == markat.__version__, (
        f"CHANGELOG newest section {m.group(1)} != package version {markat.__version__}"
    )

def test_readme_status_matches_package_version() -> None:
    """The README status line must name the current release line.

    Release hygiene (caught twice): the status line rotted at v0.3 across the
    0.4.0 release, then sat at v0.4 across 0.4.1 — prose rules did not hold it
    current, so it is pinned mechanically like the CHANGELOG section above.
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**Status:** v{markat.__version__} (stable)" in readme, (
        f"README status line is stale for package version {markat.__version__} "
        f"(expected '**Status:** v{markat.__version__} (stable)')"
    )
