"""The distribution, package, and native extension must report one version.

The extension ships inside the ``markat-compiler`` distribution, so its crate
version is the distribution version: a mismatch would make ``pip show``,
``markat.__version__``, and ``markat._egraph_rs.__version__`` disagree about the
artifact a deployment is running.
"""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import markat
from markat.egraph import _rs_bridge

ROOT = Path(__file__).resolve().parents[1]


def _toml_version(path: Path, *keys: str) -> str:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        data = data[key]
    return str(data)


def test_distribution_and_crate_versions_match() -> None:
    distribution = _toml_version(ROOT / "pyproject.toml", "project", "version")
    crate = _toml_version(ROOT / "crates/markat-egraph/Cargo.toml", "package", "version")
    assert crate == distribution
    assert markat.__version__ == distribution


def test_extension_reports_distribution_version() -> None:
    distribution = _toml_version(ROOT / "pyproject.toml", "project", "version")
    if not _rs_bridge.rust_extension_available():
        if _rs_bridge.require_rust_extension():
            raise AssertionError(
                "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable; "
                "the extension version cannot be verified"
            )
        return
    from markat import _egraph_rs

    assert _egraph_rs.__version__ == distribution


def test_missing_extension_fails_when_required(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MARKAT_REQUIRE_RS`` must not let the version check silently vanish."""
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    monkeypatch.setenv("MARKAT_REQUIRE_RS", "1")
    with pytest.raises(AssertionError, match="MARKAT_REQUIRE_RS"):
        test_extension_reports_distribution_version()
