# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts/assemble_changelog.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import assemble_changelog  # noqa: E402


def test_parse_fragment_sections_and_multiline_entries() -> None:
    text = """### Fixed

- First fix line
  continuation line.

### Added

- New feature one.
* New feature two.
"""
    parsed = assemble_changelog.parse_fragment(text)
    assert parsed["Fixed"] == ["- First fix line\n  continuation line."]
    assert parsed["Added"] == ["- New feature one.", "* New feature two."]


def test_merge_fragments_into_changelog_preserves_order_and_sections() -> None:
    changelog = """# Changelog

## [Unreleased]

### Added

- Existing added entry.

## [0.5.0] - 2026-12-14

### Fixed

- Old fix.
"""
    updated = assemble_changelog.merge_fragments_into_changelog(
        changelog,
        [
            ("a.md", "### Added\n\n- New added entry.\n"),
            ("b.md", "### Fixed\n\n- New fix entry.\n"),
        ],
    )
    assert "- New added entry." in updated
    assert "- Existing added entry." in updated
    assert "### Fixed\n\n- New fix entry." in updated
    assert updated.index("### Added") < updated.index("### Fixed") < updated.index("## [0.5.0]")


def test_merge_fragments_missing_unreleased_raises() -> None:
    with pytest.raises(ValueError, match="Unreleased"):
        assemble_changelog.merge_fragments_into_changelog("# Changelog\n", [("a.md", "- x\n")])


def test_assemble_dry_run_and_apply(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("# Changelog\n\n## [Unreleased]\n\n## [0.5.0] - 2026-12-14\n", encoding="utf-8")
    frag_dir = tmp_path / "release-notes"
    frag_dir.mkdir()
    (frag_dir / "README.md").write_text("# Docs\n", encoding="utf-8")
    frag = frag_dir / "MKT-999.md"
    frag.write_text("### Changed\n\n- Assembled item.\n", encoding="utf-8")

    # Dry run keeps fragment
    assert assemble_changelog.assemble(changelog_path=changelog, fragments_dir=frag_dir, apply=False) == 1
    assert frag.exists()

    # Apply folds fragment and removes it, keeping README.md
    assert assemble_changelog.assemble(changelog_path=changelog, fragments_dir=frag_dir, apply=True) == 1
    assert not frag.exists()
    assert (frag_dir / "README.md").exists()
    assert "- Assembled item." in changelog.read_text(encoding="utf-8")

    # Empty run returns 0
    assert assemble_changelog.main(["--changelog", str(changelog), "--fragments-dir", str(frag_dir)]) == 0
