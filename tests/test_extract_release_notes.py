# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for ``scripts/extract_release_notes.py``."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.extract_release_notes import (
    DEFAULT_MAX_CHARS,
    extract_release_notes,
    extract_section,
    main,
    normalize_version,
    truncate_notes,
)

SAMPLE_CHANGELOG = """\
# Changelog

## [Unreleased]

### Added
- Upcoming feature not yet released.

## [0.5.0] - 2026-12-14

### Added
- First 0.5.0 item.
- Second 0.5.0 item.

### Fixed
- Fixed a bug in 0.5.0.

## [0.4.1] - 2026-12-10

### Fixed
- Older 0.4.1 fix.
"""


def test_normalize_version_strips_v_prefix() -> None:
    assert normalize_version("v0.5.0") == "0.5.0"
    assert normalize_version("V0.5.0") == "0.5.0"
    assert normalize_version("0.5.0") == "0.5.0"
    assert normalize_version("  v1.2.3-rc1  ") == "1.2.3-rc1"


def test_extract_section_happy_path() -> None:
    section_v = extract_section(SAMPLE_CHANGELOG, "v0.5.0")
    section_plain = extract_section(SAMPLE_CHANGELOG, "0.5.0")
    assert section_v == section_plain
    assert section_v is not None
    assert section_v.startswith("## [0.5.0] - 2026-12-14\n")
    assert "First 0.5.0 item." in section_v
    assert "Fixed a bug in 0.5.0." in section_v
    assert "Unreleased" not in section_v
    assert "0.4.1" not in section_v


def test_extract_section_eof_and_no_prerelease_false_match() -> None:
    changelog = (
        "## [0.5.0-rc1] - 2026-12-13\n\n- RC item.\n\n"
        "## [0.4.1] - 2026-12-10\n\n- Last item.\n"
    )
    assert extract_section(changelog, "v0.5.0") is None
    last = extract_section(changelog, "v0.4.1")
    assert last == "## [0.4.1] - 2026-12-10\n\n- Last item.\n"


def test_missing_section_fallback() -> None:
    notes = extract_release_notes(SAMPLE_CHANGELOG, "v9.9.9")
    assert "v9.9.9" in notes
    assert "9.9.9" in notes
    assert "CHANGELOG.md" in notes
    assert "0.5.0" not in notes

    empty_notes = extract_release_notes(SAMPLE_CHANGELOG, "")
    assert "CHANGELOG.md" in empty_notes


def test_exact_boundary_is_not_truncated() -> None:
    section = extract_section(SAMPLE_CHANGELOG, "v0.5.0")
    assert section is not None
    exact = extract_release_notes(SAMPLE_CHANGELOG, "v0.5.0", max_chars=len(section))
    assert exact == section
    assert "truncated" not in exact.lower()


def test_over_100k_truncation_boundary() -> None:
    entries = [f"- Entry {i:04d}: " + ("x" * 180) for i in range(600)]
    big_section = "## [0.5.0] - 2026-12-14\n\n### Added\n" + "\n".join(entries) + "\n"
    assert len(big_section) > DEFAULT_MAX_CHARS

    changelog = f"# Changelog\n\n{big_section}\n## [0.4.1] - 2026-12-10\n- Old\n"
    notes = extract_release_notes(changelog, "v0.5.0")
    assert len(notes) <= DEFAULT_MAX_CHARS
    assert notes.startswith("## [0.5.0] - 2026-12-14\n")
    assert "Release notes truncated" in notes
    assert "Entry 0000" in notes
    assert "0.4.1" not in notes


def test_truncation_drops_dangling_subsection_and_handles_tiny_budget() -> None:
    section = (
        "## [0.5.0] - 2026-12-14\n\n"
        "### Added\n"
        "- Kept item.\n\n"
        "### Fixed\n"
        "- Very long item " + ("y" * 400) + "\n"
    )
    # Budget allows header + Added + Kept item + footer, but not Fixed item.
    notes = truncate_notes(section, "v0.5.0", max_chars=210)
    assert len(notes) <= 210
    assert "Kept item." in notes
    assert "### Fixed" not in notes
    assert "Release notes truncated" in notes

    tiny = truncate_notes(section, "v0.5.0", max_chars=20)
    assert len(tiny) <= 20
    assert tiny == section[:20]

    long_header = "## [0.5.0] - " + ("x" * 200) + "\n- item\n"
    header_over_budget = truncate_notes(long_header, "v0.5.0", max_chars=150)
    assert len(header_over_budget) == 150
    assert header_over_budget == long_header[:150]

    with pytest.raises(ValueError, match="positive"):
        truncate_notes(section, "v0.5.0", max_chars=0)

    with pytest.raises(ValueError, match="positive"):
        extract_release_notes(SAMPLE_CHANGELOG, "v0.5.0", max_chars=0)


def test_cli_writes_output_file_and_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(SAMPLE_CHANGELOG, encoding="utf-8")
    out_path = tmp_path / "release_notes.md"

    rc = main(
        [
            "--tag",
            "v0.5.0",
            "--changelog",
            str(changelog_path),
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    written = out_path.read_text(encoding="utf-8")
    assert written.startswith("## [0.5.0] - 2026-12-14\n")
    assert "0.4.1" not in written

    rc_stdout = main(["--tag", "v0.4.1", "--changelog", str(changelog_path)])
    assert rc_stdout == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("## [0.4.1] - 2026-12-10\n")


def test_repo_changelog_v050_bounded_under_100k() -> None:
    repo_changelog = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
    text = repo_changelog.read_text(encoding="utf-8")
    notes = extract_release_notes(text, "v0.5.0")
    assert len(notes) <= DEFAULT_MAX_CHARS
    assert notes.startswith("## [0.5.0]")
    assert "## [0.4.1]" not in notes
