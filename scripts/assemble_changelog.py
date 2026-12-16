# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Assemble ``release-notes/*.md`` fragments into ``CHANGELOG.md``."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHANGELOG = ROOT / "CHANGELOG.md"
DEFAULT_FRAGMENTS_DIR = ROOT / "release-notes"

SECTION_ORDER = (
    "Added",
    "Changed",
    "Deprecated",
    "Removed",
    "Fixed",
    "Security",
)
_SECTION_RE = re.compile(r"^###\s+([A-Za-z]+)\s*$")
_RELEASE_HEADER_RE = re.compile(r"^##\s+\[")


def parse_fragment(text: str) -> dict[str, list[str]]:
    """Parse a release-note fragment into ``{section: [entry_blocks]}``."""
    sections: dict[str, list[str]] = {}
    current_section = "Changed"
    current_entry: list[str] = []

    def _flush() -> None:
        if current_entry:
            block = "\n".join(current_entry).rstrip()
            if block:
                sections.setdefault(current_section, []).append(block)
            current_entry.clear()

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        m = _SECTION_RE.match(line.strip())
        if m:
            _flush()
            heading = m.group(1).capitalize()
            current_section = heading if heading in SECTION_ORDER else "Changed"
            continue
        stripped = line.lstrip()
        if stripped.startswith(("- ", "* ")):
            _flush()
            current_entry.append(line)
        elif current_entry and (line == "" or line.startswith("  ")):
            current_entry.append(line)
    _flush()
    return sections


def _find_unreleased_bounds(lines: list[str]) -> tuple[int, int]:
    start = None
    for idx, line in enumerate(lines):
        if line.strip() == "## [Unreleased]":
            start = idx
            continue
        if start is not None and _RELEASE_HEADER_RE.match(line.strip()):
            return start, idx
    if start is None:
        raise ValueError("CHANGELOG.md is missing '## [Unreleased]' header")
    return start, len(lines)


def merge_fragments_into_changelog(
    changelog_text: str,
    fragments: list[tuple[str, str]],
) -> str:
    """Return updated ``CHANGELOG.md`` text with *fragments* inserted under ``[Unreleased]``."""
    if not fragments:
        return changelog_text

    parsed_by_section: dict[str, list[str]] = {}
    for _name, content in sorted(fragments, key=lambda item: item[0]):
        for section, entries in parse_fragment(content).items():
            parsed_by_section.setdefault(section, []).extend(entries)

    if not parsed_by_section:
        return changelog_text

    lines = changelog_text.splitlines()
    u_start, u_end = _find_unreleased_bounds(lines)
    head_lines = lines[: u_start + 1]
    body_lines = lines[u_start + 1 : u_end]
    tail_lines = lines[u_end:]

    existing_sections: dict[str, list[str]] = {}
    cur_sec: str | None = None
    for line in body_lines:
        m = _SECTION_RE.match(line.strip())
        if m:
            cur_sec = m.group(1)
            existing_sections.setdefault(cur_sec, [])
        elif cur_sec is not None:
            existing_sections[cur_sec].append(line)

    # Trim leading/trailing blank lines per existing section.
    for sec, sec_lines in existing_sections.items():
        while sec_lines and sec_lines[0] == "":
            sec_lines.pop(0)
        while sec_lines and sec_lines[-1] == "":
            sec_lines.pop()

    for sec, new_entries in parsed_by_section.items():
        sec_lines = existing_sections.setdefault(sec, [])
        new_block = "\n\n".join(new_entries).splitlines()
        if sec_lines:
            existing_sections[sec] = [*new_block, "", *sec_lines]
        else:
            existing_sections[sec] = new_block

    rebuilt_body: list[str] = [""]
    ordered_names = list(SECTION_ORDER) + [
        s for s in existing_sections if s not in SECTION_ORDER
    ]
    for sec in ordered_names:
        if sec not in existing_sections or not existing_sections[sec]:
            continue
        rebuilt_body.append(f"### {sec}")
        rebuilt_body.append("")
        rebuilt_body.extend(existing_sections[sec])
        rebuilt_body.append("")

    combined = [*head_lines, *rebuilt_body, *tail_lines]
    return "\n".join(combined).rstrip() + "\n"


def list_fragment_files(fragments_dir: Path) -> list[Path]:
    """Return sorted release-note fragment paths in *fragments_dir*."""
    if not fragments_dir.is_dir():
        return []
    return sorted(
        p
        for p in fragments_dir.glob("*.md")
        if p.is_file() and p.name.lower() != "readme.md"
    )


def assemble(
    *,
    changelog_path: Path = DEFAULT_CHANGELOG,
    fragments_dir: Path = DEFAULT_FRAGMENTS_DIR,
    apply: bool = False,
) -> int:
    """Assemble fragments into *changelog_path*, returning count of processed files."""
    files = list_fragment_files(fragments_dir)
    if not files:
        return 0
    fragments = [(p.name, p.read_text(encoding="utf-8")) for p in files]
    original = changelog_path.read_text(encoding="utf-8")
    updated = merge_fragments_into_changelog(original, fragments)
    if apply:
        changelog_path.write_text(updated, encoding="utf-8", newline="\n")
        for p in files:
            p.unlink()
    return len(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write updated CHANGELOG.md and delete consumed fragment files.",
    )
    parser.add_argument("--changelog", type=Path, default=DEFAULT_CHANGELOG)
    parser.add_argument("--fragments-dir", type=Path, default=DEFAULT_FRAGMENTS_DIR)
    args = parser.parse_args(argv)
    count = assemble(
        changelog_path=args.changelog,
        fragments_dir=args.fragments_dir,
        apply=args.apply,
    )
    print(f"assemble_changelog: processed {count} fragment(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
