#!/usr/bin/env python3
# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Extract a single release section from ``CHANGELOG.md`` for GitHub releases."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_MAX_CHARS = 100_000
_SUBSECTION_RE = re.compile(r"^###\s+")
_RELEASE_HEADER_RE = re.compile(r"^##\s+")


def normalize_version(tag: str) -> str:
    """Return *tag* with any leading ``v``/``V`` prefix stripped."""
    stripped = tag.strip()
    if stripped.startswith(("v", "V")):
        return stripped[1:]
    return stripped


def extract_section(changelog_text: str, tag: str) -> str | None:
    """Return the markdown section for *tag* from *changelog_text*, or ``None``."""
    version = normalize_version(tag)
    if not version:
        return None

    header_re = re.compile(
        rf"^##\s+(?:\[{re.escape(version)}\]|{re.escape(version)})(?:\s|$|[-—])"
    )
    lines = changelog_text.splitlines()
    collected: list[str] = []
    in_section = False

    for line in lines:
        if not in_section:
            if header_re.match(line.strip()):
                in_section = True
                collected.append(line.rstrip())
            continue
        if _RELEASE_HEADER_RE.match(line.lstrip()):
            break
        collected.append(line.rstrip())

    if not in_section:
        return None

    while collected and not collected[-1]:
        collected.pop()
    return "\n".join(collected) + "\n"


def truncate_notes(section: str, tag: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Truncate *section* to at most *max_chars* at a clean line/entry boundary."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if len(section) <= max_chars:
        return section

    version = normalize_version(tag)
    footer = (
        f"\n\n---\n*Release notes truncated to fit GitHub's character limit. "
        f"See `CHANGELOG.md` for the full `{version}` changelog.*\n"
    )
    budget = max_chars - len(footer)
    if budget <= 0:
        return section[:max_chars]

    kept: list[str] = []
    used = 0
    for line in section.splitlines():
        addition = len(line) + (1 if kept else 0)
        if used + addition > budget:
            break
        kept.append(line)
        used += addition

    # Drop trailing blank lines and dangling subsection headers with no items.
    while kept and (not kept[-1].strip() or _SUBSECTION_RE.match(kept[-1].strip())):
        kept.pop()

    if not kept:
        return section[:max_chars]

    result = "\n".join(kept).rstrip() + footer
    return result


def extract_release_notes(
    changelog_text: str,
    tag: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Extract and bound release notes for *tag* from *changelog_text*."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    section = extract_section(changelog_text, tag)
    if section is None:
        version = normalize_version(tag) or tag.strip()
        fallback = (
            f"## Markat {tag.strip()}\n\n"
            f"No changelog section found for `{version}` in `CHANGELOG.md`. "
            "See `CHANGELOG.md` for the full release history.\n"
        )
        return fallback[:max_chars] if len(fallback) > max_chars else fallback

    return truncate_notes(section, tag, max_chars=max_chars)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Extract a single release section from CHANGELOG.md."
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="Git tag or version string (e.g. v0.5.0 or 0.5.0).",
    )
    parser.add_argument(
        "--changelog",
        type=Path,
        default=Path("CHANGELOG.md"),
        help="Path to CHANGELOG.md (default: CHANGELOG.md).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (defaults to stdout).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum character length (default: {DEFAULT_MAX_CHARS}).",
    )
    args = parser.parse_args(argv)

    changelog_text = args.changelog.read_text(encoding="utf-8")
    notes = extract_release_notes(
        changelog_text,
        tag=args.tag,
        max_chars=args.max_chars,
    )

    if args.output is not None:
        args.output.write_text(notes, encoding="utf-8")
    else:
        sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
