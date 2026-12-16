# Release Notes Fragments

Each pull request adds a unique Markdown fragment in this directory instead of editing `CHANGELOG.md` directly, eliminating cross-PR merge conflicts on `CHANGELOG.md`.

## Format

Create `release-notes/<ticket-or-slug>.md` (for example `release-notes/MKT-1420-fix-scale.md`) with one or more [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) section headings (`### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, `### Security`) and bullet items:

```markdown
### Fixed

- Brief description of the change (MKT-1420, #123).
```

On merge to `main`, `.github/workflows/release-notes.yml` runs `scripts/assemble_changelog.py` to fold fragments into `CHANGELOG.md` under `## [Unreleased]` and delete the consumed fragment files.
