### Fixed

- MKT-1407 (Fixes #490): Extract only the tag-matching release section from
  `CHANGELOG.md` in `.github/workflows/release.yml` via
  `scripts/extract_release_notes.py` before invoking `gh release create`,
  truncating gracefully at a line/entry boundary with a link to `CHANGELOG.md`
  when a single release section exceeds 100,000 characters (preventing GitHub
  API HTTP 422 errors from exceeding the 125k release-body limit).
