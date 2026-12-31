### Fixed

- Indented the `/tmp/pr_body.md` heredoc block inside `.github/workflows/release-notes.yml` so GitHub Actions parses the workflow YAML cleanly on pushes touching `release-notes/**` instead of failing with 0 jobs, and added workflow YAML regression tests in `tests/test_workflows.py`.
