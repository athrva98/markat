### Added

- Mechanical governance trust boundary: added `.github/CODEOWNERS`,
  `scripts/governance_guard.py`, and `.github/workflows/governance-guard.yml`
  to enforce HALT 0.1/0.2/0.7 human approval bound to the exact PR head SHA
  while keeping normal code PRs autonomously mergeable once CI is green.
- Hardened `.github/workflows/ci.yml` so the `policy` job always executes
  `scripts/policy_check.py` from the base ref (`.base-check`) on pull requests
  and re-runs on `edited` and `ready_for_review` events.
