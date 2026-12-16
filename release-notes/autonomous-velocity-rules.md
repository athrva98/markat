---
category: Changed
---

- Switch repository governance to autonomous velocity mode: remove author-approval blocking gates in `.github/workflows/governance-guard.yml`, `.github/CODEOWNERS`, and `AGENTS.md` so compliant PRs merge without waiting on manual approval.
- Add missing `if: needs.policy.outputs.run_cargo == 'true'` guards to `Install cargo-llvm-cov` and `Rust line coverage gate` in `.github/workflows/ci.yml` so non-Rust PRs skip those steps cleanly.
