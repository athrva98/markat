---
category: Changed
---

- Strengthen `AGENTS.md` Phase 5 with an explicit Adversarial Review Mandate requiring reviewers to assume defects exist and reject PRs with dead/unwired config or target YAML fields, cross-EP shortcuts, unaddressed `< 1.00x` regressions or SQNR collapses, or unexercised paths and missing boundary/failure-mode tests.
- Add `- **Adversarial findings checked:**` to the `## Phase 5 Review` schema in `AGENTS.md` Section 4 and enforce concrete, non-placeholder, non-boilerplate audit entries (including multiline bullet support) in `scripts/policy_check.py`.
