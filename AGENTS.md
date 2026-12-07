# Repository policy

This file defines how changes land in this repository. It applies to human contributors and to automated agents working in this checkout. It overrides workspace-level defaults for the merge step only.

## ABSOLUTE RULES — strict adherence, no exceptions

Markat targets **safety-critical automotive and robotics workloads**. A silently
degraded artifact is a correctness defect with real consequences. These rules
are cumulative: every rule below is elaborated in the sections that follow, and
none of them may be waived by an agent, a prompt, urgency, or "just this once".

1. **A known gap is fixed, not discussed.** Root cause, not deferral tickets,
   relaxed thresholds, skips, or "revisit later".
2. **Never guess at a root cause.** Measure, reproduce, prove the mechanism
   before writing the fix.
3. **Relaxed thresholds require measured evidence** that the value is a runtime
   property — and the root cause is still fixed afterwards. A relaxed floor is
   a diagnosis, never a remedy.
4. **Confirm green CI before AND after merge.** Both are the author's job.
5. **Numerical claims come from measurements on real runtimes** — never
   estimates, extrapolations, or hardware assumptions.
6. **If the proper fix is a design change, do the design change.** No masking
   patches; numerics changes get the semver bump they require and re-measured
   floors.
7. **Review before push — always**, on the local tree, for every PR regardless
   of author. Nothing merges without a reviewer's approval.
8. **One CI cycle per PR.** Everything verifiable locally (full suite in both
   engine modes, coverage, diff-cover, policy, cargo fmt/clippy/test) is
   verified locally before the push.
9. **Stage named files, never `git add -A`.** Inspect exactly what is staged
   before every commit.
10. **Never add CI-environment changes** (toolchain pins, caches, install
    steps) without introducing them on their own PR and watching their first
    run.
11. **A ticket is complete only when the merged state is verified against the
    ticket's criteria** — never against the implementer's summary. Unmet
    criteria: the ticket stays open or escalates to the human.
12. **Escalate honestly and early.** When genuinely stuck, or when a criterion
    proves unmeetable, stop and hand the human the measured evidence.
    Escalation is the correct outcome, not a failure.
13. **Follow the RCA discipline** (below) in order, without skipping steps.
14. **No tool artifacts, scratch files, or local-only state in any commit.
    `plan/` and `scripts/plan_queue.py` never leave this machine.**
15. **No AI tool names, co-author trailers, or generation notes anywhere in
    the repository.** Author of record: `Athrva Pandhare
    <athrva98@gmail.com>`.

### Violation protocol

A rule violation is handled immediately and visibly:

- The violating change is **reverted or corrected at once** (self-revert
  commit referencing the rule number), before any new work continues.
- The violation is **recorded in the ticket/PR** with the rule number and the
  corrective action — one line, factual.
- Two violations of the same rule in one session: **stop all autonomous work**,
  report the pattern to the human, and continue only on explicit instruction.
- An agent holds merge authority only while its violation record is clean; the
  authority is suspended on a repeat violation of the same rule.

Every violation converts into human labor — reading a revert, re-running CI,
deciding an escalation. The rules exist so the human never pays that cost.
Prevention is the only acceptable mode; there is no punishment that does not
cost the human first.

## NEVER CUT CORNERS — absolute rule, no exceptions

Markat exports quantized models for **safety-critical automotive and robotics
workloads**. A silently degraded artifact is a correctness defect with real
consequences. Every change must be correct, root-caused, and verified.

- **A known gap is fixed, not discussed.** If a gap is identified, the fix
  lands at its root cause. Deferral tickets, relaxed thresholds, skipped
  checks, or "revisit later" notes are corner-cutting and are forbidden.
- **Never guess at a root cause.** Measure, reproduce, and prove the
  mechanism before writing the fix. A fix based on an unverified theory is
  a guess, and a guess that makes CI green is worse than a red CI.
- **Relaxed thresholds require measured evidence** that the value is a
  property of the runtime on some hosts — and the root cause must still be
  fixed afterwards. A relaxed floor is a diagnosis, never a remedy.
- **Confirm green CI before AND after merge.** The PR's own run and the
  post-merge `main` run are both the author's responsibility.
- **Numerical claims come from measurements on real runtimes** — never from
  estimates, extrapolations, or documented hardware assumptions.
- **If the proper fix is a design change, do the design change.** Shipping a
  patch that masks the problem, or hiding a numerics change inside an
  unrelated release, is forbidden. Numerics-changing fixes are versioned as
  the semver bump their impact requires and land with re-measured floors.
- A violation of this rule invalidates every result produced with the
  offending artifact and blocks the release until re-verified.

## Root-cause analysis discipline

When a failure cannot be explained from the code we wrote, RCA proceeds by
these steps — in order, without skipping:

1. **Establish the ground truth first.** Reproduce the failure, capture the
   failing host's own inputs and outputs, and prove which side of the
   boundary is wrong (our artifact vs the runtime) by re-executing the
   exact failing bytes on a healthy host. Never reason from a reproduction
   you do not have.
2. **Diff what we emit against what the runtime executes.** Our artifact is
   not what runs: graph transformers, decompositions, and kernel dispatch
   rewrite it between our export and the failing op. Always inspect the
   runtime's optimized form on the failing host (e.g. ORT
   `optimized_model_filepath`) — the rewriting step is where the bug
   usually hides.
3. **Read the runtime's source, not just its docs.** Docs describe intent;
   source is authority. The decisive discovery in the vpmaddubsw case was
   ORT's `QDQS8ToU8Transformer` — a graph rewrite documented nowhere in the
   error path.
4. **Probe mechanisms with adversarial inputs at the invariant's worst
   case.** Random inputs average a saturation failure into invisibility
   (random ±100 weights measured 37 dB on the failing hosts). A mechanism
   probe must construct the extreme deliberately (all ±127 in same-sign
   pairs) — a probe that cannot fail cannot confirm anything.
5. **When a probe does not reproduce, the delta is the lead.** Ask what
   differs between the probe and the failing workload; that difference is
   the mechanism, not noise. Escalate the probe's realism instead of
   switching hypotheses.
6. **Fix at the constraint, not the symptom.** Enforce the mathematical
   invariant in the producer (bound weight pairs so the worst SIMD lane sum
   fits the accumulator) so the failure is structurally impossible on every
   host — do not detect, clamp, or relax downstream.
7. **Pin the invariant with a test on the executed form.** The regression
   test asserts the bound on ORT's own fused/optimized weights, not on our
   pre-transform artifact.
8. **Restore strict floors once host-dependence is eliminated.** A relaxed
   floor was a diagnosis; the fix makes it unnecessary again.

## PR execution discipline

Each of these rules exists because breaking it cost a CI cycle or shipped a
wrong result:

1. **Review before push — always.** The reviewer runs on the local tree
   before anything is pushed, for every PR, regardless of author. Pushing
   first and reviewing after burns CI cycles on findings that were free to
   fix locally, and it can merge unreviewed code.
2. **One CI cycle per PR.** Everything verifiable locally (full test suite
   in both engine modes, coverage, diff-cover, policy check, cargo
   fmt/clippy/test) is verified locally BEFORE the push. A push is made
   only when local verification is complete and the review has approved.
3. **Stage named files, never `git add -A`.** Working trees contain
   scratch files, browser artifacts, and local-only state. Before every
   commit, inspect exactly what is staged.
4. **Do not add configuration that changes CI's environment without
   testing that change in CI.** A toolchain pin, a new cache, a new install
   step: introduce it on its own PR and watch its first run before stacking
   other work on top.
5. **A ticket is complete only when the merged state is verified.** Ticket
   criteria, not the implementer's summary, decide completion; if a
   criterion is unmet, the ticket stays open or escalates.

## Merge authority

An automated agent may merge a pull request without a separate human approval when **all** of the following hold:

1. **Tests are included.** The PR adds or updates tests that exercise the changed behaviour, including the successful path, the fallback path, and invalid or boundary inputs. A test that only asserts "no crash" is not sufficient for a behavioural change.

2. **CI is green.** Every required check passes:
   - `test (ubuntu-latest, Python 3.10)`
   - `test (ubuntu-latest, Python 3.12)`
   - `test (windows-latest, Python 3.12)`
   - `policy`

   A skipped, cancelled, unavailable, or still-running check is not a pass. Do not merge a red PR.

3. **Coverage is maintained or improved.** Run:

   ```shell
   python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
   ```

   - Total branch coverage must be at least the base commit's total and at least the `[tool.coverage.report] fail_under` floor (currently `95.0`).
   - If the base commit is below the floor, the PR must raise total coverage above the floor.
   - PRs that change executable code must add tests that exercise the new or changed lines.
   - Documentation-, comment-, or configuration-only PRs may keep total coverage unchanged, but must not lower it.

4. **Patch coverage.** At least 95% of the changed executable lines are covered. Run:

   ```shell
   diff-cover coverage.xml --compare-branch origin/main --fail-under=95
   ```

   If a line is genuinely unreachable, mark it with `pragma: no cover` and explain why in the PR.

5. **No known regressions.** A PR may not:
   - lower `fail_under`;
   - add `skip`, `xfail`, or equivalent to make a failing test pass;
   - loosen numerical thresholds (SQNR, relative L2, cosine similarity, tolerances) without new evidence;
   - remove operators from a target profile's support set or audit to hide a failure;
   - disable or bypass a CI job, or add `continue-on-error` to a required step.

   If a regression is unavoidable, stop and leave the PR for a human.

6. **The evidence is in the PR.** The description must state what changed, why, and paste the before/after coverage totals and the patch-coverage result. "It works" or "coverage is fine" without the command output is not evidence.

7. **The change is scoped.** No unrelated refactors, dependency upgrades, or reformatting mixed into the PR unless the PR's stated purpose requires them.

If any condition fails, the PR stays open for a human decision.

## How this policy is enforced

- The `policy` job runs `scripts/policy_check.py`. It fails when the coverage floor is missing, below 95.0, or lowered; when branch coverage is disabled; when a skip/xfail marker is added under `tests/` or `src/`; when a workflow gains `continue-on-error: true`, an `if: false` guard, or a test-deselection flag; or when executable changes under `src/markat` come without a test-file change.
- The Linux / Python 3.12 test job runs `diff-cover` against the base commit and fails below 95% patch coverage.
- The `main` branch is protected: changes require a pull request, all four checks, an up-to-date branch, and linear history. Force-pushes and branch deletion are disabled, and the rules apply to administrators too.
- There are no label, command-line, or local overrides. If a rule is wrong, change this file and `scripts/policy_check.py` in a dedicated pull request; do not bypass the gate.

## Delivery rules

- Every change lands through a pull request. Do not commit directly to `main`.
- Work on a branch, push it, and open the PR.
- Use a squash merge. Deleting the source branch afterwards is optional.
- Never force-push a shared branch, and never rewrite `main`.
- This policy relaxes only the merge approval. Branch pushes and PR creation are allowed; issues, deployments, force-pushes, and other remote writes still require explicit approval.

## Required local checks

Before opening or merging a PR:

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing --cov-report=xml
diff-cover coverage.xml --compare-branch origin/main --fail-under=95
```

The suite must pass locally on at least one platform. CI remains the authority for the full matrix and for the policy job.

## Review expectations

- Keep changes consistent with the surrounding structure, naming, and style.
- Read the callers, callees, fallbacks, and error paths of the code you change. Do not infer behaviour from the happy path or from passing tests alone.
- Add a regression test for every bug fix.
- Keep `README.md` and this file accurate when behaviour, commands, coverage policy, or CI change.
