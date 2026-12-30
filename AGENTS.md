# Repository Policy (Strict Governance Mode)

This file defines the mandatory operating contract for all human contributors and automated agents working in this repository. It overrides all workspace-level defaults.

**Core principle:** Compliance is verified mechanically, not by self-attestation. Any rule without a passing check or raw command output in the PR body is treated as violated.

---

## 0. Hard HALT Conditions (Stop Immediately)

An automated agent MUST **STOP ALL WORK**, leave the PR in **Draft** status, and report to the user if **any** of the following occur:

1. **Two-strike failure limit:** Two consecutive attempts to reproduce a failure or fix a failing test do not succeed. Do not guess a third time.
2. **External runtime dependency:** Reproducing or verifying the change requires hardware, OS, or runtime versions unavailable in the current environment (for example, Hexagon QNN HTP or Jetson Orin NVDLA). Before halting for missing GPU or TPU hardware, check whether `google-colab-cli` (`colab`) is available and authenticated locally; only halt if `colab` is unavailable, unauthenticated, out of quota, or cannot provision the required target runtime.
3. **Protected review prompt & policy guards:** Any modification to `docs/policy/review_agent_prompt.md`, `.github/CODEOWNERS`, or `.github/workflows/governance-guard.yml` requires explicit human approval from `@athrva98`. Leave the PR in **Draft** status; never apply approval labels and never merge autonomously.
4. **Post-`max_rounds` review failure:** A `REJECT` on the post-`max_rounds` Final Diff-Scoped Verification Pass stops autonomous remediation and escalates the PR in Draft status to a human with the full review history.

When halted, post a structured **HALT Report** in the PR description containing: exact commands run, raw error output, files inspected, and the blocking reason.

*(Autonomous velocity policy: except for protected policy files in Hard HALT #3 and releases, governance/workflow edits, numerical tolerance assertions in tests, numerics-changing fixes with verified invariants, and >10-file changes do **not** require waiting on author approval — mechanical CI checks and strict subagent review govern merge readiness.)*

---

## 1. NEVER CUT CORNERS — Absolute Invariants

Markat exports quantized models for **safety-critical automotive and robotics workloads**. A silently degraded artifact is a correctness defect with real-world consequences.

- **A known gap is fixed at its root cause, never deferred.** Deferral tickets, `TODO`/`FIXME`/`HACK`/`XXX` comments in `src/`, relaxed thresholds, skipped checks, or "revisit later" notes are forbidden.
- **Never guess at a root cause.** Measure, reproduce, and prove the mechanism before writing production code. A fix based on an unverified theory that turns CI green is worse than a red CI.
- **Relaxed thresholds are a diagnosis, never a remedy.** They require measured evidence on a real host and a human-approved tracking issue; the root cause must still be fixed and strict floors restored.
- **Numerical claims come only from real runtime measurements.** Never cite estimates, extrapolations, or hardware documentation as proof.
- **Design changes are not masked as patches.** Numerics-changing fixes must be versioned with the appropriate semver bump and land with re-measured floors.
- **Green CI before AND after merge is mandatory.** Both the PR check suite and the post-merge `main` run are the author's responsibility.
- **No releases until all current issues are fixed.** No version bump, release tag, or package publish is permitted while known bugs, `< 1.00x` regressions, unwired or un-ablated `.yaml` target profiles, or open review findings/nits remain.
- **No backend emulation (exact target EP only).** A `.ponnx` artifact MUST ONLY be resolved using the exact target Execution Provider it is meant for. Emulating TensorRT with CUDA, OpenVINO with CPU, or silently falling back from any non-CPU Execution Provider to another Execution Provider (including `CPUExecutionProvider`) is strictly forbidden. `fallback_to_cpu=True` is rejected; missing target providers or sessions that drop the requested primary EP MUST fail loudly.
- **Release Gate — Full Model Registry Verification.** Every release PR that bumps `version` in `pyproject.toml` or `crates/markat-egraph/Cargo.toml` MUST refresh `benchmarks/release_registry_proof.json` (`markat-release-registry-proof/v1`) and `docs/model_registry.md` across **all** runnable models in `benchmarks/registry_manifest.yaml` via `scripts/release_registry_gate.py` (using `google-colab-cli` for GPU TensorRT 10 / CUDA and Cloud TPU `v5e1`, plus local CPU / OpenVINO), with 100% model/backend coverage, zero emulation (`emulated=false`, `fallback_to_cpu=false`), exact native EP activation, finite outputs, `speedup >= 1.0`, and parity meeting every manifest `min_sqnr_db` / `min_cosine` floor. No release may merge with a missing, stale, partial, emulated, or regressed registry proof.

---

## 2. Mandatory Execution State Machine

Agents MUST execute these phases in exact order. Skipping a phase or proceeding with an unmet exit gate is a policy violation.

### Phase 1: Preflight
- Sync with `origin/main` and create a dedicated feature/fix branch (`git checkout -b <type>/<short-slug>`). Never commit to `main`.
- Read all callers, callees, fallbacks, and error paths of every function you plan to touch.
- **Exit gate:** Clean `git status`, branch is based on latest `origin/main`, and target files are identified.

### Phase 2: Root-Cause Analysis (Required for all bug fixes and numerical defects)
Execute all 8 steps in order without skipping:

1. **Establish ground truth.** Reproduce the failure, capture the failing host's exact inputs and outputs, and prove which side of the boundary is wrong (our artifact vs. the runtime) by re-executing the exact failing bytes on a healthy host. Never reason from a reproduction you do not have.
2. **Diff emitted vs. executed form.** Graph transformers, decompositions, and kernel dispatch rewrite our export before execution. Always inspect the runtime's optimized form on the failing host (e.g., ORT `optimized_model_filepath`).
3. **Read runtime source, not just docs.** Docs describe intent; source is authority (e.g., ORT's `QDQS8ToU8Transformer` in the `vpmaddubsw` saturation case).
4. **Probe with adversarial worst-case inputs.** Random inputs average saturation failures into invisibility. Construct the invariant's mathematical extreme deliberately (e.g., all `±127` in same-sign pairs). A probe that cannot fail cannot confirm anything.
5. **Treat probe mismatches as the lead.** If a probe does not reproduce the failure, identify the exact delta between the probe and the failing workload and escalate probe realism rather than switching hypotheses.
6. **Fix at the producer constraint, not the symptom.** Enforce the mathematical invariant in the producer (e.g., bound weight pairs so the worst SIMD lane sum fits the accumulator) so the failure is structurally impossible on every host. Do not detect, clamp, or relax downstream.
7. **Pin the invariant on the executed form.** The regression test MUST assert the bound on the runtime's own fused/optimized artifact, not only on Markat's pre-transform output.
8. **Restore strict floors.** Once host-dependence is eliminated, remove any diagnostic threshold relaxations.

- **Exit gate:** A failing regression test exists that reproduces the exact defect before the production fix is written.

### Phase 3: Scoped Implementation
- **One PR, one concern.** A PR must do a single coherent thing — no mixing
  unrelated refactors, fixes, or features. As a review-tractability guideline
  (not a hard cap), a non-test diff near 500 changed lines should be sliced
  into multiple independently mergeable PRs when the feature decomposes
  naturally; some features cannot be broken down and may exceed the guideline
  with the review's blessing, provided the diff stays single-concern.
  `scripts/policy_check.py` measures and reports the non-test diff size so the
  number is always visible.
- **Preflight is mandatory before every iteration**: run `scripts/preflight.py` — it deletes stale native artifacts (the stale-extension trap), verifies the branch is rebased on the latest origin/main, and (with `--gates`) runs the CI-identical gate sequence. A locally-green result that contradicts CI is evidence of nothing (it happened: #154/#155's diff-cover).
- Change only the minimum lines required for the stated task.
- Do NOT reformat untouched lines, rename unrelated symbols, or upgrade dependencies.
- Keep `README.md` and `AGENTS.md` accurate if behavior or commands change.
- **Mandatory Docs & README check:** In every ticket, read `README.md` and the affected `docs/` pages (including `docs/examples/index.md` and `docs/model_registry.md` when examples or benchmarks change) and update them in the same PR. Do not merge a PR that leaves `README.md` or `docs/` stale or inconsistent with the change.
- Stage named files explicitly; never `git add -A`. Inspect exactly what is staged before every commit. No tool artifacts, scratch files, or local-only state (`plan/`, `scripts/plan_queue.py`) in any commit.
- No AI tool names, co-author trailers, or generation notes anywhere in the repository. Author of record: `Athrva Pandhare <athrva98@gmail.com>`.
- **Exit gate:** Production fix makes the Phase 2 regression test pass without altering any banned patterns (Section 3).

### Phase 4: Local Verification (Mandatory before pushing/opening PR)
Run these exact commands and capture their **complete, unedited output**:

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing --cov-report=xml
diff-cover coverage.xml --compare-branch origin/main --fail-under=95
python scripts/policy_check.py
```

For changes under `crates/`, additionally:

```shell
cargo fmt --all -- --check
cargo clippy --all-targets --features extension-module -- -D warnings
cargo test
```

- **Exit gate:** All 3 commands exit with status `0`. Total branch coverage is greater than or equal to both `origin/main` and `95.0%`. Patch coverage is greater than or equal to `95.0%`. The full test suite is green on the Rust e-graph engine (`crates/markat-egraph`).

### Remote Accelerator Testing via Google Colab CLI (`colab`)
When a change requires CUDA GPU or TPU verification (e.g., `scripts/real_model_gate.py --strict --proof-out proof.txt` for `gpu-proof-check`, CUDA/TensorRT EP testing, TPU JAX/XLA checks, or `EPIC 19` multi-backend speedup measurements) and no local accelerator is attached, use `google-colab-cli` (`colab`):

1. **Preflight & Auth:** Run `colab usage` to verify authentication and compute-unit balance before provisioning a VM. Never commit OAuth tokens or `~/.config/colab-cli` state to the repository.
2. **Provision & Execute:** Use `colab run <script.py>` for one-shot ephemeral runs (auto-releases the VM on exit) or `colab new --gpu <T4|L4|A100>` / `colab new --tpu v5e1` with `colab upload`, `colab exec`, and `colab download` for multi-step sessions.
3. **Mandatory Cleanup:** Every persistent session started with `colab new` MUST be terminated with `colab stop` (or `colab stop --all`) immediately after downloading artifacts so compute units are never leaked.
4. **Determinism & Test Hygiene (`MKT-217`):** Remote Colab timing measurements belong in PR proof blocks (`## GPU Proof`) or tracked benchmark/speedup proof artifacts (`markat-hw-speedup-proof/v1`), never as wall-clock pass/fail assertions inside unit tests.

### Phase 5: Review Before Push (Mandatory for every PR, regardless of author)
- **Canonical Protected Review Prompt:** Every reviewer subagent MUST be invoked using the **exact verbatim prompt** in `docs/policy/review_agent_prompt.md`. Modifying, paraphrasing, softening, or bypassing that prompt is a policy violation (and edits to it require `@athrva98` approval under Hard HALT #3).
- **Mandatory Full Code-Path Audit:** Reviewers MUST read and trace ALL code paths leading INTO and OUT OF every changed function (every caller, callee, fallback, error path, config/YAML consumer, cache key, serialization/materialization boundary, CLI flag, and runtime execution path) — never just diff hunks.
- **Address ALL Comments Including Nits (Zero Open Findings):** There are NO "non-blocking nits". Every finding — blockers AND nits — MUST be fixed and re-verified on the final tree (`0` open findings) before a reviewer may issue `APPROVE`.
- **Adversarial Review Mandate ("Wreck Havoc on the Code"):** reviewers MUST
  assume defects and theatrical/unwired code exist until proven absent with
  evidence. A rubber-stamp or summary-level pass is a policy violation.
  Reviewers MUST issue `changes` (automatic REJECT) on any of the following:
  1. Any dead or unwired config or target `.yaml` field ("theatrical architecture")
  2. Any cross-EP shortcut or backend emulation (emulating TRT with CUDA, OpenVINO with CPU, falling back silently from a non-CPU EP to CPU, tuning on EP A and claiming numbers on EP B without resolving on EP B, or pinning `cand=1` instead of `resolve_ponnx()`)
  3. Any unaddressed `< 1.00x` regression or hidden SQNR collapse on any targeted EP
  4. Unexercised code paths, weakened invariants, or missing boundary/failure-mode tests
- **Reviewer execution discipline:** reviewers NEVER run long tasks themselves
  (no full-suite re-runs, fuzz campaigns, or sleeps). Their verdict is based on
  reading the full traced paths and diff plus the implementer's evidence, and at most 2-3 targeted
  spot-check commands. Anything longer is REQUESTED from the orchestrator
  ("RUN: <command>") and the raw output is shared back for the verdict.
- The reviewer agent runs on the **local tree**, before anything is pushed.
- **The reviewer also reads `README.md` and affected `docs/` and reviews the drafted PR body** (before anything is
  pushed): Section-4 headers complete (including `## Docs & README Check` and `## Phase 5 Review` with `Review prompt path`, `Review prompt SHA-256`, `All comments & nits resolved: yes (0 open)`, and concrete `- **Adversarial findings checked:**` audit items); the Plan-ticket reference present with
  the tracking issue linked; the raw Phase-4 outputs pasted verbatim (not
  summarized); no AI tool names or customer project names. A stale `README.md`/`docs/` page or body defect is a
  blocking finding — catching it pre-push avoids burning a CI cycle on a
  policy rejection.
- **Preflight evidence:** the reviewer verifies preflight was run — its
  log/output included in the evidence.
- The reviewer's verdict is a hard gate: `changes` / `REJECT` means fix EVERY finding (including nits) and re-verify locally (Phase 4 again), then re-review.
- Full open-ended adversarial audits are capped at **`max_rounds`**: default **2** for normal PRs; `@athrva98` may authorize up to **4** for a comprehensive audit (recorded in the tracking issue or PR description). After the `max_rounds` fixer commit passes the full Phase 4 verification gate, run **1 Final Diff-Scoped Verification Pass** per `docs/policy/review_agent_prompt.md` verifying only that (a) every finding from round `max_rounds` is completely fixed (with real behavioral tests for code/behavior changes, and verified text/evidence checks for doc-only or comment-only findings) and (b) `git diff <round_max_rounds_reviewed_sha>..HEAD` and its direct callers/callees introduced zero new defects (`BLOCKER` or `NIT`) and zero regressions (no speculative new nits on untouched code outside the fix diff). Round count, `max_rounds`, and pass mode are recorded under `Review comments` in the PR's `## Phase 5 Review` section (reviewer-record enforced, not currently validated by `scripts/policy_check.py`). A `REJECT` on the post-`max_rounds` verification pass triggers Hard HALT #4 and the PR goes to a human with the full history.
- **Exit gate:** A recorded reviewer verdict of **approve** with `0` open blockers and `0` open nits on the final tree.

### Phase 6: Pull Request & Evidence Submission
- Push the branch and open a PR using the **Mandatory PR Body Schema** (Section 4).
- Paste the raw outputs from Phase 4 into the PR body. Summarizing ("all tests passed", "coverage is 96%") without raw output is a policy violation.
- **Exit gate:** All required CI checks pass:
  - `test (ubuntu-latest, Python 3.10)`
  - `test (ubuntu-latest, Python 3.12)`
  - `test (windows-latest, Python 3.12)`
  - `policy`

### Phase 7: Merge & Post-Merge Verification
- Verify every condition in Section 5 (Merge Authority) is strictly satisfied.
- Squash-merge the PR. Never force-push or rewrite `main`.
- **Always prefer rebase over merge commits.** Branch updates use rebase
  (`gh pr update-branch --rebase`; `git rebase` locally); merge commits in any
  branch's history are avoided. Squash-merges keep `main` itself linear.
- **Post-merge gate:** Wait for and verify that the `main` branch CI run for the resulting squash-merge commit SHA passes 100% green. If `main` turns red, immediately revert or escalate to a human.

---

## 3. Strictly Banned Patterns (Zero-Tolerance Anti-Gaming Rules)

Any PR introducing the following patterns in its diff is **automatically rejected by `scripts/policy_check.py`**:

### Test Integrity
- Adding `@pytest.mark.skip`, `@pytest.mark.skipif`, `@pytest.mark.xfail`, `pytest.skip()`, `unittest.skip`, or equivalent.
- Adding test-deselection flags (`-k`, `--deselect`, `--ignore`) to CI workflows or configs.
- Writing crash-only or tautological tests as the sole verification of a behavioral change (e.g., `assert True`, `assert result is not None` without value/invariant checks, or tests with zero `assert` statements).
- Swallowing exceptions in tests (`except Exception: pass` or bare `except:`).
- Mocking the function or invariant under test to force a pass.
- Changing executable code under `src/markat/` without adding or updating tests under `tests/`.
- Adding wall-clock/time-budget assertions to correctness tests (MKT-217): a single-shot pass/fail on a bound or ratio over a real clock (`time.process_time`/`perf_counter`/`time.time`/`monotonic`, e.g. `elapsed < budget`, `new_time <= old_time * k`) is banned — scheduler ticks, co-scheduled load, and clock-rate calibration have turned such assertions into repeated CI failures. Pin deterministic outputs instead (node counts, expansion counts, rule-fire multisets, selections); budget *mechanism* tests are driven by fake or step clocks. Timing belongs only in tracked benchmarks recording per-run artifacts (the MKT-406 trend home), reported without pass/fail.

### Coverage & Linter Integrity
- Adding `# pragma: no cover` (requires human review; blocks agent merge).
- Lowering `fail_under` in `pyproject.toml` or disabling `--cov-branch`.
- Adding `# noqa`, `# type: ignore`, `# pylint: disable`, or `warnings.filterwarnings("ignore")` without an explicit rule code.
- A PR diff that neither adds a `release-notes/*.md` fragment nor edits `CHANGELOG.md` — every PR, governance changes included, no exceptions; `policy_check` rejects it.

### Code & Numerical Integrity
- Adding `TODO`, `FIXME`, `HACK`, `XXX`, or `NotImplementedError` stubs in `src/markat/`.
- Loosening numerical tolerances (SQNR, relative L2, cosine similarity, `rtol`, `atol`).
- Removing operators from a target profile's support set or audit to hide a failure.
- Adding `continue-on-error: true` or `if: false` to any CI workflow step.

---

## 4. Mandatory PR Body Schema (Machine-Parsed)

Every PR description MUST contain these exact Markdown headers. Missing headers, empty sections, or a missing
**Plan ticket** reference (with a link to the tracking issue) fail the `policy` CI job. The ticket link is what
makes the epic's Delivered-in ledger automatic — anyone opening a PR (human or agent) does this at open time,
not after review.

```markdown
## Change Summary
- **Type:** [bugfix | feature | docs | refactor]
- **What changed:** <1-3 concrete sentences>
- **Why:** <1-3 concrete sentences>

## Scope & Blast Radius
- **Files modified:** <list of files>
- **Callers / error paths checked:** <list of inspected callers/callees/fallbacks>
- **Numerics impact:** [none | changes emitted artifacts]

## RCA Proof (Required for bugfixes; write "N/A - not a bugfix" otherwise)
- **Plan ticket:** MKT-<xxx> (link the tracking issue, e.g. `Fixes #<n>`; the epic's Delivered-in table is updated at merge)
- **Reproduction command:** `<exact command>`
- **Observed failure before fix:** `<raw error / measurement>`
- **Executed-form inspection:** `<what ORT/runtime optimized form showed>`
- **Adversarial worst-case probe:** `<description of worst-case input test>`

## Local Verification Output
### pytest + coverage
```text
<paste raw output of: python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing --cov-report=xml>
```
### diff-cover
```text
<paste raw output of: diff-cover coverage.xml --compare-branch origin/main --fail-under=95>
```

## Coverage Delta
- **Base `origin/main` branch coverage:** XX.XX%
- **PR branch coverage:** XX.XX%
- **Patch coverage:** XX.XX%

## Docs & README Check
- **README & docs read:** <exact README.md and docs/ files inspected>
- **Updates needed:** [yes — updated | no — verified accurate]
- **Details:** <what was updated or why no update was needed>

## Phase 5 Review
- **Reviewer:** <independent reviewer id / handle>
- **Reviewed SHA:** <7-40 hex commit SHA>
- **Review prompt path:** docs/policy/review_agent_prompt.md
- **Review prompt SHA-256:** <64-hex sha256 of docs/policy/review_agent_prompt.md>
- **Verdict:** approve
- **All comments & nits resolved:** yes (0 open)
- **Adversarial findings checked:** <concrete adversarial traced code-path audit items verified (dead/unwired config or target YAML fields, cross-EP shortcuts, < 1.00x regressions or SQNR collapse, unexercised paths and boundary/failure-mode tests)>
- **Review comments:** <concrete findings checked and every blocker and nit resolved>

## Governance Checklist
- [ ] Zero HALT conditions (Section 0) triggered
- [ ] Zero banned patterns (Section 3) added
- [ ] Tests cover happy path, fallback path, and boundary/invalid inputs
- [ ] Unrelated refactors/reformatting excluded
```

---

## 5. Merge Authority

An automated agent may squash-merge a PR autonomously once **ALL** of the following hold simultaneously:

1. **Zero HALT conditions** (Section 0) are triggered.
2. **All required CI checks** (`ubuntu-latest Py3.10`, `ubuntu-latest Py3.12`, `windows-latest Py3.12`, `policy`, plus `cargo` / `wheels` / `governance-guard` when triggered) have status `SUCCESS`. Every `wheels` matrix check (including `wheels (macos-arm64)`, `wheels (linux-aarch64)`, `wheels (linux-x86_64)`, and `wheels (windows-x86_64)`) is merge-blocking — a failing `wheels` check blocks merge. Skipped, cancelled, neutral, or pending checks are NOT passes.
3. **Branch coverage** is greater than or equal to both `origin/main` and `95.0%`.
4. **Patch coverage** is greater than or equal to `95.0%` on changed executable lines.
5. **PR Body Schema** (Section 4) is complete with raw, unedited command outputs.
6. **Tests are behavioral:** New/updated tests explicitly assert the happy path, fallback path, and invalid/boundary inputs.
7. **A reviewer's recorded approval exists** on the final tree (Phase 5).
8. **Release Model Registry Gate (on version-bump PRs):** `benchmarks/release_registry_proof.json` and `docs/model_registry.md` are refreshed in the same PR and pass strict validation via `scripts/release_registry_gate.py --verify-proof ... --strict` against `benchmarks/registry_manifest.yaml`.

If **any** single condition fails or is uncertain, **do not merge** — fix the failing gate first.

---

## 6. Mechanical Enforcement & Delivery Rules

- **Enforcement:** `scripts/policy_check.py` enforces Section 3 (diff & AST scanning), Section 4 (PR body schema validation), coverage/workflow invariants, and the Release Model Registry Gate (`benchmarks/registry_manifest.yaml`, `benchmarks/release_registry_proof.json`, `docs/model_registry.md`) in CI.
- **Branch protection:** `main` requires a PR, all 4 checks, an up-to-date branch, and linear history. Force-pushes and branch deletion are disabled for everyone, including administrators.
- **No overrides:** There are no label, CLI, or local bypasses. To change a rule, open a dedicated PR modifying `AGENTS.md` and `scripts/policy_check.py`.
- **Remote write scope:** Agents may push to feature branches, open PRs, and squash-merge compliant PRs. Issues, releases, deployments, force-pushes, and other remote writes require explicit human approval.

---

## 7. Violation Protocol

A rule violation is handled immediately and visibly:

- The violating change is **reverted or corrected at once** (self-revert commit referencing the rule number), before any new work continues.
- The violation is **recorded in the ticket/PR** with the rule number and the corrective action — one line, factual.
- Two violations of the same rule in one session: **stop all autonomous work**, report the pattern to the human, and continue only on explicit instruction.
- An agent holds merge authority only while its violation record is clean; the authority is suspended on a repeat violation of the same rule.

Every violation converts into human labor — reading a revert, re-running CI, deciding an escalation. The rules exist so the human never pays that cost. Prevention is the only acceptable mode; there is no punishment that does not cost the human first.
