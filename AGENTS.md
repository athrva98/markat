# Repository policy

This file defines how changes land in this repository. It applies to human contributors and to automated agents working in this checkout. It overrides workspace-level defaults for the merge step only.

## Merge authority

An automated agent may merge a pull request without a separate human approval when **all** of the following hold:

1. **Tests are included.** The PR adds or updates tests that exercise the changed behaviour, including the successful path, the fallback path, and invalid or boundary inputs. A test that only asserts "no crash" is not sufficient for a behavioural change.

2. **CI is green.** Every required check passes:
   - `test (ubuntu-latest, Python 3.10)`
   - `test (ubuntu-latest, Python 3.12)`
   - `test (windows-latest, Python 3.12)`

   A skipped, cancelled, unavailable, or still-running check is not a pass. Do not merge a red PR.

3. **Coverage is maintained or improved.** Run:

   ```shell
   python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
   ```

   - Total branch coverage must be at least the base commit's total and at least the `[tool.coverage.report] fail_under` floor (currently `95.0`).
   - If the base commit is below the floor, the PR must raise total coverage above the floor.
   - PRs that change executable code must add tests that exercise the new or changed lines.
   - Documentation-, comment-, or configuration-only PRs may keep total coverage unchanged, but must not lower it.

4. **Patch coverage.** At least 95% of the changed executable lines are covered. If a line is genuinely unreachable, mark it with `pragma: no cover` and explain why in the PR.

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

## Delivery rules

- Every change lands through a pull request. Do not commit directly to `main`.
- Work on a branch, push it, and open the PR.
- Use a squash merge. Deleting the source branch afterwards is optional.
- Never force-push a shared branch, and never rewrite `main`.
- This policy relaxes only the merge approval. Branch pushes and PR creation are allowed; issues, deployments, force-pushes, and other remote writes still require explicit approval.

## Required local checks

Before opening or merging a PR:

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
```

The suite must pass locally on at least one platform. CI remains the authority for the full matrix.

## Review expectations

- Keep changes consistent with the surrounding structure, naming, and style.
- Read the callers, callees, fallbacks, and error paths of the code you change. Do not infer behaviour from the happy path or from passing tests alone.
- Add a regression test for every bug fix.
- Keep `README.md` and this file accurate when behaviour, commands, coverage policy, or CI change.
