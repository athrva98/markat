## What changed

<!-- Describe the change and the graph pattern or code path it affects. -->

## Why

<!-- Explain the problem, the expected behaviour, and any relevant target constraints. -->

## GPU Proof

<!-- GPU-affecting PRs only (see docs/gpu-proof.md): paste the proof.txt from
`python scripts/real_model_gate.py --model lerobot/smolvla_base --strict --proof-out proof.txt`
here in a fenced text block. CI parses it from the base ref and fails fast
if it is absent, invalid, or bound to a different SHA than the PR head. -->

## Coverage

Before (base commit): <!-- tests, total branch coverage, statements/branches -->

After: <!-- tests, total branch coverage, statements/branches -->

Patch coverage: <!-- percentage of changed executable lines covered -->

## Checklist

- [ ] Tests cover the success path, fallback path, and invalid or boundary inputs
- [ ] A regression test was added for the bug being fixed (if applicable)
- [ ] `python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing --cov-report=xml` passes
- [ ] `diff-cover coverage.xml --compare-branch origin/main --fail-under=95` passes
- [ ] Total coverage is at or above the base branch and the configured floor
- [ ] The `policy` job passes
- [ ] No test was skipped or xfailed to make CI pass
- [ ] No numerical threshold was loosened
- [ ] No target operator support was removed
- [ ] Documentation was updated if behaviour, commands, or policy changed
