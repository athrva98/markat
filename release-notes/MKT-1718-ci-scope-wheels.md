### Fix
- Updated `scripts/ci_scope.py` (`compute_ci_scope` and `WHEELS_TRIGGER_FILES`) so `run_wheels` is enabled for `src/markat/`, `tests/corpus/`, `tests/test_optimization_corpus.py`, `tests/test_egraph_algebra.py`, and `tests/test_rules_guards.py` in addition to `crates/` and `tests/test_egraph_rs_*` (MKT-1718).
- Documented in `AGENTS.md` that any failing `wheels` matrix check (including `wheels (macos-arm64)` and `wheels (linux-aarch64)`) blocks merge.
