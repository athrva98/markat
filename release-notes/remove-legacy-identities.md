### Removed
- Removed the deprecated legacy Python identity-folding pass `src/markat/passes/identities.py` (`eliminate_aten_scalar_identities`) and its duplicate unit tests; control-flow region subgraphs (`torch.cond` / `while_loop` / `scan`) now run through the Rust e-graph engine (`run_egraph_simplification`).
- Removed the shadowed duplicate `_is_protected_target` helper from `src/markat/passes/folding.py`.
- Removed `tests/test_legacy_deprecation.py`, `_LEGACY_MODE_DEPRECATION_MSG` and `unified_egraph_mode=False` deprecation warnings from `config.py` / `simplifier.py`, and the ignored `MARKAT_EGRAPH=python` compatibility shim from `_rs_bridge.py` (`MARKAT_EGRAPH` now accepts only unset or `rust`).

### Docs
- Replaced the stale `0.4.1` CPU-only random-weights table in `docs/acceleration.md` with the verified `0.5.0` `.ponnx` ChoiceGraph benchmark report across Tesla T4, NVIDIA L4, and Google TPU `v5e1`.
- Rewrote `docs/user-guide/pipeline.md` to document the `.ponnx` ChoiceGraph + stratified Rust e-graph + two-stage resolver pipeline.
- Cleaned stale `lower_4d_linear_to_conv1x1` / `vectorize_sinusoidal_pe` references from `README.md` and `tests/corpus/manifests.py`.
