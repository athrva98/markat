### Fixed
- Added `w_cast_fp16`, `w_cast_bf16`, `w_add`, `w_sub`, `w_mul`, and `w_div` to `SYMBOLIC_WEIGHT_OPS` and `WeightRecipeEvaluator.evaluate_node()` in `src/markat/egraph/lazy_weights.py` so `resolve_ponnx()` Stage-1 screening evaluates reduced-precision and BN-folded weight recipes directly without error (MKT-1844).
