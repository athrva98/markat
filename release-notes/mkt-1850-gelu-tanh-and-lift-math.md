### Added
- Added native Tier-1 Shrinking Rust e-graph rules `decomposed_gelu_tanh_to_gelu`, `add_self_to_mul_two`, `exp_log_cancel`, and `neg_mul_right` to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs` (149 total native e-graph rules) (MKT-1850, #698).
- Lifted and materialized `pow`, `sqrt`, `rsqrt`, `exp`, and `log` in `src/markat/ponnx/exporter.py` so the new MKT-1849/1850 strength-reduction, cancellation, and GELU-tanh fusion rules fire directly inside `.ponnx` (MKT-1850, #698).
