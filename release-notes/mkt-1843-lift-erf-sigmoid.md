### Added
- Lifted `F.sigmoid`, `torch.erf`, and `torch.special.erf` in `_lift_site_to_egraph()` and materialized `erf` in `_materialize_candidate_fx()` so native Rust `decomposed_silu_to_silu` and `decomposed_gelu_to_gelu` fusion rules fire inside `.ponnx` (MKT-1843).
