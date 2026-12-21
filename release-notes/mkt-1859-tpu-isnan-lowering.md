### Added
- Lowered ONNX `IsNaN(x)` to `Not(Equal(x, x))` inside `_lower_unsupported_ops_for_jaxort()` (`src/markat/benchmark/oracle.py`) so `dinov2-small`/`dinov2-base` execute cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1859).
