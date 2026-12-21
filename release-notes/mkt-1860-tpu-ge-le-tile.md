### Added
- Lowered ONNX `GreaterOrEqual` (`Not(Less(a, b))`), `LessOrEqual` (`Not(Greater(a, b))`), and static-repeat `Tile` (repeated `Concat` along each axis with `repeat > 1`) inside `_lower_unsupported_ops_for_jaxort()` (`src/markat/benchmark/oracle.py`) to unblock `dinov2-base`, `dinov2-small`, `deit-tiny`, and `siglip-base` on Google Cloud TPU `v5e1`/`v6e1` (MKT-1860).
