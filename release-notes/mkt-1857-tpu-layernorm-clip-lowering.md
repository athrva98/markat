### Added
- Added `_lower_unsupported_ops_for_jaxort()` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) decomposing `LayerNormalization` and `Clip` into XLA-native `ReduceMean`/`Sub`/`Mul`/`Add`/`Sqrt`/`Div` and `Max`/`Min` ops so transformers (`dinov2`, `siglip`, `deit`, `vit`, `segformer`) and mobile CNNs (`mobilenet_v2`, `mobilevit`) execute on Google Cloud TPU `v5e1`/`v6e1` (MKT-1857).
