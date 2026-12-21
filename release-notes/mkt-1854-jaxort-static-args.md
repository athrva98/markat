### Fixed
- Disabled `jaxort_only_allow_initializers_as_static_args` before calling `jaxonnxruntime.call_onnx_model()` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) so `Cast` operators on BF16/FP16 site boundaries execute cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1854).
