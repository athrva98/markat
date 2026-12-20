### Fixed
- Serialized `torch.bfloat16` materialized weight recipes via raw `uint16` bytes in `src/markat/ponnx/materializer.py` instead of calling `.numpy()` (fixes `TypeError: Got unsupported ScalarType BFloat16` on Google Cloud TPU `v5e1`/`v6e1`) (MKT-1851).
