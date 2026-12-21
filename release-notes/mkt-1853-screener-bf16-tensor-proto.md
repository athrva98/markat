### Fixed
- Serialized `torch.bfloat16` tensors via raw `uint16` bytes in `_to_tensor_proto()` (`src/markat/resolve/screener.py`) so Stage-1 screening handles BF16 recipes cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1853).
