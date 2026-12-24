### Fixed
- Made Stage-2 parity verification in `src/markat/resolve/stage2.py` fall back to `CPUExecutionProvider` when a custom execution provider fails and fail closed (incrementing `rejected_for_parity`) when a candidate cannot be verified against a successful baseline run.
- Hardened `_eliminate_redundant_cast_pairs` in `src/markat/ponnx/materializer.py` so `low_prec_tensors` checks matching float input dtypes on `Pad`, `Clip`, and `Pow`, and `_prec_of_exit_cast` ignores `_exit_cast_{fp16,bf16}_to_fp32` suffixes when the source is a known `FLOAT` initializer.
