### Added
- Added zero-duplication `w_cast_fp16` and `w_cast_bf16` weight recipe ops in `markat.ponnx.schema` and `markat.ponnx.materializer` (MKT-1839, #682).
- Added `_eliminate_redundant_cast_pairs()` in `markat.ponnx.materializer` to eliminate boundary `Cast(low->fp32) -> Cast(fp32->low)` round-trips when adjacent `ChoiceSite`s select the same reduced precision (MKT-1839, #682).
- Added whole-site FP16/BF16 precision candidate generation (`enable_precision_choices`, `precision_choices`) in `export_ponnx()` stacked atop the best structural e-graph candidate (MKT-1839, #682).
