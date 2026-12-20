### Fixed
- Added a `dynamo=False` ONNX export fallback in `_export_subgraph_to_onnx()` (`src/markat/ponnx/exporter.py`) when `torch.onnx.export(..., dynamo=True)` fails on unsupported ATen ops such as `aten._is_all_true` in `PekingU/rtdetr_v2_r18vd` (MKT-1838, #679).
