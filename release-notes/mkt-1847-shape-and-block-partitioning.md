### Fixed
- Populated empty `tensor_type.shape` via `SetInParent()` in `_make_value_info()` (`src/markat/ponnx/exporter.py`) so `onnx.checker` accepts shapeless boundary value infos (fixes `timm` ViT/DINOv2/DeiT materialization) (MKT-1847).
- Prevented `_group_unclaimed_by_module_scope()` (`src/markat/egraph/choice_partitioner.py`) from collapsing an entire model into a single `ChoiceSite` when all nodes share one top-level wrapper attribute (e.g., `self.inner`, `self.model`) (MKT-1847).
