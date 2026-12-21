### Fixed
- Preserved literal `bool` `is_causal` kwargs when extracting `F.scaled_dot_product_attention` nodes in `_extract_baseline_fx_subgraph()` (fixes `timm` ViT/DINOv2/DeiT export crash) (MKT-1845).
- Allowed `Cast` nodes inside whole-site FP16/BF16 precision candidates by rewriting `Cast(to=FLOAT)` to the target reduced precision dtype, unlocking precision ChoiceSites on models such as `facebook/detr-resnet-50` (MKT-1845).
