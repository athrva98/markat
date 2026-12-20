### Fixed
- Preserved `FLOAT32` `Constant` inputs feeding ONNX `Resize` (`roi`/`scales`) inside whole-site FP16/BF16 precision candidates (fixes `Depth-Anything-V2-Small-hf` INVALID_GRAPH on CUDA EP) (MKT-1846).
- Unwrapped `None`/shapeless placeholder `attn_mask` kwargs to `None` when extracting `F.scaled_dot_product_attention` in `_extract_baseline_fx_subgraph()` (fixes `timm` ViT/DINOv2/DeiT `IndexError`) (MKT-1846).
