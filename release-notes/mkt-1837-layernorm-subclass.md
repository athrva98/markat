### Fixed
- Handled `nn.LayerNorm` subclasses (such as `timm`'s `LayerNorm`) in `_extract_baseline_fx_subgraph()` by checking `LayerNorm2d` first and then `isinstance(mod, nn.LayerNorm)` instead of strict `type(mod) is nn.LayerNorm` (MKT-1837, #678).
