### Added

- Added `lower_4d_linear_to_conv1x1` in `src/markat/passes/fusion.py` (wired into `MarkatSimplifier.simplify`) to lower 4D `flatten(2) -> transpose(1, 2) -> Linear -> transpose(1, 2) -> reshape(B, C_out, H, W)` chains to equivalent `nn.Conv2d(C_in, C_out, kernel_size=1)` modules, and re-pinned `arch15_segformer_mixffn` (`node_delta: 0 -> -14`) (MKT-1705, Fixes #541).
