### Added

- Extended `fold_affine_norms` in `src/markat/passes/folding.py` to absorb `GroupNorm` / `InstanceNorm` (`affine=True`) scale/bias into exclusively-1x1 `Conv2d` (`padding=0, groups=1, dilation=1`) consumers (`groupnorm_affine_absorption`, `instancenorm_affine_absorption`) and static per-channel residual `add` shifts into single-use `nn.Linear` consumers (`linear_residual_shift_absorption`), and re-pinned `arch34_poolformer_meta` and `arch12_convnextv2_grn` (MKT-1707, Fixes #543).
