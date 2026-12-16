### Added

- Structural re-parameterization pass (`parallel_conv2d_collapse`) in `fold_affine_norms` to collapse parallel `Conv2d` + `Conv2d`/`BatchNorm2d`/identity branches (RepVGG-style) into a single `Conv2d`.
- Single-operation trailing static per-channel scale (`per_channel_scale_fold`) absorption into `Conv1d`/`Conv2d`/`Conv3d`/`ConvTranspose2d`/`Linear` for LayerScale-style patterns.
- Wave 1 of the 101-architecture optimization corpus (`arch01_repvgg_block` through `arch10_cond_early_exit`) with pinned graph-level manifests and ORT parity gates.
