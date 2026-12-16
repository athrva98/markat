### Added

- Structural re-parameterization pass (`parallel_conv2d_collapse`) in `fold_affine_norms` to collapse parallel `Conv2d` + `Conv2d`/`BatchNorm2d`/identity branches (RepVGG / FastViT style) into a single `Conv2d`.
- Single-operation trailing static per-channel scale (`per_channel_scale_fold`) absorption into `Conv1d`/`Conv2d`/`Conv3d`/`ConvTranspose2d`/`Linear` for LayerScale-style patterns.
- Duplicate-target deduplication in `fuse_horizontal_linears` so repeated calls to the same `nn.Linear` on the same input are CSE-shared instead of duplicating weights.
- Complete 101-architecture CI-gating corpus (`arch01_repvgg_block` through `arch101_cross_target_dialect`) with pinned graph-level manifests, Rust e-graph parity checks, and ONNX Runtime execution gates.
