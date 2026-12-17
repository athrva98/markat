### Added

- MKT-1703 (Fixes #539): Add shape-, dtype-, and nonfinite-guarded algebraic
  add/sub cancellation rules (`add_sub_cancel_right`, `add_sub_cancel_left`,
  `sub_add_cancel_right`, `sub_add_cancel_left`) and common finite scalar
  factoring (`common_scalar_factor`) to `crates/markat-egraph/src/rules.rs`
  and classify them as `Shrinking` in `scheduler.rs` / `scheduler.py`,
  unlocking cancellation on `arch34_poolformer_meta` (`-2` nodes, `-2048` FLOPs)
  and factoring on `arch64_rwkv6_wkv` (`-1` node delta, `-96` FLOPs).
