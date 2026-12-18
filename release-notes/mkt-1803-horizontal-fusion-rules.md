# MKT-1803: Horizontal Sibling Linear & Conv1d/Conv2d Fusion Rewrite Rules

- Added Tier-2 horizontal sibling fusion rules (`horizontal_linear_fuse`,
  `horizontal_linear_bias_fuse`, `horizontal_conv1d_fuse`,
  `horizontal_conv1d_bias_fuse`, `horizontal_conv2d_fuse`,
  `horizontal_conv2d_bias_fuse`) in `crates/markat-egraph/src/rules.rs` and
  classified them as `RuleTier::Tier2` (`RuleClass::Bridge`) in both Rust and
  Python schedulers.
- Non-destructively emits `slice(linear(x, w_cat(...)))` and
  `slice(conv1d/conv2d(x, w_cat(...)))` alongside the original unfused sibling
  nodes, enforcing mixed-bias zero-bloat guards (MKT-1713) and protected-module
  guards (MKT-230).
- Exposed `horizontal_fusion_rule_names()` and `set_protected_patterns()` on
  `RustEGraph` / `EGraphEngine` and added `linear` pricing/evaluation support.
