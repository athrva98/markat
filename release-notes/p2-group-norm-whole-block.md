### Added
- **Whole-block `group_norm` pricing & lifting in the Rust e-graph engine:**
  - Added `"group_norm"` pricing in `crates/markat-egraph/src/cost.rs` alongside `layer_norm`, `rms_norm`, and `batch_norm` (re-porting the `group_norm` part of closed PR #554).
  - Added exact `type(mod) is nn.GroupNorm` lifting and `F.group_norm` extraction in `src/markat/egraph/pass_runner.py` (preserving affine and non-affine modes with numerical parity).
