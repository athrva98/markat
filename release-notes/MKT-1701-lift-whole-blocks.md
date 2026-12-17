### Added

- MKT-1701 (Refs #329): Lifted `rms_norm_functional` (`F.rms_norm`,
  `aten.rms_norm.default`) and `group_norm_functional` (`F.group_norm`,
  `aten.group_norm.default`) as first-class whole-block e-nodes in
  `src/markat/ir/ops_registry.py`, `src/markat/egraph/pass_runner.py`,
  `src/markat/passes/block_templates.py`, and `crates/markat-egraph/src/cost.rs`,
  with concrete shape/dtype guards and fail-closed decline diagnostics.
