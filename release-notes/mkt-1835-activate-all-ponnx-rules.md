### Added
- Activated all native e-graph rule suites (`unified_ported_rule_names`, `affine_fold_rule_names`, `idiom_structured_rule_names`, `multistream_zipper_rule_names`, and `sdpa_head_rule_names`) in `export_ponnx()` and wired `profile.hardware` into its `RooflineCostModel` (MKT-1835, #676).
