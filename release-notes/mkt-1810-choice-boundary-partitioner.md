### Added

- MKT-1810 (Fixes #596): Added `markat.egraph.choice_partitioner` (`ChoiceSiteSpec`
  and `partition_choice_sites`) to partition FX graphs into coarse, convex,
  fusion-clean choice sites around MLP, attention, conv-norm-act, and
  multistream blocks without splitting declared `target_profile` epilogue
  producer-consumer edges, and tied isomorphic repeated blocks from
  `markat.passes.block_templates` to a shared deterministic `choice_group_id`.
