### MKT-1806: Multi-Stream Zipper E-Graph Rules & Unified `MarkatSimplifier` Mode

- Added 10 Tier-2 Bridge e-graph rules (`MULTISTREAM_ZIPPER_RULE_NAMES`) in `markat-egraph` implementing bidirectional `[op(s_i)] <-> unbind(op(stack(s_i)))` over shared-weight whole-block ops (`linear`, `conv1d`, `conv2d`, `layer_norm`, `rms_norm`, `whole_block`), preserving distinct-weight (MKT-1307 F4), mutation, hook, and protected-pattern guards.
- Added `unified_egraph_mode: bool = False` on `AlgebraicConfig` and `SimplificationConfig` and wired unified single-e-graph orchestration (`ingest -> stratified Tier 1 -> Tier 2 saturation -> extraction -> splice`) in `MarkatSimplifier` while keeping legacy mode (`unified_egraph_mode=False`) intact.
