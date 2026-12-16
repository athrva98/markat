### Fixed

- Deduplicated structurally identical per-layer RoPE and attention-mask boundary cuts in `loop_hoister` even when they read distinct equal-valued static `get_attr` buffers or use `cumsum`/`tril`/`triu`/`type_as`/`lift_fresh_copy`/`new_*`/`bitwise_*` pure ops (#257).
