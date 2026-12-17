### Added

- MKT-1601 (Refs #330): Monotone boolean-circuit core reduction preprocessor
  (`reduce_core` in `crates/markat-egraph/src/extract_dag.rs` and mirrored in
  `src/markat/egraph/extract.py`). Before hitting the `MAX_EXACT_NODES = 500`
  greedy fallback cliff, `solve_single` now iteratively prunes non-groundable
  (cyclic-only) e-nodes, unreachable classes/e-nodes from `roots`, and
  dominated e-nodes (including cascading unreachability), allowing oversized
  islands whose core is `<= 500` nodes to solve exactly (`Mode::Exact` /
  `Mode::Tree`) while preserving `class_bytes` and deterministic tie-breaking.
