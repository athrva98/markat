### Added

- MKT-1603 (Refs #330): Bounded branch-and-bound extraction beyond
  `MAX_EXACT_NODES = 500` (up to `MAX_EXACT_NODES * BOUNDED_SEARCH_MULTIPLIER`
  = 2,000 candidate e-nodes under `MAX_EXACT_EXPANSIONS`) in
  `crates/markat-egraph/src/extract_dag.rs`, returning `search.best_selection` /
  `search.best_total` (strictly `<= greedy_total`) with the tighter
  Lagrangian root lower bound on timeout, plus `Solution.optimality_gap` in
  both Rust and `src/markat/egraph/extract.py`.
