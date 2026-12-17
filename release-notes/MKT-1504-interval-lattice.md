### Added

- MKT-1504 (Refs #331): Add an interval range lattice (`[lo, hi]` with
  `NaN`/`Inf`-safe semilattice join and element-preserving propagation) to
  `ClassMeta` in both Python (`markat.egraph.core`) and Rust (`markat-egraph`),
  along with overflow-, subnormal-, and cancellation-safe floating-point
  reassociation guards gating Tier-1 associativity rules (`add_const_assoc`,
  `mul_const_assoc`, `matmul_assoc_right`, `matmul_assoc_left`, and
  `matmul_*_assoc_*`).
