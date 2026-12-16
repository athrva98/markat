### Added

- Blocking 95% Rust line/region/patch coverage gate (`cargo-llvm-cov` +
  `diff-cover`), strict panic-free Clippy (`crates/markat-egraph/clippy.toml`),
  and monotonic Python+Rust total coverage ratchet against `origin/main` via
  `coverage_baseline.json` and `scripts/coverage_ratchet.py` (MKT-1413, #493).
