### Added

- MKT-1408: Rust line-coverage gate in the `cargo` CI job. The job now
  installs cargo-llvm-cov (`taiki-e/install-action@cargo-llvm-cov`, matching
  the 0.8.7 used for the baseline measurement) plus the `llvm-tools-preview`
  rustup component, runs `cargo llvm-cov` over the `crates/markat-egraph`
  Rust tests with `--fail-under-lines 73`, and uploads the full text report
  as the `rust-coverage` artifact. The floor is the measured Rust-only
  baseline (73.08% total lines, 4367/5976) rounded down to the nearest
  integer, so the gate blocks regressions without requiring coverage that
  does not exist yet; per-file closure toward 95% is tracked in #410, #412,
  #413, #415, #416, #418, #419 and #421, and the floor ratchets up as those
  land. The instrumented run selects the lib unit tests plus the engine,
  extract_dag and slots integration tests explicitly, excluding
  `tests/benchmark.rs` (its 15 ms wall-clock threshold is invalidated by
  coverage instrumentation and remains gated by the plain `cargo test`
  step; excluding it changes the measured baseline by zero lines).
