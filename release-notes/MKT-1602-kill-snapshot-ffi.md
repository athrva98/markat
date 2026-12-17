### Changed

- MKT-1602 (Refs #330): Eliminated full-graph `snapshot()` FFI from the hot
  extraction/pricing path in `EGraphEngine.extract_best`
  (`src/markat/egraph/_rs_bridge.py`) by adding
  `RustEGraph.extract_best_native` (`crates/markat-egraph/src/lib.rs`). When
  using the standard cost model over concrete-shape classes, Rust now builds
  the extraction island, prices all candidate e-nodes natively via
  `cost::price_nodes`, runs `extract_dag::solve_island` with the GIL released,
  and materializes only the winning selected e-nodes back to Python (declining
  cleanly to the existing Python mirror path for custom cost functions or
  symbolic shapes).
