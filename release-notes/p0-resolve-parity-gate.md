### Added
- **Candidate output finiteness & optional parity gate in `resolve_ponnx()` / `resolve_whole_graph()`:**
  - Enabled by default (`check_output_finite=True`), rejecting any candidate producing `NaN` or `Inf` floating-point outputs (e.g. FP16 overflow on `google/efficientnet-b3`) and falling back cleanly to baseline candidate `0`.
  - Added optional `min_sqnr_db` and `min_cosine` floors against baseline candidate `0`.
  - Recorded `rejected_for_parity` on `Stage2ResolutionResult` and `lockfile.metadata`.
