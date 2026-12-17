### Added

- Added gray-box EP profiler attribution (`parse_ort_profile_trace`, `parse_trtexec_profile_trace`, `attribute_timings_to_sites`) and regularized ridge-regression `OnlineCostSurrogate` over 5-axis `CostVec` features in `markat.benchmark.profiler_attribution`, with clean Stage-1 latency-share fallback when `profile_trace_opt` is absent or unparseable (MKT-1819).
