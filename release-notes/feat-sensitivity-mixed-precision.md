### Stage-2 Per-Site Sensitivity-Guided Mixed Precision & Strict Monotonicity

- Added `_find_parity_safe_fast_seed` deterministic binary-split group bisection in `markat.resolve.stage2` (with canonical-tuple caching and `max_parity_bisect_probes` cap, default `24`, without consuming latency evaluation budget). When a fast seed (`c_init`, `c_uniform_top`, `c_uniform_base_prec`, or any `extra_seed`) fails the active parity gate while `c_base` passes, bisection isolates only the parity-breaking outlier groups, reverts them to FP32 baseline (`0`), and benchmarks the resulting mixed-precision candidate as a high-priority Stage-2 seed.
- Exposed `bisect_probes_used: int = 0` on `Stage2ResolutionResult` and `max_parity_bisect_probes: int = 24` on `resolve_whole_graph`.
- Wired `extra_seeds`, `allowed_candidates_by_group`, and sensitivity bisection into `_resolve_whole_graph_disk_backed` so disk-backed 1B–3B models receive identical seeding, pruning, and mixed-precision recovery as in-memory models.
- Tightened `_violates_monotonicity_floor` and final floor validation to enforce strict median improvement (`p50_ms < baseline.p50_ms`) plus statistical significance for non-baseline winners.
