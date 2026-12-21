### Fixed
- Retained the evaluated uniform all-top-candidate seed in Stage-2 `resolve_whole_graph()` and guarded against drifting slower than it (fixes `apple/mobilevit-small` losing its `1.35x` uniform FP16 speedup to coordinate-descent drift) (MKT-1856).
