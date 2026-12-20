### Added
- Evaluated a uniform all-top-candidate seed (`{gid: num_candidates[gid] - 1}`) in Stage-2 `resolve_whole_graph()` when `len(group_ids) >= 2` so multi-group models eliminate internal boundary `Cast` round-trips in a single step (MKT-1848).
