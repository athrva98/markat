### Removed
- Removed the deprecated legacy Python identity-folding pass `src/markat/passes/identities.py` (`eliminate_aten_scalar_identities`) and its duplicate unit tests; control-flow region subgraphs (`torch.cond` / `while_loop` / `scan`) now run through the Rust e-graph engine (`run_egraph_simplification`).

### Docs
- Replaced the stale `0.4.1` CPU-only random-weights table in `docs/acceleration.md` with the verified `0.5.0` `.ponnx` ChoiceGraph benchmark report across Tesla T4, NVIDIA L4, and Google TPU `v5e1`.
