# MKT-1802: Stratified Rule Tiers & Saturation Budget Isolation

- Partitioned e-graph rewrite rules into **Tier 1** (directed collapse / unconditional shrinking rules) and **Tier 2** (choice-preserving / hardware-ambiguous tactic rules) across Rust (`crates/markat-egraph`) and Python (`markat.egraph.scheduler`, `markat.egraph._rs_bridge`).
- Added `saturate_stratified` (and `saturate_stratified_report` in Rust) to run Tier-1 collapse to fixed point under its own budget before running Tier-2 tactics under isolated node and iteration budgets, preserving deterministic integer-only budget control.
