### Removed
- Removed dead, zero-caller legacy modules and their orphaned tests:
  - `src/markat/egraph/fidelity_gate.py` (and re-exports from `markat.egraph.__init__`) and `tests/test_aot_fidelity_gate.py`
  - `src/markat/quantization/equational_quarot.py` and `tests/test_equational_quarot.py`
  - `src/markat/quantization/ponnx_choices.py` (and re-exports from `markat.quantization.__init__`) and `tests/test_quant_ponnx_choices.py`
- Updated `README.md` and `AGENTS.md` to remove stale references to `MARKAT_EGRAPH=python`, `unified_egraph_mode=False`, and deleted legacy pass functions.
