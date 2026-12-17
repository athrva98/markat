### Added

- Added `elide_gqa_repeat_interleave` in `src/markat/structure/specializer.py` (wired into `_specialize_attention_candidates` and `MarkatSimplifier.simplify`) to elide redundant K/V `repeat_interleave(n_rep, dim=1)` and `unsqueeze(2) -> expand -> reshape` GQA head-replication into native `F.scaled_dot_product_attention(..., enable_gqa=True)` (with ONNX dynamo export parity), and re-pinned `arch08_qwen25_gqa_bias` and `arch61_llama3_rope_gqa` (MKT-1711, Fixes #547).
