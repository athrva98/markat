### Fixed & Improved
- **`ponnx` multi-hop cast push-through & internal cast elimination:** Extended `_eliminate_redundant_cast_pairs` in `markat.ponnx.materializer` with:
  - `low_prec_tensors` dtype inference so unnamed internal `Cast(fp16/bf16 -> fp32)` nodes from per-node precision candidates are cancelled alongside boundary `_exit_cast_*` nodes.
  - Multi-hop forward-available / backward-live dataflow across `Div`, `Resize`, `Softmax`, and existing neutral ops, plus non-mutating FP32→FP16/BF16 initializer clones for `Add`/`Sub`/`Mul`/`Div`/`Concat`.
  - Measured on real `timm/repvit_m1.dist_in1k`: `total_casts` dropped **154 → 58 (-62.3%)**, `exit_casts` **16 → 5**, `entry_casts` **16 → 6**, total nodes **775 → 675 (-100)**.
- **`export_ponnx` kwarg `F.linear` lifting:** Handled `F.linear(x, weight=w, bias=b)` keyword arguments in `_lift_site_to_egraph`, fixing `IndexError` on `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` (`sites=15, groups=4, candidates=30`).
