### Fixed & Improved
- **`ponnx` multi-hop cast push-through & internal cast elimination:** Extended `_eliminate_redundant_cast_pairs` in `markat.ponnx.materializer` with:
  - `low_prec_tensors` dtype inference so unnamed internal `Cast(fp16/bf16 -> fp32)` nodes from per-node precision candidates are cancelled alongside boundary `_exit_cast_*` nodes.
  - Multi-hop forward-available / backward-live dataflow across `Div`, `Resize`, `Softmax`, and existing neutral ops, plus non-mutating FP32→FP16/BF16 initializer clones for `Add`/`Sub`/`Mul`/`Div`/`Concat`.
  - Measured on real `timm/repvit_m1.dist_in1k`: `total_casts` dropped **154 → 58 (-62.3%)**, `exit_casts` **16 → 5**, `entry_casts` **16 → 6**, total nodes **775 → 675 (-100)**.
- **`export_ponnx` kwarg `F.linear` lifting:** Handled `F.linear(x, weight=w, bias=b)` keyword arguments in `_lift_site_to_egraph`, fixing `IndexError` on `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` (`sites=15, groups=4, candidates=30`).
- **Silent `BatchNormAct2d` activation drop fix:** Restricted `BatchNorm` e-graph lifting in `markat.ponnx.exporter` and `markat.egraph.pass_runner` to exact `type(mod)` matches, and explicitly preserved `mod.act` in `_extract_baseline_fx_subgraph` (loudly refusing unknown stateful subclasses). Verified on `timm/mobilenetv4_conv_medium.e500_r256_in1k`:
  - FP32 baseline: `SQNR -587.18 dB (max_abs 1.27e+30)` → **`SQNR 127.33 dB (cos 1.000000, max_abs 5.25e-06)`**.
  - FP16 `cand_last`: `NaN` → **`SQNR 52.47 dB (cos 1.000000, max_abs 2.79e-02)`**.
