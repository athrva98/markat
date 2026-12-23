Add zero-calibration per-channel weight-only INT8 QDQ (`"int8_qdq"`) as a third
candidate family alongside FP16 and BF16 in `.ponnx` `ChoiceGraph` exports,
including `w_quant_int8` / `w_quant_int8_scale` symbolic weight recipes with
default x86 AVX2 `vpmaddubsw`-safe scaling (`qdq_safe=True`).
