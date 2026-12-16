### Added

- Lifted `quantized_decomposed.quantize_per_tensor.default` and `quantized_decomposed.dequantize_per_tensor.default` as first-class whole-block e-nodes (`quantize_per_tensor`, `dequantize_per_tensor`) with exact scale/zero_point/quant_min/quant_max/dtype/`out_dtype` validation, fail-closed `egraph_qdq_lift_declined` diagnostics, Roofline cost parity in Python and Rust (`crates/markat-egraph/src/cost.rs`), and block-template signature support (MKT-1703, Refs #329).
