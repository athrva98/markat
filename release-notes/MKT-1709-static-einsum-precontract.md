### Added

- MKT-1709 (Fixes #545): Add compile-time pre-contraction of static
  `get_attr` tensor operands in linear `torch.einsum` and `einsum -> einsum`
  chains (`precontract_static_einsum` in `markat.passes.folding`), gated by
  concrete shape/dtype/device/finiteness checks, `_MAX_PRECONTRACT_ELEMS`,
  strict runtime FLOP reduction, `skip_rewrites`, and
  `protected_module_patterns`.
