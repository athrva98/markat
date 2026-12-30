### Fixed

- Deduplicated per-layer RoPE, attention-mask, and CSE-merged alias boundary cuts in `loop_hoister` by resolving `prims.*` target names (e.g. `convert_element_type`), whitelisting deterministic pure ops (`cumsum`, `cumprod`, `bitwise_*`, `__and__`/`__or__`/`__xor__`/`__invert__`, `tril`, `triu`, `new_*`, `lift_fresh_copy`, `type_as`, `convert_element_type`), collapsing exact duplicate pure `fx.Node` scene outputs, and matching equal-valued unmutated `get_attr` buffers by tensor contents (#257).
