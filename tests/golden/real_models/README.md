# Real-model goldens

Checked-in structural signatures of `markat.simplify` output for three real
torchvision architectures, built with random weights (`weights=None`, no
downloads) and a fixed seed:

| Golden file        | Model                                        | Input        |
| ------------------ | -------------------------------------------- | ------------ |
| `resnet18.json`    | `torchvision.models.resnet18`                | `1x3x128x128` |
| `convnext_tiny.json` | `torchvision.models.convnext_tiny`         | `1x3x128x128` |
| `vit_b_32.json`    | `torchvision.models.vit_b_32(image_size=128)` | `1x3x128x128` |

Each signature contains:

- `nodes`: every graph node except placeholder/output, in graph order —
  `op`, canonical target (operator-registry name when registered, module
  type + config for `call_module`, shape/dtype for `get_attr`,
  `module.qualname` otherwise), output `shape`, `dtype`, and the
  `static_const` flag. Generated node names are excluded.
- `modules`: sorted (type, config, count) inventory of the modules invoked
  by the optimized graph.
- `rewrites`: sorted `(phase, rule, count)` aggregation of the rewrite
  events emitted during simplification.
- `before` / `after`: cost-model stats (`num_nodes`, `num_call_ops`,
  `estimated_flops`, `estimated_memory_bytes`, `parameter_bytes`).
- `fidelity`: SQNR (bucketed to 5 dB so thread-count and BLAS variation
  between machines do not flip the golden), relative L2 and cosine
  (6 decimal places).

Regenerate all three after an intended change:

```shell
MARKAT_UPDATE_GOLDENS=1 python -m pytest -q tests/test_real_models.py
```

The goldens intentionally exclude node names, weight values, and `gm.code`;
they catch pass/graph regressions, not formatting. Numerical parity against
the original model is asserted separately in `tests/test_real_models.py`
(`atol=1e-5`), so the fidelity entries are informative context rather than
the primary numeric gate.
