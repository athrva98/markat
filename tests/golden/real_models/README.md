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

Numerical fidelity is deliberately **not** part of the golden: SQNR,
relative L2, and cosine depend on BLAS/thread/platform numerics.
`tests/test_real_models.py` asserts fidelity as thresholds (relative
L2 <= 1e-5, cosine >= 0.99999) plus shape-exact parity against the
original model at `atol=1e-5`.

Regenerate all three after an intended change (with `PYTHONHASHSEED=0`,
matching CI):

```shell
PYTHONHASHSEED=0 MARKAT_UPDATE_GOLDENS=1 python -m pytest -q tests/test_real_models.py
```

The goldens depend on the exact traced graph of the pinned dependency
versions (`torch==2.13.0`, `torchvision==0.28.0` — the versions CI
installs from the PyTorch CPU index); upgrading either requires
regenerating them.

The goldens intentionally exclude node names, weight values, and `gm.code`;
they catch pass/graph regressions, not formatting.

Regeneration log:

- MKT-1359 (`vit_b_32.json` only): `before`/`after` `estimated_flops`
  -768.0 and `estimated_memory_bytes` -5683.2, and nothing else. MKT-1349
  registered `expand` as a layout-only descriptor, so the cost model prices
  ViT's class-token `expand` (stamped `(1, 1, 768)`) at 0 FLOPs /
  0.15 x out_bytes instead of the unknown-op fallback (768 FLOPs and
  in+out bytes, 6144.0 -> 460.8). Node, module, and rewrite entries are
  unchanged; parity is exact (relative L2 0.0, cosine 1.0).
