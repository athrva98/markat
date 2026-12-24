# Scope & Limitations

- **Unit-test fixtures vs real-weight registry:** The CI unit-test suite uses synthetic modules plus `torchvision` architectures (`ResNet-18`, `ConvNeXt-Tiny`, `ViT-B/32`) with random initialization; real pretrained Hugging Face and AV/robotics accelerator measurements are tracked separately in [Model Registry](../model_registry.md).
- **Copy-on-write state sharing:** Ingestion, export, and quantization planning share registered parameter and buffer storage copy-on-write. Treat the source model as read-only while its compiled graph is alive.
- **CPU-only CI:** TensorRT, QNN, and OpenVINO profiles are validated in CI via operator capability audits and ONNX structure, not by executing on those hardware accelerators.
- **Sampled numerical equivalence:** Fidelity is measured via SQNR, relative L2, and cosine similarity on sampled inputs rather than formal equivalence proofs.
- **Local e-graph islands:** E-graph saturation operates locally on algebraic islands (`einsum`, `cat`, static `getitem` slices, `split`/`chunk` projections, and `1x1` `conv2d` contractions), not as a whole-program superoptimizer.
- **Bounded DAG extraction:** Minimum-cost DAG extraction uses exact branch-and-bound up to 500 candidate e-nodes per component (8,192 expansions by default) and falls back deterministically to a single-payment greedy heuristic beyond that (`mode="greedy"`, `exact=False`). Without `markat._egraph_rs`, the e-graph pass declines with `egraph_declined_missing_extension`.
- **Bounded static scan unrolling:** Unrolling covers top-level `scan` regions with a single init leaf, a single `xs` leaf, no additional inputs, `reverse=False`, and `1 <= K <= 20`. Larger, symbolic, nested, or multi-leaf scans remain as ONNX `Scan`.
- **External data:** Externalization applies to initializer tensors when `output_path` is provided; custom-plugin (`markat::BlockSparseAttention`) exports remain single-file.
