# Compilation Pipeline

Markat compiles PyTorch models through a staged pipeline configured by `SimplificationConfig`:

```text
Ingest -> Metadata -> Canonicalize -> Stream Batching -> Attention Specialization
  -> Higher-Order Regions -> Algebraic E-Graph -> Cleanup -> Structured Weights
  -> Mixed Precision -> ONNX / QDQ Export
```

## Pipeline Stages

| Stage | Primary Entry Points | Summary |
|---|---|---|
| **Ingest** | `ingest_model`, `ingest_from_safetensors` | Normalizes `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, and `torch.export.ExportedProgram` into an eval-mode `GraphModule`; optionally streams `safetensors` shards into `meta`-device modules. |
| **Metadata** | `propagate_metadata` | Runs concrete `ShapeProp` when example inputs are provided, or symbolic shape and constant-provenance propagation otherwise. |
| **Canonicalize** | `canonicalize_graph` | Normalizes layout, selection, and copy `call_method` / ATen overloads (`view`, `reshape`, `transpose`, `permute`, `flatten`, `split`, `chunk`, `contiguous`, `clone`) onto canonical `call_function` forms and elides inference `detach` and no-op `contiguous` nodes. |
| **Stream batching** | `vectorize_isomorphic_streams` | Packs identical sensor/camera stems (including `ConvTranspose2d`, `GroupNorm`, `InstanceNorm2d`, `RMSNorm`, `interpolate`, and `grid_sample`) into batched execution. |
| **Attention** | `BlockSparseAttention`, `DecomposedFastAttention` | Recognizes `nn.MultiheadAttention`, functional SDPA, and decomposed `baddbmm -> softmax -> bmm` patterns and lowers them to block-sparse, causal, or unmasked fast paths. |
| **Regions** | `discover_regions`, `transform_regions`, `unroll_scan_regions` | Recursively simplifies nested `GraphModule` bodies behind `torch.cond`, `scan`, and `while_loop`, and unrolls bounded static top-level scans (`1 <= K <= 20`) on profiles that forbid ONNX `Scan`/`Loop`. |
| **Algebra** | `run_hierarchical_egraph_simplification` | Detects isomorphic repeated module stacks with Weisfeiler-Lehman structural hashes, saturates one representative per template in the Rust e-graph engine, and extracts the minimum-cost DAG with single payment for shared e-classes. |
| **Cleanup** | `fold_constants`, `fold_affine_norms`, `fuse_horizontal_linears`, `eliminate_identities_and_cse` | Folds compile-time constants, Conv/ConvTranspose + BatchNorm, LayerNorm/RMSNorm affines, horizontal sibling Linears, and dead/duplicate nodes. |
| **Structured weights** | `BlockDiagonalLinear`, `LowRankLinear` | Specializes exact block-diagonal Linears into batched block GEMMs and low-rank Linears via SVD when energy and FLOP thresholds are met. |
| **Precision** | `run_mixed_precision_quantization` | Applies SmoothQuant channel migration, optional Hadamard/QuaRot rotations, optional AWQ scaling and GPTQ, and knapsack-based per-layer scheme selection with an end-to-end SQNR guardrail. |
| **Export** | `export_onnx`, `export_hoisted_bundle` | Emits ONNX/QDQ with capability gating, execution-provider and fusion audits, ONNX Runtime parity, and multi-rate robotics bundles. |
