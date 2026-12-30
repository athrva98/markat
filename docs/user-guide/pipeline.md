# Compilation Pipeline

Markat compiles PyTorch and existing ONNX models through the **`.ponnx` ChoiceGraph compiler** backed by the **stratified Rust e-graph engine** (`crates/markat-egraph` / `markat._egraph_rs`):

```text
Ingest -> Metadata -> Canonicalize -> Regions -> Stratified Rust E-Graph
  -> .ponnx ChoiceGraph Export (Pareto ChoiceSites + Weight Recipes)
  -> Two-Stage Target Resolver (Stage-1 Screening + Stage-2 Whole-Graph Tuning)
  -> Locked ONNX Artifact (Monotonicity Floor: L(c*) <= L(c_base))
```

## Pipeline Stages

| Stage | Primary Entry Points | Summary |
|---|---|---|
| **Ingest** | `ingest_model`, `ingest_from_safetensors` | Normalizes `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, and `torch.export.ExportedProgram` into an eval-mode `GraphModule`; optionally streams `safetensors` shards into `meta`-device modules. |
| **Metadata** | `propagate_metadata` | Runs concrete `ShapeProp` when example inputs are provided, or symbolic shape and constant-provenance propagation otherwise. |
| **Canonicalize** | `canonicalize_graph` | Normalizes layout, selection, and copy `call_method` / ATen overloads onto canonical `call_function` forms and elides inference `detach` and no-op `contiguous` nodes. |
| **Regions** | `discover_regions`, `transform_regions`, `unroll_scan_regions` | Simplifies nested `GraphModule` bodies behind `torch.cond`, `scan`, and `while_loop` through the Rust e-graph engine (`run_egraph_simplification`), and unrolls bounded static top-level scans (`1 <= K <= 20`) on profiles that forbid ONNX `Scan`/`Loop`. |
| **Stratified Rust E-Graph** | `run_hierarchical_egraph_simplification`, `run_egraph_simplification`, `markat._egraph_rs` | Lifts repeated isomorphic stacks into the native Rust e-graph engine (single source of truth for rule tiering, algebraic rewrites, layout rules, and cost pricing) and extracts Pareto-optimal candidates with zero-duplication weight recipes. |
| **ChoiceGraph Export (`.ponnx`)** | `export_ponnx`, `partition_choice_sites`, `validate_ponnx` | Emits an inline ONNX ChoiceGraph containing `ai.markat.choice::ChoiceSite` nodes with baseline candidate `0` plus reduced-precision (FP16/BF16) and structural candidates, attaching lazy weight recipes (`w_ref`, `w_cat`, `w_scale`, `w_bias_shift`, `w_fold_bn`, `w_cast_fp16`, `w_cast_bf16`, etc.). Unique sites run GIL-released Rust e-graph saturation and Pareto-K search in parallel (`num_workers`, or `MARKAT_EGRAPH_THREADS`), while FX extraction and ONNX emission stay strictly sequential in original site order for byte-identical output. |
| **Materialization** | `materialize_onnx` | Resolves lazy weight recipes once, runs fixpoint cast push-through across precision-neutral ops (`_eliminate_redundant_cast_pairs`) so boundary casts collapse cleanly, and emits a standard runnable ONNX graph. |
| **Two-Stage Target Resolver** | `resolve_ponnx`, `resolve_regimes` | Screens candidate choices via Stage-1 successive halving and runs Stage-2 unprofiled (`enable_profiling=False`) whole-graph coordinate descent against a live runtime oracle (`OrtEpOracle`, `TrtexecOracle`, JAX/XLA TPU oracle), enforcing a hard monotonicity floor (`resolved_p50 <= baseline_p50`). |
| **Mixed Precision & Export** | `run_mixed_precision_quantization`, `export_onnx`, `export_hoisted_bundle` | Optional SmoothQuant, Hadamard/QuaRot rotations, AWQ/GPTQ, knapsack scheme selection with SQNR guardrails, capability gating, EP/fusion audits, and multi-rate robotics bundles. |

## Parallelism & Determinism

Markat `1.0.1` adds deterministic, safe-Rust parallelism across three layers with zero `unsafe` code:

- **Intra-rule e-matching (`crates/markat-egraph/src/ematching.rs`):** Parallelizes read-only candidate-class matching across worker threads via `std::thread::scope` when a rule sees enough candidates, merging substitutions in canonical sorted order.
- **Pareto-K extraction (`crates/markat-egraph/src/extract_dag.rs`):** Runs independent scalarized passes in parallel with isolated per-direction expansion budgets on sufficiently large/shared DAG islands.
- **Per-site `.ponnx` search (`export_ponnx(..., num_workers=...)`):** Separates export into sequential FX lifting, parallel GIL-released Rust e-graph search across unique sites (partitioning thread budgets so `workers * inner_threads <= default_egraph_threads()`), and sequential ONNX emission in original site order.

Control thread count via `MARKAT_EGRAPH_THREADS`, `num_threads=` on `EGraphEngine.saturate*` / `extract_pareto_k`, or `num_workers=` on `export_ponnx`.

## Verified Results

See [Model Registry](../model_registry.md) for verified real-weight `.ponnx` ChoiceGraph speedups, numerical parity, and parallel compilation benchmarks across Tesla T4, NVIDIA L4, Google TPU `v5e1`, OpenVINO EP, and MLAS CPU — covering autonomous-vehicle perception/prediction/planning, vision, and dense-prediction models.

## Deprecations & Migration

- **`unified_egraph_mode=False` is deprecated** on `AlgebraicConfig`, `SimplificationConfig`, and `MarkatSimplifier.simplify` and emits a `DeprecationWarning`. Leave `unified_egraph_mode=True` (the default) to run the unified stratified Rust e-graph / `.ponnx` pipeline via `markat.export_ponnx` or `markat.simplify`.
- **Direct external calls to legacy `markat.passes.*` functions** (`fold_affine_norms`, `fuse_horizontal_linears`, `fuse_horizontal_convs`, `eliminate_identities_and_cse`) are deprecated and emit a `DeprecationWarning`. Invoke `markat.simplify` or `markat.export_ponnx` instead of calling pass functions directly. (`lower_4d_linear_to_conv1x1`, `vectorize_sinusoidal_pe`, and `eliminate_aten_scalar_identities` have already been removed.)
