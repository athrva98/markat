# Compilation Pipeline

Markat `0.5.0` compiles PyTorch models through the **`.ponnx` ChoiceGraph compiler** backed by the **stratified Rust e-graph engine** (`crates/markat-egraph` / `markat._egraph_rs`):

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
| **ChoiceGraph Export (`.ponnx`)** | `export_ponnx`, `partition_choice_sites`, `validate_ponnx` | Emits an inline ONNX ChoiceGraph containing `ai.markat.choice::ChoiceSite` nodes with baseline candidate `0` plus reduced-precision (FP16/BF16) and structural candidates, attaching lazy weight recipes (`w_ref`, `w_cat`, `w_scale`, `w_bias_shift`, `w_fold_bn`, `w_cast_fp16`, `w_cast_bf16`, etc.). |
| **Materialization** | `materialize_onnx` | Resolves lazy weight recipes once, runs fixpoint cast push-through across precision-neutral ops (`_eliminate_redundant_cast_pairs`) so boundary casts collapse cleanly, and emits a standard runnable ONNX graph. |
| **Two-Stage Target Resolver** | `resolve_ponnx`, `resolve_regimes` | Screens candidate choices via Stage-1 successive halving and runs Stage-2 unprofiled (`enable_profiling=False`) whole-graph coordinate descent against a live runtime oracle (`OrtEpOracle`, `TrtexecOracle`, JAX/XLA TPU oracle), enforcing a hard monotonicity floor (`resolved_p50 <= baseline_p50`). |
| **Mixed Precision & Export** | `run_mixed_precision_quantization`, `export_onnx`, `export_hoisted_bundle` | Optional SmoothQuant, Hadamard/QuaRot rotations, AWQ/GPTQ, knapsack scheme selection with SQNR guardrails, capability gating, EP/fusion audits, and multi-rate robotics bundles. |

## Verified Results

See [Model Registry](../model_registry.md) for verified `0.5.0` real-weight `.ponnx` ChoiceGraph speedups and numerical parity across Tesla T4, NVIDIA L4, and Google TPU `v5e1` — covering autonomous-vehicle perception/prediction/planning, vision, and dense-prediction models.
