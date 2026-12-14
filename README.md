<p align="center">
  <img src="docs/assets/markat-mark.png" alt="Markat" width="132" />
</p>

<h1 align="center">Markat</h1>

<p align="center"><strong>Target-aware PyTorch-to-ONNX compilation for latency-critical robotics and automotive inference.</strong></p>

<p align="center">
  <a href="https://github.com/athrva98/markat/actions/workflows/ci.yml"><img src="https://github.com/athrva98/markat/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#precision-schemes">Precision</a> ·
  <a href="#targets">Targets</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#contributing">Contributing</a>
</p>

Markat compiles a PyTorch model for a specific inference target. It rewrites the graph at three levels — algebraic, structural, and numeric — then exports ONNX with calibrated QDQ. For diffusion and flow-matching policies it also emits a multi-rate scene/step bundle.

The library runs on CPU for development and treats hardware targets as explicit compiler inputs rather than deployment-time surprises.

| | |
|---|---|
| **Frontends** | `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, `torch.export.ExportedProgram`, and `meta`-device modules hydrated from safetensors shards |
| **Outputs** | ONNX + QDQ, optional block-sparse plugin nodes, JSON schedule, C++20 runner header |
| **Targets** | TensorRT Orin / Thor, QNN HTP, OpenVINO / ORT CPU |
| **Evidence** | SQNR and relative-L2 reports, ONNX Runtime parity, 95% patch-coverage gate |

**Status:** v0.4.1 (beta). Interfaces may change before 1.0.

## What it does

- **Ingests every common PyTorch representation**: `nn.Module`, `torch.fx.GraphModule`, TorchScript `ScriptModule`, and `torch.export.ExportedProgram`. TorchScript control flow falls back to `make_fx` when example inputs are available. `ingest_from_safetensors` builds the module on the `meta` device and streams checkpoint shards through `safetensors` memory mapping instead of materializing a second full state dict.
- **Rewrites algebraically**: constant folding, Conv/ConvTranspose + BatchNorm fusion, LayerNorm/RMSNorm affine absorption, static per-channel `Mul`/`Add` folding into Conv/Linear weights, horizontal Linear fusion, CSE, identity and layout elision, and local e-graph saturation over matmul/add/layout/contraction expressions. The saturation lifts `einsum`, `cat`, static `getitem` slices, `split`/`chunk` projections, and functional `conv2d`; verified rules fuse and fission concat/matmul splits, merge multi-branch matmul outputs into one weight concat, prune a dead output-channel slice into the weight, and equate a `1x1` conv with its channel matmul. Extraction minimises the cost of the emitted **DAG**: a shared e-class (a QKV projection consumed by several heads, a residual branch) is paid once no matter how many parents reference it, and the chosen dependency graph is acyclic. The tree fast path is exact only when no e-class has more than one consumer *counting roots as consumers*; a root referenced by another root's selected e-node routes to the DAG solver. Extraction is guarded by a deterministic work-unit cost model (FLOPs and bytes), so a rewrite is kept only when it strictly reduces work.
- **Exploits attention structure**: `nn.MultiheadAttention`, functional SDPA, and decomposed ATen `baddbmm → softmax → bmm` patterns are recognized and lowered to block-sparse gather kernels, `is_causal=True` SDPA, or an unmasked fast path. Masks are resolved statically or from calibration observations; non-invariant masks are rejected.
- **Specializes weights**: exact block-diagonal Linears become batched block GEMMs, and low-rank Linears are factorized with SVD when the tail Frobenius energy and FLOP saving both clear configured thresholds.
- **Selects precision per layer**: FP32, BF16, FP16, FP8 E4M3, static INT8 QDQ, dynamic INT8, weight-only INT8, and group-wise INT4. A multiple-choice knapsack maximizes deterministic byte savings while staying inside an SQNR / relative-L2 distortion budget. Runtime speed is a property of the target and must be measured there; it is never assumed by the planner. An end-to-end guardrail upgrades layers until the full model meets the target.
- **Protects safety-critical heads**: module-name patterns such as `action_head`, `pose_head`, `steer`, `bbox_head`, and `depth_head` are restricted to FP32/FP16/BF16 by default.
- **Handles multi-sensor and diffusion graphs**: `vectorize_isomorphic_streams` zips N identical camera/sensor stems into one batched execution, including `F.grid_sample` stems whose per-stream input and grid tensors are packed together, and `hoist_loop_invariant_conditioning` splits a K-step denoising loop into a 1× scene encoder plus a K× step graph.
- **Exports and validates**: ONNX QDQ dialects for TensorRT and QNN, optional `markat::BlockSparseAttention` custom nodes, an EP-partition audit, a provider-fusion audit (`QLinearConv`/`QLinearMatMul`/`QGemm` counts and remaining Q/DQ-wrapped float ops), legal-dtype gating against the target capability matrix, ONNX Runtime numerical parity, and a C++20 static-arena runner header for the multi-rate bundle. Models whose materialized `ModelProto` reaches 1.8 GiB are written as `<artifact>.onnx.data` external weights instead of failing at the 2 GiB Protobuf ceiling.

## Design principles

- **The target is a compiler input.** Tile alignment, allowed quantization schemes, QDQ dialect, and FMHA break-even are declared in `TargetBackendProfile` and applied during compilation.
- **Rewrites are cost-guarded.** E-graph extraction keeps an equivalence only when the deterministic FLOP/byte work count says the graph gets cheaper, priced on the artifact that is actually spliced (each shared e-class once).
- **Numbers travel with the model.** Simplification and export reports carry SQNR, relative L2, cosine similarity, and ONNX Runtime parity where applicable.

## Installation

Python 3.10+ and a PyTorch 2.2+ installation are required. ONNX Runtime is used for export parity checks.

```shell
git clone https://github.com/athrva98/markat.git
cd markat
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

The e-graph engine is the compiled Rust extension (`markat._egraph_rs`):
there is no Python e-graph engine. The source install above does not build
it, so build it in place (one abi3 build serves Python 3.10 and newer):

```shell
pip install maturin
maturin develop --release
```

Without the extension `import markat` still works and the non-e-graph
passes run, but the algebraic e-graph pass declines with a diagnostic
(`egraph_declined_missing_extension`) and leaves the graph unchanged.
Prebuilt abi3 wheels are available for:

| Platform | Extension |
|---|---|
| Linux x86_64 | abi3 wheel built on `ubuntu-latest` (requires glibc ≥ 2.39) |
| Linux aarch64 | abi3 wheel built on `ubuntu-24.04-arm` (requires glibc ≥ 2.39) |
| Windows x86_64 | abi3 wheel |
| macOS arm64 | abi3 wheel |
| Jetson Orin / Thor (glibc 2.35) and any other platform | build from source (without the extension the e-graph pass declines and leaves the graph unchanged) |

The `wheels` CI job builds these wheels from the repository root, verifies that
each contains the `markat` package and `markat/_egraph_rs`, installs the built
`markat_compiler-*.whl`, and asserts that the extension is the selected engine
with `MARKAT_REQUIRE_RS=1` before running the e-graph tests. The wheels are
uploaded as workflow artifacts; there is no package-index publish step, and they
are independent of the setuptools source distribution. A plain `maturin build`
on the CI runner does not lower the manylinux floor, so Linux wheels carry the
build host's glibc: use the source build on Jetson (glibc 2.35) and on any host
older than the runner. The extension is the e-graph engine behind the same
`markat.egraph` API; without it the e-graph pass declines with a diagnostic
and leaves the graph unchanged.

`markat.egraph._rs_bridge.make_egraph()` always returns the Rust-backed
engine. `MARKAT_EGRAPH=python` is deprecated (it warns once and is ignored),
and `MARKAT_REQUIRE_RS=1` remains a test/CI harness gate that fails loudly
when the extension is missing:

```shell
MARKAT_REQUIRE_RS=1 python -m pytest tests/test_egraph_rs_equivalence.py
MARKAT_REQUIRE_RS=1 python -m pytest tests/test_egraph_rs_benchmark.py
```

## Quick start

Simplification is driven by `SimplificationConfig`. Every phase can be enabled or disabled independently.

```python
import torch
import torch.nn as nn

import markat

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
).eval()
calibration = [torch.randn(8, 256) for _ in range(4)]

config = markat.SimplificationConfig(
    quantization=markat.QuantizationConfig(min_sqnr_db=30.0),
)
graph, report = markat.simplify(
    model,
    example_inputs=calibration[0],
    calibration_data=calibration,
    config=config,
)
print(report.summary())

proto, export_report = markat.export_onnx(graph, calibration[0])
print(export_report.summary())
```

`report` contains before/after graph statistics, the chosen scheme for every quantized layer, structural discoveries, rewrite events, and fidelity measured against the original model. `export_report` contains the ONNX node histogram, QDQ counts, custom-plugin nodes, unsupported-EP ops, partition count, and ONNX Runtime parity.

Pass a `torch.export.Dim` specification as `dynamic_shapes` to `markat.simplify` and `markat.export_onnx` to retain named symbolic axes instead of baking the example batch size. Keys are the model's forward-argument names (for example `"x"`, not a generic `"input"`). The declaration is forwarded to `torch.export.export` on the `export` frontend and re-applied by the dynamo ONNX exporter:

```python
from torch.export import Dim

batch = Dim("batch", min=1, max=8)
graph, report = markat.simplify(
    model,
    example_inputs=calibration[0],
    dynamic_shapes={"x": {0: batch}},
    config=config,
)
proto, export_report = markat.export_onnx(
    graph,
    calibration[0],
    dynamic_shapes={"x": {0: batch}},
)
```

Several axes and several inputs may be declared at once. A symbol shared by multiple inputs (here `batch` on both `x` and `y`) keeps a single, consistent interval:

```python
seq = Dim("seq", min=4, max=64)
dynamic_shapes = {"x": {0: batch}, "y": {0: batch, 1: seq}}
```

A single exported file then accepts any shape inside the declared intervals in ONNX Runtime without re-export. This is checked end-to-end for an MLP, for `torchvision` ViT-B/32 at B=1, B=4, and B=8 from one artifact, and for a two-input model carrying `batch` and `seq` symbolic axes. Declared axes and their intervals are recorded in the graph metadata; the cost model evaluates declared symbols at the example dimension (or the midpoint of the declared interval), and the e-graph accepts a rewrite only when it improves at that typical point and does not regress at any sampled `min`/`max` endpoint. Bounds are priced on the artifact that is actually spliced; unbounded endpoints are not sampled, and more than three bounded symbols switch to one-symbol-at-a-time endpoint deviations.

A model may be built on the `meta` device and hydrated from safetensors shards without holding a second full copy of the checkpoint:

```python
from safetensors.torch import save_file

save_file(model.state_dict(), "model.safetensors")

meta_model = nn.Sequential(
    nn.Linear(256, 256, device="meta"),
    nn.ReLU(),
    nn.Linear(256, 256, device="meta"),
).eval()
graph = markat.ingest_from_safetensors(
    meta_model, "model.safetensors", example_inputs=calibration[0]
)
```

`materialize_from_safetensors` fills a meta or placeholder-sized module in place, opening each shard with `safetensors.safe_open` and copying into the destination in bounded blocks. Tied parameters are filled once from their canonical key and any other stored copy is verified against the mmap bytes. `strict=True` (the default) rejects missing or unexpected keys, and shape/dtype mismatches raise before any slot is modified.

Initializers are inlined into the `.onnx` file by default. When the materialized `ModelProto` reaches `EXTERNAL_DATA_THRESHOLD_BYTES` (1.8 GiB, below the 2 GiB Protobuf ceiling), `markat.export_onnx` switches to external data automatically and writes `<artifact>.onnx.data` next to the model. `export_report.external_data_path` names the sidecar and `model_size_bytes` counts the `.onnx` plus the sidecar; ONNX Runtime verifies the artifact from disk, so the parity check exercises the external-data path. Pass `external_data=True` to force a sidecar for a smaller model, or `external_data=False` to keep one file: an artifact above 2 GiB then fails with the native Protobuf error instead of being silently truncated. External data requires `output_path` because the sidecar must live on disk, and custom-plugin (`markat` domain) exports stay self-contained. The returned `ModelProto` mirrors what was written: after an external write its initializers carry `data_location=EXTERNAL` references rather than a second in-memory copy of the weights.

To inspect the batch statistics for a single layer:

```python
decision = report.quantization_map["0"]
print(decision.scheme, decision.original_bytes, decision.quantized_bytes, decision.estimated_sqnr_db)
```

## Examples (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/01_resnet18_int8.ipynb)

Click-and-run notebook that simplifies ResNet-18 to static INT8 QDQ, exports ONNX, executes it in ONNX Runtime, and compares artifact bytes and output parity against FP32 — a thin wrapper over the CI-tested `examples/resnet_int8_demo.py` (run the same demo locally with `python examples/resnet_int8_demo.py`).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/02_vit_awq_gptq.ipynb)

Click-and-run notebook that simplifies a small randomly initialized ViT under three static INT8 configurations — baseline, +AWQ (`enable_awq_scaling`), and +GPTQ (`enable_gptq`) — exports each ONNX artifact, executes it in ONNX Runtime, and compares artifact bytes, AWQ/GPTQ report events, and output parity against FP32 on seeded synthetic inputs — a thin wrapper over the CI-tested `examples/vit_demo.py` (run the same demo locally with `python examples/vit_demo.py`).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/athrva98/markat/blob/main/examples/03_diffusion_bundle.ipynb)

Click-and-run notebook that hoists a randomly initialized diffusion-policy stand-in's scene conditioning out of a K=10 rollout, exports the multi-rate ONNX bundle with a FP32 vs INT8 (`scene_cache_quantization="int8"`, MKT-306) scene cache, executes both bundles in ONNX Runtime, and compares bundle bytes, cache footprint bytes, and rollout parity against FP32 on seeded inputs — a thin wrapper over the CI-tested `examples/diffusion_demo.py` (run the same demo locally with `python examples/diffusion_demo.py`). Stand-in mechanics only: no trained checkpoint or closed-loop claim.

## Provenance lineage and fault bisection

Every node in a simplified graph carries `node.meta["markat_lineage"]` — a `NodeLineage` with the original module or operator identity, the source file/line recorded by `fx` / `torch.export` when available, and an ordered log of the rewrites that reached it. Quantization decisions are recorded as `LayerQuantDecision` entries alongside graph rewrites, and a fusion or e-graph splice carries the erased nodes' history into the surviving node.

```python
from markat.diagnostics.provenance import NodeLineage

graph, report = markat.simplify(model, calibration_data=calibration, config=config)
for node in graph.graph.nodes:
    lineage = node.meta.get("markat_lineage")
    if isinstance(lineage, NodeLineage):
        print(node.name, lineage.origin_module, lineage.source, len(lineage.rewrites))
```

`markat.bisect_regression` isolates the single rewrite or quantized layer responsible for a metric regression. It replays the full pipeline once, records the ordered transformation items, then binary-searches subsets by disabling the graph rewrites outside the subset and forcing the quantization layers outside it back to FP32. The full run counts as one evaluation, and the default budget is `ceil(log2(N)) + 2`; a 64-item pipeline is isolated in at most 8 evaluations.

```python
result = markat.bisect_regression(
    model,
    eval_fn=lambda compiled: sqnr_db(compiled, reference),
    threshold=30.0,
    example_inputs=example,
    calibration_data=calibration,
    config=config,
)
print(result.culprit, result.evaluations_used, result.message)
```

`eval_fn(compiled_graph) -> float` returns a higher-is-better score (for example SQNR in dB); a value below `threshold` is a violation. The compiled graph also exposes `gm.meta["markat_applied_items"]`, the exact subset that ran.

The CLI loads a torch-saved `nn.Module` checkpoint and uses SQNR against the unmodified model as the built-in metric:

```shell
python -m markat.cli bisect policy.pt --threshold 30 --example-inputs 1,16,7
```

## Multi-rate diffusion and flow policies

For a policy whose denoising step is `v_theta(noisy_action, t, *scene)`, pass the step model and mark which inputs vary across ODE steps. Cross-attention is decomposed so the scene K/V projections move into the once-per-tick encoder.

```python
import markat

config = markat.SimplificationConfig(
    target_backend=markat.TargetBackendProfile.tensorrt_orin(),
)

rollout, hoist_report = markat.hoist_loop_invariant_conditioning(
    policy,
    example_step_inputs=(noisy_action, t, cam0, cam1, cam2, cam3),
    varying_inputs=(0, 1),          # noisy_action and t
    num_steps=10,
    config=config,
)
print(hoist_report.summary())

bundle = markat.export_hoisted_bundle(
    rollout,
    init_action=noisy_action,
    invariant_scene_inputs=[cam0, cam1, cam2, cam3],
    output_dir="orin_bundle",
    target_backend=config.target_backend,
)
```

The bundle contains `scene_encoder.onnx`, `denoise_step.onnx`, `markat_schedule.json`, and `markat_runner.hpp`. The runner header emits a `ControlLoopSchedule` and a `MultiRateDiffusionRunner` that calls the scene engine once per tick and the step engine K times.

## Pipeline

```mermaid
flowchart LR
    A[Ingest] --> B[Metadata]
    B --> C[Canonicalize]
    C --> D[Stream batching]
    D --> E[Attention specialization]
    E --> R[Higher-order regions]
    R --> F[Algebraic e-graph]
    F --> G[Structured weights]
    G --> H[Mixed precision]
    H --> I[ONNX / QDQ export]
```

| Stage | Entry point | What changes |
|---|---|---|
| Ingest | `ingest_model`, `ingest_from_safetensors` | Normalizes FX, TorchScript, and `torch.export` programs into an eval-mode `GraphModule` with cloned state; optionally hydrates a `meta`-device module by streaming safetensors shards before ingestion. |
| Metadata | `propagate_metadata` | Concrete `ShapeProp` when inputs exist; symbolic shape and constant-provenance propagation otherwise, including exact Conv1d/2d/3d, ConvTranspose2d, grouped/depthwise convolution, GroupNorm/InstanceNorm2d/RMSNorm, `interpolate`, and `grid_sample` shapes. |
| Canonicalize | `canonicalize_graph` | Rewrites layout, selection, and copy `call_method` nodes and `torch.ops.aten.*` overloads (`view`, `reshape`, `transpose`, `permute`, `flatten`, `split`, `chunk`, `contiguous`, `clone`) onto one canonical `call_function` sequence with positive axis indices where the rank is known, and elides inference `detach` and no-op `contiguous` nodes. Rank-dependent normalization requires an all-integer concrete rank; symbolic shapes are left untouched. |
| Stream batching | `vectorize_isomorphic_streams` | Packs independent identical sensor stems into one batched op and re-splits the result. Covers ConvTranspose2d, GroupNorm, InstanceNorm2d, RMSNorm, `interpolate`, `grid_sample` (a dedicated path batches both its input and grid tensors), repeated calls to one leaf submodule on sibling slices of a single stacked tensor (MKT-1321), and decomposed plain towers whose per-camera slice extractions are hoisted after the stacked source so every stage batches (MKT-1332), in both auto-frontend and ATen (`torch.export`) spellings (MKT-1335); when near-miss streams are detected but not batched, a target-less `multistream_diagnostics` event summarizes the decline reasons. |
| Attention | `_try_specialize_mha`, `_try_specialize_functional_sdpa`, `_try_specialize_decomposed_baddbmm_attention` | Block-sparse, causal, or unmasked SDPA with static mask schedules. |
| Regions | `discover_regions`, `transform_regions`, `unroll_scan_regions` | Recursively canonicalizes and simplifies the nested `GraphModule` programs behind `torch.cond`, `scan`, and `while_loop`, preserving the exact `tensor_meta` ranks recorded by `torch.export`. Removes provable ATen scalar/tensor identities (`x + 0`, `x * 1`, ...) inside regions, with an alias-breaking clone when a `cond` branch would otherwise return its input. On profiles that forbid ONNX `Loop`/`Scan` (TensorRT, QNN), a bounded top-level single-leaf scan with `1 <= K <= 20` is expanded into `select` + `call_module` + `stack`. Outer operands, including captured tensor arguments, are left untouched. |
| Algebra | `run_hierarchical_egraph_simplification` | Detects repeated module stacks (`blocks.N`, `encoder_layer_N`, ...) with Weisfeiler-Lehman structural hashes that abstract parameter identities but match ops, shapes, dtypes, and attributes exactly, and proves each template with an exact isomorphism check. One representative per template is saturated and its extracted rewrite recipe is remapped onto every isomorphic instance; a shape or attribute difference is a different template, and a failed post-instantiation verification falls back to deterministic per-block saturation (`AlgebraicConfig.enable_block_templates=False` restores whole-graph saturation). The solver itself saturates matmul associativity, distributivity, scale absorption, layout algebra, and the contraction/concat/slice/`1x1`-conv rules (concat-matmul fuse and fission, matmul-concat horizontal fusion, single-consumer slice pruning, and the `1x1` conv channel-matmul equivalence) and extracts the lowest-cost equivalent DAG with single payment for shared e-classes (exact branch-and-bound up to 500 candidate e-nodes per independent component, deterministic single-payment greedy fallback beyond that or when the expansion budget — counted in branch-and-bound expansions, never time — is spent, reported as inexact). |
| Cleanup | `fold_constants`, `fold_affine_norms`, `fuse_horizontal_linears`, `eliminate_identities_and_cse`, `eliminate_aten_scalar_identities` | Compile-time constants, fused Conv/ConvTranspose + BatchNorm and norm affines, per-channel affine chains, sibling GEMMs, dead/duplicate nodes, and provable scalar/tensor identity arithmetic. |
| Weights | `_try_specialize_structured_weights` | `BlockDiagonalLinear` and `LowRankLinear` replacements. |
| Precision | `run_mixed_precision_quantization` | SmoothQuant channel migration, optional Hadamard rotations, per-layer scheme selection, and an end-to-end upgrade guardrail. |
| Diagnostics | `seed_lineage`, `record_rewrites_from_events`, `bisect_regression` | Per-node provenance lineage plus a binary-search fault isolator over graph rewrites and quantization assignments. |
| Export | `export_onnx`, `export_hoisted_bundle` | ONNX QDQ, named dynamic axes (`dynamic_shapes`), custom plugin lowering, EP audit, ORT parity, schedule, and C++ header. |

## Precision schemes

| Scheme | Weights | Activations | Notes |
|---|---|---|---|
| `FP32` | 4 B | 4 B | Reference path. |
| `BF16` / `FP16` | 2 B | Boundary dtype preserved | Half-precision compute modules. |
| `FP8_E4M3_QDQ` | 1 B | 1 B | Calibrated E4M3 weights and activations. |
| `INT8_STATIC_QDQ` | 1 B | 1 B | Per-channel weight scales (bounded so adjacent `U8S8` SIMD pairs never saturate 16-bit `vpmaddubsw` accumulators on non-VNNI x86 AVX2 hosts), calibrated activation scale, and a calibrated **output** Q/DQ that lets the provider fuse the op into `QLinearConv`/`QLinearMatMul`/`QGemm`. TensorRT/OpenVINO use symmetric signed INT8 (`[-128, 127]`, `zp=0`), QNN uses calibrated asymmetric UINT8; shared activations get one Q/DQ pair per consumer edge. |
| `INT8_DYNAMIC` | 1 B | Per-token dynamic | Rejected when activation outliers crush dynamic SQNR. |
| `INT8_WEIGHT_ONLY` | 1 B | FP | Per-channel weight-only compression. |
| `INT4_GROUPWISE` | 0.5 B | FP | Nibble-packed weights with group-wise scales. |

## Targets

| Profile | Runtime | QDQ dialect | Constraints applied |
|---|---|---|---|
| `tensorrt_orin()` | TensorRT EP | Symmetric INT8 | 32-element tile alignment, FMHA break-even at 65% block sparsity, no dynamic quantization, ONNX `If` admitted, bounded static `scan` unrolled (no ONNX `Scan`/`Loop`). |
| `tensorrt_thor()` | TensorRT EP | INT8 + FP8 | 64-element tile alignment, FP8 E4M3 admitted, no dynamic quantization, ONNX `If` admitted, bounded static `scan` unrolled. |
| `qnn_htp()` | QNN EP | Asymmetric UINT8 | 32-element tile alignment, static QDQ only; ONNX `If` is not admitted (a conditional graph fails strict single-partition), dynamic quantization would fall back to CPU, bounded static `scan` unrolled. |
| `openvino_cpu()` | OpenVINO / ORT CPU EP | Dynamic + static | 8-element tile alignment, dynamic INT8 admitted, ONNX `If` admitted, ONNX `Scan` preserved, FP32/FP16 compute only (BF16 GEMM needs a future AVX512_BF16/AMX profile). |

Each profile also carries hardware parameters (peak FLOPs, bandwidth, launch cost) that are retained for target metadata and future measured benchmarks; they do not enter any cost estimate. Markat reports deterministic work units only. Single-partition checks are an audit against the profile's operator support set; they do not execute the model on the target runtime.

### Capability matrix

`target_backend=None` is **generic ONNX Runtime CPU**, not "anything goes": it resolves through `resolve_profile(None)` to an explicit profile. Export gating runs before `torch.onnx.export` and refuses a combination the target cannot represent or execute, naming the module path and execution provider.

| Profile | `conv_dtypes` | `matmul_dtypes` | `quant_format` | `int8_kernels` |
|---|---|---|---|---|
| `tensorrt_orin()` / `tensorrt_thor()` | FP32, FP16 | FP32, FP16, BF16 | QDQ | yes |
| `qnn_htp()` | FP32, FP16 | FP32, FP16 | QDQ | yes |
| `openvino_cpu()` | FP32, FP16 | FP32, FP16 | QDQ | yes |
| `resolve_profile(None)` (generic ORT CPU) | FP32, FP16 | FP32, FP16 | QDQ | no (fusion is host-ISA dependent and reported, not assumed) |

- **ONNX `Conv` never carries BF16.** The ONNX schema admits only float16/float/double, so a BF16 `HalfPrecisionConv2d` (or a raw `nn.Conv2d` with BF16 weights) is refused for every profile.
- **BF16 Linear/MatMul is gated per provider.** It is accepted only where the profile declares BF16 matmul (TensorRT Orin/Thor). ONNX Runtime's CPU EP has no BF16 `Gemm` kernel, so the generic and `openvino_cpu()` profiles refuse it; an AVX512_BF16/AMX profile would be a separate future descriptor.
- **Graph-level audit closes the raw-module bypass.** The module walk only knows Markat wrapper classes, so after export the produced proto is audited again: BF16 `Conv`/`ConvTranspose` weight initializers and BF16 `Gemm`/`MatMul` weight dtypes are rejected before serialization, including inside control-flow subgraphs.
- **Static INT8 stays portable.** Every profile consumes QDQ; `int8_kernels` records whether the provider documents INT8 kernels. `export_onnx(..., require_fused_int8=True)` raises when such a provider leaves a quantized Conv/MatMul unfused, while generic ORT CPU exports the portable QDQ graph and reports the audit without failing.
- **One Q/DQ pair per consumer edge.** A tensor consumed by two quantized ops (a ResNet block input feeding the main and downsampling convolutions, for example) gets a separate Q/DQ pair on each edge, with the scale and zero point copied verbatim. Runtimes require a single-consumer dequantizer before they fuse an op, and their common-subexpression pass otherwise merges equal quantizers. The quantization grid and numerics are unchanged.
- **Fusion audit.** After export the model is optimized with `ORT_ENABLE_ALL` and the optimized graph is counted: `qlinear_conv`, `qlinear_matmul`, `qlinear_gemm`, `qlinear_add`, `quantized_conv`, `quantized_matmul`, and `unfused_qdq_around_quantized`. External-data artifacts report an empty audit instead of materializing a second multi-gigabyte copy.

## Command line

```shell
python -m markat.cli --demo --seq-len 512
python -m markat.cli --demo-robotics --steps 10
python -m markat.cli --demo --seq-len 256 --min-sqnr 30
python -m markat.cli bisect policy.pt --threshold 30 --example-inputs 1,16,7
python -m markat.cli benchmark model.onnx --warmup 10 --iters 50
```

The demos build representative Transformer and four-camera DiT policies, run the full pipeline, and print graph statistics, quantization decisions, parity, and per-tick timings. Timings are single-machine measurements, not hardware benchmarks. The `bisect` subcommand loads a full `torch.save(model, path)` checkpoint and reports the isolated rewrite or layer, the evaluation count, and the search history.

## Measured benchmarks

`markat benchmark <artifact.onnx>` loads the written artifact with ONNX Runtime on the CPU execution provider, runs the warmup iterations, then times each `session.run` call with `time.perf_counter` and prints the p50/p95/p99/mean latency, the artifact size, and the markat/torch/onnxruntime versions. The CLI has no example-input flag: it synthesizes zero-filled inputs from the session's declared input shapes and dtypes (a symbolic/unknown dimension becomes 1). The same measurement is available as `markat.benchmark_onnx_artifact(path_or_proto, example_inputs, providers=("CPUExecutionProvider",), warmup=10, iters=50)`. Inputs may be a single tensor, a tuple in session-input order, or a dict keyed by input name; pass the artifact *path* (not an in-memory proto) when weights live in an external `.onnx.data` sidecar. `markat.benchmark_simplified(graph, example_inputs)` is a convenience wrapper that exports with default settings and then measures.

A result is a record of what this machine did in this run: provider, device metadata (platform/processor/cpu capability, best-effort), iteration counts, measured percentiles, artifact bytes, fusion counts when supplied from an export report, UTC timestamp, and versions. Nothing is estimated from the cost model.

## Testing

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
```

The suite contains **2949 tests** and reports **98.28% coverage** locally. CI runs it on Linux with Python 3.10 and 3.12 and on Windows with Python 3.12, publishes the per-module table to the job summary, and uploads `coverage.xml`. `[tool.coverage.report] fail_under` is the ratchet floor; raise it as the suite grows. A `policy` job enforces the floor, rejects new skip/xfail markers and workflow bypasses, and requires tests for executable source changes; the Linux Python 3.12 job enforces 95% patch coverage with `diff-cover`. A `cargo` job checks Rust formatting, clippy, and the engine tests. A `wheels` job builds abi3 wheels for Linux x86_64/aarch64, Windows x86_64, and macOS arm64 from the repository root, verifies each wheel contains the `markat` package and `markat/_egraph_rs`, installs it, and runs the e-graph equivalence (including the seeded random-graph property test), benchmark, and adapter tests with `MARKAT_REQUIRE_RS=1`, so a wheel without the compiled engine fails instead of the pass silently declining. The adapter itself is also measured by `tests/test_egraph_rs_bridge.py` against a structural stand-in, which keeps it covered in the job that does not build the extension.

`tests/test_ort_execution_gate.py` is the MKT-107 CI execution gate. Every required test job loads representative Markat artifacts into ONNX Runtime, executes them, and asserts numerical parity: FP32 ResNet-18/ConvNeXt-Tiny/ViT-B/32, static INT8 ResNet-18 (with the fused-kernel audit), a single dynamic-batch MLP served at B=1/4/8, FP16 / dynamic INT8 / weight-only INT8 MLPs on the generic ORT CPU profile (including FP16 under a symbolic batch dimension), and the combined `cond` + bounded `scan` model for both predicate outcomes. Structural audits and `verify_ort=False` do not satisfy the gate.

What the tests cover:

- all four frontends, including static TorchScript translation and `torch.export` unwrapping;
- cross-frontend canonical-sequence equality: equivalent models ingested through `symbolic_trace`, `torch.export`, and ScriptModule produce the same canonical node sequence with numerical parity;
- every rewrite rule, including negative cases and cost-model rejection;
- mask analysis, all attention specializations, and dynamic-sequence fallbacks;
- higher-order control-flow regions: `torch.cond` branch, `scan` combine-body, and `while_loop` cond/body simplification with numerical parity, exact rank preservation for rank>2 `transpose`/`flatten`/`permute`/`split`/`chunk` (and symbolic-rank refusal), captured tensor operands preserved as outer arguments, recursive nested-region traversal, idempotence, defensive skipping of unresolved or non-graph subgraph attributes, proven scalar/tensor identity elimination inside branches (including dtype-metadata refusals and the alias-breaking clone), bounded fixed-trip top-level `scan` unrolling on TensorRT/QNN profiles (with refusal of oversized, symbolic, multi-leaf, additional-input, reverse, and non-`getitem` scans), ONNX `If`/`Scan` structure, recursive EP audit of `If` branch nodes, QNN refusal of ONNX `If`, single-partition strict export, and ONNX Runtime parity for the combined `cond` + 10-step `scan` model;
- every quantization module, packing format, planner path, and guardrail upgrade;
- exact numerical acceptance for ResNet bottleneck, ConvNeXt, UNet `ConvTranspose2d + BatchNorm`, LLaMA/VLA `RMSNorm -> QKV`, and per-channel Conv/Linear affine chains, including rejection of ambiguous broadcasts, runtime constants, multi-consumer producers, shared module call sites, and `get_attr` observers;
- multi-stream vectorization (including ConvTranspose2d + GroupNorm, `interpolate`, and `grid_sample` stems), loop hoisting, and the dual-rate runner;
- exact metadata and deterministic FLOP/byte cost coverage for Conv1d/2d/3d, ConvTranspose2d, grouped/depthwise convolution, GroupNorm, InstanceNorm2d, RMSNorm, `interpolate`, and `grid_sample`, including declared dynamic dimensions;
- ONNX export, QDQ lowering, custom-plugin export, EP audits, and ONNX Runtime parity;
- capability-gated export: BF16 Conv refusal on every profile, BF16 Linear accepted only on a profile that declares BF16 matmul (and rejected on generic ORT CPU / `openvino_cpu()` before `torch.onnx.export`), raw `nn.Conv2d`/`nn.Linear` BF16 parameters rejected by the post-export graph audit before any artifact is written (including constant weights and control-flow subgraphs), FP16 Conv/Linear refusal on profiles without that dtype, QOperator-only refusal of QDQ graphs, output Q/DQ emission, `require_fused_int8` warnings when fusion cannot be enforced, and a ResNet-18 static-INT8 fusion audit (`QLinearConv` coverage, zero unfused Q/DQ, ORT parity) plus the portable generic-profile path and `require_fused_int8` refusal/tolerance branches;
- external-data export: the automatic switch at the materialized-size boundary, explicit force and disable, exact weight round-trip through the `.onnx.data` sidecar, rejection without an output path and for custom-plugin exports, and a subprocess probe that exports a real 2.05 GiB fp32 Linear to `.onnx` + `.onnx.data` and asserts the ONNX checker, external initializer locations, ONNX Runtime parity, peak RSS, and elapsed time;
- copy-on-write ingestion, export, and planning: parameter/buffer storage sharing, caller-model immutability when SmoothQuant/Hadamard passes materialize ownership, tied and non-persistent state, zero-size and meta tensors, and a subprocess peak-RSS check below `1.25x` parameter bytes;
- safetensors mmap materialization: meta and placeholder modules, multi-shard unions, tied-key aliasing and conflict detection, strict/non-strict key handling, non-persistent buffers, dtype/shape errors, zero-size and scalar state, and a subprocess peak-RSS check below `1.25x` shard bytes;
- dynamic-shape declaration through `markat.simplify` and `markat.export_onnx`, including named symbolic ONNX axes across multiple inputs and axes, single-file ORT parity for a ViT-B/32 and an MLP across batch sizes, and interval-aware e-graph rewrite monotonicity;
- real torchvision architectures (ResNet-18, ConvNeXt-Tiny, ViT-B/32, random weights) locked in as checked-in optimized-graph goldens with numerical parity checks;
- the MKT-206 optimization corpus (`tests/corpus/`): 22 model/graph builders across 6 families (vision CNNs incl. depthwise/SE/U-Net ConvTranspose folds, ViT/BERT/GPT/einsum attention stacks, Conv1d audio and temporal-conv nets, MLP-Mixer / concat-matmul both directions / shared-QKV single-payment DAG, robotics multicam/DiT/grid_sample/loop-hoisting fixtures, and optimization-target shapes: slice pruning, wide-fanout residuals, SmoothQuant outlier migration), each pinned by a manifest asserting the exact rule-fire multiset, ORT fusion counts (QLinearConv/QGemm) and per-consumer Q/DQ pairs where the builder quantizes, exact node/FLOP/parameter-byte deltas, measured fidelity floors with the measurement host recorded, template/DAG properties, and the exact rewrite events of the Rust e-graph engine; every model runs `markat.simplify` + `export_onnx(verify_ort=True)` and its artifact is executed in ONNX Runtime (CPU) against the original outputs, and mutation tests prove the gate bites (dropping a fold fails the corpus with the named expectation);
- node provenance lineage across canonicalization, identity cleanup, folding, fusion, e-graph splicing, and quantization, including stack-trace parsing and erased-node history propagation;
- fault bisection over a 64-item pipeline with one synthetic fault (8-evaluation acceptance bound), no-violation and no-item fallbacks, monotonic and non-monotonic metrics, budget exhaustion, selective replay, and the `markat bisect` CLI;
- the measured benchmark harness: percentile ordering and non-negativity, environment/version fields, structural determinism across two runs, tensor/tuple/dict input plumbing, external-data artifacts measured from their path (and rejected in-memory), invalid-argument and missing-artifact paths, the convenience export wrapper, and the `markat benchmark` CLI;
- the e-graph engine: every rewrite scenario runs on the Rust engine step by step (triggered rule sequence, exact class identifiers, ordered e-nodes, and class metadata pinned against the one-shot saturation result and the checked-in golden signatures), 150 seeded random well-formed tensor graphs replay deterministically at production saturation defaults, and the Rust adapter is measured against a structural stand-in;
- shared-node DAG extraction: the measured tree double-count versus the single-payment result on a fanout island, a diamond island whose extracted graph is proved minimal by exhausting every alternative, a cost-attractive cycle that must be rejected, a nested-root island where one root is another root's child (proved optimal at 3.0 by the Rust solver), the deterministic greedy fallback and its measured optimality gap, exactness at 496 candidate e-nodes across independent diamonds, the documented greedy fallback on a single connected component just above the 500-node gate, and the deterministic 32-layer extraction selection;
- the ORT execution gate: ONNX Runtime loads and runs FP32 ResNet-18/ConvNeXt-Tiny/ViT-B/32, static INT8 ResNet-18, a dynamic-batch MLP at several batch sizes, and the `cond` + bounded `scan` model for both branches, with numerical parity in every required job;
- the CLI entry points.

## Limitations

- The test suite uses synthetic modules that reproduce the relevant graph patterns, plus real torchvision architectures (ResNet-18, ConvNeXt-Tiny, ViT-B/32) with random initialization; it does not run pretrained checkpoints, including pretrained VLA, DiT, or BEV models.
- Ingestion, export, and quantization planning share registered parameter/buffer storage copy-on-write rather than cloning weights. Treat a model as read-only while its compiled graph is alive; mutating the caller's weights after ingestion is visible through the graph. Passes that rewrite a weight materialize a private copy first.
- CI is CPU-only. TensorRT, QNN, and OpenVINO support is validated by operator audits and ONNX structure, not by executing on those devices.
- Equivalence is checked by SQNR and relative L2 on sampled inputs, not by formal verification.
- The e-graph is local to each algebraic island; it is not a whole-program superoptimizer.
- e-graph `einsum` lifting covers two-operand matrix contractions: one contracted index, no repeated index inside an operand, at most one `...` per operand standing for shared leading batch axes, an explicit output, and the output order `batch + free-left + free-right`. Other equations stay opaque and are preserved. `split`/`chunk` are tuple-valued, so they are lifted through their static single-component projections (each selected component becomes a slice of the pre-split tensor); a tuple consumed as a whole stays opaque.
- Slice-of-matmul pruning requires a static single-axis slice with step 1 and non-negative bounds, and a matmul with exactly one FX consumer. A shared matmul keeps its full weight: the splice would duplicate the contraction.
- Minimum-cost DAG extraction (single payment) is NP-hard. The solver is exact and proves optimality when its branch-and-bound search completes; on independent components above 500 candidate e-nodes, or when the expansion budget is spent, extraction falls back to a deterministic single-payment greedy heuristic, which is measured against the exact optimum on a frozen fixture. The budget counts branch-and-bound expansions in the Rust solver (8,192 per component by default), never wall-clock or CPU time, so the same island selects the same e-nodes on every host and load level; a budget fallback returns a valid but possibly suboptimal graph with `mode="greedy"` and `exact=False`. Extraction runs only in the Rust extension: without it the e-graph pass declines with a diagnostic and leaves the graph unchanged.
- Bounded static scan unrolling covers a single init leaf, a single xs leaf, no additional inputs, no reverse flag, and `1 <= K <= 20`; larger, symbolic, or multi-leaf scans stay as ONNX `Scan` and fail strict single-partition export on TensorRT/QNN profiles. Unrolling is top-level only: a `scan` nested inside a `cond`/`while_loop` body is left as ONNX `Scan`.
- Static TorchScript translation handles a fixed ATen op set. Unsupported control flow requires `example_inputs` so the exporter can trace the model.
- Copy-on-write sharing covers registered parameters and buffers (including tied and non-persistent state); plain tensor attributes that are not registered are deep-copied. Shared storage is read-only, so a pass that mutates weights or buffers in place must materialize the owning module first.
- External data externalizes initializer tensors only; tensors stored as node attributes stay inline. An external-data write needs `output_path` and enough free space for the sidecar, and custom-plugin (`markat` domain) exports remain single-file. The automatic threshold is evaluated on the materialized protobuf, so the source model still has to fit in memory while it is exported.

## Repository layout

```text
src/markat/
  backends/       target profiles and QDQ dialects
  benchmark/      measured ONNX Runtime latency harness
  calibration/    activation, mask, and sensitivity profiling
  diagnostics/    node provenance lineage and automatic fault bisection
  egraph/         e-graph core, rewrite rules, lifting/extraction
  exporter/       ONNX/QDQ export, EP audit, bundle and C++ header
  frontend/       FX, TorchScript, torch.export ingestion and metadata
  ir/             canonicalization, operator registry, region discovery/unrolling, zero-copy weight store
  passes/         constant folding, affine folding, fusion, identity cleanup, CSE
  quantization/   quantized ops, planner, SmoothQuant/Hadamard
  robotics/       multi-stream vectorization and loop hoisting
  structure/      attention and weight specialization
  cli.py          demos
tests/            unit, integration, numerical parity, and CLI tests
```

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup and review expectations, [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards, and [SECURITY.md](SECURITY.md) for private vulnerability reporting.

Create a branch, keep the change focused, and add tests for both the successful path and the fallback/error path. Before opening a pull request:

```shell
python -m pytest -q --cov=markat --cov-branch --cov-report=term-missing
```

The change should keep branch coverage above the configured floor and should not lower it. Include the before/after coverage totals in the pull request description.

## Citation

If you use Markat in academic work, citation metadata is available in [CITATION.cff](CITATION.cff).

## License

Markat is licensed under the [Apache License, Version 2.0](LICENSE). Attribution notices are in [NOTICE](NOTICE).

Copyright 2026 Athrva Pandhare.
