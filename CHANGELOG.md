# Changelog

All notable changes to Markat are documented here. This project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- MKT-1408: Rust line-coverage gate in the `cargo` CI job. The job now
  installs cargo-llvm-cov (`taiki-e/install-action@cargo-llvm-cov`, matching
  the 0.8.7 used for the baseline measurement) plus the `llvm-tools-preview`
  rustup component, runs `cargo llvm-cov` over the `crates/markat-egraph`
  Rust tests with `--fail-under-lines 73`, and uploads the full text report
  as the `rust-coverage` artifact. The floor is the measured Rust-only
  baseline (73.08% total lines, 4367/5976) rounded down to the nearest
  integer, so the gate blocks regressions without requiring coverage that
  does not exist yet; per-file closure toward 95% is tracked in #410, #412,
  #413, #415, #416, #418, #419 and #421, and the floor ratchets up as those
  land. The instrumented run selects the lib unit tests plus the engine,
  extract_dag and slots integration tests explicitly, excluding
  `tests/benchmark.rs` (its 15 ms wall-clock threshold is invalidated by
  coverage instrumentation and remains gated by the plain `cargo test`
  step; excluding it changes the measured baseline by zero lines).

- Mechanical governance trust boundary: added `.github/CODEOWNERS`,
  `scripts/governance_guard.py`, and `.github/workflows/governance-guard.yml`
  to enforce HALT 0.1/0.2/0.7 human approval bound to the exact PR head SHA
  while keeping normal code PRs autonomously mergeable once CI is green.

- Hardened `.github/workflows/ci.yml` so the `policy` job always executes
  `scripts/policy_check.py` from the base ref (`.base-check`) on pull requests
  and re-runs on `edited` and `ready_for_review` events.

- Blocking 95% Rust line/region/patch coverage gate (`cargo-llvm-cov` +
  `diff-cover`), strict panic-free Clippy (`crates/markat-egraph/clippy.toml`),
  and monotonic Python+Rust total coverage ratchet against `origin/main` via
  `coverage_baseline.json` and `scripts/coverage_ratchet.py` (MKT-1413, #493).

- MKT-1504 (Refs #331): Add an interval range lattice (`[lo, hi]` with
  `NaN`/`Inf`-safe semilattice join and element-preserving propagation) to
  `ClassMeta` in both Python (`markat.egraph.core`) and Rust (`markat-egraph`),
  along with overflow-, subnormal-, and cancellation-safe floating-point
  reassociation guards gating Tier-1 associativity rules (`add_const_assoc`,
  `mul_const_assoc`, `matmul_assoc_right`, `matmul_assoc_left`, and
  `matmul_*_assoc_*`).

- MKT-1601 (Refs #330): Monotone boolean-circuit core reduction preprocessor
  (`reduce_core` in `crates/markat-egraph/src/extract_dag.rs` and mirrored in
  `src/markat/egraph/extract.py`). Before hitting the `MAX_EXACT_NODES = 500`
  greedy fallback cliff, `solve_single` now iteratively prunes non-groundable
  (cyclic-only) e-nodes, unreachable classes/e-nodes from `roots`, and
  dominated e-nodes (including cascading unreachability), allowing oversized
  islands whose core is `<= 500` nodes to solve exactly (`Mode::Exact` /
  `Mode::Tree`) while preserving `class_bytes` and deterministic tie-breaking.

- MKT-1603 (Refs #330): Bounded branch-and-bound extraction beyond
  `MAX_EXACT_NODES = 500` (up to `MAX_EXACT_NODES * BOUNDED_SEARCH_MULTIPLIER`
  = 2,000 candidate e-nodes under `MAX_EXACT_EXPANSIONS`) in
  `crates/markat-egraph/src/extract_dag.rs`, returning `search.best_selection` /
  `search.best_total` (strictly `<= greedy_total`) with the tighter
  Lagrangian root lower bound on timeout, plus `Solution.optimality_gap` in
  both Rust and `src/markat/egraph/extract.py`.

- Added `lower_4d_linear_to_conv1x1` in `src/markat/passes/fusion.py` (wired into `MarkatSimplifier.simplify`) to lower 4D `flatten(2) -> transpose(1, 2) -> Linear -> transpose(1, 2) -> reshape(B, C_out, H, W)` chains to equivalent `nn.Conv2d(C_in, C_out, kernel_size=1)` modules, and re-pinned `arch15_segformer_mixffn` (`node_delta: 0 -> -14`) (MKT-1705, Fixes #541).

- Extended `fold_affine_norms` in `src/markat/passes/folding.py` to absorb `GroupNorm` / `InstanceNorm` (`affine=True`) scale/bias into exclusively-1x1 `Conv2d` (`padding=0, groups=1, dilation=1`) consumers (`groupnorm_affine_absorption`, `instancenorm_affine_absorption`) and static per-channel residual `add` shifts into single-use `nn.Linear` consumers (`linear_residual_shift_absorption`), and re-pinned `arch34_poolformer_meta` and `arch12_convnextv2_grn` (MKT-1707, Fixes #543).

- MKT-1709 (Fixes #545): Add compile-time pre-contraction of static
  `get_attr` tensor operands in linear `torch.einsum` and `einsum -> einsum`
  chains (`precontract_static_einsum` in `markat.passes.folding`), gated by
  concrete shape/dtype/device/finiteness checks, `_MAX_PRECONTRACT_ELEMS`,
  strict runtime FLOP reduction, `skip_rewrites`, and
  `protected_module_patterns`.

- Added `elide_gqa_repeat_interleave` in `src/markat/structure/specializer.py` (wired into `_specialize_attention_candidates` and `MarkatSimplifier.simplify`) to elide redundant K/V `repeat_interleave(n_rep, dim=1)` and `unsqueeze(2) -> expand -> reshape` GQA head-replication into native `F.scaled_dot_product_attention(..., enable_gqa=True)` (with ONNX dynamo export parity), and re-pinned `arch08_qwen25_gqa_bias` and `arch61_llama3_rope_gqa` (MKT-1711, Fixes #547).

- Behavioral unit tests in `crates/markat-egraph/tests/egraph_cov.rs` covering `egraph.rs` shape conflict formatting, constant bounds propagation, eager folding guards, and rebuild epoch updates (MKT-1408, #412).

- Behavioral unit tests for `FxHasher`, `FastMap`, and `FastSet` in `crates/markat-egraph/tests/fastmap.rs`, bringing `fastmap.rs` to 100% coverage (MKT-1408, #413).

- Add behavioral saturation driver tests in `crates/markat-egraph/tests/saturation_cov.rs` covering unpressured/pressured rule skipping, node-limit epoch preservation, declined rule applications, banned expansive candidates, and `saturate_step` termination (MKT-1408, #416).

- Add behavioral unit tests for `SymDim` arithmetic/parsing, `Layout::decline_diagnostic` error paths, `Layout::reshape` negative-extent validation, and `Layout::from_attrs` malformed input handling in `crates/markat-egraph/tests/slots.rs`, raising `slots.rs` coverage above 95% (MKT-1408, #418).

- Behavioral unit tests for `UnionFind` in `crates/markat-egraph/tests/unionfind.rs`, raising `unionfind.rs` coverage above 95% (MKT-1408, #419).

- Added Rust unit tests covering the PyO3 bindings and conversion helpers in `crates/markat-egraph/src/lib.rs` (MKT-421, #421).

- Structural re-parameterization pass (`parallel_conv2d_collapse`) in `fold_affine_norms` to collapse parallel `Conv2d` + `Conv2d`/`BatchNorm2d`/identity branches (RepVGG / FastViT style) into a single `Conv2d`.

- Single-operation trailing static per-channel scale (`per_channel_scale_fold`) absorption into `Conv1d`/`Conv2d`/`Conv3d`/`ConvTranspose2d`/`Linear` for LayerScale-style patterns.

- Duplicate-target deduplication in `fuse_horizontal_linears` so repeated calls to the same `nn.Linear` on the same input are CSE-shared instead of duplicating weights.

- Complete 101-architecture CI-gating corpus (`arch01_repvgg_block` through `arch101_cross_target_dialect`) with pinned graph-level manifests, Rust e-graph parity checks, and ONNX Runtime execution gates.

- Extended cross-site boundary `Cast` elimination in `markat.ponnx.materializer._eliminate_redundant_cast_pairs`:

  - Supports multi-output `Split` when all non-empty outputs are non-graph-outputs flowing only into matching entry casts, promoted candidates, or dtype-agnostic shape queries (`Shape`, `Size`).

  - Extends `_CAST_PUSH_THROUGH_OPS` with `Split`, `Gather`, `Expand`, `Tile`, `Where`, `Neg`, `Abs`, `Sqrt`, `Reciprocal`, `Pow`, and float `ConstantOfShape`, using per-op float data indices (`_float_data_indices`) so integer indices/shapes/splits and boolean conditions stay untouched.

  - Supports cloning/casting `Constant` (`value` tensor of dtype `FLOAT`) and float `ConstantOfShape` nodes without mutating sources shared with unpromoted consumers.

  - Ignores dtype-agnostic `Shape`/`Size` consumers during Pass A/B closure and redirects them past eliminated `Cast` nodes.

  - Adds Pass C to eliminate identity `Cast(T -> T)` nodes, collapse lossless `Cast(fp16->fp32)->Cast(fp32->fp16)` and `Cast(bf16->fp32)->Cast(fp32->bf16)` chains (never collapsing intentional `fp32->fp16->fp32` rounding), and prune dead `Cast`/`Constant`/`ConstantOfShape` nodes.

- Compose structural e-graph rewrites with precision dialects in portable `.ponnx` exports (`fp16_struct`, `int8_dynamic_struct`, `static_qdq_int8_struct`), keeping existing dialect names intact, deduplicating structurally identical candidates via canonical graph signatures, and preserving target EP legality filtering through the `precision` metadata tag.

- Fold pure-constant subgraphs (`Add`, `Sub`, `Mul`, `Div`, `Where`, `Equal`, `Reshape`, `Unsqueeze`, `Squeeze`, `Expand`, `Cast`, `Slice`, `Concat`, `Transpose`) into static inline initializers before FP16/BF16 casting, with external-tensor and 16 MiB output byte-size guards.

- Apply SmoothQuant (`alpha=0.5`) per-channel outlier migration inside `int8_dynamic` and `int8_static_qdq` candidate generation (and their `*_struct` counterparts) when calibration activation statistics exhibit `max(|act_ch|) / max(median(|act_ch|), eps) > 4.0`, leaving well-behaved layers untouched.

- MKT-1372: Added opt-in upfront energy-additive budget-split pricing (`QuantizationConfig.energy_additive_budget_split`, default `False`) in `src/markat/robotics/loop_hoister.py` (`_energy_additive_floor_delta_db`, `_energy_additive_effective_floor_db`, `_bundle_budget_split_config`, `_energy_additive_combined_sqnr_db`) that uplifts rung-0 per-subgraph target floors by `+10 * log10(G)` dB across `G` error-carrying hoisted graphs while preserving scene-to-step planning order, caller config immutability, and existing MKT-1378/1394 default guardrail behavior.

- MKT-1372: Added `BundleBudgetSplitDiagnostics` and `LoopHoistReport.bundle_budget_split` (plus `LoopHoistReport.summary()` formatting) reporting `G`, applied budget-split delta, effective per-subgraph floors, and rung-0 pre-guardrail distortion-error and energy-additive/rollout SQNR sums before any guardrail escalation.

- MKT-1810 (Fixes #596): Added `markat.egraph.choice_partitioner` (`ChoiceSiteSpec`
  and `partition_choice_sites`) to partition FX graphs into coarse, convex,
  fusion-clean choice sites around MLP, attention, conv-norm-act, and
  multistream blocks without splitting declared `target_profile` epilogue
  producer-consumer edges, and tied isomorphic repeated blocks from
  `markat.passes.block_templates` to a shared deterministic `choice_group_id`.

- Added AOT candidate numerical fidelity gate (`FidelityTolerances`, `FidelityDropEvent`, `FidelityGateReport`, `filter_frontier_by_fidelity`) in `markat.egraph` to prune non-equivalent Pareto frontier candidates against Option 0 using PyTorch or ORT CPU evaluation (MKT-1811, #597).

- Added gray-box EP profiler attribution (`parse_ort_profile_trace`, `parse_trtexec_profile_trace`, `attribute_timings_to_sites`) and regularized ridge-regression `OnlineCostSurrogate` over 5-axis `CostVec` features in `markat.benchmark.profiler_attribution`, with clean Stage-1 latency-share fallback when `profile_trace_opt` is absent or unparseable (MKT-1819).

- **Quantization Scheme Choices in `.ponnx` (MKT-1821, #610):** Added `markat.quantization.ponnx_choices` (`PrecisionCandidateSpec`, `PonnXQuantChoicePlan`, `build_quant_choice_site`, `plan_quant_ponnx_choices`, and `annotate_model_quant_choices`) to emit fidelity-gated `FP32`/`FP16`/`INT8-QDQ` candidate branches as `ai.markat.choice::ChoiceSite` nodes without duplicating shared float weights, while locking safety-critical modules per `protected_module_patterns`.

- Activated all native e-graph rule suites (`unified_ported_rule_names`, `affine_fold_rule_names`, `idiom_structured_rule_names`, `multistream_zipper_rule_names`, and `sdpa_head_rule_names`) in `export_ponnx()` and wired `profile.hardware` into its `RooflineCostModel` (MKT-1835, #676).

- Lifted `nn.Linear` (as canonical `linear`), `nn.Conv1d`/`nn.Conv2d`, `nn.ConvTranspose2d`, `nn.BatchNorm1d`/`nn.BatchNorm2d`, `nn.LayerNorm`, `nn.RMSNorm`, `F.scaled_dot_product_attention`, `neg`, and layout ops (`contiguous`, `clone`, `detach`, `transpose`, `permute`, `reshape`/`view`) in `_lift_site_to_egraph()` with matching FX materialization in `_materialize_candidate_fx()` (MKT-1836, #677).

- Added pure-weight arithmetic recipe ops (`w_add`, `w_sub`, `w_mul`, `w_div`) to `markat.ponnx.schema` and `markat.ponnx.materializer` so `conv_bn_fold` and `linear_bn_fold` bias folding expressions materialize cleanly in `.ponnx` (MKT-1836, #677).

- Added zero-duplication `w_cast_fp16` and `w_cast_bf16` weight recipe ops in `markat.ponnx.schema` and `markat.ponnx.materializer` (MKT-1839, #682).

- Added `_eliminate_redundant_cast_pairs()` in `markat.ponnx.materializer` to eliminate boundary `Cast(low->fp32) -> Cast(fp32->low)` round-trips when adjacent `ChoiceSite`s select the same reduced precision (MKT-1839, #682).

- Added whole-site FP16/BF16 precision candidate generation (`enable_precision_choices`, `precision_choices`) in `export_ponnx()` stacked atop the best structural e-graph candidate (MKT-1839, #682).

- Added `G4` and `H100` GPUs and `v6e1` TPU to `VALID_COLAB_GPUS` / `VALID_COLAB_TPUS` in `scripts/hw_speedup_gate.py` so automated Colab sweeps cover every supported accelerator (MKT-1841, #684).

- Completed test coverage and documentation for `G4`, `H100`, and TPU `v6e1` Colab targets in `tests/test_hw_speedup_gate.py`, `scripts/hw_speedup_gate.py` docstring, and `docs/hw-speedup-gate.md` (constants previously landed in #688 / #725; MKT-1841, #684).

- Added native Tier-1 Shrinking Rust e-graph fusion rules `decomposed_silu_to_silu_left`, `decomposed_silu_to_silu_right`, and `decomposed_gelu_to_gelu` to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs` (MKT-1842, #689).

- Lifted `F.sigmoid`, `torch.erf`, and `torch.special.erf` in `_lift_site_to_egraph()` and materialized `erf` in `_materialize_candidate_fx()` so native Rust `decomposed_silu_to_silu` and `decomposed_gelu_to_gelu` fusion rules fire inside `.ponnx` (MKT-1843).

- Evaluated a uniform all-top-candidate seed (`{gid: num_candidates[gid] - 1}`) in Stage-2 `resolve_whole_graph()` when `len(group_ids) >= 2` so multi-group models eliminate internal boundary `Cast` round-trips in a single step (MKT-1848).

- Added 11 native Tier-1 Shrinking Rust e-graph rules to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs`: `linear_bias_add_fold`, `conv1d_bias_add_fold`, `conv2d_bias_add_fold`, `pow_two_to_mul`, `pow_one_identity`, `pow_half_to_sqrt`, `div_sqrt_to_mul_rsqrt`, `relu_idempotent`, `squeeze_unsqueeze_cancel`, `log_exp_cancel`, and `neg_mul_left` (MKT-1849, #697).

- Added native Tier-1 Shrinking Rust e-graph rules `decomposed_gelu_tanh_to_gelu`, `add_self_to_mul_two`, `exp_log_cancel`, and `neg_mul_right` to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs` (149 total native e-graph rules) (MKT-1850, #698).

- Lifted and materialized `pow`, `sqrt`, `rsqrt`, `exp`, and `log` in `src/markat/ponnx/exporter.py` so the new MKT-1849/1850 strength-reduction, cancellation, and GELU-tanh fusion rules fire directly inside `.ponnx` (MKT-1850, #698).

- Added `_lower_unsupported_ops_for_jaxort()` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) decomposing `LayerNormalization` and `Clip` into XLA-native `ReduceMean`/`Sub`/`Mul`/`Add`/`Sqrt`/`Div` and `Max`/`Min` ops so transformers (`dinov2`, `siglip`, `deit`, `vit`, `segformer`) and mobile CNNs (`mobilenet_v2`, `mobilevit`) execute on Google Cloud TPU `v5e1`/`v6e1` (MKT-1857).

- Added 10 native Tier-1 Shrinking Rust e-graph rules to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs`: `sub_neg_to_add`, `add_neg_to_sub`, `mul_neg_one_right`, `mul_neg_one_left`, `div_neg_one`, `neg_sub_swap`, `sqrt_square_to_abs`, `add_sub_cancel_right`, `sub_add_cancel_right`, and `decomposed_hardswish_to_hardswish` (159 total native e-graph rules) (MKT-1858, #708).

- Lowered ONNX `IsNaN(x)` to `Not(Equal(x, x))` inside `_lower_unsupported_ops_for_jaxort()` (`src/markat/benchmark/oracle.py`) so `dinov2-small`/`dinov2-base` execute cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1859).

- Lowered ONNX `GreaterOrEqual` (`Not(Less(a, b))`), `LessOrEqual` (`Not(Greater(a, b))`), and static-repeat `Tile` (repeated `Concat` along each axis with `repeat > 1`) inside `_lower_unsupported_ops_for_jaxort()` (`src/markat/benchmark/oracle.py`) to unblock `dinov2-base`, `dinov2-small`, `deit-tiny`, and `siglip-base` on Google Cloud TPU `v5e1`/`v6e1` (MKT-1860).

- **Candidate output finiteness & optional parity gate in `resolve_ponnx()` / `resolve_whole_graph()`:**

  - Enabled by default (`check_output_finite=True`), rejecting any candidate producing `NaN` or `Inf` floating-point outputs (e.g. FP16 overflow on `google/efficientnet-b3`) and falling back cleanly to baseline candidate `0`.

  - Added optional `min_sqnr_db` and `min_cosine` floors against baseline candidate `0`.

  - Recorded `rejected_for_parity` on `Stage2ResolutionResult` and `lockfile.metadata`.

- **Whole-block `group_norm` pricing & lifting in the Rust e-graph engine:**

  - Added `"group_norm"` pricing in `crates/markat-egraph/src/cost.rs` alongside `layer_norm`, `rms_norm`, and `batch_norm` (re-porting the `group_norm` part of closed PR #554).

  - Added exact `type(mod) is nn.GroupNorm` lifting and `F.group_norm` extraction in `src/markat/egraph/pass_runner.py` (preserving affine and non-affine modes with numerical parity).

- **TensorRT 10 + CUPTI profiler attribution (`src/markat/benchmark/trt_profiler.py`, `scripts/profile_trt_corpus.py`, `MKT-1869` / `#786`)** combining `IEngineInspector` JSON (`ProfilingVerbosity.DETAILED`), live `trt.IProfiler` median per-layer timings, CUPTI/`nsys` SQLite/Kineto CUDA kernel capture, 9-class bottleneck classification (`REFORMAT_THRASH`, `CAST_FUSION_BARRIER`, `GELU_ERF_CAST_BARRIER`, `FP32_FALLBACK_CONV`, `UNFUSED_ATTENTION`, `UNFUSED_HORIZONTAL_GEMM`, `NORM_BARRIER`, `UNFUSED_POINTWISE_OR_SHAPE`, `INT8_ELIGIBLE_COMPUTE_BOUND`), before/after profile diffing, and cross-corpus Pareto aggregation (`docs/design/trt-profiler-guided-egraph.md`).

- **Native Rust e-graph TensorRT 10 structural rules & symbolic lazy weight ops (`crates/markat-egraph`, `src/markat/egraph/lazy_weights.py`, `MKT-1870` / `#784`, `MKT-1871` / `#783`):** Five rules in `TRT_STRUCTURAL_RULE_NAMES` (`gelu_exact_to_gelu_tanh`, `grouped_depthwise_multiplier_split`, `grouped_depthwise_multiplier_split_bias`, `parallel_conv2d_reparam`, `conv2d_identity_skip_reparam`), three new symbolic lazy weight ops (`w_dw_slice`, `w_conv_pad_sum`, `w_conv_add_identity`, expanding `SYMBOLIC_WEIGHT_OPS` from 20 to 23 with Rust/Python parity), and 5-axis `CostVec` pricing so `.ponnx` `resolve_ponnx()` discovers and auto-tunes structural candidates natively without Python ONNX post-passes. `gelu_tanh` lowers to pure FP16-safe `Mul + Add + Tanh` (zero `Pow`) to avoid TensorRT 10 PWN fusion failures on `sm_75`. Verified end-to-end on live Tesla T4 TensorRT 10.16 (`fastvit_t8`: `5.100x` ORT TRT p50 / `11.408x` layer / `8.813x` CUPTI kernel / `1,590 -> 168` launches / `35.85 dB` vs CPU FP32; `convnext_tiny_224`: `1.174x` / `1.026x` layer / `137 -> 125` launches / `43.93 dB`; `wayformer_perceiver_b64`: `1.051x` / `1.091x` layer / `20 -> 18` launches / `57.30 dB`).

- **Calibrated symmetric INT8 QDQ menu & per-model TRT 10 explicit-QDQ toggling (`src/markat/resolve/trt.py`, `src/markat/ponnx/exporter.py`, `src/markat/resolve/stage2.py`, `scripts/release_registry_gate.py`, `MKT-1872` / `#785`):** pre-transposed `DQ -> MatMul` weights (`axis=1`), `symmetric_per_channel` (`zp=0`) portable QDQ, 8-sample `99.995%` percentile activation scaling, FP16-first parity bisection fallback, and `adjust_trt_providers_for_model()` isolating QDQ engine caches and disabling `trt_int8_enable` on non-QDQ graphs.

### Changed

- **Stress-test review items F2–F4 (`MKT-1307`):** Verified and pinned behavioral invariants for 1x1 conv / layout-pushdown cost gating (F2), pre-e-graph constant-buffer folding before `concat_matmul_fuse` (F3), and target-name grouping in `vectorize_isomorphic_streams` (F4) (`Fixes #385`).

- Added hoist-scoped calibration profile caching in `MarkatSimplifier` (`calibration_cache`) and `hoist_loop_invariant_conditioning`, keyed deterministically by graph IR, parameter/buffer signatures, calibration batch tensor identity/versions, and profiler settings (MKT-1394).

- Added monotonic, bounded gap-adaptive guardrail ladder rung skipping (`_next_adaptive_rung_index` controlled by `QuantizationConfig.adaptive_guardrail_ladder = True`), skipping finite rungs whose combined dB boost is strictly smaller than the measured bundle SQNR gap while never skipping `None` (FP32/no-quant) or terminal rungs.

- **Symbolic e-graph lowering & FX materialization (GH #333 slice 2):** Extended `pass_runner` and `slots.symbolic_slice_bounds` so `einsum`, `cat`, `slice`/`split`, and `select` lower over provable symbolic monomial shapes while declining unprovable bounds, and enabled runtime `size()`-based FX materialization for isolable symbolic `layout` e-nodes across Python and Rust cost models.

- **CI workflow guard invariant (`MKT-1408`):** Added `check_ci_step_guards` in `scripts/policy_check.py` (with unit tests in `tests/test_policy_check.py`) to mechanically verify that every post-skip step in `.github/workflows/ci.yml`'s `rust-ci` and `wheels` jobs carries its `needs.policy.outputs.run_cargo == 'true'` / `run_wheels == 'true'` guard (`Refs #501`).

- **MKT-1503 / #331 (Slice 2 — Stride/Contiguity + Live Fanout Semilattices):**

  - Added `contiguity` (`None | "contiguous" | "non_contiguous" | "mixed"`) and live `fanout` fields and semilattice `merge_from` joins to `ClassMeta` in both `src/markat/egraph/core.py` and `crates/markat-egraph/src/egraph.rs`.

  - Wired `make` hook for `contiguous` / `clone(contiguous_format)` in `EGraph::add_raw`, live `fanout` updates across `add_raw` and `rebuild`, and PyO3 bridge sync in `crates/markat-egraph/src/lib.rs` and `src/markat/egraph/_rs_bridge.py`.

- MKT-1602 (Refs #330): Eliminated full-graph `snapshot()` FFI from the hot
  extraction/pricing path in `EGraphEngine.extract_best`
  (`src/markat/egraph/_rs_bridge.py`) by adding
  `RustEGraph.extract_best_native` (`crates/markat-egraph/src/lib.rs`). When
  using the standard cost model over concrete-shape classes, Rust now builds
  the extraction island, prices all candidate e-nodes natively via
  `cost::price_nodes`, runs `extract_dag::solve_island` with the GIL released,
  and materializes only the winning selected e-nodes back to Python (declining
  cleanly to the existing Python mirror path for custom cost functions or
  symbolic shapes).

- **Cost model (`torch.einsum` FLOP accounting):** Implemented `_einsum_flops` in `RooflineCostModel` (`src/markat/cost_model.py`) to compute exact contraction FLOPs (`2 * prod(output_dims) * prod(contracted_dims)`) for 2-operand, ellipsis/implicit-output, 1-operand reduction, and sequential multi-operand `torch.einsum` calls, and re-pinned affected corpus `flops_delta` manifests (`MKT-1701`, Fixes #537).

- **Passes (MKT-1702, #538):** Absorb trailing finite Python `float`/`int` scalar multiplications into single-use `Conv`/`Linear` weights and biases in `fold_affine_chains`, and deduplicate repeated pure `get_attr` loads in `eliminate_identities_and_cse`.

- **E-graph whole-block lifting (`conv1d`, `conv2d`, `batch_norm`):** Added `conv1d_functional` (`F.conv1d` / `aten.conv1d.default`) and `batch_norm_functional` (`F.batch_norm` / `aten.batch_norm.default`) as whole-block e-graph ops, and extended `conv2d_functional` to accept `aten.conv2d.default`, positional kernel parameters, and concrete shape/dtype validation, with matching Rust and Python cost pricing (`MKT-1702`, Refs #329).

- **Affine folding (FiLM / adaLN-Zero `1.0 + scale` bias fold):** Added `_fold_linear_bias_offsets` in `src/markat/passes/folding.py` (`linear_bias_offset_fold`) to fold static scalar or per-channel `+ const` offsets on single-consumer `narrow`/`split`/`chunk` + `unsqueeze` chains into the conditioning `nn.Linear` bias slice, and updated `arch07_dit_adaln_zero` and `arch51_diffusion_policy_cnn` corpus manifests (`MKT-1704`, Fixes #540).

- **E-graph whole-block lifting (`conv3d`, `conv_transpose2d`):** Added `conv3d_functional` (`F.conv3d` / `aten.conv3d.default`) and `conv_transpose2d_functional` (`F.conv_transpose2d` / `aten.conv_transpose2d.input`) as whole-block e-graph ops with concrete shape/dtype validation, block-template signatures, and matching Rust/Python cost pricing (`MKT-1704`, Refs #329).

- **Horizontal fusion (`fuse_horizontal_convs`):** Added `fuse_horizontal_convs` in `src/markat/passes/fusion.py` (wired into `Simplifier` under `enable_horizontal_fusion`) to fuse 2+ unprotected sibling `nn.Conv1d`/`nn.Conv2d` projections sharing the same input, geometry, `groups=1`, dtype, and device into one grouped-free convolution + `torch.split(..., dim=1)` (`MKT-1706`, Fixes #542).

- Added eval-mode `BatchNorm2d` commutation across spatial GlobalAvgPool (`mean`, `F.adaptive_avg_pool2d`, `nn.AdaptiveAvgPool2d`) and positive `BatchNorm2d` scale migration across `ReLU` into downstream `Conv2d(groups=1)` in `fold_affine_norms` (MKT-1708). Fixes #544

- **Structural Attention (MKT-1710, #546):** Recognize and lower decomposed `baddbmm -> softmax -> bmm/matmul` and manual `((q @ k_t) * scale [+ bias]) -> softmax -> @ v` attention patterns (3D and 4D) into `F.scaled_dot_product_attention` with `head_dim ** -0.5` scale, dtype, rank, and mask safety guards.

- Unblocked `vectorize_isomorphic_streams` across shared `get_attr` grid buffers in `grid_sample` (`arch16_bevformer_multicam`) and added `stack -> bmm -> unbind` batching for isomorphic `Linear` and `split`-tail expert MLP stages (`arch62_mixtral_moe`) (MKT-1712). Fixes #548

- **Horizontal Linear Fusion (`MKT-1713`):** Partitioned mixed-bias sibling groups in `fuse_horizontal_linears` into same-bias 2+ subgroups (biased vs. bias-free) when available, eliminating zero-padded bias parameter bloat on `arch62_mixtral_moe` and `arch64_rwkv6_wkv` without adding extra FLOPs. (Fixes #549)

- **Control-Flow Region Optimization (`MKT-1714`):** Added recursion depth guard (`max_depth`) to `transform_regions`, lifted constant seeding (`collect_lifted_region_constants`) into `fold_constants` inside unshared `cond`/`while_loop` subgraphs, and safe pruning of unused lifted operands (`prune_unused_region_operands`). (Fixes #550)

- **Sinusoidal Positional Encoding Vectorization (`MKT-1715`):** Added `vectorize_sinusoidal_pe` in `markat.passes.fusion` to fuse `cat((sin(k_i * x), cos(k_i * x), ...), dim=-1)` into a single batched phase-shifted `torch.sin`, eliminating redundant trig kernel launches in NeRF / IPE models (`arch49_mipnerf_ipe`, `arch83_nerf_density_color`). (Fixes #551)

- **ONNX-Exportable `cdist` & 2D `rfft2`/`irfft2` Canonicalization (`MKT-1716`):** Lowered `torch.cdist(..., p=2)` / `aten._cdist_forward` to `linalg.vector_norm` over pairwise differences and static-shape 2D `torch.fft.rfft2`/`irfft2` chains (including `.real`/`.imag`, `view_as_real`, and complex `einsum`/`mul`) into precomputed real DFT matrix contractions, enabling native ONNX export and ORT verification. (Fixes #552)

- Updated `scripts/ci_scope.py` (`compute_ci_scope` and `WHEELS_TRIGGER_FILES`) so `run_wheels` is enabled for `src/markat/`, `tests/corpus/`, `tests/test_optimization_corpus.py`, `tests/test_egraph_algebra.py`, and `tests/test_rules_guards.py` in addition to `crates/` and `tests/test_egraph_rs_*` (MKT-1718).

- Documented in `AGENTS.md` that any failing `wheels` matrix check (including `wheels (macos-arm64)` and `wheels (linux-aarch64)`) blocks merge.

- Document mandatory `google-colab-cli` (`colab`) remote GPU/TPU testing workflow, session cleanup rules, and `External runtime dependency` HALT exception in `AGENTS.md`, `docs/gpu-proof.md`, and `CONTRIBUTING.md` (MKT-1833, #660).

- MKT-231: Decoupled the experimental C++20 multi-rate runner header emitter
  (`markat_runner.hpp`) from `markat.exporter.onnx_export` into
  `markat.robotics.cpp_runner` (`emit_cpp20_runner_header` and
  `RUNNER_HEADER_TEMPLATE`), using pure template substitution, current
  `markat.__version__` banner labeling, a formal `EngineSessionLike` C++20
  concept, 64-byte aligned static-arena buffer sizing metadata, and
  `RunnerStatus` null/empty buffer guards. Added unit, structural, and
  validation tests in `tests/test_cpp_runner_emitter.py`.

- **MKT-332 (Peak Live Activation Memory Extraction):** Added deterministic min-live-delta peak activation memory tracking (`peak_live_memory`) and optional `max_peak_memory_bytes` bounding to the native DAG extractor (`extract_dag.rs`, `extract_dag_bounded`), `extract.py`, `_rs_bridge.py`, `pass_runner.py`, `AlgebraicConfig.egraph_max_peak_memory_bytes`, and `TargetBackendProfile.max_peak_memory_bytes`. Unconstrained extraction (`None`) is unchanged.

- Switch repository governance to autonomous velocity mode: remove author-approval blocking gates in `.github/workflows/governance-guard.yml`, `.github/CODEOWNERS`, and `AGENTS.md` so compliant PRs merge without waiting on manual approval.

- Add missing `if: needs.policy.outputs.run_cargo == 'true'` guards to `Install cargo-llvm-cov` and `Rust line coverage gate` in `.github/workflows/ci.yml` so non-Rust PRs skip those steps cleanly.

- **Coverage baseline calibration:** Updated `coverage_baseline.json` `python_branch_coverage` to `97.94` matching the measured `develop_polymorphic_onnx` CI baseline after PR #621 (`MKT-1801`).

- **Coverage baseline calibration:** Updated `coverage_baseline.json` `python_branch_coverage` to `97.87` matching the measured `develop_polymorphic_onnx` CI baseline (`97.87%` from PR #628 CI run `50197850771`, `MKT-1804`).

- **Coverage baseline calibration:** Updated `coverage_baseline.json` `python_branch_coverage` to `97.75` matching the measured `develop_polymorphic_onnx` CI baseline (`97.75%` from PR #634 `test (ubuntu-latest, Python 3.12)` CI run `50207975314`, `MKT-1804`).

- **Coverage baseline calibration:** Updated `coverage_baseline.json` `python_branch_coverage` to `98.01` matching the measured `develop_polymorphic_onnx` CI baseline (PR #619, `MKT-1807`).

- **`ponnx` multi-hop cast push-through & internal cast elimination:** Extended `_eliminate_redundant_cast_pairs` in `markat.ponnx.materializer` with:

  - `low_prec_tensors` dtype inference so unnamed internal `Cast(fp16/bf16 -> fp32)` nodes from per-node precision candidates are cancelled alongside boundary `_exit_cast_*` nodes.

  - Multi-hop forward-available / backward-live dataflow across `Div`, `Resize`, `Softmax`, and existing neutral ops, plus non-mutating FP32→FP16/BF16 initializer clones for `Add`/`Sub`/`Mul`/`Div`/`Concat`.

  - Measured on real `timm/repvit_m1.dist_in1k`: `total_casts` dropped **154 → 58 (-62.3%)**, `exit_casts` **16 → 5**, `entry_casts` **16 → 6**, total nodes **775 → 675 (-100)**.

- **`export_ponnx` kwarg `F.linear` lifting:** Handled `F.linear(x, weight=w, bias=b)` keyword arguments in `_lift_site_to_egraph`, fixing `IndexError` on `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` (`sites=15, groups=4, candidates=30`).

- **Silent `BatchNormAct2d` activation drop fix:** Restricted `BatchNorm` e-graph lifting in `markat.ponnx.exporter` and `markat.egraph.pass_runner` to exact `type(mod)` matches, and explicitly preserved `mod.act` in `_extract_baseline_fx_subgraph` (loudly refusing unknown stateful subclasses). Verified on `timm/mobilenetv4_conv_medium.e500_r256_in1k`:

  - FP32 baseline: `SQNR -587.18 dB (max_abs 1.27e+30)` → **`SQNR 127.33 dB (cos 1.000000, max_abs 5.25e-06)`**.

  - FP16 `cand_last`: `NaN` → **`SQNR 52.47 dB (cos 1.000000, max_abs 2.79e-02)`**.

- Strengthen `AGENTS.md` Phase 5 with an explicit Adversarial Review Mandate requiring reviewers to assume defects exist and reject PRs with dead/unwired config or target YAML fields, cross-EP shortcuts, unaddressed `< 1.00x` regressions or SQNR collapses, or unexercised paths and missing boundary/failure-mode tests.

- Add `- **Adversarial findings checked:**` to the `## Phase 5 Review` schema in `AGENTS.md` Section 4 and enforce concrete, non-placeholder, non-boilerplate audit entries (including multiline bullet support) in `scripts/policy_check.py`.

- **Governance (review round cap & final verification pass):** Added `max_rounds` (default `2` for normal PRs; up to `4` when authorized by `@athrva98` and recorded in the tracking issue or PR description) followed by **1 Final Diff-Scoped Verification Pass** in `docs/policy/review_agent_prompt.md` and `AGENTS.md` Phase 5 (plus Hard HALT #4). After round `max_rounds` passes the full Phase 4 gate, the final pass verifies every final-round finding is fixed (behavioral tests for code/behavior changes, verified evidence for doc-only findings) and `git diff <round_max_rounds_reviewed_sha>..HEAD` introduced zero new defects (`BLOCKER` or `NIT`) or regressions without opening speculative nits on untouched code; a `REJECT` escalates the PR to a human in Draft status. Also clarified that the prompt SHA-256 is computed over canonical LF Git blob bytes.

- Remove dead Python `extract.reduce_core` mirror (and its private `_is_sorted_subset` helper) along with its three mirror-only unit tests in `tests/test_egraph_extract_dag.py` (#734). `markat_egraph_rs::extract_dag::reduce_core` remains the sole implementation.

- Audited `unified_egraph_mode`/`unified_mode` (`src/markat/config.py`, `src/markat/egraph/pass_runner.py`, `src/markat/ponnx/corpus_audit.py`) and `MARKAT_EGRAPH` (`scripts/preflight.py`) and kept them because active callers and tests still rely on them (`unified_egraph_mode=False` in multiple test suites; `MARKAT_EGRAPH` read in `src/markat/egraph/_rs_bridge.py` and tested in `tests/test_preflight.py`).

- Added `ReLU6`/`Hardswish`/`Hardsigmoid`/`ELU`/`SELU`/`PReLU`/`Mish` module-op recognition and orphan elementwise singleton absorption in `partition_choice_sites` to eliminate FP32<->FP16 cast walls on Conv/Hybrid networks (e.g. `mobilenet_v2` 74 -> 25 sites).

- Added CPU-native `.ponnx` precision candidates (`int8_dynamic` via `DynamicQuantizeLinear + MatMulInteger` and calibrated `int8_static_qdq` with `uint8`/`int8` activation dialect support and depthwise `Conv` FP32 preservation), lazy `w_transpose` weight recipe support, and profile-driven `export_ponnx(..., calibration_data=..., probe_ep=...)` candidate selection using `TargetBackendProfile.ponnx_precision_candidates`.

- Recorded measured real-model benchmarks across ORT MLAS (`1.27x–1.68x` on `swin-tiny`/`convnext-tiny`) and OpenVINO EP CPU (`1.45x–2.21x` at `13.79–18.37 dB` on `deit-small`, `swin-tiny`, and `convnext-tiny`) in `docs/model_registry.md`, `README.md`, and `docs/user-guide/targets-and-precision.md`.

- Rewrote `docs/getting-started/quickstart.md` to lead with the `.ponnx` ChoiceGraph compiler (`export_ponnx` / `import_onnx_to_ponnx` -> `resolve_ponnx`), and updated `docs/user-guide/targets-and-precision.md` and `docs/user-guide/robotics-and-diffusion.md` to clearly distinguish measured targets/models from unmeasured static profiles and experimental synthetic-only utilities.

- Consolidated `docs/acceleration.md` into `docs/model_registry.md` as the single living benchmark registry, removed `docs/acceleration.md`, audited all `docs/` and `README.md` references against `src/markat/`, updated Sphinx toctree and CLI/API docs, and recorded verified Tesla T4, NVIDIA L4, and Google TPU `v5e1` results across AV perception/prediction/planning (`WayFormer`, `SparseDrive`, `HiVT`, `QCNet`, `Autoware Diffusion Planner`, `BEVFormer`, `UniAD`) and the vision/dense-prediction matrix.

- Lead `README.md` and `docs/getting-started/installation.md` with `pip install markat-compiler` for PyPI installation, group source/`maturin` build steps under development, and note that `.ponnx` / e-graph compilation requires `markat._egraph_rs`.

- Added measured TensorRT EP FP16 (Myelin) vs Markat FP16 Tesla T4 results to `docs/model_registry.md` and added reproducible `.ponnx` example scripts (`examples/ponnx_vision_demo.py`, `examples/ponnx_av_onnx_demo.py`) linked from `docs/examples/index.md`.

- Add declarative target capability YAML descriptors (`src/markat/backends/targets/{mlas_cpu,openvino_cpu,cuda_gpu,tensorrt_gpu,tpu_xla,qnn_htp}.yaml`), `TargetBackendProfile.from_yaml()`, `ponnx_precision_candidates`, `qdq_symmetry`, convenience constructors (`mlas_cpu`, `openvino_ep_cpu`, `cuda_gpu`, `tpu_xla`), and cached live 1-op EP micro-probing (`probe_ep_capabilities`).

- Expand the living model registry (`docs/model_registry.md`) and `README.md` with EPIC 20 (`#765`–`#773`) real-hardware measurements across object detection, embodied robotics/VLA policies (`lerobot`), visual SLAM (`superpoint`, `lightglue_superpoint`), 3D metric depth, segmentation (`sam2.1`, `upernet`, `mask2former`), human pose (`vitpose`), VLMs (`siglip2`, `clip`, `smolvlm`), edge audio (`whisper`, `moonshine`, `ast`, `wav2vec2`, `hubert`, `clap`), time-series (`chronos`), and edge SLMs (`smollm2`, `qwen2.5`): **38 unique models** verified `valid_ponnx=True` (ORT MLAS), **35** on OpenVINO EP CPU, and **34** on Tesla T4 CUDA EP + TensorRT 10 EP FP16 (`trt_active=True`). Includes four compiler fixes unlocked by the corpus: stripping `torch.export` inline guard assertions and lowering `_is_all_true`/`_is_any_true`, splitting divergent `choice_group_id` candidate menus, functionalizing impure in-place `aten.copy_` view mutations inside `export_ponnx` before SSA site partitioning (`lightglue_superpoint`: `0.0 dB` → `97.12 dB` CPU / `99.01 dB` CUDA), and pinning implicit integer `aten.full` dtypes plus reshaping 0D singleton calibration inputs (`smolvla_base` vision encoder: `2.03x` MLAS, `1.18x` OV, `1.38x` vs TRT Myelin / `4.29x` vs CUDA).

- Added zero-calibration per-channel weight-only INT8 QDQ (`"int8_qdq"`) as a 3rd candidate family alongside FP16/BF16 in `.ponnx` `ChoiceGraph` with `w_quant_int8` and `w_quant_int8_scale` weight recipes (defaulting to AVX2 `vpmaddubsw`-safe scaling).

- Added `import_onnx_to_ponnx()` (`src/markat/ponnx/onnx_importer.py`) to wrap existing ONNX models (e.g. autonomous-vehicle ML planners and prediction networks) into validated zero-duplication `.ponnx` ChoiceGraphs with FP16/BF16/INT8 QDQ precision candidates.

- Add mandatory release model registry gate (`benchmarks/registry_manifest.yaml`, `scripts/release_registry_gate.py`) covering every runnable real-weight model from `docs/model_registry.md` with strict zero-emulation proof validation (`markat-release-registry-proof/v1`), Colab CLI dispatch with guaranteed `colab stop` cleanup, shard merging, and deterministic Markdown rendering, mechanically enforced on release version bumps by `scripts/policy_check.py` and documented in `AGENTS.md`.

- Added `_find_parity_safe_fast_seed` deterministic binary-split group bisection in `markat.resolve.stage2` (with canonical-tuple caching and `max_parity_bisect_probes` cap, default `24`, without consuming latency evaluation budget). When a fast seed (`c_init`, `c_uniform_top`, `c_uniform_base_prec`, or any `extra_seed`) fails the active parity gate while `c_base` passes, bisection isolates only the parity-breaking outlier groups, reverts them to FP32 baseline (`0`), and benchmarks the resulting mixed-precision candidate as a high-priority Stage-2 seed.

- Exposed `bisect_probes_used: int = 0` on `Stage2ResolutionResult` and `max_parity_bisect_probes: int = 24` on `resolve_whole_graph`.

- Wired `extra_seeds`, `allowed_candidates_by_group`, and sensitivity bisection into `_resolve_whole_graph_disk_backed` so disk-backed 1B–3B models receive identical seeding, pruning, and mixed-precision recovery as in-memory models.

- Tightened `_violates_monotonicity_floor` and final floor validation to enforce strict median improvement (`p50_ms < baseline.p50_ms`) plus statistical significance for non-baseline winners.

- Added `Stage2ResolutionResult.winning_site_overrides: dict[str, int]` and propagated per-site overrides through `PonnXLockfile` and both in-memory and disk-backed Stage-2 materialization/evaluation paths.

- Added per-site binary-split drill-down (`_find_parity_safe_fast_seed_with_site_overrides`) so repeated-block `choice_group_id`s keep safe sites on fast candidates and revert only parity-violating sites via `site_overrides`, strictly respecting `max_parity_bisect_probes` and the `p50_ms` monotonicity floor.

- Fixed `extra_seeds` exclusion so seeds matching unevaluated uniform candidates (such as single-group repeated-block models where `len(group_ids) < 2`) are always evaluated, parity-checked, and monotonicity-guarded even when `c_init` falls back to baseline.

- Added git-tracked protected review agent prompt (`docs/policy/review_agent_prompt.md`), human-approval protection in `.github/CODEOWNERS` and `.github/workflows/governance-guard.yml`, zero-open-nits mandate in `AGENTS.md`, and SHA-256 / all-comments-resolved validation in `scripts/policy_check.py`.

- Allowed `timm.*` `nn.Linear` subclasses during `.ponnx` lifting/export, extended `low_prec_tensors` mixed-input guards to `Conv`/`ConvTranspose`/norm ops, and enforced the parity gate at Stage-2's final fallback floor (#735).

- Fixed optional/literal `attn_mask` and `is_causal` handling for `F.scaled_dot_product_attention` during `.ponnx` subgraph export (#731).

- Extend `_lower_unsupported_ops_for_jaxort()` constant-array propagation (`Constant` inline attrs, `Unsqueeze`, `Squeeze`, `Reshape`, `Cast`, `Add`, `Mul`, and `Slice`) so non-initializer constant `Tile` repeats and all-zero `Pad` chains lower cleanly for `jaxonnxruntime`, and align `Conv` bias dtypes to weight dtypes independently of input dtype (#733).

- Complete exact-EP zero-emulation re-benchmark sweep (all 5 native EPs, zero CPU fallback) and controlled `.yaml` target-profile ablations across all 6 EP/device configurations (`docs/model_registry.md` Section 9), plus Phase 2 RCA fixes (`#779`):

  - Lower `HardSigmoid` and clamp `INT64_MAX` `Slice` bounds in `JaxXlaOracle` (`c197c40`), and default TPU FP32 `matmul_precision` to `"high"` (`f669a73`, proved live via `TPU_MATMUL_DIAG` raising `mobilenet_v2_1_0_224` `24.96 -> 70.04 dB` and `resnet_50` `25.72 -> 69.34 dB`).

  - Lower `Mish` to `Mul(x, Tanh(Softplus(x)))` in `.ponnx` materializer for OpenVINO EP (`4d0ff15`), eliminating CPU fallback on `diffusion_pusht_unet@openvino` (`1.112x`, `49.01 dB`).

  - Reuse structural ONNX subgraph templates under calibrated portable export (`824dc49`), unblocking `act_aloha_transfer_cube`, `act_aloha_insertion`, and `qwen2_5_0_5b_instruct`.

  - Pass `output_path` for `>1.8 GiB` external-data models (`d55fbcd`) and release ORT sessions before `TemporaryDirectory` cleanup on Windows (`c7a3ec4`) in `scripts/release_registry_gate.py`.

- Fix `.ponnx` export, materialization, external-data streaming, verification, ONNX import, corpus audit, schema validation, lazy weight evaluation, choice partitioning, and Rust e-graph bridge invariants (U1-F-001 through U1-F-021, Refs #779).

- Fix resolve pipeline, runtime oracle, timing cache, legality, TRT pruning, and release/speedup gate correctness (Issue #779 U2/U4):

  - Forward `warmup_iters`/`timed_iters` from `resolve_ponnx` into `resolve_whole_graph` (in-memory and disk-backed) and enforce paired interleaved `(c_base, candidate)` acceptance at the final monotonicity floor.

  - Reuse `_unwrap_inner_oracle`, fail closed when non-CPU oracles lack `providers`/`run_outputs`, distinguish EP/session initialization errors from candidate parity failures, reject non-finite reference or candidate tensors, enforce exact non-float dtype/value equality, and raise when baseline fails to execute.

  - Extend `TimingCacheKey` with normalized `provider_options`, `warmup_iters`, `timed_iters`, and `enable_profiling`; detect real accelerator `device_kind` (distinguishing TPU v5e1 vs v6e1); skip caching external-data `ModelProto` without `base_dir`; write cache entries atomically with corrupt-JSON warnings; restrict warm-start priors to exact `(subgraph_hash, input_shapes)` matches.

  - Filter backend legality before TRT pruning, enforce `opset_version`/`qdq_symmetry`/`qdq_dialect`/`QLinear*`, recurse into `If`/`Loop`/`Scan` subgraphs, default `QuantizeLinear` zero-point to `UINT8`, pass `provider_options` to `probe_ep_capabilities`, and stop swallowing `ValueError` in `resolve_ponnx`.

  - Fix TRT unit mismatch via lexicographic ranking, expand unsupported TRT ops, emit `int8_static_qdq` and single-group seeds, enforce `max_candidates_per_group` strictly, and route `resolve_regimes` through `resolve_ponnx`.

  - Clone `SessionOptions` and inline parsed profile traces in `OrtEpOracle`, reject mixed CPU-first provider lists and ambiguous JAX aliases, restore `jaxonnxruntime.config` in `finally`, match `LayerNormalization` `eps` dtype, fix output dtype inference, cache lowered JAX callables, and handle external-data sidecars in `TrtexecOracle`/`RemoteHilOracle`/`replay_lock`.

  - Wire real `CostVec` features into gray-box ranking, test clearing `site_overrides` on current choice in coordinate descent, seed non-zero inputs in `synthesize_ponnx_input_feed`, validate caller oracle EP identity, interleave Stage-1 candidate order, handle NumPy `bfloat16`, default opset to 19, remove dead `_find_parity_safe_fast_seed`, and fix `runner.py` `_artifact_bytes` and primary provider assertion.

  - Harden `scripts/hw_speedup_gate.py` and `scripts/release_registry_gate.py`: record and reject `oracle_mode='mock'` under strict mode, enforce per-output parity floors and paired interleaved timing, reject hybrid CPU EPs, unknown models, bad `git_sha`, mismatched `speedup`, and out-of-range `cos`, fail closed in `render_docs`, expand real loader families/adapters, fix Colab runner bootstrap, and preserve original `exec` exceptions on `colab stop` failure.

- Standardize canonical EP names (`QNNExecutionProvider`, `JaxXlaExecutionProvider`), unify all 6 target YAMLs as the single source of truth for hardware/epilogue/reformat/memory/NVDLA profile fields with strict type, range, and cross-field validation, harden live EP probing (CPU fallback rejection via session config + profiling, BF16 probing without requiring `np.bfloat16`, `Conv`/per-channel/asymmetric QDQ probes, `jax.jit` TPU probing, opset/runtime/device cache keying, no caching of inactive probes), remove dead uncalibrated roofline latency-prior helpers and unused `timing_cache`/`fingerprint` config fields, wire `--probe-ep`/`--min-sqnr`/`--min-cosine`/`--cache-dir` and `markat.__version__` in the CLI, and tighten `ingest`, `onnx_export`, `config`, `cpp_runner`, and `loop_hoister` validation and invariants (#779).

- Hardened `crates/markat-egraph` soundness, integer eager folding, symbolic weight parity (`SYMBOLIC_WEIGHT_OPS` + propagators matching Python), `dtype_bytes()` for FP8/complex dtypes, dead arm/docstring cleanup, and `canonical_dag_hash`/`extract_pareto_k` input validation (`#779`).

- Tightened `scripts/policy_check.py` (fail-closed missing base ref, manifest floor/backend regression guard, `pyproject.toml`/`Cargo.toml` version sync, docs release markers, language-matched substantive test checks, multi-item Rust `#[allow(...)]` and `.unwrap()`/`.expect()`/`panic!()` bans, case-sensitive `# noqa`, `warnings.simplefilter`/`action="ignore"`, multi-line timing assertions, explicit benchmark allowlist, broadened swallowed-except AST checks, `policy_check.py` wording scan outside regex literals, and CI token enforcement for live issue checks) with regression tests (`#779`).

- Reconciled `benchmarks/registry_manifest.yaml`, `docs/model_registry.md`, `README.md`, and `docs/user-guide/targets-and-precision.md`: added `RELEASE_REGISTRY_START`/`END` markers, replaced fabricated AV ONNX node-count shapes, moved known runtime/FP16 bugs to `excluded_known_blockers` with strict `35.0 dB / 0.999` floors on remaining entries, reconciled full repo IDs, removed nonexistent SHA `e84204` and ephemeral `scratch/` paths, updated unified rule count (`50`) and `SmolVLM2-500M-Video-Instruct`, separated `cand_last` and `Pre-tune`/`Tuned` tables, disclosed `v1.2-dev` regressions and `Qwen2.5-0.5B-Instruct` resolution limits, and added `cuda_gpu`/`tensorrt_gpu` plus `resolve_profile(None)` vs `mlas_cpu()` details (`#779`).

- Fix mixed `float`/`float16` `Concat` and multi-input elementwise ops (`Add`, `Sub`, `Mul`, `Div`) in `_build_whole_site_precision_candidate()` when inputs have `UNDEFINED` elem_type or share a `FLOAT` `Constant` with `Resize` scales/roi, while preserving integer/bool `Concat` dtypes.

- Fixed `ScatterND` float/float16 dtype mismatches in whole-site precision candidates (reproduced on `torchvision.models.swin_t`) by rewriting `ConstantOfShape` default/FLOAT `value` attributes to the target precision and casting un-remapped float `data`/`updates` operands on `ScatterND`, `ScatterElements`, and `Where` while keeping index/condition inputs untouched.

- Fixed `_build_whole_site_precision_candidate()` to remap internal consumers of float graph-output tensors directly to the reduced-precision tensor before the site exit `Cast`, eliminating mixed `(float, float16)` errors on multi-output AV graphs (`commaai/openpilot_driving_models`, `AXERA-TECH/bevformer`).

- Rewrote `README.md` for Markat 1.0 (`.ponnx`-first Quick Start, compiler-not-runtime positioning, TensorRT EP FP16 Myelin, `onnx/optimizer`, AV, OpenVINO EP, and MLAS benchmarks, and updated examples/targets tables) and added verified OpenVINO EP (`openvino 2025.4.1`) + MLAS measurements to `docs/model_registry.md`.

- Unwrap `CachedRuntimeOracle.oracle` providers and fail closed on non-finite outputs in Stage-2 parity gating even when baseline reference outputs are unavailable; require proven low-precision inputs for exit-cast elision and enforce producer closure during Pass B cast push-through pruning to prevent mixed FP16/FP32 `MatMul` and residual `Add` mismatches.

- **fix(egraph):** Guard unified ported identity rules (`pow_one_identity`, `log_exp_cancel`, `exp_log_cancel`) with `identity_preserves_dtype` in `crates/markat-egraph` so mixed-dtype promotion (for example `int32 -> float32`), missing/empty dtypes, and shape mismatches are refused, matching the existing standard identity rule guards (`add_zero_right`, `add_zero_left`, `sub_zero`, `mul_one_right`, `mul_one_left`, `div_one`) already landed in PR #220. (MKT-1302, #380)

- Enable head-split/merge-aware SDPA restructuring (`sdpa_head_split_transpose`, `sdpa_head_split_permute`) and `enable_gqa=True` SDPA lifting by default, with explicit opt-out via `MARKAT_SDPA_HEAD_RESTRUCTURE=0` (`false`/`no`/`off`), and preserve `enable_gqa=True` when probing or re-emitting non-equal-head `sdpa` e-nodes (`MKT-1405`, `#489`).

- Added 6 native Tier-1 Shrinking Rust e-graph rules to `UNIFIED_PORTED_RULE_NAMES` in `crates/markat-egraph/src/rules.rs` and `scheduler.rs` (`add_sub_cancel_left`, `sub_add_cancel_left`, `add_mul_factor_left`, `add_mul_factor_right`, `add_mul_factor_left_right`, `add_mul_factor_right_left`) and tightened `add_sub_cancel_right` / `sub_add_cancel_right` with shared exact dtype/shape and NaN/Inf/interval soundness guards (enabling `float32` cancellation on `arch34_poolformer_meta` and common-scalar factoring on `arch64_rwkv6_wkv`; 165 total native e-graph rules) (MKT-1703, #539).

- **Symbolic lazy weight algebra (`MKT-1801`):** Added symbolic weight e-node ops (`w_ref`, `w_cat`, `w_scale`, `w_bias_shift`, `w_fold_bn`, `w_svd_u`, `w_svd_v`, `w_block_diag`, `w_reshape`) with exact shape, dtype, and approximation error-bound metadata propagation in Rust and Python, plus the on-demand `WeightRecipeEvaluator` (`Fixes #586`).

- Partitioned e-graph rewrite rules into **Tier 1** (directed collapse / unconditional shrinking rules) and **Tier 2** (choice-preserving / hardware-ambiguous tactic rules) across Rust (`crates/markat-egraph`) and Python (`markat.egraph.scheduler`, `markat.egraph._rs_bridge`).

- Added `saturate_stratified` (and `saturate_stratified_report` in Rust) to run Tier-1 collapse to fixed point under its own budget before running Tier-2 tactics under isolated node and iteration budgets, preserving deterministic integer-only budget control.

- Added Tier-2 horizontal sibling fusion rules (`horizontal_linear_fuse`,
  `horizontal_linear_bias_fuse`, `horizontal_conv1d_fuse`,
  `horizontal_conv1d_bias_fuse`, `horizontal_conv2d_fuse`,
  `horizontal_conv2d_bias_fuse`) in `crates/markat-egraph/src/rules.rs` and
  classified them as `RuleTier::Tier2` (`RuleClass::Bridge`) in both Rust and
  Python schedulers.

- Non-destructively emits `slice(linear(x, w_cat(...)))` and
  `slice(conv1d/conv2d(x, w_cat(...)))` alongside the original unfused sibling
  nodes, enforcing mixed-bias zero-bloat guards (MKT-1713) and protected-module
  guards (MKT-230).

- Exposed `horizontal_fusion_rule_names()` and `set_protected_patterns()` on
  `RustEGraph` / `EGraphEngine` and added `linear` pricing/evaluation support.

- **Tier-2 affine folding e-graph rules (`MKT-1804`):** Added Tier-2 e-graph rewrite rules for BatchNorm folding into Conv/Linear (`w_fold_bn`, `w_bias_shift`), FiLM/adaLN-Zero bias-offset and affine folding (`w_scale`, `w_bias_shift`), and trailing scalar scale absorption (`w_scale`) with eval-mode/const-stats, rank/broadcast/dtype, and overflow/subnormal safety guards (`Fixes #589`).

- Added 16 Tier-2 e-graph rewrite rules in `crates/markat-egraph` (classified in `scheduler.rs` and `markat.egraph.scheduler`) for bidirectional idiom recognition (`decomposed_attn <-> sdpa`, `decomposed_rms <-> rms_norm`, `decomposed_rope <-> rope`, `sinusoidal_pe_loop <-> batched_sin`), block-sparse attention specialization (`sdpa <-> block_sparse_attn`), low-rank SVD linear factorization (`linear(x, w) <-> linear(linear(x, w_svd_v), w_svd_u)`), and block-diagonal linear specialization (`linear <-> block_diag_linear` over `w_block_diag`).

- Propagated explicit approximation `error_bound` metadata on `ClassMeta` across `add_raw`, `_rs_bridge`, and the new rewrite rules while preserving baseline derivations alongside rewritten alternatives in the e-graph.

- Added 10 Tier-2 Bridge e-graph rules (`MULTISTREAM_ZIPPER_RULE_NAMES`) in `markat-egraph` implementing bidirectional `[op(s_i)] <-> unbind(op(stack(s_i)))` over shared-weight whole-block ops (`linear`, `conv1d`, `conv2d`, `layer_norm`, `rms_norm`, `whole_block`), preserving distinct-weight (MKT-1307 F4), mutation, hook, and protected-pattern guards.

- Added `unified_egraph_mode: bool = False` on `AlgebraicConfig` and `SimplificationConfig` and wired unified single-e-graph orchestration (`ingest -> stratified Tier 1 -> Tier 2 saturation -> extraction -> splice`) in `MarkatSimplifier` while keeping legacy mode (`unified_egraph_mode=False`) intact.

- **5-axis `CostVec` (`MKT-1807`):** Added deterministic 5-axis vector cost model (`flops`, `mem_bytes`, `op_launches`, `layout_copies`, `peak_live_bytes`) in `crates/markat-egraph/src/cost.rs` (`CostVec`, `price_nodes_vec`, `dag_cost_vec` reusing `extract_dag::peak_live_memory`) and Python mirror (`CostVec`, `_make_enode_cost_vec_fn`) with Rust/Python parity tests (`Fixes #593`).

- **Pareto K-Frontier DAG Extractor (`MKT-1808`):** Implemented `extract_pareto_k` in `crates/markat-egraph/src/extract_dag.rs` (with PyO3 bindings in `markat._egraph_rs` and Python wrapper `markat.egraph.extract.extract_pareto_k`) to prune strictly dominated candidate e-nodes per e-class and extract up to `max_k` structurally distinct, mutually undominated acyclic DAGs via deterministic corner-weight, Chebyshev, and exclusion-penalized scalarizations (`Fixes #594`).

- **Structural Diversity Deduplication & Guaranteed Baseline (`MKT-1809`):** Added `canonical_dag_hash` for deterministic structural DAG hashing (invariant to e-node index ordering and trivial associative re-parenthesizations) and `baseline_selection` pinning in `extract_pareto_k` / `extract_pareto_k_with_baseline` so `candidates[0]` unconditionally preserves the pre-saturation baseline DAG while `1..K-1` hold deduplicated alternatives (`Fixes #595`).

- **`.ponnx` wire specification & validator (`MKT-1812`):** Added `markat.ponnx` (`PONNX_DOMAIN = "ai.markat.choice"`, opset v1 `ChoiceSite` schema, canonical `WeightRecipeTable` for `w_ref`/`w_cat`/`w_scale`/`w_bias_shift`/`w_fold_bn`/`w_svd_u`/`w_svd_v`/`w_block_diag`/`w_reshape`, `.ponnx.data` external weight support, and `validate_ponnx`) (`Fixes #599`).

- Added `markat.export_ponnx` (`markat.ponnx.exporter.export_ponnx` and `ExportPonnXReport`) to export e-graph Pareto frontiers into validated `.ponnx` `ModelProto` artifacts with `ai.markat.choice::ChoiceSite` nodes, template-tied `choice_group_id` sharing, `markat.weight_recipes` derived weights, optional `.ponnx.data` external tensor storage, and zero base-weight duplication (MKT-1813).

- Added deterministic `.ponnx` -> standard `.onnx` materializer (`materialize_onnx`, `MaterializationReport`) and `.ponnx.lock.json` choice lockfile replay (`PonnXLockfile`, `read_lockfile`, `write_lockfile`) in `markat.ponnx` (MKT-1814).

- Add `markat.ponnx.verifier` (`verify_ponnx`, `PonnXVerificationReport`, `BranchVerificationResult`) and the `markat verify-ponnx` CLI command for hardware-free CPU verification of `.ponnx` choice-graph artifacts, branch numerical equivalence, and structural determinism.

- **Pluggable RuntimeOracle & statistical latency comparator (MKT-1816, GH #604):** Added `markat.benchmark.oracle` with `RuntimeOracle`, `LatencyStats`, `LatencyComparison`, `OrtEpOracle` (CPU/CUDA/TRT/QNN/OpenVINO EP support, adaptive warmup, GC guard, and optional ORT profiling), `TrtexecOracle`, `RemoteHilOracle`, `MockRuntimeOracle`, `compute_latency_stats`, and `compare_latencies` (Welch's t-test and bootstrap confidence intervals).

- Added Stage-1 isolated choice-group subgraph extraction (`extract_choice_group_candidates`) and Successive Halving with CI-based early-stopping (`screen_choice_groups`) in `markat.resolve` (MKT-1817).

- Added Stage-2 whole-graph boundary-aware coordinate descent, adjacent-site pair-swap search, and hard monotonicity floor (`resolve_whole_graph`, `Stage2ResolutionResult`) in `markat.resolve` (MKT-1818).

- **Persistent Hardware Timing Cache, Cross-Model Prior Transfer & `markat resolve` CLI (`MKT-1820`):** Added `HardwareFingerprint`, `TimingCacheKey`, `TimingCache`, `CachedRuntimeOracle`, `resolve_ponnx`, and `replay_lock` under `markat.resolve`, and wired `markat resolve` with `--backend`, `--budget`, `-o`, `--lock`, `--cache-dir`, and `--replay-lock` in `markat.cli` (`Fixes #608`).

- Added `markat.resolve.regimes` (`RegimeSpec`, `RegimeArtifact`, `RegimeManifest`, `resolve_regimes`, `select_regime_for_shape`) to resolve dynamic-shape `.ponnx` models into per-regime static-shape `.onnx` and `.ponnx.lock.json` artifacts without ONNX `If` ops.

- Added `generate_regime_dispatch_header` in `markat.robotics.cpp_runner` to emit zero-allocation C++20 host-side regime dispatch headers compatible with TensorRT and QNN execution providers.

- Extended `markat resolve` with `--regimes <spec_json_or_inline>` to emit per-regime artifacts and `regimes.manifest.json`.

- Added `benchmarks/suite_av_trajectory.py` with representative AV trajectory prediction models (`AvPolylineMapEncoder`, `AvAgentMapCrossAttention`, `AvMultiModeTrajectoryDecoder`, `AvTrajectoryPredictor`) and `run_av_trajectory_benchmark(...)` comparing Baseline `.onnx` (Option 0), Legacy AOT scalar-cost `.onnx`, and `markat resolve` `.onnx` over `.ponnx` with zero-regression enforcement.

- Documented the `.ponnx` two-stage polymorphic compilation workflow (`export_ponnx`, `markat verify-ponnx`, `markat resolve`) in `README.md`.

- Added hardware-free CI tests in `tests/test_av_trajectory_proof.py` covering `.ponnx` emission, candidate branch validation, ORT CPU execution, and zero-regression proofs under `MockRuntimeOracle` and `OrtEpOracle`.

- Added `markat.ponnx.corpus_audit` (`AuditModelSpec`, `ModelAuditResult`, `CorpusGapReport`, `audit_model`, `run_corpus_audit`, `format_gap_report_markdown`) to audit models end-to-end through `MarkatSimplifier(unified_egraph_mode=True)` + Tier-2 rules, `export_ponnx`, `validate_ponnx`, `resolve_ponnx` with `OrtEpOracle` (with `ir_version <= 10` clamping and Option 0 zero-regression verification), and ORT CPU numerical parity against legacy `unified_egraph_mode=False`.

- Added deterministic corpus and real-model (`resnet18`, `convnext_tiny`, `vit_b_32`) parity & gap-audit suite in `tests/test_corpus_ponnx_parity.py`, classifying `unsupported_ops`, `missed_rewrites`, `export_failures`, and `ort_parity_failures` for downstream `MKT-1825` and `MKT-1826` work.

- Expanded `.ponnx` baseline subgraph extraction in `markat.ponnx.exporter` to support `MultiheadAttention`, `RMSNorm`, `LayerNorm2d`, `AdaptiveAvgPool2d`, `AvgPool2d`, `MaxPool2d`, `Conv1d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`, `BatchNorm1d`, `BatchNorm3d`, `GroupNorm`, `Hardswish`, `LeakyReLU`, `Dropout`, `Identity`, `Flatten`, `HalfPrecisionLinear`, `HalfPrecisionConv2d`, `INT8WeightOnlyLinear`, `LowRankLinear`, `StaticINT8QDQLinear`, `StaticINT8QDQConv2d`, stateless modules, and `fx.GraphModule` attributes (MKT-1825).

- Fixed iterative static shape/dtype/device/scalar/assert folding, tuple-output edge expansion, `out_rename` propagation in `_export_subgraph_to_onnx`, structural `group_cache` keying in `export_ponnx`, overlapping block-template site deduplication in `markat.egraph.choice_partitioner`, and Windows temp profile directory cleanup in `markat.benchmark.oracle`.

- Ported remaining high-impact external optimization passes (`detach_elision`, `layernorm_affine_absorption`, `rmsnorm_affine_absorption`, `per_channel_scale_linear_fold`, `per_channel_scale_conv_fold`, `conv_transpose_bn_fold*`, and `matmul_horizontal_fuse`/`matmul_bias_horizontal_fuse`) into stratified Rust e-graph rules and wired `affine_fold_rule_names`, `idiom_structured_rule_names`, `multistream_zipper_rule_names`, `unified_ported_rule_names`, and lazy `WeightRecipeEvaluator` materialization in `unified_egraph_mode=True` (MKT-1826).

- Eliminated redundant `propagate_metadata` passes across `MarkatSimplifier`, `run_egraph_simplification`, `run_hierarchical_egraph_simplification`, and `export_ponnx` when graph metadata is already current.

- Moved `group_cache` hit checks ahead of `_lift_site_to_egraph`, reused a single `named_modules()` map across choice sites, and combined outer I/O graph scans in `export_ponnx`.

- Wired optional `TimingCache`, `OnlineCostSurrogate`, and `HardwareFingerprint` warm-start priors and cost biasing into `MarkatSimplifier` and `export_ponnx`.

- Accelerated runtime `.ponnx` resolution by skipping redundant validation/checking inside Stage-2 search loops, avoiding deep-copying unselected candidate subgraphs in `materialize_onnx`, caching parsed `WeightRecipeTable` and `base_weights`, restricting ORT profiling to baseline/init evaluations, indexing `TimingCache` by `subgraph_hash` and `op_signature`, reusing candidate extraction in `resolve_ponnx`, ordering Stage-1 screening by `WarmStartPriors`, skipping duplicate `cand_idx == 0` checks in `verify_ponnx`, and sharing a `TimingCache` across `resolve_regimes`.

- Fixed three `unified_egraph_mode=True` regressions: gated unified-mode external-pass skipping in `MarkatSimplifier` on `enable_egraph=True` so INT4 horizontal Q/K/V fusion still runs when e-graph is disabled, ran nested `cond`/`scan` region simplification (`_simplify_nested_regions`) in unified mode, and added `_expand_unit_dynamic_axes_for_export` in `export_onnx` so unit-sized dynamic axes permitting extent 2 are traced with extent 2 to prevent `nn.MultiheadAttention` 0/1 batch specialization (MKT-1828).

- Fixed `_resolve_static_fx` in `src/markat/egraph/pass_runner.py` to evaluate pure static FX tensor operations (`torch.narrow`, `torch.transpose`, `torch.permute`, `torch.reshape`, `torch.cat`, `operator.mul`, `operator.truediv`, and ATen equivalents) when materializing symbolic weight ops such as `w_scale` and `w_cat`.

- Added `resynthesize_conv2d_modules` and `resynthesize_modules` in `src/markat/egraph/pass_runner.py` (wired into `simplifier.py` and `pass_runner.py`) so `F.conv2d` / `aten.conv2d` nodes emitted after unified `conv_bn_fold` are resynthesized into `nn.Conv2d` leaf modules for `quantization/planner.py`.

- Added a post-Tier-2 Tier-1 cleanup pass to `saturate_stratified_report` (`crates/markat-egraph/src/saturation.rs`) and `EGraphEngine.saturate_stratified` (`src/markat/egraph/_rs_bridge.py`) so Tier-1 shrinking rules such as `affine_branch_lora_merge` fire on forms exposed by Tier-2 rules such as `matmul_assoc_right`.

- Updated island saturation/merge test separators in `tests/test_egraph_island_saturation.py` and `tests/test_egraph_island_merge.py` from `nn.LayerNorm` (liftable in unified mode) to `nn.Tanh` so both legacy and unified modes preserve the two-island boundary.

- **Unified e-graph default cutover:** Set `AlgebraicConfig.unified_egraph_mode` and `SimplificationConfig.unified_egraph_mode` to `True` by default, fixed `SimplificationConfig.__post_init__` to propagate `False` opt-outs bidirectionally, and hardened `simplifier.py` to respect post-init `False` overrides (MKT-1828, Fixes #649).

- **Full corpus & real-model `.ponnx` CI gate:** Cut `tests/corpus/`, `tests/test_optimization_corpus.py`, and `tests/test_real_models.py` over to the default `unified_egraph_mode=True` with re-measured manifests and goldens, expanded `tests/test_corpus_ponnx_parity.py` to gate all 136 corpus models and 3 real torchvision models, and fixed unified-mode `slice` cost-model bounds, `block_templates._ref_key` `_ScalarRef` handling, `enable_horizontal_fusion` gating, `ponnx` `_numel_from_shape` bindings, and `onnx_export` shared-weight optimizer fallback (MKT-1829, Fixes #650).

- Deprecate `unified_egraph_mode=False` in `SimplificationConfig`, `AlgebraicConfig`, and `MarkatSimplifier.simplify` (restoring the `DeprecationWarning` and bidirectional flag sync on `SimplificationConfig` / `AlgebraicConfig` after `#726` removed the shim), as well as direct external calls to legacy `markat.passes.*` pass functions (`fold_affine_norms`, `fuse_horizontal_linears`, `fuse_horizontal_convs`, `eliminate_identities_and_cse`), and document migration to the default `unified_egraph_mode=True` (`.ponnx`) pipeline in `README.md` and `docs/user-guide/pipeline.md` (MKT-1830, `#651`).

- Remove the legacy `unified_egraph_mode=False` external pass pipeline from `MarkatSimplifier.simplify` (top-level `canonicalize_graph`, `vectorize_isomorphic_streams`, `structural_attention`, and the non-unified algebraic block), remove dead top-level legacy passes (`lower_4d_linear_to_conv1x1`, `vectorize_sinusoidal_pe`) and `corpus_audit.py` legacy comparison mode, while keeping `MarkatSimplifier.simplify`, `SimplificationConfig`, and `AlgebraicConfig` APIs compatible (MKT-1831).

- Added `JaxXlaOracle` implementing `RuntimeOracle` for lowering ONNX models via `onnx2jax` or `jaxonnxruntime` and benchmarking `jax.jit`-compiled XLA execution with warmup and `block_until_ready()` synchronization.

- Added standardized oracle matrix presets (`cpu_mlas`, `cpu_openvino`, `gpu_cuda`, `gpu_trt`, `tpu_xla`) via `ORACLE_PRESETS` and `create_oracle`, wired through `markat resolve`, `resolve_ponnx`, `resolve_regimes`, and `HardwareFingerprint` / `CachedRuntimeOracle`.

- Added actionable optional-dependency diagnostics for missing `jax`, `onnx2jax`/`jaxonnxruntime`, `openvino`, `cuda`, and `tensorrt` runtimes.

- Add `scripts/hw_speedup_gate.py` (MKT-1833) to benchmark `Baseline .onnx` vs. `Legacy AOT .onnx` vs. `markat resolve .onnx` across AV trajectory and corpus models using `ORACLE_PRESETS` (`cpu_mlas`, `cpu_openvino`, `gpu_cuda`, `gpu_trt`, `tpu_xla`), with local and headless `google-colab-cli` (`--dispatch colab --gpu|--tpu`) execution, `markat-hw-speedup-proof/v1` JSON + Markdown proof emission, and `--strict` / `--verify-proof` Welch-t zero-regression validation.

- Document interactive `colab-mcp` profiling and automated `google-colab-cli` sweep workflows in `docs/hw-speedup-gate.md`.

- **MKT-1834:** Fixed `JaxXlaOracle` `jaxonnxruntime` `call_onnx_model` submodule lookup, fixed `scripts/hw_speedup_gate.py --dispatch colab` (`colab exec -f` runner, `/content/` tarball upload, and byte-identical baseline reuse), and added hardware-calibrated roofline presets (`HardwareRooflineParams`, `BACKEND_ROOFLINE_PRESETS`, `calibrate_cost_model_from_proof`, and `CostVec::to_roofline_ms`) calibrated from CPU MLAS, Colab T4 CUDA, and Colab TPU v5e1 sweeps.

- Classified strictly-shrinking fold and affine absorption rules (`conv_bn_fold*`, `linear_bn_fold*`, `conv_transpose_bn_fold*`, `layernorm_affine_absorption*`, `rmsnorm_affine_absorption`, `film_linear_bias_offset_fold`, `film_affine_fold`, `trailing_scale_*`, `per_channel_scale_*`, `matmul_horizontal_fuse`, `matmul_bias_horizontal_fuse`) as `RuleClass::Shrinking` (Tier 1) in `crates/markat-egraph/src/scheduler.rs` (MKT-1840, #683).

- Grouped sibling `matmul`/`conv1d`/`conv2d` nodes sharing the same input activation in `choice_partitioner._group_horizontal_siblings()`, materialized e-graph `slice` ops via `torch.narrow`/`operator.getitem`, and priced compile-time weight recipes (`_SYMBOLIC_WEIGHT_RECIPE_OPS`) and `slice` views at zero kernel launch cost in `_compute_island_node_costs()` so horizontal QKV/gate-up fusion candidates survive Pareto pruning (MKT-1861).

- Computed exact `conv2d` FLOPs (`2 * out_numel * w_cin * kH * kW`) instead of the hardcoded `numel * 16` placeholder and priced compile-time constant weight layout transforms (`is_const=True`) at zero runtime cost in `exporter._compute_island_node_costs()` (MKT-1862).

- Added `_tensor_proto_to_torch()` in `src/markat/ponnx/materializer.py` so `BFLOAT16` initializers and `Constant` tensors are decoded via `torch.frombuffer(..., dtype=torch.bfloat16)` instead of crashing inside `torch.from_numpy()` on `ml_dtypes.bfloat16` (MKT-1863).

- Added `_is_nchw_layernorm()` in `src/markat/ponnx/exporter.py` to detect channel-first 4D `nn.LayerNorm` subclasses (`[N, C, H, W]` with `normalized_shape=(C,)`) such as `timm/poolformerv2_s12`, and added fallback `Cast` insertion for `FLOAT` weights missing from `base_weights`/`recipe_table` in `_make_precision_candidate_graph()` to prevent mixed `float`/`float16` `Conv` inputs in `timm/maxvit_tiny_tf_224` (MKT-1864).

- Extended `_lower_unsupported_ops_for_jaxort()` in `src/markat/benchmark/oracle.py` to lower all-zero `Pad` nodes to `Identity`, strip redundant all-zero `pads` attributes from `Conv`, and insert `Cast` nodes when floating `Conv` inputs/weights/biases differ in dtype (unblocking `mobilenet_v2` and `segformer-b0` on TPU `v5e1`, MKT-1865).

- Capped `_group_unclaimed_by_module_scope()` at `_MAX_UNCLAIMED_SCOPE_SIZE = 24` in `src/markat/egraph/choice_partitioner.py` so large multi-block CNN stages (`convnext`, `densenet`, `regnet`, `ghostnet`, `edgenext`, `coatnet`) partition into per-block ChoiceSites instead of collapsing into 2–6 monolithic sites (MKT-1866).

- Set `auto_pad="VALID"` when stripping all-zero `pads` attributes from `Conv` in `_lower_unsupported_ops_for_jaxort()` so `jaxonnxruntime` accepts zero-padded convolutions instead of raising `Invalid auto_pad attribute: NOTSET` (MKT-1867).

- Add zero-copy disk-backed external-data `.ponnx` weight handling (`src/markat/ponnx/external_data.py`, `exporter.py`, `materializer.py`, `resolve/screener.py`, `resolve/stage2.py`, `resolve/cache.py`, `resolve/pipeline.py`) for low-RAM resolution on `>=135M–3B` models (`MKT-1867`, fixes `#777`).

- Stream base weights directly to `.ponnx.data` during `export_ponnx()` without constructing full inline `TensorProto` buffers, keep derived recipe weights in a single append-only sidecar with lightweight descriptors via `ExternalWeightStore`, and run Stage-1/Stage-2 candidate evaluations from ephemeral same-directory skeletons via `DiskBackedWorkspace` (zero hardlinks, full Windows file-lock cleanup).

- Keep `load_external_data=False` in `resolve_ponnx()`, auto-engage disk-backed mode for external-data `.ponnx` files or models `>=128 MiB`, stream final self-contained `.onnx.data` outputs via `write_model_external_streaming()`, and hash external payload bytes directly in `CachedRuntimeOracle` while passing `Path` straight to `OrtEpOracle`.

- Guarded Stage-2 whole-graph resolution in `src/markat/resolve/stage2.py` so `c_init` only replaces `c_base` when strictly faster on `p50_ms`, and the final monotonicity floor reverts to `{gid: 0}` whenever `best_stats.p50_ms > baseline_stats.p50_ms` (eliminating noisy small-batch regressions, MKT-1868).

- Add native TensorRT EP `.ponnx` resolution support (`backend="trt"` / `"gpu_trt"`) in `markat.resolve` with shared persistent `trt_timing_cache_*` and `trt_engine_cache_*` provider options, structural Myelin cost-model candidate pruning before engine builds, TRT-aware fusion boundary seeding, GPU device-name fingerprinting for TRT timing caches, and explicit error vs opt-in CPU fallback when `TensorrtExecutionProvider` is unavailable (`MKT-1868`, `#778`).

- Cast `UNDEFINED`-typed activation/weight inputs feeding `Conv`/`ConvTranspose`/`Gemm`/`MatMul` in `_build_whole_site_precision_candidate()` (`src/markat/ponnx/exporter.py`) to avoid mixed `float`/`float16` `Conv` inputs (`timm/maxvit_tiny_tf_224.in1k`), and extended `init_arrays` in `_lower_unsupported_ops_for_jaxort()` (`src/markat/benchmark/oracle.py`) to fold `Constant` and constant `Concat` nodes so `Tile` lowers cleanly on TPU (`google/siglip-base-patch16-224`, MKT-1869).

- Disabled `enable_profiling=True` during timed `c_base` and `c_init` benchmarks in `src/markat/resolve/stage2.py` so Stage-2 compares baseline and candidates apples-to-apples without ORT profiling overhead skew (MKT-1870).

- Extended `_eliminate_redundant_cast_pairs()` in `src/markat/ponnx/materializer.py` with a fixpoint pass that pulls reduced precision (`fp16`/`bf16`) across precision-neutral structural ops (`Add`, `Sub`, `Mul`, `Relu`, `Silu`, `Gelu`, `AveragePool`, `MaxPool`, `GlobalAveragePool`, `Concat`, `Reshape`, `Transpose`, `Flatten`, `Squeeze`, `Unsqueeze`, `Slice`, `Pad`, `Identity`, etc.) sandwiched between matching exit and entry `Cast` nodes, eliminating interior `Cast` walls that broke ORT `Conv+Add` fusion and caused `ReorderInput`/`ReorderOutput` explosions (MKT-1871).

- Guarded `_eliminate_redundant_cast_pairs()` in `src/markat/ponnx/materializer.py` so `Pad` with a `constant_value` (`input[2]`) and `Clip` with `min`/`max` (`input[1]`/`input[2]`) are not rewired to a different dtype `T` (fixing `google/mobilenet_v2_1.0_224` on Wave 11 T4, MKT-1872).

- **Operator registry `lift_blocker` contract & #329 prep (`markat.ir.ops_registry`):** Added `LIFT_BLOCKER_REASONS` and validated `OpDescriptor.lift_blocker` so every `liftable=False` descriptor declares its exact blocker reason (`functional_twin_liftable`, `unified_mode_only`, `missing_module_lifter`, `missing_egraph_lowering`, `composite_module`, or `splicer_output_view`) while keeping all `liftable` flags unchanged pending the `pass_runner.py` lifting slice. Pinned the 14 cost-only descriptor contracts and verified `nn.GroupNorm` cost-model readiness across `RooflineCostModel` and the Rust `cost.rs` pricer in `tests/test_ops_registry.py`.

- Added the **No-Claude Addendum (Version 1.0)** to `LICENSE` (keeping Apache-2.0 terms and patent grants for all non-excluded parties while excluding Anthropic, PBC, Claude, Claude Code, and associated crawlers/bots), updated `NOTICE`, `pyproject.toml` (`LicenseRef-Apache-2.0-No-Claude`), and `crates/markat-egraph/Cargo.toml` (`license-file = "LICENSE"` with matching `crates/markat-egraph/LICENSE`).

- Added mandatory `## Docs & README Check` PR-body gate and `examples/` → `README.md` sync rule in `AGENTS.md` and `scripts/policy_check.py`, with unit tests in `tests/test_policy_check.py`.

- Enforced a required `## Phase 5 Review` section (Reviewer, Reviewed SHA matching PR head, `Verdict: approve`, and concrete Review comments) in `AGENTS.md` and `scripts/policy_check.py`, with unit tests in `tests/test_policy_check.py`.

- Add deterministic GIL-released parallel site search to `export_ponnx` (`num_workers`, `MARKAT_EGRAPH_THREADS`) and optional `num_threads` forwarding to `EGraphEngine` saturation and `extract_pareto_k`, keeping FX lifting and ONNX emission sequential for byte-identical `.ponnx` output.

- Replaced the stale `0.4.1` CPU-only random-weights table in `docs/acceleration.md` with the verified `0.5.0` `.ponnx` ChoiceGraph benchmark report across Tesla T4, NVIDIA L4, and Google TPU `v5e1`.

- Rewrote `docs/user-guide/pipeline.md` to document the `.ponnx` ChoiceGraph + stratified Rust e-graph + two-stage resolver pipeline.

- Cleaned stale `lower_4d_linear_to_conv1x1` / `vectorize_sinusoidal_pe` references from `README.md` and `tests/corpus/manifests.py`.

- **Coverage baseline restoration:** Restored `coverage_baseline.json` `python_branch_coverage` to `98.3` before merging `develop_polymorphic_onnx` into `main` (PR #641 measured `python=98.40%`, `rust_lines=96.39%`, `rust_regions=95.29%`, `MKT-1824`).

- Added zero-dependency deterministic scoped parallelism in `crates/markat-egraph` (`parallel.rs`, read-only `UnionFind::find_ro` / `compress_all`, `EGraph::root_ids_ro`, within-rule parallel candidate-class matching `ematch_delta_ro_with_threads` / `ematch_delta_with_threads` preserving exact intra-iteration rule semantics, and parallel portfolio `extract_pareto_k_with_threads` in `extract_dag.rs`), exposed via optional `num_threads` and `default_num_threads()` in PyO3 (`lib.rs`).

- **PONNX exporter test coverage:** Added behavioral unit tests in `tests/test_export_ponnx.py` covering edge, fallback, and error paths in `src/markat/ponnx/exporter.py` (MKT-1813, Refs #600).

- Add unit tests in `tests/test_ponnx_materializer.py` and `tests/test_ponnx_schema.py` covering edge-case branches in `markat.ponnx.materializer` and `markat.ponnx.verifier` (Refs #601, MKT-1814).

- Added unit tests in `tests/test_quant_ponnx_choices.py` and `tests/test_resolve_cache_cli.py` covering edge-case branches in `markat.quantization.ponnx_choices` and `markat.resolve.cache`.

- Add unit tests covering remaining missed lines and branches in `markat.egraph.choice_partitioner`, `markat.resolve.screener`, `markat.resolve.regimes`, `markat.resolve.stage2`, `markat.benchmark.oracle`, and `markat.benchmark.profiler_attribution`.

- Add unit tests in `tests/test_egraph_multistream_unified.py` and `tests/test_egraph_slots.py` covering edge-case branches in `markat.simplifier` and `markat.egraph.slots` (MKT-1806).

- Complete `torch.ops.aten.*` and `timm.BatchNormAct2d` lifting in `export_ponnx()` (`_lift_site_to_egraph`) and `choice_partitioner.py`, plus `slice` bound normalization, `layout` lowering, `w_neg` and `w_matmul` symbolic weight recipes, and `decomposed_attn` FX lowering (`MKT-1836`, fixes `#677`), eliminating all 48 `decomposed_attn` lowering errors across the 6-model HF audit (`0 -> 140/140` structural Pareto sites lowered).

- Add 5 Tier-2 Rust e-graph rules (`swiglu_horizontal_fuse`, `geglu_horizontal_fuse`, `layernorm_affine_absorption_linear`, `layernorm_affine_absorption_linear_no_bias`, and `rmsnorm_affine_absorption_linear`) in `crates/markat-egraph` and group direct `layer_norm`/`rms_norm` prefixes into adjacent linear sites (`MKT-1850`, fixes `#698`).

- Add `estimate_proto_bytes()` and automatic `>2 GiB` external-data sidecar spilling in `materializer.py`, `exporter.py`, and `resolve/stage2.py`, unblocking `Qwen/Qwen2.5-0.5B-Instruct` materialization and ORT execution.

- Fence RMSNorm `Pow -> ReduceMean -> [Add] -> Sqrt -> [Reciprocal]` subgraphs in FP32 inside FP16 `.ponnx` sites, restoring `HuggingFaceTB/SmolLM2-135M-Instruct` CUDA EP FP16 SQNR from `-5.80 dB` to `70.39 dB` (`cos=1.0`, `finite=True`).

- Reserve baseline precision candidate slots before structural precision variants in `export_ponnx()`, guard against structural `OUTPUT_TYPE_MISMATCH` before mutating `recipe_table` (unblocking `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `2.695x` CUDA EP), and evaluate derived `recipe_table` weights on demand during `int8_static_qdq` calibration.

- Eliminate the `ModelProto` retention leak in `resolve/stage2.py` (`eval_cache` stores `LatencyStats` only), add a `c_uniform_base_prec` uniform baseline-precision seed, and enforce Welch's t-test (`_is_strictly_faster`) consistently on `c_init` and uniform seeds without overlapping-CI overrides (`1.45x–3.04x` Tesla T4 CUDA EP, `rejected_for_parity=0`; `1.01x–1.25x` interleaved CPU MLAS on vision backbones).

- Add `>2 GiB` external-data streaming SHA-256 hashing (`resolve/cache.py`), temp external-data spilling in `OrtEpOracle.benchmark()`, safe external-data `onnx.checker.check_model()` in `resolve/stage2.py`, and external-data saving in `resolve/pipeline.py`.

- Copy plain Python `get_attr` attributes (tensor and non-tensor) from `ExportedProgram.module()` inside `frontend/ingest.py:_unwrap_exported_program()`, fixing `torch 2.13+` export for `SmolLM2-135M-Instruct`.

- Update `docs/model_registry.md` and `README.md` with measured v1.2 structural audit, interleaved MLAS CPU / cross-EP OpenVINO EP CPU, and Tesla T4 `resolve_ponnx()` CUDA/cross-EP TensorRT 10 EP results.

### Removed

- Removed dead, zero-caller legacy modules and their orphaned tests:

  - `src/markat/egraph/fidelity_gate.py` (and re-exports from `markat.egraph.__init__`) and `tests/test_aot_fidelity_gate.py`

  - `src/markat/quantization/equational_quarot.py` and `tests/test_equational_quarot.py`

  - `src/markat/quantization/ponnx_choices.py` (and re-exports from `markat.quantization.__init__`) and `tests/test_quant_ponnx_choices.py`

- Updated `README.md` and `AGENTS.md` to remove stale references to `MARKAT_EGRAPH=python`, `unified_egraph_mode=False`, and deleted legacy pass functions.

- Removed the deprecated legacy Python identity-folding pass `src/markat/passes/identities.py` (`eliminate_aten_scalar_identities`) and its duplicate unit tests; control-flow region subgraphs (`torch.cond` / `while_loop` / `scan`) now run through the Rust e-graph engine (`run_egraph_simplification`).

- Removed the shadowed duplicate `_is_protected_target` helper from `src/markat/passes/folding.py`.

- Removed `tests/test_legacy_deprecation.py`, `_LEGACY_MODE_DEPRECATION_MSG` and `unified_egraph_mode=False` deprecation warnings from `config.py` / `simplifier.py`, and the ignored `MARKAT_EGRAPH=python` compatibility shim from `_rs_bridge.py` (`MARKAT_EGRAPH` now accepts only unset or `rust`).

### Fixed

- MKT-1407 (Fixes #490): Extract only the tag-matching release section from
  `CHANGELOG.md` in `.github/workflows/release.yml` via
  `scripts/extract_release_notes.py` before invoking `gh release create`,
  truncating gracefully at a line/entry boundary with a link to `CHANGELOG.md`
  when a single release section exceeds 100,000 characters (preventing GitHub
  API HTTP 422 errors from exceeding the 125k release-body limit).

- Use checked `i128` multiplication in `matmul_flops` so large matmul shapes return a whole-batch decline instead of panicking in debug or wrapping to negative cost in release (MKT-1417, #507).

- Generalized multistream stream-batch zippering in `vectorize_isomorphic_streams` to batch multi-input ops (`scaled_dot_product_attention`, elementwise residuals/positional-embedding additions, `bmm`/`matmul`), batch-preserving layout ops (`transpose`, `permute`, `reshape`, `view`, `contiguous`) when repeated compute stages exist, `mean` reductions, and topological ready-frontiers across multi-block transformer vision towers (MKT-256, #256).

- Made Stage-2 parity verification in `src/markat/resolve/stage2.py` fall back to `CPUExecutionProvider` when a custom execution provider fails and fail closed (incrementing `rejected_for_parity`) when a candidate cannot be verified against a successful baseline run.

- Hardened `_eliminate_redundant_cast_pairs` in `src/markat/ponnx/materializer.py` so `low_prec_tensors` checks matching float input dtypes on `Pad`, `Clip`, and `Pow`, and `_prec_of_exit_cast` ignores `_exit_cast_{fp16,bf16}_to_fp32` suffixes when the source is a known `FLOAT` initializer.

- Guarded `low_prec_tensors` propagation in `src/markat/ponnx/materializer.py` so multi-input ops (`Add`, `Sub`, `Mul`, `Div`, `Concat`, `MatMul`, `Gemm`) only propagate a reduced-precision dtype when all non-empty inputs agree, preventing mixed `(float, float16)` `MatMul` type errors seen on `nvidia/segformer-b2-finetuned-ade-512-512`.

- Gate `float64` `Cos`/`Sin` downcast on a new declarative `supports_fp64_trig` capability flag (`false` on OpenVINO CPU profiles, `true` elsewhere) in `export_ponnx()` so OpenVINO EP CPU no longer receives `TensorProto.DOUBLE` `Cos(7)`/`Sin` nodes from sinusoidal positional embeddings (such as `rtdetr_v2_r18vd` and `dfine-small-coco`), while preserving `float64` semantics on default/CUDA/TensorRT/MLAS/TPU/QNN profiles (#661).

- Extend `partition_choice_sites` in `markat.egraph.choice_partitioner` to recognize `aten.*` stack/cat-family sequence consumers (both overloads and packets), follow sequence wrappers (`list`, `tuple`, `operator.add`, `operator.concat`) back to their sequence producers, keep unannotated sequence producers grouped with `operator.getitem` consumers, and preserve per-element `(shape, dtype)` sequence metadata on `ChoiceSiteSpec` (`input_sequence_specs` / `output_sequence_specs`) with empty, single-element, mixed, non-tensor, and `tensor_meta` fallbacks.

- Indented the `/tmp/pr_body.md` heredoc block inside `.github/workflows/release-notes.yml` so GitHub Actions parses the workflow YAML cleanly on pushes touching `release-notes/**` instead of failing with 0 jobs, and added workflow YAML regression tests in `tests/test_workflows.py`.

- Prevent `partition_choice_sites` from splitting a tensor-sequence producer node (e.g. `torch.unbind`, `torch.split`, `torch.chunk`, or opaque list builders) across a `ChoiceSite` boundary from a `torch.stack`/`torch.cat`-family consumer receiving that sequence as a single FX node. This fixes the `torch.stack(act_0)` `TypeError` during `.ponnx` export when `val`/`tensor_meta` metadata is absent on the producer node.

- Restricted e-graph `call_module` lifting in `src/markat/ponnx/exporter.py` and `src/markat/egraph/pass_runner.py` to exact `type(mod)` checks for `nn.Linear`, `nn.Conv{1,2,3}d`, `nn.ConvTranspose2d`, `nn.LayerNorm`, and `nn.RMSNorm`, preventing subclasses that override `forward()` (e.g. `timm`'s `Conv2dSame`, `ScaledStdConv2d`, `LayerNorm2d`) from silently dropping custom behavior (#732).

- The ONNX Runtime CPU execution gate (export_onnx(verify_ort=True) and the optimization-corpus gate) now runs float16 Gemm/MatMul/Conv/ConvTranspose with float32 accumulation on every host. On aarch64 ORT 1.32.0 selects a float16-accumulating kernel that measured 55.9 dB on an artifact that measures 71.2 dB on x86-64; the emitted artifact is unchanged.

- CI `wheels (macos-arm64)` could never start: GitHub retired the `macos-14` runner image (job annotation: `The configuration 'macos-14-arm64-us-default' is not supported`). The job now runs on `macos-15` (Apple Silicon arm64).

- Handled `nn.LayerNorm` subclasses (such as `timm`'s `LayerNorm`) in `_extract_baseline_fx_subgraph()` by checking `LayerNorm2d` first and then `isinstance(mod, nn.LayerNorm)` instead of strict `type(mod) is nn.LayerNorm` (MKT-1837, #678).

- Added a `dynamo=False` ONNX export fallback in `_export_subgraph_to_onnx()` (`src/markat/ponnx/exporter.py`) when `torch.onnx.export(..., dynamo=True)` fails on unsupported ATen ops such as `aten._is_all_true` in `PekingU/rtdetr_v2_r18vd` (MKT-1838, #679).

- Added `w_cast_fp16`, `w_cast_bf16`, `w_add`, `w_sub`, `w_mul`, and `w_div` to `SYMBOLIC_WEIGHT_OPS` and `WeightRecipeEvaluator.evaluate_node()` in `src/markat/egraph/lazy_weights.py` so `resolve_ponnx()` Stage-1 screening evaluates reduced-precision and BN-folded weight recipes directly without error (MKT-1844).

- Preserved literal `bool` `is_causal` kwargs when extracting `F.scaled_dot_product_attention` nodes in `_extract_baseline_fx_subgraph()` (fixes `timm` ViT/DINOv2/DeiT export crash) (MKT-1845).

- Allowed `Cast` nodes inside whole-site FP16/BF16 precision candidates by rewriting `Cast(to=FLOAT)` to the target reduced precision dtype, unlocking precision ChoiceSites on models such as `facebook/detr-resnet-50` (MKT-1845).

- Preserved `FLOAT32` `Constant` inputs feeding ONNX `Resize` (`roi`/`scales`) inside whole-site FP16/BF16 precision candidates (fixes `Depth-Anything-V2-Small-hf` INVALID_GRAPH on CUDA EP) (MKT-1846).

- Unwrapped `None`/shapeless placeholder `attn_mask` kwargs to `None` when extracting `F.scaled_dot_product_attention` in `_extract_baseline_fx_subgraph()` (fixes `timm` ViT/DINOv2/DeiT `IndexError`) (MKT-1846).

- Populated empty `tensor_type.shape` via `SetInParent()` in `_make_value_info()` (`src/markat/ponnx/exporter.py`) so `onnx.checker` accepts shapeless boundary value infos (fixes `timm` ViT/DINOv2/DeiT materialization) (MKT-1847).

- Prevented `_group_unclaimed_by_module_scope()` (`src/markat/egraph/choice_partitioner.py`) from collapsing an entire model into a single `ChoiceSite` when all nodes share one top-level wrapper attribute (e.g., `self.inner`, `self.model`) (MKT-1847).

- Serialized `torch.bfloat16` materialized weight recipes via raw `uint16` bytes in `src/markat/ponnx/materializer.py` instead of calling `.numpy()` (fixes `TypeError: Got unsupported ScalarType BFloat16` on Google Cloud TPU `v5e1`/`v6e1`) (MKT-1851).

- Extended `_eliminate_redundant_cast_pairs()` in `src/markat/ponnx/materializer.py` to handle residual fanout (`len(consumers) >= 2`) whenever all consumers of an FP16/BF16 site's exit `Cast(low->fp32)` are matching entry `Cast(fp32->low)` nodes, eliminating dozens of redundant `Cast` kernels across ResNet, MobileNet, ConvNeXt, MobileViT, ViT, DINOv2, and Depth-Anything residual skip connections (MKT-1852).

- Serialized `torch.bfloat16` tensors via raw `uint16` bytes in `_to_tensor_proto()` (`src/markat/resolve/screener.py`) so Stage-1 screening handles BF16 recipes cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1853).

- Disabled `jaxort_only_allow_initializers_as_static_args` before calling `jaxonnxruntime.call_onnx_model()` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) so `Cast` operators on BF16/FP16 site boundaries execute cleanly on Google Cloud TPU `v5e1`/`v6e1` (MKT-1854).

- Used top-level `jaxonnxruntime.config.update("jaxort_only_allow_initializers_as_static_args", False)` in `JaxXlaOracle` (`src/markat/benchmark/oracle.py`) instead of the nonexistent `jaxonnxruntime.core.config_class` submodule (MKT-1855).

- Retained the evaluated uniform all-top-candidate seed in Stage-2 `resolve_whole_graph()` and guarded against drifting slower than it (fixes `apple/mobilevit-small` losing its `1.35x` uniform FP16 speedup to coordinate-descent drift) (MKT-1856).

- Deduplicated per-layer RoPE, attention-mask, and CSE-merged alias boundary cuts in `loop_hoister` by resolving `prims.*` target names (e.g. `convert_element_type`), whitelisting deterministic pure ops (`cumsum`, `cumprod`, `bitwise_*`, `__and__`/`__or__`/`__xor__`/`__invert__`, `tril`, `triu`, `new_*`, `lift_fresh_copy`, `type_as`, `convert_element_type`), collapsing exact duplicate pure `fx.Node` scene outputs, and matching equal-valued unmutated `get_attr` buffers by tensor contents (#257).

- **Symbolic weight-recipe marshaling & `sdpa` empty-string scale sentinel (`src/markat/ponnx/exporter.py`, `src/markat/ponnx/schema.py`, `src/markat/ponnx/materializer.py`, `src/markat/ponnx/external_data.py`, `src/markat/resolve/screener.py`):** added `w_add`, `w_sub`, `w_mul`, and `w_div` to `_SYMBOLIC_WEIGHT_RECIPE_OPS` so composed `parallel_conv2d_reparam` + `grouped_depthwise_multiplier_split_bias` recipes materialize cleanly across all 4/4 `fastvit_t8` downsample/final blocks, and handled `scale_val == ""` from the Rust bridge on `sdpa` / `decomposed_attn` so Transformer structural candidates (e.g., `wayformer_perceiver_b64` `gelu_erf_to_tanh`) are no longer dropped during FX materialization.

- **Zero-build analytical Stage-1 & `trt_structural` candidate preservation for TensorRT (`src/markat/resolve/trt.py`, `src/markat/resolve/pipeline.py`, `src/markat/resolve/stage2.py`, `src/markat/ponnx/exporter.py`, `MKT-1869` / `#786`):** skips micro-subgraph Stage-1 TRT builds by default (`trt_screen_stage1=False`), preserves distinct `trt_structural` candidates ahead of generic `fp32_struct` during pruning, prioritizes `trt_structural` seeds in `seed[0]`, keeps the native structural candidate at `struct_graphs[0]` as the precision base, and evaluates `extra_seeds` ahead of baseline uniform seeds.

## [1.2.0] - 2026-12-30

### Added
- **74-model / 299-pair release-verified exact-EP Model Registry proof** (`benchmarks/release_registry_proof.json`, `docs/model_registry.md` Section 10) covering 5 native execution backends with `emulated=False`, `fallback_to_cpu=False`, and `session.disable_cpu_ep_fallback="1"`: `CUDAExecutionProvider` (`74/74 OK`, up to `3.83x`), `TensorrtExecutionProvider` (`74/74 OK`, up to `1.01x` vs Myelin; 5 native TRT FP32 parity retries explicitly labeled `trt (FP32)`), `OpenVINOExecutionProvider` (`73/73 OK`, up to `5.63x`), `CPUExecutionProvider` / MLAS (`74/74 OK`, up to `1.54x`), and Google Colab TPU `v5e1` (`TPU:0`, `4/4 OK`, `dinov2_base` `76.15 dB`, `deit_tiny` `1.03x`).
- Real pretrained `HiVT-128` and `HiVT-64` loaders (`av_hivt_decoder`, `av_hivt_temporal`) in `scripts/release_registry_gate.py` using strict allowlist checkpoint unpickling, SHA-256 verification, and strict `load_state_dict` validation.
- Wall-clock `time_budget_s` (with injectable `_clock` for deterministic tests per `MKT-217`) and `paired_confirm_pairs` support across `src/markat/resolve/{screener,stage2,pipeline}.py` and `scripts/release_registry_gate.py`, plus automatic native `TensorrtExecutionProvider` FP32 retry (`trt_fp16_enable=False`) when TRT FP16 collapses below strict parity floors.
- Structural e-graph depth across `crates/markat-egraph` and `.ponnx` exporters (lifted `aten.*` / `timm.BatchNormAct2d` ops, 50 unified ported rules including SwiGLU/GeGLU horizontal fusion and norm affine absorption, `>2 GiB` external-data sidecar spilling, and FP32 RMSNorm reduction fencing), plus zero-emulation exact-EP `.ponnx` resolution and controlled YAML capability-profile ablations (`#779`, `#782`).

### Fixed
- Indented the heredoc body in `.github/workflows/release-notes.yml` so GitHub Actions parses the workflow YAML cleanly, with regression test coverage in `tests/test_workflows.py`.
- Constant-folded static `Resize` chains (with `Transpose` constant propagation) in `src/markat/benchmark/oracle.py:_lower_unsupported_ops_for_jaxort` for `jaxonnxruntime`, unblocking `dinov2_base` on native TPU `v5e1` (`76.15 dB`).
- Eliminated identical-baseline timing jitter in `scripts/release_registry_gate.py:_cmd_local`, skipped backends omitted from `required_backends`, fixed Colab Rust-extension check import (`markat.egraph._rs_bridge`), conditionally installed `lerobot` + `num2words`, moved `nn.Module` to CPU before `export_ponnx`, streamed Colab child stdout over ipykernel `iopub`, and added atomic incremental shard flushing + per-pair fail-closed error recording.
- Documented verified immutable upstream blockers in `benchmarks/registry_manifest.yaml` `excluded_known_blockers` (`diffusion_planner_encoder`, `qcnet_mlp_layer_n4096`, `qcnet_mlp_layer_n2048`, `deformable_detr`, `bevformer_tiny`, `openpilot_supercombo`).

## [1.1.0] - 2026-12-26

### Added
- Declarative EP capability YAML descriptors (`src/markat/backends/targets/{mlas_cpu,openvino_cpu,cuda_gpu,tensorrt_gpu,tpu_xla,qnn_htp}.yaml`), `TargetBackendProfile.from_yaml()`, `ponnx_precision_candidates`, `qdq_symmetry`, and cached 1-op live EP micro-probing (`probe_ep_capabilities()` in `src/markat/backends/probe.py`) (#762).
- CPU-native `.ponnx` precision candidates (`int8_dynamic` via `DynamicQuantizeLinear + MatMulInteger` and calibrated `int8_static_qdq` with `uint8`/`int8` activation dialects and depthwise `Conv` `group > 1` FP32 preservation), lazy `w_transpose` weight recipe support, and profile-driven `export_ponnx(..., calibration_data=..., probe_ep=...)` candidate selection reading `TargetBackendProfile.ponnx_precision_candidates` (#764).
- Measured real-model CPU benchmarks across ORT MLAS (`swin-tiny` `1.62x / 13.26 dB`, `convnext-tiny` `1.13x / 16.87 dB`, `deit-small` `0.83x / 17.22 dB`, `dinov2-base` `1.90x / 0.54 dB`) and OpenVINO EP CPU (`convnext-tiny` `2.21x / 17.36 dB`, `swin-tiny` `1.85x / 13.79 dB`, `deit-small` `1.45x / 18.37 dB`, `dinov2-base` `3.93x / 0.57 dB`) in `docs/model_registry.md`, `README.md`, and `docs/user-guide/targets-and-precision.md`.

### Changed
- Updated `openvino_cpu.yaml` to `symmetric_weight_asymmetric_act` (`uint8` activations + `int8` per-channel weights) and removed the hardcoded `if "tpu"` precision branch from `export_ponnx()`.

### Fixed
- Enforced `qdq_safe=True` on `int8_dynamic` (`|w_q[2k,n]| + |w_q[2k+1,n]| <= 128`) to prevent non-VNNI x86 AVX2 `vpmaddubsw` `int16` saturation (#764).
- Captured non-float (`int64`/`bool`) site inputs during calibration so internal transformer ONNX tensors calibrate cleanly, and deduplicated shared transposed weight `DequantizeLinear` nodes with `t_cache` (#764).

## [1.0.1] - 2026-12-25

### Added
- Deterministic, zero-dependency, safe Rust parallelism in `crates/markat-egraph` (#759): `std::thread::scope` `par_map_indexed`, read-only `UnionFind::find_ro`, intra-rule parallel candidate-class e-matching (`PAR_CANDIDATE_MIN = 1024`, `PAR_CANDIDATES_PER_THREAD = 512`), work-size-gated portfolio `extract_pareto_k_with_threads`, and optional PyO3 `num_threads` + `default_num_threads()`.
- Parallel GIL-released per-site `.ponnx` search in `export_ponnx(..., num_workers=...)` / `MARKAT_EGRAPH_THREADS` (#761), keeping FX lifting and ONNX emission sequential for SHA-256 byte-identical artifacts across worker counts (`nvidia/mit-b2` `36.918 s -> 30.999 s` / `1.19x` at 8w; `swin-tiny` `75.652 s -> 73.434 s` / `1.03x` at 4w).
- `benchmarks/bench_parallel_egraph.py` and real measured parallel benchmark tables in `docs/model_registry.md` (Section 6).

### Changed
- Led `README.md` and `docs/getting-started/installation.md` with `pip install markat-compiler` for PyPI installation (#760), keeping source/`maturin` build instructions under development / older-glibc platforms.
- Updated `docs/user-guide/pipeline.md` (replacing stale `0.5.0` prose with `1.0.1` parallelism documentation) and removed `"not a runtime"` phrasing across `README.md`, `docs/getting-started/quickstart.md`, and `docs/user-guide/robotics-and-diffusion.md`.

### Fixed
- Fixed `_materialize_candidate_fx` in `src/markat/ponnx/exporter.py` (#759) to lower e-graph `slice` unconditionally via `torch.narrow` instead of treating `attrs[3]` (the `0/1` prunable guard) as a step, eliminating the `slice(..., 0)` crash on `slice_matmul` candidates.

## [1.0.0] - 2026-12-24

### Added
- `.ponnx` ChoiceGraph compiler pipeline (`export_ponnx`, `import_onnx_to_ponnx`, `resolve_ponnx`, `validate_ponnx`) powered by the pure safe Rust e-graph engine (`crates/markat-egraph` / `markat._egraph_rs`).
- Hardware-in-the-loop Stage-1/Stage-2 target resolution with default-on `check_output_finite=True`, optional `min_sqnr_db` / `min_cosine` floors, and monotonicity fallback (`L(c*) <= L(c_base)`).
- Living `docs/model_registry.md` with verified real-hardware measurements across NVIDIA Tesla T4 (`TensorrtExecutionProvider` FP16/Myelin and `CUDAExecutionProvider`), NVIDIA L4, Google TPU `v5e1` (JAX/XLA), Intel OpenVINO (`OpenVINOExecutionProvider`, `openvino 2025.4.1`), and CPU/MLAS (`CPUExecutionProvider`), plus head-to-head comparisons against `onnx/optimizer 0.4.2`.
- Runnable `.ponnx` example scripts (`examples/ponnx_vision_demo.py`, `examples/ponnx_av_onnx_demo.py`).
- Mechanical `## Phase 5 Review` and `## Docs & README Check` PR-body gates in `AGENTS.md` and `scripts/policy_check.py`, including the `examples/` → `README.md` sync invariant.
- **No-Claude Addendum (Version 1.0)** appended to Apache-2.0 `LICENSE` (`LicenseRef-Apache-2.0-No-Claude`).

### Changed
- Rewrote `README.md`, `docs/getting-started/quickstart.md`, `docs/user-guide/targets-and-precision.md`, and `docs/user-guide/robotics-and-diffusion.md` for honest compiler-only `1.0.0` positioning (Markat is a compiler, not a runtime).
- Removed legacy pre-`.ponnx` code and tests; bumped `pyproject.toml`, `src/markat/__init__.py`, `crates/markat-egraph/Cargo.toml`, `crates/markat-egraph/Cargo.lock`, and `docs/conf.py` to `1.0.0`.
- Recalibrated `coverage_baseline.json` `python_branch_coverage` from `98.3` to the measured `main` value `97.89` (still above the `95.0%` hard floor; `rust_line_coverage` `95.0`, `rust_region_coverage` `95.0`).

### Fixed
- Internal output remap in `src/markat/ponnx/exporter.py` (unlocking multi-stage `BEVFormer` 23-site compilation).
- Sequence-boundary partitioning (`torch.stack`/`cat`) in `src/markat/egraph/choice_partitioner.py`.
- Fail-closed Stage-2 finiteness gate in `src/markat/resolve/stage2.py` and mixed-dtype producer closure in `src/markat/ponnx/materializer.py`.

### Earlier 0.5.x Unreleased Changes (Rolled into 1.0.0)

### Added
- Release-note fragment workflow (`release-notes/*.md`, `scripts/assemble_changelog.py`,
  and `.github/workflows/release-notes.yml`), CI path-based skip logic in
  `.github/workflows/ci.yml` (`policy` scope outputs so unaffected PRs pass
  `cargo`, `wheels`, and `test` without redundant builds), and updated
  `scripts/policy_check.py` / `AGENTS.md` to accept `release-notes/<slug>.md`
  fragments with post-merge assembly into `CHANGELOG.md`.
- CERES deterministic saturation scheduler, slice 1 (MKT-1385, #470): rules
  are classified Shrinking/Bridge/Expansive in mirrored Rust
  (`crates/markat-egraph/src/scheduler.rs`) and Python
  (`src/markat/egraph/scheduler.py`) cores. Under node-budget pressure the
  Rust saturation driver runs the stable scheduled order, caps each
  expansive rule at a utility-top match quota per iteration
  (const-constant unlocks score first), and bans deferred `(rule, class)`
  pairs for `2**e` scheduled iterations with quota halving per exceed --
  all integer-deterministic, no wall-clock. With a generous budget the
  legacy caller order runs unchanged (golden/equivalence signatures
  byte-identical). Measured on an 8-matrix chain plus a double negation at
  a tight 40-node cap: legacy order triggers only `matmul_assoc_right`,
  pins at 40 e-nodes, and never merges the double negation; scheduled
  order triggers `double_neg` first and fixpoints at 38 e-nodes. Default
  e-graph limits are raised benchmark-gated from 8 iterations / 2,500 nodes
  to 16 / 25,000, gated on the deterministic 10,000-e-node Rust benchmark
  fixture saturating identically at the production defaults. Remainder of
  #470: corpus-scale memory/quality trend recording for the raised cap.
  Classification is by rewrite, not name: `concat_matmul_fuse` (one matmul
  over cats becomes `add(matmul, matmul)`) is Expansive, while
  `concat_matmul_split` and `matmul_concat_fuse` (two matmuls collapse to
  one) are Shrinking; duplicate deferred classes count once per exceed.
  The SmolVLA step golden is recaptured for the raised cap: the one
  2,310-node island that previously truncated at 2,500 mid-saturation now
  fixpoints (step nodes 1919 -> 1903, Unsqueeze 48 -> 32; scene unchanged),
  with SQNR/checker/ScatterND parity identical to main. Rules added by
  later merges are classified by rewrite as they land (`ortho_mul_cancel` /
  `ortho_mul_sdpa` Shrinking; the other ortho pushdowns and the
  `sdpa_head_split_*` folds Bridge -- 76 rules: 34/34/8).
- MKT-605 (Refs #61): Read the Docs Sphinx documentation portal
  (`.readthedocs.yaml`, `docs/conf.py`, `docs/requirements.txt`, and structured
  Getting Started, User Guide, API Reference, Examples, and Development pages),
  plus modernized `README.md` and updated `CONTRIBUTING.md` (`torch>=2.4.0`,
  `markat` CLI, `TargetBackendProfile`, `QuantScheme`, Rust `markat._egraph_rs`
  extension, and removal of stale point-in-time test/coverage figures).
- MKT-1384 (GH#334): semi-naive delta e-matching (`ematch_delta` with per-class
  epoch tracking and upward parent propagation in `crates/markat-egraph`),
  opt-in `aegraph`-style eager intern-time simplification (`EGraph::add_eager` /
  `with_eager_simplify`) for orientable identities and scalar literal
  arithmetic, and flat AC/canonical views for N-way equal-axis `cat` matmul
  fusion (`concat_matmul_fuse`) and multi-term `add`/`sub` constant
  gathering/cancellation (`add_const_assoc`, `add_const_cancel`,
  `sub_const_cancel`).- MKT-1387 (GH#337): equational QuaRot / SpinQuant conjugation in the Rust
  e-graph (`ortho_mul_cancel`, `ortho_mul_add`, `ortho_mul_rms_norm`,
  `ortho_mul_conv2d`, `ortho_mul_matmul`, `ortho_mul_sdpa` in
  `crates/markat-egraph/src/rules.rs`), calibration-distortion-aware pricing in
  `crates/markat-egraph/src/cost.rs` (`CostContext::with_ortho_distortion`),
  and `src/markat/quantization/equational_quarot.py`
  (`apply_equational_quarot_rotations`) closing the `Conv2d` patch-embed
  unconjugated gap while keeping distortion-negative `INT4_GROUPWISE` branches
  unrotated with recorded cost evidence.
- MKT-1405 (GH#329 slice 3): head-split/merge-aware SDPA restructuring
  (`sdpa_head_split_transpose`, `sdpa_head_split_permute` -> `sdpa_bshd` in
  `crates/markat-egraph/src/rules.rs` and `cost.rs`, exposed via
  `sdpa_head_rule_names()` and materialized in
  `src/markat/egraph/pass_runner.py` under `MARKAT_SDPA_HEAD_RESTRUCTURE=1`),
  preserving GQA broadcast, causal/2D/4D masks, and scale fidelity.
- MKT-1382 (epilogue-fusion-aware extraction costing): extraction pricing
  now credits producer-consumer epilogue fusions the target execution
  provider actually performs and charges layout-reformat edges, instead
  of pricing every e-node purely additively. `TargetBackendProfile`
  declares the fusible producer/consumer op sets, the intermediate
  traffic copies rebated per epilogue edge (write + read = 2, a
  deterministic per-profile constant), and the reformat copies charged
  per layout-materialiser edge feeding a contraction (TensorRT declares
  a full copy; CPU EPs keep the legacy view rate). Eligibility is a
  class-edge property -- every candidate of the producer class is a
  declared producer and the class has exactly one consumer owner -- so
  folding the pairwise term into the consumer e-node cost is exact for
  every selection. The term is implemented identically in the Python
  `_make_enode_cost_fn` closure and the native Rust pricer (`cost.rs`,
  MKT-1380 batch path), threaded from `SimplificationConfig.target_backend`
  through the block-template pass into every extraction pricing site.
  Measured first on this host: the 35-entry corpus carries 264 eligible
  epilogue edges (263 matmul->add, 1 matmul->relu; no conv2d-producer or
  QDQ-sandwich edges exist in e-graph islands -- the lift vocabulary has
  no quantize ops) and 79 reformat edges across 219 captured islands,
  and zero of those island selections flip under the new pricing
  (checked for consumer-side, producer-side, and unconditioned variants).
  End to end the monotonicity gate flips twice: the convnext
  layout-pushdown splice is now declined (the pushed form loses the
  matmul->add rebate the kept form earns) and the VLA hoisted step graph
  returns two layout ops (hoisted_call_ops 201 -> 203); both entries are
  re-pinned with measured diffs at unchanged fidelity floors (convnext
  120.0 dB FX / 137.480 dB ORT vs 60.0 dB floors; VLA rollout 143.194 dB
  unchanged). The real SmolVLA golden graphs carry 462 MatMul->Add
  edges, so the value lands for real-graph extraction where the
  alternatives actually differ; synthetic graphs pin both flips with
  exact cost arithmetic. Peak-memory bounding stays
  with the MKT-1605 solver slice (it is a selection constraint, not a
  pricing term) and the QDQ-sandwich rebate waits for quantize ops in
  the lift vocabulary; neither is exercised by this slice.
- Strict mechanical enforcement in `scripts/policy_check.py` (MKT-1412, #492):
  live GitHub API verification of linked issues, full Section-4 PR body schema
  validation, banned attribution/AI-trailer scanning across diffs/commits/PRs,
  Python AST test-quality gate, coverage/linter suppression bans, `plan/`
  commit ban, and Rust parity checks.

### Fixed

- CI `wheels (macos-arm64)` runner starvation (MKT-1417, #512): switched the
  macOS wheel job in `.github/workflows/ci.yml` from `macos-15` (which
  repeatedly cancelled after 15m queued with `runner_id: 0`) to `macos-14`
  (Apple Silicon arm64).

- CI `wheels (macos-arm64)` job dying during the cold PyPI `torch` download
  (MKT-1419, Refs #510): unified the `wheels` job torch install on the PyTorch
  CPU index (`https://download.pytorch.org/whl/cpu`) for all platforms,
  replacing the separate non-macOS CPU-index step and macOS PyPI step. The CPU
  index serves macOS arm64 wheels (e.g. `torch-2.13.0-cp312-cp312-macosx_14_0_arm64.whl`),
  so macOS now uses the same CPU-only install path as the other runners.

- CI `gpu-proof-check` rebase loop (MKT-1418, #514): decoupled `test`, `cargo`,
  and `wheels` in `.github/workflows/ci.yml` from manual `gpu-proof-check`
  (keeping automated `graph-pin-check` as the CI structural gate on all
  compiler paths) and added `--mode proof` to `scripts/gpu_scope.py` so manual
  GPU proofs are only required when `tests/goldens/` or the GPU gate scripts
  change.

- Rust `cost.rs` line coverage 89.91% -> 97.48% under the MKT-1408
  llvm-cov measurement (`cargo-llvm-cov` 0.8.7, method (a); MKT-1416,
  #410): added public-API tests in `crates/markat-egraph/tests/cost.rs`
  for the remaining pricing branches (matmul batch prefixes and overflow
  declines, sdpa batch broadcast/incompatibility, conv2d floor division,
  select/expand/activation pricing, layout steps with unit axes, and
  missing-argument/operand declines). Test-only change; no production
  behaviour changes.

- Rust test wall-clock panics on CI (`wheels (windows-x86_64)`) and under
  `cargo-llvm-cov` instrumentation (MKT-1414, #504): replaced the MKT-217
  wall-clock assertions in `crates/markat-egraph/tests/extract_dag.rs` and
  `crates/markat-egraph/tests/benchmark.rs` with deterministic mode/expansion/
  cost/rule assertions while keeping timing prints for observability.

- CI `graph-pin-check` push failure (MKT-1406): removed the
  `cache: pip` / `cache-dependency-path` configuration from that job's
  `actions/setup-python` step. On push (and non-GPU-scope PR) events the
  job passes through without installing anything, so the pip cache
  directory never exists and the post-job cache save failed with
  "Cache folder path is retrieved for pip but doesn't exist on disk",
  marking the job failed and skipping `test`/`cargo`/`wheels`. Jobs that
  always pip-install keep their pip cache unchanged.

- CI `graph-pin-check` cross-CPU determinism (MKT-1406): omit raw-byte
  `sha256` hashes on floating-point initializers in `scripts/graph_signature.py`
  (keeping exact dims, dtype, byte length, topology, attributes, and exact
  raw-byte `sha256` on integer/bool/quantized initializers) and refreshed
  `tests/goldens/models/smolvla_base.json` from the Linux `torch==2.13.0` CPU
  capture so `ubuntu-latest` CI verifies deterministically across CPU SKUs.

- Block-template output verification on low-precision (`float16`/`bfloat16`)
  models (MKT-1406): floor `_outputs_match` tolerance in
  `src/markat/passes/block_templates.py` at `2 * torch.finfo(dtype).eps` for
  floating-point tensors (leaving `float32`/`float64` strict bounds untouched)
  so 1-ULP CPU rounding differences across x86_64 runners do not spuriously
  reject valid template instantiations and trigger an 8x-slower fallback.

- Removed third-party attribution wording from changelog/docs; author of record is Athrva Pandhare.

### Changed

- Island merging for piggyback canonicalisations (MKT-1388, #473):
  per-island e-graph evaluation now lands per separator-adjacent
  cluster; a mixed cluster (some islands accepted, some declined) gets
  one joint saturation/extraction attempt over the merged sink closure,
  spliced only when the joint form is cost-monotone and emits strictly
  fewer FX nodes than the standalone baseline, with every decline path
  (joint node limit included) landing the standalone outcome unchanged.
  A joint extraction with any dtype-declined sink declines the whole
  merge (pre-probed over the joint selection), never a partial landing.
  Measured on the corpus census: masked-attention narrows are restored
  (node_delta -2 -> -3, mem_byte_delta -614.4 -> -1228.8, back to the
  pre-MKT-1376 values) and multicam stems drop one more node
  (-13 -> -14); six further entries consolidate island events into one
  joint event at identical deltas. Representative-clone saturation
  (`resynthesize=False`) never merges, so recipe semantics are unchanged.
  The SmolVLA golden is recaptured under the joint driver (step census
  Slice 16 -> 94, Split 93 -> 54, Unsqueeze 32 -> 48: +55 ONNX nodes at
  -422 FX nodes, per-segment narrows replacing amortised splits; scene
  census unchanged at 1629 nodes). Recapture ran in a WSL2 Ubuntu env
  matching the CI pins (torch 2.13.0+cpu, onnx 1.23.2, lerobot 0.7.1,
  transformers 5.22.2, python 3.12.3) after the checked-in golden
  reproduced exactly there on the base commit; the captured step
  signature sha256 matches the PR branch CI run. ORT rollout parity on
  CPU is bit-identical to base (SQNR 59.02 dB, checker clean); GPU
  proof remains an owner item at landing.
- Planning migrated to GitHub issues (MKT-1410): tickets are issues
  titled `MKT-<nnnn>: <name>` carrying the `mkt` label, and
  `scripts/plan_queue.py` now queries GitHub via the `gh` CLI
  (`--next`, `--start`, `--record`, `--complete`, `--block`,
  `--unblock`, `--list`, `--status`) with no local state file. The
  local queue files are removed.

- Rust rule-coverage closure (MKT-1408, #415): added 54 integration tests
  in `crates/markat-egraph/tests/engine.rs` covering the remaining
  `rules.rs` branches (signed-zero and identity rules, constant-fold
  dtype/tensor guards, layout canonicalisation and pushdown, LayerNorm/
  SDPA cross-wall commutation, matmul layout associativity and duality,
  and the concat/slice/conv guards). `rules.rs` line coverage under the
  Rust-only llvm-cov gate invocation rises from 49.14% to 99.54%;
  test-only change, no production code modified.

## [0.5.0] - 2026-12-14

### Release highlights

#### New features

- Per-island e-graph saturation with size-aware equal-cost acceptance
  (MKT-1376, #338): each connected island saturates, prices, and splices
  individually under the node limit instead of the whole graph being
  skipped when it exceeds the limit; on the real SmolVLA graphs accepted
  extractions went 3 -> 87 with both engines identical.
- Whole-block lifting of functional SDPA and LayerNorm into the e-graph
  (MKT-1379, #342), plus cross-wall layout commutation rules for the
  lifted nodes and block-template recipe-probe support for whole-block
  ops (MKT-1391, #343).
- Transpose/permute-operand matmul associativity and duality rules in
  both engines (MKT-1377, #328), including the batched tiers
  (MKT-1352, #307).
- SymDim symbolic slot extents (MKT-1383, #340): extents canonicalise to
  monomials and split/merge factorises in the slot algebra, so layout
  rules fire on dynamic shapes instead of declining every symbolic axis.
- Opt-in quantization paths that landed after 0.4.1 and first ship in
  0.5.0: AWQ activation-aware scaling (MKT-303, #185), GPTQ
  Hessian-compensated rounding (MKT-302, #210), scene-cache QDQ
  compression for hoisted bundles (MKT-306, #200), INT4 groupwise export
  (MKT-235, #190; plannable on the generic profile, MKT-234, #195), and
  streaming histogram calibration (MKT-304, #183). Three Colab examples
  exercise the ResNet-18 INT8, ViT AWQ/GPTQ, and diffusion-bundle paths
  (MKT-1301, #214/#215/#240).

#### Fixes

- Semilattice dtype/shape conflict lattice on e-class metadata
  (MKT-1381, #339): conflicting merges record a monotone poison reason
  instead of silently discarding one side, and extraction declines
  dtype-conflicted sinks. Double conflicts (shape and dtype together)
  now record the dtype reason, which dominates shape poison
  (MKT-1397, #350).
- Quantization sensitivity blindness fix (MKT-1370, #320): calibration
  sensitivity, the distortion budget, and the end-to-end guardrail now
  cover every tensor output of a graph, not only the primary one --
  107 of 108 outputs on the real SmolVLA scene graph were previously
  priced at ~zero distortion and could be assigned the
  lowest-precision candidate while output 0 certified the guardrail.
- Bundle-level matched-rollout guardrail in the loop hoister
  (MKT-1378, #325): the matched scene+step rollout is evaluated after
  planning and escalated per graph on a miss, instead of trusting
  per-graph acceptance that cannot see cross-graph composition.
- FP32 compute contract at ONNX export (MKT-1373, #346): bf16/float64
  elementwise ops that ORT CPU cannot execute (or that are
  schema-invalid in bf16) are recomputed in FP32 and cast back to the
  boundary dtype, so INT8/FP8/no-quant SmolVLA denoise graphs load and
  execute on CPU ORT instead of failing at runtime.
- Exporter ORT verification now certifies every exported output, not
  only output 0 (MKT-1374, #346); a corrupt second-or-later output no
  longer ships behind a perfect output-0 score.
- The FWHT insertion gate measures every graph output instead of only
  the primary output (MKT-1375, #346), so a rotation that helps output
  0 while harming a later output is declined.
- Tied/shared `nn.MultiheadAttention` conversion rewrites every call
  site of the tied module (MKT-1367, #318) instead of corrupting later
  sites after replacing the first.
- #316 crash fix (MKT-1368, #322): e-graph extraction no longer flips
  operand dtypes; the dtype-mismatched `index_put` crash on the real
  SmolVLA graph is declined by the extraction guard instead.

#### Performance and determinism

- Deterministic extraction budget (MKT-1393, #345): the exact/greedy
  fallback switch counts branch-and-bound expansions, never wall-clock
  or CPU time, so equal-cost tie selections no longer flip run-to-run
  on a loaded host (the chunk-projection CI flake) and island class
  iteration is in explicit ascending order.
- FWHT gate determinism (#206): both SQNR arms of the insertion gate
  measure in float64, so quantizer tie-flips under CPU dispatch
  rounding (measured 1.48 dB of float32 movement) no longer flip the
  approve/refuse decision across CI hosts.
- Native Rust cost evaluation for extraction (MKT-1380, #356): a whole
  island is priced in one batched native call instead of one Python
  closure call per candidate e-node; selections are byte-identical to
  the Python oracle.
- RSS planner fix (MKT-1371, #321): the degenerate zero-distortion scan
  runs in bounded row blocks instead of materializing full-weight
  predicates, restoring the quantization-mode peak-RSS gate (measured
  growth ~130 MB pre-fix against the cap, ~31.7-32.1 MB post-fix, no
  threshold change).

#### CI, infrastructure, and behavior changes

- Manual GPU proof gate (MKT-1396, #348): the self-hosted `smolvla-gate`
  CI job is removed; GPU verification is a deterministic proof text
  auto-parsed in CI and bound to the PR head SHA, with the parser
  aligned to the emitted profile and SQNR floor (MKT-1398, #349) and
  the self-hosted job restricted to same-repo code before its removal
  (MKT-1395, #347).
- Golden-graph pinning for real models (MKT-1400, #354): the
  gate-passing production graph per model is pinned by a checked-in
  canonical signature and recomputed by the additive `graph-pin-check`
  CPU CI job; it does not replace or exempt the GPU proof.
- CI `test` job timeout raised 45 -> 90 minutes (MKT-1392, #344).
- **Behavior change -- dual-engine collapse: the e-graph engine is
  Rust-only** (MKT-1399 #351, MKT-1401 #352, MKT-1402 #353, MKT-1403
  #355). `MARKAT_EGRAPH=python` is ignored (it warns once per process),
  the Python saturation and extract engines are deleted, and without
  `markat._egraph_rs` a direct extraction call raises the
  missing-extension diagnostic while the pass runner declines at engine
  construction with an `egraph_declined_missing_extension` diagnostic
  and leaves the graph unchanged -- there is no Python-engine fallback
  any more. Rust-path production outputs are unchanged.

The detailed entries folded from `[Unreleased]` follow.

### Added
- MKT-1400: golden-graph pinning for real models. The
  gate-passing production graph per model is pinned by a checked-in
  canonical signature (`tests/goldens/models/smolvla_base.json`:
  baseline cell CI-pinned -- measured CPU production ~266 s vs fp32
  ~1862 s (bundle identical to baseline) and fp8 ~8832 s, so no second
  cell fits the 30-minute verify budget; the fp8 signature is recorded
  in the same golden as an unpinned reference -- op census, node signatures,
  tensor metadata, initializer content hashes including quantization
  scales, whitelisted schedule facts -- execution metrics excluded by
  design, see `scripts/graph_signature.py` for the canonicalization
  contract). `scripts/capture_model_goldens.py` captures the golden on
  CPU through the gate's exact production path (fixed torch threads,
  gate-seeded examples, pinned checkpoint revision);
  `scripts/verify_model_goldens.py` recomputes the pinned cells and
  diffs them against the golden with first-divergence reporting. The
  new `graph-pin-check` CI job (ubuntu-latest, 30 min, HF checkpoint
  cached) gates `test`/`cargo`/`wheels` alongside `gpu-proof-check`
  as an additive CI-executed CPU structural drift check; it does not
  replace or exempt the GPU proof, which remains required on every
  GPU-affecting PR (an exemption on pin-pass was deliberately not
  implemented -- the pin covers baseline structure only, and
  structure is not executed fidelity). Bit-exact reproduction on
  GitHub-hosted ubuntu runners from the Windows-captured golden is
  pending this PR's own `graph-pin-check` run as evidence.
  Scope is now single-sourced in `scripts/gpu_scope.py` (the MKT-1396
  list plus `gpu_scope.py` itself, the golden tooling, and
  `tests/goldens/`), imported by both jobs from the base ref for the
  scope decision. No `src/markat`
  code, thresholds, or emitted-graph semantics change. See
  `docs/gpu-proof.md` ("Golden graph pinning").

### Changed
- MKT-1380 slice 1 (native Rust cost evaluation for extraction): the
  standard `_make_enode_cost_fn` pricing is ported branch-for-branch to
  `crates/markat-egraph/src/cost.rs` and priced for a whole island in one
  `price_enodes` batch (bindings and the three scalar parameters passed
  once) instead of one Python closure call per candidate e-node on the
  bridge extract path. The closure now carries a `_markat_cost_params`
  marker (only for the exact `RooflineCostModel` class, so a subclass
  overriding `matmul_flops` keeps Python pricing); custom cost functions
  are unchanged, and any input the native pricer does not reproduce
  exactly (bound non-monomial symbolic extents, malformed arities, bool
  extents, out-of-i64 values) declines the whole batch to Python pricing
  rather than approximating. Selections, costs, and expansion counts are
  byte-identical to the Python oracle across the extract_dag corpus and
  the corpus entries (`shared_qkv_deep_dag`, `dynamic_shapes_mlp_vit`
  pinned marked-vs-unmarked). Measured before/after on this host
  (recorded, not asserted): at 7,502 candidate e-nodes the pricing step
  drops from 53.8 ms (Python closures) to 20.7 ms (descriptor encode +
  Rust), with snapshot sync at 16.7% of the post-saturation extract path
  on the same island — snapshot reduction is therefore deferred to the
  zero-snapshot slice, per the measured threshold.
- MKT-1403 (dual-engine collapse, slice 4 of 4; delete the Python extract
  solver, completing the collapse): `egraph/extract.py` keeps island
  construction, annotation, and the `Island`/`Solution` types, but the
  Python selection engines (`_tree_extract`, `_greedy`,
  `_branch_and_bound`, `_solve_single`, and the Python branch of
  `solve_island`, plus their closure/must/component helpers) are deleted.
  `extract_best`/`extract_best_with_stats` now always delegate to the
  native Rust single-payment solver (the same entry point the bridge's
  `EGraphEngine.extract_best` uses); without `markat._egraph_rs` a direct
  extraction call raises the missing-extension diagnostic instead of
  falling back, and the pass runner continues to decline at engine
  construction. The equivalence suite is Rust-only (scenario builders and
  the golden signatures are unchanged), the DAG-extraction tests exercise
  the Rust solver directly, and the corpus expansion pin (`[1, 1]`) is
  carried by the Rust counter over the FFI. Production behavior is
  unchanged: extraction has run in Rust since slice 1.
- MKT-1402 (dual-engine collapse, slice 3 of 3; delete the Python
  saturation engine): following slice 2's Rust-only production path, the
  unreachable Python stack is deleted — `egraph/core.py` keeps only the
  mirror data types (`ENode`, `ClassMeta` with its lattice `merge_from`,
  `ELEMENT_PRESERVING_OPS`, `derived_const_bounds`), `egraph/rules.py` and
  the `Pattern`/`PatVar`/`PatOp`/`RewriteRule` custom-rule API are gone
  (the Rust `RULE_NAMES` registry, name-identical 70/70 with the deleted
  Python rule set, is the sole rule registry), and the bridge's generic
  Python-driven saturation path (`ematch`, `_pending_generic`,
  `_saturate_generic`) is removed so `saturate`/`saturate_step` accept
  rule-name strings only. Production behavior is unchanged (the pass has
  run Rust-only since slice 2); tests that drove the Python engine
  directly are deleted or rerouted to saturate-by-name on the Rust
  engine, and every engine parametrization collapses to the single Rust
  engine.
- MKT-1401 (dual-engine collapse, slice 2 of 3; driver reroute to
  Rust-only): `make_egraph()` always returns the Rust-backed engine and
  the environment no longer selects an engine — `MARKAT_EGRAPH=python`
  warns once per process and is ignored, `requested_engine()` is deleted,
  and `MARKAT_REQUIRE_RS` survives only as the test/CI harness predicate.
  Without `markat._egraph_rs` the e-graph pass now declines with an
  `egraph_declined_missing_extension` diagnostic and leaves the graph
  unchanged instead of raising out of `simplify()` or falling back to the
  Python engine. The pass runner feeds `standard_rule_names()` (already
  filtered by `MARKAT_SLOT_ALGEBRA`) into `saturate` instead of building
  Python rule objects (the Python rules remain present but unreachable in
  production until slice 3 deletes them). CI drops the second,
  Python-engine pytest pass and its `--cov-append` merge (test wall time
  roughly halves), `scripts/preflight.py --gates` runs the single
  `MARKAT_REQUIRE_RS=1` gate, and the benchmark/real-model-gate/corpus
  engine branches collapse to the one Rust engine (proof format
  unchanged). Rust-path outputs are unchanged, pinned by the slice-1
  golden signatures.
- MKT-1399 (dual-engine collapse, slice 1 of 3; behavior-preserving prep):
  the driver-side slice helpers (`static_slice_bounds`, `PLAIN_SLICE`,
  `PRUNABLE_SLICE`, `_int_attrs`) and `slot_algebra_enabled` move from
  `egraph/rules.py` to their canonical home in `egraph/slots.py` (rules.py
  imports them back, so existing import paths keep working); the Rust bridge
  now also accepts rule-name strings in `saturate`/`saturate_step` alongside
  rule objects and exposes `standard_rule_names()` filtered by
  `MARKAT_SLOT_ALGEBRA` (70 names, 45 with the slot algebra off);
  `extract_dag` reports its real branch-and-bound expansion count over the
  FFI instead of a fabricated 0, preserving the corpus expansion pin; and
  Rust golden triggered/partition signatures for every equivalence scenario
  are checked in under `tests/golden/` as the post-collapse oracle. No
  behavior change: the pass runner still passes rule objects and both
  engines stay green.
- MKT-1396 (2026-12-13, "no CI, proof txt"): the
  self-hosted `smolvla-gate` job is removed from `.github/workflows/ci.yml`
  entirely -- nothing GPU-related runs automatically from GitHub, on any
  runner. GPU verification is now manual proof evidence, auto-parsed in
  CI: `scripts/real_model_gate.py --proof-out PATH` writes a deterministic
  proof text (header with git SHA, versions, GPU/compute capability,
  profile and SQNR floor; per-cell PASS/FAIL, SQNR, ScatterND, fusion and
  e-graph census lines; `cells passed: X/Y` and `exit_code=N`), which
  contributors paste under `## GPU Proof` in the PR body. The new
  `gpu-proof-check` job (ubuntu-latest) fails fast before test/cargo/
  wheels run when a GPU-affecting PR (egraph, quantization, loop
  hoister, exporter, structure, calibration, simplifier, gate/parser
  scripts, `ci.yml`) carries no valid proof bound to its head SHA.
  Scope comes from the PR file list via the GitHub API with no PR-head
  checkout, and `scripts/parse_gpu_proof.py` (stdlib only) is executed
  from the BASE ref checkout, never the PR head, so a PR cannot weaken
  its own gate. Push/workflow_dispatch pass the check (proofs bind to
  PR head SHAs); there is deliberately no `workflow_dispatch` GPU job.
  Gate assertions, matrix and exit codes are unchanged. See
  `docs/gpu-proof.md`. The `markat-gpu` runner is deregistered
  orchestrator-side after this lands and the in-flight `main` run
  finishes; it is not deregistered by this PR.

### Fixed
- MKT-1397 (retro-review of #339, blocking): dtype poison now dominates
  shape poison in the `ClassMeta` conflict lattice, in both e-graph
  engines operation-for-operation. The merge checked inherited poison,
  then shape, then dtype with first-reason-wins, so a class conflicting
  on BOTH shape and dtype -- in one merge, in either sequential order,
  or by inheriting a shape reason while a dtype conflict was present --
  recorded only `shape conflict: ...`, `dtype_conflict` read False, and
  the extraction decline for dtype-conflicted classes silently did not
  fire (backstopped on emitted-vs-stored flips only by the MKT-1368
  probe guard; shape-only conflicts still record without declining).
  The merge now resolves the dtype candidate first (own dtype reason,
  then inherited dtype reason, then a newly discovered concrete dtype
  disagreement) and stores it over any non-dtype reason, never
  replacing an earlier dtype reason; single-kind reason strings are
  byte-identical to before. Numerics impact: none -- no thresholds,
  weights, scales, or graph topology change for any graph without a
  double-conflict class (the corpus has no dtype conflicts), and for
  such a class the change only routes it to the existing
  pre-lift-form decline.
- MKT-1398: the GPU proof parser rejected every legitimately generated
  proof. `scripts/parse_gpu_proof.py` required header profile
  `tensorrt_thor`, but `scripts/real_model_gate.py` emits
  `TargetBackendProfile.tensorrt_thor().name` (`tensorrt_thor_sm100`),
  so no `--proof-out` proof could ever pass `gpu-proof-check`; parser
  tests masked this with hand-written short-name fixtures. The parser
  now mirrors the emitted name (generated proofs are the contract) and
  pins the header `sqnr_floor_db` to the live config default
  (`QuantizationConfig().min_sqnr_db`, 26.0) the generator reads, so a
  lowered-floor proof fails even with matching cell floors and SHA.
  Tests pin both mirrors against the live profile/config values and
  round-trip a `write_proof`-generated proof through the parser. Gate
  assertions, emitted artifacts, and `ci.yml` are unchanged.
- MKT-1395: the self-hosted `smolvla-gate` CI job now runs only on trusted
  code. The job checks out the PR head and runs `pip install -e .` (build
  backend included) plus the gate script from that tree on the owner's
  Windows GPU runner, so with an unfiltered `pull_request` trigger on this
  public repo a fork PR could execute arbitrary fork code as the owner on
  the owner's host. The job gains a same-repo condition
  (`github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository`):
  push, `workflow_dispatch`, and same-repo PRs run it unchanged, fork PRs
  skip it. `smolvla-gate` is not a branch-protection required context and
  no other job needs it, so skipping it on fork PRs blocks no required
  check. Audit: it is the only self-hosted job in `ci.yml`/`release.yml`
  and no workflow uses `pull_request_target`.
- MKT-1390 (#339×#338 integration): a dtype-poisoned sink in a zero-trigger
  e-graph island keeps its pre-lift form *with* its diagnostic. The
  per-island driver continued before the splicer when an island fired no
  rules, so the `egraph_extraction_declined_class_conflict` event (MKT-1381)
  was lost for exactly the islands the island split (MKT-1376) separates
  from a triggering sibling -- behaviour was already correct, the decline
  was silent. The no-trigger branch now walks the pre-saturation selection
  through the same `_sink_conflict_reason` the splicer uses and emits the
  identical decline event once per deduped reason per island, splicing
  nothing; triggering islands keep the splice-path decline unchanged.
- MKT-1393: deterministic extraction budget — the exact/greedy fallback
  switch in both e-graph engines now counts branch-and-bound expansions
  (``max_expansions``, default 8,192 per component), never wall-clock or
  CPU time. The previous 20 ms clock budget (process time in Python, wall
  clock in Rust) let a loaded host demote an exact search to the greedy
  incumbent mid-search, flipping equal-cost selections run-to-run: on
  Windows CI the chunk-projection island intermittently kept its ``chunk``
  node because the exact slice selection (9 expansions) was discarded when
  the budget expired at expansion 4. ``budget_seconds`` /
  ``EXACT_BUDGET_SECONDS`` are removed from the Python API, the Rust
  solver, and the ``extract_dag`` FFI (now ``max_expansions``); a zero
  budget still falls back to greedy immediately and a budget of one still
  evaluates only the root relaxation, so both documented contracts hold in
  work units. The island driver's e-class union loop now also iterates in
  explicit ascending class-id order. Proven by a forced-expiry repro of
  the chunk test (greedy fallback, ``chunk`` survives pre-fix) and pinned
  by ``test_expansion_budget_switches_selection_deterministically``.
- MKT-1374: exporter ORT verification now certifies *every* exported
  output, not only output 0. `export_onnx(verify_ort=True)` compared
  `ort_outs[0]` against the primary torch tensor, so a multi-output
  export (e.g. a hoisted scene encoder's 108 cache tensors) with a
  corrupt second-or-later output certified a perfect score while the
  divergent output shipped unchecked. Measured on a real tampered
  artifact (graph output 1 scaled x100 in ONNX): output 1 lands at
  -39.91 dB / max-abs 6.19e+02 while the old verifier reported 120.00 dB
  from output 0 alone. Verification now extracts every tensor output
  (depth-first, graph-output order), computes `FidelityMetrics` per
  output, and reports the per-field worst aggregate as `ort_fidelity`
  (byte-identical for single-output exports) plus new
  `ONNXExportReport` fields `ort_fidelity_per_output`,
  `ort_fidelity_worst_output_index`, and `ort_fidelity_mismatches`.
  Output-count, shape, and dtype-conversion mismatches are recorded as
  failing-sentinel entries instead of silent truncation; dtype
  promotion with equal values still certifies through the existing
  float-cast comparison. The bundle rollout verifier's single-velocity
  extraction likewise fails loudly on any output count other than one.
  No SQNR/cosine/relative-L2 floor moved.
- MKT-1373: INT8-static (and every scheme) exported graphs failed ORT CPU
  verification when a bf16/float64 island reached a float elementwise op —
  the SmolVLA denoise-step failure
  (`NOT_IMPLEMENTED ... Cos(7) node 'node_cos'`). Measured root cause
  (identical in the INT8, FP8 and no-quant SmolVLA denoise artifacts, so not
  quantization-specific): an fp16 timestep is promoted against an fp64
  frequency buffer, producing an fp64 Cast/Mul/Sin/Cos/Cast island. At opset
  19 bf16 is excluded from the Cos/Sin/Elu/... type constraints entirely
  (spec-invalid on every EP), and ORT's CPU EP has no float64 kernel for
  Cos/Erf/LeakyRelu/Elu/Selu/Softplus/Softsign/HardSigmoid/Mish/Sinh/Cosh/
  Asin/Acos/Atan (measured on ORT 1.23.2 and 1.32.0) nor bf16 kernels for the
  wider elementwise family. The exporter now enforces an FP32-compute
  contract (`_upcast_fp32_elementwise` in `exporter/onnx_export.py`):
  candidate ops cast bf16/float64 inputs to float32, compute, and cast back
  to the boundary dtype, recursively in subgraphs, with control-flow output
  dtypes seeded from body declarations. The schema-invalid bf16 set and the
  float64 set rewrite on every profile; the remaining bf16 elementwise
  family (binary ops included) rewrites only on profiles declaring no bf16
  matmul support, so accelerator bf16 graphs stay byte-identical outside the
  schema-invalid set and fp16/fp32 graphs are never touched. Counts land on
  `ONNXExportReport` (`num_fp32_compute_upcasts`/`num_fp32_compute_declined`);
  an op whose input dtype cannot be resolved is declined with a
  `RuntimeWarning`, never silently. Measured: the real SmolVLA INT8/FP8/
  no-quant denoise graphs each gain exactly one rewritten op (Cos) and load
  on CPU ORT 1.23.2 + 1.32.0; scene graphs are unchanged (0 rewrites);
  minimal INT8/FP8 sinusoidal-step graphs execute on CPU (and CUDA where
  available) with parity vs eager (max abs 0.0–6e-8). The MKT-1318 bundle
  bf16-Mul pins are superseded for the generic CPU profile: verification now
  executes with fidelity instead of recording an op_not_implemented skip.

### Added
- MKT-1391 (GH#329 slice 2): cross-wall layout commutation rules for the
  lifted SDPA/LayerNorm e-nodes, plus block-template recipe-probe support
  for whole-block ops. Census of the real SmolVLA e-graph entry graphs
  (1379 numbers re-measured with neighbour structure): LayerNorm x75 all
  weight/bias-free ``[768]`` with ``add`` producers and ``linear``/``reshape``
  consumers; SDPA x36 (``scale=0.125``, bool mask) with ``transpose[1, 2]``
  producers on q/k/v and ``transpose[1, 2]``/``permute(0, 2, 1, 3)``
  consumers -- every SDPA boundary swaps head<->seq. Six rules land
  identically in both engines (``rules.py`` + ``rules.rs``), each with a
  proof sketch and declining guards in code: ``layer_norm_{transpose,
  permute,reshape}_outer`` (a layout re-indexing only non-normalized axes
  commutes with LayerNorm; suffix-touching layouts, ``cudnn_enable``,
  non-concrete shapes, and dtype mismatches decline) and
  ``sdpa_{transpose,permute,reshape}_batch`` (a congruent batch-only
  relabelling of q/k/v and a full-rank mask commutes with SDPA; causal
  SDPA declines outright -- the mask/causal interaction is re-derived,
  not inherited from the slice-1 pass-through -- as do partial-rank
  masks, rank-mismatched operands, broadcast operands under batch
  reshape, and any seq/head-dim contact). The recipe probe
  (``resynthesize=False``) now lifts whole-block ops instead of keeping
  them opaque: the recipe builder maps an emitted whole-block step back
  to the representative's own original node when its canonical
  (spelling-independent) operands and attrs are unchanged, and rejects
  the recipe -- deterministic per-instance fallback -- when a cross-wall
  rewrite changed them, which is exactly where extraction would
  duplicate an instance aten original as dead impure weight (the +225
  dead-node failure of slice 1). Real SmolVLA (thor/noquant, hoisted
  scene+step, eval venv, both engines identical): egraph events 87,
  accepted extractions 86, triggered-rule sum 202 -> 203
  (``layer_norm_reshape_outer`` fires once, on a prefix-only
  ``(1, 1024, 768) -> (1, 32, 32, 768)`` consumer reshape; the
  suffix-merging ``(1, 32, 8, 3072)`` consumer declines), node-delta sum
  27 unchanged, scene 1185 / step 2518 call ops unchanged, FLOPs
  identical -- the pushed form ties on extraction at this binding, so
  no node win is claimed. The SDPA batch rules fire zero times on this
  graph and the LayerNorm transpose/permute-outer rules fire zero times
  (no layout touches a LayerNorm directly; ``add``/``linear`` are its
  neighbours and the census carries no affine operands): the exact
  remaining separator is the head<->seq transpose/permute at every SDPA
  boundary (36/36 producers and consumers), which provably does not
  commute with SDPA -- attention mixes the seq axis per head, the
  swapped form mixes heads per seq position (value-level
  counterexample pinned in tests). Head-split/merge-aware SDPA
  restructuring is slice-3 scope. Block-template corpus effect: the
  probe's merged representative islands move the
  ``robotics_vla_flow_step`` per-call saturation accounting
  (``layout_canonical_transpose`` 20 -> 11 fires) while every shipped
  outcome (rule multisets, node delta -45, graph props, SQNR/cosine
  floors) is byte-identical; the manifest is re-pinned with that note.
- MKT-1379 (GH#329 slice 1): whole-block lifting of functional SDPA and
  LayerNorm as transparent e-graph citizens. Census of the real SmolVLA
  e-graph entry graphs drove the form choice: `aten.layer_norm.default`
  x75 (weight/bias `None`, `eps=1e-06`, `cudnn_enable=False`) and
  `aten.scaled_dot_product_attention.default` x36 (bool mask operand,
  `scale=0.125` kwarg), while module spellings (`nn.LayerNorm`/`nn.RMSNorm`)
  never reach the e-graph on the export path and stay cost-only (the
  `conv2d`/`conv2d_functional` precedent: new `layer_norm_functional`
  descriptor; the SDPA descriptor flips to liftable). Lifting is guarded
  end-to-end: the gate validates spellings syntactically (numeric-0
  dropout, bool causal with GQA off, numeric-or-None scale; literal
  positive `normalized_shape`, finite non-negative `eps`, bool
  `cudnn_enable`) and the lowering re-validates provable concrete
  shapes/dtypes (SDPA output-shape contract incl. mask broadcast and
  square-only causal; LayerNorm suffix/affine/dtype equality) or declines
  to the opaque leaf. No rule matches the new `sdpa`/`layer_norm` e-nodes,
  so existing rules refuse to rewrite across them while congruence merges
  the islands on both sides; clone/contiguous feeding either kernel stay
  load-bearing. Two measured integration guards: the block-template
  recipe probe (`resynthesize=False`) keeps whole-block ops opaque
  (emitted steps are not yet recipe-remappable), and the splice tail
  erases spliced-away aten SDPA originals explicitly (FX marks that
  overload impure, so DCE stranded ~19 producer nodes per SDPA as dead
  graph weight). Both engines share the Python lift (no Rust change;
  saturation operates on the lifted enodes generically) and agree
  exactly. Real SmolVLA (thor/noquant, hoisted scene+step, eval venv,
  both engines identical): egraph events 88 -> 87, accepted extractions
  87 -> 86, triggered-rule sum 204 -> 202, node-delta sum 27 unchanged,
  scene 1185 -> 1185 call ops, step 2518 -> 2518, FLOPs identical -- the
  lift alone fires no new rules on this pipeline (still zero matmul
  rules; cross-block rules are the MKT-1377 follow-up), and no outcome
  regresses. SDPA-internal rewrites are slice 2 (GH#329).
- MKT-1383 slice 1 (GH #333, EPIC 14 MKT-1401/1403-lite): symbolic monomial
  extents and factorised split/merge in the slot algebra, both engines.
  Extents canonicalise to monomials (`coeff * prod(symbol ** exp)`; concrete
  extents stay plain ints with byte-identical serialised attrs) instead of
  `concrete_shape()` disabling every layout rule on dynamic exports, and
  `Layout.build` no longer rejects a root axis whose blocks straddle another
  axis (the MHA head-split `reshape(B,S,H,Dh).transpose(1,2)` and Swin window
  partitions now compose), provided the per-axis block order is preserved and
  every split is an exact monomial factorisation. `unflatten`/`reshape` gain
  factor refinement across multi-block groups (e.g. `(B,S,768) -> (-1,12,64)`),
  unprovable equalities/divisions decline with `Layout.decline_diagnostic` /
  `dim_decline_reason` reasons, and the layout rule guards in both engines
  operate on monomial shapes. Symbolic layout nodes are priced `inf` at
  extraction in this slice (the symbolic FX materialiser is the EPIC 14
  follow-up slice), so emitted graphs keep the raw layout ops while canonical
  collapses and pushdowns fire on dynamic shapes. Full slotted union-find
  (MKT-1402) remains out of scope.
- MKT-1381 slice 1 (#331, stacked on #322 / MKT-1368): semilattice
  dtype/shape conflict lattice on e-class metadata. `ClassMeta` gains a
  monotone `conflict` poison reason (identical semantics, check order,
  and reason strings in the Python reference and the Rust engine):
  merging two classes (or hashcons-adding metadata) with different
  concrete dtypes records `dtype conflict: <a> vs <b>` instead of
  silently discarding one side first-wins, and likewise for shapes.
  Extraction declines a sink whose extracted subtree contains a
  dtype-conflicted class, through the existing MKT-1368 splice guard,
  with a new `egraph_extraction_declined_class_conflict` diagnostic;
  shape-only conflicts are recorded for audit without declining,
  because shape stamps at current producers are provenance-inconsistent
  (measured on the corpus). The poison is carried across the Rust FFI
  snapshot and the Python bridge mirror, is monotone through merge and
  congruence rebuild, and is per-saturation (each run builds fresh
  e-graphs). Corpus parity: no corpus graph fires a dtype conflict;
  one shape conflict (recorded only) in `egraph_slice_prune_1x1_conv`.
  SmolVLA default hoist smoke: zero conflicts of either kind.
- MKT-1377: transpose/permute-operand matmul associativity in both e-graph
  engines (depends on #322 / MKT-1368, whose dtype-guarded extraction this
  composes with untouched). A transposed *operand* never blocked the bare
  ``matmul_assoc_*`` rules -- the operand class binds as an ordinary
  variable, now pinned by characterization fixtures -- the separator was a
  transpose/permute of an inner *product* between two matmuls. Five new
  rules span it: ``permute_matmul_duality`` (the permute spelling of the
  transpose-of-product pushdown) and
  ``matmul_transpose_assoc_{right,left}`` /
  ``matmul_permute_assoc_{right,left}`` (``(X @ Y)^T @ Z -> Y^T @ (X^T @ Z)``
  and its mirror, both spellings). Every guard is proven from meta or the
  rule declines: concrete shapes with one rank and one exact batch prefix
  (no guessed broadcasting), both contraction axes matching, the exact
  reassociated result shape, one known equal dtype across operands and
  result, the exact literal last-two-axes layout spelling, and the
  MKT-1364 const-bounds refusal on the synthesized intermediate. Measured
  on the real SmolVLA default config (pretrained, hoisted scene/step):
  matmul-rule triggers remain 0 in both engines with e-node counts and
  egraph events byte-identical to the #322 baseline (events=3, scene 1185 /
  step 2542 call ops) -- the census shows the remaining separators are
  semantic, not missing rules: GELU/SwiGLU activations between projections,
  SDPA with head-split reshape/permute ahead of attention, RoPE cast/mul/add
  chains, symbolic batch extents declining the concrete guards, and the
  step island (3032 e-nodes) never saturating under the 2500 node limit
  (MKT-1376's lane, untouched here). A pullout rule was deliberately not
  added: it would match every functional-Linear lift for no associativity
  gain over the spanning rules.
- MKT-1376: per-island e-graph saturation + size-aware equal-cost
  acceptance. The saturation driver decomposes the lifted graph into
  connected islands at the non-lifted separators (direct FX edges, shared
  lifted e-classes, and e-class connectivity through internal e-nodes;
  constants/placeholders are terminals), copies each island's sink closure
  into its own e-graph, and saturates/prices/splices per island in graph
  order under `egraph_node_limit` -- an island at or over the limit declines
  individually with a diagnostic event instead of the whole graph being
  skipped (measured blocker on the real SmolVLA step: 2804 lifted e-nodes
  > 2500 tripped the whole-graph limit and triggered zero rules). Acceptance
  is per island: besides the legacy strict work-cost improvement, an island
  whose work cost ties at the typical binding (no sampled endpoint
  regression) accepts iff its deterministic size tuple -- materialised
  e-node count, then FX call-node count (island members plus exclusive
  boundary producers vs emitted nodes, layout steps and cat coalescing
  accounted), then parameter/activation bytes from class meta -- strictly
  improves, recorded on the island's event (per-island events with
  telescoping nodes_before/after; the last accepted event absorbs the
  shared fold/resynthesis delta). Equal cost AND equal size still declines.
  The size-tie path is disabled on representative-clone runs
  (`resynthesize=False`): a tie canonicalisation there becomes a per-instance
  recipe (measured on `robotics_vla_flow_step`: node_delta -9 with clone
  ties, -45 without, -36 strict-everywhere baseline; the real-graph run
  keeps the size-tie). The MKT-1368 dtype probe guard runs unchanged inside
  every island splice, and emission target names now exclude
  dtype-declined sinks' dead nodes. Real SmolVLA (thor/noquant default
  config, hoisted scene+step, eval venv): egraph accepted extractions
  3 -> 87, triggered-rule sum 204, event node-delta sum 27, zero declines,
  identical on both engines; scene 1185 -> 1185 call ops, step 2542 -> 2518.
  No matmul-rule wins are claimed (still zero matmul rules triggered; that
  is MKT-1377). Corpus manifests re-pinned where per-island events/sizes
  legitimately moved (19 entries; fidelity floors unchanged and cleared).
- MKT-1363 (profiling, MKT-1346 remainder): the fused idiom sweep
  materializes the ordered node list exactly once. The sweep now builds the
  snapshot's position index alongside the snapshot that already fed the four
  finders and hands both to the RoPE slice-write recognizer, which previously
  rebuilt ``list(gm.graph.nodes)`` (plus its live-positions dict) internally
  on every fused invocation -- the one duplicate whole-graph walk MKT-1346
  left behind. Live-position semantics are preserved over the snapshot:
  snapshot indices keep every surviving original node's relative order, the
  mutation scan skips nodes an earlier recognizer erased, and a destination
  consumer inserted by the eager/RMSNorm recognizers (e.g. a fused
  ``rms_norm`` reading the slice-write destination) is interpolated to its
  successor snapshot index minus a half by one iterator pass that
  materializes no list, so its before/after-the-last-write comparison is
  unchanged. The standalone recognizer still builds a fresh list + index
  when called without the shared snapshot. Zero behavior change: event
  sequences and graphs are identical on the idiom fixtures (including
  RMSNorm-reads-destination interleavings in both orders, pinned new), and
  attribution is untouched -- ``nodes_scanned`` still counts per-invocation
  scans, so the MKT-1341 census pins (structural 1531) pass unchanged.
- MKT-1366: SmolVLA-shaped golden corpus entry (``robotics_vla_flow_step``):
  a reduced-scale multicam flow-matching step at production topology --
  shared vision tower (conv stem + 2 blocks + connector) called per
  camera on stacked slices, 25-token state/camera prefix, and a flow
  expert with sinusoidal time MLP, eager GQA attention (kv-expand, fp32
  softmax chain, mask), chunk(2) rotate-half RoPE, decomposed RMSNorm,
  and SwiGLU gate/up -- pinned at two levels (joint-simplify manifest
  and exported hoisted bundle) so the fusion / SDPA-lowering / RoPE /
  RMSNorm / dedupe-promotion passes carry a realistic-topology golden
  instead of only synthetic unit pins. Measured: joint fidelity
  134.123 dB FX / 135.562 dB ORT, boundary 9 -> 4 tensors (3 constants
  promoted), bundle ORT rollout 142.006 dB, zero ScatterND in the
  exported step graph.
- MKT-1365: transitive snapshot guard for the clone/contiguous load-bearing
  gates. ``_is_load_bearing_clone``'s snapshot edge was direct-only: a clone
  whose input fed an algebraic view (reshape/permute/select/split+getitem)
  that in turn fed an in-place op passed the gate, folded to the input, and
  its spliced consumer could then read post-mutation storage. The new shared
  ``pass_runner._snapshot_input_tainted`` helper computes the input's full
  alias component -- ancestors through the loop hoister's
  ``_alias_source_nodes`` backward walk plus forward alias-preserving
  descendants of every ancestor (the shared
  ``_ALIAS_PRESERVING_NODE_NAMES`` set, imported lazily to avoid the
  loop-hoister -> specializer -> pass-runner import cycle) -- and declines
  the materializer when any component member feeds a non-algebraic consumer;
  direct-sibling behavior is unchanged. ``call_module`` terminals are
  followed backward locally through the known view-module types
  (Flatten/Unflatten/ChannelShuffle/PixelShuffle/PixelUnshuffle/Identity)
  only, so a materializer over a view-module output aliases the module's
  input storage while a non-view terminal (e.g. Linear, fresh output
  storage) stops the component; loop-hoister walk semantics are unchanged
  for its other callers. The contiguous gate gains the same
  helper (one-line reuse): a non-contiguous input makes ``contiguous``
  materialize the same snapshot copy, and the gate carries no stride
  metadata to distinguish that case from the identity. Both bypasses were
  reproduced end to end pre-fix (``redundant_clone`` /
  ``redundant_contiguous`` firing, outputs diverging by the mutation) and
  decline post-fix with the copy retained and values exact in both engines.
  Census parity: on the decomposed 3-layer TransformerEncoder fixture the
  gate flags 0 of 9 clones and 0 of 6 contiguous nodes before and after, and
  the optimization corpus is unchanged (111 passed).
- MKT-1357: transpose ``size()``-arg dim resolution in the e-graph lift
  (extends MKT-1351 from reshape/view to transpose). Census on FX-traced
  fixtures (both engines): ``x.transpose(0, x.size(0))``,
  ``x.transpose(x.size(0), -1)``, the negative-index ``x.size(-3)``
  spelling, a different-source ``y.size(0)``, ``torch.transpose(x, 0,
  x.size(0))``, and ``aten.transpose.int`` all passed the lifting gate
  yet 0 lifted -- transpose lowering accepted only literal int dims, so
  every size()-arg transpose survived verbatim with its size() producer.
  The shared ``_size_arg_value`` helper (extracted from the MKT-1351
  reshape resolver, which is behavior-identical) resolves a ``size(i)``
  node argument in either dim position -- literal int index, negative
  indices normalized against the source rank, size source may differ
  from the transpose input -- only when the input, output, and size
  source shapes are all present, concrete, and consistent (swapping the
  resolved dims in the input shape reproduces the output shape exactly);
  symbolic/missing/inconsistent metadata, bool/node/kwarg spellings, and
  out-of-range dims decline to the opaque-leaf fallback verbatim.
  Resolved pairs are normalized absolute, so splice re-emission carries
  literal dims (the MKT-1353 select precedent). Two latent crashes in
  metadata propagation on size()-arg transpose dims are fixed at the
  producer (the placeholder-hint scan and the seed shape propagation
  now skip non-literal dims, mirroring the reshape fallback, instead of
  ``int()``-ing a Node under dynamic shapes / no example inputs).
  MKT-1356's boundary pin flips deliberately: its ``(1, 1)``
  ``sq.transpose(0, sq.size(0))`` case now resolves to dims (0, 1) and
  folds to the ``sq`` placeholder under splicing in both engines, while
  a new decline pin keeps a ``shape[0]`` getitem-arg transpose opaque
  verbatim. Outputs value-equal (``torch.equal``) in both engines on
  every covered spelling.
- MKT-1358 (profiling slice 2d): fold-constants scan gating via
  constant-closure candidate presence. ``OpTypeIndex`` now snapshots each
  call node's target and input nodes alongside its op/target counts, and
  ``fold_constants_has_candidates`` (sharing the folder's impure test
  verbatim) proves absence the way the folder's single in-order pass
  defines candidates: no non-impure call whose node inputs are all
  earlier ``get_attr`` seeds -- and not the vacuous zero-node-input case
  (literal-only ops, ``torch.full`` factories) either -- means no node can
  enter the folder's compile-time environment, so the folder would
  evaluate nothing and return ``[]`` untouched. Unresolvable ``get_attr``
  roots, execution failures, and untrusted targets stay conservative
  (scan runs). The structural and algebraic fold scans in the simplifier
  are gated on this predicate (the algebraic gate forces a fresh snapshot,
  its predecessors having run since any earlier build; region folds gate
  on a local snapshot), with skips counted as
  ``scans_skipped_no_candidates`` and every build counted as before. Zero
  behavior change: fold events and graphs are identical on fold-rich
  fixtures (the 822-node census graph stays fold-rich via its
  ``get_attr``-seeded transposes -- structural ``nodes_scanned`` unchanged
  at 1531 over 2 invocations, one extra counted gate build), while
  no-fold fixtures drop the fold scan entirely (the no-op fixture's
  structural scan falls 10 -> 5 nodes).
- MKT-1353: ``aten.select.int`` axis-dropping slice e-node (the MKT-1342
  census's ranked #6 item). Census on the decomposed 3-layer
  TransformerEncoder fixture: 9 ``aten.select.int`` nodes (dim 0, indices
  0/1/2 per layer), each fed by a ``contiguous()`` whose only consumer is
  the select and consumed by a reshape. The select resolved to no
  descriptor, so it stayed an opaque leaf -- which also made the feeding
  contiguous load-bearing, splitting the layout chain into disjoint
  islands. A new canonical ``select`` descriptor (``aten.select.int``,
  ``torch.select``, the ``Tensor.select`` method) lifts to a ``select``
  e-node priced as a view on the dropped-axis output extent; the gate
  accepts only the three-positional literal-int spelling, and the lowering
  re-validates dim/index against the concrete propagated input shape,
  normalizing negative spellings to absolute attrs (the static ``slice``
  precedent) and declining out-of-range coordinates, symbolic/non-concrete
  shapes, and inconsistent output metadata to the opaque fallback.
  Splice re-emits ``torch.select`` over the normalized attrs, matching the
  slice -> ``narrow`` canonical emission. Metadata propagation stamps the
  dropped-axis shape for literal dims. No new rewrite rule exists (``select``
  stays a slot-algebra root, like slice/expand), so the lift is shared by
  both engines; the composition win is that rules now compose *through*
  the select: the feeding contiguous folds via ``redundant_contiguous``
  and transpose/permute chains above the select canonicalize against the
  select-rooted layout. Outputs value-equal in both engines; corpus
  manifests unchanged.
- MKT-1352: batched transpose-matmul duality + batched matmul assoc
  (MKT-1342 census ranked #4). Census on ``dev`` (e-graph pattern matches vs
  firings): batched ``transpose(matmul(...))`` matched 1x/fired 0x (the 2-D-only
  guard), batched assoc in both directions matched 1x/fired 0x each, the
  attention-style ``matmul(Q, permute(K))`` then ``matmul(scores, V)`` chain
  matched the assoc/duality patterns 1x each and fired 0x, and assoc through a
  reshape/permute between matmuls matched 0x (the layout e-node breaks the
  nested-matmul pattern). ``transpose_matmul_duality`` now fires for batched
  operands under exact guards -- concrete rank >= 2 shapes, exactly equal
  batch prefixes (no broadcasting), matching contraction axis, the outer
  transpose swapping exactly the last two result axes, and the exact
  transposed result shape -- mirrored in ``rules.py``/``rules.rs``.
  ``matmul_assoc_right``/``_left`` gain an equal-batch concrete tier in both
  directions while the existing 2-D-weight tier is preserved exactly. No
  see-through-layout assoc tier lands: an identity-shape reshape between
  matmuls already composes through ``reshape_identity`` + assoc (verified),
  a flatten-to-2-D reshape would need a new pattern emitting the reshape
  around the reassociated product, and a permute swapping the last two axes
  changes which axis the next matmul contracts, so straight reassociation is
  shape-invalid there (a joint duality+assoc composite is out of scope).
  Parity is measured, not bitwise (seed 1352, CPU): batched duality max abs
  diff 6.0e-07, batched assoc 7.6e-06 at magnitudes up to ~40 (~2 ulp), pinned
  at those envelopes with margin in ``test_egraph_rules_unit`` under the same
  tolerance class the existing 2-D rules ship under. Corpus manifests
  unchanged: the attention family, ``mixer_concat_matmul_horizontal`` and
  ``diffusion_hoist_k8`` full-manifest checks and every corpus engine-parity
  entry stay green in both engines.
- MKT-1354 (profiling slice 2c): op-type index gating for the entry phase
  scans. A one-pass ``OpTypeIndex`` (op-kind, exact-target, method-name,
  idiom-base-name, raw function-name and ``(op, str(target))`` bucket counts)
  now lets the simplifier skip provably-empty scans: frontend
  canonicalization (no layout method/ATen layout nodes), multistream
  vectorization (no slice-extraction triggers, fewer than two grid-sampler
  nodes, and no repeated ``(op, str(target))`` bucket -- placeholder-fed
  repeated zipper stages still run), the shared attention-specializer scan
  (no ``call_module``, functional SDPA, or bmm-named call), and the shared
  idiom finder sweep (no softmax/rsqrt/reciprocal/div-of-sqrt/copy_/cat
  triggers). ``fold_constants`` stays ungated (its candidates are any pure
  nodes over an all-constant closure, which op presence cannot prove absent)
  and the frontend phase itself (ingest, metadata, baseline reference
  forwards) always runs. The index is rebuilt lazily at each gate boundary
  after any pass invocation invalidates it and every build is counted
  (``op_index_builds`` / ``op_index_nodes_scanned``; skips are counted as
  ``scans_skipped_no_candidates``), so a stale snapshot can never skip a scan
  over nodes a rewrite inserted. Zero behavior change: event sequences and
  output graphs are identical everywhere. On the 822-node MKT-1341 census
  fixture the structural-attention attribution drops 2240 -> 1531 nodes
  scanned (the attention scan is gated; fold and idiom scans unchanged
  where candidates exist), and on a no-op fixture the frontend and
  multistream scans drop to zero with the single index build counted.
- MKT-1351: FX ``size()``-arg reshape/view lowering from propagated shapes
  (MKT-1342 census ranked #5). FX-traced transformer code spells reshapes as
  ``x.reshape(x.size(0), -1)`` / ``x.view(x.size(0), x.size(1), -1)``; the
  registry gate already accepted those nodes, but the e-graph lowering
  required literal int dims, so every size()-arg reshape stayed an opaque
  leaf and the layout rules never fired on FX graphs. The pass runner now
  resolves each ``size(i)`` argument (literal ``i``, negative indices
  normalized against the source rank) to a literal extent only when the
  reshape input shape, the reshape output shape, and every size() source
  shape from ``propagate_metadata`` are present, fully concrete, and
  mutually consistent (positional extents equal, at most one preserved
  ``-1``, numel agreement); symbolic dims (declared dynamic axes, ``SymInt``),
  missing or inconsistent metadata, and non-``size`` node arguments
  (``x.shape``, ``aten.sym_size``) keep the opaque fallback. Census on a
  6-reshape/9-size() FX chain: lift coverage 0/6 -> 6/6,
  ``reshape_collapse`` + ``layout_canonical_reshape`` now fire (16 -> 2 call
  nodes, all size() producers eliminated, outputs ``torch.equal`` in both
  engines, matching the export spelling of the same module), while declared
  dynamic shapes and no-example propagation decline unchanged; corpus
  manifests unchanged.
- MKT-1350: sigmoid e-graph lift + silu recombination for decomposed SwiGLU
  (the MKT-1342 census's ranked #3 item). Census (auto FX, export raw,
  export decomposed): raw export already carries ``aten.silu.default``
  (lifted), but the decomposed form rewrites silu as
  ``aten.mul.Tensor(x, aten.sigmoid.default(x))`` and the sigmoid node
  resolved to no descriptor -- 6 nodes unlifted in the census fixture -- so
  decomposed SwiGLU gates stayed opaque; auto graphs spell the same op
  ``torch.sigmoid(x)`` / ``x.sigmoid()``, likewise unregistered. The new
  ``sigmoid`` descriptor (``aten.sigmoid.default``, ``torch.sigmoid``, the
  ``Tensor.sigmoid`` method; in-place ``sigmoid_`` and the ``out`` overload
  stay unregistered) lifts to a canonical ``sigmoid`` e-node priced and
  spliced like relu/gelu/silu, and the metadata seeder stamps sigmoid's
  true result dtype (integral inputs promote to the default float). At
  lift time -- the addmm-style placement, so both engines share one lift
  and no new e-graph rule exists -- a mul whose operand is exactly that
  sigmoid applied to the mul's other operand (same node, single-use
  sigmoid, matching known real floating dtypes, either operand order)
  canonicalizes to the fused ``silu`` e-node; every other shape (different
  operand, multi-use sigmoid, integral/complex/unknown/mismatched dtypes)
  keeps the decomposed mul+sigmoid. Measured parity of the recombination
  (400k-point sweep, CPU kernels): fused silu is not bitwise equal to
  ``x * sigmoid(x)`` in any dtype -- fp32 max rel diff 2.5e-07 (~2 ulp,
  max abs 9.5e-07), fp64 2.2e-16 (1 ulp), bf16 max rel 2^-7, fp16 exceeds
  2 ulp only in the sub-2e-4 output tail (abs diff below 2^-7) -- pinned
  per dtype in `test_egraph_lift_ops` and accepted under the same
  tolerance class as the existing canonical expansions (addmm ->
  matmul+add, absorb-scale reassociation); integral inputs decline
  outright because fused silu rejects them while sigmoid promotes.
  Decomposed-census fixture: sigmoid lift coverage 0/3 -> 3/3 per tower,
  each gate splices back as one fused ``F.silu``; corpus manifests
  unchanged.
- MKT-1346 (profiling slice 2a): structural recognition fused into shared
  sweeps. Phase 1A previously ran eight sequential whole-graph scans
  (fold, MHA, functional SDPA, decomposed baddbmm, eager-attention SDPA,
  decomposed RMSNorm, RoPE slice-writes, diagnostics -- plus an uncounted
  RoPE chunk-cat finder sweep), and diagnostics re-ran every idiom finder
  the recognizers had just run. Now the three attention specializers share
  one candidate snapshot (node identities derived once; each specializer
  still applies in the original order re-reading live module/args/users),
  and the four idiom recognizers plus diagnostics share one finder sweep
  (each finder runs once; recognizers re-evaluate their gates live at
  their original turns, skip results an earlier recognizer erased, and
  re-resolve endpoint operands an earlier rewrite rewired; diagnostics
  count the shared results minus rewrote chains). On the 822-node MKT-1341
  census fixture, `structural_attention` attribution drops from 5465 nodes
  scanned over 8 pass invocations to 2240 over 3 (-59%), pinned in
  `test_cost_attribution` against the recorded pre-fusion baseline. No
  behavior change: rewrite/decline/diagnostic event sequences and output
  graphs are identical (idiom, attention, structure, and specializer-guard
  suites green untouched; corpus manifests unchanged).
- MKT-1348: addmm e-graph lift (the MKT-1342 census's next-ranked item).
  Decomposed graphs spell every Linear as ``aten.addmm(bias, x, permute(w))``,
  which stayed an opaque leaf, so ``absorb_scale_into_matmul`` could not fire
  inside decomposed regions (30x/6 fired on raw export, 0/0 decomposed).
  The ``addmm`` descriptor is now liftable and the pass runner lowers the
  call to the canonical ``add(matmul(mat1, mat2), input)`` expansion -- the
  same form ``linear``/``nn.Linear`` lift to -- so no new e-node kind exists,
  both engines share the lift, and splice re-emits matmul+add (exactly how
  ``mm`` splices to ``torch.matmul``) before the existing resynthesis folds
  a static-weight island back into ``nn.Linear``. The gate accepts only the
  numeric-1 spellings (three positional arguments or the full five-positional
  form, beta/alpha by keyword or omitted; bool/tensor/complex/non-1 scales,
  duplicate positional+keyword scales, and unknown kwargs stay opaque, so
  ``beta == 0`` keeps dropping its NaN bias exactly as before). Census on a
  decomposed 3-block tower (18 addmm nodes): lift coverage 0/18 -> 18/18,
  absorb now fires (52 -> 34 call nodes, outputs equal within 4.5e-8 in
  both engines); corpus manifests unchanged.
- MKT-1349: clone/expand layout transparency in the e-graph (the MKT-1342
  census's next-ranked item). On a decomposed 3-layer TransformerEncoder,
  the post-canonicalize graph carries preserve-format clones and expands
  on layout chains (permute/relu/reshape -> clone -> add/flatten;
  permute/mul/where/reshape -> expand -> flatten) that blocked every
  layout-canonical/pushdown composition. ``clone`` joins the liftable set
  as the second guarded materializer beside ``contiguous``: the gate
  accepts only preserve/contiguous memory formats, and
  ``_is_load_bearing_clone`` keeps a clone opaque when a direct consumer
  is non-algebraic (the MKT-210 opaque/output rule), a contraction kernel
  (matmul/mm/bmm/addmm/linear/conv/einsum -- the copy is that kernel
  operand's direct layout preparation), or when the cloned input itself
  also feeds a non-algebraic consumer (the clone is a snapshot of that
  storage). Lifted clones fold via ``redundant_clone`` (mirrored in
  Rust), so layout chains compose through them. ``expand`` joins as a
  liftable broadcast view: identity-size expands fold via
  ``expand_identity`` (resolved target shape equals the input shape, so
  no stride-0 axis appears and layout chains compose through), while true
  broadcasts stay expand e-nodes rooted outside the slot algebra
  (duplication is not representable) and re-emit verbatim. Census on the
  decomposed fixture: every remaining clone passes the gate and is not
  load-bearing, identity expands fold, and the per-layer weight-broadcast
  expands are consumed by Linear resynthesis -- outputs value-equal in
  both engines; corpus manifests unchanged.
- MKT-1347 (profiling slice 2b): planner scheme pruning before forward
  evals. Schemes are now skipped before their quantized forward only under
  bounds that dominate them in every consumer (quality/latency knapsack
  and the end-to-end guardrail), with a solver-visible strict edge where
  tie-breaking depends on candidate order: no-calibration-stats and
  unsupported-scheme skips (counted now, never candidates), no-bytes-saved
  (exact per-constructor byte bound from shapes/dtypes; FP32 dominates),
  latency-unreachable in latency mode (roofline latency above the cap and
  no lower than FP32's), degenerate domination (zero-weight/zero-input
  layers: a retained zero-distortion scheme beating the candidate on
  benefit/latency), and INT8-static domination/over-budget via an
  output-grid distortion lower bound (every emitted static output lies in
  the float32-emitted set {fl32(k*s)} -- zero-point and clamp only shrink
  it -- so the reference's emitted-set distance lower-bounds its priced
  distortion, and a value emitted unchanged has bound exactly zero; the
  candidate is built -- failures still recorded -- but evaluated only if
  no measured candidate strictly dominates it and it fits the quality
  budget). FP32 is always evaluated and every
  dominator stays in the candidate list, so the guardrail upgrade path is
  preserved. Prunes are counted in `PlannerCostStats`
  (`planner_pruned_before_eval` plus per-reason `planner_pruned_<reason>`)
  with `scheme_slots == candidate_evals + candidate_failures +
  pruned_before_eval`. On the MKT-1341 census fixture (65 layers): forward
  evals and candidate evals drop 260 -> 195 (-25%, one static forward saved
  per layer), attempts unchanged, and the per-layer scheme map is identical
  before/after; planner/quant/305/1338/1339/corpus suites pin the identical
  selections.
- MKT-1369: hard real-model CI gate (`scripts/real_model_gate.py` + the
  `smolvla-gate` job in `.github/workflows/ci.yml`). The gate runs a real
  pretrained checkpoint (CLI-selected, default `lerobot/smolvla_base`) through
  the default pipeline -- `hoist_loop_invariant_conditioning` +
  `export_hoisted_bundle` on the `tensorrt_thor` profile -- across a
  quantization matrix enumerated programmatically from the profile's
  `allowed_schemes` (no-quant baseline plus every admitted scheme).
  Per cell it asserts exception-free completion, ONNX checker validity,
  ORT-vs-torch fidelity SQNR at or above the config's own default floor, and
  the verified-pristine census (step-graph `ScatterND` == 0, structural
  horizontal-fusion events > 0, and algebraic e-graph extraction work --
  extractions, triggered rules, summed node delta -- beyond the documented
  trivial-3 baseline as an interim floor; final e-graph floors are pinned by
  the post-#316 measurement slice); a failing cell records its traceback, the
  matrix continues, and the process exits nonzero. No fallback configuration
  is ever substituted. The `smolvla-gate` job runs on the owner's registered
  self-hosted GPU runner `markat-gpu` (`[self-hosted, gpu, windows]`, online):
  GitHub-hosted CPU runners cannot verify the BF16/FP8 cells (#246).
  On today's code the gate is RED by design: the default pipeline crashes in
  the algebraic phase on this graph (#316) and FP8 fidelity sits below the
  SQNR floor (#259 V4) -- the job stays red until those root causes land.
  Unit tests for matrix enumeration, census, and failure aggregation live in
  `tests/test_real_model_gate.py`. No `src/markat` code changed.

- MKT-1340 (#255 extensions): repeat_interleave KV + chunk-spelling RoPE.
  Census (torch 2.13, auto + export ingests): pure
  ``k.repeat_interleave(n_rep, dim=1)`` eager GQA chains counted 0 (the
  expand-only evidence helper missed them; a mixed repeat_interleave-K /
  expand-V chain already counted via the V side), and chunk rotate-half
  RoPE counted 0 on both frontends while the native slice-cat form
  counted 1. The shared detector helpers now treat ``repeat_interleave``
  as kv materialization exactly like ``expand`` (the shared eager finder
  counts and the MKT-1336 SDPA recognizer rewrites, with the same
  completeness discipline: partial chains stay silent, gated chains
  decline recorded and keep their diagnostic), and the RoPE cat finder
  (``_find_rope_cat_completions``, shared by detector and recognizer)
  accepts ``getitem(chunk(x, 2))`` / canonicalized-``split`` part pairs
  alongside slice operands -- simplify canonicalizes chunk to
  ``split(x, (h, h), dim)`` before the structural phase, so both
  spellings are matched by the one helper. SDPA parity was measured
  before rewriting: feeding the as-written repeat_interleave K/V and
  ``enable_gqa=True`` with unexpanded K/V measure identically (fp32
  142.6/130.1 dB small/chunked, fp16 70.4/69.6 dB, bf16 52.8/51.8 dB,
  all clearing the MKT-1336 pins 115/62/46 dB), so the rewrite feeds the
  tensors as-written like the expand form and ``enable_gqa`` stays off
  -- no repeat count/dim is ever interpreted. Chunk-cat RoPE completions
  rewrite directly to the computed-halves cat
  ``cat([x1*c1 - x2*s1, x2*c2 + x1*s2], dim=-1)`` (the MKT-1329 output
  form, with chunk parts reused as-written and cos/sin halves as
  ``narrow``\\ s) rather than normalizing chunk to slices, which would
  land on the native cat form that stays diagnosed; the reassociation
  is bitwise exact (``torch.equal``, exported ONNX ORT-exact), and
  declines -- reversed cat order, multi-consumer intermediates, dtype
  or shape proof failures (odd last dims, unprovable tiling) -- are
  recorded and keep the diagnostic. Rewritten forms are silent, native
  slice-cat counts are unchanged, and all MKT-1320/1329/1336 pins stay
  green.
- MKT-1342: e-graph firing census on decomposed graphs + ATen elementwise
  lift. Census (6-block transformer fixture, 366 call nodes decomposed):
  on the FX-traced form `div_const_to_mul_recip` matched 20x/7 fired and
  `absorb_scale_into_matmul` 18x/6, but on raw/decomposed export both
  matched 0 times because `aten.add.Tensor`/`aten.mul.Tensor`/
  `aten.div.Tensor` resolved to no registry descriptor and every residual
  add, SwiGLU mul and attention-scale div was an opaque leaf (category
  (a)/(d) lift failure, not the cost gate: the gate passed on every form).
  The Tensor/Scalar ATen overloads of add/sub/mul/div plus `neg.default`
  now join the existing liftable elementwise descriptors (reviewed
  liftable name set unchanged, in-place overloads still unregistered);
  the lifting gate validates add/sub `alpha` as numeric 1 and keeps
  rounding-mode/unknown-kwarg forms opaque. After: raw-export lift
  coverage 108/174 -> 138/174 with div/absorb firing 20x/7 and 30x/6 and
  `layout_pushdown_reshape_mul` 36x/6; decomposed 222/366 -> 258/366 with
  div 20x/7 and pushdown 54x/12 (absorb stays blocked there by the
  still-opaque `aten.addmm`, the next-ranked census item). Linear
  resynthesis naming now falls back to the bias-path/stack owning-module
  identity when an e-graph splice folds the weight into a
  `_folded_const_N` buffer, so a rebuilt head keeps its name and its
  default precision protection. No rule or threshold changes; corpus
  manifests unchanged (full corpus file green in both engines).
- MKT-1341 (profiling slice 1): per-pass cost attribution in the simplify
  report. `SimplificationReport.cost_attribution` records, per pipeline
  phase, exact deterministic counters: graph nodes scanned per pass
  invocation (repeated whole-graph scans count repeatedly), rewrite events
  tallied by rule, and phase sub-counters -- e-graph saturation iterations
  performed and e-class/e-node counts at saturation (both engines count
  iterations; the Rust bridge steps saturation so the count is exact),
  planner layers/scheme slots/candidate attempts/evals/forward evals/
  failures and guardrail rounds, block-template deepcopy graph clones, and
  hoister deepcopy count/elements plus fidelity-rollout forwards on
  `LoopHoistReport`. Wall-clock seconds per phase are recorded only when
  `SimplificationConfig.record_phase_wall_time=True` (default off, never
  asserted). Additive fields only: emitted graphs, rewrite events, and
  decisions are unchanged, and default-constructed reports compare equal
  to pre-change reports.
- MKT-1337 (#254 slice 4): addmm/mm resynthesis for the remaining real
  graph forms. Census (torch 2.13, real `torch.export` raw/decomposed,
  `make_fx`, and markat `auto`/`export` ingests, not only
  `run_decompositions` fixtures): undecomposed export emits
  `aten.linear` (already converted), decomposed export emits
  `aten.addmm(bias, x, permute(w))` with beta/alpha as kwargs, a module
  written with explicit `torch.addmm(..., beta=, alpha=)` keeps kwargs,
  tensor-scalar beta/alpha cannot survive `torch.export` (guard error)
  and `make_fx` folds them to float kwargs, no markat frontend emits
  direct tensor weight args (export/`make_fx` lift initializers to
  `get_attr`; TorchScript constants become buffers), and positional
  beta/alpha cannot come from eager/export/make_fx (keyword-only ATen
  schema) -- five-positional graphs are hand-built/other-builder FX
  that cannot execute until resynthesized. The forms that returned
  "addmm resynthesis 0" were the layout-copy wrappers: the `auto`
  tracer and raw export emit `contiguous(t(w))` / method
  `contiguous`/`t`/`permute` weights and decomposition lowers
  `contiguous` to `clone(permute(w), memory_format=contiguous_format)`;
  all declined as unsupported weight forms at the resynthesis function
  and on the non-algebraic simplify site (the algebraic pipeline's CSE
  masked some of them by erasing the copy first). Resynthesis now
  unwraps one contiguous/clone node (contiguous format only) around
  the weight transform -- shared wrappers keep the base `get_attr`
  live under the sole-user closure, so no owner module is rebound --
  accepts the method `permute` spelling, parses positional beta/alpha
  (exactly 3 or 5 arguments; non-bool numeric == 1 checks identical,
  so positional beta=0 still declines with a recorded reason) plus
  literal tensor scales equal to 1, and materializes direct tensor
  initializer weights/biases only when owning-module identity survives
  (`orig_module_name`/`nn_module_stack` meta or a `*.bias` get_attr
  path, which also names the rebuilt module); an identity-less direct
  weight declines with a recorded reason because name-based precision
  protection (`protected_module_patterns`) cannot match a nameless
  tensor and fusion must not silently absorb it under a generated
  name. Census also showed the simplifier gate silently skipping
  resynthesis when horizontal fusion, structural specialization, and
  quantization are all disabled (0 events, addmm untouched); both
  simplifier sites now record one `linear_resynthesis_skipped` event
  naming the disabled consumers. All MKT-1330 guards unchanged
  (sole-user closure, attention silence for computed operands,
  recorded declines); converted weights/biases are value-exact
  copies reachable from `state_dict`, pinned at <=1e-6 with
  deepcopy/lint round-trips.
- MKT-1335 (#256 slice 3): ATen-spelling stream recognition + near-miss
  diagnostic. Census on torch 2.13: the auto/fx frontends emit
  getitem/select/narrow+squeeze extracts and `call_module` stages, while
  `torch.export` / ExportedProgram ingest (and the auto frontend's export
  fallback) emits `aten.select.int` for `images[:, i]`,
  `aten.narrow.default`/`aten.slice.Tensor` + `aten.squeeze.dim` for the
  narrow/range forms, and decomposed stages (`aten.conv2d.default`,
  `aten.group_norm.default`, `aten.relu.default`,
  `aten.flatten.using_ints`, `aten.linear.default`); the simplifier
  canonicalizes only flatten before multistream, so the ATen forms reached
  the zipper unrecognized (0 stream events, Conv x3 retained). The slice
  helpers and hoist now recognize those spellings with every slice-1/2
  guard unchanged (mutation window via ATen view aliasing, purity,
  completeness), hoisted recreation re-emits the original ATen targets,
  and the zipper admits the ATen stage overloads the existing
  batch-equivariance guards cover (conv/convolution/transpose-conv,
  group/layer/RMS norm, linear, elementwise, pools, upsample spellings),
  with training-mode batch-norm, instance-norm-with-input-stats+running
  -stats, batch-axis flatten, and `return_indices` pools declined at the
  argument level. Multi-output `native_*` forms, `.out` overloads,
  in-place overloads, and `addmm`/`mm` (stream input not arg 0 / no
  existing guard coverage) stay declined. When nothing batches but
  near-miss stream structures were declined (unrecognized slice forms,
  distinct-target clusters, insertion-window/mutation guards, declined
  ATen stages), one target-less `multistream_diagnostics` event
  (`near_miss_stream_batching_not_applied`, empty rewrite_id so bisection
  never collects it) summarizes the reasons in the simplifier report; it
  never fires when batching succeeds. Layout/plumbing repeats
  (reshape/view over split pieces) are not stages and never trigger it.
  Corpus pin moved for `robotics_multicam_stems`: weightless ATen stages
  (relu, adaptive_avg_pool2d) now batch alongside flatten (+3 nodes and
  one priced `cat` per stage), and the stems no longer match as block
  templates.
- MKT-1336 slice 2c (#255): eager GQA attention -> SDPA lowering. The
  structural specializer now rewrites a complete eager chain (kv `expand`
  -> QK^T matmul -> mask application -> softmax -> AV matmul, casts
  transparent, including the multistream-fused
  `getitem(split(flatten(cat(expand, expand))))` kv spelling) to one
  functional `F.scaled_dot_product_attention` node
  (`eager_attention_to_sdpa`), sharing the slice-1 detector's matcher, so
  rewritten chains go silent in the diagnostic and declined chains keep it
  plus a recorded `eager_attention_to_sdpa_declined` reason. Expanded K/V
  feed SDPA directly (`enable_gqa` stays off); the chain scale folds into
  SDPA's `scale` (omitted only when the chain scale is provably
  `1/sqrt(E)`), with above-mask scales additionally applied to an additive
  mask. Bool `where` masks route directly (inverted polarity via
  `logical_not`); a finite `where` filler declines because SDPA bool masks
  change all-masked-row semantics (eager uniform vs SDPA zero row).
  Numerics were measured before rewriting (torch 2.13 CPU, eager reference
  vs the fp32-preserved SDPA construction, GQA shapes incl. chunked
  L=50/S=241): fp32 SQNR ~130 dB, fp16-with-fp32-upcast ~69-71 dB,
  bf16-with-fp32-upcast ~51-53 dB, stable across input scales; test pins
  sit below those measurements (115/62/46 dB). The rewrite therefore only
  fires when the chain computes in fp32 from the Q/K operands onward
  (explicit `.float()` upcasts or native fp32, with V cast to fp32 and the
  output cast back to the AV dtype); no-cast fp16/bf16 chains decline
  (measured 58.9/40.6 dB against native SDPA because SDPA kernels upcast
  the softmax internally), as do post-matmul softmax upcasts, non-fp32
  compute, tensor/negative/zero scales, multi-consumer intermediates,
  dropout between softmax and AV, and unprovable mask/dtype/shape
  metadata. Rewritten graphs export through dynamo with ORT parity pinned
  against the eager original.
- MKT-1329 slice 2b: RoPE slice-write elimination. The structural
  specializer now rewrites paired computed slice-writes into a fresh
  destination (complementary last-dim halves, or interleaved even/odd
  strides) to cat form — `cat([lo, hi], dim=-1)`, or stack+flatten for
  interleaved — sharing the slice-1 detector's slice-write matcher
  (`rope_slice_writes_to_cat` /
  `rope_interleaved_slice_writes_to_stack_flatten`). The writes are exact
  assignments, so the rewrite is bitwise (`torch.equal` pinned on half and
  interleaved fixtures) and exported ONNX loses the ScatterND nodes the
  `copy_` writes produced (op-census + ORT parity pinned). The rewrite
  declines and records the reason (`rope_slice_write_recognizer_declined`)
  when the writes do not partition the last dim exactly, the destination is
  not a fresh allocation or is mutated elsewhere, a computed value is not
  single-use into its write, the destination is consumed before all writes
  complete, or value/destination shapes or dtypes cannot prove exact tiling
  without the broadcast/cast `copy_` would silently apply. Detector-complete
  declines keep their slice-1 diagnostic; rewritten groups are silent
  because neither the slice-write form nor the rotate-half cat form (whose
  operands are negated slices, unlike this cat's computed rotated halves)
  matches the lowered graph. The native rotate-half cat form is unchanged
  and remains diagnosed as unlowered.
- MKT-1330 (#254 slice 3): linear resynthesis now covers the decomposed
  `addmm`/`mm` spellings that `torch.export` run-decompositions and
  `torch.fx` make_fx emit for a Linear -- `aten.addmm.default(bias, x,
  t/permute(weight))`, the torch-function and FX method spellings, and
  bias-free `mm(x, t/permute(weight))` (with a sole-user alpha=1 bias add
  folded in). Each becomes a `call_module` `nn.Linear` with the weight
  materialized as its Parameter (direct `[in, out]` operands transposed,
  `t`/`permute(..., (1, 0))` operands undone), keeping the owning module's
  name when it is free, so horizontal fusion merges the decomposed
  siblings into one GEMM. Legacy forms convert first, so their generated
  names are unchanged. Guards: `beta`/`alpha` exactly 1, dense 2D
  non-degenerate weights, matching 1D bias shape/dtype/device, and
  data-dependent inputs; declines in the new class are recorded as
  `linear_resynthesis_declined` events with reasons and leave the graph
  unchanged. Measured on an export-decomposed SwiGLU fixture: gate/up
  fuse to one GEMM at 6e-08 max abs diff. Placeholder/computed weights,
  `beta=0` addmm, and `contiguous(t(w))` weights remain declined
  follow-ups.
- MKT-1325 slice 2a: decomposed RMSNorm recognizer. The structural
  specializer now lowers a complete decomposed RMSNorm chain (mean of
  squares over the last dim -> optional `+ eps` -> `rsqrt`/reciprocal-sqrt
  -> multiply by the squared base, with an optional trailing gamma multiply)
  to a single fused `F.rms_norm` node (`decomposed_rmsnorm_to_fused_rms_norm`),
  sharing the slice-1 detector's pattern matcher. The fused input is the
  chain's multiply-back operand as written, so explicit fp32-upcast chains
  (e.g. HF Gemma spelling) keep their fp32 compute and cast-back; the gamma
  stays the original parameter node and `state_dict` names are unchanged.
  Exactness was measured before rewriting (torch 2.13 CPU): `aten.rms_norm`
  computes in fp32 internally, so rewritten chains are bitwise equal to the
  decomposed original in fp32, fp16 and bf16 (max abs diff 0.0); a no-cast
  fp16/bf16 chain would change by ~1 ulp (SQNR ~68 dB), so it declines.
  Declines are recorded (`rmsnorm_recognizer_declined`) with the reason --
  tensor/negative/non-finite eps, inverse-RMS scale other than 1.0,
  non-keepdim mean, extra consumers of intermediate nodes, gamma
  shape/dtype mismatch or computed gamma, and upcast/dtype mismatches.
  Declined chains whose eps is absent or scalar keep their slice-1
  diagnostic; tensor-eps chains decline without one (the detector has
  never counted that form). Exported ONNX is the
  same decomposed Pow/ReduceMean/Add/Sqrt/Reciprocal/Mul form as before
  (the dynamo exporter decomposes `rms_norm`), with identical ORT parity.
  Mean-centered (LayerNorm-like) chains are untouched.
- MKT-1320 slice 1: eager-attention/RMSNorm/RoPE idiom diagnostics. The
  structural specializer phase now records one `structural_diagnostics`
  rewrite event per idiom it left unlowered — `eager_attention_idiom_unlowered`
  (kv-expand -> matmul QK^T -> mask -> softmax -> matmul AV chains),
  `rmsnorm_decomposed_idiom_unlowered` (mean-of-squares -> rsqrt/reciprocal-sqrt
  -> multiply-by-input chains), and `rope_rotate_half_idiom_unlowered`
  (rotate-half cat completions and paired slice-write bases) — with complete
  occurrence counts in the event description. Detection matches the FX/ATen
  forms `simplify` actually ingests (traced and exported spellings, including
  the multistream-fused kv-expand form) and is presence-gated on complete
  patterns, so functional-SDPA graphs, `nn.LayerNorm`/`nn.RMSNorm` modules,
  fused `rms_norm` ops, no-expand manual softmax attention, and incompletely
  matched chains emit nothing. Diagnostics are read-only: graphs, outputs, and
  every other recorded event are unchanged. Lowering these idioms (SDPA
  rewrite for eager attention, fused-norm recognizer, RoPE slice-write
  elimination) remains for follow-up slices.
- MKT-1321 slice 1 (#256, with MKT-1307 F4): `vectorize_isomorphic_streams`
  now batches repeated calls to the *same* leaf submodule on sibling slices
  of one stacked tensor (`images[:, i]` per camera) into one batched call
  (`isomorphic_submodule_stream_batching`): the stacked source is
  permuted/reshaped/cloned to a batched tensor, the submodule runs once, and
  its output is split back per camera, leaving `state_dict` untouched. The
  recognized slice forms (`operator.getitem`, `torch.select`,
  `narrow`+`squeeze`) were verified against the auto frontend's FX output;
  the whitelisted single-op zipper is unchanged. Near misses are declined
  and recorded in `gm.meta["markat_multistream_submodule_declines"]`
  (training-mode/RNG submodules, forward hooks, dependent or shared-input
  calls, non-sibling inputs, incomplete camera sets, and -- F4 -- distinct
  module targets, which are separate instances with distinct weights and
  intentionally not batched). Measured on a synthetic seeded leaf-tower
  fixture (input `(2, 3, 3, 8, 8)`, tower called three times): 3 calls ->
  1 batched call, per-camera max abs diff <= 3.6e-7 (SQNR >= 131.8 dB;
  `torch.equal` is false because batched GEMM reduction order differs),
  output shapes/dtypes preserved. A plain custom tower is decomposed by
  the auto frontend into its child ops (only the final linear zippered
  today); batching decomposed towers is slice 2.
- MKT-1332 slice 2 (#256): decomposed tower stream batching. A plain
  custom tower (`tower.conv` -> `tower.norm` -> relu -> flatten ->
  `tower.fc`, no `call_module[tower]`) called on `images[:, i]` slices now
  batches every stage: the pure slice-extraction nodes are hoisted to
  immediately after the stacked source (stable reschedule -- only the view
  nodes move, consumers keep their positions), then the existing per-stage
  zipper batches conv/norm/relu/flatten/fc with `cat`/`split` cancellation
  across stages (the `x.flatten(1)` method spelling, previously only the
  `torch.flatten` function form, joins the whitelist grouping). The
  slice-1 guards are re-derived at the new levels, not carried over: the
  hoist declines (recorded in
  `gm.meta["markat_multistream_submodule_declines"]`) when a live in-place
  mutation aliasing the stacked storage lies between the source and the
  last slice extraction or when an extraction chain is not a pure private
  view chain; the zipper declines a slice-fed stage group when such a
  mutation lies between the source and the last stage call, and declines
  `call_module` stage groups whose module registers hooks or runs
  training-mode batch-statistics/RNG behaviour (eval-mode and
  mode-insensitive stages are unaffected). Measured on the slice-1 shapes
  with a plain (non-leaf) tower fixture (input `(2, 3, 3, 8, 8)`, three
  cameras): 5 stages batched, per-camera max abs diff 3.4e-07 (SQNR
  131.2 dB; batched reduction order differs), shapes/dtypes and
  `state_dict` preserved; the mutated-source fixtures keep the first
  stage sequential with outputs unchanged within the same tolerance.
  ATen-spelled graphs are not recognized by the slice helpers yet, so
  exported decomposed towers decline by default there.
- MKT-1322 (#257 slice 1): post-split boundary dedupe of identical constant
  cut tensors in `hoist_loop_invariant_conditioning`. After both split
  subgraphs are simplified (where folded constants materialize as scene
  buffers), byte-identical provably input-independent constant cache tensors
  -- such as duplicated rope-like tables or masks computed under different
  names -- collapse to a single scene output, with every step use rewired to
  the surviving cache placeholder. `LoopHoistReport` records the boundary
  counts (`boundary_cache_tensors_before`/`_after`) and a `boundary_dedupe`
  `RewriteEvent`; both graphs are re-labelled (metadata, graph stats, and the
  exporter schedule derived from them) so the exported scene-cache list
  shrinks consistently. Guards are conservative: input-dependent cuts never
  dedupe on example-value equality alone, non-tensor cuts are untouched, and
  a constant copy mutated in place in the step graph keeps its own tensor --
  including mutation through alias views (`unbind`/`movedim`/`chunk`/
  `broadcast_to`/`_conj` chains), `out=` writes, opaque modules, and
  scene-side views of the mutated copy.
  Measured on the synthetic duplicate-table fixture (export frontend, folded
  and unfolded producers): boundary 4 -> 3 tensors with exact
  (`torch.equal`) hoisted-vs-joint rollout parity; promoting the surviving
  input-independent cuts to step initializers is the follow-up slice.
- MKT-1328 (#257 slice 2): promote surviving constant cuts to step
  initializers. After dedupe, each surviving cut that is provably
  input-independent *and* unmutated in the step graph (both MKT-1322 guards,
  including scene-view alias classes) leaves the boundary: its value is
  cloned onto the step module as a buffer named after the surviving
  `cached_scene_*` placeholder, the placeholder becomes a `get_attr` read,
  the scene output is removed, and orphaned scene buffers are dead-code
  eliminated. `HoistedDiffusionRollout.encode_scene` therefore returns only
  the crossed tensors for hoist-built rollouts (signatures unchanged;
  user-constructed rollouts default to no promotion), and the exporter
  records promoted tensors in the additive schedule field
  `promoted_constant_tensors` (`source="step_initializer"`), outside
  `scene_cache_tensors`, the runner's `kNumSceneCacheBuffers`, scene-cache
  QDQ calibration/alignment, and the ORT verification feeds (which feed by
  session-input position, so promoted names vanish automatically).
  `LoopHoistReport` gains a `boundary_promotion` event and
  `boundary_promoted_count`; `boundary_cache_tensors_after` is now the final
  crossed count. Measured on the MKT-1322 duplicate-table fixture (folded
  and unfolded producers): boundary 4 -> 1 crossed tensor (dedupe 4 -> 3,
  then cos + sin promoted, 32 boundary bytes/tick no longer crossing) with
  exact (`torch.equal`) rollout and single-step parity under a second scene
  input; a constant copy mutated in the step graph stays crossed. Bundles
  without promotion candidates serialize a byte-identical schedule, and the
  non-constant DiT INT8 cache pin (589,824 bytes) is unaffected. Promotion
  declines conservatively on structural mismatch and when it would leave
  the scene encoder with no outputs.
- MKT-1334 (#257 slice 3): post-split boundary dedupe by producer
  expression. After constant dedupe (MKT-1322), cuts whose scene producers
  are the same pure expression on the same leaf nodes collapse to one
  scene output: producers are hashed by recursive structural key (op
  target, argument subkeys with float sign bits, placeholders by node
  identity, `get_attr` by target name), restricted to a pure-op whitelist
  (any impure/RNG, mutating, or `call_module` node in the tree disqualifies
  it), with the MKT-1322 step-mutation guard (scene-view expanded), a
  scene-side mutation guard over the whole producer tree, and byte
  agreement of the materialized example tensors as defense in depth.
  Census on the plausible real forms (folded and unfolded producers):
  identical `cos(position_ids * freqs)` trees on a shared placeholder and
  duplicated ones-like/comparison masks survive scene CSE as two boundary
  tensors each (CSE merges producers but the cut-set precedes it) and were
  missed by constant-only dedupe; distinct equal-valued buffers feeding
  input-independent compute were already collapsed by bytes, while the
  same buffers multiplied by an input stay separate by design (`get_attr`
  identity is the target name). Measured: shared-input rope pair 4 -> 3,
  shared-buffer rope + mask pairs 6 -> 4, mask pairs 5 -> 3, and a mixed
  constant+expression boundary 6 -> 4 under one combined
  `boundary_dedupe` event (then constant promotion 4 -> 3), all with exact
  (`torch.equal`) hoisted-vs-joint rollout parity under a second scene
  input; a step-mutated copy, a `rand_like` pair, and identical trees over
  distinct position placeholders stay unmerged. Promotion (MKT-1328) is
  unchanged: structural dedupe merges crossed cuts, promotion still only
  fires on provably input-independent constants.
- MKT-1301 slice 3: Colab adoption example for a diffusion-policy hoisted
  bundle. New `examples/diffusion_demo.py` (`build_fixture()` /
  `build_model()` / `run_demo()` / `render_summary_table()`) wraps the
  merged MKT-402 suite stand-ins from `benchmarks/suite_diffusion_policy.py`
  (imported, not copied): it hoists the loop-invariant scene conditioning
  out of a K=10 denoising rollout via `hoist_loop_invariant_conditioning`
  (shared multi-camera stems vectorized inside the hoist simplification),
  exports the multi-rate bundle twice — FP32 scene cache (`off`) and the
  MKT-306 calibrated INT8 scene cache (`scene_cache_quantization="int8"`,
  scales from 8 seeded calibration batches) — verifies each bundle during
  export, re-executes both in fresh independent ONNX Runtime sessions, and
  reports deterministic observables per mode (bundle bytes/node counts,
  cache footprint bytes computed from the written graphs' element
  types/shapes, rollout SQNR/MSE/cosine vs the FP32 PyTorch unhoisted
  rollout). The DiT stand-in is the measured default (452,567-byte bundle,
  ~8 s recorded at notebook defaults vs the UNet stand-in's 4,170,082
  bytes / ~14 s, whose cache is a single 64-dim vector); the UNet stand-in
  remains selectable. Measured through the shipped notebook path (DiT
  suite fixture, seed 1301): FP32-cache bundle 452,567 bytes with a
  589,824-byte scene cache at 45.63 dB rollout SQNR vs FP32; INT8-cache
  bundle 453,523 bytes with a 147,456-byte scene cache (exactly 1/4) at
  45.55 dB — open-loop export fidelity on randomly initialized stand-ins,
  not closed-loop task success or trained-checkpoint accuracy (the suite's
  `EXTERNAL_BLOCKED` items are carried verbatim into every summary).
  `examples/03_diffusion_bundle.ipynb` is a thin Colab wrapper (library
  via `pip install markat`, demo module + suite stand-ins via repo clone);
  `tests/test_examples_diffusion_smoke.py` gates the module path and the
  notebook structure in CI with measured pins (MKT-401/MKT-402 style,
  scaled-down fixture). On markat releases predating MKT-306 (e.g. 0.4.1),
  the INT8-cache mode is recorded as unavailable with the reason instead
  of failing the run; the FP32-cache bundle still measures.
- MKT-1301 slice 2: Colab adoption example for a small ViT under three
  INT8 configurations. New `examples/vit_demo.py` (`build_model()` /
  `run_demo()` / `render_summary_table()` / `build_simplification_config()`)
  builds a randomly initialized TinyViT from plain torch modules
  (patch-embed conv, class/position embeddings, `MultiheadAttention` +
  MLP blocks, linear head; no pretrained weights), then simplifies the
  same seeded model three ways that differ only in Markat's public
  opt-in flags — static INT8 QDQ baseline, `enable_awq_scaling=True`
  (MKT-303), `enable_gptq=True` (MKT-302) — exports each artifact,
  executes it in ONNX Runtime, and reports deterministic observables
  per configuration (FP32-baseline vs artifact bytes, scheme counts,
  AWQ/GPTQ event counts from the simplification report, SQNR / max abs
  diff / cosine vs the original FP32 model captured pre-simplify on
  seeded synthetic calibration batches). Measured through the shipped
  notebook path at the defaults (embed 96, depth 3, 32x32/patch 8):
  FP32 1,592,539 -> base/GPTQ 738,903 bytes (ratio 0.464) and AWQ
  742,063 (0.466), 20 INT8 layers each, SQNR 31.16 / 36.50 / 35.93 dB,
  AWQ 1 event (4 groups), GPTQ 1 event (20 layers) — fidelity on seeded
  synthetic inputs with random weights, not accuracy.
  `examples/02_vit_awq_gptq.ipynb` is a thin Colab wrapper (library via
  `pip install markat`, demo module via repo clone);
  `tests/test_examples_vit_smoke.py` gates the module path and the
  notebook structure in CI with measured pins (MKT-401 style). On
  markat releases predating AWQ/GPTQ (e.g. 0.4.1), the AWQ/GPTQ
  variants are recorded as unavailable with the reason instead of
  failing the run; the baseline INT8 measurement still completes and
  the table shows the unavailable rows explicitly.
- MKT-1301 slice 1: Colab adoption example for ResNet-18 INT8. New
  `examples/resnet_int8_demo.py` (`build_model()` / `run_demo()` /
  `render_summary_table()`) builds torchvision ResNet-18 (random weights by
  default; `pretrained=True` loads ImageNet-1K V1), simplifies with
  FP32 + INT8_STATIC_QDQ candidates, exports ONNX, executes the artifact in
  ONNX Runtime, and reports deterministic observables (FP32-baseline vs
  INT8 artifact bytes, node counts, scheme assignments, SQNR / max abs diff
  / cosine vs the original FP32 model on a fixed seeded input). Measured on
  the development host at (1, 3, 64, 64): 46,803,030 -> 12,021,660 bytes
  (ratio 0.257), 21 INT8 layers, SQNR 30.26 dB — fidelity on seeded noise,
  not ImageNet accuracy. `examples/01_resnet18_int8.ipynb` is a thin Colab
  wrapper (library via `pip install markat`, demo module via repo clone);
  `tests/test_examples_smoke.py` gates the module path and the notebook
  structure in CI with measured parity pins.

### Changed
- MKT-1392 (infra): CI `test` job `timeout-minutes` 45 -> 90. The dual-engine
  suite (~2950 tests x Rust + Python-reference engines) now legitimately
  exceeds 45 minutes on the larger matrix legs; the cap cancelled green
  Python-reference steps at 45m13s/45m17s (#328 runs 49122956073 /
  49106556925; #322 same pattern). No checks, thresholds, or other jobs
  changed (cargo 20 / wheels 60 untouched).
### Fixed
- MKT-1378: bundle-level matched-rollout guardrail in the loop hoister.
  Per-graph planner acceptance cannot see the matched composition: the
  step graph's activation scales are calibrated on the post-quant scene
  cache, so cross-mixes are out of calibration and per-graph energies do
  not add independently into the rollout (MKT-1372 measured both graphs
  improving per-graph while the matched SmolVLA rollout degraded
  25.54 -> 21.39 dB; no rollout evaluation runs inside the planner). After
  both graphs are planned, the hoister now evaluates the matched bundle
  rollout against the eager joint reference (same convention, dtypes,
  and examples as the existing hoist fidelity check; the reference
  rollout is computed once and reused across rungs). On a miss against
  the live configured ``min_sqnr_db`` floor, a bounded ladder (rung 0
  plus six escalations, seven matched evaluations maximum) replans one
  graph at a time in fixed scene-then-step order -- scene target first,
  the step always replanned afterwards against the finalized scene
  outputs -- raising that graph's effective floor on a config copy
  (+3 dB, then +10 dB, relative-L2 cap scaled by the same energy) and
  terminating at FP32/no-quant for both graphs. Every rung records a
  ``bundle_rollout_guardrail`` diagnostic event with its measured
  rollout SQNR on ``LoopHoistReport.bundle_rollout_guardrail_events``.
  The caller's config is never mutated. Quantization-disabled,
  single-error-graph (G < 2), numerics-verification-off, and
  non-Euler-signature bundles take the historical single pass unchanged,
  and direct single-graph ``simplify()`` is untouched. Numerics-changing
  for multi-graph hoisted bundles only: an escalated bundle emits
  higher-precision assignments than the pre-guardrail single pass.
  Fixture (tuned serial two-Linear bundle): per-graph 26.89/27.23 dB at
  rung 0 with matched rollout 25.23 dB; rung 1 (scene +3 dB, step
  replanned on the new cache) measures 27.23 dB and passes. Real-graph
  validation (pretrained ``lerobot/smolvla_base``, shipped thor config
  with the e-graph-off #316 workaround as in MKT-1370/1372 -- the default
  e-graph-on config crashes on this base with the #316 ``index_put``
  dtype mismatch before planning): matched torch rollout per rung
  21.77 / 20.27 / 20.77 / 23.41 / 30.02 dB, passing at rung 4 (+10 dB
  effective floors on both graphs; scene FP8 7 of 149 layers, step FP8
  29 of 147); exported bundle ORT-CUDA rollout vs the FP16 eager joint
  reference 26.81 dB (rel-L2 0.0457), export-verify ORT-vs-torch rollout
  34.26 dB; bytes scene 678,259,158 / step 405,695,964. The ladder is
  non-monotone on this graph (rung 1 worsens rung 0), which is the
  perturbation-direction ill-conditioning the measurement guards
  against. No floor moved anywhere.
- MKT-1370: quantization sensitivity, distortion budget, and the end-to-end
  guardrail now cover *every* tensor output of a graph, not only the primary
  (first) one. ``CalibrationProfiler`` measured amplification against the
  primary output alone, so a layer feeding only a later output (e.g. a
  hoisted scene encoder's cache tensors, 107 of 108 outputs on the SmolVLA
  bundle) recorded ``amplification_factor`` at the 1e-6 floor, priced at
  ~zero distortion (measured planner sum for the real scene graph:
  1.4e-08 FP8 / 7.2e-07 INT8-static after MKT-1338/1339 inflation), and was
  freely assigned the lowest-precision candidate while the primary output
  certified the guardrail (real bundle: first output 27.35 dB vs all-output
  18.18 dB; rollout 21.7 dB vs the 26.0 dB floor). References are now stored
  as the batch-flattened concatenation of all tensor outputs (single-output
  graphs flatten identically to before, so existing decisions are unchanged:
  full suite and corpus pins green), amplification (legacy and Hutchinson,
  channel weights applied per output segment) differences against every
  output, and the planner/simplifier fidelity paths compare the same
  all-output vectors. Two-head regression fixture: branch amplification
  1e-6 -> 13.7, selection FP8 -> FP16, all-output SQNR 24.9 -> 51.5 dB.
  No SQNR/cosine/relative-L2 floor moved.
  No SQNR/cosine/relative-L2 floor moved. Residual (measured, tracked as
  MKT-1372): the post-fix default rollout on the SmolVLA bundle measures
  25.54 dB vs eager, still below the 26.0 dB floor -- each subgraph now
  spends its own budget accurately, but both budgets compose (error
  energies add across the scene/step graphs), and the cross-graph
  budget split is MKT-1372's slice, not this one.
- MKT-1368 (#316): e-graph extraction no longer flips operand dtypes. Root
  cause measured on the real SmolVLA graph: the lift stamped every numeric
  literal as a float32 scalar e-node, so an integral chain such as
  ``bucket_h * 32`` was re-emitted as ``mul(..., 32.0)`` whose runtime
  result promotes to Float32 under an Int64 class meta; the post-splice
  constant fold then materialised a Float source for a Long
  ``index_put_`` destination and fidelity execution crashed. Two
  producer-side fixes: integer literals now lift as int scalar e-nodes
  (``_attr_key`` tags numeric kinds so int/float scalars hashcons apart,
  matching the native ``Attr::Int``/``Attr::Float`` split), and extraction
  probes every emitted node's runtime dtype with dummy tensors through
  the same torch call splice would emit -- a sink whose emitted subtree
  disagrees with its class/graph dtype is declined with an
  ``egraph_extraction_declined_dtype_mismatch`` diagnostic and keeps its
  pre-lift form, leaving sibling rewrites untouched. Both engines share
  the splice, so the guard is engine-agnostic.
- MKT-1367: tied/shared `nn.MultiheadAttention` conversion no longer
  corrupts later call sites. `mha_to_fast_sdpa` (and its causal/block-sparse
  siblings) replaced the module object after rewriting only the first site
  and then skipped every later site of the same module (the replacement no
  longer passes the `isinstance(nn.MultiheadAttention)` gate), leaving them
  calling `DecomposedFastAttention(return_tuple=False)` with their original
  MHA kwargs and `getitem[0]` consumers -- batch-slicing the returned tensor
  instead of extracting the attention output (measured pre-fix: simplify
  raised shape/`need_weights` errors on a 2-call shared repro while a 1-call
  control stayed at ~134 dB SQNR; MKT-1366 prototyping measured silent
  corruption at 21.285 dB / 16.550 dB for 2 / 3 calls on its _ViTBlock-style
  fixture). The conversion now plans every site of a tied module against
  the original module before mutating anything, rewrites ALL sites (per-site
  args, mask/causal/`need_weights` handling preserved), shares one
  replacement when sites are compatible (unifying the tuple return when
  sites differ only in tuple-vs-index0 consumption), clones per
  compatibility group at fresh submodule names when masks/causal flags or
  block-sparse schedules differ, and keeps the original module for a
  declined site sibling to a conversion -- recorded as
  `mha_specialization_declined`. Single-call behavior (module placement,
  event text, counts) is unchanged. Sibling audit: functional-SDPA,
  decomposed-baddbmm, eager-attention, RMSNorm and RoPE recognizers rewire
  per node/chain with unique submodule names and have no first-site pattern;
  structured-weight replacement is per unique module with an
  interface-identical module, so tied `Linear` sites cannot diverge.
- MKT-1371: the planner's degenerate zero-distortion scan no longer
  materializes full-weight predicates. MKT-1347's
  ``_exact_zero_distortion_degenerate`` ran unchunked
  ``torch.isfinite(weight)`` / ``(weight == 0)`` over every eligible
  Linear; measured locally, one unchunked ``isfinite`` over a
  4096x4096 fp32 weight retains ~118 MB in allocator blocks (``== 0``
  retains ~17 MB; the same scans in bounded row blocks retain ~2 MB),
  which pushed the quantization-mode peak-RSS gate
  (``test_simplify_peak_rss_stays_below_parameter_budget``) from
  ~32 MB growth on the pre-1347 code to ~130 MB against an
  83,948,480-byte cap (bisected: passes at f8cdbc9, fails at d483853).
  The finite/zero scans now run in dim-0 blocks bounded by the same 1 MiB
  construction budget ``ops.py`` applies to candidate builds (views on
  any layout, identical results, early exit preserved), restoring
  measured growth to ~31.7-32.1 MB across repeated local probes with no
  threshold change. Semantics are pinned block-boundary-exact (defects
  planted in first/last blocks, empty/scalar/3-D shapes) in
  ``tests/test_planner_pruning.py``.
- MKT-1364 (MKT-1309 item 3): range guards for the synthesized intermediates
  of the matmul/affine merge rules, via the MKT-1331 `const_bounds`
  summaries. Audit result: `absorb_scale_into_matmul` itself was already
  safe -- it fires only on a constant scale times a constant weight, refuses
  unknown bounds, and applies the tensor mul guard to the scale*weight
  product (runtime scale x constant weight and constant scale x runtime
  weight never fire in either engine; pinned). The residual overflow class
  sat in the merges that materialise a new intermediate in the target dtype
  with no range check at all: `matmul_assoc_right`/`matmul_assoc_left`
  (`Y @ Z` / `X @ Y`), `affine_matmul_collapse` (`A @ B` and `b @ B`), and
  the branch merges (`A + B`, plus `b1 + b2` in the double-affine merge).
  Measured eager counterexamples (finite sequential vs inf reassociated):
  float32 assoc/affine at 1e20 operands, float16 assoc at 1e2 operands with
  a 1e-3 activation, float32 branch merge at 2e38 weights, and a float32
  subnormal assoc intermediate (1e-22 operands, 1.9% relative against
  sequential). All six rules now refuse exactly where the operands'
  const_bounds prove the intermediate bound crosses the dtype maximum (or,
  for matmul intermediates, lies wholly below the smallest normal); bounds
  exactly at the dtype maximum still fire, and unknown/runtime bounds keep
  the legacy fire -- that residual is unprovable statically (no element
  bounds exist for runtime operands, and refusing every unbounded
  reassociation would retire the rules), documented at the guard helpers.
  Both engines mirror the guards; equivalence scenarios, Python unit tests
  (per op/dtype, boundary, unknown-dtype fallback), and a native Rust engine
  test pin them. Corpus saturation counts are unchanged on the entries
  exercising these rules (`mixer_concat_matmul_horizontal` assoc_right 1,
  `optimization_wide_fanout` double_affine 1, `diffusion_hoist_k8`
  affine_collapse 1 + assoc_left 1).
- MKT-1356: re-pin the pass-runner boundary-splicing expectation to the
  MKT-1351 contract. The fixture's ``y.view(y.size(0), -1)`` now resolves
  from concrete propagated shapes ``(2, -1)``, lifts as a reshape e-node,
  and folds via ``reshape_identity`` to the ``y`` placeholder, so it no
  longer survives splicing as an opaque ``view`` call (outputs remain
  ``torch.equal``). The renamed test asserts the precise post-splice
  ``call_method`` multiset and keeps verbatim pins for the genuinely
  opaque boundary calls: a ``dim()``-arg view (non-``size`` node argument,
  resolver declines) and a ``size()``-arg transpose (no transpose
  size-arg resolver; literal-int dims only). Tests-only; no production
  behaviour change.
- MKT-1375: the FWHT insertion gate now measures every graph output
  (batch-flattened concatenation) instead of only the primary output, so a
  rotation that helps output 0 but degrades a later output no longer
  certifies silently. Measured fixture: a two-head heavy-outlier stream net
  whose second head is a uniform row gained +9.59 dB on output 0 and
  -5.62 dB on output 1; the pre-fix gate inserted its 6 FWHT ops, the
  all-output gate declines (concatenated gain -4.86 dB, recorded as
  ``fwht_gain_below_threshold``). Output count/shape mismatches between a
  probe arm and the reference decline at -inf instead of comparing
  misaligned flattened vectors. Single-output measurements are unchanged
  (pinned: without/with 27.002/36.178 dB on the heavy fixture before and
  after). No threshold moved.
- MKT-1345: re-pin the corpus/example manifests to the planner selections
  MKT-1338 (FP8 x20 + QDQ-overhead pricing) and MKT-1339 (INT8-static x150
  rollout-distortion pricing) legitimately produce. Measured changes: the
  knapsack-stress corpus entry drops 4 INT8 layers to FP16 (qgemm 11 -> 7,
  Q/DQ 33 -> 21, fidelity 71.354/72.688 dB vs the unchanged 30 dB floors),
  the SmoothQuant-outlier entry plans FP16 everywhere (Q/DQ 6 -> 0,
  75.728/66.798 dB vs 25 dB), the VGG-like classifier Gemm leaves INT8
  (Q/DQ 15 -> 12, 60.757/60.819 dB vs 35 dB), and diffusion_hoist_k8 plans
  FP16 for denoise_step_film + simplified_linear_2 (135.722/139.215 dB and
  159.279 dB rollout vs 60 dB). The example smokes follow the same measured
  selections: the diffusion bundle's scene graph sheds its INT8 Q/DQ pairs
  (51 -> 41 nodes off / 53 -> 43 int8, cache scales byte-identical), the
  ResNet-18 demo plans FP32 for all 21 layers (0 INT8, byte ratio
  0.9993555118119489, SQNR 125.02 dB vs the unchanged 25 dB floor), and the
  tiny-ViT demo plans 7/8/9 INT8 layers per variant (615,533 / 603,737 /
  587,246 bytes; SQNRs 35.41/28.92/33.74 dB vs the unchanged 25 dB floor,
  byte-ratio ceiling 0.6 unchanged). No SQNR/cosine/relative-L2 floor or
  ceiling moved. The AWQ corpus-outlier scaling pin keeps its +2.0 dB
  assertion: at production pricing both arms plan FP16 and the delta
  inverts (71.740 -> 61.993 dB, calibration undisturbed), so both arms use
  the MKT-1339 forcing idiom and re-measure symmetrically at INT8
  (28.884445312688758 -> 33.434245322859915 dB, +4.5498 dB).
- MKT-1343: close the promotion-3 patch-coverage gap in the eager-SDPA
  finder/evaluator (57 snapshot lines in
  ``src/markat/structure/specializer.py``). No behaviour change: five
  branches are removed as provably unreachable under the finder's own
  invariants -- the scores-input non-node check and the
  different-matmul check (the walk only descends into Node operands whose
  scores search returned the detector matmul), the extraction-depth
  exceeded case (the gated detector search reaches the matmul within 8
  unwrap levels, inside the walk's 10 steps), the peel post-loop
  non-node return (every peel path preserves a Node), and the above-mask
  scale-combine failure return (a failure there is a subset of the total
  combine just above it, which already returned). Every remaining branch
  is pinned by behavioral tests in ``tests/test_idiom_diagnostics.py``
  (real eager modules through simplify asserting decline fragments /
  rewrite events and output equality, plus manual-graph pins for gates
  eager fixtures cannot execute); detector and recognizer counts on the
  existing fixtures are unchanged.
- MKT-1338: the planner no longer prices FP8 (E4M3) candidates at their
  in-range isolated distortion or at zero QDQ overhead. FP8 activation
  scales are calibrated to the observed range, so on an iterative
  (rollout) consumer whose state drifts outside that range the clipped
  activations saturate: on the new fixture (residual velocity model,
  10-step Euler rollout, single-batch calibration) the planner-selected
  assignment measured 26.6 dB single-step but 13.7 dB over the rollout
  (measured rollout/single distortion-energy ratios 12.5x FP8-all, 19.5x
  mixed selection; FP16, which has no calibrated activation clip, 0.58x),
  yet was selected under the 26 dB floor. FP8 candidate distortions are
  now priced at 20x isolated distortion (conservative against both
  measurements; reported SQNR drops by the same 13.0 dB), and the
  roofline latency prices each scheme's QDQ activation sweeps counted
  from the exported ONNX census (FP8 Linear: Div/Clip/Cast/Cast/Mul over
  the input vs FP16's two boundary casts; INT8 dynamic 11 nodes vs
  weight-only's single folded Gemm). Numerics disclosure: scheme
  selection changes wherever the 26 dB distortion budget binds --
  FP8 assignments that previously won on bytes now lose to FP16/BF16
  unless their isolated distortion is ~20x under budget, which raises
  weight bytes on those layers (4x -> 2x compression) in exchange for
  rollout-faithful quality estimates; well-calibrated FP8 layers with
  large margin are unaffected. Single-step SQNR accounting itself was
  verified accurate (26.4 predicted vs 26.6 measured) and is unchanged,
  as are MKT-305's quality/latency knapsack semantics (one MKT-305 test
  scenario moved from INT8_DYNAMIC to INT8_WEIGHT_ONLY: with overhead
  priced, dynamic quantization is slower than FP32 on its tiny layer).
- MKT-1339: closes the INT8-static residual disclosed by MKT-1338. Static
  INT8 QDQ shares FP8's calibrated-clip class -- its per-tensor activation
  scale (``amax / 127``) and calibrated output Q/DQ boundary saturate when
  activations drift past the calibration range, and per-out-channel
  weight scales do not protect that clip. Measured on the MKT-1338
  fixture (single-batch calibration, 10-step rollout): INT8-static
  rollout/single distortion-energy ratio 125.4x on the canonical seed
  (single-step SQNR ~30.7 dB, rollout ~10.7 dB) and 33.0x / 37.2x /
  10.5x / 142.0x / 91.9x on seeds 1339 / 42 / 7 / 2024 / 123 -- worse
  than FP8's 12.5x canonical because the in-range INT8 error is far
  smaller while saturated rollout SQNR is the same. Oracle recalibration
  on the reference rollout states recovers 34-64x of the rollout error,
  so drift dominates compounding. INT8-static candidate distortions are
  now priced at 150x isolated distortion (conservative against every
  measured seed; reported SQNR drops by 21.8 dB); latency pricing is
  unchanged (MKT-1338's (1, 2) QDQ overhead sweeps). On the fixture the
  selection flips INT8-static 7/7 -> FP16 with rollout SQNR 10.7 ->
  65.7 dB. Numerics disclosure: scheme selection changes wherever the
  distortion budget binds -- INT8 assignments that previously won on
  bytes now lose to FP16 unless their isolated distortion is ~150x under
  budget, raising weight bytes on those layers (4x -> 2x compression)
  in exchange for rollout-faithful quality estimates; layers calibrated
  over the full operating distribution are unaffected in reality but
  still priced conservatively until calibration covers that
  distribution. Tests that exist to exercise the INT8 export/execution
  path itself (ResNet fused-INT8 export, ORT execution gate, SmoothQuant
  fidelity comparison) now widen the planner budget through the
  established forcing idiom; their measured fidelity floors are
  unchanged. The rotation-acceptance INT8 arms take the same widening
  (INT4 arms and the INT4 planner-refusal measurement untouched): at a
  fixed INT8 policy the ``rotation_fwht_nonlinear`` delta re-measures at
  +4.911 dB FX / +3.696 dB ORT (previously acceptance-met at +7.6 / +8.5
  dB under a planner-drift confound) and ``rotation_outlier_vit`` at
  -3.001 / -2.695 dB, so both rows are re-pinned as <6 dB findings with
  the 6.0 dB threshold unchanged.
- MKT-1331 (MKT-1309 item 4): tensor-constant folds in the e-graph now
  carry per-element bounds. `mul_const_assoc`, `add_const_assoc`,
  `div_const_to_mul_recip` and `absorb_scale_into_matmul` previously
  skipped every numeric guard when a constant was a tensor
  (`scalar_val` is `None`): a subnormal/overflowing product element, an
  overflowing sum element, a subnormal/overflowing reciprocal element,
  or an overflowing/subnormal scale*weight element folded to a different
  result than sequential eager evaluation (measured on CPU torch:
  f32 subnormal product 1.91% relative, bf16 7.98%; overflow products and
  sums finite-vs-inf in f32/f16/bf16/f64; bf16 subnormal reciprocal
  0.51%; absorb scale*weight overflow finite-vs-inf and subnormal
  product 1.9% in f32). The lifter now summarises each lifted tensor
  constant as `(max_abs, min_nonzero_abs, has_zero)` on
  `ClassMeta.const_bounds` (mirrored through the Rust engine and the
  bridge), element-preserving ops and matmul-of-constants results
  propagate sound bounds, and the four rules refuse a fold when the
  bounds are unknown or some broadcast element could cross the boundary
  (products/sums/reciprocals exactly at the dtype boundary still fire).
  Both engines mirror the guards; equivalence scenarios pin refusal,
  boundary firing, and unknown-bounds decline per op. Corpus saturation
  counts for the four rules are unchanged (add_const_assoc 2, others 0);
  `compile_time_const_eval` is a separate path and is untouched.
- MKT-1333 (#286): hotfix for a regression from the MKT-1325 RMSNorm
  recognizer -- `export_onnx` (and therefore `export_hoisted_bundle`, which
  exports its scene/step graphs through it) died on torch 2.11 with a
  dynamo ConversionError ("No ONNX function found for
  aten._fused_rms_norm") below opset 23, because capturing the recognizer's
  fused node can produce `aten._fused_rms_norm` in the ExportedProgram
  graph and that exporter version registers no decomposition for it (the
  MKT-1325 probe re-captured the FX graph on CPU as `aten.rms_norm`, which
  does decompose, so it missed the bundle path). `export_onnx` now
  applies Markat's own plain-ops decomposition of
  `aten._fused_rms_norm`/`aten.rms_norm` to the captured program
  (`ExportedProgram.run_decompositions`; `torch.onnx.export` has no
  `decompositions` kwarg on 2.11/2.13) and gap-fills torch's global
  decomposition table (never overwriting a torch-provided entry), so the
  exporter never sees the fused op. Op resolution is getattr-guarded for
  torch 2.4-2.7, where `aten._fused_rms_norm` does not exist (added in
  2.8), so import-time registration no-ops there. The decomposition matches the aten
  kernel bitwise on torch 2.13 (fp32/fp16/bf16/fp64, with/without gamma,
  eps given/None, including the `(out, inv_rms)` tuple) and exports the
  same Pow/ReduceMean/Add/Sqrt/Reciprocal/Mul ONNX form as the decomposed
  chain, with ORT parity against the original model <= 1e-5 on the Gemma
  fp32-upcast and no-weight fixtures and through a hoisted bundle. No
  numerics change relative to the pre-regression decomposed form.
- MKT-1317: `tensorrt_thor()` now admits the FP16 scheme, mirroring
  `tensorrt_orin()`. Thor's `conv_dtypes`/`matmul_dtypes` already declared
  `torch.float16`, but `allowed_schemes` omitted `QuantScheme.FP16`, so the
  planner could never select an FP16 candidate on the Blackwell profile even
  though FP16 is the only reduced-precision scheme with an end-to-end
  ORT-Python/CPU-EP path (BF16 has no CPU-EP Gemm kernel). Existing Thor
  users see no numerics change unless the planner now selects the newly
  available FP16 candidate where its distortion/benefit wins.
- MKT-1318 (#246): `export_hoisted_bundle` ORT rollout verification no longer
  hardcodes the CPU execution provider, so BF16 graphs admitted by the
  `tensorrt_thor` profile no longer abort an otherwise valid export with
  `NOT_IMPLEMENTED` at session creation. A new keyword-only `providers`
  parameter resolves per target profile by default (`None`): TensorRT/CUDA
  profiles prefer `CUDAExecutionProvider` when this ORT build provides it,
  every profile falls back to `CPUExecutionProvider`, and candidates are
  filtered through `ort.get_available_providers()`; an explicit sequence (or
  bare provider name) is passed to ORT verbatim. Under the resolved defaults,
  EP-capability failures -- no resolved provider available in this build
  (`provider_unavailable`) or a graph op/dtype no resolved provider implements
  (`op_not_implemented`, e.g. a BF16 `Mul` on CPU, or a BF16 feed the numpy
  handoff cannot represent) -- skip verification instead of raising: a
  `RuntimeWarning` is issued and the reason plus attempted/actual providers are
  recorded on the new `MultiRateBundleReport.ort_rollout_skip_reason` /
  `ort_rollout_providers` fields while the checker-valid artifacts are still
  returned. Explicit providers keep the strict contract: the same failures
  propagate, as does a list with no provider present in this ORT build (no
  silent fallback to a different EP). Other ORT failures (e.g.
  `INVALID_ARGUMENT`) always propagate. The verification loop also derives the
  timestep feed dtype from the exported step session's input metadata instead
  of hardcoded FP32 (falling back to the init-action dtype for element types
  with no numpy dtype here, such as bfloat16 without `ml_dtypes`), so FP16
  bundles verify instead of being rejected with a dtype mismatch, and casts
  each step velocity back to the init-action dtype per the host integrator
  contract. FP32 default bundles are unchanged -- same CPU sessions and
  identical fidelity numbers -- pinned by real tiny-graph tests in
  `tests/test_onnx_export_extra.py` (BF16-Mul default skip and explicit-CPU
  raise, FP16 timestep feed, explicit-vs-default FP32 fidelity equality).
- MKT-1319: horizontal Linear fusion now also matches decomposed
  `F.linear`/`aten.linear` siblings sharing one input (the SwiGLU gate/up
  form the trace-auto and `torch.export` frontends emit), which previously
  never fused because only `call_module` `nn.Linear` nodes were grouped.
  Functional siblings fuse into one registered `nn.Linear` submodule
  (state-dict-reachable `Parameter` weights, concatenated along the output
  dim) plus a `torch.split` whose chunks replace each sibling, mirroring
  the `call_module` path's protected-module exclusion (MKT-230) and
  dtype/device/in-features compatibility checks; functional bias must be
  present on every sibling or on none. A functional group that cannot fuse
  (unsupported weight/bias form, shared weight, in-features/dtype/device or
  bias-presence mismatch) is left unchanged and recorded as a
  `sibling_linear_fusion_declined` rewrite event naming the reason instead
  of being silently skipped. Fused-GEMM parity is not bitwise in general
  (rows are independent dot products); the pinned fixture measures a max
  abs diff of 3.6e-07 against a 1e-6 tolerance. `call_module` fusion
  behavior, rewrite keys, and mixed-bias handling are unchanged.
- MKT-1323 slice 2 (#254): horizontal Linear fusion now groups siblings
  across spellings, so one `call_module` `nn.Linear` and one
  `F.linear`/`aten.linear` on the same input fuse into a single fused
  linear (previously each spelling needed two of its own and a 1+1
  SwiGLU gate/up pair produced no fusion at all, output correct but
  graph untouched). Processing stays single-spelling first --
  effective `call_module`-only groups, then functional-only groups, then
  mixed groups -- so historical rewrite keys and fused names are
  unchanged for single-spelling graphs; functional and mixed groups
  validate every sibling before allocating a key (declines consume
  none) and decline a weight tensor shared across spellings (module
  weight vs `get_attr` vs direct tensor), in-features or dtype/device
  mismatches, and unusable module weights, with the reason recorded.
  The bias rule is unified across spellings: a sibling without a bias
  zero-fills in the fused module (measured `F.linear(x, w, None)` equal
  to `F.linear(x, w, 0)`; mixed-bias fused chunks measured within
  4.8e-07), replacing the slice-1 functional all-or-none decline and
  matching the historical `call_module` path. Precision-lock protection
  now also consults `nn_module_stack` meta for both spellings (the
  export dict form and the symbolic-trace `OrderedDict` form were both
  probed on real graphs; dict keys and tuple first elements are the
  candidate paths, the class element is excluded so a class name cannot
  false-positive), so a stack-only protected sibling with direct tensor
  weights is excluded while the remaining siblings fuse.
- MKT-1315: static INT8 QDQ output zero-points are now `int32` tensors (were
  `int64` in both `StaticINT8QDQLinear` and `StaticINT8QDQConv2d`), so
  `torch.fake_quantize_per_tensor_affine` no longer raises
  `RuntimeError: expected scalar type Int but found Long` on strict PyTorch
  builds regardless of calibration-stat dtype; zp values are unchanged
  (symmetric `0`, asymmetric grid clamped to `[0, 255]`). The planner also
  isolates per-candidate build/evaluation failures: a failing scheme is
  skipped, recorded as a `quantization_candidate_evaluation_failed`
  `RewriteEvent` naming the layer, scheme, and error, and the layer falls
  back to its remaining candidates (FP32 always included) instead of
  aborting simplification.
- MKT-1314: **safety-relevant -- new explicit rollout `convention` parameter.**
  The hoisted Euler rollout hardcoded `t = k/K`, `dt = +1/K`
  (`noise_at_zero`), so NOISE_AT_ONE policies whose host integrator runs
  `t: 1 -> 0` with `dt = -1/K` silently produced wrong actions while the
  internal hoist/ORT fidelity -- computed under that same hardcoded
  convention -- reported a misleadingly perfect score. `convention:
  Literal["noise_at_zero", "noise_at_one"]` is now plumbed through
  `HoistedDiffusionRollout` (constructor + keyword-only per-call override
  in `rollout_euler`), `hoist_loop_invariant_conditioning` (including its
  internal fidelity reference rollout), and `export_hoisted_bundle`,
  whose schedule JSON records `convention`, `t_start`, `t_end`, and the
  *signed* `dt`; the generated C++ runner evaluates
  `kStartTime + k * kStepDt` from those fields instead of a hardcoded
  positive grid -- and a schedule whose `t_start`/`t_end` (or signed
  `dt`) disagree with its declared convention is rejected rather than
  emitting a silently wrong runner, while legacy schedules without a
  convention field keep the historical grid inference from the sign of
  `dt`. **NOISE_AT_ONE adopters must set
  `convention="noise_at_one"`** -- the default remains `noise_at_zero`
  for backward compatibility (default trajectories, schedule fields, and
  runner behaviour are unchanged apart from the added schedule fields),
  so existing NOISE_AT_ONE users get no warning from the old behaviour
  and must opt in explicitly. Internal fidelity remains
  exact-vs-hoisted under the *declared* convention and cannot detect a
  wrong declaration; the host integrator is the oracle. Pinned by
  analytic-trajectory tests (`v = 1 + t` at K=4: `+1.375` under
  `noise_at_zero`, `-1.625` under `noise_at_one`) and schedule/runner
  simulation tests in `tests/test_rollout_convention.py`.
- MKT-1316 (#248): internal Euler rollouts preserve the init-action dtype per
  the host integrator contract, so mixed-dtype step models (FP16 trunk under
  an FP32 head) hoist without a caller-side wrapper cast. Previously the
  fidelity reference loop in `hoist_loop_invariant_conditioning` and
  `HoistedDiffusionRollout.rollout_euler` accumulated `x + dt * v` uncast:
  after step 1 the FP32 head promoted the state, step 2 fed FP32 into the
  FP16 trunk, and the rollout died with a matmul dtype mismatch. Both loops
  now cast each step's velocity to the init-action dtype before accumulating
  (a no-op for homogeneous-dtype models, byte-identical trajectories), and
  both sides of the fidelity comparison apply the same cast so exact-vs-joint
  parity is preserved under the enforced contract. The ONNX Runtime
  verification loop in `export_hoisted_bundle` gets the matching numpy cast
  and feeds `t` in the init-action dtype instead of hardcoded FP32 (the
  exported step graph declares `t` in the init dtype). Pinned by mixed-dtype
  tests in `tests/test_loop_hoister.py` (hoist completes with exact fidelity;
  `rollout_euler` matches a manual host-contract loop bit-for-bit at 1 and 3
  steps; homogeneous FP32 trajectory identical to uncast semantics) and
  `tests/test_v02_robotics_onnx.py` (mixed-dtype bundle verifies through
  ONNX Runtime).
- MKT-1306: identity elision no longer flips the sign of a `-0.0` input.
  `(-0.0) + (+0.0)` is `+0.0` in IEEE-754/torch, but both the ATen identity
  pass and the e-graph `add_zero_*` rules elided `x + 0.0` to `x`, so a
  `-0.0` input came back `+0.0` (`torch.signbit` mismatch; values compare
  equal). Sign-of-zero preservation is now part of the contract, enforced
  by refusal: `x + (-0.0)` still elides (exact for every input) while
  `x + (+0.0)` is kept; dually `x - (+0.0)` elides and `x - (-0.0)` is
  kept, and an int `0` operand on a float tensor follows the `+0.0`
  spelling. `x * 1` / `x / 1` were verified sign-exact for real inputs and
  still elide. For complex inputs no identity elision is provable (torch
  complex add/sub/mul/div flip component zero signs even for `* 1`), so
  complex operands are always kept. The same sign logic lands in the
  identities pass (literal and tensor-constant forms; tensor constants
  must be uniformly `-0.0` for add / `+0.0` for sub) and in both e-graph
  engines (`add_zero_right`/`add_zero_left` fire only for a negative-zero
  addend, `sub_zero` only for a positive-zero subtrahend), with
  sign-aware e-node identity in both engines so `+0.0` and `-0.0` scalar
  classes no longer hashcons together, and a sign-aware CSE key in the
  fusion-cleanup pass, which previously merged `x + -0.0` into `x + 0.0`.
  Pinned by signbit-parity tests on `[-0.0, 0.0, 1.0, -1.0]` inputs in
  `tests/test_regions.py` (identities pass + public `simplify()`),
  `tests/test_egraph_rs_equivalence.py` (both engines + pass runner), and
  `tests/test_fusion.py` (CSE); the ViT corpus manifests drop their
  `add_identity_elision` pin because the generated `+0.0` add now stays,
  and `tests/test_control_flow_acceptance.py` pins the retained
  signed-zero `aten.add.Tensor` in its cond true branch (signbit parity
  against eager `t + 0`) instead of expecting the pre-D5 elision.
- MKT-1310: residual-stream rotation no longer dispatches a raw BF16 GEMM on
  CPU. The Householder writer construction in `rotate_residual_streams`
  (`q.t() @ ones` and `(...) @ q.t()` in the embedder-parameter dtype) crashed
  PR #225's windows leg with `STATUS_ILLEGAL_INSTRUCTION` (`0xc000001d`) on
  hosts without the BF16 ISA — the sibling path PR #113's CPU BF16 emulation
  did not cover (it lives only in `quantization/ops.py`'s eager
  HalfPrecisionLinear/Conv forwards). The construction now reuses ops.py's
  `_emulate_bf16_on_cpu`/`_bf16_round` (rotations already imports ops, so no
  cycle): on CPU BF16 the operands round to exact BF16 values held in FP32,
  the contractions run in FP32, and the finished `write` rounds back to BF16
  before `_fold` (already FP32-floored) consumes it; CUDA BF16 and every
  other dtype/device keep the native path bit-identical. Pinned in
  `tests/test_fwht.py`: a dim-512 LayerNorm BF16 fixture whose folded writers
  equal the FP32-compute-then-round reference bit-for-bit (the native BF16
  write row 0 is exactly zero where the emulated row is
  `bf16(9.417533874511719e-06)`, 512 differing entries), and a
  `TorchDispatchMode` recorder asserting no CPU BF16 matmul-family dispatch
  during rotation (pre-fix it captured `aten::mv` + `aten::mm`). The dev host
  has BF16 ISA so the crash itself does not reproduce locally; the pins are
  behavioral/dispatch-based.
- MKT-1311: `DecomposedFastAttention` coerces its `is_causal` argument to a
  Python bool (`bool(self.is_causal and sq == skv)`). Under `torch.jit.trace`
  and legacy `torch.onnx.export(..., dynamo=False)`, `query.shape`/`key.shape`
  yield traced 0-D tensors, making the comparison a 0-D bool tensor that
  `F.scaled_dot_product_attention` rejects with TypeError; causal SDPA now
  traces and exports cleanly under TorchScript/legacy ONNX and torch.export.
  Pinned in `tests/test_structure_ops.py` (trace parity, legacy ONNX export,
  torch.export parity).
- MKT-1312: fused functional weights from BatchNorm/LayerNorm folding are now
  registered as non-grad `nn.Parameter`s instead of buffers, so
  `RooflineCostModel` parameter accounting no longer loses them after folding
  (previously an apparent 98.5% parameter-byte drop with quantization
  disabled). Orphaned top-level `gm._parameters` are pruned alongside buffers
  during cleanup (no double-counting), and the replaced weight's original
  module prefix is recorded in `node.meta["orig_module_name"]` so
  protected-module checks (e.g. `action_head`) still match after folding.
  Emitted tensors are bit-identical; this corrects report accounting only.
- MKT-1307 slice 1 (F1): `ingest_model` no longer falls back from symbolic
  tracing to `torch.export` silently. When tracing fails and `example_inputs`
  enables the export fallback, ingest now emits exactly one `RuntimeWarning`
  per call naming the trace-failure type and a shortened reason (first line,
  capped at 200 chars) and stating that the exported graph may contain
  `aten.*` ops the rewrites do not lift, so some rewrites may not fire. Clean
  traces and an explicit `frontend="export"` stay silent; the warning fires
  only after the fallback export succeeds, so a failing fallback still raises
  with the trace error as its context (the no-inputs path keeps its explicit
  `__cause__` chaining). No graph or numerical behavior changes — `aten` ops
  remain unlifted in this slice. Pinned in `tests/test_frontend_paths.py`
  (real `forward(*xs)` double-neg repro, clean-trace and explicit-export
  silence, once-per-call dedupe, simplify-path warning, chaining); existing
  tests that already relied on the fallback (control-flow `cond`/`scan`,
  dynamic-shapes trace fallback, padded-MHA, multicam corpus entry) now
  assert the warning locally instead of emitting it stray.
- MKT-1313: `resynthesize_linear_modules` now also converts static-weight
  `F.linear` / `torch.ops.aten.linear.default` calls into `nn.Linear` modules
  (preserving original/protected names such as `action_head`, and skipping
  non-static or meta weights, bad bias shapes, and extra kwargs), and
  `MarkatSimplifier.simplify` invokes it before horizontal fusion,
  structured-weight specialization, and quantization — including the
  algebraic-disabled path — so the `frontend="export"` graph reaches
  `linear_bn_fusion`, `sibling_linear_fusion`, and INT8 quantization instead
  of silently skipping the functional linears. Pinned in
  `tests/test_pass_runner.py`.
- MKT-1308: an `nn.MultiheadAttention` call combining a block-sparse
  `attn_mask` with `is_causal=True` is no longer specialized to
  `BlockSparseAttention`, which silently dropped the causal side (measured
  max abs diff 0.99 vs torch eager on seeded 128-token float-mask inputs with
  `need_weights=False`). Torch defines MHA `is_causal` as a hint that the mask
  *is* causal, and which operand governs the output depends on the mask dtype
  and `need_weights` (float mask + `need_weights=False` is causal-only; bool
  mask and `need_weights=True` are mask-only; measured on torch 2.13), so no
  single rewrite is eager-equivalent for every legal call. `_try_specialize_mha`
  now declines the rewrite whenever `is_causal=True` without an exactly-causal
  analyzed mask (including unresolved masks), leaving the MHA node untouched;
  an exactly-causal mask keeps the `DecomposedFastAttention(is_causal=True)`
  rewrite and a block-sparse mask without `is_causal` keeps the block-sparse
  rewrite. Pinned in `tests/test_attention_sparse.py`.
- MKT-1304: `FidelityMetrics.compute` no longer crashes `simplify()` when the
  simplified output overflows to inf. A non-finite diff made
  `ref_norm / diff_norm` exactly 0.0, so `math.log10` raised
  `ValueError: math domain error` (reproduced by folding an fp16
  `(x * 300) * 300`, whose simplified output is inf while the reference is
  finite); NaN diffs and infinite/NaN reference norms instead leaked a NaN
  SQNR, which downstream `< floor` comparisons silently pass. The metric now
  reports the existing `-inf` failure sentinel for a zero or NaN SQNR ratio
  (with relative L2 reported as inf and cosine as 0.0), so the comparisons
  fail closed; the 120 dB exact-match cap, the 0 dB zero-reference convention,
  and the finite-ratio formula are unchanged, and simplified outputs are
  never clamped. Pinned in `tests/test_report.py` (unit cases for inf/NaN
  diffs, inf/NaN references, and both-inf, plus an end-to-end fp16-overflow
  simplification that completes with inf output preserved).
- MKT-1302: e-graph identity rules no longer drop dtype promotion. Measured
  on torch, `int32_tensor + 0.0` (and the `0.0 + x`, `x - 0.0`, `x * 1.0`,
  `1.0 * x`, `x / 1` forms) promotes to float32, but `add_zero_right`,
  `add_zero_left`, `sub_zero`, `mul_one_right`, `mul_one_left` and `div_one`
  checked only the constant's value and the result shape, so eliding the
  operation silently returned the int32 operand. The folds now fire only
  when the operation result's dtype tag (stamped by the lifter from the
  propagated FX result dtype, which encodes torch's weak Python/0-dim
  scalar promotion) equals the tensor operand's tag with both tags known
  and the shapes equal; missing/empty tags refuse in both engines,
  matching the MKT-237 unknown-dtype discipline (`div_one` also gains the
  shape half of the guard). The same-block audit found no `mul_zero` or
  `add_self` rule in either engine, and `sub_self` is now restricted to
  floating scalars: its Python float `0.0` replacement measurably promoted
  downstream integral operands (`(s - s) * t` simplified int32 to float32).
  Pinned by per-rule promotion/unknown-dtype/shape cases in
  `tests/test_egraph_rules_unit.py` and lockstep scenarios in
  `tests/test_egraph_rs_equivalence.py`. Round 2 makes the tags themselves
  trustworthy: the symbolic seeder no longer fabricates a float32
  placeholder dtype when no example input exists and stamps binary-op
  results with true torch promotion (computed by probing torch, including
  integer true division and weak Python/0-dim scalars; unknown operands
  stay unknown), the dynamic-shapes branch restores ShapeProp's exact
  result dtypes after symbolic seeding, the e-graph lifter prefers exact
  `tensor_meta`/`val` dtypes and otherwise requires a present
  `markat_dtype`, and the ATen identity pass resolves dtypes exact-first.
  End-to-end regressions cover `x / 1`, `x * 1.0` and `x + 0.0` with no
  example inputs, dynamic shapes, and public `simplify()` in both engines.
- MKT-1305: removing an all-true SDPA mask no longer drops its sibling
  arguments. `_try_specialize_functional_sdpa` rebuilt the call as plain
  `F.scaled_dot_product_attention(q, k, v)`, so `attn_mask=<all-true>` with
  `is_causal=True` simplified to the mask-only result instead of the causal
  one (measured max abs diff 0.84 vs torch eager on 4x4 inputs; torch applies
  mask and `is_causal` together, and an all-true mask is a no-op, so
  causal-only is correct). The rebuild now preserves every non-mask argument
  verbatim — `is_causal` (keyword or positional index 5, including explicit
  `False`), `dropout_p`, `scale`, and `enable_gqa` — in both the
  `sdpa_remove_unmasked_tensor` and `sdpa_mask_to_causal` rebuilds, and the
  block-sparse lowering bakes in a static `scale` while refusing
  `is_causal`/`dropout_p`/`enable_gqa`/dynamic-`scale` combinations it cannot
  represent. Pinned in `tests/test_structure_paths.py`; the D4 reproduction
  now measures max abs diff 0.0.
- MKT-1303: `mul_const_assoc` and `add_const_assoc` no longer precompute a
  constant product/sum that overflows (or, for products, underflows to zero)
  in the target dtype. `(x * 1e30) * 1e30` previously simplified to `x * inf`
  in float32 and `(x * 1e-30) * 1e-30` to `x * 0`; both now keep the
  sequential form, matching torch. The guard mirrors in both e-graph engines
  and only applies when both constant scalar values are known; ordinary
  constants still reassociate.
- MKT-1309 slice A: `mul_const_assoc` also refuses a folded constant product
  that is nonzero-subnormal in the target dtype (below its smallest normal:
  float16/bfloat16/float32/float64 and both float8 formats are tabulated).
  `(x * 1e-22) * 1e-22` at `x = 1e30` previously reassociated to `x * 1e-44`
  in float32, which keeps only about three mantissa bits and differed from
  sequential eager by 1.91% relative; it now keeps the sequential form. A
  nonzero operand that is itself subnormal in the target dtype, or beyond
  the dtype's largest finite value, likewise refuses (measured bfloat16
  `(x * 1e-40) * 1e35` vs `x * 1e-5`: 9.1% relative at `x = 1e20`). Products
  exactly at the smallest normal and ordinary constants still reassociate.
  The guard mirrors in both e-graph engines; `div_const_to_mul_recip` and
  tensor-constant folding are audited in the ticket for follow-up slices
  and are unchanged here. Fix round 1 also threads the engine name through
  `test_egraph_rs_equivalence._assert_equivalent` (it previously passed the
  scenario name to `_engine`, so the `rust` parametrization compared Python
  against Python since MKT-201 and never executed the native rules); the
  rs-labelled runs now construct the Rust engine, pin its type, and fail
  loudly under `MARKAT_REQUIRE_RS=1` when the extension is unavailable.
- MKT-1324 (MKT-1309 slice B): `div_const_to_mul_recip` now refuses to
  rewrite `x / c` to `x * (1 / c)` when the reciprocal is nonfinite, zero,
  subnormal, or overflowing in the target dtype (float16/bfloat16/
  float32/float64 and both float8 formats tabulated), or when a nonzero
  `c` is itself subnormal or beyond the largest finite value in that
  dtype. Measured eager counterexamples that previously fired: bfloat16
  `c = 3e38` at `x = 1e20` differed by 0.51% relative (subnormal
  reciprocal); float16 `c = 1e-6` at `x = 0.001` folded to `inf` where
  sequential division is 987.5 (reciprocal overflow); bfloat16 `c = 5e-39`
  at `x = 1` differed by 1.32% relative (subnormal operand, normal
  reciprocal). Reciprocals exactly at the smallest normal and ordinary
  constants still rewrite; unknown dtypes keep the legacy `|c| > 1e-12`
  gate, which the dtype check supplements rather than replaces. The guard
  mirrors in both e-graph engines. Tensor constants without a scalar
  value still rewrite unconditionally (MKT-1309 item (4) residual,
  unchanged here).
- MKT-239: ConvNeXt-Tiny no longer exports a 2x-slower ORT-CPU artifact
  after simplification (measured baseline 34.5 ms -> simplified 67.9 ms at
  114.8 MB -> 30.2 MB; reproduction on the MKT-401 host protocol measured
  30.4 ms -> 68.0 ms). Root cause was the exporter's unconditional
  per-consumer Q/DQ duplication
  (`_materialize_per_consumer_qdq`): for each ConvNeXt block the expand
  Linear's output boundary feeds both uses of the exact GELU decomposition
  (Div for erf, Mul for x*gelu(x)), so duplication put two
  ``QuantizeLinear`` consumers on that Linear's float output tensor and
  ONNX Runtime refused to fuse the Linear into a QGemm. All 18 expand
  linears stayed unfused, dequantizing ~12.9M weights plus both activation
  boundaries as runtime nodes every inference (DequantizeLinear alone
  profiled at 31% of node time; FP32-only simplification and per-class
  quantization bisects isolated the expand linears, not the depthwise
  convs or the LayerNorm-absorption rewrite). Duplication is now gated on
  a fusable consumer (Conv/ConvTranspose/MatMul/Gemm/QuantizeLinear input
  boundary): ResNet's shared conv inputs still duplicate and fuse
  (unfused quantized convs 0, unchanged), ConvNeXt's float-only GELU
  boundary stays shared so every Linear fuses to QGemm (37/37; only the 3
  stage-transition downsample convs remain unfused, whose output tensor is
  inherently shared between the residual Add and the next depthwise input
  boundary), and the measured ConvNeXt latency returns to baseline parity
  (interleaved medians on the RCA host: baseline 44.3 ms, before-fix
  55.8 ms in the same rounds, after-fix 32.5 ms; host noise is large, so
  the committed pins assert the deterministic executed-form fusion counts,
  never wall-clock). Pinned in
  `tests/test_fused_int8_export.py`
  (`test_convnext_block_expand_linear_fuses_into_qgemm` fails pre-fix with
  one unfused MatMul; unit pins cover the Div/Mul float-consumer and
  QuantizeLinear-consumer boundary shapes). Numerics are unchanged: the
  shared pair carries the identical scale/zero-point grid, and the pin
  model's executed SQNR is bit-identical before and after (56.54 dB).
- The README status line now names the current release (`v0.4.1 (beta)`) and is
  pinned by `tests/test_version.py::test_readme_status_matches_package_version`
  so it cannot silently rot again (it sat at v0.3 across the 0.4.0 release).
- MKT-234: `INT4_GROUPWISE` is plannable again. The generic ORT CPU profile
  did not declare the scheme, so `SimplificationConfig`'s profile
  intersection silently pruned every explicit INT4-only candidate request
  before the planner evaluated it — the MKT-301 slice-3 "distortion budget
  refuses INT4" pin recorded the wrong mechanism (candidate lists contained
  only FP32; the knapsack never saw the scheme). The generic profile now
  declares `INT4_GROUPWISE` (weight-only dequantization to a plain FP32
  Gemm, already permitted by the export dtype gate), and INT4 becomes an
  explicit opt-in removed from the default candidates until the MKT-235
  export lowering defect lands, so default-pipeline behaviour is unchanged.
  Under the unchanged 26 dB / 0.05 floors the planner now assigns INT4 on
  `rotation_fwht_nonlinear` (12/14 projections, 28.03 dB base / 28.22 dB
  rotated+FWHT), on `rotation_outlier_vit` (27.11 dB base / 29.52 dB
  rotated), and on the attention-stream projections of
  `int4_column_outlier_vit` (fused qkv + `out`, 30.70 dB; assigning
  `fc1`/`fc2`/`head` INT4 as well measures 12.17 dB, so the measured
  guardrail keeps them FP32). Pinned deterministically in
  `tests/test_int4_plannability.py`; the scheme-forced rotation deltas in
  `tests/test_rotation_acceptance.py` are unaffected.
- MKT-240: the e-graph guard and the report now price the remaining
  layout/copy/conv ops on one basis, so a splice the guard approves can no
  longer print as a regression. Flatten/unsqueeze/squeeze/unflatten were
  tiebreak-only in the guard (zero work on any tensor size) and
  transpose/permute/reshape cost 0.2x output bytes there, while the report
  priced every view at 0.15x; `contiguous` cost 0.5x in the guard vs the
  report's full in+out copy. All views (and realised `layout` steps) now
  price 0 FLOPs + 15% of output bytes on both sides, and `contiguous`
  prices the in+out copy on both. Functional `F.conv2d` charged bare
  output-element FLOPs in the report while the guard priced real MACs;
  the report now uses the exact contraction (the same formula it already
  applied to `nn.Conv2d` modules), and the guard's conv traffic includes
  bias bytes like the report's. Corpus pins updated with measured values:
  `attention_bert_manual_mha` node_delta 2 -> 6 (identical rule multisets
  and flops_delta; the layout-canonical extraction now ties at the
  unified view rate) and `egraph_slice_prune_1x1_conv` absolute FLOPs
  +3600 at every dynamic point (the retained conv reprices 240 -> 3840;
  flops_delta unchanged). Pinned by the guard==report huge-tensor probes
  in `tests/test_cost_model.py`.

### Added
- MKT-305 Hutchinson task-Jacobian trace estimator and dual-mode knapsack
  (`src/markat/calibration/profiler.py`, `src/markat/quantization/planner.py`):
  opt-in `sensitivity_estimator="hutchinson"` (profiler and
  `QuantizationConfig`) averages 8 seeded Rademacher finite-difference
  probes (fresh `Generator(1337)` per layer by default; `CalibrationProfiler`
  takes `hutchinson_probes`/`hutchinson_seed`) instead of one Gaussian draw,
  estimating `Omega = (1/d_h) Tr(J^T W_task J)` with `W_task = diag(w^2)` from
  the existing `output_channel_weights` surface (identity by default) and
  `amplification_factor = sqrt(Omega)`, also stored as
  `LayerActivationStats.task_jacobian_trace`. The default `"legacy"`
  estimator is byte-identical to the historical single-draw path: making
  Hutchinson the default repriced one base-arm layer of
  `rotation_fwht_nonlinear` in the MKT-301 acceptance fixture (legacy amp
  0.00235 vs exact-basis 0.00378 on `blocks.0.fc1`; base SQNR 34.7 -> 45.0 dB,
  rotated arm unchanged), collapsing the measured rotation delta, so the
  estimator is opt-in until that acceptance is re-baselined. The planner gains opt-in
  `meet_latency_maximize_quality` mode (`QuantizationConfig.planner_mode` /
  `max_latency_ms`): an exact Pareto DP minimises total distortion subject
  to a hard cap on deterministic roofline latency, where the declared
  `HardwareProfile` peaks convert cost-model work to ms (1 TFLOP/s =
  1e9 FLOP/ms, 1 GB/s = 1e6 B/ms, plus launch overhead); the end-to-end
  guardrail may then only upgrade within the remaining slack. The default
  `meet_quality_maximize_speed` path is unchanged (existing planner tests
  and a default-vs-explicit assignment snapshot pin it). Pinned in
  `tests/test_mkt305_hutchinson_knapsack.py` (analytic diagonal/variance
  bounds, brute-force latency optimum on a Conv+ViT+Head fixture in both
  modes: latency mode 0.001520 ms <= 0.001579 ms budget at the optimum).
- MKT-238 static-shape export warning (`src/markat/exporter/onnx_export.py`):
  `export_onnx` now emits a `RuntimeWarning` when no `dynamic_shapes` are
  supplied (`None` or empty) and an example input's leading (batch) dimension
  exceeds 1, because the exported ONNX graph is then locked to the example
  batch shape and other batch sizes are rejected at runtime rather than
  failing at export time; pass `dynamic_shapes` (e.g. a `torch.export.Dim`
  on axis 0) for a variable-batch graph. Warning only: exported artifacts
  are byte-identical with or without it, pinned in
  `tests/test_dynamic_shapes.py`.
- MKT-304 streaming histogram calibration (`src/markat/calibration/profiler.py`):
  `CalibrationProfiler` calibrated ranges now stream every element of every
  calibration batch through a fixed 2,048-bin geometric
  `StreamingHistogram` with a Welford mean/variance tracker (constant state,
  73,784 bytes regardless of frame count) instead of deriving activation
  ranges from a capped 512-token concatenation; the legacy scalar fields
  (`percentile_999_abs`/max/min) remain exact on the retained capped sample
  for compatibility. Three selectable `ActivationCalibrator` clipping modes are
  finalized from the histogram — `MSE_GRID` (grid + refinement search
  minimizing histogram quantization MSE), `ENTROPY_KL` (TensorRT-style KL
  minimization on a uniform resampling of the histogram, symmetric and
  asymmetric), and `PERCENTILE` (pure 99.95% magnitude quantile). Callers
  select `MSE_GRID`/`ENTROPY_KL` per model family (e.g. MSE for
  DiT/regression, KL for classification/ViT); the profiler default remains
  `PERCENTILE`, whose static grids keep the legacy
  `max(p9995, 0.98*max)` rule bit-for-bit in `quantization/ops.py` so the
  residual-rotation acceptance measurements are unchanged, while explicitly
  selected MSE/KL ranges (stored on `LayerActivationStats`) drive the
  symmetric/asymmetric INT8 QDQ Linear/Conv2d grids. On seeded
  heavy-tailed fixtures (200k samples, symmetric INT8) `MSE_GRID` beats
  `PERCENTILE(0.9995)` by +3.26 dB SQNR on Laplace and +5.23 dB on a
  SwiGLU-like product distribution, with no light-tailed regression
  (Gaussian +1.32 dB). Bin counts are integer and edges fixed, so ranges are
  exactly invariant to batch chunking/order; Welford moments carry the
  documented float64 summation tolerance. SmoothQuant migration refreshes
  calibrated ranges after per-channel sample scaling.
- MKT-236: masked-attention rewrites no longer raise the report's estimated
  memory traffic. The e-graph splicer re-emits lifted `split`/`getitem`
  selections as `torch.narrow` views, but the cost model priced `narrow` as a
  full read+write copy while the chain it replaced cost 15% of the output
  bytes — so the guard approved a splice (priced on slices) whose printed
  traffic rose (136,499 B -> 182,579 B on the regression fixture). `narrow`
  is now a registered cost-only view descriptor priced like
  `split`/`getitem`, and the e-graph `slice` e-node prices at the same view
  rate, unifying the guard basis with the report basis. Pinned by
  `tests/test_masked_attention_cost.py` (both engines) and the new
  `attention_masked_manual_softmax` corpus entry (exact
  `mem_byte_delta=-1228.8`; pre-fix `+46080.0`).

### Added
- MKT-301 slice 3 acceptance validation (`tests/test_rotation_acceptance.py`):
  end-to-end SQNR of the residual-stream rotation (with gated FWHT insertion)
  measured through the production pipeline on the outlier-heavy corpus
  fixtures, every row recorded to the gitignored `_bench_records/` sink with
  full provenance. `INT8_STATIC_QDQ` meets the ticket's >= 6 dB criterion on
  `rotation_fwht_nonlinear` (+7.58 dB FX graph / +8.50 dB executed artifact);
  the measured failures are pinned as named finding gates instead of weakened
  assertions — `rotation_outlier_vit` INT8 (+1.35 / +1.95 dB),
  `INT4_GROUPWISE` never assigned by the planner on the outlier fixtures and
  negative scheme-forced on them (+4.54 dB on the new column-outlier fixture),
  and the MKT-235 INT4 ORT export defect (caught `BitwiseAnd` exception
  recorded verbatim) — so the ticket stays blocked on those numbers.
- MKT-306 scene-cache QDQ compression (opt-in): `export_hoisted_bundle` accepts
  `scene_cache_quantization="int8"|"fp8"` (default `"off"` leaves the float
  cache boundary byte-identical). `calibrate_scene_cache_quantization` runs the
  hoisted rollout's `encode_scene` over calibration batches and derives
  per-tensor symmetric scales (observed amax/127 INT8, amax/448 FP8 E4M3);
  the exporter appends `QuantizeLinear` to `scene_encoder.onnx` and prepends
  `DequantizeLinear` to `denoise_step.onnx` so kh/vh cache tensors cross the
  boundary as 1-byte elements. Measured: demo DiT cache 589,824 B FP32 ->
  147,456 B INT8 (4x; 2x vs FP16) with 10-step ORT rollout SQNR 62.23 dB
  (69.13 dB uncompressed); tiny-bundle pin 49.93 dB against a 44 dB floor.
  FP8 exports bump the ONNX opset to 21 and refuse the Python ORT verifier
  (ORT cannot re-feed FP8 numpy outputs as FP8 inputs; measured on ORT 1.32).
### Fixed
- Residual-stream rotation now refuses grouped/depthwise `Conv2d` patch-embed
  writers by name (`unsupported_grouped_conv_writer`) and patch embeds whose
  `out_channels` differ from the stream dim. Previously a grouped patch embed
  was silently output-row-mixed across its input partitions, corrupting FP32
  outputs (measured max-abs ~0.57 on a grouped probe), and a width-mismatched
  patch embed crashed mid-fold after partial weight mutation. Plain
  (`groups=1`) patch embeds keep folding their output channels through the
  shared writer matrix; a dedicated planted-outlier fixture measures the
  fixed-assignment static-INT8 delta of that fold at +10.16 dB (seed pinned),
  while the corpus ViT fixture's fixed-assignment delta is host-variable
  around the 6 dB acceptance (+4.25 dB Windows, +6.411 dB ubuntu py3.12 CI)
  and is pinned within its measured cross-host band as a finding, not a
  lowered gate. The slice-3 outlier-light control now passes the identical
  two calibration batches to the pipeline gate and its direct refusal pin
  (ubuntu py3.10 CI showed the single-batch pipeline measurement disagreeing
  with the two-batch direct measurement).
- MKT-237 inverse-constant cancellation in the algebraic e-graph
  (`add_const_cancel` / `sub_const_cancel`, both engines): `(x + c) - c` and
  `(x - c) + c` now fold to `x` where the fold is provably bit-exact —
  integer dtypes only, where add/subtract form the ring Z/2^n, and only
  when the inner and outer ops compute in the same ring (inner-ring ==
  outer-ring dtype tag, both known; distinct widths refuse). Measured
  boundary: in binary floating point `fl(fl(x + c) - c) != x` for every
  nonzero `c` (e.g. float32 `x = -(1 - 2^-23)`, `c = 3` yields `-1.0`), so
  float pairs stay unfolded and mul/div pairs are not cancelled (truncating
  division breaks `(x / c) * c` even for integers).
- AWQ activation-aware scaling (`enable_awq_scaling`, opt-in): a deterministic
  20-point grid search over the `(act/w)^alpha` migration family minimizing
  measured INT8 post-QDQ output MSE on calibration batches; groups migrate
  only when the searched MSE strictly beats the unscaled baseline (projection
  guards refuse shared/double-consumed producers). Measured corpus relief
  +4.55 dB SQNR on the SmoothQuant outlier fixture.
- MKT-235: `INT4_GROUPWISE` artifacts now export and execute in ONNX Runtime.
  The nibble unpacking combined the packed `uint8` bytes with a `uint8` mask
  scalar against an `int8` initializer, which ORT rejected at type inference
  (`BitwiseAnd bound to int8 and uint8`). The dequantizer now casts the packed
  tensor to `int32` once and extracts both nibbles in that single dtype
  (`(p & 0xF) - 8`, `((p >> 4) & 0xF) - 8`), then scales in the target dtype.
  Dequantized values are identical for every packed byte value, and the
  `uint8` 2-weights-per-byte packed storage is unchanged. The MKT-301
  rotation-acceptance INT4 rows are re-measured on executed ORT artifacts
  (-1.992 dB and -4.344 dB on the corpus fixtures, +4.538 dB on the
  column-outlier fixture — still below the 6 dB acceptance, so those
  findings stand on the executed numbers).
- MKT-401 slice 1 acceleration measurement harness
  (`benchmarks/acceleration_report.py`, CI-light smoke gate
  `tests/test_acceleration_smoke.py`, measured report
  `docs/acceleration.md`): baseline FP32 `torch.onnx` export vs the Markat
  INT8_STATIC_QDQ pipeline, timed in interleaved ONNX Runtime CPU rounds
  (median of per-round medians) on resnet18 / convnext_tiny / vit_b_32 and
  four corpus fixtures, each run recorded to the gitignored
  `_bench_records/acceleration-<utc>-<pid>.json` with full provenance.
  Measured on the development host, CPU/ORT graph-level latency is
  parity-to-negative on most fixtures (resnet18 1.00x, convnext_tiny 0.51x,
  vit_b_32 0.95x) while artifact bytes fall 31-74% on the large models and
  SQNR is 28.7-58.7 dB where defined (vit_b_32's random-init reference
  output is all zeros). No kernel or TensorRT claims; that path is Epic 5.
- The FWHT insertion gate (`_fwht_insertion_gate`) now measures both of its
  SQNR arms in float64 on deep-copied probes (`_gain`/`_fold` preserve float64
  instead of forcing float32; float32 and half-precision folds are unchanged).
  The float32 statistic was discontinuous under CPU kernel-dispatch rounding:
  quantizer tie-flips amplified ~1e-6 relative activation differences into
  >1 dB of measured-gain movement (measured: 1.48 dB between AVX2 and scalar
  dispatch on the slice-3 outlier-light pipeline fixture), so the
  approve/refuse decision flipped across CI hosts near the 3 dB threshold
  while passing locally. The float64 measurement moves <1e-3 dB under the same
  variation, pinning the decision reproducibly on every host; a graph that
  cannot be probed in float64 refuses insertion by name. Its SQNR caps are
  FidelityMetrics' norm floors in squared form, so a reference at or below
  the floor caps at 0 dB instead of dividing by ~zero power. Regression tests pin
  invariance to ambient RNG/thread state and to CPU dispatch
  (`test_gate_decision_invariant_to_ambient_rng_and_threads`,
  `test_gate_gain_is_cpu_dispatch_invariant`).
- MKT-302: opt-in GPTQ Hessian-compensated weight rounding
  (`QuantizationConfig.enable_gptq`, default off). The calibration profiler
  accumulates a streaming float64 input Hessian per Linear/Conv2d layer
  (unfolded patches for convs; grouped convs record none), and the planner
  rounds each selected layer's weights onto its scheme's existing grid
  (INT8 static QDQ, FP8 E4M3, INT8 weight-only, INT4 groupwise) with
  Cholesky-ordered error feedback (`markat.quantization.gptq`), damping
  relative to the mean Hessian diagonal with deterministic escalation and
  an exact-RTN fallback for unrecoverable Hessians. Act-order column
  permutation is available (`gptq_act_order`) and undone before codes are
  emitted, so no runtime gather is introduced. Default-off: existing
  pipelines round-to-nearest exactly as before.
- MKT-402 Diffusion Policy benchmark suite
  (`benchmarks/suite_diffusion_policy.py`, gate
  `tests/test_diffusion_policy_suite.py`): runs two clearly labeled
  randomly initialized stand-ins -- a reduced-width 1D-UNet FiLM head over
  a ResNet-18-topology shared camera encoder (PushT-like) and the repo
  demo multi-camera DiT builder (ALOHA TransferCube-like) -- through
  `hoist_loop_invariant_conditioning` (multistream vectorization fires
  inside its simplification), an explicit `vectorize_isomorphic_streams`
  re-application, and `export_hoisted_bundle` at K=10, recording bundle
  structure/bytes and open-loop MSE/SQNR vs FP32 PyTorch to
  `_bench_records/diffusion-policy-<utc>-<pid>.json`. Measured on the
  development host: UNet-FiLM stand-in 88.3% rollout-FLOP reduction,
  ORT-vs-FP32 SQNR 48.96 dB (MSE 9.1e-06, bundle 4,150,148 bytes);
  DiT stand-in 83.5% FLOP reduction, SQNR 50.99 dB (MSE 8.1e-06, bundle
  456,737 bytes); recorded Batch=1 ORT tick speedups vs unhoisted
  PyTorch 11.54x / 1.95x (recorded only, never asserted). Real
  `lerobot` checkpoints and closed-loop PushT/MuJoCo acceptance remain
  blocked on external artifacts (`lerobot`/`mujoco`/pymunk runtimes are
  not installed or declared, and no ALOHA diffusion checkpoint was
  identified); the suite itemizes the blockers in every record instead
  of claiming closed-loop success.

### Changed
- Process rigor: preflight is mandatory before every iteration
  (`scripts/preflight.py`). It deletes stale native extension artifacts (the
  stale-extension trap), verifies the branch is rebased on the latest
  `origin/main`, and with `--gates` runs the CI-identical gate sequence
  (Rust-engine pytest with coverage, Python-reference-engine pytest appended,
  `policy_check.py`, `diff_cover`). A locally-green result that contradicts CI
  is evidence of nothing.
- Every PR diff must edit `CHANGELOG.md` — an entry under `[Unreleased]`
  describing the change, governance changes included, no exceptions;
  `policy_check` rejects the diff otherwise.

## [0.4.1] - 2026-12-10


### Fixed
- `fuse_horizontal_linears` no longer merges precision-locked sibling heads
  (matching `protected_module_patterns`) into an unprotected fused module — the
  planner could then assign INT8 to FP32/FP16-locked weights. Protected
  siblings are skipped; mixed groups partially fuse (only unprotected members
  merge), and the matching predicate now lives in
  `markat.quantization.protection`, shared with the planner so the two cannot
  drift.

### Fixed
- Eager CPU evaluation of BF16 `HalfPrecisionLinear` / `HalfPrecisionConv2d` no
  longer dispatches PyTorch's native BF16 GEMM/Conv, which raised
  `STATUS_ILLEGAL_INSTRUCTION` (`0xc000001d`) on a Windows CI runner
  (`tests/test_planner.py::test_unfiltered_bf16_candidate_would_have_been_planned`,
  `torch==2.13.0+cpu`). Operands and the output are rounded to BF16 exactly as
  the kernel rounds them and the contraction runs in FP32 (the BF16 kernels'
  accumulator). Tracing, `torch.compile`, and ONNX export keep the native BF16
  graph, so exported models still contain a BF16 `Gemm`. Both modules gain a
  memory-bounded `forward_chunked`.

### Changed
- Exact DAG extraction now bounds the branch-and-bound with a **Lagrangian
  relaxation** of the single-payment coupling (`sum x_n <= z_child`, multipliers
  per parent/child pair), warm-started by bottom-up dual ascent and tightened by
  projected subgradient ascent, plus mandatory-closure dominator propagation.
  The bound prices future shared-class activations, so expansive chained
  islands (e.g. 24 layers x 3-way shared QKV fanout, 290 candidate e-nodes)
  close with `exact=True` at the root instead of exhausting the 20 ms /
  250k-expansion budget and returning greedy. Dual values are accumulated with
  error-free transformations and rounded down, so the bound's dominant
  residual stays far below the tie epsilon (verified against brute-force
  optima; not a formal admissibility proof). Implemented identically in
  `extract_dag.rs` and `extract.py`.
  Islands above 500 candidate e-nodes and genuinely budget-exhausted searches
  still fall back to greedy and report `exact=False`; a zero budget falls back
  immediately.
- `SimplificationReport` gains an optional `template_stats` field: the MKT-204
  hierarchical template counters (templates, instances, saturated_templates,
  instantiated_instances, fallback_templates, fallback_instances) recorded when
  the e-graph phase runs, `None` when the phase is skipped. Callers can now pin
  template counts and zero-fallback properties directly from the report
  without re-running template discovery.

### Added
- Extended tensor-contraction, slice/concat, and `1x1`-conv algebraic ruleset.
  The e-graph lifts two-operand `torch.einsum` matrix contractions, `torch.cat`
  (lowered to a binary cat chain), static `getitem` slices, `split`/`chunk`
  component projections, and functional `F.conv2d`, and adds verified rules in
  both engines: concat-matmul fusion and fission
  (`cat([X, Y], -1) @ cat([Wx; Wy], 0) <-> X @ Wx + Y @ Wy`), matmul-concat
  horizontal fusion (`cat([X @ W1, X @ W2], -1) -> X @ cat([W1, W2], -1)`),
  single-consumer slice-of-matmul dead-output pruning
  (`(X @ W)[..., a:b] -> X @ W[:, a:b]`), and the `1x1` conv channel-matmul
  equivalence. Both concat/matmul spellings are added as equalities; the
  deterministic work-unit extraction chooses fuse or split from the priced
  e-nodes. Slice pruning needs a static single-axis slice and exactly one FX
  consumer. `(X @ W)[:, :32]` with `W = [128, 256]` slices the weight to
  `[128, 32]` at compile time, cutting the emitted contraction and weight bytes
  8x (measured and asserted in `tests/test_slice_pruning.py`). The Rust rule
  ports keep the identical guards, order, and node sequence.
- Isomorphic block-template hashing and hierarchical equality saturation.
  Module-stack instances (`blocks.0` ... `blocks.L-1`, `encoder_layer_N`,
  `layerN.M`, `stages.N.blocks.M`) are detected from FX module-scope
  boundaries, hashed with a Weisfeiler-Lehman refinement that abstracts
  parameter identities while matching op targets, dtypes, shapes, constants,
  and semantic module configuration exactly, and partitioned with an exact
  isomorphism check (the WL digest is only a bucket key). One representative
  per unique template is saturated and its rewrite recipe is remapped onto every
  isomorphic instance before quantization. Boundary output position is part of
  the structural label, so an isomap that swaps two structurally identical
  outputs is rejected instead of writing a value to the wrong consumer. A
  shape/attribute difference creates a different template, protected module
  scopes are never templated, and a template bucket is adopted only after one
  whole-model numerical comparison on the effective verification inputs
  (explicit `verification_batches`, or `example_inputs` when no separate set is
  supplied). A failed verification, an invalid candidate graph, an instance
  that cannot be instantiated, or a recipe that cannot be remapped faithfully
  falls back to deterministic saturation of the failed blocks in **one**
  restricted island (one whole-graph metadata/recompile pass instead of one per
  block); only a pass invoked with no observed inputs at all skips the
  numerical comparison.
  A template whose representative's saturation leaves its output expression
  unchanged is not a failure and is not re-saturated: there is nothing to
  remap, and a per-instance fallback would be an identity rewrite bought with a
  whole-graph saturation. A winning rewrite that adds no op but rewires the
  output (`-(-y) -> y`, reshapes/transpose involutions) is a zero-step recipe
  and is still instantiated; treating it as "no rewrite" silently dropped it.
  Before the split, "no rewrite" and "unremappable recipe" both returned no
  recipe, and the driver paid a whole-graph saturation per instance for
  nothing: 3.8x-19.4x the pre-ticket whole-graph pass on torchvision
  resnet18/resnet50, convnext_tiny and vit_b_16, with 0 of all instances
  instantiated. After the split the per-instance fallback is gone, but the
  pass-only ResNets remain above the pre-ticket pass (measured 1.56x on
  resnet18 and 1.84x on resnet50; timings are host- and load-dependent)
  because the residual island costs about as much as a whole-graph pass. The
  acceptance timing bound reflects that honestly instead of claiming a
  universal speedup. A whole-graph fallback taken once every template is known
  to be unchanged was measured and does not pay: detecting it already costs the
  representative saturation, and the restricted residual island is no more
  expensive than a whole-graph pass. Per-instance saturation also cannot apply
  rewrites that span instance boundaries (a cross-block `Linear`-`Linear`
  collapse is found only by the whole-graph path); those rewrites remain
  available to the non-template route.
  `AlgebraicConfig.enable_block_templates` disables the pass; the default keeps
  whole-graph saturation only when no repeated stack exists. A 24-block
  ViT-Large-shaped benchmark measures one template saturation at 0.39x the
  single-block saturation time instead of the pre-ticket whole-graph scaling.
  The whole pass is still linear in the block count because per-instance
  emission, verification, and materialisation cannot be amortised: the
  measured phase total is 13.4-15.0x a single-block saturation while the
  pre-ticket whole-graph pass is 183 ms. The ticket's **literal** phase-level
  `< 2x` criterion is therefore recorded as unmet: it is architecturally
  unachievable because emission, codegen, and recompilation of `L` blocks are
  Omega(L), and the e-graph work it was meant to bound is ~4% of the phase.
  The acceptance gate asserts the honest reading instead: representative
  saturation < 2x a single-block saturation, the whole phase strictly below the
  pre-ticket pass on a trunk-only graph, and below 2.5x on a full graph whose
  residual island costs one whole-graph pass.
- Minimum-cost acyclic DAG extraction with **single payment**: a shared
  e-class is costed once regardless of fanout, so a shared `QKV` projection or
  residual branch is no longer charged once per consumer. The exact solver is a
  zero-dependency branch-and-bound over candidate e-nodes with an admissible
  cheapest-node closure bound and cycle-reachability acyclicity checks,
  mirrored one-for-one in `crates/markat-egraph/src/extract_dag.rs` (native,
  authoritative when the extension is active) and
  `src/markat/egraph/extract.py` (reference). Independent components with more
  than 500 candidate e-nodes, or whose search spends the 20 ms budget, fall
  back to a deterministic single-payment greedy heuristic that refuses cycles.
  The tree fast path is used only when no e-class has more than one consumer
  *counting the roots as consumers*: a root referenced by another candidate
  e-node is shared with respect to the tree objective and is solved as a DAG.
  A completed exact search selects the same e-nodes in both engines. The
  native budget is wall-clock while the reference uses process CPU time, so
  under host load the native search can fall back earlier and returns a valid
  but possibly suboptimal graph with `mode="greedy"` and `exact=False`.
- Optional Rust equality-saturation engine (`markat._egraph_rs`) behind
  `markat.egraph._rs_bridge`, with `MARKAT_EGRAPH=python|rust` selection and
  `MARKAT_REQUIRE_RS=1` to make a missing extension a hard failure. The
  pure-Python engine remains the reference implementation.
- Seeded cross-engine property test over random well-formed tensor graphs at
  production saturation defaults, comparing the triggered rule sequence and the
  exact partition (identifiers, ordered e-nodes, and class metadata) at every
  step.

### Changed
- **Public API change:** `markat.egraph.core.EClass.nodes` is an
  insertion-ordered `dict[ENode, None]`, not a `set`. Use
  `nodes[node] = None` (or `dict.fromkeys(...)`) instead of `nodes.add(node)`;
  `in`, iteration, and `len` are unchanged. The lifting preserves deterministic
  insertion-order matching, extraction, and rebuilding.
- The e-graph reference semantics is explicit and deterministic: e-nodes iterate
  in insertion order, rebuild worklists deduplicate in worklist order, metadata
  passed to `add` is copied instead of aliased, and every rule application reads
  class metadata as of rule entry. The native engine matches this exactly.
- Version reporting is aligned: the `markat-egraph` crate, the
  `markat-compiler` distribution, `markat.__version__`, and
  `markat._egraph_rs.__version__` are all `0.3.1`, asserted by a test.

### Fixed
- DAG extraction could return a suboptimal tree selection with `exact=True`
  when one requested root was referenced by another root's candidate e-node:
  the sharing test counted only candidate-reference indegree and missed the
  root's second consumer, so the tree fast path charged the nested root twice.
  Root consumers now count as sharing in both engines, and the nested-root
  island (`A = {inner(S) 1, leaf_a 2}`, `S = 2`, roots `[A, S]`) returns the
  proven optimum 3.0 instead of 4.0.
- E-graph extraction over-charged shared sub-expressions: the tree price counted
  a shared e-class's subtree once per parent, so extraction could pick a
  duplicate-compute rewrite whose emitted graph was more expensive than reusing
  the shared node. Extraction now selects against the single-payment DAG
  objective, and the pass runner prices the fixed selection the same way (one
  charge per materialised e-class, matching the one FX node the splicer emits).
- The native greedy fallback evaluated an extra candidate priced with an empty
  free set that the Python reference never considers, so a tie could select
  different e-nodes in the two engines. Both now run exactly two rounds.
  Rootless components are skipped by both engines, and the oversized-island
  fallback reports an admissible root lower bound instead of the tree total,
  which could exceed the greedy result it was supposed to bound.
- The `wheels` CI job now builds the wheel from the repository root with an
  explicit PyO3 binding, verifies the wheel contains the `markat` package and
  `markat/_egraph_rs`, installs that wheel, and hard-asserts the extension is
  active with `MARKAT_REQUIRE_RS=1`; it previously built an empty CFFI wheel and
  tested nothing.
- The Rust bindings validate e-class identifiers before `find`/`merge`, raising
  `ValueError` instead of aborting the interpreter, and release the GIL for the
  duration of the saturation loop.

## [0.4.0] - 2026-12-08

### Added
- Extended tensor contraction, slice/concat & conv algebraic ruleset: two-operand
  einsum (permute/matmul), binary cat, static getitem slices, static split/chunk
  tuple projections, and `F.conv2d` (1x1 conv-to-matmul + bias) lift into the
  e-graph with six new verified rules in BOTH engines (concat-matmul fuse and
  fission, horizontal multi-branch matmul fusion, dead output-channel slice
  pruning, 1x1 conv lowering). The conv2d cost branch handles unknown-shape
  operands, so the public `simplify()` path no longer crashes on rank-2
  placeholders.
- Optimization corpus: 22 pinned model/graph builders across 6 families
  (vision CNN, attention, sequence-1D, mixer/DAG, robotics, optimization-target
  shapes), each gating in CI on the exact rule-fire multiset (missing AND extra
  keys fail, named per model), fusion/QDQ counts where quantized, node/FLOP/byte
  deltas, measured SQNR/cosine floors with provenance, template/DAG properties
  with zero fallbacks, and identical events under both e-graph engines. Every
  artifact runs the full simplify -> ONNX export (verified) -> ORT CPU execution
  pipeline. Two mutation tests prove the gate bites.
- CI runs the full suite on the Rust engine (production path) under
  `MARKAT_REQUIRE_RS=1` in all three test matrices, with the Python reference
  engine appended for both-engine coverage; the corpus also runs against the
  native wheel per platform (linux x86_64/aarch64, windows, macOS arm64).
- The release now publishes NATIVE wheels per platform (Rust extension included,
  smoke-tested per platform before publish) instead of a pure-Python wheel;
  the sdist ships the Rust crate. Version consistency is verified across the
  tag, `pyproject.toml`, `src/markat/__init__.py`, and the crate.

### Changed
- `SimplificationReport.template_stats` (new optional field) exposes MKT-204's
  hierarchical template counters so manifests can pin template counts and zero
  fallbacks.

### Fixed
- `_isomorphic`'s signature helpers sorted `(position, node)` pairs without a
  key: on runtimes whose `fx.Node` carries no ordering (the v0.3.1 field
  runtime) template extraction crashed with `TypeError` whenever a node fanned
  out to 2+ consumers at the same argument position. Both helpers now sort by
  `(position, neighbour's structural colour)` — plain strings, deterministic
  across construction orders and engines; identities are never compared.
- `cow_clone` / `own_module` deep-copied via `copy.deepcopy`, which pickles the
  module tree and raised `TypeError: cannot pickle 'module' object` on models
  holding `types.ModuleType` references (Hydra/Lightning configs). The deepcopy
  memo is now pre-seeded with every reachable module reference — through plain
  containers AND generic config objects' `__dict__` (OmegaConf/SimpleNamespace/
  dataclass), cycle-guarded — so module aliases share one object and the pickle
  path is unreachable by construction. Weights and graph remain bit-exact.
- BlockSparse attention buffers stayed on CPU (`.to(dtype=...)` without a
  device) when the module moved to a GPU device, crashing ShapeProp and ONNX
  constant-folding with cross-device args; buffers now anchor to the module's
  parameter device and the parameterless SDPA path relocates them to the
  runtime query device. SDPA-output merges use `.reshape` (CUDA SDPA returns
  permuted strides; value-identical).
- `.contiguous()` upstream of opaque custom ops (registry-external
  `call_function`/`call_module` plugins) is now load-bearing: the e-graph gate
  keeps it out of the algebra entirely, so plugin ops' `.view` / raw-pointer
  preconditions hold. Registry-known consumers keep full elision (pinned by a
  negative control).

## [0.3.1] — 2026-12-06

### Fixed
- Eliminate x86-64 AVX2 `vpmaddubsw` `int16` pair saturation in static INT8 QDQ
  exports (`StaticINT8QDQLinear`, `StaticINT8QDQConv2d`). ONNX Runtime's
  `QDQS8ToU8Transformer` lowers signed `INT8 (zp=0)` activation Q/DQ boundaries
  to `UINT8 (zp=128)` (`U8S8` `QLinearConv`/`QGemm`/`QLinearMatMul`), which
  saturates 16-bit pair accumulators on non-VNNI AVX2 CPUs (e.g., AMD Zen 3,
  dropping ResNet-18 ORT parity from ~32 dB to 12.6 dB) whenever same-sign
  adjacent weight pairs sum above 128. Per-output-channel QDQ weight scales now
  bound adjacent same-sign weight pairs to `<= 128` across Linear, NCHW/NHWC
  `im2col`, and per-tap `MlasConvSymPackW` layouts, making AVX2 `vpmaddubsw`
  bit-identical to 32-bit VNNI/TensorCore accumulation and restoring strict
  universal ORT parity floors (`>= 25 dB` / `>= 0.99` cosine on ResNet-18,
  `> 45–50 dB` on robotics bundles).

## [0.3.0] — 2026-12-05

First public release of the Markat compiler (`markat-compiler` on PyPI).

### Compiler IR (MKT-101)
- Unified canonical operator registry mapping `call_function`, `call_method`,
  `call_module`, and `torch.ops.aten.*` overload spellings onto typed
  descriptors; cost model and e-graph dispatch go through the registry with
  zero string heuristics.
- `canonicalize_graph` normalizes tensor-layout method calls (`view`,
  `reshape`, `transpose`, `permute`, `flatten`, `split`, `chunk`,
  `contiguous`, `clone`) and elides inference `detach` / provable scalar
  identities; rank-dependent rewrites require a concrete shape.
- `torch.cond`, `scan`, and `while_loop` regions are discovered and
  recursively simplified (`markat.ir.regions`); bounded fixed-trip scans
  unroll on backends that forbid ONNX `Loop`/`Scan`; the EP audit recurses
  into `If`/`Loop`/`Scan` subgraphs (MKT-104).

### Dynamic shapes (MKT-102)
- `dynamic_shapes` (`torch.export.Dim` declarations) flow through
  `markat.simplify` and `markat.export_onnx`: exported ONNX keeps named
  symbolic axes; one artifact serves any in-range shape (verified for an MLP,
  ViT-B/32 at B=1/4/8, and a two-input model with `batch` and `seq` axes).
- Symbolic interval metadata with (min, typical, max) bounds; the e-graph
  only accepts rewrites that improve at the typical point and never regress
  at sampled endpoints, priced on the artifact actually spliced.

### Operator coverage (MKT-103)
- Exact shapes and roofline FLOPs for `Conv1d/2d/3d`, `ConvTranspose2d`,
  depthwise and grouped convolutions, `GroupNorm`, `InstanceNorm2d`,
  `RMSNorm`, `F.interpolate`, `F.grid_sample`.
- Affine folding: Conv/ConvTranspose + BatchNorm, LayerNorm and RMSNorm
  affine absorption, static per-channel Mul/Add chains — with shared-module
  and observed-attribute safety guards.
- Multi-stream batching covers `grid_sample` (both input and grid packed).

### Memory (MKT-105)
- Copy-on-write ingestion/export/planning: parameter and buffer storage is
  shared, not deep-copied; passes that mutate weights materialize owned
  copies first; caller models stay bit-identical.
- Memory-bounded quantized candidate evaluation and construction.
- `markat.ingest_from_safetensors`: meta-device model initialization with
  shard-by-shard mmap streaming from safetensors checkpoints.

### Diagnostics (MKT-106)
- `node.meta["markat_lineage"]` records original module hierarchy, source
  locations, and every rewrite/quantization decision applied to a node.
- `markat.bisect_regression` and `markat bisect` isolate the minimal culprit
  rewrite or quantized layer behind a metric violation in
  `ceil(log2 N) + 2` evaluations.

### Target-aware export (MKT-107)
- Legal dtype gating per target: BF16 never reaches ONNX `Conv`, and BF16
  `Gemm`/`MatMul` is refused on providers without a kernel; static INT8
  emits calibrated output Q/DQ so Conv/MatMul fuse to `QLinearConv`/
  `QLinearMatMul`, audited on the provider-optimized graph.
- Static latency/speedup estimates removed from all reports, CLI, and
  scoring; only deterministic FLOP/byte counts and explicitly measured
  benchmark results are reported.
- `markat benchmark` harness: warmup, p50/p95/p99, provider, hardware/ISA
  metadata, fusion counts, memory traffic.

### Infrastructure
- CI: Linux 3.10/3.12, Windows 3.12, policy job; ONNX Runtime executes
  representative exported artifacts (real torchvision models, dynamic-shape
  MLP, cond + bounded scan) with numerical parity — a required check.
- Coverage floor 95% with 95% patch coverage enforced (`diff-cover`).

## [0.2.0] — 2026-12-04

Pre-release engineering build (GitHub only).

## [0.1.0] — 2026-11-30

Initial internal prototype.
