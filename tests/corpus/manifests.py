# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Pinned expectation manifests for the optimization corpus (MKT-206).

Every corpus builder has one :class:`Manifest`. A manifest pins, per model:

- ``rule_multiset``: the exact ``(phase, rule_name) -> count`` multiset of
  rewrite events the pipeline emits;
- ``egraph_rule_multiset``: the exact per-rule fire counts inside the e-graph
  saturation events (the event's ``rule_name`` truncates to five entries; the
  full list is parsed from the event description);
- ``saturation_rule_multiset`` (MKT-228): the exact per-rule fire counts across
  every saturation call — including rules that fired an equivalence but lost
  extraction, which the shipped events never name;
- ``fusion_audit``: ORT-provider fusion counts measured on the
  provider-optimized graph (QLinearConv / QGemm / QLinearMatMul / unfused
  Q-DQ leftovers) — subset-pinned, unpinned audit keys are free;
- ``qdq_counts``: the artifact's exact (QuantizeLinear, DequantizeLinear)
  node counts — one Q/DQ pair per quantized consumer edge;
- ``node_delta`` / ``flops_delta`` / ``param_byte_delta``: exact artifact
  deltas against the baseline graph (deterministic shape algebra, so exact
  pins, not floors); ``mem_byte_delta`` pins the exact estimated
  memory-traffic delta on the entries that declare it (MKT-236);
- fidelity floors: measured SQNR/cosine of both the simplified FX graph and
  the ORT-executed artifact, pinned as floors (``>=``) so host/BLAS
  re-association noise cannot flake them, with the measurement session
  recorded in ``measured_on``;
- ``template_props``: MKT-204 block-template counters (templates, instances,
  saturated_templates, instantiated_instances, fallback_templates,
  fallback_instances) pinned where the model has repeated stacks;
- ``graph_props``: graph-level DAG properties (single-payment projection
  counts, pruned weight shapes) pinned exactly;
- ``hoist_props``: MKT-robotics loop-hoisting telemetry for the diffusion
  fixture (exact FLOP-ratio pin, call-op counts) plus a rollout SQNR floor;
- ``lift_skips`` (MKT-228): named lift-refusal skips — each key names a
  subgraph the lifter must refuse (e.g. a slice over symbolic extents), each
  value documents the mechanism, and the runner must observe the refusal's
  structural evidence on the artifact;
- ``extract_props`` (MKT-228): the DAG extractor's Solution provenance (mode,
  exactness, B&B expansion counts) captured on the Rust engine — a
  deterministic observable of search effort, never a wall-clock pin;
- ``dynamic_props`` (MKT-228): declared dim bounds, the named symbolic axes
  serialized into the artifact, cost-model FLOPs at the declared min/typ/max
  corners, and the artifact's corner-sweep output shapes;
- ``precision_props`` (MKT-228): per-layer precision-assignment facts from the
  planner's quantization map (assignment multiset, per-layer schemes, and the
  schemes of protection-pattern matches — the precision lock).

The single Rust e-graph engine must reproduce the pinned events for every
entry; that property is asserted per builder by
``tests/test_optimization_corpus.py``.

All numbers were measured through the full production pipeline
(``markat.simplify`` + ``export_onnx(verify_ort=True)`` + an ORT CPU session
execution) on the host recorded in ``measured_on``. Counters and deltas are
exact pins; fidelity entries are floors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Provenance of the session every pin below was measured on: a Windows 11
#: x86-64 host (MLAS VNNI int32 dispatch, probe SQNR 43.85 dB), Python 3.12.12,
#: torch 2.13.0+cpu, onnxruntime 1.32.0, PYTHONHASHSEED=0.
PINNED_ON = {
    "host": "mlas_dispatch=vnni_int32 probe_sqnr_db=43.85 (win-amd64)",
    "python": "3.12.12",
    "torch": "2.13.0+cpu",
    "onnxruntime": "1.32.0",
}


@dataclass(frozen=True)
class Manifest:
    """Pinned CI-gating expectations for one corpus builder."""

    name: str
    family: str
    #: (a) exact ``(phase, rule_name)`` fire multiset.
    rule_multiset: dict[str, int] = field(default_factory=dict)
    #: (a) exact per-rule fire counts inside e-graph saturation events.
    egraph_rule_multiset: dict[str, int] = field(default_factory=dict)
    #: (b) ORT provider fusion counts (subset-pinned).
    fusion_audit: dict[str, int] | None = None
    #: (b) exact (QuantizeLinear, DequantizeLinear) artifact node counts.
    qdq_counts: tuple[int, int] | None = None
    #: (c) exact FX-node / FLOP / parameter-byte deltas (after - before).
    node_delta: int = 0
    flops_delta: float = 0.0
    param_byte_delta: float = 0.0
    #: (c) exact estimated-memory-traffic delta (after - before), pinned only
    #: where declared (MKT-236 masked-attention regression witness).
    mem_byte_delta: float | None = None
    #: (d) measured fidelity floors (simplified FX graph).
    sqnr_floor_db: float = 60.0
    cosine_floor: float = 0.99999
    #: (d) measured fidelity floors (executed ORT artifact).
    ort_sqnr_floor_db: float = 60.0
    ort_cosine_floor: float = 0.99999
    #: (e) block-template counters (pinned when the model has repeated stacks).
    template_props: dict[str, int] | None = None
    #: (e) graph-level DAG properties, pinned by equality.
    graph_props: dict[str, Any] = field(default_factory=dict)
    #: (e) loop-hoisting telemetry, pinned by equality (exact FLOP algebra).
    hoist_props: dict[str, Any] | None = None
    #: (e) rollout fidelity floor for the hoisted diffusion fixture.
    hoist_sqnr_floor_db: float = 60.0
    #: MKT-301 rotation counters, pinned by equality (components matched,
    #: streams conjugated, LayerNorm fusions, fused Linears, skips).
    rotation_props: dict[str, Any] = field(default_factory=dict)
    #: MKT-301 slice 2: floor (``>=``) on the measured static-INT8 SQNR gain of
    #: the FWHT insertion decision, reported in ``rotation_props`` as
    #: ``sqnr_gain_db``. A floor, not an exact pin: the gain is a measurement.
    rotation_sqnr_gain_floor_db: float | None = None
    #: MKT-302 GPTQ counters pinned by equality (events, compensated layers);
    #: ``sqnr_gain_db`` inside is floor-pinned via the next field.
    gptq_props: dict[str, Any] = field(default_factory=dict)
    #: Floor (``>=``) on the measured GPTQ-vs-RTN whole-model SQNR gain.
    gptq_sqnr_gain_floor_db: float | None = None
    #: Named lift-refusal skips: each key names a subgraph the lifter must
    #: refuse to lift algebraically, each value documents the refusal
    #: mechanism. The runner must observe every declared skip on the final
    #: artifact, so a future lift that starts accepting the refused shape is
    #: caught here.
    lift_skips: dict[str, str] | None = None
    #: Extractor Solution provenance captured on the Rust engine during
    #: the full measurement: modes, exactness flags, and B&B expansion counts
    #: (a deterministic observable of search effort — never a wall-clock pin).
    extract_props: dict[str, Any] | None = None
    #: Dynamic-axis facts pinned by equality: declared dim bounds
    #: ``[min, typical, max]``, the named axes serialized into the artifact,
    #: cost-model FLOPs at the declared corners, and the corner-sweep output
    #: shapes.
    dynamic_props: dict[str, Any] | None = None
    #: Per-layer precision-assignment facts pinned by equality (subset of the
    #: measured quantization-map telemetry): scheme assignment multiset,
    #: per-layer schemes, and the schemes of protection-pattern matches.
    precision_props: dict[str, Any] | None = None
    #: Exact per-rule fire counts across every saturation call (shipped or
    #: not). Empty by default: only manifests that pin it are checked.
    saturation_rule_multiset: dict[str, int] = field(default_factory=dict)
    #: Provenance of the measurement session the pins were recorded on.
    measured_on: dict[str, str] = field(default_factory=dict)


def _manifest(name: str, family: str, **pins: Any) -> Manifest:
    return Manifest(name=name, family=family, measured_on=dict(PINNED_ON), **pins)


MANIFESTS: dict[str, Manifest] = {
    # ------------------------------------------------------------------
    # Family: vision CNNs
    # ------------------------------------------------------------------
    "vision_resnet_like": _manifest(
        "vision_resnet_like",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 5,
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "cleanup:identity_and_cse": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={"layout_canonical_flatten": 1},
        fusion_audit={"qlinear_conv": 5, "unfused_qdq_around_quantized": 0},
        qdq_counts=(15, 15),
        node_delta=-7,
        flops_delta=-884736.0,
        param_byte_delta=-29264.0,
        sqnr_floor_db=45.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=45.0,
        ort_cosine_floor=0.999,
        template_props={
            "templates": 1,
            "instances": 2,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "vision_mobilenet_dw_se": _manifest(
        "vision_mobilenet_dw_se",
        "vision_cnn",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed cluster merges into one joint event; deltas unchanged.
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "algebraic_egraph:layout_canonical_flatten+layout_canonical_unsqueeze": 1,
            "canonicalize:flatten_to_function": 2,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_unsqueeze": 1,
        },
        node_delta=-3,
        flops_delta=-327680.0,
        param_byte_delta=-128.0,
    ),
    # MKT-1382 re-pin (measured): under epilogue-aware pricing the
    # layout_pushdown_permute_add splice is declined at the monotonicity
    # gate (the pushed form no longer earns the matmul->add epilogue
    # rebate the kept form does), so the shipped graph keeps the original
    # pointwise modules instead of the resynthesised simplified_linear
    # pair. The rule still fires in saturation (measured saturation
    # multiset: layout_canonical_flatten 1, layout_pushdown_permute_add
    # 1); node/flops/param deltas are unchanged (0 / 0.0 / -128.0) and
    # measured fidelity 120.0 dB FX / 137.480 dB ORT clears the unchanged
    # 60.0 dB floors.
    "vision_convnext_like": _manifest(
        "vision_convnext_like",
        "vision_cnn",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 1,
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:permute_to_function": 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-128.0,
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
        },
    ),
    "vision_vgg_like": _manifest(
        "vision_vgg_like",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 4,
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={"layout_canonical_flatten": 1},
        # MKT-1345 re-pin (measured): under MKT-1338 QDQ-overhead pricing +
        # MKT-1339 INT8-static x150 distortion pricing the classifier Gemm
        # leaves INT8 for FP16 (features.0/3/6/9 stay INT8): qlinear_gemm
        # 1 -> 0, Q/DQ pairs 15 -> 12, param_byte_delta -72272.0 -> -71992.0.
        # Measured fidelity 60.757 dB FX / 60.819 dB ORT clears the unchanged
        # 35.0 dB floors.
        fusion_audit={
            "qlinear_conv": 4,
            "qlinear_gemm": 0,
            "unfused_qdq_around_quantized": 0,
        },
        qdq_counts=(12, 12),
        node_delta=-4,
        flops_delta=-286720.0,
        param_byte_delta=-71992.0,
        sqnr_floor_db=35.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=35.0,
        ort_cosine_floor=0.999,
    ),
    "vision_unet_convtranspose": _manifest(
        "vision_unet_convtranspose",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "affine_folding:conv_transpose_bn_fusion": 1,
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=-3,
        flops_delta=-61440.0,
        param_byte_delta=-192.0,
        egraph_rule_multiset={"layout_canonical_flatten": 1},
    ),
    # ------------------------------------------------------------------
    # Family: ViT / attention stacks
    # ------------------------------------------------------------------
    "attention_vit_mha_stack": _manifest(
        "attention_vit_mha_stack",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 3,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:transpose_to_function": 1,
            "structural_attention:mha_to_fast_sdpa": 3,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=-6,
        flops_delta=0.0,
        # MKT-1312 measured on current main: -768.0 (unchanged). The
        # zero-valued ``pos`` (1, 16, 32) stays referenced here (its adds are
        # retained post-MKT-1306), so orphan-parameter pruning does not fire
        # for this entry; the -2816.0 measured on the pre-D5 base no longer
        # applies. node_delta/flops_delta are the current-main values.
        param_byte_delta=-768.0,
        template_props={
            "templates": 1,
            "instances": 3,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "attention_bert_manual_mha": _manifest(
        "attention_bert_manual_mha",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 4,
            "canonicalize:flatten_to_function": 2,
            "canonicalize:transpose_to_function": 10,
            "canonicalize:view_to_reshape": 6,
            "horizontal_fusion:sibling_linear_fusion": 2,
        },
        egraph_rule_multiset={},
        # MKT-240: node_delta 2 -> 6 (+2 per block). Rule multisets,
        # flops_delta (133120.0), param bytes and template stats are
        # unchanged; the layout-canonical merge extraction now emits
        # permute+reshape steps alongside transpose+flatten (measured
        # after-graph report mem 513070.4 -> 515528.0 B) because at the
        # unified 0.15 view rate the layout steps tie the raw
        # transpose+flatten chain they previously lost to at 0.2/tiebreak.
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=-1024.0,
        template_props={
            "fallback_instances": 0,
            "fallback_templates": 0,
            "instances": 2,
            "instantiated_instances": 0,
            "saturated_templates": 1,
            "templates": 1,
        },
    ),
    "attention_gpt_causal_sdpa": _manifest(
        "attention_gpt_causal_sdpa",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 2,
            "canonicalize:chunk_to_split": 2,
            "canonicalize:flatten_to_function": 2,
            "canonicalize:transpose_to_function": 8,
            "canonicalize:view_to_reshape": 6,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={},
        node_delta=-18,
        flops_delta=0.0,
        param_byte_delta=-512.0,
        template_props={
            "templates": 1,
            "instances": 2,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "attention_einsum_variant": _manifest(
        "attention_einsum_variant",
        "attention",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed cluster merges into the single joint event.
        rule_multiset={
            "algebraic_egraph:layout_canonical_permute+layout_canonical_transpose": 1,
            "canonicalize:permute_to_function": 1,
            "canonicalize:reshape_to_function": 1,
            "canonicalize:transpose_to_function": 3,
            "canonicalize:view_to_reshape": 3,
            "horizontal_fusion:sibling_linear_fusion": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_permute": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=-4,
        flops_delta=1920.0,
        param_byte_delta=0.0,
    ),
    # MKT-236 witness: chunk -> split canonicalisation plus the e-graph
    # slice splice (split+getitem selections re-emitted as narrows) must
    # never raise the printed estimate. Pre-fix this entry measured
    # mem_byte_delta=+46080.0 with the guard reporting a cost reduction.
    "attention_masked_manual_softmax": _manifest(
        "attention_masked_manual_softmax",
        "attention",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed cluster merges, the slice island piggybacks as
        # narrows, and the entry returns to its pre-MKT-1376 measured
        # deltas (node_delta -2 -> -3, mem_byte_delta -614.4 -> -1228.8).
        rule_multiset={
            "algebraic_egraph:layout_canonical_transpose": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:reshape_to_function": 1,
            "canonicalize:transpose_to_function": 5,
            "canonicalize:view_to_reshape": 3,
        },
        egraph_rule_multiset={"layout_canonical_transpose": 1},
        node_delta=-3,
        flops_delta=0.0,
        mem_byte_delta=-1228.8,
        param_byte_delta=0.0,
    ),
    "rotation_outlier_vit": _manifest(
        "rotation_outlier_vit",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 6,
            "canonicalize:flatten_to_function": 4,
            "canonicalize:transpose_to_function": 16,
            "canonicalize:view_to_reshape": 9,
            "horizontal_fusion:sibling_linear_fusion": 3,
            "outlier_smoothing:residual_stream_rotation": 1,
        },
        egraph_rule_multiset={},
        node_delta=-3,
        flops_delta=0.0,
        param_byte_delta=-1792.0,
        sqnr_floor_db=60.0,
        cosine_floor=0.99999,
        ort_sqnr_floor_db=60.0,
        ort_cosine_floor=0.99999,
        rotation_props={
            "components": [
                {
                    "components_matched": 1,
                    "streams_conjugated": 1,
                    "layernorm_fusions": 7,
                    "fused_linears": 19,
                    "skips": 0,
                }
            ],
            "skips": [],
        },
    ),
    "rotation_fwht_nonlinear": _manifest(
        "rotation_fwht_nonlinear",
        "attention",
        rule_multiset={
            "affine_folding:rmsnorm_affine_absorption": 6,
            "canonicalize:flatten_to_function": 3,
            "canonicalize:transpose_to_function": 15,
            "canonicalize:view_to_reshape": 9,
            "horizontal_fusion:sibling_linear_fusion": 3,
            "outlier_smoothing:residual_stream_rotation": 1,
        },
        egraph_rule_multiset={},
        # 6 inserted FWHT call_modules against pipeline eliminations; the FLOP
        # delta is exactly 6 ops x 32 tokens x 32 x log2(32) = 30720 adds: the
        # ticket's O(D log D) kernel cost, visible on the artifact.
        node_delta=3,
        flops_delta=30720.0,
        param_byte_delta=-896.0,
        rotation_props={
            "components": [
                {
                    "components_matched": 1,
                    "streams_conjugated": 1,
                    "layernorm_fusions": 0,
                    "fused_linears": 19,
                    "skips": 0,
                    "inserted_fwht": 6,
                }
            ],
            "skips": [],
        },
        # Measured static-INT8 SQNR gain of the insertion decision (7.01 dB on
        # the pinned session); pinned as a floor with 2 dB of measurement slack.
        rotation_sqnr_gain_floor_db=5.0,
    ),
    # ------------------------------------------------------------------
    # Family: sequence / 1D
    # ------------------------------------------------------------------
    "sequence_conv1d_audio": _manifest(
        "sequence_conv1d_audio",
        "sequence_1d",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=-2,
        flops_delta=-15360.0,
        param_byte_delta=-192.0,
        egraph_rule_multiset={"layout_canonical_flatten": 1},
    ),
    "sequence_tcn_temporal": _manifest(
        "sequence_tcn_temporal",
        "sequence_1d",
        rule_multiset={
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        egraph_rule_multiset={"layout_canonical_flatten": 1},
    ),
    # ------------------------------------------------------------------
    # Family: MLP-Mixer / concat-matmul / shared-QKV DAG
    # ------------------------------------------------------------------
    "mixer_mlp_tokens_channels": _manifest(
        "mixer_mlp_tokens_channels",
        "mixer_concat",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 2,
            "canonicalize:transpose_to_function": 4,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-256.0,
        template_props={
            "templates": 1,
            "instances": 2,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "mixer_concat_matmul_horizontal": _manifest(
        "mixer_concat_matmul_horizontal",
        "mixer_concat",
        rule_multiset={"algebraic_egraph:matmul_concat_fuse+matmul_assoc_right": 1},
        egraph_rule_multiset={
            "matmul_assoc_right": 1,
            "matmul_concat_fuse": 1,
        },
        node_delta=-5,
        flops_delta=-2112.0,
        # MKT-1312: orphan top-level ``_parameters`` pruning removes the
        # superseded ``w1``/``w2`` (16, 8) = 512 B each, previously counted
        # alongside the fused projection: 0.0 - 1024.0 = -1024.0. Rules,
        # node_delta and flops_delta unchanged.
        param_byte_delta=-1024.0,
    ),
    "mixer_concat_matmul_split": _manifest(
        "mixer_concat_matmul_split",
        "mixer_concat",
        rule_multiset={"algebraic_egraph:concat_matmul_split": 1},
        egraph_rule_multiset={"concat_matmul_split": 1},
        node_delta=-3,
        flops_delta=96.0,
        # MKT-1312: orphan top-level ``_parameters`` pruning removes the
        # superseded ``wx``/``wy`` (16, 8) = 512 B each:
        # 1024.0 - 1024.0 = 0.0. Rules, node_delta, flops_delta unchanged.
        param_byte_delta=0.0,
    ),
    "mixer_shared_qkv_dag": _manifest(
        "mixer_shared_qkv_dag",
        "mixer_concat",
        rule_multiset={
            "algebraic_egraph:layout_canonical_transpose": 1,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:transpose_to_function": 5,
            "canonicalize:view_to_reshape": 3,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 2,
        },
        node_delta=-10,
        # MKT-236: the spliced narrows price as views (0 FLOPs), so the delta
        # is 0.0 -- the pre-fix pin of +1536.0 encoded the bug's FLOP rise.
        flops_delta=0.0,
        param_byte_delta=0.0,
        graph_props={"qkv_projection_calls": 1},
    ),
    # ------------------------------------------------------------------
    # Family: robotics fixtures
    # ------------------------------------------------------------------
    "robotics_multicam_stems": _manifest(
        "robotics_multicam_stems",
        "robotics",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 3,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:aten_flatten_to_function": 3,
            "robotics_multistream:isomorphic_stream_batch_vectorization": 1,
        },
        # MKT-1313: the export-frontend ``aten.linear.default`` head is now
        # resynthesized into a ``call_module`` ``nn.Linear`` leaf before
        # fusion, collapsing its ``linear`` + weight/bias ``get_attr`` nodes
        # (3) into one ``call_module`` node -- the -15 pin encoded those
        # leftover get_attrs. FLOPs/params are unchanged.
        # MKT-1335: the weightless ATen stages (relu, adaptive_avg_pool2d)
        # now zipper-batch alongside flatten (conv/batch_norm stay
        # per-stem: distinct weight nodes). Each batched stage replaces
        # 3 nodes with cat + batched stage + split + 3 getitems (+3 net),
        # so two more batched stages move the pin by +6.
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the joint cluster splice emits one fewer FX node (-13 -> -14).
        node_delta=-14,
        # MKT-1335: the two additional batched stages each insert a
        # (6, 8, 16, 16) ``cat`` the cost model prices per element
        # (2 x 12288 = 24576), moving the delta from -12240 to +12336;
        # the conv/BN fusion savings underneath are unchanged.
        flops_delta=12336.0,
        # MKT-1312: the 3 conv-BN fused weights/biases are now registered as
        # Parameters (were buffers, uncounted by parameter accounting):
        # 3 x (864.0 + 32.0) = +2688.0, so -2880.0 + 2688.0 = -192.0.
        # Rules, node_delta and flops_delta unchanged.
        param_byte_delta=-192.0,
        # MKT-1335: with relu/adaptive_avg_pool2d zipper-batched, the
        # three stems no longer survive as identical template instances
        # for the block-template matcher to detect.
        template_props={
            "templates": 0,
            "instances": 0,
            "saturated_templates": 0,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
        },
    ),
    "robotics_multicam_dit": _manifest(
        "robotics_multicam_dit",
        "robotics",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the joint event also names layout_canonical_unsqueeze (fired
        # only in the merged saturation); all deltas unchanged.
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+layout_canonical_unsqueeze": 1,
            "canonicalize:chunk_to_split": 2,
            "canonicalize:flatten_to_function": 3,
            "canonicalize:transpose_to_function": 3,
            "horizontal_fusion:sibling_linear_fusion": 1,
            "robotics_multistream:isomorphic_stream_batch_vectorization": 1,
            "structural_attention:mha_to_fast_sdpa": 2,
        },
        node_delta=-12,
        flops_delta=-153600.0,
        param_byte_delta=-384.0,
        template_props={
            "templates": 1,
            "instances": 2,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
            "layout_canonical_unsqueeze": 1,
        },
    ),
    "robotics_grid_sample_streams": _manifest(
        "robotics_grid_sample_streams",
        "robotics",
        rule_multiset={
            "algebraic_egraph:layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "robotics_multistream:isomorphic_grid_sample_vectorization": 1,
        },
        node_delta=3,
        flops_delta=16896.0,
        param_byte_delta=0.0,
        egraph_rule_multiset={"layout_canonical_flatten": 1},
    ),
    "robotics_diffusion_hoist": _manifest(
        "robotics_diffusion_hoist",
        "robotics",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=-1,
        flops_delta=-40960.0,
        param_byte_delta=-128.0,
        hoist_props={
            "num_steps": 4,
            "hoisted_call_ops": 5,
            "step_call_ops": 15,
            "rollout_flop_reduction_ratio": 0.764826,
        },
        hoist_sqnr_floor_db=60.0,
    ),
    # MKT-1366: reduced-scale multicam flow-matching step at production
    # topology (shared vision tower x3 cameras, 25-token prefix, eager
    # GQA expert with RoPE/RMSNorm/SwiGLU). All values measured through
    # the full pipeline on the pinned session: joint simplify fidelity
    # 134.123 dB FX / 135.562 dB ORT (floors pinned at 90.0 dB, a
    # measured-margin pin), hoist rollout 143.194 dB over boundary
    # 9 -> 7 (identical-constant dedupe) -> 4 (3 promoted constants).
    # The scheme map is the INT8 re-plan (precision_lock): 25 INT8 +
    # 1 FP16 layers; the velocity head falls below the planner's
    # candidate threshold at this scale and is absent from the map, so
    # protected_schemes is the measured empty dict.
    "robotics_vla_flow_step": _manifest(
        "robotics_vla_flow_step",
        "robotics",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed residual cluster merges into one joint event (12
        # standalone island events -> 1); node_delta -45, flops/mem
        # deltas, hoist props (203 under MKT-1382 pricing) and graph
        # props unchanged.
        rule_multiset={
            "affine_folding:conv_bn_fusion": 1,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+layout_canonical_unsqueeze": 1,
            "canonicalize:chunk_to_split": 6,
            "canonicalize:flatten_to_function": 9,
            "canonicalize:reshape_to_function": 6,
            "canonicalize:transpose_to_function": 41,
            "canonicalize:view_to_reshape": 28,
            "cleanup:identity_and_cse": 1,
            "constant_folding:compile_time_const_eval": 1,
            "horizontal_fusion:sibling_linear_fusion": 12,
            "robotics_multistream:isomorphic_stream_batch_vectorization": 1,
            "structural_attention:eager_attention_to_sdpa": 2,
            "structural_norms:decomposed_rmsnorm_to_fused_rms_norm": 7,
            "structural_rope:rope_chunk_cat_to_computed_cat": 6,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
            "layout_canonical_unsqueeze": 1,
        },
        # MKT-1391 re-pin (measured): the recipe probe now lifts SDPA/LN,
        # so representative saturation runs as one merged island instead
        # of split islands -- the per-call triggered-name accounting for
        # layout_canonical_transpose drops 20 -> 11 while every shipped
        # outcome (rule_multiset, node_delta -45, graph props, fidelity
        # floors) is byte-identical.
        # MKT-1388 re-pin (measured on combined code): the joint attempt
        # saturates the merged cluster once more, so each layout rule
        # fires +1 across all saturation calls (flatten 3 -> 4,
        # transpose 11 -> 12, unsqueeze 3 -> 4).
        saturation_rule_multiset={
            "layout_canonical_flatten": 4,
            "layout_canonical_transpose": 12,
            "layout_canonical_unsqueeze": 4,
        },
        node_delta=-45,
        flops_delta=-63228.0,
        mem_byte_delta=-441932.8,
        param_byte_delta=12928.0,
        sqnr_floor_db=90.0,
        cosine_floor=0.99999,
        ort_sqnr_floor_db=90.0,
        ort_cosine_floor=0.99999,
        template_props={
            "templates": 2,
            "instances": 8,
            "saturated_templates": 2,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
        graph_props={"num_call_ops_after": 446, "num_nodes_after": 486},
        hoist_props={
            "boundary_cache_tensors_after": 4,
            "boundary_cache_tensors_before": 9,
            "boundary_dedupe_rule": "identical_constant_cut",
            "boundary_promoted_count": 3,
            "boundary_promotion_rule": "constant_cut_to_step_initializer",
            # MKT-1383 re-pin (measured): the factorised slot algebra
            # composes two layout ops in the hoisted step graph that the
            # Class-C barrier previously declined (straddling blocks now
            # compose), so hoisted_call_ops drops 203 -> 201 in both
            # engines; step_call_ops, flop ratio, boundary props and all
            # fidelity floors are unchanged.
            # MKT-1382 re-pin (measured): epilogue-aware pricing in the
            # hoist step-graph re-simplification returns hoisted_call_ops
            # to 203 (two layout ops the MKT-1383 composition admitted no
            # longer survive extraction there); step_call_ops 157, the
            # flop ratio, boundary props, rollout SQNR 143.194 dB and all
            # fidelity floors are unchanged.
            "hoisted_call_ops": 203,
            "num_steps": 4,
            "rollout_flop_reduction_ratio": 0.383194,
            "step_call_ops": 157,
        },
        hoist_sqnr_floor_db=90.0,
        precision_props={
            "scheme_multiset": {"fp16": 1, "int8_static_qdq": 25},
            # MKT-1376 re-pin (measured): per-island splices now reach the
            # blocks' Linear islands, and resynthesis regenerates those
            # modules under simplified_linear_* names (schemes unchanged:
            # 25 INT8 + the one FP16 time_mlp_out, now simplified_linear_1).
            "layer_schemes": {
                "fused_horizontal_linear_0": "int8_static_qdq",
                "fused_horizontal_linear_1": "int8_static_qdq",
                "fused_horizontal_linear_10": "int8_static_qdq",
                "fused_horizontal_linear_11": "int8_static_qdq",
                "fused_horizontal_linear_2": "int8_static_qdq",
                "fused_horizontal_linear_3": "int8_static_qdq",
                "fused_horizontal_linear_4": "int8_static_qdq",
                "fused_horizontal_linear_5": "int8_static_qdq",
                "fused_horizontal_linear_6": "int8_static_qdq",
                "fused_horizontal_linear_7": "int8_static_qdq",
                "fused_horizontal_linear_8": "int8_static_qdq",
                "fused_horizontal_linear_9": "int8_static_qdq",
                "simplified_linear_0": "int8_static_qdq",
                "simplified_linear_1": "fp16",
                "simplified_linear_10": "int8_static_qdq",
                "simplified_linear_3": "int8_static_qdq",
                "simplified_linear_6": "int8_static_qdq",
                "simplified_linear_7": "int8_static_qdq",
                "vision_tower.blocks.0.fc1": "int8_static_qdq",
                "vision_tower.blocks.0.fc2": "int8_static_qdq",
                "vision_tower.blocks.0.out_proj": "int8_static_qdq",
                "vision_tower.blocks.1.fc1": "int8_static_qdq",
                "vision_tower.blocks.1.fc2": "int8_static_qdq",
                "vision_tower.blocks.1.out_proj": "int8_static_qdq",
                "vision_tower_connector": "int8_static_qdq",
                "vision_tower.stem_conv": "int8_static_qdq",
            },
            "protected_schemes": {},
        },
    ),
    # ------------------------------------------------------------------
    # Family: optimization-target shapes
    # ------------------------------------------------------------------
    "optimization_slice_of_matmul": _manifest(
        "optimization_slice_of_matmul",
        "optimization_targets",
        rule_multiset={"algebraic_egraph:slice_matmul": 1},
        egraph_rule_multiset={"slice_matmul": 1},
        node_delta=-2,
        flops_delta=-114688.0,
        # MKT-1312: orphan top-level ``_parameters`` pruning removes the
        # superseded full weight ``w`` (64, 256) = 65536 B, previously counted
        # alongside its sliced projection: 8192.0 - 65536.0 = -57344.0.
        # Rules, node_delta and flops_delta unchanged.
        param_byte_delta=-57344.0,
        graph_props={"weight_shapes": [[32, 64]]},
    ),
    "optimization_wide_fanout": _manifest(
        "optimization_wide_fanout",
        "optimization_targets",
        rule_multiset={
            "algebraic_egraph:double_affine_branch_merge+add_const_assoc": 1
        },
        egraph_rule_multiset={
            "add_const_assoc": 1,
            "double_affine_branch_merge": 1,
        },
        node_delta=-12,
        flops_delta=-4352.0,
        param_byte_delta=-4352.0,
        # Single-payment/consolidation topology: the 5 baseline Linear call
        # sites (1 shared projection + 4 branches) must fuse into exactly 1.
        graph_props={"linear_call_nodes": 1, "baseline_linear_calls": 5},
    ),
    "optimization_smoothquant_outlier": _manifest(
        "optimization_smoothquant_outlier",
        "optimization_targets",
        rule_multiset={
            "horizontal_fusion:sibling_linear_fusion": 1,
            "outlier_smoothing:smoothquant_channel_migration": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={},
        # MKT-1345 re-pin (measured): under MKT-1338 QDQ-overhead pricing +
        # MKT-1339 INT8-static x150 distortion pricing every layer now plans
        # FP16 (fused_horizontal_linear_0/out/up): no QDQ nodes remain
        # (qlinear_gemm 2 -> 0, Q/DQ counts (6, 6) -> (0, 0)) and
        # param_byte_delta -9088.0 -> -7056.0. Measured fidelity 75.728 dB
        # FX / 66.798 dB ORT clears the unchanged 25.0 dB floors.
        fusion_audit={"qlinear_gemm": 0, "unfused_qdq_around_quantized": 0},
        qdq_counts=(0, 0),
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=-7056.0,
        sqnr_floor_db=25.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=25.0,
        ort_cosine_floor=0.999,
    ),
    # ------------------------------------------------------------------
    # Family: MKT-228 corpus wave 1
    # ------------------------------------------------------------------
    "egraph_slice_prune_1x1_conv": _manifest(
        "egraph_slice_prune_1x1_conv",
        "optimization_targets",
        rule_multiset={"algebraic_egraph:slice_matmul": 1},
        egraph_rule_multiset={"slice_matmul": 1},
        saturation_rule_multiset={
            "conv2d_1x1_bias_to_matmul": 1,
            # MKT-1383: the factorised slot algebra now composes the canonical
            # permute this entry's head-split-style layout previously declined
            # on (straddling blocks); node_delta, flops and fidelity unchanged.
            "layout_canonical_permute": 1,
            "layout_canonical_reshape": 1,
            "layout_canonical_transpose": 1,
            "slice_matmul": 1,
        },
        node_delta=-3,
        flops_delta=-114688.0,
        # MKT-1312: orphan top-level ``_parameters`` pruning removes the
        # superseded ``w`` (64, 256) = 65536 B and ``wy`` (64, 128) = 32768 B,
        # previously counted alongside their projections:
        # 40960.0 - 98304.0 = -57344.0. Rules, node_delta, flops unchanged.
        param_byte_delta=-57344.0,
        graph_props={"matmul_output_slices": 1},
        lift_skips={
            "unknown_shape_slice_matmul": (
                "static_slice_bounds refuses non-integer extents: the "
                "declared-dynamic input's selection cannot be normalised to "
                "static bounds, so the lifter keeps it opaque and slice_matmul "
                "must never fire on it (the static slice's weight selection "
                "constant-folds into the pruned weight instead)"
            ),
        },
        dynamic_props={
            "dim_bounds": {"sliced_batch": [1, 4, 8]},
            "artifact_input_dims": {
                "img": [2, 4, 6, 5],
                "x": [4, 64],
                "y": ["sliced_batch", 64],
            },
            # MKT-240: +3600.0 at every point -- the retained functional
            # conv2d reprices from the output-element default (240.0
            # measured in situ pre-fix) to real MACs (3840.0). The
            # flops_delta above is unchanged (-114688.0) because the
            # before graph carries the same conv and reprices identically
            # (196856.0 -> 200456.0 at typical).
            "flops_at_points": {
                "sliced_batch=min": 36616.0,
                "sliced_batch=typical": 85768.0,
                "sliced_batch=max": 151304.0,
            },
            "sweep_output_shapes": {
                # The sweep pins the output that tracks the declared axis:
                # the second output is the declared-dynamic input's slice
                # branch (kept (B, 16)); the first output's shape is constant.
                "sliced_batch=min": [1, 16],
                "sliced_batch=typical": [4, 16],
                "sliced_batch=max": [8, 16],
            },
        },
    ),
    "egraph_layout_dense_chain": _manifest(
        "egraph_layout_dense_chain",
        "optimization_targets",
        # Linearity made observable: 2 transpose canonicalisations per unit
        # across chains of 3 + 8 + 16 units (54), one reshape pair per fourth
        # unit (7 sites -> 14), and the shipped slot-algebra rewrites.
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed cluster merges into one joint event (7 standalone
        # events -> 1); node/flop deltas unchanged.
        rule_multiset={
            "algebraic_egraph:layout_canonical_transpose+layout_pushdown_transpose_add+layout_pushdown_permute_relu+layout_pushdown_permute_gelu+layout_pushdown_permute_silu": 1,
            "canonicalize:reshape_to_function": 14,
            "canonicalize:transpose_to_function": 54,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_transpose": 1,
            "layout_pushdown_permute_gelu": 1,
            "layout_pushdown_permute_relu": 1,
            "layout_pushdown_permute_silu": 1,
            "layout_pushdown_transpose_add": 1,
        },
        node_delta=-56,
        flops_delta=-512.0,
        param_byte_delta=-864.0,
    ),
    "template_24block_vit": _manifest(
        "template_24block_vit",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 24,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:transpose_to_function": 1,
            "structural_attention:mha_to_fast_sdpa": 24,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=-48,
        flops_delta=0.0,
        # MKT-1312 measured on current main: -3072.0 (unchanged). The
        # zero-valued ``pos`` (1, 4, 16) stays referenced here (adds retained
        # post-MKT-1306), so orphan pruning does not fire for this entry;
        # the -3328.0 measured on the pre-D5 base no longer applies.
        param_byte_delta=-3072.0,
        template_props={
            "templates": 1,
            "instances": 24,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "shared_qkv_deep_dag": _manifest(
        "shared_qkv_deep_dag",
        "mixer_concat",
        rule_multiset={
            "canonicalize:chunk_to_split": 1,
            "canonicalize:transpose_to_function": 8,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={},
        node_delta=-7,
        flops_delta=0.0,
        param_byte_delta=0.0,
        # Single payment across the 8-site deep DAG: one QKV projection call
        # survives, and the extractor proved the island optimal at expansion 1
        # (Rust-engine provenance, deterministic — never a timing pin).
        graph_props={
            "qkv_projection_calls": 1,
            "linear_call_nodes": 10,
            "baseline_linear_calls": 10,
        },
        extract_props={
            "modes": ["exact", "exact"],
            "exact": [True, True],
            "expansions": [1, 1],
        },
    ),
    "diffusion_hoist_k8": _manifest(
        "diffusion_hoist_k8",
        "robotics",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 1,
            "algebraic_egraph:affine_matmul_collapse+layout_canonical_reshape"
            "+layout_canonical_flatten+layout_canonical_unsqueeze+matmul_assoc_left": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:flatten_to_function": 1,
        },
        egraph_rule_multiset={
            "add_const_assoc": 1,
            "affine_matmul_collapse": 1,
            "layout_canonical_flatten": 1,
            "layout_canonical_reshape": 1,
            "layout_canonical_unsqueeze": 1,
            "matmul_assoc_left": 1,
        },
        node_delta=-3,
        # MKT-236: one spliced narrow no longer charges output-element FLOPs.
        flops_delta=-24576.0,
        param_byte_delta=-4480.0,
        hoist_props={
            "num_steps": 8,
            "hoisted_call_ops": 5,
            "step_call_ops": 14,
            # MKT-236: spliced narrows no longer charge FLOPs, so the
            # unhoisted per-step total drops and the reduction ratio rises.
            "rollout_flop_reduction_ratio": 0.838104,
        },
        precision_props={
            # MKT-1345 re-pin (measured): under MKT-1338 QDQ-overhead
            # pricing + MKT-1339 INT8-static x150 distortion pricing,
            # denoise_step_film and simplified_linear_2 leave INT8 for FP16
            # (scene_encoder.conv + simplified_linear{,_1} stay INT8):
            # scheme multiset {fp16: 1, int8_static_qdq: 5} ->
            # {fp16: 3, int8_static_qdq: 3}. The protected action head stays
            # FP16. Measured fidelity 135.722 dB FX / 139.215 dB ORT and
            # 159.279 dB rollout clear the unchanged 60.0 dB floors.
            "scheme_multiset": {"fp16": 3, "int8_static_qdq": 3},
            "layer_schemes": {
                "denoise_step_action_head": "fp16",
                "denoise_step_film": "fp16",
                "scene_encoder.conv": "int8_static_qdq",
                "simplified_linear": "int8_static_qdq",
                "simplified_linear_1": "int8_static_qdq",
                "simplified_linear_2": "fp16",
            },
            "protected_schemes": {"denoise_step_action_head": "fp16"},
        },
        hoist_sqnr_floor_db=60.0,
    ),
    "dynamic_shapes_mlp_vit": _manifest(
        "dynamic_shapes_mlp_vit",
        "optimization_targets",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 2,
            "structural_attention:mha_to_fast_sdpa": 2,
        },
        egraph_rule_multiset={},
        node_delta=-4,
        flops_delta=0.0,
        param_byte_delta=-256.0,
        dynamic_props={
            "dim_bounds": {"batch": [1, 4, 8], "seq": [4, 8, 16]},
            "artifact_input_dims": {
                "tokens": ["batch", "seq", 16],
                "x": ["batch", 16],
            },
            "flops_at_points": {
                "batch=min,seq=min": 38456.0,
                "batch=min,seq=typical": 79480.0,
                "batch=min,seq=max": 173816.0,
                "batch=typical,seq=min": 153824.0,
                "batch=typical,seq=typical": 317920.0,
                "batch=typical,seq=max": 695264.0,
                "batch=max,seq=min": 307648.0,
                "batch=max,seq=typical": 635840.0,
                "batch=max,seq=max": 1390528.0,
            },
            "sweep_output_shapes": {
                "batch=min,seq=min": [1, 4],
                "batch=min,seq=typical": [1, 4],
                "batch=min,seq=max": [1, 4],
                "batch=typical,seq=min": [4, 4],
                "batch=typical,seq=typical": [4, 4],
                "batch=typical,seq=max": [4, 4],
                "batch=max,seq=min": [8, 4],
                "batch=max,seq=typical": [8, 4],
                "batch=max,seq=max": [8, 4],
            },
        },
    ),
    "mixed_precision_knapsack_stress": _manifest(
        "mixed_precision_knapsack_stress",
        "optimization_targets",
        rule_multiset={
            "outlier_smoothing:smoothquant_channel_migration": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={},
        # MKT-1345 re-pin (measured): under MKT-1338 QDQ-overhead pricing +
        # MKT-1339 INT8-static x150 distortion pricing, dec.1 and enc.7/8/9
        # leave INT8 for FP16: qlinear_gemm 11 -> 7, Q/DQ pairs 33 -> 21,
        # param_byte_delta -43584.0 -> -40000.0. Measured fidelity 71.354 dB
        # FX / 72.688 dB ORT clears the unchanged 30.0 dB floors.
        fusion_audit={"qlinear_gemm": 7, "unfused_qdq_around_quantized": 0},
        qdq_counts=(21, 21),
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-40000.0,
        sqnr_floor_db=30.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=30.0,
        ort_cosine_floor=0.999,
        precision_props={
            "scheme_multiset": {"fp16": 10, "int8_static_qdq": 7},
            "layer_schemes": {
                "action_head": "fp16",
                "dec.0": "fp16",
                "dec.1": "fp16",
                "enc.0": "int8_static_qdq",
                "enc.1": "int8_static_qdq",
                "enc.10": "fp16",
                "enc.11": "fp16",
                "enc.2": "int8_static_qdq",
                "enc.3": "int8_static_qdq",
                "enc.4": "int8_static_qdq",
                "enc.5": "int8_static_qdq",
                "enc.6": "int8_static_qdq",
                "enc.7": "fp16",
                "enc.8": "fp16",
                "enc.9": "fp16",
                "mid": "fp16",
                "pose_head": "fp16",
            },
            "protected_schemes": {"action_head": "fp16", "pose_head": "fp16"},
        },
    ),
    "precision_lock_sibling_fusion": _manifest(
        "precision_lock_sibling_fusion",
        "optimization_targets",
        # MKT-230: the model's ONLY sibling group is the protected head pair
        # (action_head + pose_head on one shared input). The horizontal fusion
        # must refuse it — pre-fix it merged the heads into
        # fused_horizontal_linear_0 and this pin measured a
        # ``horizontal_fusion:sibling_linear_fusion`` fire — so an empty rule
        # multiset is the structural refusal witness.
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        precision_props={
            # INT8 re-planning of the same seeded model: both sibling heads
            # keep their own protected names in FP16. Pre-fix the same re-plan
            # assigned fused_horizontal_linear_0=int8_static_qdq and dropped
            # both heads from the map entirely.
            "scheme_multiset": {"fp16": 4},
            "layer_schemes": {
                "action_head": "fp16",
                "enc": "fp16",
                "mid": "fp16",
                "pose_head": "fp16",
            },
            "protected_schemes": {"action_head": "fp16", "pose_head": "fp16"},
        },
    ),
    "gptq_lowrank_mlp": _manifest(
        "gptq_lowrank_mlp",
        "optimization_targets",
        rule_multiset={
            "quantization:gptq_hessian_compensation": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
            "structural_weights:linear_low_rank_svd": 1,
        },
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=-11776.0,
        param_byte_delta=-4544.0,
        sqnr_floor_db=50.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=50.0,
        ort_cosine_floor=0.999,
        gptq_props={
            "events": 1,
            "layers_compensated": 1,
            "sqnr_gain_db": 8.801,
        },
        # Measured GPTQ-vs-RTN whole-model gain 8.801 dB on the pinned
        # session; pinned as a floor with ~2.8 dB of measurement slack.
        gptq_sqnr_gain_floor_db=6.0,
        precision_props={
            "scheme_multiset": {"int8_weight_only": 1},
            "layer_schemes": {"fc1": "int8_weight_only"},
        },
    ),
    # -----------------------------------------------------------------------
    # Wave 1 of 101 named architectures & patterns
    # -----------------------------------------------------------------------
    "arch01_repvgg_block": _manifest(
        "arch01_repvgg_block",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 4,
            "affine_folding:parallel_conv2d_collapse": 4,
        },
        egraph_rule_multiset={},
        node_delta=-12,
        flops_delta=-401408.0,
        param_byte_delta=-2688.0,
    ),
    "arch02_shufflenetv2": _manifest(
        "arch02_shufflenetv2",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 3,
            "algebraic_egraph:layout_canonical_transpose": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:contiguous_to_function": 1,
            "canonicalize:transpose_to_function": 1,
            "canonicalize:view_to_reshape": 2,
        },
        egraph_rule_multiset={"layout_canonical_transpose": 1},
        node_delta=-4,
        flops_delta=-7680.0,
        param_byte_delta=-96.0,
    ),
    "arch03_swin_window": _manifest(
        "arch03_swin_window",
        "attention",
        rule_multiset={
            "algebraic_egraph:layout_canonical_permute+layout_canonical_transpose": 1,
            "canonicalize:permute_to_function": 3,
            "canonicalize:reshape_to_function": 4,
            "canonicalize:transpose_to_function": 2,
            "canonicalize:view_to_reshape": 2,
            "cleanup:identity_and_cse": 1,
            "constant_folding:compile_time_const_eval": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_permute": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=-4,
        flops_delta=0.0,
        param_byte_delta=-4096.0,
    ),
    "arch04_dinov2_layerscale": _manifest(
        "arch04_dinov2_layerscale",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 1,
            "affine_folding:per_channel_scale_fold": 1,
        },
        egraph_rule_multiset={},
        node_delta=-2,
        flops_delta=-256.0,
        param_byte_delta=-384.0,
    ),
    "arch05_eva02_swiglu": _manifest(
        "arch05_eva02_swiglu",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 3,
            "algebraic_egraph:layout_canonical_transpose": 1,
            "canonicalize:reshape_to_function": 1,
            "canonicalize:transpose_to_function": 4,
            "canonicalize:view_to_reshape": 3,
            "cleanup:identity_and_cse": 1,
            "horizontal_fusion:sibling_linear_fusion": 2,
        },
        egraph_rule_multiset={"layout_canonical_transpose": 1},
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=-896.0,
    ),
    "arch06_yolov8_c2f_sppf": _manifest(
        "arch06_yolov8_c2f_sppf",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 4,
            "canonicalize:chunk_to_split": 1,
        },
        egraph_rule_multiset={},
        node_delta=-4,
        flops_delta=-71680.0,
        param_byte_delta=-224.0,
    ),
    "arch07_dit_adaln_zero": _manifest(
        "arch07_dit_adaln_zero",
        "robotics",
        rule_multiset={
            "algebraic_egraph:layout_canonical_permute": 1,
            "algebraic_egraph:layout_canonical_transpose": 1,
            "algebraic_egraph:layout_canonical_unsqueeze": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:permute_to_function": 1,
            "canonicalize:reshape_to_function": 2,
            "canonicalize:transpose_to_function": 1,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_permute": 1,
            "layout_canonical_transpose": 1,
            "layout_canonical_unsqueeze": 1,
        },
        node_delta=-6,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch08_qwen25_gqa_bias": _manifest(
        "arch08_qwen25_gqa_bias",
        "attention",
        rule_multiset={
            "affine_folding:rmsnorm_affine_absorption": 1,
            "algebraic_egraph:layout_canonical_transpose": 1,
            "canonicalize:reshape_to_function": 1,
            "canonicalize:transpose_to_function": 4,
            "canonicalize:view_to_reshape": 3,
            "horizontal_fusion:sibling_linear_fusion": 1,
        },
        egraph_rule_multiset={"layout_canonical_transpose": 1},
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=-128.0,
    ),
    "arch09_gemma2_rmsnorm_softcap": _manifest(
        "arch09_gemma2_rmsnorm_softcap",
        "attention",
        rule_multiset={
            "affine_folding:rmsnorm_affine_absorption": 1,
            "algebraic_egraph:div_const_to_mul_recip": 1,
        },
        egraph_rule_multiset={"div_const_to_mul_recip": 1},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-128.0,
    ),
    "arch10_cond_early_exit": _manifest(
        "arch10_cond_early_exit",
        "optimization_targets",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
}
