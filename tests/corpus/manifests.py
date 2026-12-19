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
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
        },
        fusion_audit={"qlinear_conv": 5, "unfused_qdq_around_quantized": 0},
        qdq_counts=(15, 15),
        node_delta=-3,
        flops_delta=-229376.0,
        param_byte_delta=-28752.0,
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
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_flatten+layout_canonical_unsqueeze+conv2d_1x1_to_matmul+conv_bn_fold+film_linear_bias_offset_fold+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_flatten': 2,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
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
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
        },
    ),
    "vision_vgg_like": _manifest(
        "vision_vgg_like",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold+horizontal_conv2d_bias_fuse+horizontal_fusion': 4,
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 4,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv2d_bias_fuse': 4,
            'layout_canonical_flatten': 1,
        },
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
            'algebraic_egraph:conv_transpose_bn_fold+conv_bn_fold+horizontal_conv2d_bias_fuse+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        node_delta=-1,
        flops_delta=-204800.0,
        param_byte_delta=-2528.0,
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'conv_transpose_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv2d_bias_fuse': 1,
            'layout_canonical_flatten': 1,
        },
    ),
    # ------------------------------------------------------------------
    # Family: ViT / attention stacks
    # ------------------------------------------------------------------
    "attention_vit_mha_stack": _manifest(
        "attention_vit_mha_stack",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=-1,
        flops_delta=-4096.0,
        # MKT-1312 measured on current main: -768.0 (unchanged). The
        # zero-valued ``pos`` (1, 16, 32) stays referenced here (its adds are
        # retained post-MKT-1306), so orphan-parameter pruning does not fire
        # for this entry; the -2816.0 measured on the pre-D5 base no longer
        # applies. node_delta/flops_delta are the current-main values.
        param_byte_delta=-256.0,
        template_props={
            'templates': 1,
            'instances': 3,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 3,
        },
    ),
    "attention_bert_manual_mha": _manifest(
        "attention_bert_manual_mha",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layernorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_transpose': 2,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 3,
            'layernorm_affine_absorption': 1,
            'layout_canonical_transpose': 2,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        # MKT-240: node_delta 2 -> 6 (+2 per block). Rule multisets,
        # flops_delta (133120.0), param bytes and template stats are
        # unchanged; the layout-canonical merge extraction now emits
        # permute+reshape steps alongside transpose+flatten (measured
        # after-graph report mem 513070.4 -> 515528.0 B) because at the
        # unified 0.15 view rate the layout steps tie the raw
        # transpose+flatten chain they previously lost to at 0.2/tiebreak.
        node_delta=-2,
        flops_delta=-4096.0,
        param_byte_delta=-256.0,
        template_props={
            'templates': 1,
            'instances': 2,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 2,
        },
    ),
    "attention_gpt_causal_sdpa": _manifest(
        "attention_gpt_causal_sdpa",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
        },
        node_delta=-18,
        flops_delta=0.0,
        param_byte_delta=0.0,
        template_props={
            'templates': 1,
            'instances': 2,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 2,
        },
    ),
    "attention_einsum_variant": _manifest(
        "attention_einsum_variant",
        "attention",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the mixed cluster merges into the single joint event.
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_permute+layout_canonical_transpose': 1,
            'algebraic_egraph:layout_canonical_transpose': 1,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_transpose': 2,
        },
        node_delta=-4,
        flops_delta=0.0,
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
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layout_canonical_transpose': 2,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_transpose': 2,
        },
        node_delta=-2,
        flops_delta=0.0,
        mem_byte_delta=-614.4,
        param_byte_delta=0.0,
    ),
    "rotation_outlier_vit": _manifest(
        "rotation_outlier_vit",
        "attention",
        rule_multiset={
            'horizontal_fusion:sibling_linear_fusion': 3,
            'outlier_smoothing:residual_stream_rotation': 1,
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
            'horizontal_fusion:sibling_linear_fusion': 3,
            'outlier_smoothing:residual_stream_rotation': 1,
        },
        egraph_rule_multiset={},
        # 6 inserted FWHT call_modules against pipeline eliminations; the FLOP
        # delta is exactly 6 ops x 32 tokens x 32 x log2(32) = 30720 adds: the
        # ticket's O(D log D) kernel cost, visible on the artifact.
        node_delta=3,
        flops_delta=30720.0,
        param_byte_delta=-896.0,
        rotation_props={
            'components': [
                {
                    'components_matched': 1,
                    'streams_conjugated': 1,
                    'layernorm_fusions': 0,
                    'fused_linears': 19,
                    'skips': 0,
                    'inserted_fwht': 6,
                    'sqnr_gain_db': 7.013441842276279,
                },
            ],
            'skips': [],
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
            'algebraic_egraph:conv_bn_fold+horizontal_conv1d_bias_fuse+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        node_delta=2,
        flops_delta=-129024.0,
        param_byte_delta=-2112.0,
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv1d_bias_fuse': 1,
            'layout_canonical_flatten': 1,
        },
    ),
    "sequence_tcn_temporal": _manifest(
        "sequence_tcn_temporal",
        "sequence_1d",
        rule_multiset={
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        node_delta=6,
        flops_delta=-72192.0,
        param_byte_delta=-2400.0,
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
        },
    ),
    # ------------------------------------------------------------------
    # Family: MLP-Mixer / concat-matmul / shared-QKV DAG
    # ------------------------------------------------------------------
    "mixer_mlp_tokens_channels": _manifest(
        "mixer_mlp_tokens_channels",
        "mixer_concat",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        template_props={
            'templates': 1,
            'instances': 2,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 2,
        },
    ),
    "mixer_concat_matmul_horizontal": _manifest(
        "mixer_concat_matmul_horizontal",
        "mixer_concat",
        rule_multiset={
            'algebraic_egraph:matmul_concat_fuse+matmul_assoc_right+matmul_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'matmul_assoc_right': 1,
            'matmul_concat_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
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
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 2,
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
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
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
        node_delta=-11,
        # MKT-1335: the two additional batched stages each insert a
        # (6, 8, 16, 16) ``cat`` the cost model prices per element
        # (2 x 12288 = 24576), moving the delta from -12240 to +12336;
        # the conv/BN fusion savings underneath are unchanged.
        flops_delta=0.0,
        # MKT-1312: the 3 conv-BN fused weights/biases are now registered as
        # Parameters (were buffers, uncounted by parameter accounting):
        # 3 x (864.0 + 32.0) = +2688.0, so -2880.0 + 2688.0 = -192.0.
        # Rules, node_delta and flops_delta unchanged.
        param_byte_delta=0.0,
        # MKT-1335: with relu/adaptive_avg_pool2d zipper-batched, the
        # three stems no longer survive as identical template instances
        # for the block-template matcher to detect.
        template_props={
            'templates': 1,
            'instances': 3,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 0,
            'fallback_instances': 0,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
        },
    ),
    "robotics_multicam_dit": _manifest(
        "robotics_multicam_dit",
        "robotics",
        # MKT-1388 re-pin (measured on combined epilogue-aware code):
        # the joint event also names layout_canonical_unsqueeze (fired
        # only in the merged saturation); all deltas unchanged.
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+conv_bn_fold+film_linear_bias_offset_fold+horizontal_conv2d_bias_fuse+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_unsqueeze+film_linear_bias_offset_fold': 3,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        # MKT-256 re-pin (measured): multistream now batches downstream
        # transpose + scene_proj across the 3 cameras (node_delta -12 -> -18,
        # flops_delta -153600 -> -165888).
        node_delta=-6,
        flops_delta=-184320.0,
        param_byte_delta=48768.0,
        template_props={
            'templates': 1,
            'instances': 2,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 2,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 6,
            'horizontal_conv2d_bias_fuse': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 3,
        },
    ),
    "robotics_grid_sample_streams": _manifest(
        "robotics_grid_sample_streams",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_flatten+film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
        },
    ),
    "robotics_diffusion_hoist": _manifest(
        "robotics_diffusion_hoist",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold+horizontal_conv2d_bias_fuse+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_flatten+layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv2d_bias_fuse': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=-1,
        flops_delta=-40960.0,
        param_byte_delta=-128.0,
        hoist_props={
            'num_steps': 4,
            'hoisted_call_ops': 5,
            'step_call_ops': 15,
            'rollout_flop_reduction_ratio': 0.764826,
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
        # MKT-256 re-pin (measured): multistream now batches the 3-camera
        # vision tower stages (adding layernorm_affine_absorption: 1, reducing
        # sibling_linear_fusion 12 -> 10, node_delta -45 -> -52).
        rule_multiset={
            'algebraic_egraph:layernorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 3,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+layernorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+horizontal_fusion': 2,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+layout_canonical_unsqueeze+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+horizontal_fusion': 1,
            'cleanup:identity_and_cse': 1,
            'horizontal_fusion:sibling_linear_fusion': 3,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 3,
            'film_linear_bias_offset_fold': 6,
            'horizontal_conv2d_bias_fuse': 3,
            'layernorm_affine_absorption': 5,
            'layout_canonical_flatten': 3,
            'layout_canonical_transpose': 3,
            'layout_canonical_unsqueeze': 1,
            'matmul_bias_horizontal_fuse': 6,
            'matmul_horizontal_fuse': 6,
            'sdpa_to_decomposed_attn': 2,
            'slice_matmul': 6,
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
            'conv_bn_fold': 2,
            'film_linear_bias_offset_fold': 25,
            'horizontal_conv2d_bias_fuse': 2,
            'layout_canonical_flatten': 4,
            'layout_canonical_transpose': 14,
            'layout_canonical_unsqueeze': 4,
            'matmul_bias_horizontal_fuse': 2,
            'matmul_horizontal_fuse': 2,
            'sdpa_to_decomposed_attn': 2,
            'slice_matmul': 2,
        },
        node_delta=-1,
        flops_delta=-46422.0,
        mem_byte_delta=-139504.0,
        param_byte_delta=42240.0,
        sqnr_floor_db=90.0,
        cosine_floor=0.99999,
        ort_sqnr_floor_db=90.0,
        ort_cosine_floor=0.99999,
        template_props={
            'templates': 2,
            'instances': 8,
            'saturated_templates': 2,
            'instantiated_instances': 0,
            'fallback_templates': 2,
            'fallback_instances': 8,
        },
        graph_props={
            'num_call_ops_after': 488,
            'num_nodes_after': 530,
        },
        hoist_props={
            'boundary_cache_tensors_after': 4,
            'boundary_cache_tensors_before': 9,
            'boundary_dedupe_rule': 'identical_constant_cut',
            'boundary_promoted_count': 3,
            'boundary_promotion_rule': 'constant_cut_to_step_initializer',
            'hoisted_call_ops': 215,
            'num_steps': 4,
            'rollout_flop_reduction_ratio': 0.432027,
            'step_call_ops': 184,
        },
        hoist_sqnr_floor_db=90.0,
        precision_props={
            'scheme_multiset': {
                'fp16': 1,
                'int8_static_qdq': 41,
            },
            'layer_schemes': {
                'fused_horizontal_linear_0': 'int8_static_qdq',
                'fused_horizontal_linear_1': 'int8_static_qdq',
                'fused_horizontal_linear_2': 'int8_static_qdq',
                'simplified_conv2d': 'int8_static_qdq',
                'simplified_conv2d_0': 'int8_static_qdq',
                'simplified_conv2d_1': 'int8_static_qdq',
                'simplified_linear': 'int8_static_qdq',
                'simplified_linear_1': 'int8_static_qdq',
                'simplified_linear_10': 'int8_static_qdq',
                'simplified_linear_11': 'int8_static_qdq',
                'simplified_linear_12': 'int8_static_qdq',
                'simplified_linear_13': 'int8_static_qdq',
                'simplified_linear_14': 'int8_static_qdq',
                'simplified_linear_15': 'int8_static_qdq',
                'simplified_linear_16': 'int8_static_qdq',
                'simplified_linear_17': 'int8_static_qdq',
                'simplified_linear_18': 'int8_static_qdq',
                'simplified_linear_19': 'int8_static_qdq',
                'simplified_linear_2': 'fp16',
                'simplified_linear_20': 'int8_static_qdq',
                'simplified_linear_21': 'int8_static_qdq',
                'simplified_linear_22': 'int8_static_qdq',
                'simplified_linear_23': 'int8_static_qdq',
                'simplified_linear_24': 'int8_static_qdq',
                'simplified_linear_25': 'int8_static_qdq',
                'simplified_linear_26': 'int8_static_qdq',
                'simplified_linear_27': 'int8_static_qdq',
                'simplified_linear_28': 'int8_static_qdq',
                'simplified_linear_4': 'int8_static_qdq',
                'simplified_linear_5': 'int8_static_qdq',
                'simplified_linear_6': 'int8_static_qdq',
                'simplified_linear_7': 'int8_static_qdq',
                'simplified_linear_8': 'int8_static_qdq',
                'simplified_linear_9': 'int8_static_qdq',
                'vision_tower.blocks.0.fc1': 'int8_static_qdq',
                'vision_tower.blocks.0.fc2': 'int8_static_qdq',
                'vision_tower.blocks.0.out_proj': 'int8_static_qdq',
                'vision_tower.blocks.1.fc1': 'int8_static_qdq',
                'vision_tower.blocks.1.fc2': 'int8_static_qdq',
                'vision_tower.blocks.1.out_proj': 'int8_static_qdq',
                'vision_tower_connector': 'int8_static_qdq',
                'vision_tower_connector_0': 'int8_static_qdq',
            },
            'protected_schemes': {},
        },
    ),
    # ------------------------------------------------------------------
    # Family: optimization-target shapes
    # ------------------------------------------------------------------
    "optimization_slice_of_matmul": _manifest(
        "optimization_slice_of_matmul",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:slice_matmul+matmul_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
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
            'algebraic_egraph:double_affine_branch_merge+add_const_assoc+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'add_const_assoc': 1,
            'double_affine_branch_merge': 1,
            'film_linear_bias_offset_fold': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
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
            'horizontal_fusion:sibling_linear_fusion': 1,
            'outlier_smoothing:smoothquant_channel_migration': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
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
        rule_multiset={
            'algebraic_egraph:slice_matmul+matmul_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        saturation_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-5,
        flops_delta=-114680.0,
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
            'dim_bounds': {
                'sliced_batch': [1, 4, 8],
            },
            'artifact_input_dims': {
                'x': [4, 64],
                'y': ['sliced_batch', 64],
                'img': [2, 4, 6, 5],
            },
            'flops_at_points': {
                'sliced_batch=min': 36624.0,
                'sliced_batch=typical': 85776.0,
                'sliced_batch=max': 151312.0,
            },
            'sweep_output_shapes': {
                'sliced_batch=min': [1, 16],
                'sliced_batch=typical': [4, 16],
                'sliced_batch=max': [8, 16],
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
            'algebraic_egraph:layout_canonical_transpose+layout_pushdown_transpose_add+layout_pushdown_permute_relu+layout_pushdown_permute_gelu+layout_pushdown_permute_silu': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'layout_pushdown_permute_gelu': 1,
            'layout_pushdown_permute_relu': 1,
            'layout_pushdown_permute_silu': 1,
            'layout_pushdown_transpose_add': 1,
        },
        node_delta=-56,
        flops_delta=-512.0,
        param_byte_delta=-864.0,
    ),
    "template_24block_vit": _manifest(
        "template_24block_vit",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=-22,
        flops_delta=-512.0,
        # MKT-1312 measured on current main: -3072.0 (unchanged). The
        # zero-valued ``pos`` (1, 4, 16) stays referenced here (adds retained
        # post-MKT-1306), so orphan pruning does not fire for this entry;
        # the -3328.0 measured on the pre-D5 base no longer applies.
        param_byte_delta=-128.0,
        template_props={
            'templates': 1,
            'instances': 24,
            'saturated_templates': 1,
            'instantiated_instances': 0,
            'fallback_templates': 1,
            'fallback_instances': 24,
        },
    ),
    "shared_qkv_deep_dag": _manifest(
        "shared_qkv_deep_dag",
        "mixer_concat",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
        },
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
            'algebraic_egraph:conv_bn_fold+horizontal_conv2d_bias_fuse+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_flatten+layout_canonical_unsqueeze+affine_matmul_collapse+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'add_const_assoc': 1,
            'affine_matmul_collapse': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv2d_bias_fuse': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_unsqueeze': 1,
            'matmul_assoc_left': 1,
            'matmul_assoc_right': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-2,
        # MKT-236: one spliced narrow no longer charges output-element FLOPs.
        flops_delta=-24576.0,
        param_byte_delta=-4480.0,
        hoist_props={
            'num_steps': 8,
            'hoisted_call_ops': 5,
            'step_call_ops': 15,
            'rollout_flop_reduction_ratio': 0.838104,
        },
        precision_props={
            'scheme_multiset': {
                'fp16': 3,
                'int8_static_qdq': 3,
            },
            'layer_schemes': {
                'denoise_step_action_head': 'fp16',
                'denoise_step_film': 'fp16',
                'simplified_conv2d': 'int8_static_qdq',
                'simplified_linear': 'int8_static_qdq',
                'simplified_linear_1': 'int8_static_qdq',
                'simplified_linear_2': 'fp16',
            },
            'protected_schemes': {
                'denoise_step_action_head': 'fp16',
            },
        },
        hoist_sqnr_floor_db=60.0,
    ),
    "dynamic_shapes_mlp_vit": _manifest(
        "dynamic_shapes_mlp_vit",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=-2048.0,
        param_byte_delta=-128.0,
        dynamic_props={
            'dim_bounds': {
                'batch': [1, 4, 8],
                'seq': [4, 8, 16],
            },
            'artifact_input_dims': {
                'x': ['batch', 16],
                'tokens': ['batch', 'seq', 16],
            },
            'flops_at_points': {
                'batch=min,seq=min': 38200.0,
                'batch=min,seq=typical': 78968.0,
                'batch=min,seq=max': 172792.0,
                'batch=typical,seq=min': 152800.0,
                'batch=typical,seq=typical': 315872.0,
                'batch=typical,seq=max': 691168.0,
                'batch=max,seq=min': 305600.0,
                'batch=max,seq=typical': 631744.0,
                'batch=max,seq=max': 1382336.0,
            },
            'sweep_output_shapes': {
                'batch=min,seq=min': [1, 4],
                'batch=min,seq=typical': [1, 4],
                'batch=min,seq=max': [1, 4],
                'batch=typical,seq=min': [4, 4],
                'batch=typical,seq=typical': [4, 4],
                'batch=typical,seq=max': [4, 4],
                'batch=max,seq=min': [8, 4],
                'batch=max,seq=typical': [8, 4],
                'batch=max,seq=max': [8, 4],
            },
        },
    ),
    "mixed_precision_knapsack_stress": _manifest(
        "mixed_precision_knapsack_stress",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'outlier_smoothing:smoothquant_channel_migration': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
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
                "simplified_linear": "int8_static_qdq",
                "simplified_linear_0": "int8_static_qdq",
                "simplified_linear_1": "int8_static_qdq",
                "simplified_linear_2": "int8_static_qdq",
                "simplified_linear_3": "int8_static_qdq",
                "simplified_linear_4": "int8_static_qdq",
                "simplified_linear_5": "int8_static_qdq",
                "simplified_linear_6": "fp16",
                "simplified_linear_7": "fp16",
                "simplified_linear_8": "fp16",
                "simplified_linear_9": "fp16",
                "simplified_linear_10": "fp16",
                "simplified_linear_11": "fp16",
                "simplified_linear_12": "fp16",
                "simplified_linear_13": "fp16",
                "action_head": "fp16",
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
        rule_multiset={
            'algebraic_egraph:matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
        precision_props={
            'scheme_multiset': {
                'fp16': 3,
            },
            'layer_schemes': {
                'simplified_linear': 'fp16',
                'simplified_linear_0': 'fp16',
                'simplified_linear_1': 'fp16',
            },
            'protected_schemes': {},
        },
    ),
    "gptq_lowrank_mlp": _manifest(
        "gptq_lowrank_mlp",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'quantization:gptq_hessian_compensation': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
            'structural_weights:linear_low_rank_svd': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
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
            "layer_schemes": {"simplified_linear_0": "int8_weight_only"},
        },
    ),
    # -----------------------------------------------------------------------
    # Wave 1 of 101 named architectures & patterns
    # -----------------------------------------------------------------------
    "arch01_repvgg_block": _manifest(
        "arch01_repvgg_block",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+layout_pushdown_reshape_relu+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'layout_pushdown_reshape_relu': 1,
            'layout_pushdown_transpose_relu': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=4,
        flops_delta=-114688.0,
        param_byte_delta=-512.0,
    ),
    "arch02_shufflenetv2": _manifest(
        "arch02_shufflenetv2",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-3,
        flops_delta=-7680.0,
        param_byte_delta=-96.0,
    ),
    "arch03_swin_window": _manifest(
        "arch03_swin_window",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_permute+layout_canonical_transpose+layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=-2,
        flops_delta=-8192.0,
        param_byte_delta=-4352.0,
    ),
    "arch04_dinov2_layerscale": _manifest(
        "arch04_dinov2_layerscale",
        "attention",
        rule_multiset={
            'algebraic_egraph:layernorm_affine_absorption+per_channel_scale_linear_fold+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layernorm_affine_absorption': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'per_channel_scale_linear_fold': 1,
            'slice_matmul': 1,
        },
        node_delta=0,
        flops_delta=-1280.0,
        param_byte_delta=-384.0,
    ),
    "arch05_eva02_swiglu": _manifest(
        "arch05_eva02_swiglu",
        "attention",
        rule_multiset={
            'algebraic_egraph:layernorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
            'horizontal_fusion:sibling_linear_fusion': 2,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layernorm_affine_absorption': 1,
            'layout_canonical_transpose': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'sdpa_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=6,
        flops_delta=-1024.0,
        param_byte_delta=-128.0,
    ),
    "arch06_yolov8_c2f_sppf": _manifest(
        "arch06_yolov8_c2f_sppf",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 1,
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 3,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 4,
            'conv2d_1x1_to_matmul': 3,
            'conv_bn_fold': 3,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 4,
            'layout_canonical_reshape': 4,
            'layout_canonical_transpose': 4,
            'matmul_horizontal_fuse': 3,
            'slice_matmul': 3,
        },
        node_delta=-4,
        flops_delta=-71680.0,
        param_byte_delta=-224.0,
    ),
    "arch07_dit_adaln_zero": _manifest(
        "arch07_dit_adaln_zero",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_permute': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'algebraic_egraph:layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-4,
        flops_delta=-1728.0,
        param_byte_delta=-768.0,
    ),
    "arch08_qwen25_gqa_bias": _manifest(
        "arch08_qwen25_gqa_bias",
        "attention",
        # MKT-1711 re-pin (measured): elide_gqa_repeat_interleave elides both
        # K/V repeat_interleave(2, dim=1) nodes into enable_gqa=True
        # (node_delta 2 -> 0, flops_delta 0.0 -> -512.0).
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+rmsnorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
            'sdpa_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=3,
        flops_delta=-1024.0,
        param_byte_delta=-128.0,
    ),
    "arch09_gemma2_rmsnorm_softcap": _manifest(
        "arch09_gemma2_rmsnorm_softcap",
        "attention",
        rule_multiset={
            'algebraic_egraph:div_const_to_mul_recip+rmsnorm_affine_absorption+trailing_scale_linear_fold+rms_norm_to_decomposed_rms+matmul_horizontal_fuse+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'div_const_to_mul_recip': 1,
            'matmul_horizontal_fuse': 1,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
            'slice_matmul': 1,
            'trailing_scale_linear_fold': 1,
        },
        node_delta=-1,
        flops_delta=-1280.0,
        param_byte_delta=-128.0,
    ),
    "arch10_cond_early_exit": _manifest(
        "arch10_cond_early_exit",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    # -----------------------------------------------------------------------
    # Wave 2 of 101 named architectures & patterns
    # -----------------------------------------------------------------------
    "arch11_mobilenetv3_se": _manifest(
        "arch11_mobilenetv3_se",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 2,
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 2,
            'algebraic_egraph:conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 4,
            'conv2d_1x1_to_matmul': 2,
            'conv_bn_fold': 3,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_permute': 4,
            'layout_canonical_reshape': 4,
            'layout_canonical_transpose': 4,
            'matmul_horizontal_fuse': 2,
            'slice_matmul': 2,
        },
        node_delta=-3,
        flops_delta=-25600.0,
        param_byte_delta=-320.0,
    ),
    "arch12_convnextv2_grn": _manifest(
        "arch12_convnextv2_grn",
        "vision_cnn",
        # MKT-1707 re-pin (measured): _fold_linear_residual_shifts absorbs
        # grn.beta into pw2.bias, eliminating add_1 and grn.beta
        # (node_delta 0 -> -2, flops_delta 0.0 -> -2048.0).
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch13_convmixer": _manifest(
        "arch13_convmixer",
        "vision_cnn",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch14_maxvit_block_grid": _manifest(
        "arch14_maxvit_block_grid",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_permute+layout_canonical_transpose+film_linear_bias_offset_fold+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_transpose': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=3,
        flops_delta=-8192.0,
        param_byte_delta=-256.0,
    ),
    "arch15_segformer_mixffn": _manifest(
        "arch15_segformer_mixffn",
        "vision_cnn",
        # MKT-1705 re-pin (measured): lower_4d_linear_to_conv1x1 lowers both
        # flatten(2)->transpose(1,2)->Linear->transpose(1,2)->reshape chains
        # to 1x1 Conv2d, eliminating 14 nodes (8 layout/linear + 6 shape ops).
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch16_bevformer_multicam": _manifest(
        "arch16_bevformer_multicam",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=-3,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch17_psmnet_stereo": _manifest(
        "arch17_psmnet_stereo",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:layout_canonical_squeeze+conv_bn_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'layout_canonical_squeeze': 1,
        },
        node_delta=-2,
        flops_delta=-1779456.0,
        param_byte_delta=-12996.0,
    ),
    "arch18_raft_convgru": _manifest(
        "arch18_raft_convgru",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+horizontal_conv2d_bias_fuse+conv_bn_fold+film_linear_bias_offset_fold+layout_canonical_permute+horizontal_fusion': 1,
            'horizontal_fusion:sibling_conv_fusion': 3,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'horizontal_conv2d_bias_fuse': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=4,
        flops_delta=-5120.0,
        param_byte_delta=19424.0,
    ),
    "arch19_mamba_ssm_scan": _manifest(
        "arch19_mamba_ssm_scan",
        "sequence_1d",
        # MKT-256 re-pin (measured): _compute_stream_origins stops falsely
        # batching single-stream silu(x_c) with silu(z) from chunk(dim=-1)
        # (node_delta 1 -> -1, flops_delta 128 -> 0); the unbatched -dt[:, t]
        # scan slice emits near_miss_stream_batching_not_applied.
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+rmsnorm_affine_absorption+film_linear_bias_offset_fold+rms_norm_to_decomposed_rms': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
        },
        node_delta=2,
        flops_delta=-736.0,
        param_byte_delta=-320.0,
    ),
    "arch20_phi35_prefused_qkv": _manifest(
        "arch20_phi35_prefused_qkv",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'algebraic_egraph:rmsnorm_affine_absorption+rms_norm_to_decomposed_rms': 2,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'layout_canonical_transpose': 1,
            'rms_norm_to_decomposed_rms': 2,
            'rmsnorm_affine_absorption': 2,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-2,
        flops_delta=-2048.0,
        param_byte_delta=-256.0,
    ),
    "arch21_conformer_asr": _manifest(
        "arch21_conformer_asr",
        "sequence_1d",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layout_canonical_transpose+conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_transpose': 1,
        },
        node_delta=9,
        flops_delta=-14208.0,
        param_byte_delta=-3840.0,
    ),
    "arch22_alphafold_tri_mul": _manifest(
        "arch22_alphafold_tri_mul",
        "optimization_targets",
        # MKT-256 re-pin (measured): operator.mul is now batch-equivariant
        # (so not a near-miss unrecognized op) and single-stream z branches
        # share one origin, eliminating the false near_miss diagnostic.
        rule_multiset={
            'algebraic_egraph:layernorm_affine_absorption+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layernorm_affine_absorption': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=6,
        flops_delta=-4032.0,
        param_byte_delta=832.0,
    ),
    "arch23_while_loop_act": _manifest(
        "arch23_while_loop_act",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch24_outlier_smoothquant_int8": _manifest(
        "arch24_outlier_smoothquant_int8",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        fusion_audit={},
        qdq_counts=(0, 0),
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-4352.0,
    ),
    "arch25_non_tile_aligned_qdq": _manifest(
        "arch25_non_tile_aligned_qdq",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=-1,
        flops_delta=-17280.0,
        param_byte_delta=-108.0,
    ),
    # -----------------------------------------------------------------------
    # Wave 3 of 101 named architectures & patterns (arch26-arch45)
    # -----------------------------------------------------------------------
    "arch26_ghostnet_branch": _manifest(
        "arch26_ghostnet_branch",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-2,
        flops_delta=-5120.0,
        param_byte_delta=-64.0,
    ),
    "arch27_resnext_grouped": _manifest(
        "arch27_resnext_grouped",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 2,
            'algebraic_egraph:conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 2,
            'conv2d_1x1_to_matmul': 2,
            'conv_bn_fold': 3,
            'layout_canonical_permute': 2,
            'layout_canonical_reshape': 2,
            'layout_canonical_transpose': 2,
            'matmul_horizontal_fuse': 2,
            'slice_matmul': 2,
        },
        node_delta=-3,
        flops_delta=-30720.0,
        param_byte_delta=-384.0,
    ),
    "arch28_densenet_concat": _manifest(
        "arch28_densenet_concat",
        "vision_cnn",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch29_hrnet_multiscale": _manifest(
        "arch29_hrnet_multiscale",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-4,
        flops_delta=-8960.0,
        param_byte_delta=-256.0,
    ),
    "arch30_nfnet_wsconv": _manifest(
        "arch30_nfnet_wsconv",
        "vision_cnn",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch31_deit_distilled": _manifest(
        "arch31_deit_distilled",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=2,
        flops_delta=-1280.0,
        param_byte_delta=-256.0,
    ),
    "arch32_pvtv2_sra": _manifest(
        "arch32_pvtv2_sra",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_permute': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_transpose': 2,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch33_coatnet_hybrid": _manifest(
        "arch33_coatnet_hybrid",
        "attention",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 2,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 2,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=0,
        flops_delta=-12544.0,
        param_byte_delta=-320.0,
    ),
    "arch34_poolformer_meta": _manifest(
        "arch34_poolformer_meta",
        "vision_cnn",
        # MKT-1707 re-pin (measured): _fold_group_or_instance_norms absorbs
        # norm2 (GroupNorm(1, C)) affine weight/bias into mlp.0 (1x1 Conv2d),
        # saving 128 parameter bytes.
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch35_crossvit_dual": _manifest(
        "arch35_crossvit_dual",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 3,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 3,
            'layout_canonical_transpose': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch36_davit_dual": _manifest(
        "arch36_davit_dual",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'algebraic_egraph:sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_transpose': 2,
            'sdpa_to_decomposed_attn': 2,
        },
        node_delta=-5,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch37_rtdetr_hybrid": _manifest(
        "arch37_rtdetr_hybrid",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 1,
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 2,
        },
        node_delta=-1,
        flops_delta=-5120.0,
        param_byte_delta=-64.0,
    ),
    "arch38_detr_queries": _manifest(
        "arch38_detr_queries",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch39_mask2former_dynmask": _manifest(
        "arch39_mask2former_dynmask",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 4,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_unsqueeze+sdpa_masked_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
            'horizontal_fusion:sibling_linear_fusion': 2,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 4,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 1,
            'sdpa_masked_to_decomposed_attn': 1,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch40_sam_twoway": _manifest(
        "arch40_sam_twoway",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+conv_transpose_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv_transpose_bn_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=1,
        flops_delta=-36864.0,
        param_byte_delta=-4224.0,
    ),
    "arch41_deeplabv3_aspp": _manifest(
        "arch41_deeplabv3_aspp",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 2,
            'algebraic_egraph:conv_bn_fold': 2,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 2,
            'conv2d_1x1_to_matmul': 2,
            'conv_bn_fold': 4,
            'layout_canonical_permute': 2,
            'layout_canonical_reshape': 2,
            'layout_canonical_transpose': 2,
            'matmul_horizontal_fuse': 2,
            'slice_matmul': 2,
        },
        node_delta=-4,
        flops_delta=-20480.0,
        param_byte_delta=-256.0,
    ),
    "arch42_pointpillars_scatter": _manifest(
        "arch42_pointpillars_scatter",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+conv2d_1x1_bias_to_matmul+conv_bn_fold+linear_bn_fold+film_linear_bias_offset_fold+horizontal_fusion': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'linear_bn_fold': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-4,
        flops_delta=-2240.0,
        param_byte_delta=-128.0,
    ),
    "arch43_bevdet_lss": _manifest(
        "arch43_bevdet_lss",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_flatten+conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch44_flashocc_bev": _manifest(
        "arch44_flashocc_bev",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 1,
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:layout_canonical_permute': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 2,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=-2,
        flops_delta=-1280.0,
        param_byte_delta=-64.0,
    ),
    "arch45_depth_anything_dpt": _manifest(
        "arch45_depth_anything_dpt",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv_transpose_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv_transpose_bn_fold': 1,
        },
        node_delta=1,
        flops_delta=-36864.0,
        param_byte_delta=-4224.0,
    ),
    # -----------------------------------------------------------------------
    # Wave 4 of 101 named architectures & patterns (arch46-arch70)
    # -----------------------------------------------------------------------
    "arch46_midas_invdepth": _manifest(
        "arch46_midas_invdepth",
        "robotics",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch47_unimatch_cross": _manifest(
        "arch47_unimatch_cross",
        "vision_cnn",
        # MKT-256 re-pin (measured): multistream now batches transpose(1, 2)
        # on f1/f2 alongside enc and flatten(2), merging the downstream
        # layout e-graph rewrite into one combined rule.
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 2,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+horizontal_fusion': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 2,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_flatten': 2,
            'layout_canonical_transpose': 3,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'sdpa_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=-2,
        flops_delta=-2560.0,
        param_byte_delta=1728.0,
    ),
    "arch48_instant_ngp_mlp": _manifest(
        "arch48_instant_ngp_mlp",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch49_mipnerf_ipe": _manifest(
        "arch49_mipnerf_ipe",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=-1,
        flops_delta=-24.0,
        param_byte_delta=0.0,
    ),
    "arch50_dust3r_siamese": _manifest(
        "arch50_dust3r_siamese",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 4,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 4,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=2176.0,
    ),
    "arch51_diffusion_policy_cnn": _manifest(
        "arch51_diffusion_policy_cnn",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=6,
        flops_delta=-16096.0,
        param_byte_delta=-4240.0,
    ),
    "arch52_diffusion_policy_xfmr": _manifest(
        "arch52_diffusion_policy_xfmr",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch53_flow_vla_hoist": _manifest(
        "arch53_flow_vla_hoist",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch54_act_cvae_chunk": _manifest(
        "arch54_act_cvae_chunk",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 2,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 2,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
        },
        # MKT-256 re-pin (measured): multistream now batches transpose(1, 2)
        # on f0/f1 alongside cam and flatten(2) (node_delta -3 -> -4).
        node_delta=-2,
        flops_delta=-2560.0,
        param_byte_delta=1728.0,
    ),
    "arch55_octo_block_mask": _manifest(
        "arch55_octo_block_mask",
        "robotics",
        rule_multiset={
            'algebraic_egraph:affine_matmul_collapse+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+matmul_assoc_left+horizontal_fusion': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+sdpa_masked_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'add_const_assoc': 1,
            'affine_matmul_collapse': 1,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_assoc_left': 1,
            'matmul_assoc_right': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'sdpa_masked_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=-3,
        flops_delta=-1024.0,
        param_byte_delta=-1088.0,
    ),
    "arch56_rt1_tokenlearner": _manifest(
        "arch56_rt1_tokenlearner",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_permute+layout_canonical_flatten': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
        },
        node_delta=0,
        flops_delta=-5120.0,
        param_byte_delta=-64.0,
    ),
    "arch57_sd_unet_crossattn": _manifest(
        "arch57_sd_unet_crossattn",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+horizontal_fusion': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_flatten': 1,
            'layout_canonical_transpose': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'sdpa_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=-1,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch58_consistency_cskip": _manifest(
        "arch58_consistency_cskip",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
        },
        node_delta=-2,
        flops_delta=-2.0,
        param_byte_delta=0.0,
    ),
    "arch59_dreamerv3_symlog": _manifest(
        "arch59_dreamerv3_symlog",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 3,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 3,
        },
        node_delta=2,
        flops_delta=-64.0,
        param_byte_delta=-128.0,
    ),
    "arch60_decision_transformer": _manifest(
        "arch60_decision_transformer",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-5,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch61_llama3_rope_gqa": _manifest(
        "arch61_llama3_rope_gqa",
        "attention",
        # MKT-1711 re-pin (measured): elide_gqa_repeat_interleave elides both
        # K/V repeat_interleave(2, dim=1) nodes into enable_gqa=True
        # (node_delta 2 -> 0, flops_delta 0.0 -> -384.0).
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose': 2,
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'algebraic_egraph:rmsnorm_affine_absorption+matmul_horizontal_fuse+rms_norm_to_decomposed_rms+slice_matmul+horizontal_fusion': 1,
            'horizontal_fusion:sibling_linear_fusion': 2,
        },
        egraph_rule_multiset={
            'layout_canonical_transpose': 3,
            'matmul_horizontal_fuse': 1,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
            'sdpa_to_decomposed_attn': 1,
            'slice_matmul': 1,
        },
        node_delta=4,
        flops_delta=-768.0,
        param_byte_delta=-128.0,
    ),
    "arch62_mixtral_moe": _manifest(
        "arch62_mixtral_moe",
        "attention",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 8,
            'algebraic_egraph:layout_canonical_unsqueeze': 2,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 8,
            'layout_canonical_unsqueeze': 2,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch63_deepseek_mla": _manifest(
        "arch63_deepseek_mla",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'cleanup:identity_and_cse': 1,
            'horizontal_fusion:sibling_linear_fusion': 2,
        },
        egraph_rule_multiset={
            'layout_canonical_transpose': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch64_rwkv6_wkv": _manifest(
        "arch64_rwkv6_wkv",
        "sequence_1d",
        rule_multiset={
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={},
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch65_retnet_decay": _manifest(
        "arch65_retnet_decay",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose': 1,
            'algebraic_egraph:layout_canonical_transpose+transpose_matmul_duality': 1,
        },
        egraph_rule_multiset={
            "layout_canonical_transpose": 2,
            "transpose_matmul_duality": 1,
        },
        node_delta=-4,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch66_griffin_rglru": _manifest(
        "arch66_griffin_rglru",
        "sequence_1d",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_transpose': 2,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-8,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch67_whisper_encdec": _manifest(
        "arch67_whisper_encdec",
        "sequence_1d",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=4,
        flops_delta=-12096.0,
        param_byte_delta=-4736.0,
    ),
    "arch68_siglip_map_head": _manifest(
        "arch68_siglip_map_head",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_squeeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_squeeze': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch69_paligemma_vlm": _manifest(
        "arch69_paligemma_vlm",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+sdpa_to_decomposed_attn': 1,
            'algebraic_egraph:rmsnorm_affine_absorption+film_linear_bias_offset_fold+rms_norm_to_decomposed_rms': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=-2,
        flops_delta=-512.0,
        param_byte_delta=-64.0,
    ),
    "arch70_perceiver_io": _manifest(
        "arch70_perceiver_io",
        "attention",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    # -----------------------------------------------------------------------
    # Wave 5 of 101 named architectures & patterns (arch71-arch101)
    # -----------------------------------------------------------------------
    "arch71_efficientnetv2_fused": _manifest(
        "arch71_efficientnetv2_fused",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 2,
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
            'algebraic_egraph:conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 3,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 2,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_permute': 3,
            'layout_canonical_reshape': 3,
            'layout_canonical_transpose': 3,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-2,
        flops_delta=-15360.0,
        param_byte_delta=-192.0,
    ),
    "arch72_regnet_se": _manifest(
        "arch72_regnet_se",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+film_linear_bias_offset_fold+layout_canonical_permute+layout_canonical_transpose+layout_canonical_reshape': 2,
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 2,
            'algebraic_egraph:conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 4,
            'conv2d_1x1_to_matmul': 2,
            'conv_bn_fold': 3,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_permute': 4,
            'layout_canonical_reshape': 4,
            'layout_canonical_transpose': 4,
            'matmul_horizontal_fuse': 2,
            'slice_matmul': 2,
        },
        node_delta=-3,
        flops_delta=-23040.0,
        param_byte_delta=-288.0,
    ),
    "arch73_inception_asymmetric": _manifest(
        "arch73_inception_asymmetric",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-3,
        flops_delta=-7680.0,
        param_byte_delta=-96.0,
    ),
    "arch74_internimage_dcn": _manifest(
        "arch74_internimage_dcn",
        "vision_cnn",
        rule_multiset={},
        egraph_rule_multiset={},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch75_mobilevit_unfold": _manifest(
        "arch75_mobilevit_unfold",
        "attention",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_to_matmul+conv_bn_fold+conv2d_1x1_bias_to_matmul+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:layout_canonical_transpose': 1,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv2d_1x1_to_matmul': 1,
            'conv_bn_fold': 2,
            'layout_canonical_flatten': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 3,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-2,
        flops_delta=-2560.0,
        param_byte_delta=-128.0,
    ),
    "arch76_fastvit_repmixer": _manifest(
        "arch76_fastvit_repmixer",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv2d_1x1_bias_to_matmul+conv_bn_fold+film_linear_bias_offset_fold+layout_pushdown_reshape_gelu+layout_pushdown_transpose_gelu': 1,
        },
        egraph_rule_multiset={
            'conv2d_1x1_bias_to_matmul': 1,
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_permute': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_transpose': 1,
            'layout_pushdown_reshape_gelu': 1,
            'layout_pushdown_transpose_gelu': 1,
        },
        node_delta=-2,
        flops_delta=-10240.0,
        param_byte_delta=-128.0,
    ),
    "arch77_twins_svt": _manifest(
        "arch77_twins_svt",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten': 2,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 2,
            "layout_canonical_transpose": 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch78_deformable_detr": _manifest(
        "arch78_deformable_detr",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
            'algebraic_egraph:layout_canonical_transpose+layout_canonical_squeeze+film_linear_bias_offset_fold': 1,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 3,
            'layout_canonical_squeeze': 1,
            'layout_canonical_transpose': 1,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch79_unet_convtranspose": _manifest(
        "arch79_unet_convtranspose",
        "vision_cnn",
        rule_multiset={
            'algebraic_egraph:conv_transpose_bn_fold+conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'conv_transpose_bn_fold': 1,
        },
        node_delta=0,
        flops_delta=-74752.0,
        param_byte_delta=-8384.0,
    ),
    "arch80_pointnet2_knn": _manifest(
        "arch80_pointnet2_knn",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_unsqueeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=-1,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch81_centerpoint_heads": _manifest(
        "arch81_centerpoint_heads",
        "robotics",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
        },
        node_delta=-1,
        flops_delta=-5120.0,
        param_byte_delta=-64.0,
    ),
    "arch82_uniad_multitask": _manifest(
        "arch82_uniad_multitask",
        "robotics",
        rule_multiset={
            'algebraic_egraph:matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch83_nerf_density_color": _manifest(
        "arch83_nerf_density_color",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 3,
            'horizontal_fusion:sibling_linear_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 3,
        },
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch84_openvla_projector": _manifest(
        "arch84_openvla_projector",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:rmsnorm_affine_absorption+film_linear_bias_offset_fold+rms_norm_to_decomposed_rms': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
            'rms_norm_to_decomposed_rms': 1,
            'rmsnorm_affine_absorption': 1,
        },
        node_delta=0,
        flops_delta=-256.0,
        param_byte_delta=-64.0,
    ),
    "arch85_gatv2_graph": _manifest(
        "arch85_gatv2_graph",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:layout_canonical_unsqueeze+layout_canonical_squeeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_squeeze': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch86_point_transformer_v3": _manifest(
        "arch86_point_transformer_v3",
        "robotics",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold+sdpa_to_decomposed_attn': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'sdpa_to_decomposed_attn': 1,
        },
        node_delta=2,
        flops_delta=-512.0,
        param_byte_delta=-128.0,
    ),
    "arch87_encodec_rvq": _manifest(
        "arch87_encodec_rvq",
        "sequence_1d",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose': 2,
        },
        egraph_rule_multiset={
            'layout_canonical_transpose': 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch88_neural_ode_rk4": _manifest(
        "arch88_neural_ode_rk4",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 14,
            'algebraic_egraph:film_linear_bias_offset_fold+trailing_scale_linear_fold+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 15,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
            'trailing_scale_linear_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=15232.0,
    ),
    "arch89_fno2d_spectral": _manifest(
        "arch89_fno2d_spectral",
        "optimization_targets",
        rule_multiset={
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={},
        node_delta=-6,
        flops_delta=-12288.0,
        param_byte_delta=0.0,
    ),
    "arch90_kalmannet_gain": _manifest(
        "arch90_kalmannet_gain",
        "robotics",
        rule_multiset={
            'algebraic_egraph:layout_canonical_reshape+layout_canonical_unsqueeze+layout_canonical_squeeze+film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_reshape': 1,
            'layout_canonical_squeeze': 1,
            'layout_canonical_unsqueeze': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch91_multicam_grid_sample": _manifest(
        "arch91_multicam_grid_sample",
        "robotics",
        rule_multiset={
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={},
        node_delta=-3,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch92_mixed_dtype_boundary": _manifest(
        "arch92_mixed_dtype_boundary",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:affine_matmul_collapse+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+matmul_assoc_left+horizontal_fusion': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'add_const_assoc': 1,
            'affine_matmul_collapse': 1,
            'film_linear_bias_offset_fold': 2,
            'layout_canonical_reshape': 1,
            'matmul_assoc_left': 1,
            'matmul_assoc_right': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        fusion_audit={},
        qdq_counts=(0, 0),
        node_delta=-1,
        flops_delta=-8192.0,
        param_byte_delta=-6400.0,
    ),
    "arch93_weight_tied_siamese": _manifest(
        "arch93_weight_tied_siamese",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 2,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=1088.0,
    ),
    "arch94_einsum_contraction_chain": _manifest(
        "arch94_einsum_contraction_chain",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:matmul_assoc_right+matmul_horizontal_fuse+slice_matmul+horizontal_fusion': 1,
        },
        egraph_rule_multiset={
            'matmul_assoc_right': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-3,
        flops_delta=-1024.0,
        param_byte_delta=-256.0,
    ),
    "arch95_decomposed_baddbmm_mha": _manifest(
        "arch95_decomposed_baddbmm_mha",
        "attention",
        rule_multiset={
            'algebraic_egraph:layout_canonical_transpose+matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        node_delta=-7,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch96_blockdiag_lowrank_mix": _manifest(
        "arch96_blockdiag_lowrank_mix",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
    ),
    "arch97_aten_identity_negzero": _manifest(
        "arch97_aten_identity_negzero",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:detach_elision': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'identity_folding:add_identity_elision': 1,
            'identity_folding:mul_identity_elision': 1,
        },
        egraph_rule_multiset={
            'detach_elision': 1,
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=-3,
        flops_delta=-96.0,
        param_byte_delta=0.0,
    ),
    "arch98_multioutput_protected_heads": _manifest(
        "arch98_multioutput_protected_heads",
        "robotics",
        rule_multiset={
            'algebraic_egraph:matmul_horizontal_fuse+matmul_bias_horizontal_fuse+film_linear_bias_offset_fold+slice_matmul+horizontal_fusion': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'matmul_bias_horizontal_fuse': 1,
            'matmul_horizontal_fuse': 1,
            'slice_matmul': 1,
        },
        fusion_audit={},
        qdq_counts=(0, 0),
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=-576.0,
    ),
    "arch99_fp8_thor_matmul": _manifest(
        "arch99_fp8_thor_matmul",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'quantization:sensitivity_knapsack_mixed_precision': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
        },
        fusion_audit={},
        qdq_counts=(0, 0),
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-16896.0,
    ),
    "arch100_symbolic_dyn_shapes": _manifest(
        "arch100_symbolic_dyn_shapes",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
            'algebraic_egraph:layout_canonical_transpose': 4,
            'cleanup:identity_and_cse': 1,
        },
        egraph_rule_multiset={
            'film_linear_bias_offset_fold': 1,
            'layout_canonical_transpose': 4,
        },
        node_delta=-2,
        flops_delta=-1024.0,
        param_byte_delta=0.0,
    ),
    "arch101_cross_target_dialect": _manifest(
        "arch101_cross_target_dialect",
        "optimization_targets",
        rule_multiset={
            'algebraic_egraph:conv_bn_fold': 1,
            'algebraic_egraph:film_linear_bias_offset_fold': 1,
        },
        egraph_rule_multiset={
            'conv_bn_fold': 1,
            'film_linear_bias_offset_fold': 1,
        },
        node_delta=-1,
        flops_delta=-10240.0,
        param_byte_delta=-64.0,
    ),
}
