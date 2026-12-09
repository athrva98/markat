# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Pinned expectation manifests for the optimization corpus (MKT-206).

Every corpus builder has one :class:`Manifest`. A manifest pins, per model:

- ``rule_multiset``: the exact ``(phase, rule_name) -> count`` multiset of
  rewrite events the pipeline emits;
- ``egraph_rule_multiset``: the exact per-rule fire counts inside the e-graph
  saturation events (the event's ``rule_name`` truncates to five entries; the
  full list is parsed from the event description);
- ``fusion_audit``: ORT-provider fusion counts measured on the
  provider-optimized graph (QLinearConv / QGemm / QLinearMatMul / unfused
  Q-DQ leftovers) — subset-pinned, unpinned audit keys are free;
- ``qdq_counts``: the artifact's exact (QuantizeLinear, DequantizeLinear)
  node counts — one Q/DQ pair per quantized consumer edge;
- ``node_delta`` / ``flops_delta`` / ``param_byte_delta``: exact artifact
  deltas against the baseline graph (deterministic shape algebra, so exact
  pins, not floors);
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
  fixture (exact FLOP-ratio pin, call-op counts) plus a rollout SQNR floor.

Both e-graph engines must produce identical events for every entry; that
property is asserted per builder by ``tests/test_optimization_corpus.py``.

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
    #: (e) MKT-301 rotation counters, pinned by equality (components matched,
    #: streams conjugated, LayerNorm fusions, fused Linears, skips).
    rotation_props: dict[str, Any] = field(default_factory=dict)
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
            "canonicalize:flatten_to_function": 1,
            "cleanup:identity_and_cse": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={},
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
    "vision_convnext_like": _manifest(
        "vision_convnext_like",
        "vision_cnn",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:permute_to_function": 2,
        },
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=-128.0,
    ),
    "vision_vgg_like": _manifest(
        "vision_vgg_like",
        "vision_cnn",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 4,
            "canonicalize:flatten_to_function": 1,
            "quantization:sensitivity_knapsack_mixed_precision": 1,
        },
        egraph_rule_multiset={},
        fusion_audit={
            "qlinear_conv": 4,
            "qlinear_gemm": 1,
            "unfused_qdq_around_quantized": 0,
        },
        qdq_counts=(15, 15),
        node_delta=-4,
        flops_delta=-286720.0,
        param_byte_delta=-72272.0,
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
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=-3,
        flops_delta=-61440.0,
        param_byte_delta=-192.0,
    ),
    # ------------------------------------------------------------------
    # Family: ViT / attention stacks
    # ------------------------------------------------------------------
    "attention_vit_mha_stack": _manifest(
        "attention_vit_mha_stack",
        "attention",
        rule_multiset={
            "affine_folding:layernorm_affine_absorption": 3,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:transpose_to_function": 1,
            "identity_folding:add_identity_elision": 1,
            "structural_attention:mha_to_fast_sdpa": 3,
        },
        egraph_rule_multiset={},
        node_delta=-8,
        flops_delta=-1024.0,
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
            "algebraic_egraph:block_template_instantiation": 1,
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:flatten_to_function": 2,
            "canonicalize:transpose_to_function": 10,
            "canonicalize:view_to_reshape": 6,
            "cleanup:identity_and_cse": 1,
            "horizontal_fusion:sibling_linear_fusion": 2,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=2,
        flops_delta=133120.0,
        param_byte_delta=7424.0,
        template_props={
            "templates": 1,
            "instances": 2,
            "saturated_templates": 1,
            "instantiated_instances": 2,
            "fallback_templates": 0,
            "fallback_instances": 0,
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
    # ------------------------------------------------------------------
    # Family: sequence / 1D
    # ------------------------------------------------------------------
    "sequence_conv1d_audio": _manifest(
        "sequence_conv1d_audio",
        "sequence_1d",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "canonicalize:flatten_to_function": 1,
        },
        node_delta=-2,
        flops_delta=-15360.0,
        param_byte_delta=-192.0,
    ),
    "sequence_tcn_temporal": _manifest(
        "sequence_tcn_temporal",
        "sequence_1d",
        rule_multiset={"canonicalize:flatten_to_function": 1},
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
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
        param_byte_delta=0.0,
    ),
    "mixer_concat_matmul_split": _manifest(
        "mixer_concat_matmul_split",
        "mixer_concat",
        rule_multiset={"algebraic_egraph:concat_matmul_split": 1},
        egraph_rule_multiset={"concat_matmul_split": 1},
        node_delta=-3,
        flops_delta=96.0,
        param_byte_delta=1024.0,
    ),
    "mixer_shared_qkv_dag": _manifest(
        "mixer_shared_qkv_dag",
        "mixer_concat",
        rule_multiset={
            "algebraic_egraph:layout_canonical_transpose+layout_canonical_flatten": 1,
            "canonicalize:chunk_to_split": 1,
            "canonicalize:flatten_to_function": 1,
            "canonicalize:transpose_to_function": 5,
            "canonicalize:view_to_reshape": 3,
            "cleanup:identity_and_cse": 1,
        },
        egraph_rule_multiset={
            "layout_canonical_flatten": 1,
            "layout_canonical_transpose": 1,
        },
        node_delta=-11,
        flops_delta=1536.0,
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
            "canonicalize:aten_flatten_to_function": 3,
            "robotics_multistream:isomorphic_stream_batch_vectorization": 1,
        },
        node_delta=-15,
        flops_delta=-12240.0,
        param_byte_delta=-2880.0,
        template_props={
            "templates": 1,
            "instances": 3,
            "saturated_templates": 1,
            "instantiated_instances": 0,
            "fallback_templates": 0,
            "fallback_instances": 0,
        },
    ),
    "robotics_multicam_dit": _manifest(
        "robotics_multicam_dit",
        "robotics",
        rule_multiset={
            "affine_folding:conv_bn_fusion": 2,
            "canonicalize:chunk_to_split": 2,
            "canonicalize:flatten_to_function": 3,
            "canonicalize:transpose_to_function": 3,
            "horizontal_fusion:sibling_linear_fusion": 1,
            "robotics_multistream:isomorphic_stream_batch_vectorization": 1,
            "structural_attention:mha_to_fast_sdpa": 2,
        },
        node_delta=-10,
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
    ),
    "robotics_grid_sample_streams": _manifest(
        "robotics_grid_sample_streams",
        "robotics",
        rule_multiset={
            "canonicalize:flatten_to_function": 1,
            "robotics_multistream:isomorphic_grid_sample_vectorization": 1,
        },
        node_delta=4,
        flops_delta=16896.0,
        param_byte_delta=0.0,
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
        param_byte_delta=8192.0,
        graph_props={"weight_shapes": [[32, 64]]},
    ),
    "optimization_wide_fanout": _manifest(
        "optimization_wide_fanout",
        "optimization_targets",
        rule_multiset={"algebraic_egraph:double_affine_branch_merge+add_const_assoc": 1},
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
        fusion_audit={"qlinear_gemm": 2, "unfused_qdq_around_quantized": 0},
        qdq_counts=(6, 6),
        node_delta=2,
        flops_delta=0.0,
        param_byte_delta=-9088.0,
        sqnr_floor_db=25.0,
        cosine_floor=0.999,
        ort_sqnr_floor_db=25.0,
        ort_cosine_floor=0.999,
    ),
}
