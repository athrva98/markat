# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Targeted behavioral tests closing branch coverage across core compiler modules."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from onnx import AttributeProto, TensorProto, helper, numpy_helper
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends import TargetBackendProfile
from markat.backends.probe import EpProbeResult
from markat.passes.folding import (
    _alloc_einsum_labels,
    _compose_einsum_chain,
    _try_precontract_operands,
)
from markat.ponnx.onnx_importer import _build_chunk_graph, _collect_subgraph_free_inputs
from markat.ponnx.verifier import (
    _attribute_canonical_summary,
    _sparse_tensor_canonical_summary,
    _tensor_canonical_summary,
    _value_info_summary,
)
from markat.quantization.planner import _analytic_output_numel, _quantized_bytes_lower_bound
from markat.config import QuantScheme
from markat.resolve.legality import (
    _check_candidate_legality,
    _graph_has_asymmetric_qdq,
    _graph_has_conv_fp16,
    _graph_inferred_precisions,
)
from markat.structure.specializer import (
    _DecomposedRMSNormChain,
    _RopeCatCompletion,
    _RopeSliceWrite,
    _RopeSliceWriteGroup,
    _SliceInfo,
    _rebuild_rope_groups_from_shared,
    _rms_chain_still_present,
    _rope_completion_live_base,
    _rope_completion_still_present,
)


def _ext_tensor(name: str, dims: list[int], loc: str = "missing.bin") -> TensorProto:
    tp = TensorProto()
    tp.name = name
    tp.data_type = TensorProto.FLOAT
    tp.dims.extend(dims)
    tp.data_location = TensorProto.EXTERNAL
    for k, v in (("location", loc), ("offset", "0"), ("length", "16")):
        e = tp.external_data.add()
        e.key = k
        e.value = v
    return tp


# ---------------------------------------------------------------------------
# 1. passes.folding: einsum label allocation, chaining, pre-contraction
# ---------------------------------------------------------------------------


def test_folding_einsum_helpers_and_precontract_guards() -> None:
    # _alloc_einsum_labels happy + exhausted
    assert _alloc_einsum_labels({"a", "b"}, 2) == ["c", "d"]
    all_letters = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert _alloc_einsum_labels(all_letters, 1) is None

    # _compose_einsum_chain: length mismatch, conflicting rename, label exhaustion, happy
    assert _compose_einsum_chain(["ab"], "ab", ["ijk"], "ijk", 0) is None
    assert _compose_einsum_chain(["ab", "bc"], "aa", ["ij", "jk"], "ik", 0) is None
    used_all = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert _compose_einsum_chain(["ab", "bc"], "ac", ["".join(used_all)], "a", 0) is None
    composed = _compose_einsum_chain(["ab", "bc"], "ac", ["ij", "jk"], "ik", 0)
    assert composed is not None and composed[1] == "ik" and len(composed[0]) == 3

    # _try_precontract_operands guard matrix
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w1", torch.ones(4, 3))
            self.register_buffer("w2", torch.ones(3, 2))
            self.register_buffer("wnan", torch.tensor([[float("nan"), 1.0], [1.0, 1.0]]))
            self.register_buffer("wf64", torch.ones(3, 2, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,ij,jk->bk", x, self.w1, self.w2)

    gm = fx.symbolic_trace(_M())
    nodes = list(gm.graph.nodes)
    ein_node = next(n for n in nodes if n.op == "call_function")
    x_n, w1_n, w2_n = ein_node.args[1], ein_node.args[2], ein_node.args[3]
    env = {x_n: torch.ones(2, 4), w1_n: gm.w1, w2_n: gm.w2}

    # Protected scope
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env, 10**9, 0, ["w1"]
    )[0] is False
    # Fewer than 2 static operands
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij"], "bj", [x_n, w1_n], env, 10**9, 0, []
    )[0] is False
    # Dtype mismatch between static tensors
    env_bad_dt = {x_n: torch.ones(2, 4), w1_n: gm.w1, w2_n: torch.ones(3, 2, dtype=torch.float64)}
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env_bad_dt, 10**9, 0, []
    )[0] is False
    # Non-finite static tensor
    env_nan = {x_n: torch.ones(2, 4), w1_n: torch.tensor([[float("nan"), 1.0], [1.0, 1.0]]), w2_n: gm.w2}
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env_nan, 10**9, 0, []
    )[0] is False
    # Missing shape
    env_no_x = {w1_n: gm.w1, w2_n: gm.w2}
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env_no_x, 10**9, 0, []
    )[0] is False
    # Dim mismatch
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "iz", "zk"], "bk", [x_n, w1_n, w2_n], {x_n: torch.ones(2, 5), w1_n: gm.w1, w2_n: gm.w2}, 10**9, 0, []
    )[0] is False
    # MACs not reduced (after_macs >= before_macs)
    assert _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env, 1, 0, []
    )[0] is False
    # Happy path: pre-contracts w1 @ w2 into a single buffer
    changed, next_idx, desc = _try_precontract_operands(
        gm, ein_node, ["bi", "ij", "jk"], "bk", [x_n, w1_n, w2_n], env, 10**9, 0, []
    )
    assert changed is True and next_idx == 1 and desc == "_einsum_pre_0"


# ---------------------------------------------------------------------------
# 2. quantization.planner: byte lower bounds and analytic output numel
# ---------------------------------------------------------------------------


def test_planner_bytes_lower_bound_and_analytic_output_numel() -> None:
    lin = nn.Linear(7, 5, bias=True)
    lin_nb = nn.Linear(8, 4, bias=False)
    conv = nn.Conv2d(3, 6, 3, padding=1)
    relu = nn.ReLU()

    assert _quantized_bytes_lower_bound(lin, QuantScheme.FP32, 32) is None
    assert _quantized_bytes_lower_bound(nn.LayerNorm(4), QuantScheme.FP16, 32) is None
    assert _quantized_bytes_lower_bound(conv, QuantScheme.INT8_DYNAMIC, 32) is None
    assert _quantized_bytes_lower_bound(lin, QuantScheme.FP16, 32) == 7 * 5 * 2 + 5 * 2
    assert _quantized_bytes_lower_bound(lin_nb, QuantScheme.BF16, 32) == 8 * 4 * 2
    assert _quantized_bytes_lower_bound(conv, QuantScheme.INT8_STATIC_QDQ, 32) == 6 * 3 * 9 + 6 * 4 + 6 * 4
    assert _quantized_bytes_lower_bound(lin, QuantScheme.FP8_E4M3_QDQ, 32) == 35 + 8 + 20
    # Odd in_features pads to 8 for packed INT4
    assert _quantized_bytes_lower_bound(lin, QuantScheme.INT4_GROUPWISE, 32) == 5 * 4 + 5 * 1 * 2 + 20

    # Zero in_features & non-positive group size edge cases
    assert _quantized_bytes_lower_bound(lin, QuantScheme.INT4_GROUPWISE, 0) is None
    with pytest.warns(UserWarning, match="zero-element tensors"):
        lin_zero = nn.Linear(0, 4)
    assert _quantized_bytes_lower_bound(lin_zero, QuantScheme.INT4_GROUPWISE, 32) is None

    # _analytic_output_numel happy & boundary paths
    assert _analytic_output_numel(lin, torch.randn(2, 7)) == 10
    assert _analytic_output_numel(lin, torch.tensor(1.0)) is None
    assert _analytic_output_numel(conv, torch.randn(2, 3, 8, 8)) == 2 * 6 * 8 * 8
    assert _analytic_output_numel(conv, torch.randn(2, 3, 8)) is None
    assert _analytic_output_numel(relu, torch.randn(2, 3)) is None
    conv_bad = nn.Conv2d(3, 6, 10, padding=0)
    assert _analytic_output_numel(conv_bad, torch.randn(1, 3, 2, 2)) is None


# ---------------------------------------------------------------------------
# 3. ponnx.verifier: canonical summaries for all attribute/tensor types
# ---------------------------------------------------------------------------


def test_verifier_canonical_summaries_all_types(tmp_path: Path) -> None:
    vi_dyn = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 4])
    vs = _value_info_summary(vi_dyn)
    assert vs["dims"] == [("param", "B"), ("val", 4)]

    # External tensor summary without base_dir vs missing sidecar with base_dir
    ext_t = _ext_tensor("w_ext", [2, 2])
    es = _tensor_canonical_summary(ext_t)
    assert es["data_location"] == "EXTERNAL" and "external_data" in es
    with pytest.raises(FileNotFoundError, match="Missing external data sidecar"):
        _tensor_canonical_summary(ext_t, base_dir=tmp_path)

    # Sparse tensor + all AttributeProto types
    vals = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sv")
    idxs = numpy_helper.from_array(np.array([0], dtype=np.int64), "si")
    sp_t = helper.make_sparse_tensor(vals, idxs, [2])
    sp_s = _sparse_tensor_canonical_summary(sp_t)
    assert sp_s["dims"] == [2]

    sub_g = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["b"])],
        "sg",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
    )
    node = helper.make_node(
        "Custom",
        ["x"],
        ["y"],
        af=1.5,
        ai=7,
        as_="hi",
        afs=[1.0, 2.0],
        ais=[1, 2],
        ass=["a", "b"],
        at=vals,
        ats=[vals],
        asp=sp_t,
        asps=[sp_t],
        ag=sub_g,
        ags=[sub_g],
    )
    summaries = {a.name: _attribute_canonical_summary(a) for a in node.attribute}
    assert summaries["af"]["val"] == 1.5
    assert summaries["ai"]["val"] == 7
    assert summaries["as_"]["val"] == "hi"
    assert summaries["afs"]["val"] == [1.0, 2.0]
    assert summaries["ais"]["val"] == [1, 2]
    assert summaries["ass"]["val"] == ["a", "b"]
    assert summaries["at"]["type"] == AttributeProto.TENSOR
    assert len(summaries["ats"]["val"]) == 1
    assert summaries["asp"]["type"] == AttributeProto.SPARSE_TENSOR
    assert len(summaries["asps"]["val"]) == 1
    assert summaries["ag"]["type"] == AttributeProto.GRAPH
    assert len(summaries["ags"]["val"]) == 1


# ---------------------------------------------------------------------------
# 4. ponnx.onnx_importer: nested GRAPH/GRAPHS free inputs & sparse defs
# ---------------------------------------------------------------------------


def test_onnx_importer_nested_graph_attrs_and_sparse_defs() -> None:
    vals = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sp_v")
    idxs = numpy_helper.from_array(np.array([0], dtype=np.int64), "sp_i")
    sp_t = helper.make_sparse_tensor(vals, idxs, [2])
    inner_g = helper.make_graph(
        [helper.make_node("Add", ["outer_nested", "sp_v"], ["inner_out"])],
        "inner",
        [],
        [helper.make_tensor_value_info("inner_out", TensorProto.FLOAT, [1])],
        sparse_initializer=[sp_t],
    )
    mid_g = helper.make_graph(
        [
            helper.make_node("If", ["cond_mid"], ["mid_o1"], then_branch=inner_g, else_branch=inner_g),
            helper.make_node("CustomMulti", ["cond_mid"], ["mid_o2"], gs=[inner_g]),
        ],
        "mid",
        [],
        [helper.make_tensor_value_info("mid_o1", TensorProto.FLOAT, [1])],
    )
    free: list[str] = []
    _collect_subgraph_free_inputs(mid_g, free, set())
    assert "cond_mid" in free and "outer_nested" in free and "sp_v" not in free

    outer_node = helper.make_node("CustomMulti", ["cond_top"], ["top_out"], gs=[mid_g])
    chunk_g, chunk_in, chunk_out = _build_chunk_graph(
        [outer_node],
        site_id="s_nest",
        vi_map={
            "cond_top": helper.make_tensor_value_info("cond_top", TensorProto.BOOL, []),
            "cond_mid": helper.make_tensor_value_info("cond_mid", TensorProto.BOOL, []),
            "outer_nested": helper.make_tensor_value_info("outer_nested", TensorProto.FLOAT, [1]),
            "top_out": helper.make_tensor_value_info("top_out", TensorProto.FLOAT, [1]),
        },
        init_by_name={},
        outer_outputs={"top_out"},
        all_consumers={"top_out": 1},
    )
    assert "outer_nested" in chunk_in and chunk_out == ["top_out"]
    assert len(chunk_g.node) == 1


# ---------------------------------------------------------------------------
# 5. resolve.legality: asymmetric QDQ, inferred precisions, conv_fp16, checks
# ---------------------------------------------------------------------------


def test_legality_helpers_and_candidate_rejection_reasons() -> None:
    s_f32 = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")
    zp_zero = numpy_helper.from_array(np.array(0, dtype=np.int8), "zp0")
    zp_nz = numpy_helper.from_array(np.array(128, dtype=np.uint8), "zpnz")

    # Asymmetric QDQ: zero zp -> False, missing zp -> True, nonzero zp -> True, nested If -> True
    g_sym = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s", "zp0"], ["y"])],
        "sym", [], [], initializer=[s_f32, zp_zero],
    )
    assert _graph_has_asymmetric_qdq(g_sym) is False

    g_miss = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s", "missing_zp"], ["y"])],
        "miss", [], [], initializer=[s_f32],
    )
    assert _graph_has_asymmetric_qdq(g_miss) is True

    g_nz = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s", "zpnz"], ["y"])],
        "nz", [], [], initializer=[s_f32, zp_nz],
    )
    assert _graph_has_asymmetric_qdq(g_nz) is True

    g_nest_asym = helper.make_graph(
        [helper.make_node("If", ["c"], ["y"], then_branch=g_nz, else_branch=g_sym)],
        "nest_a", [], [],
    )
    assert _graph_has_asymmetric_qdq(g_nest_asym) is True

    # Inferred precisions & conv_fp16
    g_fp16_conv = helper.make_graph(
        [helper.make_node("Conv", ["xf16", "wf16"], ["yf16"])],
        "cf16",
        [helper.make_tensor_value_info("xf16", TensorProto.FLOAT16, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("yf16", TensorProto.FLOAT16, [1, 1, 2, 2])],
        initializer=[numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float16), "wf16")],
    )
    assert _graph_has_conv_fp16(g_fp16_conv) is True
    assert "fp16" in _graph_inferred_precisions(g_fp16_conv)

    g_dyn = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"])],
        "dg", [], [],
    )
    assert "int8_dynamic" in _graph_inferred_precisions(g_dyn)
    assert "int8_static_qdq" in _graph_inferred_precisions(g_sym)

    g_wrap = helper.make_graph(
        [helper.make_node("If", ["c"], ["yf16"], then_branch=g_fp16_conv, else_branch=g_dyn)],
        "wrap", [], [],
    )
    assert _graph_has_conv_fp16(g_wrap) is True
    assert {"fp16", "int8_dynamic"}.issubset(_graph_inferred_precisions(g_wrap))

    # _check_candidate_legality rejection branches
    prof = TargetBackendProfile.tensorrt_gpu()
    m_opset = helper.make_model(g_sym, ir_version=10, opset_imports=[helper.make_opsetid("", 99)])
    assert "opset version" in (_check_candidate_legality(m_opset, {}, prof, probed_precisions=None) or "")

    m_ok = helper.make_model(g_sym, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert "qdq_dialect" in (_check_candidate_legality(m_ok, {"qdq_dialect": "qoperator"}, prof, probed_precisions=None) or "")
    assert "qdq_symmetry" in (_check_candidate_legality(m_ok, {"qdq_symmetry": "asymmetric_static"}, prof, probed_precisions=None) or "")
    assert "ponnx_precision_candidates" in (_check_candidate_legality(m_ok, {"precision": "fp99"}, prof, probed_precisions=None) or "")
    assert "failed live probe_ep_capabilities" in (
        _check_candidate_legality(m_ok, {"precision": "fp16"}, prof, probed_precisions=frozenset()) or ""
    )
    assert "inferred graph precision" in (
        _check_candidate_legality(m_ok, {}, prof, probed_precisions=frozenset()) or ""
    )

    m_cf16 = helper.make_model(g_fp16_conv, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    bad_probe = EpProbeResult(
        ep_name="TensorrtExecutionProvider",
        active=True,
        supports_fp16=True,
        supports_conv_fp16=False,
        supports_int8_static_qdq=True,
        supports_int8_per_channel=False,
        supports_int8_asymmetric_qdq=False,
    )
    assert "supports_conv_fp16=False" in (
        _check_candidate_legality(m_cf16, {}, prof, probed_precisions=None, probe_res=bad_probe) or ""
    )
    m_asym = helper.make_model(g_nz, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert "supports_int8_asymmetric_qdq=False" in (
        _check_candidate_legality(m_asym, {}, prof, probed_precisions=None, probe_res=bad_probe) or ""
    )


# ---------------------------------------------------------------------------
# 6. structure.specializer: live-link revalidation helpers
# ---------------------------------------------------------------------------


def test_specializer_live_link_revalidation_helpers() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    sq = g.call_function(torch.pow, args=(x, 2))
    mean = g.call_function(torch.mean, args=(sq, -1, True))
    inv = g.call_function(torch.rsqrt, args=(mean,))
    mul = g.call_function(torch.mul, args=(x, inv))
    g.output(mul)

    chain = _DecomposedRMSNormChain(
        mean_node=mean,
        square_node=sq,
        square_base_operand=x,
        base_core=x,
        eps_add_node=None,
        eps_kind="absent",
        eps_value=None,
        sqrt_node=None,
        inv_node=inv,
        effective_inv=inv,
        inv_scale=None,
        mulback_node=mul,
        base_operand=x,
        internal_nodes=(sq, mean, inv, mul),
        successors={},
    )
    assert _rms_chain_still_present(chain) is True
    # Corrupting mean's input breaks live-link validation
    mean.args = (x,)
    assert _rms_chain_still_present(chain) is False
    # Re-pointing mean to a non-Node breaks validation too
    mean.args = (1.0,)
    assert _rms_chain_still_present(chain) is False

    # RoPE completion live-base + still-present
    g2 = fx.Graph()
    q = g2.placeholder("q")
    lo = g2.call_function(torch.narrow, args=(q, -1, 0, 2))
    hi = g2.call_function(torch.narrow, args=(q, -1, 2, 2))
    neg = g2.call_function(torch.neg, args=(hi,))
    cat = g2.call_function(torch.cat, args=([neg, lo], -1))
    ms = g2.call_function(torch.mul, args=(cat, q))
    mc = g2.call_function(torch.mul, args=(q, q))
    add = g2.call_function(torch.add, args=(mc, ms))
    g2.output(add)
    comp = _RopeCatCompletion(
        cat_node=cat,
        base=q,
        lo_part=lo,
        hi_part=hi,
        neg_node=neg,
        form="slice",
        chunk_node=None,
        neg_first=True,
        mul_sin_node=ms,
        mul_cos_node=mc,
        add_node=add,
    )
    assert _rope_completion_live_base(comp) is q
    assert _rope_completion_still_present(comp) is True
    cat.args = (123,)
    assert _rope_completion_still_present(comp) is False

    # Rebuild rope slice-write groups drops erased / non-slice writes cleanly
    g3 = fx.Graph()
    dst = g3.placeholder("dst")
    val = g3.call_function(torch.sin, args=(dst,))
    cp = g3.call_method("copy_", args=(dst, val))
    g3.output(cp)
    info = _SliceInfo(base=dst, dim=-1, start=0, end=2, step=1)
    grp = _RopeSliceWriteGroup(
        base=dst,
        dim=-1,
        writes=(_RopeSliceWrite(copy_node=cp, dest_slice=dst, info=info, value=val),),
    )
    # dst is a placeholder, not a slice, so rebuilt list is empty
    assert _rebuild_rope_groups_from_shared([grp]) == []


# ---------------------------------------------------------------------------
# 7. Wave 2: corpus_audit, cpp_runner, schema, pipeline, choice_partitioner, oracle
# ---------------------------------------------------------------------------


def test_corpus_audit_evaluate_ort_parity_paths(tmp_path: Path) -> None:
    from markat.ponnx.corpus_audit import _evaluate_ort_parity
    from markat.ponnx.external_data import write_model_external_streaming

    class _EmptyMod(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[()]:
            return ()

    class _IdMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _BoolMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x > 0.0

    class _TwoOutMod(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x, x

    x = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    m_id = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "id_a",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ok_e, _, _, _, err_e = _evaluate_ort_parity(_EmptyMod(), m_id, (x,), atol=1e-4, rtol=1e-4, min_sqnr_db=40.0, min_cosine=0.99)
    assert not ok_e and "no tensor outputs" in (err_e or "")

    ok_c, _, _, _, err_c = _evaluate_ort_parity(_TwoOutMod(), m_id, (x,), atol=1e-4, rtol=1e-4, min_sqnr_db=40.0, min_cosine=0.99)
    assert not ok_c and "count mismatch" in (err_c or "")

    m_bool = helper.make_model(
        helper.make_graph(
            [helper.make_node("Greater", ["x", "z"], ["y"])],
            "b_a",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.BOOL, [1, 2])],
            initializer=[numpy_helper.from_array(np.array(0.0, dtype=np.float32), "z")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ok_b, _, _, _, err_b = _evaluate_ort_parity(_BoolMod(), m_bool, (x,), atol=1e-4, rtol=1e-4, min_sqnr_db=40.0, min_cosine=0.99)
    assert ok_b and err_b is None

    # External-data path in _evaluate_ort_parity
    m_mm = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "mm_a",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ext_p = tmp_path / "aud.onnx"
    write_model_external_streaming(m_mm, ext_p)
    import onnx

    m_ext = onnx.load(str(ext_p), load_external_data=False)
    ok_ext, max_d, _, _, err_ext = _evaluate_ort_parity(
        _IdMod(), m_ext, (x,), atol=1e-5, rtol=1e-5, min_sqnr_db=60.0, min_cosine=0.9999, base_dir=tmp_path
    )
    assert ok_ext and err_ext is None and max_d == 0.0

    # Tolerance failure
    m_bad = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "b"], ["y"])],
            "bad_a",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[numpy_helper.from_array(np.array([1.0, 1.0], dtype=np.float32), "b")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ok_tol, max_tol, _, _, _ = _evaluate_ort_parity(
        _IdMod(), m_bad, (x,), atol=1e-4, rtol=1e-4, min_sqnr_db=40.0, min_cosine=0.99
    )
    assert not ok_tol and max_tol == pytest.approx(1.0)


def test_cpp_runner_schema_pipeline_and_choice_partitioner_edges(tmp_path: Path) -> None:
    from markat.benchmark.oracle import MockRuntimeOracle
    from markat.egraph.choice_partitioner import _canonicalize_choice_arg, _canonicalize_module_sig
    from markat.ponnx.schema import (
        _ValidationState,
        _validate_attribute,
        _validate_external_tensor,
    )
    from markat.resolve.cache import HardwareFingerprint
    from markat.resolve.pipeline import _validate_caller_oracle_ep, synthesize_ponnx_input_feed
    from markat.robotics.cpp_runner import (
        _format_cpp_float32_literal,
        _validate_f32_finite,
        emit_cpp20_runner_header,
    )

    # cpp_runner edge errors
    with pytest.raises(ValueError, match="finite"):
        _format_cpp_float32_literal(float("inf"))
    with pytest.raises(ValueError, match="finite"):
        _validate_f32_finite("dt", float("nan"))
    with pytest.raises(TypeError, match="mapping"):
        emit_cpp20_runner_header("not_a_dict")
    with pytest.raises(ValueError, match="sequence"):
        emit_cpp20_runner_header({"num_steps": 2, "dt": 0.5, "scene_inputs": "bad", "scene_cache_tensors": []})
    with pytest.raises(ValueError, match="underflows"):
        emit_cpp20_runner_header({"num_steps": 2, "dt": 1e-60, "scene_cache_tensors": []})

    # schema validation for external tensor + sparse/graph attrs
    st = _ValidationState()
    ext_trav = _ext_tensor("wt", [2, 2], loc="../escape.bin")
    _validate_external_tensor(ext_trav, tmp_path, "loc", st)
    assert any(i.code == "INVALID_EXTERNAL_DATA_PATH" for i in st.issues)

    st2 = _ValidationState()
    ext_miss = _ext_tensor("wm", [2, 2], loc="nope.bin")
    _validate_external_tensor(ext_miss, tmp_path, "loc", st2)
    assert any(i.code == "MISSING_EXTERNAL_DATA_FILE" for i in st2.issues)

    small_bin = tmp_path / "small.bin"
    small_bin.write_bytes(b"1234")
    st3 = _ValidationState()
    _validate_external_tensor(_ext_tensor("wo", [2, 2], loc="small.bin"), tmp_path, "loc", st3)
    assert any(i.code == "EXTERNAL_DATA_OUT_OF_BOUNDS" for i in st3.issues)

    vals = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sv")
    idxs = numpy_helper.from_array(np.array([0], dtype=np.int64), "si")
    sp_t = helper.make_sparse_tensor(vals, idxs, [2])
    sub_g = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["b"])],
        "sg",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
    )
    node = helper.make_node("Custom", ["x"], ["y"], ts=[ext_miss], sp=sp_t, sps=[sp_t], g=sub_g, gs=[sub_g])
    st4 = _ValidationState()
    for a in node.attribute:
        _validate_attribute(a, "node", tmp_path, st4)
    assert any(i.code == "MISSING_EXTERNAL_DATA_FILE" for i in st4.issues)

    # pipeline validation edges
    m_str = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["s"], ["o"])],
            "s_g",
            [helper.make_tensor_value_info("s", TensorProto.STRING, [1])],
            [helper.make_tensor_value_info("o", TensorProto.STRING, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    with pytest.raises(ValueError, match="unsupported ONNX elem_type"):
        synthesize_ponnx_input_feed(m_str)
    fake_cached = SimpleNamespace(
        fingerprint=HardwareFingerprint.detect(ep_name="CPUExecutionProvider"),
        oracle=MockRuntimeOracle(),
    )
    assert _validate_caller_oracle_ep(fake_cached, "CPUExecutionProvider") is None
    with pytest.raises(ValueError, match="does not match"):
        _validate_caller_oracle_ep(
            SimpleNamespace(ep_name="CUDAExecutionProvider", benchmark=lambda *_a: None),
            "CPUExecutionProvider",
        )

    # choice_partitioner canonicalizers
    g_cp = fx.Graph()
    n_ext = g_cp.placeholder("ext")
    assert _canonicalize_choice_arg(n_ext, {}, {}) == "X:placeholder:ext"
    assert _canonicalize_choice_arg(slice(0, 4, 2), {}, {}) == ("slice", 0, 4, 2)
    assert "object" in _canonicalize_choice_arg(object(), {}, {})

    class _Cyc(nn.Module):
        pass

    cm = _Cyc()
    sig_seen = {id(cm)}
    cyc_sig = _canonicalize_module_sig(cm, sig_seen)
    assert cyc_sig[0].endswith("._Cyc") and cyc_sig[1] == "cycle"


def test_oracle_jaxort_layernorm_dtypes_and_digest_fallback() -> None:
    from markat.benchmark import oracle as oracle_mod

    for elem_t in (TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.BFLOAT16, TensorProto.FLOAT):
        g = helper.make_graph(
            [helper.make_node("LayerNormalization", ["x", "s", "b"], ["y"], axis=-1, epsilon=1e-9)],
            f"ln_{elem_t}",
            [helper.make_tensor_value_info("x", elem_t, [1, 4])],
            [helper.make_tensor_value_info("y", elem_t, [1, 4])],
        )
        m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
        out = oracle_mod._lower_unsupported_ops_for_jaxort(m)
        assert not any(n.op_type == "LayerNormalization" for n in out.graph.node)

    # _get_compiled_callable falls back to _stream_model_hash when SerializeToString fails
    jo = oracle_mod.JaxXlaOracle(backend="cpu")
    g_id = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "dig_fb",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m_id = helper.make_model(g_id, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])

    class _UnserializableModel:
        ir_version = m_id.ir_version
        producer_name = ""
        producer_version = ""
        domain = ""
        model_version = 0
        doc_string = ""
        opset_import = m_id.opset_import
        metadata_props = m_id.metadata_props
        graph = m_id.graph
        functions = m_id.functions

        def SerializeToString(self, deterministic: bool = False) -> bytes:
            raise ValueError("exceeds 2 GiB")

    setattr(jo, "_lower_onnx_to_jax", lambda *_a, **_kw: (lambda x: x))
    fake_jax = SimpleNamespace(jit=lambda fn: fn)
    fn = jo._get_compiled_callable(_UnserializableModel(), fake_jax, "jaxonnxruntime", None, [np.zeros((1, 2), dtype=np.float32)], "cpu")
    assert fn(7) == 7


# ---------------------------------------------------------------------------
# 8. Wave 3: external_data spill, profiles YAML errors, folding offsets,
#            materializer overflow, specializer rope live-links, verifier
# ---------------------------------------------------------------------------


def test_external_data_spill_all_attr_types_and_missing_sidecar(tmp_path: Path) -> None:
    from markat.ponnx.external_data import DiskBackedWorkspace

    big_w = numpy_helper.from_array(np.ones((256, 256), dtype=np.float32), "big_w")
    small_w = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "small_w")
    sp_v = numpy_helper.from_array(np.ones((256, 256), dtype=np.float32).reshape(-1), "sp_v")
    sp_i = numpy_helper.from_array(np.arange(256 * 256, dtype=np.int64), "sp_i")
    sp_big = helper.make_sparse_tensor(sp_v, sp_i, [256 * 256])
    sp_sv = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sp_sv")
    sp_si = numpy_helper.from_array(np.array([0], dtype=np.int64), "sp_si")
    sp_small = helper.make_sparse_tensor(sp_sv, sp_si, [2])
    sub_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "sg",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
        initializer=[big_w],
    )
    sub_g.metadata_props.add(key="gk", value="gv")
    c_node = helper.make_node(
        "Custom",
        ["x"],
        ["y"],
        t_big=big_w,
        t_small=small_w,
        ts_mix=[big_w, small_w],
        sp_big=sp_big,
        sp_small=sp_small,
        sps=[sp_big, sp_small],
        g=sub_g,
        gs=[sub_g],
        i_attr=3,
    )
    c_node.metadata_props.add(key="nk", value="nv")
    m = helper.make_model(
        helper.make_graph(
            [c_node],
            "spill_full",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
            initializer=[big_w, small_w],
            sparse_initializer=[sp_big, sp_small],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    with DiskBackedWorkspace() as ws:
        spilled = ws.spill_inline_model(m)
        t_big_attr = next(a for a in spilled.graph.node[0].attribute if a.name == "t_big")
        assert t_big_attr.t.data_location == TensorProto.EXTERNAL
        # Missing external sidecar without source_dir raises FileNotFoundError
        m_miss = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "miss_ext",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
                initializer=[_ext_tensor("w_m", [2, 2], loc="absent.bin")],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 18)],
        )
        with pytest.raises(FileNotFoundError, match="Missing external data sidecar"):
            ws.spill_inline_model(m_miss)


def test_profiles_yaml_cross_field_and_folding_offset_and_materializer_overflow(tmp_path: Path) -> None:
    from markat.backends.profiles import load_target_capability_yaml
    from markat.passes.folding import _extract_offset_vector
    from markat.ponnx.external_data import ExternalWeightStore
    from markat.ponnx.materializer import _fp32_tensor_overflows_fp16

    def _write_yaml(name: str, text: str) -> Path:
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return p

    with pytest.raises(ValueError, match="non-empty string"):
        load_target_capability_yaml(
            _write_yaml("bad_name.yaml", "name: '  '\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n")
        )
    with pytest.raises(ValueError, match="Duplicate ponnx precision"):
        load_target_capability_yaml(
            _write_yaml(
                "dup_prec.yaml",
                "name: t\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
                "conv_dtypes: [float32, float16]\nmatmul_dtypes: [float32, float16]\n"
                "allowed_schemes: [fp32, fp16]\nponnx_precision_candidates: [fp16, fp16]\n",
            )
        )
    with pytest.raises(ValueError, match="Invalid ponnx precision"):
        load_target_capability_yaml(
            _write_yaml(
                "inv_prec.yaml",
                "name: t\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
                "ponnx_precision_candidates: [fp99]\n",
            )
        )
    with pytest.raises(ValueError, match="requires 'bfloat16'"):
        load_target_capability_yaml(
            _write_yaml(
                "bf16_mm.yaml",
                "name: t\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
                "matmul_dtypes: [float32]\nallowed_schemes: [fp32, bf16]\n"
                "ponnx_precision_candidates: [bf16]\n",
            )
        )
    with pytest.raises(ValueError, match="allow_dynamic_quant=False conflicts"):
        load_target_capability_yaml(
            _write_yaml(
                "dyn_off.yaml",
                "name: t\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
                "int8_kernels: true\nallow_dynamic_quant: false\n"
                "allowed_schemes: [fp32, int8_dynamic]\n",
            )
        )

    class _OffMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s1", torch.tensor(2.0))
            self.register_buffer("vec", torch.tensor([1.0, 2.0, 3.0]))
            self.register_buffer("inf_t", torch.tensor([float("inf"), 1.0, 2.0]))
            self.register_buffer("bad_len", torch.tensor([1.0, 2.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.s1 + self.vec + self.inf_t + self.bad_len

    gm = fx.symbolic_trace(_OffMod())
    by_target = {str(n.target): n for n in gm.graph.nodes if n.op == "get_attr"}
    assert _extract_offset_vector(gm, float("inf"), 3, 2, 1, torch.float32, torch.device("cpu")) is None
    sc = _extract_offset_vector(gm, 1.5, 3, 2, 1, torch.float32, torch.device("cpu"))
    assert sc is not None and torch.allclose(sc, torch.full((3,), 1.5))
    t_s = _extract_offset_vector(gm, by_target["s1"], 3, 2, 1, torch.float32, torch.device("cpu"))
    assert t_s is not None and torch.allclose(t_s, torch.full((3,), 2.0))
    t_v = _extract_offset_vector(gm, by_target["vec"], 3, 2, 1, torch.float32, torch.device("cpu"))
    assert t_v is not None and torch.allclose(t_v, torch.tensor([1.0, 2.0, 3.0]))
    assert _extract_offset_vector(gm, by_target["inf_t"], 3, 2, 1, torch.float32, torch.device("cpu")) is None
    assert _extract_offset_vector(gm, by_target["bad_len"], 3, 2, 1, torch.float32, torch.device("cpu")) is None
    assert _extract_offset_vector(gm, "not_offset", 3, 2, 1, torch.float32, torch.device("cpu")) is None

    dummy_g = helper.make_graph([], "g", [], [])
    store = ExternalWeightStore(dummy_g, base_dir=tmp_path, derived_path=tmp_path / "der.bin")
    der_ovf = store.store_derived("d_ovf", torch.tensor([1e6], dtype=torch.float32))
    der_int = store.store_derived("d_int", torch.tensor([1, 2], dtype=torch.int64))
    assert _fp32_tensor_overflows_fp16(der_ovf, weight_store=store) is True
    assert _fp32_tensor_overflows_fp16(der_int, weight_store=store) is False
    assert _fp32_tensor_overflows_fp16(_ext_tensor("e_none", [2]), base_dir=None) is False
    assert _fp32_tensor_overflows_fp16(numpy_helper.from_array(np.array([1, 2], dtype=np.int32), "ii")) is False


def test_specializer_rope_still_present_and_verifier_fidelity_edges() -> None:
    from markat.ponnx.verifier import _compute_output_fidelity
    from markat.structure.specializer import _RopeCatCompletion, _rope_completion_still_present

    g = fx.Graph()
    q = g.placeholder("q")
    other = g.placeholder("other")
    lo = g.call_function(torch.narrow, args=(q, -1, 0, 2))
    hi = g.call_function(torch.narrow, args=(q, -1, 2, 2))
    neg = g.call_function(torch.neg, args=(hi,))
    cat = g.call_function(torch.cat, args=([neg, lo], -1))
    ms = g.call_function(torch.mul, args=(cat, q))
    mc = g.call_function(torch.mul, args=(q, q))
    add = g.call_function(torch.add, args=(mc, ms))
    g.output(add)
    comp = _RopeCatCompletion(
        cat_node=cat, base=q, lo_part=lo, hi_part=hi, neg_node=neg,
        form="slice", chunk_node=None, neg_first=True,
        mul_sin_node=ms, mul_cos_node=mc, add_node=add,
    )
    cat.args = ([other, lo], -1)
    assert _rope_completion_still_present(comp) is False
    cat.args = ([neg, lo], -1)
    ms.args = (other, q)
    assert _rope_completion_still_present(comp) is False
    ms.args = (cat, q)
    add.args = (mc, other)
    assert _rope_completion_still_present(comp) is False
    add.args = (other, ms)
    assert _rope_completion_still_present(comp) is False
    add.args = (mc, ms)
    mc.args = (other, other)
    assert _rope_completion_still_present(comp) is False
    mc.args = (q, q)
    add.replace_all_uses_with(other)
    g.erase_node(add)
    assert _rope_completion_still_present(comp) is False

    huge = np.array([1e308, -1e308], dtype=np.float64)
    _, err_ovf = _compute_output_fidelity([huge], [-huge])
    assert "non-finite" in err_ovf


# ---------------------------------------------------------------------------
# 9. Wave 4: oracle _lower_unsupported_ops_for_jaxort, materializer cast pairs,
#            exporter FP32-norm Range/ConstantOfShape, canonicalize fft2
# ---------------------------------------------------------------------------


def test_oracle_jaxort_const_folding_slice_ge_where_and_split() -> None:
    from markat.benchmark import oracle as oracle_mod

    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_i"], value_int=0),
            helper.make_node("Constant", [], ["c_is"], value_ints=[0]),
            helper.make_node("Constant", [], ["c_is2"], value_ints=[1]),
            helper.make_node("Constant", [], ["c_f"], value_float=1.0),
            helper.make_node("Constant", [], ["c_fs"], value_floats=[1.0, 2.0]),
            helper.make_node("Concat", ["c_is", "c_is2"], ["c_cat"], axis=0),
            helper.make_node("Concat", ["c_is", "c_fs"], ["c_cat_bad"], axis=5),
            helper.make_node("Unsqueeze", ["c_is", "c_is"], ["c_unsq_in"]),
            helper.make_node("Unsqueeze", ["c_is"], ["c_unsq_attr"], axes=[0]),
            helper.make_node("Squeeze", ["c_unsq_in", "c_is"], ["c_sq_in"]),
            helper.make_node("Squeeze", ["c_unsq_attr"], ["c_sq_attr"], axes=[0]),
            helper.make_node("Constant", [], ["big_end"], value_ints=[2**40]),
            helper.make_node("Constant", [], ["neg_start"], value_ints=[-(2**40)]),
            helper.make_node("Slice", ["x", "neg_start", "big_end"], ["sl_o"]),
            helper.make_node("Slice", ["c_cat", "c_is", "c_is2", "c_is"], ["sl_const"]),
            helper.make_node("GreaterOrEqual", ["sl_o", "x"], ["ge_o"]),
            helper.make_node("Where", ["ge_o", "sl_o", "x"], ["wh_o"]),
            helper.make_node("Split", ["wh_o"], ["sp0", "sp1"], axis=-1, num_outputs=2),
            helper.make_node("ArgMax", ["sp0"], ["am_o"], axis=-1),
            helper.make_node("Add", ["sp0", "sp1"], ["y"]),
        ],
        "jax_full",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    out = oracle_mod._lower_unsupported_ops_for_jaxort(m)
    ops = [n.op_type for n in out.graph.node]
    assert "GreaterOrEqual" not in ops
    assert "Less" in ops and "Not" in ops
    # Slice with huge int64 bounds must be clamped into int32 range.
    sl_node = next(n for n in out.graph.node if n.op_type == "Slice" and n.output == ["sl_o"])
    clamped_init = {i.name: numpy_helper.to_array(i) for i in out.graph.initializer}
    assert int(np.asarray(clamped_init[sl_node.input[1]]).reshape(-1)[0]) >= -2147483648
    assert int(np.asarray(clamped_init[sl_node.input[2]]).reshape(-1)[0]) <= 2147483647


def test_materializer_eliminate_redundant_cast_pairs_all_passes() -> None:
    from markat.ponnx.materializer import _eliminate_redundant_cast_pairs

    shp_t = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "shp_t")
    val_f32 = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "val_f32")
    g = helper.make_graph(
        [
            # ConstantOfShape consumed by FP16 entry cast + Shape consumer
            helper.make_node("ConstantOfShape", ["shp_t"], ["cos_f32"], value=val_f32),
            helper.make_node("Cast", ["cos_f32"], ["cos_h"], to=TensorProto.FLOAT16),
            helper.make_node("Shape", ["cos_f32"], ["cos_shp"]),
            # Dead Constant + dead ConstantOfShape
            helper.make_node("Constant", [], ["dead_c"], value=val_f32),
            helper.make_node("ConstantOfShape", ["shp_t"], ["dead_cos"]),
            # Exit cast consumed only by Shape -> redirected & dropped
            helper.make_node("Cast", ["x_h"], ["x_exit_f32"], to=TensorProto.FLOAT),
            helper.make_node("Shape", ["x_exit_f32"], ["x_shp"]),
            # Identity cast fp16 -> fp16 and lossless roundtrip fp16 -> fp32 -> fp16
            helper.make_node("Cast", ["x_h"], ["x_id_h"], to=TensorProto.FLOAT16),
            helper.make_node("Cast", ["x_id_h"], ["x_up_f32"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["x_up_f32"], ["x_rt_h"], to=TensorProto.FLOAT16),
            helper.make_node("Add", ["cos_h", "x_rt_h"], ["y"]),
        ],
        "elim_all",
        [helper.make_tensor_value_info("x_h", TensorProto.FLOAT16, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2])],
        initializer=[shp_t],
    )
    removed = _eliminate_redundant_cast_pairs(g)
    assert removed >= 5
    outs = {o for n in g.node for o in n.output}
    assert "dead_c" not in outs and "dead_cos" not in outs
    assert "x_id_h" not in outs and "x_rt_h" not in outs


def test_exporter_whole_site_fp32_norm_range_and_cos_no_value() -> None:
    from markat.ponnx.exporter import _build_whole_site_precision_candidate

    i_start = numpy_helper.from_array(np.array(0.0, dtype=np.float32), "i_start")
    i_limit = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "i_limit")
    i_delta = numpy_helper.from_array(np.array(1.0, dtype=np.float32), "i_delta")
    k_val = numpy_helper.from_array(np.array([2], dtype=np.int64), "k_val")
    gamma = numpy_helper.from_array(np.ones((2,), dtype=np.float32), "gamma")
    beta = numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "beta")
    g = helper.make_graph(
        [
            helper.make_node("ConstantOfShape", ["k_val"], ["cos_empty"]),
            helper.make_node("Cast", ["k_val"], ["k_f32"], to=TensorProto.FLOAT),
            helper.make_node("LayerNormalization", ["x", "gamma", "beta"], ["ln_o"], axis=-1),
            helper.make_node("Cast", ["ln_o"], ["ln_up"], to=TensorProto.FLOAT),
            helper.make_node("Range", ["i_start", "ln_up", "i_delta"], ["rg_o"]),
            helper.make_node("Add", ["cos_empty", "k_f32"], ["sum_c"]),
            helper.make_node("Add", ["sum_c", "ln_o"], ["y"]),
        ],
        "fp32_norm_site",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[i_start, i_limit, i_delta, k_val, gamma, beta],
    )
    cand = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={},
        recipe_table={},
        site_recipes={},
        site_id="s_norm",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"gamma", "beta"},
    )
    assert cand is not None
    # ConstantOfShape without value attr must receive a FLOAT16 value attr.
    cos_node = next(n for n in cand.node if n.op_type == "ConstantOfShape")
    assert cos_node.attribute[0].t.data_type == TensorProto.FLOAT16
    # LayerNormalization stays FP32 with an FP32 Cast boundary.
    assert any(n.op_type == "LayerNormalization" for n in cand.node)


def test_canonicalize_fft2_einsum_mul_and_irfft2() -> None:
    from markat.ir.canonicalize import _canonicalize_fft2

    class _FFTMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = torch.fft.rfft2(x, norm="ortho")
            z2 = torch.einsum("bhw,bhw->bhw", z, z)
            z3 = z2 * z
            return torch.fft.irfft2(z3, norm="ortho")

    gm = fx.symbolic_trace(_FFTMod())
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (1, 4, 4)
    events = _canonicalize_fft2(gm, gm.graph, None)
    assert len(events) >= 1
    targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
    assert torch.fft.rfft2 not in targets and torch.fft.irfft2 not in targets


# ---------------------------------------------------------------------------
# 10. Wave 5: materializer recipes, folding parallel conv2d, exporter
#             external subgraph fallback, stage2 disk-backed & in-memory,
#             oracle create_oracle / HIL spill / trtexec stdout
# ---------------------------------------------------------------------------


def test_materializer_evaluate_recipe_entry_all_ops_and_errors() -> None:
    from markat.egraph.lazy_weights import WeightRecipeEvaluator
    from markat.ponnx.materializer import _evaluate_recipe_entry
    from markat.ponnx.schema import WeightRecipe, WeightRecipeTable

    w_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    w_b = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32)
    s_ok = torch.tensor([2.0, 3.0], dtype=torch.float32)
    s_bad = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ev = WeightRecipeEvaluator({"wa": w_a, "wb": w_b, "s_ok": s_ok, "s_bad": s_bad})
    table = WeightRecipeTable(
        recipes={
            "r_ref": WeightRecipe(op="w_ref", inputs=("wa",)),
            "r_f16": WeightRecipe(op="w_cast_fp16", inputs=("r_ref",)),
            "r_bf16": WeightRecipe(op="w_cast_bf16", inputs=("wa",)),
            "r_neg": WeightRecipe(op="w_neg", inputs=("wa",)),
            "r_mm": WeightRecipe(op="w_matmul", inputs=("wa", "wb")),
            "r_add": WeightRecipe(op="w_add", inputs=("wa", "wb")),
            "r_sub": WeightRecipe(op="w_sub", inputs=("wa", "wb")),
            "r_mul": WeightRecipe(op="w_mul", inputs=("wa", "wb")),
            "r_div": WeightRecipe(op="w_div", inputs=("wa", "wb")),
            "r_sc": WeightRecipe(op="w_scale", inputs=("wa", "s_ok"), params={"axis": -1}),
            "r_sc_oob": WeightRecipe(op="w_scale", inputs=("wa", "s_ok"), params={"axis": 5}),
            "r_sc_len": WeightRecipe(op="w_scale", inputs=("wa", "s_bad"), params={"axis": 0}),
            "r_tr": WeightRecipe(op="w_transpose", inputs=("wa",), params={"perm": [1, 0]}),
            "r_rs": WeightRecipe(op="w_reshape", inputs=("wa",), params={"shape": [4]}),
            "r_cyc": WeightRecipe(op="w_neg", inputs=("r_cyc",)),
        }
    )
    memo: dict[str, torch.Tensor] = {}
    ids: dict[str, int] = {}
    assert _evaluate_recipe_entry("r_f16", table, ev, memo, ids).dtype == torch.float16
    assert _evaluate_recipe_entry("r_bf16", table, ev, memo, ids).dtype == torch.bfloat16
    assert torch.allclose(_evaluate_recipe_entry("r_neg", table, ev, memo, ids), -w_a)
    assert torch.allclose(_evaluate_recipe_entry("r_mm", table, ev, memo, ids), w_a @ w_b)
    assert torch.allclose(_evaluate_recipe_entry("r_add", table, ev, memo, ids), w_a + w_b)
    assert torch.allclose(_evaluate_recipe_entry("r_sub", table, ev, memo, ids), w_a - w_b)
    assert torch.allclose(_evaluate_recipe_entry("r_mul", table, ev, memo, ids), w_a * w_b)
    assert _evaluate_recipe_entry("r_sc", table, ev, memo, ids).shape == (2, 2)
    assert _evaluate_recipe_entry("r_tr", table, ev, memo, ids).shape == (2, 2)
    assert _evaluate_recipe_entry("r_rs", table, ev, memo, ids).shape == (4,)
    assert torch.isinf(_evaluate_recipe_entry("r_div", table, ev, memo, ids)).any()
    with pytest.raises(ValueError, match="out of bounds"):
        _evaluate_recipe_entry("r_sc_oob", table, ev, memo, ids)
    with pytest.raises(ValueError, match="does not match"):
        _evaluate_recipe_entry("r_sc_len", table, ev, memo, ids)
    with pytest.raises(ValueError, match="Cyclic weight recipe"):
        _evaluate_recipe_entry("r_cyc", table, ev, memo, ids)


def test_folding_collapse_parallel_conv2d_variants() -> None:
    from markat.passes.folding import _collapse_parallel_conv2d

    class _ParConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)
            self.c1 = nn.Conv2d(2, 2, 1, padding=0)
            self.bn = nn.BatchNorm2d(2).eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.c3(x) + self.c1(x)
            y2 = y + self.bn(y)
            return y2

    m_par = _ParConv().eval()
    gm = fx.symbolic_trace(m_par)
    mods = dict(gm.named_modules())
    x = torch.randn(1, 2, 4, 4)
    with torch.no_grad():
        ref = m_par(x)
    events = _collapse_parallel_conv2d(gm, mods)
    gm.recompile()
    assert len(events) >= 1
    with torch.no_grad():
        out = gm(x)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)

    class _ParIdentity(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c3(x) + x

    mi = _ParIdentity().eval()
    gmi = fx.symbolic_trace(mi)
    ev_i = _collapse_parallel_conv2d(gmi, dict(gmi.named_modules()))
    gmi.recompile()
    assert len(ev_i) == 1
    with torch.no_grad():
        assert torch.allclose(gmi(x), mi(x), atol=1e-4, rtol=1e-4)

    class _ParTrainBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)
            self.bn = nn.BatchNorm2d(2).train()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c3(x) + self.bn(x)

    mt = _ParTrainBN()
    gmt = fx.symbolic_trace(mt)
    assert _collapse_parallel_conv2d(gmt, dict(gmt.named_modules())) == []


def test_exporter_subgraph_temp_external_and_legacy_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.ponnx import exporter as exp_mod

    class _TinyMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.matmul(x, w)

    gm = fx.symbolic_trace(_TinyMod().eval())
    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    x_ex = torch.ones(1, 2)
    w_ex = torch.eye(2)
    g_dyn = exp_mod._export_subgraph_to_onnx(
        gm, ["w"], [x_ex], [w_ex], 18, "t_ext_dyn", downcast_fp64_trig=True
    )
    assert any(n.op_type == "MatMul" for n in g_dyn.node)

    orig_export = torch.onnx.export

    def _fail_dynamo(*args: object, **kwargs: object) -> object:
        if kwargs.get("dynamo") is True:
            raise RuntimeError("forced dynamo failure")
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", _fail_dynamo)
    with pytest.warns(RuntimeWarning, match="falling back to legacy TorchScript exporter"):
        g_leg = exp_mod._export_subgraph_to_onnx(
            gm, ["w"], [x_ex], [w_ex], 18, "t_ext_leg"
        )
    assert any(n.op_type == "MatMul" for n in g_leg.node)


def test_stage2_disk_backed_and_in_memory_branches() -> None:
    from markat.benchmark.oracle import compute_latency_stats
    from markat.ponnx.external_data import DiskBackedWorkspace
    from markat.ponnx.schema import make_choice_site_node
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.resolve.stage2 import resolve_whole_graph

    def _make_site(sid: str, gid: str, inp: str, out: str) -> object:
        c0 = helper.make_graph(
            [helper.make_node("Identity", [inp], [out])],
            f"{sid}_c0",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 2])],
        )
        # c1: parity-failing (adds 100.0)
        c1_b = numpy_helper.from_array(np.array([100.0, 100.0], dtype=np.float32), f"{sid}_b1")
        c1 = helper.make_graph(
            [
                helper.make_node("Constant", [], [f"{sid}_bc1"], value=c1_b),
                helper.make_node("Add", [inp, f"{sid}_bc1"], [out]),
            ],
            f"{sid}_c1",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 2])],
        )
        # c2: parity-passing (adds 0.0)
        c2_b = numpy_helper.from_array(np.array([0.0, 0.0], dtype=np.float32), f"{sid}_b2")
        c2 = helper.make_graph(
            [
                helper.make_node("Constant", [], [f"{sid}_bc2"], value=c2_b),
                helper.make_node("Add", [inp, f"{sid}_bc2"], [out]),
            ],
            f"{sid}_c2",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 2])],
        )
        return make_choice_site_node(
            site_id=sid,
            choice_group_id=gid,
            candidates=[c0, c1, c2],
            candidate_meta=[
                {"precision": "fp32", "is_baseline": True},
                {"precision": "fp16"},
                {"precision": "fp16"},
            ],
            inputs=[inp],
            outputs=[out],
        )

    s0 = _make_site("s0", "g0", "x", "mid")
    s1 = _make_site("s1", "g1", "mid", "y")
    pm = helper.make_model(
        helper.make_graph(
            [s0, s1],
            "s2_two",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("ai.markat.choice", 1)],
    )
    feed = {"x": np.array([[1.0, 2.0]], dtype=np.float32)}
    stage1 = Stage1ScreeningResult(
        winner_choices={"g0": 1, "g1": 1},
        rankings={"g0": [1, 2, 0], "g1": [1, 2, 0]},
        relative_latency_shares={"g0": 0.5, "g1": 0.5},
    )

    class _Stage2TestOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self, fail_c1: bool = False, profile: bool = False) -> None:
            self.fail_c1 = fail_c1
            self.profile = profile
            self.calls = 0

        def benchmark(self, model_path_or_proto: object, _feed: object, **_kw: object) -> object:
            from markat.benchmark.oracle import EpCandidateExecutionError

            self.calls += 1
            if self.fail_c1 and self.calls == 2:
                raise EpCandidateExecutionError("transient candidate fail")
            # Return fast latency for non-base candidates so accept/bisect paths run.
            if self.calls == 1:
                return compute_latency_stats([10.0, 10.1, 10.2])
            return compute_latency_stats([5.0, 5.1, 5.2])

        def profile_once(self, *_a: object, **_kw: object) -> list[dict[str, object]]:
            return [{"name": "s0_n0", "dur": 100}]

    # Disk-backed path with profiling, extra seed, failed trial, and parity bisect
    with DiskBackedWorkspace() as ws:
        res_db = resolve_whole_graph(
            pm,
            stage1,
            _Stage2TestOracle(fail_c1=True, profile=True),
            feed,
            max_evaluations=12,
            adjacent_pairs=[("g0", "g1")],
            extra_seeds=[{"g0": 2, "g1": 0}],
            min_sqnr_db=30.0,
            disk_workspace=ws,
        )
    assert res_db.evaluations_used >= 2
    assert res_db.winning_stats.p50_ms <= res_db.baseline_stats.p50_ms

    # In-memory path: budget=1 (init_eval is None) and failed init_eval
    res_b1 = resolve_whole_graph(
        pm,
        stage1,
        _Stage2TestOracle(fail_c1=False),
        feed,
        max_evaluations=1,
        min_sqnr_db=30.0,
    )
    assert res_b1.fell_back_to_baseline is True and res_b1.winning_choices == {"g0": 0, "g1": 0}

    res_fi = resolve_whole_graph(
        pm,
        stage1,
        _Stage2TestOracle(fail_c1=True),
        feed,
        max_evaluations=8,
        min_sqnr_db=30.0,
    )
    assert res_fi.evaluations_used >= 2


def test_oracle_create_oracle_hil_spill_and_trtexec_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.benchmark import oracle as oracle_mod
    from markat.ponnx import materializer as mat_mod

    # create_oracle presets: jax_xla, cpu with provider_options, trt with trt_cache_dir
    j_o = oracle_mod.create_oracle("tpu")
    assert isinstance(j_o, oracle_mod.JaxXlaOracle) and j_o.backend == "tpu" and j_o.matmul_precision == "high"
    c_o = oracle_mod.create_oracle("cpu", provider_options={"arena_extend_strategy": "kSameAsRequested"})
    assert isinstance(c_o, oracle_mod.OrtEpOracle) and c_o.providers == [
        ("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    ]
    t_o = oracle_mod.create_oracle("trt", trt_cache_dir=tmp_path / "trt_c")
    assert (
        isinstance(t_o, oracle_mod.OrtEpOracle)
        and t_o.providers[0][0] == "TensorrtExecutionProvider"
        and t_o.providers[0][1]["trt_engine_cache_path"] == str(tmp_path / "trt_c" / "engine_cache")
    )

    # RemoteHilOracle large-proto external-data spill path
    m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "hil_big",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    seen_payloads: list[dict[str, object]] = []

    def _capture_hil(req: dict[str, object]) -> dict[str, object]:
        seen_payloads.append(req)
        return {
            "mean_ms": 1.0,
            "p50_ms": 1.0,
            "p95_ms": 1.0,
            "p99_ms": 1.0,
            "std_ms": 0.0,
            "ci_low_ms": 1.0,
            "ci_high_ms": 1.0,
            "num_samples": 1,
        }

    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    hil = oracle_mod.RemoteHilOracle(transport=_capture_hil)
    st = hil.benchmark(m, {"x": np.zeros((1, 2), dtype=np.float32)}, warmup_iters=0, timed_iters=1)
    assert st.num_samples == 1 and "external_data_paths" in seen_payloads[0]

    # TrtexecOracle stdout parsing fallback (no exportTimes file created)
    trt_stdout = oracle_mod.TrtexecOracle(
        trtexec_bin="fake",
        runner=lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout="[I] GPU Compute Time: min = 1.0 ms, max = 1.2 ms, mean = 1.1 ms, median = 1.1 ms, percentile(95%) = 1.2 ms, percentile(99%) = 1.2 ms\n",
            stderr="",
        ),
    )
    st_t = trt_stdout.benchmark(m, {"x": np.zeros((1, 2), dtype=np.float32)}, warmup_iters=0, timed_iters=2)
    assert st_t.p50_ms == pytest.approx(1.1)


# ---------------------------------------------------------------------------
# 11. Wave 6: export_ponnx template cache & external spill & SDPA mask,
#             materializer check_model external, stage2 re-raise & profile,
#             jax digest-none fallback, multistream dependent conv chain
# ---------------------------------------------------------------------------


def test_export_ponnx_template_cache_external_spill_and_sdpa_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.ponnx import exporter as exp_mod

    with pytest.raises(ValueError, match="max_k must be >= 1"):
        exp_mod.export_ponnx(nn.Linear(2, 2), torch.randn(1, 2), max_k=0)
    with pytest.raises(ValueError, match="max_expansions must be >= 0"):
        exp_mod.export_ponnx(nn.Linear(2, 2), torch.randn(1, 2), max_expansions=-1)

    class _RepeatedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(4, 4)
            self.w2 = nn.Linear(4, 4)
            self.w3 = nn.Linear(4, 4)
            self.w4 = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.relu(self.w2(torch.relu(self.w1(x))))
            b = torch.relu(self.w4(torch.relu(self.w3(a))))
            return b

    rb = _RepeatedBlock().eval()
    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    out_p = tmp_path / "rep.ponnx"
    proto, rep = exp_mod.export_ponnx(
        rb,
        torch.randn(1, 4),
        output_path=out_p,
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=4,
    )
    assert out_p.is_file() and (tmp_path / "rep.ponnx.data").stat().st_size > 0
    assert rep.total_candidates >= 1 and len(proto.graph.output) == 1

    # SDPA with explicit attn_mask and is_causal=False
    class _SdpaMask(nn.Module):
        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False
            )

    sm = _SdpaMask().eval()
    q = torch.randn(1, 2, 4, 4)
    mask = torch.zeros(1, 2, 4, 4)
    p_sdpa, r_sdpa = exp_mod.export_ponnx(
        sm, (q, q, q, mask), enable_precision_choices=True, precision_choices=("fp16",), max_k=3
    )
    assert r_sdpa.total_candidates >= 1 and len(p_sdpa.graph.input) == 4


def test_materializer_check_model_external_same_dir_and_dead_cast_shape(tmp_path: Path) -> None:
    from markat.ponnx.external_data import write_model_external_streaming
    from markat.ponnx.materializer import PonnXLockfile, _eliminate_redundant_cast_pairs, materialize_onnx

    w = numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")
    m = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "mat_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[w],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ext_p = tmp_path / "ext_mat.onnx"
    write_model_external_streaming(m, ext_p)
    import onnx

    ext_m = onnx.load(str(ext_p), load_external_data=False)
    mat_m, _mat_rep = materialize_onnx(
        ext_m,
        PonnXLockfile(choices={}, measured_latency_ms=1.0),
        base_dir=tmp_path,
        keep_external_data=True,
        check_model=True,
    )
    assert mat_m.graph.initializer[0].data_location == TensorProto.EXTERNAL

    # Dead Cast consumed only by Shape node gets redirected & pruned
    g_sc = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["x_c"], to=TensorProto.FLOAT16),
            helper.make_node("Shape", ["x_c"], ["s_out"]),
        ],
        "dead_cast_shp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("s_out", TensorProto.INT64, [2])],
    )
    assert _eliminate_redundant_cast_pairs(g_sc) == 1
    assert g_sc.node[0].op_type == "Shape" and g_sc.node[0].input == ["x"]


def test_stage2_programming_error_reraises_and_profile_trace_from_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from markat.benchmark.oracle import JaxXlaOracle, compute_latency_stats
    from markat.ponnx.external_data import DiskBackedWorkspace
    from markat.ponnx.schema import make_choice_site_node
    from markat.resolve import cache as cache_mod
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.resolve.stage2 import resolve_whole_graph
    from markat.robotics.multistream import vectorize_isomorphic_streams

    def _site(sid: str, gid: str, inp: str, out: str) -> object:
        c0 = helper.make_graph(
            [helper.make_node("Identity", [inp], [out])],
            f"{sid}_c0",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 2])],
        )
        c1 = helper.make_graph(
            [helper.make_node("Identity", [inp], [out])],
            f"{sid}_c1",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 2])],
        )
        return make_choice_site_node(
            site_id=sid,
            choice_group_id=gid,
            candidates=[c0, c1],
            candidate_meta=[{"precision": "fp32", "is_baseline": True}, {"precision": "fp32"}],
            inputs=[inp],
            outputs=[out],
        )

    pm = helper.make_model(
        helper.make_graph(
            [_site("s0", "g0", "x", "mid"), _site("s1", "g1", "mid", "y")],
            "s2_err",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("ai.markat.choice", 1)],
    )
    feed = {"x": np.array([[1.0, 2.0]], dtype=np.float32)}
    s1 = Stage1ScreeningResult(
        winner_choices={"g0": 1, "g1": 0},
        rankings={"g0": [1, 0], "g1": [1, 0]},
        relative_latency_shares={"g0": 0.5, "g1": 0.5},
    )

    class _ProgBugOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.n = 0

        def benchmark(self, *_a: object, **_kw: object) -> object:
            self.n += 1
            if self.n == 2:
                raise ValueError("programming error must propagate")
            return compute_latency_stats([10.0, 10.1])

    with DiskBackedWorkspace() as ws:
        with pytest.raises(ValueError, match="programming error must propagate"):
            resolve_whole_graph(pm, s1, _ProgBugOracle(), feed, max_evaluations=5, disk_workspace=ws)

    # Coordinate-descent win + profile_trace_opt carried on best_stats
    class _CdWinOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.n = 0

        def benchmark(self, *_a: object, **_kw: object) -> object:
            self.n += 1
            if self.n == 1:
                return compute_latency_stats([20.0, 20.1], profile_trace_opt=[{"name": "s0_n0", "dur": 50}])
            if self.n == 2:
                return compute_latency_stats([25.0, 25.1])
            if self.n == 3:
                return compute_latency_stats([5.0, 5.1], profile_trace_opt=[{"name": "s1_n0", "dur": 80}])
            return compute_latency_stats([5.0, 5.1])

    with DiskBackedWorkspace() as ws:
        res_win = resolve_whole_graph(
            pm, s1, _CdWinOracle(), feed, max_evaluations=8, disk_workspace=ws
        )
    assert res_win.winning_stats.p50_ms <= res_win.baseline_stats.p50_ms

    # JaxXlaOracle._get_compiled_callable when both SerializeToString and _stream_model_hash fail
    jo = JaxXlaOracle(backend="cpu")

    class _BadModel:
        def SerializeToString(self, deterministic: bool = False) -> bytes:
            raise ValueError("too big")

    monkeypatch.setattr(cache_mod, "_stream_model_hash", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("hash fail")))
    setattr(jo, "_lower_onnx_to_jax", lambda *_a, **_kw: (lambda x: x))
    fn = jo._get_compiled_callable(_BadModel(), SimpleNamespace(jit=lambda f: f), "jaxonnxruntime", None, [np.zeros((1, 2), dtype=np.float32)], "cpu")
    assert fn(9) == 9

    # vectorize_isomorphic_streams on a chained dependent pair of identical Conv2ds
    class _DepConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 3, padding=1)
            self.c2 = nn.Conv2d(2, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c2(self.c1(x))

    dc = _DepConv().eval()
    gm_dc = fx.symbolic_trace(dc)
    events_dc = vectorize_isomorphic_streams(gm_dc)
    assert events_dc == []


# ---------------------------------------------------------------------------
# 12. Wave 7: exporter portable & helpers, folding parallel conv2d & einsum
#             edges, planner cost_stats & candidate failures
# ---------------------------------------------------------------------------


def test_exporter_portable_and_helper_edge_cases() -> None:
    from markat.ponnx import exporter as exp_mod

    class _MixedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(2, 4, 3, padding=1)
            self.bn = nn.BatchNorm2d(4)
            self.ln = nn.LayerNorm(4)
            self.fc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.bn(self.conv(x))).mean(dim=(-2, -1))
            return self.fc(self.ln(h))

    mm = _MixedMod().eval()
    p_port, r_port = exp_mod.export_ponnx(
        mm,
        torch.randn(1, 2, 4, 4),
        portable=True,
        enable_precision_choices=True,
        max_k=6,
    )
    assert r_port.total_candidates >= 2 and len(p_port.graph.output) == 1

    # Pure helper edge cases
    assert exp_mod._constant_node_elem_type(helper.make_node("Constant", [], ["c"])) is None
    assert exp_mod._cast_to_attr(helper.make_node("Relu", ["x"], ["y"])) is None
    sub_g = helper.make_graph(
        [helper.make_node("Add", ["nested_in", "a"], ["b"])],
        "sg",
        [],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
    )
    node_gs = helper.make_node("Custom", ["x"], ["y"], gs=[sub_g])
    assert len(exp_mod._graph_attr_subgraphs(node_gs)) == 1
    outer_g = helper.make_graph([node_gs], "og", [], [])
    assert "nested_in" in exp_mod._subgraph_referenced_names(outer_g)
    assert exp_mod._is_static_scalar_arg((1, (2, 3.0))) is True
    assert exp_mod._is_static_scalar_arg((1, ("bad",))) is False


def test_folding_parallel_conv2d_edges_and_einsum_errors() -> None:
    from markat.passes.folding import (
        _collapse_parallel_conv2d,
        _compose_einsum_chain,
        _einsum_scope_is_protected,
        _try_precontract_operands,
    )

    # Reverse operand order c1(x) + c3(x), identity + c3(x), padding="same", mismatches
    class _RevAndId(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 1, padding=0)
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)
            self.c3_b = nn.Conv2d(2, 2, 3, padding=1)
            self.c_same = nn.Conv2d(2, 2, 3, padding="same")
            self.c_grp = nn.Conv2d(2, 2, 1, groups=2)
            self.c_pad = nn.Conv2d(2, 2, 1, padding=1)
            self.c_f64 = nn.Conv2d(2, 2, 1, padding=0).double()
            self.bn_f64 = nn.BatchNorm2d(2).double().eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y1 = self.c1(x) + self.c3(x)
            y2 = x + self.c3_b(x)
            return y1 + y2

    m_rev = _RevAndId().eval()
    x = torch.randn(1, 2, 4, 4)
    with torch.no_grad():
        ref = m_rev(x)
    gm_rev = fx.symbolic_trace(m_rev)
    ev = _collapse_parallel_conv2d(gm_rev, dict(gm_rev.named_modules()))
    gm_rev.recompile()
    assert len(ev) == 3
    with torch.no_grad():
        assert torch.allclose(gm_rev(x), ref, atol=1e-4, rtol=1e-4)

    class _Declines(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_same = nn.Conv2d(2, 2, 3, padding="same")
            self.c1 = nn.Conv2d(2, 2, 1, padding=0)
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)
            self.c_grp = nn.Conv2d(2, 2, 1, groups=2)
            self.c_pad = nn.Conv2d(2, 2, 1, padding=1)
            self.bn_f64 = nn.BatchNorm2d(2).double().eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.c_same(x) + x
            b = self.c3(x) + self.c_grp(x)
            c = self.c3(x) + self.c_pad(x)
            d = self.c3(x) + self.bn_f64(x.double())
            return a + b + c + d.float()

    md = _Declines().eval()
    gmd = fx.symbolic_trace(md)
    assert _collapse_parallel_conv2d(gmd, dict(gmd.named_modules())) == []

    # _einsum_scope_is_protected + _compose_einsum_chain + torch.einsum failure path
    assert _compose_einsum_chain(["ab", "bc"], "aa", ["xy", "yz"], "xz", 0) is None

    class _EinErr(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w1", torch.ones(4, 3))
            self.register_buffer("w2", torch.ones(3, 2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,ij,jk->bk", x, self.w1, self.w2)

    gme = fx.symbolic_trace(_EinErr())
    ein_n = next(n for n in gme.graph.nodes if n.op == "call_function")
    xn, w1n, w2n = ein_n.args[1], ein_n.args[2], ein_n.args[3]
    assert _einsum_scope_is_protected(ein_n, [xn, w1n, w2n], ["nonexistent"]) is False
    # Invalid sub-equation triggers einsum exception branch safely
    bad_changed, _, _ = _try_precontract_operands(
        gme, ein_n, ["bi", "ij", "jk"], "bk", [xn, w1n, w2n],
        {xn: torch.ones(2, 4), w1n: torch.ones(4, 3), w2n: torch.ones(3, 2)},
        10**9, 0, [],
    )
    assert bad_changed is True


def test_planner_cost_stats_failures_and_degenerate_dominance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from markat.config import QuantizationConfig, QuantScheme
    from markat.quantization import planner as pl_mod

    lin = nn.Linear(4, 4, bias=True).eval()
    cost_stats = pl_mod.PlannerCostStats()
    failures: list[pl_mod._CandidateEvalFailure] = []
    orig_build = pl_mod.build_quantized_module

    def _flaky_build(mod: nn.Module, scheme: QuantScheme, **kw: object) -> object:
        if scheme == QuantScheme.FP16:
            return None
        if scheme == QuantScheme.BF16:
            raise ValueError("synthetic build failure")
        return orig_build(mod, scheme, **kw)

    monkeypatch.setattr(pl_mod, "build_quantized_module", _flaky_build)
    cfg = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.FP16, QuantScheme.BF16, QuantScheme.INT8_DYNAMIC]
    )
    orig_bytes, cands = pl_mod._evaluate_layer_candidates(
        name="fc",
        mod=lin,
        config=cfg,
        profile=None,
        failures=failures,
        cost_stats=cost_stats,
    )
    assert orig_bytes > 0
    assert any(c.scheme == QuantScheme.FP32 for c in cands)
    assert len(failures) == 1 and "synthetic build failure" in failures[0].error
    assert cost_stats.candidate_failures == 1


# ---------------------------------------------------------------------------
# 13. Wave 8: exporter div0/collision, external_data copy, verifier invalid
#             ref, specializer eager/rms live-links, oracle run_outputs,
#             stage2 paired-floor rejection & session error
# ---------------------------------------------------------------------------


def test_wave8_exporter_external_verifier_specializer_oracle_stage2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.benchmark import oracle as oracle_mod
    from markat.ponnx import exporter as exp_mod
    from markat.ponnx.external_data import DiskBackedWorkspace, write_model_external_streaming
    from markat.ponnx.schema import make_choice_site_node
    from markat.ponnx.verifier import _check_determinism
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.resolve.stage2 import _run_ort_outputs, resolve_whole_graph
    from markat.structure.specializer import _eager_chain_still_present, _rms_chain_still_present

    # 1) exporter _fold_static_shape_queries ZeroDivisionError branch
    import operator

    g_div0 = fx.Graph()
    x_p = g_div0.placeholder("x")
    d0 = g_div0.call_function(operator.floordiv, args=(4, 0))
    out_d = g_div0.call_function(operator.add, args=(x_p, d0))
    g_div0.output(out_d)
    gm_div0 = fx.GraphModule({}, g_div0)
    exp_mod._fold_static_shape_queries(gm_div0)
    assert any(n.target is operator.floordiv for n in gm_div0.graph.nodes)

    # 2) exporter _downcast_fp64_trig_ops fresh-name collision branch
    g_col = helper.make_graph(
        [helper.make_node("Cos", ["x"], ["x_f32"])],
        "col_g",
        [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [2])],
        [helper.make_tensor_value_info("x_f32", TensorProto.DOUBLE, [2])],
    )
    assert exp_mod._downcast_fp64_trig_ops(g_col) == 1
    assert any(n.op_type == "Cast" for n in g_col.node)

    # 3) DiskBackedWorkspace(base_dir=...) copies external sidecar and rejects missing
    w_src = tmp_path / "src_m"
    w_src.mkdir()
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "cp_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ext_p = w_src / "m.onnx"
    write_model_external_streaming(m_ext, ext_p)
    import onnx

    m_skel = onnx.load(str(ext_p), load_external_data=False)
    with DiskBackedWorkspace(base_dir=w_src) as ws:
        ws.spill_inline_model(m_skel)
        # Re-spilling finds dst already present
        ws.spill_inline_model(m_skel)
        # Missing sidecar in source_dir raises FileNotFoundError
        m_bad_src = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "bad_src",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
                initializer=[_ext_tensor("wb", [2, 2], loc="no_such.bin")],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 18)],
        )
        with pytest.raises(FileNotFoundError, match="Missing external data sidecar"):
            ws.spill_inline_model(m_bad_src)

    # 4) verifier _check_determinism rejects invalid reference .ponnx file
    bad_ref = tmp_path / "bad.ponnx"
    m_inv = helper.make_model(
        helper.make_graph(
            [helper.make_node("ChoiceSite", ["x"], ["y"], domain="ai.markat.choice")],
            "inv_ref",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("ai.markat.choice", 1)],
    )
    onnx.save_model(m_inv, str(bad_ref))
    ok_det, err_det = _check_determinism("a" * 64, bad_ref)
    assert not ok_det and "failed validation" in err_det

    # 5) specializer _eager_chain_still_present & _rms_chain_still_present false branches
    gf = fx.Graph()
    t = gf.placeholder("t")
    other = gf.placeholder("other")
    kt = gf.call_function(torch.transpose, args=(t, -1, -2))
    qk = gf.call_function(torch.matmul, args=(t, kt))
    sm = gf.call_function(torch.softmax, args=(qk, -1))
    av = gf.call_function(torch.matmul, args=(sm, t))
    gf.output(av)
    ec = SimpleNamespace(
        softmax_node=sm, qk_matmul=qk, av_matmul=av,
        k_transpose_node=kt, walk_nodes=(), attn_cast_nodes=(),
    )
    assert _eager_chain_still_present(ec) is False  # no mask seen
    sm.args = (123,)
    assert _eager_chain_still_present(ec) is False  # non-Node arg
    sq = gf.call_function(torch.pow, args=(t, 2))
    mn = gf.call_function(torch.mean, args=(sq, -1, True))
    iv = gf.call_function(torch.rsqrt, args=(mn,))
    mb = gf.call_function(torch.mul, args=(other, iv))
    rc = SimpleNamespace(
        mean_node=mn, square_node=sq, effective_inv=iv,
        mulback_node=mb, internal_nodes=(sq, mn, iv, mb),
    )
    assert _rms_chain_still_present(rc) is False  # wrong base operand
    mb.args = (other, other)
    assert _rms_chain_still_present(rc) is False  # missing effective_inv
    sq.args = (123,)
    assert _rms_chain_still_present(rc) is False  # non-Node square arg

    # 6) oracle JaxXlaOracle.run_outputs (tuple & single) + ORT Fail classification
    jo = oracle_mod.JaxXlaOracle(backend="cpu")
    fake_jax = SimpleNamespace(
        jit=lambda f: f,
        device_put=lambda x, device=None: x,
        numpy=SimpleNamespace(asarray=np.asarray),
        devices=lambda _k: [object()],
    )
    setattr(jo, "_load_jax", lambda: fake_jax)
    setattr(jo, "_load_converter", lambda: ("jaxonnxruntime", object()))
    setattr(jo, "_select_device", lambda _j: None)
    setattr(jo, "_prepare_inputs", lambda _m, _f, _j, _d: [np.ones((1, 2), dtype=np.float32)])
    setattr(jo, "_get_compiled_callable", lambda *_a: (lambda x: (x, x + 1.0)))
    m_id = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "ro_id",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    outs_t = jo.run_outputs(m_id, {"x": np.ones((1, 2), dtype=np.float32)})
    assert len(outs_t) == 2 and np.allclose(outs_t[1], 2.0)
    setattr(jo, "_get_compiled_callable", lambda *_a: (lambda x: x * 3.0))
    outs_s = jo.run_outputs(m_id, {"x": np.ones((1, 2), dtype=np.float32)})
    assert len(outs_s) == 1 and np.allclose(outs_s[0], 3.0)

    # 7) stage2 _run_ort_outputs session-creation error & paired floor rejection
    m_bad_op = helper.make_model(
        helper.make_graph(
            [helper.make_node("NonExistentOpXYZ", ["x"], ["y"])],
            "bad_op",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert _run_ort_outputs(m_bad_op, {"x": np.ones((1, 2), dtype=np.float32)}, is_baseline=False) is None
    with pytest.raises(RuntimeError, match="Failed to create InferenceSession"):
        _run_ort_outputs(m_bad_op, {"x": np.ones((1, 2), dtype=np.float32)}, is_baseline=True)

    c0 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "s0_c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    c1 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "s0_c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    pm = helper.make_model(
        helper.make_graph(
            [
                make_choice_site_node(
                    "s0", "g0", [c0, c1],
                    [{"precision": "fp32", "is_baseline": True}, {"precision": "fp32"}],
                    ["x"], ["y"],
                )
            ],
            "s2_flr",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("ai.markat.choice", 1)],
    )
    s1 = Stage1ScreeningResult(
        winner_choices={"g0": 1}, rankings={"g0": [1, 0]}, relative_latency_shares={"g0": 1.0}
    )

    class _SlowOnPairedOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.n = 0

        def benchmark(self, *_a: object, **_kw: object) -> object:
            self.n += 1
            if self.n == 1:
                return oracle_mod.compute_latency_stats([10.0, 10.1])
            if self.n == 2:
                return oracle_mod.compute_latency_stats([4.0, 4.1])
            # Paired check reverses win -> floor violated -> fallback to baseline
            return oracle_mod.compute_latency_stats([10.0, 10.1])

    with DiskBackedWorkspace() as ws:
        res_flr = resolve_whole_graph(
            pm, s1, _SlowOnPairedOracle(), {"x": np.ones((1, 2), dtype=np.float32)},
            max_evaluations=4, disk_workspace=ws,
        )
    assert res_flr.fell_back_to_baseline is True and res_flr.winning_choices == {"g0": 0}


# ---------------------------------------------------------------------------
# 14. Wave 9: micro-guards across stage2, verifier, legality, trt, pipeline,
#             screener, external_data, and onnx_importer
# ---------------------------------------------------------------------------


def test_wave9_micro_guards_resolve_and_ponnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from markat.backends import TargetBackendProfile
    from markat.backends.probe import EpProbeResult
    from markat.ponnx import external_data as ext_mod
    from markat.ponnx.onnx_importer import import_onnx_to_ponnx
    from markat.ponnx.schema import ValidationIssue
    from markat.ponnx.verifier import PonnXVerificationReport, _synthesize_tensor_from_value_info
    from markat.resolve import cache as cache_mod
    from markat.resolve import legality as leg_mod
    from markat.resolve import pipeline as pipe_mod
    from markat.resolve import screener as scr_mod
    from markat.resolve import stage2 as s2_mod
    from markat.resolve import trt as trt_mod

    # stage2 micro helpers
    assert s2_mod._provider_name(("CUDAExecutionProvider", {})) == "CUDAExecutionProvider"
    raw_tp = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "rt")
    assert s2_mod._tensor_proto_byte_count(raw_tp) == 16
    ext_nodims = TensorProto()
    ext_nodims.name = "en"
    ext_nodims.data_type = TensorProto.FLOAT
    ext_nodims.dims.extend([2, 2])
    ext_nodims.data_location = TensorProto.EXTERNAL
    assert s2_mod._tensor_proto_byte_count(ext_nodims) == 16

    # stage2 _run_ort_outputs when onnxruntime import fails
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    m_id = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "s2_nort",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert s2_mod._run_ort_outputs(m_id, {"x": np.ones((1, 2), dtype=np.float32)}, is_baseline=False) is None
    with pytest.raises(RuntimeError, match="onnxruntime unavailable"):
        s2_mod._run_ort_outputs(m_id, {"x": np.ones((1, 2), dtype=np.float32)}, is_baseline=True)
    monkeypatch.undo()

    # verifier PonnXVerificationReport.to_dict with validation_issues & reason + bfloat16 synth
    vr = PonnXVerificationReport(
        schema_valid=False,
        deterministic_hash="0" * 64,
        passed=False,
        branch_results=[],
        validation_issues=[ValidationIssue(code="E1", message="bad", location="root")],
        reason="failed",
    )
    vd = vr.to_dict()
    assert vd["reason"] == "failed" and len(vd["validation_issues"]) == 1
    bf_arr = _synthesize_tensor_from_value_info(
        helper.make_tensor_value_info("bf", TensorProto.BFLOAT16, [1, 2]),
        np.random.default_rng(0),
    )
    assert bf_arr.dtype == np.uint16 and bf_arr.shape == (1, 2)

    # legality: _graph_has_per_channel_qdq, _graph_has_asymmetric_qdq, GRAPHS attr, probe per-channel
    s_vec = numpy_helper.from_array(np.array([0.1, 0.2], dtype=np.float32), "s_vec")
    zp_bad = numpy_helper.from_array(np.array([0, 0], dtype=np.int8), "zp_bad")
    g_pc = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s_vec", "zp_bad"], ["y"], axis=0)],
        "pc_qdq",
        [helper.make_tensor_value_info("q", TensorProto.INT8, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[s_vec, zp_bad],
    )
    g_gs = helper.make_graph(
        [helper.make_node("Custom", ["x"], ["y"], gs=[g_pc])],
        "gs_leg",
        [],
        [],
    )
    assert leg_mod._graph_has_per_channel_qdq(g_gs) is True
    assert "int8_static_qdq" in leg_mod._graph_inferred_precisions(g_gs)
    assert leg_mod._graph_has_asymmetric_qdq(g_gs) is False
    bad_pc_probe = EpProbeResult(
        ep_name="TensorrtExecutionProvider",
        active=True,
        supports_fp16=True,
        supports_conv_fp16=True,
        supports_int8_static_qdq=True,
        supports_int8_per_channel=False,
        supports_int8_asymmetric_qdq=True,
    )
    m_pc = helper.make_model(g_pc, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert "supports_int8_per_channel=False" in (
        leg_mod._check_candidate_legality(
            m_pc, {}, TargetBackendProfile.tensorrt_gpu(),
            probed_precisions=None, probe_res=bad_pc_probe,
        ) or ""
    )
    # legality _infer_graph_elem_types: Constant with value_int -> INT64
    g_ci = helper.make_graph(
        [helper.make_node("Constant", [], ["ci"], value_int=1)],
        "ci_g", [], [],
    )
    assert leg_mod._infer_graph_elem_types(g_ci)["ci"] == TensorProto.INT64

    # trt: _collect_graph_precision_signals GRAPHS attr + reduced_fp tag
    g_trt_sub = helper.make_graph(
        [helper.make_node("Cast", ["a"], ["b"], to=TensorProto.FLOAT16)],
        "tsub", [], [],
    )
    g_trt_gs = helper.make_graph(
        [helper.make_node("Custom", ["a"], ["b"], gs=[g_trt_sub])],
        "tgs", [], [],
    )
    ops_t, dts_t = trt_mod._collect_graph_precision_signals(g_trt_gs)
    assert "Cast" in ops_t and TensorProto.FLOAT16 in dts_t

    # pipeline: CachedRuntimeOracle mismatch + _filter_priors_to_allowed empty kept fallback
    fake_cached_cuda = SimpleNamespace(
        fingerprint=cache_mod.HardwareFingerprint.detect(ep_name="CUDAExecutionProvider"),
        oracle=SimpleNamespace(ep_name="CUDAExecutionProvider", benchmark=lambda *_a: None),
    )
    with pytest.raises(ValueError, match="does not match"):
        pipe_mod._validate_caller_oracle_ep(fake_cached_cuda, "CPUExecutionProvider")
    with pytest.raises(ValueError, match="timed_iters"):
        pipe_mod.resolve_ponnx(m_id, timed_iters=0)

    # screener: seed validation
    from markat.benchmark.oracle import MockRuntimeOracle

    with pytest.raises(ValueError, match="seed must be an integer"):
        scr_mod.screen_choice_groups(m_id, MockRuntimeOracle(), {}, seed=True)

    # external_data: model_has_external_tensors + model_total_weight_bytes with sparse/doc_string/ref_attr_name
    vals_big = numpy_helper.from_array(np.ones((256, 256), dtype=np.float32).reshape(-1), "svb")
    idxs_big = numpy_helper.from_array(np.arange(256 * 256, dtype=np.int64), "sib")
    sp_big = helper.make_sparse_tensor(vals_big, idxs_big, [256 * 256])
    c_doc = helper.make_node("Custom", ["x"], ["y"], sp=sp_big, sps=[sp_big])
    c_doc.doc_string = "node doc"
    c_doc.attribute[0].doc_string = "attr doc"
    sub_doc = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "sd",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
    )
    sub_doc.doc_string = "sub doc"
    c_doc.attribute.append(helper.make_attribute("g_doc", sub_doc))
    m_sp = helper.make_model(
        helper.make_graph(
            [c_doc],
            "ext_sp",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert ext_mod.model_total_weight_bytes(m_sp) > 0
    with ext_mod.DiskBackedWorkspace() as ws:
        spilled_sp = ws.spill_inline_model(m_sp)
        assert spilled_sp.graph.node[0].doc_string == "node doc"
    # write_model_external_streaming with sparse tensor attrs
    sp_out = tmp_path / "sp_out.onnx"
    ext_mod.write_model_external_streaming(m_sp, sp_out)
    assert sp_out.is_file()

    # onnx_importer: import_onnx_to_ponnx with nested GRAPHS attr
    g_imp_sub = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["z"])],
        "imp_sub",
        [],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 2])],
    )
    m_imp = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Identity", ["x"], ["a"]),
                helper.make_node("Custom", ["a"], ["y"], gs=[g_imp_sub]),
            ],
            "imp_gs",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    imp_p, imp_rep = import_onnx_to_ponnx(m_imp)
    assert len(imp_p.graph.output) == 1 and imp_rep.choice_site_count == 0


# ---------------------------------------------------------------------------
# 15. Wave 10: multi-profile export_ponnx sweep with calibration_data &
#              precision-off mode, plus remaining micro-guards
# ---------------------------------------------------------------------------


def test_wave10_export_ponnx_multi_profile_and_calibration() -> None:
    from markat.backends import TargetBackendProfile
    from markat.ponnx import exporter as exp_mod

    class _CompactMultiOp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(2, 4, 3, padding=1)
            self.ln = nn.LayerNorm(4)
            self.fc1 = nn.Linear(4, 4)
            self.fc2 = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.conv(x))
            h = h.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 4)
            h = self.ln(h)
            a = torch.softmax(self.fc1(h), dim=-1)
            b = self.fc2(h)
            c = torch.cat([a, b], dim=-1)
            return c.mean(dim=1)

    mod = _CompactMultiOp().eval()
    x = torch.randn(1, 2, 2, 2)
    cal = [x, x * 2.0 + 0.5, x * 0.25 - 0.1]

    for prof in (
        TargetBackendProfile.openvino_cpu(),
        TargetBackendProfile.mlas_cpu(),
        TargetBackendProfile.tpu_xla(),
        TargetBackendProfile.tensorrt_gpu(),
    ):
        proto, rep = exp_mod.export_ponnx(
            mod,
            x,
            target_profile=prof,
            calibration_data=cal,
            enable_precision_choices=True,
            max_k=6,
        )
        assert rep.total_candidates >= 1 and len(proto.graph.output) == 1

    # Also precision-disabled path
    proto_np, rep_np = exp_mod.export_ponnx(
        mod,
        x,
        target_profile=TargetBackendProfile.mlas_cpu(),
        enable_precision_choices=False,
        max_k=3,
    )
    assert rep_np.total_candidates == 4 and rep_np.choice_site_count == 2 and len(proto_np.graph.output) == 1


# ---------------------------------------------------------------------------
# 16. Wave 11: surgical unit coverage across materializer, oracle, exporter,
#              stage2, folding, and specializer
# ---------------------------------------------------------------------------


def test_wave11_surgical_materializer_oracle_exporter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from markat.benchmark import oracle as oracle_mod
    from onnx import ModelProto

    from markat.egraph._rs_bridge import EGraphEngine
    from markat.egraph.core import ENode
    from markat.ponnx import exporter as exp_mod
    from markat.ponnx import materializer as mat_mod
    from markat.ponnx.external_data import ExternalWeightStore, write_model_external_streaming

    # materializer: _lower_isnan_to_not_equal collision loop + bfloat16 non-raw + _cast_to None
    g_nan = helper.make_graph(
        [
            helper.make_node("IsNaN", ["x"], ["y"]),
            helper.make_node("Identity", ["y"], ["y_eq"]),
            helper.make_node("Identity", ["y"], ["y_eq_1"]),
        ],
        "nan_col",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.BOOL, [1, 2])],
    )
    m_nan = helper.make_model(g_nan, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert mat_mod._lower_isnan_to_not_equal(m_nan) == 1

    bf_nonraw = TensorProto()
    bf_nonraw.name = "bf_nr"
    bf_nonraw.data_type = TensorProto.BFLOAT16
    bf_nonraw.dims.extend([2])
    bf_nonraw.int32_data.extend([0x3F80, 0x4000])
    assert mat_mod._tensor_proto_to_torch(bf_nonraw).dtype == torch.bfloat16

    # materializer: _make_cast_initializer external FP16 overflow
    dummy_g = helper.make_graph([], "g", [], [])
    store = ExternalWeightStore(dummy_g, base_dir=tmp_path, derived_path=tmp_path / "der.bin")
    der_big = store.store_derived("d_big", torch.tensor([1e6], dtype=torch.float32))
    with pytest.raises(ValueError, match="finite-to-infinite overflow"):
        mat_mod._make_cast_initializer(
            der_big, "d_big_f16", "fp16", TensorProto.FLOAT16, weight_store=store
        )

    # materializer: _eliminate_redundant_cast_pairs ignores non-data ops / uncastable consts
    g_elim_skip = helper.make_graph(
        [
            helper.make_node("Cast", ["x_f32"], ["x_h"], to=TensorProto.FLOAT16),
            helper.make_node("Constant", [], ["c_ovf"], value=numpy_helper.from_array(np.array([1e6], dtype=np.float32))),
            helper.make_node("Add", ["x_h", "c_ovf"], ["a_out"]),
            helper.make_node("Cast", ["a_out"], ["y"], to=TensorProto.FLOAT),
        ],
        "elim_ovf",
        [helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    assert mat_mod._eliminate_redundant_cast_pairs(g_elim_skip) == 0

    # oracle: _is_ep_execution_error when onnxruntime missing + _inline_external_data_for_openvino
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert oracle_mod._is_ep_execution_error(KeyError("x")) is False
    monkeypatch.undo()

    m_plain = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "plain_ov",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_plain = tmp_path / "plain.onnx"
    p_plain.write_bytes(m_plain.SerializeToString())
    assert oracle_mod._inline_external_data_for_openvino(str(p_plain), "OpenVINOExecutionProvider") == str(p_plain)

    w_ext = numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "ext_ov",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[w_ext],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_ext = tmp_path / "ext_ov.onnx"
    write_model_external_streaming(m_ext, p_ext)
    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    assert oracle_mod._inline_external_data_for_openvino(str(p_ext), "OpenVINOExecutionProvider") == str(p_ext)
    monkeypatch.undo()

    # oracle: _lower_unsupported_ops_for_jaxort Slice float start + missing start + IsNaN bool
    g_sl = helper.make_graph(
        [
            helper.make_node("Constant", [], ["cf"], value_float=1.0),
            helper.make_node("Slice", ["x", "cf", "dyn_end"], ["sl_o"]),
            helper.make_node("IsNaN", ["x"], ["nan_b"]),
        ],
        "sl_edge",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("dyn_end", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("sl_o", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("nan_b", TensorProto.BOOL, [2]),
        ],
    )
    out_sl = oracle_mod._lower_unsupported_ops_for_jaxort(
        helper.make_model(g_sl, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    )
    assert any(n.op_type == "Slice" for n in out_sl.graph.node)

    # oracle: _get_compiled_callable cache HIT
    jo = oracle_mod.JaxXlaOracle(backend="cpu")
    setattr(jo, "_lower_onnx_to_jax", lambda *_a, **_kw: (lambda z: z))
    f_jax = SimpleNamespace(jit=lambda f: f)
    arr = np.zeros((1, 2), dtype=np.float32)
    fn1 = jo._get_compiled_callable(m_plain, f_jax, "jaxonnxruntime", None, [arr], "cpu")
    fn2 = jo._get_compiled_callable(m_plain, f_jax, "jaxonnxruntime", None, [arr], "cpu")
    assert fn1 is fn2

    # exporter: _cast_to_attr Cast without to, _tensor_proto_raw_bytes, _materialize_candidate_fx unsupported op
    assert exp_mod._cast_to_attr(helper.make_node("Cast", ["x"], ["y"])) is None
    raw_init = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "ri")
    assert len(exp_mod._tensor_proto_raw_bytes(raw_init)) == 8
    eg = EGraphEngine()
    bad_enode = ENode("bogus_op_xyz", ())
    bad_cid = eg.add(bad_enode)
    with pytest.raises(ValueError, match="Unsupported e-node op"):
        exp_mod._materialize_candidate_fx(
            SimpleNamespace(root_ids=(bad_cid,), selection={bad_cid: 0}, choices={bad_cid: bad_enode}),
            SimpleNamespace(nodes=[SimpleNamespace(enode=bad_enode, refs=())], roots=(bad_cid,), class_ids=(bad_cid,), classes={}),
            eg,
            [],
            1,
            {},
            {},
            "s0",
            1,
        )

    # exporter: _export_subgraph_to_onnx raises when torch.onnx.export returns None
    class _IdSub(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    gm_sub = fx.symbolic_trace(_IdSub().eval())
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_kw: None)
    with pytest.warns(RuntimeWarning, match="falling back to legacy TorchScript exporter"):
        empty_g = exp_mod._export_subgraph_to_onnx(gm_sub, [], [torch.ones(1, 2)], [], 18, "none_exp")
    assert empty_g.name == "none_exp_graph" and len(empty_g.node) == 0
    monkeypatch.undo()


def test_wave11_surgical_stage2_folding_and_specializer() -> None:
    from markat.benchmark.oracle import compute_latency_stats
    from markat.passes.folding import _collapse_parallel_conv2d, _compose_einsum_chain
    from markat.resolve import stage2 as s2_mod
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.structure.specializer import (
        _eager_chain_still_present,
        _rebuild_rope_groups_from_shared,
        _rms_chain_still_present,
        _rope_completion_still_present,
    )

    # stage2: _collect_profile_trace_discarding_latency non-profiling oracle + _tensor_proto_byte_count ByteSize fallback
    class _NoProfOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, *_a: object, **_kw: object) -> object:
            return compute_latency_stats([1.0])

    assert s2_mod._collect_profile_trace_discarding_latency(_NoProfOracle(), Path("x.onnx"), {}) is None
    tp_no_raw = TensorProto()
    tp_no_raw.name = "nr"
    tp_no_raw.data_type = TensorProto.UNDEFINED
    tp_no_raw.dims.extend([2])
    assert s2_mod._tensor_proto_byte_count(tp_no_raw) == 8

    # stage2: _build_group_cost_vecs skips missing gid / empty candidates
    g_empty = helper.make_graph(
        [helper.make_node("ChoiceSite", ["x"], ["y"], domain="ai.markat.choice", choice_group_id="g_miss")],
        "bgcv",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    s1_empty = Stage1ScreeningResult(winner_choices={}, rankings={}, relative_latency_shares={})
    vecs = s2_mod._build_group_cost_vecs(["g_other"], s1_empty, g_empty)
    assert len(vecs) == 1

    # stage2: _run_ort_outputs sess.run failure (wrong input shape) -> None vs RuntimeError
    m_mm = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "s2_run_fail",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    bad_feed = {"x": np.ones((1, 5), dtype=np.float32)}
    assert s2_mod._run_ort_outputs(m_mm, bad_feed, is_baseline=False) is None
    with pytest.raises(RuntimeError, match="Baseline model failed to execute"):
        s2_mod._run_ort_outputs(m_mm, bad_feed, is_baseline=True)

    # stage2: _outputs_pass_parity_gate rejects non-finite outputs
    assert s2_mod._outputs_pass_parity_gate(
        [np.array([1.0], dtype=np.float32)],
        [np.array([np.nan], dtype=np.float32)],
        check_finite=True,
    ) is False

    # folding: _compose_einsum_chain label exhaustion + _collapse_parallel_conv2d non-2-arg add
    all_alpha = "".join("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert _compose_einsum_chain(["ab", "bc"], "ac", [all_alpha[:26], all_alpha[26:]], "a", 0) is None

    class _BadAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c3 = nn.Conv2d(2, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.add(self.c3(x), 1.0)

    gm_ba = fx.symbolic_trace(_BadAdd().eval())
    assert _collapse_parallel_conv2d(gm_ba, dict(gm_ba.named_modules())) == []

    # specializer: erased pivotal nodes + non-Node dest in _rebuild_rope_groups_from_shared
    gf = fx.Graph()
    p = gf.placeholder("p")
    er = gf.call_function(torch.relu, args=(p,))
    gf.output(p)
    gf.erase_node(er)
    assert _eager_chain_still_present(
        SimpleNamespace(softmax_node=er, qk_matmul=er, av_matmul=er, k_transpose_node=None, walk_nodes=(), attn_cast_nodes=())
    ) is False
    assert _rms_chain_still_present(SimpleNamespace(internal_nodes=(er,))) is False
    assert _rope_completion_still_present(
        SimpleNamespace(cat_node=er, neg_node=er, mul_sin_node=er, mul_cos_node=er, add_node=er, lo_part=er, hi_part=er)
    ) is False
    cp_bad = gf.call_method("copy_", args=(123, 456))
    assert _rebuild_rope_groups_from_shared(
        [SimpleNamespace(writes=(SimpleNamespace(copy_node=cp_bad),))]
    ) == []












# ---------------------------------------------------------------------------
# 17. Wave 12: surgical unit coverage across choice_partitioner, canonicalize,
#              external_data, legality, pipeline, multistream, specializer,
#              and exporter
# ---------------------------------------------------------------------------


def test_wave12_surgical_cp_canonicalize_ext_legality_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from onnx import AttributeProto, SparseTensorProto

    from markat.egraph import choice_partitioner as cp_mod
    from markat.ir import canonicalize as can_mod
    from markat.ponnx import external_data as ed_mod
    from markat.resolve import legality as leg_mod
    from markat.resolve import pipeline as pip_mod
    from markat.resolve.cache import CachedRuntimeOracle, HardwareFingerprint, TimingCache

    # choice_partitioner: _aten_op_name branches + _group_horizontal_siblings non-Node arg
    class _FakeOp:
        _qualified_op_name = "aten::fake_op"
        __name__ = "fake_op"

    class _FakeOverload:
        overloadpacket = _FakeOp()

    assert cp_mod._aten_op_name(_FakeOp()) == "fake_op"
    assert cp_mod._aten_op_name(_FakeOverload()) == "fake_op"

    gf_cp = fx.Graph()
    p_cp = gf_cp.placeholder("p")
    n_bad_sib = gf_cp.call_function(torch.relu, (1.0,))
    n_ok_sib = gf_cp.call_function(torch.relu, (p_cp,))
    gf_cp.output(n_ok_sib)
    uf = cp_mod._UnionFind([n_bad_sib, n_ok_sib], {n_bad_sib: 0, n_ok_sib: 1})
    cp_mod._group_horizontal_siblings(uf, [n_bad_sib, n_ok_sib], {n_bad_sib: "relu", n_ok_sib: "relu"})
    assert uf.find(n_bad_sib) != uf.find(n_ok_sib)

    # canonicalize: _canonicalize_cdist invalid args/kwargs, _node_dtype tensor_meta,
    # _normalize_dim out of range, _register_dft_buffers collision, _resolve_complex_pair bad get_attr
    gm_c = fx.symbolic_trace(nn.Identity().eval())
    g_c = gm_c.graph
    x_c = next(iter(g_c.nodes))
    n_cd1 = g_c.call_function(torch.cdist, (x_c, 1.0))
    n_cd2 = g_c.call_function(torch.cdist, (x_c, x_c), kwargs={"bad_kw": 1})
    assert can_mod._canonicalize_cdist(gm_c, g_c, n_cd1, None) is None
    assert can_mod._canonicalize_cdist(gm_c, g_c, n_cd2, None) is None

    x_c.meta["tensor_meta"] = SimpleNamespace(dtype=torch.float16)
    assert can_mod._node_dtype(x_c) is torch.float16
    assert can_mod._normalize_dim(5, 2) is None

    setattr(gm_c, "_dft_0_0", torch.eye(2))
    names_dft, next_idx = can_mod._register_dft_buffers(gm_c, "_dft", 0, (torch.eye(2),))
    assert names_dft == ["_dft_1_0"] and next_idx == 2

    n_ga_missing = g_c.get_attr("does_not_exist_attr")
    pair_miss, _ = can_mod._resolve_complex_pair(gm_c, g_c, n_ga_missing, {}, 0)
    assert pair_miss is None

    gm_c.register_buffer("cx_buf", torch.ones(2, dtype=torch.complex64))
    setattr(gm_c, "_dft_w_0_re", torch.ones(2))
    n_ga_cx = g_c.get_attr("cx_buf")
    pair_cx, next_cx = can_mod._resolve_complex_pair(gm_c, g_c, n_ga_cx, {}, 0)
    assert pair_cx is not None and next_cx == 2

    # external_data: sparse_tensor / sparse_tensors in model_has_external_tensors & collect_external_locations
    sp_ext = SparseTensorProto()
    sp_ext.values.CopyFrom(numpy_helper.from_array(np.array([1.0], dtype=np.float32), "spv"))
    sp_ext.values.data_location = TensorProto.EXTERNAL
    sp_ext.values.external_data.add(key="location", value="sp.bin")
    sp_node = helper.make_node("Constant", [], ["sp_out"])
    a_sp = sp_node.attribute.add()
    a_sp.name = "sparse_values"
    a_sp.type = AttributeProto.SPARSE_TENSORS
    a_sp.sparse_tensors.extend([sp_ext])
    g_sp = helper.make_graph([sp_node], "g_sp", [], [helper.make_tensor_value_info("sp_out", TensorProto.FLOAT, [1])])
    assert ed_mod.model_has_external_tensors(g_sp) is True
    assert ed_mod.collect_external_locations(g_sp) == ["sp.bin"]

    sp_node_one = helper.make_node("Constant", [], ["sp1_out"])
    a_sp1 = sp_node_one.attribute.add()
    a_sp1.name = "sparse_value"
    a_sp1.type = AttributeProto.SPARSE_TENSOR
    a_sp1.sparse_tensor.CopyFrom(sp_ext)
    g_sp1 = helper.make_graph([sp_node_one], "g_sp1", [], [helper.make_tensor_value_info("sp1_out", TensorProto.FLOAT, [1])])
    assert ed_mod.collect_external_locations(g_sp1) == ["sp.bin"]

    # legality: _infer_graph_elem_types int64 op, _graph_has_asymmetric_qdq bad zp + attr.graphs, _graph_has_conv_fp16 attr.graphs
    g_i64 = helper.make_graph(
        [helper.make_node("Shape", ["x"], ["s_out"])],
        "i64_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("s_out", TensorProto.INT64, [2])],
    )
    assert leg_mod._infer_graph_elem_types(g_i64)["s_out"] == TensorProto.INT64

    bad_zp = TensorProto()
    bad_zp.name = "zp_bad"
    bad_zp.data_type = TensorProto.UNDEFINED
    g_dq_bad = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["xq", "sc", "zp_bad"], ["yd"])],
        "dq_bad",
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1])],
        [helper.make_tensor_value_info("yd", TensorProto.FLOAT, [1])],
        initializer=[numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sc"), bad_zp],
    )
    assert leg_mod._graph_has_asymmetric_qdq(g_dq_bad) is True

    g_sub_fp16 = helper.make_graph(
        [helper.make_node("Conv", ["cx", "cw"], ["cy"])],
        "sub_fp16",
        [helper.make_tensor_value_info("cx", TensorProto.FLOAT16, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("cy", TensorProto.FLOAT16, [1, 1, 2, 2])],
        initializer=[numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float16), "cw")],
    )
    g_sub_asym = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["qx", "qsc", "qzp"], ["qy"])],
        "sub_asym",
        [helper.make_tensor_value_info("qx", TensorProto.UINT8, [1])],
        [helper.make_tensor_value_info("qy", TensorProto.FLOAT, [1])],
        initializer=[
            numpy_helper.from_array(np.array([1.0], dtype=np.float32), "qsc"),
            numpy_helper.from_array(np.array([3], dtype=np.uint8), "qzp"),
        ],
    )
    holder_n = helper.make_node("Loop", [], [])
    ag_attr = holder_n.attribute.add()
    ag_attr.name = "bodies"
    ag_attr.type = AttributeProto.GRAPHS
    ag_attr.graphs.extend([g_sub_asym, g_sub_fp16])
    g_outer = helper.make_graph([holder_n], "outer_gs", [], [])
    assert leg_mod._graph_has_asymmetric_qdq(g_outer) is True
    assert leg_mod._graph_has_conv_fp16(g_outer) is True

    # pipeline: synthesize_ponnx_input_feed skips initializer & fails cleanly on bf16 without ml_dtypes
    m_feed = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "feed_bf",
            [
                helper.make_tensor_value_info("w_init", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [1, 2]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 2])],
            initializer=[numpy_helper.from_array(np.ones(1, dtype=np.float32), "w_init")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    with pytest.raises(ValueError, match="ml_dtypes is required"):
        pip_mod.synthesize_ponnx_input_feed(m_feed)
    monkeypatch.undo()

    # pipeline: _validate_caller_oracle_ep rejects mismatched CachedRuntimeOracle fingerprint
    fp_cpu = HardwareFingerprint(
        os_name="test",
        arch="x86_64",
        cpu_model="cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.0",
        device_name="cpu-test",
    )
    cached_cpu = CachedRuntimeOracle(
        oracle=SimpleNamespace(ep_name="CPUExecutionProvider"),
        cache=TimingCache(tmp_path / "c.json"),
        fingerprint=fp_cpu,
    )
    with pytest.raises(ValueError, match="targets"):
        pip_mod._validate_caller_oracle_ep(cached_cpu, "CUDAExecutionProvider")


def test_wave12_surgical_multistream_specializer_exporter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onnx import ModelProto

    from markat.egraph._rs_bridge import EGraphEngine
    from markat.egraph.core import ENode
    from markat.ponnx import exporter as exp_mod
    from markat.robotics import multistream as ms_mod
    from markat.structure import specializer as sp_mod

    # multistream: _normalize_dim, _slice_chain_is_pure, _split0_slot_origins, _classify_group_args
    assert ms_mod._normalize_dim("bad", 3) is None
    assert ms_mod._normalize_dim(-1, 3) == 2
    assert ms_mod._normalize_dim(5, 3) is None

    gf_ms = fx.Graph()
    p0 = gf_ms.placeholder("p0")
    p1 = gf_ms.placeholder("p1")
    ga_ms = gf_ms.get_attr("w_ms")
    add_ms = gf_ms.call_function(torch.add, (p0, p1))
    cat_ms = gf_ms.call_function(torch.cat, ([p0, p1], 0))
    spl_ms = gf_ms.call_function(torch.chunk, (cat_ms, 2))
    bad_cat_ms = gf_ms.call_function(torch.cat, ([1, 2], 0))
    spl_bad_cat = gf_ms.call_function(torch.chunk, (bad_cat_ms, 2))
    gf_ms.output(spl_ms)
    assert ms_mod._slice_chain_is_pure([ga_ms], p0) is False
    assert ms_mod._slice_chain_is_pure([add_ms], p0) is False
    assert ms_mod._split0_slot_origins(spl_ms, {p0: 0, p1: 1}) == (0, 1)
    assert ms_mod._split0_slot_origins(spl_ms, {p0: 0}) is None
    assert ms_mod._split0_slot_origins(spl_bad_cat, {p0: 0}) is None
    assert ms_mod._split0_slot_origins(add_ms, {p0: 0}) is None

    p0.meta["markat_shape"] = (2, 4)
    p1.meta["markat_shape"] = (3, 4)
    c0 = gf_ms.call_function(torch.relu, (p0,))
    c1 = gf_ms.call_function(torch.relu, (p1,))
    assert ms_mod._classify_group_args([c0, c0], 2) is None
    assert ms_mod._classify_group_args([c0, c1], 2) is None
    p0.meta["markat_shape"] = (2,)
    p1.meta["markat_shape"] = (2,)
    assert ms_mod._classify_group_args([c0, c1], 2) is None

    # specializer: _bounds_equal, _resolve_arg via _reresolve_rope_chunk_completion & _reresolve_rmsnorm_chain
    t_a = torch.tensor([1.0, 2.0])
    assert sp_mod._bounds_equal(t_a, None) is False
    assert sp_mod._bounds_equal(1, 2) is False
    assert sp_mod._bounds_equal(1, 1) is True

    gf_sp = fx.Graph()
    px = gf_sp.placeholder("px")
    er_sp = gf_sp.call_function(torch.relu, (px,))
    gf_sp.output(px)
    gf_sp.erase_node(er_sp)
    assert sp_mod._reresolve_rope_chunk_completion(
        SimpleNamespace(cat_node=er_sp, neg_node=er_sp, mul_sin_node=er_sp, mul_cos_node=er_sp, add_node=er_sp, lo_part=er_sp, hi_part=er_sp, base=px)
    ) is None
    assert sp_mod._reresolve_rmsnorm_chain(SimpleNamespace(internal_nodes=(er_sp,))) is None

    # _try_rewrite_eager_attention_to_sdpa wrapper call on plain linear
    gm_id_sp = fx.symbolic_trace(nn.Linear(2, 2).eval())
    ev_sp, dec_sp = sp_mod._try_rewrite_eager_attention_to_sdpa(gm_id_sp)
    assert ev_sp == [] and dec_sp == []

    # exporter: _buffer_content_sig zero-storage / RuntimeError + _module_config_sig cycle
    assert exp_mod._buffer_content_sig(torch.empty(2, device="meta"))[0] == "meta"
    seen_cyc: set[int] = set()
    m_cyc = nn.Identity()
    seen_cyc.add(id(m_cyc))
    assert exp_mod._module_config_sig(m_cyc, {}, seen_cyc) == ("Identity", "cycle")

    # exporter: _export_subgraph_to_onnx temp_external path with None return & retained external error
    class _TinySub(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    gm_ts = fx.symbolic_trace(_TinySub().eval())
    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_kw: None)
    with pytest.warns(RuntimeWarning, match="falling back to legacy TorchScript exporter"):
        with pytest.raises(Exception):
            exp_mod._export_subgraph_to_onnx(gm_ts, [], [torch.ones(1, 2)], [], 18, "ext_none")

    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 10**12)
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_kw: SimpleNamespace(model_proto=ModelProto()))
    monkeypatch.setattr(exp_mod, "model_has_external_tensors", lambda _p: True)
    with pytest.raises(RuntimeError, match="retained external tensor data"):
        exp_mod._export_subgraph_to_onnx(gm_ts, [], [torch.ones(1, 2)], [], 18, "ext_ret")
    monkeypatch.undo()

    # exporter: _materialize_candidate_fx non-float weight placeholder & w_fold_bn channel_axis
    eg_w = EGraphEngine()
    w_node = ENode("w_ref", (), attrs=("wi",))
    w_cid = eg_w.add(w_node)
    bn_node = ENode("w_fold_bn", (w_cid, w_cid, w_cid), attrs=(1e-5, 1))
    bn_cid = eg_w.add(bn_node)
    res_gm, w_names, _aex, wex = exp_mod._materialize_candidate_fx(
        SimpleNamespace(root_ids=(bn_cid,), selection={w_cid: 0, bn_cid: 1}, choices={w_cid: w_node, bn_cid: bn_node}),
        SimpleNamespace(
            nodes=[SimpleNamespace(enode=w_node, refs=()), SimpleNamespace(enode=bn_node, refs=(w_cid, w_cid, w_cid))],
            roots=(bn_cid,),
            class_ids=(w_cid, bn_cid),
            classes={},
        ),
        eg_w,
        [],
        1,
        {"wi": torch.ones(2, dtype=torch.int64)},
        {},
        "g0",
        0,
    )
    assert w_names == ["__ponnx_w_g0_c0_0"] and len(wex) == 1 and len(list(res_gm.graph.nodes)) >= 1
    res_gm_i, w_names_i, _aex_i, wex_i = exp_mod._materialize_candidate_fx(
        SimpleNamespace(root_ids=(w_cid,), selection={w_cid: 0}, choices={w_cid: w_node}),
        SimpleNamespace(nodes=[SimpleNamespace(enode=w_node, refs=())], roots=(w_cid,), class_ids=(w_cid,), classes={}),
        eg_w,
        [],
        1,
        {"wi": torch.ones(2, dtype=torch.int64)},
        {},
        "g1",
        0,
    )
    assert w_names_i == ["wi"] and wex_i[0].dtype == torch.int64 and len(list(res_gm_i.graph.nodes)) >= 1


# ---------------------------------------------------------------------------
# 18. Wave 13: surgical diff-cover & branch closure across trt, cache,
#              screener, verifier, cpp_runner, materializer, profiles, pipeline
# ---------------------------------------------------------------------------


def test_wave13_surgical_diffcover_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from onnx import AttributeProto

    from markat.backends import profiles as pf_mod
    from markat.ponnx import materializer as mat_mod
    from markat.ponnx import verifier as vf_mod
    from markat.resolve import cache as ca_mod
    from markat.resolve import pipeline as pip_mod
    from markat.resolve import screener as sc_mod
    from markat.resolve import trt as trt_mod
    from markat.robotics import cpp_runner as cr_mod

    # trt: _graph_has_trt_unsupported_op & _score_graph_trt via attr.graphs,
    # _candidate_precision_tag "reduced_fp", _extract_precision_indices dup/empty group_id
    g_sub_unsup = helper.make_graph(
        [helper.make_node("NonMaxSuppression", ["a", "b"], ["c"])],
        "trt_sub_u",
        [],
        [],
    )
    loop_trt = helper.make_node("Loop", [], [])
    ag_trt = loop_trt.attribute.add()
    ag_trt.name = "bodies"
    ag_trt.type = AttributeProto.GRAPHS
    ag_trt.graphs.extend([g_sub_unsup])
    g_outer_trt = helper.make_graph([loop_trt], "trt_outer_u", [], [])
    assert trt_mod._graph_has_trt_unsupported_op(g_outer_trt) is True
    assert trt_mod._score_graph_trt(
        g_outer_trt,
        reformat_penalty=1.0,
        cast_penalty=0.5,
        epilogue_rebate=0.25,
        unsupported_op_penalty=10.0,
    ) > 0.0

    m_cast = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT)],
            "cast_only",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert trt_mod._candidate_precision_tag(m_cast) == "reduced_fp"

    m_dup_cs = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("ChoiceSite", ["x"], ["y1"], domain="ai.markat.choice", choice_group_id=""),
                helper.make_node("ChoiceSite", ["x"], ["y2"], domain="ai.markat.choice", choice_group_id="g1"),
                helper.make_node("ChoiceSite", ["x"], ["y3"], domain="ai.markat.choice", choice_group_id="g1"),
            ],
            "dup_cs",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y3", TensorProto.FLOAT, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert trt_mod._extract_precision_indices(m_dup_cs, "fp16") == {}

    # cache: _detect_tpu_device_name exception fallback
    class _BrokenJax:
        def devices(self, _kind: str) -> list[object]:
            raise RuntimeError("no tpu")

    monkeypatch.setitem(sys.modules, "jax", _BrokenJax())
    assert ca_mod._detect_tpu_device_name() == "tpu:unavailable"
    monkeypatch.undo()

    import ml_dtypes

    bf_arr = np.array([1.0, 2.0], dtype=ml_dtypes.bfloat16)
    tp_bf = sc_mod._to_tensor_proto("bf_w", bf_arr)
    assert tp_bf.data_type == TensorProto.BFLOAT16 and len(tp_bf.raw_data) == 4

    # verifier: _compute_output_fidelity non-finite scale + both zeros (cos=1.0)
    m_inf, msg_inf = vf_mod._compute_output_fidelity(
        [np.array([np.inf], dtype=np.float32)],
        [np.array([1.0], dtype=np.float32)],
    )
    assert "non-finite" in msg_inf.lower() and m_inf.cosine_similarity == 0.0
    m_zero, msg_zero = vf_mod._compute_output_fidelity(
        [np.zeros(4, dtype=np.float32)],
        [np.zeros(4, dtype=np.float32)],
    )
    assert msg_zero == "" and m_zero.cosine_similarity == 1.0

    # cpp_runner: float32 literal overflow + schedule dt overflow & underflow to 0.0f
    with pytest.raises(ValueError, match="overflows IEEE-754 float32"):
        cr_mod._format_cpp_float32_literal(1e300)
    with pytest.raises(ValueError, match="overflows IEEE-754 float32"):
        cr_mod.emit_cpp20_runner_header({"dt": 1e300, "num_steps": 1, "scene_cache_tensors": []})
    with pytest.raises(ValueError, match="underflows to 0.0f"):
        cr_mod.emit_cpp20_runner_header({"dt": 1e-60, "num_steps": 1, "scene_cache_tensors": []})

    # materializer: _allocate_unique_name collision loop, _make_cast_value_tensor non-raw
    assert mat_mod._allocate_unique_name("dup", {"dup", "dup_1"}) == "dup_2"
    tp_nonraw = TensorProto()
    tp_nonraw.name = "nr_f"
    tp_nonraw.data_type = TensorProto.FLOAT
    tp_nonraw.dims.extend([2])
    tp_nonraw.float_data.extend([1.0, 2.0])
    cast_nr = mat_mod._make_cast_value_tensor(tp_nonraw, "fp16", TensorProto.FLOAT16)
    assert cast_nr.data_type == TensorProto.FLOAT16

    # materializer: _eliminate_redundant_cast_pairs ignores empty input/output names cleanly
    g_empty_io = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["xh"], to=TensorProto.FLOAT16),
            helper.make_node("Add", ["xh", ""], ["ah"]),
            helper.make_node("Cast", ["ah"], ["y"], to=TensorProto.FLOAT),
        ],
        "empty_io",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    assert mat_mod._eliminate_redundant_cast_pairs(g_empty_io) == 0

    # profiles: invalid YAML allowed_schemes consistency errors
    bad_fp16_yaml = tmp_path / "bad_fp16.yaml"
    bad_fp16_yaml.write_text(
        "name: bad_fp16\n"
        "ep_name: CPUExecutionProvider\n"
        "allowed_schemes: [fp32, fp16]\n"
        "matmul_dtypes: [float32]\n"
        "conv_dtypes: [float32]\n"
        "int8_kernels: false\n"
        "qdq_dialect: ort_dynamic_and_static\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires 'float16'"):
        pf_mod.load_target_capability_yaml(bad_fp16_yaml)

    bad_bf16_yaml = tmp_path / "bad_bf16.yaml"
    bad_bf16_yaml.write_text(
        "name: bad_bf16\n"
        "ep_name: CPUExecutionProvider\n"
        "allowed_schemes: [fp32, bf16]\n"
        "matmul_dtypes: [float32]\n"
        "conv_dtypes: [float32]\n"
        "int8_kernels: false\n"
        "qdq_dialect: ort_dynamic_and_static\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires 'bfloat16'"):
        pf_mod.load_target_capability_yaml(bad_bf16_yaml)

    # pipeline: timed_iters=0 raises ValueError cleanly
    m_p = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "p_ti",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    with pytest.raises(ValueError, match="timed_iters must be an integer >= 1"):
        pip_mod.resolve_ponnx(m_p, target_profile=pf_mod._GENERIC_ORT_CPU_PROFILE, timed_iters=0)


# ---------------------------------------------------------------------------
# 19. Wave 14: surgical folding & parallel-conv/affine edge coverage
# ---------------------------------------------------------------------------


def test_wave14_surgical_folding_edge_paths() -> None:
    from markat.passes import folding as fold_mod

    # _collapse_parallel_conv2d: mismatched groups, mismatched dtype, mismatched BN dtype,
    # non-tuple padding, non-Node input
    class _MismatchGroupsConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(4, 4, 3, padding=1, groups=1)
            self.c2 = nn.Conv2d(4, 4, 3, padding=1, groups=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c1(x) + self.c2(x)

    gm_mg = fx.symbolic_trace(_MismatchGroupsConv().eval())
    assert fold_mod._collapse_parallel_conv2d(gm_mg, dict(gm_mg.named_modules())) == []

    class _MismatchDtypeConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 3, padding=1)
            self.c2 = nn.Conv2d(2, 2, 3, padding=1).double()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c1(x) + self.c2(x)

    gm_md = fx.symbolic_trace(_MismatchDtypeConv().eval())
    assert fold_mod._collapse_parallel_conv2d(gm_md, dict(gm_md.named_modules())) == []

    class _MismatchBnDtype(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 3, padding=1)
            self.bn = nn.BatchNorm2d(2).double()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c1(x) + self.bn(x)

    gm_mbn = fx.symbolic_trace(_MismatchBnDtype().eval())
    assert fold_mod._collapse_parallel_conv2d(gm_mbn, dict(gm_mbn.named_modules())) == []

    class _NonNodeConvAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 3, padding=1)
            self.c2 = nn.Conv2d(2, 2, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c1(x) + self.c2(x)

    gm_nn = fx.symbolic_trace(_NonNodeConvAdd().eval())
    for n in gm_nn.graph.nodes:
        if n.op == "call_module" and n.target == "c1":
            n.args = (1.0,)
            break
    assert fold_mod._collapse_parallel_conv2d(gm_nn, dict(gm_nn.named_modules())) == []

    # _collapse_parallel_conv2d: 1-arg add skipped cleanly
    gf_a1 = fx.Graph()
    pa = gf_a1.placeholder("pa")
    add1 = gf_a1.call_function(torch.add, (pa,))
    gf_a1.output(add1)
    gm_a1 = fx.GraphModule(nn.Module(), gf_a1)
    assert fold_mod._collapse_parallel_conv2d(gm_a1, {}) == []

    # _fold_meta_linear_scale returns None on meta module
    class _MetaScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2, device="meta")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x) * 2.0

    gm_meta = fx.symbolic_trace(_MetaScale().eval())
    ev_meta = fold_mod.fold_constants(gm_meta)
    assert isinstance(ev_meta, list) and len(ev_meta) == 0

    # _fuse_relu_conv_bias_propagation: non-call_module user of relu is skipped cleanly
    class _ReluAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.c1(x)) + 1.0

    gm_ra = fx.symbolic_trace(_ReluAdd().eval())
    ev_ra = fold_mod.fold_constants(gm_ra)
    assert ev_ra == [] and any(n.target is torch.relu for n in gm_ra.graph.nodes)

    # _fold_conv_bn_meta_skip: BatchNorm2d on meta device is left untouched
    class _MetaBn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(2, 2, 1, device="meta")
            self.bn = nn.BatchNorm2d(2, device="meta")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.c1(x))

    gm_mb = fx.symbolic_trace(_MetaBn().eval())
    assert any(n.target == "bn" for n in gm_mb.graph.nodes)
    fold_mod.fold_constants(gm_mb)
    assert any(n.target == "bn" for n in gm_mb.graph.nodes)

    # _collapse_parallel_conv2d: non-tuple padding on secondary conv is skipped
    gm_np = fx.symbolic_trace(_MismatchGroupsConv().eval())
    mods_np = dict(gm_np.named_modules())
    mods_np["c2"].groups = 1
    mods_np["c2"].padding = "same"
    assert fold_mod._collapse_parallel_conv2d(gm_np, mods_np) == []

    # _resolve_attr error path in constant folding
    mod_bad_ga = nn.Module()
    mod_bad_ga.register_buffer("missing_const_tensor", torch.ones(2))
    gf_bad_ga = fx.Graph()
    _ = gf_bad_ga.placeholder("px")
    bad_ga = gf_bad_ga.get_attr("missing_const_tensor")
    gf_bad_ga.output(bad_ga)
    gm_bad_ga = fx.GraphModule(mod_bad_ga, gf_bad_ga)
    del gm_bad_ga._buffers["missing_const_tensor"]
    assert fold_mod.fold_constants(gm_bad_ga) == []

    # _resolve_narrow_slice / _split_channel_slice_info: missing shape returns None
    gf_sp = fx.Graph()
    ps = gf_sp.placeholder("ps")
    sp_n = gf_sp.call_function(torch.split, (ps, 2))
    gf_sp.output(sp_n)
    gm_sp = fx.GraphModule(nn.Module(), gf_sp)
    assert fold_mod.fold_constants(gm_sp) == []


# ---------------------------------------------------------------------------
# 20. Phase 5 Round-1 regression tests (F-002, F-003, F-004, F-007, F-010, F-011)
# ---------------------------------------------------------------------------


def test_phase5_f003_f010_ep_error_narrowing_and_screener_round_state() -> None:
    from markat.benchmark.oracle import (
        EpCandidateExecutionError,
        EpProviderMismatchError,
        compute_latency_stats,
    )
    from markat.ponnx.schema import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
    from markat.resolve.screener import Stage1ScreeningResult, screen_choice_groups
    from markat.resolve.stage2 import resolve_whole_graph

    g_b0 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    g_b1 = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m_cs = helper.make_model(
        helper.make_graph(
            [
                make_choice_site_node(
                    site_id="s0",
                    choice_group_id="g0",
                    candidates=[g_b0, g_b1],
                    candidate_meta=[{"precision": "fp32", "is_baseline": True}, {"precision": "fp32"}],
                    inputs=["x"],
                    outputs=["y"],
                )
            ],
            "m_cs",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    feed = {"x": np.ones((1, 2), dtype=np.float32)}

    # F-003: EpProviderMismatchError and arbitrary RuntimeError are NEVER swallowed in Stage 1 or Stage 2.
    class _RaiseOracle:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc
            self.ep_name = "CUDAExecutionProvider"

        def benchmark(self, target: Any, *_a: Any, **_kw: Any) -> Any:
            ops = {n.op_type for n in target.graph.node}
            if "Relu" in ops:
                raise self._exc
            return compute_latency_stats([1.0, 1.0])

    for fatal_exc in (EpProviderMismatchError("no CUDA"), RuntimeError("unrelated bug")):
        with pytest.raises(type(fatal_exc)):
            screen_choice_groups(
                m_cs, _RaiseOracle(fatal_exc), feed, allow_unscreened_groups=True, seed=0
            )
        s1_init = Stage1ScreeningResult(
            winner_choices={"g0": 1}, rankings={"g0": [1, 0]}, relative_latency_shares={"g0": 1.0}
        )
        with pytest.raises(type(fatal_exc)):
            resolve_whole_graph(
                m_cs,
                s1_init,
                _RaiseOracle(fatal_exc),
                feed,
                check_output_finite=False,
            )

    # F-003: EpCandidateExecutionError drops non-baseline candidate with warning + telemetry.
    with pytest.warns(RuntimeWarning, match="Stage-1 dropping candidate 1"):
        s1_drop = screen_choice_groups(
            m_cs,
            _RaiseOracle(EpCandidateExecutionError("kernel unsupported")),
            feed,
            allow_unscreened_groups=True,
            seed=0,
        )
    assert s1_drop.rankings["g0"] == [0]
    assert "kernel unsupported" in s1_drop.dropped_candidates["g0"][1]

    s1_for_s2 = Stage1ScreeningResult(
        winner_choices={"g0": 1}, rankings={"g0": [1, 0]}, relative_latency_shares={"g0": 1.0}
    )
    with pytest.warns(RuntimeWarning, match="Stage-2 dropping candidate trial"):
        s2_drop = resolve_whole_graph(
            m_cs,
            s1_for_s2,
            _RaiseOracle(EpCandidateExecutionError("kernel unsupported")),
            feed,
            check_output_finite=False,
        )
    assert s2_drop.dropped_trials == 1
    assert any("kernel unsupported" in r for r in s2_drop.dropped_trial_reasons)
    assert s2_drop.winning_choices == {"g0": 0}

    # F-010 / Round-2 F-002: seed=1 forces eval_order == [1, 0] in round 1 AND round 2.
    class _BothFailRound1:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.call_order: list[int] = []

        def benchmark(self, target: Any, *_a: Any, **_kw: Any) -> Any:
            ops = {n.op_type for n in target.graph.node}
            self.call_order.append(1 if "Relu" in ops else 0)
            raise EpCandidateExecutionError("relu fail" if "Relu" in ops else "base fail")

    r1_oracle = _BothFailRound1()
    with pytest.warns(RuntimeWarning, match="Stage-1"):
        s1_r1 = screen_choice_groups(
            m_cs, r1_oracle, feed, allow_unscreened_groups=True, seed=1
        )
    assert r1_oracle.call_order == [1, 0]
    assert s1_r1.early_stopped["g0"] == {}
    assert s1_r1.rankings["g0"] == [0, 1]
    assert s1_r1.rounds_run["g0"] == 0
    assert list(s1_r1.dropped_candidates["g0"].keys()) == [0]

    # Round 2: cand 1 fails BEFORE cand 0 fails; dropped_candidates rolls back 1, keeping 0 only.
    class _BothFailRound2:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls: dict[int, int] = {0: 0, 1: 0}
            self.r2_order: list[int] = []

        def benchmark(self, target: Any, *_a: Any, **_kw: Any) -> Any:
            ops = {n.op_type for n in target.graph.node}
            cid = 1 if "Relu" in ops else 0
            self.calls[cid] += 1
            if self.calls[cid] >= 2:
                self.r2_order.append(cid)
                raise EpCandidateExecutionError(f"c{cid} round 2 fail")
            return compute_latency_stats([1.0, 2.0] if cid == 1 else [0.9, 1.9])

    r2_oracle = _BothFailRound2()
    with pytest.warns(RuntimeWarning, match="on round 2"):
        s1_r2 = screen_choice_groups(
            m_cs,
            r2_oracle,
            feed,
            allow_unscreened_groups=True,
            initial_iters=2,
            max_iters=4,
            seed=1,
        )
    assert r2_oracle.r2_order == [1, 0]
    assert s1_r2.rounds_run["g0"] == 1
    assert 0 in s1_r2.candidate_stats["g0"]
    assert 1 in s1_r2.candidate_stats["g0"]
    assert 1 not in s1_r2.dropped_candidates["g0"]
    assert 0 in s1_r2.dropped_candidates["g0"]
    assert s1_r2.winner_choices["g0"] == 0
    assert 1 in s1_r2.rankings["g0"]


def test_phase5_f004_f007_f011_f002_regressions(tmp_path: Path) -> None:
    import hashlib
    import sys

    import onnx

    from markat.backends.profiles import TargetBackendProfile
    from markat.benchmark.oracle import _inline_external_data_for_openvino
    from markat.config import QuantizationConfig, QuantScheme, SimplificationConfig, _DEFAULT_CANDIDATE_SCHEMES
    from markat.ponnx.external_data import write_model_external_streaming
    from markat.ponnx.materializer import materialize_onnx

    # F-004: omitted candidate_schemes adopts target_backend.allowed_schemes (includes FP16);
    # explicit list equal to _DEFAULT_CANDIDATE_SCHEMES is intersected (excludes FP16).
    cuda_prof = TargetBackendProfile.from_yaml("cuda_gpu")
    cfg_default = SimplificationConfig(target_backend=cuda_prof)
    assert QuantScheme.FP16 in cfg_default.quantization.candidate_schemes
    cfg_explicit = SimplificationConfig(
        target_backend=cuda_prof,
        quantization=QuantizationConfig(candidate_schemes=list(_DEFAULT_CANDIDATE_SCHEMES)),
    )
    assert QuantScheme.FP16 not in cfg_explicit.quantization.candidate_schemes
    assert QuantScheme.FP32 in cfg_explicit.quantization.candidate_schemes

    # F-007: materialize_onnx preserves Mish; OpenVINO session preparation lowers Mish.
    m_mish = helper.make_model(
        helper.make_graph(
            [helper.make_node("Mish", ["x"], ["y"])],
            "mish_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    mat_mish, _ = materialize_onnx(m_mish, {})
    assert [n.op_type for n in mat_mish.graph.node] == ["Mish"]
    raw_mish = mat_mish.SerializeToString()
    assert _inline_external_data_for_openvino(raw_mish, "CUDAExecutionProvider") == raw_mish
    ov_bytes = _inline_external_data_for_openvino(raw_mish, "OpenVINOExecutionProvider")
    assert isinstance(ov_bytes, bytes)
    ov_m = onnx.load_from_string(ov_bytes)
    assert [n.op_type for n in ov_m.graph.node] == ["Softplus", "Tanh", "Mul"]

    # F-011: truncated external sidecar raises ValueError("Short read ...").
    w_arr = np.arange(16, dtype=np.int64).reshape(4, 4)
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["w"], ["y"])],
            "ext_short",
            [],
            [helper.make_tensor_value_info("y", TensorProto.INT64, [4, 4])],
            initializer=[numpy_helper.from_array(w_arr, "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    # Mark tensor external pointing to a truncated sidecar
    ext_path = tmp_path / "short.onnx"
    data_path = tmp_path / "short.onnx.data"
    write_model_external_streaming(m_ext, ext_path)
    ext_skel = onnx.load(str(ext_path), load_external_data=False)
    for init in ext_skel.graph.initializer:
        init.data_location = TensorProto.EXTERNAL
        del init.external_data[:]
        init.external_data.add(key="location", value="short.onnx.data")
        init.external_data.add(key="offset", value="0")
        init.external_data.add(key="length", value="128")
    data_path.write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError, match="Short read for external tensor"):
        write_model_external_streaming(ext_skel, tmp_path / "out_short.onnx", source_dir=tmp_path)

    # F-002: policy_check normalizes CRLF to LF for Review prompt SHA-256.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import scripts.policy_check as pc

    prompt_bytes_lf = (repo_root / pc.REVIEW_PROMPT_PATH).read_bytes().replace(b"\r\n", b"\n")
    expected_lf_sha = hashlib.sha256(prompt_bytes_lf).hexdigest()
    assert expected_lf_sha == "aa84db84d899f8a727c3e89a58f97cb6d32deb2948e10bef8b25ba4fffe99326"
    # Verify validate_pr_body accepts LF digest even on CRLF Windows checkout.
    sample_body = (
        "## Phase 5 Review\n"
        "- **Reviewer:** Test Reviewer\n"
        f"- **Review prompt path:** {pc.REVIEW_PROMPT_PATH}\n"
        f"- **Review prompt SHA-256:** {expected_lf_sha}\n"
        "- **Reviewed SHA:** 1234567\n"
        "- **Verdict:** approve\n"
        "- **All comments & nits resolved:** yes (0 open)\n"
        "- **Adversarial findings checked:** verified paths\n"
        "- **Review comments:** Clean round\n"
    )
    errs = pc.validate_pr_body(sample_body)
    assert not any("Review prompt SHA-256" in e for e in errs)


# ---------------------------------------------------------------------------
# 21. Phase 5 870ae98 branch closure (test-only, zero src/ changes)
# ---------------------------------------------------------------------------


def test_phase5_870ae98_branch_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnx
    from onnx import AttributeProto

    from markat.benchmark import oracle as oracle_mod
    from markat.config import HardwareProfile, QuantScheme
    from markat.ponnx import external_data as ed_mod
    from markat.ponnx import materializer as mat_mod

    # 1. materializer: _model_contains_op inside GRAPH, GRAPHS, and model.functions
    g_mish_sub = helper.make_graph([helper.make_node("Mish", ["a"], ["b"])], "sub_m", [], [])
    n_if = helper.make_node("If", ["cond"], ["y"], then_branch=g_mish_sub, else_branch=helper.make_graph([], "e", [], []))
    m_if = helper.make_model(helper.make_graph([n_if], "m_if", [], []), ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert mat_mod._model_contains_op(m_if, "Mish") is True
    assert mat_mod._model_contains_op(m_if, "Relu") is False

    n_gs = helper.make_node("Loop", [], [])
    ag_m = n_gs.attribute.add()
    ag_m.name = "bodies"
    ag_m.type = AttributeProto.GRAPHS
    ag_m.graphs.extend([g_mish_sub])
    m_gs = helper.make_model(helper.make_graph([n_gs], "m_gs", [], []), ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    assert mat_mod._model_contains_op(m_gs, "Mish") is True

    fn_mish = helper.make_function("test.dom", "MyMishFn", ["x"], ["y"], [helper.make_node("Mish", ["x"], ["y"])], opset_imports=[helper.make_opsetid("", 18)])
    m_fn_mish = helper.make_model(helper.make_graph([], "m_fn", [], []), ir_version=10, opset_imports=[helper.make_opsetid("", 18)], functions=[fn_mish])
    assert mat_mod._model_contains_op(m_fn_mish, "Mish") is True

    # 2. materializer: _upgrade_opset_for_fp16_relu all FP16 detection paths
    def _default_opset(m: onnx.ModelProto) -> int:
        return next(i.version for i in m.opset_import if i.domain in ("", "ai.onnx"))

    # (a) FP16 in value_info
    m_vi = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "vi_f16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.dom", 1)],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_vi) is True
    assert _default_opset(m_vi) == 19
    assert next(i.version for i in m_vi.opset_import if i.domain == "custom.dom") == 1

    # (b) FP16 via Cast(to=FLOAT16) node in main graph
    m_cast = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["xh"], to=TensorProto.FLOAT16),
                helper.make_node("Relu", ["xh"], ["yh"]),
            ],
            "cast_f16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("yh", TensorProto.FLOAT, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_cast) is True
    assert _default_opset(m_cast) == 19

    # (c) FP16 via GRAPH subgraph attribute
    g_cast_sub = helper.make_graph([helper.make_node("Cast", ["a"], ["b"], to=TensorProto.FLOAT16)], "csub", [], [])
    n_if_fp16 = helper.make_node("If", ["c"], ["y"], then_branch=g_cast_sub, else_branch=helper.make_graph([], "esub", [], []))
    m_sub_g = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["rx"]), n_if_fp16], "sub_g_f16", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_sub_g) is True
    assert _default_opset(m_sub_g) == 19

    # (d) FP16 via GRAPHS subgraph attribute
    n_gs_fp16 = helper.make_node("Loop", [], [])
    ag_f = n_gs_fp16.attribute.add()
    ag_f.name = "bodies"
    ag_f.type = AttributeProto.GRAPHS
    ag_f.graphs.extend([g_cast_sub])
    m_sub_gs = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["rx"]), n_gs_fp16], "sub_gs_f16", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_sub_gs) is True
    assert _default_opset(m_sub_gs) == 19

    # (e) FP16 via model.functions Cast(to=FLOAT16)
    fn_cast = helper.make_function(
        "test.dom",
        "CastF16",
        ["x"],
        ["y"],
        [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT16)],
        opset_imports=[helper.make_opsetid("", 18)],
    )
    m_fn_fp16 = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["rx"])], "fn_f16", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
        functions=[fn_cast],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_fn_fp16) is True
    assert _default_opset(m_fn_fp16) == 19

    # (f) No FP16 with model.functions present -> returns False, stays opset 18
    fn_no_fp16 = helper.make_function(
        "test.dom",
        "IdFn",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        opset_imports=[helper.make_opsetid("", 18)],
    )
    m_fn_no = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["rx"])], "fn_no_f16", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
        functions=[fn_no_fp16],
    )
    assert mat_mod._upgrade_opset_for_fp16_relu(m_fn_no) is False
    assert _default_opset(m_fn_no) == 18

    # 3. oracle: _inline_external_data_for_openvino edge branches + _is_ep_execution_error capi=None
    m_named_mish = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["Mish_in"], ["Mish_out"], name="Mish_node")],
            "named_mish",
            [helper.make_tensor_value_info("Mish_in", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("Mish_out", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    raw_named = m_named_mish.SerializeToString()
    assert b"Mish" in raw_named
    assert oracle_mod._inline_external_data_for_openvino(raw_named, "OpenVINOExecutionProvider") is raw_named

    m_mish_file = helper.make_model(
        helper.make_graph(
            [helper.make_node("Mish", ["x"], ["y"])],
            "mish_no_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_mish = tmp_path / "mish_no_ext.onnx"
    p_mish.write_bytes(m_mish_file.SerializeToString())
    ov_file_bytes = oracle_mod._inline_external_data_for_openvino(str(p_mish), "OpenVINOExecutionProvider")
    assert isinstance(ov_file_bytes, bytes)
    assert [n.op_type for n in onnx.load_from_string(ov_file_bytes).graph.node] == ["Softplus", "Tanh", "Mul"]

    import onnxruntime as _ort

    monkeypatch.setattr(_ort, "capi", SimpleNamespace())
    assert oracle_mod._is_ep_execution_error(KeyError("missing")) is False
    monkeypatch.undo()

    # 4. config: QuantScheme.bits_per_weight + HardwareProfile presets
    assert QuantScheme.FP32.bits_per_weight == 32.0
    assert QuantScheme.INT4_GROUPWISE.bits_per_weight == 4.5
    cpu_hp = HardwareProfile.cpu_avx512()
    gpu_hp = HardwareProfile.gpu_tensorcore()
    assert cpu_hp.name == "cpu_avx512" and cpu_hp.peak_tflops_fp32 == 1.2
    assert gpu_hp.name == "gpu_tensorcore" and gpu_hp.peak_tflops_fp32 == 35.0

    # 5. external_data: missing source_dir raises ValueError + ref_attr_name preserved
    m_ext_nosrc = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["w"], ["y"])],
            "ext_nosrc",
            [],
            [helper.make_tensor_value_info("y", TensorProto.INT64, [2])],
            initializer=[numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_nosrc = tmp_path / "nosrc.onnx"
    ed_mod.write_model_external_streaming(m_ext_nosrc, p_nosrc)
    skel_nosrc = onnx.load(str(p_nosrc), load_external_data=False)
    for init in skel_nosrc.graph.initializer:
        init.data_location = TensorProto.EXTERNAL
        del init.external_data[:]
        init.external_data.add(key="location", value="nosrc.onnx.data")
        init.external_data.add(key="offset", value="0")
        init.external_data.add(key="length", value="16")
    with pytest.raises(ValueError, match="without source_dir"):
        ed_mod.write_model_external_streaming(skel_nosrc, tmp_path / "nosrc_out.onnx")

    n_ref = helper.make_node("CustomOp", ["x"], ["y"])
    a_ref = n_ref.attribute.add()
    a_ref.name = "alpha"
    a_ref.ref_attr_name = "parent_alpha"
    m_ref = helper.make_model(
        helper.make_graph([n_ref], "ref_g", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_ref = tmp_path / "ref_out.onnx"
    ed_mod.write_model_external_streaming(m_ref, p_ref)
    assert onnx.load(str(p_ref), load_external_data=False).graph.node[0].attribute[0].ref_attr_name == "parent_alpha"

    # 6. Round-2 F-001 + Final verifier F-001/F-002/F-003: >= EXTERNAL_DATA_THRESHOLD_BYTES
    # external-data model with Mish lowers Mish on skeleton for OpenVINO without inlining weights
    # and cleans up temp files inside production callers on both normal return and failure.
    import onnxruntime as ort
    import tempfile as tempfile_mod
    from markat.resolve import stage2 as stage2_mod

    m_ext_mish = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["x", "w_m"], ["t_m"]),
                helper.make_node("Mish", ["t_m"], ["y"]),
            ],
            "ext_mish_ov",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
            initializer=[numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w_m")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    p_ext_mish = tmp_path / "ext_mish.onnx"
    ed_mod.write_model_external_streaming(m_ext_mish, p_ext_mish)
    feed_x = {"x": np.ones((2, 2), dtype=np.float32)}
    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
    )

    def _make_stub_session_cls(captured: list[tuple[str, list[str], int]], *, fail: bool):
        class _StubSession:
            def __init__(self, source, sess_options=None, providers=None):
                assert isinstance(source, str) and source != str(p_ext_mish)
                src_path = Path(source)
                assert src_path.parent == tmp_path and src_path.exists()
                skel = onnx.load(source, load_external_data=False)
                captured.append(
                    (
                        source,
                        [n.op_type for n in skel.graph.node],
                        skel.graph.initializer[0].data_location,
                    )
                )
                if fail:
                    raise RuntimeError("boom")

            def get_providers(self):
                return ["OpenVINOExecutionProvider"]

            def get_inputs(self):
                return [SimpleNamespace(name="x")]

            def run(self, _outputs, feeds):
                return [feeds["x"]]

        return _StubSession

    # Case A: OrtEpOracle.benchmark cleans up on normal return and on session-init failure.
    oracle = oracle_mod.OrtEpOracle(providers=["OpenVINOExecutionProvider"])
    cap_a_ok: list[tuple[str, list[str], int]] = []
    monkeypatch.setattr(ort, "InferenceSession", _make_stub_session_cls(cap_a_ok, fail=False))
    stats_a = oracle.benchmark(str(p_ext_mish), feed_x, warmup_iters=0, timed_iters=1)
    assert np.isfinite(stats_a.p50_ms)
    assert len(cap_a_ok) == 1
    assert cap_a_ok[0][1] == ["Add", "Softplus", "Tanh", "Mul"]
    assert cap_a_ok[0][2] == TensorProto.EXTERNAL
    assert not Path(cap_a_ok[0][0]).exists()
    assert list(tmp_path.glob(".markat_ov_mish_*.onnx")) == []

    cap_a_err: list[tuple[str, list[str], int]] = []
    monkeypatch.setattr(ort, "InferenceSession", _make_stub_session_cls(cap_a_err, fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        oracle.benchmark(str(p_ext_mish), feed_x, warmup_iters=0, timed_iters=1)
    assert len(cap_a_err) == 1
    assert cap_a_err[0][1] == ["Add", "Softplus", "Tanh", "Mul"]
    assert cap_a_err[0][2] == TensorProto.EXTERNAL
    assert not Path(cap_a_err[0][0]).exists()
    assert list(tmp_path.glob(".markat_ov_mish_*.onnx")) == []

    # Case B: stage2._run_ort_outputs cleans up on normal return and on session-init failure.
    cap_b_ok: list[tuple[str, list[str], int]] = []
    monkeypatch.setattr(ort, "InferenceSession", _make_stub_session_cls(cap_b_ok, fail=False))
    outs_b = stage2_mod._run_ort_outputs(
        str(p_ext_mish),
        feed_x,
        providers=["OpenVINOExecutionProvider"],
        is_baseline=True,
    )
    assert outs_b is not None and len(outs_b) == 1
    assert np.array_equal(outs_b[0], feed_x["x"])
    assert len(cap_b_ok) == 1
    assert cap_b_ok[0][1] == ["Add", "Softplus", "Tanh", "Mul"]
    assert cap_b_ok[0][2] == TensorProto.EXTERNAL
    assert not Path(cap_b_ok[0][0]).exists()
    assert list(tmp_path.glob(".markat_ov_mish_*.onnx")) == []

    cap_b_err: list[tuple[str, list[str], int]] = []
    monkeypatch.setattr(ort, "InferenceSession", _make_stub_session_cls(cap_b_err, fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        stage2_mod._run_ort_outputs(
            str(p_ext_mish),
            feed_x,
            providers=["OpenVINOExecutionProvider"],
            is_baseline=True,
        )
    assert len(cap_b_err) == 1
    assert cap_b_err[0][1] == ["Add", "Softplus", "Tanh", "Mul"]
    assert cap_b_err[0][2] == TensorProto.EXTERNAL
    assert not Path(cap_b_err[0][0]).exists()
    assert list(tmp_path.glob(".markat_ov_mish_*.onnx")) == []

    # Case C: write failure inside _inline_external_data_for_openvino unlinks partial temp file.
    real_ntf = tempfile_mod.NamedTemporaryFile
    created_paths: list[Path] = []

    class _FailingWriteFile:
        def __init__(self, real_file):
            self._real_file = real_file
            self.name = real_file.name
            created_paths.append(Path(real_file.name))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._real_file.__exit__(exc_type, exc, tb)

        def write(self, _data):
            raise OSError("disk full")

    monkeypatch.setattr(
        tempfile_mod,
        "NamedTemporaryFile",
        lambda *args, **kwargs: _FailingWriteFile(real_ntf(*args, **kwargs)),
    )
    ov_cleanup_fail: list[Path] = []
    with pytest.raises(OSError, match="disk full"):
        oracle_mod._inline_external_data_for_openvino(
            str(p_ext_mish), "OpenVINOExecutionProvider", cleanup_paths=ov_cleanup_fail
        )
    assert len(created_paths) == 1 and not created_paths[0].exists()
    assert ov_cleanup_fail == []
    assert list(tmp_path.glob(".markat_ov_mish_*.onnx")) == []
