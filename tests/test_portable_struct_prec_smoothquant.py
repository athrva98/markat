# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for structural+precision composition, pre-cast constant folding, and SmoothQuant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import GraphProto, TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.backends.profiles import TargetBackendProfile
from markat.ponnx.exporter import (
    _build_whole_site_int8_static_qdq_candidate,
    _build_whole_site_precision_candidate,
    _canonical_graph_signature,
    _compute_per_channel_abs_max,
    _compute_smoothquant_scales,
    _fold_pure_constant_subgraphs,
    export_ponnx,
)
from markat.ponnx.materializer import materialize_onnx
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN, WeightRecipe, validate_ponnx
from markat.resolve.legality import filter_candidates_for_backend


def _sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref_f = ref.astype(np.float64)
    err = ref_f - test.astype(np.float64)
    sig_pow = float(np.sum(ref_f * ref_f))
    err_pow = float(np.sum(err * err))
    if err_pow <= 0.0:
        return 120.0
    return float(10.0 * np.log10(max(sig_pow, 1e-30) / err_pow))


class _SwiGLUBlock(nn.Module):
    def __init__(self, dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.down(F.silu(self.gate(h)) * self.up(h))


class _OutlierLinearBlock(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _OutlierConvBlock(nn.Module):
    def __init__(self, ch: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _site_metas(ponnx: onnx.ModelProto) -> list[tuple[str, list[GraphProto], list[dict[str, Any]]]]:
    out: list[tuple[str, list[GraphProto], list[dict[str, Any]]]] = []
    for node in ponnx.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        attrs = {a.name: a for a in node.attribute}
        gid = attrs["choice_group_id"].s.decode("utf-8")
        cands = list(attrs["candidates"].graphs)
        metas = [json.loads(raw.decode("utf-8")) for raw in attrs["candidate_meta_json"].strings]
        out.append((gid, cands, metas))
    return out


# ---------------------------------------------------------------------------
# (A) Structural + Precision composition & deduplication
# ---------------------------------------------------------------------------


def test_portable_composes_structural_and_precision_dialects_with_legality() -> None:
    torch.manual_seed(0)
    mod = _SwiGLUBlock().eval()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        ref = mod(x).numpy()

    ponnx_model, report = export_ponnx(
        mod,
        (x,),
        portable=True,
        max_k=2,
        calibration_data=[x, torch.randn(1, 4, 16)],
    )
    assert report.choice_site_count >= 1
    assert validate_ponnx(ponnx_model).valid

    sites = _site_metas(ponnx_model)
    all_dialects: set[str] = set()
    composed_sites = 0
    for gid, cands, metas in sites:
        dialects = {m.get("dialect") for m in metas if "dialect" in m}
        all_dialects.update(dialects)
        if "fp32_struct" in dialects:
            composed_sites += 1
            assert "fp16_struct" in dialects
            assert "int8_dynamic_struct" in dialects
            assert "static_qdq_int8_struct" in dialects
            # Check deduplication: structural candidate differs from baseline.
            assert _canonical_graph_signature(cands[1]) != _canonical_graph_signature(cands[0])
            # Verify materialization & execution of every composed candidate.
            for ci, m in enumerate(metas):
                if m.get("dialect") in (
                    "fp32_struct",
                    "fp16_struct",
                    "int8_dynamic_struct",
                    "static_qdq_int8_struct",
                ):
                    mat, _ = materialize_onnx(ponnx_model, {gid: ci}, check_model=True)
                    sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
                    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
                    assert np.isfinite(got).all()
                    assert _sqnr_db(ref, got) >= 15.0

    assert composed_sites >= 1
    assert {
        "fp32",
        "fp32_struct",
        "fp16",
        "ort_dynamic_int8",
        "static_qdq_int8",
        "fp16_struct",
        "int8_dynamic_struct",
        "static_qdq_int8_struct",
    }.issubset(all_dialects)

    # Check legality filtering per target EP for composed *_struct candidates.
    candidates_by_group: dict[str, list[onnx.ModelProto]] = {}
    meta_by_group: dict[str, list[dict[str, Any]]] = {}
    for gid, cands, metas in sites:
        if gid not in candidates_by_group:
            candidates_by_group[gid] = [
                helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]) for g in cands
            ]
            meta_by_group[gid] = metas

    allowed_cuda, _ = filter_candidates_for_backend(
        ponnx_model, candidates_by_group, backend="cuda", target_profile=TargetBackendProfile.cuda_gpu()
    )
    allowed_mlas, _ = filter_candidates_for_backend(
        ponnx_model, candidates_by_group, backend="cpu", target_profile=TargetBackendProfile.from_yaml("mlas_cpu")
    )
    allowed_trt, _ = filter_candidates_for_backend(
        ponnx_model, candidates_by_group, backend="trt", target_profile=TargetBackendProfile.from_yaml("tensorrt_gpu")
    )

    for gid, metas in meta_by_group.items():
        dialects_cuda = {metas[i].get("dialect") for i in allowed_cuda[gid]}
        dialects_mlas = {metas[i].get("dialect") for i in allowed_mlas[gid]}
        dialects_trt = {metas[i].get("dialect") for i in allowed_trt[gid]}
        if any(m.get("dialect") == "fp16_struct" for m in metas):
            assert "fp16_struct" in dialects_cuda
            assert "fp16_struct" in dialects_trt
            assert "fp16_struct" not in dialects_mlas
        if any(m.get("dialect") == "int8_dynamic_struct" for m in metas):
            assert "int8_dynamic_struct" in dialects_mlas
            assert "int8_dynamic_struct" not in dialects_cuda
            assert "int8_dynamic_struct" not in dialects_trt
        if any(m.get("dialect") == "static_qdq_int8_struct" for m in metas):
            assert "static_qdq_int8_struct" in dialects_trt
            assert "static_qdq_int8_struct" not in dialects_cuda
            assert "static_qdq_int8_struct" not in dialects_mlas


def test_canonical_graph_signature_deduplicates_renamed_clones() -> None:
    def _make_graph(prefix: str, recipe_name: str, extra_attr: int = 0) -> GraphProto:
        return helper.make_graph(
            nodes=[
                helper.make_node("Transpose", [recipe_name], [f"{prefix}_t"], name=f"{prefix}_tr", perm=[1, 0]),
                helper.make_node(
                    "Constant",
                    [],
                    [f"{prefix}_c"],
                    name=f"{prefix}_const",
                    value=numpy_helper.from_array(np.array([float(extra_attr)], dtype=np.float32), name=f"{prefix}_c"),
                ),
                helper.make_node("MatMul", [f"{prefix}_in", f"{prefix}_t"], [f"{prefix}_mm"], name=f"{prefix}_mm"),
                helper.make_node("Add", [f"{prefix}_mm", f"{prefix}_c"], [f"{prefix}_out"], name=f"{prefix}_add"),
            ],
            name=f"{prefix}_g",
            inputs=[helper.make_tensor_value_info(f"{prefix}_in", TensorProto.FLOAT, [2, 4])],
            outputs=[helper.make_tensor_value_info(f"{prefix}_out", TensorProto.FLOAT, [2, 4])],
            initializer=[],
        )

    rec_a = {"__w_a": WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [1, 0]})}
    rec_b = {"__w_b": WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [1, 0]})}
    g1 = _make_graph("s0_c1", "__w_a", extra_attr=1)
    g2 = _make_graph("s9_c2", "__w_b", extra_attr=1)
    g3 = _make_graph("s9_c3", "__w_b", extra_attr=2)

    assert _canonical_graph_signature(g1, rec_a) == _canonical_graph_signature(g2, rec_b)
    assert _canonical_graph_signature(g1, rec_a) != _canonical_graph_signature(g3, rec_b)


# ---------------------------------------------------------------------------
# (B) Pre-Cast Pure-Constant Subgraph Folding
# ---------------------------------------------------------------------------


def _build_swin_like_mask_graph() -> tuple[GraphProto, np.ndarray]:
    """Build a Swin-like shifted-window attention mask constant subgraph + MatMul + Add."""
    win_idx = np.array([0, 0, 1, 1], dtype=np.int32)
    shift_offset = np.array([0], dtype=np.int32)
    w_arr = np.random.RandomState(7).randn(4, 4).astype(np.float32) * 0.25

    mask_init = numpy_helper.from_array(win_idx, name="win_idx")
    shift_const = helper.make_node(
        "Constant",
        [],
        ["shift_val"],
        name="shift_const",
        value=numpy_helper.from_array(shift_offset, name="shift_val"),
    )
    neg_fill_const = helper.make_node(
        "Constant",
        [],
        ["neg_fill"],
        name="neg_fill_const",
        value=numpy_helper.from_array(np.array(-100.0, dtype=np.float32), name="neg_fill"),
    )
    zero_const = helper.make_node(
        "Constant",
        [],
        ["zero_fill"],
        name="zero_fill_const",
        value=numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero_fill"),
    )
    bias_const = helper.make_node(
        "Constant",
        [],
        ["mask_bias"],
        name="mask_bias_const",
        value=numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="mask_bias"),
    )
    reshape_shape_const = helper.make_node(
        "Constant",
        [],
        ["r_shape"],
        name="r_shape_const",
        value=numpy_helper.from_array(np.array([1, 4], dtype=np.int64), name="r_shape"),
    )
    unsq_axes_const = helper.make_node(
        "Constant",
        [],
        ["u_axes"],
        name="u_axes_const",
        value=numpy_helper.from_array(np.array([0], dtype=np.int64), name="u_axes"),
    )
    exp_shape_const = helper.make_node(
        "Constant",
        [],
        ["e_shape"],
        name="e_shape_const",
        value=numpy_helper.from_array(np.array([2, 1, 4], dtype=np.int64), name="e_shape"),
    )

    graph = helper.make_graph(
        nodes=[
            shift_const,
            neg_fill_const,
            zero_const,
            bias_const,
            reshape_shape_const,
            unsq_axes_const,
            exp_shape_const,
            helper.make_node("Cast", ["win_idx"], ["win_i64"], name="c_win", to=TensorProto.INT64),
            helper.make_node("Cast", ["shift_val"], ["shift_i64"], name="c_shift", to=TensorProto.INT64),
            helper.make_node("Equal", ["win_i64", "shift_i64"], ["eq_mask"], name="eq_win"),
            helper.make_node("Where", ["eq_mask", "zero_fill", "neg_fill"], ["raw_mask"], name="where_mask"),
            helper.make_node("Add", ["raw_mask", "mask_bias"], ["biased_mask"], name="add_bias"),
            helper.make_node("Reshape", ["biased_mask", "r_shape"], ["r_mask"], name="reshape_mask"),
            helper.make_node("Unsqueeze", ["r_mask", "u_axes"], ["u_mask"], name="unsq_mask"),
            helper.make_node("Expand", ["u_mask", "e_shape"], ["final_mask"], name="expand_mask"),
            helper.make_node("MatMul", ["x", "w"], ["mm_out"], name="mm"),
            helper.make_node("Add", ["mm_out", "final_mask"], ["y"], name="add_out"),
        ],
        name="swin_mask_graph",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 1, 4]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4]),
        ],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1, 4])],
        initializer=[mask_init],
    )
    return graph, w_arr


def test_pre_cast_fold_swin_mask_collapses_and_avoids_ort_memcpy(tmp_path: Path) -> None:
    src_graph, w_arr = _build_swin_like_mask_graph()
    orig_op_types = [n.op_type for n in src_graph.node]
    assert "Equal" in orig_op_types and "Where" in orig_op_types and "Expand" in orig_op_types

    folded = _fold_pure_constant_subgraphs(src_graph)
    # Original graph must not be mutated.
    assert [n.op_type for n in src_graph.node] == orig_op_types
    # Entire constant subgraph collapses to a single static initializer.
    assert [n.op_type for n in folded.node] == ["MatMul", "Add"]
    assert len(folded.initializer) == 1
    folded_arr = numpy_helper.to_array(folded.initializer[0])
    assert folded_arr.shape == (2, 1, 4)
    expected_mask = np.broadcast_to(
        np.array([[[0.5, 0.5, -99.5, -99.5]]], dtype=np.float32), (2, 1, 4)
    )
    assert np.allclose(folded_arr, expected_mask)

    # Lower through _build_whole_site_precision_candidate(precision="fp16").
    recipe_table: dict[str, WeightRecipe] = {}
    site_recipes: dict[str, WeightRecipe] = {}
    base_weights = {"w": torch.from_numpy(w_arr)}
    fp16_graph = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes=site_recipes,
        site_id="s0",
        cand_idx=1,
        act_input_names=("x",),
        weight_names_set={"w"},
    )
    assert fp16_graph is not None
    # Folded mask initializer must be cast to FLOAT16 and constant ops must be gone.
    assert len(fp16_graph.initializer) == 1
    assert fp16_graph.initializer[0].data_type == TensorProto.FLOAT16
    fp16_ops = {n.op_type for n in fp16_graph.node}
    assert fp16_ops.isdisjoint({"Equal", "Where", "Reshape", "Unsqueeze", "Expand"})

    # Compare FP32 vs FP16 candidate outputs in ORT and verify zero Memcpy fallback nodes.
    x_np = np.random.RandomState(11).randn(2, 1, 4).astype(np.float32)

    fp32_model = helper.make_model(
        src_graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]
    )
    fp32_model.graph.initializer.append(numpy_helper.from_array(w_arr, name="w"))
    fp32_sess = ort.InferenceSession(fp32_model.SerializeToString(), providers=["CPUExecutionProvider"])
    y_fp32 = fp32_sess.run(None, {"x": x_np})[0]

    fp16_model = helper.make_model(
        fp16_graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]
    )
    kept_inputs = [vi for vi in fp16_model.graph.input if vi.name != "w"]
    del fp16_model.graph.input[:]
    fp16_model.graph.input.extend(kept_inputs)
    w_fp16_name = next(iter(site_recipes.keys()))
    fp16_model.graph.initializer.append(
        numpy_helper.from_array(w_arr.astype(np.float16), name=w_fp16_name)
    )
    opt_path = tmp_path / "fp16_opt.onnx"
    sess_opts = ort.SessionOptions()
    sess_opts.optimized_model_filepath = str(opt_path)
    fp16_sess = ort.InferenceSession(
        fp16_model.SerializeToString(), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    y_fp16 = fp16_sess.run(None, {"x": x_np})[0]

    opt_model = onnx.load(str(opt_path))
    memcpy_nodes = [
        n for n in opt_model.graph.node if n.op_type in ("Memcpy", "MemcpyToHost", "MemcpyFromHost")
    ]
    assert memcpy_nodes == []
    assert np.allclose(y_fp16, y_fp32, atol=0.1, rtol=1e-2)


def test_pre_cast_fold_guards_and_remaining_ops() -> None:
    # 1. External initializer must NEVER be folded.
    ext_init = TensorProto()
    ext_init.name = "ext_w"
    ext_init.data_type = TensorProto.FLOAT
    ext_init.dims.extend([4])
    ext_init.data_location = TensorProto.EXTERNAL
    kv = ext_init.external_data.add()
    kv.key = "location"
    kv.value = "missing.bin"
    ext_graph = helper.make_graph(
        nodes=[
            helper.make_node("Add", ["ext_w", "inline_c"], ["sum_w"], name="add_ext"),
            helper.make_node("Add", ["x", "sum_w"], ["y"], name="add_out"),
        ],
        name="ext_guard",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        initializer=[
            ext_init,
            numpy_helper.from_array(np.ones(4, dtype=np.float32), name="inline_c"),
        ],
    )
    ext_folded = _fold_pure_constant_subgraphs(ext_graph)
    assert [n.op_type for n in ext_folded.node] == ["Add", "Add"]

    # 2. Byte-size limit prevents folding huge Expand outputs.
    big_graph = helper.make_graph(
        nodes=[
            helper.make_node("Expand", ["seed", "big_shape"], ["big_out"], name="big_expand"),
            helper.make_node("Add", ["x", "big_out"], ["y"], name="add_out"),
        ],
        name="size_guard",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1024])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1024])],
        initializer=[
            numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="seed"),
            numpy_helper.from_array(np.array([1, 1024], dtype=np.int64), name="big_shape"),
        ],
    )
    not_folded = _fold_pure_constant_subgraphs(big_graph, max_output_bytes=64)
    assert [n.op_type for n in not_folded.node] == ["Expand", "Add"]

    # 3. Remaining ops: Sub, Mul, Div (float + int), Squeeze, Slice, Concat, Transpose.
    ops_graph = helper.make_graph(
        nodes=[
            helper.make_node("Sub", ["a", "b"], ["d_sub"], name="sub"),
            helper.make_node("Mul", ["d_sub", "c"], ["d_mul"], name="mul"),
            helper.make_node("Div", ["d_mul", "two_f"], ["d_div"], name="div_f"),
            helper.make_node("Div", ["i_a", "i_b"], ["d_idiv"], name="div_i"),
            helper.make_node("Cast", ["d_idiv"], ["d_idiv_f"], name="cast_i", to=TensorProto.FLOAT),
            helper.make_node("Add", ["d_div", "d_idiv_f"], ["d_add"], name="add_fi"),
            helper.make_node("Squeeze", ["sq_src", "sq_axes"], ["sq_out"], name="sq"),
            helper.make_node("Slice", ["sq_out", "sl_s", "sl_e", "sl_a", "sl_st"], ["sl_out"], name="sl"),
            helper.make_node("Transpose", ["sl_out"], ["tr_out"], name="tr", perm=[1, 0]),
            helper.make_node("Concat", ["tr_out", "d_add"], ["cat_out"], name="cat", axis=0),
            helper.make_node("Add", ["x", "cat_out"], ["y"], name="add_out"),
        ],
        name="all_ops",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[
            numpy_helper.from_array(np.array([[10.0, 6.0]], dtype=np.float32), name="a"),
            numpy_helper.from_array(np.array([[2.0, 2.0]], dtype=np.float32), name="b"),
            numpy_helper.from_array(np.array([[3.0, 3.0]], dtype=np.float32), name="c"),
            numpy_helper.from_array(np.array([[2.0, 2.0]], dtype=np.float32), name="two_f"),
            numpy_helper.from_array(np.array([[7, -7]], dtype=np.int32), name="i_a"),
            numpy_helper.from_array(np.array([[2, 2]], dtype=np.int32), name="i_b"),
            numpy_helper.from_array(np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=np.float32), name="sq_src"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), name="sq_axes"),
            numpy_helper.from_array(np.array([0, 0], dtype=np.int64), name="sl_s"),
            numpy_helper.from_array(np.array([2, 1], dtype=np.int64), name="sl_e"),
            numpy_helper.from_array(np.array([0, 1], dtype=np.int64), name="sl_a"),
            numpy_helper.from_array(np.array([1, 1], dtype=np.int64), name="sl_st"),
        ],
    )
    folded = _fold_pure_constant_subgraphs(ops_graph)
    assert [n.op_type for n in folded.node] == ["Add"]
    assert len(folded.initializer) == 1
    got = numpy_helper.to_array(folded.initializer[0])
    # tr_out = [[1.0, 3.0]], d_add = [[12.0 + 3.0, 6.0 - 3.0]] = [[15.0, 3.0]]
    expected = np.array([[1.0, 3.0], [15.0, 3.0]], dtype=np.float32)
    assert np.allclose(got, expected)

    # 4. Graph output node is not folded away, and non-constant input stays unfolded.
    out_const = helper.make_graph(
        nodes=[
            helper.make_node("Add", ["x", "c1"], ["mid"], name="non_const"),
            helper.make_node("Add", ["c1", "c2"], ["y"], name="out_const"),
        ],
        name="partial",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        outputs=[
            helper.make_tensor_value_info("mid", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2]),
        ],
        initializer=[
            numpy_helper.from_array(np.ones(2, dtype=np.float32), name="c1"),
            numpy_helper.from_array(np.ones(2, dtype=np.float32), name="c2"),
        ],
    )
    partial_folded = _fold_pure_constant_subgraphs(out_const)
    assert len(partial_folded.node) == 2


# ---------------------------------------------------------------------------
# (C) SmoothQuant (alpha=0.5) Outlier-Channel Migration
# ---------------------------------------------------------------------------


def test_smoothquant_scale_threshold_zero_safety_and_equivalence() -> None:
    rng = np.random.RandomState(0)
    w = rng.randn(16, 16).astype(np.float32)

    # Well-behaved activations (ratio <= 4.0) must NOT trigger SmoothQuant.
    well_behaved = np.full(16, 2.0, dtype=np.float32)
    well_behaved[0] = 6.0  # ratio = 3.0 <= 4.0
    assert _compute_smoothquant_scales(well_behaved, w, w_in_ch_axis=1) is None

    # Outlier activations (ratio > 4.0) with zero channel in both act and weight.
    outlier = np.full(16, 1.0, dtype=np.float32)
    outlier[0] = 50.0  # ratio = 50.0 > 4.0
    outlier[1] = 0.0  # zero activation channel
    w_zero = w.copy()
    w_zero[:, 2] = 0.0  # zero weight channel
    s = _compute_smoothquant_scales(outlier, w_zero, w_in_ch_axis=1)
    assert s is not None
    assert s.shape == (16,)
    assert np.isfinite(s).all()
    assert float(s.min()) >= 1e-3
    assert float(s.max()) <= 1e3
    assert np.isclose(s[1], 1e-3)

    # Exact FP32 mathematical equivalence: (X / s) @ (W * s) == X @ W.
    x = rng.randn(8, 16).astype(np.float32)
    x[:, 0] *= 50.0
    y_ref = x @ w.T
    y_smooth = (x / s[None, :]) @ (w * s[None, :]).T
    assert np.allclose(y_smooth, y_ref, rtol=1e-4, atol=1e-4)


def test_smoothquant_improves_sqnr_on_outlier_linear_dynamic_and_static_qdq() -> None:
    torch.manual_seed(42)
    dim = 64
    model = _OutlierLinearBlock(dim=dim).eval()
    with torch.no_grad():
        nn.init.normal_(model.proj.weight, std=0.1)
        nn.init.zeros_(model.proj.bias)

    def _make_outlier_batch(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(4, 16, dim, generator=g)
        x[..., :2] *= 60.0  # Strong outlier channels (ratio >> 4.0)
        return x

    calib = [_make_outlier_batch(i) for i in range(4)]
    x_eval = _make_outlier_batch(99)
    with torch.no_grad():
        ref = model(x_eval).numpy()

    # Compare dynamic INT8 WITH SmoothQuant (via calibration_data) vs WITHOUT.
    pm_dyn_sq, _ = export_ponnx(
        model,
        (x_eval,),
        enable_precision_choices=True,
        precision_choices=("int8_dynamic",),
        calibration_data=calib,
    )
    pm_dyn_raw, _ = export_ponnx(
        model,
        (x_eval,),
        enable_precision_choices=True,
        precision_choices=("int8_dynamic",),
    )
    assert validate_ponnx(pm_dyn_sq).valid
    sites_sq = _site_metas(pm_dyn_sq)
    sites_raw = _site_metas(pm_dyn_raw)
    gid_sq, cands_sq, metas_sq = sites_sq[0]
    gid_raw, _, metas_raw = sites_raw[0]
    dyn_sq_idx = next(i for i, m in enumerate(metas_sq) if m.get("precision") == "int8_dynamic")
    dyn_raw_idx = next(i for i, m in enumerate(metas_raw) if m.get("precision") == "int8_dynamic")
    assert any(n.op_type == "Mul" and n.name.endswith("_sq_mul") for n in cands_sq[dyn_sq_idx].node)

    mat_dyn_sq, _ = materialize_onnx(pm_dyn_sq, {gid_sq: dyn_sq_idx}, check_model=True)
    mat_dyn_raw, _ = materialize_onnx(pm_dyn_raw, {gid_raw: dyn_raw_idx}, check_model=True)
    y_dyn_sq = ort.InferenceSession(mat_dyn_sq.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat_dyn_sq.graph.input[0].name: x_eval.numpy()}
    )[0]
    y_dyn_raw = ort.InferenceSession(mat_dyn_raw.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat_dyn_raw.graph.input[0].name: x_eval.numpy()}
    )[0]
    sqnr_dyn_sq = _sqnr_db(ref, y_dyn_sq)
    sqnr_dyn_raw = _sqnr_db(ref, y_dyn_raw)
    assert sqnr_dyn_sq > sqnr_dyn_raw + 5.0, (
        f"Expected SmoothQuant dynamic INT8 SQNR gain > 5 dB, got {sqnr_dyn_sq:.2f} vs {sqnr_dyn_raw:.2f}"
    )

    # Compare static QDQ INT8 WITH SmoothQuant vs WITHOUT (act_samples=None).
    base_weights = {"proj.weight": model.proj.weight.detach(), "proj.bias": model.proj.bias.detach()}
    src_graph = _site_metas(pm_dyn_raw)[0][1][0]
    act_np_samples = [c.numpy() for c in calib]
    act_range_map = {"x": (float(min(c.min() for c in act_np_samples)), float(max(c.max() for c in act_np_samples)))}
    # Rename graph inputs to match outer name cleanly for direct helper check.
    in_name = src_graph.input[0].name
    rt_a: dict[str, WeightRecipe] = {}
    sr_a: dict[str, WeightRecipe] = {}
    rt_b: dict[str, WeightRecipe] = {}
    sr_b: dict[str, WeightRecipe] = {}
    # Find the actual weight tensor name inside the exported graph.
    src_weights = {
        inp
        for n in src_graph.node
        for inp in n.input
        if inp and inp in base_weights
    }
    if not src_weights:
        base_weights = {
            next(
                inp for n in src_graph.node if n.op_type == "Transpose" for inp in n.input
            ): model.proj.weight.detach()
        }
    qdq_sq = _build_whole_site_int8_static_qdq_candidate(
        src_graph,
        base_weights=base_weights,
        recipe_table=rt_a,
        site_recipes=sr_a,
        site_id="s0",
        cand_idx=1,
        act_input_names=("x",),
        act_ranges=act_range_map,
        act_samples={"x": act_np_samples},
    )
    qdq_raw = _build_whole_site_int8_static_qdq_candidate(
        src_graph,
        base_weights=base_weights,
        recipe_table=rt_b,
        site_recipes=sr_b,
        site_id="s0",
        cand_idx=2,
        act_input_names=("x",),
        act_ranges=act_range_map,
        act_samples=None,
    )
    assert qdq_sq is not None and qdq_raw is not None
    assert any(n.op_type == "Mul" and n.name.endswith("_sq_mul") for n in qdq_sq.node)
    assert not any(n.op_type == "Mul" and n.name.endswith("_sq_mul") for n in qdq_raw.node)

    # Execute both static QDQ graphs directly in ORT.
    def _run_qdq(g: GraphProto, recipes: dict[str, WeightRecipe]) -> np.ndarray:
        m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
        for wn, wt in base_weights.items():
            m.graph.initializer.append(numpy_helper.from_array(wt.numpy(), name=wn))
        if recipes:
            from markat.egraph.lazy_weights import WeightRecipeEvaluator
            from markat.ponnx.materializer import _evaluate_recipe_entry
            from markat.ponnx.schema import WeightRecipeTable

            ev_weights = dict(base_weights)
            for init in g.initializer:
                if init.name:
                    ev_weights[init.name] = torch.from_numpy(
                        np.array(numpy_helper.to_array(init), copy=True)
                    )
            ev = WeightRecipeEvaluator(ev_weights)
            memo: dict[str, torch.Tensor] = {}
            ids: dict[str, int] = {}
            tbl = WeightRecipeTable(recipes=recipes)
            for rn in sorted(recipes):
                t = _evaluate_recipe_entry(rn, tbl, ev, memo, ids)
                m.graph.initializer.append(numpy_helper.from_array(t.numpy(), name=rn))
        sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        return sess.run(None, {in_name: x_eval.numpy()})[0]

    # Compare against linear reference for the isolated subgraph.
    y_qdq_sq = _run_qdq(qdq_sq, sr_a)
    y_qdq_raw = _run_qdq(qdq_raw, sr_b)
    sub_m = helper.make_model(src_graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    for wn, wt in base_weights.items():
        sub_m.graph.initializer.append(numpy_helper.from_array(wt.numpy(), name=wn))
    sub_ref = ort.InferenceSession(sub_m.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x_eval.numpy()}
    )[0]
    sqnr_qdq_sq = _sqnr_db(sub_ref, y_qdq_sq)
    sqnr_qdq_raw = _sqnr_db(sub_ref, y_qdq_raw)
    assert sqnr_qdq_sq > sqnr_qdq_raw + 5.0, (
        f"Expected SmoothQuant static QDQ SQNR gain > 5 dB, got {sqnr_qdq_sq:.2f} vs {sqnr_qdq_raw:.2f}"
    )


def test_smoothquant_skips_well_behaved_layers_and_supports_conv() -> None:
    torch.manual_seed(3)
    # Well-behaved linear: SmoothQuant must NOT trigger.
    lin = _OutlierLinearBlock(dim=32).eval()
    calib_ok = [torch.randn(8, 32) for _ in range(4)]
    pm_ok, _ = export_ponnx(
        lin,
        (calib_ok[0],),
        enable_precision_choices=True,
        precision_choices=("int8_dynamic", "int8_static_qdq"),
        calibration_data=calib_ok,
    )
    assert validate_ponnx(pm_ok).valid
    for _, cands, metas in _site_metas(pm_ok):
        for g, m in zip(cands, metas):
            if m.get("precision") in ("int8_dynamic", "int8_static_qdq"):
                assert not any(n.name.endswith("_sq_mul") for n in g.node)

    # Outlier Conv2d: SmoothQuant triggers along channel dim 1 in static QDQ.
    conv_mod = _OutlierConvBlock(ch=16).eval()
    x_conv = torch.randn(2, 16, 8, 8)
    x_conv[:, 0, :, :] *= 40.0
    pm_conv, _ = export_ponnx(
        conv_mod,
        (x_conv,),
        enable_precision_choices=True,
        precision_choices=("int8_static_qdq",),
        calibration_data=[x_conv],
    )
    assert validate_ponnx(pm_conv).valid
    found_conv_sq = False
    for gid, cands, metas in _site_metas(pm_conv):
        for ci, (g, m) in enumerate(zip(cands, metas)):
            if m.get("precision") == "int8_static_qdq":
                if any(n.name.endswith("_sq_mul") for n in g.node):
                    found_conv_sq = True
                    mat, _ = materialize_onnx(pm_conv, {gid: ci}, check_model=True)
                    sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
                    got = sess.run(None, {mat.graph.input[0].name: x_conv.numpy()})[0]
                    assert np.isfinite(got).all()
    assert found_conv_sq
    assert _compute_per_channel_abs_max([np.empty((0, 4))], 1) is None


def test_integer_index_buffer_export_never_uses_uninitialized_memory() -> None:
    """Regression test for Swin relative_position_index tracing with torch.empty."""

    class _IndexLookupBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = nn.Parameter(torch.randn(16, 4))
            self.register_buffer("index_buf", torch.arange(16, dtype=torch.long) % 16)
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bias = self.table[self.index_buf].view(1, 16, 4)
            return self.proj(x + bias)

    torch.manual_seed(0)
    mod = _IndexLookupBlock().eval()
    x = torch.randn(1, 16, 4)
    pm, rep = export_ponnx(mod, (x,), portable=True, calibration_data=[(x,)])
    assert rep.choice_site_count >= 1
    assert validate_ponnx(pm).valid
