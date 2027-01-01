# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for CPU-native .ponnx precision candidates and profile-driven selection."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from markat.backends import TargetBackendProfile
from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import (
    _build_whole_site_int8_dynamic_candidate,
    _build_whole_site_int8_static_qdq_candidate,
)
from markat.ponnx.schema import CHOICE_SITE_OP, WeightRecipe
from markat.resolve import resolve_ponnx


def _sqnr_and_cosine(ref: np.ndarray, got: np.ndarray) -> tuple[float, float]:
    ref_f = ref.astype(np.float64).ravel()
    got_f = got.astype(np.float64).ravel()
    err = ref_f - got_f
    denom = float(np.dot(err, err))
    sqnr = 999.0 if denom == 0.0 else 10.0 * float(np.log10(np.dot(ref_f, ref_f) / denom))
    cos = float(np.dot(ref_f, got_f) / (np.linalg.norm(ref_f) * np.linalg.norm(got_f) + 1e-12))
    return sqnr, cos


class _TransformerMLP(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ConvLinearNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.relu(self.conv(x))).flatten(1)
        return self.fc(h)


def _site_group_last_choices(pm) -> tuple[dict[str, int], dict[str, int]]:
    base_choices: dict[str, int] = {}
    last_choices: dict[str, int] = {}
    for node in pm.graph.node:
        if node.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in node.attribute if a.name == "candidates")
            base_choices[gid] = 0
            last_choices[gid] = len(cands) - 1
    return base_choices, last_choices


def test_w_transpose_recipe_validation_and_eval() -> None:
    r_ok = WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [1, 0]})
    assert r_ok.params["perm"] == [1, 0]
    with pytest.raises(ValueError, match="non-empty list of non-negative ints"):
        WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [-1, 0]})

    w = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    ev = WeightRecipeEvaluator({"w": w})
    assert torch.equal(ev.evaluate_node(ENode("w_transpose", (0,), ((1, 0),)), lambda _: w), w.T)
    assert torch.equal(ev.evaluate_node(ENode("w_transpose", (0,), ()), lambda _: w), w.T)
    with pytest.raises(ValueError, match="exactly 1 operand"):
        ev.evaluate_node(ENode("w_transpose", (0, 1), ()), lambda _: w)


def test_int8_dynamic_mlas_cpu_accuracy_and_monotonic_resolve() -> None:
    torch.manual_seed(0)
    model = _TransformerMLP(dim=64).eval()
    x = torch.randn(2, 8, 64)

    pm, rep = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.mlas_cpu(),
        enable_precision_choices=True,
        probe_ep=True,
    )
    assert validate_ponnx(pm).valid
    assert rep.choice_site_count >= 1

    base_c, last_c = _site_group_last_choices(pm)
    m_base, _ = materialize_onnx(pm, base_c)
    m_dyn, _ = materialize_onnx(pm, last_c)
    ops = [n.op_type for n in m_dyn.graph.node]
    assert "DynamicQuantizeLinear" in ops
    assert "MatMulInteger" in ops

    in_name = m_base.graph.input[0].name
    y_base = ort.InferenceSession(m_base.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    y_dyn = ort.InferenceSession(m_dyn.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    assert np.isfinite(y_dyn).all()
    sqnr, cos = _sqnr_and_cosine(y_base, y_dyn)
    assert sqnr >= 25.0
    assert cos >= 0.995

    resolved = resolve_ponnx(
        pm,
        backend="cpu",
        input_feed={in_name: x.numpy()},
        budget=6,
        check_output_finite=True,
    )
    assert resolved.lockfile.choices
    y_res = ort.InferenceSession(
        resolved.winning_model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {in_name: x.numpy()})[0]
    assert np.isfinite(y_res).all()
    sqnr_r, cos_r = _sqnr_and_cosine(y_base, y_res)
    assert sqnr_r >= 25.0
    assert cos_r >= 0.995


def test_int8_static_qdq_symmetric_asymmetric_and_zero_boundary() -> None:
    torch.manual_seed(1)
    model = _ConvLinearNet().eval()
    calib = [torch.randn(1, 3, 16, 16) for _ in range(3)]

    for profile in (
        TargetBackendProfile.openvino_ep_cpu(),
        TargetBackendProfile.from_yaml("qnn_htp"),
    ):
        pm, _ = export_ponnx(
            model,
            (calib[0],),
            target_profile=profile,
            enable_precision_choices=True,
            precision_choices=("int8_static_qdq",),
            calibration_data=calib[1:],
        )
        assert validate_ponnx(pm).valid
        base_c, last_c = _site_group_last_choices(pm)
        m_base, _ = materialize_onnx(pm, base_c)
        m_qdq, _ = materialize_onnx(pm, last_c)
        ops = [n.op_type for n in m_qdq.graph.node]
        assert "QuantizeLinear" in ops
        assert "DequantizeLinear" in ops

        in_name = m_base.graph.input[0].name
        y_base = ort.InferenceSession(m_base.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, {in_name: calib[0].numpy()}
        )[0]
        y_qdq = ort.InferenceSession(m_qdq.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, {in_name: calib[0].numpy()}
        )[0]
        assert np.isfinite(y_qdq).all()
        sqnr, cos = _sqnr_and_cosine(y_base, y_qdq)
        assert sqnr >= 20.0
        assert cos >= 0.99

    # Zero activation boundary must remain finite (scale clamped to 1e-8).
    zeros = torch.zeros(1, 3, 16, 16)
    pm_z, _ = export_ponnx(
        model,
        (zeros,),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("int8_static_qdq",),
    )
    _, last_z = _site_group_last_choices(pm_z)
    m_z, _ = materialize_onnx(pm_z, last_z)
    in_name = m_z.graph.input[0].name
    y_z = ort.InferenceSession(m_z.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: zeros.numpy()}
    )[0]
    assert np.isfinite(y_z).all()


def test_profile_driven_tpu_and_builder_guards() -> None:
    from onnx import TensorProto, helper

    # Ineligible empty/unsupported graphs return None cleanly.
    g_relu = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "relu_only",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    assert _build_whole_site_int8_dynamic_candidate(
        g_relu, base_weights={}, recipe_table={}, site_recipes={}, site_id="s0", cand_idx=1
    ) is None
    assert _build_whole_site_int8_static_qdq_candidate(
        g_relu, base_weights={}, recipe_table={}, site_recipes={}, site_id="s0", cand_idx=1
    ) is None

    # Gemm with alpha != 1 is skipped cleanly.
    g_bad_gemm = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w"], ["y"], alpha=2.0, transB=1)],
        "bad_gemm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    assert _build_whole_site_int8_dynamic_candidate(
        g_bad_gemm,
        base_weights={"w": torch.randn(4, 4)},
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
    ) is None

    # Control-flow ops are skipped cleanly.
    g_if = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["y"]),
            helper.make_node("QuantizeLinear", ["y", "s", "z"], ["yq"]),
        ],
        "unsafe_if",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("yq", TensorProto.INT8, [2, 4])],
    )
    assert _build_whole_site_int8_dynamic_candidate(
        g_if, base_weights={"w": torch.randn(4, 4)}, recipe_table={}, site_recipes={}, site_id="s0", cand_idx=1
    ) is None
    assert _build_whole_site_int8_static_qdq_candidate(
        g_if, base_weights={"w": torch.randn(4, 4)}, recipe_table={}, site_recipes={}, site_id="s0", cand_idx=1
    ) is None

    # TPU profile emits bf16 without hardcoded name checks.
    model = _TransformerMLP(dim=32).eval()
    x = torch.randn(1, 4, 32)
    pm_tpu, _ = export_ponnx(
        model, (x,), target_profile=TargetBackendProfile.tpu_xla(), enable_precision_choices=True
    )
    assert validate_ponnx(pm_tpu).valid
    _, last_tpu = _site_group_last_choices(pm_tpu)
    m_tpu, _ = materialize_onnx(pm_tpu, last_tpu)
    cast_tos = [
        next(a.i for a in n.attribute if a.name == "to")
        for n in m_tpu.graph.node
        if n.op_type == "Cast"
    ]
    assert TensorProto.BFLOAT16 in cast_tos


def test_int8_static_qdq_non_float_site_input_calibrates_internal_ops() -> None:
    """Non-float site inputs (e.g. int64 indices) must not drop internal activation calibration."""
    from onnx import numpy_helper

    class _IndexedScaledBlock(nn.Module):
        def __init__(self, dim: int = 32) -> None:
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h = torch.where(mask, x * 20.0, x * -5.0)
            return self.fc2(self.act(self.fc1(h)))

    torch.manual_seed(7)
    model = _IndexedScaledBlock(dim=32).eval()
    x = torch.randn(1, 8, 32)
    mask = (torch.arange(8) % 2 == 0).view(1, 8, 1).expand(1, 8, 32)

    pm, _ = export_ponnx(
        model,
        (x, mask),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("int8_static_qdq",),
    )
    assert validate_ponnx(pm).valid
    base_c, last_c = _site_group_last_choices(pm)
    m_base, _ = materialize_onnx(pm, base_c)
    m_qdq, _ = materialize_onnx(pm, last_c)

    const_vals = {
        n.output[0]: numpy_helper.to_array(next(a.t for a in n.attribute if a.name == "value"))
        for n in m_qdq.graph.node
        if n.op_type == "Constant"
    }
    ql_scales = [
        float(const_vals[n.input[1]])
        for n in m_qdq.graph.node
        if n.op_type == "QuantizeLinear"
    ]
    assert ql_scales
    assert all(abs(s - 1.0 / 127.0) > 1e-5 for s in ql_scales)

    feeds = {m_base.graph.input[0].name: x.numpy(), m_base.graph.input[1].name: mask.numpy()}
    y_base = ort.InferenceSession(m_base.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0]
    y_qdq = ort.InferenceSession(m_qdq.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0]
    assert np.isfinite(y_qdq).all()
    sqnr, cos = _sqnr_and_cosine(y_base, y_qdq)
    assert sqnr >= 20.0
    assert cos >= 0.99


def test_int8_static_qdq_skips_depthwise_conv_preserves_accuracy() -> None:
    """Depthwise Conv (group > 1) on imbalanced residual channels stays FP32 while regular ops quantize."""

    class _DepthwiseConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 8, 3, padding=1)
            self.dw = nn.Conv2d(8, 8, 3, padding=1, groups=8)
            self.pw = nn.Conv2d(8, 8, 1)
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0]).view(1, 8, 1, 1)
            h = self.dw(h * scale)
            h = self.pw(h / scale).mean(dim=(2, 3))
            return self.fc(h)

    torch.manual_seed(3)
    model = _DepthwiseConvNet().eval()
    x = torch.randn(1, 3, 16, 16)
    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("int8_static_qdq",),
    )
    assert validate_ponnx(pm).valid
    base_c, last_c = _site_group_last_choices(pm)
    m_base, _ = materialize_onnx(pm, base_c)
    m_qdq, _ = materialize_onnx(pm, last_c)

    dq_outputs = {n.output[0] for n in m_qdq.graph.node if n.op_type == "DequantizeLinear"}
    dw_convs = [
        n for n in m_qdq.graph.node
        if n.op_type == "Conv" and next((a.i for a in n.attribute if a.name == "group"), 1) > 1
    ]
    reg_convs = [
        n for n in m_qdq.graph.node
        if n.op_type == "Conv" and next((a.i for a in n.attribute if a.name == "group"), 1) == 1
    ]
    assert dw_convs
    assert reg_convs
    assert all(n.input[0] not in dq_outputs and n.input[1] not in dq_outputs for n in dw_convs)
    assert all(n.input[0] in dq_outputs for n in reg_convs)

    in_name = m_base.graph.input[0].name
    y_base = ort.InferenceSession(m_base.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    y_qdq = ort.InferenceSession(m_qdq.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    assert np.isfinite(y_qdq).all()
    sqnr, cos = _sqnr_and_cosine(y_base, y_qdq)
    assert sqnr >= 20.0
    assert cos >= 0.99


def test_int8_static_qdq_symmetry_dialects() -> None:
    """openvino_cpu emits uint8 act + int8 weight; tensorrt_gpu emits int8 act + int8 weight."""
    from onnx import numpy_helper

    torch.manual_seed(5)
    model = _ConvLinearNet().eval()
    x = torch.randn(1, 3, 16, 16)

    for profile, expected_act_zp_dtype in (
        (TargetBackendProfile.openvino_ep_cpu(), np.uint8),
        (TargetBackendProfile.from_yaml("tensorrt_gpu"), np.int8),
    ):
        pm, _ = export_ponnx(
            model,
            (x,),
            target_profile=profile,
            enable_precision_choices=True,
            precision_choices=("int8_static_qdq",),
        )
        _, last_c = _site_group_last_choices(pm)
        m_qdq, _ = materialize_onnx(pm, last_c)
        const_vals = {
            n.output[0]: numpy_helper.to_array(next(a.t for a in n.attribute if a.name == "value"))
            for n in m_qdq.graph.node
            if n.op_type == "Constant"
        }
        inits = {i.name: numpy_helper.to_array(i) for i in m_qdq.graph.initializer}
        ql_zps = [
            const_vals[n.input[2]]
            for n in m_qdq.graph.node
            if n.op_type == "QuantizeLinear"
        ]
        assert ql_zps
        assert all(zp.dtype == expected_act_zp_dtype for zp in ql_zps)
        if expected_act_zp_dtype == np.int8:
            assert all(int(zp) == 0 for zp in ql_zps)
        # Weight DQ zero-points are always per-channel int8.
        w_dq_zps = [
            const_vals[n.input[2]]
            for n in m_qdq.graph.node
            if n.op_type == "DequantizeLinear" and n.input[0] in inits
        ]
        assert w_dq_zps
        assert all(zp.dtype == np.int8 and zp.ndim == 1 for zp in w_dq_zps)


def test_int8_static_qdq_shared_transposed_weight_unique_ssa() -> None:
    """Shared weight feeding two Transpose(w, [1, 0]) -> MatMul nodes must pre-transpose before DQ and reuse one DQ with unique SSA outputs."""
    from onnx import TensorProto, checker, helper

    g_shared = helper.make_graph(
        [
            helper.make_node("Transpose", ["w"], ["wt1"], perm=[1, 0]),
            helper.make_node("MatMul", ["x", "wt1"], ["y1"]),
            helper.make_node("Transpose", ["w"], ["wt2"], perm=[1, 0]),
            helper.make_node("MatMul", ["x", "wt2"], ["y2"]),
            helper.make_node("Add", ["y1", "y2"], ["out"]),
        ],
        "shared_w_trans",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3, 4])],
    )
    w = torch.randn(4, 4)
    recipe_table: dict[str, WeightRecipe] = {}
    site_recipes: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_int8_static_qdq_candidate(
        g_shared,
        base_weights={"w": w},
        recipe_table=recipe_table,
        site_recipes=site_recipes,
        site_id="s0",
        cand_idx=1,
        act_input_names=("x",),
        act_ranges={"x": (-2.0, 2.0)},
    )
    assert cand is not None
    all_outputs = [o for n in cand.node for o in n.output if o]
    assert len(all_outputs) == len(set(all_outputs))
    # Zero Transpose nodes between DequantizeLinear and MatMul (TRT/Myelin QDQ fusion invariant).
    t_nodes = [n for n in cand.node if n.op_type == "Transpose" and n.name.endswith("_sqdq_transpose")]
    assert len(t_nodes) == 0
    w_dq_nodes = [n for n in cand.node if n.op_type == "DequantizeLinear" and n.name.endswith("_sqdq_dq")]
    assert len(w_dq_nodes) == 1
    assert all(n.input[1] == w_dq_nodes[0].output[0] for n in cand.node if n.op_type == "MatMul")
    assert len({n.name for n in cand.node if n.name}) == len([n.name for n in cand.node if n.name])

    # Materialize recipes (including w_transpose -> w_quant_int8 chain) and validate ORT execution.
    from markat.ponnx.materializer import _evaluate_recipe_entry
    from markat.ponnx.schema import WeightRecipeTable

    ev = WeightRecipeEvaluator({"w": w})
    rtable = WeightRecipeTable(recipes=dict(site_recipes))
    memo: dict[str, torch.Tensor] = {}
    ids: dict[str, int] = {}
    from onnx import numpy_helper

    cand.initializer.append(numpy_helper.from_array(w.numpy(), name="w"))
    for r_name in site_recipes:
        val = _evaluate_recipe_entry(r_name, rtable, ev, memo, ids)
        if r_name.endswith(("_q_0", "_s_0", "_t_0")):
            cand.initializer.append(numpy_helper.from_array(val.numpy(), name=r_name))
    model = helper.make_model(cand, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    checker.check_model(model)
    x_np = np.random.default_rng(0).standard_normal((2, 3, 4), dtype=np.float32)
    y = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x_np})[0]
    assert np.isfinite(y).all()
    assert y.shape == (2, 3, 4)


def test_int8_dynamic_vpmaddubsw_pair_bound_and_screener_attrs() -> None:
    """int8_dynamic must enforce |w_q[2k]|+|w_q[2k+1]| <= 128 for AVX2 vpmaddubsw safety."""
    from onnx import numpy_helper
    from markat.ponnx.exporter import _build_whole_site_int8_dynamic_candidate
    from markat.resolve.screener import _recipe_to_enode_and_inputs

    # Same-sign worst-case weights: without qdq_safe=True, adjacent pairs hit 127+127=254.
    torch.manual_seed(0)
    model = _TransformerMLP(dim=64).eval()
    with torch.no_grad():
        model.fc1.weight.fill_(1.0)
        model.fc2.weight.fill_(1.0)
    x = torch.randn(2, 8, 64)
    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.mlas_cpu(),
        enable_precision_choices=True,
    )
    _, last_c = _site_group_last_choices(pm)
    m_dyn, _ = materialize_onnx(pm, last_c)
    inits = {i.name: numpy_helper.to_array(i) for i in m_dyn.graph.initializer}
    mmi_nodes = [n for n in m_dyn.graph.node if n.op_type == "MatMulInteger"]
    assert mmi_nodes
    for node in mmi_nodes:
        w_q = inits[node.input[1]].astype(np.int32)
        pair_sum = np.abs(w_q[0::2, :]) + np.abs(w_q[1::2, :])
        assert int(pair_sum.max()) <= 128

    # Verify Stage-1 screener forwards w_transpose and w_quant_int8/scale recipe attrs.
    w_t = torch.randn(4, 4)
    en_t, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [1, 0]}), [w_t]
    )
    assert en_t.attrs == ((1, 0),)
    en_t_default, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_transpose", inputs=("w",)), [w_t]
    )
    assert en_t_default.attrs == ()
    en_q, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_quant_int8", inputs=("w",), params={"axis": 1, "qdq_safe": True}), [w_t]
    )
    assert en_q.attrs == (1, True)
    en_s, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_quant_int8_scale", inputs=("w",), params={"axis": 0, "qdq_safe": False}), [w_t]
    )
    assert en_s.attrs == (0, False)

    # Guard also holds on direct builder invocation.
    from onnx import TensorProto, helper

    g_mm = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "mm_adv",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8])],
    )
    sr: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_int8_dynamic_candidate(
        g_mm, base_weights={"w": torch.ones(8, 8)}, recipe_table={}, site_recipes=sr, site_id="s0", cand_idx=1
    )
    assert cand is not None
    assert all(r.params["qdq_safe"] is True for r in sr.values() if r.op in ("w_quant_int8", "w_quant_int8_scale"))
