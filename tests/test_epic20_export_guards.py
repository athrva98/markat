# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for stripping torch.export inline runtime guards and lowering bool reductions."""

from __future__ import annotations

import operator

import numpy as np
import onnxruntime as ort
import torch
import torch.fx as fx
import torch.nn as nn

from markat.frontend.ingest import _unwrap_exported_program
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx


class _FakeCallSpec:
    def __init__(self) -> None:
        self.out_spec = None


class _FakeExportedProgram:
    def __init__(self, gm: fx.GraphModule) -> None:
        self._gm = gm
        self.constants: dict[str, torch.Tensor] = {}
        self.call_spec = _FakeCallSpec()

    def module(self) -> fx.GraphModule:
        return self._gm


def test_unwrap_exported_program_strips_inline_guards_and_dead_is_all_true_chain() -> None:
    """Dead _assert_scalar/_assert_async/_is_all_true->item->sym_ite->ge chains are removed; _assert_tensor_metadata stays."""
    from markat.frontend.ingest import _target_op_name

    class _NoNameTarget:
        def __str__(self) -> str:
            return "custom.noop_identity"

    assert _target_op_name(_NoNameTarget()) == "noop_identity"

    def _sym_ite(cond, a, b):
        return a if cond else b

    g = fx.Graph()
    x = g.placeholder("x")
    y = g.call_function(torch.relu, (x,))
    # Simulate PyTorch 2.6+ torch.export inline guard chain on a boolean mask.
    mask = g.call_function(operator.gt, (x, 0.0))
    all_t = g.call_function(torch.ops.aten._is_all_true.default, (mask,))
    it = g.call_function(torch.ops.aten.item.default, (all_t,))
    _sym_ite.__name__ = "sym_ite"
    si = g.call_function(_sym_ite, (it, 1, 1))
    ge = g.call_function(operator.ge, (si, 1))
    g.call_function(torch.ops.aten._assert_scalar.default, (ge, "u0 >= 1"))
    g.call_function(torch.ops.aten._assert_tensor_metadata.default, (y,))
    g.call_function(torch.ops.aten._assert_async.default, (all_t, "ok"))
    g.output(y)
    src_gm = fx.GraphModule(nn.Module(), g)

    clean_gm = _unwrap_exported_program(_FakeExportedProgram(src_gm))  # type: ignore[arg-type]
    targets = [str(n.target) for n in clean_gm.graph.nodes if n.op == "call_function"]
    assert not any("_assert_scalar" in t or "_assert_async" in t for t in targets)
    assert any("_assert_tensor_metadata" in t for t in targets)
    assert not any("_is_all_true" in t for t in targets)
    assert not any("item" in t for t in targets)
    assert not any("sym_ite" in t for t in targets)
    assert len(targets) == 2

    x_in = torch.randn(2, 4)
    assert torch.allclose(clean_gm(x_in), torch.relu(x_in))


def test_unwrap_exported_program_lowers_live_is_all_true_and_is_any_true() -> None:
    """Live _is_all_true / _is_any_true lower to torch.all / torch.any and export cleanly to ONNX."""
    g = fx.Graph()
    x = g.placeholder("x")
    m = g.call_function(operator.gt, (x, 0.0))
    a = g.call_function(torch.ops.aten._is_all_true.default, (m,))
    b = g.call_function(torch.ops.aten._is_any_true.default, (m,))
    g.output((a, b))
    src_gm = fx.GraphModule(nn.Module(), g)

    clean_gm = _unwrap_exported_program(_FakeExportedProgram(src_gm))  # type: ignore[arg-type]
    targets = [n.target for n in clean_gm.graph.nodes if n.op == "call_function"]
    assert torch.all in targets
    assert torch.any in targets
    assert not any("_is_all_true" in str(t) or "_is_any_true" in str(t) for t in targets)

    x_in = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    out_all, out_any = clean_gm(x_in)
    assert bool(out_all.item()) is False
    assert bool(out_any.item()) is True

    pm, _ = export_ponnx(clean_gm, (x_in,))
    assert validate_ponnx(pm).valid
    m_onnx, _ = materialize_onnx(pm, {})
    in_name = m_onnx.graph.input[0].name
    o_all, o_any = ort.InferenceSession(
        m_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {in_name: x_in.numpy()})
    assert np.array_equal(o_all, np.array(False))
    assert np.array_equal(o_any, np.array(True))


def test_export_ponnx_splits_mismatched_choice_group_signatures() -> None:
    """Sites with identical structural group IDs but different candidate menus get distinct group IDs."""
    from markat.backends import TargetBackendProfile
    from markat.ponnx.schema import CHOICE_SITE_OP

    class _RegAndDepthwise(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_reg = nn.Conv2d(4, 4, 3, padding=1)
            self.act1 = nn.ReLU()
            self.conv_dw = nn.Conv2d(4, 4, 3, padding=1, groups=4)
            self.act2 = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act2(self.conv_dw(self.act1(self.conv_reg(x))))

    torch.manual_seed(0)
    model = _RegAndDepthwise().eval()
    x = torch.randn(1, 4, 16, 16)
    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("fp16", "int8_static_qdq"),
        max_k=4,
    )
    assert validate_ponnx(pm).valid

    group_counts: dict[str, set[int]] = {}
    last_choices: dict[str, int] = {}
    for nd in pm.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            group_counts.setdefault(gid, set()).add(len(cands))
            last_choices[gid] = len(cands) - 1

    assert group_counts
    assert all(len(counts) == 1 for counts in group_counts.values())
    m_last, _ = materialize_onnx(pm, last_choices)
    in_name = m_last.graph.input[0].name
    y = ort.InferenceSession(m_last.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    assert np.isfinite(y).all()


def test_export_ponnx_functionalizes_inplace_slice_copy() -> None:
    """In-place slice/select writes stay intact in ingest_model and functionalize inside export_ponnx."""
    from markat.ponnx.exporter import _graph_has_mutable_op

    class _SliceAssign(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 6)

        def forward(self, sim: torch.Tensor, row_tail: torch.Tensor, col_tail: torch.Tensor) -> torch.Tensor:
            h = self.proj(sim)
            b, n, m = h.shape
            out = h.new_full((b, n + 1, m + 1), 0.0)
            out[:, :n, :m] = h
            out[:, :-1, -1] = row_tail
            out[:, -1, :-1] = col_tail
            return out

    torch.manual_seed(0)
    model = _SliceAssign().eval()
    sim = torch.randn(1, 6, 6)
    row_tail = torch.randn(1, 6)
    col_tail = torch.randn(1, 6)
    with torch.no_grad():
        ref = model(sim, row_tail, col_tail).numpy()

    # ingest_model / _unwrap_exported_program MUST keep in-place copy_ intact
    # for downstream FX passes (idiom_diagnostics, loop_hoister).
    ep = torch.export.export(model, (sim, row_tail, col_tail))
    clean_gm = _unwrap_exported_program(ep)
    targets = [str(n.target) for n in clean_gm.graph.nodes if n.op == "call_function"]
    assert any("copy_" in t for t in targets)
    assert _graph_has_mutable_op(clean_gm) is True

    # Both nn.Module and unwrapped GraphModule inputs functionalize inside export_ponnx.
    for inp_mod in (model, clean_gm):
        pm, _ = export_ponnx(inp_mod, (sim, row_tail, col_tail))
        assert validate_ponnx(pm).valid
        m_onnx, _ = materialize_onnx(pm, {})
        feed = {inp.name: t.numpy() for inp, t in zip(m_onnx.graph.input, (sim, row_tail, col_tail))}
        got = ort.InferenceSession(m_onnx.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, feed
        )[0]
        assert float(np.std(got)) > 0.1
        assert np.allclose(got, ref, atol=1e-5)

    # Verify non-mutable GraphModule skips functionalization cleanly.
    class _PureOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x) + 1.0

    pure_model = _PureOp().eval()
    x_pure = torch.randn(2, 4)
    ep_pure = torch.export.export(pure_model, (x_pure,))
    pure_gm = _unwrap_exported_program(ep_pure)
    assert _graph_has_mutable_op(pure_gm) is False
    assert torch.allclose(pure_gm(x_pure), pure_model(x_pure))


def test_unwrap_exported_program_pins_implicit_full_int64_dtype() -> None:
    """Implicit integer `torch.full((1, 4), 0)` must pin dtype=int64 in FX and execute as int64 in ORT."""
    from onnx import TensorProto

    class _FullWhere(nn.Module):
        def forward(self, mask: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            pos = torch.full((1, 4), 0, device=mask.device)
            return torch.where(mask, idx, pos)

    model = _FullWhere().eval()
    mask = torch.tensor([[True, False, True, False]], dtype=torch.bool)
    idx = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    with torch.no_grad():
        ref = model(mask, idx).numpy()

    ep = torch.export.export(model, (mask, idx))
    raw_full_nodes = [
        n
        for n in ep.module().graph.nodes
        if n.op == "call_function" and "full" in str(n.target)
    ]
    assert raw_full_nodes
    assert any("dtype" not in n.kwargs for n in raw_full_nodes)

    clean_gm = _unwrap_exported_program(ep)
    pinned_full_nodes = [
        n
        for n in clean_gm.graph.nodes
        if n.op == "call_function" and "full" in str(n.target)
    ]
    assert pinned_full_nodes
    assert all(n.kwargs.get("dtype") == torch.int64 for n in pinned_full_nodes)

    pm, _ = export_ponnx(clean_gm, (mask, idx), enable_precision_choices=False)
    assert validate_ponnx(pm).valid
    m_onnx, _ = materialize_onnx(pm, {})
    assert m_onnx.graph.output[0].type.tensor_type.elem_type == TensorProto.INT64
    const_dtypes = [
        a.t.data_type
        for n in m_onnx.graph.node
        if n.op_type == "Constant"
        for a in n.attribute
        if a.name == "value" and a.HasField("t")
    ]
    init_dtypes = [t.data_type for t in m_onnx.graph.initializer]
    assert TensorProto.FLOAT not in const_dtypes
    assert TensorProto.FLOAT not in init_dtypes

    feed = {inp.name: t.numpy() for inp, t in zip(m_onnx.graph.input, (mask, idx))}
    got = ort.InferenceSession(m_onnx.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feed
    )[0]
    assert got.dtype == np.int64
    assert np.array_equal(got, ref)


def test_collect_onnx_internal_activation_ranges_reshapes_scalar_to_rank1() -> None:
    """0D captured scalar activations must reshape to match promoted [1] ONNX ValueInfo inputs."""
    from onnx import TensorProto, helper

    from markat.ponnx.exporter import _collect_onnx_internal_activation_ranges

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    scale_vi = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
    w_init = helper.make_tensor("w", TensorProto.FLOAT, [4, 4], np.eye(4, dtype=np.float32).ravel())
    graph = helper.make_graph(
        [
            helper.make_node("Div", ["x", "scale"], ["xs"]),
            helper.make_node("MatMul", ["xs", "w"], ["y"]),
        ],
        "scalar_in_g",
        [x_vi, scale_vi],
        [y_vi],
        initializer=[w_init],
    )
    captured = {
        "outer_x": [np.ones((2, 4), dtype=np.float32)],
        "outer_scale": [np.array(2.0, dtype=np.float32)],  # 0D scalar!
    }
    ranges = _collect_onnx_internal_activation_ranges(
        graph,
        ["outer_x", "outer_scale"],
        captured,
        {},
        opset_version=17,
    )
    assert "xs" in ranges
    lo, hi = ranges["xs"]
    assert np.isclose(lo, 0.5)
    assert np.isclose(hi, 0.5)
