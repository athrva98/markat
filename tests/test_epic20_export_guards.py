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
    """Dead _assert_scalar/_assert_tensor_metadata/_is_all_true->item->sym_ite->ge chains are removed."""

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
    assert not any("_assert_" in t for t in targets)
    assert not any("_is_all_true" in t for t in targets)
    assert not any("item" in t for t in targets)
    assert not any("sym_ite" in t for t in targets)
    assert len(targets) == 1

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


def test_unwrap_exported_program_functionalizes_inplace_slice_copy() -> None:
    """In-place slice/select writes into new_full must functionalize instead of exporting zeros."""

    class _SliceAssign(nn.Module):
        def forward(self, sim: torch.Tensor, row_tail: torch.Tensor, col_tail: torch.Tensor) -> torch.Tensor:
            b, n, m = sim.shape
            out = sim.new_full((b, n + 1, m + 1), 0.0)
            out[:, :n, :m] = sim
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

    ep = torch.export.export(model, (sim, row_tail, col_tail))
    clean_gm = _unwrap_exported_program(ep)
    targets = [str(n.target) for n in clean_gm.graph.nodes if n.op == "call_function"]
    assert not any("copy_" in t for t in targets)

    pm, _ = export_ponnx(clean_gm, (sim, row_tail, col_tail))
    assert validate_ponnx(pm).valid
    m_onnx, _ = materialize_onnx(pm, {})
    feed = {inp.name: t.numpy() for inp, t in zip(m_onnx.graph.input, (sim, row_tail, col_tail))}
    got = ort.InferenceSession(m_onnx.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feed
    )[0]
    assert float(np.std(got)) > 0.1
    assert np.allclose(got, ref, atol=1e-5)

    # Verify non-mutable ExportedProgram skips functionalization cleanly.
    class _PureOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x) + 1.0

    pure_model = _PureOp().eval()
    x_pure = torch.randn(2, 4)
    ep_pure = torch.export.export(pure_model, (x_pure,))
    pure_gm = _unwrap_exported_program(ep_pure)
    assert torch.allclose(pure_gm(x_pure), pure_model(x_pure))
