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
