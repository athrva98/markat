# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for >2 GiB external-data materialization and FP16 RMSNorm FP32 fencing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from markat.backends import TargetBackendProfile
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import _collect_fp16_norm_fp32_subgraph
from markat.ponnx.schema import CHOICE_SITE_OP
from markat.resolve.stage2 import _run_ort_outputs


def _build_tiny_linear_ponnx(dim: int = 32):
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.fc(x))

    torch.manual_seed(0)
    model = _Tiny().eval()
    x = torch.randn(2, dim)
    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=False,
    )
    return pm, x, model(x).detach().numpy()


def test_materialize_onnx_external_data_output_path_and_auto_spill(tmp_path: Path) -> None:
    """materialize_onnx writes external-data sidecar cleanly and checks file path without >2 GiB limit."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    out_p = tmp_path / "model.onnx"
    # Create a stale sidecar first to verify it gets replaced cleanly.
    stale_data = tmp_path / "model.onnx.data"
    stale_data.write_bytes(b"stale")

    m, rep = materialize_onnx(
        pm,
        {},
        output_path=out_p,
        external_data=None,
        external_data_threshold_bytes=1,  # Force auto-spill path deterministically.
        check_model=True,
    )
    assert rep.used_external_data is True
    assert rep.output_path == str(out_p)
    assert out_p.exists()
    assert stale_data.exists()
    assert stale_data.stat().st_size > 1024

    sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
    got = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0])
    assert np.allclose(got, ref, atol=1e-5)
    assert m.graph.initializer


def test_materialize_onnx_in_memory_check_via_external_sidecar_and_inline_save(tmp_path: Path) -> None:
    """In-memory check_model spills a clone when above threshold while preserving raw_data on returned proto."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    m_mem, rep_mem = materialize_onnx(
        pm,
        {},
        output_path=None,
        external_data_threshold_bytes=1,
        check_model=True,
    )
    assert rep_mem.used_external_data is True
    assert rep_mem.output_path is None
    # Returned proto must still hold inline raw_data (clone was spilled, not original).
    sess_mem = ort.InferenceSession(m_mem.SerializeToString(), providers=["CPUExecutionProvider"])
    got_mem = np.asarray(sess_mem.run(None, {sess_mem.get_inputs()[0].name: x.numpy()})[0])
    assert np.allclose(got_mem, ref, atol=1e-5)

    # Also cover explicit external_data=False inline save path.
    out_inline = tmp_path / "inline.onnx"
    _, rep_inline = materialize_onnx(
        pm,
        {},
        output_path=out_inline,
        external_data=False,
        check_model=True,
    )
    assert rep_inline.used_external_data is False
    assert out_inline.exists()
    assert not (tmp_path / "inline.onnx.data").exists()


def test_stage2_run_ort_outputs_external_data_path() -> None:
    """stage2._run_ort_outputs loads models above threshold via temp external-data sidecar."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    m, _ = materialize_onnx(pm, {}, check_model=True)
    in_name = m.graph.input[0].name
    outputs = _run_ort_outputs(
        m,
        {in_name: x.numpy()},
        providers=["CPUExecutionProvider"],
        external_data_threshold_bytes=1,
    )
    assert outputs is not None
    assert len(outputs) == 1
    assert np.allclose(outputs[0], ref, atol=1e-5)


def test_fp16_candidate_fences_rmsnorm_variance_reduction_in_fp32() -> None:
    """RMSNorm Pow->ReduceMean->Add(eps)->Sqrt->Reciprocal stays FP32 inside FP16 sites to prevent overflow."""

    class _InnerBlock(nn.Module):
        def __init__(self, dim: int = 32, eps: float = 1e-5) -> None:
            super().__init__()
            self.norm_w = nn.Parameter(torch.ones(dim))
            self.eps = eps
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.reciprocal(torch.sqrt(var + self.eps)) * self.norm_w
            return self.proj(h)

    class _Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _InnerBlock()
            self.tail = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.tail(self.block(x))

    torch.manual_seed(0)
    model = _Outer().eval()
    # Residual magnitude > 25,000 overflows IEEE FP16 on x^2 (> 65,504).
    x = torch.randn(1, 4, 32) * 25000.0
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=4,
    )
    assert validate_ponnx(pm).valid

    groups = {}
    for nd in pm.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            if len(cands) >= 2:
                groups[gid] = cands

    assert groups
    rms_groups = [
        cands for cands in groups.values() if _collect_fp16_norm_fp32_subgraph(cands[0].node)[0]
    ]
    assert rms_groups, f"Expected RMSNorm inside a ChoiceSite, got {list(groups)}"
    for cands in rms_groups:
        fp32_idxs, fp32_consts = _collect_fp16_norm_fp32_subgraph(cands[0].node)
        assert fp32_idxs
        assert fp32_consts
        c1 = cands[1]
        # Verify exponent / eps constants feeding RMSNorm stayed FLOAT (not FLOAT16).
        const_map = {
            n.output[0]: a.t.data_type
            for n in c1.node
            if n.op_type == "Constant"
            for a in n.attribute
            if a.name == "value" and a.HasField("t")
        }
        pow_nodes = [n for n in c1.node if n.op_type == "Pow"]
        assert pow_nodes
        assert const_map[pow_nodes[0].input[1]] == TensorProto.FLOAT
        # Verify MatMul still runs in FP16 via weight cast recipe / Cast nodes.
        assert any(n.op_type == "Cast" for n in c1.node)

    m_fp16, _ = materialize_onnx(pm, {gid: 1 for gid in groups}, check_model=True)
    sess = ort.InferenceSession(m_fp16.SerializeToString(), providers=["CPUExecutionProvider"])
    got = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0])
    assert np.isfinite(got).all()
    assert np.allclose(got, ref, rtol=1e-2, atol=1e-2)

    # Direct unit test for Pow->ReduceMean->Sqrt (without Add(eps)) branch too.
    g_no_add = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Pow", ["x", "two"], ["p"]),
            helper.make_node("ReduceMean", ["p"], ["m"]),
            helper.make_node("Sqrt", ["m"], ["s"]),
            helper.make_node("Reciprocal", ["s"], ["r"]),
        ],
        "rms_no_add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 1])],
    )
    idxs2, consts2 = _collect_fp16_norm_fp32_subgraph(g_no_add.node)
    assert idxs2 == {1, 2, 3, 4}
    assert consts2 == {"two"}


def test_estimate_proto_bytes_and_exporter_output_path_auto_spill(
    tmp_path: Path, monkeypatch
) -> None:
    """estimate_proto_bytes counts inline payloads safely (skipping EXTERNAL) and export_ponnx auto-spills."""
    from markat.ponnx import exporter as exp_mod
    from markat.ponnx.materializer import estimate_proto_bytes

    t_ext = TensorProto(name="ext", data_type=TensorProto.FLOAT, dims=[4])
    t_ext.data_location = TensorProto.EXTERNAL
    t_flt = helper.make_tensor("flt", TensorProto.FLOAT, [2], [1.0, 2.0])
    inner_g = helper.make_graph([], "sub", [], [], initializer=[t_flt])
    n_attr = helper.make_node("Dummy", [], ["out"], g=inner_g, ts=[t_flt])
    m = helper.make_model(helper.make_graph([n_attr], "top", [], [], initializer=[t_ext]))
    # t_ext contributes 0; inner_g (8B) + ts[0] (8B) = 16B.
    assert estimate_proto_bytes(m) == 16

    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)

    class _Small(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    out_ponnx = tmp_path / "small.ponnx"
    _, rep = export_ponnx(_Small().eval(), (torch.randn(1, 16),), output_path=out_ponnx)
    assert out_ponnx.exists()
    assert rep.external_data_path is not None
    assert rep.external_data_path.exists()


def test_stage2_run_ort_outputs_external_data_error_paths_and_norm_mid_graph(monkeypatch) -> None:
    """Cover stage2 external-data failure paths and FP16 RMSNorm upcast when norm consumes an FP16 op."""
    import onnx as onnx_mod

    pm, x, _ = _build_tiny_linear_ponnx(16)
    m, _ = materialize_onnx(pm, {}, check_model=True)
    # Missing input name returns None on external-data path.
    assert (
        _run_ort_outputs(
            m,
            {"wrong_name": x.numpy()},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )
        is None
    )
    # Invalid model with inline tensor on external-data path hits session-exception fallback and returns None.
    bad_g = helper.make_graph(
        [helper.make_node("NonExistentOp", ["x", "dummy"], ["y"])],
        "bad",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[numpy_helper.from_array(np.ones((4,), dtype=np.float32), "dummy")],
    )
    bad_m = helper.make_model(bad_g)
    assert (
        _run_ort_outputs(
            bad_m,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )
        is None
    )
    # Unsaveable model returns None cleanly.
    def _boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(onnx_mod, "save_model", _boom)
    assert (
        _run_ort_outputs(
            m,
            {m.graph.input[0].name: x.numpy()},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )
        is None
    )

    # Also exercise MatMul -> RMSNorm inside a single ChoiceSite (upcast from FP16 MatMul output).
    from markat.ponnx.exporter import _build_whole_site_precision_candidate

    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Constant", [], ["eps"], value=numpy_helper.from_array(np.array(1e-5, np.float32), "eps")),
            helper.make_node("Constant", [], ["axes"], value=numpy_helper.from_array(np.array([-1], np.int64), "axes")),
            helper.make_node("MatMul", ["x", "w"], ["h"]),
            helper.make_node("Pow", ["h", "two"], ["p"]),
            helper.make_node("ReduceMean", ["p", "axes"], ["mean"]),
            helper.make_node("Add", ["mean", "eps"], ["meps"]),
            helper.make_node("Sqrt", ["meps"], ["sq"]),
            helper.make_node("Reciprocal", ["sq"], ["rc"]),
            helper.make_node("Mul", ["h", "rc"], ["y"]),
        ],
        "mid_norm",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    recipes: dict = {}
    site_recipes: dict = {}
    c1 = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={"w": torch.eye(4)},
        recipe_table=recipes,
        site_recipes=site_recipes,
        site_id="s0",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w"},
    )
    assert c1 is not None
    # Verify both upcast (fp16->fp32 into Pow) and downcast (fp32->fp16 out of Reciprocal) exist.
    cast_tos = [a.i for n in c1.node if n.op_type == "Cast" for a in n.attribute if a.name == "to"]
    assert TensorProto.FLOAT in cast_tos
    assert TensorProto.FLOAT16 in cast_tos
    # Also verify non-norm Pow (not feeding ReduceMean) stays FP16 (not fenced).
    g_plain_pow = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Pow", ["x", "two"], ["p"]),
            helper.make_node("Relu", ["p"], ["y"]),
        ],
        "plain_pow",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    assert _collect_fp16_norm_fp32_subgraph(g_plain_pow.node) == (set(), set())

