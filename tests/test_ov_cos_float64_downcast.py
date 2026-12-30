# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for target-gated float64 Cos/Sin downcast on OpenVINO CPU profiles (#661)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from onnx import GraphProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from markat.backends import TargetBackendProfile, resolve_profile
from markat.ponnx import CHOICE_SITE_OP, export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import _downcast_fp64_trig_ops, _infer_graph_elem_types


class _DynSinCosPE(nn.Module):
    """Dynamic float64 sinusoidal positional encoding cast back to float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = x.to(torch.float64)
        div = torch.exp(torch.linspace(0, 1, x.shape[-1], dtype=torch.float64) * (-0.5))
        angles = pos * div
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(torch.float32)


class _MixedTrigAndLinear(nn.Module):
    """Mixed float64 trig + non-trig ops feeding a float32 Linear layer."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.to(torch.float64)
        pe = torch.cat([torch.sin(x64), torch.cos(x64)], dim=-1).to(torch.float32)
        return self.proj(pe)


def _inferred_elem_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model)
    return {
        vi.name: int(vi.type.tensor_type.elem_type)
        for vi in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
        if vi.type.HasField("tensor_type")
    }


def _iter_all_trig_nodes(graph: GraphProto) -> list[tuple[onnx.NodeProto, dict[str, int]]]:
    elems = _infer_graph_elem_types(graph)
    found: list[tuple[onnx.NodeProto, dict[str, int]]] = []
    for node in graph.node:
        if node.op_type in ("Cos", "Sin"):
            found.append((node, elems))
        for attr in node.attribute:
            if attr.HasField("g"):
                found.extend(_iter_all_trig_nodes(attr.g))
            for sub in attr.graphs:
                found.extend(_iter_all_trig_nodes(sub))
    return found


def _ort_cpu_supports_double_cos() -> bool:
    """Probe whether the active ORT CPU EP implements DOUBLE Cos(7)."""
    probe = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cos", ["x"], ["y"])],
            "probe_cos_f64",
            [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [1])],
            [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    try:
        ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    except ort.capi.onnxruntime_pybind11_state.NotImplemented:
        return False
    return True


def _run_ort_cpu(model: onnx.ModelProto, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return [np.asarray(y) for y in sess.run(None, feed)]


def test_profile_supports_fp64_trig_flags(tmp_path: Path) -> None:
    assert TargetBackendProfile.openvino_ep_cpu().supports_fp64_trig is False
    assert TargetBackendProfile.openvino_cpu().supports_fp64_trig is False

    assert resolve_profile(None).supports_fp64_trig is True
    assert TargetBackendProfile.mlas_cpu().supports_fp64_trig is True
    assert TargetBackendProfile.cuda_gpu().supports_fp64_trig is True
    assert TargetBackendProfile.tpu_xla().supports_fp64_trig is True
    assert TargetBackendProfile.from_yaml("tensorrt_gpu").supports_fp64_trig is True
    assert TargetBackendProfile.tensorrt_orin().supports_fp64_trig is True
    assert TargetBackendProfile.tensorrt_thor().supports_fp64_trig is True
    assert TargetBackendProfile.qnn_htp().supports_fp64_trig is True

    custom_false = tmp_path / "custom_no_fp64_trig.yaml"
    custom_false.write_text(
        "name: custom_ov\n"
        "ep_name: OpenVINOExecutionProvider\n"
        "qdq_dialect: ort_dynamic_and_static\n"
        "supports_fp64_trig: false\n",
        encoding="utf-8",
    )
    assert TargetBackendProfile.from_yaml(custom_false).supports_fp64_trig is False

    custom_default = tmp_path / "custom_default.yaml"
    custom_default.write_text(
        "name: custom_gpu\n"
        "ep_name: CUDAExecutionProvider\n"
        "qdq_dialect: ort_dynamic_and_static\n",
        encoding="utf-8",
    )
    assert TargetBackendProfile.from_yaml(custom_default).supports_fp64_trig is True


@pytest.mark.parametrize(
    "profile_factory",
    [TargetBackendProfile.openvino_ep_cpu, TargetBackendProfile.openvino_cpu],
)
def test_openvino_cpu_downcasts_sinusoidal_pe_cos_sin(profile_factory) -> None:
    torch.manual_seed(0)
    model = _DynSinCosPE().eval()
    x = torch.randn(2, 8, 4, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(model, (x,), target_profile=profile_factory())
    assert validate_ponnx(pm).valid

    onnx_model, _ = materialize_onnx(pm, {})
    onnx.checker.check_model(onnx_model)
    vmap = _inferred_elem_types(onnx_model)
    trig_nodes = [n for n in onnx_model.graph.node if n.op_type in ("Cos", "Sin")]
    assert len(trig_nodes) == 2
    for node in trig_nodes:
        assert vmap[node.input[0]] == TensorProto.FLOAT
        assert vmap[node.output[0]] == TensorProto.FLOAT
    # Both Sin and Cos share a single DOUBLE -> FLOAT entry Cast.
    assert trig_nodes[0].input[0] == trig_nodes[1].input[0]
    in_casts = [n for n in onnx_model.graph.node if n.op_type == "Cast" and n.output[0] == trig_nodes[0].input[0]]
    assert len(in_casts) == 1

    got = _run_ort_cpu(onnx_model, {onnx_model.graph.input[0].name: x.numpy()})[0]
    assert np.isfinite(got).all()
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "profile",
    [
        None,
        TargetBackendProfile.cuda_gpu(),
        TargetBackendProfile.from_yaml("tensorrt_gpu"),
    ],
)
def test_non_openvino_profiles_preserve_float64_cos_sin(profile: TargetBackendProfile | None) -> None:
    torch.manual_seed(0)
    model = _DynSinCosPE().eval()
    x = torch.randn(2, 8, 4, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(model, (x,), target_profile=profile)
    assert validate_ponnx(pm).valid

    onnx_model, _ = materialize_onnx(pm, {})
    onnx.checker.check_model(onnx_model)
    vmap = _inferred_elem_types(onnx_model)
    trig_nodes = [n for n in onnx_model.graph.node if n.op_type in ("Cos", "Sin")]
    assert len(trig_nodes) == 2
    for node in trig_nodes:
        assert vmap[node.input[0]] == TensorProto.DOUBLE
        assert vmap[node.output[0]] == TensorProto.DOUBLE

    in_name = onnx_model.graph.input[0].name
    got_ref = ReferenceEvaluator(onnx_model).run(None, {in_name: x.numpy()})[0]
    assert np.isfinite(got_ref).all()
    np.testing.assert_allclose(got_ref, ref, rtol=1e-6, atol=1e-6)
    if _ort_cpu_supports_double_cos():
        got = _run_ort_cpu(onnx_model, {in_name: x.numpy()})[0]
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_downcast_elides_cast_pair_and_exclusive_constant() -> None:
    vals = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    const_t = numpy_helper.from_array(vals, name="angles_const")
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["angles"], name="c0", value=const_t),
            helper.make_node("Cos", ["angles"], ["cos_f64"], name="cos0"),
            helper.make_node("Cast", ["cos_f64"], ["y"], name="cast_out", to=TensorProto.FLOAT),
        ],
        "const_cos_cast_f32",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        value_info=[helper.make_tensor_value_info("angles", TensorProto.DOUBLE, [4])],
    )
    rewritten = _downcast_fp64_trig_ops(graph, prefix="t")
    assert rewritten == 1
    assert [n.op_type for n in graph.node] == ["Constant", "Cos"]
    assert graph.node[0].attribute[0].t.data_type == TensorProto.FLOAT
    assert all(vi.name != "angles" for vi in graph.value_info)

    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    onnx.checker.check_model(model)
    got = _run_ort_cpu(model, {})[0]
    np.testing.assert_allclose(got, np.cos(vals).astype(np.float32), rtol=1e-6, atol=1e-6)


def test_downcast_exclusive_initializer_casts_back_for_double_output() -> None:
    vals = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)
    init = numpy_helper.from_array(vals, name="angles_init")
    graph = helper.make_graph(
        [helper.make_node("Sin", ["angles_init"], ["y"], name="sin0")],
        "init_sin_f64_out",
        [],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [4])],
        initializer=[init],
    )
    rewritten = _downcast_fp64_trig_ops(graph, prefix="")
    assert rewritten == 1
    assert graph.initializer[0].data_type == TensorProto.FLOAT
    assert [n.op_type for n in graph.node] == ["Sin", "Cast"]
    assert graph.node[1].attribute[0].i == TensorProto.DOUBLE

    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    onnx.checker.check_model(model)
    got = _run_ort_cpu(model, {})[0]
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, np.sin(vals), rtol=1e-6, atol=1e-6)


def test_downcast_shared_double_source_keeps_non_trig_fp64_and_handles_float_noop() -> None:
    # Shared DOUBLE constant feeds both Cos (trig) and Add (non-trig).
    # Constant must stay DOUBLE so Add retains full float64 precision.
    c_vals = np.array([1.0, 1e-12, 2.0, 3.0], dtype=np.float64)
    x_vals = np.array([1.0, 1.0, 0.5, -0.5], dtype=np.float64)
    const_t = numpy_helper.from_array(c_vals, name="shared_c_val")
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["shared_c"], name="c_shared", value=const_t),
            helper.make_node("Cos", ["shared_c"], ["cos_out"], name="cos_shared"),
            helper.make_node("Add", ["shared_c", "x"], ["add_out"], name="add_shared"),
            helper.make_node("Add", ["cos_out", "add_out"], ["y"], name="add_final"),
            helper.make_node("Identity", ["y"], ["y_id"], name="id_final"),
        ],
        "mixed_trig_nontrig",
        [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [4])],
        [helper.make_tensor_value_info("y_id", TensorProto.DOUBLE, [4])],
    )
    rewritten = _downcast_fp64_trig_ops(graph, prefix="mix")
    assert rewritten == 1
    assert graph.node[0].attribute[0].t.data_type == TensorProto.DOUBLE

    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    onnx.checker.check_model(model)
    vmap = _inferred_elem_types(model)
    cos_node = next(n for n in graph.node if n.op_type == "Cos")
    add_node = next(n for n in graph.node if n.name == "add_shared")
    assert vmap[cos_node.input[0]] == TensorProto.FLOAT
    assert vmap[cos_node.output[0]] == TensorProto.FLOAT
    assert vmap[add_node.input[0]] == TensorProto.DOUBLE
    assert vmap[add_node.output[0]] == TensorProto.DOUBLE

    got = _run_ort_cpu(model, {"x": x_vals})[0]
    ref = np.cos(c_vals) + (c_vals + x_vals)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    # Pure float32 graph is untouched (returns 0).
    f32_graph = helper.make_graph(
        [helper.make_node("Cos", ["a"], ["b"], name="cos_f32")],
        "f32_only",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [4])],
    )
    assert _downcast_fp64_trig_ops(f32_graph) == 0


def test_downcast_recurses_into_if_subgraph_and_preserves_outer_capture() -> None:
    then_graph = helper.make_graph(
        [helper.make_node("Cos", ["x"], ["t_out"], name="then_cos")],
        "then_branch",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.DOUBLE, [4])],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Sin", ["x"], ["e_out"], name="else_sin")],
        "else_branch",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.DOUBLE, [4])],
    )
    outer = helper.make_graph(
        [
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                name="if_node",
                then_branch=then_graph,
                else_branch=else_graph,
            )
        ],
        "outer_if",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.DOUBLE, [4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [4])],
    )
    rewritten = _downcast_fp64_trig_ops(outer, prefix="if")
    assert rewritten == 2
    for node, elems in _iter_all_trig_nodes(outer):
        assert elems[node.input[0]] == TensorProto.FLOAT

    model = helper.make_model(outer, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    onnx.checker.check_model(model)
    x_vals = np.array([0.1, 0.5, 1.0, 2.0], dtype=np.float64)
    got_t = _run_ort_cpu(model, {"cond": np.array(True), "x": x_vals})[0]
    got_e = _run_ort_cpu(model, {"cond": np.array(False), "x": x_vals})[0]
    np.testing.assert_allclose(got_t, np.cos(x_vals), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_e, np.sin(x_vals), rtol=1e-6, atol=1e-6)


def test_downcast_handles_mixed_dtype_model_and_choice_sites() -> None:
    torch.manual_seed(42)
    model = _MixedTrigAndLinear(dim=4).eval()
    x = torch.randn(2, 4, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("int8_dynamic",),
        max_k=4,
    )
    assert validate_ponnx(pm).valid

    # Verify zero DOUBLE Cos/Sin nodes inside any ChoiceSite candidate subgraph.
    base_choices: dict[str, int] = {}
    for node in pm.graph.node:
        if node.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            base_choices[gid] = 0
            cands = next(a.graphs for a in node.attribute if a.name == "candidates")
            for cand in cands:
                for trig, elems in _iter_all_trig_nodes(cand):
                    assert elems[trig.input[0]] == TensorProto.FLOAT

    onnx_base, _ = materialize_onnx(pm, base_choices)
    onnx.checker.check_model(onnx_base)
    vmap = _inferred_elem_types(onnx_base)
    trig_nodes = [n for n in onnx_base.graph.node if n.op_type in ("Cos", "Sin")]
    assert len(trig_nodes) == 2
    for trig in trig_nodes:
        assert vmap[trig.input[0]] == TensorProto.FLOAT
        assert vmap[trig.output[0]] == TensorProto.FLOAT

    got = _run_ort_cpu(onnx_base, {onnx_base.graph.input[0].name: x.numpy()})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
