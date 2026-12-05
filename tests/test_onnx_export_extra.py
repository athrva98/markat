"""Extra exporter tests: report summaries, EP auditing, strict partition guard, rollout opt-out."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import onnx
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from onnx import TensorProto, helper

from markat.backends.profiles import TargetBackendProfile
from markat.exporter.onnx_export import (
    ONNXExportReport,
    _audit_ep_partitions,
    _graph_attributes,
    export_hoisted_bundle,
    export_onnx,
)
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import HoistedDiffusionRollout


def _proto_with_unsupported_op() -> onnx.ModelProto:
    node = helper.make_node("WeirdOp", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        "audit",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    return helper.make_model(graph)


def test_export_report_summary() -> None:
    report = ONNXExportReport(
        onnx_path=Path("model.onnx"),
        model_size_bytes=2048,
        total_nodes=4,
        op_histogram={"Gemm": 1},
        num_quantize_nodes=2,
        num_dequantize_nodes=2,
        unsupported_ep_ops=[],
        estimated_ep_partitions=1,
        onnx_checker_passed=True,
    )
    summary = report.summary()
    assert "2.00 KB" in summary
    assert "YES (0 CPU fallbacks)" in summary
    assert "ORT Parity" not in summary

    report.ort_fidelity = FidelityMetrics(
        max_abs_error=1e-4,
        mean_abs_error=1e-6,
        relative_l2_error=1e-5,
        cosine_similarity=1.0,
        sqnr_db=80.0,
    )
    assert "ORT Parity vs Torch" in report.summary()


def _proto_with_if_branches(
    then_nodes: list[onnx.NodeProto],
    else_nodes: list[onnx.NodeProto],
) -> onnx.ModelProto:
    then_branch = helper.make_graph(
        then_nodes,
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [1])],
    )
    else_branch = helper.make_graph(
        else_nodes,
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [1])],
    )
    node = helper.make_node(
        "If",
        ["cond"],
        ["y"],
        then_branch=then_branch,
        else_branch=else_branch,
    )
    graph = helper.make_graph(
        [node],
        "audit",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    return helper.make_model(graph)


def test_audit_ep_partitions_unsupported_and_nvdla() -> None:
    assert _audit_ep_partitions(_proto_with_unsupported_op(), None) == ([], [], 1)

    profile = TargetBackendProfile.tensorrt_orin(enable_nvdla_stems=True)
    unsupported, illegal, partitions = _audit_ep_partitions(
        _proto_with_unsupported_op(), profile
    )
    assert "WeirdOp" in unsupported
    assert "WeirdOp" in illegal
    assert partitions == 1


def test_audit_ep_partitions_recurses_into_if_branches() -> None:
    supported = _proto_with_if_branches(
        [helper.make_node("Identity", ["x"], ["then_out"])],
        [helper.make_node("Identity", ["x"], ["else_out"])],
    )
    unsupported, illegal, partitions = _audit_ep_partitions(
        supported, TargetBackendProfile.tensorrt_orin()
    )
    assert unsupported == []
    assert illegal == []
    assert partitions == 1

    nested_unsupported = _proto_with_if_branches(
        [helper.make_node("WeirdOp", ["x"], ["then_out"])],
        [helper.make_node("Identity", ["x"], ["else_out"])],
    )
    unsupported, _illegal, partitions = _audit_ep_partitions(
        nested_unsupported, TargetBackendProfile.tensorrt_orin()
    )
    assert "WeirdOp" in unsupported
    assert "If" not in unsupported
    assert "Identity" not in unsupported
    assert partitions == 2


def test_graph_attributes_walks_graph_and_graphs_attributes() -> None:
    first = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["first_out"])],
        "first",
        [],
        [helper.make_tensor_value_info("first_out", TensorProto.FLOAT, [1])],
    )
    second = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["second_out"])],
        "second",
        [],
        [helper.make_tensor_value_info("second_out", TensorProto.FLOAT, [1])],
    )

    graph_attributes = helper.make_node(
        "If", ["cond"], ["y"], then_branch=first, else_branch=second
    )
    assert sorted(graph.name for graph in _graph_attributes(graph_attributes)) == [
        "first",
        "second",
    ]

    graphs_attribute = onnx.AttributeProto(
        name="bodies", type=onnx.AttributeProto.GRAPHS
    )
    graphs_attribute.graphs.extend([first, second])
    repeated_attributes = helper.make_node("Synthetic", ["cond"], ["y"])
    repeated_attributes.attribute.append(graphs_attribute)
    assert sorted(graph.name for graph in _graph_attributes(repeated_attributes)) == [
        "first",
        "second",
    ]


def test_strict_single_partition_raises() -> None:
    model = nn.Sequential(nn.Linear(4, 4))
    x = torch.randn(2, 4)
    backend = dataclasses.replace(
        TargetBackendProfile.tensorrt_orin(), supported_onnx_ops=frozenset()
    )
    with pytest.raises(RuntimeError, match="single-EP partition"):
        export_onnx(
            model,
            x,
            target_backend=backend,
            strict_single_partition=True,
            verify_ort=False,
        )


class _Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x) + cache + t.unsqueeze(1)


def test_bundle_can_skip_ort_rollout_verification(tmp_path: Path) -> None:
    torch.manual_seed(190)
    scene = fx.symbolic_trace(nn.Linear(4, 4).eval())
    step = fx.symbolic_trace(_Step().eval())
    rollout = HoistedDiffusionRollout(
        scene_encoder=scene,
        denoise_step=step,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=2,
    ).eval()

    init = torch.randn(2, 4)
    cache = torch.randn(2, 4)
    report = export_hoisted_bundle(
        rollout,
        init,
        [cache],
        output_dir=tmp_path / "bundle",
        verify_ort_rollout=False,
    )
    assert report.ort_rollout_fidelity is None
    assert report.scene_onnx_path.exists()
    assert report.step_onnx_path.exists()
