# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Control-flow acceptance for ticket MKT-104: nested ``cond`` + bounded ``scan``."""

from __future__ import annotations

import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from torch._higher_order_ops.scan import scan

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import QuantizationConfig, SimplificationConfig

_SCAN = str(torch.ops.higher_order.scan)
_COND = str(torch.ops.higher_order.cond)


def _targets(gm: fx.GraphModule) -> list[str]:
    return [str(node.target) for node in gm.graph.nodes]


def _compute_targets(gm: fx.GraphModule) -> list[str]:
    return [
        str(node.target)
        for node in gm.graph.nodes
        if node.op not in ("placeholder", "output")
    ]


def _combine(carry: torch.Tensor, x: torch.Tensor):
    updated = carry + x
    return updated, updated.clone()


class _CondScanModel(nn.Module):
    """Ten-step scan plus a ``cond`` whose branches are scalar identities."""

    def forward(
        self, pred: torch.Tensor, xs: torch.Tensor, init: torch.Tensor
    ):
        final, stacked = scan(_combine, init, xs)
        selected = torch.cond(pred, lambda t: t + 0, lambda t: t * 1, (final,))
        return selected, stacked


def _simplify(model: nn.Module, inputs: tuple[object, ...], backend):
    config = SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        target_backend=backend,
    )
    # MKT-1307 F1: cond/scan forwards cannot symbolic-trace, so ingest takes
    # the torch.export fallback; pin that expected warning here.
    with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
        return markat.simplify(model, example_inputs=inputs, config=config)


def test_backend_profiles_declare_if_and_scan_policy() -> None:
    for factory in (
        TargetBackendProfile.tensorrt_orin,
        TargetBackendProfile.tensorrt_thor,
    ):
        profile = factory()
        assert "If" in profile.supported_onnx_ops
        assert "Identity" in profile.supported_onnx_ops
        assert profile.unroll_fixed_scan is True

    qnn = TargetBackendProfile.qnn_htp()
    assert "If" not in qnn.supported_onnx_ops
    assert "Identity" in qnn.supported_onnx_ops
    assert qnn.unroll_fixed_scan is True

    openvino = TargetBackendProfile.openvino_cpu()
    assert "If" in openvino.supported_onnx_ops
    assert "Identity" in openvino.supported_onnx_ops
    assert openvino.unroll_fixed_scan is False


class _CondOnlyModel(nn.Module):
    """A ``cond`` whose branches simplify to an alias-breaking clone."""

    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(pred, lambda t: t + 0, lambda t: t * 1, (x,))


def test_qnn_cond_export_strict_partition_refuses_if() -> None:
    torch.manual_seed(109)
    model = _CondOnlyModel().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    inputs = (pred, x)

    gm, _report = _simplify(model, inputs, None)

    with pytest.raises(RuntimeError, match="single-EP partition") as excinfo:
        markat.export_onnx(
            gm,
            inputs,
            target_backend=TargetBackendProfile.qnn_htp(),
            strict_single_partition=True,
        )
    message = str(excinfo.value)
    assert "If" in message
    assert "Identity" not in message


def test_cond_and_bounded_scan_simplify_and_export_single_partition() -> None:
    torch.manual_seed(104)
    model = _CondScanModel().eval()
    xs = torch.randn(10, 2, 4)
    init = torch.zeros(2, 4)
    pred = torch.tensor(True)
    inputs = (pred, xs, init)

    gm, report = _simplify(model, inputs, TargetBackendProfile.tensorrt_orin())

    # 1. Both cond branches lost their ATen identity (the alias-safe clone is
    #    allowed; an add/mul identity is not).
    for branch in (gm.true_graph_0, gm.false_graph_0):
        compute = _compute_targets(branch)
        assert str(torch.ops.aten.add.Tensor) not in compute
        assert str(torch.ops.aten.mul.Tensor) not in compute
        assert len(compute) == 1

    # 2. The ten-step scan is unrolled and reported.
    assert _SCAN not in _targets(gm)
    assert _COND in _targets(gm)
    unroll_events = [
        event for event in report.rewrites if event.rule_name == "fixed_trip_scan_unroll"
    ]
    assert len(unroll_events) == 1
    assert "10 step(s)" in unroll_events[0].description

    # 3. Parity with the original model for both predicate outcomes.
    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), xs, init)
            actual = gm(torch.tensor(value), xs, init)
            assert len(actual) == 2
            assert torch.allclose(expected[0], actual[0], atol=1e-5)
            assert torch.allclose(expected[1], actual[1], atol=1e-5)

    # 4. Strict single-partition export keeps ONNX ``If`` and contains no loop.
    proto, export_report = markat.export_onnx(
        gm,
        inputs,
        target_backend=TargetBackendProfile.tensorrt_orin(),
        strict_single_partition=True,
    )
    assert "If" in export_report.op_histogram
    assert "Scan" not in export_report.op_histogram
    assert "Loop" not in export_report.op_histogram
    assert export_report.unsupported_ep_ops == []
    assert export_report.estimated_ep_partitions == 1
    assert export_report.onnx_checker_passed is True

    # 5. ONNX Runtime matches PyTorch for both outputs.
    session = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(session.get_inputs(), inputs)
    }
    ort_outputs = session.run(None, feeds)
    assert len(ort_outputs) == 2
    with torch.no_grad():
        expected = model(pred, xs, init)
    for ort_output, torch_output in zip(ort_outputs, expected):
        assert ort_output.shape == tuple(torch_output.shape)
        assert torch.allclose(
            torch.from_numpy(ort_output), torch_output, atol=1e-5
        )


def test_export_unrolls_scan_when_simplified_without_backend() -> None:
    torch.manual_seed(108)
    model = _CondScanModel().eval()
    xs = torch.randn(10, 2, 4)
    init = torch.zeros(2, 4)
    pred = torch.tensor(True)
    inputs = (pred, xs, init)

    gm, report = _simplify(model, inputs, None)
    assert _SCAN in _targets(gm)
    assert not any(
        event.rule_name == "fixed_trip_scan_unroll" for event in report.rewrites
    )

    proto, export_report = markat.export_onnx(
        gm,
        inputs,
        target_backend=TargetBackendProfile.tensorrt_orin(),
        strict_single_partition=True,
    )
    assert "If" in export_report.op_histogram
    assert "Scan" not in export_report.op_histogram
    assert "Loop" not in export_report.op_histogram
    assert export_report.unsupported_ep_ops == []
    assert export_report.estimated_ep_partitions == 1
    assert export_report.onnx_checker_passed is True

    session = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(session.get_inputs(), inputs)
    }
    ort_outputs = session.run(None, feeds)
    with torch.no_grad():
        expected = model(pred, xs, init)
    for ort_output, torch_output in zip(ort_outputs, expected):
        assert torch.allclose(
            torch.from_numpy(ort_output), torch_output, atol=1e-5
        )


def test_scan_kept_without_backend_and_exported_as_onnx_scan() -> None:
    torch.manual_seed(105)
    model = _CondScanModel().eval()
    xs = torch.randn(10, 2, 4)
    init = torch.zeros(2, 4)
    pred = torch.tensor(True)
    inputs = (pred, xs, init)

    gm, report = _simplify(model, inputs, None)

    assert _SCAN in _targets(gm)
    assert not any(
        event.rule_name == "fixed_trip_scan_unroll" for event in report.rewrites
    )

    _proto, export_report = markat.export_onnx(gm, inputs)
    assert export_report.op_histogram.get("Scan") == 1
    assert "Loop" not in export_report.op_histogram


def test_oversized_scan_is_not_unrolled_and_strict_export_refuses() -> None:
    torch.manual_seed(106)
    model = _CondScanModel().eval()
    xs = torch.randn(21, 2, 4)
    init = torch.zeros(2, 4)
    pred = torch.tensor(True)
    inputs = (pred, xs, init)

    gm, report = _simplify(model, inputs, None)
    assert _SCAN in _targets(gm)

    with pytest.raises(RuntimeError, match="single-EP partition") as excinfo:
        markat.export_onnx(
            gm,
            inputs,
            target_backend=TargetBackendProfile.tensorrt_orin(),
            strict_single_partition=True,
        )
    assert "Scan" in str(excinfo.value)


def _combine_two(carry, xs):
    first, second = carry
    x_first, x_second = xs
    next_first = first + x_first
    next_second = second + x_second
    return (next_first, next_second), (next_first.clone(), next_second.clone())


class _MultiLeafScanModel(nn.Module):
    def forward(
        self,
        xs_first: torch.Tensor,
        xs_second: torch.Tensor,
        init_first: torch.Tensor,
        init_second: torch.Tensor,
    ):
        return scan(
            _combine_two,
            (init_first, init_second),
            (xs_first, xs_second),
        )


def test_multi_leaf_scan_is_not_unrolled_and_strict_export_refuses() -> None:
    torch.manual_seed(107)
    model = _MultiLeafScanModel().eval()
    xs_first = torch.randn(5, 2)
    xs_second = torch.randn(5, 2)
    init_first = torch.zeros(2)
    init_second = torch.zeros(2)
    inputs = (xs_first, xs_second, init_first, init_second)

    gm, report = _simplify(model, inputs, None)
    assert _SCAN in _targets(gm)
    assert not any(
        event.rule_name == "fixed_trip_scan_unroll" for event in report.rewrites
    )

    with pytest.raises(RuntimeError, match="single-EP partition") as excinfo:
        markat.export_onnx(
            gm,
            inputs,
            target_backend=TargetBackendProfile.tensorrt_orin(),
            strict_single_partition=True,
        )
    assert "Scan" in str(excinfo.value)
