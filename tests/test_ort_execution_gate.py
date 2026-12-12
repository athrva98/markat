# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-107 CI execution gate: ONNX Runtime must run real Markat artifacts.

Every required test job executes this module. Each case exports a
representative Markat artifact, loads it with ONNX Runtime on the CPU
execution provider, runs it, and asserts numerical parity against PyTorch.
Structural audits and ``verify_ort=False`` do not satisfy the gate: the
export calls below keep ONNX Runtime verification enabled and the tests create
their own session and run it.

Coverage: FP32 ResNet-18, ConvNeXt-Tiny, and ViT-B/32 (random weights), static
INT8 ResNet-18 on the TensorRT Orin profile (with the fused-kernel audit), a
single dynamic-batch MLP artifact served at B=1/4/8, FP16 / INT8_DYNAMIC /
INT8_WEIGHT_ONLY MLPs on the generic ORT CPU profile (FP16 also under a
symbolic batch dimension), and the combined ``cond`` + bounded ``scan`` model
executed for both predicate outcomes.

Deliberate omission: a static INT8 export of the *dynamic-shape* MLP is not
part of the gate. ``torch.export`` symbolic capture of the INT8 fake-quant
modules fails (the fake-quant ops do not lower under symbolic tracing), so the
artifact cannot be produced; the static-shape INT8 path is covered by
ResNet-18 above.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch._higher_order_ops.scan import scan
from torch.export import Dim

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    QuantScheme,
    SimplificationConfig,
    StructuralConfig,
)
from markat.exporter.onnx_export import export_onnx

from _ort_host_probe import describe_host, output_saturation_fraction


def _real_model_config() -> SimplificationConfig:
    """Golden-suite setting: quantization off, weight-value structure passes off."""
    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )


def _resnet_int8_config() -> SimplificationConfig:
    # MKT-1339: INT8-static is now priced at its measured 150x rollout
    # distortion, so at a 30 dB budget the planner no longer selects it and
    # this execution gate would exercise no INT8 graph. Widen the budget
    # (the ``_single_scheme_config`` forcing idiom below) to keep exercising
    # the INT8 ORT execution path; the measured SQNR/cosine floors in the
    # test are unchanged.
    return SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            verify_end_to_end=False,
            candidate_schemes=[
                QuantScheme.FP32,
                QuantScheme.FP16,
                QuantScheme.INT8_STATIC_QDQ,
            ],
        ),
    )


def _resnet18() -> nn.Module:
    return torchvision.models.resnet18(weights=None)


def _convnext_tiny() -> nn.Module:
    return torchvision.models.convnext_tiny(weights=None)


def _vit_b_32() -> nn.Module:
    """ViT-B/32 with a re-initialized head.

    torchvision zero-initializes the classifier head, which would make a parity
    check vacuous; the head is re-initialized so the comparison exercises the
    patch embedding, transformer blocks, and classifier.
    """
    model = torchvision.models.vit_b_32(weights=None, image_size=128)
    with torch.no_grad():
        nn.init.normal_(model.heads.head.weight, std=0.02)
        nn.init.zeros_(model.heads.head.bias)
    return model


#: name -> (builder, example shape). Batch 2 everywhere; vision cases use the
#: smallest input that keeps the real architecture intact.
_REAL_MODEL_CASES: dict[str, tuple[Callable[[], nn.Module], tuple[int, ...]]] = {
    "resnet18": (_resnet18, (2, 3, 64, 64)),
    "convnext_tiny": (_convnext_tiny, (2, 3, 128, 128)),
    "vit_b_32": (_vit_b_32, (2, 3, 128, 128)),
}


def _session(proto) -> ort.InferenceSession:
    return ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().reshape(-1)


def _cosine(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    return float(F.cosine_similarity(_flat(reference), _flat(candidate), dim=0))


def _sqnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference = _flat(reference)
    noise = reference - _flat(candidate)
    signal_power = float(reference.pow(2).sum())
    noise_power = float(noise.pow(2).sum())
    if noise_power == 0.0:
        return float("inf")
    return float(10.0 * torch.log10(torch.tensor(signal_power / noise_power)))


@pytest.mark.parametrize("model_name", sorted(_REAL_MODEL_CASES))
def test_real_model_fp32_ort_execution_and_parity(
    model_name: str, tmp_path: Path
) -> None:
    builder, shape = _REAL_MODEL_CASES[model_name]
    torch.manual_seed(1070)
    model = builder().eval()
    example = torch.randn(*shape)

    gm, _simplify_report = markat.simplify(
        model, example_inputs=example, config=_real_model_config()
    )
    artifact = tmp_path / f"{model_name}_fp32.onnx"
    proto, export_report = export_onnx(gm, example, output_path=artifact)

    assert export_report.onnx_checker_passed is True
    # ORT verification stayed on during export, and the session below is a
    # second, independent load-and-execute from the written artifact.
    assert export_report.ort_fidelity is not None
    session = ort.InferenceSession(
        str(artifact), providers=["CPUExecutionProvider"]
    )
    actual = session.run(
        None, {session.get_inputs()[0].name: example.numpy()}
    )[0]
    with torch.no_grad():
        expected = model(example)

    assert actual.shape == tuple(expected.shape)
    np.testing.assert_allclose(actual, expected.numpy(), rtol=0.0, atol=1e-5)
    assert _cosine(expected, torch.from_numpy(actual)) >= 0.999


def test_resnet18_static_int8_ort_execution_fusion_and_parity(tmp_path: Path) -> None:
    torch.manual_seed(1071)
    model = _resnet18().eval()
    calibration = [torch.randn(2, 3, 64, 64) for _ in range(3)]

    gm, _simplify_report = markat.simplify(
        model,
        example_inputs=calibration[0],
        calibration_data=calibration,
        config=_resnet_int8_config(),
    )
    artifact = tmp_path / "resnet18_int8.onnx"
    proto, export_report = export_onnx(
        gm,
        calibration[0],
        output_path=artifact,
        target_backend=TargetBackendProfile.tensorrt_orin(),
        require_fused_int8=True,
    )

    assert export_report.onnx_checker_passed is True
    audit = export_report.fusion_audit
    assert audit["qlinear_conv"] >= 15
    assert audit["unfused_qdq_around_quantized"] == 0
    assert export_report.ort_fidelity is not None

    session = ort.InferenceSession(
        str(artifact), providers=["CPUExecutionProvider"]
    )
    actual = session.run(
        None, {session.get_inputs()[0].name: calibration[0].numpy()}
    )[0]
    with torch.no_grad():
        expected = model(calibration[0])

    candidate = torch.from_numpy(actual)
    # Per-channel QDQ weight scales bound adjacent same-sign pairs to <= 128, so
    # AVX2 vpmaddubsw and VNNI vpdpbusd produce identical int32 accumulations and
    # every host clears the strict parity floors.
    assert _sqnr_db(expected, candidate) >= 25.0, (
        f"INT8 ORT SQNR below strict floor [{describe_host()}]"
    )
    assert _cosine(expected, candidate) >= 0.99, (
        f"INT8 ORT cosine below strict floor [{describe_host()}]"
    )
    saturation = output_saturation_fraction(proto, actual)
    assert saturation < 0.02, (
        f"INT8 output grid saturation {saturation:.4f} >= 0.02 "
        f"[{describe_host()}]"
    )


class _DynamicMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def test_dynamic_batch_mlp_ort_execution_at_1_4_8(tmp_path: Path) -> None:
    torch.manual_seed(1072)
    model = _DynamicMLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)
    dynamic_shapes = {"x": {0: batch}}

    gm, _simplify_report = markat.simplify(
        model,
        example_inputs=example,
        config=SimplificationConfig(quantization=QuantizationConfig(enabled=False)),
        dynamic_shapes=dynamic_shapes,
    )
    artifact = tmp_path / "dynamic_mlp.onnx"
    _proto, export_report = export_onnx(
        gm, example, output_path=artifact, dynamic_shapes=dynamic_shapes
    )

    assert export_report.onnx_checker_passed is True
    assert export_report.ort_fidelity is not None

    # One artifact, one session, three batch sizes: no re-export per shape.
    session = ort.InferenceSession(
        str(artifact), providers=["CPUExecutionProvider"]
    )
    assert session.get_inputs()[0].shape[0] == "batch"
    input_name = session.get_inputs()[0].name
    for batch_size in (1, 4, 8):
        x = torch.randn(batch_size, 16)
        actual = session.run(None, {input_name: x.numpy()})[0]
        with torch.no_grad():
            expected = model(x).numpy()
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-5)


class _SchemeMLP(nn.Module):
    """8 -> 32 -> 8 MLP small enough to keep the gate cheap."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


#: scheme -> (cosine floor, rtol, atol). FP16 stores exported weights at ~1e-3
#: relative resolution, so an FP32-style 1e-5 absolute tolerance sits below the
#: representable spacing; INT8 admits a wider output error by design.
_LOW_PRECISION_TOLERANCES: dict[QuantScheme, tuple[float, float, float]] = {
    QuantScheme.FP16: (0.999, 1e-3, 1e-3),
    QuantScheme.INT8_DYNAMIC: (0.99, 2e-2, 2e-2),
    QuantScheme.INT8_WEIGHT_ONLY: (0.99, 2e-2, 2e-2),
}


def _single_scheme_config(scheme: QuantScheme) -> SimplificationConfig:
    """Plan exactly one low-precision scheme on the generic ORT CPU profile."""
    return SimplificationConfig(
        # The gate exercises the dtype/execution path, not graph rewriting.
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, scheme],
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            verify_end_to_end=False,
            enable_smoothquant=False,
        ),
        verify_numerics=False,
    )


def _assert_low_precision_parity(
    actual: np.ndarray, expected: torch.Tensor, scheme: QuantScheme
) -> None:
    cosine_floor, rtol, atol = _LOW_PRECISION_TOLERANCES[scheme]
    expected_np = expected.numpy()
    assert actual.shape == expected_np.shape
    np.testing.assert_allclose(actual, expected_np, rtol=rtol, atol=atol)
    assert _cosine(expected, torch.from_numpy(actual)) >= cosine_floor


@pytest.mark.parametrize("scheme", sorted(_LOW_PRECISION_TOLERANCES))
def test_cpu_profile_low_precision_mlp_ort_execution_and_parity(
    scheme: QuantScheme, tmp_path: Path
) -> None:
    """``target_backend=None`` must still export and run every declared scheme.

    The generic ORT CPU profile declares FP16, INT8_DYNAMIC, and
    INT8_WEIGHT_ONLY legal, so each one has to survive a real session load and
    ``session.run`` against the PyTorch reference.
    """
    torch.manual_seed(1074)
    model = _SchemeMLP().eval()
    calibration = [torch.randn(2, 8) for _ in range(2)]

    # config.target_backend stays None: that is the generic ORT CPU profile.
    gm, report = markat.simplify(
        model,
        example_inputs=calibration[0],
        calibration_data=calibration,
        config=_single_scheme_config(scheme),
    )
    assert {
        decision.scheme for decision in report.quantization_map.values()
    } == {scheme}

    artifact = tmp_path / f"mlp_{scheme.value}.onnx"
    _proto, export_report = export_onnx(gm, calibration[0], output_path=artifact)
    assert export_report.onnx_checker_passed is True
    assert export_report.ort_fidelity is not None

    session = ort.InferenceSession(
        str(artifact), providers=["CPUExecutionProvider"]
    )
    actual = session.run(
        None, {session.get_inputs()[0].name: calibration[0].numpy()}
    )[0]
    with torch.no_grad():
        expected = model(calibration[0])

    _assert_low_precision_parity(actual, expected, scheme)


def test_fp16_symbolic_batch_mlp_ort_execution_and_parity(tmp_path: Path) -> None:
    """One artifact, one session: FP16 must serve every concrete batch size."""
    torch.manual_seed(1075)
    model = _SchemeMLP().eval()
    example = torch.randn(4, 8)
    calibration = [torch.randn(2, 8) for _ in range(2)]
    batch = Dim("batch", min=1, max=8)
    dynamic_shapes = {"x": {0: batch}}

    gm, report = markat.simplify(
        model,
        example_inputs=example,
        calibration_data=calibration,
        config=_single_scheme_config(QuantScheme.FP16),
        dynamic_shapes=dynamic_shapes,
    )
    assert {
        decision.scheme for decision in report.quantization_map.values()
    } == {QuantScheme.FP16}

    artifact = tmp_path / "fp16_dynamic_mlp.onnx"
    _proto, export_report = export_onnx(
        gm, example, output_path=artifact, dynamic_shapes=dynamic_shapes
    )
    assert export_report.onnx_checker_passed is True
    assert export_report.ort_fidelity is not None

    session = ort.InferenceSession(
        str(artifact), providers=["CPUExecutionProvider"]
    )
    assert session.get_inputs()[0].shape[0] == "batch"
    input_name = session.get_inputs()[0].name
    for batch_size in (1, 8):
        x = torch.randn(batch_size, 8)
        actual = session.run(None, {input_name: x.numpy()})[0]
        with torch.no_grad():
            expected = model(x)
        _assert_low_precision_parity(actual, expected, QuantScheme.FP16)


_SCAN = str(torch.ops.higher_order.scan)
_COND = str(torch.ops.higher_order.cond)


def _combine(carry: torch.Tensor, x: torch.Tensor):
    updated = carry + x
    return updated, updated.clone()


class _CondScanModel(nn.Module):
    """Ten-step scan plus a ``cond`` whose branches are scalar identities."""

    def forward(self, pred: torch.Tensor, xs: torch.Tensor, init: torch.Tensor):
        final, stacked = scan(_combine, init, xs)
        selected = torch.cond(pred, lambda t: t + 0, lambda t: t * 1, (final,))
        return selected, stacked


def test_cond_and_bounded_scan_ort_execution_both_branches() -> None:
    torch.manual_seed(1073)
    model = _CondScanModel().eval()
    xs = torch.randn(10, 2, 4)
    init = torch.zeros(2, 4)
    pred = torch.tensor(True)
    inputs = (pred, xs, init)

    # MKT-1307 F1: cond/scan cannot symbolic-trace; the export fallback warns.
    with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
        gm, _simplify_report = markat.simplify(
            model,
            example_inputs=inputs,
            config=SimplificationConfig(
                quantization=QuantizationConfig(enabled=False),
                target_backend=TargetBackendProfile.tensorrt_orin(),
            ),
        )
    # The bounded scan is unrolled on the Orin profile, leaving ONNX ``If``.
    assert _SCAN not in {
        str(node.target) for node in gm.graph.nodes
    }
    assert _COND in {str(node.target) for node in gm.graph.nodes}

    proto, export_report = export_onnx(
        gm,
        inputs,
        target_backend=TargetBackendProfile.tensorrt_orin(),
        strict_single_partition=True,
    )
    assert "If" in export_report.op_histogram
    assert "Scan" not in export_report.op_histogram
    assert export_report.onnx_checker_passed is True
    assert export_report.ort_fidelity is not None

    session = _session(proto)
    input_names = [meta.name for meta in session.get_inputs()]
    for value in (True, False):
        feeds = {
            name: tensor.detach().cpu().numpy()
            for name, tensor in zip(input_names, (torch.tensor(value), xs, init))
        }
        ort_outputs = session.run(None, feeds)
        with torch.no_grad():
            expected = model(torch.tensor(value), xs, init)
        assert len(ort_outputs) == len(expected) == 2
        for ort_output, torch_output in zip(ort_outputs, expected):
            assert ort_output.shape == tuple(torch_output.shape)
            assert _cosine(torch_output, torch.from_numpy(ort_output)) >= 0.999
            np.testing.assert_allclose(
                ort_output, torch_output.numpy(), rtol=0.0, atol=1e-5
            )
