"""Hardware-aware fused INT8 export: capability gating, output Q/DQ, fusion audit."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto, helper
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import markat
from markat.backends import profiles as profile_module
from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.calibration.profiler import LayerActivationStats
from markat.config import QuantScheme
from markat.exporter import onnx_export as onnx_export_module
from markat.exporter.dtype_gating import assert_exportable_dtypes
from markat.exporter.onnx_export import export_onnx
from markat.quantization.ops import (
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
)

from _ort_host_probe import describe_host, output_saturation_fraction


def _shared_qdq_graph(
    *, as_graph_output: bool = False, constant_params: bool = False
) -> onnx.GraphProto:
    """A graph whose single Q/DQ boundary feeds two consumers."""
    if constant_params:
        param_nodes = [
            helper.make_node(
                "Constant",
                [],
                ["scale_out"],
                value=helper.make_tensor("scale_value", TensorProto.FLOAT, [], [0.1]),
            ),
            helper.make_node(
                "Constant",
                [],
                ["zp_out"],
                value=helper.make_tensor("zp_value", TensorProto.INT8, [], [0]),
            ),
        ]
        dq_inputs = ["q", "scale_out", "zp_out"]
    else:
        param_nodes = []
        dq_inputs = ["q", "scale", "zp"]
    # The consumers are MatMul ops: duplication is gated on a fusable
    # quantized consumer (MKT-239), so the shared-boundary helper must feed
    # quantizable ops for the duplication assertions below to exercise the
    # cloning path. Plain float consumers (Relu/Sigmoid) are pinned
    # separately by ``test_per_consumer_qdq_keeps_boundary_shared_for_float_consumers``.
    nodes = [
        *param_nodes,
        helper.make_node("QuantizeLinear", ["x", dq_inputs[1], dq_inputs[2]], ["q"]),
        helper.make_node("DequantizeLinear", dq_inputs, ["dq"]),
        helper.make_node("MatMul", ["dq", "w1"], ["y1"], name="matmul_1"),
        helper.make_node("MatMul", ["dq", "w2"], ["y2"], name="matmul_2"),
    ]
    outputs = [
        helper.make_tensor_value_info("y1", TensorProto.FLOAT, [2, 4]),
        helper.make_tensor_value_info("y2", TensorProto.FLOAT, [2, 4]),
    ]
    if as_graph_output:
        outputs.append(helper.make_tensor_value_info("dq", TensorProto.FLOAT, [2, 4]))
    graph = helper.make_graph(
        nodes,
        "shared_qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        outputs,
    )
    graph.initializer.extend(
        [
            helper.make_tensor("w1", TensorProto.FLOAT, [4, 4], [0.1] * 16),
            helper.make_tensor("w2", TensorProto.FLOAT, [4, 4], [0.2] * 16),
        ]
    )
    if not constant_params:
        graph.initializer.extend(
            [
                helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
                helper.make_tensor("zp", TensorProto.INT8, [], [0]),
            ]
        )
    return graph


@pytest.mark.parametrize("constant_params", [False, True])
def test_per_consumer_qdq_duplicates_shared_boundary(
    constant_params: bool,
) -> None:
    graph = _shared_qdq_graph(constant_params=constant_params)
    initializer_count = len(graph.initializer)

    assert onnx_export_module._materialize_per_consumer_qdq(graph) == 1

    quantize = [node for node in graph.node if node.op_type == "QuantizeLinear"]
    dequantize = [node for node in graph.node if node.op_type == "DequantizeLinear"]
    assert len(quantize) == 2
    assert len(dequantize) == 2
    # Every consumer reads its own dequantized value and each pair owns its
    # own scale / zero-point initializer.
    consumer_inputs = {
        node.name: node.input[0]
        for node in graph.node
        if node.op_type == "MatMul"
    }
    assert consumer_inputs["matmul_1"] != consumer_inputs["matmul_2"]
    assert dequantize[0].input[1] != dequantize[1].input[1]
    assert dequantize[0].input[2] != dequantize[1].input[2]
    if not constant_params:
        assert len(graph.initializer) == initializer_count + 4
    onnx.checker.check_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    )


def test_per_consumer_qdq_duplicates_repeated_input_edges() -> None:
    # A quantizable consumer reading the shared tensor on both input edges
    # (MatMul(dq, dq)) still gets one pair per edge: the repeated edge is a
    # second consumer edge even though it is the same node.
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
            helper.make_node("MatMul", ["dq", "dq"], ["y"]),
        ],
        "repeated_edge",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    graph.initializer.extend(
        [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
            helper.make_tensor("zp", TensorProto.INT8, [], [0]),
        ]
    )

    assert onnx_export_module._materialize_per_consumer_qdq(graph) == 1
    matmul = next(node for node in graph.node if node.op_type == "MatMul")
    assert matmul.input[0] != matmul.input[1]
    assert len([n for n in graph.node if n.op_type == "DequantizeLinear"]) == 2


def test_per_consumer_qdq_keeps_nonconstant_parameters_shared() -> None:
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "x_scale"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "x_scale"], ["dq"]),
            helper.make_node("MatMul", ["dq", "w"], ["y1"]),
            helper.make_node("MatMul", ["dq", "w"], ["y2"]),
        ],
        "dynamic_scale",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("x_scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4]),
        ],
        [
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, [2, 4]),
        ],
    )

    assert onnx_export_module._materialize_per_consumer_qdq(graph) == 1
    assert len(graph.initializer) == 0
    dequantize = [node for node in graph.node if node.op_type == "DequantizeLinear"]
    assert all(node.input[1] == "x_scale" for node in dequantize)
    assert all(len(node.input) == 2 for node in dequantize)


def test_per_consumer_qdq_skips_single_consumer_and_graph_outputs() -> None:
    single = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
            helper.make_node("Relu", ["dq"], ["y"]),
        ],
        "single",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    single.initializer.extend(
        [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
            helper.make_tensor("zp", TensorProto.INT8, [], [0]),
        ]
    )
    assert onnx_export_module._materialize_per_consumer_qdq(single) == 0

    exposed = _shared_qdq_graph(as_graph_output=True)
    assert onnx_export_module._materialize_per_consumer_qdq(exposed) == 0


def test_per_consumer_qdq_keeps_boundary_shared_for_float_consumers() -> None:
    # MKT-239: a boundary feeding only plain float ops must stay shared.
    # The exact-GELU decomposition reads its input twice (Div for erf(x),
    # Mul for x * gelu(x)); duplicating the pair there adds a second
    # QuantizeLinear consumer to the producer Linear's float output, which
    # blocks ONNX Runtime from fusing that Linear into a QGemm at all.
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
            helper.make_node("Div", ["dq", "denom"], ["y1"]),
            helper.make_node("Mul", ["dq", "half"], ["y2"]),
        ],
        "gelu_shared_boundary",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, [2, 4]),
        ],
    )
    graph.initializer.extend(
        [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
            helper.make_tensor("zp", TensorProto.INT8, [], [0]),
            helper.make_tensor("denom", TensorProto.FLOAT, [], [1.4142]),
            helper.make_tensor("half", TensorProto.FLOAT, [], [0.5]),
        ]
    )
    initializer_count = len(graph.initializer)

    assert onnx_export_module._materialize_per_consumer_qdq(graph) == 0

    assert len([n for n in graph.node if n.op_type == "QuantizeLinear"]) == 1
    assert len([n for n in graph.node if n.op_type == "DequantizeLinear"]) == 1
    assert len(graph.initializer) == initializer_count
    for op_type in ("Div", "Mul"):
        consumer = next(node for node in graph.node if node.op_type == op_type)
        assert consumer.input[0] == "dq"


def test_per_consumer_qdq_duplicates_for_quantize_linear_consumer() -> None:
    # MKT-239 counterpart: a boundary feeding the next quantized module's
    # QuantizeLinear input boundary (plus a float residual Add) must still
    # duplicate, so the next module's op sees a single-consumer DQ and can
    # fuse (the ConvNeXt stage-transition depthwise shape).
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
            helper.make_node("QuantizeLinear", ["dq", "scale2", "zp"], ["q2"]),
            helper.make_node("Add", ["dq", "x"], ["y"]),
        ],
        "quantize_consumer_boundary",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    graph.initializer.extend(
        [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
            helper.make_tensor("zp", TensorProto.INT8, [], [0]),
            helper.make_tensor("scale2", TensorProto.FLOAT, [], [0.2]),
        ]
    )

    assert onnx_export_module._materialize_per_consumer_qdq(graph) == 1

    assert len([n for n in graph.node if n.op_type == "DequantizeLinear"]) == 2
    quantize_consumer = [
        node
        for node in graph.node
        if node.op_type == "QuantizeLinear" and node.input[0] == "dq"
    ]
    assert len(quantize_consumer) == 1
    add = next(node for node in graph.node if node.op_type == "Add")
    assert add.input[0] != "dq"
    onnx.checker.check_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    )


def _convnext_block_stats(amax: float, out_amax: float) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=torch.randn(4, 16),
        output_energy=1.0,
        max_abs_activation=amax,
        percentile_999_abs=amax * 0.95,
        min_activation=-amax,
        max_activation=amax,
        outlier_ratio=8.0,
        out_max_abs_activation=out_amax,
        out_percentile_999_abs=out_amax * 0.95,
        out_min_activation=-out_amax,
        out_max_activation=out_amax,
    )


class _ConvNeXtLikeBlock(nn.Module):
    """One ConvNeXt block in miniature: depthwise conv, NHWC expand/GELU/project."""

    def __init__(self) -> None:
        super().__init__()
        self.dw = StaticINT8QDQConv2d(
            nn.Conv2d(16, 16, 7, padding=3, groups=16, bias=True),
            stats=LayerActivationStats(
                sample_inputs=torch.randn(2, 16, 8, 8),
                output_energy=1.0,
                max_abs_activation=2.0,
                percentile_999_abs=1.9,
                min_activation=-2.0,
                max_activation=2.0,
                outlier_ratio=8.0,
                out_max_abs_activation=2.5,
                out_percentile_999_abs=2.4,
                out_min_activation=-2.5,
                out_max_activation=2.5,
            ),
        )
        self.ln = nn.LayerNorm(16)
        self.expand = StaticINT8QDQLinear(
            nn.Linear(16, 64), stats=_convnext_block_stats(3.1, 4.7)
        )
        self.act = nn.GELU()
        self.project = StaticINT8QDQLinear(
            nn.Linear(64, 16), stats=_convnext_block_stats(5.3, 2.9)
        )
        self.gamma = nn.Parameter(torch.ones(16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.ln(y)
        y = self.expand(y)
        y = self.act(y)
        y = self.project(y)
        y = (y * self.gamma).permute(0, 3, 1, 2)
        return x + y


def test_convnext_block_expand_linear_fuses_into_qgemm() -> None:
    # MKT-239 regression pin (executed form, deterministic): the expand
    # Linear's output boundary feeds both uses of the exact GELU
    # decomposition. Duplicating that boundary per consumer left the expand
    # Linear unfused (runtime weight DequantizeLinear every inference) while
    # the project Linear fused; on convnext_tiny that priced as a measured
    # ~2x ORT-CPU slowdown. The exported artifact must fuse every quantized
    # op in the block.
    torch.manual_seed(11)
    model = _ConvNeXtLikeBlock().eval()
    example = torch.randn(2, 16, 8, 8)

    _proto, report = export_onnx(model, example, verify_ort=True)

    assert report.onnx_checker_passed is True
    audit = report.fusion_audit
    assert audit["qlinear_conv"] == 1
    assert audit["qlinear_gemm"] == 2
    assert audit["quantized_conv"] == 0
    assert audit["quantized_matmul"] == 0
    assert audit["unfused_qdq_around_quantized"] == 0
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.sqnr_db > 25.0
from onnx import TensorProto, helper


def _stats(sample: torch.Tensor, amax: float) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=amax,
        percentile_999_abs=amax * 0.95,
        min_activation=-amax,
        max_activation=amax,
        outlier_ratio=8.0,
    )


def _resnet_config(profile: TargetBackendProfile | None) -> markat.SimplificationConfig:
    # The generic (``None``) profile has no BF16 GEMM kernel, so ask the planner
    # for the portable set explicitly; with ``target_backend`` set the profile's
    # own allowed schemes win in ``SimplificationConfig.__post_init__``.
    # MKT-1339: INT8-static is now priced at its measured 150x rollout
    # distortion, so at a 30 dB budget the planner no longer selects it and
    # these export/fusion tests would exercise no INT8 graph at all. Widen
    # the budget (the ``_single_scheme_config`` forcing idiom) to keep
    # exercising the INT8 export path; the tests' measured fidelity floors
    # (>= 29.75 dB FX, > 25 dB ORT) are unchanged.
    return markat.SimplificationConfig(
        target_backend=profile,
        quantization=markat.QuantizationConfig(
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


def _ort_cosine_floor() -> float:
    """Universal strict cosine floor for static-INT8 ORT parity across all hosts."""
    return 0.99


def _dump_int8_debug(
    proto: onnx.ModelProto,
    example_input: torch.Tensor,
    actual: torch.Tensor | None,
) -> torch.Tensor | None:
    """Dump the exported artifact and IO for cross-host INT8-parity triage.

    Enabled via ``MARKAT_DEBUG_DUMP``; CI uploads the directory on failure so
    a red run's artifact can be re-run through ORT on a green host — which is
    exactly how the drift-class runners were proven kernel-bound (same bytes:
    32.2 dB locally, 12.6 dB there). Returns the ORT output for reuse.
    """
    import numpy as np

    if actual is None:
        import onnxruntime as ort

        session = ort.InferenceSession(
            proto.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        actual = torch.from_numpy(
            session.run(None, {session.get_inputs()[0].name: example_input.numpy()})[0]
        )

    dump_dir = os.environ.get("MARKAT_DEBUG_DUMP")
    if not dump_dir:
        return actual
    tag = os.environ.get("MARKAT_DEBUG_TAG", "resnet18")
    out = Path(dump_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{tag}.onnx", "wb") as handle:
        handle.write(proto.SerializeToString())
    np.save(out / f"{tag}_input.npy", example_input.detach().numpy())
    np.save(out / f"{tag}_actual.npy", actual.detach().numpy())
    # Scale-shaped initializers: the calibration grid values are what a
    # cross-host hash difference would have to come from.
    scales: dict[str, list[float]] = {}
    for tensor in proto.graph.initializer:
        if tensor.data_type == onnx.TensorProto.FLOAT and len(tensor.dims) <= 4:
            arr = np.frombuffer(tensor.raw_data, dtype="<f4").reshape(tuple(tensor.dims))
            if arr.size <= 4096 and float(arr.min()) >= 0.0:
                scales[tensor.name] = [round(float(v), 9) for v in arr.flatten()]
    with open(out / f"{tag}_scales.json", "w", encoding="utf-8") as handle:
        json.dump(scales, handle, indent=1, sort_keys=True)
    return actual


def _resnet_int8_inputs() -> tuple[nn.Module, list[torch.Tensor]]:
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None).eval()
    calibration = [torch.randn(2, 3, 64, 64) for _ in range(3)]
    return model, calibration


def _assert_no_bfloat16_conv(model: nn.Module, proto: onnx.ModelProto) -> None:
    for module in model.modules():
        if isinstance(module, HalfPrecisionConv2d):
            assert module.qweight.dtype is not torch.bfloat16
    assert not any(
        tensor.data_type == onnx.TensorProto.BFLOAT16 for tensor in proto.graph.initializer
    )


def test_resnet18_static_int8_fuses_on_tensorrt_profile() -> None:
    model, calibration = _resnet_int8_inputs()
    profile = TargetBackendProfile.tensorrt_orin()
    gm, report = markat.simplify(
        model,
        example_inputs=calibration[0],
        calibration_data=calibration,
        config=_resnet_config(profile),
    )
    assert report.fidelity is not None
    # The guardrail keeps end-to-end SQNR within its documented 0.25 dB slack.
    assert report.fidelity.sqnr_db >= 29.75

    assert not any(
        isinstance(module, HalfPrecisionConv2d)
        and module.qweight.dtype is torch.bfloat16
        for module in gm.modules()
    )

    proto, onnx_report = export_onnx(
        gm,
        calibration[0],
        target_backend=profile,
        require_fused_int8=True,
        verify_ort=True,
    )

    assert onnx_report.onnx_checker_passed is True
    audit = onnx_report.fusion_audit
    assert audit["qlinear_conv"] >= 15
    assert audit["unfused_qdq_around_quantized"] == 0
    assert audit["quantized_conv"] == 0
    assert audit["qlinear_gemm"] + audit["qlinear_matmul"] >= 1
    assert "INT8 Fusion:" in onnx_report.summary()
    assert "QLinearConv" in onnx_report.summary()

    assert onnx_report.ort_fidelity is not None
    actual = _dump_int8_debug(proto, calibration[0], None)
    # Per-channel QDQ weight scales bound adjacent same-sign pairs to <= 128, so
    # ORT's U8S8 QLinearConv/QGemm kernels never saturate int16 vpmaddubsw lanes
    # on non-VNNI x86 AVX2 hosts (e.g. AMD Zen 3) and match VNNI bit-for-bit.
    assert onnx_report.ort_fidelity.sqnr_db > 25.0, (
        f"INT8 ORT SQNR below strict floor [artifact_sha256="
        f"{hashlib.sha256(proto.SerializeToString()).hexdigest()[:16]} "
        f"{describe_host()}]"
    )
    assert onnx_report.ort_fidelity.cosine_similarity > 0.99, (
        f"INT8 ORT cosine below strict floor [artifact_sha256="
        f"{hashlib.sha256(proto.SerializeToString()).hexdigest()[:16]} "
        f"{describe_host()}]"
    )
    saturation = output_saturation_fraction(proto, actual)
    assert saturation < 0.02, (
        f"INT8 output grid saturation {saturation:.4f} >= 0.02 — the final "
        f"Q/DQ grid is smaller than the activations (clipped-grid bug class) "
        f"[artifact_sha256="
        f"{hashlib.sha256(proto.SerializeToString()).hexdigest()[:16]} "
        f"{describe_host()}]"
    )

    _assert_no_bfloat16_conv(gm, proto)


def test_generic_profile_exports_portable_qdq_without_raising() -> None:
    model, calibration = _resnet_int8_inputs()
    gm, report = markat.simplify(
        model,
        example_inputs=calibration[0],
        calibration_data=calibration,
        config=_resnet_config(None),
    )
    assert report.fidelity is not None

    proto, onnx_report = export_onnx(
        gm,
        calibration[0],
        target_backend=None,
        require_fused_int8=True,
        verify_ort=True,
    )

    assert onnx_report.onnx_checker_passed is True
    assert onnx_report.num_quantize_nodes > 0
    assert onnx_report.op_histogram.get("QuantizeLinear", 0) > 0
    # Generic ORT CPU declares no INT8 kernels, so the audit is reported and
    # ``require_fused_int8`` cannot turn a remaining Q/DQ boundary into an error.
    assert "unfused_qdq_around_quantized" in onnx_report.fusion_audit
    assert onnx_report.ort_fidelity is not None
    _dump_int8_debug(proto, calibration[0], None)
    assert onnx_report.ort_fidelity.sqnr_db > 25.0, (
        f"INT8 ORT SQNR below strict floor [artifact_sha256="
        f"{hashlib.sha256(proto.SerializeToString()).hexdigest()[:16]} "
        f"{describe_host()}]"
    )
    assert onnx_report.ort_fidelity.cosine_similarity > _ort_cosine_floor(), (
        f"INT8 ORT cosine below floor [artifact_sha256="
        f"{hashlib.sha256(proto.SerializeToString()).hexdigest()[:16]} "
        f"{describe_host()}]"
    )
    _assert_no_bfloat16_conv(gm, proto)


def test_resnet18_fused_u8s8_weights_cannot_saturate_avx2_vpmaddubsw(
    tmp_path: Path,
) -> None:
    """Every fused QLinearConv/QGemm in ORT's U8S8 graph stays within int16 at u=255."""
    import numpy as np
    import onnxruntime as ort

    model, calibration = _resnet_int8_inputs()
    gm, _ = markat.simplify(
        model,
        example_inputs=calibration[0],
        calibration_data=calibration,
        config=_resnet_config(TargetBackendProfile.tensorrt_orin()),
    )
    proto, _ = export_onnx(
        gm,
        calibration[0],
        target_backend=TargetBackendProfile.tensorrt_orin(),
        require_fused_int8=True,
        verify_ort=False,
    )
    opt_path = tmp_path / "resnet18_ext.onnx"
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(opt_path)
    ort.InferenceSession(proto.SerializeToString(), options, providers=["CPUExecutionProvider"])
    optimized = onnx.load(str(opt_path))
    initializers = {
        t.name: onnx.numpy_helper.to_array(t) for t in optimized.graph.initializer
    }

    checked = 0
    for node in optimized.graph.node:
        if node.op_type == "QLinearConv":
            w = initializers[node.input[3]].astype(np.int32)
            oc, icg, kh, kw = w.shape
            views = (
                w.reshape(oc, -1),
                w.transpose(0, 2, 3, 1).reshape(oc, -1),
                w.transpose(0, 2, 3, 1).reshape(oc * kh * kw, icg),
            )
        elif node.op_type in ("QGemm", "QLinearMatMul"):
            w = initializers[node.input[3]].astype(np.int32)
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "QGemm" and attrs.get("transB", 0):
                views = (w,)  # [N, K]: contraction axis K is dim 1
            else:
                views = (w.T,)  # [K, N]: contraction axis K is dim 0
        else:
            continue
        checked += 1
        for mat in views:
            even = (mat.shape[1] // 2) * 2
            if even == 0:
                continue
            worst = 255 * (mat[:, 0:even:2] + mat[:, 1:even:2])
            assert int(worst.max()) <= 32767, f"{node.name} overflowed int16: {worst.max()}"
            assert int(worst.min()) >= -32768, f"{node.name} underflowed int16: {worst.min()}"
    assert checked >= 21


class _LegacyQuantConv(nn.Module):
    """Quantized Conv without output Q/DQ — the pre-fusion-audit export shape."""

    def __init__(self) -> None:
        super().__init__()
        source = StaticINT8QDQConv2d(
            nn.Conv2d(4, 4, 3, padding=1),
            stats=_stats(torch.randn(2, 4, 8, 8), 3.0),
        )
        self.register_buffer("qweight", source.qweight)
        self.register_buffer("w_scales", source.w_scales)
        self.register_buffer("w_zero_points", source.w_zero_points)
        self.register_buffer("bias", source.bias)
        self.act_scale = source.act_scale
        self.act_zp = source.act_zp
        self.act_qmin, self.act_qmax = source.act_qmin, source.act_qmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        w_float = self.qweight.float() * self.w_scales.view(-1, 1, 1, 1)
        wq = torch.fake_quantize_per_channel_affine(
            w_float, self.w_scales, self.w_zero_points, 0, -128, 127
        )
        return F.conv2d(xq, wq, self.bias.float(), padding=1)


class _LegacyQuantLinear(nn.Module):
    """Quantized Linear/Gemm without output Q/DQ — a remaining unfused op."""

    def __init__(self) -> None:
        super().__init__()
        source = StaticINT8QDQLinear(
            nn.Linear(8, 4), stats=_stats(torch.randn(4, 8), 3.0)
        )
        self.register_buffer("qweight", source.qweight)
        self.register_buffer("w_scales", source.w_scales)
        self.register_buffer("w_zero_points", source.w_zero_points)
        self.register_buffer("bias", source.bias)
        self.act_scale = source.act_scale
        self.act_zp = source.act_zp
        self.act_qmin, self.act_qmax = source.act_qmin, source.act_qmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        w_float = self.qweight.float() * self.w_scales.unsqueeze(1)
        wq = torch.fake_quantize_per_channel_affine(
            w_float, self.w_scales, self.w_zero_points, 0, -128, 127
        )
        return F.linear(xq, wq, self.bias.float())


def test_generic_profile_tolerates_unfused_quantized_matmul() -> None:
    torch.manual_seed(4)
    model = _LegacyQuantLinear().eval()

    _proto, report = export_onnx(
        model,
        torch.randn(2, 8),
        target_backend=None,
        require_fused_int8=True,
        verify_ort=False,
    )

    assert report.fusion_audit["quantized_matmul"] == 1
    assert report.fusion_audit["quantized_conv"] == 0
    assert report.fusion_audit["unfused_qdq_around_quantized"] == 1


def test_fusion_counter_ignores_quantized_ops_without_inputs() -> None:
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Conv", [], ["y"])],
        "inputless",
        [],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
    )
    counts = onnx_export_module._count_quantized_fusion(graph)
    assert counts["quantized_conv"] == 0
    assert counts["unfused_qdq_around_quantized"] == 0


def test_generic_profile_tolerates_unfused_quantized_ops() -> None:
    torch.manual_seed(3)
    model = _LegacyQuantConv().eval()
    example = torch.randn(2, 4, 8, 8)

    _proto, report = export_onnx(
        model, example, target_backend=None, require_fused_int8=True, verify_ort=False
    )

    assert report.fusion_audit["quantized_conv"] == 1
    assert report.fusion_audit["unfused_qdq_around_quantized"] == 1
    assert report.fusion_audit["qlinear_conv"] == 0


def test_int8_profile_rejects_unfused_quantized_ops() -> None:
    torch.manual_seed(3)
    model = _LegacyQuantConv().eval()
    example = torch.randn(2, 4, 8, 8)

    with pytest.raises(RuntimeError, match="unfused") as excinfo:
        export_onnx(
            model,
            example,
            target_backend=TargetBackendProfile.tensorrt_orin(),
            require_fused_int8=True,
            verify_ort=False,
        )
    message = str(excinfo.value)
    assert "TensorrtExecutionProvider" in message
    assert "1 Conv" in message
    assert "0 QLinearConv" in message


class _Bf16LinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = HalfPrecisionLinear(nn.Linear(8, 4), scheme=QuantScheme.BF16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _Bf16ConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = HalfPrecisionConv2d(
            nn.Conv2d(4, 4, 3, padding=1), scheme=QuantScheme.BF16
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def test_resolve_profile_none_is_explicit_generic_ort_cpu() -> None:
    generic = resolve_profile(None)
    assert generic == profile_module._GENERIC_ORT_CPU_PROFILE
    assert generic is not profile_module._GENERIC_ORT_CPU_PROFILE
    assert generic.ep_name == "CPUExecutionProvider"
    assert torch.bfloat16 not in generic.matmul_dtypes
    assert torch.bfloat16 not in generic.conv_dtypes
    assert generic.quant_format == "qdq"
    assert generic.int8_kernels is False

    profile = TargetBackendProfile.tensorrt_orin()
    assert resolve_profile(profile) is profile


def test_resolve_profile_none_returns_an_independent_copy() -> None:
    first = resolve_profile(None)
    second = resolve_profile(None)
    assert first is not second

    first.ep_name = "MutatedExecutionProvider"
    first.matmul_dtypes = frozenset({torch.bfloat16})
    first.allowed_schemes.append(QuantScheme.BF16)
    assert resolve_profile(None).ep_name == "CPUExecutionProvider"
    assert torch.bfloat16 not in resolve_profile(None).matmul_dtypes
    assert QuantScheme.BF16 not in resolve_profile(None).allowed_schemes
    assert profile_module._GENERIC_ORT_CPU_PROFILE.ep_name == "CPUExecutionProvider"
    assert QuantScheme.BF16 not in profile_module._GENERIC_ORT_CPU_PROFILE.allowed_schemes


def test_bf16_linear_refused_on_generic_ort_cpu_before_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Bf16LinearModel().eval()
    example = torch.randn(2, 8)

    with pytest.raises(ValueError, match="CPUExecutionProvider") as excinfo:
        assert_exportable_dtypes(model, None)
    assert "fc" in str(excinfo.value)
    assert "BF16 Gemm/MatMul kernel" in str(excinfo.value)

    def _must_not_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("gating must run before torch.onnx.export")

    monkeypatch.setattr("markat.exporter.onnx_export.torch.onnx.export", _must_not_run)
    with pytest.raises(ValueError, match="CPUExecutionProvider"):
        export_onnx(model, example, target_backend=None, verify_ort=False)


def test_bf16_linear_refused_on_profile_without_bf16_matmul() -> None:
    with pytest.raises(ValueError, match="QNNExecutionProvider"):
        assert_exportable_dtypes(_Bf16LinearModel(), TargetBackendProfile.qnn_htp())


def test_bf16_linear_accepted_on_profile_declaring_bf16_matmul() -> None:
    model = _Bf16LinearModel().eval()
    thor = TargetBackendProfile.tensorrt_thor()
    assert torch.bfloat16 in thor.matmul_dtypes
    assert_exportable_dtypes(model, thor)

    proto, report = export_onnx(
        model,
        torch.randn(2, 8),
        target_backend=thor,
        # ORT CPU has no BF16 Gemm kernel, so execution is out of scope here;
        # the gate is what this test pins.
        verify_ort=False,
    )
    assert any(node.op_type == "Gemm" for node in proto.graph.node)
    assert report.onnx_checker_passed is True


@pytest.mark.parametrize(
    "profile",
    [
        None,
        TargetBackendProfile.tensorrt_orin(),
        TargetBackendProfile.tensorrt_thor(),
        TargetBackendProfile.qnn_htp(),
        TargetBackendProfile.openvino_cpu(),
    ],
)
def test_bf16_conv_is_refused_for_every_profile(
    profile: TargetBackendProfile | None,
) -> None:
    with pytest.raises(ValueError, match="BF16 Conv is not representable in ONNX"):
        assert_exportable_dtypes(_Bf16ConvModel(), profile)


class _RawConvModel(nn.Module):
    """A plain conv with no Markat wrapper, so only the graph audit can see it."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _RawLinearModel(nn.Module):
    """A plain linear with no Markat wrapper, so only the graph audit can see it."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


@pytest.mark.parametrize(
    "profile",
    [
        None,
        TargetBackendProfile.tensorrt_orin(),
        TargetBackendProfile.tensorrt_thor(),
        TargetBackendProfile.qnn_htp(),
        TargetBackendProfile.openvino_cpu(),
    ],
    ids=["generic", "orin", "thor", "qnn", "openvino"],
)
def test_raw_bf16_conv_refused_after_export_for_every_profile(
    profile: TargetBackendProfile | None, tmp_path: Path
) -> None:
    model = _RawConvModel().eval().to(torch.bfloat16)
    example = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16)
    artifact = tmp_path / "raw_conv.onnx"

    with pytest.raises(
        ValueError, match="BF16 Conv is not representable in ONNX"
    ) as excinfo:
        export_onnx(
            model,
            example,
            output_path=artifact,
            target_backend=profile,
            verify_ort=False,
        )

    message = str(excinfo.value)
    assert "Conv/ConvTranspose only allow float16/float/double" in message
    assert "conv2d" in message
    # The audit runs before serialization, so no artifact (or sidecar) exists.
    assert not artifact.exists()
    assert not (tmp_path / "raw_conv.onnx.data").exists()


@pytest.mark.parametrize(
    "profile",
    [
        None,
        TargetBackendProfile.qnn_htp(),
        TargetBackendProfile.openvino_cpu(),
    ],
    ids=["generic", "qnn", "openvino"],
)
def test_raw_bf16_linear_refused_after_export_without_bf16_matmul(
    profile: TargetBackendProfile | None,
) -> None:
    model = _RawLinearModel().eval().to(torch.bfloat16)
    example = torch.randn(2, 8, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="BF16 (Gemm|MatMul)") as excinfo:
        export_onnx(model, example, target_backend=profile, verify_ort=False)

    message = str(excinfo.value)
    expected_ep = profile.ep_name if profile is not None else "CPUExecutionProvider"
    assert expected_ep in message
    assert "matmul_dtypes" in message


def test_raw_bf16_linear_exports_on_profile_declaring_bf16_matmul() -> None:
    model = _RawLinearModel().eval().to(torch.bfloat16)
    thor = TargetBackendProfile.tensorrt_thor()
    assert torch.bfloat16 in thor.matmul_dtypes

    proto, report = export_onnx(
        model,
        torch.randn(2, 8, dtype=torch.bfloat16),
        target_backend=thor,
        # ORT CPU has no BF16 Gemm kernel, so execution is out of scope here;
        # the graph-level gate is what this test pins.
        verify_ort=False,
    )
    assert any(node.op_type in ("Gemm", "MatMul") for node in proto.graph.node)
    assert report.onnx_checker_passed is True
    assert any(
        tensor.data_type == onnx.TensorProto.BFLOAT16
        for tensor in proto.graph.initializer
    )


def test_fp32_raw_conv_and_linear_still_export() -> None:
    class _Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.fc = nn.Linear(8, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pooled = self.conv(x).mean(dim=(2, 3))
            return self.fc(pooled)

    model = _Mixed().eval()
    proto, report = export_onnx(
        model, torch.randn(2, 4, 8, 8), target_backend=None, verify_ort=True
    )

    assert report.onnx_checker_passed is True
    assert any(node.op_type == "Conv" for node in proto.graph.node)
    assert any(node.op_type in ("Gemm", "MatMul") for node in proto.graph.node)
    assert all(
        tensor.data_type != onnx.TensorProto.BFLOAT16
        for tensor in proto.graph.initializer
    )
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.cosine_similarity > _ort_cosine_floor()


def _bf16_tensor(name: str, dims: list[int]) -> onnx.TensorProto:
    count = 1
    for dim in dims:
        count *= dim
    return helper.make_tensor(
        name, TensorProto.BFLOAT16, dims, raw=True, vals=b"\x00" * (count * 2)
    )


def test_graph_dtype_audit_reads_matmul_initializer_weight() -> None:
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "bf16_matmul",
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2, 8])],
        initializer=[_bf16_tensor("w", [4, 8])],
    )

    with pytest.raises(ValueError, match="BF16 MatMul") as excinfo:
        onnx_export_module._audit_graph_dtypes(graph, resolve_profile(None))
    assert "CPUExecutionProvider" in str(excinfo.value)


def test_graph_dtype_audit_reads_constant_weight() -> None:
    constant = helper.make_node(
        "Constant", [], ["w"], value=_bf16_tensor("w_value", [4, 8])
    )
    graph = helper.make_graph(
        [constant, helper.make_node("MatMul", ["x", "w"], ["y"])],
        "bf16_constant_matmul",
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2, 8])],
    )

    with pytest.raises(ValueError, match="BF16 MatMul"):
        onnx_export_module._audit_graph_dtypes(graph, resolve_profile(None))


def test_graph_dtype_audit_ignores_non_tensor_constants() -> None:
    constant = helper.make_node("Constant", [], ["w"], value_ints=[0])
    graph = helper.make_graph(
        [constant, helper.make_node("MatMul", ["x", "w"], ["y"])],
        "non_tensor_constant",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )

    # No tensor payload means no resolvable weight dtype; the audit must not
    # raise on an unrelated constant.
    assert onnx_export_module._constant_tensor(constant) is None
    assert list(constant.attribute[0].ints) == [0]
    assert onnx_export_module._audit_graph_dtypes(graph, resolve_profile(None)) is None


def test_graph_dtype_audit_recurses_into_control_flow_subgraphs() -> None:
    then_branch = helper.make_graph(
        [helper.make_node("Conv", ["sx", "sw"], ["sy"])],
        "then",
        [],
        [],
        initializer=[_bf16_tensor("sw", [4, 4, 3, 3])],
    )
    else_branch = helper.make_graph([], "else", [], [])
    top = helper.make_graph(
        [
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                then_branch=then_branch,
                else_branch=else_branch,
            )
        ],
        "top",
        [],
        [],
    )

    with pytest.raises(ValueError, match="BF16 Conv is not representable"):
        onnx_export_module._audit_graph_dtypes(top, resolve_profile(None))


def test_openvino_cpu_does_not_claim_bf16_matmul() -> None:
    profile = resolve_profile(TargetBackendProfile.openvino_cpu())
    assert torch.bfloat16 not in profile.matmul_dtypes
    assert QuantScheme.BF16 not in profile.allowed_schemes
    assert torch.float16 in profile.matmul_dtypes
    assert QuantScheme.FP16 in profile.allowed_schemes


def test_bf16_linear_refused_on_openvino_cpu() -> None:
    model = _Bf16LinearModel().eval()
    openvino = TargetBackendProfile.openvino_cpu()

    with pytest.raises(ValueError, match="OpenVINOExecutionProvider"):
        assert_exportable_dtypes(model, openvino)

    with pytest.raises(ValueError, match="OpenVINOExecutionProvider"):
        export_onnx(
            model,
            torch.randn(2, 8),
            target_backend=openvino,
            verify_ort=False,
        )


def test_fp16_conv_refused_on_profile_without_fp16_conv() -> None:
    profile = dataclasses.replace(
        TargetBackendProfile.openvino_cpu(),
        conv_dtypes=frozenset({torch.float32}),
    )
    model = nn.Sequential(
        HalfPrecisionConv2d(nn.Conv2d(4, 4, 3, padding=1), scheme=QuantScheme.FP16)
    )
    with pytest.raises(ValueError, match="float16 Conv is not supported"):
        assert_exportable_dtypes(model, profile)


def test_fp16_linear_refused_on_profile_without_fp16_matmul() -> None:
    profile = dataclasses.replace(
        TargetBackendProfile.openvino_cpu(),
        matmul_dtypes=frozenset({torch.float32}),
    )
    model = nn.Sequential(
        HalfPrecisionLinear(nn.Linear(8, 4), scheme=QuantScheme.FP16)
    )
    with pytest.raises(ValueError, match="does not declare this matmul dtype"):
        assert_exportable_dtypes(model, profile)


def test_int8_module_refused_on_qoperator_only_profile() -> None:
    profile = dataclasses.replace(
        TargetBackendProfile.openvino_cpu(),
        quant_format="qoperator",
        int8_kernels=False,
    )
    model = nn.Sequential(StaticINT8QDQLinear(nn.Linear(8, 4)))
    with pytest.raises(ValueError, match="QDQ") as excinfo:
        assert_exportable_dtypes(model, profile)
    assert "quant_format='qoperator'" in str(excinfo.value)


def test_int8_external_data_export_still_round_trips(tmp_path: Path) -> None:
    torch.manual_seed(5)
    linear = StaticINT8QDQLinear(
        nn.Linear(16, 8), stats=_stats(torch.randn(4, 16), 3.0)
    )
    model = nn.Sequential(linear).eval()
    example = torch.randn(2, 16)
    artifact = tmp_path / "int8.onnx"

    proto, report = export_onnx(
        model,
        example,
        output_path=artifact,
        external_data=True,
        verify_ort=True,
    )

    sidecar = tmp_path / "int8.onnx.data"
    assert sidecar.exists()
    assert report.external_data_path == sidecar
    assert proto.graph.initializer
    assert all(
        tensor.data_location == onnx.TensorProto.EXTERNAL
        for tensor in proto.graph.initializer
    )
    # The fusion audit needs a second full model copy, so external-data exports
    # report an empty audit rather than optimizing multi-gigabyte weights.
    assert report.fusion_audit == {}
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.cosine_similarity > _ort_cosine_floor()


def test_require_fused_int8_refuses_unverifiable_external_data(tmp_path: Path) -> None:
    torch.manual_seed(6)
    model = nn.Sequential(
        StaticINT8QDQLinear(nn.Linear(16, 8), stats=_stats(torch.randn(4, 16), 3.0))
    ).eval()
    example = torch.randn(2, 16)

    with pytest.raises(RuntimeError, match="cannot be verified"):
        export_onnx(
            model,
            example,
            output_path=tmp_path / "unverifiable.onnx",
            external_data=True,
            target_backend=TargetBackendProfile.tensorrt_orin(),
            require_fused_int8=True,
            verify_ort=False,
        )


def test_require_fused_int8_warns_without_int8_kernels() -> None:
    torch.manual_seed(7)
    model = _LegacyQuantLinear().eval()

    with pytest.warns(RuntimeWarning, match="declares no INT8 kernels"):
        _proto, report = export_onnx(
            model,
            torch.randn(2, 8),
            target_backend=None,
            require_fused_int8=True,
            verify_ort=False,
        )

    assert report.fusion_audit["unfused_qdq_around_quantized"] == 1


def test_require_fused_int8_warns_when_graph_has_no_quantize_nodes() -> None:
    model = nn.Sequential(nn.Linear(8, 4)).eval()

    with pytest.warns(RuntimeWarning, match="no QuantizeLinear nodes"):
        _proto, report = export_onnx(
            model,
            torch.randn(2, 8),
            target_backend=TargetBackendProfile.tensorrt_orin(),
            require_fused_int8=True,
            verify_ort=False,
        )

    assert report.fusion_audit == {}


def test_optimize_false_fallback_matches_missing_init_and_rechecks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import onnx

    class _Id(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    valid_graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "id",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    valid_proto = helper.make_model(
        valid_graph, ir_version=10, opset_imports=[helper.make_opsetid("", 19)]
    )
    opt_calls: list[bool] = []
    check_calls: list[int] = []

    def _fake_export(*args: object, **kwargs: object) -> object:
        opt_calls.append(bool(kwargs["optimize"]))
        return types.SimpleNamespace(model_proto=valid_proto)

    def _missing_init_then_pass(proto: object) -> None:
        check_calls.append(1)
        if len(check_calls) == 1:
            raise onnx.checker.ValidationError(
                "Nodes in a graph must be topologically sorted, however input 'w' of node: "
                "\nname:  OpType: MatMul\n is not output of any previous nodes."
            )

    monkeypatch.setattr(torch.onnx, "export", _fake_export)
    monkeypatch.setattr(onnx.checker, "check_model", _missing_init_then_pass)

    with pytest.warns(RuntimeWarning, match="missing initializer"):
        _proto, report = export_onnx(
            _Id().eval(),
            torch.randn(1, 2),
            verify_ort=False,
        )
    assert opt_calls == [True, False]
    assert len(check_calls) == 3
    assert report.optimize_fallback_reason is not None
    assert "not output of any previous nodes" in report.optimize_fallback_reason

    # Unrelated ValidationError mentioning "initializer" must NOT retry.
    opt_calls.clear()

    def _unrelated_init_error(proto: object) -> None:
        raise onnx.checker.ValidationError("Invalid initializer dtype in node Foo")

    monkeypatch.setattr(onnx.checker, "check_model", _unrelated_init_error)
    with pytest.raises(onnx.checker.ValidationError, match="Invalid initializer dtype"):
        export_onnx(_Id().eval(), torch.randn(1, 2), verify_ort=False)
    assert opt_calls == [True]

    # Broad multi-node error spanning unrelated lines must NOT trigger retry.
    opt_calls.clear()

    def _cross_line_error(proto: object) -> None:
        raise onnx.checker.ValidationError(
            "input 'x' of node: something\nunrelated line\nsecond node is not output of any previous nodes"
        )

    monkeypatch.setattr(onnx.checker, "check_model", _cross_line_error)
    with pytest.raises(onnx.checker.ValidationError, match="unrelated line"):
        export_onnx(_Id().eval(), torch.randn(1, 2), verify_ort=False)
    assert opt_calls == [True]

    # Newline immediately after OpType: must NOT match across unrelated lines.
    opt_calls.clear()

    def _optype_newline_error(proto: object) -> None:
        raise onnx.checker.ValidationError(
            "Nodes in a graph must be topologically sorted, however input 'w' of node: "
            "\nname:  OpType:\nMatMul\n is not output of any previous nodes."
        )

    monkeypatch.setattr(onnx.checker, "check_model", _optype_newline_error)
    with pytest.raises(onnx.checker.ValidationError, match="OpType:\nMatMul"):
        export_onnx(_Id().eval(), torch.randn(1, 2), verify_ort=False)
    assert opt_calls == [True]

    # Explicit missing initializer message retries with optimize=False.
    opt_calls.clear()
    check_calls.clear()

    def _explicit_missing_init_then_pass(proto: object) -> None:
        check_calls.append(1)
        if len(check_calls) == 1:
            raise onnx.checker.ValidationError("initializer 'w' does not exist in graph")

    monkeypatch.setattr(onnx.checker, "check_model", _explicit_missing_init_then_pass)
    with pytest.warns(RuntimeWarning, match="missing initializer or unreferenced node input"):
        export_onnx(_Id().eval(), torch.randn(1, 2), verify_ort=False)
    assert opt_calls == [True, False]

    # If the retried optimize=False proto is still invalid, check_model raises.
    opt_calls.clear()
    check_calls.clear()

    def _always_missing_init(proto: object) -> None:
        check_calls.append(1)
        raise onnx.checker.ValidationError(
            "Nodes in a graph must be topologically sorted, however input 'w' of node: "
            "\nname:  OpType: MatMul\n is not output of any previous nodes."
        )

    monkeypatch.setattr(onnx.checker, "check_model", _always_missing_init)
    with pytest.warns(RuntimeWarning, match="missing initializer"):
        with pytest.raises(onnx.checker.ValidationError, match="not output of any previous nodes"):
            export_onnx(_Id().eval(), torch.randn(1, 2), verify_ort=False)
    assert opt_calls == [True, False]
    assert len(check_calls) == 2
