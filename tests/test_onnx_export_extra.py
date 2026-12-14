"""Extra exporter tests: report summaries, EP auditing, strict partition guard, rollout opt-out."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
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


class _BF16MulStep(nn.Module):
    """Step graph containing a BF16 ``Mul`` between FP32 graph inputs/outputs.

    The exported inputs/outputs stay FP32 (so the generic CPU profile's graph
    dtype audit admits the graph). The BF16 multiply has no CPU EP kernel;
    under the MKT-1318 contract ORT verification skipped (default providers)
    or raised (explicit CPU). Since MKT-1373 the exporter recomputes bf16
    elementwise ops in FP32 on profiles declaring no bf16 matmul support, so
    this graph now verifies on the CPU EP instead of skipping.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        y = (x.to(torch.bfloat16) * cache.to(torch.bfloat16)).float()
        return self.proj(y) + t.unsqueeze(1)


class _FP16Scene(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, dtype=torch.float16)

    def forward(self, scene: torch.Tensor) -> torch.Tensor:
        return self.proj(scene)


class _FP16Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, dtype=torch.float16)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x * cache) + t.unsqueeze(1)


def _tiny_bundle_rollout(
    step: nn.Module, scene: nn.Module | None = None
) -> HoistedDiffusionRollout:
    return HoistedDiffusionRollout(
        scene_encoder=fx.symbolic_trace((scene or nn.Linear(4, 4)).eval()),
        denoise_step=fx.symbolic_trace(step.eval()),
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=2,
    ).eval()


def test_bundle_bf16_mul_default_verification_executes_on_cpu(
    tmp_path: Path,
) -> None:
    # MKT-1373 supersedes the MKT-1318 skip expectation for the generic CPU
    # profile: the bf16 Mul is recomputed in FP32 at export, so the default
    # CPU verification runs to completion with parity instead of recording
    # an op_not_implemented skip.
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_BF16MulStep())
    init = torch.randn(1, 4)
    scene_in = torch.randn(1, 4)

    report = export_hoisted_bundle(
        rollout, init, [scene_in], output_dir=tmp_path / "bf16_default"
    )

    assert report.scene_onnx_path.exists()
    assert report.step_onnx_path.exists()
    assert report.schedule_json_path.exists()
    onnx.checker.check_model(str(report.scene_onnx_path))
    onnx.checker.check_model(str(report.step_onnx_path))
    assert report.ort_rollout_skip_reason is None
    assert report.ort_rollout_fidelity is not None
    assert report.ort_rollout_fidelity.sqnr_db > 60.0
    assert report.ort_rollout_fidelity.cosine_similarity > 0.999999
    assert report.ort_rollout_providers == ("CPUExecutionProvider",)
    assert report.step_export_report.num_fp32_compute_upcasts >= 1


def test_bundle_bf16_mul_explicit_cpu_provider_verifies(tmp_path: Path) -> None:
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_BF16MulStep())
    out_dir = tmp_path / "bf16_explicit"

    report = export_hoisted_bundle(
        rollout,
        torch.randn(1, 4),
        [torch.randn(1, 4)],
        output_dir=out_dir,
        providers=["CPUExecutionProvider"],
    )
    assert (out_dir / "scene_encoder.onnx").exists()
    assert (out_dir / "denoise_step.onnx").exists()
    assert (out_dir / "markat_schedule.json").exists()
    assert report.ort_rollout_fidelity is not None
    assert report.ort_rollout_skip_reason is None


def test_bundle_bf16_thor_profile_default_skips_or_verifies_on_cuda(
    tmp_path: Path,
) -> None:
    """tensorrt_thor admits BF16; default verification must not raise.

    On a host whose ORT build has CUDA, the resolved default prefers CUDA and
    the BF16 multiply may verify there (fidelity present, no skip). On a
    CPU-only build it resolves to CPU and records the op_not_implemented skip.
    Either outcome completes with artifacts; a raised NOT_IMPLEMENTED is the
    pre-fix failure this pin forbids.
    """
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_BF16MulStep())
    report = export_hoisted_bundle(
        rollout,
        torch.randn(1, 4),
        [torch.randn(1, 4)],
        output_dir=tmp_path / "bf16_thor",
        target_backend=TargetBackendProfile.tensorrt_thor(),
    )
    assert report.scene_onnx_path.exists()
    assert report.step_onnx_path.exists()
    assert "CUDAExecutionProvider" in ort.get_available_providers() or (
        report.ort_rollout_fidelity is None
        and report.ort_rollout_skip_reason is not None
        and "op_not_implemented" in report.ort_rollout_skip_reason
    )


def test_bundle_fp16_timestep_feed_matches_session_metadata(tmp_path: Path) -> None:
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_FP16Step(), scene=_FP16Scene())
    init = torch.randn(1, 4, dtype=torch.float16)
    scene_in = torch.randn(1, 4, dtype=torch.float16)

    report = export_hoisted_bundle(
        rollout, init, [scene_in], output_dir=tmp_path / "fp16_bundle"
    )

    # Pre-fix this raised INVALID_ARGUMENT (FP32 t feed into a tensor(float16)
    # graph input); post-fix the t feed dtype comes from the step session
    # metadata and the verification completes.
    assert report.ort_rollout_fidelity is not None
    assert report.ort_rollout_fidelity.sqnr_db > 20.0
    assert report.ort_rollout_skip_reason is None
    assert report.ort_rollout_providers == ("CPUExecutionProvider",)


def test_bundle_explicit_cpu_provider_verifies_fp32_like_default(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_Step())
    init = torch.randn(1, 4)
    scene_in = torch.randn(1, 4)

    default = export_hoisted_bundle(
        rollout, init, [scene_in], output_dir=tmp_path / "fp32_default"
    )
    explicit = export_hoisted_bundle(
        rollout,
        init,
        [scene_in],
        output_dir=tmp_path / "fp32_explicit",
        providers=["CPUExecutionProvider"],
    )

    assert default.ort_rollout_fidelity is not None
    assert explicit.ort_rollout_fidelity is not None
    # Backward compat pin: the explicit-CPU session is the very session the
    # default used to hardcode, so the fidelity numbers are identical.
    assert explicit.ort_rollout_fidelity == default.ort_rollout_fidelity
    assert explicit.ort_rollout_fidelity.sqnr_db == default.ort_rollout_fidelity.sqnr_db
    assert explicit.ort_rollout_skip_reason is None
    assert default.ort_rollout_skip_reason is None
    assert explicit.ort_rollout_providers == ("CPUExecutionProvider",)
    assert default.ort_rollout_providers == ("CPUExecutionProvider",)


def test_bundle_default_verification_skips_when_no_provider_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate an ORT build with no usable provider via the availability list.

    Session creation itself is not mocked (and never reached); only the
    provider inventory is emptied, which no real ORT build does because the
    CPU EP is always present. This is the sole way to exercise the
    provider_unavailable default-skip branch honestly.
    """
    monkeypatch.setattr(ort, "get_available_providers", lambda: [])
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_Step())

    with pytest.warns(RuntimeWarning, match="provider_unavailable"):
        report = export_hoisted_bundle(
            rollout,
            torch.randn(1, 4),
            [torch.randn(1, 4)],
            output_dir=tmp_path / "no_provider",
        )

    assert report.scene_onnx_path.exists()
    assert report.step_onnx_path.exists()
    assert report.ort_rollout_fidelity is None
    assert report.ort_rollout_skip_reason is not None
    assert "provider_unavailable" in report.ort_rollout_skip_reason
    assert "available providers: []" in report.ort_rollout_skip_reason
    assert report.ort_rollout_providers == ()


def test_bundle_explicit_unavailable_provider_raises(tmp_path: Path) -> None:
    torch.manual_seed(1318)
    rollout = _tiny_bundle_rollout(_Step())

    with pytest.raises(RuntimeError, match="not available"):
        export_hoisted_bundle(
            rollout,
            torch.randn(1, 4),
            [torch.randn(1, 4)],
            output_dir=tmp_path / "bogus_provider",
            providers=["BogusExecutionProvider"],
        )


def test_resolve_ort_rollout_providers_defaults_and_explicit() -> None:
    from markat.exporter.onnx_export import _resolve_ort_rollout_providers

    available = ort.get_available_providers()

    # Generic (no profile) and the CPU profile resolve to CPU only.
    resolved, explicit = _resolve_ort_rollout_providers(None, None)
    assert (resolved, explicit) == (["CPUExecutionProvider"], False)
    resolved, explicit = _resolve_ort_rollout_providers(
        TargetBackendProfile.openvino_cpu(), None
    )
    assert (resolved, explicit) == (["CPUExecutionProvider"], False)

    # GPU/TensorRT profiles prefer CUDA when the ORT build provides it.
    resolved, explicit = _resolve_ort_rollout_providers(
        TargetBackendProfile.tensorrt_thor(), None
    )
    assert not explicit
    if "CUDAExecutionProvider" in available:
        assert resolved[0] == "CUDAExecutionProvider"
        assert "CPUExecutionProvider" in resolved
    else:
        assert resolved == ["CPUExecutionProvider"]
    resolved_cuda_ep, _ = _resolve_ort_rollout_providers(
        dataclasses.replace(
            TargetBackendProfile.tensorrt_thor(), ep_name="CUDAExecutionProvider"
        ),
        None,
    )
    assert resolved_cuda_ep == resolved

    # Explicit providers are honored verbatim.
    resolved, explicit = _resolve_ort_rollout_providers(
        None, ["CPUExecutionProvider"]
    )
    assert (resolved, explicit) == (["CPUExecutionProvider"], True)

    # ``(name, options)`` specs pass through untouched as well.
    resolved, explicit = _resolve_ort_rollout_providers(
        None, [("CPUExecutionProvider", {})]
    )
    assert (resolved, explicit) == ([("CPUExecutionProvider", {})], True)

    # A bare string is one provider name, not a sequence of characters.
    resolved, explicit = _resolve_ort_rollout_providers(None, "CPUExecutionProvider")
    assert (resolved, explicit) == (["CPUExecutionProvider"], True)

    # Explicit providers with none available in the build raise instead of
    # silently falling back to a different EP.
    with pytest.raises(RuntimeError, match="not available"):
        _resolve_ort_rollout_providers(
            None,
            ["BogusExecutionProvider"],
            available_providers=["CPUExecutionProvider"],
        )

    # Default resolution against an empty build inventory resolves to no
    # providers; the caller records the provider_unavailable skip.
    resolved, explicit = _resolve_ort_rollout_providers(
        None, None, available_providers=[]
    )
    assert (resolved, explicit) == ([], False)


def test_numpy_dtype_for_ort_type_parsing_and_fallback() -> None:
    from markat.exporter.onnx_export import _numpy_dtype_for_ort_type

    fallback = np.dtype(np.float32)
    assert _numpy_dtype_for_ort_type("tensor(float)", fallback) == np.dtype(np.float32)
    assert _numpy_dtype_for_ort_type("tensor(float16)", fallback) == np.dtype(
        np.float16
    )
    assert _numpy_dtype_for_ort_type("tensor(double)", fallback) == np.dtype(np.float64)
    assert _numpy_dtype_for_ort_type("tensor(int64)", fallback) == np.dtype(np.int64)
    # Unparsable / unsupported element types fall back to the init-action dtype.
    assert _numpy_dtype_for_ort_type("tensor(bogus)", fallback) == fallback
    assert _numpy_dtype_for_ort_type("not-a-type", fallback) == fallback
    assert _numpy_dtype_for_ort_type("", fallback) == fallback
    # BF16 has no native numpy dtype: use ml_dtypes when the ORT build ships
    # it, otherwise the documented init-dtype fallback applies.
    if importlib.util.find_spec("ml_dtypes") is not None:
        import ml_dtypes

        assert _numpy_dtype_for_ort_type("tensor(bfloat16)", fallback) == np.dtype(
            ml_dtypes.bfloat16
        )
    else:
        assert _numpy_dtype_for_ort_type("tensor(bfloat16)", fallback) == fallback


def test_numpy_dtype_for_ort_type_bfloat16_without_ml_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Environment without ml_dtypes: the bfloat16 branch must fall back to
    # the init-action dtype (documented behavior), while other element
    # types keep parsing through the blocked import.
    import sys

    from markat.exporter.onnx_export import _numpy_dtype_for_ort_type

    fallback = np.dtype(np.float32)
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    assert _numpy_dtype_for_ort_type("tensor(bfloat16)", fallback) == fallback
    assert _numpy_dtype_for_ort_type("tensor(BFloat16)", fallback) == fallback
    assert _numpy_dtype_for_ort_type("tensor( bfloat16 )", fallback) == fallback
    assert _numpy_dtype_for_ort_type("tensor(float16)", fallback) == np.dtype(np.float16)
    assert _numpy_dtype_for_ort_type("tensor(float)", fallback) == np.dtype(np.float32)


def test_classify_ort_verification_failure_categories() -> None:
    from markat.exporter.onnx_export import _classify_ort_verification_failure

    not_implemented = RuntimeError(
        "[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : "
        "Could not find an implementation for Mul(14) node with name 'node_mul'"
    )
    assert _classify_ort_verification_failure(not_implemented) == "op_not_implemented"

    provider_missing = RuntimeError(
        "Specified provider 'FooExecutionProvider' is not available in this "
        "ONNX Runtime build"
    )
    assert (
        _classify_ort_verification_failure(provider_missing) == "provider_unavailable"
    )

    invalid_argument = RuntimeError(
        "[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Unexpected input data type."
    )
    assert _classify_ort_verification_failure(invalid_argument) is None

    # A BF16 feed cannot cross torch's ``Tensor.numpy()`` handoff at all, even
    # on an EP that could execute BF16: same skip category, original text kept.
    numpy_handoff = TypeError("Got unsupported ScalarType BFloat16")
    assert _classify_ort_verification_failure(numpy_handoff) == "op_not_implemented"
