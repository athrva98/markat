# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for declarative EP capability YAML descriptors and live EP micro-probe."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from markat.backends import (
    EpProbeResult,
    QDQDialect,
    TargetBackendProfile,
    clear_ep_probe_cache,
    list_builtin_target_yamls,
    load_target_capability_yaml,
    maybe_add_openvino_win_libs,
    probe_ep_capabilities,
)
from markat.backends import probe as probe_mod
from markat.config import QuantScheme


def test_builtin_target_yamls_load_and_validate() -> None:
    names = list_builtin_target_yamls()
    assert names == (
        "cuda_gpu",
        "mlas_cpu",
        "openvino_cpu",
        "qnn_htp",
        "tensorrt_gpu",
        "tpu_xla",
    )
    for name in names:
        profile = TargetBackendProfile.from_yaml(name)
        assert profile.name == name
        assert profile.ponnx_precision_candidates
        assert profile.ep_name
        assert profile.hardware.peak_tflops_fp32 > 0.0
        assert profile.hardware.memory_bandwidth_gbps > 0.0
        assert profile.epilogue_producers
        assert profile.epilogue_consumers
        assert profile.reformat_producers
        assert profile.reformat_consumers

    mlas = TargetBackendProfile.mlas_cpu()
    assert mlas.ep_name == "CPUExecutionProvider"
    assert mlas.ponnx_precision_candidates == ("int8_dynamic",)
    assert mlas.conv_dtypes == frozenset({torch.float32})

    ov = TargetBackendProfile.openvino_ep_cpu()
    ov_alias = TargetBackendProfile.openvino_cpu()
    assert ov == ov_alias
    assert ov.ep_name == "OpenVINOExecutionProvider"
    assert ov.ponnx_precision_candidates == ("int8_static_qdq", "int8_dynamic")
    assert ov.qdq_symmetry == "symmetric_weight_asymmetric_act"

    cuda = TargetBackendProfile.cuda_gpu()
    assert cuda.ep_name == "CUDAExecutionProvider"
    assert cuda.ponnx_precision_candidates == ("fp16",)
    assert cuda.allow_dynamic_quant is False

    trt = TargetBackendProfile.tensorrt_gpu()
    assert trt.ep_name == "TensorrtExecutionProvider"
    assert trt.reformat_edge_copies == 2.0

    tpu = TargetBackendProfile.tpu_xla()
    assert tpu.ep_name == "JaxXlaExecutionProvider"
    assert tpu.ponnx_precision_candidates == ("bf16",)
    assert tpu.matmul_dtypes == frozenset({torch.float32, torch.bfloat16})
    assert tpu.int8_kernels is False

    qnn = TargetBackendProfile.qnn_htp()
    assert qnn == TargetBackendProfile.from_yaml("qnn_htp")
    assert qnn.ep_name == "QNNExecutionProvider"
    assert qnn.qdq_dialect is QDQDialect.QNN_STATIC_ASYMMETRIC
    assert "If" not in qnn.supported_onnx_ops
    assert QuantScheme.INT8_STATIC_QDQ in qnn.allowed_schemes
    assert qnn.hardware.name == "qualcomm_htp"


def test_yaml_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Unknown target capability profile"):
        load_target_capability_yaml("nonexistent_ep_xyz")

    bad_root = tmp_path / "list.yaml"
    bad_root.write_text("- not_a_mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping at top level"):
        load_target_capability_yaml(bad_root)

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nlatency_prior_ms: 1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        load_target_capability_yaml(unknown_key)

    missing_key = tmp_path / "missing.yaml"
    missing_key.write_text("name: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required key"):
        load_target_capability_yaml(missing_key)

    cases: list[tuple[str, str, str]] = [
        ("qfmt.yaml", "quant_format: bogus\n", "Invalid quant_format"),
        ("sym.yaml", "qdq_symmetry: bogus\n", "Invalid qdq_symmetry"),
        ("dtype.yaml", "matmul_dtypes: [float64]\n", "Invalid dtype"),
        ("bf16_conv.yaml", "conv_dtypes: [bfloat16]\n", "ONNX Conv does not admit bfloat16"),
        ("prec.yaml", "ponnx_precision_candidates: [int2]\n", "Invalid ponnx precision candidate"),
        ("bool_for_int.yaml", "tile_alignment: true\n", "must be an int"),
        ("tile_zero.yaml", "tile_alignment: 0\n", "must be >= 1"),
        ("opset_zero.yaml", "opset_version: 0\n", "must be >= 7"),
        ("opset_six.yaml", "opset_version: 6\n", "must be >= 7"),
        ("bool_for_float.yaml", "fmha_min_block_sparsity: true\n", "must be a float"),
        ("sparsity_oob.yaml", "fmha_min_block_sparsity: 1.5\n", "must be <= 1.0"),
        ("non_bool.yaml", "allow_dynamic_quant: 'yes'\n", "must be a bool"),
        ("empty_schemes.yaml", "allowed_schemes: []\n", "non-empty list"),
        ("empty_conv.yaml", "conv_dtypes: []\n", "non-empty list"),
        ("neg_mem.yaml", "max_peak_memory_bytes: -1.0\n", "must be > 0"),
        (
            "bad_hw_type.yaml",
            "hardware: [1, 2, 3]\n",
            "must be a mapping",
        ),
        (
            "bad_hw_key.yaml",
            "hardware: {name: gpu, bogus: 1.0}\n",
            "Unknown hardware key",
        ),
        (
            "dyn_mismatch_true.yaml",
            "allow_dynamic_quant: true\nallowed_schemes: [fp32]\n",
            "allow_dynamic_quant=True requires",
        ),
        (
            "dyn_mismatch_false.yaml",
            "allow_dynamic_quant: false\nint8_kernels: true\nallowed_schemes: [fp32, int8_dynamic]\n",
            "allow_dynamic_quant=False conflicts",
        ),
        (
            "int8_mismatch.yaml",
            "int8_kernels: false\nallowed_schemes: [fp32, int8_static_qdq]\n",
            "int8_kernels=False conflicts",
        ),
        (
            "fp16_no_dtype.yaml",
            "conv_dtypes: [float32]\nmatmul_dtypes: [float32]\nponnx_precision_candidates: [fp16]\n",
            "'fp16' in ponnx_precision_candidates requires",
        ),
        (
            "bf16_no_dtype.yaml",
            "matmul_dtypes: [float32]\nponnx_precision_candidates: [bf16]\n",
            "'bf16' in ponnx_precision_candidates requires",
        ),
        (
            "trt_sym_mismatch.yaml",
            "qdq_dialect: trt_static_symmetric_int8\nqdq_symmetry: asymmetric_static\n",
            "requires qdq_symmetry='symmetric_per_channel'",
        ),
        (
            "trt_fp8_sym_mismatch.yaml",
            "qdq_dialect: trt_fp8_and_int8\nqdq_symmetry: asymmetric_static\n",
            "requires qdq_symmetry='symmetric_per_channel'",
        ),
        (
            "int8_qdq_wrong_scheme.yaml",
            "int8_kernels: true\nponnx_precision_candidates: [int8_qdq]\n"
            "allowed_schemes: [fp32, int8_static_qdq]\n",
            "'int8_qdq' in ponnx_precision_candidates requires 'int8_weight_only' in allowed_schemes",
        ),
        (
            "qnn_sym_mismatch.yaml",
            "qdq_dialect: qnn_static_asymmetric\nqdq_symmetry: symmetric_per_channel\n",
            "requires qdq_symmetry='asymmetric_static'",
        ),
        (
            "qop_no_int8.yaml",
            "quant_format: qoperator\n",
            "quant_format='qoperator' requires int8_kernels=True",
        ),
        (
            "omitted_int8_mismatch.yaml",
            "allowed_schemes: [fp32, int8_static_qdq]\n",
            "int8_kernels=False conflicts",
        ),
        (
            "ponnx_not_in_allowed.yaml",
            "conv_dtypes: [float16]\nmatmul_dtypes: [float16]\n"
            "ponnx_precision_candidates: [fp16]\nallowed_schemes: [fp32, int8_dynamic]\nint8_kernels: true\n",
            "'fp16' in ponnx_precision_candidates requires 'fp16' in allowed_schemes",
        ),
        (
            "dup_ponnx_prec.yaml",
            "conv_dtypes: [float16]\nmatmul_dtypes: [float16]\n"
            "ponnx_precision_candidates: [fp16, fp16]\nallowed_schemes: [fp32, fp16]\n",
            "Duplicate ponnx precision candidate 'fp16'",
        ),
        (
            "qop_int8_qdq.yaml",
            "quant_format: qoperator\nint8_kernels: true\n"
            "ponnx_precision_candidates: [int8_qdq]\n"
            "allowed_schemes: [fp32, int8_weight_only]\n",
            "quant_format='qoperator' conflicts with QDQ precision",
        ),
        (
            "qop_int8_static_qdq.yaml",
            "quant_format: qoperator\nint8_kernels: true\n"
            "ponnx_precision_candidates: [int8_static_qdq]\n"
            "allowed_schemes: [fp32, int8_static_qdq]\n",
            "quant_format='qoperator' conflicts with QDQ precision",
        ),
    ]
    base_template = "name: x\nep_name: CPUExecutionProvider\n"
    for fname, extra, pattern in cases:
        p = tmp_path / fname
        dialect_line = "" if "qdq_dialect:" in extra else "qdq_dialect: ort_dynamic_and_static\n"
        p.write_text(base_template + dialect_line + extra, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_target_capability_yaml(p)

    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "name: custom_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "ponnx_precision_candidates: [int8_dynamic, int8_static_qdq]\n"
        "allowed_schemes: [fp32, int8_dynamic, int8_static_qdq]\n"
        "int8_kernels: true\n",
        encoding="utf-8",
    )
    prof = TargetBackendProfile.from_yaml(custom)
    assert prof.name == "custom_cpu"
    assert prof.ponnx_precision_candidates == ("int8_dynamic", "int8_static_qdq")

    # int8_qdq maps to int8_weight_only (matching resolve.legality).
    weight_only = tmp_path / "weight_only.yaml"
    weight_only.write_text(
        "name: wo_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "int8_kernels: true\n"
        "ponnx_precision_candidates: [int8_qdq]\n"
        "allowed_schemes: [fp32, int8_weight_only]\n",
        encoding="utf-8",
    )
    wo_prof = TargetBackendProfile.from_yaml(weight_only)
    assert wo_prof.ponnx_precision_candidates == ("int8_qdq",)
    assert wo_prof.allow_dynamic_quant is False

    # Minimal 3-key YAML derives internally consistent defaults.
    minimal = tmp_path / "minimal.yaml"
    minimal.write_text(
        "name: min_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n",
        encoding="utf-8",
    )
    min_prof = TargetBackendProfile.from_yaml(minimal)
    assert min_prof.allowed_schemes == [QuantScheme.FP32]
    assert min_prof.int8_kernels is False
    assert min_prof.allow_dynamic_quant is False
    assert min_prof.ponnx_precision_candidates == ()

    # Omitted ponnx_precision_candidates derives only compatible candidates.
    derived = tmp_path / "derived_precs.yaml"
    derived.write_text(
        "name: derived_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "matmul_dtypes: [float32, float16]\n"
        "int8_kernels: true\n"
        "allowed_schemes: [fp32, fp16, int8_weight_only, int8_dynamic]\n",
        encoding="utf-8",
    )
    derived_prof = TargetBackendProfile.from_yaml(derived)
    assert derived_prof.allow_dynamic_quant is True
    assert derived_prof.ponnx_precision_candidates == ("fp16", "int8_qdq", "int8_dynamic")

    # Explicit empty ponnx_precision_candidates aligns with derived () on FP32-only YAML.
    explicit_empty = tmp_path / "explicit_empty.yaml"
    explicit_empty.write_text(
        "name: empty_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "ponnx_precision_candidates: []\n",
        encoding="utf-8",
    )
    empty_prof = TargetBackendProfile.from_yaml(explicit_empty)
    assert empty_prof.ponnx_precision_candidates == ()

    # Omitted ponnx_precision_candidates excludes fp16 when dtype lacks float16.
    derived_no_fp16_dtype = tmp_path / "derived_no_fp16.yaml"
    derived_no_fp16_dtype.write_text(
        "name: derived_cpu_int8\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "int8_kernels: true\n"
        "allowed_schemes: [fp32, int8_static_qdq]\n",
        encoding="utf-8",
    )
    assert TargetBackendProfile.from_yaml(derived_no_fp16_dtype).ponnx_precision_candidates == (
        "int8_static_qdq",
    )


def test_probe_ep_capabilities_cpu_unavailable_and_cache() -> None:
    clear_ep_probe_cache()
    res = probe_ep_capabilities("CPUExecutionProvider")
    assert res.active is True
    assert res.supports_int8_dynamic is True
    assert res.supports_int8_static_qdq is True
    assert res.supports_int8_per_channel is True
    assert res.supports_int8_asymmetric_qdq is True
    assert "int8_dynamic" in res.supported_precision_candidates
    assert "int8_static_qdq" in res.supported_precision_candidates

    # Cache hit returns identical object for same opset/options.
    assert probe_ep_capabilities("CPUExecutionProvider") is res
    # Different opset version uses distinct cache entry.
    res_op19 = probe_ep_capabilities("CPUExecutionProvider", opset_version=19)
    assert res_op19 is not res
    assert res_op19.active is True

    # Invalid opset rejected.
    with pytest.raises(ValueError, match="opset_version"):
        probe_ep_capabilities("CPUExecutionProvider", opset_version=0)
    with pytest.raises(ValueError, match="opset_version"):
        probe_ep_capabilities("CPUExecutionProvider", opset_version=6)
    with pytest.raises(ValueError, match="opset_version"):
        probe_ep_capabilities("CPUExecutionProvider", opset_version=True)

    # Unavailable EP returns active=False with diagnostics and is NOT cached indefinitely.
    miss1 = probe_ep_capabilities("NonExistentFakeExecutionProvider")
    miss2 = probe_ep_capabilities("NonExistentFakeExecutionProvider")
    assert miss1.active is False
    assert miss1.supported_precision_candidates == ()
    assert miss1.diagnostics
    assert miss1 is not miss2

    all_true = EpProbeResult(
        ep_name="TestEP",
        active=True,
        supports_fp16=True,
        supports_bf16=True,
        supports_int8_dynamic=True,
        supports_int8_static_qdq=True,
    )
    assert all_true.supported_precision_candidates == (
        "fp16",
        "bf16",
        "int8_dynamic",
        "int8_static_qdq",
    )

    clear_ep_probe_cache()
    uncached = probe_ep_capabilities("CPUExecutionProvider", use_cache=False)
    assert uncached.active is True

    # Verify _run_probe rejects mismatched provider and catches runtime exceptions.
    from onnx import TensorProto, helper

    bad_graph = helper.make_graph(
        [helper.make_node("NonExistentOpXYZ", ["a"], ["y"])],
        "bad_probe",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    bad_model = probe_mod._make_probe_model(bad_graph)
    assert (
        probe_mod._run_probe(
            bad_model,
            {"a": np.ones((1, 4), dtype=np.float32)},
            "CPUExecutionProvider",
            {"arena_extend_strategy": "kSameAsRequested"},
        )
        is False
    )

    ok_graph = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["y"])],
        "ok_probe",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    ok_model = probe_mod._make_probe_model(ok_graph)
    assert (
        probe_mod._run_probe(
            ok_model,
            {"a": np.ones((1, 4), dtype=np.float32)},
            "NotActiveProvider",
            None,
        )
        is False
    )

    # Verify probe_ep_capabilities handles provider_options cleanly.
    clear_ep_probe_cache()
    res_opts = probe_ep_capabilities(
        "CPUExecutionProvider",
        provider_options={"arena_extend_strategy": "kSameAsRequested"},
        use_cache=False,
    )
    assert res_opts.active is True


def test_maybe_add_openvino_win_libs_behavior_and_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    fake_ov_libs = types.ModuleType("onnxruntime.tools.add_openvino_win_libs")
    fake_ov_libs.add_openvino_libs_to_path = lambda: calls.append("called")
    fake_tools = types.ModuleType("onnxruntime.tools")
    fake_tools.add_openvino_win_libs = fake_ov_libs

    # Non-OpenVINO provider is a no-op even on win32.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "onnxruntime.tools", fake_tools)
    monkeypatch.setitem(sys.modules, "onnxruntime.tools.add_openvino_win_libs", fake_ov_libs)
    maybe_add_openvino_win_libs(["CPUExecutionProvider"])
    assert calls == []

    # OpenVINO provider invokes helper once on win32 and stays idempotent for same callable.
    maybe_add_openvino_win_libs([("OpenVINOExecutionProvider", {"device_type": "CPU"})])
    maybe_add_openvino_win_libs(["OpenVINOExecutionProvider"])
    assert calls == ["called"]

    # Non-win32 platform is a no-op.
    monkeypatch.setattr(sys, "platform", "linux")
    maybe_add_openvino_win_libs(["OpenVINOExecutionProvider"])
    assert calls == ["called"]

    # Error handling emits RuntimeWarning naming exception type and message.
    monkeypatch.setattr(sys, "platform", "win32")
    for exc_cls, msg in (
        (ImportError, "missing ov"),
        (AttributeError, "no hook"),
        (OSError, "dll load failed"),
        (RuntimeError, "init boom"),
    ):
        def _boom(cls: type[Exception] = exc_cls, text: str = msg) -> None:
            raise cls(text)

        fake_ov_libs.add_openvino_libs_to_path = _boom
        with pytest.warns(RuntimeWarning, match=rf"{exc_cls.__name__}: {msg}"):
            maybe_add_openvino_win_libs(["OpenVINOExecutionProvider"])


def test_run_probe_rejects_silent_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import onnxruntime as ort
    from onnx import TensorProto, helper

    recorded_configs: list[tuple[str, str]] = []

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.enable_profiling = False
            self.profile_file_prefix = ""

        def add_session_config_entry(self, key: str, value: str) -> None:
            recorded_configs.append((key, value))

    class _FallbackSession:
        def __init__(self, model_bytes: bytes, sess_options: Any = None, providers: Any = None) -> None:
            self._prefix = sess_options.profile_file_prefix

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def run(self, outputs: Any, feed: Any) -> list[np.ndarray]:
            return [np.ones((1, 4), dtype=np.float32)]

        def end_profiling(self) -> str:
            prof = Path(f"{self._prefix}_out.json")
            prof.write_text(
                json.dumps(
                    [
                        {
                            "cat": "Node",
                            "name": "MatMul_0",
                            "args": {"provider": "CPUExecutionProvider", "op_name": "MatMul"},
                        }
                    ]
                ),
                encoding="utf-8",
            )
            return str(prof)

    monkeypatch.setattr(ort, "SessionOptions", _FakeSessionOptions)
    monkeypatch.setattr(ort, "InferenceSession", _FallbackSession)

    g = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["y"])],
        "fb_probe",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = probe_mod._make_probe_model(g)
    ok, err = probe_mod._run_probe_checked(
        model,
        {"a": np.ones((1, 4), dtype=np.float32)},
        "CUDAExecutionProvider",
        None,
    )
    assert ok is False
    assert err is not None and "EP fallback" in err
    assert ("session.disable_cpu_ep_fallback", "1") in recorded_configs

    # Target EP present but not primary (index 0) must be rejected.
    class _SecondaryProviderSession(_FallbackSession):
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider", "CUDAExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", _SecondaryProviderSession)
    ok_sec, err_sec = probe_mod._run_probe_checked(
        model,
        {"a": np.ones((1, 4), dtype=np.float32)},
        "CUDAExecutionProvider",
        None,
    )
    assert ok_sec is False
    assert err_sec is not None and "not primary active provider" in err_sec

    # Empty provider list must be rejected.
    class _EmptyProviderSession(_FallbackSession):
        def get_providers(self) -> list[str]:
            return []

    monkeypatch.setattr(ort, "InferenceSession", _EmptyProviderSession)
    ok_empty, err_empty = probe_mod._run_probe_checked(
        model,
        {"a": np.ones((1, 4), dtype=np.float32)},
        "CUDAExecutionProvider",
        None,
    )
    assert ok_empty is False
    assert err_empty is not None and "not primary active provider" in err_empty


def test_probe_bf16_without_np_bfloat16_and_without_ml_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_models: list[bytes] = []
    seen_feeds: list[dict[str, np.ndarray]] = []

    def _capture_probe(
        model: Any,
        feed: dict[str, np.ndarray],
        ep_name: str,
        provider_options: dict[str, Any] | None,
    ) -> tuple[bool, str | None]:
        seen_models.append(model.SerializeToString())
        seen_feeds.append(feed)
        return True, None

    import onnx
    from onnx import TensorProto

    monkeypatch.setattr(probe_mod, "_run_probe_checked", _capture_probe)
    # Force fallback path when ml_dtypes is absent (and stock NumPy has no np.bfloat16).
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    ok_cast, err_cast = probe_mod._probe_matmul_bf16("FakeAccelEP", None, opset_version=19)
    assert ok_cast is True
    assert err_cast is None
    assert len(seen_models) == 1
    assert seen_feeds[0]["a"].dtype == np.float32
    assert seen_feeds[0]["a"].shape == (1, 4)
    cast_proto = onnx.load_from_string(seen_models[0])
    assert [n.op_type for n in cast_proto.graph.node] == ["Cast", "MatMul", "Cast"]
    assert cast_proto.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert cast_proto.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert cast_proto.graph.initializer[0].data_type == TensorProto.BFLOAT16
    assert list(cast_proto.graph.initializer[0].dims) == [4, 4]
    assert cast_proto.graph.node[0].attribute[0].i == TensorProto.BFLOAT16
    assert cast_proto.graph.node[2].attribute[0].i == TensorProto.FLOAT

    # Also test ml_dtypes path explicitly when ml_dtypes.bfloat16 exists.
    fake_ml_dtypes = types.ModuleType("ml_dtypes")
    fake_ml_dtypes.bfloat16 = np.float32
    monkeypatch.setitem(sys.modules, "ml_dtypes", fake_ml_dtypes)
    ok_direct, err_direct = probe_mod._probe_matmul_bf16("FakeAccelEP", None, opset_version=19)
    assert ok_direct is True
    assert err_direct is None
    assert len(seen_models) == 2
    assert seen_feeds[1]["a"].dtype == fake_ml_dtypes.bfloat16
    assert seen_feeds[1]["a"].shape == (1, 4)
    direct_proto = onnx.load_from_string(seen_models[1])
    assert [n.op_type for n in direct_proto.graph.node] == ["MatMul"]
    assert direct_proto.graph.input[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
    assert direct_proto.graph.output[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
    assert direct_proto.graph.initializer[0].data_type == TensorProto.BFLOAT16
    assert list(direct_proto.graph.initializer[0].dims) == [4, 4]


def test_probe_jax_tpu_caches_under_real_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ep_probe_cache()
    probe_calls = 0
    fake_jax = types.ModuleType("jax")
    fake_jax.__version__ = "0.9.99-test"

    def _fake_probe(ep_name: str) -> EpProbeResult:
        nonlocal probe_calls
        probe_calls += 1
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        return EpProbeResult(ep_name=ep_name, active=True, supports_bf16=True)

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.setattr(probe_mod, "_probe_jax_tpu", _fake_probe)

    res1 = probe_ep_capabilities("JaxXlaExecutionProvider")
    res2 = probe_ep_capabilities("JaxXlaExecutionProvider")
    assert res1 is res2
    assert probe_calls == 1
    assert not any(key[3] in ("unloaded", "unavailable") for key in probe_mod._PROBE_CACHE)
    assert any(key[3] == "0.9.99-test" for key in probe_mod._PROBE_CACHE)


def test_probe_no_temp_dir_leak_and_preserves_ort_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    real_mkdtemp = tempfile.mkdtemp
    created: list[Path] = []

    def _track_mkdtemp(*args: Any, **kwargs: Any) -> str:
        d = real_mkdtemp(*args, **kwargs)
        created.append(Path(d))
        return d

    monkeypatch.setattr(tempfile, "mkdtemp", _track_mkdtemp)
    clear_ep_probe_cache()
    res = probe_ep_capabilities("CPUExecutionProvider", opset_version=19, use_cache=False)
    assert res.active is True
    assert created
    leaked = [p for p in created if p.exists()]
    assert leaked == [], f"leaked probe temp directories: {leaked}"
    if not res.supports_bf16:
        bf16_diags = [d for d in res.diagnostics if d.startswith("bf16_matmul:")]
        assert bf16_diags
        for diag in bf16_diags:
            assert "PermissionError" not in diag
            assert "WinError 32" not in diag
            assert any(tok in diag for tok in ("NotImplemented", "InvalidGraph", "Fail"))


def test_probe_fp32_liveness_marks_broken_listed_ep_inactive_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnxruntime as ort

    fake_ep = "BrokenListedExecutionProvider"
    monkeypatch.setattr(ort, "get_available_providers", lambda: [fake_ep, "CPUExecutionProvider"])
    init_calls = 0

    class _BoomSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal init_calls
            init_calls += 1
            raise RuntimeError("backend initialization failed")

    monkeypatch.setattr(ort, "InferenceSession", _BoomSession)
    clear_ep_probe_cache()
    res1 = probe_ep_capabilities(fake_ep, opset_version=19, use_cache=True)
    res2 = probe_ep_capabilities(fake_ep, opset_version=19, use_cache=True)
    assert res1.active is False
    assert res1.supported_precision_candidates == ()
    assert any("fp32_matmul:" in d and "backend initialization failed" in d for d in res1.diagnostics)
    assert res2.active is False
    assert res1 is not res2
    assert init_calls == 2


def test_non_fp8_profiles_and_portable_export_use_opset_18() -> None:
    from markat.ponnx import export_ponnx

    for name in (
        "cuda_gpu",
        "mlas_cpu",
        "openvino_cpu",
        "qnn_htp",
        "tensorrt_gpu",
        "tpu_xla",
    ):
        assert TargetBackendProfile.from_yaml(name).opset_version == 18

    assert TargetBackendProfile.tensorrt_orin().opset_version == 18
    assert TargetBackendProfile.tensorrt_thor().opset_version == 19

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU()).eval()
    example = torch.randn(1, 4)
    pm, _ = export_ponnx(model, (example,), portable=True, max_k=4)
    default_opsets = [imp.version for imp in pm.opset_import if imp.domain in ("", "ai.onnx")]
    assert default_opsets == [18]


def test_portable_export_skips_bf16_for_conv_but_keeps_bf16_for_linear() -> None:
    from onnx import TensorProto
    from markat.ponnx import export_ponnx
    from markat.ponnx.schema import CHOICE_SITE_OP

    class _ConvAndLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.fc = torch.nn.Linear(4 * 4 * 4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.relu(self.conv(x))
            return self.fc(y.reshape(y.shape[0], -1))

    mod = _ConvAndLinear().eval()
    x = torch.randn(1, 3, 4, 4)
    pm, _ = export_ponnx(mod, (x,), portable=True, max_k=8)
    saw_linear_bf16 = False
    for node in pm.graph.node:
        if node.op_type != CHOICE_SITE_OP:
            continue
        cands = next(a.graphs for a in node.attribute if a.name == "candidates")
        metas = [json.loads(s.decode()) for s in next(a.strings for a in node.attribute if a.name == "candidate_meta_json")]
        for cand_g, meta in zip(cands, metas):
            if meta.get("precision") == "bf16":
                assert not any(n.op_type in ("Conv", "ConvTranspose") for n in cand_g.node)
                if any(n.op_type in ("MatMul", "Gemm") for n in cand_g.node):
                    saw_linear_bf16 = True
            for n in cand_g.node:
                if n.op_type in ("Conv", "ConvTranspose"):
                    for init in cand_g.initializer:
                        if init.name in n.input:
                            assert init.data_type != TensorProto.BFLOAT16
    assert saw_linear_bf16 is True


def test_inline_external_data_for_openvino(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from markat.benchmark.oracle import _inline_external_data_for_openvino

    w = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ext_ov",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[w],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    onnx_path = tmp_path / "m.onnx"
    onnx.save_model(
        m,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="m.onnx.data",
        size_threshold=0,
    )
    assert _inline_external_data_for_openvino(str(onnx_path), "CPUExecutionProvider") == str(onnx_path)
    raw_bytes = b"not-a-path"
    assert _inline_external_data_for_openvino(raw_bytes, "OpenVINOExecutionProvider") is raw_bytes
    inlined = _inline_external_data_for_openvino(str(onnx_path), "OpenVINOExecutionProvider")
    assert isinstance(inlined, bytes)
    loaded = onnx.load_from_string(inlined)
    assert loaded.graph.initializer[0].data_location != TensorProto.EXTERNAL


def test_screener_and_stage2_discard_failing_non_baseline_but_fail_on_baseline() -> None:
    import onnx
    from onnx import TensorProto, helper
    from markat.benchmark.oracle import compute_latency_stats
    from markat.ponnx import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
    from markat.resolve.screener import screen_choice_groups
    from markat.resolve.stage2 import resolve_whole_graph

    def _op_graph(op: str, tag: str) -> onnx.GraphProto:
        return helper.make_graph(
            [helper.make_node(op, ["x"], ["y"], name=f"{tag}_{op}")],
            f"g_{tag}",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )

    site = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[_op_graph("Relu", "c0"), _op_graph("Tanh", "c1"), _op_graph("Sigmoid", "c2")],
        candidate_meta=[{"precision": "fp32"}, {"precision": "fp32"}, {"precision": "fp32"}],
        inputs=["inp"],
        outputs=["out"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [site],
            "fail_test",
            [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    feed = {"inp": np.ones((1, 4), dtype=np.float32)}

    class _PartialFailOracle:
        def benchmark(self, target: Any, _feed: Any, **_kw: Any) -> Any:
            from markat.benchmark.oracle import EpCandidateExecutionError

            ops = {n.op_type for n in target.graph.node}
            if "Tanh" in ops:
                raise EpCandidateExecutionError("simulated EP node failure")
            if "Sigmoid" in ops:
                return compute_latency_stats([1.0, 1.0, 1.0])
            return compute_latency_stats([5.0, 5.0, 5.0])

    s1 = screen_choice_groups(pm, _PartialFailOracle(), {"g0": {"x": feed["inp"]}}, initial_iters=2, max_iters=2)
    assert s1.winner_choices["g0"] == 2
    assert 1 not in s1.rankings["g0"]
    assert s1.early_stopped["g0"][1] == 0

    s2 = resolve_whole_graph(
        pm,
        s1,
        _PartialFailOracle(),
        feed,
        max_evaluations=6,
        check_output_finite=False,
        extra_seeds=[{"g0": 1}],
    )
    assert s2.winning_choices["g0"] == 2

    class _BaseFailOracle:
        def benchmark(self, target: Any, _feed: Any, **_kw: Any) -> Any:
            from markat.benchmark.oracle import EpCandidateExecutionError

            if "Relu" in {n.op_type for n in target.graph.node}:
                raise EpCandidateExecutionError("baseline crashed")
            return compute_latency_stats([1.0, 1.0, 1.0])

    with pytest.raises(RuntimeError, match="baseline crashed"):
        screen_choice_groups(pm, _BaseFailOracle(), {"g0": {"x": feed["inp"]}}, initial_iters=2, max_iters=2)

    unscreened = screen_choice_groups(
        pm,
        _BaseFailOracle(),
        {"g0": {"x": feed["inp"]}},
        initial_iters=2,
        max_iters=2,
        allow_unscreened_groups=True,
    )
    assert unscreened.winner_choices["g0"] == 0
    assert unscreened.candidate_stats["g0"] == {}
    assert unscreened.rounds_run["g0"] == 0
    assert unscreened.rankings["g0"] == [0, 1, 2]
    assert unscreened.relative_latency_shares["g0"] == 1.0

    with pytest.raises(RuntimeError, match="baseline crashed"):
        resolve_whole_graph(pm, s1, _BaseFailOracle(), feed, max_evaluations=6, check_output_finite=False)


def test_symmetric_qdq_profile_filters_uint8_qdq_candidates() -> None:
    """Symmetric QDQ profiles (e.g. TensorRT GPU) reject UINT8 QDQ while keeping INT8."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from markat.ponnx.schema import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
    from markat.resolve.legality import filter_candidates_for_backend

    def _qdq_graph(np_zp_dtype: Any, name: str) -> onnx.GraphProto:
        scale = numpy_helper.from_array(np.array(0.1, dtype=np.float32), name=f"{name}_s")
        zp = numpy_helper.from_array(np.array(0, dtype=np_zp_dtype), name=f"{name}_zp")
        return helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", f"{name}_s", f"{name}_zp"], [f"{name}_xq"]),
                helper.make_node("DequantizeLinear", [f"{name}_xq", f"{name}_s", f"{name}_zp"], ["y"]),
            ],
            name,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[scale, zp],
        )

    def _wrap_model(graph: onnx.GraphProto) -> onnx.ModelProto:
        return helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])

    c0_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "fp32",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1_g = _qdq_graph(np.uint8, "u8_qdq")
    c2_g = _qdq_graph(np.int8, "s8_qdq")

    site = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[c0_g, c1_g, c2_g],
        candidate_meta=[
            {"precision": "fp32"},
            {"precision": "int8_static_qdq"},
            {"precision": "int8_static_qdq"},
        ],
        inputs=["inp"],
        outputs=["out"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [site],
            "qdq_sym_test",
            [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    cands = {"g0": [_wrap_model(c0_g), _wrap_model(c1_g), _wrap_model(c2_g)]}
    trt_prof = TargetBackendProfile.for_backend("trt")
    allowed_trt, rep_trt = filter_candidates_for_backend(
        pm, cands, "trt", target_profile=trt_prof, probe_ep=False
    )
    assert allowed_trt["g0"] == [0, 2]
    assert "UINT8" in rep_trt["rejected_reasons"]["g0"][1]

    ov_prof = TargetBackendProfile.for_backend("openvino")
    allowed_ov, _ = filter_candidates_for_backend(
        pm, cands, "openvino", target_profile=ov_prof, probe_ep=False
    )
    assert 1 in allowed_ov["g0"]


def test_prune_trt_candidates_pins_pure_integer_shape_sites_to_baseline() -> None:
    """Pure INT64/INT32/BOOL shape sites are pinned to baseline [0] on TensorRT."""
    from onnx import TensorProto, helper, numpy_helper
    from markat.resolve.trt import prune_trt_candidates

    axes = numpy_helper.from_array(np.array([0], dtype=np.int64), name="axes")
    shape_t = numpy_helper.from_array(np.array([1, 4], dtype=np.int64), name="shape")
    c0 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["c_axes"], value=axes),
                helper.make_node("Unsqueeze", ["x", "c_axes"], ["y"]),
            ],
            "int64_unsq",
            [helper.make_tensor_value_info("x", TensorProto.INT64, [4])],
            [helper.make_tensor_value_info("y", TensorProto.INT64, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    c1 = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["c_shape"], value=shape_t),
                helper.make_node("Reshape", ["x", "c_shape"], ["y"]),
            ],
            "int64_resh",
            [helper.make_tensor_value_info("x", TensorProto.INT64, [4])],
            [helper.make_tensor_value_info("y", TensorProto.INT64, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    allowed, _ = prune_trt_candidates({"cg_shape": [c0, c1]}, max_candidates_per_group=2)
    assert allowed["cg_shape"] == [0]
