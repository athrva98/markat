# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for declarative EP capability YAML descriptors and live EP micro-probe."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from markat.backends import (
    EpProbeResult,
    QDQDialect,
    TargetBackendProfile,
    clear_ep_probe_cache,
    list_builtin_target_yamls,
    load_target_capability_yaml,
    probe_ep_capabilities,
)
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

    mlas = TargetBackendProfile.mlas_cpu()
    assert mlas.ep_name == "CPUExecutionProvider"
    assert mlas.ponnx_precision_candidates == ("int8_dynamic",)
    assert mlas.conv_dtypes == frozenset({torch.float32})

    ov = TargetBackendProfile.openvino_ep_cpu()
    assert ov.ep_name == "OpenVINOExecutionProvider"
    assert ov.ponnx_precision_candidates == ("int8_static_qdq", "int8_dynamic")
    assert ov.qdq_symmetry == "symmetric_weight_asymmetric_act"

    cuda = TargetBackendProfile.cuda_gpu()
    assert cuda.ep_name == "CUDAExecutionProvider"
    assert cuda.ponnx_precision_candidates == ("fp16",)

    tpu = TargetBackendProfile.tpu_xla()
    assert tpu.ep_name == "XlaExecutionProvider"
    assert tpu.ponnx_precision_candidates == ("bf16",)
    assert tpu.matmul_dtypes == frozenset({torch.float32, torch.bfloat16})

    qnn = TargetBackendProfile.from_yaml("qnn_htp")
    assert qnn.qdq_dialect is QDQDialect.QNN_STATIC_ASYMMETRIC
    assert "If" not in qnn.supported_onnx_ops
    assert QuantScheme.INT8_STATIC_QDQ in qnn.allowed_schemes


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

    bad_qfmt = tmp_path / "qfmt.yaml"
    bad_qfmt.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nquant_format: bogus\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid quant_format"):
        load_target_capability_yaml(bad_qfmt)

    bad_sym = tmp_path / "sym.yaml"
    bad_sym.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nqdq_symmetry: bogus\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid qdq_symmetry"):
        load_target_capability_yaml(bad_sym)

    bad_dtype = tmp_path / "dtype.yaml"
    bad_dtype.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nmatmul_dtypes: [float64]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid dtype"):
        load_target_capability_yaml(bad_dtype)

    bf16_conv = tmp_path / "bf16_conv.yaml"
    bf16_conv.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nconv_dtypes: [bfloat16]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ONNX Conv does not admit bfloat16"):
        load_target_capability_yaml(bf16_conv)

    bad_prec = tmp_path / "prec.yaml"
    bad_prec.write_text(
        "name: x\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\nponnx_precision_candidates: [int2]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid ponnx precision candidate"):
        load_target_capability_yaml(bad_prec)

    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "name: custom_cpu\nep_name: CPUExecutionProvider\nqdq_dialect: ort_dynamic_and_static\n"
        "ponnx_precision_candidates: [int8_dynamic, int8_static_qdq]\n",
        encoding="utf-8",
    )
    prof = TargetBackendProfile.from_yaml(custom)
    assert prof.name == "custom_cpu"
    assert prof.ponnx_precision_candidates == ("int8_dynamic", "int8_static_qdq")


def test_probe_ep_capabilities_cpu_unavailable_and_cache() -> None:
    clear_ep_probe_cache()
    res = probe_ep_capabilities("CPUExecutionProvider")
    assert res.active is True
    assert res.supports_int8_dynamic is True
    assert res.supports_int8_static_qdq is True
    assert "int8_dynamic" in res.supported_precision_candidates
    assert "int8_static_qdq" in res.supported_precision_candidates

    # Cache hit returns identical object.
    assert probe_ep_capabilities("CPUExecutionProvider") is res

    # Unavailable EP returns active=False cleanly and is cached.
    miss = probe_ep_capabilities("NonExistentFakeExecutionProvider")
    assert miss.active is False
    assert miss.supported_precision_candidates == ()
    assert probe_ep_capabilities("NonExistentFakeExecutionProvider") is miss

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
    from markat.backends import probe as probe_mod
    from onnx import TensorProto, helper
    import numpy as np

    bad_graph = helper.make_graph(
        [helper.make_node("NonExistentOpXYZ", ["a"], ["y"])],
        "bad_probe",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    bad_model = probe_mod._make_probe_model(bad_graph)
    assert probe_mod._run_probe(bad_model, {"a": np.ones((1, 4), dtype=np.float32)}, "CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}) is False

    ok_graph = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["y"])],
        "ok_probe",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    ok_model = probe_mod._make_probe_model(ok_graph)
    assert probe_mod._run_probe(ok_model, {"a": np.ones((1, 4), dtype=np.float32)}, "NotActiveProvider", None) is False

    # Verify probe_ep_capabilities handles provider_options and missing bf16 cleanly.
    clear_ep_probe_cache()
    res_opts = probe_ep_capabilities("CPUExecutionProvider", provider_options={"arena_extend_strategy": "kSameAsRequested"}, use_cache=False)
    assert res_opts.active is True
