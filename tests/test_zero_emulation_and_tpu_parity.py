# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for zero-emulation parity, native JAX/TPU probing, and lockfile site_overrides."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from markat.backends.probe import clear_ep_probe_cache, probe_ep_capabilities
from markat.benchmark.oracle import JaxXlaOracle
from markat.resolve import stage2 as stage2_mod
from markat.resolve.stage2 import _run_ort_outputs, _run_parity_outputs


def _tiny_relu_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="relu0")],
        "tiny_relu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def test_run_ort_outputs_never_falls_back_to_cpu_on_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    class _FakeOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            graph_optimization_level = 0

        @staticmethod
        def InferenceSession(source: Any, sess_options: Any = None, providers: Any = None) -> Any:
            calls.append(list(providers))
            raise RuntimeError("CUDAExecutionProvider unavailable")

    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrt)
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        _run_ort_outputs(
            _tiny_relu_model(),
            {"x": np.ones((1, 4), dtype=np.float32)},
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
    assert calls == [["CUDAExecutionProvider"]]


def test_run_ort_outputs_fails_closed_when_primary_ep_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSess:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="x")]

        def run(self, _out: Any, _feed: Any) -> list[np.ndarray]:
            return [np.ones((1, 4), dtype=np.float32)]

    class _FakeOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            graph_optimization_level = 0

        @staticmethod
        def InferenceSession(source: Any, sess_options: Any = None, providers: Any = None) -> Any:
            assert providers == ["OpenVINOExecutionProvider"]
            return _FakeSess()

    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrt)
    with pytest.raises(RuntimeError, match="OpenVINOExecutionProvider"):
        _run_ort_outputs(
            _tiny_relu_model(),
            {"x": np.ones((1, 4), dtype=np.float32)},
            providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
        )


def test_run_ort_outputs_dispatches_to_unwrapped_oracle_run_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[str] = []

    class _InnerOracle:
        def run_outputs(self, model: Any, input_feed: Any) -> list[np.ndarray]:
            called.append("inner")
            return [np.asarray(input_feed["x"], dtype=np.float32) * 2.0]

    class _Wrapped:
        oracle = _InnerOracle()

    # Ensure onnxruntime is NOT touched when the oracle executes outputs natively.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    outs = _run_parity_outputs(
        _tiny_relu_model(),
        {"x": np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)},
        oracle=_Wrapped(),
    )
    assert called == ["inner"]
    assert outs is not None
    np.testing.assert_array_equal(outs[0], np.array([[2.0, 4.0, 6.0, 8.0]], dtype=np.float32))


def test_run_ort_outputs_returns_none_when_oracle_run_outputs_raises() -> None:
    class _FailingOracle:
        def run_outputs(self, model: Any, input_feed: Any) -> list[np.ndarray]:
            raise RuntimeError("TPU missing")

    assert (
        _run_parity_outputs(
            _tiny_relu_model(),
            {"x": np.ones((1, 4), dtype=np.float32)},
            oracle=_FailingOracle(),
        )
        is None
    )


def test_jax_xla_oracle_run_outputs_uses_target_device_and_raises_without_tpu() -> None:
    class _FakeArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)
            self.ready = False

        def block_until_ready(self) -> None:
            self.ready = True

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype) if dtype is not None else self._arr

    class _FakeJax:
        def __init__(self, has_tpu: bool) -> None:
            self._has_tpu = has_tpu
            self.puts: list[Any] = []

        def devices(self, backend: str) -> list[str]:
            if backend == "tpu" and self._has_tpu:
                return ["TPU_0"]
            raise RuntimeError(f"No {backend} devices")

        def device_put(self, arr: Any, device: Any = None) -> _FakeArray:
            self.puts.append(device)
            return _FakeArray(np.asarray(arr))

        def jit(self, fn: Any) -> Any:
            return fn

    class _FakeConv:
        @staticmethod
        def convert(_proto: Any) -> Any:
            return lambda x: _FakeArray(np.maximum(np.asarray(x), 0.0))

    oracle_ok = JaxXlaOracle(
        backend="tpu",
        jax_module=_FakeJax(has_tpu=True),
        converter_module=_FakeConv(),
    )
    outs = oracle_ok.run_outputs(
        _tiny_relu_model(),
        {"x": np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)},
    )
    assert len(outs) == 1
    np.testing.assert_array_equal(outs[0], np.array([[0.0, 2.0, 0.0, 4.0]], dtype=np.float32))
    assert oracle_ok._jax_module.puts == ["TPU_0"]

    oracle_missing = JaxXlaOracle(
        backend="tpu",
        jax_module=_FakeJax(has_tpu=False),
        converter_module=_FakeConv(),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        oracle_missing.run_outputs(
            _tiny_relu_model(),
            {"x": np.ones((1, 4), dtype=np.float32)},
        )


def test_probe_ep_capabilities_xla_without_and_with_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ep_probe_cache()
    monkeypatch.setitem(sys.modules, "jax", None)
    monkeypatch.setitem(sys.modules, "jax.numpy", None)
    res_no_jax = probe_ep_capabilities("JaxXlaExecutionProvider", use_cache=False)
    assert not res_no_jax.active
    assert res_no_jax.supported_precision_candidates == ()

    class _FakeJnpArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)

        def block_until_ready(self) -> None:
            return None

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype) if dtype is not None else self._arr

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float16 = np.float16
    fake_jnp.bfloat16 = "bfloat16"
    fake_jnp.ones = lambda shape, dtype=None: _FakeJnpArray(np.ones(shape, dtype=np.float32))
    fake_jnp.eye = lambda n, dtype=None: _FakeJnpArray(np.eye(n, dtype=np.float32))

    def _fake_matmul(a: Any, b: Any) -> _FakeJnpArray:
        return _FakeJnpArray(np.matmul(np.asarray(a), np.asarray(b)))

    fake_jnp.matmul = _fake_matmul

    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp
    fake_jax.devices = lambda backend: ["TPU_0"] if backend == "tpu" else []
    fake_jax.device_put = lambda x, device=None: x
    fake_jax.jit = lambda fn: fn

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    res_tpu = probe_ep_capabilities("JaxXlaExecutionProvider", use_cache=False)
    assert res_tpu.active
    assert res_tpu.supports_bf16
    assert res_tpu.supports_fp16
    assert not res_tpu.supports_int8_dynamic
    assert not res_tpu.supports_int8_static_qdq
    assert res_tpu.supported_precision_candidates == ("fp16", "bf16")


def test_probe_ep_capabilities_xla_no_tpu_device_returns_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ep_probe_cache()
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp

    def _no_tpu(backend: str) -> list[Any]:
        raise RuntimeError("No TPU")

    fake_jax.devices = _no_tpu
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    res = probe_ep_capabilities("JaxXlaExecutionProvider", use_cache=False)
    assert not res.active


def test_stage2_unwrap_inner_oracle_handles_nested_wrappers() -> None:
    sentinel = object()

    class _W1:
        _oracle = sentinel

    class _W2:
        oracle = _W1()

    assert stage2_mod._unwrap_inner_oracle(_W2()) is sentinel


def test_portable_export_includes_bf16_for_tpu_backend() -> None:
    import json
    import torch
    import torch.nn as nn
    from markat.ponnx import export_ponnx
    from markat.ponnx.schema import CHOICE_SITE_OP

    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8)).eval()
    x = torch.randn(2, 16)
    pm, _ = export_ponnx(mod, (x,), portable=True, calibration_data=[(x,)])
    precs: set[str] = set()
    for node in pm.graph.node:
        if node.op_type == CHOICE_SITE_OP:
            meta_attr = next((a for a in node.attribute if a.name == "candidate_meta_json"), None)
            if meta_attr is not None:
                for raw in meta_attr.strings:
                    p = json.loads(raw.decode("utf-8")).get("precision")
                    if p:
                        precs.add(str(p))
    assert {"fp16", "bf16", "int8_dynamic", "int8_static_qdq"}.issubset(precs)
