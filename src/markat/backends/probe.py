# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Live 1-op Execution Provider (EP) capability micro-probe (cached, no latency priors)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import onnx

_PROBE_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], EpProbeResult] = {}


@dataclass(frozen=True)
class EpProbeResult:
    """Measured runtime support flags for a single ONNX Runtime Execution Provider."""

    ep_name: str
    active: bool
    supports_fp16: bool = False
    supports_bf16: bool = False
    supports_int8_dynamic: bool = False
    supports_int8_static_qdq: bool = False

    @property
    def supported_precision_candidates(self) -> tuple[str, ...]:
        """Return ``export_ponnx()`` precision candidates verified executable on this EP."""
        out: list[str] = []
        if self.supports_fp16:
            out.append("fp16")
        if self.supports_bf16:
            out.append("bf16")
        if self.supports_int8_dynamic:
            out.append("int8_dynamic")
        if self.supports_int8_static_qdq:
            out.append("int8_static_qdq")
        return tuple(out)


def clear_ep_probe_cache() -> None:
    """Clear cached EP capability probe results."""
    _PROBE_CACHE.clear()


def _make_probe_model(graph: onnx.GraphProto) -> onnx.ModelProto:
    from onnx import helper

    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )


def _run_probe(
    model: onnx.ModelProto,
    feed: dict[str, np.ndarray],
    ep_name: str,
    provider_options: dict[str, Any] | None,
) -> bool:
    import onnxruntime as ort

    ort_errors = tuple(
        exc
        for name in (
            "Fail",
            "InvalidGraph",
            "InvalidArgument",
            "NotImplemented",
            "RuntimeException",
            "NoSuchFile",
        )
        if isinstance((exc := getattr(ort.capi.onnxruntime_pybind11_state, name, None)), type)
    )
    try:
        providers: list[Any] = (
            [(ep_name, dict(provider_options))] if provider_options else [ep_name]
        )
        sess = ort.InferenceSession(model.SerializeToString(), providers=providers)
        if ep_name not in sess.get_providers():
            return False
        outputs = sess.run(None, feed)
        return bool(outputs) and all(np.isfinite(np.asarray(y, dtype=np.float32)).all() for y in outputs)
    except (RuntimeError, ValueError, TypeError, *ort_errors):
        return False


def _probe_matmul_float(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    elem_type: int,
    np_dtype: np.dtype,
) -> bool:
    from onnx import helper, numpy_helper

    a = np.ones((1, 4), dtype=np_dtype)
    b = np.eye(4, dtype=np_dtype)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["y"])],
        "probe_matmul",
        [helper.make_tensor_value_info("a", elem_type, [1, 4])],
        [helper.make_tensor_value_info("y", elem_type, [1, 4])],
        [numpy_helper.from_array(b, "b")],
    )
    return _run_probe(_make_probe_model(graph), {"a": a}, ep_name, provider_options)


def _probe_int8_dynamic(
    ep_name: str,
    provider_options: dict[str, Any] | None,
) -> bool:
    from onnx import TensorProto, helper, numpy_helper

    a = np.ones((1, 4), dtype=np.float32)
    w_q = np.eye(4, dtype=np.int8)
    w_zp = np.array(0, dtype=np.int8)
    w_scale = np.array(1.0, dtype=np.float32)
    nodes = [
        helper.make_node("DynamicQuantizeLinear", ["a"], ["a_q", "a_s", "a_zp"]),
        helper.make_node("MatMulInteger", ["a_q", "w_q", "a_zp", "w_zp"], ["y_i32"]),
        helper.make_node("Cast", ["y_i32"], ["y_f32"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["a_s", "w_s"], ["s_tot"]),
        helper.make_node("Mul", ["y_f32", "s_tot"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_int8_dynamic",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(w_zp, "w_zp"),
            numpy_helper.from_array(w_scale, "w_s"),
        ],
    )
    return _run_probe(_make_probe_model(graph), {"a": a}, ep_name, provider_options)


def _probe_int8_static_qdq(
    ep_name: str,
    provider_options: dict[str, Any] | None,
) -> bool:
    from onnx import TensorProto, helper, numpy_helper

    a = np.ones((1, 4), dtype=np.float32)
    w_q = np.eye(4, dtype=np.int8)
    a_s = np.array(0.1, dtype=np.float32)
    a_zp = np.array(0, dtype=np.int8)
    w_s = np.array(0.1, dtype=np.float32)
    w_zp = np.array(0, dtype=np.int8)
    nodes = [
        helper.make_node("QuantizeLinear", ["a", "a_s", "a_zp"], ["a_q"]),
        helper.make_node("DequantizeLinear", ["a_q", "a_s", "a_zp"], ["a_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["w_dq"]),
        helper.make_node("MatMul", ["a_dq", "w_dq"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_int8_static_qdq",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(a_s, "a_s"),
            numpy_helper.from_array(a_zp, "a_zp"),
            numpy_helper.from_array(w_s, "w_s"),
            numpy_helper.from_array(w_zp, "w_zp"),
        ],
    )
    return _run_probe(_make_probe_model(graph), {"a": a}, ep_name, provider_options)


def _probe_jax_tpu(ep_name: str) -> EpProbeResult:
    """Probe real JAX TPU device capabilities without CPU emulation."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        return EpProbeResult(ep_name=ep_name, active=False)

    try:
        devices = jax.devices("tpu")
    except RuntimeError:
        return EpProbeResult(ep_name=ep_name, active=False)
    if not devices:
        return EpProbeResult(ep_name=ep_name, active=False)

    dev = devices[0]

    def _check_dtype(dtype: Any) -> bool:
        try:
            a = jax.device_put(jnp.ones((4, 4), dtype=dtype), device=dev)
            b = jax.device_put(jnp.eye(4, dtype=dtype), device=dev)
            out = jnp.matmul(a, b)
            out.block_until_ready()
            return bool(np.isfinite(np.asarray(out, dtype=np.float32)).all())
        except (RuntimeError, ValueError, TypeError):
            return False

    return EpProbeResult(
        ep_name=ep_name,
        active=True,
        supports_fp16=_check_dtype(jnp.float16),
        supports_bf16=_check_dtype(jnp.bfloat16),
        supports_int8_dynamic=False,
        supports_int8_static_qdq=False,
    )


def probe_ep_capabilities(
    ep_name: str = "CPUExecutionProvider",
    *,
    provider_options: dict[str, Any] | None = None,
    use_cache: bool = True,
) -> EpProbeResult:
    """Probe which candidate precision families execute cleanly on ``ep_name``."""
    opts_key = tuple(sorted((str(k), str(v)) for k, v in (provider_options or {}).items()))
    cache_key = (ep_name, opts_key)
    if use_cache and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    if ep_name in ("XlaExecutionProvider", "JaxXlaExecutionProvider"):
        result = _probe_jax_tpu(ep_name)
        if use_cache:
            _PROBE_CACHE[cache_key] = result
        return result

    from onnx import TensorProto
    import onnxruntime as ort

    if ep_name == "OpenVINOExecutionProvider":
        from markat.benchmark.oracle import _maybe_add_openvino_win_libs

        _maybe_add_openvino_win_libs([ep_name])

    if ep_name not in ort.get_available_providers():
        result = EpProbeResult(ep_name=ep_name, active=False)
        if use_cache:
            _PROBE_CACHE[cache_key] = result
        return result

    fp16 = _probe_matmul_float(ep_name, provider_options, TensorProto.FLOAT16, np.dtype(np.float16))
    bf16 = False
    if hasattr(np, "bfloat16"):
        bf16 = _probe_matmul_float(ep_name, provider_options, TensorProto.BFLOAT16, np.dtype("bfloat16"))
    int8_dyn = _probe_int8_dynamic(ep_name, provider_options)
    int8_static = _probe_int8_static_qdq(ep_name, provider_options)

    result = EpProbeResult(
        ep_name=ep_name,
        active=True,
        supports_fp16=fp16,
        supports_bf16=bf16,
        supports_int8_dynamic=int8_dyn,
        supports_int8_static_qdq=int8_static,
    )
    if use_cache:
        _PROBE_CACHE[cache_key] = result
    return result
