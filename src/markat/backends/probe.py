# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Live Execution Provider (EP) capability micro-probe (cached, no latency priors)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np

if TYPE_CHECKING:
    import onnx

_PROBE_CACHE: dict[tuple[Any, ...], EpProbeResult] = {}
_OPENVINO_WIN_LIBS_REGISTERED_FN: Any = None


def _provider_entry_name(entry: str | tuple[str, dict[str, Any]]) -> str:
    return entry[0] if isinstance(entry, tuple) else entry


def maybe_add_openvino_win_libs(
    providers: Sequence[str | tuple[str, dict[str, Any]]],
) -> None:
    """Register OpenVINO Windows runtime libraries when OpenVINO EP is requested."""
    global _OPENVINO_WIN_LIBS_REGISTERED_FN
    if sys.platform != "win32":
        return
    if not any(_provider_entry_name(entry) == "OpenVINOExecutionProvider" for entry in providers):
        return
    try:
        from onnxruntime.tools import add_openvino_win_libs as ov_libs

        fn = ov_libs.add_openvino_libs_to_path
        if _OPENVINO_WIN_LIBS_REGISTERED_FN is fn:
            return
        fn()
        _OPENVINO_WIN_LIBS_REGISTERED_FN = fn
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        warnings.warn(
            "Failed to register OpenVINO Windows runtime libraries via "
            f"onnxruntime.tools.add_openvino_win_libs ({type(exc).__name__}: {exc})",
            RuntimeWarning,
            stacklevel=2,
        )


@dataclass(frozen=True)
class EpProbeResult:
    """Measured runtime support flags for a single ONNX Runtime or JAX Execution Provider."""

    ep_name: str
    active: bool
    supports_fp16: bool = False
    supports_bf16: bool = False
    supports_int8_dynamic: bool = False
    supports_int8_static_qdq: bool = False
    supports_conv_fp16: bool = False
    supports_int8_per_channel: bool = False
    supports_int8_asymmetric_qdq: bool = False
    diagnostics: tuple[str, ...] = ()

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


def _make_probe_model(graph: onnx.GraphProto, *, opset_version: int = 18) -> onnx.ModelProto:
    from onnx import helper

    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", int(opset_version))],
    )


def _run_probe_checked(
    model: onnx.ModelProto,
    feed: dict[str, np.ndarray],
    ep_name: str,
    provider_options: dict[str, Any] | None,
) -> tuple[bool, str | None]:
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
    tmpdir: str | None = None
    sess: Any = None
    try:
        providers: list[Any] = (
            [(ep_name, dict(provider_options))] if provider_options else [ep_name]
        )
        tmpdir = tempfile.mkdtemp(prefix="markat_ep_probe_")
        sess_opts = ort.SessionOptions()
        sess_opts.enable_profiling = True
        sess_opts.profile_file_prefix = str(Path(tmpdir) / "ep_probe")
        if ep_name != "CPUExecutionProvider" and hasattr(sess_opts, "add_session_config_entry"):
            sess_opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        sess = ort.InferenceSession(
            model.SerializeToString(),
            sess_options=sess_opts,
            providers=providers,
        )
        active_providers = list(sess.get_providers())
        if not active_providers or active_providers[0] != ep_name:
            return (
                False,
                f"provider {ep_name!r} is not primary active provider in {active_providers!r}",
            )
        outputs = sess.run(None, feed)
        profile_path = sess.end_profiling()
        with open(profile_path, encoding="utf-8") as fh:
            events = json.load(fh)
        node_events = [ev for ev in events if isinstance(ev, dict) and ev.get("cat") == "Node"]
        if not node_events:
            return False, f"no node execution events recorded for {ep_name!r}"
        executed_providers = {
            str(ev.get("args", {}).get("provider", "")) for ev in node_events
        }
        if executed_providers != {ep_name}:
            return (
                False,
                f"EP fallback or mismatch on {ep_name!r}: executed on {sorted(executed_providers)!r}",
            )
        if not outputs or not all(np.isfinite(np.asarray(y, dtype=np.float32)).all() for y in outputs):
            return False, "probe produced empty or non-finite output"
        return True, None
    except (RuntimeError, ValueError, TypeError, OSError, *ort_errors) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        sess = None
        gc.collect()
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _run_probe(
    model: onnx.ModelProto,
    feed: dict[str, np.ndarray],
    ep_name: str,
    provider_options: dict[str, Any] | None,
) -> bool:
    ok, _ = _run_probe_checked(model, feed, ep_name, provider_options)
    return ok


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 >> 16) & 0xFFFF).astype(np.uint16).tobytes()


def _probe_matmul_float(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    elem_type: int,
    np_dtype: np.dtype[Any],
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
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
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a},
        ep_name,
        provider_options,
    )


def _probe_matmul_bf16(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
    """Probe BF16 MatMul without gating on ``hasattr(np, 'bfloat16')``."""
    from onnx import TensorProto, helper

    ml_dtypes_mod: Any = None
    try:
        import ml_dtypes as _ml_dtypes

        ml_dtypes_mod = _ml_dtypes
    except ImportError:
        ml_dtypes_mod = None

    b_f32 = np.eye(4, dtype=np.float32)
    b_tensor = helper.make_tensor(
        "b",
        TensorProto.BFLOAT16,
        [4, 4],
        _f32_to_bf16_bytes(b_f32),
        raw=True,
    )
    if ml_dtypes_mod is not None and hasattr(ml_dtypes_mod, "bfloat16"):
        a_bf16 = np.ones((1, 4), dtype=ml_dtypes_mod.bfloat16)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], ["y"])],
            "probe_matmul_bf16",
            [helper.make_tensor_value_info("a", TensorProto.BFLOAT16, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 4])],
            [b_tensor],
        )
        return _run_probe_checked(
            _make_probe_model(graph, opset_version=opset_version),
            {"a": a_bf16},
            ep_name,
            provider_options,
        )

    a_f32 = np.ones((1, 4), dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["a"], ["a_bf16"], to=TensorProto.BFLOAT16),
            helper.make_node("MatMul", ["a_bf16", "b"], ["y_bf16"]),
            helper.make_node("Cast", ["y_bf16"], ["y"], to=TensorProto.FLOAT),
        ],
        "probe_matmul_bf16_cast",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [b_tensor],
    )
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a_f32},
        ep_name,
        provider_options,
    )


def _probe_conv_float(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    elem_type: int,
    np_dtype: np.dtype[Any],
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
    from onnx import helper, numpy_helper

    x = np.ones((1, 2, 4, 4), dtype=np_dtype)
    w = np.ones((2, 2, 1, 1), dtype=np_dtype)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "probe_conv",
        [helper.make_tensor_value_info("x", elem_type, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", elem_type, [1, 2, 4, 4])],
        [numpy_helper.from_array(w, "w")],
    )
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"x": x},
        ep_name,
        provider_options,
    )


def _probe_int8_dynamic(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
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
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a},
        ep_name,
        provider_options,
    )


def _probe_int8_static_qdq(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
    """Verify static symmetric QDQ-graph executability on ``ep_name`` without CPU fallback.

    This checks that the EP accepts and executes the QDQ graph with zero CPU fallback;
    it does not assert native INT8 kernel lowering inside the EP's compiler/backend.
    """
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
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a},
        ep_name,
        provider_options,
    )


def _probe_int8_per_channel(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
    """Verify per-channel static QDQ-graph executability on ``ep_name`` without CPU fallback.

    This checks that the EP accepts and executes the per-channel QDQ graph with zero
    CPU fallback; it does not assert native INT8 kernel lowering inside the EP.
    """
    from onnx import TensorProto, helper, numpy_helper

    a = np.ones((1, 4), dtype=np.float32)
    w_q = np.eye(4, dtype=np.int8)
    a_s = np.array(0.1, dtype=np.float32)
    a_zp = np.array(0, dtype=np.int8)
    w_s = np.array([0.1, 0.2, 0.1, 0.2], dtype=np.float32)
    w_zp = np.zeros((4,), dtype=np.int8)
    nodes = [
        helper.make_node("QuantizeLinear", ["a", "a_s", "a_zp"], ["a_q"]),
        helper.make_node("DequantizeLinear", ["a_q", "a_s", "a_zp"], ["a_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["w_dq"], axis=1),
        helper.make_node("MatMul", ["a_dq", "w_dq"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_int8_per_channel",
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
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a},
        ep_name,
        provider_options,
    )


def _probe_int8_asymmetric_qdq(
    ep_name: str,
    provider_options: dict[str, Any] | None,
    *,
    opset_version: int = 18,
) -> tuple[bool, str | None]:
    """Verify static asymmetric uint8 QDQ-graph executability on ``ep_name`` without CPU fallback.

    This checks that the EP accepts and executes the asymmetric QDQ graph with zero
    CPU fallback; it does not assert native INT8 kernel lowering inside the EP.
    """
    from onnx import TensorProto, helper, numpy_helper

    a = np.ones((1, 4), dtype=np.float32)
    w_q = np.eye(4, dtype=np.uint8) + np.uint8(128)
    a_s = np.array(0.1, dtype=np.float32)
    a_zp = np.array(128, dtype=np.uint8)
    w_s = np.array(0.1, dtype=np.float32)
    w_zp = np.array(128, dtype=np.uint8)
    nodes = [
        helper.make_node("QuantizeLinear", ["a", "a_s", "a_zp"], ["a_q"]),
        helper.make_node("DequantizeLinear", ["a_q", "a_s", "a_zp"], ["a_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["w_dq"]),
        helper.make_node("MatMul", ["a_dq", "w_dq"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "probe_int8_asymmetric_qdq",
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
    return _run_probe_checked(
        _make_probe_model(graph, opset_version=opset_version),
        {"a": a},
        ep_name,
        provider_options,
    )


def _probe_jax_tpu(ep_name: str) -> EpProbeResult:
    """Probe real JAX TPU device capabilities with ``jax.jit`` without CPU emulation."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        return EpProbeResult(
            ep_name=ep_name,
            active=False,
            diagnostics=(f"jax unavailable: {exc}",),
        )

    try:
        devices = jax.devices("tpu")
    except RuntimeError as exc:
        return EpProbeResult(
            ep_name=ep_name,
            active=False,
            diagnostics=(f"tpu device query failed: {exc}",),
        )
    if not devices:
        return EpProbeResult(
            ep_name=ep_name,
            active=False,
            diagnostics=("no TPU devices reported by jax.devices('tpu')",),
        )

    dev = devices[0]
    diagnostics: list[str] = []
    jit_matmul = jax.jit(lambda x, y: jnp.matmul(x, y))

    def _check_dtype(dtype: Any, label: str) -> bool:
        try:
            a = jax.device_put(jnp.ones((4, 4), dtype=dtype), device=dev)
            b = jax.device_put(jnp.eye(4, dtype=dtype), device=dev)
            out = jit_matmul(a, b)
            out.block_until_ready()
            ok = bool(np.isfinite(np.asarray(out, dtype=np.float32)).all())
            if not ok:
                diagnostics.append(f"jax_tpu {label}: non-finite output")
            return ok
        except (RuntimeError, ValueError, TypeError) as exc:
            diagnostics.append(f"jax_tpu {label}: {type(exc).__name__}: {exc}")
            return False

    return EpProbeResult(
        ep_name=ep_name,
        active=True,
        supports_fp16=_check_dtype(jnp.float16, "fp16"),
        supports_bf16=_check_dtype(jnp.bfloat16, "bf16"),
        supports_int8_dynamic=False,
        supports_int8_static_qdq=False,
        diagnostics=tuple(diagnostics),
    )


def probe_ep_capabilities(
    ep_name: str = "CPUExecutionProvider",
    *,
    provider_options: dict[str, Any] | None = None,
    opset_version: int = 18,
    use_cache: bool = True,
) -> EpProbeResult:
    """Probe which candidate precision families execute cleanly on ``ep_name``."""
    if isinstance(opset_version, bool) or not isinstance(opset_version, int) or opset_version < 7:
        raise ValueError(f"opset_version must be an int >= 7, got {opset_version!r}")

    opts_key = tuple(sorted((str(k), str(v)) for k, v in (provider_options or {}).items()))
    platform_key = f"{sys.platform}:{platform.machine()}"

    if ep_name == "JaxXlaExecutionProvider":
        jax_mod = sys.modules.get("jax")
        if jax_mod is None:
            try:
                import jax as jax_mod
            except ImportError:
                jax_mod = None
        jax_ver = (
            getattr(jax_mod, "__version__", "unavailable")
            if jax_mod is not None
            else "unavailable"
        )
        cache_key: tuple[Any, ...] = (ep_name, opts_key, opset_version, jax_ver, platform_key)
        if use_cache and cache_key in _PROBE_CACHE:
            return _PROBE_CACHE[cache_key]
        result = _probe_jax_tpu(ep_name)
        if use_cache and result.active:
            real_jax_ver = getattr(sys.modules.get("jax"), "__version__", jax_ver)
            _PROBE_CACHE[(ep_name, opts_key, opset_version, real_jax_ver, platform_key)] = result
        return result

    from onnx import TensorProto
    import onnxruntime as ort

    ort_version = getattr(ort, "__version__", "unknown")
    cache_key = (ep_name, opts_key, opset_version, ort_version, platform_key)
    if use_cache and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    if ep_name == "OpenVINOExecutionProvider":
        maybe_add_openvino_win_libs([ep_name])

    if ep_name not in ort.get_available_providers():
        return EpProbeResult(
            ep_name=ep_name,
            active=False,
            diagnostics=(f"provider {ep_name!r} not in ort.get_available_providers()",),
        )

    fp32_ok, fp32_err = _probe_matmul_float(
        ep_name,
        provider_options,
        TensorProto.FLOAT,
        np.dtype(np.float32),
        opset_version=opset_version,
    )
    if not fp32_ok:
        diag = f"fp32_matmul: {fp32_err}" if fp32_err else "fp32_matmul: failed"
        return EpProbeResult(
            ep_name=ep_name,
            active=False,
            diagnostics=(diag,),
        )

    diagnostics: list[str] = []

    def _collect(label: str, probe_outcome: tuple[bool, str | None]) -> bool:
        ok, err = probe_outcome
        if not ok and err:
            diagnostics.append(f"{label}: {err}")
        return ok

    fp16 = _collect(
        "fp16_matmul",
        _probe_matmul_float(
            ep_name, provider_options, TensorProto.FLOAT16, np.dtype(np.float16), opset_version=opset_version
        ),
    )
    bf16 = _collect(
        "bf16_matmul",
        _probe_matmul_bf16(ep_name, provider_options, opset_version=opset_version),
    )
    conv_fp16 = _collect(
        "fp16_conv",
        _probe_conv_float(
            ep_name, provider_options, TensorProto.FLOAT16, np.dtype(np.float16), opset_version=opset_version
        ),
    )
    int8_dyn = _collect(
        "int8_dynamic",
        _probe_int8_dynamic(ep_name, provider_options, opset_version=opset_version),
    )
    int8_static = _collect(
        "int8_static_qdq",
        _probe_int8_static_qdq(ep_name, provider_options, opset_version=opset_version),
    )
    int8_per_ch = _collect(
        "int8_per_channel",
        _probe_int8_per_channel(ep_name, provider_options, opset_version=opset_version),
    )
    int8_asym = _collect(
        "int8_asymmetric_qdq",
        _probe_int8_asymmetric_qdq(ep_name, provider_options, opset_version=opset_version),
    )

    result = EpProbeResult(
        ep_name=ep_name,
        active=True,
        supports_fp16=fp16,
        supports_bf16=bf16,
        supports_int8_dynamic=int8_dyn,
        supports_int8_static_qdq=int8_static,
        supports_conv_fp16=conv_fp16,
        supports_int8_per_channel=int8_per_ch,
        supports_int8_asymmetric_qdq=int8_asym,
        diagnostics=tuple(diagnostics),
    )
    if use_cache:
        _PROBE_CACHE[cache_key] = result
    return result
