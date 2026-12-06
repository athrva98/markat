"""Probe MLAS U8S8 QLinearConv dispatch class and output-grid saturation for CI diagnostics.

ONNX Runtime's ``QDQS8ToU8Transformer`` lowers signed ``INT8 (zp=0)`` activation
Q/DQ pairs to ``UINT8 (zp=128)`` on x86-64 so fused ``QLinearConv``/``QGemm``
nodes run ``U8S8`` kernels. On VNNI-capable hosts ``vpdpbusd`` accumulates
directly into ``int32``; on AVX2-only hosts without VNNI (e.g. AMD Zen 3), MLAS
uses ``vpmaddubsw``, which saturates ``int16`` pairwise sums whenever unguarded
same-sign weight pairs exceed ``128``.

Markat's QDQ weight quantizer prevents that saturation in exported artifacts so
all hosts clear the same strict parity floors. The unguarded ``U8S8`` probe
below remains purely as a diagnostic classifier in :func:`describe_host` so any
future failure log immediately records which MLAS kernel path ran on the host.
"""

from __future__ import annotations

import functools
from typing import Any

_HIGH_QUALITY_SQNR_DB = 25.0


def _probe_sqnr_db() -> float:
    """SQNR of an unguarded U8S8 QLinearConv (u in [180, 255], w in {-127, +127}).

    On 32-bit VNNI/NEON accumulation this measures ~40+ dB (requantization noise
    only); on x86 AVX2 ``vpmaddubsw`` without VNNI, same-sign ``127 + 127 = 254``
    weight pairs saturate ``int16`` on every pair and collapse below 15 dB.
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    rng = np.random.default_rng(1234)
    ic, oc, hw = 64, 32, 8
    # Unguarded +-127 weights arranged in same-sign pairs so vpmaddubsw saturates
    # while exact int32 accumulation stays within quantization-rounding noise.
    pair_signs = rng.choice(np.array([-127, 127], dtype=np.int8), size=(oc, ic // 2, 3, 3))
    w_int8 = np.repeat(pair_signs, 2, axis=1)
    # Post-ReLU-like unsigned bytes u in [180, 255] with zero_point = 128.
    x_u8 = rng.integers(180, 256, size=(1, ic, hw, hw), dtype=np.uint8)
    sx, sw = np.float32(0.02), np.float32(0.01)

    x_f = (torch.from_numpy(x_u8.astype(np.float32)) - 128.0) * float(sx)
    w_f = torch.from_numpy(w_int8.astype(np.float32)) * float(sw)
    reference = torch.nn.functional.conv2d(x_f, w_f, padding=1).numpy()
    sy = np.float32(float(np.abs(reference).max()) / 126.0)

    initializers = [
        onnx.helper.make_tensor("xs", onnx.TensorProto.FLOAT, [], [sx]),
        onnx.helper.make_tensor("xz", onnx.TensorProto.UINT8, [], [np.uint8(128)]),
        onnx.helper.make_tensor(
            "w", onnx.TensorProto.INT8, list(w_int8.shape), w_int8.flatten()
        ),
        onnx.helper.make_tensor("ws", onnx.TensorProto.FLOAT, [], [sw]),
        onnx.helper.make_tensor("wz", onnx.TensorProto.INT8, [], [np.int8(0)]),
        onnx.helper.make_tensor("ys", onnx.TensorProto.FLOAT, [], [sy]),
        onnx.helper.make_tensor("yz", onnx.TensorProto.UINT8, [], [np.uint8(128)]),
    ]
    node = onnx.helper.make_node(
        "QLinearConv",
        ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz"],
        ["y"],
        pads=[1, 1, 1, 1],
    )
    graph = onnx.helper.make_graph(
        [node],
        "mlas_u8s8_probe",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.UINT8, list(x_u8.shape))],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.UINT8, [1, oc, hw, hw])],
        initializers,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 10
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    y_u8 = session.run(["y"], {"x": x_u8})[0]
    actual = (y_u8.astype(np.float32) - 128.0) * float(sy)

    noise = actual - reference
    signal = float(np.mean(reference**2))
    return 10.0 * float(np.log10(signal / max(float(np.mean(noise**2)), 1e-30)))


@functools.lru_cache(maxsize=1)
def _mlas_quality_class() -> str:
    """Diagnostic host dispatch label: ``'vnni_int32'`` or ``'avx2_vpmaddubsw'``."""
    return "vnni_int32" if _probe_sqnr_db() > _HIGH_QUALITY_SQNR_DB else "avx2_vpmaddubsw"


def output_saturation_fraction(proto: Any, actual: Any) -> float:
    """Fraction of final-output values pinned at the quantizer's grid boundary."""
    import numpy as np
    import onnx

    graph_outputs = {o.name for o in proto.graph.output}
    initializers = {t.name: t for t in proto.graph.initializer}
    scale = None
    for node in reversed(proto.graph.node):
        if node.op_type == "DequantizeLinear" and node.output[0] in graph_outputs:
            tensor = initializers.get(node.input[1])
            if tensor is not None:
                scale = float(np.frombuffer(tensor.raw_data, dtype="<f4")[0])
            break
    if scale is None or scale <= 0:
        return 0.0
    values = np.abs(np.asarray(actual).reshape(-1).astype(np.float32))
    grid_max = 127.0 * scale
    return float(np.mean(values >= 0.999 * grid_max))


def describe_host() -> str:
    """One-line diagnostic evidence string for assert messages and CI logs."""
    try:
        import onnxruntime

        ort_version = onnxruntime.__version__
    except Exception:  # pragma: no cover - diagnostics only
        ort_version = "unknown"
    try:
        probe_value = f"{_probe_sqnr_db():.2f}"
    except Exception as exc:  # pragma: no cover - diagnostics only
        probe_value = f"error: {exc}"
    return (
        f"mlas_dispatch={_mlas_quality_class()} probe_sqnr_db={probe_value} "
        f"onnxruntime={ort_version}"
    )
