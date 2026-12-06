"""Probe MLAS QLinearConv numeric quality on this host.

ORT's MLAS kernel for QLinearConv selects its integer SIMD dispatch from the
host CPU. The exported artifact is bit-identical either way (structure and
artifact-bytes are asserted separately); only the kernel's numeric error
differs. Measured on this repo's CI matrix with the identical artifact and
ORT 1.32.0: ~29-33 dB SQNR on VNNI-class dispatch, ~12.6 dB on hosts without
it. CPU-flag detection (numpy __cpu_features__, /proc/cpuinfo) proved
unreliable across platforms and numpy versions, so the probe measures the
kernel directly instead of inferring from CPU advertising.

The probe is a self-contained QLinearConv graph with fixed seeded weights,
independent of markat, so a markat regression can never mask the probe.
"""

from __future__ import annotations

import functools

_HIGH_QUALITY_SQNR_DB = 22.0
"""Classification threshold between dispatch classes.

Drift-class hosts measure ~12.6 dB on the probe and VNNI-class hosts
~29 dB or more (matching the parity floors below), so 22 dB separates the
classes with margin on both sides.
"""


def _probe_sqnr_db() -> float:
    """SQNR of a fixed chained-QLinearConv graph against its exact reference.

    Three back-to-back QLinearConv nodes with int8 outputs mirror the fused
    conv chains the exporter emits; single-node probes do not separate the
    dispatch classes as cleanly.
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    rng = np.random.default_rng(1234)
    oc, ic, k, hw = 64, 64, 3, 12
    depth = 3
    w_int8 = rng.integers(-100, 100, size=(depth, oc, ic, k, k)).astype(np.int8)
    x_int8 = rng.integers(-110, 110, size=(1, ic, hw, hw)).astype(np.int8)
    sx, sw = 0.02, 0.01
    biases_f = (rng.standard_normal((depth, oc)) * 0.1).astype(np.float32)

    # Exact float reference for the chain (each stage: conv + dequant-bias).
    x_f = torch.from_numpy(x_int8.astype(np.float32)) * sx
    stage_int8: list[np.ndarray] = []
    reference: np.ndarray | None = None
    sy_scales: list[float] = []
    for d in range(depth):
        w_f = torch.from_numpy(w_int8[d].astype(np.float32)) * sw
        stage = torch.nn.functional.conv2d(
            x_f, w_f, torch.from_numpy(biases_f[d]), padding=1
        ).numpy()
        # Per-stage output scale from observed activations, exactly like the
        # exporter: deriving it from the input scales saturates int8.
        sy = float(np.abs(stage).max()) / 126.0
        sy_scales.append(sy)
        stage_int8.append(np.rint(stage / sy).clip(-127, 127).astype(np.int8))
        reference = stage
        x_f = torch.from_numpy(stage_int8[d].astype(np.float32)) * sy
    assert reference is not None

    zeros = np.array(0, np.int8), np.array(0, np.int8), np.array(0, np.int8)
    initializers = [
        onnx.helper.make_tensor("xs", onnx.TensorProto.FLOAT, [], [np.float32(sx)]),
        onnx.helper.make_tensor("xz", onnx.TensorProto.INT8, [], [zeros[0]]),
        onnx.helper.make_tensor("wz", onnx.TensorProto.INT8, [], [zeros[1]]),
        onnx.helper.make_tensor("yz", onnx.TensorProto.INT8, [], [zeros[2]]),
    ]
    nodes = []
    for d in range(depth):
        out = "y" if d == depth - 1 else f"h{d}"
        # Stage d consumes the previous stage's int8 output, so its input
        # scale (and bias/requant scale factors) use that stage's ys.
        in_scale = sx if d == 0 else sy_scales[d - 1]
        nodes.append(
            onnx.helper.make_node(
                "QLinearConv",
                ["x" if d == 0 else f"h{d - 1}", "xs" if d == 0 else f"ys{d - 1}", "xz", f"w{d}", f"ws{d}", "wz", f"ys{d}", "yz", f"b{d}"],
                [out],
                pads=[1, 1, 1, 1],
            )
        )
        initializers.extend(
            [
                onnx.helper.make_tensor(f"w{d}", onnx.TensorProto.INT8, list(w_int8[d].shape), w_int8[d].flatten()),
                onnx.helper.make_tensor(f"ws{d}", onnx.TensorProto.FLOAT, [], [np.float32(sw)]),
                onnx.helper.make_tensor(f"ys{d}", onnx.TensorProto.FLOAT, [], [np.float32(sy_scales[d])]),
                onnx.helper.make_tensor(f"b{d}", onnx.TensorProto.INT32, [oc], np.round(biases_f[d] / (in_scale * sw)).astype(np.int32).flatten()),
            ]
        )
    graph = onnx.helper.make_graph(
        nodes,
        "mlas_probe",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.INT8, list(x_int8.shape))],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.INT8, list(x_int8.shape[:2] + (hw, hw)))],
        initializers,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 10
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    actual = session.run(["y"], {"x": x_int8})[0].astype(np.float32) * sy_scales[-1]

    noise = actual - reference
    signal = float(np.mean(reference**2))
    return 10.0 * np.log10(signal / max(float(np.mean(noise**2)), 1e-30))


@functools.lru_cache(maxsize=1)
def _mlas_quality_class() -> str:
    """Either "high" (strict floors apply) or "drift" (relaxed floors)."""
    return "high" if _probe_sqnr_db() > _HIGH_QUALITY_SQNR_DB else "drift"


def ort_sqnr_floor(strict: float, relaxed: float) -> float:
    """INT8 ORT-parity SQNR floor, qualified by measured kernel quality.

    ``strict`` applies on high-accuracy dispatch so a real export regression
    fails there; ``relaxed`` pins the drift-class floor, which still catches
    a broken graph (garbage output measures near 0 dB on every host).
    """
    return strict if _mlas_quality_class() == "high" else relaxed


def ort_cosine_floor(strict: float, relaxed: float) -> float:
    """INT8 ORT-parity cosine floor, qualified like :func:`ort_sqnr_floor`."""
    return strict if _mlas_quality_class() == "high" else relaxed
