"""Tests for MKT-306 calibrated scene-cache QDQ compression on the hoisted bundle boundary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from onnx import helper

import markat
from markat.cli import _DemoMultiCamDiTPolicy
from markat.exporter.onnx_export import _apply_scene_cache_qdq, export_hoisted_bundle
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    SceneCacheQuantization,
    calibrate_scene_cache_quantization,
)

# Measured on the int8 bundle test below (seeded rollout 306, disjoint
# 16-batch calibration seed 999, evaluation inputs seed 777): 10-step rollout
# SQNR 49.93 dB through both torch-side fake quantization and ONNX Runtime.
# The 44 dB floor keeps a >5 dB margin under that measurement; the existing
# config budget it must also clear is QuantizationConfig.min_sqnr_db=26.0.
_ROLLOUT_SQNR_FLOOR_DB = 44.0

_ELEM_BYTES = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.FLOAT8E4M3FN: 1,
}


class _Scene(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kh = nn.Linear(4, 4)
        self.vh = nn.Linear(4, 4)

    def forward(self, scene: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kh(scene), self.vh(scene)


class _Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x) + kh + vh + t.unsqueeze(1)


class _ZeroScene(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x * 0.0,)


class _EmptyScene(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x[:, :0],)


def _rollout(scene: nn.Module | None = None) -> HoistedDiffusionRollout:
    torch.manual_seed(306)
    scene_mod = scene if scene is not None else _Scene()
    return HoistedDiffusionRollout(
        scene_encoder=fx.symbolic_trace(scene_mod.eval()),
        denoise_step=fx.symbolic_trace(_Step().eval()),
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=10,
    ).eval()


def _calibration_batches(count: int = 3) -> list[tuple[torch.Tensor]]:
    gen = torch.Generator().manual_seed(999)
    return [(torch.randn(2, 4, generator=gen),) for _ in range(count)]


def _expected_amax(
    rollout: HoistedDiffusionRollout, batches: list[tuple[torch.Tensor]]
) -> list[float]:
    amax: list[float] | None = None
    with torch.no_grad():
        for batch in batches:
            cache = rollout.encode_scene(*batch)
            if amax is None:
                amax = [0.0] * len(cache)
            for idx, tensor in enumerate(cache):
                if tensor.numel() > 0:
                    amax[idx] = max(amax[idx], float(tensor.abs().max()))
    assert amax is not None
    return amax


def _scene_cache_bytes(path: Path) -> int:
    proto = onnx.load(str(path))
    total = 0
    for output in proto.graph.output:
        tensor_type = output.type.tensor_type
        numel = 1
        for dim in tensor_type.shape.dim:
            numel *= dim.dim_value
        total += numel * _ELEM_BYTES[tensor_type.elem_type]
    return total


def _graph_elem_types(path: Path, *, outputs: bool) -> list[int]:
    proto = onnx.load(str(path))
    values = proto.graph.output if outputs else proto.graph.input
    return [value.type.tensor_type.elem_type for value in values]


def test_calibrate_int8_and_fp8_scales_match_observed_cache_ranges() -> None:
    rollout = _rollout()
    batches = _calibration_batches()
    amax = _expected_amax(rollout, batches)

    int8_q = calibrate_scene_cache_quantization(rollout, batches, scheme="int8")
    assert int8_q.scheme == "int8"
    assert int8_q.cache_count == 2
    assert int8_q.calibration_batches == 3
    assert int8_q.zero_points == (0, 0)
    assert int8_q.scales == pytest.approx([value / 127.0 for value in amax])

    fp8_q = calibrate_scene_cache_quantization(rollout, batches, scheme="fp8")
    assert fp8_q.scheme == "fp8"
    assert fp8_q.zero_points == ()
    assert fp8_q.scales == pytest.approx([value / 448.0 for value in amax])


def test_calibrate_zero_and_empty_cache_tensors_fall_back_to_unit_scale() -> None:
    gen = torch.Generator().manual_seed(7)
    batch = [(torch.randn(2, 4, generator=gen),)]

    zero_q = calibrate_scene_cache_quantization(
        _rollout(_ZeroScene()), batch, scheme="int8"
    )
    assert zero_q.scales == (1.0,)
    assert zero_q.cache_count == 1

    empty_q = calibrate_scene_cache_quantization(
        _rollout(_EmptyScene()), batch, scheme="fp8"
    )
    assert empty_q.scales == (1.0,)


def test_calibrate_rejects_empty_batches_and_unknown_scheme() -> None:
    rollout = _rollout()
    with pytest.raises(ValueError, match="calibration batch"):
        calibrate_scene_cache_quantization(rollout, [], scheme="int8")
    with pytest.raises(ValueError, match="scheme"):
        calibrate_scene_cache_quantization(
            rollout, _calibration_batches(), scheme="int4"
        )


def _tiny_protos(cache_inputs: int = 2) -> tuple[onnx.ModelProto, onnx.ModelProto]:
    float_t = onnx.TensorProto.FLOAT
    scene_graph = helper.make_graph(
        [
            helper.make_node("Identity", ["scene"], ["kh"]),
            helper.make_node("Identity", ["scene"], ["vh"]),
        ],
        "scene",
        [helper.make_tensor_value_info("scene", float_t, [2, 4])],
        [
            helper.make_tensor_value_info("kh", float_t, [2, 4]),
            helper.make_tensor_value_info("vh", float_t, [2, 4]),
        ],
    )
    step_inputs = [
        helper.make_tensor_value_info("x", float_t, [2, 4]),
        helper.make_tensor_value_info("t", float_t, [2]),
    ] + [
        helper.make_tensor_value_info("cached", float_t, [2, 4])
        for _ in range(cache_inputs)
    ]
    # Distinct cache input names so consumer wiring stays attributable.
    for idx, value_info in enumerate(step_inputs[2:]):
        value_info.name = f"cached_{idx}"
    step_graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["vel"])],
        "step",
        step_inputs,
        [helper.make_tensor_value_info("vel", float_t, [2, 4])],
    )
    scene_model = helper.make_model(
        scene_graph, opset_imports=[helper.make_opsetid("", 19)]
    )
    step_model = helper.make_model(
        step_graph, opset_imports=[helper.make_opsetid("", 19)]
    )
    return scene_model, step_model


def test_scene_cache_qdq_surgery_int8_structure() -> None:
    scene_model, step_model = _tiny_protos()
    quantization = SceneCacheQuantization(
        scheme="int8", scales=(0.01, 0.02), zero_points=(0, 0), calibration_batches=3
    )
    _apply_scene_cache_qdq(scene_model, step_model, quantization)

    onnx.checker.check_model(scene_model)
    onnx.checker.check_model(step_model)

    assert [out.name for out in scene_model.graph.output] == [
        "markat_scene_cache_q_0",
        "markat_scene_cache_q_1",
    ]
    assert [out.type.tensor_type.elem_type for out in scene_model.graph.output] == [
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT8,
    ]
    quantize_nodes = [n for n in scene_model.graph.node if n.op_type == "QuantizeLinear"]
    assert len(quantize_nodes) == 2
    assert list(quantize_nodes[0].input) == [
        "kh",
        "markat_scene_cache_scale_0",
        "markat_scene_cache_zero_point_0",
    ]
    assert list(quantize_nodes[1].input) == [
        "vh",
        "markat_scene_cache_scale_1",
        "markat_scene_cache_zero_point_1",
    ]

    assert [inp.name for inp in step_model.graph.input[2:]] == [
        "markat_scene_cache_q_0",
        "markat_scene_cache_q_1",
    ]
    assert [inp.type.tensor_type.elem_type for inp in step_model.graph.input[2:]] == [
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT8,
    ]
    dequantize_nodes = [
        n for n in step_model.graph.node[:2] if n.op_type == "DequantizeLinear"
    ]
    assert len(dequantize_nodes) == 2
    assert list(dequantize_nodes[0].input) == [
        "markat_scene_cache_q_0",
        "markat_scene_cache_scale_0",
        "markat_scene_cache_zero_point_0",
    ]
    assert list(dequantize_nodes[0].output) == ["cached_0"]
    assert list(dequantize_nodes[1].output) == ["cached_1"]

    initializers = {t.name: t for t in scene_model.graph.initializer}
    assert float(onnx.numpy_helper.to_array(initializers["markat_scene_cache_scale_1"])) == pytest.approx(0.02)


def test_scene_cache_qdq_surgery_fp8_has_no_zero_point() -> None:
    scene_model, step_model = _tiny_protos()
    # A leading non-ai.onnx import exercises the opset search's skip branch.
    extra = scene_model.opset_import.add()
    extra.domain = "markat"
    extra.version = 1
    quantization = SceneCacheQuantization(
        scheme="fp8", scales=(0.002, 0.004), zero_points=(), calibration_batches=2
    )
    _apply_scene_cache_qdq(scene_model, step_model, quantization)

    onnx.checker.check_model(scene_model)
    onnx.checker.check_model(step_model)
    assert [out.type.tensor_type.elem_type for out in scene_model.graph.output] == [
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FN,
    ]
    assert [inp.type.tensor_type.elem_type for inp in step_model.graph.input[2:]] == [
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FN,
    ]
    quantize_nodes = [n for n in scene_model.graph.node if n.op_type == "QuantizeLinear"]
    assert [len(n.input) for n in quantize_nodes] == [2, 2]
    assert not any(
        "zero_point" in tensor.name for tensor in scene_model.graph.initializer
    )
    # FP8 outputs need the opset-21 schema: output_dtype names the FP8 type
    # (without it QuantizeLinear infers uint8) and the opset is bumped to 21.
    output_dtypes = [
        next(a.i for a in node.attribute if a.name == "output_dtype")
        for node in quantize_nodes
    ]
    assert output_dtypes == [onnx.TensorProto.FLOAT8E4M3FN] * 2
    for model in (scene_model, step_model):
        ai_opset = next(o for o in model.opset_import if o.domain in ("", "ai.onnx"))
        assert ai_opset.version == 21


def test_scene_cache_qdq_surgery_rejects_mismatched_boundaries() -> None:
    scene_model, step_model = _tiny_protos()
    too_many = SceneCacheQuantization(
        scheme="int8",
        scales=(0.01, 0.02, 0.03),
        zero_points=(0, 0, 0),
        calibration_batches=1,
    )
    with pytest.raises(ValueError, match="scene encoder exposes"):
        _apply_scene_cache_qdq(scene_model, step_model, too_many)

    _scene2, step_short = _tiny_protos(cache_inputs=1)
    two = SceneCacheQuantization(
        scheme="int8", scales=(0.01, 0.02), zero_points=(0, 0), calibration_batches=1
    )
    with pytest.raises(ValueError, match="scene-cache inputs"):
        _apply_scene_cache_qdq(scene_model, step_short, two)


def test_scene_cache_qdq_surgery_rejects_surplus_step_inputs() -> None:
    # Surplus step inputs must also refuse: with count=2 against inputs
    # X,t,c0,c1,EXTRA the extra input would silently stay float at the
    # retyped INT8 boundary instead of raising.
    scene_model, _step_model = _tiny_protos()
    _scene3, step_long = _tiny_protos(cache_inputs=3)
    two = SceneCacheQuantization(
        scheme="int8", scales=(0.01, 0.02), zero_points=(0, 0), calibration_batches=1
    )
    with pytest.raises(ValueError, match="scene-cache inputs"):
        _apply_scene_cache_qdq(scene_model, step_long, two)
    # The refused call must not have retyped anything on either graph.
    assert [o.type.tensor_type.elem_type for o in scene_model.graph.output] == [
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT,
    ]
    assert [i.type.tensor_type.elem_type for i in step_long.graph.input[2:]] == [
        onnx.TensorProto.FLOAT,
    ] * 3


def test_bundle_int8_handoff_footprint_independent_ort_and_rollout_sqnr(
    tmp_path: Path,
) -> None:
    rollout = _rollout()
    torch.manual_seed(777)
    init_action = torch.randn(2, 4)
    scene_in = torch.randn(2, 4)
    # 16 disjoint calibration batches: with only 3 batches the calibrated
    # kh range (1.258) clips the evaluation input (1.418) and the rollout
    # SQNR falls to 24.34 dB; 16 batches cover the range (measured 49.93 dB).
    batches = _calibration_batches(count=16)

    off = export_hoisted_bundle(
        rollout,
        init_action,
        [scene_in],
        output_dir=tmp_path / "off",
    )
    assert off.scene_cache_quantization is None
    assert _graph_elem_types(off.scene_onnx_path, outputs=True) == [
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT,
    ]
    off_schedule = json.loads(off.schedule_json_path.read_text(encoding="utf-8"))
    assert "scene_cache_quantization" not in off_schedule
    fp32_bytes = _scene_cache_bytes(off.scene_onnx_path)
    assert fp32_bytes == 2 * 2 * 4 * 4

    on = export_hoisted_bundle(
        rollout,
        init_action,
        [scene_in],
        output_dir=tmp_path / "int8",
        scene_cache_quantization="int8",
        scene_cache_calibration_batches=batches,
    )
    assert on.scene_cache_quantization is not None
    assert on.scene_cache_quantization.scheme == "int8"
    assert on.scene_cache_quantization.scales == pytest.approx(
        [value / 127.0 for value in _expected_amax(rollout, batches)]
    )
    assert on.scene_export_report.num_quantize_nodes == 2
    assert on.step_export_report.num_dequantize_nodes == 2
    assert _graph_elem_types(on.scene_onnx_path, outputs=True) == [
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT8,
    ]
    assert _graph_elem_types(on.step_onnx_path, outputs=False)[2:] == [
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT8,
    ]
    int8_bytes = _scene_cache_bytes(on.scene_onnx_path)
    assert fp32_bytes == 4 * int8_bytes
    assert fp32_bytes // 2 == 2 * int8_bytes

    on_schedule = json.loads(on.schedule_json_path.read_text(encoding="utf-8"))
    assert on_schedule["scene_cache_quantization"]["scheme"] == "int8"
    assert on_schedule["scene_cache_quantization"]["dtype"] == "int8"

    # Independent sessions: int8 arrays actually cross the boundary and run a
    # full 10-step rollout without the bundle verifier's plumbing.
    sess_scene = ort.InferenceSession(
        str(on.scene_onnx_path), providers=["CPUExecutionProvider"]
    )
    sess_step = ort.InferenceSession(
        str(on.step_onnx_path), providers=["CPUExecutionProvider"]
    )
    assert [m.type for m in sess_scene.get_outputs()] == ["tensor(int8)"] * 2
    assert [m.type for m in sess_step.get_inputs()][2:] == ["tensor(int8)"] * 2
    scene_feed = {sess_scene.get_inputs()[0].name: scene_in.numpy()}
    cache_arrays = sess_scene.run(None, scene_feed)
    assert [arr.dtype for arr in cache_arrays] == [np.int8, np.int8]
    assert sum(arr.nbytes for arr in cache_arrays) == int8_bytes

    x_np = init_action.numpy().copy()
    step_metas = sess_step.get_inputs()
    for k in range(10):
        feed: dict[str, object] = {
            step_metas[0].name: x_np,
            step_metas[1].name: np.full((2,), k * 0.1, dtype=np.float32),
        }
        for idx, arr in enumerate(cache_arrays):
            feed[step_metas[2 + idx].name] = arr
        vel = sess_step.run(None, feed)[0]
        x_np = x_np + 0.1 * vel

    with torch.no_grad():
        reference = rollout.rollout_euler(init_action.clone(), scene_in, num_steps=10)
    fidelity = FidelityMetrics.compute(reference.cpu(), torch.from_numpy(x_np))
    assert fidelity.sqnr_db >= _ROLLOUT_SQNR_FLOOR_DB, (
        f"10-step rollout SQNR {fidelity.sqnr_db:.2f} dB below floor "
        f"{_ROLLOUT_SQNR_FLOOR_DB} dB"
    )
    assert on.ort_rollout_fidelity is not None
    assert on.ort_rollout_fidelity.sqnr_db >= _ROLLOUT_SQNR_FLOOR_DB


def test_bundle_fp8_and_default_calibration_batch(tmp_path: Path) -> None:
    rollout = _rollout()
    torch.manual_seed(778)
    init_action = torch.randn(2, 4)
    scene_in = torch.randn(2, 4)

    bundle = export_hoisted_bundle(
        rollout,
        init_action,
        [scene_in],
        output_dir=tmp_path / "fp8",
        scene_cache_quantization="fp8",
        verify_ort_rollout=False,
    )
    assert bundle.ort_rollout_fidelity is None
    assert bundle.scene_cache_quantization is not None
    assert bundle.scene_cache_quantization.scheme == "fp8"
    assert bundle.scene_cache_quantization.calibration_batches == 1
    assert bundle.scene_cache_quantization.scales == pytest.approx(
        [value / 448.0 for value in _expected_amax(rollout, [(scene_in,)])]
    )
    assert _graph_elem_types(bundle.scene_onnx_path, outputs=True) == [
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FN,
    ]
    assert _graph_elem_types(bundle.step_onnx_path, outputs=False)[2:] == [
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FN,
    ]
    assert _scene_cache_bytes(bundle.scene_onnx_path) == 16
    onnx.checker.check_model(str(bundle.scene_onnx_path))
    onnx.checker.check_model(str(bundle.step_onnx_path))
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    assert schedule["scene_cache_quantization"]["dtype"] == "float8_e4m3fn"

    # The Python ORT verifier cannot re-feed FP8 numpy outputs (ORT returns
    # them as uint8 and rejects uint8/ml_dtypes FP8 inputs), so FP8 bundles
    # refuse verify_ort_rollout=True with an explicit error instead.
    with pytest.raises(ValueError, match="verify_ort_rollout=False"):
        export_hoisted_bundle(
            rollout,
            init_action,
            [scene_in],
            output_dir=tmp_path / "fp8_verify",
            scene_cache_quantization="fp8",
            verify_ort_rollout=True,
        )


def test_demo_cross_attention_bundle_int8_handoff(tmp_path: Path) -> None:
    """The real hoisted DiT policy: kh/vh cache tensors cross the boundary as INT8.

    Measured on this seeded fixture: FP32 cache 589,824 bytes drops to
    147,456 INT8 bytes (exactly 4x), and the compressed 10-step ORT rollout
    SQNR is 62.23 dB against the torch rollout (69.13 dB uncompressed).
    """
    torch.manual_seed(102)
    policy = _DemoMultiCamDiTPolicy(d_model=128, action_horizon=16, action_dim=7).eval()
    act0 = torch.randn(1, 16, 7)
    t0 = torch.zeros(1)
    cams = [torch.randn(1, 3, 48, 48) for _ in range(4)]
    orin = markat.TargetBackendProfile.tensorrt_orin()
    cfg = markat.SimplificationConfig(
        target_backend=orin,
        quantization=markat.QuantizationConfig(min_sqnr_db=28.0),
    )
    rollout, _hoist_rep = markat.hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act0, t0, *cams),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
    )
    with torch.no_grad():
        cache = rollout.encode_scene(*cams)
    fp32_bytes = sum(tensor.numel() * 4 for tensor in cache)
    assert fp32_bytes == 589_824

    gen = torch.Generator().manual_seed(4242)
    batches: list[tuple[torch.Tensor, ...]] = [
        tuple(cam + 0.1 * torch.randn(cam.shape, generator=gen) for cam in cams)
        for _ in range(4)
    ]
    batches.append(tuple(cams))

    bundle = markat.export_hoisted_bundle(
        rollout,
        init_action=act0,
        invariant_scene_inputs=cams,
        output_dir=tmp_path / "demo_int8",
        target_backend=orin,
        scene_cache_quantization="int8",
        scene_cache_calibration_batches=batches,
    )
    assert bundle.scene_cache_quantization is not None
    assert bundle.scene_cache_quantization.cache_count == len(cache)
    assert _graph_elem_types(bundle.scene_onnx_path, outputs=True) == [
        onnx.TensorProto.INT8
    ] * len(cache)
    assert _scene_cache_bytes(bundle.scene_onnx_path) * 4 == fp32_bytes
    assert bundle.ort_rollout_fidelity is not None
    assert bundle.ort_rollout_fidelity.sqnr_db >= _ROLLOUT_SQNR_FLOOR_DB


class _PromotedConstantPolicy(nn.Module):
    """Two constant tables plus one scene-derived feature (MKT-1328)."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        self.register_buffer("freqs_a", torch.tensor([0.1, 0.2, 0.3, 0.4]))
        self.register_buffer("freqs_c", torch.tensor([0.5, 0.6, 0.7, 0.8]))

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.cos(self.freqs_a)
            + torch.sin(self.freqs_c)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


def test_promoted_constants_excluded_from_int8_scene_cache_qdq(tmp_path: Path) -> None:
    # Promoted constants are step initializers: they never cross the scene
    # boundary, so calibration counts and QDQ alignment cover only the one
    # crossed scene-derived tensor (MKT-1328).
    torch.manual_seed(1328)
    policy = _PromotedConstantPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    cfg = markat.SimplificationConfig(
        frontend="export",
        algebraic=markat.AlgebraicConfig(
            enabled=True, enable_egraph=False, enable_horizontal_fusion=False
        ),
        structural=markat.StructuralConfig(enabled=False),
        quantization=markat.QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    rollout, hoist_rep = markat.hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    assert hoist_rep.boundary_promotion is not None
    assert len(rollout.promoted_constant_tensors) == 2
    with torch.no_grad():
        assert len(rollout.encode_scene(scene)) == 1

    quantization = calibrate_scene_cache_quantization(
        rollout, [(scene,), (torch.randn(2, 4),)], scheme="int8"
    )
    assert quantization.cache_count == 1
    assert len(quantization.scales) == 1

    bundle = markat.export_hoisted_bundle(
        rollout,
        act.clone(),
        [scene],
        output_dir=tmp_path / "promoted_int8",
        scene_cache_quantization="int8",
        scene_cache_calibration_batches=[(scene,)],
    )
    assert bundle.scene_cache_quantization is not None
    assert bundle.scene_cache_quantization.cache_count == 1
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    assert len(schedule["scene_cache_tensors"]) == 1
    assert len(schedule["promoted_constant_tensors"]) == 2
    assert len(schedule["scene_cache_quantization"]["scales"]) == 1

    step_proto = onnx.load(str(bundle.step_onnx_path))
    step_input_names = [value.name for value in step_proto.graph.input]
    assert len(step_input_names) == 3
    for name in rollout.promoted_constant_tensors:
        assert name not in step_input_names
    dequantize_count = sum(
        1 for node in step_proto.graph.node if node.op_type == "DequantizeLinear"
    )
    assert dequantize_count == 1
    assert bundle.ort_rollout_fidelity is not None
    assert bundle.ort_rollout_fidelity.sqnr_db >= 40.0


def test_bundle_rejects_unknown_scene_cache_scheme(tmp_path: Path) -> None:
    rollout = _rollout()
    with pytest.raises(ValueError, match="scheme"):
        export_hoisted_bundle(
            rollout,
            torch.randn(2, 4),
            [torch.randn(2, 4)],
            output_dir=tmp_path / "bad",
            scene_cache_quantization="int4",  # type: ignore[arg-type]
        )
