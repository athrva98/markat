"""Dynamic-shape plumbing and dynamic-axis ONNX preservation."""

from __future__ import annotations

import warnings

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torchvision
from torch.export import Dim

import markat
import markat.frontend.ingest as ingest_mod
from markat.config import QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.exporter.onnx_export import export_hoisted_bundle, export_onnx
from markat.frontend.ingest import ingest_model
from markat.robotics.loop_hoister import HoistedDiffusionRollout


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _TwoInputSeqModel(nn.Module):
    """Per-token features plus a per-time-step sequence, both batched."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: (batch, dim), y: (batch, seq, dim) -> (batch, seq, dim)
        return x.unsqueeze(1) + self.proj(y)


class _MixedInputModel(nn.Module):
    """Batched tensor plus a 0-dim tensor and a non-tensor flag input."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor, scale: torch.Tensor, flag: bool) -> torch.Tensor:
        return self.fc(x) * scale + (1.0 if flag else 0.0)


class _BundleStepModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x) + cache + t.unsqueeze(1)


def _quantization_off_config(frontend: str = "auto") -> SimplificationConfig:
    return SimplificationConfig(
        frontend=frontend,  # type: ignore[arg-type]
        quantization=QuantizationConfig(enabled=False),
    )


def _real_model_config() -> SimplificationConfig:
    """Quantization off; weight-value-dependent structure passes off.

    This mirrors the golden real-model suite: block-diagonal and low-rank SVD
    detection depend on weight *values*, so leaving them on would make the
    random-weight graph depend on sampled weights rather than on architecture.
    """
    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )


def _dim0(proto: onnx.ModelProto) -> onnx.TensorShapeProto.Dimension:
    return proto.graph.input[0].type.tensor_type.shape.dim[0]


def test_dynamic_batch_axis_survives_serialization_and_ort_parity(tmp_path) -> None:
    torch.manual_seed(520)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)

    gm, _ = markat.simplify(
        model,
        example_inputs=example,
        config=_quantization_off_config(),
        dynamic_shapes={"x": {0: batch}},
    )
    onnx_path = tmp_path / "dynamic_mlp.onnx"
    proto, report = export_onnx(
        gm,
        example,
        output_path=onnx_path,
        dynamic_shapes={"x": {0: batch}},
    )

    loaded = onnx.load(str(onnx_path))
    input_dims = loaded.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param == "batch"
    assert not input_dims[0].dim_value
    assert input_dims[1].dim_value == 16
    assert _dim0(proto).dim_param == "batch"
    assert report.ort_fidelity is not None

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[0] == "batch"
    input_name = session.get_inputs()[0].name
    for batch_size in (1, 4, 8):
        x = torch.randn(batch_size, 16)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run(None, {input_name: x.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-5)


def test_vit_dynamic_batch_single_export_runs_at_1_4_8(tmp_path) -> None:
    """A ViT exports once with a ``batch`` axis and serves B=1/4/8 from that file.

    ``torchvision`` zero-initializes the classifier head, which would make an
    output-parity check vacuous (everything is zero regardless of the weights).
    Re-initialize only the head so the numerical comparison exercises the
    patch embedding, transformer blocks and classification head.
    """
    torch.manual_seed(530)
    model = torchvision.models.vit_b_32(weights=None, image_size=128).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.heads.head.weight, std=0.02)
        torch.nn.init.zeros_(model.heads.head.bias)

    example = torch.randn(1, 3, 128, 128)
    batch = Dim("batch", min=1, max=8)
    config = _real_model_config()

    gm, report = markat.simplify(
        model,
        example_inputs=example,
        config=config,
        dynamic_shapes={"x": {0: batch}},
    )

    # Before/after cost telemetry is populated and simplification did not
    # increase the operation count for the typical (example) batch.
    assert report.before.num_call_ops > 0
    assert report.after.num_call_ops > 0
    assert report.before.estimated_flops > 0
    assert report.after.estimated_flops > 0
    assert report.after.num_call_ops <= report.before.num_call_ops
    assert report.rewrites

    lo, typical, hi = gm.meta["markat_dim_bounds"]["batch"]
    assert (lo, hi) == (1, 8)
    # The example batch (1) lies inside [1, 8], so it is the typical value.
    assert typical == 1

    onnx_path = tmp_path / "vit_dynamic_batch.onnx"
    proto, export_report = export_onnx(
        gm,
        example,
        output_path=onnx_path,
        dynamic_shapes={"x": {0: batch}},
    )

    loaded = onnx.load(str(onnx_path))
    input_dims = loaded.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param == "batch"
    assert not input_dims[0].dim_value
    assert [dim.dim_value for dim in input_dims[1:]] == [3, 128, 128]
    assert _dim0(proto).dim_param == "batch"
    assert export_report.onnx_checker_passed
    assert export_report.ort_fidelity is not None

    # One session, created from the file: no re-export per batch size.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[0] == "batch"
    input_name = session.get_inputs()[0].name
    for batch_size in (1, 4, 8):
        x = torch.randn(batch_size, 3, 128, 128)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run(None, {input_name: x.numpy()})[0]
        assert actual.shape == expected.shape
        assert actual.dtype == np.float32
        # FP32 ViT: cross-runtime drift is far below this bound (observed
        # max abs error ~6e-6), so 1e-4 keeps a real numerical guarantee.
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_vit_dynamic_batch_single_export_unified_egraph_mode(tmp_path) -> None:
    """MKT-1828: unified_egraph_mode=True preserves dynamic ``batch`` axis on ViT."""
    torch.manual_seed(530)
    model = torchvision.models.vit_b_32(weights=None, image_size=128).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.heads.head.weight, std=0.02)
        torch.nn.init.zeros_(model.heads.head.bias)

    example = torch.randn(1, 3, 128, 128)
    batch = Dim("batch", min=1, max=8)
    config = _real_model_config()
    config = SimplificationConfig(
        unified_egraph_mode=True,
        quantization=config.quantization,
        structural=config.structural,
    )

    gm, report = markat.simplify(
        model,
        example_inputs=example,
        config=config,
        dynamic_shapes={"x": {0: batch}},
    )
    assert report.after.num_call_ops <= report.before.num_call_ops
    assert report.rewrites
    assert gm.meta["markat_dim_bounds"]["batch"] == (1, 1, 8)

    onnx_path = tmp_path / "vit_dynamic_batch_unified.onnx"
    proto, export_report = export_onnx(
        gm,
        example,
        output_path=onnx_path,
        dynamic_shapes={"x": {0: batch}},
    )
    loaded = onnx.load(str(onnx_path))
    input_dims = loaded.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param == "batch"
    assert not input_dims[0].dim_value
    assert _dim0(proto).dim_param == "batch"
    assert export_report.onnx_checker_passed

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[0] == "batch"
    input_name = session.get_inputs()[0].name
    for batch_size in (1, 4, 8):
        x = torch.randn(batch_size, 3, 128, 128)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run(None, {input_name: x.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_expand_unit_dynamic_axes_for_export_variants() -> None:
    """MKT-1828: unit-sized dynamic axes expand to 2 when allowed; invalid/static stay unchanged."""
    from markat.exporter.onnx_export import _expand_unit_dynamic_axes_for_export

    m = _MLP().eval()
    x1 = torch.randn(1, 16)
    batch = Dim("batch", min=1, max=8)
    large_min = Dim("large_min", min=4, max=8)

    assert _expand_unit_dynamic_axes_for_export(m, (x1,), None) == (x1,)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), "invalid") == (x1,)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), {"a": {}, "b": {}}) == (x1,)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), ({0: batch}, {})) == (x1,)

    # Non-GraphModule dict spec + Dim.DYNAMIC / Dim(min=1, max=8)
    out_dyn = _expand_unit_dynamic_axes_for_export(m, (x1,), {"x": {0: Dim.DYNAMIC}})
    assert out_dyn[0].shape == (2, 16)

    # Tuple spec with Dim(min=4, max=8) and Dim.STATIC stays (1, 16)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), ({0: large_min},))[0].shape == (1, 16)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), ({0: Dim.STATIC},))[0].shape == (1, 16)
    assert _expand_unit_dynamic_axes_for_export(m, (x1,), ({0: batch},))[0].shape == (2, 16)


def test_multiple_named_dynamic_axes_preserved_across_two_inputs(tmp_path) -> None:
    torch.manual_seed(531)
    model = _TwoInputSeqModel().eval()
    example = (torch.randn(4, 8), torch.randn(4, 16, 8))
    batch = Dim("batch", min=1, max=8)
    seq = Dim("seq", min=4, max=64)
    dynamic_shapes = {"x": {0: batch}, "y": {0: batch, 1: seq}}

    gm, report = markat.simplify(
        model,
        example_inputs=example,
        config=_real_model_config(),
        dynamic_shapes=dynamic_shapes,
    )

    bounds = gm.meta["markat_dim_bounds"]
    assert bounds["batch"] == (1, 4, 8)
    assert bounds["seq"] == (4, 16, 64)
    assert report.before.num_call_ops > 0
    assert report.after.num_call_ops > 0

    onnx_path = tmp_path / "multi_axis.onnx"
    proto, export_report = export_onnx(
        gm,
        example,
        output_path=onnx_path,
        dynamic_shapes=dynamic_shapes,
    )
    assert export_report.onnx_checker_passed

    loaded = onnx.load(str(onnx_path))
    shapes = {
        inp.name: inp.type.tensor_type.shape.dim for inp in loaded.graph.input
    }
    assert shapes["x"][0].dim_param == "batch"
    assert not shapes["x"][0].dim_value
    assert shapes["x"][1].dim_value == 8
    assert shapes["y"][0].dim_param == "batch"
    assert not shapes["y"][0].dim_value
    assert shapes["y"][1].dim_param == "seq"
    assert not shapes["y"][1].dim_value
    assert shapes["y"][2].dim_value == 8

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {meta.name: meta for meta in session.get_inputs()}
    x_name = next(name for name, meta in ort_inputs.items() if len(meta.shape) == 2)
    y_name = next(name for name, meta in ort_inputs.items() if len(meta.shape) == 3)
    assert ort_inputs[x_name].shape == ["batch", 8]
    assert ort_inputs[y_name].shape == ["batch", "seq", 8]

    # Interrogate both declared intervals and combinations in between from the
    # same artifact; the example shapes (4, 16) are inside both ranges.
    for batch_size, seq_len in ((1, 4), (1, 64), (8, 4), (8, 64), (4, 16)):
        x = torch.randn(batch_size, 8)
        y = torch.randn(batch_size, seq_len, 8)
        with torch.no_grad():
            expected = model(x, y).numpy()
        actual = session.run(None, {x_name: x.numpy(), y_name: y.numpy()})[0]
        assert actual.shape == (batch_size, seq_len, 8)
        assert actual.dtype == np.float32
        # Observed FP32 error is ~5e-7; assert a tighter bound than the ViT
        # parity test because this graph is a single matmul plus broadcast add.
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-5)


def test_simplify_export_frontend_forwards_dynamic_shapes() -> None:
    torch.manual_seed(521)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)

    gm, _ = markat.simplify(
        model,
        example_inputs=example,
        config=_quantization_off_config("export"),
        dynamic_shapes={"x": {0: batch}},
    )

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    symbolic_dims = placeholder.meta["val"].shape
    assert any(isinstance(dim, torch.SymInt) for dim in symbolic_dims)

    with torch.no_grad():
        for batch_size in (1, 8):
            x = torch.randn(batch_size, 16)
            assert torch.allclose(gm(x), model(x), atol=1e-6)

    proto, _ = export_onnx(gm, example, dynamic_shapes={"x": {0: batch}}, verify_ort=False)
    assert _dim0(proto).dim_param == "batch"


def test_static_export_without_dynamic_shapes_bakes_concrete_dim() -> None:
    torch.manual_seed(522)
    model = _MLP().eval()
    example = torch.randn(4, 16)

    gm, _ = markat.simplify(
        model,
        example_inputs=example,
        config=_quantization_off_config(),
    )
    with pytest.warns(RuntimeWarning, match="locked to the example batch shape"):
        proto, _ = export_onnx(gm, example, verify_ort=False)

    assert _dim0(proto).dim_value == 4
    assert not _dim0(proto).dim_param


def _static_shape_warnings(
    recorded: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        w
        for w in recorded
        if issubclass(w.category, RuntimeWarning)
        and "locked to the example batch shape" in str(w.message)
    ]


def test_static_batch_export_warns_without_dynamic_shapes() -> None:
    torch.manual_seed(538)
    model = _MLP().eval()
    example = torch.randn(4, 16)

    with pytest.warns(RuntimeWarning, match="locked to the example batch shape"):
        proto, _ = export_onnx(model, example, verify_ort=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        suppressed_proto, _ = export_onnx(model, example, verify_ort=False)

    # Warning-only change: the artifact is byte-identical either way and the
    # batch axis stays baked to the example extent.
    assert proto.SerializeToString() == suppressed_proto.SerializeToString()
    assert _dim0(proto).dim_value == 4
    assert not _dim0(proto).dim_param


def test_empty_dynamic_shapes_warns_like_none() -> None:
    torch.manual_seed(539)
    model = _MLP().eval()
    example = torch.randn(4, 16)

    with pytest.warns(RuntimeWarning, match="locked to the example batch shape"):
        proto, _ = export_onnx(model, example, dynamic_shapes={}, verify_ort=False)

    assert _dim0(proto).dim_value == 4
    assert not _dim0(proto).dim_param


def test_batch_one_export_without_dynamic_shapes_does_not_warn() -> None:
    torch.manual_seed(540)
    model = _MLP().eval()
    example = torch.randn(1, 16)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        proto, _ = export_onnx(model, example, verify_ort=False)

    assert _dim0(proto).dim_value == 1
    assert not _static_shape_warnings(recorded)


def test_dynamic_shapes_export_does_not_warn() -> None:
    torch.manual_seed(541)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        proto, _ = export_onnx(
            model, example, dynamic_shapes={"x": {0: batch}}, verify_ort=False
        )

    assert _dim0(proto).dim_param == "batch"
    assert not _static_shape_warnings(recorded)


def test_mixed_inputs_warn_without_crashing() -> None:
    torch.manual_seed(542)
    model = _MixedInputModel().eval()

    with pytest.warns(RuntimeWarning, match="locked to the example batch shape"):
        proto, _ = export_onnx(
            model,
            (torch.randn(4, 16), torch.tensor(2.0), True),
            verify_ort=False,
        )
    assert _dim0(proto).dim_value == 4

    # Batch 1 with a 0-dim tensor and a non-tensor input: the check walks
    # every element, finds no leading dim > 1, and stays silent.
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        proto, _ = export_onnx(
            model,
            (torch.randn(1, 16), torch.tensor(2.0), True),
            verify_ort=False,
        )
    assert _dim0(proto).dim_value == 1
    assert not _static_shape_warnings(recorded)


def test_hoisted_bundle_inherits_static_batch_warning(tmp_path) -> None:
    torch.manual_seed(543)
    scene = fx.symbolic_trace(nn.Linear(4, 4).eval())
    step = fx.symbolic_trace(_BundleStepModel().eval())
    rollout = HoistedDiffusionRollout(
        scene_encoder=scene,
        denoise_step=step,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=2,
    ).eval()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        report = export_hoisted_bundle(
            rollout,
            torch.randn(2, 4),
            [torch.randn(2, 4)],
            output_dir=tmp_path / "bundle",
            verify_ort_rollout=False,
        )

    assert _static_shape_warnings(recorded)
    assert report.scene_onnx_path.exists()
    assert report.step_onnx_path.exists()


def test_out_of_range_dynamic_shape_raises() -> None:
    torch.manual_seed(523)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    too_small = Dim("batch", min=5, max=8)

    with pytest.raises(RuntimeError, match=r"4 not in range \[5, 8\]"):
        ingest_model(
            model,
            (example,),
            frontend="export",
            dynamic_shapes={"x": {0: too_small}},
        )


def test_unknown_dynamic_shape_input_name_does_not_bake_onnx(tmp_path) -> None:
    torch.manual_seed(524)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)
    output_path = tmp_path / "invalid.onnx"

    with pytest.raises(RuntimeError, match="Failed to export the model"):
        export_onnx(
            model,
            example,
            output_path=output_path,
            dynamic_shapes={"missing": {0: batch}},
            verify_ort=False,
        )
    assert not output_path.exists()


def test_ingest_exported_program_without_dynamic_shapes_still_works() -> None:
    torch.manual_seed(525)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    exported = torch.export.export(model, (example,), strict=False)

    gm = ingest_model(exported)
    with torch.no_grad():
        assert torch.allclose(gm(example), model(example), atol=1e-6)


def test_trace_fallback_forwards_dynamic_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(526)
    model = _MLP().eval()
    example = torch.randn(4, 16)
    batch = Dim("batch", min=1, max=8)
    captured: dict[str, object] = {}
    real_export = torch.export.export

    def _spy(*args, **kwargs):
        captured["dynamic_shapes"] = kwargs.get("dynamic_shapes")
        return real_export(*args, **kwargs)

    class _BrokenTracer:
        def trace(self, model: nn.Module):
            raise RuntimeError("symbolic tracing unavailable")

    monkeypatch.setattr(ingest_mod, "MarkatTracer", _BrokenTracer)
    monkeypatch.setattr(ingest_mod.torch.export, "export", _spy)

    # MKT-1307 F1: the deliberate trace failure must surface as a warning.
    with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
        gm = ingest_model(
            model,
            example_inputs=(example,),
            dynamic_shapes={"x": {0: batch}},
        )
    assert captured["dynamic_shapes"] == {"x": {0: batch}}

    with torch.no_grad():
        for batch_size in (1, 4, 8):
            x = torch.randn(batch_size, 16)
            assert torch.allclose(gm(x), model(x), atol=1e-6)
