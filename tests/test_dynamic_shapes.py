"""Dynamic-shape plumbing and dynamic-axis ONNX preservation."""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from torch.export import Dim

import markat
import markat.frontend.ingest as ingest_mod
from markat.config import QuantizationConfig, SimplificationConfig
from markat.exporter.onnx_export import export_onnx
from markat.frontend.ingest import ingest_model


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _quantization_off_config(frontend: str = "auto") -> SimplificationConfig:
    return SimplificationConfig(
        frontend=frontend,  # type: ignore[arg-type]
        quantization=QuantizationConfig(enabled=False),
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
    proto, _ = export_onnx(gm, example, verify_ort=False)

    assert _dim0(proto).dim_value == 4
    assert not _dim0(proto).dim_param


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
