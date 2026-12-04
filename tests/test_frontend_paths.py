"""Tests for all frontend ingestion paths: FX, torch.export, and static TorchScript translation."""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
import markat.frontend.ingest as ingest_mod
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.frontend.ingest import ingest_model


def _frontend_only_config() -> SimplificationConfig:
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )


class _TorchScriptOps(nn.Module):
    """Module whose static TorchScript graph exercises the translator's aten coverage."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("shift", torch.full((4, 4), 0.25))

    def forward(
        self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y = x + self.shift
        y = y - 0.5
        y = y * 2.0
        y = y / 4.0
        y = torch.addmm(b, y, w)
        y = y.t().contiguous()
        y = torch.permute(y, (1, 0))
        y = torch.reshape(y, (4, 4))
        y = torch.softmax(y, dim=-1)
        y = F.gelu(y)
        y = torch.sigmoid(y) * torch.tanh(y)
        z = torch.cat([y, y], dim=0)
        z = torch.exp(z)
        return z, z.sum()


@lru_cache(maxsize=1)
def _scripted_ops():
    return torch.jit.script(_TorchScriptOps().eval())


class _MultiOutput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(16, 8)
        self.b = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.a(x), self.b(x)


def test_static_torchscript_translation_covers_aten_ops() -> None:
    torch.manual_seed(70)
    scripted = _scripted_ops()
    x = torch.randn(4, 4)
    w = torch.randn(4, 4)
    b = torch.randn(4, 4)

    gm = ingest_model(scripted, example_inputs=None)
    with torch.no_grad():
        ref_a, ref_b = scripted(x, w, b)
        out_a, out_b = gm(x, w, b)
    assert torch.allclose(ref_a, out_a, atol=1e-6)
    assert torch.allclose(ref_b, out_b, atol=1e-6)


def test_static_torchscript_runs_through_simplify() -> None:
    torch.manual_seed(71)
    scripted = _scripted_ops()
    x = torch.randn(4, 4)
    w = torch.randn(4, 4)
    b = torch.randn(4, 4)

    gm, report = markat.simplify(scripted, example_inputs=None, config=_frontend_only_config())
    assert report.fidelity is None
    with torch.no_grad():
        ref_a, _ = scripted(x, w, b)
        out_a, _ = gm(x, w, b)
    assert torch.allclose(ref_a, out_a, atol=1e-6)


def test_ingest_exported_program_multi_output() -> None:
    torch.manual_seed(72)
    model = _MultiOutput().eval()
    x = torch.randn(4, 16)
    ep = torch.export.export(model, (x,))
    gm = ingest_model(ep)

    with torch.no_grad():
        ref = model(x)
        out = gm(x)
    assert isinstance(out, tuple) and len(out) == 2
    assert torch.allclose(ref[0], out[0], atol=1e-6)
    assert torch.allclose(ref[1], out[1], atol=1e-6)


def test_ingest_exported_program_single_tensor_output() -> None:
    torch.manual_seed(73)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU()).eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    gm = ingest_model(ep)
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_ingest_fx_graphmodule_is_cloned_not_mutated() -> None:
    torch.manual_seed(74)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU()).eval()
    original = fx.symbolic_trace(model)
    cloned = ingest_model(original)
    assert cloned is not original
    x = torch.randn(3, 8)
    with torch.no_grad():
        assert torch.allclose(original(x), cloned(x), atol=1e-6)
    assert all(not p.requires_grad for p in cloned.parameters())


def test_ingest_export_frontend_requires_inputs() -> None:
    with pytest.raises(ValueError, match="requires `example_inputs`"):
        ingest_model(nn.Linear(4, 4), example_inputs=None, frontend="export")


def test_ingest_falls_back_to_torch_export_and_raises_without_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenTracer:
        def trace(self, model: nn.Module) -> fx.Graph:
            raise RuntimeError("symbolic tracing unavailable")

    monkeypatch.setattr(ingest_mod, "MarkatTracer", _BrokenTracer)
    model = nn.Linear(8, 8).eval()
    x = torch.randn(2, 8)

    with pytest.raises(RuntimeError, match="Symbolic tracing failed"):
        ingest_model(model, example_inputs=None)

    gm = ingest_model(model, example_inputs=(x,))
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)
