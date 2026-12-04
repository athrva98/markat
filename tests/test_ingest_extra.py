"""Additional frontend coverage: leaf rules, nested state, TorchScript fallbacks, export unwrapping."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.frontend.ingest import MarkatTracer, _translate_torchscript_static, ingest_model


class _NestedScript(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("offset", torch.randn(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.offset


class _AlphaScript(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.add(x, y, alpha=2.0)


class _SiluScript(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class _CustomLeaf(nn.Module):
    _markat_is_leaf = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_markat_tracer_respects_leaf_flag() -> None:
    class Plain(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    tracer = MarkatTracer()
    assert tracer.is_leaf_module(_CustomLeaf(), "leaf") is True
    assert tracer.is_leaf_module(Plain(), "plain") is False


def test_static_translation_copies_nested_parameters_and_buffers() -> None:
    torch.manual_seed(180)
    scripted = torch.jit.script(_NestedScript().eval())
    x = torch.randn(2, 4)
    gm = _translate_torchscript_static(scripted)
    with torch.no_grad():
        assert torch.allclose(scripted(x), gm(x), atol=1e-6)
    assert any(name.startswith("lin.") for name, _ in gm.named_parameters())


def test_static_translation_handles_alpha_add() -> None:
    torch.manual_seed(181)
    x = torch.randn(2, 4)
    alpha_script = torch.jit.script(_AlphaScript().eval())
    y = torch.randn(2, 4)
    alpha_gm = _translate_torchscript_static(alpha_script)
    with torch.no_grad():
        assert torch.allclose(alpha_script(x, y), alpha_gm(x, y), atol=1e-6)


def test_static_translation_rejects_unsupported_control_flow() -> None:
    scripted = torch.jit.script(_SiluScript().eval())
    with pytest.raises(RuntimeError, match="Unsupported TorchScript node kind"):
        _translate_torchscript_static(scripted)


def test_unwrap_exported_program_nested_state() -> None:
    class Nested(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Sequential(nn.Linear(8, 8), nn.ReLU())
            self.register_buffer("scale", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x) * self.scale

    torch.manual_seed(182)
    model = Nested().eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    gm = ingest_model(ep)
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)
    assert hasattr(gm, "scale")


def test_torchscript_with_inputs_falls_back_when_make_fx_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _broken_make_fx(*args, **kwargs):
        raise RuntimeError("make_fx unavailable")

    import torch.fx.experimental.proxy_tensor as proxy_tensor

    monkeypatch.setattr(proxy_tensor, "make_fx", _broken_make_fx)
    torch.manual_seed(183)
    scripted = torch.jit.script(_NestedScript().eval())
    x = torch.randn(2, 4)
    gm = ingest_model(scripted, example_inputs=(x,))
    with torch.no_grad():
        assert torch.allclose(scripted(x), gm(x), atol=1e-6)
