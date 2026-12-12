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
from markat.egraph.pass_runner import resynthesize_linear_modules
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


class _VarArgsDoubleNeg(nn.Module):
    """``forward(*xs)`` defeats FX proxy iteration; the fallback keeps ``aten.neg``."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return -(-sum(xs)) + self.proj(xs[0])


def _fallback_warnings(recorded) -> list:
    return [
        w
        for w in recorded
        if "falling back to torch.export" in str(w.message)
    ]


def test_ingest_falls_back_to_torch_export_and_raises_without_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_error = RuntimeError("symbolic tracing unavailable")

    class _BrokenTracer:
        def trace(self, model: nn.Module) -> fx.Graph:
            raise trace_error

    monkeypatch.setattr(ingest_mod, "MarkatTracer", _BrokenTracer)
    model = nn.Linear(8, 8).eval()
    x = torch.randn(2, 8)

    with pytest.raises(RuntimeError, match="Symbolic tracing failed") as exc_info:
        ingest_model(model, example_inputs=None)
    assert exc_info.value.__cause__ is trace_error

    with pytest.warns(RuntimeWarning, match="falling back to torch.export") as record:
        gm = ingest_model(model, example_inputs=(x,))
    matching = [
        w for w in record if "symbolic tracing unavailable" in str(w.message)
    ]
    assert len(matching) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_ingest_fallback_export_failure_keeps_trace_context(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    """MKT-1307 F1: a fallback that itself fails emits no warning; chaining survives."""
    trace_error = RuntimeError("symbolic tracing unavailable")

    class _BrokenTracer:
        def trace(self, model: nn.Module) -> fx.Graph:
            raise trace_error

    monkeypatch.setattr(ingest_mod, "MarkatTracer", _BrokenTracer)
    model = nn.Linear(8, 8).eval()

    with pytest.raises(RuntimeError) as exc_info:
        ingest_model(model, example_inputs=(torch.randn(2, 4),))

    assert exc_info.value.__context__ is trace_error
    assert not _fallback_warnings(recwarn.list)


def test_ingest_varargs_symbolic_failure_warns_once(
    recwarn: pytest.WarningsRecorder,
) -> None:
    """MKT-1307 F1: a ``*xs`` trace failure warns once, names reason, keeps parity."""
    torch.manual_seed(780)
    model = _VarArgsDoubleNeg().eval()
    x = torch.randn(2, 4)
    y = torch.randn(2, 4)

    gm = ingest_model(model, example_inputs=(x, y))

    matching = [
        w for w in _fallback_warnings(recwarn.list) if w.category is RuntimeWarning
    ]
    assert len(matching) == 1
    message = str(matching[0].message)
    assert "TraceError" in message
    assert "Proxy object cannot be iterated" in message
    assert "some rewrites may not fire" in message
    # stacklevel=2: the warning points at this direct ingest caller.
    assert matching[0].filename.endswith("test_frontend_paths.py")
    # Warning-only change: the fallback graph is unchanged (aten.neg not lifted).
    assert any(
        "aten.neg" in str(node.target)
        for node in gm.graph.nodes
        if node.op == "call_function"
    )
    with torch.no_grad():
        assert torch.allclose(model(x, y), gm(x, y), atol=1e-6)


def test_ingest_clean_trace_does_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    """MKT-1307 F1: a model that traces cleanly stays silent."""

    class _DoubleNeg(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return -(-x)

    torch.manual_seed(781)
    model = _DoubleNeg().eval()
    x = torch.randn(2, 4)

    gm = ingest_model(model, example_inputs=(x,))

    assert not _fallback_warnings(recwarn.list)
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_simplify_varargs_fallback_warns() -> None:
    """MKT-1307 F1: the warning also fires when ingest runs under ``simplify``."""
    torch.manual_seed(782)
    model = _VarArgsDoubleNeg().eval()
    x = torch.randn(2, 4)
    y = torch.randn(2, 4)

    with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
        gm, _report = markat.simplify(
            model, example_inputs=(x, y), config=_frontend_only_config()
        )

    with torch.no_grad():
        assert torch.allclose(model(x, y), gm(x, y), atol=1e-6)


def test_ingest_explicit_export_frontend_does_not_warn(
    recwarn: pytest.WarningsRecorder,
) -> None:
    """MKT-1307 F1: ``frontend="export"`` is an explicit choice, not a fallback."""
    torch.manual_seed(783)
    model = _VarArgsDoubleNeg().eval()
    x = torch.randn(2, 4)
    y = torch.randn(2, 4)

    gm = ingest_model(model, example_inputs=(x, y), frontend="export")

    assert not _fallback_warnings(recwarn.list)
    with torch.no_grad():
        assert torch.allclose(model(x, y), gm(x, y), atol=1e-6)


def test_shorten_trace_error_takes_first_line_and_truncates() -> None:
    """MKT-1307 F1: the warning carries a short form of the trace failure."""
    assert (
        ingest_mod._shorten_trace_error(RuntimeError("first line\nsecond line"))
        == "first line"
    )
    long_reason = ingest_mod._shorten_trace_error(RuntimeError("x" * 250))
    assert len(long_reason) == 200
    assert long_reason.endswith("...")
    assert ingest_mod._shorten_trace_error(RuntimeError()) == "RuntimeError"
    assert (
        ingest_mod._shorten_trace_error(RuntimeError("  padded reason  "))
        == "padded reason"
    )


def test_ingest_contiguous_weight_forms_resynthesize() -> None:
    """MKT-1337: real export/auto contiguous(t(w)) weights resynthesize.

    Census: ``frontend="export"`` emits ``aten.contiguous(aten.t(w))``
    addmm/mm weights and the decomposed form lowers contiguous to
    ``aten.clone(permute(w), memory_format=contiguous_format)``; the
    ``auto`` tracer emits the method spellings. All three reached
    resynthesis as unsupported weight forms (0 conversions) before the
    wrapper recognition landed.
    """
    torch.manual_seed(1407)

    class ContiguousWeights(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(16, 8))
            self.gate_b = nn.Parameter(torch.randn(16))
            self.up_w = nn.Parameter(torch.randn(16, 8))
            self.up_b = nn.Parameter(torch.randn(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate = torch.addmm(self.gate_b, x, self.gate_w.t().contiguous())
            up = torch.mm(x, self.up_w.t().contiguous()) + self.up_b
            return F.silu(gate) * up

    model = ContiguousWeights().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)

    for frontend in ("auto", "export"):
        gm = ingest_model(model, example_inputs=(x,), frontend=frontend)
        declines: list = []
        assert resynthesize_linear_modules(gm, declines=declines) == 2
        assert declines == []
        with torch.no_grad():
            out = gm(x)
        out_tensor = out[0] if isinstance(out, tuple) else out
        assert float((out_tensor - ref).abs().max()) <= 1e-6

    decomposed = torch.export.export(model, (x,), strict=False).run_decompositions()
    gm = ingest_model(decomposed)
    declines = []
    assert resynthesize_linear_modules(gm, declines=declines) == 2
    assert declines == []
    with torch.no_grad():
        out = gm(x)
    out_tensor = out[0] if isinstance(out, tuple) else out
    assert float((out_tensor - ref).abs().max()) <= 1e-6


# ---------------------------------------------------------------------------
# MKT-210: .contiguous() upstream of an opaque custom op is load-bearing
# ---------------------------------------------------------------------------

#: Minimal opaque plugin op (field shape: custom autograd/TRT-plugin kernel
#: reached through ``call_function`` and absent from the ops registry). Its
#: contract mirrors raw-pointer consumers: the input must be contiguous,
#: exactly like plugin kernels that call ``.view(...)`` or hand the data
#: pointer to a backend implementation.
_FIELD_PLUGIN_LIB = torch.library.Library("markat_field_plugin_paths", "DEF")
_FIELD_PLUGIN_LIB.define("opaque_field_plugin(Tensor x) -> Tensor")


@torch.library.impl("markat_field_plugin_paths::opaque_field_plugin", "CPU")
def _opaque_field_plugin_cpu(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        raise ValueError(
            "opaque_field_plugin: raw-pointer precondition violated (input not contiguous)"
        )
    return x + 1.0


@torch.library.register_fake("markat_field_plugin_paths::opaque_field_plugin")
def _opaque_field_plugin_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _contiguous_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    """Every contiguous spelling surviving in ``gm`` (method and ATen forms)."""
    return [
        node
        for node in gm.graph.nodes
        if (node.op == "call_method" and node.target == "contiguous")
        or (node.op == "call_function" and "contiguous" in str(node.target))
    ]


class _OpaquePluginModel(nn.Module):
    """``x.transpose(1, 2).contiguous()`` feeding the opaque plugin op."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.transpose(1, 2)
        c = t.contiguous()
        return torch.ops.markat_field_plugin_paths.opaque_field_plugin(c)


def test_contiguous_upstream_of_opaque_op_is_load_bearing() -> None:
    """MKT-210: the simplify pipeline must not elide contiguous before an opaque op.

    The algebraic rule set folds ``contiguous(x) == x`` and cost-based
    extraction then drops the materializing copy. For an opaque consumer that
    observes memory layout the copy is load-bearing: eliding it silently hands
    the plugin op a strided view, breaking ``.view(...)``/raw-pointer
    preconditions inside the op (field report: silent value corruption, not a
    crash). The exported graph must still contain the contiguous node, and the
    op must receive a contiguous tensor at execution.
    """
    torch.manual_seed(75)
    model = _OpaquePluginModel().eval()
    x = torch.randn(2, 8, 4)
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=True),
        quantization=QuantizationConfig(enabled=False),
    )

    gm, report = markat.simplify(model, example_inputs=(x,), config=config)

    assert len(_contiguous_nodes(gm)) == 1
    with torch.no_grad():
        out = gm(x)
    assert torch.allclose(model(x), out, atol=1e-6)


def test_contiguous_with_registry_consumer_still_elides() -> None:
    """MKT-210 negative control: layout-transparent consumers keep the elision.

    The opaque-consumer gate must not over-correct: the same
    ``transpose().contiguous()`` feeding a registry-known (layout-transparent)
    ``nn.Linear`` is still redundant and must be optimized away.
    """
    torch.manual_seed(76)

    class RegistryConsumerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = x.transpose(1, 2)
            c = t.contiguous()
            return self.linear(c)

    model = RegistryConsumerModel().eval()
    x = torch.randn(2, 8, 4)
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=True),
        quantization=QuantizationConfig(enabled=False),
    )

    gm, report = markat.simplify(model, example_inputs=(x,), config=config)

    assert len(_contiguous_nodes(gm)) == 0
    with torch.no_grad():
        out = gm(x)
    assert torch.allclose(model(x), out, atol=1e-6)


# ---------------------------------------------------------------------------
# MKT-212: pin the graph-output branch of the opaque-consumer gate
# ---------------------------------------------------------------------------


class _OutputConsumerModel(nn.Module):
    """``x.transpose(1, 2).contiguous()`` feeding only ``graph.output``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.transpose(1, 2)
        c = t.contiguous()
        return c


class _LinearConsumerModel(nn.Module):
    """The same contiguous spelling feeding a registry-known ``nn.Linear``."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.transpose(1, 2)
        c = t.contiguous()
        return self.linear(c)


class _MixedOutputConsumerModel(nn.Module):
    """One contiguous observed by BOTH the opaque plugin op AND ``graph.output``."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = x.transpose(1, 2)
        c = t.contiguous()
        side = torch.ops.markat_field_plugin_paths.opaque_field_plugin(c)
        return c, side


def test_contiguous_feeding_graph_output_survives() -> None:
    """MKT-212: ``graph.output`` is an opaque consumer, so the copy survives.

    The output node is not a registry target, so a ``contiguous`` whose only
    consumer is the graph output must stay load-bearing: lifting it would let
    ``contiguous(x) == x`` fold the materialization and change the exported
    output layout from dense contiguous back to a permuted view. The same gate
    must keep eliding the redundant copy when the consumer is registry-known
    (layout-transparent): both sides are pinned here.
    """
    torch.manual_seed(77)
    x = torch.randn(2, 8, 4)
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=True),
        quantization=QuantizationConfig(enabled=False),
    )

    output_model = _OutputConsumerModel().eval()
    gm, report = markat.simplify(output_model, example_inputs=(x,), config=config)

    (contiguous,) = _contiguous_nodes(gm)
    assert all(user.op == "output" for user in contiguous.users)
    with torch.no_grad():
        ref = output_model(x)
        out = gm(x)
    assert out.is_contiguous()
    assert torch.allclose(ref, out, atol=1e-6)

    linear_model = _LinearConsumerModel().eval()
    linear_gm, linear_report = markat.simplify(linear_model, example_inputs=(x,), config=config)
    assert len(_contiguous_nodes(linear_gm)) == 0
    with torch.no_grad():
        linear_out = linear_gm(x)
    assert torch.allclose(linear_model(x), linear_out, atol=1e-6)


def test_contiguous_feeding_opaque_op_and_output_survives() -> None:
    """MKT-212 boundary: a shared contiguous with mixed opaque consumers survives.

    One ``contiguous`` node observed by both the opaque plugin op and
    ``graph.output`` has no layout-transparent consumer, so the gate must keep
    it and both consumers must still observe the materialized copy.
    """
    torch.manual_seed(78)
    model = _MixedOutputConsumerModel().eval()
    x = torch.randn(2, 8, 4)
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=True),
        quantization=QuantizationConfig(enabled=False),
    )

    gm, report = markat.simplify(model, example_inputs=(x,), config=config)

    (contiguous,) = _contiguous_nodes(gm)
    assert len(contiguous.users) == 2
    with torch.no_grad():
        ref_c, ref_side = model(x)
        out_c, out_side = gm(x)
    assert out_c.is_contiguous()
    assert torch.allclose(ref_c, out_c, atol=1e-6)
    assert torch.allclose(ref_side, out_side, atol=1e-6)
