"""Additional frontend coverage: leaf rules, nested state, TorchScript fallbacks, export unwrapping."""

from __future__ import annotations

import pytest
import operator
import torch
import torch.fx as fx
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
    with pytest.warns(RuntimeWarning, match="make_fx failed"):
        gm = ingest_model(scripted, example_inputs=(x,))
    with torch.no_grad():
        assert torch.allclose(scripted(x), gm(x), atol=1e-6)


def test_frontend_fx_fails_loudly_without_export_fallback() -> None:
    class _DataDep(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.sum().item() > 0:
                return x + 1.0
            return x - 1.0

    with pytest.raises(RuntimeError, match="frontend='fx'"):
        ingest_model(_DataDep().eval(), example_inputs=(torch.randn(2, 4),), frontend="fx")

    with pytest.raises(ValueError, match="Unsupported frontend"):
        ingest_model(_DataDep().eval(), frontend="bogus")


def test_script_div_rounding_mode_and_invalid_mode() -> None:
    class _FloorDiv(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.div(x, y, rounding_mode="floor")

    scripted = torch.jit.script(_FloorDiv().eval())
    gm = _translate_torchscript_static(scripted)
    x = torch.tensor([5.0, -5.0, 7.0])
    y = torch.tensor([2.0, 2.0, 3.0])
    assert torch.equal(scripted(x, y), gm(x, y))

    self_val = _FakeTSValue("self")
    a = _FakeTSValue("a")
    b = _FakeTSValue("b")
    mode = _FakeTSValue("mode", ivalue="bogus")
    out = _FakeTSValue("out")
    bad_graph = _FakeTSGraph(
        inputs=[self_val, a, b],
        nodes=[
            _FakeTSNode("prim::Constant", [], [mode]),
            _FakeTSNode("aten::div", [a, b, mode], [out]),
        ],
        outputs=[out],
    )
    with pytest.raises(ValueError, match="Unsupported rounding_mode 'bogus'"):
        _translate_torchscript_static(_FakeScriptGraph(bad_graph))  # type: ignore[arg-type]


class _NestedOnlyBuffer(nn.Module):
    """A submodule that owns a buffer but no parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.sub = nn.Module()
        self.sub.register_buffer("offset", torch.randn(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sub.offset


class _TracedTensorConstant(nn.Module):
    """Tracing inlines an unregistered tensor attribute as a prim::Constant."""

    def __init__(self) -> None:
        super().__init__()
        self.offset = torch.tensor([1.0, 2.0, 3.0, 4.0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset


def test_static_translation_creates_owner_for_nested_buffer() -> None:
    """A dotted buffer name must create its missing intermediate module."""
    torch.manual_seed(184)
    scripted = torch.jit.script(_NestedOnlyBuffer().eval())
    x = torch.randn(2, 4)
    gm = _translate_torchscript_static(scripted)
    assert any(name == "sub.offset" for name, _ in gm.named_buffers())
    with torch.no_grad():
        assert torch.allclose(scripted(x), gm(x), atol=1e-6)


def test_static_translation_registers_inlined_tensor_constant() -> None:
    """A prim::Constant tensor value becomes a registered buffer leaf."""
    torch.manual_seed(185)
    traced = torch.jit.trace(_TracedTensorConstant().eval(), (torch.randn(2, 4),))
    gm = _translate_torchscript_static(traced)
    assert any(name.startswith("_ts_const_") for name, _ in gm.named_buffers())
    x = torch.randn(2, 4)
    with torch.no_grad():
        assert torch.allclose(traced(x), gm(x), atol=1e-6)


class _FakeScriptGraph:
    """Minimal ScriptModule surface for an arbitrary graph-like object."""

    def __init__(self, graph) -> None:
        self._graph = graph

    def named_parameters(self, *args, **kwargs):
        return iter(())

    def named_buffers(self, *args, **kwargs):
        return iter(())

    @property
    def inlined_graph(self):
        return self._graph


class _TwoReluOutputs(nn.Module):
    """Two tensor-producing nodes that can serve as separate graph outputs."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.relu(x), torch.relu(y)


class _RewrittenOutputsGraph:
    """Delegate a real scripted graph while exposing two separate outputs."""

    def __init__(self, graph, outputs) -> None:
        self._graph = graph
        self._outputs = outputs

    def inputs(self):
        return self._graph.inputs()

    def nodes(self):
        return self._graph.nodes()

    def outputs(self):
        return list(self._outputs)


def test_static_translation_sanitises_input_names_and_unpacks_outputs() -> None:
    """Non-identifier IR names are renamed; multi-output graphs stay tuples."""
    scripted = torch.jit.script(_TwoReluOutputs().eval())
    graph = scripted.inlined_graph
    # TorchScript names are normally identifiers; a foreign producer may emit
    # a debug name that needs sanitising before it can become an FX placeholder.
    inputs = list(graph.inputs())
    inputs[1].setDebugName("bad-name")
    relu_outputs = [
        next(iter(node.outputs()))
        for node in graph.nodes()
        if node.kind() == "aten::relu"
    ]
    assert len(relu_outputs) == 2
    proxy = _RewrittenOutputsGraph(graph, relu_outputs)

    gm = _translate_torchscript_static(_FakeScriptGraph(proxy))  # type: ignore[arg-type]
    a, b = torch.tensor(-1.0), torch.tensor(-2.0)
    with torch.no_grad():
        out = gm(a, b)
    assert isinstance(out, tuple) and len(out) == 2
    assert torch.equal(out[0], torch.relu(a)) and torch.equal(out[1], torch.relu(b))
    assert [node.target for node in gm.graph.nodes if node.op == "placeholder"] == [
        "arg_0",
        "y_1",
    ]


class _OnlyBufferExport(nn.Module):
    """Export keeps a nested buffer without any parameters on its owner."""

    def __init__(self) -> None:
        super().__init__()
        self.sub = nn.Module()
        self.sub.register_buffer("b", torch.randn(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sub.b


def test_unwrap_exported_program_creates_owner_for_nested_buffer() -> None:
    """A dotted exported buffer name must create its missing owner module."""
    torch.manual_seed(186)
    model = _OnlyBufferExport().eval()
    x = torch.randn(2, 4)
    ep = torch.export.export(model, (x,))
    gm = ingest_model(ep)
    assert hasattr(gm, "sub") and hasattr(gm.sub, "b")
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


class _OutOfOrderGraphModule(nn.Module):
    """Expose a nested module before its parent to exercise tree construction."""

    def __init__(self, graph: fx.Graph) -> None:
        super().__init__()
        self.deep = nn.Module()
        self.deep.inner = nn.Module()
        self._graph = graph

    @property
    def graph(self) -> fx.Graph:
        return self._graph

    def named_modules(self, *args, **kwargs):
        yield "", self
        yield "deep.inner", self.deep.inner
        yield "deep", self.deep


class _FakeExportedProgram:
    call_spec = None

    def __init__(self, module: _OutOfOrderGraphModule) -> None:
        self._module = module

    def module(self) -> _OutOfOrderGraphModule:
        return self._module


def test_unwrap_exported_program_builds_out_of_order_module_paths() -> None:
    """A child path seen before its parent still materialises the parent.

    Exported program module iteration is normally parent-first, but the tree
    builder must not depend on that ordering.
    """
    from markat.frontend.ingest import _unwrap_exported_program

    graph = fx.Graph()
    inner = graph.get_attr("deep.inner")
    graph.output(inner)
    fake = _FakeExportedProgram(_OutOfOrderGraphModule(graph))

    gm = _unwrap_exported_program(fake)  # type: ignore[arg-type]
    assert hasattr(gm, "deep") and hasattr(gm.deep, "inner")


def test_unwrap_exported_program_preserves_lifted_constants() -> None:
    """Inline torch.tensor(...) constants in ep.constants survive unwrapping."""

    class _SubWithConst(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.tensor([1.0, 2.0, 3.0, 4.0])

    class _OuterWithConst(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = _SubWithConst()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.sub(x) * torch.tensor(2.0)

    model = _OuterWithConst().eval()
    x = torch.randn(3, 4)
    ep = torch.export.export(model, (x,))
    assert ep.constants, "expected torch.export to lift inline tensor constants"

    gm = ingest_model(ep)
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)
    # Storage is shared (CoW) and every lifted constant resolves on gm.
    for const_name, const_val in ep.constants.items():
        if isinstance(const_val, torch.Tensor):
            resolved = gm.get_buffer(const_name)
            assert resolved.data_ptr() == const_val.data_ptr()

    # Non-tensor constants in ep.constants are also preserved.
    from markat.frontend.ingest import _unwrap_exported_program

    graph = fx.Graph()
    attr = graph.get_attr("nested.meta_const")
    graph.output(attr)
    fake = _FakeExportedProgram(_OutOfOrderGraphModule(graph))
    fake.constants = {"nested.meta_const": 42}  # type: ignore[attr-defined]
    fake_gm = _unwrap_exported_program(fake)  # type: ignore[arg-type]
    assert fake_gm.nested.meta_const == 42


def test_static_translation_handles_num_to_tensor_and_unpack() -> None:
    """Traced TorchScript graphs using x.size(0) (prim::NumToTensor) and unpack ops translate."""

    class _SizeAndSplit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b = x.size(0)
            y = self.fc(x).reshape(b, 2, 4)
            a, c = torch.split(y, 2, dim=2)
            return a + c

    torch.manual_seed(205)
    model = _SizeAndSplit().eval()
    x = torch.randn(3, 8)
    traced = torch.jit.trace(model, (x,))
    assert "prim::NumToTensor" in str(traced.inlined_graph)

    gm = _translate_torchscript_static(traced)
    with torch.no_grad():
        assert torch.allclose(traced(x), gm(x), atol=1e-6)
        # Verify dynamic batch size survives without hardcoding trace-time batch=3.
        x2 = torch.randn(5, 8)
        assert torch.allclose(model(x2), gm(x2), atol=1e-6)


def test_static_translation_unpack_of_node_value_emits_getitem() -> None:
    """ListUnpack whose source is an FX node (not a python tuple) emits getitem.

    ``y.chunk(...)`` traces to ``aten::chunk`` + ``prim::ListUnpack`` over the
    chunk node — the unpack source stays an FX node, so the translator must
    emit ``operator.getitem`` per output rather than index a python container.
    """

    class _ChunkUnpack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.fc(x)
            a, c = y.chunk(2, dim=1)
            return a + c

    torch.manual_seed(206)
    model = _ChunkUnpack().eval()
    x = torch.randn(3, 8)
    traced = torch.jit.trace(model, (x,))
    assert "prim::ListUnpack" in str(traced.inlined_graph)

    gm = _translate_torchscript_static(traced)
    with torch.no_grad():
        assert torch.allclose(traced(x), gm(x), atol=1e-6)
        x2 = torch.randn(5, 8)
        assert torch.allclose(model(x2), gm(x2), atol=1e-6)
    # the unpack emitted a real getitem node (the node-source branch)
    assert any(
        n.target is operator.getitem for n in gm.graph.nodes if n.op == "call_function"
    )


class _FakeTSValue:
    """TorchScript value stand-in: identity-keyed, named, optionally constant."""

    def __init__(self, name, ivalue=None) -> None:
        self._name = name
        self._ivalue = ivalue

    def debugName(self) -> str:
        return self._name

    def toIValue(self):
        return self._ivalue


class _FakeTSNode:
    """TorchScript node stand-in carrying its kind and its value lists."""

    def __init__(self, kind, inputs, outputs) -> None:
        self._kind = kind
        self._inputs = inputs
        self._outputs = outputs

    def kind(self) -> str:
        return self._kind

    def inputs(self):
        return list(self._inputs)

    def outputs(self):
        return list(self._outputs)


class _FakeTSGraph:
    """TorchScript graph stand-in over an explicit node list."""

    def __init__(self, inputs, nodes, outputs) -> None:
        self._inputs = inputs
        self._nodes = nodes
        self._outputs = outputs

    def inputs(self):
        return list(self._inputs)

    def nodes(self):
        return list(self._nodes)

    def outputs(self):
        return list(self._outputs)


def test_static_translation_tuple_construct_then_unpack_indexes_statically() -> None:
    """TupleUnpack over a TupleConstruct value takes the static python-tuple branch.

    Direct unit test of the translator's unpack handler on the node shape real
    TorchScript producers emit when a scripted submodule returns a tuple that
    the parent unpacks (``prim::TupleConstruct`` feeding ``prim::TupleUnpack``;
    verified reachable in ``inlined_graph``). Scripting eliminates LOCAL
    construct+unpack pairs, so no scripted local tuple can pin that shape —
    the fake pins the translator's contract instead: the construct maps to a
    python tuple and both unpack nodes read it directly, the outputs bind
    positionally, and no ``operator.getitem`` call_function node is emitted.
    """
    self_val = _FakeTSValue("self")
    x = _FakeTSValue("x")
    one = _FakeTSValue("c1", ivalue=1)
    t, tup, s, m, s2, u, out = (
        _FakeTSValue(name) for name in ("t", "tup", "s", "m", "s2", "u", "out")
    )
    graph = _FakeTSGraph(
        inputs=[self_val, x],
        nodes=[
            _FakeTSNode("prim::Constant", [], [one]),
            _FakeTSNode("aten::add", [x, one], [t]),
            _FakeTSNode("prim::TupleConstruct", [t, x], [tup]),
            _FakeTSNode("prim::TupleUnpack", [tup], [s, m]),
            _FakeTSNode("prim::TupleUnpack", [tup], [s2]),
            _FakeTSNode("aten::add", [s, m], [u]),
            _FakeTSNode("aten::mul", [s2, u], [out]),
        ],
        outputs=[out],
    )

    gm = _translate_torchscript_static(_FakeScriptGraph(graph))  # type: ignore[arg-type]

    # The unpack indexed the python tuple: no getitem node emitted at all.
    assert not [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is operator.getitem
    ]
    # Both unpacks bound the right element positionally: t = x + 1 flows from
    # tuple element 0 and x from element 1, so out = (x + 1) * ((x + 1) + x).
    for probe in (torch.tensor(2.0), torch.randn(3, 4)):
        with torch.no_grad():
            assert torch.allclose(gm(probe), (probe + 1.0) * ((probe + 1.0) + probe))



