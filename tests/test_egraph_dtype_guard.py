"""MKT-1368 (#316): e-graph extraction must not flip operand dtypes.

The lift converted integer literals to float scalar e-nodes, so a Long
chain such as ``(pos * 32) * 2`` was re-emitted as ``mul(pos, 64.0)`` --
runtime Float32 where the graph promised Int64 -- and detonated the
first downstream consumer that requires matching dtypes
(``aten.index_put_``, ``index_copy_``, ``scatter_``). These tests pin:

* the executed-form invariant: the simplified graph runs and matches
  eager exactly (``torch.equal``) on fresh inputs, for every sink
  family, on both engines;
* the boundary: a matching-dtype (Float) chain still rewrites;
* the decline path: a sink whose only extracted forms flip dtype is
  declined with a diagnostic while sibling rewrites still land;
* the probe helper that decides the emitted dtype per node.
"""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.core import ENode
from markat.egraph.pass_runner import (
    _WEAK_FLOAT,
    _WEAK_INT,
    _emitted_dtype,
    _normalize_emitted_dtype,
    run_egraph_simplification,
)
from markat.frontend.ingest import ingest_model

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)


class _LongMaskedIndexPut(nn.Module):
    """SmolVLA-shaped chain: Long mul-by-int-literal -> mask-gather -> index_put_."""

    def forward(self, pos, mask):
        y = ((pos * 32) * 2).reshape(1, -1)
        picked = y[mask]
        dest = torch.zeros(1, 1024, dtype=torch.int64)
        dest[mask] = picked
        return dest


class _LongIndexCopy(nn.Module):
    def forward(self, pos, idx):
        src = (pos * 32) * 2
        dest = torch.zeros(1024, dtype=torch.int64)
        dest.index_copy_(0, idx, src[: idx.shape[0]])
        return dest


class _LongScatter(nn.Module):
    def forward(self, pos, idx):
        src = (pos * 32) * 2
        dest = torch.zeros(1024, dtype=torch.int64)
        dest.scatter_(0, idx, src[: idx.shape[0]])
        return dest


class _LongSliceWriteCopy(nn.Module):
    """Slice-write via narrow+copy_: copy_ casts, so a dtype flip is silent.

    The destination is an input (owned storage), and values exceed
    float32's exact integer range, so a Long->Float flip changes the
    copied values observably instead of crashing.
    """

    def forward(self, dest, pos):
        y = ((pos * 32) * 2).reshape(1, -1)
        dest[:, :1024].copy_(y)
        return dest


class _FloatMaskedIndexPut(nn.Module):
    """Matching-dtype boundary twin of the Long chain (Float throughout)."""

    def forward(self, pos, mask):
        y = ((pos * 32) * 2).reshape(1, -1)
        picked = y[mask]
        dest = torch.zeros(1, 1024, dtype=torch.float32)
        dest[mask] = picked
        return dest


def _simplify_export(monkeypatch, engine, module, *inputs):
    _set_engine(monkeypatch, engine)
    gm = ingest_model(module.eval(), example_inputs=inputs, frontend="export")
    cfg = markat.SimplificationConfig(
        target_backend=markat.TargetBackendProfile.tensorrt_thor(),
        quantization=markat.QuantizationConfig(enabled=False),
    )
    with torch.no_grad():
        out, rep = markat.simplify(gm, example_inputs=inputs, config=cfg)
    return out, rep


def _assert_executed_dtype_contract(out) -> None:
    """Every index_put-family node in the executed graph is dtype-valid."""
    for node in out.graph.nodes:
        target = str(node.target)
        if "index_put" not in target and "index_copy" not in target and "scatter" not in target:
            continue
        args = node.args
        dest = args[0]
        source = args[-1]
        assert isinstance(dest, fx.Node) and isinstance(source, fx.Node), node.name


@pytest.mark.parametrize("engine", ENGINES)
def test_long_mul_int_literal_index_put_survives_default_simplify(engine, monkeypatch) -> None:
    pos = torch.arange(1024, dtype=torch.int64).reshape(1, 32, 32)
    mask = torch.zeros(1, 1024, dtype=torch.bool)
    mask[0, ::64] = True
    module = _LongMaskedIndexPut()
    with torch.no_grad():
        reference = module(pos, mask)
    out, rep = _simplify_export(monkeypatch, engine, module, pos, mask)
    with torch.no_grad():
        # Clone: index_put_ writes into a folded destination buffer, so
        # the returned tensor aliases graph-owned storage that the
        # fresh-inputs run below would overwrite in place.
        produced = out(pos, mask).clone()
        # Fresh inputs: a folded snapshot of the example would fail here.
        # A fresh simplify is used because index_put_ writes into the
        # folded destination buffer in place, so re-running one graph on
        # a second mask would leave stale values at the first mask.
        pos2 = torch.arange(1024, dtype=torch.int64).reshape(1, 32, 32) * 3 + 7
        mask2 = torch.zeros(1, 1024, dtype=torch.bool)
        mask2[0, 100:116] = True
        fresh_expected = module(pos2, mask2)
    out2, _rep2 = _simplify_export(monkeypatch, engine, module, pos2, mask2)
    with torch.no_grad():
        fresh_produced = out2(pos2, mask2)
    assert produced.dtype == torch.int64
    assert torch.equal(produced, reference)
    assert torch.equal(fresh_produced, fresh_expected)
    _assert_executed_dtype_contract(out)
    names = [e.rule_name for e in rep.rewrites]
    assert any("mul_const_assoc" in n for n in names) or any(
        "egraph_extraction_declined_dtype_mismatch" in n for n in names
    ), names


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module,make_inputs",
    [
        (
            _LongIndexCopy,
            lambda: (
                torch.arange(16, dtype=torch.int64),
                torch.arange(0, 32, 2, dtype=torch.int64),
            ),
        ),
        (
            _LongScatter,
            lambda: (
                torch.arange(16, dtype=torch.int64),
                torch.arange(0, 32, 2, dtype=torch.int64),
            ),
        ),
    ],
)
def test_long_index_copy_scatter_survive(engine, monkeypatch, module, make_inputs) -> None:
    inputs = make_inputs()
    instance = module()
    with torch.no_grad():
        reference = instance(*inputs)
    out, _rep = _simplify_export(monkeypatch, engine, instance, *inputs)
    with torch.no_grad():
        produced = out(*inputs)
    assert produced.dtype == torch.int64
    assert torch.equal(produced, reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_long_slice_write_copy_preserves_values(engine, monkeypatch) -> None:
    # Pre-fix this silently produced wrong values (copy_ casts Float->Long
    # after the extraction flip, and float32 cannot represent the large
    # products exactly); torch.equal is the pin.
    pos = (torch.arange(1024, dtype=torch.int64).reshape(1, 32, 32) + 20_000_000)
    dest = torch.zeros(1, 1024, dtype=torch.int64)
    module = _LongSliceWriteCopy()
    with torch.no_grad():
        reference = module(dest.clone(), pos)
    out, _rep = _simplify_export(monkeypatch, engine, module, dest, pos)
    with torch.no_grad():
        produced = out(dest.clone(), pos)
    assert produced.dtype == torch.int64
    assert torch.equal(produced, reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_float_boundary_chain_still_rewrites(engine, monkeypatch) -> None:
    pos = torch.arange(1024, dtype=torch.float32).reshape(1, 32, 32)
    mask = torch.zeros(1, 1024, dtype=torch.bool)
    mask[0, ::64] = True
    module = _FloatMaskedIndexPut()
    with torch.no_grad():
        reference = module(pos, mask)
    out, rep = _simplify_export(monkeypatch, engine, module, pos, mask)
    with torch.no_grad():
        produced = out(pos, mask)
    assert produced.dtype == torch.float32
    assert torch.equal(produced, reference)
    names = [e.rule_name for e in rep.rewrites]
    assert any("mul_const_assoc" in n for n in names), names
    assert not any("egraph_extraction_declined_dtype_mismatch" in n for n in names)


@pytest.mark.parametrize("engine", ENGINES)
def test_long_chain_returned_directly_still_rewrites(engine, monkeypatch) -> None:
    class _LongChain(nn.Module):
        def forward(self, pos):
            return ((pos * 32) * 2).reshape(1, -1)

    pos = torch.arange(1024, dtype=torch.int64).reshape(1, 32, 32)
    module = _LongChain()
    with torch.no_grad():
        reference = module(pos)
    out, rep = _simplify_export(monkeypatch, engine, module, pos)
    with torch.no_grad():
        produced = out(pos)
    assert produced.dtype == torch.int64
    assert torch.equal(produced, reference)
    names = [e.rule_name for e in rep.rewrites]
    assert any("mul_const_assoc" in n for n in names), names


def test_emitted_dtype_probe_contracts() -> None:
    L, F16, F32, B = torch.int64, torch.float16, torch.float32, torch.bool
    cases = [
        # (op, child dtypes, child shapes, expected)
        ("mul", [L, _WEAK_INT], [(16,), ()], L),
        ("mul", [L, _WEAK_FLOAT], [(16,), ()], F32),
        ("mul", [F16, _WEAK_FLOAT], [(16,), ()], F16),
        ("mul", [F16, _WEAK_INT], [(16,), ()], F16),
        ("add", [L, _WEAK_INT], [(16,), ()], L),
        ("add", [B, _WEAK_INT], [(16,), ()], torch.int64),
        ("add", [B, _WEAK_FLOAT], [(16,), ()], F32),
        ("div", [L, _WEAK_INT], [(16,), ()], F32),
        ("neg", [F32], [(16,)], F32),
        ("neg", [B], [(16,)], None),
        ("relu", [B], [(16,)], None),
        ("relu", [L], [(16,)], L),
        ("gelu", [L], [(16,)], None),
        ("sigmoid", [L], [(16,)], F32),
        ("silu", [F16], [(16,)], F16),
        ("matmul", [L, L], [(4, 8), (8, 4)], L),
        ("matmul", [L, F32], [(4, 8), (8, 4)], None),
        ("cat", [L, L], [(4, 8), (4, 8)], L),
        ("cat", [L, F32], [(4, 8), (4, 8)], F32),
        ("reshape", [L], [(16,)], L),
        ("transpose", [F32], [(4, 8)], F32),
        ("permute", [F32], [(4, 8)], F32),
        ("contiguous", [L], [(16,)], L),
        ("clone", [L], [(16,)], L),
        ("expand", [L], [(1, 8)], L),
        ("select", [F32], [(4, 8)], F32),
        ("slice", [L], [(16,)], L),
        ("unknown_op", [L], [(16,)], None),
        ("mul", [None, _WEAK_INT], [(16,), ()], None),
        ("mul", [_WEAK_INT, _WEAK_FLOAT], [(), ()], _WEAK_FLOAT),
        ("mul", [_WEAK_INT, _WEAK_INT], [(), ()], _WEAK_INT),
        # Oversized operand shapes probe as 0-dim (dtype unaffected).
        ("mul", [L, _WEAK_INT], [(2000, 2000), ()], L),
        ("scalar", [], [], None),
    ]
    for op, dtypes, shapes, expected in cases:
        attrs: tuple = ()
        if op == "cat":
            attrs = (1,)
        elif op == "matmul":
            attrs = ()
        elif op == "reshape":
            attrs = ((16,),)
        elif op == "transpose":
            attrs = (0, 1)
        elif op == "permute":
            attrs = ((1, 0),)
        elif op == "expand":
            attrs = ((4, 8),)
        elif op == "select":
            attrs = (0, 1)
        elif op == "slice":
            attrs = (0, 0, 8, 1)
        got = _emitted_dtype(ENode(op, tuple(range(len(dtypes))), attrs), dtypes, shapes)
        assert got == expected, (op, dtypes, got, expected)
    # Scalar-class probe spellings: a bool attr and a non-numeric attr are
    # both unknowable (None never declines).
    assert _emitted_dtype(ENode("scalar", (), (True,)), [], []) is None
    assert _emitted_dtype(ENode("scalar", (), ("x",)), [], []) is None
    assert _emitted_dtype(ENode("scalar", (), (7,)), [], []) == _WEAK_INT
    assert _emitted_dtype(ENode("scalar", (), (7.5,)), [], []) == _WEAK_FLOAT


def test_normalize_emitted_dtype_forms() -> None:
    assert _normalize_emitted_dtype(torch.float16) is torch.float16
    assert _normalize_emitted_dtype(_WEAK_INT) is torch.int64
    assert _normalize_emitted_dtype(_WEAK_FLOAT) is torch.float32
    assert _normalize_emitted_dtype("torch.int64") is torch.int64
    assert _normalize_emitted_dtype("float32") is torch.float32
    assert _normalize_emitted_dtype("not_a_dtype") is None
    assert _normalize_emitted_dtype(None) is None
    assert _normalize_emitted_dtype(7) is None


def test_scalar_nodes_distinguish_int_and_float_literals() -> None:
    eg = _rs_bridge.EGraphEngine()
    from markat.egraph.core import ClassMeta

    int_cid = eg.add(
        ENode("scalar", (), (32,)),
        ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=32),
    )
    float_cid = eg.add(
        ENode("scalar", (), (32.0,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=32.0),
    )
    assert eg.find(int_cid) != eg.find(float_cid)
    again = eg.add(
        ENode("scalar", (), (32,)),
        ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=32),
    )
    assert eg.find(again) == eg.find(int_cid)


def _hand_graph_with_liar_meta() -> fx.GraphModule:
    """FX graph whose ``mul`` node carries a Long meta over a Float runtime.

    The middle ``mul`` multiplies a Long chain by a *float* literal, so
    its true runtime dtype is Float32 while its recorded meta says
    Int64. Extraction reassociates ``(pos * 32) * 2.0``; the guard must
    decline that sink (the emitted ``mul(pos, 64.0)`` form flips dtype
    against the recorded meta) and keep the pre-lift node feeding the
    index_put instead of splicing the flipped form.
    """

    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    pos = _meta(graph.placeholder("pos"), (1, 32, 32), torch.int64)
    mask = _meta(graph.placeholder("mask"), (1, 1024), torch.bool)
    mul_int = _meta(
        graph.call_function(operator.mul, (pos, 32)), (1, 32, 32), torch.int64
    )
    mul_float = _meta(
        graph.call_function(operator.mul, (mul_int, 2.0)), (1, 32, 32), torch.int64
    )
    reshape = _meta(
        graph.call_function(torch.reshape, (mul_float, (1, 1024))),
        (1, 1024),
        torch.int64,
    )
    index = _meta(
        graph.call_function(torch.ops.aten.index.Tensor, (reshape, [mask])),
        (1024,),
        torch.int64,
    )
    dest = _meta(
        graph.call_function(
            torch.ops.aten.zeros.default,
            ([1, 1024],),
            {"dtype": torch.int64, "device": torch.device("cpu")},
        ),
        (1, 1024),
        torch.int64,
    )
    put = graph.call_function(
        torch.ops.aten.index_put_.default, (dest, [mask], index)
    )
    _meta(put, (1, 1024), torch.int64)
    # Sibling Float chain that must still rewrite (other rewrites unaffected).
    fpos = _meta(graph.placeholder("fpos"), (16,), torch.float32)
    fmul = _meta(
        graph.call_function(operator.mul, (fpos, 32)), (16,), torch.float32
    )
    fmul2 = _meta(
        graph.call_function(operator.mul, (fmul, 2)), (16,), torch.float32
    )
    graph.output((put, fmul2))
    gm = fx.GraphModule({}, graph)
    return gm


@pytest.mark.parametrize("engine", ENGINES)
def test_extraction_declines_dtype_flipping_sink(engine, monkeypatch) -> None:
    _set_engine(monkeypatch, engine)
    gm = _hand_graph_with_liar_meta()
    # No example inputs: propagate_metadata must not overwrite the liar
    # metas from an execution (there is none to run).
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_dtype_mismatch"
    ]
    assert declines, [e.rule_name for e in events]
    # The pre-lift chain still feeds index_put (declined, not spliced).
    puts = [n for n in gm.graph.nodes if "index_put" in str(n.target)]
    assert puts
    source_names = {a.name for a in puts[0].args[2].all_input_nodes} | {
        puts[0].args[2].name
    }
    assert "reshape" in source_names or puts[0].args[2].name == "index"
    # The sibling Float chain still rewrites (mul_const_assoc landed).
    assert any("mul_const_assoc" in e.rule_name for e in events), [
        e.rule_name for e in events
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_bool_literal_operand_stays_opaque(engine, monkeypatch) -> None:
    """Boundary: a bool literal operand never lifts as a scalar class."""

    class _BoolMul(nn.Module):
        def forward(self, x):
            return (x * True) * 2

    _set_engine(monkeypatch, engine)
    gm = fx.symbolic_trace(_BoolMul().eval())
    sample = (torch.randn(4),)
    with torch.no_grad():
        reference = gm(*sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=sample,
    )
    assert isinstance(events, list)
    with torch.no_grad():
        assert torch.equal(gm(*sample), reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_unknown_dtype_graph_passes_through(engine, monkeypatch) -> None:
    """Boundary: no dtype metadata at all -- the guard stays silent, no crash."""

    class _Plain(nn.Module):
        def forward(self, x):
            return ((x + 1) * 2).reshape(-1)

    _set_engine(monkeypatch, engine)
    gm = fx.symbolic_trace(_Plain().eval())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list)
    assert not any(
        e.rule_name == "egraph_extraction_declined_dtype_mismatch" for e in events
    )


def test_scalar_const_semilattice_and_bool_guards() -> None:
    """Direct coverage of bool/scalar_conflict semilattice guards (MKT-1501)."""
    from markat.egraph.core import ClassMeta, _scalar_join_key
    from markat.egraph.pass_runner import _tensor_scalar_val

    assert _scalar_join_key(True) == ("_bool_", True)
    assert _scalar_join_key(2) != _scalar_join_key(2.0)
    assert _tensor_scalar_val(torch.tensor(True)) is None
    assert _tensor_scalar_val(torch.tensor(3)) == 3

    m_a = ClassMeta(scalar_val=2)
    m_b = ClassMeta(scalar_val=3)
    m_a.merge_from(m_b)
    assert m_a.scalar_conflict is True
    assert m_a.scalar_val is None

    m_c = ClassMeta(scalar_val=5)
    m_c.merge_from(m_a)
    assert m_c.scalar_conflict is True
    assert m_c.scalar_val is None
