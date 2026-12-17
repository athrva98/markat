"""MKT-1381 slice 1 (#331): dtype/shape conflict lattice on ClassMeta.

``ClassMeta.merge_from`` used to be first-wins: merging a float32 class
with an int64 class (or a ``(2, 3)`` class with a ``(4, 3)`` class)
silently discarded the later dtype/shape, so the merged class claimed a
single concrete contract it did not have -- the merge-time twin of the
#316 extraction flip MKT-1368 guards at splice. These tests pin:

* conflicting concrete dtypes (and shapes) poison the merged class with
  a recorded reason, on every merge path (``merge``, hashcons ``add``,
  a dtype-blind custom rule under ``saturate``, and congruence
  ``rebuild``), in both engines;
* the poison is monotone: once poisoned, a class stays poisoned through
  later merges and rebuilds;
* benign joins are unchanged: unknown + concrete adopts the concrete
  value in either order, and agreeing concrete values stay clean;
* extraction composes with the MKT-1368 guard: a sink whose extracted
  subtree contains a dtype-poisoned class is declined with a diagnostic
  naming the conflict, while a clean sibling sink still rewrites;
* shape conflicts are recorded with their reason but do not decline
  extraction (shape stamps at current producers are provenance-
  inconsistent -- measured on the corpus, see ``ClassMeta.conflict``);
* a class conflicting on BOTH shape and dtype (in one merge, in either
  sequential order, or by inheriting one poison and discovering the
  other) records the dtype reason: dtype poison dominates shape poison
  (MKT-1397), while single-kind reasons stay byte-identical.
"""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx

from markat.egraph import _rs_bridge
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode, derived_const_bounds
from markat.egraph import pass_runner
from markat.egraph.pass_runner import AlgebraicConfig, HardwareProfile, run_egraph_simplification

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    return make_egraph()


def _meta_of(eg, cid):
    return eg.classes[eg.find(cid)].meta


@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_conflict_poisons_merged_class(engine, monkeypatch) -> None:
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("fa",)), ClassMeta(shape=(4,), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("ib",)), ClassMeta(shape=(4,), dtype=torch.int64))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict is not None
    assert "dtype" in meta.conflict
    assert "float32" in meta.conflict
    assert "int64" in meta.conflict


@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_conflict_poisons_via_hashcons_add(engine, monkeypatch) -> None:
    eg = _set_engine(monkeypatch, engine)
    node = ENode("leaf", (), ("x",))
    a = eg.add(node, ClassMeta(shape=(4,), dtype=torch.float32))
    again = eg.add(node, ClassMeta(shape=(4,), dtype=torch.int64))
    assert eg.find(again) == eg.find(a)
    meta = _meta_of(eg, a)
    assert meta.conflict is not None
    assert "float32" in meta.conflict and "int64" in meta.conflict


@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_conflict_via_dtype_blind_rule(engine, monkeypatch) -> None:
    """Merging an int64 class into a float32 class poisons it at merge
    time (the #316 class, caught by the lattice).

    The custom-rule API that originally drove this is deleted; the merge
    is driven directly here, which is the same lattice entry point the
    saturate pending-merge pass uses.
    """
    eg = _set_engine(monkeypatch, engine)
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(4,), dtype=torch.float32))
    matched = eg.add(ENode("mul", (x, x)), ClassMeta(shape=(4,), dtype=torch.float32))
    other = eg.add(
        ENode("leaf", (), ("blind_int",)),
        ClassMeta(shape=(4,), dtype=torch.int64),
    )
    eg.merge(matched, other)
    meta = _meta_of(eg, matched)
    assert meta.conflict is not None
    assert "float32" in meta.conflict and "int64" in meta.conflict


@pytest.mark.parametrize("engine", ENGINES)
def test_shape_conflict_poisons_merged_class(engine, monkeypatch) -> None:
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("a",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("b",)), ClassMeta(shape=(4, 3), dtype=torch.float32))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict is not None
    assert "shape" in meta.conflict
    assert "(2, 3)" in meta.conflict
    assert "(4, 3)" in meta.conflict


@pytest.mark.parametrize("engine", ENGINES)
def test_single_kind_conflict_reasons_byte_identical(engine, monkeypatch) -> None:
    """MKT-1397 boundary pin: single-kind reasons keep their pre-fix
    byte-identical formats (and operand order follows the survivor) in
    both engines, so corpus pins and diagnostics do not shift."""
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("da",)), ClassMeta(shape=(4,), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("db",)), ClassMeta(shape=(4,), dtype=torch.int64))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict == "dtype conflict: torch.float32 vs torch.int64"
    assert meta.dtype_conflict
    c = eg.add(ENode("leaf", (), ("dc",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    d = eg.add(ENode("leaf", (), ("dd",)), ClassMeta(shape=(4, 3), dtype=torch.float32))
    eg.merge(c, d)
    meta = _meta_of(eg, c)
    assert meta.conflict == "shape conflict: (2, 3) vs (4, 3)"
    assert not meta.dtype_conflict
    # Reversed survivor order swaps the named operands, nothing else.
    e = eg.add(ENode("leaf", (), ("de",)), ClassMeta(shape=(4,), dtype=torch.int64))
    f = eg.add(ENode("leaf", (), ("df",)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg.merge(e, f)
    assert _meta_of(eg, e).conflict == "dtype conflict: torch.int64 vs torch.float32"
    g = eg.add(ENode("leaf", (), ("dg",)), ClassMeta(shape=(4, 3), dtype=torch.float32))
    h = eg.add(ENode("leaf", (), ("dh",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    eg.merge(g, h)
    assert _meta_of(eg, g).conflict == "shape conflict: (4, 3) vs (2, 3)"


@pytest.mark.parametrize("engine", ENGINES)
def test_double_conflict_dtype_dominates_shape(engine, monkeypatch) -> None:
    """MKT-1397: one merge conflicting on BOTH shape and dtype records
    the dtype reason (pre-fix the shape check ran first and masked the
    dtype poison, so ``dtype_conflict`` read False and the extraction
    decline never fired). Stored shape/dtype stay first-wins."""
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("da",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("ib",)), ClassMeta(shape=(4, 3), dtype=torch.int64))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict == "dtype conflict: torch.float32 vs torch.int64"
    assert meta.dtype_conflict
    assert meta.shape == (2, 3)
    assert meta.dtype == torch.float32
    # Reverse merge order: the dtype reason still dominates.
    c = eg.add(ENode("leaf", (), ("dc",)), ClassMeta(shape=(4, 3), dtype=torch.int64))
    d = eg.add(ENode("leaf", (), ("fd",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    eg.merge(c, d)
    meta = _meta_of(eg, c)
    assert meta.conflict == "dtype conflict: torch.int64 vs torch.float32"
    assert meta.dtype_conflict
    assert meta.shape == (4, 3)
    assert meta.dtype == torch.int64


@pytest.mark.parametrize("engine", ENGINES)
def test_double_conflict_sequential_both_orders(engine, monkeypatch) -> None:
    """MKT-1397 sequential double conflict: shape poison first, then a
    dtype conflict against the stored dtype must upgrade the stored
    reason to the dtype reason; dtype poison first, then a shape
    conflict must leave the dtype reason byte-identical (first dtype
    reason wins, never downgraded to shape)."""
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("sa",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("sb",)), ClassMeta(shape=(4, 3), dtype=torch.float32))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict == "shape conflict: (2, 3) vs (4, 3)"
    assert not meta.dtype_conflict
    c = eg.add(ENode("leaf", (), ("sc",)), ClassMeta(shape=(2, 3), dtype=torch.int64))
    eg.merge(a, c)
    meta = _meta_of(eg, a)
    assert meta.conflict == "dtype conflict: torch.float32 vs torch.int64"
    assert meta.dtype_conflict
    # Reverse order.
    x = eg.add(ENode("leaf", (), ("xa",)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    y = eg.add(ENode("leaf", (), ("yb",)), ClassMeta(shape=(2, 3), dtype=torch.int64))
    eg.merge(x, y)
    assert _meta_of(eg, x).conflict == "dtype conflict: torch.float32 vs torch.int64"
    z = eg.add(ENode("leaf", (), ("za",)), ClassMeta(shape=(4, 3), dtype=torch.float32))
    eg.merge(x, z)
    meta = _meta_of(eg, x)
    assert meta.conflict == "dtype conflict: torch.float32 vs torch.int64"
    assert meta.dtype_conflict
    assert meta.shape == (2, 3)


@pytest.mark.parametrize("engine", ENGINES)
def test_double_conflict_inherited_dtype_dominates(engine, monkeypatch) -> None:
    """MKT-1397 inheritance: merging a shape-poisoned class with a
    dtype-poisoned class (concrete values agreeing, so only the
    inherited reasons compete) records the dtype reason in both merge
    orders; inheriting a shape reason while a concrete dtype conflict
    is discovered in the same merge likewise records the dtype reason."""
    for shape_survivor_first in (True, False):
        eg = _set_engine(monkeypatch, engine)
        sa = eg.add(
            ENode("leaf", (), ("sa",)), ClassMeta(shape=(2, 3), dtype=torch.float32)
        )
        sb = eg.add(
            ENode("leaf", (), ("sb",)), ClassMeta(shape=(4, 3), dtype=torch.float32)
        )
        eg.merge(sa, sb)
        assert _meta_of(eg, sa).conflict == "shape conflict: (2, 3) vs (4, 3)"
        da = eg.add(
            ENode("leaf", (), ("da",)), ClassMeta(shape=(2, 3), dtype=torch.float32)
        )
        db = eg.add(
            ENode("leaf", (), ("db",)), ClassMeta(shape=(2, 3), dtype=torch.int64)
        )
        eg.merge(da, db)
        dtype_reason = _meta_of(eg, da).conflict
        assert dtype_reason == "dtype conflict: torch.float32 vs torch.int64"
        if shape_survivor_first:
            eg.merge(sa, da)
        else:
            eg.merge(da, sa)
        meta = _meta_of(eg, sa)
        assert meta.conflict == dtype_reason, shape_survivor_first
        assert meta.dtype_conflict
    # Inherited shape poison + concrete dtype disagreement, one merge.
    eg = _set_engine(monkeypatch, engine)
    clean = eg.add(
        ENode("leaf", (), ("ca",)), ClassMeta(shape=(2, 3), dtype=torch.int64)
    )
    sa = eg.add(
        ENode("leaf", (), ("sa2",)), ClassMeta(shape=(4, 3), dtype=torch.float32)
    )
    sb = eg.add(
        ENode("leaf", (), ("sb2",)), ClassMeta(shape=(2, 3), dtype=torch.float32)
    )
    eg.merge(sa, sb)
    assert _meta_of(eg, sa).conflict == "shape conflict: (4, 3) vs (2, 3)"
    eg.merge(clean, sa)
    meta = _meta_of(eg, clean)
    assert meta.conflict == "dtype conflict: torch.int64 vs torch.float32"
    assert meta.dtype_conflict


@pytest.mark.parametrize("engine", ENGINES)
def test_benign_joins_stay_clean(engine, monkeypatch) -> None:
    eg = _set_engine(monkeypatch, engine)
    # unknown + concrete adopts concrete (both orders), agreeing concrete
    # values merge clean -- the pre-lattice behaviour, pinned.
    cases = [
        (None, torch.float32, torch.float32),
        (torch.float32, None, torch.float32),
        (torch.float32, torch.float32, torch.float32),
    ]
    for idx, (da, db, expected) in enumerate(cases):
        a = eg.add(ENode("leaf", (), (f"a{idx}",)), ClassMeta(shape=(4,), dtype=da))
        b = eg.add(ENode("leaf", (), (f"b{idx}",)), ClassMeta(shape=(4,), dtype=db))
        eg.merge(a, b)
        meta = _meta_of(eg, a)
        assert meta.conflict is None, (da, db, meta.conflict)
        assert meta.dtype == expected
    # shape unknown + concrete, and all-unknown dtype.
    a = eg.add(ENode("leaf", (), ("sa",)), ClassMeta(dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("sb",)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg.merge(a, b)
    meta = _meta_of(eg, a)
    assert meta.conflict is None
    assert meta.shape == (4,)
    c = eg.add(ENode("leaf", (), ("na",)), ClassMeta(shape=(4,)))
    d = eg.add(ENode("leaf", (), ("nb",)), ClassMeta(shape=(4,)))
    eg.merge(c, d)
    meta = _meta_of(eg, c)
    assert meta.conflict is None
    assert meta.dtype is None


@pytest.mark.parametrize("engine", ENGINES)
def test_poison_is_monotone_through_merge_and_rebuild(engine, monkeypatch) -> None:
    eg = _set_engine(monkeypatch, engine)
    a = eg.add(ENode("leaf", (), ("fa",)), ClassMeta(shape=(4,), dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("ib",)), ClassMeta(shape=(4,), dtype=torch.int64))
    pa = eg.add(ENode("add", (a, a)), ClassMeta(shape=(4,), dtype=torch.float32))
    pb = eg.add(ENode("add", (b, b)), ClassMeta(shape=(4,), dtype=torch.int64))
    eg.merge(a, b)
    first_reason = _meta_of(eg, a).conflict
    assert first_reason is not None
    eg.rebuild()
    # Congruence merged the parents; poison reached them via rebuild's
    # merge path and the original class stayed poisoned.
    assert _meta_of(eg, a).conflict == first_reason
    assert _meta_of(eg, pa).conflict is not None
    assert _meta_of(eg, pa).conflict == _meta_of(eg, pb).conflict
    # A later clean merge does not clear the poison.
    c = eg.add(ENode("leaf", (), ("fc",)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg.merge(a, c)
    eg.rebuild()
    assert _meta_of(eg, a).conflict == first_reason


def _hand_graph_with_conflicting_duplicate(kind: str) -> fx.GraphModule:
    """FX graph whose two identical ``mul(pos, 2)`` nodes carry conflicting
    stamped metas (dtype twin: int64 vs float32; shape twin: (16,) vs
    (32,); double twin: (32,) AND float32). Lift hashconns them onto one
    class, so the lattice poisons that class at merge time. A clean float
    sibling chain still triggers a standard rule so the splice path is
    reached."""
    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    pos = _meta(graph.placeholder("pos"), (16,), torch.int64)
    mul_int = _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.int64)
    if kind == "dtype":
        _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.float32)
    elif kind == "double":
        _meta(graph.call_function(operator.mul, (pos, 2)), (32,), torch.float32)
    else:
        _meta(graph.call_function(operator.mul, (pos, 2)), (32,), torch.int64)
    fpos = _meta(graph.placeholder("fpos"), (16,), torch.float32)
    fmul = _meta(graph.call_function(operator.mul, (fpos, 32)), (16,), torch.float32)
    fmul2 = _meta(graph.call_function(operator.mul, (fmul, 2)), (16,), torch.float32)
    graph.output((mul_int, fmul2))
    return fx.GraphModule({}, graph)


def _hand_graph_shared_clean_and_poisoned() -> fx.GraphModule:
    """Sink subtree sharing one clean class twice beside the poisoned
    duplicate-mul class: ``add(add(P, S), S)`` with ``S`` a clean float
    chain. The decline walk visits ``S`` twice (dedupe branch) before
    reaching ``P`` and must still emit exactly one diagnostic."""
    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    pos = _meta(graph.placeholder("pos"), (16,), torch.int64)
    mul_int = _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.int64)
    _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.float32)
    fpos = _meta(graph.placeholder("fpos"), (16,), torch.float32)
    fmul = _meta(graph.call_function(operator.mul, (fpos, 32)), (16,), torch.float32)
    s = _meta(graph.call_function(operator.mul, (fmul, 2)), (16,), torch.float32)
    b = _meta(graph.call_function(operator.add, (mul_int, s)), (16,), torch.float32)
    sink = _meta(graph.call_function(operator.add, (b, s)), (16,), torch.float32)
    graph.output((sink,))
    return fx.GraphModule({}, graph)


@pytest.mark.parametrize("engine", ENGINES)
def test_extraction_declines_dtype_poisoned_sink(engine, monkeypatch) -> None:
    _set_engine(monkeypatch, engine)
    # Fixture premise (same hand-stamped liar metas as the MKT-1368 hand
    # graph): propagate_metadata would overwrite the stamped metas with
    # inferred ones, erasing the conflict before lift. The invariant
    # under test is the lattice + splice decline, not propagation.
    monkeypatch.setattr(
        pass_runner,
        "propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    gm = _hand_graph_with_conflicting_duplicate("dtype")
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_class_conflict"
    ]
    assert declines, [e.rule_name for e in events]
    description = declines[0].description
    assert "dtype" in description
    assert "float32" in description and "int64" in description
    # The clean sibling sink still rewrites (mul_const_assoc landed).
    assert any("mul_const_assoc" in e.rule_name for e in events), [
        e.rule_name for e in events
    ]
    # No dtype-mismatch decline fires for the poisoned sink: the lattice
    # reason is the diagnostic.
    assert not any(
        e.rule_name == "egraph_extraction_declined_dtype_mismatch" for e in events
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_poisoned_shared_subtree_declines_once(engine, monkeypatch) -> None:
    """The conflict-reason walk dedupes shared classes (a clean sibling
    class visited twice must not shadow the poisoned class deeper in
    the subtree) and the sink gets exactly one diagnostic."""
    _set_engine(monkeypatch, engine)
    monkeypatch.setattr(
        pass_runner,
        "propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    gm = _hand_graph_shared_clean_and_poisoned()
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_class_conflict"
    ]
    assert len(declines) == 1, [e.rule_name for e in events]
    assert "float32" in declines[0].description
    assert "int64" in declines[0].description


def _hand_graph_zero_trigger_shared_poisoned_sinks() -> fx.GraphModule:
    """Zero-trigger island with two sinks over one poisoned class.

    ``add``/``add_1`` are both graph outputs, so both are sinks of the
    single island containing the duplicate-mul class, and ``add_1``
    reaches the poisoned class twice (directly and through ``add``).
    No standard rule fires anywhere in the island -- a lone
    ``mul(pos, 2)`` beside ``add``\\ s over a leaf -- so the island never
    reaches the splicer (the MKT-1390 gap, where the pre-island
    whole-graph driver still saw the clean sibling's rule fire and
    declined this sink through the splice guard)."""
    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    pos = _meta(graph.placeholder("pos"), (16,), torch.int64)
    mul_int = _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.int64)
    _meta(graph.call_function(operator.mul, (pos, 2)), (16,), torch.float32)
    q = _meta(graph.placeholder("q"), (16,), torch.int64)
    a = _meta(graph.call_function(operator.add, (mul_int, q)), (16,), torch.int64)
    b = _meta(graph.call_function(operator.add, (a, mul_int)), (16,), torch.int64)
    graph.output((a, b))
    return fx.GraphModule({}, graph)


@pytest.mark.parametrize("engine", ENGINES)
def test_zero_trigger_island_poisoned_sinks_decline_once(engine, monkeypatch) -> None:
    """A dtype-poisoned sink in an island that triggers zero rules keeps
    its pre-lift form *with* the class-conflict diagnostic (previously
    lost at the island driver's no-trigger ``continue``): exactly one
    event for the deduped reason, naming the first sink in graph order,
    and the island's graph is unchanged and executes identically."""
    _set_engine(monkeypatch, engine)
    monkeypatch.setattr(
        pass_runner,
        "propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    gm = _hand_graph_zero_trigger_shared_poisoned_sinks()
    pos = torch.arange(16, dtype=torch.int64)
    q = torch.ones(16, dtype=torch.int64)
    with torch.no_grad():
        expected = [t.clone() for t in gm(pos, q)]

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )

    # Exactly one diagnostic in total: no accepted rewrite, no
    # dtype-mismatch decline -- the lattice reason is the diagnostic.
    assert [e.rule_name for e in events] == [
        "egraph_extraction_declined_class_conflict"
    ], [e.rule_name for e in events]
    decline = events[0]
    assert decline.target_nodes == ("add",)
    assert "Declined e-graph extraction for sink 'add'" in decline.description
    assert "dtype conflict" in decline.description
    assert "torch.int64" in decline.description
    assert "torch.float32" in decline.description
    assert decline.description.endswith("kept pre-lift form")
    # The island is spliced nowhere: every pre-lift call node still
    # feeds the output exactly as built (the dead duplicate mul is the
    # only node dead-code elimination removes), and values are exact.
    call_names = [
        n.name
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_method", "call_module")
    ]
    assert call_names == ["mul", "add", "add_1"]
    by_name = {n.name: n for n in gm.graph.nodes}
    assert [a.name for a in by_name["add_1"].args] == ["add", "mul"]
    output_args = by_name["output"].args[0]
    assert [a.name for a in output_args] == ["add", "add_1"]
    with torch.no_grad():
        produced = gm(pos, q)
    assert torch.equal(produced[0], expected[0])
    assert torch.equal(produced[1], expected[1])


@pytest.mark.parametrize("engine", ENGINES)
def test_double_conflict_sink_declines_extraction(engine, monkeypatch) -> None:
    """MKT-1397: a sink whose class conflicts on BOTH shape and dtype is
    declined with the dtype diagnostic (pre-fix only the shape reason
    was stored, ``dtype_conflict`` read False, and the sink spliced
    silently on this path). The clean sibling sink still rewrites."""
    _set_engine(monkeypatch, engine)
    monkeypatch.setattr(
        pass_runner,
        "propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    gm = _hand_graph_with_conflicting_duplicate("double")
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_class_conflict"
    ]
    assert declines, [e.rule_name for e in events]
    description = declines[0].description
    assert "dtype conflict" in description
    assert "float32" in description and "int64" in description
    assert any("mul_const_assoc" in e.rule_name for e in events), [
        e.rule_name for e in events
    ]
    assert not any(
        e.rule_name == "egraph_extraction_declined_dtype_mismatch" for e in events
    )


def test_sink_conflict_reason_double_conflict() -> None:
    """Consumer pin (MKT-1397): ``_sink_conflict_reason`` names the dtype
    reason for a double-conflicted class -- the stored reason itself is
    the dtype reason under dominance, so the prefix gate in
    ``dtype_conflict`` and the returned string stay consistent."""
    eg = make_egraph()
    a = eg.add(
        ENode("leaf", (), ("fa",)), ClassMeta(shape=(2, 3), dtype=torch.float32)
    )
    b = eg.add(
        ENode("leaf", (), ("ib",)), ClassMeta(shape=(4, 3), dtype=torch.int64)
    )
    eg.merge(a, b)
    reason = pass_runner._sink_conflict_reason(eg, {}, eg.find(a))
    assert reason is not None
    assert reason.startswith("dtype conflict:")
    assert "float32" in reason and "int64" in reason


def test_sink_conflict_reason_missing_selection_stays_silent() -> None:
    """Boundary (selection-walk contract, as in ``_selection_size``): a
    clean class absent from the selection yields ``None`` -- never a
    guessed decline -- a poisoned root names its reason regardless of
    the selection, and a shape-only conflict is not a dtype decline."""
    eg = make_egraph()
    clean = eg.add(
        ENode("leaf", (), ("x",)), ClassMeta(shape=(4,), dtype=torch.float32)
    )
    assert pass_runner._sink_conflict_reason(eg, {}, eg.find(clean)) is None

    a = eg.add(ENode("leaf", (), ("fa",)), ClassMeta(dtype=torch.float32))
    b = eg.add(ENode("leaf", (), ("ib",)), ClassMeta(dtype=torch.int64))
    eg.merge(a, b)
    reason = pass_runner._sink_conflict_reason(eg, {}, eg.find(a))
    assert reason is not None
    assert "dtype conflict" in reason
    assert "float32" in reason and "int64" in reason

    shape_a = eg.add(
        ENode("leaf", (), ("sa",)), ClassMeta(shape=(2, 3), dtype=torch.float32)
    )
    shape_b = eg.add(
        ENode("leaf", (), ("sb",)), ClassMeta(shape=(4, 3), dtype=torch.float32)
    )
    eg.merge(shape_a, shape_b)
    assert pass_runner._sink_conflict_reason(eg, {}, eg.find(shape_a)) is None


@pytest.mark.parametrize("engine", ENGINES)
def test_shape_conflict_recorded_but_extraction_not_declined(engine, monkeypatch) -> None:
    """Boundary pin (MKT-1381 corpus evidence): a shape-only conflict is
    recorded on the class but extraction still splices -- shape stamps
    at current producers are provenance-inconsistent, so shape conflict
    alone does not break the graph's dtype contract."""
    _set_engine(monkeypatch, engine)
    monkeypatch.setattr(
        pass_runner,
        "propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    gm = _hand_graph_with_conflicting_duplicate("shape")
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert not any(
        e.rule_name == "egraph_extraction_declined_class_conflict" for e in events
    ), [e.rule_name for e in events]
    # The clean sibling sink still rewrites.
    assert any("mul_const_assoc" in e.rule_name for e in events), [
        e.rule_name for e in events
    ]


def test_bridge_engine_classmeta_lattice_laws() -> None:
    """Lattice algebra on the bridge engine directly: join is
    commutative on poison (either order poisons with both values named),
    idempotent (re-merging the same value stays clean/poisoned alike),
    and absorbing (poison + anything = poison)."""
    eg = make_egraph()
    a = eg.add(ENode("leaf", (), ("a",)), ClassMeta(dtype=torch.int64))
    b = eg.add(ENode("leaf", (), ("b",)), ClassMeta(dtype=torch.float32))
    eg.merge(b, a)  # reversed order
    conflict = _meta_of(eg, a).conflict
    assert conflict is not None
    assert "float32" in conflict and "int64" in conflict
    # Idempotence: merging an equal-dtype class into a clean class and a
    # poisoned class into itself changes neither.
    eg2 = make_egraph()
    x = eg2.add(ENode("leaf", (), ("x",)), ClassMeta(dtype=torch.float32))
    y = eg2.add(ENode("leaf", (), ("y",)), ClassMeta(dtype=torch.float32))
    eg2.merge(x, y)
    assert _meta_of(eg2, x).conflict is None
    z = eg2.add(ENode("leaf", (), ("z",)), ClassMeta(dtype=torch.int64))
    eg2.merge(x, z)
    reason = _meta_of(eg2, x).conflict
    assert reason is not None
    eg2.merge(x, x)
    assert _meta_of(eg2, x).conflict == reason


def test_classmeta_merge_from_inherits_shape_poison_and_combines_bounds() -> None:
    """Direct lattice joins the engine paths delegate to ``merge_from``."""
    # Shape-only poison is inherited by a clean class (no dtype candidate).
    clean = ClassMeta(shape=(2, 3), dtype=torch.float32)
    poisoned = ClassMeta(
        shape=(4, 3), dtype=torch.float32, conflict="shape conflict: (4, 3) vs (2, 3)"
    )
    clean.merge_from(poisoned)
    assert clean.conflict == "shape conflict: (4, 3) vs (2, 3)"
    assert not clean.dtype_conflict
    # Two known const-bounds summaries combine conservatively: widest max,
    # smallest nonzero, zero-presence OR; scalar/const adopt from other.
    left = ClassMeta(const_bounds=(2.0, 1.0, False))
    right = ClassMeta(
        is_const=True, scalar_val=3.0, const_bounds=(5.0, 0.5, True)
    )
    left.merge_from(right)
    assert left.const_bounds == (5.0, 0.5, True)
    assert left.scalar_val == 3.0
    assert left.is_const is True
    # A lone known summary is kept when the other side has none.
    keeper = ClassMeta(const_bounds=(1.0, 1.0, False))
    keeper.merge_from(ClassMeta())
    assert keeper.const_bounds == (1.0, 1.0, False)


def test_enode_equality_contract_and_derived_const_bounds() -> None:
    node = ENode("scalar", (), (0.0,))
    assert node == node
    assert node == ENode("scalar", (), (0.0,))
    assert node != "scalar"
    assert node != ENode("scalar", (), (-0.0,))
    assert node != ENode("scalar", (), (0,))
    assert derived_const_bounds(ClassMeta(scalar_val=-2.5)) == (2.5, 2.5, False)
    assert derived_const_bounds(ClassMeta(scalar_val=0.0)) == (
        0.0,
        float("inf"),
        True,
    )
    assert derived_const_bounds(ClassMeta(const_bounds=(1.0, 2.0, True))) == (
        1.0,
        2.0,
        True,
    )
    assert derived_const_bounds(ClassMeta()) is None


def test_scalar_const_lattice_provenance_and_conflict_laws() -> None:
    """Slice 1 (#331 / MKT-1501): scalar const semilattice distinguishes int vs float,
    signed zeros, and is monotone/commutative/idempotent on conflict."""
    # int(2) vs float(2.0) have equal Python == value but distinct provenance.
    m_int = ClassMeta(shape=(), is_const=True, scalar_val=2)
    m_flt = ClassMeta(shape=(), is_const=True, scalar_val=2.0)
    m_int.merge_from(m_flt)
    assert m_int.scalar_conflict is True
    assert m_int.scalar_val is None

    # Monotonicity: once scalar_conflict is set, merging another scalar stays conflicted.
    m_int.merge_from(ClassMeta(shape=(), is_const=True, scalar_val=2))
    assert m_int.scalar_conflict is True
    assert m_int.scalar_val is None

    # Signed-zero conflict: +0.0 vs -0.0.
    m_pz = ClassMeta(shape=(), is_const=True, scalar_val=0.0)
    m_pz.merge_from(ClassMeta(shape=(), is_const=True, scalar_val=-0.0))
    assert m_pz.scalar_conflict is True
    assert m_pz.scalar_val is None

    # Idempotence: agreeing int scalars preserve exact int type.
    a = ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=4)
    b = ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=4)
    a.merge_from(b)
    assert not a.scalar_conflict
    assert a.scalar_val == 4 and type(a.scalar_val) is int

    # Bool provenance in _scalar_join_key is distinct from int(1).
    m_bool = ClassMeta(shape=(), is_const=True, scalar_val=True)
    m_one = ClassMeta(shape=(), is_const=True, scalar_val=1)
    m_bool.merge_from(m_one)
    assert m_bool.scalar_conflict is True
    assert m_bool.scalar_val is None


def test_tensor_scalar_val_preserves_int_and_declines_bool() -> None:
    """1-element tensor scalar extraction preserves int provenance (no float-stamping)."""
    t_int = torch.tensor(4, dtype=torch.int64)
    t_flt = torch.tensor(4.0, dtype=torch.float32)
    t_bool = torch.tensor(True, dtype=torch.bool)
    t_vec = torch.tensor([1, 2], dtype=torch.int64)
    t_complex = torch.tensor(1 + 2j, dtype=torch.complex64)

    v_int = pass_runner._tensor_scalar_val(t_int)
    v_flt = pass_runner._tensor_scalar_val(t_flt)
    assert v_int == 4 and type(v_int) is int
    assert v_flt == 4.0 and type(v_flt) is float
    assert pass_runner._tensor_scalar_val(t_bool) is None
    assert pass_runner._tensor_scalar_val(t_vec) is None
    assert pass_runner._tensor_scalar_val(t_complex) is None


def test_fallback_get_attr_const_uses_tensor_scalar_val() -> None:
    """Fallback-to-opaque-leaf path for get_attr constants uses _tensor_scalar_val
    for scalars and _tensor_const_bounds for non-scalar tensors."""
    class _Mod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c", torch.tensor(7, dtype=torch.int64))
            self.register_buffer("v", torch.tensor([1, 2], dtype=torch.int64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.c + self.v

    mod = _Mod().eval()
    gm = fx.symbolic_trace(mod)
    report = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=HardwareProfile(),
        restrict_nodes=set(),
    )
    assert report is not None
    res = gm(torch.tensor([10, 20], dtype=torch.int64))
    assert res.dtype == torch.int64
    assert torch.equal(res, torch.tensor([18, 29], dtype=torch.int64))


@pytest.mark.parametrize("engine", ENGINES)
def test_bridge_preserves_int64_scalar_provenance_and_poisons_float_merge(
    engine, monkeypatch
) -> None:
    """End-to-end Rust bridge: _sync_from_rust preserves int provenance on int64
    scalars (no float-stamping) and poisons dtype_conflict on float32 merge."""
    eg = _set_engine(monkeypatch, engine)
    i5 = eg.add(
        ENode("scalar", (), (-5,)),
        ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=-5),
    )
    eg._sync_from_rust()
    nodes = list(eg.classes[eg.find(i5)].nodes)
    assert nodes == [ENode("scalar", (), (-5,))]
    assert type(nodes[0].attrs[0]) is int
    meta = _meta_of(eg, i5)
    assert meta.scalar_val == -5 and type(meta.scalar_val) is int
    assert not meta.dtype_conflict

    # Merging with a float32 scalar (#316-class conflict) poisons dtype_conflict.
    f5 = eg.add(
        ENode("scalar", (), (-5.0,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=-5.0),
    )
    eg.merge(i5, f5)
    assert _meta_of(eg, i5).dtype_conflict

    # Untyped scalar e-node (dtype=None) still recovers int provenance from
    # raw_nodes, while an untyped non-scalar leaf keeps float.
    untyped_int = eg.add(
        ENode("scalar", (), (3,)),
        ClassMeta(shape=(), dtype=None, is_const=True, scalar_val=3),
    )
    untyped_flt = eg.add(
        ENode("leaf", (), ("u_flt",)),
        ClassMeta(shape=(), dtype=None, is_const=True, scalar_val=3.0),
    )
    eg._sync_from_rust()
    assert _meta_of(eg, untyped_int).scalar_val == 3
    assert type(_meta_of(eg, untyped_int).scalar_val) is int
    assert _meta_of(eg, untyped_flt).scalar_val == 3.0
    assert type(_meta_of(eg, untyped_flt).scalar_val) is float
