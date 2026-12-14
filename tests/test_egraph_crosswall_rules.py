# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1391 (GH#329 slice 2): cross-wall rules + template recipe-probe support.

Census of the real SmolVLA e-graph entry graphs (1391) that drives rule
selection:

* LayerNorm x75, all ``weight=bias=None``, ``normalized_shape=[768]``,
  ``eps=1e-06``, ``cudnn_enable=False``. Direct producer ``add`` (x75),
  direct consumers ``linear`` (x144 edges) and ``reshape`` (x3 + x1).
  The prefix-only reshapes ``(1, 1024, 768) -> (1, 32, 32, 768)`` commute
  with the norm; the suffix-merging ``(1, 1024, 768) -> (1, 32, 8, 3072)``
  must decline. No transpose/permute touches a LayerNorm directly.
* SDPA x36, ``scale=0.125``, bool mask. Every q/k/v producer is
  ``transpose[1, 2]`` (x36 each) and every consumer is ``transpose[1, 2]``
  or ``permute(0, 2, 1, 3)`` -- all swap head<->seq. That swap provably
  does not commute with SDPA (pinned by
  ``test_sdpa_seq_head_transpose_does_not_commute`` below), so the batch
  rules implemented here fire zero times on the real graph and the
  seq<->head separator is the named slice-3 scope.

Rules (soundness preconditions in ``rules.py``/``rules.rs`` comments):

* ``layer_norm_{transpose,permute,reshape}_outer``: a layout that only
  re-indexes the non-normalized (outer) axes commutes with LayerNorm.
* ``sdpa_{transpose,permute,reshape}_batch``: a layout that only
  re-indexes batch axes (applied congruently to q/k/v and a full-rank
  mask) commutes with SDPA. Causal SDPA declines outright: the
  mask/causal interaction is declining-guarded, never inherited.

Template probe: with ``resynthesize=False`` the whole-block ops now lift,
but the recipe builder maps an emitted whole-block step back to the
instance's own node only when its canonical operands are identical to a
pre-saturation original; a changed-operand whole-block step rejects the
recipe (deterministic per-instance fallback) instead of duplicating the
instance aten original as dead graph weight.
"""

from __future__ import annotations

import re

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.pass_runner import run_egraph_simplification
from markat.egraph.rules import build_standard_rules
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.passes.block_templates import (
    NO_REWRITE,
    HierarchicalStats,
    _build_recipe,
    run_hierarchical_egraph_simplification,
)

HAVE_RS = _rs_bridge.rust_extension_available()
_ENGINES = [] if _rs_bridge.require_rust_extension() else ["python"]
if HAVE_RS:
    _ENGINES.append("rust")
ENGINES = _ENGINES

_ATEN_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_ATEN_LN = torch.ops.aten.layer_norm.default
_RULES_RE = re.compile(r"applied (\d+) rule\(s\) \(([^)]*)\)")


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)


def _run_gm(monkeypatch, engine, gm, *sample):
    _set_engine(monkeypatch, engine)
    with torch.no_grad():
        reference = gm(*sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=tuple(sample),
    )
    with torch.no_grad():
        output = gm(*sample)
    return events, reference, output


def _triggered_names(events) -> set[str]:
    names: set[str] = set()
    for event in events:
        match = _RULES_RE.search(getattr(event, "description", "") or "")
        if match:
            names.update(n.strip() for n in match.group(2).split(",") if n.strip())
    return names


def _make_eg(engine: str):
    return _rs_bridge.EGraphEngine() if engine == "rust" else EGraph()


def _leaf(eg, name, shape, dtype=torch.float32):
    return eg.add(ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=dtype))


def _enodes(eg, op):
    return [
        node
        for cls in eg.classes.values()
        for node in cls.nodes
        if node.op == op
    ]


def _saturate(eg):
    triggered = eg.saturate(build_standard_rules())
    assert isinstance(triggered, list)
    return triggered


# ---------------------------------------------------------------------------
# LayerNorm outer-layout commutation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "layout_op,layout_attrs,layout_shape",
    [
        ("transpose", (0, 1), (6, 2, 8)),
        ("permute", ((1, 0, 2),), (6, 2, 8)),
        ("reshape", ((2, 3, 2, 8),), (2, 3, 2, 8)),
    ],
)
def test_layer_norm_outer_layout_commutes_in_saturation(
    engine, layout_op, layout_attrs, layout_shape
) -> None:
    eg = _make_eg(engine)
    x = _leaf(eg, "x", (2, 6, 8))
    w = _leaf(eg, "w", (8,))
    b = _leaf(eg, "b", (8,))
    ln = eg.add(
        ENode("layer_norm", (x, w, b), ((8,), 1e-5, 0)),
        ClassMeta(shape=(2, 6, 8), dtype=torch.float32),
    )
    eg.add(
        ENode(layout_op, (ln,), layout_attrs),
        ClassMeta(shape=layout_shape, dtype=torch.float32),
    )
    _saturate(eg)
    ln_nodes = _enodes(eg, "layer_norm")
    # The pushed form LN(layout(x), w, b) now exists alongside the original,
    # with the affine operands untouched.
    pushed = [n for n in ln_nodes if eg.find(n.args[0]) != eg.find(x)]
    assert pushed, f"no pushed layer_norm enode for {layout_op}"
    assert {eg.find(pushed[0].args[1]), eg.find(pushed[0].args[2])} == {
        eg.find(w),
        eg.find(b),
    }
    assert pushed[0].attrs == ((8,), 1e-5, 0)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "layout_op,layout_attrs,layout_shape",
    [
        # Transpose/permute touching the normalized (last) axis.
        ("transpose", (1, 2), (2, 8, 6)),
        ("permute", ((0, 2, 1),), (2, 8, 6)),
        # Reshape merging the normalized axis into the prefix.
        ("reshape", ((2, 48),), (2, 48)),
        # Reshape splitting the normalized axis out of the suffix.
        ("reshape", ((2, 6, 2, 4),), (2, 6, 2, 4)),
    ],
)
def test_layer_norm_suffix_layout_declines_in_saturation(
    engine, layout_op, layout_attrs, layout_shape
) -> None:
    eg = _make_eg(engine)
    x = _leaf(eg, "x", (2, 6, 8))
    ln = eg.add(
        ENode("layer_norm", (x,), ((8,), 1e-5, 0)),
        ClassMeta(shape=(2, 6, 8), dtype=torch.float32),
    )
    eg.add(
        ENode(layout_op, (ln,), layout_attrs),
        ClassMeta(shape=layout_shape, dtype=torch.float32),
    )
    _saturate(eg)
    ln_nodes = _enodes(eg, "layer_norm")
    assert len(ln_nodes) == 1
    assert ln_nodes[0].args == (eg.find(x),)


@pytest.mark.parametrize("engine", ENGINES)
def test_layer_norm_cudnn_enable_declines_outer_transpose(engine) -> None:
    """cudnn_enable=True selects a different kernel rounding; decline."""
    eg = _make_eg(engine)
    x = _leaf(eg, "x", (2, 6, 8))
    ln = eg.add(
        ENode("layer_norm", (x,), ((8,), 1e-5, 1)),
        ClassMeta(shape=(2, 6, 8), dtype=torch.float32),
    )
    eg.add(
        ENode("transpose", (ln,), (0, 1)),
        ClassMeta(shape=(6, 2, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert len(_enodes(eg, "layer_norm")) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_layer_norm_dtype_mismatch_declines(engine) -> None:
    """A hand-built enode whose class dtype disagrees with its input declines."""
    eg = _make_eg(engine)
    x = _leaf(eg, "x", (2, 6, 8), torch.float16)
    ln = eg.add(
        ENode("layer_norm", (x,), ((8,), 1e-5, 0)),
        ClassMeta(shape=(2, 6, 8), dtype=torch.float32),
    )
    eg.add(
        ENode("transpose", (ln,), (0, 1)),
        ClassMeta(shape=(6, 2, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert len(_enodes(eg, "layer_norm")) == 1


def test_layer_norm_symbolic_shape_declines_python_engine() -> None:
    import sympy

    eg = EGraph()
    x = _leaf(eg, "x", (sympy.Symbol("s0"), 6, 8))
    ln = eg.add(
        ENode("layer_norm", (x,), ((8,), 1e-5, 0)),
        ClassMeta(shape=(sympy.Symbol("s0"), 6, 8), dtype=torch.float32),
    )
    eg.add(
        ENode("transpose", (ln,), (0, 1)),
        ClassMeta(shape=(6, sympy.Symbol("s0"), 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert len(_enodes(eg, "layer_norm")) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_layer_norm_outer_layout_values_exact_end_to_end(monkeypatch, engine) -> None:
    class _LnOuter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8))
            self.b = nn.Parameter(torch.randn(8))

        def forward(self, x):
            y = F.layer_norm(x, (8,), self.w, self.b, 1e-5)
            return y.transpose(0, 1).reshape(3, 2, 2, 8).reshape(6, 2, 8) * 1.0

    torch.manual_seed(11)
    x = torch.randn(2, 6, 8)
    gm = fx.symbolic_trace(_LnOuter().eval())
    _events, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert torch.equal(output, reference)


# ---------------------------------------------------------------------------
# SDPA batch-layout commutation
# ---------------------------------------------------------------------------

_QKV_SHAPE = (2, 3, 4, 8)
_MASK_SHAPE = (2, 3, 4, 4)


def _sdpa_manifold(eg, *, causal=0, mask_shape=_MASK_SHAPE, k_shape=_QKV_SHAPE, v_shape=_QKV_SHAPE):
    # ``mask_shape`` last two extents must be broadcast-compatible with
    # (seq_q, seq_k) = (q[-2], k[-2]); fixtures pass matching shapes.
    q = _leaf(eg, "q", _QKV_SHAPE)
    k = _leaf(eg, "k", k_shape)
    v = _leaf(eg, "v", v_shape)
    args = [q, k, v]
    if mask_shape is not None:
        args.append(_leaf(eg, "m", mask_shape, torch.bool))
    out_shape = _QKV_SHAPE[:2] + (_QKV_SHAPE[2], v_shape[-1])
    node = eg.add(
        ENode("sdpa", tuple(args), (causal, 1, 0.5)),
        ClassMeta(shape=out_shape, dtype=torch.float32),
    )
    return q, k, v, (args[3] if len(args) > 3 else None), node, out_shape


def _pushed_sdpa_exists(eg, q) -> bool:
    return any(
        eg.find(n.args[0]) != eg.find(q) for n in _enodes(eg, "sdpa")
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "layout_op,layout_attrs,layout_shape,cid_shape",
    [
        ("transpose", (0, 1), (3, 2, 4, 8), (3, 2, 4, 8)),
        ("permute", ((1, 0, 2, 3),), (3, 2, 4, 8), (3, 2, 4, 8)),
        ("reshape", ((6, 4, 8),), (6, 4, 8), (6, 4, 8)),
    ],
)
def test_sdpa_batch_layout_commutes_in_saturation(
    engine, layout_op, layout_attrs, layout_shape, cid_shape
) -> None:
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(eg)
    eg.add(
        ENode(layout_op, (sdpa,), layout_attrs),
        ClassMeta(shape=cid_shape, dtype=torch.float32),
    )
    _saturate(eg)
    assert _pushed_sdpa_exists(eg, q)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_batch_layout_with_rank2_mask_and_broadcast_batch(engine) -> None:
    """Seq-only mask rides unchanged; broadcast (GQA-shaped) batch fires."""
    eg = _make_eg(engine)
    q, k, v, mask, sdpa, _out = _sdpa_manifold(
        eg, mask_shape=(4, 4), k_shape=(2, 1, 4, 8), v_shape=(2, 1, 4, 8)
    )
    eg.add(
        ENode("transpose", (sdpa,), (0, 1)),
        ClassMeta(shape=(3, 2, 4, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert _pushed_sdpa_exists(eg, q)
    pushed = [n for n in _enodes(eg, "sdpa") if eg.find(n.args[0]) != eg.find(q)]
    # The rank-2 mask operand is passed through untouched.
    assert eg.find(pushed[0].args[3]) == eg.find(mask)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "layout_op,layout_attrs,out_shape",
    [
        # The census separator: head<->seq swaps (never commutes).
        ("transpose", (1, 2), (2, 4, 3, 8)),
        ("permute", ((0, 2, 1, 3),), (2, 4, 3, 8)),
        # Reshape merging the seq axis out of the trailing pair.
        ("reshape", ((2, 3, 32),), (2, 3, 32)),
    ],
)
def test_sdpa_seq_head_layout_declines_in_saturation(engine, layout_op, layout_attrs, out_shape) -> None:
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(eg)
    eg.add(
        ENode(layout_op, (sdpa,), layout_attrs),
        ClassMeta(shape=out_shape, dtype=torch.float32),
    )
    _saturate(eg)
    assert not _pushed_sdpa_exists(eg, q)
    assert len(_enodes(eg, "sdpa")) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_causal_batch_layout_declines(engine) -> None:
    """Causal SDPA declines every batch rewrite (mask/causal re-derived:
    slice 2 does not inherit the slice-1 pass-through assumption)."""
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(eg, causal=1)
    eg.add(
        ENode("transpose", (sdpa,), (0, 1)),
        ClassMeta(shape=(3, 2, 4, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert not _pushed_sdpa_exists(eg, q)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_partial_rank_mask_declines(engine) -> None:
    """A mask with a partial batch rank (3 of 4 axes) declines: its batch
    axes cannot be aligned to the q batch axes from shape alone."""
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(eg, mask_shape=(3, 4, 5))
    eg.add(
        ENode("permute", (sdpa,), ((1, 0, 2, 3),)),
        ClassMeta(shape=(3, 2, 4, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert not _pushed_sdpa_exists(eg, q)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_rank_mismatched_operands_decline(engine) -> None:
    """q rank 4 with k/v rank 3: batch axes do not correspond 1:1; decline."""
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(
        eg, mask_shape=None, k_shape=(2, 4, 8), v_shape=(2, 4, 8)
    )
    eg.add(
        ENode("transpose", (sdpa,), (0, 1)),
        ClassMeta(shape=(3, 2, 4, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert not _pushed_sdpa_exists(eg, q)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_reshape_broadcast_batch_declines(engine) -> None:
    """Batch reshape requires every operand batch prefix to equal the
    broadcast batch exactly; a broadcast (1-head) k declines."""
    eg = _make_eg(engine)
    q, _k, _v, _m, sdpa, _out = _sdpa_manifold(
        eg, mask_shape=None, k_shape=(2, 1, 4, 8), v_shape=(2, 1, 4, 8)
    )
    eg.add(
        ENode("reshape", (sdpa,), ((6, 4, 8),)),
        ClassMeta(shape=(6, 4, 8), dtype=torch.float32),
    )
    _saturate(eg)
    assert not _pushed_sdpa_exists(eg, q)


def test_sdpa_seq_head_transpose_does_not_commute() -> None:
    """Value-level proof the census separator cannot be a commutation rule:
    swapping head<->seq around SDPA computes a different function."""
    torch.manual_seed(5)
    q = torch.randn(1, 4, 4, 8)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    outside = F.scaled_dot_product_attention(q, q, q, attn_mask=mask, scale=0.5).transpose(1, 2)
    inside = F.scaled_dot_product_attention(
        q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), attn_mask=mask, scale=0.5
    )
    assert outside.shape == inside.shape
    assert not torch.allclose(outside, inside)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_batch_layout_values_exact_end_to_end(monkeypatch, engine) -> None:
    class _SdpaBatch(nn.Module):
        def forward(self, q, k, v, mask):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.5)
            return y.transpose(0, 1).reshape(3, 2, 32) * 1.0

    torch.manual_seed(6)
    q = torch.randn(2, 3, 4, 8)
    k = torch.randn(2, 1, 5, 8)  # broadcast heads (GQA-shaped batch)
    v = torch.randn(2, 1, 5, 8)
    mask = torch.ones(2, 1, 4, 5, dtype=torch.bool)
    gm = fx.symbolic_trace(_SdpaBatch().eval())
    _events, reference, output = _run_gm(monkeypatch, engine, gm, q, k, v, mask)
    assert torch.equal(output, reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_causal_and_gqa_values_exact_end_to_end(monkeypatch, engine) -> None:
    class _Causal(nn.Module):
        def forward(self, q, k, v):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.5)
            return y.transpose(0, 1) * 1.0

    class _Gqa(nn.Module):
        def forward(self, q, k, v):
            y = F.scaled_dot_product_attention(
                q, k, v, scale=0.5, enable_gqa=True
            )
            return y.permute(1, 0, 2, 3) * 1.0

    torch.manual_seed(7)
    q = torch.randn(2, 3, 4, 8)
    for module, sample in (
        (_Causal(), (q, q, q)),
        (_Gqa(), (q, torch.randn(2, 1, 4, 8), torch.randn(2, 1, 4, 8))),
    ):
        gm = fx.symbolic_trace(module.eval())
        _events, reference, output = _run_gm(monkeypatch, engine, gm, *sample)
        assert torch.equal(output, reference)


# ---------------------------------------------------------------------------
# Template recipe probe (resynthesize=False)
# ---------------------------------------------------------------------------


def _recipe_graph(emitted_kind: str):
    """Hand-built representative: aten original + one emitted whole-block
    call, identical operands (``identity``) or a transposed q (``changed``)."""
    root = nn.Module()
    graph = fx.Graph()
    q = graph.placeholder("q")
    k = graph.placeholder("k")
    v = graph.placeholder("v")
    mask = graph.placeholder("mask")
    for node, shape, dtype in (
        (q, _QKV_SHAPE, torch.float32),
        (k, _QKV_SHAPE, torch.float32),
        (v, _QKV_SHAPE, torch.float32),
        (mask, _MASK_SHAPE, torch.bool),
    ):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
    orig = graph.call_function(
        _ATEN_SDPA, (q, k, v, mask, 0.0, False), {"scale": 0.5}
    )
    orig.meta["markat_shape"] = _QKV_SHAPE
    orig.meta["markat_dtype"] = torch.float32
    if emitted_kind == "identity":
        emitted = graph.call_function(
            F.scaled_dot_product_attention,
            (q, k, v, mask),
            {"dropout_p": 0.0, "is_causal": False, "scale": 0.5},
        )
    else:
        qt = graph.call_function(torch.transpose, (q, 0, 1))
        qt.meta["markat_shape"] = (3, 2, 4, 8)
        qt.meta["markat_dtype"] = torch.float32
        emitted = graph.call_function(
            F.scaled_dot_product_attention,
            (qt, k, v, mask),
            {"dropout_p": 0.0, "is_causal": False, "scale": 0.5},
        )
    emitted.meta["markat_shape"] = (3, 2, 4, 8) if emitted_kind == "changed" else _QKV_SHAPE
    emitted.meta["markat_dtype"] = torch.float32
    graph.output(emitted)
    gm = fx.GraphModule(root, graph)
    pre_nodes = set(graph.nodes) - {emitted}
    if emitted_kind == "changed":
        pre_nodes.discard(qt)
    origins = {node.name: node for node in (q, k, v, mask, orig)}
    originals = {q, k, v, mask, orig}
    return gm, pre_nodes, origins, originals, orig


def test_recipe_builder_maps_identical_whole_block_step_to_leaf() -> None:
    gm, pre_nodes, origins, originals, orig = _recipe_graph("identity")
    recipe = _build_recipe(gm, pre_nodes, origins, originals, orig)
    # Identical operands + attrs: the emitted step is the original node, so
    # the pre/post sinks agree and there is no recipe (and no duplication).
    assert recipe is NO_REWRITE


def test_recipe_builder_rejects_changed_whole_block_step() -> None:
    gm, pre_nodes, origins, originals, orig = _recipe_graph("changed")
    recipe = _build_recipe(gm, pre_nodes, origins, originals, orig)
    # Changed operands would duplicate the instance aten original on every
    # instance: reject so the deterministic fallback handles the block.
    assert recipe is None


def _hier_graph(model: nn.Module, *inputs):
    gm = ingest_model(model.eval(), example_inputs=inputs)
    propagate_metadata(gm, inputs)
    return gm


def _run_hier(gm, *batches):
    stats = HierarchicalStats()
    events = run_hierarchical_egraph_simplification(
        gm,
        config=AlgebraicConfig(),
        hardware=HardwareProfile(),
        example_inputs=batches[0],
        verification_batches=list(batches),
        stats=stats,
    )
    return events, stats


def _whole_block_count(gm, descriptor: str) -> int:
    from markat.ir.ops_registry import lookup_op

    count = 0
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method"):
            resolved = lookup_op(node)
            if resolved is not None and resolved.name == descriptor:
                count += 1
    return count


class _AttnBlock(nn.Module):
    """Repeated block with functional LN + SDPA and a real rewrite trigger."""

    def forward(self, x, mask):
        y = F.layer_norm(x, (8,), None, None, 1e-5)
        q = y.reshape(1, 3, 2, 4).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, q, q, attn_mask=mask, scale=0.5)
        out = attn.transpose(1, 2).reshape(1, 3, 8)
        return -(-(out + x))


class _AttnStack(nn.Module):
    def __init__(self, count: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_AttnBlock() for _ in range(count)])

    def forward(self, x, mask):
        for block in self.blocks:
            x = block(x, mask)
        return x


@pytest.mark.parametrize("engine", ENGINES)
def test_hierarchical_probe_instantiates_sdpa_ln_block_without_duplication(
    monkeypatch, engine
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(13)
    x = torch.randn(1, 3, 8)
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    gm = _hier_graph(_AttnStack(3), x, mask)
    with torch.no_grad():
        reference = gm(x, mask)
    assert _whole_block_count(gm, "scaled_dot_product_attention") == 3
    assert _whole_block_count(gm, "layer_norm_functional") == 3
    _events, stats = _run_hier(gm, (x, mask))
    with torch.no_grad():
        assert torch.equal(gm(x, mask), reference)
    # The recipe instantiated (no deterministic fallback), and no instance
    # aten original was duplicated as dead graph weight.
    assert stats.templates == 1
    assert stats.instantiated_instances == 3
    assert stats.fallback_instances == 0
    assert _whole_block_count(gm, "scaled_dot_product_attention") == 3
    assert _whole_block_count(gm, "layer_norm_functional") == 3


class _LnReshapeBlock(nn.Module):
    """LN whose pushed (consumer-reshape-inside) form is strictly cheaper:
    the probe's emitted LN operands differ from the original, so the recipe
    must reject and the deterministic fallback must land the rewrite."""

    def forward(self, x):
        y = x.reshape(2, 3, 2, 8)
        z = F.layer_norm(y, (8,), None, None, 1e-5)
        return z.reshape(2, 6, 8) * 1.0


class _LnReshapeStack(nn.Module):
    def __init__(self, count: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_LnReshapeBlock() for _ in range(count)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.mark.parametrize("engine", ENGINES)
def test_hierarchical_probe_changed_ln_falls_back_without_duplication(
    monkeypatch, engine
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(17)
    x = torch.randn(2, 6, 8)
    gm = _hier_graph(_LnReshapeStack(3), x)
    with torch.no_grad():
        reference = gm(x)
    assert _whole_block_count(gm, "layer_norm_functional") == 3
    _events, stats = _run_hier(gm, (x,))
    with torch.no_grad():
        assert torch.equal(gm(x), reference)
    assert _whole_block_count(gm, "layer_norm_functional") == 3
    # Either the recipe path proved sound or the fallback handled every
    # instance; duplication (an extra layer_norm per block) never lands.
    assert stats.instantiated_instances + stats.fallback_instances == 3


# ---------------------------------------------------------------------------
# Guard-branch fixtures: direct rule application over hand-built enodes.
# Saturation would let unrelated rules raise on malformed attrs first
# (documented reference-engine divergence), so malformed-shape cases call
# the cross-wall apply functions directly and assert the decline.
# ---------------------------------------------------------------------------

from markat.egraph.rules import _resolve_target_shape  # noqa: E402

_RULES_BY_NAME = {rule.name: rule for rule in build_standard_rules()}


def _apply(eg, name, cid, x_cid):
    return _RULES_BY_NAME[name].apply_fn(eg, cid, {"x": x_cid})


def _ln_direct(
    *,
    in_shape=(2, 6, 8),
    ln_attrs=((8,), 1e-5, 0),
    affine_shapes=(),
    outer_op="transpose",
    outer_attrs=(0, 1),
    outer_shape=(6, 2, 8),
    with_ln=True,
):
    eg = EGraph()
    x = _leaf(eg, "x", in_shape)
    if with_ln:
        args = [x] + [
            _leaf(eg, f"a{i}", shape) for i, shape in enumerate(affine_shapes)
        ]
        child = eg.add(
            ENode("layer_norm", tuple(args), ln_attrs),
            ClassMeta(shape=in_shape, dtype=torch.float32),
        )
    else:
        child = x
    cid = eg.add(
        ENode(outer_op, (child,), outer_attrs),
        ClassMeta(shape=outer_shape, dtype=torch.float32),
    )
    return eg, cid, eg.find(child), child


@pytest.mark.parametrize(
    "kwargs",
    [
        # Malformed LayerNorm enode: attrs arity, normalized_shape kind.
        {"ln_attrs": ((8,), 1e-5)},
        {"ln_attrs": (8, 1e-5, 0)},
        {"ln_attrs": ((), 1e-5, 0)},
        {"ln_attrs": ((True,), 1e-5, 0)},
        # normalized_shape longer than the input rank / suffix mismatch.
        {"in_shape": (8,), "ln_attrs": ((2, 8), 1e-5, 0), "outer_shape": (8,)},
        {"in_shape": (2, 6, 4)},
        # Affine operand shape mismatch.
        {"affine_shapes": ((4,),)},
        # Transpose attr guards.
        {"outer_attrs": (0,)},
        {"outer_attrs": (0, True)},
        {"outer_attrs": (0, 7)},
        # Permute attr guards.
        {"outer_op": "permute", "outer_attrs": ((1, 0, 2), (0,))},
        {"outer_op": "permute", "outer_attrs": (0,)},
        {"outer_op": "permute", "outer_attrs": ((0, 1),)},
        {"outer_op": "permute", "outer_attrs": ((1, True, 2),)},
        {"outer_op": "permute", "outer_attrs": ((1, 0, 9),)},
        {"outer_op": "permute", "outer_attrs": ((0, 0, 2),)},
        # Reshape attr/target guards.
        {"outer_op": "reshape", "outer_attrs": ((2, 3, 2, 8), (0,))},
        {"outer_op": "reshape", "outer_attrs": (8,), "outer_shape": (48,)},
        {
            "outer_op": "reshape",
            "outer_attrs": ((48,),),
            "ln_attrs": ((6, 8), 1e-5, 0),
            "outer_shape": (48,),
        },
        # Result-class shape disagrees with the computed pushed shape.
        {"outer_shape": (9, 9, 8)},
    ],
)
def test_layer_norm_outer_malformed_guards_decline(kwargs) -> None:
    eg, cid, x_cid, _child = _ln_direct(**kwargs)
    rule = f"layer_norm_{kwargs.get('outer_op', 'transpose')}_outer"
    assert _apply(eg, rule, cid, x_cid) is None


def test_layer_norm_outer_no_kernel_or_wrong_child_declines() -> None:
    eg, cid, x_cid, _child = _ln_direct(with_ln=False)
    assert _apply(eg, "layer_norm_transpose_outer", cid, x_cid) is None
    eg2, cid2, _x2, _c2 = _ln_direct()
    other = _leaf(eg2, "other", (2, 6, 8))
    assert _apply(eg2, "layer_norm_transpose_outer", cid2, eg2.find(other)) is None


def test_layer_norm_reshape_inferred_dim_fires() -> None:
    eg, cid, x_cid, ln_cid = _ln_direct(
        outer_op="reshape", outer_attrs=((2, -1, 8),), outer_shape=(2, 6, 8)
    )
    result = _apply(eg, "layer_norm_reshape_outer", cid, x_cid)
    # The inferred target equals the input shape, so the pushed form is
    # the original enode itself.
    assert result == eg.find(ln_cid)


def _sdpa_direct(
    *,
    q_shape=(2, 3, 4, 8),
    k_shape=(2, 3, 4, 8),
    v_shape=(2, 3, 4, 8),
    mask_shape=(2, 3, 4, 4),
    sdpa_attrs=(0, 1, 0.5),
    sdpa_arg_count=3,
    outer_op="transpose",
    outer_attrs=(0, 1),
    cid_shape=(3, 2, 4, 8),
    sdpa_dtype=torch.float32,
    with_sdpa=True,
):
    eg = EGraph()
    operands = [
        _leaf(eg, "q", q_shape),
        _leaf(eg, "k", k_shape),
        _leaf(eg, "v", v_shape),
    ]
    if mask_shape is not None:
        operands.append(_leaf(eg, "m", mask_shape, torch.bool))
    if with_sdpa:
        # sdpa_arg_count 3 means q/k/v plus the mask leaf when present;
        # 2 is the malformed two-operand enode.
        sdpa_args = operands[:sdpa_arg_count] if sdpa_arg_count == 2 else operands
        child = eg.add(
            ENode("sdpa", tuple(sdpa_args), sdpa_attrs),
            ClassMeta(shape=q_shape, dtype=sdpa_dtype),
        )
    else:
        child = operands[0]
    cid = eg.add(
        ENode(outer_op, (child,), outer_attrs),
        ClassMeta(shape=cid_shape, dtype=torch.float32),
    )
    return eg, cid, eg.find(child), child


@pytest.mark.parametrize(
    "kwargs",
    [
        # Malformed SDPA enode: arg/attr arity.
        {"sdpa_arg_count": 2, "mask_shape": None},
        {"sdpa_attrs": (0, 1)},
        # Rank below the batch/seq pair and contraction mismatch.
        {
            "q_shape": (4,),
            "k_shape": (4,),
            "v_shape": (4,),
            "mask_shape": None,
            "outer_attrs": (0, 1),
            "cid_shape": (4,),
        },
        {"k_shape": (2, 3, 4, 4)},
        # Broadcast batch conflict (position 0: 2 vs 3).
        {"k_shape": (3, 2, 4, 8)},
        # Result dtype disagrees with q.
        {"sdpa_dtype": torch.float16},
        # Mask shape guards.
        {"mask_shape": (3, 4, 4)},
        {"mask_shape": (4,)},
        {"mask_shape": (5, 4)},
        {"mask_shape": (2, 3, 9, 4)},
        # Transpose attr guards.
        {"outer_attrs": (0,)},
        {"outer_attrs": (0, True)},
        {"outer_attrs": (0, 7)},
        # Permute attr guards.
        {"outer_op": "permute", "outer_attrs": ((1, 0, 2, 3), (0,))},
        {"outer_op": "permute", "outer_attrs": ((1, 0, 2),)},
        {"outer_op": "permute", "outer_attrs": ((1, True, 2, 3),)},
        {"outer_op": "permute", "outer_attrs": ((1, 0, 2, 9),)},
        {"outer_op": "permute", "outer_attrs": ((0, 0, 2, 3),)},
        {"outer_op": "permute", "outer_attrs": ((1, 0, 2, 3),), "mask_shape": (2, 3, 4, 9)},
        # Reshape guards: attrs arity, bad total, short target, trailing
        # pair mismatch, mask batch/seq mismatch.
        {"outer_op": "reshape", "outer_attrs": ((6, 4, 8), (0,)), "cid_shape": (6, 4, 8)},
        {"outer_op": "reshape", "outer_attrs": ((7, 4, 8),), "cid_shape": (7, 4, 8)},
        {"outer_op": "reshape", "outer_attrs": ((192,),), "cid_shape": (192,)},
        {"outer_op": "reshape", "outer_attrs": ((2, 3, 32),), "cid_shape": (2, 3, 32)},
        {
            "outer_op": "reshape",
            "outer_attrs": ((6, 4, 8),),
            "mask_shape": (1, 1, 4, 4),
            "cid_shape": (6, 4, 8),
        },
        {
            "outer_op": "reshape",
            "outer_attrs": ((6, 4, 8),),
            "mask_shape": (2, 3, 9, 4),
            "cid_shape": (6, 4, 8),
        },
        # Result-class shape disagrees with the computed pushed shape.
        {"cid_shape": (9, 9, 4, 8)},
    ],
)
def test_sdpa_batch_malformed_guards_decline(kwargs) -> None:
    eg, cid, x_cid, _child = _sdpa_direct(**kwargs)
    rule = f"sdpa_{kwargs.get('outer_op', 'transpose')}_batch"
    assert _apply(eg, rule, cid, x_cid) is None


def test_sdpa_batch_no_kernel_wrong_child_and_symbolic_decline() -> None:
    import sympy

    eg, cid, x_cid, _child = _sdpa_direct(with_sdpa=False)
    assert _apply(eg, "sdpa_transpose_batch", cid, x_cid) is None
    eg2, cid2, _x2, _c2 = _sdpa_direct()
    other = _leaf(eg2, "other", (2, 3, 4, 8))
    assert _apply(eg2, "sdpa_transpose_batch", cid2, eg2.find(other)) is None
    eg3, cid3, x3, _c3 = _sdpa_direct(q_shape=(2, sympy.Symbol("s0"), 4, 8))
    assert _apply(eg3, "sdpa_transpose_batch", cid3, x3) is None
    eg4, cid4, x4, _c4 = _sdpa_direct(mask_shape=(2, 3, sympy.Symbol("s1"), 4))
    assert _apply(eg4, "sdpa_transpose_batch", cid4, x4) is None


def test_sdpa_reshape_inferred_dim_fires() -> None:
    eg, cid, x_cid, _child = _sdpa_direct(
        outer_op="reshape", outer_attrs=((6, -1, 8),), cid_shape=(6, 4, 8)
    )
    assert _apply(eg, "sdpa_reshape_batch", cid, x_cid) is not None


@pytest.mark.parametrize(
    "target,total,expected",
    [
        ("nope", 12, None),
        ((2, -1, -1), 12, None),
        ((2, True), 12, None),
        ((2, "a"), 12, None),
        ((2, -5), 12, None),
        ((5,), 12, None),
        ((0, -1), 12, None),
        ((5, -1), 12, None),
        ((-1,), 12, (12,)),
        ((3, 4), 12, (3, 4)),
        ((2, -1, 8), 96, (2, 6, 8)),
    ],
)
def test_resolve_target_shape_branches(target, total, expected) -> None:
    assert _resolve_target_shape(target, total) == expected


def _ln_recipe_graph(emitted):
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 8)
    x.meta["markat_dtype"] = torch.float32
    orig = graph.call_function(_ATEN_LN, (x, [8], None, None, 1e-5, False))
    orig.meta["markat_shape"] = (2, 8)
    orig.meta["markat_dtype"] = torch.float32
    emitted_node = emitted(graph, x)
    out = graph.output(emitted_node)
    gm = fx.GraphModule(root, graph)
    pre_nodes = set(graph.nodes) - {emitted_node, out}
    origins = {x.name: x, orig.name: orig}
    originals = {x, orig}
    return gm, pre_nodes, origins, originals, orig


def test_recipe_builder_maps_identical_layer_norm_step_to_leaf() -> None:
    def emitted(graph, x):
        return graph.call_function(
            F.layer_norm,
            (x, (8,)),
            {"eps": 1e-5, "cudnn_enable": False},
        )

    gm, pre_nodes, origins, originals, orig = _ln_recipe_graph(emitted)
    assert _build_recipe(gm, pre_nodes, origins, originals, orig) is NO_REWRITE


def test_recipe_builder_rejects_bad_layer_norm_spelling() -> None:
    def emitted(graph, x):
        return graph.call_function(F.layer_norm, (x, (8,)), {"eps": "x"})

    gm, pre_nodes, origins, originals, orig = _ln_recipe_graph(emitted)
    assert _build_recipe(gm, pre_nodes, origins, originals, orig) is None


def test_recipe_builder_rejects_bogus_sdpa_spelling() -> None:
    gm, pre_nodes, origins, originals, orig = _recipe_graph("identity")
    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    emitted = out_node.args[0]
    emitted.kwargs = {**emitted.kwargs, "bogus": 1}
    assert _build_recipe(gm, pre_nodes, origins, originals, orig) is None


def test_recipe_builder_rejects_unmapped_whole_block_origin() -> None:
    gm, pre_nodes, origins, originals, orig = _recipe_graph("identity")
    originals = set(originals)
    originals.discard(orig)
    assert _build_recipe(gm, pre_nodes, origins, originals, orig) is None
