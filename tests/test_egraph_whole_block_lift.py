# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1379 slice 1: whole-block lifting of SDPA and LayerNorm functional forms.

Census (real SmolVLA, e-graph entry graphs): ``aten.scaled_dot_product_attention``
x36 with a bool mask operand and ``scale=0.125`` kwarg, and
``aten.layer_norm.default`` x75 with ``(input, [768], None, None, 1e-06, False)``.
Module spellings (``nn.LayerNorm``/``nn.RMSNorm``) do not reach the e-graph on
the export path, so this slice lifts the functional/ATen forms only.

The lifted ops are transparent e-graph citizens: no existing rule matches them
by name, so layout/elementwise pushdown refuses to cross them, while congruence
through their e-nodes lets the islands on both sides merge. These tests pin:

* duplicate SDPA/LayerNorm calls hashcons to one shared e-class and splice as
  a single emitted call (the island-merging deliverable);
* a layout chain adjacent to SDPA simplifies across the lifted op with exact
  value parity on both engines;
* layout pushdown never rewrites *through* SDPA/LayerNorm operands (the
  guarded cross-wall commutations live in ``test_egraph_crosswall_rules``);
* gate declines: dropout, GQA, non-square causal, symbolic shapes, dtype or
  head-dim mismatches, non-literal LayerNorm parameters;
* cost and emitted-dtype probes price/probe the new e-nodes.
"""

from __future__ import annotations

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    _broadcast_batch_extents,
    _emitted_dtype,
    _is_algebraic_node,
    _is_load_bearing_clone,
    _is_load_bearing_contiguous,
    _layer_norm_spelling,
    _make_enode_cost_fn,
    _sdpa_expected_shape,
    _sdpa_spelling,
    run_egraph_simplification,
)
from markat.ir.ops_registry import lookup_op

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []

_ATEN_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_ATEN_LAYER_NORM = torch.ops.aten.layer_norm.default
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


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


def _sdpa_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    targets = (F.scaled_dot_product_attention, _ATEN_SDPA)
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target in targets
    ]


def _ln_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    targets = (F.layer_norm, _ATEN_LAYER_NORM)
    return [n for n in gm.graph.nodes if n.op == "call_function" and n.target in targets]


class _DupSdpa(nn.Module):
    """Two identical SDPA calls: congruence must share one e-class."""

    def forward(self, q, k, v, mask):
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.125)
        b = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.125)
        return (a + b) * 1.0


class _DupLayerNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(8))
        self.b = nn.Parameter(torch.randn(8))

    def forward(self, x):
        a = F.layer_norm(x, (8,), self.w, self.b, 1e-5)
        b = F.layer_norm(x, (8,), self.w, self.b, 1e-5)
        return (a + b) * 1.0


class _SdpaLayoutChain(nn.Module):
    """linear -> reshape -> transpose x2 (involution) -> SDPA -> transpose ->
    reshape -> linear: the pre-SDPA involution must simplify across the wall."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.out_proj = nn.Linear(8, 8)

    def forward(self, x, mask):
        q = self.q_proj(x).reshape(1, 3, 2, 4).transpose(1, 2)
        q = q.transpose(2, 3).transpose(2, 3)
        attn = F.scaled_dot_product_attention(q, q, q, attn_mask=mask, scale=0.5)
        return self.out_proj(attn.transpose(1, 2).reshape(1, 3, 8))


@pytest.mark.parametrize("engine", ENGINES)
def test_duplicate_sdpa_shares_one_emitted_call(monkeypatch, engine) -> None:
    torch.manual_seed(3)
    q = torch.randn(1, 2, 4, 8)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    gm = fx.symbolic_trace(_DupSdpa().eval())
    assert len(_sdpa_nodes(gm)) == 2
    events, reference, output = _run_gm(monkeypatch, engine, gm, q, q, q, mask)
    assert events, [e.rule_name for e in events]
    assert torch.equal(output, reference)
    # Hashconsed duplicate SDPA enodes splice as ONE emitted call feeding add.
    assert len(_sdpa_nodes(gm)) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_duplicate_layer_norm_shares_one_emitted_call(monkeypatch, engine) -> None:
    torch.manual_seed(3)
    x = torch.randn(2, 8)
    gm = fx.symbolic_trace(_DupLayerNorm().eval())
    assert len(_ln_nodes(gm)) == 2
    events, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert events, [e.rule_name for e in events]
    assert torch.equal(output, reference)
    assert len(_ln_nodes(gm)) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_adjacent_layout_chain_simplifies(monkeypatch, engine) -> None:
    torch.manual_seed(5)
    x = torch.randn(1, 3, 8)
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool)
    gm = fx.symbolic_trace(_SdpaLayoutChain().eval())
    events, reference, output = _run_gm(monkeypatch, engine, gm, x, mask)
    assert torch.equal(output, reference)
    sdpa = _sdpa_nodes(gm)
    assert len(sdpa) == 1
    # The below-SDPA transpose involution is gone: q reaches SDPA through the
    # single head layout op over the reshape (shape still (1, 2, 3, 4)). The
    # merged dev splice emits the canonical layout form (permute), where the
    # pre-merge island emitted the raw transpose -- either spelling proves
    # the involution pair collapsed to one layout op.
    q_arg = sdpa[0].args[0]
    assert q_arg.op == "call_function"
    assert q_arg.target in (
        torch.transpose,
        torch.ops.aten.transpose.int,
        torch.permute,
        torch.ops.aten.permute.default,
    ) or str(q_arg.target).endswith("permute")
    assert tuple(q_arg.meta.get("markat_shape") or ()) == (1, 2, 3, 4)
    # Scale/mask fidelity: the emitted call keeps the census spelling's attrs.
    assert "scale" in sdpa[0].kwargs or len(sdpa[0].args) >= 4


@pytest.mark.parametrize("engine", ENGINES)
def test_layout_pushdown_refuses_to_cross_sdpa(monkeypatch, engine) -> None:
    """Saturation must never produce sdpa(permute(q), ...) equivalents."""

    eg = _rs_bridge.EGraphEngine()

    def leaf(name, shape, dtype=torch.float32):
        return eg.add(
            ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=dtype)
        )

    q = leaf("q", (1, 2, 4, 8))
    k = leaf("k", (1, 2, 4, 8))
    v = leaf("v", (1, 2, 4, 8))
    mask = leaf("mask", (1, 1, 4, 4), torch.bool)
    sdpa = eg.add(
        ENode("sdpa", (q, k, v, mask), (0, 1, 0.125)),
        ClassMeta(shape=(1, 2, 4, 8)),
    )
    ln = eg.add(
        ENode("layer_norm", (q,), ((8,), 1e-5, 1)),
        ClassMeta(shape=(1, 2, 4, 8)),
    )
    eg.add(
        ENode("permute", (sdpa,), ((0, 2, 1, 3),)),
        ClassMeta(shape=(1, 4, 2, 8)),
    )
    eg.add(
        ENode("transpose", (ln,), (2, 3)),
        ClassMeta(shape=(1, 2, 8, 4)),
    )
    triggered = eg.saturate(_rs_bridge.standard_rule_names())
    assert isinstance(triggered, list)
    sdpa_enodes = [
        node
        for cls in eg.classes.values()
        for node in cls.nodes
        if node.op == "sdpa"
    ]
    assert len(sdpa_enodes) == 1
    assert set(sdpa_enodes[0].args) == {
        eg.find(q),
        eg.find(k),
        eg.find(v),
        eg.find(mask),
    }
    ln_enodes = [
        node
        for cls in eg.classes.values()
        for node in cls.nodes
        if node.op == "layer_norm"
    ]
    assert len(ln_enodes) == 1
    assert ln_enodes[0].args == (eg.find(q),)


def _hand_node(target, args, kwargs, out_shape, out_dtype=torch.float32):
    """Build one call_function node in a fresh graph with stamped meta."""
    graph = fx.Graph()
    placeholders: list[fx.Node] = []
    real_args: list[object] = []
    for arg in args:
        if isinstance(arg, tuple) and len(arg) == 3 and arg[0] == "ph":
            node = graph.placeholder(f"p{len(placeholders)}")
            node.meta["markat_shape"] = arg[1]
            node.meta["markat_dtype"] = arg[2]
            placeholders.append(node)
            real_args.append(node)
        else:
            real_args.append(arg)
    real_kwargs = {}
    for key, value in kwargs.items():
        if isinstance(value, tuple) and len(value) == 3 and value[0] == "ph":
            node = graph.placeholder(f"p{len(placeholders)}")
            node.meta["markat_shape"] = value[1]
            node.meta["markat_dtype"] = value[2]
            placeholders.append(node)
            real_kwargs[key] = node
        else:
            real_kwargs[key] = value
    node = graph.call_function(target, tuple(real_args), real_kwargs)
    node.meta["markat_shape"] = out_shape
    node.meta["markat_dtype"] = out_dtype
    graph.output(node)
    return graph, node


_QKV = (("ph", (1, 2, 4, 8), torch.float32),) * 3
_MASK = ("ph", (1, 1, 4, 4), torch.bool)


@pytest.mark.parametrize(
    "target,args,kwargs,expected",
    [
        (F.scaled_dot_product_attention, _QKV, {"scale": 0.125}, True),
        (F.scaled_dot_product_attention, _QKV + (_MASK,), {}, True),
        (_ATEN_SDPA, _QKV + (_MASK, 0.0, False), {"scale": 0.125}, True),
        (F.scaled_dot_product_attention, _QKV, {"dropout_p": 0.5}, False),
        (F.scaled_dot_product_attention, _QKV + (None, 0.5), {}, False),
        (F.scaled_dot_product_attention, _QKV, {"dropout_p": 0}, True),
        (F.scaled_dot_product_attention, _QKV, {"enable_gqa": True}, False),
        (F.scaled_dot_product_attention, _QKV, {"enable_gqa": False}, True),
        (F.scaled_dot_product_attention, _QKV, {"is_causal": True}, True),
        (F.scaled_dot_product_attention, _QKV, {"bogus": 1}, False),
        (F.scaled_dot_product_attention, _QKV, {"scale": "0.125"}, False),
    ],
)
def test_sdpa_gate_spellings(target, args, kwargs, expected) -> None:
    _, node = _hand_node(
        target, args, kwargs, (1, 2, 4, 8), torch.float32
    )
    assert _is_algebraic_node(node, {}) is expected
    spelling = _sdpa_spelling(node)
    assert (spelling is not None) is expected
    if kwargs.get("scale") == 0.125 and expected:
        assert spelling[1] == (0, 1, 0.125)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        # Fewer than the three tensor operands.
        (_QKV[:2], {}),
        # A literal where a query/key/value tensor node is required.
        ((1.0,) + _QKV[1:], {}),
        # The same parameter spelled positionally and by keyword.
        (_QKV + (_MASK,), {"attn_mask": None}),
        (_QKV + (None, 0.0), {"dropout_p": 0.0}),
        # A non-node, non-None mask.
        (_QKV + (1.0,), {}),
        # is_causal must be a bool literal, not an int.
        (_QKV, {"is_causal": 1}),
    ],
)
def test_sdpa_spelling_decline_branches(args, kwargs) -> None:
    _, node = _hand_node(
        F.scaled_dot_product_attention, args, kwargs, (1, 2, 4, 8)
    )
    assert _sdpa_spelling(node) is None
    assert _is_algebraic_node(node, {}) is False


@pytest.mark.parametrize(
    "args,kwargs",
    [
        # Fewer than (input, normalized_shape).
        ((("ph", (2, 8), torch.float32),), {}),
        # A literal where the input tensor node is required.
        ((1.0, [8]), {}),
        # The same parameter spelled positionally and by keyword.
        ((("ph", (2, 8), torch.float32), [8], None), {"weight": None}),
        # Weight/bias must be None or a tensor node.
        ((("ph", (2, 8), torch.float32), [8], 1.0), {}),
        ((("ph", (2, 8), torch.float32), [8], None, "b"), {}),
        # cudnn_enable must be a bool literal.
        (
            (("ph", (2, 8), torch.float32), [8], None, None, 1e-5, 1),
            {},
        ),
    ],
)
def test_layer_norm_spelling_decline_branches(args, kwargs) -> None:
    if isinstance(args[0], tuple):
        full_args = args
    else:
        full_args = (args,)
    _, node = _hand_node(F.layer_norm, full_args, kwargs, (2, 8))
    assert _layer_norm_spelling(node) is None
    assert _is_algebraic_node(node, {}) is False


def test_sdpa_expected_shape_decline_branches() -> None:
    q = (1, 2, 4, 8)
    assert _sdpa_expected_shape(q, q, q, None, False) == q
    # Rank below the (seq, head_dim) trailing pair.
    assert _sdpa_expected_shape((4,), q, q, None, False) is None
    # Head-dimension mismatch (q[-1] != k[-1]) and key-sequence mismatch.
    assert _sdpa_expected_shape(q, (1, 2, 4, 4), q, None, False) is None
    assert _sdpa_expected_shape(q, q, (1, 2, 5, 8), None, False) is None
    # Causal form requires square q/k sequences.
    assert _sdpa_expected_shape(q, (1, 2, 7, 8), (1, 2, 7, 8), None, True) is None
    assert _sdpa_expected_shape(q, q, q, None, True) == q
    # Broadcast-illegal batch axes, directly and through the shape helper.
    assert _broadcast_batch_extents([(2,), (3,)]) is None
    assert _sdpa_expected_shape((2, 4, 8), (3, 4, 8), (3, 4, 8), None, False) is None
    # Mask rank beyond the full (batch, seq_q, seq_k) shape, and a mask
    # extent that neither broadcasts nor matches.
    assert _sdpa_expected_shape(q, q, q, (1, 2, 4, 4, 1), False) is None
    assert _sdpa_expected_shape(q, q, q, (1, 1, 5, 4), False) is None
    assert _sdpa_expected_shape(q, q, q, (4, 4), False) == q


def test_sdpa_gate_rejects_symbolic_scale_node() -> None:
    graph = fx.Graph()
    q = graph.placeholder("q")
    scale_node = graph.placeholder("s")
    args = (q, q, q)
    node = graph.call_function(
        F.scaled_dot_product_attention, args, {"scale": scale_node}
    )
    graph.output(node)
    assert _is_algebraic_node(node, {}) is False
    assert _sdpa_spelling(node) is None


@pytest.mark.parametrize(
    "target,args,kwargs,expected",
    [
        (F.layer_norm, (("ph", (2, 8), torch.float32), [8]), {}, True),
        (
            F.layer_norm,
            (("ph", (2, 8), torch.float32), (8,), None, None),
            {"eps": 1e-6},
            True,
        ),
        (_ATEN_LAYER_NORM, (("ph", (2, 8), torch.float32), [8], None, None, 1e-06, False), {}, True),
        (_ATEN_LAYER_NORM, (("ph", (2, 8), torch.float32), [8], None, None, 1e-06, True), {}, True),
        (F.layer_norm, (("ph", (2, 8), torch.float32), [0]), {}, False),
        (F.layer_norm, (("ph", (2, 8), torch.float32), [True]), {}, False),
        (F.layer_norm, (("ph", (2, 8), torch.float32), "8"), {}, False),
        (
            F.layer_norm,
            (("ph", (2, 8), torch.float32), [8]),
            {"eps": "x"},
            False,
        ),
        (
            F.layer_norm,
            (("ph", (2, 8), torch.float32), [8]),
            {"bogus": 1},
            False,
        ),
    ],
)
def test_layer_norm_gate_spellings(target, args, kwargs, expected) -> None:
    _, node = _hand_node(target, args, kwargs, (2, 8), torch.float32)
    assert _is_algebraic_node(node, {}) is expected
    assert (_layer_norm_spelling(node) is not None) is expected


def test_module_layer_norm_stays_opaque() -> None:
    """The nn.LayerNorm call_module spelling remains a cost-only separator
    (census: it never reaches the e-graph on the export path)."""

    class _Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(8)

        def forward(self, x):
            return self.ln(x)

    gm = fx.symbolic_trace(_Mod().eval())
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    assert lookup_op(node, dict(gm.named_modules())).name == "layer_norm"
    assert _is_algebraic_node(node, dict(gm.named_modules())) is False


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_dropout_graph_stays_opaque_end_to_end(monkeypatch, engine) -> None:
    class _Drop(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.5)

    torch.manual_seed(1)
    sample = torch.randn(1, 2, 4, 8)
    gm = fx.symbolic_trace(_Drop().eval())
    before = [(n.op, str(n.target)) for n in gm.graph.nodes if n.op.startswith("call")]
    events, _reference, _output = _run_gm(monkeypatch, engine, gm, sample, sample, sample)
    after = [(n.op, str(n.target)) for n in gm.graph.nodes if n.op.startswith("call")]
    assert before == after
    assert _sdpa_nodes(gm)[0].kwargs.get("dropout_p") == 0.5


def test_cost_and_dtype_probes_for_new_enodes() -> None:
    eg = _rs_bridge.EGraphEngine()
    from markat.cost_model import RooflineCostModel

    cost_fn = _make_enode_cost_fn(RooflineCostModel())

    def leaf(name, shape, dtype=torch.float32):
        return eg.add(ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=dtype))

    q = leaf("q", (1, 2, 4, 8))
    big_k = leaf("kbig", (1, 2, 16, 8))
    sdpa = eg.add(ENode("sdpa", (q, q, q), (0, 0, 0.0)), ClassMeta(shape=(1, 2, 4, 8)))
    sdpa_big = eg.add(
        ENode("sdpa", (q, big_k, big_k), (0, 0, 0.0)), ClassMeta(shape=(1, 2, 4, 8))
    )
    ln = eg.add(ENode("layer_norm", (q,), ((8,), 1e-5, 1)), ClassMeta(shape=(1, 2, 4, 8)))
    sdpa_node = next(n for n in eg.classes[eg.find(sdpa)].nodes if n.op == "sdpa")
    big_node = next(n for n in eg.classes[eg.find(sdpa_big)].nodes if n.op == "sdpa")
    ln_node = next(n for c in eg.classes.values() for n in c.nodes if n.op == "layer_norm")
    assert cost_fn(sdpa_node, eg) > 0
    assert cost_fn(big_node, eg) > cost_fn(sdpa_node, eg)
    assert cost_fn(ln_node, eg) > 0
    # Malformed hand-built enodes (rank-1 operand) price without raising.
    odd = leaf("odd", (8,))
    weird = eg.add(ENode("sdpa", (odd, odd, odd), (0, 0, 0.0)), ClassMeta(shape=(8,)))
    weird_node = next(n for n in eg.classes[eg.find(weird)].nodes if n.op == "sdpa")
    assert cost_fn(weird_node, eg) >= 0
    # Emitted-dtype probes follow the operand dtypes.
    assert (
        _emitted_dtype(
            ENode("sdpa", (q, q, q), (0, 0, 0.0)),
            [torch.float16] * 3,
            [(1, 2, 4, 8)] * 3,
        )
        == torch.float16
    )
    assert (
        _emitted_dtype(
            ENode("layer_norm", (q,), ((8,), 1e-5, 1)),
            [torch.float16],
            [(1, 2, 4, 8)],
        )
        == torch.float16
    )
    assert sdpa is not None and ln is not None


@pytest.mark.parametrize("engine", ENGINES)
def test_contiguous_and_clone_feeding_sdpa_stay_load_bearing(monkeypatch, engine) -> None:
    _set_engine(monkeypatch, engine)

    class _ContigSdpa(nn.Module):
        def forward(self, x, k, v):
            q = x.transpose(1, 2).contiguous()
            return F.scaled_dot_product_attention(q, k, v)

    class _CloneSdpa(nn.Module):
        def forward(self, x, k, v):
            return F.scaled_dot_product_attention(x.clone(), k, v)

    for module in (_ContigSdpa(), _CloneSdpa()):
        gm = fx.symbolic_trace(module.eval())
        modules = dict(gm.named_modules())
        contig = [n for n in gm.graph.nodes if "contiguous" in str(n.target)]
        clones = [n for n in gm.graph.nodes if "clone" in str(getattr(n, "target", ""))]
        for node in contig:
            assert _is_load_bearing_contiguous(node, modules) is True
        for node in clones:
            assert _is_load_bearing_clone(node, modules) is True


@pytest.mark.parametrize("engine", ENGINES)
def test_layer_norm_weight_only_lifts_and_lone_bias_declines(
    monkeypatch, engine
) -> None:
    """Weight-only LN lifts (arg tuple (x, w)); a kwarg lone bias has no
    unambiguous arg tuple and declines to the opaque leaf at lowering --
    the gate accepts the spelling, values stay exact either way."""

    class _WeightOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8))

        def forward(self, x):
            a = F.layer_norm(x, (8,), self.w)
            b = F.layer_norm(x, (8,), self.w)
            return (a + b) * 1.0

    class _LoneBias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b = nn.Parameter(torch.randn(8))

        def forward(self, x):
            a = F.layer_norm(x, (8,), None, self.b)
            b = F.layer_norm(x, (8,), None, self.b)
            return (a + b) * 1.0

    torch.manual_seed(4)
    x = torch.randn(2, 8)
    gm = fx.symbolic_trace(_WeightOnly().eval())
    _, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert torch.equal(output, reference)
    assert len(_ln_nodes(gm)) == 1
    gm = fx.symbolic_trace(_LoneBias().eval())
    _, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert torch.equal(output, reference)
    # Declined at lowering: no hashcons sharing, both calls survive.
    assert len(_ln_nodes(gm)) == 2


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_sdpa_originals_do_not_strand_as_dead_weight(monkeypatch, engine) -> None:
    """Spliced-away aten SDPA originals must not survive as dead roots.

    FX marks the ATen SDPA overload impure (dropout-capable schema), so
    ``eliminate_dead_code`` never erases a replaced original -- and its
    producer chain stays alive through it (measured: ~19 stranded nodes
    per SDPA on the real SmolVLA scene). The splice tail erases them.
    """

    class _AtenDup(nn.Module):
        def forward(self, q, k, v, mask):
            a = _ATEN_SDPA(q, k, v, mask, 0.0, False, scale=0.125)
            b = _ATEN_SDPA(q, k, v, mask, 0.0, False, scale=0.125)
            return (a + b) * 1.0

    torch.manual_seed(3)
    q = torch.randn(1, 2, 4, 8)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    gm = fx.symbolic_trace(_AtenDup().eval())
    assert len(_sdpa_nodes(gm)) == 2
    events, reference, output = _run_gm(monkeypatch, engine, gm, q, q, q, mask)
    assert events, [e.rule_name for e in events]
    assert torch.equal(output, reference)
    remaining = _sdpa_nodes(gm)
    # One shared emitted call; both aten originals erased, none stranded.
    assert len(remaining) == 1
    assert remaining[0].target is F.scaled_dot_product_attention


@pytest.mark.parametrize("engine", ENGINES)
def test_template_probe_lifts_whole_block_ops(monkeypatch, engine) -> None:
    """``resynthesize=False`` (the block-template recipe probe) lifts
    whole-block ops since MKT-1391: saturation sees across them, and the
    recipe builder -- not lifting opacity -- is what prevents duplication
    (an emitted whole-block step with unchanged operands encodes as the
    instance's own node; changed operands reject the recipe to the
    per-instance fallback). On the representative itself the duplicate
    SDPA calls now hashcons to one shared emitted call, values exact."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    q = torch.randn(1, 2, 4, 8)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    gm = fx.symbolic_trace(_DupSdpa().eval())
    with torch.no_grad():
        reference = gm(q, q, q, mask)
    run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(q, q, q, mask),
        resynthesize=False,
    )
    with torch.no_grad():
        assert torch.equal(gm(q, q, q, mask), reference)
    assert len(_sdpa_nodes(gm)) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_sdpa_and_ln_values_exact_both_spellings(monkeypatch, engine) -> None:
    """Census spellings (aten, masked+scaled SDPA; weightless LN) keep values."""

    class _Census(nn.Module):
        def forward(self, x, mask):
            y = x.transpose(1, 2)
            a = F.scaled_dot_product_attention(y, y, y, attn_mask=mask, scale=0.125)
            b = F.layer_norm(a.transpose(1, 2), (8,), None, None, 1e-6)
            return b * 1.0

    torch.manual_seed(9)
    x = torch.randn(2, 4, 8)
    mask = torch.ones(2, 8, 8, dtype=torch.bool)
    mask[0, 0, 3] = False
    gm = fx.symbolic_trace(_Census().eval())
    events, reference, output = _run_gm(monkeypatch, engine, gm, x, mask)
    assert events
    assert torch.equal(output, reference)
    assert len(_sdpa_nodes(gm)) == 1
    assert len(_ln_nodes(gm)) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_duplicate_rms_norm_and_group_norm_share_and_match_eager(
    monkeypatch, engine
) -> None:
    """Lifted F.rms_norm and F.group_norm CSE/share and preserve exact values."""

    class _NormBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rn_w = nn.Parameter(torch.ones(8))
            self.gn_w = nn.Parameter(torch.ones(4))
            self.gn_b = nn.Parameter(torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (2, 4, 8) -> group_norm(num_groups=2) + rms_norm((8,))
            g1 = F.group_norm(x, 2, self.gn_w, self.gn_b, 1e-5)
            g2 = F.group_norm(x, 2, self.gn_w, self.gn_b, 1e-5)
            r1 = F.rms_norm(g1 + g2, (8,), self.rn_w, 1e-6)
            r2 = F.rms_norm(g1 + g2, (8,), self.rn_w, 1e-6)
            return (r1 + r2) * 1.0

    torch.manual_seed(11)
    x = torch.randn(2, 4, 8)
    gm = fx.symbolic_trace(_NormBlocks().eval())
    events, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert events
    assert torch.allclose(output, reference, atol=1e-6, rtol=1e-6)
    gn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.group_norm.default
    ]
    rn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.rms_norm.default
    ]
    assert len(gn_nodes) == 1
    assert len(rn_nodes) == 1


def test_rms_norm_and_group_norm_spelling_gates_and_declines(monkeypatch) -> None:
    """Spelling validators accept valid forms and fail closed on invalid/lone-bias."""
    from markat.egraph.pass_runner import _group_norm_spelling, _rms_norm_spelling

    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    b = g.placeholder("b")

    rn_ok = g.call_function(F.rms_norm, (x, (8,)), {"weight": w, "eps": 1e-6})
    assert _rms_norm_spelling(rn_ok) == (x, w, ((8,), 1, 1e-6))

    rn_no_eps = g.call_function(F.rms_norm, (x, (8,)))
    assert _rms_norm_spelling(rn_no_eps) == (x, None, ((8,), 0, 0.0))

    rn_bad_shape = g.call_function(F.rms_norm, (x, (0,)))
    assert _rms_norm_spelling(rn_bad_shape) is None

    rn_bad_kw = g.call_function(F.rms_norm, (x, (8,)), {"unknown": 1})
    assert _rms_norm_spelling(rn_bad_kw) is None

    gn_ok = g.call_function(F.group_norm, (x, 2), {"weight": w, "bias": b, "eps": 1e-5})
    assert _group_norm_spelling(gn_ok) == (x, w, b, (2, 1e-5, 1))

    gn_bad_groups = g.call_function(F.group_norm, (x, 0))
    assert _group_norm_spelling(gn_bad_groups) is None

    gn_bad_cudnn = g.call_function(F.group_norm, (x, 2, w, b, 1e-5, "yes"))
    assert _group_norm_spelling(gn_bad_cudnn) is None

    # Exercise remaining decline branches for _rms_norm_spelling & _group_norm_spelling.
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (x,))) is None
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (x, ()))) is None
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (1, (8,)))) is None
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (x, (8,), w), {"weight": w})) is None
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (x, (8,), "bad_w"))) is None
    assert _rms_norm_spelling(g.call_function(F.rms_norm, (x, (8,), w, -1.0))) is None

    assert _group_norm_spelling(g.call_function(F.group_norm, (x,))) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (1, 2))) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (x, 2), {"bad": 1})) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (x, 2, w), {"weight": w})) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (x, 2, "bad_w"))) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (x, 2, w, "bad_b"))) is None
    assert _group_norm_spelling(g.call_function(F.group_norm, (x, 2, w, b, -0.5))) is None

    # Exercise _is_algebraic_node keyword and positional branches and _lift_graph group_norm arities.
    from markat.egraph.pass_runner import _is_algebraic_node

    gn_pos = g.call_function(F.group_norm, (x, 2))
    assert _is_algebraic_node(rn_ok, {}) is True
    assert _is_algebraic_node(gn_ok, {}) is True
    assert _is_algebraic_node(rn_no_eps, {}) is True
    assert _is_algebraic_node(gn_pos, {}) is True

    class _GroupNormArities(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.b = nn.Parameter(torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = F.group_norm(x, 2)
            b_only = F.group_norm(a, 2, None, self.b)
            w_only = F.group_norm(b_only, 2, self.w, None)
            r_no_w = F.rms_norm(w_only, (8,))
            return r_no_w * 1.0

    x = torch.randn(2, 4, 8)
    gm_arities = fx.symbolic_trace(_GroupNormArities().eval())
    events, ref, out = _run_gm(monkeypatch, "rust", gm_arities, x)
    assert events
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)


def test_block_templates_signature_covers_rms_and_group_norm() -> None:
    """Exercise block_templates._whole_block_signature for rms_norm & group_norm."""
    import markat

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.b = nn.Parameter(torch.zeros(4))
            self.rw = nn.Parameter(torch.ones(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = F.group_norm(x, 2, self.w, self.b, 1e-5)
            r = F.rms_norm(g, (8,), self.rw, 1e-6)
            return r * 1.0

    class _RepeatedNorms(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b0 = _Block()
            self.b1 = _Block()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b1(self.b0(x))

    x = torch.randn(2, 4, 8)
    model = _RepeatedNorms().eval()
    with torch.no_grad():
        ref = model(x)
    gm, _ = markat.simplify(model, example_inputs=x)
    with torch.no_grad():
        out = gm(x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # _build_recipe returns None when rms_norm or group_norm has invalid spelling.
    from markat.passes.block_templates import _build_recipe

    for bad_target, bad_args in (
        (F.rms_norm, (())),
        (F.group_norm, 0),
    ):
        bg = fx.Graph()
        bx = bg.placeholder("x")
        bout = bg.call_function(bad_target, (bx, bad_args))
        bg.output(bout)
        sub_gm = fx.GraphModule(torch.nn.Module(), bg)
        assert _build_recipe(sub_gm, set(), {}, set(), ()) is None


