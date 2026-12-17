"""Unit tests for dtype/size helpers, roofline FLOP math, and node-level cost estimation."""

from __future__ import annotations

import math
import operator

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from markat.config import HardwareProfile
from markat.cost_model import (
    RooflineCostModel,
    _dtype_bytes,
    _numel_from_shape,
    bindings_from_bounds,
    extract_node_shape_dtype,
)


class _Meta:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.shape = shape
        self.dtype = dtype


def _node(graph: fx.Graph) -> fx.Node:
    return graph.placeholder("x")


def test_dtype_and_numel_helpers() -> None:
    assert _dtype_bytes(None) == 4
    assert _dtype_bytes(torch.float64) == 8
    assert _dtype_bytes(torch.int8) == 1
    assert _dtype_bytes(torch.bool) == 1
    assert _dtype_bytes(torch.complex64) == 4

    assert _numel_from_shape(None) == 0
    assert _numel_from_shape((2, 3)) == 6
    assert _numel_from_shape((0, 3)) == 3
    assert _numel_from_shape(("bad", 3)) == 192  # unparseable symbol falls back to 64


def test_extract_node_shape_dtype_metadata_variants() -> None:
    graph = fx.Graph()
    node = _node(graph)

    node.meta["tensor_meta"] = _Meta((2, 3), torch.float16)
    assert extract_node_shape_dtype(node) == ((2, 3), torch.float16)

    node.meta["tensor_meta"] = [_Meta((4, 5), torch.int8)]
    assert extract_node_shape_dtype(node) == ((4, 5), torch.int8)

    node.meta.pop("tensor_meta")
    node.meta["val"] = torch.randn(6, 7, dtype=torch.bfloat16)
    assert extract_node_shape_dtype(node) == ((6, 7), torch.bfloat16)

    node.meta["val"] = [torch.randn(8, 9, dtype=torch.float64)]
    assert extract_node_shape_dtype(node) == ((8, 9), torch.float64)

    node.meta.pop("val")
    node.meta["markat_shape"] = (10, 11)
    node.meta["markat_dtype"] = torch.int32
    assert extract_node_shape_dtype(node) == ((10, 11), torch.int32)

    node.meta.pop("markat_shape")
    node.meta.pop("markat_dtype")
    assert extract_node_shape_dtype(node) == (None, None)


def test_matmul_flops_branches() -> None:
    model = RooflineCostModel()
    assert model.matmul_flops((), (4,)) == 0.0
    assert model.matmul_flops((4,), (4,)) == 8.0
    assert model.matmul_flops((2, 4), (4,)) == 16.0
    assert model.matmul_flops((4, 8), (8, 16)) == 2 * 4 * 16 * 8
    assert model.matmul_flops((2, 4, 8), (3, 8, 16)) == 2 * 3 * 4 * 16 * 8
    assert model.matmul_flops((2, 4, 8), (1, 8, 16)) == 2 * 2 * 4 * 16 * 8
    assert model.matmul_flops((1, 4, 8), (2, 8, 16)) == 2 * 2 * 4 * 16 * 8


def test_parameter_bytes_counts_shared_and_custom() -> None:
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.randn(4, 4))
            self.p2 = self.p  # same tensor registered twice
            self.register_buffer("qweight", torch.zeros(8, dtype=torch.int8))
            self.register_buffer("scales", torch.zeros(8))
            self.register_buffer("other", torch.zeros(8))

    class Custom(nn.Module):
        def effective_parameter_bytes(self) -> int:
            return 123

    model = RooflineCostModel()
    # 16 float32 params + 8 int8 qweight + 8 float32 scales; "other" is ignored.
    assert model.module_parameter_bytes(Shared()) == 16 * 4 + 8 + 8 * 4
    assert model.module_parameter_bytes(Custom()) == 123.0


def test_estimate_node_cost_for_modules() -> None:
    model = RooflineCostModel()
    x = torch.randn(4, 8)

    lin_gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 16)))
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(lin_gm, (x,))
    lin_node = next(n for n in lin_gm.graph.nodes if n.op == "call_module")
    flops, mem = model.estimate_node_cost(lin_node, dict(lin_gm.named_modules()))
    assert flops == 2 * 4 * 8 * 16
    assert mem > 0

    conv_gm = fx.symbolic_trace(nn.Sequential(nn.Conv2d(4, 8, 3, padding=1)))
    propagate_metadata(conv_gm, (torch.randn(2, 4, 8, 8),))
    conv_node = next(n for n in conv_gm.graph.nodes if n.op == "call_module")
    conv_flops, _ = model.estimate_node_cost(conv_node, dict(conv_gm.named_modules()))
    assert conv_flops == 2 * 2 * 8 * 8 * 8 * 4 * 3 * 3

    # Missing module metadata falls through to a zero-FLOP estimate.
    assert model.estimate_node_cost(lin_node, {})[0] == 0.0

    # Placeholders and get_attr nodes cost nothing.
    placeholder = next(n for n in lin_gm.graph.nodes if n.op == "placeholder")
    assert model.estimate_node_cost(placeholder, {}) == (0.0, 0.0)


def test_estimate_node_cost_for_attention_and_norms() -> None:
    model = RooflineCostModel()

    class MHA(nn.Module):
        def __init__(self, batch_first: bool) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(16, 4, batch_first=batch_first)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=False)
            return out

    for batch_first, shape in ((True, (2, 8, 16)), (False, (8, 2, 16))):
        gm = fx.symbolic_trace(MHA(batch_first).eval())
        from markat.frontend.metadata import propagate_metadata

        propagate_metadata(gm, (torch.randn(*shape),))
        node = next(n for n in gm.graph.nodes if n.op == "call_module")
        flops, _ = model.estimate_node_cost(node, dict(gm.named_modules()))
        assert flops > 0

    ln_gm = fx.symbolic_trace(nn.Sequential(nn.LayerNorm(8)))
    from markat.frontend.metadata import propagate_metadata as pm

    pm(ln_gm, (torch.randn(4, 8),))
    ln_node = next(n for n in ln_gm.graph.nodes if n.op == "call_module")
    assert model.estimate_node_cost(ln_node, dict(ln_gm.named_modules()))[0] == 5.0 * 4 * 8

    ident_gm = fx.symbolic_trace(nn.Sequential(nn.Identity()))
    pm(ident_gm, (torch.randn(4, 8),))
    ident_node = next(n for n in ident_gm.graph.nodes if n.op == "call_module")
    assert model.estimate_node_cost(ident_node, dict(ident_gm.named_modules()))[0] == 4 * 8


def test_estimate_node_cost_for_functions() -> None:
    model = RooflineCostModel()

    class Ops(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(8, 16))

        def forward(
            self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            mm = torch.matmul(x, self.w)
            am = torch.addmm(self.w[:, 0], x, self.w)
            lin = F.linear(x, self.w.t())
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            reshaped = torch.reshape(mm, (4, 16))
            contig = reshaped.contiguous()
            relu = torch.relu(mm)
            return attn + contig + relu + am + lin

    gm = fx.symbolic_trace(Ops().eval())
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(
        gm,
        (
            torch.randn(4, 8),
            torch.randn(1, 4, 8, 16),
            torch.randn(1, 4, 8, 16),
            torch.randn(1, 4, 8, 16),
        ),
    )
    modules = dict(gm.named_modules())
    by_target = {}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method"):
            by_target.setdefault(getattr(node.target, "__name__", str(node.target)), node)

    assert model.estimate_node_cost(by_target["matmul"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["addmm"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["linear"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["scaled_dot_product_attention"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["reshape"], modules)[0] == 0.0
    assert model.estimate_node_cost(by_target["contiguous"], modules)[0] == 0.0
    assert model.estimate_node_cost(by_target["relu"], modules)[0] > 0


def test_estimate_node_cost_for_cost_only_registered_ops() -> None:
    """Registered cost-only ops keep their exact pre-registry formulas."""
    model = RooflineCostModel()

    class CostOnlyOps(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(8, 16))
            self.register_buffer("b", torch.randn(16))

        def forward(
            self,
            x: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
        ) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], ...]:
            am = torch.addmm(self.b, x, self.w)  # (4, 16)
            attn_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_full = F.scaled_dot_product_attention(q, k, v)
            item = am[0]  # (16,)
            first, _ = torch.split(item, 8, dim=0)
            chunks = item.chunk(2)
            cloned = am.clone()
            return am, attn_causal, attn_full, item, first, chunks, cloned

    gm = fx.symbolic_trace(CostOnlyOps().eval())
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(
        gm,
        (
            torch.randn(4, 8),
            torch.randn(1, 2, 4, 8),
            torch.randn(1, 2, 4, 8),
            torch.randn(1, 2, 4, 8),
        ),
    )
    modules = dict(gm.named_modules())

    def _first(predicate):
        return next(n for n in gm.graph.nodes if predicate(n))

    addmm_node = _first(lambda n: n.op == "call_function" and n.target is torch.addmm)
    sdpa_causal = _first(
        lambda n: n.op == "call_function"
        and n.target is F.scaled_dot_product_attention
        and n.kwargs.get("is_causal", False)
    )
    sdpa_full = _first(
        lambda n: n.op == "call_function"
        and n.target is F.scaled_dot_product_attention
        and not n.kwargs.get("is_causal", False)
    )
    getitem_node = _first(
        lambda n: n.op == "call_function" and n.target is operator.getitem
    )
    split_node = _first(lambda n: n.op == "call_function" and n.target is torch.split)
    chunk_node = _first(lambda n: n.op == "call_method" and n.target == "chunk")
    clone_node = _first(lambda n: n.op == "call_method" and n.target == "clone")

    # addmm: matmul FLOPs of the last two operands (bias first), and the
    # default read-inputs + write-output memory.
    flops, mem = model.estimate_node_cost(addmm_node, modules)
    assert flops == model.matmul_flops((4, 8), (8, 16)) == 2.0 * 4 * 16 * 8
    assert mem == (16 + 32 + 128 + 64) * 4

    # SDPA: dense attention, discounted by 0.5 only for causal q/k of equal
    # length; memory stays the default read + write traffic.
    assert model.estimate_node_cost(sdpa_causal, modules)[0] == 0.5 * 4.0 * 1 * 2 * 4 * 4 * 8
    assert model.estimate_node_cost(sdpa_full, modules)[0] == 4.0 * 1 * 2 * 4 * 4 * 8
    assert model.estimate_node_cost(sdpa_causal, modules)[1] == (3 * 64 + 64) * 4

    # Metadata-only selection/view ops: zero FLOPs, 15% of the output bytes
    # (split/chunk output = first chunk of the (16,) input).
    for node, out_numel in ((getitem_node, 16), (split_node, 8), (chunk_node, 8)):
        flops, mem = model.estimate_node_cost(node, modules)
        assert flops == 0.0
        assert mem == out_numel * 4 * 0.15

    # clone: full read + write copy, no arithmetic.
    flops, mem = model.estimate_node_cost(clone_node, modules)
    assert flops == 0.0
    assert mem == (4 * 16 + 4 * 16) * 4


def test_estimate_node_cost_prices_narrow_as_view() -> None:
    """``torch.narrow`` is a metadata-only view like ``split``/``getitem``.

    MKT-236: the e-graph splicer materialises a static slice e-node as
    ``torch.narrow``. Pricing that view as a full read+write copy (while the
    ``split`` + ``getitem`` chain it replaces costs 15% of the output bytes)
    made the report's estimated memory traffic rise on a masked-attention
    graph even though the splice only removed view nodes. Every spelling of
    the op -- functional, method, and the ATen overload ``torch.export``
    emits -- must price as the same view.
    """

    class _NarrowOps(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.narrow(x, 0, 0, 2), x.narrow(1, 0, 8)

    model = RooflineCostModel()
    gm = fx.symbolic_trace(_NarrowOps().eval())
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (torch.randn(4, 16),))
    modules = dict(gm.named_modules())

    narrow_fn = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.narrow
    )
    narrow_method = next(
        n for n in gm.graph.nodes if n.op == "call_method" and n.target == "narrow"
    )
    # Both selections are (2, 16) / (4, 8): 32 elements at float32.
    for node in (narrow_fn, narrow_method):
        flops, mem = model.estimate_node_cost(node, modules)
        assert flops == 0.0
        assert mem == 32 * 4 * 0.15

    # The ATen overload spelling an exported graph carries.
    graph = fx.Graph()
    src = graph.placeholder("x")
    src.meta["tensor_meta"] = _Meta((4, 16), torch.float32)
    aten_node = graph.call_function(torch.ops.aten.narrow.default, (src, 0, 0, 2))
    aten_node.meta["tensor_meta"] = _Meta((2, 16), torch.float32)
    flops, mem = model.estimate_node_cost(aten_node, {})
    assert flops == 0.0
    assert mem == 32 * 4 * 0.15


def test_estimate_node_cost_for_aten_sdpa_overload() -> None:
    """``torch.ops.aten.scaled_dot_product_attention.default`` costs like F.sdpa.

    ``torch.export`` graphs carry the ATen overload as the ``call_function``
    target; the pre-registry cost model classified it through the substring
    heuristic, so the registry must resolve it to the same descriptor
    and keep the exact formula.
    """
    model = RooflineCostModel()
    from markat.egraph.pass_runner import _is_algebraic_node
    from markat.ir.ops_registry import lookup_op

    packet = getattr(torch.ops.aten, "scaled_dot_product_attention", None)
    aten_sdpa = getattr(packet, "default", None) if packet is not None else None
    assert aten_sdpa is not None, (
        "torch build lacks aten::scaled_dot_product_attention.default"
    )

    graph = fx.Graph()
    q = graph.placeholder("q")
    q.meta["markat_shape"] = (1, 2, 4, 8)
    q.meta["markat_dtype"] = torch.float32
    k = graph.placeholder("k")
    k.meta["markat_shape"] = (1, 2, 4, 8)
    k.meta["markat_dtype"] = torch.float32
    v = graph.placeholder("v")
    v.meta["markat_shape"] = (1, 2, 4, 8)
    v.meta["markat_dtype"] = torch.float32
    dense = graph.call_function(aten_sdpa, (q, k, v))
    dense.meta["markat_shape"] = (1, 2, 4, 8)
    dense.meta["markat_dtype"] = torch.float32
    causal = graph.call_function(aten_sdpa, (q, k, v), {"is_causal": True})
    causal.meta["markat_shape"] = (1, 2, 4, 8)
    causal.meta["markat_dtype"] = torch.float32
    # Rank guard: 3-D inputs model no FLOPs, same as the F.* spelling.
    q3 = graph.placeholder("q3")
    q3.meta["markat_shape"] = (2, 8, 16)
    q3.meta["markat_dtype"] = torch.float32
    k3 = graph.placeholder("k3")
    k3.meta["markat_shape"] = (2, 8, 16)
    k3.meta["markat_dtype"] = torch.float32
    v3 = graph.placeholder("v3")
    v3.meta["markat_shape"] = (2, 8, 16)
    v3.meta["markat_dtype"] = torch.float32
    ranked = graph.call_function(aten_sdpa, (q3, k3, v3))
    ranked.meta["markat_shape"] = (2, 8, 16)
    ranked.meta["markat_dtype"] = torch.float32
    fn_dense = graph.call_function(F.scaled_dot_product_attention, (q, k, v))
    fn_dense.meta["markat_shape"] = (1, 2, 4, 8)
    fn_dense.meta["markat_dtype"] = torch.float32
    fn_causal = graph.call_function(
        F.scaled_dot_product_attention, (q, k, v), {"is_causal": True}
    )
    fn_causal.meta["markat_shape"] = (1, 2, 4, 8)
    fn_causal.meta["markat_dtype"] = torch.float32
    graph.output((dense, causal, ranked, fn_dense, fn_causal))
    fx.GraphModule(nn.Module(), graph)

    # Identical FLOPs formula to the F.* spelling, causal 0.5 included.
    assert model.estimate_node_cost(dense, {}) == model.estimate_node_cost(fn_dense, {})
    assert model.estimate_node_cost(causal, {}) == model.estimate_node_cost(fn_causal, {})
    assert model.estimate_node_cost(dense, {})[0] == 4.0 * 1 * 2 * 4 * 4 * 8
    assert model.estimate_node_cost(causal, {})[0] == 0.5 * 4.0 * 1 * 2 * 4 * 4 * 8
    assert model.estimate_node_cost(ranked, {})[0] == 0.0
    # Default read-inputs + write-output memory for the dense spelling.
    assert model.estimate_node_cost(dense, {})[1] == (3 * 64 + 64) * 4

    # The overload resolves to the same descriptor as the F.* spelling:
    # classified by the cost model, and (since MKT-1379) liftable by the
    # e-graph gate under its validated spelling contract. The gate is
    # syntactic (shape provability is the lowering pass's job), so all
    # three spellings pass it; the 3-D ranked form still lifts at lowering
    # (SDPA accepts rank >= 2) while costing zero FLOPs above.
    descriptor = lookup_op(dense)
    assert descriptor is lookup_op(causal) is lookup_op(fn_dense)
    assert descriptor is not None
    assert descriptor.name == "scaled_dot_product_attention"
    assert descriptor.liftable is True
    assert _is_algebraic_node(dense, {}) is True
    assert _is_algebraic_node(causal, {}) is True
    assert _is_algebraic_node(ranked, {}) is True


def test_estimate_node_cost_sdpa_guards() -> None:
    """SDPA cost only applies to 4-D inputs; the causal factor needs seq_q == seq_k."""
    model = RooflineCostModel()
    from markat.frontend.metadata import propagate_metadata

    # 3-D q/k/v: the 4-D formula does not apply and FLOPs stay zero.
    class Ranks3(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    gm = fx.symbolic_trace(Ranks3())
    propagate_metadata(gm, (torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16)))
    node = next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.scaled_dot_product_attention
    )
    assert model.estimate_node_cost(node, dict(gm.named_modules()))[0] == 0.0

    # Boundary: is_causal with seq_q != seq_k keeps the factor at 1.0. Built
    # by hand because causal cross-attention is not executed here.
    graph = fx.Graph()
    q = graph.placeholder("q")
    q.meta["markat_shape"] = (1, 2, 4, 8)
    q.meta["markat_dtype"] = torch.float32
    k = graph.placeholder("k")
    k.meta["markat_shape"] = (1, 2, 6, 8)
    k.meta["markat_dtype"] = torch.float32
    v = graph.placeholder("v")
    v.meta["markat_shape"] = (1, 2, 6, 8)
    v.meta["markat_dtype"] = torch.float32
    sdpa = graph.call_function(
        F.scaled_dot_product_attention, (q, k, v), {"is_causal": True}
    )
    sdpa.meta["markat_shape"] = (1, 2, 4, 8)
    sdpa.meta["markat_dtype"] = torch.float32
    graph.output(sdpa)
    fx.GraphModule(nn.Module(), graph)
    assert model.estimate_node_cost(sdpa, {})[0] == 4.0 * 1 * 2 * 4 * 6 * 8


def test_estimate_node_cost_registry_fallbacks_and_degenerate_calls() -> None:
    """Unregistered targets and degenerate registered calls behave as before."""
    model = RooflineCostModel()
    from markat.frontend.metadata import propagate_metadata

    # Negative path: unregistered function and method targets take the
    # generic fallback (one flop per output element, in + out memory).
    class Unknown(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.relu(x), x.sigmoid()

    gm = fx.symbolic_trace(Unknown())
    propagate_metadata(gm, (torch.randn(4, 16),))
    by_name: dict[str, fx.Node] = {}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method"):
            by_name.setdefault(getattr(node.target, "__name__", node.target), node)
    for name in ("relu", "sigmoid"):
        flops, mem = model.estimate_node_cost(by_name[name], {})
        assert flops == 64.0
        assert mem == (64 + 64) * 4

    # Invalid/boundary: registered contractions with missing inputs model
    # no FLOPs but keep the default memory traffic.
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (4, 8)
    x.meta["markat_dtype"] = torch.float32
    mm = graph.call_function(torch.mm, (x,))
    mm.meta["markat_shape"] = (4, 16)
    mm.meta["markat_dtype"] = torch.float32
    lin = graph.call_function(F.linear, (mm,))
    lin.meta["markat_shape"] = (4, 16)
    lin.meta["markat_dtype"] = torch.float32
    addmm = graph.call_function(torch.addmm, (lin,))
    addmm.meta["markat_shape"] = (4, 16)
    addmm.meta["markat_dtype"] = torch.float32
    graph.output((mm, lin, addmm))
    fx.GraphModule(nn.Module(), graph)
    for node in (mm, lin, addmm):
        flops, mem = model.estimate_node_cost(node, {})
        assert flops == 0.0
        assert mem > 0.0

    # Boundary: addmm with only two tensor inputs charges the matmul of the
    # first two, exactly as the pre-registry classification did.
    graph2 = fx.Graph()
    a = graph2.placeholder("a")
    a.meta["markat_shape"] = (4, 8)
    a.meta["markat_dtype"] = torch.float32
    b = graph2.placeholder("b")
    b.meta["markat_shape"] = (8, 16)
    b.meta["markat_dtype"] = torch.float32
    am2 = graph2.call_function(torch.addmm, (a, b))
    am2.meta["markat_shape"] = (4, 16)
    am2.meta["markat_dtype"] = torch.float32
    graph2.output(am2)
    fx.GraphModule(nn.Module(), graph2)
    flops, _ = model.estimate_node_cost(am2, {})
    assert flops == 2.0 * 4 * 16 * 8

    # Boundary: a node with no metadata at all estimates zero bytes.
    graph3 = fx.Graph()
    bare_in = graph3.placeholder("bare")
    bare = graph3.call_function(operator.getitem, (bare_in, 0))
    graph3.output(bare)
    fx.GraphModule(nn.Module(), graph3)
    flops, mem = model.estimate_node_cost(bare, {})
    assert flops == 0.0
    assert mem == 0.0


def test_evaluate_graph_aggregates() -> None:
    torch.manual_seed(130)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)))
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (torch.randn(2, 8),))
    stats = RooflineCostModel(HardwareProfile()).evaluate_graph(gm)
    assert stats.num_call_ops == 3
    assert stats.estimated_flops > 0
    assert stats.parameter_bytes > 0
    assert stats.estimated_mem_bytes > 0
    assert math.isfinite(stats.estimated_flops)


def test_cost_estimates_do_not_depend_on_hardware_profile() -> None:
    torch.manual_seed(131)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)))
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (torch.randn(4, 8),))

    slow = RooflineCostModel(
        HardwareProfile(
            name="slow",
            peak_tflops_fp32=0.01,
            memory_bandwidth_gbps=1.0,
            kernel_launch_overhead_us=500.0,
        )
    )
    fast = RooflineCostModel(
        HardwareProfile(
            name="fast",
            peak_tflops_fp32=1000.0,
            memory_bandwidth_gbps=5000.0,
            kernel_launch_overhead_us=0.01,
        )
    )
    # Identical deterministic work units regardless of the declared hardware.
    assert slow.evaluate_graph(gm) == fast.evaluate_graph(gm)
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    modules = dict(gm.named_modules())
    assert slow.estimate_node_cost(node, modules) == fast.estimate_node_cost(node, modules)
    assert slow.estimate_node_cost(node, modules)[0] > 0


class _DynamicLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _dynamic_linear_gm() -> fx.GraphModule:
    from markat.frontend.metadata import propagate_metadata

    gm = fx.symbolic_trace(_DynamicLinear().eval())
    propagate_metadata(
        gm,
        (torch.randn(4, 16),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    return gm


def test_numel_from_shape_resolves_bindings_and_expression() -> None:
    batch = sympy.Symbol("batch", integer=True, positive=True)
    assert _numel_from_shape((batch, 16), bindings={"batch": 1}) == 16
    assert _numel_from_shape((batch, 16), bindings={"batch": 4}) == 64
    assert _numel_from_shape((batch, 16), bindings={"batch": 8}) == 128
    # Undeclared symbol keeps the conservative fallback.
    assert _numel_from_shape((sympy.Symbol("s0"), 16)) == 64 * 16
    # Derived symbolic expressions resolve when every free symbol is bound.
    assert _numel_from_shape((2 * batch, 8), bindings={"batch": 4}) == 64


def test_resolve_dim_value_falls_back_for_non_numeric_expression() -> None:
    batch = sympy.Symbol("batch", integer=True, positive=True)
    expression = sympy.sqrt(-batch)  # non-real when bound to a positive batch
    assert _numel_from_shape((expression, 3), bindings={"batch": 2}) == 64 * 3


def test_estimate_node_cost_on_detached_graph_uses_default_bindings() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (4, 8)
    x.meta["markat_dtype"] = torch.float32
    node = graph.call_function(torch.relu, (x,))
    node.meta["markat_shape"] = (4, 8)
    node.meta["markat_dtype"] = torch.float32
    graph.output(node)

    flops, mem = RooflineCostModel().estimate_node_cost(node, {})
    assert flops == 32.0
    assert mem == (32 + 32) * 4


def test_bindings_from_bounds_modes_and_invalid_mode() -> None:
    bounds = {"batch": (1, 4, 8)}
    assert bindings_from_bounds(bounds, "min") == {"batch": 1}
    assert bindings_from_bounds(bounds, "typical") == {"batch": 4}
    assert bindings_from_bounds(bounds, "max") == {"batch": 8}
    # Unbounded endpoints fall back to the typical value.
    assert bindings_from_bounds({"seq": (4, 6, None)}, "max") == {"seq": 6}
    assert bindings_from_bounds({"seq": (None, 6, None)}, "min") == {"seq": 6}
    with pytest.raises(ValueError, match="mode"):
        bindings_from_bounds(bounds, "median")


def test_dynamic_bindings_scale_flops_and_typical_is_not_64() -> None:
    gm = _dynamic_linear_gm()
    model = RooflineCostModel()

    one = model.evaluate_graph(gm, bindings={"batch": 1})
    typical = model.evaluate_graph(gm, bindings={"batch": 4})
    eight = model.evaluate_graph(gm, bindings={"batch": 8})

    assert one.estimated_flops == 2 * 1 * 16 * 32
    assert typical.estimated_flops == 2 * 4 * 16 * 32
    assert eight.estimated_flops == 2 * 8 * 16 * 32
    assert one.estimated_flops < typical.estimated_flops < eight.estimated_flops
    assert one.estimated_mem_bytes < typical.estimated_mem_bytes < eight.estimated_mem_bytes


def test_evaluate_graph_uses_declared_typical_automatically() -> None:
    gm = _dynamic_linear_gm()
    model = RooflineCostModel()

    stats = model.evaluate_graph(gm)
    assert stats.estimated_flops == 2 * 4 * 16 * 32
    assert stats.estimated_flops != 2 * 64 * 16 * 32


def test_undeclared_symbolic_shape_still_falls_back_to_64() -> None:
    from markat.frontend.metadata import propagate_metadata

    gm = fx.symbolic_trace(_DynamicLinear().eval())
    propagate_metadata(gm)
    stats = RooflineCostModel().evaluate_graph(gm)
    assert stats.estimated_flops == 2 * 64 * 16 * 32


def test_dynamic_min_typical_max_is_non_decreasing() -> None:
    gm = _dynamic_linear_gm()
    model = RooflineCostModel()
    bounds = gm.meta["markat_dim_bounds"]
    flops = [
        model.evaluate_graph(gm, bindings=bindings_from_bounds(bounds, mode)).estimated_flops
        for mode in ("min", "typical", "max")
    ]
    assert flops == sorted(flops)


def _module_cost(
    module: nn.Module, input_shape: tuple[int, ...]
) -> tuple[float, float]:
    from markat.frontend.metadata import propagate_metadata

    gm = fx.symbolic_trace(nn.Sequential(module).eval())
    propagate_metadata(gm, (torch.randn(*input_shape),))
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    return RooflineCostModel().estimate_node_cost(node, dict(gm.named_modules()))


@pytest.mark.parametrize(
    ("module", "input_shape", "expected_flops"),
    [
        (nn.Conv1d(3, 8, 3, stride=2, padding=1, dilation=2), (2, 3, 16), 2 * 2 * 8 * 7 * 3 * 3),
        (
            nn.Conv3d(3, 8, 3, stride=2, padding=1),
            (2, 3, 8, 10, 12),
            2 * 2 * 8 * 4 * 5 * 6 * 3 * 27,
        ),
        (
            nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, output_padding=1),
            (2, 4, 8, 8),
            2 * 2 * 4 * 8 * 8 * 6 * 9,
        ),
        (nn.Conv2d(4, 4, 3, padding=1, groups=4), (2, 4, 8, 8), 2 * 2 * 4 * 8 * 8 * 1 * 9),
        (nn.Conv2d(4, 6, 3, padding=1, groups=2), (2, 4, 8, 8), 2 * 2 * 6 * 8 * 8 * 2 * 9),
    ],
)
def test_conv_module_flops_are_exact(
    module: nn.Module, input_shape: tuple[int, ...], expected_flops: float
) -> None:
    flops, mem = _module_cost(module, input_shape)
    assert flops == expected_flops
    assert mem > 0


@pytest.mark.parametrize(
    ("module", "input_shape"),
    [
        (nn.GroupNorm(2, 4), (2, 4, 8, 8)),
        (nn.InstanceNorm2d(4), (2, 4, 8, 8)),
        (nn.RMSNorm(8), (2, 4, 8)),
    ],
)
def test_new_norm_modules_use_norm_flop_constant(
    module: nn.Module, input_shape: tuple[int, ...]
) -> None:
    flops, mem = _module_cost(module, input_shape)
    assert flops == 5.0 * math.prod(input_shape)
    assert mem > 0


def _function_cost(
    module: nn.Module, example_inputs: tuple[torch.Tensor, ...], target: object
) -> tuple[float, float]:
    from markat.frontend.metadata import propagate_metadata

    gm = fx.symbolic_trace(module.eval())
    propagate_metadata(gm, example_inputs)
    node = next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is target
    )
    return RooflineCostModel().estimate_node_cost(node, {})


def test_interpolate_and_grid_sample_costs_are_work_proportional() -> None:
    class Nearest(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=(16, 16), mode="nearest")

    class Bilinear(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)

    class GridSample(nn.Module):
        def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(x, grid, align_corners=False)

    out_numel = 2 * 3 * 16 * 16
    nearest_flops, nearest_mem = _function_cost(
        Nearest(), (torch.randn(2, 3, 8, 8),), F.interpolate
    )
    bilinear_flops, bilinear_mem = _function_cost(
        Bilinear(), (torch.randn(2, 3, 8, 8),), F.interpolate
    )
    assert nearest_flops == 1.0 * out_numel
    assert bilinear_flops == 4.0 * out_numel
    assert bilinear_flops == 4.0 * nearest_flops
    assert nearest_mem == bilinear_mem == (2 * 3 * 8 * 8 + out_numel) * 4

    grid_numel = 2 * 3 * 5 * 6
    grid_flops, grid_mem = _function_cost(
        GridSample(),
        (torch.randn(2, 3, 8, 8), torch.rand(2, 5, 6, 2) * 2 - 1),
        F.grid_sample,
    )
    assert grid_flops == 8.0 * grid_numel
    # Not the unknown-op one-flop-per-output fallback.
    assert grid_flops != 1.0 * grid_numel
    assert grid_mem > 0


def test_interpolate_positional_mode_and_missing_shape() -> None:
    model = RooflineCostModel()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    # size=None, scale_factor=2.0, mode passed positionally.
    node = graph.call_function(F.interpolate, (x, None, 2.0, "nearest"))
    node.meta["markat_shape"] = (2, 3, 16, 16)
    node.meta["markat_dtype"] = torch.float32
    graph.output(node)
    fx.GraphModule(nn.Module(), graph)

    assert model.estimate_node_cost(node, {})[0] == 1.0 * 2 * 3 * 16 * 16

    # No output metadata: nothing to size the work from.
    graph = fx.Graph()
    x = graph.placeholder("x")
    bare = graph.call_function(F.interpolate, (x, (16, 16)))
    graph.output(bare)
    fx.GraphModule(nn.Module(), graph)
    assert model.estimate_node_cost(bare, {})[0] == 0.0


def test_conv_cost_guards_without_metadata() -> None:
    model = RooflineCostModel()

    # Forward conv without output metadata models no FLOPs.
    root = nn.Module()
    root.conv = nn.Conv2d(3, 4, 3)  # type: ignore[attr-defined]
    graph = fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_module("conv", (x,))
    graph.output(call)
    gm = fx.GraphModule(root, graph)
    assert model.estimate_node_cost(call, dict(gm.named_modules()))[0] == 0.0

    # Transposed conv without input metadata models no FLOPs.
    root = nn.Module()
    root.conv = nn.ConvTranspose2d(4, 6, 3)  # type: ignore[attr-defined]
    graph = fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_module("conv", (x,))
    graph.output(call)
    gm = fx.GraphModule(root, graph)
    assert model.estimate_node_cost(call, dict(gm.named_modules()))[0] == 0.0

    # Transposed conv on an unsupported rank models no FLOPs.
    root = nn.Module()
    root.conv = nn.ConvTranspose2d(4, 6, 3)  # type: ignore[attr-defined]
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 4, 8, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    call = graph.call_module("conv", (x,))
    call.meta["markat_shape"] = (2, 6, 16, 16, 16)
    call.meta["markat_dtype"] = torch.float32
    graph.output(call)
    gm = fx.GraphModule(root, graph)
    assert model.estimate_node_cost(call, dict(gm.named_modules()))[0] == 0.0


def test_dynamic_conv_and_interpolate_flops_scale_with_bindings() -> None:
    from markat.frontend.metadata import propagate_metadata

    class Conv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    class Interp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, scale_factor=2, mode="nearest")

    model = RooflineCostModel()
    conv_gm = fx.symbolic_trace(Conv().eval())
    propagate_metadata(
        conv_gm,
        (torch.randn(4, 3, 8, 8),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    per_batch = 2 * 1 * 8 * 8 * 8 * 3 * 9
    assert model.evaluate_graph(conv_gm, bindings={"batch": 1}).estimated_flops == per_batch
    assert model.evaluate_graph(conv_gm, bindings={"batch": 8}).estimated_flops == 8 * per_batch

    interp_gm = fx.symbolic_trace(Interp().eval())
    propagate_metadata(
        interp_gm,
        (torch.randn(4, 3, 8, 8),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    assert (
        model.evaluate_graph(interp_gm, bindings={"batch": 2}).estimated_flops
        == 1.0 * 2 * 3 * 16 * 16
    )


def test_interpolate_int_size_graph_flops() -> None:
    from markat.frontend.metadata import propagate_metadata

    class IntSize(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=12, mode="nearest")

    model = RooflineCostModel()
    expected = 1.0 * 2 * 3 * 12 * 12

    # Concrete ShapeProp path.
    concrete_gm = fx.symbolic_trace(IntSize().eval())
    propagate_metadata(concrete_gm, (torch.randn(2, 3, 8, 8),))
    assert model.evaluate_graph(concrete_gm).estimated_flops == expected

    # Dynamic path resolves the batch symbol at a concrete binding.
    dynamic_gm = fx.symbolic_trace(IntSize().eval())
    propagate_metadata(
        dynamic_gm,
        (torch.randn(2, 3, 8, 8),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    assert (
        model.evaluate_graph(dynamic_gm, bindings={"batch": 2}).estimated_flops
        == expected
    )


def test_grid_sample_five_dimensional_cost_uses_output_shape() -> None:
    from markat.frontend.metadata import _propagate_shapes_from_seeds

    class GridSample5D(nn.Module):
        def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(x, grid, align_corners=False)

    gm = fx.symbolic_trace(GridSample5D().eval())
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    _propagate_shapes_from_seeds(
        gm,
        {placeholders[0]: (2, 3, 4, 8, 8), placeholders[1]: (2, 4, 5, 6, 3)},
        placeholder_dtype_default=True,
    )
    node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.grid_sample
    )
    assert node.meta["markat_shape"] == (2, 3, 4, 5, 6)
    assert RooflineCostModel().estimate_node_cost(node, {})[0] == 8.0 * 2 * 3 * 4 * 5 * 6


def test_exported_aten_linear_matmul_and_layout_only_flops() -> None:
    """Exported ATen GEMM overloads get full 2*M*N*K FLOPs; layout-only ops get 0."""
    from markat.frontend.ingest import ingest_model
    from markat.frontend.metadata import propagate_metadata

    class ExportedOps(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(16, 32)
            self.register_buffer("w2", torch.randn(32, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (4, 16) -> linear: (4, 32) -> unsqueeze/squeeze/unflatten/t: 0 FLOPs
            h = self.fc(x)
            u = h.unsqueeze(1).squeeze(1).unflatten(1, (4, 8)).flatten(1)
            return torch.matmul(u, self.w2).t()

    model = ExportedOps().eval()
    x = torch.randn(4, 16)
    gm = ingest_model(model, (x,), frontend="export")
    propagate_metadata(gm, (x,))
    cm = RooflineCostModel()
    modules = dict(gm.named_modules())

    flops_by_op = {
        str(n.target): cm.estimate_node_cost(n, modules)[0]
        for n in gm.graph.nodes
        if n.op == "call_function"
    }
    assert flops_by_op["aten.linear.default"] == 2.0 * 4 * 16 * 32
    assert flops_by_op["aten.matmul.default"] == 2.0 * 4 * 32 * 8
    for layout_op in (
        "aten.unsqueeze.default",
        "aten.squeeze.dim",
        "aten.unflatten.int",
        "aten.flatten.using_ints",
        "aten.t.default",
    ):
        assert flops_by_op[layout_op] == 0.0


def _report_node(target, in_shapes, out_shape, extra_args=(), kwargs=None, method=None):
    graph = fx.Graph()
    inputs = []
    for index, shape in enumerate(in_shapes):
        placeholder = graph.placeholder(f"x{index}")
        placeholder.meta["tensor_meta"] = _Meta(shape, torch.float32)
        inputs.append(placeholder)
    if method is not None:
        node = graph.call_method(method, tuple(inputs) + tuple(extra_args))
    else:
        node = graph.call_function(target, tuple(inputs) + tuple(extra_args), kwargs or {})
    node.meta["tensor_meta"] = _Meta(out_shape, torch.float32)
    return node


def test_guard_and_report_price_view_ops_identically_on_huge_tensor() -> None:
    """MKT-240: every view e-node prices at the report's 0.15*out_bytes basis.

    The guard priced ``flatten``/``unsqueeze``/``squeeze``/``unflatten``
    e-nodes at the bare 1e-5 tiebreak (zero work even on a huge tensor) and
    ``transpose``/``permute``/``reshape`` at 0.2*out_bytes, while the report
    prices all of them as metadata-only views at 0.15*out_bytes with zero
    FLOPs. A rewrite the guard approved could therefore print as a traffic
    regression. Both sides must evaluate the one view basis (the MKT-236
    slice precedent): 0 FLOPs + 15% of the output bytes.
    """
    from markat.egraph._rs_bridge import make_egraph
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.pass_runner import _make_enode_cost_fn

    model = RooflineCostModel()
    cost_fn = _make_enode_cost_fn(model)
    huge = (16, 1024, 1024)
    # (e-node op, report target, in shape, out shape, extra args, e-node attrs)
    cases = [
        ("flatten", torch.flatten, huge, (16, 1048576), (0, -1), (0, -1)),
        ("unsqueeze", torch.unsqueeze, huge, (16, 1, 1024, 1024), (1,), (1,)),
        ("squeeze", torch.squeeze, (16, 1, 1024, 1024), huge, (1,), (1,)),
        ("unflatten", torch.unflatten, huge, (16, 32, 32, 1024), (1, (32, 32)), (1, (32, 32))),
        ("transpose", torch.transpose, huge, (1024, 16, 1024), (0, 1), (0, 1)),
        ("permute", torch.permute, huge, (1024, 16, 1024), ((1, 0, 2),), ((1, 0, 2),)),
        ("reshape", torch.reshape, huge, (16, 1048576), ((16, 1048576),), ((16, 1048576),)),
    ]
    for op, target, in_shape, out_shape, extra, attrs in cases:
        eg = make_egraph()
        src = eg.add(
            ENode("leaf", (), ("x",)),
            ClassMeta(shape=in_shape, dtype=torch.float32),
        )
        cid = eg.add(
            ENode(op, (src,), attrs),
            ClassMeta(shape=out_shape, dtype=torch.float32),
        )
        enode = next(iter(eg.classes[cid].nodes))
        out_bytes = math.prod(out_shape) * 4
        assert cost_fn(enode, eg) == out_bytes * 0.15 * 1e-9 + 1e-5, op
        node = _report_node(target, [in_shape], out_shape, extra)
        assert model.estimate_node_cost(node, {}) == (0.0, out_bytes * 0.15), op


def test_guard_and_report_price_contiguous_as_full_copy_on_huge_tensor() -> None:
    """MKT-240: ``contiguous`` is the materializing copy (in + out bytes).

    The guard priced the e-node at 0.5*out_bytes while the report (and the
    registry's ``_copy_mem_bytes``) prices a dense read + write of every
    element: input bytes + output bytes, zero FLOPs.
    """
    from markat.egraph._rs_bridge import make_egraph
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.pass_runner import _make_enode_cost_fn

    model = RooflineCostModel()
    cost_fn = _make_enode_cost_fn(model)
    huge = (16, 1024, 1024)
    eg = make_egraph()
    src = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=huge, dtype=torch.float32),
    )
    cid = eg.add(ENode("contiguous", (src,)), ClassMeta(shape=huge, dtype=torch.float32))
    enode = next(iter(eg.classes[cid].nodes))
    in_plus_out = 2 * math.prod(huge) * 4
    assert cost_fn(enode, eg) == in_plus_out * 1e-9 + 1e-5
    node = _report_node(None, [huge], huge, method="contiguous")
    assert model.estimate_node_cost(node, {}) == (0.0, float(in_plus_out))


def test_guard_and_report_price_functional_conv2d_with_real_macs() -> None:
    """MKT-240: functional conv2d prices real MACs on both sides.

    The guard used the exact contraction
    ``2*B*Co*Ho*Wo*(Cin/groups)*Kh*Kw`` plus (inputs + output) traffic
    while the report charged bare output-element FLOPs. The report already
    prices ``nn.Conv2d`` modules with the exact formula
    (``_conv_module_flops``), so the functional spelling adopts the same
    basis -- a 1x1 conv rewritten to a matmul must price identically.
    Bias bytes are part of both sides' input traffic. Unknown-rank
    operands keep the guard's zero-work fallback on both sides.
    """
    from markat.egraph._rs_bridge import make_egraph
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.pass_runner import _make_enode_cost_fn

    model = RooflineCostModel()
    cost_fn = _make_enode_cost_fn(model)

    def _guard_conv(in_shape, weight_shape, out_shape, groups, bias_shape=None):
        eg = make_egraph()
        args = []
        for name, shape in (("x", in_shape), ("w", weight_shape)):
            args.append(
                eg.add(
                    ENode("leaf", (), (name,)),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        if bias_shape is not None:
            args.append(
                eg.add(
                    ENode("leaf", (), ("b",)),
                    ClassMeta(shape=bias_shape, dtype=torch.float32),
                )
            )
        attrs = (1, 1, 1, 1, 1, 1, groups)
        cid = eg.add(
            ENode("conv2d", tuple(args), attrs),
            ClassMeta(shape=out_shape, dtype=torch.float32),
        )
        enode = next(iter(eg.classes[cid].nodes))
        return cost_fn(enode, eg)

    big_in, big_w, big_out = (8, 64, 256, 256), (32, 64, 3, 3), (8, 32, 256, 256)
    big_flops = 2.0 * 8 * 32 * 256 * 256 * 64 * 3 * 3
    big_mem = (math.prod(big_in) + math.prod(big_w) + math.prod(big_out)) * 4
    node = _report_node(
        F.conv2d, [big_in, big_w], big_out, kwargs={"stride": 1, "padding": 1}
    )
    assert model.estimate_node_cost(node, {}) == (big_flops, float(big_mem))
    assert _guard_conv(big_in, big_w, big_out, 1) == (big_flops + big_mem) * 1e-9 + 1e-5

    # Bias: its bytes join the input traffic on both sides.
    node = _report_node(
        F.conv2d, [big_in, big_w, (32,)], big_out, kwargs={"stride": 1, "padding": 1}
    )
    assert model.estimate_node_cost(node, {}) == (big_flops, float(big_mem + 32 * 4))
    assert _guard_conv(big_in, big_w, big_out, 1, (32,)) == (
        big_flops + big_mem + 32 * 4
    ) * 1e-9 + 1e-5

    # Grouped convolution (kwargs and positional spellings), invalid
    # ``groups`` values falling back to 1.
    grp_in, grp_w, grp_out = (4, 64, 32, 32), (32, 32, 3, 3), (4, 32, 32, 32)
    grp_mem = (math.prod(grp_in) + math.prod(grp_w) + math.prod(grp_out)) * 4
    grouped_flops = 2.0 * 4 * 32 * 32 * 32 * (64 // 2) * 3 * 3
    node = _report_node(
        F.conv2d, [grp_in, grp_w], grp_out, kwargs={"stride": 1, "padding": 1, "groups": 2}
    )
    assert model.estimate_node_cost(node, {}) == (grouped_flops, float(grp_mem))
    assert _guard_conv(grp_in, grp_w, grp_out, 2) == (grouped_flops + grp_mem) * 1e-9 + 1e-5

    positional = _report_node(
        F.conv2d,
        [grp_in, grp_w, (32,)],
        grp_out,
        extra_args=(1, 1, 1, 2),
    )
    assert model.estimate_node_cost(positional, {}) == (
        grouped_flops,
        float(grp_mem + 32 * 4),
    )

    for bad_groups in (0, True):
        # No padding in these spellings: the derived extent is 30x30.
        node = _report_node(
            F.conv2d, [grp_in, grp_w], grp_out, kwargs={"groups": bad_groups}
        )
        flops, mem = model.estimate_node_cost(node, {})
        assert flops == 2.0 * 4 * 32 * 30 * 30 * 64 * 3 * 3
        assert mem == float(
            (math.prod(grp_in) + math.prod(grp_w) + 4 * 32 * 30 * 30) * 4
        )

    # Stale output metadata (spliced conv nodes can carry input-shaped
    # meta): the spatial extent derives from operands + attrs, exactly
    # like the guard, and traffic follows the derived output.
    stale = _report_node(
        F.conv2d,
        [big_in, big_w],
        (2, 4, 6, 5),
        kwargs={"stride": (2, 2), "padding": (1, 1)},
    )
    derived_out = (8, 32, 128, 128)
    derived_flops = 2.0 * math.prod(derived_out) * 64 * 3 * 3
    derived_mem = (math.prod(big_in) + math.prod(big_w) + math.prod(derived_out)) * 4
    assert model.estimate_node_cost(stale, {}) == (derived_flops, float(derived_mem))

    missing = _report_node(
        F.conv2d, [big_in, big_w], big_out, kwargs={"stride": 1, "padding": 1}
    )
    missing.meta.pop("tensor_meta")
    assert model.estimate_node_cost(missing, {}) == (big_flops, float(big_mem))

    # Unparseable stride spellings fall back to the unit-stride default;
    # a zero stride cannot form an output extent and keeps zero FLOPs
    # with the default traffic.
    for bad_stride in ("bad", (1, 2, 3), True):
        node = _report_node(
            F.conv2d,
            [big_in, big_w],
            big_out,
            kwargs={"stride": bad_stride, "padding": 1},
        )
        assert model.estimate_node_cost(node, {}) == (big_flops, float(big_mem))
    node = _report_node(
        F.conv2d, [big_in, big_w], big_out, kwargs={"stride": 0, "padding": 1}
    )
    assert model.estimate_node_cost(node, {}) == (0.0, float(big_mem))

    # Unknown-rank operands: the exact arithmetic needs rank-4 shapes, so
    # both sides keep the zero-FLOPs fallback (report still charges the
    # default input + output traffic; the guard's selection prices the
    # e-node at its tiebreak only).
    node = _report_node(F.conv2d, [(8, 64), (32, 64)], (8, 32))
    assert model.estimate_node_cost(node, {}) == (0.0, float((8 * 64 + 32 * 64 + 8 * 32) * 4))
    assert _guard_conv((8, 64), (32, 64), (8, 32), 1) == 1e-5


def test_einsum_flops_accounting() -> None:
    """MKT-1701 (#537): torch.einsum prices exact contraction FLOPs."""
    model = RooflineCostModel()

    # 2-operand batched matmul contraction: 2 * B * I * J * K
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    c = g.placeholder("c")
    a.meta["tensor_meta"] = type("_M", (), {"shape": (2, 4, 8), "dtype": torch.float32})()
    b.meta["tensor_meta"] = type("_M", (), {"shape": (2, 8, 6), "dtype": torch.float32})()
    c.meta["tensor_meta"] = type("_M", (), {"shape": (2, 6, 5), "dtype": torch.float32})()

    n2 = g.call_function(torch.einsum, ("bik,bkj->bij", a, b))
    n2.meta["tensor_meta"] = type("_M", (), {"shape": (2, 4, 6), "dtype": torch.float32})()
    assert model.estimate_node_cost(n2, {})[0] == 2.0 * 2 * 4 * 6 * 8

    # Ellipsis + explicit/implicit output: '...ik,...kj->...ij' and '...ik,...kj'
    n_ell = g.call_function(torch.einsum, ("...ik,...kj", a, b))
    n_ell.meta["tensor_meta"] = type("_M", (), {"shape": (2, 4, 6), "dtype": torch.float32})()
    assert model.estimate_node_cost(n_ell, {})[0] == 2.0 * 2 * 4 * 6 * 8
    n_ell_exp = g.call_function(torch.einsum, ("...ik,...kj->...ij", a, b))
    assert model.estimate_node_cost(n_ell_exp, {})[0] == 2.0 * 2 * 4 * 6 * 8

    # Multi-operand sequential pair contraction: (2,4,8),(2,8,6),(2,6,5) -> (2,4,5)
    # Pair 1: (2,4,8) x (2,8,6) -> (2,4,6): 2 * 2 * 4 * 6 * 8 = 768
    # Pair 2: (2,4,6) x (2,6,5) -> (2,4,5): 2 * 2 * 4 * 5 * 6 = 480
    n3 = g.call_function(torch.einsum, ("bik,bkj,bjl->bil", a, b, c))
    n3.meta["tensor_meta"] = type("_M", (), {"shape": (2, 4, 5), "dtype": torch.float32})()
    assert model.estimate_node_cost(n3, {})[0] == 768.0 + 480.0

    # 1-operand reduction vs pure transpose
    n_sum = g.call_function(torch.einsum, ("bik->bi", a))
    assert model.estimate_node_cost(n_sum, {})[0] == float(2 * 4 * 8)
    n_tr = g.call_function(torch.einsum, ("bik->bki", a))
    assert model.estimate_node_cost(n_tr, {})[0] == 0.0

    # Outer product (no contracted dims): 1.0 * prod(out_dims)
    v1 = g.placeholder("v1")
    v2 = g.placeholder("v2")
    v1.meta["tensor_meta"] = type("_M", (), {"shape": (4,), "dtype": torch.float32})()
    v2.meta["tensor_meta"] = type("_M", (), {"shape": (5,), "dtype": torch.float32})()
    n_outer = g.call_function(torch.einsum, ("i,j->ij", v1, v2))
    assert model.estimate_node_cost(n_outer, {})[0] == 20.0

    # Invalid/unparseable equations fall back to 0.0 FLOPs cleanly.
    for bad_eq in (
        123,
        "bad->->eq",
        "i,j->k",
        "i,j,k->i",
        "i1,j->i",
        "......,...",
        "...1,...",
        "abcd...e,...",
        "...i,...j->......",
        "...i,...j->...1",
        "i,j->i1",
    ):
        n_bad = g.call_function(torch.einsum, (bad_eq, v1, v2))
        assert model.estimate_node_cost(n_bad, {})[0] == 0.0
    # Broadcast size-1 dims in either order, and mismatched non-1 dims.
    b1 = g.placeholder("b1")
    b2 = g.placeholder("b2")
    b3 = g.placeholder("b3")
    b1.meta["tensor_meta"] = type("_M", (), {"shape": (1, 4), "dtype": torch.float32})()
    b2.meta["tensor_meta"] = type("_M", (), {"shape": (3, 4), "dtype": torch.float32})()
    b3.meta["tensor_meta"] = type("_M", (), {"shape": (2, 4), "dtype": torch.float32})()
    assert model.estimate_node_cost(g.call_function(torch.einsum, ("bi,bi->b", b1, b2)), {})[0] == 24.0
    assert model.estimate_node_cost(g.call_function(torch.einsum, ("bi,bi->b", b2, b1)), {})[0] == 24.0
    assert model.estimate_node_cost(g.call_function(torch.einsum, ("bi,bi->b", b2, b3)), {})[0] == 0.0


