# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for fusion-clean choice boundary partitioning and choice-group tying (MKT-1810)."""

from __future__ import annotations

from collections import deque
import os
import subprocess
import sys

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.backends.profiles import TargetBackendProfile
from markat.egraph import ChoiceSiteSpec, partition_choice_sites
from markat.egraph.choice_partitioner import _canonical_op, _is_compute_node
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.passes.block_templates import discover_block_templates


def _build_fx(model: nn.Module, *inputs: torch.Tensor) -> fx.GraphModule:
    model.eval()
    gm = ingest_model(model, example_inputs=inputs)
    propagate_metadata(gm, inputs)
    return gm


def _assert_epilogue_edges_not_split(
    gm: fx.GraphModule,
    sites: list[ChoiceSiteSpec],
    profile: TargetBackendProfile | None = None,
) -> None:
    """Verify no declared epilogue producer->consumer edge crosses separate choice sites."""
    resolved = profile if profile is not None else TargetBackendProfile.tensorrt_orin()
    modules = dict(gm.named_modules())
    node_to_site: dict[fx.Node, str] = {}
    for site in sites:
        for node in site.nodes:
            assert node not in node_to_site, f"Node {node.name} assigned to multiple sites"
            node_to_site[node] = site.site_id

    for node in gm.graph.nodes:
        if not _is_compute_node(node):
            continue
        prod_op = _canonical_op(node, modules)
        if prod_op not in resolved.epilogue_producers:
            continue
        for user in node.users:
            if not _is_compute_node(user):
                continue
            cons_op = _canonical_op(user, modules)
            if cons_op in resolved.epilogue_consumers:
                assert node in node_to_site and user in node_to_site
                assert node_to_site[node] == node_to_site[user], (
                    f"Epilogue edge {node.name} ({prod_op}) -> {user.name} ({cons_op}) "
                    f"split across {node_to_site[node]} and {node_to_site[user]}"
                )


def _assert_convex_sites(gm: fx.GraphModule, sites: list[ChoiceSiteSpec]) -> None:
    """Verify that the quotient graph of sites is acyclic (every site is convex)."""
    node_to_site: dict[fx.Node, str] = {
        node: site.site_id for site in sites for node in site.nodes
    }
    adj: dict[str, set[str]] = {site.site_id: set() for site in sites}
    indegree: dict[str, int] = {site.site_id: 0 for site in sites}
    for node in gm.graph.nodes:
        su = node_to_site.get(node)
        if su is None:
            continue
        for user in node.users:
            sv = node_to_site.get(user)
            if sv is not None and sv != su and sv not in adj[su]:
                adj[su].add(sv)
                indegree[sv] += 1

    q = deque([sid for sid, deg in indegree.items() if deg == 0])
    visited = 0
    while q:
        curr = q.popleft()
        visited += 1
        for nxt in adj[curr]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                q.append(nxt)
    assert visited == len(sites), "Site quotient graph contains a cycle (non-convex partition)"


# ---------------------------------------------------------------------------
# 12-layer Transformer choice-group tying (K^L -> K^1)
# ---------------------------------------------------------------------------


class _TransformerLayer(nn.Module):
    def __init__(self, dim: int = 16, heads: int = 2, mlp_dim: int = 32) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        b, s, _ = h.shape
        q = self.q_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(b, s, -1)
        x = x + self.o_proj(attn)
        m = self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x + m


class _Transformer12(nn.Module):
    def __init__(self, layers: int = 12, dim: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TransformerLayer(dim=dim) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_12_transformer_layers_share_single_choice_group_id() -> None:
    x = torch.randn(1, 4, 16)
    gm = _build_fx(_Transformer12(layers=12, dim=16), x)
    templates = discover_block_templates(gm)
    assert len(templates) == 1
    assert len(templates[0].instances) == 12

    sites = partition_choice_sites(gm, target_profile=TargetBackendProfile.tensorrt_orin())
    assert len(sites) == 12
    assert len({site.site_id for site in sites}) == 12
    assert {site.choice_group_id for site in sites} == {templates[0].choice_group_id}
    assert {site.template_signature for site in sites} == {templates[0].signature}
    for site in sites:
        assert len(site.input_names) >= 1
        assert len(site.output_names) >= 1
        assert len(site.nodes) > 0
    _assert_epilogue_edges_not_split(gm, sites, TargetBackendProfile.tensorrt_orin())
    _assert_convex_sites(gm, sites)


def test_mixed_shape_stacks_emit_distinct_choice_group_ids() -> None:
    class _DualStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small = nn.ModuleList([_TransformerLayer(dim=8, heads=2, mlp_dim=16) for _ in range(2)])
            self.big = nn.ModuleList([_TransformerLayer(dim=16, heads=2, mlp_dim=32) for _ in range(2)])

        def forward(self, xs: torch.Tensor, xb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for blk in self.small:
                xs = blk(xs)
            for blk in self.big:
                xb = blk(xb)
            return xs, xb

    xs = torch.randn(1, 4, 8)
    xb = torch.randn(1, 4, 16)
    gm = _build_fx(_DualStack(), xs, xb)
    sites = partition_choice_sites(gm)
    assert len(sites) == 4
    assert len({site.choice_group_id for site in sites}) == 2
    assert len({site.site_id for site in sites}) == 4
    _assert_convex_sites(gm, sites)


# ---------------------------------------------------------------------------
# Epilogue boundary preservation
# ---------------------------------------------------------------------------


def test_epilogue_producer_consumer_never_split_across_sites() -> None:
    class _MatmulRelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(torch.matmul(x, self.w))

    x = torch.randn(2, 8)
    gm = _build_fx(_MatmulRelu(), x)
    profile = TargetBackendProfile.tensorrt_orin()
    sites = partition_choice_sites(gm, target_profile=profile)
    assert len(sites) == 1
    assert sites[0].template_signature is None
    _assert_epilogue_edges_not_split(gm, sites, profile)
    _assert_convex_sites(gm, sites)


def test_epilogue_edge_across_template_boundary_is_absorbed() -> None:
    class _NoBiasBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 8, bias=False)
            self.fc2 = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.relu(self.fc1(x)))

    class _ExternalResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_NoBiasBlock() for _ in range(2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                # Residual add sits outside blk's nn_module_stack and consumes blk's matmul.
                x = x + blk(x)
            return x

    x = torch.randn(2, 8)
    gm = _build_fx(_ExternalResidual(), x)
    profile = TargetBackendProfile.openvino_cpu()
    sites = partition_choice_sites(gm, target_profile=profile)
    assert len(sites) >= 1
    _assert_epilogue_edges_not_split(gm, sites, profile)
    _assert_convex_sites(gm, sites)


def test_epilogue_disabled_profile_allows_independent_sites() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    mm = g.call_function(torch.matmul, args=(x, w))
    act = g.call_function(torch.relu, args=(mm,))
    g.output(act)
    gm = fx.GraphModule(nn.Module(), g)

    # With epilogue_producers disabled, matmul -> relu is not forced together by epilogue rules.
    no_epilogue = TargetBackendProfile.tensorrt_orin()
    no_epilogue.epilogue_producers = frozenset()
    no_epilogue.epilogue_consumers = frozenset()
    sites_split = partition_choice_sites(gm, target_profile=no_epilogue)
    assert len(sites_split) == 2

    # With default profile, matmul -> relu is fused into one site.
    sites_fused = partition_choice_sites(gm, target_profile=None)
    assert len(sites_fused) == 1


# ---------------------------------------------------------------------------
# Coarse block families: MLP, Attention, Conv-Norm-Act, Multistream
# ---------------------------------------------------------------------------


def test_coarse_mlp_and_swiglu_partitioning() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    w1 = g.placeholder("w1")
    w2 = g.placeholder("w2")
    w3 = g.placeholder("w3")
    gate = g.call_function(torch.matmul, args=(x, w1))
    act = g.call_function(F.silu, args=(gate,))
    up = g.call_function(torch.matmul, args=(x, w2))
    prod = g.call_function(torch.mul, args=(act, up))
    down = g.call_function(torch.matmul, args=(prod, w3))
    g.output(down)
    gm = fx.GraphModule(nn.Module(), g)

    sites = partition_choice_sites(gm)
    assert len(sites) == 1
    assert len(sites[0].nodes) == 5
    _assert_epilogue_edges_not_split(gm, sites)
    _assert_convex_sites(gm, sites)


def test_coarse_attention_block_partitioning() -> None:
    g = fx.Graph()
    q = g.placeholder("q")
    k = g.placeholder("k")
    v = g.placeholder("v")
    wq = g.placeholder("wq")
    wk = g.placeholder("wk")
    wv = g.placeholder("wv")
    wo = g.placeholder("wo")
    qp = g.call_function(torch.matmul, args=(q, wq))
    kp = g.call_function(torch.matmul, args=(k, wk))
    vp = g.call_function(torch.matmul, args=(v, wv))
    sdpa = g.call_function(F.scaled_dot_product_attention, args=(qp, kp, vp))
    out = g.call_function(torch.matmul, args=(sdpa, wo))
    g.output(out)
    gm = fx.GraphModule(nn.Module(), g)

    sites = partition_choice_sites(gm)
    assert len(sites) == 1
    assert len(sites[0].nodes) == 5
    _assert_convex_sites(gm, sites)


def test_coarse_conv_norm_act_partitioning() -> None:
    class _ConvNormAct(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(8)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.bn(self.conv(x)))

    x = torch.randn(1, 3, 8, 8)
    gm = _build_fx(_ConvNormAct(), x)
    sites = partition_choice_sites(gm)
    assert len(sites) == 1
    assert len(sites[0].nodes) == 3
    _assert_epilogue_edges_not_split(gm, sites)
    _assert_convex_sites(gm, sites)


def test_coarse_multistream_fork_join_partitioning() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    w1 = g.placeholder("w1")
    w2 = g.placeholder("w2")
    b1 = g.call_function(torch.matmul, args=(x, w1))
    b1_act = g.call_function(torch.relu, args=(b1,))
    b2 = g.call_function(torch.matmul, args=(x, w2))
    joined = g.call_function(torch.cat, args=([b1_act, b2],), kwargs={"dim": -1})
    g.output(joined)
    gm = fx.GraphModule(nn.Module(), g)

    sites = partition_choice_sites(gm)
    assert len(sites) == 1
    assert len(sites[0].nodes) == 4
    _assert_epilogue_edges_not_split(gm, sites)
    _assert_convex_sites(gm, sites)


# ---------------------------------------------------------------------------
# Determinism, PYTHONHASHSEED independence, and boundary/invalid inputs
# ---------------------------------------------------------------------------


def test_determinism_across_repeated_calls_and_pythonhashseed() -> None:
    x = torch.randn(1, 4, 16)
    gm = _build_fx(_Transformer12(layers=4, dim=16), x)
    first = partition_choice_sites(gm)
    second = partition_choice_sites(gm)
    assert [(s.site_id, s.choice_group_id, s.input_names, s.output_names) for s in first] == [
        (s.site_id, s.choice_group_id, s.input_names, s.output_names) for s in second
    ]

    script = "\n".join(
        [
            "import torch",
            "import torch.nn as nn",
            "import torch.nn.functional as F",
            "from markat.egraph.choice_partitioner import partition_choice_sites",
            "from markat.frontend.ingest import ingest_model",
            "from markat.frontend.metadata import propagate_metadata",
            "class B(nn.Module):",
            "    def __init__(self):",
            "        super().__init__()",
            "        self.ln = nn.LayerNorm(8)",
            "        self.fc1 = nn.Linear(8, 16)",
            "        self.fc2 = nn.Linear(16, 8)",
            "    def forward(self, x):",
            "        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))",
            "class M(nn.Module):",
            "    def __init__(self):",
            "        super().__init__()",
            "        self.blocks = nn.ModuleList([B() for _ in range(3)])",
            "    def forward(self, x):",
            "        for b in self.blocks:",
            "            x = b(x)",
            "        return x",
            "torch.manual_seed(0)",
            "x = torch.randn(2, 8)",
            "gm = ingest_model(M().eval(), example_inputs=(x,))",
            "propagate_metadata(gm, (x,))",
            "sites = partition_choice_sites(gm)",
            "print('|'.join(f'{s.site_id}:{s.choice_group_id}' for s in sites))",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    outputs: list[str] = []
    for seed in ("11", "99991"):
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout.strip())
    assert outputs[0] == outputs[1]
    assert outputs[0] != ""


def test_boundary_and_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="GraphModule"):
        partition_choice_sites("not_a_graph_module")  # type: ignore[arg-type]

    # Empty / identity graph returns no choice sites.
    empty_g = fx.Graph()
    p = empty_g.placeholder("x")
    empty_g.output(p)
    assert partition_choice_sites(fx.GraphModule(nn.Module(), empty_g)) == []

    # Single-op graph returns one site.
    single_g = fx.Graph()
    px = single_g.placeholder("x")
    r = single_g.call_function(torch.relu, args=(px,))
    single_g.output(r)
    single_sites = partition_choice_sites(fx.GraphModule(nn.Module(), single_g))
    assert len(single_sites) == 1
    assert single_sites[0].input_names == ("x",)
    assert single_sites[0].output_names == ("relu",)


def test_canonical_op_module_and_function_fallbacks() -> None:
    class _CustomOpaque(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FallbackNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn = nn.GroupNorm(2, 4)
            self.act = nn.GELU()
            self.custom = _CustomOpaque()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.custom(self.act(self.gn(x)))

    net = _FallbackNet()
    g = fx.Graph()
    px = g.placeholder("x")
    gn = g.call_module("gn", args=(px,))
    act = g.call_module("act", args=(gn,))
    cust = g.call_module("custom", args=(act,))
    g.output(cust)
    gm = fx.GraphModule(net, g)
    modules = dict(gm.named_modules())
    nodes = [n for n in gm.graph.nodes if _is_compute_node(n)]
    assert _canonical_op(nodes[0], modules) == "group_norm"
    assert _canonical_op(nodes[1], modules) == "gelu"
    assert _canonical_op(nodes[2], modules) is None

    # Function-target string fallbacks (softmax, batch_norm, layer_norm, group_norm, leaky_relu, clamp, unknown).
    def _dummy_batch_norm(x: torch.Tensor) -> torch.Tensor:
        return x

    def _dummy_layer_norm(x: torch.Tensor) -> torch.Tensor:
        return x

    def _dummy_group_norm(x: torch.Tensor) -> torch.Tensor:
        return x

    def _dummy_unknown(x: torch.Tensor) -> torch.Tensor:
        return x

    fg = fx.Graph()
    fx_in = fg.placeholder("x")
    n_sm = fg.call_function(F.softmax, args=(fx_in,), kwargs={"dim": -1})
    n_bn = fg.call_function(_dummy_batch_norm, args=(n_sm,))
    n_ln = fg.call_function(_dummy_layer_norm, args=(n_bn,))
    n_gn = fg.call_function(_dummy_group_norm, args=(n_ln,))
    n_lr = fg.call_function(F.leaky_relu, args=(n_gn,))
    n_cl = fg.call_function(torch.clamp, args=(n_lr, -1.0, 1.0))
    n_uk = fg.call_function(_dummy_unknown, args=(n_cl,))
    fg.output(n_uk)
    fgm = fx.GraphModule(nn.Module(), fg)
    f_ops = [_canonical_op(n, {}) for n in fgm.graph.nodes if _is_compute_node(n)]
    assert f_ops == ["softmax", "batch_norm", "layer_norm", "group_norm", "leaky_relu", "clip", None]


def test_decomposed_attention_mlp_with_bias_and_conv_variants() -> None:
    # Decomposed attention with bridge ops: Q@K^T -> div -> softmax -> @V -> transpose -> out_proj
    g = fx.Graph()
    q = g.placeholder("q")
    k = g.placeholder("k")
    v = g.placeholder("v")
    wo = g.placeholder("wo")
    scores = g.call_function(torch.matmul, args=(q, k))
    scaled = g.call_function(torch.div, args=(scores, 2.0))
    probs = g.call_function(F.softmax, args=(scaled,), kwargs={"dim": -1})
    ctx = g.call_function(torch.matmul, args=(probs, v))
    ctx_t = g.call_function(torch.transpose, args=(ctx, 1, 2))
    out = g.call_function(torch.matmul, args=(ctx_t, wo))
    g.output(out)
    sites = partition_choice_sites(fx.GraphModule(nn.Module(), g))
    assert len(sites) == 1
    assert len(sites[0].nodes) == 6

    # Standalone classifier softmax head (no downstream matmul) stays separate from earlier relu.
    sg = fx.Graph()
    sx = sg.placeholder("x")
    sx.meta["nn_module_stack"] = {"": ("", nn.Module)}
    sr = sg.call_function(torch.relu, args=(sx,))
    sr.meta["nn_module_stack"] = {"": ("", nn.Module)}
    sm = sg.call_function(F.softmax, args=(sr,), kwargs={"dim": -1})
    sg.output(sm)
    ssites = partition_choice_sites(fx.GraphModule(nn.Module(), sg))
    assert len(ssites) == 2

    # MLP with explicit bias add between up_proj and gelu: matmul -> add -> gelu -> matmul
    mg = fx.Graph()
    mx = mg.placeholder("x")
    mw1 = mg.placeholder("w1")
    mb1 = mg.placeholder("b1")
    mw2 = mg.placeholder("w2")
    up = mg.call_function(torch.matmul, args=(mx, mw1))
    bias = mg.call_function(torch.add, args=(up, mb1))
    act = mg.call_function(F.gelu, args=(bias,))
    down = mg.call_function(torch.matmul, args=(act, mw2))
    mg.output(down)
    msites = partition_choice_sites(fx.GraphModule(nn.Module(), mg))
    assert len(msites) == 1
    assert len(msites[0].nodes) == 4

    # Conv -> ReLU (no norm)
    cg = fx.Graph()
    cx = cg.placeholder("x")
    cw = cg.placeholder("w")
    cv = cg.call_function(F.conv2d, args=(cx, cw))
    cr = cg.call_function(torch.relu, args=(cv,))
    cg.output(cr)
    csites = partition_choice_sites(fx.GraphModule(nn.Module(), cg))
    assert len(csites) == 1
    assert len(csites[0].nodes) == 2


def test_cross_site_epilogue_merge_and_convexity_scc_collapse() -> None:
    # Two distinct module scopes connected by an epilogue edge (matmul -> relu)
    # must be merged so the epilogue edge is not split across sites.
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    mm = g.call_function(torch.matmul, args=(x, w))
    mm.meta["nn_module_stack"] = {"": ("", nn.Module), "prod": ("prod", nn.Module)}
    mm2 = g.call_function(torch.neg, args=(mm,))
    mm2.meta["nn_module_stack"] = {"": ("", nn.Module), "prod": ("prod", nn.Module)}
    mm_end = g.call_function(torch.matmul, args=(mm2, w))
    mm_end.meta["nn_module_stack"] = {"": ("", nn.Module), "prod": ("prod", nn.Module)}
    act = g.call_function(torch.relu, args=(mm_end,))
    act.meta["nn_module_stack"] = {"": ("", nn.Module), "cons": ("cons", nn.Module)}
    act2 = g.call_function(torch.neg, args=(act,))
    act2.meta["nn_module_stack"] = {"": ("", nn.Module), "cons": ("cons", nn.Module)}
    g.output(act2)
    gm = fx.GraphModule(nn.Module(), g)
    sites = partition_choice_sites(gm, target_profile=TargetBackendProfile.tensorrt_orin())
    assert len(sites) == 1
    _assert_epilogue_edges_not_split(gm, sites, TargetBackendProfile.tensorrt_orin())
    _assert_convex_sites(gm, sites)

    # Non-convex module scope: site("blk") -> external sin (in "other" scope) -> site("blk")
    # must be collapsed into a single convex site.
    cg = fx.Graph()
    cx = cg.placeholder("x")
    n1 = cg.call_function(torch.neg, args=(cx,))
    n1.meta["nn_module_stack"] = {"": ("", nn.Module), "blk": ("blk", nn.Module)}
    ext = cg.call_function(torch.sin, args=(n1,))
    ext.meta["nn_module_stack"] = {"": ("", nn.Module), "other": ("other", nn.Module)}
    n2 = cg.call_function(torch.neg, args=(ext,))
    n2.meta["nn_module_stack"] = {"": ("", nn.Module), "blk": ("blk", nn.Module)}
    cg.output(n2)
    cgm = fx.GraphModule(nn.Module(), cg)
    csites = partition_choice_sites(cgm)
    assert len(csites) == 1
    assert len(csites[0].nodes) == 3
    _assert_convex_sites(cgm, csites)


def test_choice_partitioner_edge_branches_and_canonical_op() -> None:
    from markat.egraph.choice_partitioner import (
        _UnionFind,
        _group_attention,
        _group_conv_norm_act,
    )

    # _UnionFind.union ignores nodes outside the universe (line 130)
    g_uf = fx.Graph()
    u1 = g_uf.placeholder("u1")
    u2 = g_uf.placeholder("u2")
    u_out = g_uf.placeholder("u_out")
    uf = _UnionFind([u1, u2], {u1: 0, u2: 1})
    uf.union(u1, u_out)
    uf.union(u_out, u2)
    assert uf.groups() == [[u1], [u2]]

    # _canonical_op with missing call_module target (158->162) and call_method (164->178)
    g_canon = fx.Graph()
    cx = g_canon.placeholder("x")
    cm = g_canon.call_module("missing_submod", args=(cx,))
    cmeth = g_canon.call_method("contiguous", args=(cm,))
    g_canon.output(cmeth)
    assert _canonical_op(cm, {}) is None
    assert _canonical_op(cx, {}) is None

    # _group_conv_norm_act: claimed user (225), non-act after norm (230->229), non-act after conv (232->223)
    g_cna = fx.Graph()
    x_cna = g_cna.placeholder("x")
    w_cna = g_cna.placeholder("w")
    conv_claimed = g_cna.call_function(F.conv2d, args=(x_cna, w_cna))
    claimed_relu = g_cna.call_function(torch.relu, args=(conv_claimed,))
    conv_norm = g_cna.call_function(F.conv2d, args=(claimed_relu, w_cna))
    bn = g_cna.call_function(F.batch_norm, args=(conv_norm, None, None, None, None))
    neg_after_bn = g_cna.call_function(torch.neg, args=(bn,))
    conv_neg = g_cna.call_function(F.conv2d, args=(neg_after_bn, w_cna))
    neg_after_conv = g_cna.call_function(torch.neg, args=(conv_neg,))
    g_cna.output(neg_after_conv)
    unclaimed_cna = {conv_claimed, conv_norm, bn, neg_after_bn, conv_neg, neg_after_conv}
    op_map_cna = {
        conv_claimed: "conv2d",
        claimed_relu: "relu",
        conv_norm: "conv2d",
        bn: "batch_norm",
        neg_after_bn: "neg",
        conv_neg: "conv2d",
        neg_after_conv: "neg",
    }
    cna_nodes = [conv_claimed, conv_norm, bn, neg_after_bn, conv_neg, neg_after_conv]
    uf_cna = _UnionFind(cna_nodes, {n: i for i, n in enumerate(cna_nodes)})
    _group_conv_norm_act(uf_cna, unclaimed_cna, op_map_cna)
    groups_cna = uf_cna.groups()
    assert [conv_norm, bn] in groups_cna
    assert [conv_neg] in groups_cna

    # _group_attention: backward diamond (261) + non-bridge input (263->258)
    # and forward diamond (280) + output boundary (286->285) + softmax->matmul->output (292->291)
    g_attn = fx.Graph()
    ax = g_attn.placeholder("x")
    aw = g_attn.placeholder("w")
    non_bridge = g_attn.call_function(torch.sin, args=(ax,))
    shared_view = g_attn.call_method("reshape", args=(non_bridge, (1, 4)))
    q_t = g_attn.call_method("transpose", args=(shared_view, 0, 1))
    k_t = g_attn.call_method("transpose", args=(shared_view, 0, 1))
    qk = g_attn.call_function(torch.matmul, args=(q_t, k_t))
    sm = g_attn.call_function(F.softmax, args=(qk,), kwargs={"dim": -1})
    b1 = g_attn.call_method("reshape", args=(sm, (1, 4)))
    b2 = g_attn.call_method("reshape", args=(sm, (1, 4)))
    fwd_merge = g_attn.call_method("transpose", args=(b1, 0, 1))
    # Create a second path into fwd_merge via reshape/transpose diamond and an output-bound matmul
    mm_out = g_attn.call_function(torch.matmul, args=(sm, aw))
    g_attn.output((fwd_merge, b2, mm_out))
    # Also test diamond in forward walk: sm -> b1 -> d1, sm -> b2 -> d1
    unclaimed_attn = {non_bridge, shared_view, q_t, k_t, qk, sm, b1, b2, fwd_merge, mm_out}
    op_map_attn = {
        non_bridge: "sin",
        shared_view: "reshape",
        q_t: "transpose",
        k_t: "transpose",
        qk: "matmul",
        sm: "softmax",
        b1: "reshape",
        b2: "reshape",
        fwd_merge: "transpose",
        mm_out: "matmul",
    }
    attn_nodes = [non_bridge, shared_view, q_t, k_t, qk, sm, b1, b2, fwd_merge, mm_out]
    uf_attn = _UnionFind(attn_nodes, {n: i for i, n in enumerate(attn_nodes)})
    _group_attention(uf_attn, unclaimed_attn, op_map_attn)
    attn_groups = uf_attn.groups()
    assert any(sm in grp and mm_out in grp and qk in grp for grp in attn_groups)
    assert [non_bridge] in attn_groups

    # _structural_choice_group_id with get_attr node not in boundary_inputs (line 576)
    class _WithAttr(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bias", torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.bias

    g_attr = fx.Graph()
    gx = g_attr.placeholder("x")
    gb = g_attr.get_attr("bias")
    ga = g_attr.call_function(torch.add, args=(gx, gb))
    g_attr.output(ga)
    gm_attr = fx.GraphModule(_WithAttr(), g_attr)
    sites_attr = partition_choice_sites(gm_attr)
    assert len(sites_attr) == 1
    assert sites_attr[0].choice_group_id.startswith("cg_")


# ---------------------------------------------------------------------------
# Tensor-sequence boundary invariants & element-spec metadata (QCNet stack)
# ---------------------------------------------------------------------------


def _site_containing(sites: list[ChoiceSiteSpec], node_name: str) -> ChoiceSiteSpec:
    for site in sites:
        if any(n.name == node_name for n in site.nodes):
            return site
    raise AssertionError(f"node {node_name!r} not found in any ChoiceSite")


def test_aten_stack_and_cat_across_scope_boundary_never_split(tmp_path) -> None:
    """aten.stack/aten.cat consumers must stay grouped with unannotated sequence producers."""
    from markat.ponnx import export_ponnx

    # unbind -> aten.stack.default across distinct module scopes without val/tensor_meta
    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["markat_shape"] = (4, 3, 4)
    x.meta["markat_dtype"] = torch.float32
    u = g.call_function(torch.unbind, args=(x, 1))
    u.meta["markat_shape"] = (4, 4)
    u.meta["markat_dtype"] = torch.float32
    u.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    u_side = g.call_function(torch.neg, args=(x,))
    u_side.meta["markat_shape"] = (4, 3, 4)
    u_side.meta["markat_dtype"] = torch.float32
    u_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    s = g.call_function(torch.ops.aten.stack.default, args=(u, 0))
    s.meta["markat_shape"] = (3, 4, 4)
    s.meta["markat_dtype"] = torch.float32
    s.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    s_side = g.call_function(torch.neg, args=(s,))
    s_side.meta["markat_shape"] = (3, 4, 4)
    s_side.meta["markat_dtype"] = torch.float32
    s_side.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    g.output((s_side, u_side))
    gm = fx.GraphModule(nn.Module(), g)

    sites = partition_choice_sites(gm)
    assert _site_containing(sites, "unbind").site_id == _site_containing(sites, "stack_default").site_id
    assert "unbind" not in _site_containing(sites, "stack_default").input_names
    _assert_convex_sites(gm, sites)

    out_path = tmp_path / "aten_stack.ponnx"
    proto, report = export_ponnx(
        gm, (torch.randn(4, 3, 4),), output_path=out_path, enable_precision_choices=True
    )
    assert out_path.exists()
    assert report.validation_report is not None and report.validation_report.valid
    assert len(proto.graph.node) >= 1

    # split -> aten.cat.default with tensors kwarg across distinct module scopes
    gc = fx.Graph()
    xc = gc.placeholder("x")
    sp = gc.call_function(torch.split, args=(xc, 2, -1))
    sp.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    sp_side = gc.call_function(torch.neg, args=(xc,))
    sp_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    cat_n = gc.call_function(torch.ops.aten.cat.default, args=(), kwargs={"tensors": sp, "dim": 0})
    cat_n.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    cat_side = gc.call_function(torch.neg, args=(cat_n,))
    cat_side.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gc.output((cat_side, sp_side))
    gmc = fx.GraphModule(nn.Module(), gc)
    csites = partition_choice_sites(gmc)
    assert _site_containing(csites, "split").site_id == _site_containing(csites, "cat_default").site_id
    _assert_convex_sites(gmc, csites)


def test_sequence_wrapper_and_getitem_boundaries() -> None:
    """List/tuple wrappers and unannotated getitem consumers never split sequence producers."""
    import operator

    # Single-branch tuple(seq) feeding torch.stack across scopes (no fork-join merge)
    gw = fx.Graph()
    xw = gw.placeholder("x")
    uw = gw.call_function(torch.unbind, args=(xw, 1))
    uw.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    uw_side = gw.call_function(torch.neg, args=(xw,))
    uw_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    tw = gw.call_function(tuple, args=(uw,))
    tw.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    stw = gw.call_function(torch.stack, args=(tw,))
    stw.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gw.output((stw, uw_side))
    gmw = fx.GraphModule(nn.Module(), gw)
    wsites = partition_choice_sites(gmw)
    assert _site_containing(wsites, "unbind").site_id == _site_containing(wsites, "stack").site_id
    _assert_convex_sites(gmw, wsites)

    # list(a) + list(b) feeding torch.stack across scopes
    g = fx.Graph()
    x = g.placeholder("x")
    a = g.call_function(torch.unbind, args=(x, 1))
    a.meta["nn_module_stack"] = {"pa": ("pa", nn.Module)}
    a_side = g.call_function(torch.neg, args=(x,))
    a_side.meta["nn_module_stack"] = {"pa": ("pa", nn.Module)}
    b = g.call_function(torch.unbind, args=(x, 1))
    b.meta["nn_module_stack"] = {"pb": ("pb", nn.Module)}
    b_side = g.call_function(torch.sin, args=(x,))
    b_side.meta["nn_module_stack"] = {"pb": ("pb", nn.Module)}
    wrapped_a = g.call_function(list, args=(a,))
    wrapped_a.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    wrapped_b = g.call_function(list, args=(b,))
    wrapped_b.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    joined = g.call_function(operator.add, args=(wrapped_a, wrapped_b))
    joined.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    stacked = g.call_function(torch.stack, args=(joined,))
    stacked.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    g.output((stacked, a_side, b_side))
    gm = fx.GraphModule(nn.Module(), g)
    sites = partition_choice_sites(gm)
    stack_site = _site_containing(sites, "stack")
    assert _site_containing(sites, "unbind").site_id == stack_site.site_id
    assert _site_containing(sites, "unbind_1").site_id == stack_site.site_id
    _assert_convex_sites(gm, sites)

    # Unannotated call_method("unbind") -> operator.getitem across scopes merges
    gg = fx.Graph()
    xg = gg.placeholder("x")
    ug = gg.call_method("unbind", args=(xg, 1))
    ug.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    ug_side = gg.call_function(torch.neg, args=(xg,))
    ug_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    gi0 = gg.call_function(operator.getitem, args=(ug, 0))
    gi0.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gi1 = gg.call_function(operator.getitem, args=(ug, 1))
    gi1.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    st = gg.call_function(torch.stack, args=([gi0, gi1],))
    st.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gg.output((st, ug_side))
    gmg = fx.GraphModule(nn.Module(), gg)
    gsites = partition_choice_sites(gmg)
    assert _site_containing(gsites, "unbind").site_id == _site_containing(gsites, "getitem").site_id
    assert _site_containing(gsites, "unbind").site_id == _site_containing(gsites, "getitem_1").site_id
    _assert_convex_sites(gmg, gsites)

    # Regular tensor op (torch.cat) -> tensor slice getitem stays unmerged
    gt = fx.Graph()
    xt = gt.placeholder("x")
    ct = gt.call_function(torch.cat, args=([xt, xt],), kwargs={"dim": -1})
    ct.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    ct_side = gt.call_function(torch.neg, args=(xt,))
    ct_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    sl = gt.call_function(operator.getitem, args=(ct, (slice(None), 0)))
    sl.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    sl_side = gt.call_function(torch.neg, args=(sl,))
    sl_side.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gt.output((sl_side, ct_side))
    gmt = fx.GraphModule(nn.Module(), gt)
    tsites = partition_choice_sites(gmt)
    assert _site_containing(tsites, "cat").site_id != _site_containing(tsites, "getitem").site_id


def test_choice_site_preserves_sequence_element_specs_and_fallbacks() -> None:
    """Happy path, single-element, empty, mixed, non-tensor, and bool-dim fallback specs."""
    import operator
    from types import SimpleNamespace

    # Multi-element sequence with val metadata crossing into getitem consumer site
    g = fx.Graph()
    x = g.placeholder("x")
    u = g.call_function(torch.unbind, args=(x, 1))
    u.meta["val"] = (torch.empty(4, 2), torch.empty(4, 3), torch.empty(4, 2))
    u.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    u_side = g.call_function(torch.neg, args=(x,))
    u_side.meta["nn_module_stack"] = {"prod": ("prod", nn.Module)}
    gi = g.call_function(operator.getitem, args=(u, 0))
    gi.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    gi_side = g.call_function(torch.neg, args=(gi,))
    gi_side.meta["nn_module_stack"] = {"cons": ("cons", nn.Module)}
    g.output((gi_side, u_side))
    gm = fx.GraphModule(nn.Module(), g)
    sites = partition_choice_sites(gm)
    prod_site = _site_containing(sites, "unbind")
    cons_site = _site_containing(sites, "getitem")
    assert prod_site.site_id != cons_site.site_id
    expected = (
        ((4, 2), torch.float32),
        ((4, 3), torch.float32),
        ((4, 2), torch.float32),
    )
    assert dict(prod_site.output_sequence_specs)["unbind"] == expected
    assert dict(cons_site.input_sequence_specs)["unbind"] == expected

    # Boundary placeholder sequence specs: single-element, mixed, empty, non-tensor, tensor_meta fallback
    def _specs_for(meta_dict: dict) -> tuple:
        gp = fx.Graph()
        p = gp.placeholder("seq")
        p.meta.update(meta_dict)
        st = gp.call_function(torch.stack, args=(p,))
        gp.output(st)
        sp = partition_choice_sites(fx.GraphModule(nn.Module(), gp))
        return sp[0].input_sequence_specs

    # Single-element list
    assert _specs_for({"val": [torch.empty(2, 4, dtype=torch.float16)]}) == (
        ("seq", (((2, 4), torch.float16),)),
    )
    # Mixed sequence preserves None slots for non-tensor items
    assert _specs_for({"val": [torch.empty(2, 4), None, 42, torch.empty(2, 4, dtype=torch.int64)]}) == (
        ("seq", (((2, 4), torch.float32), None, None, ((2, 4), torch.int64))),
    )
    # Empty list/tuple yields no sequence specs
    assert _specs_for({"val": []}) == ()
    assert _specs_for({"val": ()}) == ()
    # Non-tensor sequence yields no sequence specs
    assert _specs_for({"val": [1, 2, 3]}) == ()
    # Empty val falls through to tensor_meta; symbolic dims are tagged and bool dims rejected
    tm_sym = [SimpleNamespace(shape=(2, "B", 4), dtype=torch.float32)]
    assert _specs_for({"val": [], "tensor_meta": tm_sym}) == (
        ("seq", (((2, ("sym", "B"), 4), torch.float32),)),
    )
    tm_bool = [SimpleNamespace(shape=(2, True, 4), dtype=torch.float32)]
    with pytest.raises(ValueError, match="Boolean dimension"):
        _specs_for({"val": [], "tensor_meta": tm_bool})
