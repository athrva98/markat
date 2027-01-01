# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and end-to-end tests for aten.* lifting, timm BatchNormAct2d, w_neg, and layout lowering."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.backends import TargetBackendProfile
from markat.egraph.choice_partitioner import ChoiceSiteSpec, _canonical_op, partition_choice_sites
from markat.egraph.core import ENode
from markat.egraph.extract import Island, ParetoCandidate, _Node
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.frontend import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import _aten_op_name, _as_int_pair, _lift_site_to_egraph, _materialize_candidate_fx
from markat.ponnx.schema import CHOICE_SITE_OP, WEIGHT_RECIPE_OPS, WeightRecipe


def test_aten_op_name_and_int_pair_helpers() -> None:
    """_aten_op_name handles OpOverload, OpOverloadPacket, wrapped overloadpacket, and non-aten targets."""
    assert _aten_op_name(torch.ops.aten.linear.default) == "linear"
    assert _aten_op_name(torch.ops.aten.add.Tensor) == "add"
    assert _aten_op_name(torch.ops.aten.linear) == "linear"

    class _WrappedPacket:
        overloadpacket = torch.ops.aten.linear

    assert _aten_op_name(_WrappedPacket()) == "linear"
    assert _aten_op_name(torch.relu) is None
    assert _as_int_pair((2, 3)) == (2, 3)
    assert _as_int_pair((4,)) == (4, 4)
    assert _as_int_pair(5) == (5, 5)
    assert _as_int_pair(None, 1) == (1, 1)


def test_w_neg_recipe_validation_evaluation_and_materialization() -> None:
    """w_neg is registered in WEIGHT_RECIPE_OPS and validates arity via WeightRecipeEvaluator."""
    assert "w_neg" in WEIGHT_RECIPE_OPS
    recipe = WeightRecipe(op="w_neg", inputs=("w",), params={})
    assert recipe.op == "w_neg"
    ev = WeightRecipeEvaluator({"w": torch.tensor([1.0, -2.5, 3.0])})
    got = ev.evaluate_node(ENode("w_neg", (0,)), lambda _cid: torch.tensor([1.0, -2.5, 3.0]))
    assert torch.allclose(got, torch.tensor([-1.0, 2.5, -3.0]))
    with pytest.raises(ValueError, match="w_neg requires exactly 1 operand"):
        ev.evaluate_node(ENode("w_neg", (0, 1)), lambda _cid: torch.tensor([1.0]))


def test_canonical_op_string_fallbacks() -> None:
    """_canonical_op classifies aten.* overloads and fallback rms_norm/group_norm/leaky_relu/clip targets."""
    g = fx.Graph()
    x = g.placeholder("x")

    class _FakeTarget:
        def __init__(self, label: str) -> None:
            self._label = label
            self.__name__ = label

        def __call__(self, *args: object) -> object:
            return args[0]

        def __str__(self) -> str:
            return self._label

    for label, expected in (
        ("custom.rms_norm", "rms_norm"),
        ("custom.group_norm", "group_norm"),
        ("custom.leaky_relu", "leaky_relu"),
        ("custom.clamp_min", "clip"),
    ):
        node = g.call_function(_FakeTarget(label), (x,))
        assert _canonical_op(node, {}) == expected


def test_export_ponnx_lifts_aten_ops_and_normalizes_slices() -> None:
    """torch.export aten.* graph lifts core ops and clamps negative/INT64_MAX slice bounds cleanly."""

    class _AtenBlock(nn.Module):
        def __init__(self, gelu_approx: str = "none") -> None:
            super().__init__()
            self.gelu_approx = gelu_approx
            self.w_q = nn.Parameter(torch.randn(16, 16) * 0.1)
            self.b_q = nn.Parameter(torch.zeros(16))
            self.w_k = nn.Parameter(torch.randn(16, 16) * 0.1)
            self.b_k = nn.Parameter(torch.zeros(16))
            self.norm_w = nn.Parameter(torch.ones(16))
            self.norm_b = nn.Parameter(torch.zeros(16))
            self.c1 = nn.Conv1d(16, 16, 1)
            self.c2 = nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x: torch.Tensor, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Exercises aten.linear, addmm-free matmul, transpose, slice (INT64_MAX + negative),
            # layer_norm, rms_norm, gelu, silu, hardswish, hardsigmoid, cat, squeeze/unsqueeze, dropout.
            h = F.layer_norm(x, (16,), self.norm_w, self.norm_b, 1e-5)
            h = F.dropout(h, p=0.1, training=False)
            q = F.linear(h, self.w_q, self.b_q)
            k = F.linear(h, self.w_k, self.b_k)
            q_hi = q[..., 8:]  # lowers to INT64_MAX end in aten.slice
            q_lo = q[..., -8:]  # negative start in aten.slice
            qk = torch.cat([q_hi, q_lo], dim=-1)
            y = F.gelu(qk, approximate=self.gelu_approx) + F.silu(k) + F.hardswish(h) + F.hardsigmoid(h)
            y = F.rms_norm(y, (16,), self.norm_w, 1e-6)
            y = self.c1(y.transpose(1, 2)).transpose(1, 2)
            # Also exercise Conv2d + flatten/squeeze/unsqueeze
            im = self.c2(img).squeeze(0).unsqueeze(0)
            return y, im

    torch.manual_seed(0)
    mod = _AtenBlock().eval()
    x = torch.randn(1, 4, 16)
    img = torch.randn(1, 4, 8, 8)
    ep = torch.export.export(mod, (x, img))
    gm = ingest_model(ep, (x, img))
    propagate_metadata(gm, (x, img))
    modules = dict(gm.named_modules())

    # Verify _canonical_op classifies aten.* ops cleanly.
    seen_cops = {_canonical_op(n, modules) for n in gm.graph.nodes if n.op == "call_function"}
    assert "matmul" in seen_cops
    assert "layer_norm" in seen_cops
    assert "gelu" in seen_cops
    assert "silu" in seen_cops
    assert "hardswish" in seen_cops
    assert "hardsigmoid" in seen_cops
    assert "conv2d" in seen_cops

    pm, rep = export_ponnx(
        ep,
        (x, img),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=False,
        max_k=4,
    )
    assert validate_ponnx(pm).valid
    # Check baseline vs alt structural candidates match numerically in ORT at strict atol=1e-5.
    groups = {}
    group_metas: dict[str, list[dict[str, object]]] = {}
    for nd in pm.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            ma = next(a for a in nd.attribute if a.name == "candidate_meta_json")
            if len(cands) >= 2:
                groups[gid] = len(cands)
                group_metas[gid] = [json.loads(s.decode()) for s in ma.strings]
    assert rep.choice_site_count >= 1
    m0, _ = materialize_onnx(pm, {g: 0 for g in groups}, check_model=True)
    m1, _ = materialize_onnx(pm, {g: 1 for g in groups}, check_model=True)
    s0 = ort.InferenceSession(m0.SerializeToString(), providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(m1.SerializeToString(), providers=["CPUExecutionProvider"])
    f0 = {vi.name: t.numpy() for vi, t in zip(s0.get_inputs(), (x, img))}
    f1 = {vi.name: t.numpy() for vi, t in zip(s1.get_inputs(), (x, img))}
    base_outs = s0.run(None, f0)
    exact_choices: dict[str, int] = {}
    uses_gelu_tanh = False
    for gid, metas in group_metas.items():
        m_c1 = metas[1]
        if m_c1.get("exact") is False and "gelu_erf_to_tanh" in str(m_c1.get("trt_structural") or ""):
            uses_gelu_tanh = True
            exact_alt = next(
                (i for i, mt in enumerate(metas[1:], start=1) if mt.get("exact") is True),
                0,
            )
            exact_choices[gid] = exact_alt
        else:
            exact_choices[gid] = 1
    if uses_gelu_tanh:
        tanh_mod = _AtenBlock(gelu_approx="tanh").eval()
        tanh_mod.load_state_dict(mod.state_dict())
        with torch.no_grad():
            ref_tanh = tuple(t.numpy() for t in tanh_mod(x, img))
        for o_ref, o1 in zip(ref_tanh, s1.run(None, f1)):
            assert np.allclose(o_ref, o1, atol=1e-5)
        if any(exact_choices[g] != 0 for g in groups):
            m_ex, _ = materialize_onnx(pm, exact_choices, check_model=True)
            s_ex = ort.InferenceSession(m_ex.SerializeToString(), providers=["CPUExecutionProvider"])
            f_ex = {vi.name: t.numpy() for vi, t in zip(s_ex.get_inputs(), (x, img))}
            for o0, o_ex in zip(base_outs, s_ex.run(None, f_ex)):
                assert np.allclose(o0, o_ex, atol=1e-5)
    else:
        for o0, o1 in zip(base_outs, s1.run(None, f1)):
            assert np.allclose(o0, o1, atol=1e-5)


def test_batch_norm_act2d_and_conv_bn_fold_structural_ponnx() -> None:
    """timm-style BatchNormAct2d lifts as act(batch_norm) and folds BN statically via w_neg/w_fold_bn."""

    class _FakeBatchNormAct2d(nn.BatchNorm2d):
        def __init__(self, ch: int, act: nn.Module) -> None:
            super().__init__(ch)
            self.drop = nn.Identity()
            self.act = act

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.drop(super().forward(x)))

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 8, 3, padding=1, bias=False)
            self.bn1 = _FakeBatchNormAct2d(8, nn.Hardswish())
            self.gn = nn.GroupNorm(4, 8)
            self.conv2 = nn.Conv2d(8, 8, 3, padding=1, bias=True)
            self.bn2 = _FakeBatchNormAct2d(8, nn.Identity())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn2(self.conv2(self.gn(self.bn1(self.conv1(x)))))

    torch.manual_seed(0)
    model = _Net().eval()
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, rep = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=False,
        max_k=4,
    )
    assert validate_ponnx(pm).valid
    groups = {}
    for nd in pm.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            if len(cands) >= 2:
                groups[gid] = len(cands)
    assert groups, "Expected Conv2d + BatchNormAct2d fold structural candidate"
    m0, _ = materialize_onnx(pm, {g: 0 for g in groups}, check_model=True)
    m1, _ = materialize_onnx(pm, {g: 1 for g in groups}, check_model=True)
    assert len(m1.graph.node) < len(m0.graph.node)
    s1 = ort.InferenceSession(m1.SerializeToString(), providers=["CPUExecutionProvider"])
    got1 = s1.run(None, {s1.get_inputs()[0].name: x.numpy()})[0]
    assert np.allclose(got1, ref, atol=1e-5)


def test_lift_site_to_egraph_aten_and_module_coverage() -> None:
    """_lift_site_to_egraph lifts addmm, native_layer_norm+getitem, sdpa, t/permute/view/contiguous/clone/detach/expand, Identity/Dropout, and skips _assert_tensor_metadata."""
    import operator
    from torch.fx.passes.shape_prop import TensorMetadata

    class _Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.id = nn.Identity()
            self.drop = nn.Dropout(0.2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(self.id(x))

    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    b = g.placeholder("b")
    q = g.placeholder("q")
    k = g.placeholder("k")
    v = g.placeholder("v")
    m = g.placeholder("m")
    nw = g.placeholder("nw")
    nb = g.placeholder("nb")

    def _stamp(n: fx.Node, shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> fx.Node:
        n.meta["tensor_meta"] = TensorMetadata(shape=torch.Size(shape), dtype=dtype, requires_grad=False, stride=None, memory_format=None, is_quantized=False, qparams={})
        n.meta["val"] = torch.empty(shape, dtype=dtype)
        return n

    _stamp(x, (2, 4))
    _stamp(w, (4, 4))
    _stamp(b, (4,))
    _stamp(q, (1, 2, 4, 4))
    _stamp(k, (1, 2, 4, 4))
    _stamp(v, (1, 2, 4, 4))
    _stamp(m, (1, 1, 4, 4))
    _stamp(nw, (4,))
    _stamp(nb, (4,))

    n_id = _stamp(g.call_module("id", (x,)), (2, 4))
    n_dr = _stamp(g.call_module("drop", (n_id,)), (2, 4))
    g.call_function(torch.ops.aten._assert_tensor_metadata.default, (n_dr,))
    n_ln_t = g.call_function(torch.ops.aten.native_layer_norm.default, (n_dr, (4,), nw, nb, 1e-5))
    n_ln_t.meta["val"] = (torch.empty((2, 4)), torch.empty((2, 1)), torch.empty((2, 1)))
    n_ln = _stamp(g.call_function(operator.getitem, (n_ln_t, 0)), (2, 4))
    n_am = _stamp(g.call_function(torch.ops.aten.addmm.default, (b, n_ln, w)), (2, 4))
    n_t = _stamp(g.call_function(torch.ops.aten.t.default, (n_am,)), (4, 2))
    n_tr = _stamp(g.call_function(torch.ops.aten.transpose.int, (n_t, 0, 1)), (2, 4))
    n_pm = _stamp(g.call_function(torch.ops.aten.permute.default, (n_tr, [1, 0])), (4, 2))
    n_vw = _stamp(g.call_function(torch.ops.aten.view.default, (n_pm, [2, 4])), (2, 4))
    n_ct = _stamp(g.call_function(torch.ops.aten.contiguous.default, (n_vw,)), (2, 4))
    n_cl = _stamp(g.call_function(torch.ops.aten.clone.default, (n_ct,)), (2, 4))
    n_dt = _stamp(g.call_function(torch.ops.aten.detach.default, (n_cl,)), (2, 4))
    n_ex = _stamp(g.call_function(torch.ops.aten.expand.default, (n_dt, [2, 4])), (2, 4))
    n_sdpa = _stamp(
        g.call_function(
            torch.ops.aten.scaled_dot_product_attention.default,
            (q, k, v, m, 0.0, False, 0.5),
        ),
        (1, 2, 4, 4),
    )
    g.output((n_ex, n_sdpa))
    gm = fx.GraphModule(_Mod().eval(), g)
    nodes = tuple(n for n in gm.graph.nodes if n.op not in ("placeholder", "output"))
    site = ChoiceSiteSpec(
        site_id="s0",
        choice_group_id="g0",
        nodes=nodes,
        input_names=("x", "w", "b", "q", "k", "v", "m", "nw", "nb"),
        output_names=(n_ex.name, n_sdpa.name),
        template_signature=None,
    )
    lifted = _lift_site_to_egraph(gm, site, {})
    assert len(lifted.sink_cids) == 2
    ops = {n.op for c in lifted.eg.classes.values() for n in c.nodes}
    for expected in ("layer_norm", "matmul", "add", "transpose", "permute", "reshape", "contiguous", "clone", "detach", "expand", "sdpa"):
        assert expected in ops, f"missing {expected!r} in {sorted(ops)}"
    assert not lifted.opaque_fx_nodes


def test_materialize_candidate_fx_ops_layout_opaque_and_zero_bias_shift() -> None:
    """_materialize_candidate_fx lowers group_norm, squeeze/unsqueeze/expand, layout, opaque_fx, and w_bias_shift(0, w)."""
    from types import SimpleNamespace
    from markat.egraph.core import ClassMeta
    from markat.egraph.slots import Layout

    def _mk_island(nodes_list: list[_Node], roots: tuple[int, ...]) -> Island:
        n_cls = len(nodes_list)
        return Island(
            class_ids=tuple(range(n_cls)),
            nodes=tuple(nodes_list),
            nodes_of=tuple((i,) for i in range(n_cls)),
            roots=roots,
            shared=False,
        )

    def _mk_cand(n_cls: int) -> ParetoCandidate:
        return ParetoCandidate(
            selection=tuple(range(n_cls)),
            cost_vec=(1.0, 0.0, 0.0, 0.0, 0.0),
            exact=True,
            expansions=0,
        )

    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["val"] = torch.empty((1, 4, 2, 2), dtype=torch.float32)
    op_n = g.call_function(torch.relu, (x,))
    op_n.meta["val"] = torch.empty((1, 4, 2, 2), dtype=torch.float32)
    g.output(op_n)
    gm = fx.GraphModule(nn.Module(), g)
    modules = dict(gm.named_modules())

    # 1. group_norm + squeeze + unsqueeze + expand + layout (reshape + permute) + opaque_fx
    eg = SimpleNamespace(classes={i: SimpleNamespace(meta=ClassMeta(shape=(1, 4, 2, 2), dtype=torch.float32)) for i in range(9)})
    gn_w = torch.ones(4)
    gn_b = torch.zeros(4)
    layout_attrs = Layout.identity((1, 4, 2, 2)).reshape((1, 4, 4)).permute((0, 2, 1)).to_attrs()
    nodes = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("x",))),
        _Node(1, 0.0, (), (), ENode("w_ref", (), ("gw",))),
        _Node(2, 0.0, (), (), ENode("w_ref", (), ("gb",))),
        _Node(3, 1.0, (0, 1, 2), (0, 1, 2), ENode("group_norm", (0, 1, 2), (2, 1e-5))),
        _Node(4, 1.0, (3,), (3,), ENode("squeeze", (3,), (0,))),
        _Node(5, 1.0, (4,), (4,), ENode("unsqueeze", (4,), (0,))),
        _Node(6, 1.0, (5,), (5,), ENode("expand", (5,), ((1, 4, 2, 2),))),
        _Node(7, 1.0, (6,), (6,), ENode("layout", (6,), layout_attrs)),
        _Node(8, 1.0, (7,), (7,), ENode("opaque_fx", (7,), (op_n.name,))),
    ]
    isl = _mk_island(nodes, (8,))
    cand = _mk_cand(len(nodes))
    sub_gm, w_names, act_ex, w_ex = _materialize_candidate_fx(
        cand, isl, eg, (x,), 1, {"gw": gn_w, "gb": gn_b}, {}, "g0", 1,
        opaque_fx_nodes={op_n.name: op_n}, modules=modules,
    )
    assert w_names == ["gw", "gb"]
    out = sub_gm(torch.randn(1, 4, 2, 2), gn_w, gn_b)
    assert out.shape == (1, 4, 4)

    # 2. Malformed layout raises ValueError.
    bad_nodes = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("x",))),
        _Node(1, 1.0, (0,), (0,), ENode("layout", (0,), ())),
    ]
    with pytest.raises(ValueError, match="Malformed layout"):
        _materialize_candidate_fx(
            _mk_cand(2), _mk_island(bad_nodes, (1,)), eg, (x,), 1, {}, {}, "g0", 1,
        )

    # 3. Symbolic layout dims raise ValueError.
    sym_attrs = Layout.identity(("B", 4, 2, 2)).reshape(("B", 4, 4)).to_attrs()
    sym_nodes = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("x",))),
        _Node(1, 1.0, (0,), (0,), ENode("layout", (0,), sym_attrs)),
    ]
    with pytest.raises(ValueError, match="Symbolic layout"):
        _materialize_candidate_fx(
            _mk_cand(2), _mk_island(sym_nodes, (1,)), eg, (x,), 1, {}, {}, "g0", 1,
        )

    # 4. opaque_fx arity mismatch raises ValueError.
    mis_nodes = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("x",))),
        _Node(1, 1.0, (0, 0), (0,), ENode("opaque_fx", (0, 0), (op_n.name,))),
    ]
    with pytest.raises(ValueError, match="Input arity mismatch"):
        _materialize_candidate_fx(
            _mk_cand(2), _mk_island(mis_nodes, (1,)), eg, (x,), 1, {}, {}, "g0", 1,
            opaque_fx_nodes={op_n.name: op_n}, modules=modules,
        )

    # 5. w_bias_shift(0.0, w_ref) collapses to plain w_ref without emitting a recipe.
    z_nodes = [
        _Node(0, 0.0, (), (), ENode("scalar", (), (0.0,))),
        _Node(1, 0.0, (), (), ENode("w_ref", (), ("gw",))),
        _Node(2, 0.0, (0, 1), (0, 1), ENode("w_bias_shift", (0, 1), ())),
    ]
    recipes: dict[str, WeightRecipe] = {}
    _, z_wn, _, _ = _materialize_candidate_fx(
        _mk_cand(3), _mk_island(z_nodes, (2,)), eg, (), 1, {"gw": gn_w}, recipes, "g0", 1,
    )
    assert z_wn == ["gw"]
    assert recipes == {}
    assert act_ex and w_ex


def test_lift_site_to_egraph_unliftable_args_fall_back_to_opaque() -> None:
    """When operands or attributes cannot be lifted statically, _lift_site_to_egraph falls back cleanly to opaque_fx."""
    from torch.fx.passes.shape_prop import TensorMetadata

    class _Mods(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn = nn.GroupNorm(2, 4, affine=False)
            self.gn_aff = nn.GroupNorm(2, 4, affine=True)
            self.ln = nn.LayerNorm(4, elementwise_affine=False)
            self.ln_aff = nn.LayerNorm(4, elementwise_affine=True)
            self.rms = nn.RMSNorm(4, elementwise_affine=False)
            self.rms_aff = nn.RMSNorm(4, elementwise_affine=True)
            self.id = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.id(x)

    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["tensor_meta"] = TensorMetadata(shape=torch.Size((1, 4, 2, 2)), dtype=torch.float32, requires_grad=False, stride=None, memory_format=None, is_quantized=False, qparams={})
    x.meta["val"] = torch.empty((1, 4, 2, 2))
    nodes = [
        g.call_module("gn", (None,)),
        g.call_module("gn_aff", (x,)),
        g.call_module("ln", (None,)),
        g.call_module("ln_aff", (x,)),
        g.call_module("rms", (None,)),
        g.call_module("rms_aff", (x,)),
        g.call_module("id", (None,)),
        g.call_function(torch.ops.aten.dropout.default, (None, 0.1, False)),
        g.call_function(torch.ops.aten.linear.default, (None, x)),
        g.call_function(torch.ops.aten.addmm.default, (x, x, x), {"alpha": 2}),
        g.call_function(torch.ops.aten.addmm.default, (None, x, x)),
        g.call_function(torch.ops.aten.conv2d.default, (None, x)),
        g.call_function(torch.ops.aten.conv1d.default, (None, x)),
        g.call_function(torch.ops.aten.layer_norm.default, (None, (4,))),
        g.call_function(torch.ops.aten.rms_norm.default, (None, (4,))),
        g.call_function(torch.ops.aten.scaled_dot_product_attention.default, (None, x, x)),
        g.call_function(torch.ops.aten.transpose.int, (None, 0, 1)),
        g.call_function(torch.ops.aten.t.default, (None,)),
        g.call_function(torch.ops.aten.permute.default, (None, [0, 1, 2, 3])),
        g.call_function(torch.ops.aten.view.default, (None, [1, 4, 4])),
        g.call_function(torch.ops.aten.contiguous.default, (None,)),
        g.call_function(torch.ops.aten.squeeze.dim, (None, 0)),
        g.call_function(torch.ops.aten.unsqueeze.default, (None, 0)),
        g.call_function(torch.ops.aten.cat.default, ([None, x], 0)),
        g.call_function(torch.ops.aten.slice.Tensor, (None, 0, 0, 1, 1)),
        g.call_function(torch.ops.aten.slice.Tensor, (x, 9, 0, 1, 1)),
        g.call_function(torch.ops.aten.expand.default, (None, [1, 4, 2, 2])),
    ]
    g.output(nodes[-1])
    gm = fx.GraphModule(_Mods().eval(), g)
    site = ChoiceSiteSpec(
        site_id="s_fb",
        choice_group_id="g_fb",
        nodes=tuple(nodes),
        input_names=("x",),
        output_names=(nodes[-1].name,),
        template_signature=None,
    )
    # Pass empty base_weights so affine norm weights/biases are missing and cleanly skipped.
    lifted = _lift_site_to_egraph(gm, site, {})
    assert lifted.sink_cids
    assert len(lifted.opaque_fx_nodes) >= 18


def test_lift_site_to_egraph_optional_and_method_branches() -> None:
    """Covers optional affine/bias/mask branches, call_method layout ops, and BatchNorm variants."""
    from torch.fx.passes.shape_prop import TensorMetadata

    class _CustomAct(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _BnWithDrop(nn.BatchNorm2d):
        def __init__(self) -> None:
            super().__init__(4, affine=False)
            self.drop = nn.Dropout(0.1)
            self.act = _CustomAct()

    class _BnCustomAct(nn.BatchNorm2d):
        def __init__(self) -> None:
            super().__init__(4, affine=False)
            self.drop = nn.Identity()
            self.act = _CustomAct()

    class _Mods(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn_d = _BnWithDrop()
            self.bn_c = _BnCustomAct()
            self.bn_no_aff = nn.BatchNorm2d(4, affine=False)
            self.id = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.id(x)

    g = fx.Graph()
    x = g.placeholder("x")
    w4 = g.placeholder("w4")
    x.meta["tensor_meta"] = TensorMetadata(shape=torch.Size((1, 4, 2, 2)), dtype=torch.float32, requires_grad=False, stride=None, memory_format=None, is_quantized=False, qparams={})
    x.meta["val"] = torch.empty((1, 4, 2, 2))
    w4.meta["tensor_meta"] = TensorMetadata(shape=torch.Size((4, 4, 1, 1)), dtype=torch.float32, requires_grad=False, stride=None, memory_format=None, is_quantized=False, qparams={})
    w4.meta["val"] = torch.empty((4, 4, 1, 1))
    no_shape = g.placeholder("no_shape")
    nodes = [
        g.call_module("bn_d", (x,)),
        g.call_module("bn_c", (x,)),
        g.call_module("bn_no_aff", (x,)),
        g.call_module("bn_no_aff", (None,)),
        g.call_method("clone", (x,)),
        g.call_method("detach", (x,)),
        g.call_method("transpose", (x, 0, 1)),
        g.call_method("permute", (x, (0, 2, 3, 1))),
        g.call_method("permute", (x, ("bad",))),
        g.call_method("reshape", (x, (1, 4, 4))),
        g.call_method("contiguous", (None,)),
        g.call_method("contiguous", (x,)),
        g.call_function(torch.ops.aten.conv2d.default, (x, w4, None)),
        g.call_function(torch.ops.aten.conv2d.default, (x, None)),
        g.call_function(torch.ops.aten.conv1d.default, (x, w4, None)),
        g.call_function(torch.ops.aten.conv1d.default, (x, None)),
        g.call_function(torch.ops.aten.layer_norm.default, (x, (2,), None, None, 1e-5)),
        g.call_function(torch.ops.aten.layer_norm.default, (x, (2,), None)),
        g.call_function(torch.ops.aten.rms_norm.default, (x, (2,), None, 1e-6)),
        g.call_function(torch.ops.aten.scaled_dot_product_attention.default, (x, x, x, None)),
        g.call_function(torch.ops.aten.scaled_dot_product_attention.default, (x, None, x)),
        g.call_function(torch.ops.aten.linear.default, (x, w4, None)),
        g.call_function(torch.ops.aten.linear.default, (x, None)),
        g.call_function(torch.ops.aten.addmm.default, (x, None, w4)),
        g.call_function(torch.ops.aten.addmm.default, (x, x, None)),
        g.call_function(torch.ops.aten.cat.default, ([x], 0)),
        g.call_function(torch.ops.aten.slice.Tensor, (no_shape, 0, 0, 1, 1)),
        g.call_function(torch.ops.aten.slice.Tensor, (x, 0, 0, 1, 2)),
        g.call_function(torch.ops.aten.expand.default, (x, ("bad",))),
        g.call_function(torch.ops.aten.dropout.default, (x, 0.5, True)),
    ]
    g.output(nodes[-1])
    gm = fx.GraphModule(_Mods().eval(), g)
    base_w = {
        "bn_d.running_mean": torch.zeros(4),
        "bn_d.running_var": torch.ones(4),
        "bn_c.running_mean": torch.zeros(4),
        "bn_c.running_var": torch.ones(4),
        "bn_no_aff.running_mean": torch.zeros(4),
        "bn_no_aff.running_var": torch.ones(4),
    }
    site = ChoiceSiteSpec(
        site_id="s_opt",
        choice_group_id="g_opt",
        nodes=tuple(nodes),
        input_names=("x", "w4", "no_shape"),
        output_names=(nodes[-1].name,),
        template_signature=None,
    )
    lifted = _lift_site_to_egraph(gm, site, base_w)
    ops = {n.op for c in lifted.eg.classes.values() for n in c.nodes}
    assert {"batch_norm", "clone", "detach", "transpose", "permute", "reshape", "contiguous", "conv2d", "conv1d", "layer_norm", "rms_norm", "sdpa", "linear"}.issubset(ops)
    assert len(lifted.opaque_fx_nodes) >= 10
