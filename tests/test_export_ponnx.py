# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for ``markat.export_ponnx`` (MKT-1813)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat import ExportPonnXReport, export_ponnx
from markat.ponnx import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_VERSION,
    read_weight_recipes,
    validate_ponnx,
)


class _ParallelMatmulBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.w_q = nn.Parameter(torch.randn(dim, dim))
        self.w_k = nn.Parameter(torch.randn(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.matmul(x, self.w_q), torch.matmul(x, self.w_k)], dim=-1)


class _RepeatedTemplateNet(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_ParallelMatmulBlock(dim), _ParallelMatmulBlock(dim)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks[0](x)[:, : x.shape[-1]]
        return self.blocks[1](h)


class _MultiIslandNet(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj_a1 = nn.Parameter(torch.randn(dim, dim))
        self.proj_a2 = nn.Parameter(torch.randn(dim, dim))
        self.norm = nn.LayerNorm(dim * 2)
        self.proj_b1 = nn.Parameter(torch.randn(dim * 2, dim))
        self.proj_b2 = nn.Parameter(torch.randn(dim * 2, dim))
        self.proj_b3 = nn.Parameter(torch.randn(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.cat([torch.matmul(x, self.proj_a1), torch.matmul(x, self.proj_a2)], dim=-1)
        n = self.norm(a)
        return torch.cat(
            [torch.matmul(n, self.proj_b1), torch.matmul(n, self.proj_b2), torch.matmul(n, self.proj_b3)],
            dim=-1,
        )


class _WeightHeavyNet(nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.w_q = nn.Parameter(torch.randn(dim, dim))
        self.w_k = nn.Parameter(torch.randn(dim, dim))
        self.head = nn.Linear(dim * 2, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([torch.matmul(x, self.w_q), torch.matmul(x, self.w_k)], dim=-1)
        return F.relu(self.head(h))


class _MixedOpsNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.act1 = nn.ReLU()
        self.lin1 = nn.Linear(4 * 4 * 4, 8)
        self.act2 = nn.GELU()
        self.lin2 = nn.Linear(8, 8, bias=False)
        self.act3 = nn.SiLU()
        self.act4 = nn.Sigmoid()
        self.act5 = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn(self.conv(x)))
        flat = h.reshape(x.shape[0], -1)
        y = self.act2(self.lin1(flat))
        z = self.act5(self.act4(self.act3(self.lin2(y))))
        return (y + z) - (y * 0.5) / 2.0


def test_export_ponnx_repeated_blocks_template_tied_and_zero_weight_dup() -> None:
    torch.manual_seed(0)
    model = _RepeatedTemplateNet(dim=32).eval()
    x = torch.randn(1, 32)

    proto, report = export_ponnx(model, x, max_k=4, max_expansions=4096)
    assert isinstance(report, ExportPonnXReport)
    assert report.ponnx_version == PONNX_VERSION
    assert report.choice_site_count == 2
    assert report.choice_group_count == 1
    assert report.total_candidates >= 4
    assert report.weight_recipe_count == 2
    assert report.base_weight_count == 4
    assert report.validation_report is not None
    assert report.validation_report.valid is True

    # Base weights stored once in outer graph.initializer; candidates have zero initializers.
    outer_inits = {init.name for init in proto.graph.initializer}
    assert outer_inits == {"blocks.0.w_q", "blocks.0.w_k", "blocks.1.w_q", "blocks.1.w_k"}
    choice_nodes = [n for n in proto.graph.node if n.domain == PONNX_DOMAIN and n.op_type == CHOICE_SITE_OP]
    assert len(choice_nodes) == 2

    group_ids = set()
    for node in choice_nodes:
        attrs = {a.name: a for a in node.attribute}
        group_ids.add(attrs["choice_group_id"].s.decode("utf-8"))
        cands = list(attrs["candidates"].graphs)
        assert len(cands) >= 2
        for cand in cands:
            assert len(cand.initializer) == 0
    assert len(group_ids) == 1

    # Each block's derived recipe references its own block's base weights.
    table = read_weight_recipes(proto)
    assert table is not None
    assert len(table.recipes) == 2
    recipe_inputs = {r.inputs for r in table.recipes.values()}
    assert ("blocks.0.w_q", "blocks.0.w_k") in recipe_inputs
    assert ("blocks.1.w_q", "blocks.1.w_k") in recipe_inputs


def test_export_ponnx_multi_island_validation() -> None:
    torch.manual_seed(1)
    model = _MultiIslandNet(dim=16).eval()
    x = torch.randn(1, 16)

    proto, report = export_ponnx(model, x, max_k=4)
    assert report.choice_site_count >= 2
    assert report.choice_group_count >= 2
    assert report.weight_recipe_count >= 2
    val = validate_ponnx(proto, raise_on_error=True)
    assert val.valid is True
    assert val.choice_site_count == report.choice_site_count


def test_export_ponnx_weight_heavy_size_overhead_under_5_percent(tmp_path: Path) -> None:
    torch.manual_seed(2)
    model = _WeightHeavyNet(dim=512).eval()
    x = torch.randn(1, 512)

    # Export baseline .onnx via torch.onnx.export for size comparison.
    baseline_path = tmp_path / "baseline.onnx"
    onnx_prog = torch.onnx.export(
        model,
        (x,),
        dynamo=True,
        opset_version=19,
        external_data=False,
        verbose=False,
    )
    assert onnx_prog is not None
    onnx.save_model(onnx_prog.model_proto, str(baseline_path))
    baseline_bytes = baseline_path.stat().st_size

    ponnx_path = tmp_path / "model.ponnx"
    proto, report = export_ponnx(model, x, max_k=4, output_path=ponnx_path)
    assert report.ponnx_path == ponnx_path
    assert report.choice_site_count >= 1
    assert report.weight_recipe_count >= 1

    ponnx_bytes = ponnx_path.stat().st_size
    overhead_ratio = (ponnx_bytes - baseline_bytes) / baseline_bytes
    assert overhead_ratio < 0.05, f"overhead {overhead_ratio:.4f} >= 5% ({ponnx_bytes} vs {baseline_bytes})"
    assert validate_ponnx(ponnx_path, raise_on_error=True).valid is True


def test_export_ponnx_bit_exact_determinism() -> None:
    torch.manual_seed(3)
    model = _RepeatedTemplateNet(dim=16).eval()
    x = torch.randn(1, 16)

    proto_a, report_a = export_ponnx(model, x, max_k=4, max_expansions=2048)
    proto_b, report_b = export_ponnx(model, x, max_k=4, max_expansions=2048)

    assert proto_a.SerializeToString() == proto_b.SerializeToString()
    assert report_a.choice_site_count == report_b.choice_site_count
    assert report_a.total_candidates == report_b.total_candidates
    assert report_a.weight_recipe_count == report_b.weight_recipe_count


def test_export_ponnx_external_data_sidecar(tmp_path: Path) -> None:
    torch.manual_seed(4)
    model = _RepeatedTemplateNet(dim=16).eval()
    x = torch.randn(1, 16)

    ponnx_path = tmp_path / "ext_model.ponnx"
    ext_path = tmp_path / "ext_model.ponnx.data"
    proto, report = export_ponnx(
        model,
        x,
        max_k=4,
        external_data_path=ext_path,
        output_path=ponnx_path,
    )
    assert ext_path.is_file()
    assert ponnx_path.is_file()
    assert report.external_data_path == ext_path
    assert report.validation_report is not None
    assert report.validation_report.external_tensor_count == report.base_weight_count
    assert validate_ponnx(ponnx_path, raise_on_error=True).valid is True
    for init in proto.graph.initializer:
        assert init.data_location == onnx.TensorProto.EXTERNAL


def test_export_ponnx_mixed_ops_and_max_k_one_inline_fallback() -> None:
    torch.manual_seed(5)
    model = _MixedOpsNet().eval()
    x = torch.randn(1, 3, 4, 4)

    proto_k1, report_k1 = export_ponnx(model, x, max_k=1)
    assert report_k1.choice_site_count == 0
    assert report_k1.total_candidates == 0
    assert validate_ponnx(proto_k1, raise_on_error=True).valid is True

    proto_k4, report_k4 = export_ponnx(model, x, max_k=4)
    assert validate_ponnx(proto_k4, raise_on_error=True).valid is True
    assert report_k4.base_weight_count > 0


def test_export_ponnx_invalid_arguments_and_bfloat16_weight(tmp_path: Path) -> None:
    model = _ParallelMatmulBlock(dim=8).eval()
    x = torch.randn(1, 8)

    with pytest.raises(ValueError, match="max_k"):
        export_ponnx(model, x, max_k=0)
    with pytest.raises(ValueError, match="max_expansions"):
        export_ponnx(model, x, max_expansions=-1)

    bf16_model = _ParallelMatmulBlock(dim=8).to(torch.bfloat16).eval()
    bf16_x = torch.randn(1, 8, dtype=torch.bfloat16)
    ext_only = tmp_path / "bf16.ponnx.data"
    proto_bf16, report_bf16 = export_ponnx(bf16_model, bf16_x, max_k=2, external_data_path=ext_only)
    assert report_bf16.base_weight_count == 2
    assert report_bf16.ponnx_path is None
    assert ext_only.is_file()
    assert validate_ponnx(proto_bf16, raise_on_error=True, base_dir=tmp_path).valid is True


def test_export_ponnx_functional_ops_and_size_folding() -> None:
    class _FuncNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
            self.b = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.linear(x, self.w, self.b)
            h = F.gelu(F.silu(F.relu(h)))
            h = torch.tanh(torch.sigmoid(h))
            return h.reshape(x.size(0), -1)

    model = _FuncNet().eval()
    x = torch.randn(1, 8)
    proto, report = export_ponnx(model, x, max_k=4)
    assert report.base_weight_count == 2
    assert validate_ponnx(proto, raise_on_error=True).valid is True


def test_export_ponnx_helpers_and_materializer_branches(tmp_path: Path) -> None:
    from onnx import TensorProto, helper
    from markat.egraph._rs_bridge import make_egraph
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.extract import ParetoCandidate, build_island
    from markat.ponnx.exporter import (
        _make_value_info,
        _materialize_candidate_fx,
        _torch_dtype_to_onnx,
        _write_external_data,
    )

    assert _torch_dtype_to_onnx(None) == TensorProto.FLOAT
    vi_none = _make_value_info("a", None, None)
    assert vi_none.name == "a"
    vi_sym = _make_value_info("b", ("batch", object(), 4), torch.float16)
    assert vi_sym.type.tensor_type.elem_type == TensorProto.FLOAT16

    tp_float = helper.make_tensor("t", TensorProto.FLOAT, [2], [1.0, 2.0])
    ext_file = tmp_path / "float_data.bin"
    written = _write_external_data([tp_float], ext_file)
    assert written == 8
    assert tp_float.data_location == TensorProto.EXTERNAL

    # Exercise _materialize_candidate_fx with symbolic weights + arithmetic/activation/layout ops.
    eg = make_egraph()
    x_cid = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    w_cid = eg.add(ENode("w_ref", (), ("w",)), ClassMeta(shape=(4, 4), dtype=torch.float32, is_const=True))
    g_cid = eg.add(ENode("w_ref", (), ("g",)), ClassMeta(shape=(4,), dtype=torch.float32, is_const=True))
    v_cid = eg.add(ENode("w_ref", (), ("v",)), ClassMeta(shape=(4,), dtype=torch.float32, is_const=True))
    w_res_cid = eg.add(ENode("w_reshape", (w_cid,), ((4, 4),)), ClassMeta(shape=(4, 4), dtype=torch.float32, is_const=True))
    w_svd_cid = eg.add(ENode("w_svd_u", (w_res_cid,), (2,)), ClassMeta(shape=(4, 2), dtype=torch.float32, is_const=True))
    w_bn_cid = eg.add(ENode("w_fold_bn", (w_svd_cid, g_cid, v_cid), (1e-5,)), ClassMeta(shape=(4, 2), dtype=torch.float32, is_const=True))
    sc_cid = eg.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True))
    mm_cid = eg.add(ENode("matmul", (x_cid, w_bn_cid)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    t_cid = eg.add(ENode("transpose", (mm_cid,), (0, 1)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    r_cid = eg.add(ENode("reshape", (t_cid,), ((2, 2),)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    a_cid = eg.add(ENode("add", (r_cid, sc_cid)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    s_cid = eg.add(ENode("sub", (a_cid, sc_cid)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    m_cid = eg.add(ENode("mul", (s_cid, sc_cid)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    d_cid = eg.add(ENode("div", (m_cid, sc_cid)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    act_cid = eg.add(ENode("tanh", (eg.add(ENode("sigmoid", (eg.add(ENode("silu", (eg.add(ENode("gelu", (eg.add(ENode("relu", (d_cid,)), ClassMeta(shape=(2, 2), dtype=torch.float32)),)), ClassMeta(shape=(2, 2), dtype=torch.float32)),)), ClassMeta(shape=(2, 2), dtype=torch.float32)),)), ClassMeta(shape=(2, 2), dtype=torch.float32)),)), ClassMeta(shape=(2, 2), dtype=torch.float32))
    cat_cid = eg.add(ENode("cat", (act_cid, act_cid), (1,)), ClassMeta(shape=(2, 4), dtype=torch.float32))

    island = build_island(eg, lambda _e, _m: 1.0, roots=[eg.find(cat_cid)])
    sel = tuple(island.nodes_of[i][0] for i in range(island.num_classes))
    cand = ParetoCandidate(selection=sel, cost_vec=(1.0, 1.0, 1.0, 0.0, 1.0), exact=True, expansions=1)

    dummy_gm = torch.fx.symbolic_trace(nn.Identity())
    act_node = next(n for n in dummy_gm.graph.nodes if n.op == "placeholder")
    act_node.name = "x"
    act_node.meta["markat_shape"] = (2, 4)
    act_node.meta["markat_dtype"] = torch.float32

    recipes: dict[str, Any] = {}
    base_w = {"w": torch.randn(4, 4), "g": torch.ones(4), "v": torch.ones(4)}
    sub_gm, w_names, _, _ = _materialize_candidate_fx(
        cand, island, eg, [act_node], 1, base_w, recipes, "grp", 1
    )
    assert len(recipes) == 3
    assert len(w_names) == 1
    assert any(n.target is torch.cat for n in sub_gm.graph.nodes)

    bad_cand = ParetoCandidate(selection=(None,) * island.num_classes, cost_vec=cand.cost_vec, exact=True, expansions=0)
    with pytest.raises(ValueError, match="Unselected"):
        _materialize_candidate_fx(bad_cand, island, eg, [act_node], 1, base_w, {}, "grp", 1)


def test_export_ponnx_collect_weights_shape_dtype_and_fold_edges() -> None:
    import operator as op
    from types import SimpleNamespace
    import torch.fx as fx
    from markat.ponnx.exporter import (
        _collect_base_weights,
        _fold_static_shape_queries,
        _node_shape_dtype,
    )

    class _AttrMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(2, 2))
            self.non_tensor = 42

        def named_buffers(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            # Yield a duplicate name already present in named_parameters to exercise dedup.
            yield ("w", self.w)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.w

    class _DupBufGM(fx.GraphModule):
        def named_buffers(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            yield ("w", self.w)

    mod = _AttrMod()
    traced = fx.symbolic_trace(mod)
    gm = _DupBufGM(traced, traced.graph)
    gm.extra_t = torch.zeros(2, 2)
    gm.non_tensor = 42
    # Add get_attr nodes for raw tensor attribute and non-tensor attribute.
    with gm.graph.inserting_before(list(gm.graph.nodes)[-1]):
        ga_t = gm.graph.get_attr("extra_t")
        ga_nt = gm.graph.get_attr("non_tensor")
        assert ga_t.op == "get_attr" and ga_nt.op == "get_attr"
    weights = _collect_base_weights(gm)
    assert set(weights.keys()) == {"extra_t", "w"}

    # _node_shape_dtype fallback to tensor_meta.dtype
    ph = next(n for n in gm.graph.nodes if n.op == "placeholder")
    ph.meta = {"tensor_meta": SimpleNamespace(dtype=torch.float16)}
    assert _node_shape_dtype(ph) == (None, torch.float16)

    # _fold_static_shape_queries edge cases
    fg = fx.Graph()
    x_sym = fg.placeholder("x_sym")
    x_sym.meta["markat_shape"] = ("N", 4)
    x_none = fg.placeholder("x_none")
    x_con = fg.placeholder("x_con")
    x_con.meta["markat_shape"] = (2, 4)

    dead_sh = fg.call_function(getattr, (x_con, "shape"))
    assert dead_sh.op == "call_function"
    _ = fg.call_function(getattr, ("not_a_node", "shape"))
    _ = fg.call_function(getattr, (x_sym, "shape"))
    _ = fg.call_method("size", (x_con, True))
    _ = fg.call_method("size", (x_none, 0))
    _ = fg.call_method("size", (x_con, 99))
    sh_con = fg.call_function(getattr, (x_con, "shape"))
    oob_get = fg.call_function(op.getitem, (sh_con, 99))
    ok_get = fg.call_function(op.getitem, (sh_con, 0))
    fg.output((oob_get, ok_get))
    fg_gm = fx.GraphModule(nn.Module(), fg)
    _fold_static_shape_queries(fg_gm)
    out_node = next(n for n in fg_gm.graph.nodes if n.op == "output")
    assert out_node.args[0][1] == 2


def test_export_ponnx_lift_site_and_baseline_subgraph_edges() -> None:
    import torch.fx as fx
    from markat.egraph.choice_partitioner import ChoiceSiteSpec
    from markat.ponnx.exporter import (
        _extract_baseline_fx_subgraph,
        _lift_site_to_egraph,
    )

    class _EdgeMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)
            self.drop = nn.Dropout(0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(self.lin(x))

    gm = fx.symbolic_trace(_EdgeMod())
    nodes = list(gm.graph.nodes)
    ph = nodes[0]
    lin_node = nodes[1]
    drop_node = nodes[2]

    # Build a synthetic FX graph exercising fallback paths in _lift_site_to_egraph.
    g = fx.Graph()
    x_in = g.placeholder("x")
    w_missing = g.get_attr("missing_w")
    w_present = g.get_attr("present_w")
    w_present_2 = g.get_attr("present_w")
    # get_attr inside site.nodes that is missing from base_weights
    w_inner_missing = g.get_attr("inner_missing_w")
    # call_module nn.Linear with missing weight
    n_lin_missing = g.call_module("lin", (x_in,))
    # call_module unsupported module (nn.Dropout)
    n_drop = g.call_module("drop", (x_in,))
    # call_function binary with non-liftable arg (True) and missing boundary weight
    n_add_bool = g.call_function(torch.add, (x_in, True))
    n_add_missing = g.call_function(torch.add, (x_in, w_missing))
    # call_function F.linear with non-liftable weight (None)
    n_flin = g.call_function(F.linear, (x_in, None))
    # call_function torch.cat with non-int dim and single-tensor list
    n_cat_bad_dim = g.call_function(torch.cat, ((x_in, x_in), "bad"))
    n_cat_one = g.call_function(torch.cat, ((x_in,), 0))
    # Reuse present_w twice to hit _record_weight dedup & _get_weight_ph dedup
    n_mm1 = g.call_function(torch.matmul, (x_in, w_present))
    n_mm2 = g.call_function(torch.matmul, (n_mm1, w_present_2))
    g.output(n_mm2)

    gm.missing_w = torch.zeros(4, 4)
    gm.present_w = torch.ones(4, 4)
    gm.inner_missing_w = torch.zeros(4, 4)
    edge_gm = fx.GraphModule(gm, g)
    base_w = {"present_w": torch.randn(4, 4)}
    site_nodes = (
        w_inner_missing,
        n_lin_missing,
        n_drop,
        n_add_bool,
        n_add_missing,
        n_flin,
        n_cat_bad_dim,
        n_cat_one,
        n_mm1,
        n_mm2,
    )
    site = ChoiceSiteSpec(
        site_id="s0",
        choice_group_id="g0",
        nodes=site_nodes,
        input_names=("x",),
        output_names=("nonexistent_out", n_mm2.name),
    )
    lifted = _lift_site_to_egraph(edge_gm, site, base_w)
    assert lifted.weight_names == ["present_w"]
    assert len(lifted.sink_cids) == 1

    # _extract_baseline_fx_subgraph with duplicate weight ref (two calls to same nn.Linear)
    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    l1 = g2.call_module("lin", (x2,))
    l2 = g2.call_module("lin", (l1,))
    g2.output(l2)
    gm2 = fx.GraphModule(gm, g2)
    lin_base_w = {"lin.weight": torch.randn(4, 4)}
    site2 = ChoiceSiteSpec(
        site_id="s1",
        choice_group_id="g1",
        nodes=(l1, l2),
        input_names=("x",),
        output_names=(l2.name,),
    )
    sub_gm2, w_names2, _, _ = _extract_baseline_fx_subgraph(gm2, site2, [x2], lin_base_w)
    assert w_names2 == ["lin.weight"]
    assert len(list(sub_gm2.graph.nodes)) > 0

    # Unsupported parameterized module in _extract_baseline_fx_subgraph raises ValueError
    class _UnsupportedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.p

    g_unsup = fx.Graph()
    x_u = g_unsup.placeholder("x")
    n_u = g_unsup.call_module("unsup", (x_u,))
    g_unsup.output(n_u)
    root_u = nn.Module()
    root_u.unsup = _UnsupportedMod()
    gm_u = fx.GraphModule(root_u, g_unsup)
    site_unsup = ChoiceSiteSpec(
        site_id="s2",
        choice_group_id="g2",
        nodes=(n_u,),
        input_names=(x_u.name,),
        output_names=(n_u.name,),
    )
    with pytest.raises(ValueError, match="Unsupported module type"):
        _extract_baseline_fx_subgraph(gm_u, site_unsup, [x_u], {})


def test_export_ponnx_island_cost_baseline_and_materializer_edges() -> None:
    from markat.egraph._rs_bridge import make_egraph
    from markat.cost_model import RooflineCostModel
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.extract import ParetoCandidate, build_island
    from markat.ponnx.exporter import (
        _build_baseline_selection,
        _compute_island_node_costs,
        _is_pure_weight_expr,
        _materialize_candidate_fx,
    )

    eg = make_egraph()
    x_cid = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(1, 4, 4, 4), dtype=torch.float32))
    w_cid = eg.add(ENode("w_ref", (), ("w",)), ClassMeta(shape=(4, 4, 3, 3), dtype=torch.float32, is_const=True))
    conv_cid = eg.add(ENode("conv2d", (x_cid, w_cid)), ClassMeta(shape=(1, 4, 4, 4), dtype=torch.float32))
    # Diamond DAG: add(conv_cid, conv_cid) so conv_cid is visited twice in _build_baseline_selection
    diamond_cid = eg.add(ENode("add", (conv_cid, conv_cid)), ClassMeta(shape=(1, 4, 4, 4), dtype=torch.float32))

    island = build_island(eg, lambda _e, _m: 1.0, roots=[eg.find(diamond_cid)])
    costs = _compute_island_node_costs(island, eg, RooflineCostModel())
    assert len(costs) == len(island.nodes)
    # conv2d cost uses exact FLOPs: 2 * out_numel * w_cin * kh * kw
    conv_idx = next(i for i, n in enumerate(island.nodes) if n.enode.op == "conv2d")
    assert costs[conv_idx][0] == float(2 * 64 * 4 * 3 * 3)

    # _build_baseline_selection with mismatched baseline_enodes triggers fallback to nodes_of[c_idx][0]
    sel = _build_baseline_selection(island, {island.class_ids[0]: ENode("nonexistent", ())})
    assert all(s is not None for s in sel)
    # _build_baseline_selection with an empty nodes_of entry skips that class
    from markat.egraph.extract import Island
    empty_island = Island(
        class_ids=(0,),
        nodes=(),
        nodes_of=((),),
        roots=(0,),
        shared=False,
    )
    assert _build_baseline_selection(empty_island, {}) == [None]
    assert _is_pure_weight_expr(0, [None] * island.num_classes, island) is False

    # _materialize_candidate_fx: duplicate weight ref, empty attrs on w_fold_bn, unknown leaf, output_count mismatch
    eg2 = make_egraph()
    lx = eg2.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    lw = eg2.add(ENode("w_ref", (), ("w",)), ClassMeta(shape=(4, 4), dtype=torch.float32, is_const=True))
    lg = eg2.add(ENode("w_ref", (), ("g",)), ClassMeta(shape=(4,), dtype=torch.float32, is_const=True))
    lv = eg2.add(ENode("w_ref", (), ("v",)), ClassMeta(shape=(4,), dtype=torch.float32, is_const=True))
    lbn = eg2.add(ENode("w_fold_bn", (lw, lg, lv), ()), ClassMeta(shape=(4, 4), dtype=torch.float32, is_const=True))
    mm1 = eg2.add(ENode("matmul", (lx, lbn)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    mm2 = eg2.add(ENode("matmul", (mm1, lbn)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    isl2 = build_island(eg2, lambda _e, _m: 1.0, roots=[eg2.find(mm2)])
    sel2 = tuple(isl2.nodes_of[i][0] for i in range(isl2.num_classes))
    cand2 = ParetoCandidate(selection=sel2, cost_vec=(1.0, 1.0, 1.0, 0.0, 1.0), exact=True, expansions=1)

    dummy_gm = torch.fx.symbolic_trace(nn.Identity())
    act_node = next(n for n in dummy_gm.graph.nodes if n.op == "placeholder")
    act_node.name = "x"
    act_node.meta["markat_shape"] = (2, 4)
    act_node.meta["markat_dtype"] = torch.float32
    base_w2 = {"w": torch.randn(4, 4), "g": torch.ones(4), "v": torch.ones(4)}
    recipes2: dict[str, Any] = {}
    sub_gm2, w_names2, _, _ = _materialize_candidate_fx(
        cand2, isl2, eg2, [act_node], 1, base_w2, recipes2, "grp", 1
    )
    assert len(w_names2) == 1
    assert len(recipes2) == 1

    # Output count mismatch
    with pytest.raises(ValueError, match="Expected 2 outputs"):
        _materialize_candidate_fx(cand2, isl2, eg2, [act_node], 2, base_w2, {}, "grp", 1)

    # Unknown leaf
    eg3 = make_egraph()
    bad_leaf = eg3.add(ENode("leaf", (), ("unknown_x",)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    isl3 = build_island(eg3, lambda _e, _m: 1.0, roots=[eg3.find(bad_leaf)])
    cand3 = ParetoCandidate(selection=(0,), cost_vec=(0.0, 0.0, 0.0, 0.0, 0.0), exact=True, expansions=0)
    with pytest.raises(ValueError, match="Unknown leaf"):
        _materialize_candidate_fx(cand3, isl3, eg3, [act_node], 1, {}, {}, "grp", 1)


def test_export_ponnx_graph_remap_inline_and_optional_io() -> None:
    from onnx import TensorProto, helper
    from markat.ponnx.exporter import (
        _clone_and_remap_graph,
        _inline_graph_into_outer,
    )

    # Graph with optional empty "" input and "" output (e.g. Split/TopK/Clip style)
    n0 = helper.make_node("Identity", inputs=["in0", ""], outputs=["mid", ""], name="n0")
    n1 = helper.make_node("Identity", inputs=["mid"], outputs=["out0"], name="n1")
    tmpl = helper.make_graph(
        nodes=[n0, n1],
        name="tmpl",
        inputs=[helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        outputs=[helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )

    cloned = _clone_and_remap_graph(tmpl, {}, "p0")
    assert cloned.node[0].input[1] == ""
    assert cloned.node[0].output[1] == ""

    outer_nodes: list[onnx.NodeProto] = []
    _inline_graph_into_outer(cloned, ["outer_in"], ["outer_out"], outer_nodes, "s0")
    assert len(outer_nodes) == 2
    assert outer_nodes[0].output[1] == ""
    assert outer_nodes[1].output[0] == "outer_out"


def test_export_ponnx_tuple_output_with_none_and_zero_expansions() -> None:
    class _TupleNoneOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_q = nn.Parameter(torch.randn(8, 8))
            self.w_k = nn.Parameter(torch.randn(8, 8))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            h = torch.cat([torch.matmul(x, self.w_q), torch.matmul(x, self.w_k)], dim=-1)
            return h, None

    model = _TupleNoneOut().eval()
    x = torch.randn(1, 8)
    proto, report = export_ponnx(model, x, max_k=4, max_expansions=0)
    assert len(proto.graph.output) == 1
    assert report.validation_report is not None
    assert report.validation_report.valid is True


def test_export_ponnx_expanded_baseline_modules_and_folding() -> None:
    """Cover newly supported baseline nn.Modules, quantized leaves, MHA, and static folding."""
    import operator
    import torch.fx as fx
    from markat.ponnx.exporter import (
        _call_half_precision_conv2d,
        _call_int8_weight_only_linear,
        _fold_static_shape_queries,
        _tuple_element_specs,
    )
    from markat.quantization.ops import (
        HalfPrecisionConv2d,
        HalfPrecisionLinear,
        INT8WeightOnlyLinear,
        QuantScheme,
        StaticINT8QDQLinear,
    )
    from markat.structure.ops import LowRankLinear

    # 1. 1D CNN + ConvTranspose1d + BatchNorm1d + GroupNorm + LeakyReLU + Flatten + Dropout + Identity
    class _Model1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv1d(4, 4, 3, padding=1)
            self.bn1 = nn.BatchNorm1d(4)
            self.ct1 = nn.ConvTranspose1d(4, 4, 2, stride=2)
            self.gn = nn.GroupNorm(2, 4)
            self.act = nn.LeakyReLU(0.1)
            self.drop = nn.Dropout(0.1)
            self.ident = nn.Identity()
            self.flat = nn.Flatten()
            self.fc = nn.Linear(4 * 16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.gn(self.ct1(self.bn1(self.c1(x)))))
            return self.fc(self.flat(self.ident(self.drop(h))))

    m1 = _Model1D().eval()
    x1 = torch.randn(1, 4, 8)
    p1, r1 = export_ponnx(m1, x1, max_k=2)
    assert r1.validation_report is not None and r1.validation_report.valid

    # 2. 3D CNN + BatchNorm3d
    class _Model3D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c3 = nn.Conv3d(2, 2, 3, padding=1)
            self.bn3 = nn.BatchNorm3d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn3(self.c3(x))

    m3 = _Model3D().eval()
    p3, r3 = export_ponnx(m3, torch.randn(1, 2, 4, 4, 4), max_k=2)
    assert r3.validation_report is not None and r3.validation_report.valid

    # 3. 2D ConvTranspose2d + AvgPool2d + HalfPrecisionConv2d + HalfPrecisionLinear + INT8WeightOnlyLinear + LowRankLinear
    class _ModelQuantAndPool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ct2 = nn.ConvTranspose2d(4, 4, 2, stride=2)
            self.pool = nn.AvgPool2d(2)
            self.hp_conv = HalfPrecisionConv2d(nn.Conv2d(4, 4, 1), QuantScheme.BF16)
            self.hp_lin = HalfPrecisionLinear(nn.Linear(4, 4), QuantScheme.BF16)
            self.w8_lin = INT8WeightOnlyLinear(nn.Linear(4, 4))
            self.qdq_lin = StaticINT8QDQLinear(nn.Linear(4, 4))
            self.lr_lin = LowRankLinear(4, 2, 4, torch.randn(2, 4), torch.randn(4, 2), torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.hp_conv(self.pool(self.ct2(x))).mean(dim=(-2, -1))
            return self.lr_lin(self.qdq_lin(self.w8_lin(self.hp_lin(h))))

    mq = _ModelQuantAndPool().eval()
    pq, rq = export_ponnx(mq, torch.randn(1, 4, 4, 4), max_k=2)
    assert rq.validation_report is not None and rq.validation_report.valid
    assert _call_half_precision_conv2d(torch.randn(1, 4, 2, 2), mq.hp_conv.qweight, None, 1, 0, 1, 1).shape == (1, 4, 2, 2)
    assert _call_int8_weight_only_linear(torch.randn(1, 4), mq.w8_lin.qweight, mq.w8_lin.scales, None).shape == (1, 4)

    # 4. MultiheadAttention with separate q/k/v projections and attn_mask / key_padding_mask
    class _ModelMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(8, 2, kdim=4, vdim=4, batch_first=True)

        def forward(self, q: torch.Tensor, k: torch.Tensor, mask: torch.Tensor, kpm: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(q, k, k, attn_mask=mask, key_padding_mask=kpm, need_weights=False)
            return out

    mmha = _ModelMHA().eval()
    pmha, rmha = export_ponnx(
        mmha,
        (torch.randn(1, 3, 8), torch.randn(1, 3, 4), torch.zeros(3, 3), torch.zeros(1, 3, dtype=torch.bool)),
        max_k=2,
    )
    assert rmha.validation_report is not None and rmha.validation_report.valid

    # 5. _fold_static_shape_queries: size(), dim(), dtype, device, slice, _assert(True)
    g = fx.Graph()
    gx = g.placeholder("x")
    gx.meta["val"] = torch.empty(2, 4, 8)
    s_all = g.call_method("size", (gx,))
    s_dim = g.call_method("dim", (gx,))
    s_slice = g.call_function(operator.getitem, (s_all, slice(-2, None, None)))
    s_dt = g.call_function(getattr, (gx, "dtype"))
    s_dev = g.call_function(getattr, (gx, "device"))
    s_eq = g.call_function(operator.eq, (s_dim, 3))
    g.call_function(torch._assert, (s_eq, "bad dim"))
    s_zeros = g.call_function(torch.zeros, (s_slice,), {"dtype": s_dt, "device": s_dev})
    g.output(s_zeros)
    fgm = fx.GraphModule(nn.Module(), g)
    _fold_static_shape_queries(fgm)
    assert not any(n.target is torch._assert for n in fgm.graph.nodes)

    # 6. _tuple_element_specs tensor_meta fallback
    g_tm = fx.Graph()
    n_tm = g_tm.placeholder("p")
    class _FakeTM:
        shape = (2, 3)
        dtype = torch.float32
    n_tm.meta["tensor_meta"] = (_FakeTM(), None)
    assert _tuple_element_specs(n_tm) == [((2, 3), torch.float32), None]

    # 7. fx.GraphModule get_attr inside _extract_baseline_fx_subgraph
    from markat.egraph.choice_partitioner import ChoiceSiteSpec
    from markat.ponnx.exporter import _extract_baseline_fx_subgraph

    inner_g = fx.Graph()
    ix = inner_g.placeholder("x")
    inner_g.output(ix)
    inner_gm = fx.GraphModule(nn.Module(), inner_g)

    outer_g = fx.Graph()
    ox = outer_g.placeholder("x")
    ogm = outer_g.get_attr("sub_gm")
    ocall = outer_g.call_function(lambda fn, v: fn(v), (ogm, ox))
    outer_g.output(ocall)
    outer_root = nn.Module()
    outer_root.sub_gm = inner_gm
    outer_mod = fx.GraphModule(outer_root, outer_g)
    site_gm_attr = ChoiceSiteSpec(
        site_id="s_gm",
        choice_group_id="g_gm",
        nodes=(ogm, ocall),
        input_names=(ox.name,),
        output_names=(ocall.name,),
    )
    sub_gm_attr, _, _, _ = _extract_baseline_fx_subgraph(outer_mod, site_gm_attr, [ox], {})
    assert hasattr(sub_gm_attr, "sub_gm")


def test_ponnx_rule_names_includes_all_native_suites() -> None:
    from markat.egraph._rs_bridge import (
        affine_fold_rule_names,
        idiom_structured_rule_names,
        multistream_zipper_rule_names,
        sdpa_head_rule_names,
        standard_rule_names,
        unified_ported_rule_names,
    )
    from markat.ponnx.exporter import _UNMATERIALIZABLE_PONNX_RULES, _ponnx_rule_names

    rules = _ponnx_rule_names()
    assert len(rules) == len(set(rules))
    for suite_fn in (
        standard_rule_names,
        unified_ported_rule_names,
        affine_fold_rule_names,
        idiom_structured_rule_names,
        multistream_zipper_rule_names,
        sdpa_head_rule_names,
    ):
        suite = suite_fn()
        assert suite
        for name in suite:
            if name in _UNMATERIALIZABLE_PONNX_RULES:
                assert name not in rules
            else:
                assert name in rules


def test_export_ponnx_accepts_layernorm_subclass() -> None:
    class LayerNorm(nn.LayerNorm):
        pass

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = LayerNorm(8)
            self.proj = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.norm(x))

    mod = _Model().eval()
    ponnx_model, report = export_ponnx(mod, torch.randn(2, 8), max_k=2)
    assert report.validation_report is not None and report.validation_report.valid
    assert len(ponnx_model.graph.node) >= 1


def test_export_ponnx_lifts_conv_bn_and_folds_weight_recipe() -> None:
    import numpy as np
    import onnxruntime as ort
    from markat.ponnx import materialize_onnx
    from markat.ponnx.schema import CHOICE_SITE_OP

    class _ConvBNRelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.bn = nn.BatchNorm2d(8)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.bn(self.conv(x)))

    torch.manual_seed(0)
    mod = _ConvBNRelu().eval()
    x = torch.randn(1, 3, 16, 16)
    pm, rep = export_ponnx(mod, x, max_k=4)
    assert rep.validation_report is not None and rep.validation_report.valid
    assert rep.choice_site_count == 1
    assert rep.total_candidates >= 2
    assert rep.weight_recipe_count >= 1

    gids = [
        next(a.s.decode() for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == CHOICE_SITE_OP
    ]
    m0, _ = materialize_onnx(pm, {g: 0 for g in gids})
    m1, _ = materialize_onnx(pm, {g: 1 for g in gids})
    assert [n.op_type for n in m0.graph.node] == ["Conv", "BatchNormalization", "Relu"]
    assert [n.op_type for n in m1.graph.node] == ["Conv", "Relu"]

    in_name = m0.graph.input[0].name
    s0 = ort.InferenceSession(m0.SerializeToString(), providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(m1.SerializeToString(), providers=["CPUExecutionProvider"])
    y0 = s0.run(None, {in_name: x.numpy()})[0]
    y1 = s1.run(None, {in_name: x.numpy()})[0]
    assert float(np.max(np.abs(y0 - y1))) < 1e-5


def test_materialize_weight_recipe_binary_arithmetic() -> None:
    from markat.ponnx.materializer import _materialize_winning_recipes
    from markat.ponnx.schema import WeightRecipe, WeightRecipeTable, attach_weight_recipes
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np

    a = np.array([6.0, 4.0], dtype=np.float32)
    b = np.array([2.0, 2.0], dtype=np.float32)
    graph = helper.make_graph(
        [],
        "arith_test",
        [],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2])],
        initializer=[
            numpy_helper.from_array(a, "a"),
            numpy_helper.from_array(b, "b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    table = WeightRecipeTable(
        recipes={
            "r_add": WeightRecipe(op="w_add", inputs=("a", "b")),
            "r_sub": WeightRecipe(op="w_sub", inputs=("a", "b")),
            "r_mul": WeightRecipe(op="w_mul", inputs=("a", "b")),
            "r_div": WeightRecipe(op="w_div", inputs=("a", "b")),
        }
    )
    attach_weight_recipes(model, table)
    _materialize_winning_recipes(
        model,
        {"r_add", "r_sub", "r_mul", "r_div"},
        table=table,
        base_weights={"a": torch.from_numpy(a), "b": torch.from_numpy(b)},
    )
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    assert np.allclose(inits["r_add"], np.array([8.0, 6.0], dtype=np.float32))
    assert np.allclose(inits["r_sub"], np.array([4.0, 2.0], dtype=np.float32))
    assert np.allclose(inits["r_mul"], np.array([12.0, 8.0], dtype=np.float32))
    assert np.allclose(inits["r_div"], np.array([3.0, 2.0], dtype=np.float32))


def test_export_ponnx_whole_site_fp16_stacks_with_bn_fold_and_elides_casts() -> None:
    import numpy as np
    import onnxruntime as ort
    from markat.ponnx import materialize_onnx
    from markat.ponnx.schema import CHOICE_SITE_OP

    class _TwoBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, 16, 3, padding=1)
            self.b1 = nn.BatchNorm2d(16)
            self.c2 = nn.Conv2d(16, 16, 3, padding=1)
            self.b2 = nn.BatchNorm2d(16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))))

    torch.manual_seed(0)
    mod = _TwoBlock().eval()
    x = torch.randn(1, 3, 16, 16)
    pm, rep = export_ponnx(
        mod, x, max_k=4, enable_precision_choices=True, precision_choices=("fp16",)
    )
    assert rep.validation_report is not None and rep.validation_report.valid
    assert rep.choice_site_count == 2
    assert rep.total_candidates == 8

    last_choices: dict[str, int] = {}
    base_choices: dict[str, int] = {}
    for n in pm.graph.node:
        if n.op_type == CHOICE_SITE_OP:
            g = next(a.s.decode() for a in n.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in n.attribute if a.name == "candidates")
            base_choices[g] = 0
            last_choices[g] = len(cands) - 1

    m0, _ = materialize_onnx(pm, base_choices)
    m_opt, _ = materialize_onnx(pm, last_choices)
    assert [n.op_type for n in m0.graph.node] == [
        "Conv", "BatchNormalization", "Relu", "Conv", "BatchNormalization", "Relu"
    ]
    assert [n.op_type for n in m_opt.graph.node] == [
        "Cast", "Conv", "Relu", "Conv", "Relu", "Cast"
    ]

    in_name = m0.graph.input[0].name
    y0 = ort.InferenceSession(m0.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    y1 = ort.InferenceSession(m_opt.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {in_name: x.numpy()}
    )[0]
    assert float(np.max(np.abs(y0 - y1))) < 5e-3


def test_materialize_candidate_fx_slice_non_prunable_guard_zero() -> None:
    """E-graph ``slice`` attrs are ``(axis, start, end, guard)`` where guard=0 is NOT step=0."""
    from types import SimpleNamespace
    import torch.fx as fx
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.extract import Island, ParetoCandidate, _Node
    from markat.ponnx.exporter import _materialize_candidate_fx

    g = fx.Graph()
    x_ph = g.placeholder("x")
    x_ph.meta["tensor_meta"] = SimpleNamespace(shape=(2, 6), dtype=torch.float32)

    class _FakeEg:
        def __init__(self) -> None:
            self.classes = [
                SimpleNamespace(meta=ClassMeta(shape=(2, 6), dtype=torch.float32)),
                SimpleNamespace(meta=ClassMeta(shape=(2, 2), dtype=torch.float32)),
            ]

    island = Island(
        class_ids=(0, 1),
        nodes=(
            _Node(owner=0, cost=0.0, refs=(), children=(), enode=ENode("leaf", (), ("x",))),
            _Node(owner=1, cost=0.0, refs=(0,), children=(0,), enode=ENode("slice", (0,), (1, 1, 3, 0))),
        ),
        nodes_of=((0,), (1,)),
        roots=(1,),
        shared=False,
    )
    cand = ParetoCandidate(selection=(0, 1), cost_vec=(0.0, 0.0, 0.0, 0.0, 0.0), exact=True, expansions=0)
    sub_gm, w_names, _, _ = _materialize_candidate_fx(
        cand, island, _FakeEg(), [x_ph], 1, {}, {}, "slice_g", 1
    )
    assert w_names == []
    narrow_nodes = [n for n in sub_gm.graph.nodes if n.op == "call_function" and n.target is torch.narrow]
    assert len(narrow_nodes) == 1
    x = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    torch.testing.assert_close(sub_gm(x), x[:, 1:3])




