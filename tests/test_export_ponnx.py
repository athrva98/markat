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
