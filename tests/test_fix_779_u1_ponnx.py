# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Issue #779 U1 (ponnx & e-graph fixes U1-F-001..U1-F-021)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import math
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig
from markat.egraph import _rs_bridge
from markat.egraph.choice_partitioner import _structural_choice_group_id
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator, propagate_weight_meta
from markat.egraph.pass_runner import _coalesce_contiguous_narrows_to_split, _saturate_egraph_island
from markat.ponnx import corpus_audit
from markat.ponnx.exporter import (
    _build_whole_site_int8_dynamic_candidate,
    _build_whole_site_int8_static_qdq_candidate,
    _build_whole_site_precision_candidate,
    _export_subgraph_to_onnx,
    _site_structural_key,
    export_ponnx,
)
from markat.ponnx.external_data import (
    DiskBackedWorkspace,
    ExternalWeightStore,
    make_external_tensor_proto,
    model_has_external_tensors,
    model_total_weight_bytes,
    parse_external_data_info,
    tensor_proto_to_torch,
    write_model_external_streaming,
)
from markat.ponnx.materializer import (
    PonnXLockfile,
    _make_cast_initializer,
    _resolve_graph_choices,
    estimate_proto_bytes,
    materialize_onnx,
)
from markat.ponnx.onnx_importer import import_onnx_to_ponnx
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WeightRecipe,
    WeightRecipeTable,
    make_choice_site_node,
    validate_ponnx,
)
from markat.ponnx.verifier import _compute_output_fidelity, _compute_structural_hash, verify_ponnx


def test_u1_f001_site_structural_key_distinguishes_nested_act_list_attr_and_buffer() -> None:
    class _BNAct(nn.Module):
        def __init__(self, act: nn.Module, pad_list: list[int]) -> None:
            super().__init__()
            self.act = act
            self.pad_list = pad_list

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(x)

    def _make_gm(act: nn.Module, pad_list: list[int], buf_val: float) -> tuple[fx.GraphModule, SimpleNamespace, list[fx.Node]]:
        mod = nn.Module()
        mod.blk = _BNAct(act, pad_list)
        mod.register_buffer("scale_buf", torch.full((4,), buf_val))
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["markat_shape"] = (1, 4)
        x.meta["markat_dtype"] = torch.float32
        b = g.get_attr("scale_buf")
        y = g.call_module("blk", (x,))
        z = g.call_function(torch.add, (y, b))
        g.output(z)
        gm = fx.GraphModule(mod, g)
        site = SimpleNamespace(nodes=(b, y, z), output_names=(z.name,))
        return gm, site, [x]

    gm_relu, s_relu, in_relu = _make_gm(nn.ReLU(), [1, 2], 1.0)
    gm_silu, s_silu, in_silu = _make_gm(nn.SiLU(), [1, 2], 1.0)
    gm_list, s_list, in_list = _make_gm(nn.ReLU(), [2, 3], 1.0)
    gm_buf, s_buf, in_buf = _make_gm(nn.ReLU(), [1, 2], 5.0)

    k_relu = _site_structural_key(gm_relu, s_relu, in_relu, (), {})
    k_silu = _site_structural_key(gm_silu, s_silu, in_silu, (), {})
    k_list = _site_structural_key(gm_list, s_list, in_list, (), {})
    k_buf = _site_structural_key(gm_buf, s_buf, in_buf, (), {})

    assert len({k_relu, k_silu, k_list, k_buf}) == 4


def test_u1_f002_structural_choice_group_id_distinguishes_hyperparams_and_weight_shapes_and_dtypes() -> None:
    def _build_conv(
        stride: int,
        out_ch: int,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[tuple[fx.Node, ...], tuple[fx.Node, ...], tuple[fx.Node, ...], dict[fx.Node, str | None], dict[str, nn.Module]]:
        mod = nn.Module()
        mod.conv = nn.Conv2d(4, out_ch, 3, stride=stride, padding=1).to(dtype=dtype)
        g = fx.Graph()
        x = g.placeholder("x")
        c = g.call_module("conv", (x,))
        g.output(c)
        gm = fx.GraphModule(mod, g)
        return (c,), (x,), (c,), {c: "conv2d"}, dict(gm.named_modules())

    n1, i1, o1, op1, m1 = _build_conv(1, 4, torch.float32)
    n2, i2, o2, op2, m2 = _build_conv(2, 4, torch.float32)
    n3, i3, o3, op3, m3 = _build_conv(1, 8, torch.float32)
    n4, i4, o4, op4, m4 = _build_conv(1, 4, torch.float16)

    g1 = _structural_choice_group_id(n1, i1, o1, op1, modules=m1)
    g2 = _structural_choice_group_id(n2, i2, o2, op2, modules=m2)
    g3 = _structural_choice_group_id(n3, i3, o3, op3, modules=m3)
    g4 = _structural_choice_group_id(n4, i4, o4, op4, modules=m4)
    assert len({g1, g2, g3, g4}) == 4


def test_u1_f003_convtranspose_smoothquant_static_qdq_and_axis() -> None:
    torch.manual_seed(0)
    w = torch.randn(4, 3, 2, 2, dtype=torch.float32) * 0.2
    g = helper.make_graph(
        [helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct0")],
        "ct_sq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 5, 5])],
    )
    sample = np.random.default_rng(0).standard_normal((1, 4, 4, 4)).astype(np.float32) * 0.1
    sample[:, 0, :, :] *= 20.0
    rt: dict[str, WeightRecipe] = {}
    sr: dict[str, WeightRecipe] = {}
    extra_outer: dict[str, torch.Tensor] = {}
    cand = _build_whole_site_int8_static_qdq_candidate(
        g,
        base_weights={"w": w},
        recipe_table=rt,
        site_recipes=sr,
        site_id="ct",
        cand_idx=1,
        act_input_names=("x",),
        act_ranges={"x": (float(sample.min()), float(sample.max()))},
        act_samples={"x": [sample]},
        extra_outer_weights=extra_outer,
    )
    assert cand is not None
    scale_recipes = [r for r in sr.values() if r.op == "w_scale"]
    assert scale_recipes and scale_recipes[0].params.get("axis") == 0
    inv_s_tensors = [v for k, v in extra_outer.items() if k.endswith("_sq_inv_s")]
    assert len(inv_s_tensors) == 1
    assert tuple(inv_s_tensors[0].shape) == (1, 4, 1, 1)
    # Candidate GraphProto must carry zero full weight blobs (U1-F-006).
    assert not list(cand.initializer)

    # Materialize candidate with recipes & extra_outer_weights and run ORT.
    from markat.ponnx.schema import attach_weight_recipes

    outer_weights = {"w": w, **extra_outer}
    outer_inits = [
        numpy_helper.from_array(np.ascontiguousarray(t.detach().cpu().numpy()), name=k)
        for k, t in outer_weights.items()
    ]
    site_node = make_choice_site_node("ct", "cg_ct", [cand], [{}], ["x"], ["y"])
    pm = helper.make_model(
        helper.make_graph(
            [site_node],
            "ct_sq_m",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 5, 5])],
            initializer=outer_inits,
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    attach_weight_recipes(pm, WeightRecipeTable(recipes=rt))
    mat_m, _ = materialize_onnx(pm, {"cg_ct": 0}, check_model=True, validate_input=False)
    sess = ort.InferenceSession(mat_m.SerializeToString(), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"x": sample})[0]
    assert out.shape == (1, 3, 5, 5)
    assert np.isfinite(out).all()


def test_u1_f004_and_f005_fp16_cast_guards_and_overflow_protection() -> None:
    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["mask"], value=numpy_helper.from_array(np.array([-1e9], dtype=np.float32), "mask")),
            helper.make_node("Cast", ["idx"], ["idx_f"], name="cast_idx", to=TensorProto.FLOAT),
            helper.make_node("Add", ["x", "mask"], ["masked"], name="add_mask"),
            helper.make_node("Add", ["masked", "idx_f"], ["y"], name="add_idx"),
        ],
        "fp16_guard",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [1, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    # Include a compute op so FP16 builder triggers.
    g_full = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"], name="mm0"),
            *g.node[0:2],
            helper.make_node("Add", ["mm", "mask"], ["masked"], name="add_mask"),
            helper.make_node("Add", ["masked", "idx_f"], ["y"], name="add_idx"),
        ],
        "fp16_guard_full",
        list(g.input),
        list(g.output),
    )
    rt: dict[str, WeightRecipe] = {}
    sr: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_precision_candidate(
        g_full,
        precision="fp16",
        base_weights={"w": torch.eye(4, dtype=torch.float32)},
        recipe_table=rt,
        site_recipes=sr,
        site_id="s0",
        cand_idx=1,
        act_input_names=("x", "idx"),
        weight_names_set={"w"},
    )
    assert cand is not None
    # Cast from INT64 must remain FLOAT32 (never rewritten to FP16).
    cast_idx_nodes = [n for n in cand.node if "cast_idx" in n.name]
    assert len(cast_idx_nodes) == 1
    assert cast_idx_nodes[0].attribute[0].i == TensorProto.FLOAT
    # Overflowing -1e9 mask constant must stay FLOAT32, never -inf FP16.
    mask_const = next(n for n in cand.node if n.op_type == "Constant")
    assert mask_const.attribute[0].t.data_type == TensorProto.FLOAT
    np.testing.assert_allclose(numpy_helper.to_array(mask_const.attribute[0].t), np.array([-1e9], dtype=np.float32))

    # Executed candidate must pass full ONNX type-check AND execute on ORT CPU EP.
    cand_model = helper.make_model(
        helper.make_graph(
            list(cand.node),
            cand.name,
            list(cand.input),
            list(cand.output),
            initializer=[
                numpy_helper.from_array(np.eye(4, dtype=np.float32), "w"),
                numpy_helper.from_array(np.eye(4, dtype=np.float16), "__ponnx_w_s0_c1_fp16_0"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(cand_model, full_check=True)
    sess = ort.InferenceSession(cand_model.SerializeToString(), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {
            "x": np.ones((1, 4), dtype=np.float32),
            "idx": np.arange(4, dtype=np.int64).reshape(1, 4),
        },
    )[0]
    assert ort_out.shape == (1, 4)

    # _make_cast_initializer rejects finite-to-infinite FP16 overflow.
    big_init = numpy_helper.from_array(np.array([1e9], dtype=np.float32), "big")
    with pytest.raises(ValueError, match="overflow"):
        _make_cast_initializer(big_init, "big_fp16", "fp16", TensorProto.FLOAT16)


def test_u1_f006_smoothquant_uses_recipes_inline_and_external(tmp_path: Path) -> None:
    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(16, 16, bias=False)).eval()
    x = torch.randn(2, 16) * 0.1
    x[:, 0] = 25.0
    ext_path = tmp_path / "sq.ponnx.data"
    out_path = tmp_path / "sq.ponnx"
    pm, rep = export_ponnx(
        mod,
        (x,),
        precision_choices=("int8_dynamic",),
        enable_precision_choices=True,
        calibration_data=[(x,)],
        output_path=out_path,
        external_data_path=ext_path,
    )
    assert rep.validation_report is not None and rep.validation_report.valid
    assert out_path.is_file() and ext_path.is_file()
    for node in pm.graph.node:
        if node.domain == PONNX_DOMAIN:
            for attr in node.attribute:
                if attr.name == "candidates":
                    for cand in attr.graphs:
                        for init in cand.initializer:
                            assert len(init.raw_data) < 256


def test_u1_f007_export_subgraph_dynamo_fallback_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tiny(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    orig_export = torch.onnx.export

    def _boom(*args, **kwargs):
        if kwargs.get("dynamo") is True:
            raise RuntimeError("simulated dynamo failure")
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", _boom)
    gm = fx.symbolic_trace(_Tiny())
    with pytest.warns(RuntimeWarning, match="falling back to legacy TorchScript exporter"):
        g = _export_subgraph_to_onnx(gm, (), (torch.randn(1, 4),), (), 17, "fb_test")
    assert g.node


def test_u1_f009_external_data_mismatched_dir_rejected(tmp_path: Path) -> None:
    mod = nn.Linear(4, 4, bias=False).eval()
    out_dir = tmp_path / "out"
    other_dir = tmp_path / "other"
    out_dir.mkdir()
    other_dir.mkdir()
    with pytest.raises(ValueError, match="must reside under output_path directory"):
        export_ponnx(
            mod,
            (torch.randn(1, 4),),
            output_path=out_dir / "model.ponnx",
            external_data_path=other_dir / "model.ponnx.data",
            enable_precision_choices=False,
        )


def test_u1_f010_and_f011_passthrough_and_missing_derived_store(tmp_path: Path) -> None:
    # Pass-through candidate where cand.input[0].name == cand.output[0].name ("t")
    # must not corrupt inner node inputs.
    cand_pt = helper.make_graph(
        [helper.make_node("Add", ["t", "c"], ["mid"], name="a0"), helper.make_node("Relu", ["mid"], ["t"], name="r0")],
        "cand_pt",
        [
            helper.make_tensor_value_info("t", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 4]),
        ],
        [helper.make_tensor_value_info("t", TensorProto.FLOAT, [1, 4])],
    )
    site = make_choice_site_node("s0", "g0", [cand_pt, cand_pt], [{}, {}], ["ext_in", "ext_c"], ["ext_out"])
    g = helper.make_graph(
        [site],
        "pt_graph",
        [
            helper.make_tensor_value_info("ext_in", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("ext_c", TensorProto.FLOAT, [1, 4]),
        ],
        [helper.make_tensor_value_info("ext_out", TensorProto.FLOAT, [1, 4])],
    )
    res_sites: dict[str, int] = {}
    res_groups: dict[str, int] = {}
    _resolve_graph_choices(g, PonnXLockfile(choices={"g0": 0}, site_overrides={"s0": 1}), res_sites, res_groups)
    add_node = next(n for n in g.node if n.op_type == "Add")
    relu_node = next(n for n in g.node if n.op_type == "Relu")
    assert list(add_node.input) == ["ext_in", "ext_c"]
    assert list(relu_node.output) == ["ext_out"]
    # site_overrides must not silently overwrite resolved_groups (U1-F-021).
    assert res_sites["s0"] == 1
    assert res_groups["g0"] == 0

    # keep_external_data=True without derived_weight_store raises clearly when recipes are needed.
    ext_w = tmp_path / "w.data"
    raw = np.ones((4, 4), dtype=np.float32).tobytes()
    ext_w.write_bytes(raw)
    ext_tp = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[4, 4], data_location=TensorProto.EXTERNAL)
    for k, v in (("location", "w.data"), ("offset", "0"), ("length", str(len(raw)))):
        e = ext_tp.external_data.add()
        e.key, e.value = k, v
    cand_r = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w_h"], ["y"])],
        "cand_r",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model_r = helper.make_model(
        helper.make_graph(
            [make_choice_site_node("s0", "g0", [cand_r, cand_r], [{}, {}], ["x"], ["y"])],
            "ext_r",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[ext_tp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    from markat.ponnx.schema import attach_weight_recipes

    attach_weight_recipes(
        model_r,
        WeightRecipeTable(recipes={"w_h": WeightRecipe(op="w_cast_fp16", inputs=("w",))}),
    )
    with pytest.raises(ValueError, match="derived_weight_store"):
        materialize_onnx(
            model_r,
            {"g0": 0},
            base_dir=tmp_path,
            keep_external_data=True,
            derived_weight_store=None,
            validate_input=False,
        )


def test_u1_f014_external_data_security_sparse_bf16_and_offset(tmp_path: Path) -> None:
    # Drive-relative Windows path rejected.
    bad_tp = TensorProto(name="bad_w", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    e = bad_tp.external_data.add()
    e.key, e.value = "location", "C:relative.data"
    with pytest.raises(ValueError, match="unsafe location"):
        parse_external_data_info(bad_tp)

    # Non-integer offset error includes tensor name.
    bad_off = TensorProto(name="named_offset_err", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    e1 = bad_off.external_data.add()
    e1.key, e1.value = "location", "a.data"
    e2 = bad_off.external_data.add()
    e2.key, e2.value = "offset", "notanint"
    with pytest.raises(ValueError, match="named_offset_err"):
        parse_external_data_info(bad_off)

    # BF16 without raw_data decodes safely via int32_data uint16 view.
    bf_vals = torch.tensor([1.0, -2.5], dtype=torch.bfloat16)
    bf_tp = TensorProto(name="bf", data_type=TensorProto.BFLOAT16, dims=[2])
    bf_tp.int32_data.extend(int(v) for v in bf_vals.view(torch.uint16).tolist())
    decoded = tensor_proto_to_torch(bf_tp)
    assert decoded.dtype == torch.bfloat16
    assert torch.equal(decoded, bf_vals)

    # Sparse initializer external detection & byte estimation.
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(bad_tp)
    sp.values.external_data[0].value = "sp.data"
    g_sp = helper.make_graph([], "sp_g", [], [])
    g_sp.sparse_initializer.append(sp)
    m_sp = helper.make_model(g_sp, opset_imports=[helper.make_opsetid("", 17)])
    assert model_has_external_tensors(m_sp) is True
    assert model_total_weight_bytes(m_sp, base_dir=tmp_path) == 0

    # Offset resync warning when derived file size changes externally.
    drv = tmp_path / "drv.data"
    drv.write_bytes(b"1234")
    store = ExternalWeightStore(helper.make_graph([], "g", [], []), base_dir=tmp_path, derived_path=drv)
    drv.write_bytes(b"12345678")
    with pytest.warns(RuntimeWarning, match="offset mismatch"):
        store.store_derived("d0", torch.tensor([1.0], dtype=torch.float32))

    # Cleanup OSError surfaces via RuntimeWarning.
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        bad_file = ws.work_dir / "locked_dir"
        bad_file.mkdir()
        ws._owned_files.append(bad_file)
        with pytest.warns(RuntimeWarning, match="Failed to remove temporary workspace file"):
            ws.close()

    # Streaming export rewrites nested subgraph/Constant external tensors cleanly.
    src_data = tmp_path / "c.data"
    c_arr = np.array([3.0, 4.0], dtype=np.float32)
    src_data.write_bytes(c_arr.tobytes())
    c_tp = TensorProto(name="c", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    for k, v in (("location", "c.data"), ("offset", "0"), ("length", str(c_arr.nbytes))):
        en = c_tp.external_data.add()
        en.key, en.value = k, v
    const_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Constant", [], ["y"], value=c_tp)],
            "const_ext",
            [],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    out_m_path = tmp_path / "streamed" / "m.onnx"
    write_model_external_streaming(const_m, out_m_path, source_dir=tmp_path)
    loaded = onnx.load(str(out_m_path), load_external_data=True)
    np.testing.assert_allclose(numpy_helper.to_array(loaded.graph.node[0].attribute[0].t), c_arr)


def test_u1_f015_verifier_hash_int_exact_and_group_mismatch() -> None:
    # Integer output comparison is exact (no float32 truncation).
    a = np.array([16777216], dtype=np.int64)
    b = np.array([16777217], dtype=np.int64)
    metrics, err = _compute_output_fidelity([a], [b])
    assert err != "" and metrics.sqnr_db == float("-inf")

    # Structural hash distinguishes recipe params and op attributes.
    def _make_m(axis: int) -> onnx.ModelProto:
        cand = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "c",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )
        m = helper.make_model(
            helper.make_graph(
                [make_choice_site_node("s0", "g0", [cand, cand], [{}, {}], ["x"], ["y"])],
                "m",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
                initializer=[numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w")],
            ),
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
            ir_version=10,
        )
        from markat.ponnx.schema import attach_weight_recipes

        attach_weight_recipes(
            m,
            WeightRecipeTable(recipes={"w_cat_r": WeightRecipe(op="w_cat", inputs=("w", "w"), params={"axis": axis})}),
        )
        return m

    assert _compute_structural_hash(_make_m(0)) != _compute_structural_hash(_make_m(1))

    # Mismatched candidate counts within same group fail verify_ponnx cleanly.
    cand = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "c",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    bad_m = helper.make_model(
        helper.make_graph(
            [
                make_choice_site_node("s0", "dup", [cand, cand], [{}, {}], ["x"], ["mid"]),
                make_choice_site_node("s1", "dup", [cand, cand, cand], [{}, {}, {}], ["mid"], ["y"]),
            ],
            "bad_group",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
        ir_version=10,
    )
    rep = verify_ponnx(bad_m)
    assert rep.passed is False and "mismatched candidate counts" in rep.reason


def test_u1_f016_onnx_importer_preserves_metadata_and_subgraph_captures() -> None:
    then_g = helper.make_graph(
        [helper.make_node("Add", ["x", "outer_cap"], ["t_out"])],
        "then_g",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.FLOAT, [1, 4])],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["e_out"])],
        "else_g",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.FLOAT, [1, 4])],
    )
    src = helper.make_model(
        helper.make_graph(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g)],
            "if_m",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
                helper.make_tensor_value_info("outer_cap", TensorProto.FLOAT, [1, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            value_info=[helper.make_tensor_value_info("outer_cap", TensorProto.FLOAT, [1, 4])],
            doc_string="graph-doc",
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
        doc_string="model-doc",
    )
    p = src.metadata_props.add()
    p.key, p.value = "origin", "test"
    pm, rep = import_onnx_to_ponnx(src, precision_choices=("fp16",))
    assert rep is not None and rep.valid
    assert pm.doc_string == "model-doc"
    assert pm.graph.doc_string == "graph-doc"
    assert any(prop.key == "origin" and prop.value == "test" for prop in pm.metadata_props)
    assert any(vi.name == "outer_cap" for vi in pm.graph.value_info)


def test_u1_f017_corpus_audit_inf_bypass_closed() -> None:
    class _InfModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * float("inf")

    g = helper.make_graph(
        [helper.make_node("Mul", ["x", "inf_c"], ["y"])],
        "inf_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[numpy_helper.from_array(np.array([float("inf")], dtype=np.float32), "inf_c")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    ok, _, _, _, err = corpus_audit._evaluate_ort_parity(
        _InfModel(), m, (torch.ones(1, 2),), atol=1e-3, rtol=1e-3, min_sqnr_db=20.0, min_cosine=0.99
    )
    assert ok is False and err is not None and "Non-finite" in err


def test_u1_f018_schema_exact_arities_and_required_rank() -> None:
    with pytest.raises(ValueError, match="exactly 2"):
        WeightRecipe(op="w_scale", inputs=("w",))
    with pytest.raises(ValueError, match="exactly 2"):
        WeightRecipe(op="w_bias_shift", inputs=("b",))
    with pytest.raises(ValueError, match="exactly 3"):
        WeightRecipe(op="w_fold_bn", inputs=("w", "g"))
    with pytest.raises(ValueError, match="params\\['rank'\\]"):
        WeightRecipe(op="w_svd_u", inputs=("w",))
    with pytest.raises(ValueError, match="params\\['rank'\\]"):
        WeightRecipe(op="w_svd_v", inputs=("w",))


def test_u1_f019_lazy_weights_negative_axis_and_selection_cache() -> None:
    w = torch.randn(2, 3, 2, 2)
    gamma = torch.randn(2)
    var = torch.rand(2) + 0.5
    ev = WeightRecipeEvaluator({"w": w, "g": gamma, "v": var})
    out = ev.evaluate_node(
        ENode("w_fold_bn", (0, 1, 2), (1e-5, -4)),
        lambda cid: {0: w, 1: gamma, 2: var}[cid],
    )
    expected = w * (gamma * torch.rsqrt(var + 1e-5)).view(2, 1, 1, 1)
    torch.testing.assert_close(out, expected)

    meta = propagate_weight_meta(
        ENode("w_fold_bn", (0, 1, 2), (1e-5, -4)),
        (
            ClassMeta(shape=(2, 3, 2, 2), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(2,), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(2,), dtype=torch.float32, is_const=True),
        ),
    )
    assert meta.conflict is None and meta.shape == (2, 3, 2, 2)


def test_u1_f020_rs_bridge_and_stratified_budgets() -> None:
    class _BadTierRS:
        class RustEGraph:
            @staticmethod
            def classify_rule_tier(name: str) -> str:
                return "tier99"

    with pytest.raises(ValueError, match="invalid rule tier"):
        _rs_bridge.classify_rule_tier("x", backend=_BadTierRS)

    class _NoThreadsRS:
        pass

    with pytest.raises(RuntimeError, match="default_num_threads"):
        _rs_bridge.default_egraph_threads(backend=_NoThreadsRS)

    recorded: dict[str, int] = {}

    class _FakeEG:
        def saturate_stratified(self, rules, **kwargs):
            recorded.update(kwargs)
            return []

    cfg = AlgebraicConfig(unified_egraph_mode=True, egraph_max_iterations=4, egraph_node_limit=100)
    _saturate_egraph_island(_FakeEG(), [], cfg)
    assert recorded["tier1_node_limit"] < recorded["tier2_node_limit"]
    assert recorded["tier2_node_limit"] == 100

    class _PropEG:
        def __init__(self, n: int) -> None:
            self._n = n

        @property
        def num_nodes(self) -> int:
            return self._n

        def saturate_stratified(self, rules, **kwargs):
            recorded.update(kwargs)
            return []

    _saturate_egraph_island(_PropEG(80), [], cfg)
    assert recorded["tier1_node_limit"] == 90
    assert recorded["tier2_node_limit"] == 100
    _saturate_egraph_island(_PropEG(100), [], cfg)
    assert recorded["tier1_node_limit"] == 100
    assert recorded["tier2_node_limit"] == 100


def test_u1_f021_coalesce_narrows_populates_split_meta() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["markat_shape"] = (2, 8)
    x.meta["markat_dtype"] = torch.float32
    n0 = g.call_function(torch.narrow, (x, 1, 0, 3))
    n1 = g.call_function(torch.narrow, (x, 1, 3, 5))
    n0.meta["val"] = torch.zeros(2, 3)
    n1.meta["val"] = torch.zeros(2, 5)
    g.output((n0, n1))
    gm = fx.GraphModule(nn.Module(), g)
    assert _coalesce_contiguous_narrows_to_split(gm) == 1
    split_node = next(n for n in gm.graph.nodes if n.target is torch.split)
    assert split_node.meta["markat_shape"] == ((2, 3), (2, 5))
    assert split_node.meta["markat_dtype"] == torch.float32
    assert isinstance(split_node.meta["val"], tuple) and len(split_node.meta["val"]) == 2
    getitem_nodes = [n for n in gm.graph.nodes if n.op == "call_function" and n.args and n.args[0] is split_node]
    assert [gn.meta["markat_shape"] for gn in getitem_nodes] == [(2, 3), (2, 5)]
    assert all(gn.meta["markat_dtype"] == torch.float32 for gn in getitem_nodes)


def test_r2_f001_int_producing_ops_preserve_fp32_cast() -> None:
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("ArgMax", ["mm"], ["idx"], axis=1),
            helper.make_node("Cast", ["idx"], ["idx_f"], name="argmax_cast", to=TensorProto.FLOAT),
            helper.make_node("TopK", ["mm", "k"], ["tk_v", "tk_i"]),
            helper.make_node("Cast", ["tk_i"], ["tk_f"], name="topk_cast", to=TensorProto.FLOAT),
            helper.make_node("Add", ["idx_f", "tk_f"], ["y"]),
        ],
        "int_ops_fp16",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        initializer=[numpy_helper.from_array(np.array([1], dtype=np.int64), "k")],
    )
    cand = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={"w": torch.eye(4, dtype=torch.float32)},
        recipe_table={},
        site_recipes={},
        site_id="s1",
        cand_idx=1,
        act_input_names=("x",),
        weight_names_set={"w", "k"},
    )
    assert cand is not None
    for tag in ("argmax_cast", "topk_cast"):
        cnode = next(n for n in cand.node if tag in n.name)
        assert cnode.attribute[0].i == TensorProto.FLOAT
    m = helper.make_model(
        helper.make_graph(
            list(cand.node),
            cand.name,
            list(cand.input),
            list(cand.output),
            initializer=[
                numpy_helper.from_array(np.array([1], dtype=np.int64), "k"),
                numpy_helper.from_array(np.eye(4, dtype=np.float16), "__ponnx_w_s1_c1_fp16_0"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(m, full_check=True)
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    res = sess.run(None, {"x": np.array([[0.1, 0.9, 0.2, 0.3]], dtype=np.float32)})[0]
    assert res.shape == (1, 1)


def test_r2_f002_import_onnx_external_data_writes_to_output_dir(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    w = np.arange(16, dtype=np.float32).reshape(4, 4)
    w_file = src_dir / "weights.data"
    w_file.write_bytes(w.tobytes())
    w_tp = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[4, 4], data_location=TensorProto.EXTERNAL)
    for k, v in (("location", "weights.data"), ("offset", "0"), ("length", str(w.nbytes))):
        e = w_tp.external_data.add()
        e.key, e.value = k, v
    src_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "ext_imp",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[w_tp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    src_path = src_dir / "model.onnx"
    onnx.save_model(src_m, str(src_path))
    out_path = out_dir / "imported.ponnx"
    pm, rep = import_onnx_to_ponnx(src_path, output_path=out_path, validate=True)
    assert rep is not None and rep.valid
    assert out_path.is_file()
    assert (out_dir / "imported.ponnx.data").is_file()
    assert pm.graph.initializer[0].data_location == TensorProto.EXTERNAL


def test_r2_f003_and_f004_exact_int_bool_and_float64_precision() -> None:
    # Verifier float64 precision (no float32 truncation).
    ref64 = np.array([1.0 + 1e-10], dtype=np.float64)
    cand64 = np.array([1.0], dtype=np.float64)
    metrics, err = _compute_output_fidelity([ref64], [cand64])
    assert err == ""
    assert metrics.max_abs_error > 5e-11

    # Corpus audit rejects exact int64 mismatch above float32 precision.
    class _IntModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tensor([16777216], dtype=torch.int64)

    int_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Constant", [], ["y"], value=numpy_helper.from_array(np.array([16777217], dtype=np.int64), "y"))],
            "int_m",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.INT64, [1])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ok, _, _, _, msg = corpus_audit._evaluate_ort_parity(
        _IntModel(), int_m, (torch.zeros(1),), atol=1e-3, rtol=1e-3, min_sqnr_db=20.0, min_cosine=0.99
    )
    assert ok is False and msg is not None and "Exact mismatch" in msg


def test_r2_f005_and_f006_verifier_cross_dir_and_tensor_byte_hash(tmp_path: Path) -> None:
    def _make_inline_model(val: float) -> onnx.ModelProto:
        cand = helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "c",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        )
        return helper.make_model(
            helper.make_graph(
                [make_choice_site_node("s0", "g0", [cand], [{}], ["x"], ["y"])],
                "m",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                initializer=[numpy_helper.from_array(np.full((1, 2), val, dtype=np.float32), "w")],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
        )

    assert _compute_structural_hash(_make_inline_model(1.0)) != _compute_structural_hash(_make_inline_model(2.0))

    # Cross-directory external determinism check uses reference file's own parent.
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    w = np.ones((1, 2), dtype=np.float32)
    (d1 / "a.data").write_bytes(w.tobytes())
    (d2 / "b.data").write_bytes(w.tobytes())
    for d, fname in ((d1, "a"), (d2, "b")):
        tp = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[1, 2], data_location=TensorProto.EXTERNAL)
        for k, v in (("location", f"{fname}.data"), ("offset", "0"), ("length", str(w.nbytes))):
            e = tp.external_data.add()
            e.key, e.value = k, v
        cand = helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "c",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        )
        m = helper.make_model(
            helper.make_graph(
                [make_choice_site_node("s0", "g0", [cand, cand], [{}, {}], ["x"], ["y"])],
                "m",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                initializer=[tp],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
        )
        onnx.save_model(m, str(d / f"{fname}.ponnx"))
    rep = verify_ponnx(d1 / "a.ponnx", check_determinism_against=d2 / "b.ponnx")
    assert rep.passed is True


def test_r2_f007_f011_f012_f020_f023_f024_store_and_materializer_guards(tmp_path: Path) -> None:
    store = ExternalWeightStore(helper.make_graph([], "g", [], []), base_dir=tmp_path)
    with pytest.raises(ValueError, match="non-empty"):
        store.store_derived("", torch.ones(2))

    # F-024: ExternalWeightStore reuses persistent evaluator across w_svd_u / w_svd_v.
    w_svd = torch.randn(4, 3)
    store_svd = ExternalWeightStore(
        helper.make_graph([], "g", [], []),
        base_dir=tmp_path,
        base_weights={"w": w_svd},
    )
    tbl = WeightRecipeTable(
        recipes={
            "u": WeightRecipe(op="w_svd_u", inputs=("w",), params={"rank": 2}),
            "v": WeightRecipe(op="w_svd_v", inputs=("w",), params={"rank": 2}),
        }
    )
    u = store_svd.evaluate_recipe_tensor("u", tbl)
    v = store_svd.evaluate_recipe_tensor("v", tbl)
    assert len(store_svd._evaluator._svd_cache) == 1
    assert u.shape == (4, 2) and v.shape == (2, 3)

    # F-020: w_scale validates axis bounds and scale length.
    tbl_bad_axis = WeightRecipeTable(
        recipes={"bad": WeightRecipe(op="w_scale", inputs=("w", "s"), params={"axis": 5})}
    )
    tbl_bad_len = WeightRecipeTable(
        recipes={"bad": WeightRecipe(op="w_scale", inputs=("w", "s"), params={"axis": 0})}
    )
    store_sc = ExternalWeightStore(
        helper.make_graph([], "g", [], []),
        base_dir=tmp_path,
        base_weights={"w": torch.randn(4, 3), "s": torch.randn(2)},
    )
    with pytest.raises(ValueError, match="out of bounds"):
        store_sc.evaluate_recipe_tensor("bad", tbl_bad_axis)
    with pytest.raises(ValueError, match="does not match"):
        store_sc.evaluate_recipe_tensor("bad", tbl_bad_len)

    # F-011: conflicting keep_external_data=True, external_data=False rejected.
    tiny = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "tiny",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with pytest.raises(ValueError, match="conflicts with external_data=False"):
        materialize_onnx(tiny, {}, keep_external_data=True, external_data=False, validate_input=False)

    # F-012: traversal location rejected even when validate_input=False.
    bad_tp = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    e = bad_tp.external_data.add()
    e.key, e.value = "location", "../escape.data"
    bad_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "bad_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            initializer=[bad_tp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with pytest.raises(ValueError, match="unsafe location"):
        materialize_onnx(bad_m, {}, base_dir=tmp_path, validate_input=False, keep_external_data=False)

    # F-023: reject inline cast fallback when keep_external_data=True and weight_store=None.
    ok_file = tmp_path / "ok.data"
    ok_raw = np.ones((2,), dtype=np.float32).tobytes()
    ok_file.write_bytes(ok_raw)
    ok_tp = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[2], data_location=TensorProto.EXTERNAL)
    for k, v in (("location", "ok.data"), ("offset", "0"), ("length", str(len(ok_raw)))):
        en = ok_tp.external_data.add()
        en.key, en.value = k, v
    with pytest.raises(ValueError, match="derived_weight_store is None"):
        _make_cast_initializer(
            ok_tp,
            "w_fp16",
            "fp16",
            TensorProto.FLOAT16,
            base_dir=tmp_path,
            weight_store=None,
            keep_external_data=True,
        )


def test_r2_f009_f010_f021_f022_module_sig_sparse_and_importer(tmp_path: Path) -> None:
    # F-009: _module_config_sig distinguishes module buffer contents and parameter dtypes.
    class _WithBuf(nn.Module):
        def __init__(self, val: float, dtype: torch.dtype = torch.float32) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(2, dtype=dtype))
            self.register_buffer("b", torch.full((2,), val))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.p + self.b

    def _sig_for(val: float, dtype: torch.dtype = torch.float32):
        m = nn.Module()
        m.blk = _WithBuf(val, dtype)
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.call_module("blk", (x,))
        g.output(y)
        gm = fx.GraphModule(m, g)
        return _site_structural_key(gm, SimpleNamespace(nodes=(y,), output_names=(y.name,)), [x], (), {})

    assert len({_sig_for(1.0), _sig_for(2.0), _sig_for(1.0, torch.float16)}) == 3

    # F-021: model_has_external_tensors / model_total_weight_bytes / spill handle SPARSE_TENSOR & functions.
    big_vals = np.ones((512,), dtype=np.float32)
    big_idx = np.arange(512, dtype=np.int64)
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(numpy_helper.from_array(big_vals, "sv"))
    sp.indices.CopyFrom(numpy_helper.from_array(big_idx, "si"))
    sp.dims.extend([512])
    fn = helper.make_function(
        domain="custom.fn",
        fname="SpFn",
        inputs=["x"],
        outputs=["y"],
        nodes=[helper.make_node("Identity", ["x"], ["y"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    g_sp = helper.make_graph(
        [helper.make_node("Constant", [], ["c"], sparse_value=sp)],
        "sp_fn",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    m_sp = helper.make_model(
        g_sp,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.fn", 1)],
        functions=[fn],
    )
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        spilled = ws.spill_inline_model(m_sp)
        assert model_has_external_tensors(spilled) is True
        assert model_total_weight_bytes(spilled, base_dir=ws.work_dir) == big_vals.nbytes + big_idx.nbytes

    # F-022: _collect_subgraph_free_inputs treats sparse_initializer as local def.
    from markat.ponnx.onnx_importer import _collect_subgraph_free_inputs

    sub = helper.make_graph(
        [helper.make_node("Add", ["sv_local", "outer_x"], ["out"])],
        "sub",
        [],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2])],
    )
    sub_sp = onnx.SparseTensorProto()
    sub_sp.values.CopyFrom(numpy_helper.from_array(np.ones(2, dtype=np.float32), "sv_local"))
    sub_sp.indices.CopyFrom(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "si_local"))
    sub_sp.dims.extend([2])
    sub.sparse_initializer.append(sub_sp)
    free: list[str] = []
    _collect_subgraph_free_inputs(sub, free, set())
    assert free == ["outer_x"]


def test_r2_f014_lazy_weights_canonicalize_unhashable_attrs() -> None:
    class _Unweakrefable:
        __slots__ = ("classes",)

        def __init__(self) -> None:
            self.classes = {0: SimpleNamespace(nodes=[ENode("w_ref", (), ("w",))])}

        def find(self, cid: int) -> int:
            return cid

    ev = WeightRecipeEvaluator({"w": torch.tensor([1.0, 2.0])})
    eg = _Unweakrefable()
    sel = {0: ENode("w_ref", (), ("w",), )}
    out1 = ev.evaluate_egraph(eg, 0, selection=sel, cache_token=("v", 1))
    out2 = ev.evaluate_egraph(eg, 0, selection=sel, cache_token=("v", 1))
    assert out1 is out2
    assert ev._canonicalize_attr_value({"b": [1, 2], "a": {3}}) == ev._canonicalize_attr_value({"a": {3}, "b": [1, 2]})


def test_r2_u3r2_f002_export_ponnx_probe_inactive_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.backends.probe import EpProbeResult

    seen_opsets: list[int] = []

    def _inactive(ep_name: str, *, opset_version: int = 19, **_kw):
        seen_opsets.append(opset_version)
        return EpProbeResult(ep_name=ep_name, active=False, diagnostics=("missing runtime",))

    monkeypatch.setattr("markat.backends.probe.probe_ep_capabilities", _inactive)
    mod = nn.Linear(4, 4, bias=False).eval()
    with pytest.raises(RuntimeError, match="inactive"):
        export_ponnx(mod, (torch.randn(1, 4),), probe_ep=True, enable_precision_choices=True)
    assert len(seen_opsets) == 1 and seen_opsets[0] >= 1


def test_r3_f001_f002_f016_spill_no_copyfrom_missing_ext_and_shared_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.ponnx import external_data

    # F-016: module-level _INLINE_SPILL_MIN_BYTES shared across streaming and spill.
    assert external_data._INLINE_SPILL_MIN_BYTES == 1024
    small_t = numpy_helper.from_array(np.ones(16, dtype=np.float32), "small")
    large_t = numpy_helper.from_array(np.ones(512, dtype=np.float32), "large")
    assert external_data._should_spill_inline_tensor(small_t) is False
    assert external_data._should_spill_inline_tensor(large_t) is True

    # F-001: spill_inline_model constructs skeleton without copying full ModelProto.
    w_arr = np.arange(512, dtype=np.float32)
    init = numpy_helper.from_array(w_arr, "w")
    const_big = numpy_helper.from_array(np.ones(512, dtype=np.float32), "cb")
    const_small = numpy_helper.from_array(np.ones(4, dtype=np.float32), "cs")
    sp_vals = numpy_helper.from_array(np.ones(512, dtype=np.float32), "spv")
    sp_idx = numpy_helper.from_array(np.arange(512, dtype=np.int64), "spi")
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(sp_vals)
    sp.indices.CopyFrom(sp_idx)
    sp.dims.extend([512])
    fn = helper.make_function(
        "custom.fn",
        "AddBigConst",
        ["a"],
        ["b"],
        [helper.make_node("Constant", [], ["k"], value=const_big), helper.make_node("Add", ["a", "k"], ["b"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["cs_out"], value=const_small),
                helper.make_node("Add", ["x", "w"], ["t0"]),
                helper.make_node("Add", ["t0", "cs_out"], ["t1"]),
                helper.make_node("AddBigConst", ["t1"], ["y"], domain="custom.fn"),
            ],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [512])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [512])],
            initializer=[init],
            sparse_initializer=[sp],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.fn", 1)],
        functions=[fn],
    )
    orig_copy_from = onnx.ModelProto.CopyFrom

    def _forbid_model_copy(self: onnx.ModelProto, other: onnx.ModelProto) -> None:
        raise AssertionError("ModelProto.CopyFrom must not be called in spill_inline_model")

    monkeypatch.setattr(onnx.ModelProto, "CopyFrom", _forbid_model_copy)
    try:
        with DiskBackedWorkspace() as ws:
            skel = ws.spill_inline_model(m)
            assert skel.graph.initializer[0].data_location == TensorProto.EXTERNAL
            assert skel.graph.sparse_initializer[0].values.data_location == TensorProto.EXTERNAL
            assert skel.graph.node[0].attribute[0].t.data_location != TensorProto.EXTERNAL
            assert skel.functions[0].node[0].attribute[0].t.data_location == TensorProto.EXTERNAL
            # Verify data round-trips identically.
            np.testing.assert_array_equal(
                tensor_proto_to_torch(skel.graph.initializer[0], base_dir=ws.work_dir).numpy(),
                w_arr,
            )
    finally:
        monkeypatch.setattr(onnx.ModelProto, "CopyFrom", orig_copy_from)

    # F-002: missing external sidecar with source_dir=None raises FileNotFoundError.
    ext_tp = make_external_tensor_proto("ew", TensorProto.FLOAT, [4], "missing.data", 0, 16)
    ext_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "ew"], ["y"])],
            "ext_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[ext_tp],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with DiskBackedWorkspace(base_dir=None) as ws:
        with pytest.raises(FileNotFoundError, match="missing.data"):
            ws.spill_inline_model(ext_m)


def test_r3_f003_f004_f012_materializer_ext_sparse_functions_and_const_cast(tmp_path: Path) -> None:
    from markat.ponnx.materializer import _make_cast_value_tensor

    # F-004: estimate_proto_bytes counts sparse_initializer, SPARSE_TENSOR(S), and functions.
    big = np.ones(256, dtype=np.float32)
    idx = np.arange(256, dtype=np.int64)
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(numpy_helper.from_array(big, "spv"))
    sp.indices.CopyFrom(numpy_helper.from_array(idx, "spi"))
    sp.dims.extend([256])
    sp_attr = onnx.SparseTensorProto()
    sp_attr.values.CopyFrom(numpy_helper.from_array(big, "spa_v"))
    sp_attr.indices.CopyFrom(numpy_helper.from_array(idx, "spa_i"))
    sp_attr.dims.extend([256])
    fn_const = numpy_helper.from_array(big, "fn_c")
    fn = helper.make_function(
        "custom.fn",
        "Fn",
        ["x"],
        ["y"],
        [helper.make_node("Constant", [], ["k"], value=fn_const), helper.make_node("Add", ["x", "k"], ["y"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m_est = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Dummy",
                    ["x"],
                    ["t"],
                    domain="custom.fn",
                    sparse_value=sp_attr,
                    sparse_list=[sp_attr],
                ),
                helper.make_node("Fn", ["t"], ["y"], domain="custom.fn"),
            ],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256])],
            sparse_initializer=[sp],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.fn", 1)],
        functions=[fn],
    )
    expected_bytes = 3 * (big.nbytes + idx.nbytes) + big.nbytes
    assert estimate_proto_bytes(m_est) == expected_bytes

    # F-003: materialize_onnx detects external tensors inside functions and uses _base_dirs.
    fn_ext = make_external_tensor_proto("fn_ext", TensorProto.FLOAT, [4], "ext_fn.data", 0, 16)
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "ext_fn.data").write_bytes(np.ones(4, dtype=np.float32).tobytes())
    (dir_b / "ext_init.data").write_bytes(np.full(4, 2.0, dtype=np.float32).tobytes())
    fn_with_ext = helper.make_function(
        "custom.ext",
        "AddExt",
        ["x"],
        ["y"],
        [helper.make_node("Constant", [], ["k"], value=fn_ext), helper.make_node("Add", ["x", "k"], ["y"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    init_ext = make_external_tensor_proto("w_b", TensorProto.FLOAT, [4], "ext_init.data", 0, 16)
    m_fn_ext = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["x", "w_b"], ["t0"]),
                helper.make_node("AddExt", ["t0"], ["y"], domain="custom.ext"),
            ],
            "g_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[init_ext],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.ext", 1)],
        functions=[fn_with_ext],
    )
    m_fn_ext.metadata_props.add(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    with pytest.raises(ValueError, match="external tensor data"):
        materialize_onnx(m_fn_ext, {}, validate_input=False, check_model=False)

    # Multi-directory _base_dirs mapping streams both sidecars without error.
    out_dir = tmp_path / "mat_out"
    store = ExternalWeightStore(
        m_fn_ext.graph,
        base_dir=dir_a,
        base_dirs={"ext_fn.data": dir_a, "ext_init.data": dir_b},
        derived_path=tmp_path / "derived.data",
    )
    out_path = out_dir / "model.onnx"
    mat_m, _ = materialize_onnx(
        m_fn_ext,
        {},
        base_dir=dir_a,
        validate_input=False,
        check_model=False,
        keep_external_data=True,
        derived_weight_store=store,
        output_path=out_path,
    )
    assert out_path.is_file()
    assert (out_dir / "model.onnx.data").is_file()
    assert model_has_external_tensors(mat_m) is True

    # F-012: _make_cast_value_tensor produces deterministic name and deduplicates in weight_store.
    src_const = numpy_helper.from_array(np.array([1.0, 2.0, 3.0], dtype=np.float32), "orig_a")
    d1 = _make_cast_value_tensor(src_const, "fp16", TensorProto.FLOAT16)
    d2 = _make_cast_value_tensor(src_const, "fp16", TensorProto.FLOAT16)
    assert d1.name == d2.name
    assert "__const_cast_fp16_" in d1.name
    ext_const_bytes = np.array([1.0, 2.0, 3.0], dtype=np.float32).tobytes()
    (tmp_path / "const_src.data").write_bytes(ext_const_bytes)
    ext_const = make_external_tensor_proto(
        "orig_ext", TensorProto.FLOAT, [3], "const_src.data", 0, len(ext_const_bytes)
    )
    ws_store = ExternalWeightStore(
        helper.make_graph([], "empty", [], []),
        base_dir=tmp_path,
        derived_path=tmp_path / "const_dedup.data",
    )
    ed1 = _make_cast_value_tensor(
        ext_const, "fp16", TensorProto.FLOAT16, base_dir=tmp_path, weight_store=ws_store
    )
    size_after_first = (tmp_path / "const_dedup.data").stat().st_size
    assert size_after_first == 6  # 3 * float16 (2 bytes)
    ed2 = _make_cast_value_tensor(
        ext_const, "fp16", TensorProto.FLOAT16, base_dir=tmp_path, weight_store=ws_store
    )
    assert ed2.name == ed1.name
    assert (tmp_path / "const_dedup.data").stat().st_size == size_after_first


def test_r3_f005_schema_reuses_external_validation_and_scans_sparse_and_functions(
    tmp_path: Path,
) -> None:
    # Reject Windows drive/backslash traversal even on non-Windows hosts.
    win_tp = make_external_tensor_proto("w", TensorProto.FLOAT, [2], r"C:\secret\weights.data", 0, 8)
    m_win = helper.make_model(
        helper.make_graph([], "g", [], [], initializer=[win_tp]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m_win.metadata_props.add(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    rep_win = validate_ponnx(m_win, raise_on_error=False, base_dir=tmp_path)
    assert not rep_win.valid
    assert any(i.code == "INVALID_EXTERNAL_DATA_PATH" for i in rep_win.issues)

    # Scan sparse_initializer, SPARSE_TENSOR attr, and model.functions.
    bad_sp = onnx.SparseTensorProto()
    bad_sp.values.CopyFrom(
        make_external_tensor_proto("sv", TensorProto.FLOAT, [2], "../escape.data", 0, 8)
    )
    bad_sp.indices.CopyFrom(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "si"))
    bad_sp.dims.extend([2])
    fn_bad_t = make_external_tensor_proto("ft", TensorProto.FLOAT, [2], "missing_fn.data", 0, 8)
    fn_bad = helper.make_function(
        "custom.f",
        "BadFn",
        ["x"],
        ["y"],
        [helper.make_node("Constant", [], ["k"], value=fn_bad_t), helper.make_node("Add", ["x", "k"], ["y"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m_bad = helper.make_model(
        helper.make_graph(
            [helper.make_node("BadFn", ["x"], ["y"], domain="custom.f")],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            sparse_initializer=[bad_sp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.f", 1)],
        functions=[fn_bad],
    )
    m_bad.metadata_props.add(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    rep_bad = validate_ponnx(m_bad, raise_on_error=False, base_dir=tmp_path)
    assert not rep_bad.valid
    codes = {i.code for i in rep_bad.issues}
    assert "INVALID_EXTERNAL_DATA_PATH" in codes
    assert "MISSING_EXTERNAL_DATA_FILE" in codes


def test_r3_f006_f017_verifier_hash_fail_closed_sparse_functions_and_dir_det(
    tmp_path: Path,
) -> None:
    from markat.ponnx.verifier import _check_determinism

    # F-006: path escape fails closed (never swallowed).
    esc_tp = make_external_tensor_proto("w", TensorProto.FLOAT, [2], "../escape.data", 0, 8)
    m_esc = helper.make_model(
        helper.make_graph([], "g", [], [], initializer=[esc_tp]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with pytest.raises(ValueError, match="unsafe location"):
        _compute_structural_hash(m_esc, base_dir=tmp_path)

    # F-006: missing sidecar fails closed when base_dir is given.
    miss_tp = make_external_tensor_proto("w", TensorProto.FLOAT, [2], "does_not_exist.data", 0, 8)
    m_miss = helper.make_model(
        helper.make_graph([], "g", [], [], initializer=[miss_tp]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with pytest.raises(FileNotFoundError, match="does_not_exist.data"):
        _compute_structural_hash(m_miss, base_dir=tmp_path)

    # F-006: structural hash distinguishes sparse_initializer, TENSOR/SPARSE_TENSOR attrs, and functions.
    def _build_fn_model(fn_scale: float, sp_val: float) -> onnx.ModelProto:
        sp = onnx.SparseTensorProto()
        sp.values.CopyFrom(numpy_helper.from_array(np.array([sp_val, 0.0], dtype=np.float32), "sv"))
        sp.indices.CopyFrom(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "si"))
        sp.dims.extend([2])
        fn = helper.make_function(
            "custom.h",
            "Scale",
            ["x"],
            ["y"],
            [
                helper.make_node("Constant", [], ["s"], value=numpy_helper.from_array(np.array([fn_scale], dtype=np.float32), "s")),
                helper.make_node("Mul", ["x", "s"], ["y"]),
            ],
            opset_imports=[helper.make_opsetid("", 17)],
        )
        return helper.make_model(
            helper.make_graph(
                [helper.make_node("Scale", ["x"], ["y"], domain="custom.h")],
                "g",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
                sparse_initializer=[sp],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.h", 1)],
            functions=[fn],
        )

    h_base = _compute_structural_hash(_build_fn_model(2.0, 1.0))
    h_fn_diff = _compute_structural_hash(_build_fn_model(3.0, 1.0))
    h_sp_diff = _compute_structural_hash(_build_fn_model(2.0, 5.0))
    assert h_base != h_fn_diff
    assert h_base != h_sp_diff

    # F-017: passing a directory to _check_determinism reports clear error.
    ok_dir_str, err_dir_str = _check_determinism("a" * 64, str(tmp_path))
    assert ok_dir_str is False and "directory" in err_dir_str.lower()
    ok_dir_path, err_dir_path = _check_determinism("a" * 64, tmp_path)
    assert ok_dir_path is False and "directory" in err_dir_path.lower()


def test_r3_f007_f008_f009_shared_fidelity_helper_numerics() -> None:
    # Exact int dtype match required (int32 vs int64 rejected even if values equal).
    m_dt, err_dt = _compute_output_fidelity(
        [np.array([1, 2], dtype=np.int32)],
        [np.array([1, 2], dtype=np.int64)],
    )
    assert err_dt != "" and "dtype mismatch" in err_dt and m_dt.sqnr_db == float("-inf")

    # Unsupported complex / string dtypes fail explicitly.
    _, err_cplx = _compute_output_fidelity(
        [np.array([1.0 + 2.0j], dtype=np.complex64)],
        [np.array([1.0 + 2.0j], dtype=np.complex64)],
    )
    assert "unsupported output dtype" in err_cplx
    _, err_str = _compute_output_fidelity(
        [np.array(["abc"], dtype=object)],
        [np.array(["abc"], dtype=object)],
    )
    assert "unsupported output dtype" in err_str

    # Exact int64 max_diff above 2^53 (no float64 truncation).
    a_i64 = np.array([2**60], dtype=np.int64)
    b_i64 = np.array([2**60 + 3], dtype=np.int64)
    m_i64, err_i64 = _compute_output_fidelity([a_i64], [b_i64])
    assert err_i64 != "" and m_i64.max_abs_error == 3.0

    # Scaling prevents 1e200 overflow in norms/cosine/SQNR.
    ref_big = np.array([1e200, 2e200], dtype=np.float64)
    cand_big = np.array([1e200, 2e200], dtype=np.float64)
    m_big, err_big = _compute_output_fidelity([ref_big], [cand_big])
    assert err_big == ""
    assert m_big.sqnr_db == 120.0
    assert math.isclose(m_big.cosine_similarity, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert m_big.relative_l2_error == 0.0

    # Wiped 1e-13 -> 0.0 signal must NOT score 120 dB.
    ref_tiny = np.array([1e-13], dtype=np.float64)
    cand_zero = np.array([0.0], dtype=np.float64)
    m_tiny, err_tiny = _compute_output_fidelity([ref_tiny], [cand_zero])
    assert err_tiny == ""
    assert m_tiny.sqnr_db < 1.0
    assert m_tiny.cosine_similarity == 0.0
    assert m_tiny.relative_l2_error == 1.0

    # Cosine clamped to [-1.0, 1.0].
    m_cos, err_cos = _compute_output_fidelity(
        [np.array([1.0, 1.0, 1.0], dtype=np.float64)],
        [np.array([1.0, 1.0, 1.0], dtype=np.float64)],
    )
    assert err_cos == "" and -1.0 <= m_cos.cosine_similarity <= 1.0


def test_r3_f010_f011_f014_exporter_dtypes_range_meta_buffers_and_report(tmp_path: Path) -> None:
    from markat.ponnx.exporter import _build_whole_site_precision_candidate, _module_config_sig

    # F-010: MaxPool indices (INT64), Dropout mask (BOOL), RandomNormalLike/RandomUniformLike inherit input dtype.
    w_lin = np.eye(4, dtype=np.float32)
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w_lin"], ["x_mm"]),
            helper.make_node("MaxPool", ["x_mm"], ["mp_y", "mp_idx"], kernel_shape=[2]),
            helper.make_node("Dropout", ["mp_y"], ["dr_y", "dr_mask"]),
            helper.make_node("RandomNormalLike", ["x_i64"], ["rnd_out"]),
            helper.make_node("RandomUniformLike", ["x_i64"], ["rndu_out"]),
            helper.make_node("Cast", ["mp_idx"], ["idx_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["dr_mask"], ["mask_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["rnd_out"], ["rnd_f"], to=TensorProto.FLOAT),
            helper.make_node("Cast", ["rndu_out"], ["rndu_f"], to=TensorProto.FLOAT),
        ],
        "dtypes_g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4]),
            helper.make_tensor_value_info("x_i64", TensorProto.INT64, [2]),
        ],
        [
            helper.make_tensor_value_info("idx_f", TensorProto.FLOAT, [1, 1, 2]),
            helper.make_tensor_value_info("mask_f", TensorProto.FLOAT, [1, 1, 2]),
            helper.make_tensor_value_info("rnd_f", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("rndu_f", TensorProto.FLOAT, [2]),
        ],
        initializer=[numpy_helper.from_array(w_lin, "w_lin")],
    )
    cand = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={"w_lin": torch.from_numpy(w_lin)},
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x", "x_i64"],
        weight_names_set={"w_lin"},
    )
    assert cand is not None
    # Assert directly on internal Cast nodes by input name (not masked by exit casts).
    for src_name in ("mp_idx", "dr_mask", "rnd_out", "rndu_out"):
        matches = [n for n in cand.node if n.op_type == "Cast" and list(n.input) == [src_name]]
        assert len(matches) == 1, f"Expected single internal Cast consuming {src_name}"
        to_attr = next(a.i for a in matches[0].attribute if a.name == "to")
        assert to_attr == TensorProto.FLOAT, f"Expected FP32 Cast preserved for {src_name}, got {to_attr}"

    # F-011 / R4 F-002: Range arguments stay FP32 directly with no FP16 round-trip.
    g_rng = helper.make_graph(
        [
            helper.make_node("MatMul", ["x_f", "w_lin"], ["x_f2"]),
            helper.make_node("Constant", [], ["limit_c"], value=numpy_helper.from_array(np.array(4.0, dtype=np.float32), "limit_c")),
            helper.make_node("Constant", [], ["delta_c"], value=numpy_helper.from_array(np.array(1.0, dtype=np.float32), "delta_c")),
            helper.make_node("Cast", ["start_i64"], ["start_f"], to=TensorProto.FLOAT),
            helper.make_node("Range", ["start_f", "limit_c", "delta_c"], ["rng_out"]),
        ],
        "rng_g",
        [
            helper.make_tensor_value_info("x_f", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("start_i64", TensorProto.INT64, []),
        ],
        [
            helper.make_tensor_value_info("x_f2", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("rng_out", TensorProto.FLOAT, [4]),
        ],
        initializer=[numpy_helper.from_array(w_lin, "w_lin")],
    )
    cand_rng = _build_whole_site_precision_candidate(
        g_rng,
        precision="fp16",
        base_weights={"w_lin": torch.from_numpy(w_lin)},
        recipe_table={},
        site_recipes={},
        site_id="sr",
        cand_idx=1,
        act_input_names=["x_f", "start_i64"],
        weight_names_set={"w_lin"},
    )
    assert cand_rng is not None
    rng_node = next(n for n in cand_rng.node if n.op_type == "Range")
    assert list(rng_node.input) == ["start_f", "limit_c", "delta_c"]
    for const_name in ("limit_c", "delta_c"):
        c_node = next(n for n in cand_rng.node if n.op_type == "Constant" and list(n.output) == [const_name])
        val_t = next(a.t for a in c_node.attribute if a.name == "value")
        assert val_t.data_type == TensorProto.FLOAT

    # F-014: _module_config_sig handles meta buffers without crashing.
    meta_mod = nn.Module()
    meta_mod.register_buffer("buf", torch.empty(2, 3, device="meta"))
    sig = _module_config_sig(meta_mod, {})
    assert ("buf", (2, 3), "torch.float32", ("meta", (2, 3), "torch.float32")) in sig[3]

    # U2R3-F-003 caller: exporter passes explicit provider_options=() to warm_start_priors.
    captured_kwargs: dict[str, Any] = {}

    class _FakeCache:
        def warm_start_priors(self, model_proto, hw_fp, **kwargs):
            captured_kwargs.update(kwargs)
            return {"ok": True}

    pm_fake, rep = export_ponnx(
        nn.Linear(4, 4, bias=False).eval(),
        (torch.randn(1, 4),),
        timing_cache=_FakeCache(),
    )
    assert captured_kwargs["provider_options"] == ()
    assert rep.warm_start_priors == {"ok": True}
    # F-018: base_weight_count aligns with all_outer_weights.
    assert rep.base_weight_count == len(pm_fake.graph.initializer)


def test_r3_f013_onnx_importer_base_dir_and_sparse_initializer(tmp_path: Path) -> None:
    ext_bytes = np.ones(4, dtype=np.float32).tobytes()
    (tmp_path / "ext_imp.data").write_bytes(ext_bytes)
    ext_tp = make_external_tensor_proto("w", TensorProto.FLOAT, [4], "ext_imp.data", 0, len(ext_bytes))
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "imp_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[ext_tp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with pytest.raises(ValueError, match="base_dir"):
        import_onnx_to_ponnx(m_ext)

    ponnx_m, rep = import_onnx_to_ponnx(m_ext, base_dir=tmp_path)
    assert rep is not None and rep.valid
    assert model_has_external_tensors(ponnx_m) is True

    # sparse_initializer is recognized in init_by_name and not exposed as activation input.
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "sp_w"))
    sp.indices.CopyFrom(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "sp_i"))
    sp.dims.extend([2])
    m_sp = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "sp_w"], ["y"])],
            "imp_sp",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            sparse_initializer=[sp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ponnx_sp, rep_sp = import_onnx_to_ponnx(m_sp, precision_choices=())
    assert rep_sp is not None and rep_sp.valid
    assert len(ponnx_sp.graph.sparse_initializer) == 1


def test_r3_f019_coalesce_narrows_tensor_meta_dtype_fallback() -> None:
    import torch.fx as fx
    from markat.egraph.pass_runner import _coalesce_contiguous_narrows_to_split

    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["tensor_meta"] = SimpleNamespace(shape=(2, 8), dtype=torch.float16)
    n0 = g.call_function(torch.narrow, args=(x, 1, 0, 4))
    n1 = g.call_function(torch.narrow, args=(x, 1, 4, 4))
    g.output((n0, n1))
    gm = fx.GraphModule(nn.Module(), g)
    assert _coalesce_contiguous_narrows_to_split(gm) == 1
    split_node = next(n for n in gm.graph.nodes if n.target is torch.split)
    assert split_node.meta["markat_dtype"] == torch.float16


def test_r4_f001_f009_smoothquant_external_data_timing_cache(tmp_path: Path) -> None:
    from markat.resolve.cache import TimingCache

    mod = nn.Linear(8, 8, bias=False).eval()
    with torch.no_grad():
        mod.weight.copy_(torch.eye(8))
    outlier = torch.ones(2, 8)
    outlier[:, 0] = 100.0
    tcache = TimingCache(tmp_path / "tcache")
    pm, rep = export_ponnx(
        mod,
        (torch.ones(2, 8),),
        output_path=tmp_path / "sq.ponnx",
        external_data_path=tmp_path / "sq.ponnx.data",
        enable_precision_choices=True,
        precision_choices=("int8_dynamic",),
        calibration_data=[outlier],
        timing_cache=tcache,
    )
    assert rep.base_weight_count == len(pm.graph.initializer)
    assert rep.base_weight_count > 1, "Expected SmoothQuant extra_outer_weights to be emitted"
    assert rep.warm_start_priors is not None
    assert model_has_external_tensors(pm) is True


def test_r4_f002_range_0_1_01_ort_exact_fp32_parity() -> None:
    w_lin = np.eye(4, dtype=np.float32)
    g_rng = helper.make_graph(
        [
            helper.make_node("MatMul", ["x_f", "w_lin"], ["x_f2"]),
            helper.make_node(
                "Constant",
                [],
                ["limit_c"],
                value=numpy_helper.from_array(np.array(1.0, dtype=np.float32), "limit_c"),
            ),
            helper.make_node(
                "Constant",
                [],
                ["delta_c"],
                value=numpy_helper.from_array(np.array(0.1, dtype=np.float32), "delta_c"),
            ),
            helper.make_node("Cast", ["start_i64"], ["start_f"], to=TensorProto.FLOAT),
            helper.make_node("Range", ["start_f", "limit_c", "delta_c"], ["rng_out"]),
        ],
        "rng_01_g",
        [
            helper.make_tensor_value_info("x_f", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("start_i64", TensorProto.INT64, []),
        ],
        [
            helper.make_tensor_value_info("x_f2", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("rng_out", TensorProto.FLOAT, [10]),
        ],
        initializer=[numpy_helper.from_array(w_lin, "w_lin")],
    )
    cand_rng = _build_whole_site_precision_candidate(
        g_rng,
        precision="fp16",
        base_weights={"w_lin": torch.from_numpy(w_lin)},
        recipe_table={},
        site_recipes={},
        site_id="sr01",
        cand_idx=1,
        act_input_names=["x_f", "start_i64"],
        weight_names_set={"w_lin"},
    )
    assert cand_rng is not None
    # Materialize recipe weight so ORT can run candidate directly.
    for node in cand_rng.node:
        for i, inp in enumerate(node.input):
            if inp.startswith("__ponnx_w_"):
                cand_rng.initializer.append(
                    numpy_helper.from_array(w_lin.astype(np.float16), inp)
                )
    rng_node = next(n for n in cand_rng.node if n.op_type == "Range")
    assert all("norm_fp32" not in inp for inp in rng_node.input)
    for const_name in ("limit_c", "delta_c"):
        c_node = next(n for n in cand_rng.node if n.op_type == "Constant" and list(n.output) == [const_name])
        val_t = next(a.t for a in c_node.attribute if a.name == "value")
        assert val_t.data_type == TensorProto.FLOAT

    m_ref = helper.make_model(g_rng, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    m_cand = helper.make_model(cand_rng, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    feed = {"x_f": np.ones((1, 4), dtype=np.float32), "start_i64": np.array(0, dtype=np.int64)}
    ref_out = ort.InferenceSession(m_ref.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[1]
    cand_out = ort.InferenceSession(m_cand.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)[1]
    assert ref_out.shape == (10,)
    assert cand_out.shape == (10,)
    assert np.array_equal(cand_out, ref_out)


def test_r4_f003_f004_f012_multidir_cast_initializer_and_value_tensor(tmp_path: Path) -> None:
    from markat.ponnx.external_data import collect_external_locations
    from markat.ponnx.materializer import _eliminate_redundant_cast_pairs, _make_cast_value_tensor

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    derived_dir = tmp_path / "derived"
    dir_a.mkdir()
    dir_b.mkdir()
    derived_dir.mkdir()

    arr_a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    arr_b = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    (dir_a / "wa.data").write_bytes(arr_a.tobytes())
    (dir_b / "wb.data").write_bytes(arr_b.tobytes())

    tp_wa = make_external_tensor_proto("wa", TensorProto.FLOAT, [4], "wa.data", 0, arr_a.nbytes)
    tp_wb = make_external_tensor_proto("wb", TensorProto.FLOAT, [4], "wb.data", 0, arr_b.nbytes)
    g_multi = helper.make_graph(
        [
            helper.make_node("Cast", ["wa"], ["wa_f16"], to=TensorProto.FLOAT16),
            helper.make_node("Cast", ["wb"], ["wb_f16"], to=TensorProto.FLOAT16),
            helper.make_node("Add", ["wa_f16", "wb_f16"], ["y"]),
        ],
        "multi_dir_g",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [4])],
        initializer=[tp_wa, tp_wb],
    )
    store = ExternalWeightStore(
        g_multi,
        base_dir=None,
        base_dirs={"wa.data": dir_a, "wb.data": dir_b},
        derived_path=derived_dir / "derived.data",
    )
    # F-003: _make_cast_initializer resolves per-location base dir from weight_store.
    cast_a = _make_cast_initializer(
        tp_wa, "wa_cast", "fp16", TensorProto.FLOAT16, base_dir=None, weight_store=store, keep_external_data=True
    )
    cast_b = _make_cast_initializer(
        tp_wb, "wb_cast", "fp16", TensorProto.FLOAT16, base_dir=None, weight_store=store, keep_external_data=True
    )
    np.testing.assert_array_equal(
        tensor_proto_to_torch(cast_a, base_dir=derived_dir).numpy(),
        arr_a.astype(np.float16),
    )
    np.testing.assert_array_equal(
        tensor_proto_to_torch(cast_b, base_dir=derived_dir).numpy(),
        arr_b.astype(np.float16),
    )

    # F-003: _eliminate_redundant_cast_pairs with multi-dir store.
    _eliminate_redundant_cast_pairs(
        g_multi, base_dir=None, weight_store=store, keep_external_data=True
    )
    m_multi = helper.make_model(g_multi, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    out_onnx = tmp_path / "out_multi" / "model.onnx"
    write_model_external_streaming(
        m_multi,
        out_onnx,
        source_dirs={"wa.data": dir_a, "wb.data": dir_b, "derived.data": derived_dir},
    )
    out_vals = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"]).run(None, {})[0]
    np.testing.assert_array_equal(out_vals, (arr_a + arr_b).astype(np.float16))

    # F-004: identical relative filename 'c.data' in dir_a vs dir_b must NOT collide.
    (dir_a / "c.data").write_bytes(arr_a.tobytes())
    (dir_b / "c.data").write_bytes(arr_b.tobytes())
    tp_ca = make_external_tensor_proto("c_a", TensorProto.FLOAT, [4], "c.data", 0, arr_a.nbytes)
    tp_cb = make_external_tensor_proto("c_b", TensorProto.FLOAT, [4], "c.data", 0, arr_b.nbytes)
    shared_store = ExternalWeightStore(
        helper.make_graph([], "empty", [], []),
        base_dir=None,
        derived_path=derived_dir / "shared.data",
    )
    vc_a = _make_cast_value_tensor(
        tp_ca, "fp16", TensorProto.FLOAT16, base_dir=dir_a, weight_store=shared_store, keep_external_data=True
    )
    vc_b = _make_cast_value_tensor(
        tp_cb, "fp16", TensorProto.FLOAT16, base_dir=dir_b, weight_store=shared_store, keep_external_data=True
    )
    assert vc_a.name != vc_b.name
    np.testing.assert_array_equal(
        tensor_proto_to_torch(vc_a, base_dir=derived_dir).numpy(),
        arr_a.astype(np.float16),
    )
    np.testing.assert_array_equal(
        tensor_proto_to_torch(vc_b, base_dir=derived_dir).numpy(),
        arr_b.astype(np.float16),
    )

    # F-012: materializing into dir_a with an unused derived store in derived_dir
    # must NOT spuriously trigger write_model_external_streaming.
    (dir_a / "m.data").write_bytes(arr_a.tobytes())
    tp_m = make_external_tensor_proto("wm", TensorProto.FLOAT, [4], "m.data", 0, arr_a.nbytes)
    m_plain = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "wm"], ["y"])],
            "plain_ext",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[tp_m],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    plain_store = ExternalWeightStore(
        m_plain.graph, base_dir=dir_a, derived_path=derived_dir / "unused.data"
    )
    mat_out = dir_a / "m_out.onnx"
    mat_m, _ = materialize_onnx(
        m_plain,
        {},
        base_dir=dir_a,
        output_path=mat_out,
        keep_external_data=True,
        derived_weight_store=plain_store,
        check_model=False,
    )
    assert collect_external_locations(mat_m) == ["m.data"]
    assert not (dir_a / "m_out.onnx.data").exists()


def test_r4_f005_f007_protobuf_fields_function_attr_proto_and_hash_collisions(tmp_path: Path) -> None:
    from markat.ponnx.external_data import (
        collect_external_locations,
        model_has_external_tensors,
        model_total_weight_bytes,
    )
    from markat.ponnx.verifier import _compute_structural_hash

    big_t = numpy_helper.from_array(np.arange(512, dtype=np.float32), "fn_attr_big")
    fn = helper.make_function(
        domain="custom.dom",
        fname="my_fn",
        inputs=["x"],
        outputs=["y"],
        nodes=[helper.make_node("Identity", ["x"], ["y"], name="id0")],
        opset_imports=[helper.make_opsetid("", 17)],
        doc_string="fn doc",
    )
    if hasattr(fn, "overload"):
        fn.overload = "ov1"
    if hasattr(fn, "attribute_proto"):
        ap = fn.attribute_proto.add()
        ap.name = "big_default"
        ap.type = onnx.AttributeProto.TENSOR
        ap.t.CopyFrom(big_t)
    if hasattr(fn, "value_info"):
        fn.value_info.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [4]))
    if hasattr(fn, "metadata_props"):
        p = fn.metadata_props.add()
        p.key = "fn_meta"
        p.value = "v1"

    n = helper.make_node("Identity", ["x"], ["y"], name="n0")
    if hasattr(n, "overload"):
        n.overload = "node_ov"
    if hasattr(n, "device_configurations"):
        dc = n.device_configurations.add()
        dc.configuration_id = "cfg_cpu"
    g = helper.make_graph(
        [n],
        "g_full",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        initializer=[numpy_helper.from_array(np.ones(512, dtype=np.float32), "w_big")],
    )
    if hasattr(g, "metadata_props"):
        gp = g.metadata_props.add()
        gp.key = "g_meta"
        gp.value = "gv1"

    m = helper.make_model(
        g,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.dom", 1)],
        functions=[fn],
    )
    if hasattr(m, "training_info"):
        ti = m.training_info.add()
        ti.initialization.name = "init_ti"
    if hasattr(m, "configuration"):
        cfg = m.configuration.add()
        cfg.name = "cfg0"

    # Spill inline model and verify ALL protobuf fields + fn.attribute_proto survive.
    with DiskBackedWorkspace() as ws:
        spilled = ws.spill_inline_model(m)
        assert model_has_external_tensors(spilled) is True
        locs = collect_external_locations(spilled)
        assert len(locs) == 1
        assert spilled.functions[0].attribute_proto[0].t.data_location == TensorProto.EXTERNAL
        assert spilled.graph.metadata_props[0].value == "gv1"
        assert spilled.functions[0].overload == "ov1"
        assert spilled.functions[0].doc_string == "fn doc"
        assert spilled.functions[0].metadata_props[0].value == "v1"
        assert spilled.graph.node[0].device_configurations[0].configuration_id == "cfg_cpu"
        assert spilled.training_info[0].initialization.name == "init_ti"
        assert spilled.configuration[0].name == "cfg0"
        assert model_total_weight_bytes(spilled, base_dir=ws.work_dir) >= 4096

        out_path = tmp_path / "streamed" / "model.onnx"
        write_model_external_streaming(spilled, out_path, source_dir=ws.work_dir)
        reloaded = onnx.load(str(out_path), load_external_data=False)
        assert reloaded.graph.metadata_props[0].value == "gv1"
        assert reloaded.functions[0].attribute_proto[0].t.data_location == TensorProto.EXTERNAL
        assert reloaded.graph.node[0].device_configurations[0].configuration_id == "cfg_cpu"
        assert reloaded.training_info[0].initialization.name == "init_ti"
        assert reloaded.configuration[0].name == "cfg0"

    # Validate catches unsafe external location inside FunctionProto.attribute_proto.
    m_bad = onnx.ModelProto()
    m_bad.CopyFrom(m)
    m_bad.functions[0].attribute_proto[0].t.CopyFrom(
        make_external_tensor_proto("evil", TensorProto.FLOAT, [4], "../escape.data", 0, 16)
    )
    bad_rep = validate_ponnx(m_bad, raise_on_error=False)
    assert not bad_rep.valid
    assert any(i.code == "INVALID_EXTERNAL_DATA_PATH" and "attribute_proto" in i.location for i in bad_rep.issues)

    # F-007: Hash distinguishes every newly included field.
    base_h = _compute_structural_hash(m)
    for label, mutator in (
        ("fn_overload", lambda x: setattr(x.functions[0], "overload", "ov2")),
        ("fn_doc", lambda x: setattr(x.functions[0], "doc_string", "changed")),
        ("fn_attr_proto", lambda x: setattr(x.functions[0].attribute_proto[0], "name", "other_attr")),
        ("fn_vi", lambda x: setattr(x.functions[0].value_info[0], "name", "z")),
        ("fn_meta", lambda x: setattr(x.functions[0].metadata_props[0], "value", "v2")),
        ("g_meta", lambda x: setattr(x.graph.metadata_props[0], "value", "gv2")),
        ("n_overload", lambda x: setattr(x.graph.node[0], "overload", "node_ov2")),
    ):
        mc = onnx.ModelProto()
        mc.CopyFrom(m)
        mutator(mc)
        assert _compute_structural_hash(mc) != base_h, f"Hash collision on {label}"


def test_r4_f006_onnx_importer_sparse_init_fp16_skipped() -> None:
    sp = onnx.SparseTensorProto()
    sp.values.CopyFrom(numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "sp_w"))
    sp.indices.CopyFrom(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "sp_i"))
    sp.dims.extend([2])
    m_sp = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["x", "sp_w"], ["y"]),
                helper.make_node("Cast", ["sp_i"], ["idx_f"], to=TensorProto.FLOAT),
            ],
            "imp_sp_fp16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("idx_f", TensorProto.FLOAT, [2]),
            ],
            sparse_initializer=[sp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ponnx_sp, rep_sp = import_onnx_to_ponnx(m_sp, precision_choices=("fp16",))
    assert rep_sp is not None and rep_sp.valid
    assert not any(n.domain == PONNX_DOMAIN for n in ponnx_sp.graph.node)


def test_r4_f008_f010_f011_fidelity_nonfinite_single_walk_and_unsafe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.ponnx import verifier as verifier_mod
    from markat.ponnx.external_data import UnsafeExternalDataPathError, _resolve_external_path

    # F-008: [1e308] vs [-1e308] overflows max_abs / mean_abs difference -> rejected as non-finite.
    m_ov, err_ov = _compute_output_fidelity(
        [np.array([1e308], dtype=np.float64)],
        [np.array([-1e308], dtype=np.float64)],
    )
    assert err_ov != "" and "non-finite" in err_ov.lower()
    assert m_ov.sqnr_db == float("-inf")

    # F-010: verify_ponnx walks _collect_choice_sites only once.
    calls = 0
    orig_collect = verifier_mod._collect_choice_sites

    def _counting_collect(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_collect(*args, **kwargs)

    monkeypatch.setattr(verifier_mod, "_collect_choice_sites", _counting_collect)
    pm, _ = export_ponnx(nn.Linear(4, 4, bias=False).eval(), (torch.randn(1, 4),), max_k=2)
    vrep = verifier_mod.verify_ponnx(pm)
    assert vrep.passed is True
    assert calls == 1

    # F-011: Dedicated UnsafeExternalDataPathError subclass raised on traversal/escape.
    bad_tp = make_external_tensor_proto("bad", TensorProto.FLOAT, [1], "../evil.data", 0, 4)
    with pytest.raises(UnsafeExternalDataPathError):
        parse_external_data_info(bad_tp)
    with pytest.raises(UnsafeExternalDataPathError):
        _resolve_external_path(tmp_path, "../evil.data")
    assert issubclass(UnsafeExternalDataPathError, ValueError)


def test_u1_final_f001_constant_of_shape_shared_range_and_fp16_add() -> None:
    """ConstantOfShape(FLOAT) shared between promoted Range and FP16 Add executes cleanly in ORT."""
    import onnxruntime as ort

    from markat.ponnx.exporter import _build_whole_site_precision_candidate

    shape_t = numpy_helper.from_array(np.array([1], dtype=np.int64), name="cos_shape")
    val_t = numpy_helper.from_array(np.array([0.1], dtype=np.float32), name="cos_val")
    lim_t = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="lim_val")
    w_t = numpy_helper.from_array(np.eye(2, dtype=np.float32), name="w_id")
    src = helper.make_graph(
        [
            helper.make_node("Cast", ["start_i64"], ["start_f"], to=TensorProto.FLOAT),
            helper.make_node("Constant", [], ["limit_f"], value=lim_t),
            helper.make_node("ConstantOfShape", ["cos_shape"], ["delta_f"], value=val_t),
            helper.make_node("Range", ["start_f", "limit_f", "delta_f"], ["rng_out"]),
            helper.make_node("MatMul", ["x", "w_id"], ["mm_out"]),
            helper.make_node("Add", ["mm_out", "delta_f"], ["y"]),
        ],
        "cos_shared_g",
        [
            helper.make_tensor_value_info("start_i64", TensorProto.INT64, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
        ],
        [
            helper.make_tensor_value_info("rng_out", TensorProto.FLOAT, [10]),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2]),
        ],
        initializer=[shape_t, w_t],
    )
    cand = _build_whole_site_precision_candidate(
        src,
        precision="fp16",
        base_weights={},
        recipe_table={},
        site_recipes={},
        site_id="sr",
        cand_idx=1,
        act_input_names=["start_i64", "x"],
        weight_names_set=set(),
    )
    assert cand is not None
    base_m = helper.make_model(src, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    cand_m = helper.make_model(cand, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(cand_m, full_check=True)
    feed = {"start_i64": np.array(0, dtype=np.int64), "x": np.array([[1.0, 2.0]], dtype=np.float32)}
    base_out = ort.InferenceSession(base_m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)
    cand_out = ort.InferenceSession(cand_m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)
    assert cand_out[0].shape == base_out[0].shape == (10,)
    np.testing.assert_allclose(cand_out[0], base_out[0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cand_out[1], base_out[1], rtol=1e-2, atol=1e-2)


def test_u1_final_f002_explicit_base_dir_precedence_over_store_base_dir(tmp_path: Path) -> None:
    """Explicit caller base_dir beats fallback weight_store.base_dir; _base_dirs[loc] still wins."""
    from markat.ponnx.external_data import ExternalWeightStore, write_torch_weights_external
    from markat.ponnx.materializer import _make_cast_initializer, _make_cast_value_tensor

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_c = tmp_path / "dir_c"
    ddir = tmp_path / "derived"
    for d in (dir_a, dir_b, dir_c, ddir):
        d.mkdir()
    desc_a = write_torch_weights_external({"w_x": torch.tensor([1.0, 2.0], dtype=torch.float32)}, dir_a / "x.data")[0]
    write_torch_weights_external({"w_x": torch.tensor([99.0, 100.0], dtype=torch.float32)}, dir_b / "x.data")
    desc_c = write_torch_weights_external({"w_c": torch.tensor([7.0, 8.0], dtype=torch.float32)}, dir_c / "c.data")[0]

    store = ExternalWeightStore(
        helper.make_graph([], "empty", [], []),
        base_dir=dir_b,
        derived_path=ddir / "der.data",
        base_dirs={"c.data": dir_c},
    )
    # 1. Explicit caller base_dir=dir_a must NOT be overridden by store.base_dir=dir_b.
    ci = _make_cast_initializer(
        desc_a,
        "w_x_fp16",
        "fp16",
        TensorProto.FLOAT16,
        base_dir=dir_a,
        weight_store=store,
        keep_external_data=True,
    )
    assert store.get_torch(ci.name).tolist() == [1.0, 2.0]
    cv = _make_cast_value_tensor(
        desc_a,
        "fp16",
        TensorProto.FLOAT16,
        base_dir=dir_a,
        weight_store=store,
        keep_external_data=True,
    )
    assert store.get_torch(cv.name).tolist() == [1.0, 2.0]
    # 2. Explicit per-location entry in store._base_dirs still takes precedence over caller base_dir.
    cc = _make_cast_initializer(
        desc_c,
        "w_c_fp16",
        "fp16",
        TensorProto.FLOAT16,
        base_dir=dir_a,
        weight_store=store,
        keep_external_data=True,
    )
    assert store.get_torch(cc.name).tolist() == [7.0, 8.0]


def test_materialize_lowers_isnan_to_not_equal_exact_parity() -> None:
    """IsNaN(x) lowers to exact IEEE-754 Not(Equal(x, x)) during materialization."""
    zero = numpy_helper.from_array(np.zeros((1, 5), dtype=np.float32), name="zero")
    g = helper.make_graph(
        [
            helper.make_node("IsNaN", ["x"], ["mask"], name="sdpa_isnan"),
            helper.make_node("Where", ["mask", "zero", "x"], ["y"], name="sdpa_where"),
        ],
        "isnan_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])],
        initializer=[zero],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    mat, _ = materialize_onnx(m, {}, check_model=True)
    ops = [n.op_type for n in mat.graph.node]
    assert "IsNaN" not in ops
    assert "Equal" in ops
    assert "Not" in ops

    x_val = np.array([[1.0, np.nan, -0.0, np.inf, -np.inf]], dtype=np.float32)
    expected = np.array([[1.0, 0.0, -0.0, np.inf, -np.inf]], dtype=np.float32)
    sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x_val})[0]
    assert np.array_equal(got, expected)

    # Without ORT's own graph optimizer rewriting Where(Not(Equal(x,x)), 0, x),
    # our Not(Equal(x, x)) lowering preserves the -0.0 sign bit identically to IsNaN.
    so_unopt = ort.SessionOptions()
    so_unopt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_unopt = ort.InferenceSession(
        mat.SerializeToString(), sess_options=so_unopt, providers=["CPUExecutionProvider"]
    )
    got_unopt = sess_unopt.run(None, {"x": x_val})[0]
    assert np.array_equal(got_unopt, expected)
    assert np.signbit(got_unopt[0, 2]) == np.signbit(expected[0, 2])


def test_materialize_lowers_mish_to_softplus_tanh_exact_parity() -> None:
    """Mish(x) is preserved by materialize_onnx and lowered strictly for OpenVINO EP."""
    from markat.benchmark.oracle import _inline_external_data_for_openvino

    x_vals = np.array([-100.0, -20.0, -3.0, -1.0, 0.0, 1.0, 3.0, 20.0, 100.0], dtype=np.float32)
    for onnx_dt, np_dt, tol in (
        (TensorProto.FLOAT, np.float32, 1e-5),
        (TensorProto.FLOAT16, np.float16, 1e-2),
    ):
        g = helper.make_graph(
            [helper.make_node("Mish", ["x"], ["y"], name="act_mish")],
            "mish_g",
            [helper.make_tensor_value_info("x", onnx_dt, [9])],
            [helper.make_tensor_value_info("y", onnx_dt, [9])],
        )
        m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
        mat, _ = materialize_onnx(m, {}, check_model=True)
        assert [n.op_type for n in mat.graph.node] == ["Mish"]

        ov_bytes = _inline_external_data_for_openvino(
            mat.SerializeToString(), "OpenVINOExecutionProvider"
        )
        assert isinstance(ov_bytes, bytes)
        ov_m = onnx.load_from_string(ov_bytes)
        ops = [n.op_type for n in ov_m.graph.node]
        assert "Mish" not in ops
        assert ops == ["Softplus", "Tanh", "Mul"]

        x_in = x_vals.astype(np_dt)
        ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x_in})[0]
        got = ort.InferenceSession(ov_bytes, providers=["CPUExecutionProvider"]).run(None, {"x": x_in})[0]
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def test_portable_export_reuses_structural_onnx_templates_with_per_site_calib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibrated portable export must reuse FP32/structural ONNX templates across identical sites."""
    import markat.ponnx.exporter as exporter_mod
    from markat.ponnx import materialize_onnx

    torch.manual_seed(0)

    class _Block(nn.Module):
        def __init__(self, gain: float) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(16, 16)
            with torch.no_grad():
                self.fc1.weight.mul_(gain)
                self.fc2.weight.mul_(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(x)))

    model = nn.Sequential(_Block(1.0), _Block(2.0), _Block(4.0), _Block(8.0)).eval()
    x = torch.randn(4, 16)

    orig_export = exporter_mod._export_subgraph_to_onnx
    export_calls = 0

    def _counting_export(*args: Any, **kwargs: Any) -> Any:
        nonlocal export_calls
        export_calls += 1
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(exporter_mod, "_export_subgraph_to_onnx", _counting_export)
    pm, rep = exporter_mod.export_ponnx(
        model,
        x,
        portable=True,
        max_k=6,
        num_workers=1,
    )
    site_nodes = [n for n in pm.graph.node if n.op_type == "ChoiceSite"]
    assert len(site_nodes) >= 4
    unique_groups = {
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in site_nodes
    }
    assert export_calls < len(site_nodes), f"expected reuse, got export_calls={export_calls} for {len(site_nodes)} sites"
    assert export_calls <= len(unique_groups) * 2

    # Materialize baseline (choice=0) and verify exact FP32 parity.
    base_choices = {gid: 0 for gid in unique_groups}
    base_onnx, _ = materialize_onnx(pm, base_choices, check_model=True)
    with torch.no_grad():
        ref = model(x).numpy()
    inp_name = base_onnx.graph.input[0].name
    got_fp32 = ort.InferenceSession(
        base_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {inp_name: x.numpy()})[0]
    np.testing.assert_allclose(got_fp32, ref, rtol=1e-5, atol=1e-5)

    # Select int8_static_qdq per site where available and verify no cross-site scale aliasing.
    import json as _json

    qdq_choices = dict(base_choices)
    for n in site_nodes:
        attrs = {a.name: a for a in n.attribute}
        gid = attrs["choice_group_id"].s.decode("utf-8")
        meta_attr = attrs["candidate_meta_json"]
        cands = (
            _json.loads(meta_attr.s.decode("utf-8"))
            if meta_attr.s
            else [_json.loads(b.decode("utf-8")) for b in meta_attr.strings]
        )
        for c_idx, cm in enumerate(cands):
            if cm.get("dialect") == "static_qdq_int8":
                qdq_choices[gid] = c_idx
                break
    assert any(v != 0 for v in qdq_choices.values())
    qdq_onnx, _ = materialize_onnx(pm, qdq_choices, check_model=True)
    got_qdq = ort.InferenceSession(
        qdq_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {inp_name: x.numpy()})[0]
    noise = ref - got_qdq
    sqnr = 10.0 * np.log10(max(float(np.sum(ref ** 2)), 1e-30) / max(float(np.sum(noise ** 2)), 1e-30))
    assert sqnr >= 30.0
    # Confirm distinct per-site activation quantization scales exist across the repeated blocks.
    init_map = {init.name: numpy_helper.to_array(init) for init in qdq_onnx.graph.initializer}
    for cn in qdq_onnx.graph.node:
        if cn.op_type == "Constant" and cn.output and cn.attribute and cn.attribute[0].name == "value":
            init_map[cn.output[0]] = numpy_helper.to_array(cn.attribute[0].t)
    q_scales = [
        float(np.asarray(v).reshape(-1)[0])
        for n in qdq_onnx.graph.node
        if n.op_type == "QuantizeLinear" and len(n.input) >= 2 and n.input[1] in init_map
        for v in (init_map[n.input[1]],)
        if np.asarray(v).size == 1
    ]
    assert len(set(round(s, 8) for s in q_scales)) >= 4

