# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and end-to-end tests for v1.2 Rust e-graph structural rules and decomposed_attn lowering."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.backends import TargetBackendProfile
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import Island, ParetoCandidate, _Node
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import _materialize_candidate_fx, _ponnx_rule_names
from markat.ponnx.schema import CHOICE_SITE_OP, WEIGHT_RECIPE_OPS, WeightRecipe


def test_ponnx_rule_names_filters_unmaterializable_and_includes_v12_rules() -> None:
    """_ponnx_rule_names includes the 5 new v1.2 rules and excludes unmaterializable reverse idiom rules."""
    rules = set(_ponnx_rule_names())
    for expected in (
        "swiglu_horizontal_fuse",
        "geglu_horizontal_fuse",
        "layernorm_affine_absorption_linear",
        "layernorm_affine_absorption_linear_no_bias",
        "rmsnorm_affine_absorption_linear",
    ):
        assert expected in rules
    for excluded in (
        "rms_norm_to_decomposed_rms",
        "rope_to_decomposed_rope",
        "batched_sin_to_sinusoidal_pe_loop",
        "sdpa_to_block_sparse_attn",
        "linear_block_diag_to_block_linear",
    ):
        assert excluded not in rules


def test_w_matmul_recipe_evaluation_and_validation() -> None:
    """w_matmul is registered in WEIGHT_RECIPE_OPS and evaluates matrix products via WeightRecipeEvaluator."""
    assert "w_matmul" in WEIGHT_RECIPE_OPS
    recipe = WeightRecipe(op="w_matmul", inputs=("a", "b"), params={})
    assert recipe.op == "w_matmul"
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]])
    ev = WeightRecipeEvaluator({"a": a, "b": b})
    got = ev.evaluate_node(ENode("w_matmul", (0, 1)), lambda cid: a if cid == 0 else b)
    assert torch.allclose(got, torch.matmul(a, b))
    with pytest.raises(ValueError, match="w_matmul requires exactly 2 operands"):
        ev.evaluate_node(ENode("w_matmul", (0,)), lambda _cid: a)

    # Exercise materializer evaluation path for w_matmul and exporter w_transpose perm emission.
    from markat.ponnx.materializer import _evaluate_recipe_entry
    from markat.ponnx.schema import WeightRecipeTable

    table = WeightRecipeTable(
        recipes={
            "t_w": WeightRecipe(op="w_transpose", inputs=("b",), params={"perm": [1, 0]}),
            "m_w": WeightRecipe(op="w_matmul", inputs=("a", "b"), params={}),
        }
    )
    memo: dict[str, torch.Tensor] = {}
    name_to_id: dict[str, int] = {}
    assert torch.allclose(_evaluate_recipe_entry("m_w", table, ev, memo, name_to_id), torch.matmul(a, b))
    assert torch.allclose(_evaluate_recipe_entry("t_w", table, ev, memo, name_to_id), b.permute(1, 0))

    eg_tr = SimpleNamespace(
        classes={
            0: SimpleNamespace(meta=ClassMeta(shape=(3, 2), dtype=torch.float32, is_const=True)),
            1: SimpleNamespace(meta=ClassMeta(shape=(2, 3), dtype=torch.float32, is_const=True)),
        }
    )
    isl_tr = Island(
        class_ids=(0, 1),
        nodes=(
            _Node(0, 0.0, (), (), ENode("w_ref", (), ("b",))),
            _Node(1, 0.0, (0,), (0,), ENode("w_transpose", (0,), ((1, 0),))),
        ),
        nodes_of=((0,), (1,)),
        roots=(1,),
        shared=False,
    )
    cand_tr = ParetoCandidate(selection=(0, 1), cost_vec=(0.0, 0.0, 0.0, 0.0, 0.0), exact=True, expansions=0)
    recipes_out: dict[str, WeightRecipe] = {}
    _materialize_candidate_fx(cand_tr, isl_tr, eg_tr, (), 1, {"b": b}, recipes_out, "g0", 1)
    assert any(r.op == "w_transpose" and r.params == {"perm": [1, 0]} for r in recipes_out.values())


def test_decomposed_attn_materialization_modes_and_errors() -> None:
    """_materialize_candidate_fx lowers decomposed_attn with default scale, causal, float mask, bool mask, and validates shapes."""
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

    torch.manual_seed(0)
    q_t = torch.randn(1, 2, 4, 8)
    k_t = torch.randn(1, 2, 4, 8)
    v_t = torch.randn(1, 2, 4, 8)
    f_mask = torch.zeros(1, 1, 4, 4)
    f_mask[:, :, 0, 3] = -1e4
    b_mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    b_mask[:, :, 0, 3] = False

    g = fx.Graph()
    q_n = g.placeholder("q")
    k_n = g.placeholder("k")
    v_n = g.placeholder("v")
    m_n = g.placeholder("m")
    for n, t in ((q_n, q_t), (k_n, k_t), (v_n, v_t), (m_n, f_mask)):
        n.meta["val"] = torch.empty(t.shape, dtype=t.dtype)

    base_meta = ClassMeta(shape=(1, 2, 4, 8), dtype=torch.float32)
    eg = SimpleNamespace(
        classes={
            0: SimpleNamespace(meta=base_meta),
            1: SimpleNamespace(meta=base_meta),
            2: SimpleNamespace(meta=base_meta),
            3: SimpleNamespace(meta=ClassMeta(shape=(1, 1, 4, 4), dtype=torch.float32)),
        }
    )

    # 1. Causal, implicit scale
    nodes_c = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("q",))),
        _Node(1, 0.0, (), (), ENode("leaf", (), ("k",))),
        _Node(2, 0.0, (), (), ENode("leaf", (), ("v",))),
        _Node(3, 1.0, (0, 1, 2), (0, 1, 2), ENode("decomposed_attn", (0, 1, 2), (True, None))),
    ]
    sub_c, _, _, _ = _materialize_candidate_fx(
        _mk_cand(4), _mk_island(nodes_c, (3,)), eg, (q_n, k_n, v_n), 1, {}, {}, "g0", 1,
    )
    assert torch.allclose(sub_c(q_t, k_t, v_t), F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True), atol=1e-5)

    # 2. Explicit float mask + explicit scale
    nodes_f = [
        _Node(0, 0.0, (), (), ENode("leaf", (), ("q",))),
        _Node(1, 0.0, (), (), ENode("leaf", (), ("k",))),
        _Node(2, 0.0, (), (), ENode("leaf", (), ("v",))),
        _Node(3, 0.0, (), (), ENode("leaf", (), ("m",))),
        _Node(4, 1.0, (0, 1, 2, 3), (0, 1, 2, 3), ENode("decomposed_attn", (0, 1, 2, 3), (False, 0.25))),
    ]
    eg_f = SimpleNamespace(classes={**eg.classes, 4: SimpleNamespace(meta=base_meta)})
    sub_f, _, _, _ = _materialize_candidate_fx(
        _mk_cand(5), _mk_island(nodes_f, (4,)), eg_f, (q_n, k_n, v_n, m_n), 1, {}, {}, "g0", 1,
    )
    assert torch.allclose(
        sub_f(q_t, k_t, v_t, f_mask),
        F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=f_mask, scale=0.25),
        atol=1e-5,
    )

    # 3. Boolean mask
    m_n.meta["val"] = torch.empty(b_mask.shape, dtype=torch.bool)
    eg_b = SimpleNamespace(
        classes={
            **eg.classes,
            3: SimpleNamespace(meta=ClassMeta(shape=(1, 1, 4, 4), dtype=torch.bool)),
            4: SimpleNamespace(meta=base_meta),
        }
    )
    sub_b, _, _, _ = _materialize_candidate_fx(
        _mk_cand(5), _mk_island(nodes_f, (4,)), eg_b, (q_n, k_n, v_n, m_n), 1, {}, {}, "g0", 1,
    )
    assert torch.allclose(
        sub_b(q_t, k_t, v_t, b_mask),
        F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=b_mask, scale=0.25),
        atol=1e-5,
    )

    # 4. Missing head_dim / causal seq_len raises ValueError
    eg_bad = SimpleNamespace(
        classes={
            0: SimpleNamespace(meta=ClassMeta(shape=None, dtype=torch.float32)),
            1: SimpleNamespace(meta=ClassMeta(shape=None, dtype=torch.float32)),
            2: SimpleNamespace(meta=base_meta),
            3: SimpleNamespace(meta=base_meta),
        }
    )
    with pytest.raises(ValueError, match="head_dim scale"):
        _materialize_candidate_fx(
            _mk_cand(4), _mk_island(nodes_c, (3,)), eg_bad, (q_n, k_n, v_n), 1, {}, {}, "g0", 1,
        )
    nodes_c_sc = [*nodes_c[:3], _Node(3, 1.0, (0, 1, 2), (0, 1, 2), ENode("decomposed_attn", (0, 1, 2), (True, 0.25)))]
    with pytest.raises(ValueError, match="causal mask shape"):
        _materialize_candidate_fx(
            _mk_cand(4), _mk_island(nodes_c_sc, (3,)), eg_bad, (q_n, k_n, v_n), 1, {}, {}, "g0", 1,
        )


def test_swiglu_geglu_and_linear_norm_affine_ponnx_ort_parity() -> None:
    """SwiGLU, GeGLU, RMSNorm->Linear, and LayerNorm->Linear export valid structural .ponnx candidates with exact ORT parity."""

    class _SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(16)
            self.gate = nn.Linear(16, 32, bias=False)
            self.up = nn.Linear(16, 32, bias=False)
            self.down = nn.Linear(32, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return self.down(F.silu(self.gate(h)) * self.up(h))

    class _GeGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(16)
            self.gate = nn.Linear(16, 32, bias=True)
            self.up = nn.Linear(16, 32, bias=True)
            self.down = nn.Linear(32, 16, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return self.down(F.gelu(self.gate(h)) * self.up(h))

    torch.manual_seed(0)
    x = torch.randn(1, 4, 16)
    for mod in (_SwiGLU().eval(), _GeGLU().eval()):
        with torch.no_grad():
            ref = mod(x).numpy()
        pm, rep = export_ponnx(
            mod,
            (x,),
            target_profile=TargetBackendProfile.tensorrt_orin(),
            enable_precision_choices=False,
            max_k=4,
        )
        assert validate_ponnx(pm).valid
        groups: dict[str, int] = {}
        for nd in pm.graph.node:
            if nd.op_type == CHOICE_SITE_OP:
                gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
                cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
                if len(cands) >= 2:
                    groups[gid] = len(cands)
        assert rep.choice_site_count >= 1
        assert groups, f"Expected structural Pareto alternatives for {type(mod).__name__}"
        for choice_idx in range(max(groups.values())):
            sel = {g: min(choice_idx, n - 1) for g, n in groups.items()}
            mat, _ = materialize_onnx(pm, sel, check_model=True)
            sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
            got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
            assert np.allclose(got, ref, atol=1e-4), f"{type(mod).__name__} c{choice_idx} max_diff={np.max(np.abs(got-ref))}"


def test_precision_slots_never_starved_by_structural_candidates_and_max_k_2() -> None:
    """Structural Pareto candidates must never evict FP16 precision candidates."""
    import json

    class _SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(16)
            self.gate = nn.Linear(16, 32, bias=False)
            self.up = nn.Linear(16, 32, bias=False)
            self.down = nn.Linear(32, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            return self.down(F.silu(self.gate(h)) * self.up(h))

    torch.manual_seed(0)
    mod = _SwiGLU().eval()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        ref = mod(x).numpy()

    pm4, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=4,
    )
    assert validate_ponnx(pm4).valid
    sites = [nd for nd in pm4.graph.node if nd.op_type == CHOICE_SITE_OP]
    assert sites
    found_both = False
    for nd in sites:
        meta = [json.loads(s.decode()) for s in next(a.strings for a in nd.attribute if a.name == "candidate_meta_json")]
        sources = {m.get("precision_source") for m in meta if m.get("precision") == "fp16"}
        assert "baseline" in sources, f"FP16 starved on {nd.name}: meta={meta}"
        if "structural" in sources:
            found_both = True
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            assert len(cands) == 4
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            for ci in range(len(cands)):
                mat, _ = materialize_onnx(pm4, {gid: ci}, check_model=True)
                sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
                got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
                assert np.allclose(got, ref, atol=5e-2)
    assert found_both, "Expected at least one site with both baseline and structural FP16 candidates"

    # max_k=2 must reserve the single alt slot for base_graph FP16.
    pm2, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=2,
    )
    assert validate_ponnx(pm2).valid
    for nd in pm2.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            meta2 = [json.loads(s.decode()) for s in next(a.strings for a in nd.attribute if a.name == "candidate_meta_json")]
            assert len(meta2) == 2
            assert meta2[1].get("precision") == "fp16"
            assert meta2[1].get("precision_source") == "baseline"

    # max_k=3 with two precisions exercises the outer/inner max_k saturation breaks.
    pm3, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16", "bf16"),
        max_k=3,
    )
    assert validate_ponnx(pm3).valid

    # static_qdq with calibration_data exercises internal activation range collection.
    pm_q, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.openvino_ep_cpu(),
        enable_precision_choices=True,
        precision_choices=("int8_static_qdq",),
        calibration_data=[x],
        max_k=4,
    )
    assert validate_ponnx(pm_q).valid

    # A 2-site model with >=2 structural alts under max_k=4, fp16 hits struct_cap break.
    class _MultiSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = nn.RMSNorm(16)
            self.g1 = nn.Linear(16, 16, bias=False)
            self.u1 = nn.Linear(16, 16, bias=False)
            self.d1 = nn.Linear(16, 16, bias=False)
            self.g2 = nn.Linear(16, 16, bias=False)
            self.u2 = nn.Linear(16, 16, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.n1(z)
            a = self.d1(F.silu(self.g1(h)) * self.u1(h))
            return F.silu(self.g2(a)) * self.u2(a)

    pm_ms, _ = export_ponnx(
        _MultiSwiGLU().eval(),
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=4,
    )
    assert validate_ponnx(pm_ms).valid

    # max_k=2 with two precisions exercises inner max_k break.
    pm_inner, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16", "bf16"),
        max_k=2,
    )
    assert validate_ponnx(pm_inner).valid

    # _collect_onnx_internal_activation_ranges skips names already present in initializer.
    from onnx import helper, numpy_helper
    from markat.ponnx.exporter import _collect_onnx_internal_activation_ranges

    g_init = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["h"]),
            helper.make_node("MatMul", ["h", "w"], ["y"]),
        ],
        "g_init",
        [helper.make_tensor_value_info("x", 1, [1, 2])],
        [helper.make_tensor_value_info("y", 1, [1, 2])],
        initializer=[numpy_helper.from_array(np.eye(2, dtype=np.float32), name="w")],
    )
    got_r = _collect_onnx_internal_activation_ranges(
        g_init, ("x",), {"x": [np.ones((1, 2), dtype=np.float32)]}, {}, 17
    )
    assert "h" in got_r


def test_structural_candidate_output_type_mismatch_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A structural candidate whose output elem_type differs from baseline is dropped cleanly."""
    from onnx import TensorProto
    import markat.ponnx.exporter as exp_mod

    orig_export = exp_mod._export_subgraph_to_onnx

    def _patched_export(*args, **kwargs):
        graph = orig_export(*args, **kwargs)
        prefix = args[5] if len(args) > 5 else kwargs.get("prefix", "")
        if not str(prefix).endswith("_c0"):
            graph.output[0].type.tensor_type.elem_type = TensorProto.INT64
        return graph

    monkeypatch.setattr(exp_mod, "_export_subgraph_to_onnx", _patched_export)

    class _SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 16, bias=False)
            self.up = nn.Linear(8, 16, bias=False)
            self.down = nn.Linear(16, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(F.silu(self.gate(x)) * self.up(x))

    torch.manual_seed(0)
    mod = _SwiGLU().eval()
    x = torch.randn(1, 2, 8)
    pm, _ = export_ponnx(
        mod,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=False,
        max_k=4,
    )
    assert validate_ponnx(pm).valid
    assert all(
        len(next(a.graphs for a in nd.attribute if a.name == "candidates")) == 1
        for nd in pm.graph.node
        if nd.op_type == CHOICE_SITE_OP
    )
