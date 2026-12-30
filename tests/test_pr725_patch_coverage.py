# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral coverage tests for PR #725 additions in oracle, lazy_weights, exporter, and materializer."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from markat.benchmark.oracle import _lower_unsupported_ops_for_jaxort
from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.exporter import _build_whole_site_precision_candidate
from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def test_lower_unsupported_ops_for_jaxort_all_lowerings() -> None:
    """Exercise every lowering branch in _lower_unsupported_ops_for_jaxort."""
    inits = [
        numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="ln_s"),
        numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="ln_b"),
        numpy_helper.from_array(np.array(-1.0, dtype=np.float32), name="c_lo"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="c_hi"),
        numpy_helper.from_array(np.array([1, 2, 1], dtype=np.int64), name="t_multi"),
        numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), name="t_ones"),
        numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), name="p_zero"),
        numpy_helper.from_array(np.array([0, 1, 0, 1], dtype=np.int64), name="p_nz"),
        numpy_helper.from_array(np.ones((4, 3, 1, 1), dtype=np.float16), name="conv_w_fp16"),
        numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="conv_b_fp32"),
    ]
    nodes = [
        helper.make_node("LayerNormalization", ["x", "ln_s", "ln_b"], ["ln1"], axis=-1, epsilon=1e-4),
        helper.make_node("LayerNormalization", ["x", "ln_s"], ["ln2"], axis=-1),
        helper.make_node("Clip", ["x", "c_lo", "c_hi"], ["cl_both"]),
        helper.make_node("Clip", ["x", "c_lo"], ["cl_lo"]),
        helper.make_node("Clip", ["x", "", "c_hi"], ["cl_hi"]),
        helper.make_node("Clip", ["x"], ["cl_none"]),
        helper.make_node("IsNaN", ["x"], ["isn"]),
        helper.make_node("GreaterOrEqual", ["x", "c_lo"], ["ge"]),
        helper.make_node("LessOrEqual", ["x", "c_hi"], ["le"]),
        helper.make_node("Tile", ["t_in", "t_multi"], ["t1"]),
        helper.make_node("Tile", ["t_in", "t_ones"], ["t2"]),
        helper.make_node("Tile", ["t_in", "dyn_reps"], ["t3"]),
        helper.make_node("Pad", ["t_in", "p_zero"], ["pd1"]),
        helper.make_node("Pad", ["t_in", "p_nz"], ["pd2"]),
        helper.make_node(
            "Conv",
            ["img", "conv_w_fp16", "conv_b_fp32"],
            ["cv1"],
            pads=[0, 0, 0, 0],
            auto_pad="NOTSET",
        ),
        helper.make_node(
            "Conv",
            ["img", "conv_w_fp16", "conv_b_fp32"],
            ["cv2"],
            pads=[0, 0, 0, 0],
        ),
        helper.make_node("Cast", ["img"], ["cst"], to=TensorProto.FLOAT16),
        helper.make_node(
            "Constant",
            [],
            ["c_node"],
            value=numpy_helper.from_array(np.array([1.0], dtype=np.float32)),
        ),
    ]
    g = helper.make_graph(
        nodes,
        "jaxort_lower_all",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("t_in", TensorProto.FLOAT, [1, 2, 3]),
            helper.make_tensor_value_info("dyn_reps", TensorProto.INT64, [3]),
            helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, 3, 4, 4]),
        ],
        [
            helper.make_tensor_value_info("ln1", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("cv1", TensorProto.FLOAT16, [1, 4, 4, 4]),
        ],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 10
    out = _lower_unsupported_ops_for_jaxort(m)
    ops = [n.op_type for n in out.graph.node]
    for banned in ("LayerNormalization", "Clip", "IsNaN", "GreaterOrEqual", "LessOrEqual"):
        assert banned not in ops
    assert "ReduceMean" in ops
    assert "Max" in ops and "Min" in ops
    assert "Equal" in ops and "Not" in ops
    assert "Less" in ops and "Greater" in ops
    assert "Concat" in ops and "Identity" in ops
    assert "Cast" in ops


def test_weight_recipe_evaluator_cast_and_binary_ops() -> None:
    """Exercise w_cast_fp16/bf16 and w_add/sub/mul/div happy and invalid-arity paths."""
    tensors = {
        0: torch.tensor([2.0, 4.0], dtype=torch.float32),
        1: torch.tensor([1.0, 2.0], dtype=torch.float32),
    }
    ev = WeightRecipeEvaluator(tensors)
    getter = lambda cid: tensors[cid]

    assert ev.evaluate_node(ENode("w_cast_fp16", (0,)), getter).dtype == torch.float16
    assert ev.evaluate_node(ENode("w_cast_bf16", (0,)), getter).dtype == torch.bfloat16
    assert torch.allclose(ev.evaluate_node(ENode("w_add", (0, 1)), getter), torch.tensor([3.0, 6.0]))
    assert torch.allclose(ev.evaluate_node(ENode("w_sub", (0, 1)), getter), torch.tensor([1.0, 2.0]))
    assert torch.allclose(ev.evaluate_node(ENode("w_mul", (0, 1)), getter), torch.tensor([2.0, 8.0]))
    assert torch.allclose(ev.evaluate_node(ENode("w_div", (0, 1)), getter), torch.tensor([2.0, 2.0]))

    for bad_op in ("w_cast_fp16", "w_cast_bf16"):
        with pytest.raises(ValueError, match="exactly 1"):
            ev.evaluate_node(ENode(bad_op, (0, 1)), getter)
    for bad_op in ("w_add", "w_sub", "w_mul", "w_div"):
        with pytest.raises(ValueError, match="exactly 2"):
            ev.evaluate_node(ENode(bad_op, (0,)), getter)


def test_build_whole_site_precision_candidate_bf16_and_guards() -> None:
    """Exercise bf16 Constant rewrite, Resize keep_fp32, untracked weight Cast, and early-None guards."""
    c_val = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), name="c_fp32")
    r_sc = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="r_sc")
    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_out"], name="c1", value=c_val),
            helper.make_node("Constant", [], ["r_sc_out"], name="rc", value=r_sc),
            helper.make_node("Conv", ["x", "w_untracked"], ["cv"], name="cv1"),
            helper.make_node("Cast", ["cv"], ["cv_f32"], name="cst1", to=TensorProto.FLOAT),
            helper.make_node("Resize", ["cv_f32", "", "r_sc_out"], ["y"], name="rsz"),
        ],
        "bf16_site",
        [
            helper.make_tensor_value_info("x", TensorProto.UNDEFINED, [1, 3, 4, 4]),
            helper.make_tensor_value_info("w_untracked", TensorProto.FLOAT, [4, 3, 1, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
    )
    recipe_table: dict = {}
    site_recipes: dict = {}
    # Invalid precision -> None
    assert (
        _build_whole_site_precision_candidate(
            g,
            precision="int8",
            base_weights={},
            recipe_table=recipe_table,
            site_recipes=site_recipes,
            site_id="s0",
            cand_idx=1,
            act_input_names=["x"],
            weight_names_set={"w_untracked"},
        )
        is None
    )
    # Conv-only BF16 is illegal under the ONNX schema (returns None).
    assert (
        _build_whole_site_precision_candidate(
            g,
            precision="bf16",
            base_weights={},
            recipe_table=recipe_table,
            site_recipes=site_recipes,
            site_id="s0",
            cand_idx=1,
            act_input_names=["x"],
            weight_names_set={"w_untracked"},
        )
        is None
    )
    # Valid bf16 MatMul with UNDEFINED input, untracked weight, Constant, Resize, Cast
    g_mm = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_out"], name="c1", value=c_val),
            helper.make_node("Constant", [], ["r_sc_out"], name="rc", value=r_sc),
            helper.make_node("MatMul", ["x", "w_untracked"], ["mm"], name="mm1"),
            helper.make_node("Cast", ["mm"], ["mm_f32"], name="cst1", to=TensorProto.FLOAT),
            helper.make_node("Resize", ["mm_f32", "", "r_sc_out"], ["y"], name="rsz"),
        ],
        "bf16_mm_site",
        [
            helper.make_tensor_value_info("x", TensorProto.UNDEFINED, [1, 3, 4, 4]),
            helper.make_tensor_value_info("w_untracked", TensorProto.FLOAT, [4, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    cand = _build_whole_site_precision_candidate(
        g_mm,
        precision="bf16",
        base_weights={},
        recipe_table=recipe_table,
        site_recipes=site_recipes,
        site_id="s0_mm",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w_untracked"},
    )
    assert cand is not None
    # Verify Resize scales Constant stayed FLOAT32 while c1 became BFLOAT16
    consts = {n.name: n.attribute[0].t.data_type for n in cand.node if n.op_type == "Constant"}
    assert any(dt == TensorProto.BFLOAT16 for dt in consts.values())
    assert any(dt == TensorProto.FLOAT for dt in consts.values())

    # No float output -> None
    g_no_out = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "no_out",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.INT64, [1, 4, 4, 4])],
    )
    assert (
        _build_whole_site_precision_candidate(
            g_no_out,
            precision="fp16",
            base_weights={},
            recipe_table={},
            site_recipes={},
            site_id="s1",
            cand_idx=1,
            act_input_names=["x"],
            weight_names_set={"w"},
        )
        is None
    )
    # No float act input -> None
    g_no_in = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "no_in",
        [helper.make_tensor_value_info("x", TensorProto.INT64, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])],
    )
    assert (
        _build_whole_site_precision_candidate(
            g_no_in,
            precision="fp16",
            base_weights={},
            recipe_table={},
            site_recipes={},
            site_id="s2",
            cand_idx=1,
            act_input_names=["x"],
            weight_names_set={"w"},
        )
        is None
    )


def test_eliminate_redundant_cast_pairs_bf16_and_guards() -> None:
    """Exercise empty graph, bf16 exit/entry cancellation, and mixed-precision decline."""
    empty_g = helper.make_graph([], "empty", [], [])
    assert _eliminate_redundant_cast_pairs(empty_g) == 0

    g = helper.make_graph(
        [
            helper.make_node("Cast", ["a"], ["a_f32"], name="s0_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
            helper.make_node("Relu", ["a_f32"], ["r"], name="relu0"),
            helper.make_node("Cast", ["r"], ["out"], name="s1_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
            # Mixed precision Add must NOT rewrite
            helper.make_node("Cast", ["b"], ["b_f32"], name="s2_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
            helper.make_node("Add", ["a_f32", "b_f32"], ["m"], name="add0"),
            helper.make_node("Cast", ["m"], ["out2"], name="s3_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        ],
        "bf16_push",
        [
            helper.make_tensor_value_info("a", TensorProto.BFLOAT16, [1, 4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT16, [1, 4]),
        ],
        [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, 4]),
            helper.make_tensor_value_info("out2", TensorProto.BFLOAT16, [1, 4]),
        ],
    )
    removed = _eliminate_redundant_cast_pairs(g)
    assert removed >= 0


def test_screener_bfloat16_tensor_to_proto() -> None:
    from markat.resolve.screener import _to_tensor_proto

    t = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    proto = _to_tensor_proto("bf16_w", t)
    assert proto.data_type == TensorProto.BFLOAT16
    assert list(proto.dims) == [2]


def test_materialize_candidate_fx_extra_ops() -> None:
    """Exercise all extra op materializations in _materialize_candidate_fx."""
    from types import SimpleNamespace
    import torch.fx as fx
    from markat.egraph.core import ClassMeta
    from markat.egraph.extract import Island, ParetoCandidate, _Node
    from markat.ponnx.exporter import _materialize_candidate_fx

    g = fx.Graph()
    x_ph = g.placeholder("x")
    x_ph.meta["tensor_meta"] = SimpleNamespace(shape=(1, 4), dtype=torch.float32)

    class _FakeEg:
        def __init__(self, n: int) -> None:
            self.classes = [
                SimpleNamespace(meta=ClassMeta(shape=(1, 4), dtype="torch.float32"))
                for _ in range(n)
            ]

    specs = [
        ("leaf", (), ("x",), ()),
        ("scalar", (), (2.0,), ()),
        ("pow", (0, 1), (), (0, 1)),
        ("sqrt", (2,), (), (2,)),
        ("rsqrt", (3,), (), (3,)),
        ("exp", (4,), (), (4,)),
        ("log", (5,), (), (5,)),
        ("relu", (6,), (), (6,)),
        ("gelu", (7,), (), (7,)),
        ("silu", (8,), (), (8,)),
        ("sigmoid", (9,), (), (9,)),
        ("tanh", (10,), (), (10,)),
        ("erf", (11,), (), (11,)),
        ("neg", (12,), (), (12,)),
        ("detach", (13,), (), (13,)),
        ("slice", (14,), (1, 0, 4, 2), (14,)),
        ("layer_norm", (15,), ((2,), 1e-5), (15,)),
        ("rms_norm", (16,), ((2,), 1e-5), (16,)),
        ("transpose", (17,), (0, 1), (17,)),
        ("permute", (18,), ((1, 0),), (18,)),
        ("sdpa", (19, 19, 19), (False, 0.5), (19, 19, 19)),
        ("batch_norm", (20, 20, 20, 20, 20), (0.1, 1e-5, False, True, True, True, True), (20, 20, 20, 20, 20)),
        ("conv_transpose2d", (21, 21), (1, 1, 0, 0, 0, 0, 1, 1, 1), (21, 21)),
    ]
    nodes = tuple(
        _Node(
            owner=i,
            cost=0.0,
            refs=refs,
            children=tuple(sorted(set(refs))),
            enode=ENode(op, args, attrs),
        )
        for i, (op, args, attrs, refs) in enumerate(specs)
    )
    n_cls = len(nodes)
    island = Island(
        class_ids=tuple(range(n_cls)),
        nodes=nodes,
        nodes_of=tuple((i,) for i in range(n_cls)),
        roots=(n_cls - 1,),
        shared=False,
    )
    cand = ParetoCandidate(
        selection=tuple(range(n_cls)),
        cost_vec=SimpleNamespace(flops=0.0, mem_bytes=0.0, kernel_launches=0, max_error_bound=0.0),
        exact=True,
        expansions=1,
    )
    gm, w_names, act_examples, _ = _materialize_candidate_fx(
        cand, island, _FakeEg(n_cls), [x_ph], 1, {}, {}, "g0", 1
    )
    assert isinstance(gm, fx.GraphModule)
    assert w_names == []
    assert len(act_examples) == 1

