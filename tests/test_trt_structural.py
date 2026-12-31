# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for profiler-guided structural ONNX rewrites for TensorRT 10 (EPIC 21)."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F

from markat.ponnx.schema import make_choice_site_node, PONNX_DOMAIN, PONNX_OPSET_VERSION
from markat.ponnx.trt_structural import (
    build_trt_structural_variants,
    rewrite_gelu_erf_to_tanh,
    rewrite_grouped_depthwise_multiplier,
    rewrite_parallel_conv_reparam,
)
from markat.resolve.screener import screen_choice_groups


def _run_ort(graph: onnx.GraphProto, feed: dict[str, np.ndarray], weights: dict[str, torch.Tensor]) -> np.ndarray:
    g = onnx.GraphProto()
    g.CopyFrom(graph)
    existing = {i.name for i in g.initializer}
    for n in g.node:
        for inp in n.input:
            if inp in weights and inp not in existing:
                g.initializer.append(numpy_helper.from_array(weights[inp].detach().cpu().numpy(), name=inp))
                existing.add(inp)
    model = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return np.asarray(sess.run(None, feed)[0])


@pytest.mark.parametrize("groups,mult,k,stride,pad", [(48, 2, 7, 2, 3), (384, 2, 3, 1, 1)])
def test_grouped_depthwise_multiplier_split_bit_exact(
    groups: int, mult: int, k: int, stride: int, pad: int
) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, groups, 12, 12, dtype=torch.float32)
    w = torch.randn(groups * mult, 1, k, k, dtype=torch.float32)
    b = torch.randn(groups * mult, dtype=torch.float32)

    with torch.no_grad():
        ref = F.conv2d(x, w, b, stride=stride, padding=pad, groups=groups).numpy()

    g = helper.make_graph(
        [
            helper.make_node(
                "Conv",
                ["x", "w", "b"],
                ["y"],
                name="dw_mult",
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                dilations=[1, 1],
                group=groups,
            )
        ],
        "dw_src",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, groups, 12, 12])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, groups * mult, (12 + 2 * pad - k) // stride + 1, (12 + 2 * pad - k) // stride + 1])],
    )
    extra: dict[str, torch.Tensor] = {}
    rewritten = rewrite_grouped_depthwise_multiplier(
        g,
        base_weights={"w": w, "b": b},
        extra_outer_weights=extra,
        site_id="s0",
        cand_idx=1,
    )
    assert rewritten is not None
    convs = [n for n in rewritten.node if n.op_type == "Conv"]
    assert len(convs) == mult
    assert all(
        next(a.i for a in c.attribute if a.name == "group") == groups for c in convs
    )
    out = _run_ort(rewritten, {"x": x.numpy()}, {"w": w, "b": b, **extra})
    assert out.shape == ref.shape
    max_abs = float(np.max(np.abs(out - ref)))
    assert max_abs < 1e-4
    # Verify SQNR > 100 dB
    noise = float(np.sum((ref.astype(np.float64) - out.astype(np.float64)) ** 2))
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    sqnr = 120.0 if noise == 0.0 else 10.0 * np.log10(sig / noise)
    assert sqnr > 100.0

    # Non-matching conv (group=1) returns None.
    g_std = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], group=1)],
        "std",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])],
    )
    assert (
        rewrite_grouped_depthwise_multiplier(
            g_std,
            base_weights={"w": torch.randn(4, 4, 3, 3)},
            extra_outer_weights={},
            site_id="s0",
            cand_idx=1,
        )
        is None
    )


def test_parallel_conv_reparam_and_identity_skip_exact() -> None:
    torch.manual_seed(1)
    c = 8
    x = torch.randn(2, c, 10, 10, dtype=torch.float32)
    w3 = torch.randn(c, c, 3, 3, dtype=torch.float32)
    b3 = torch.randn(c, dtype=torch.float32)
    w1 = torch.randn(c, c, 1, 1, dtype=torch.float32)
    b1 = torch.randn(c, dtype=torch.float32)

    with torch.no_grad():
        ref_branch = (F.conv2d(x, w3, b3, padding=1) + F.conv2d(x, w1, b1, padding=0)).numpy()
        ref_id = (F.conv2d(x, w3, b3, padding=1) + x).numpy()

    g_branch = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w3", "b3"], ["c3"], strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1),
            helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], strides=[1, 1], pads=[0, 0, 0, 0], dilations=[1, 1], group=1),
            helper.make_node("Add", ["c3", "c1"], ["y"]),
        ],
        "mob_branch",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, c, 10, 10])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, c, 10, 10])],
    )
    extra: dict[str, torch.Tensor] = {}
    fused = rewrite_parallel_conv_reparam(
        g_branch,
        base_weights={"w3": w3, "b3": b3, "w1": w1, "b1": b1},
        extra_outer_weights=extra,
        site_id="s1",
        cand_idx=1,
    )
    assert fused is not None
    assert [n.op_type for n in fused.node] == ["Conv"]
    out_branch = _run_ort(fused, {"x": x.numpy()}, extra)
    np.testing.assert_allclose(out_branch, ref_branch, rtol=1e-4, atol=1e-4)

    g_id = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w3", "b3"], ["c3"], strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1),
            helper.make_node("Add", ["c3", "x"], ["y"]),
        ],
        "mob_id",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, c, 10, 10])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, c, 10, 10])],
    )
    extra_id: dict[str, torch.Tensor] = {}
    fused_id = rewrite_parallel_conv_reparam(
        g_id,
        base_weights={"w3": w3, "b3": b3},
        extra_outer_weights=extra_id,
        site_id="s2",
        cand_idx=1,
    )
    assert fused_id is not None
    assert [n.op_type for n in fused_id.node] == ["Conv"]
    out_id = _run_ort(fused_id, {"x": x.numpy()}, extra_id)
    np.testing.assert_allclose(out_id, ref_id, rtol=1e-4, atol=1e-4)


def test_gelu_erf_to_tanh_and_build_variants() -> None:
    # Decomposed Erf-GELU: (x * 0.5) * (1 + erf(x * 0.70710678))
    g_erf = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_half"], value=numpy_helper.from_array(np.array(0.5, dtype=np.float32), "c_half")),
            helper.make_node("Constant", [], ["c_one"], value=numpy_helper.from_array(np.array(1.0, dtype=np.float32), "c_one")),
            helper.make_node("Constant", [], ["c_inv"], value=numpy_helper.from_array(np.array(1.0 / np.sqrt(2.0), dtype=np.float32), "c_inv")),
            helper.make_node("Mul", ["x", "c_half"], ["xh"]),
            helper.make_node("Mul", ["x", "c_inv"], ["xi"]),
            helper.make_node("Erf", ["xi"], ["xe"]),
            helper.make_node("Add", ["c_one", "xe"], ["xa"]),
            helper.make_node("Mul", ["xh", "xa"], ["y"]),
        ],
        "erf_gelu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
    )
    rewritten = rewrite_gelu_erf_to_tanh(g_erf, site_id="sg", cand_idx=1)
    assert rewritten is not None
    ops = [n.op_type for n in rewritten.node]
    assert "Erf" not in ops
    assert "Tanh" in ops

    x = torch.randn(2, 16, dtype=torch.float32)
    ref = F.gelu(x, approximate="none").numpy()
    out = _run_ort(rewritten, {"x": x.numpy()}, {})
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)

    variants = build_trt_structural_variants(
        g_erf, base_weights={}, extra_outer_weights={}, site_id="sg", start_cand_idx=1
    )
    assert [tag for _, tag in variants] == ["gelu_erf_to_tanh"]


def test_screener_skips_trivial_single_candidate_group() -> None:
    c0 = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1 = helper.make_graph(
        [helper.make_node("Tanh", ["x"], ["y"])],
        "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g_single",
        candidates=[c0, c1],
        candidate_meta=[{}, {}],
        inputs=["in0"],
        outputs=["out0"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [node],
            "trivial",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )

    calls: list[int] = []

    class _SpyOracle:
        providers = ["CPUExecutionProvider"]

        def benchmark(self, *_a: object, **_kw: object) -> object:
            calls.append(1)
            raise AssertionError("Oracle must not be invoked for trivial 1-candidate group")

    res = screen_choice_groups(
        pm,
        _SpyOracle(),  # type: ignore[arg-type]
        None,
        candidate_indices_by_group={"g_single": [0]},
    )
    assert calls == []
    assert res.winner_choices == {"g_single": 0}
    assert res.rankings == {"g_single": [0]}
    assert res.rounds_run == {"g_single": 0}


def test_choice_partitioner_keeps_parallel_conv_and_export_ponnx_variants() -> None:
    import torch.nn as nn
    from markat.egraph.choice_partitioner import partition_choice_sites
    from markat.ponnx import export_ponnx, materialize_onnx

    class _ParallelAndDwModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw_mult = nn.Conv2d(16, 32, kernel_size=3, padding=1, groups=16)
            self.b3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
            self.b1 = nn.Conv2d(32, 32, kernel_size=1, padding=0)
            self.gelu = nn.GELU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw_mult(x)
            h = self.b3(h) + self.b1(h)
            return self.gelu(h)

    model = _ParallelAndDwModel().eval()
    gm = torch.fx.symbolic_trace(model)
    sites = partition_choice_sites(gm)
    # Parallel Conv+Conv+Add must land in the same ChoiceSite.
    assert any(
        any(str(n.target) == "b3" for n in s.nodes)
        and any(str(n.target) == "b1" for n in s.nodes)
        and any(n.op == "call_function" for n in s.nodes)
        for s in sites
    )

    x = torch.randn(1, 16, 8, 8, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(model, (x,), portable=True, max_k=8, num_workers=1)
    tags: set[str] = set()
    alt_choices: dict[str, int] = {}
    import json

    for node in pm.graph.node:
        if node.op_type == "ChoiceSite":
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
            metas = [json.loads(s.decode()) for s in ma.strings]
            alt_choices[gid] = 0
            for idx, m in enumerate(metas):
                tag = m.get("trt_structural")
                if tag:
                    tags.add(tag)
                    if alt_choices[gid] == 0:
                        alt_choices[gid] = idx

    assert "grouped_depthwise_split" in tags or "parallel_conv_reparam" in tags
    assert "gelu_erf_to_tanh" in tags
    mat, _ = materialize_onnx(pm, alt_choices)
    onnx.checker.check_model(mat)
    out = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat.graph.input[0].name: x.numpy()}
    )[0]
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)
