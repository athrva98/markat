# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for >2 GiB external-data materialization and FP16 RMSNorm FP32 fencing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from markat.backends import TargetBackendProfile
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
from markat.ponnx.exporter import _collect_fp16_norm_fp32_subgraph
from markat.ponnx.schema import CHOICE_SITE_OP
from markat.resolve.stage2 import _run_ort_outputs


def _build_tiny_linear_ponnx(dim: int = 32):
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.fc(x))

    torch.manual_seed(0)
    model = _Tiny().eval()
    x = torch.randn(2, dim)
    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=False,
    )
    return pm, x, model(x).detach().numpy()


def test_materialize_onnx_external_data_output_path_and_auto_spill(tmp_path: Path) -> None:
    """materialize_onnx writes external-data sidecar cleanly and checks file path without >2 GiB limit."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    out_p = tmp_path / "model.onnx"
    # Create a stale sidecar first to verify it gets replaced cleanly.
    stale_data = tmp_path / "model.onnx.data"
    stale_data.write_bytes(b"stale")

    m, rep = materialize_onnx(
        pm,
        {},
        output_path=out_p,
        external_data=None,
        external_data_threshold_bytes=1,  # Force auto-spill path deterministically.
        check_model=True,
    )
    assert rep.used_external_data is True
    assert rep.output_path == str(out_p)
    assert out_p.exists()
    assert stale_data.exists()
    assert stale_data.stat().st_size > 1024

    sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
    got = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0])
    assert np.allclose(got, ref, atol=1e-5)
    assert m.graph.initializer


def test_materialize_onnx_in_memory_check_via_external_sidecar_and_inline_save(tmp_path: Path) -> None:
    """In-memory check_model spills a clone when above threshold while preserving raw_data on returned proto."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    m_mem, rep_mem = materialize_onnx(
        pm,
        {},
        output_path=None,
        external_data_threshold_bytes=1,
        check_model=True,
    )
    assert rep_mem.used_external_data is True
    assert rep_mem.output_path is None
    # Returned proto must still hold inline raw_data (clone was spilled, not original).
    sess_mem = ort.InferenceSession(m_mem.SerializeToString(), providers=["CPUExecutionProvider"])
    got_mem = np.asarray(sess_mem.run(None, {sess_mem.get_inputs()[0].name: x.numpy()})[0])
    assert np.allclose(got_mem, ref, atol=1e-5)

    # Also cover explicit external_data=False inline save path.
    out_inline = tmp_path / "inline.onnx"
    _, rep_inline = materialize_onnx(
        pm,
        {},
        output_path=out_inline,
        external_data=False,
        check_model=True,
    )
    assert rep_inline.used_external_data is False
    assert out_inline.exists()
    assert not (tmp_path / "inline.onnx.data").exists()


def test_stage2_run_ort_outputs_external_data_path() -> None:
    """stage2._run_ort_outputs loads models above threshold via temp external-data sidecar."""
    pm, x, ref = _build_tiny_linear_ponnx(64)
    m, _ = materialize_onnx(pm, {}, check_model=True)
    in_name = m.graph.input[0].name
    outputs = _run_ort_outputs(
        m,
        {in_name: x.numpy()},
        providers=["CPUExecutionProvider"],
        external_data_threshold_bytes=1,
    )
    assert outputs is not None
    assert len(outputs) == 1
    assert np.allclose(outputs[0], ref, atol=1e-5)


def test_fp16_candidate_fences_rmsnorm_variance_reduction_in_fp32() -> None:
    """RMSNorm Pow->ReduceMean->Add(eps)->Sqrt->Reciprocal stays FP32 inside FP16 sites to prevent overflow."""

    class _InnerBlock(nn.Module):
        def __init__(self, dim: int = 32, eps: float = 1e-5) -> None:
            super().__init__()
            self.norm_w = nn.Parameter(torch.ones(dim))
            self.eps = eps
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.pow(2).mean(-1, keepdim=True)
            h = x * torch.reciprocal(torch.sqrt(var + self.eps)) * self.norm_w
            return self.proj(h)

    class _Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _InnerBlock()
            self.tail = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.tail(self.block(x))

    torch.manual_seed(0)
    model = _Outer().eval()
    # Residual magnitude > 25,000 overflows IEEE FP16 on x^2 (> 65,504).
    x = torch.randn(1, 4, 32) * 25000.0
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=True,
        precision_choices=("fp16",),
        max_k=4,
    )
    assert validate_ponnx(pm).valid

    groups = {}
    for nd in pm.graph.node:
        if nd.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in nd.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in nd.attribute if a.name == "candidates")
            if len(cands) >= 2:
                groups[gid] = cands

    assert groups
    rms_groups = [
        cands for cands in groups.values() if _collect_fp16_norm_fp32_subgraph(cands[0].node)[0]
    ]
    assert rms_groups, f"Expected RMSNorm inside a ChoiceSite, got {list(groups)}"
    for cands in rms_groups:
        fp32_idxs, fp32_consts = _collect_fp16_norm_fp32_subgraph(cands[0].node)
        assert fp32_idxs
        assert fp32_consts
        c1 = cands[1]
        # Verify exponent / eps constants feeding RMSNorm stayed FLOAT (not FLOAT16).
        const_map = {
            n.output[0]: a.t.data_type
            for n in c1.node
            if n.op_type == "Constant"
            for a in n.attribute
            if a.name == "value" and a.HasField("t")
        }
        pow_nodes = [n for n in c1.node if n.op_type == "Pow"]
        assert pow_nodes
        assert const_map[pow_nodes[0].input[1]] == TensorProto.FLOAT
        # Verify MatMul still runs in FP16 via weight cast recipe / Cast nodes.
        assert any(n.op_type == "Cast" for n in c1.node)

    m_fp16, _ = materialize_onnx(pm, {gid: 1 for gid in groups}, check_model=True)
    sess = ort.InferenceSession(m_fp16.SerializeToString(), providers=["CPUExecutionProvider"])
    got = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0])
    assert np.isfinite(got).all()
    assert np.allclose(got, ref, rtol=1e-2, atol=1e-2)

    # Direct unit test for Pow->ReduceMean->Sqrt (without Add(eps)) branch too.
    g_no_add = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Pow", ["x", "two"], ["p"]),
            helper.make_node("ReduceMean", ["p"], ["m"]),
            helper.make_node("Sqrt", ["m"], ["s"]),
            helper.make_node("Reciprocal", ["s"], ["r"]),
        ],
        "rms_no_add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 1])],
    )
    idxs2, consts2 = _collect_fp16_norm_fp32_subgraph(g_no_add.node)
    assert idxs2 == {1, 2, 3, 4}
    assert consts2 == {"two"}


def test_estimate_proto_bytes_and_exporter_output_path_auto_spill(
    tmp_path: Path, monkeypatch
) -> None:
    """estimate_proto_bytes counts inline payloads safely (skipping EXTERNAL) and export_ponnx auto-spills."""
    from markat.ponnx import exporter as exp_mod
    from markat.ponnx.materializer import estimate_proto_bytes

    t_ext = TensorProto(name="ext", data_type=TensorProto.FLOAT, dims=[4])
    t_ext.data_location = TensorProto.EXTERNAL
    t_flt = helper.make_tensor("flt", TensorProto.FLOAT, [2], [1.0, 2.0])
    inner_g = helper.make_graph([], "sub", [], [], initializer=[t_flt])
    n_attr = helper.make_node("Dummy", [], ["out"], g=inner_g, ts=[t_flt])
    m = helper.make_model(helper.make_graph([n_attr], "top", [], [], initializer=[t_ext]))
    # t_ext contributes 0; inner_g (8B) + ts[0] (8B) = 16B.
    assert estimate_proto_bytes(m) == 16

    monkeypatch.setattr(exp_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)

    class _Small(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    out_ponnx = tmp_path / "small.ponnx"
    _, rep = export_ponnx(_Small().eval(), (torch.randn(1, 16),), output_path=out_ponnx)
    assert out_ponnx.exists()
    assert rep.external_data_path is not None
    assert rep.external_data_path.exists()


def test_stage2_run_ort_outputs_external_data_error_paths_and_norm_mid_graph(monkeypatch) -> None:
    """Cover stage2 external-data failure paths and FP16 RMSNorm upcast when norm consumes an FP16 op."""
    import onnx as onnx_mod

    pm, x, _ = _build_tiny_linear_ponnx(16)
    m, _ = materialize_onnx(pm, {}, check_model=True)
    # Missing input name returns None on external-data path.
    assert (
        _run_ort_outputs(
            m,
            {"wrong_name": x.numpy()},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )
        is None
    )
    # Invalid model with inline tensor on external-data path hits session-exception fallback and returns None.
    bad_g = helper.make_graph(
        [helper.make_node("NonExistentOp", ["x", "dummy"], ["y"])],
        "bad",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[numpy_helper.from_array(np.ones((4,), dtype=np.float32), "dummy")],
    )
    bad_m = helper.make_model(bad_g)
    assert (
        _run_ort_outputs(
            bad_m,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )
        is None
    )
    # Unsaveable model propagates the I/O error instead of silently returning None.
    def _boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(onnx_mod, "save_model", _boom)
    with pytest.raises(RuntimeError, match="disk full"):
        _run_ort_outputs(
            m,
            {m.graph.input[0].name: x.numpy()},
            providers=["CPUExecutionProvider"],
            external_data_threshold_bytes=1,
        )

    # Also exercise MatMul -> RMSNorm inside a single ChoiceSite (upcast from FP16 MatMul output).
    from markat.ponnx.exporter import _build_whole_site_precision_candidate

    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Constant", [], ["eps"], value=numpy_helper.from_array(np.array(1e-5, np.float32), "eps")),
            helper.make_node("Constant", [], ["axes"], value=numpy_helper.from_array(np.array([-1], np.int64), "axes")),
            helper.make_node("MatMul", ["x", "w"], ["h"]),
            helper.make_node("Pow", ["h", "two"], ["p"]),
            helper.make_node("ReduceMean", ["p", "axes"], ["mean"]),
            helper.make_node("Add", ["mean", "eps"], ["meps"]),
            helper.make_node("Sqrt", ["meps"], ["sq"]),
            helper.make_node("Reciprocal", ["sq"], ["rc"]),
            helper.make_node("Mul", ["h", "rc"], ["y"]),
        ],
        "mid_norm",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    recipes: dict = {}
    site_recipes: dict = {}
    c1 = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={"w": torch.eye(4)},
        recipe_table=recipes,
        site_recipes=site_recipes,
        site_id="s0",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w"},
    )
    assert c1 is not None
    # Verify both upcast (fp16->fp32 into Pow) and downcast (fp32->fp16 out of Reciprocal) exist.
    cast_tos = [a.i for n in c1.node if n.op_type == "Cast" for a in n.attribute if a.name == "to"]
    assert TensorProto.FLOAT in cast_tos
    assert TensorProto.FLOAT16 in cast_tos
    # Also verify non-norm Pow (not feeding ReduceMean) stays FP16 (not fenced).
    g_plain_pow = helper.make_graph(
        [
            helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2.0, np.float32), "two")),
            helper.make_node("Pow", ["x", "two"], ["p"]),
            helper.make_node("Relu", ["p"], ["y"]),
        ],
        "plain_pow",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    assert _collect_fp16_norm_fp32_subgraph(g_plain_pow.node) == (set(), set())


def test_resolve_cache_stream_hash_for_large_proto(monkeypatch, tmp_path: Path) -> None:
    """_stream_model_hash / canonical_model_hash / CachedRuntimeOracle handle >2 GiB threshold."""
    import markat.ponnx.materializer as mat_mod
    from markat.benchmark.oracle import compute_latency_stats
    from markat.resolve.cache import (
        CachedRuntimeOracle,
        HardwareFingerprint,
        TimingCache,
        _stream_model_hash,
        canonical_model_hash,
    )

    # Include both raw_data initializer and float_data initializer to cover both branches.
    w_raw = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="w_raw")
    w_float = helper.make_tensor("w_float", TensorProto.FLOAT, [4], [1.0, 2.0, 3.0, 4.0], raw=False)
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w_raw"], ["m"]),
            helper.make_node("Add", ["m", "w_float"], ["y"]),
        ],
        "hash_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[w_raw, w_float],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])

    h_stream_1 = _stream_model_hash(m)
    h_stream_2 = _stream_model_hash(m)
    assert h_stream_1 == h_stream_2
    assert len(h_stream_1) == 64

    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    assert canonical_model_hash(m) == h_stream_1

    class _DummyOracle:
        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, model_path_or_proto, input_feed, warmup_iters=1, timed_iters=1, enable_profiling=False):
            self.calls += 1
            return compute_latency_stats([1.0, 1.0, 1.0], seed=0)

    inner = _DummyOracle()
    cache = TimingCache(cache_dir=tmp_path / "cache")
    fp = HardwareFingerprint.detect(ep_name="CPUExecutionProvider")
    cor = CachedRuntimeOracle(inner, cache, fingerprint=fp)
    feed = {"x": np.zeros((1, 4), dtype=np.float32)}
    s1 = cor.benchmark(m, feed)
    s2 = cor.benchmark(m, feed)
    assert s1.p50_ms == s2.p50_ms == 1.0
    assert inner.calls == 1
    assert cor.misses == 1
    assert cor.hits == 1


def test_ort_ep_oracle_spills_large_proto_to_external_data(monkeypatch) -> None:
    """OrtEpOracle.benchmark spills unserialized >2 GiB ModelProto to temp external data."""
    import markat.ponnx.materializer as mat_mod
    from markat.benchmark.oracle import OrtEpOracle

    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")
    g = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ort_ext_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[w],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])

    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    oracle = OrtEpOracle(providers=["CPUExecutionProvider"])
    stats = oracle.benchmark(m, {"x": np.ones((1, 4), dtype=np.float32)}, warmup_iters=1, timed_iters=2)
    assert stats.num_samples == 2
    assert stats.p50_ms >= 0.0


def test_stage2_check_model_safe_and_pipeline_external_data_save(monkeypatch, tmp_path: Path) -> None:
    """_check_model_safe and resolve_ponnx output_path spill >2 GiB models cleanly."""
    import markat.ponnx.materializer as mat_mod
    import markat.resolve.pipeline as pipe_mod
    import markat.resolve.stage2 as stage2_mod
    from markat.resolve.pipeline import resolve_ponnx
    from markat.resolve.stage2 import _check_model_safe

    pm, x, _ = _build_tiny_linear_ponnx(dim=16)
    m_plain, _ = materialize_onnx(pm, {
        next(a.s.decode() for a in n.attribute if a.name == "choice_group_id"): 0
        for n in pm.graph.node
        if n.op_type == CHOICE_SITE_OP
    })
    # Direct external-data branch in _check_model_safe
    _check_model_safe(m_plain, external_data_threshold_bytes=1)

    monkeypatch.setattr(mat_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(pipe_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(stage2_mod, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    out_onnx = tmp_path / "resolved_ext.onnx"
    sess_in = [vi.name for vi in m_plain.graph.input]
    res = resolve_ponnx(
        pm,
        backend="cpu",
        budget=2,
        input_feed={sess_in[0]: x.numpy()},
        warmup_iters=1,
        initial_iters=2,
        max_iters=2,
        output_path=out_onnx,
        cache_dir=tmp_path / "cache",
    )
    assert res.winning_model is not None
    assert out_onnx.exists()
    assert (tmp_path / "resolved_ext.onnx.data").exists()


def test_stage2_baseline_prec_seed_and_noisy_init_rejection() -> None:
    """Stage-2 evaluates c_uniform_base_prec and rejects noisy c_init with p > 0.05."""
    from markat.benchmark.oracle import compute_latency_stats
    from markat.ponnx import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.resolve.stage2 import _extract_baseline_prec_indices, resolve_whole_graph

    def _cg(op: str, tag: str):
        return helper.make_graph(
            [helper.make_node(op, ["x"], ["y"], name=f"{tag}_{op}")],
            f"c_{tag}",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )

    # Site A: 0=base(Relu), 1=struct(Sigmoid), 2=base_fp16(Identity), 3=struct_fp16(Tanh)
    # Site B: 0=base(Relu), 1=struct(Sigmoid), 2=fallback_prec(Identity), 3=struct_fp16(Tanh)
    node_a = make_choice_site_node(
        site_id="sa",
        choice_group_id="ga",
        candidates=[_cg("Relu", "a0"), _cg("Sigmoid", "a1"), _cg("Identity", "a2"), _cg("Tanh", "a3")],
        candidate_meta=[
            {"is_baseline": True},
            {"is_baseline": False},
            {"is_baseline": False, "precision": "fp16", "precision_source": "baseline"},
            {"is_baseline": False, "precision": "fp16", "precision_source": "structural"},
        ],
        inputs=["inp"],
        outputs=["mid"],
    )
    node_b = make_choice_site_node(
        site_id="sb",
        choice_group_id="gb",
        candidates=[_cg("Relu", "b0"), _cg("Sigmoid", "b1"), _cg("Identity", "b2"), _cg("Tanh", "b3")],
        candidate_meta=[
            {"is_baseline": True},
            {"is_baseline": False},
            {"is_baseline": False, "precision": "fp16"},
            {"is_baseline": False, "precision": "fp16", "precision_source": "structural"},
        ],
        inputs=["mid"],
        outputs=["out"],
    )
    g = helper.make_graph(
        [node_a, node_b],
        "bp_seed_test",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    # Also exercise edge cases of _extract_baseline_prec_indices: missing/invalid meta & non-dict & duplicate group
    extra_bad = helper.make_node(
        "ChoiceSite",
        ["mid"],
        ["mid2"],
        name="bad_site",
        domain=PONNX_DOMAIN,
        site_id="s_bad",
        choice_group_id="g_bad",
        candidate_meta_json=[b"not-json", b"[1, 2]"],
    )
    extra_nometa = helper.make_node(
        "ChoiceSite",
        ["mid"],
        ["mid3"],
        name="nometa_site",
        domain=PONNX_DOMAIN,
        site_id="s_nm",
        choice_group_id="g_nm",
    )
    extra_dup = helper.make_node(
        "ChoiceSite",
        ["mid"],
        ["mid4"],
        name="dup_site",
        domain=PONNX_DOMAIN,
        site_id="s_dup",
        choice_group_id="ga",
    )
    g_edge = helper.make_graph(
        [node_a, extra_dup, node_b, extra_bad, extra_nometa],
        "edge_test",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    # Note: node_b's idx=3 has precision_source=="baseline"? No, idx=2 has precision fallback only.
    bp_map = _extract_baseline_prec_indices(g_edge)
    assert bp_map == {"ga": 2, "gb": 2}

    pm = helper.make_model(
        g,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )

    class _SeedOracle:
        def benchmark(self, model, input_feed, warmup_iters=1, timed_iters=10, enable_profiling=False):
            ops = tuple(
                n.op_type for n in model.graph.node if n.name.startswith(("sa__", "sb__"))
            )
            # (0, 0) = (Relu, Relu): 10.0 ms stable
            # (1, 1) = (Sigmoid, Sigmoid) c_init: p50=9.9 ms but huge variance -> NOT significant!
            # (3, 3) = (Tanh, Tanh) c_uniform_top (struct_fp16): 12.0 ms (slower!)
            # (2, 2) = (Identity, Identity) c_uniform_base_prec (base_fp16): 4.0 ms (fastest!)
            if ops == ("Relu", "Relu"):
                return compute_latency_stats([10.0] * 10, seed=0)
            if ops == ("Sigmoid", "Sigmoid"):
                return compute_latency_stats([1.0, 2.0, 3.0, 9.8, 9.9, 9.9, 18.0, 19.0, 20.0, 21.0], seed=0)
            if ops == ("Tanh", "Tanh"):
                return compute_latency_stats([12.0] * 10, seed=0)
            if ops == ("Identity", "Identity"):
                return compute_latency_stats([4.0] * 10, seed=0)
            return compute_latency_stats([11.0] * 10, seed=0)

    stage1 = Stage1ScreeningResult(
        winner_choices={"ga": 1, "gb": 1},
        rankings={"ga": [1, 2, 3, 0], "gb": [1, 2, 3, 0]},
        relative_latency_shares={"ga": 0.5, "gb": 0.5},
    )
    res = resolve_whole_graph(
        pm,
        stage1,
        _SeedOracle(),
        {"inp": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=4,
        check_output_finite=False,
    )
    assert res.winning_choices == {"ga": 2, "gb": 2}
    assert res.winning_stats.p50_ms == 4.0
    assert res.fell_back_to_baseline is False

    # Verify noisy c_init alone (budget=2) is statistically rejected and falls back to baseline.
    res_noisy = resolve_whole_graph(
        pm,
        stage1,
        _SeedOracle(),
        {"inp": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=2,
        check_output_finite=False,
    )
    assert res_noisy.winning_choices == {"ga": 0, "gb": 0}
    assert res_noisy.fell_back_to_baseline is True


def test_unwrap_exported_program_copies_plain_get_attr_attributes() -> None:
    """_unwrap_exported_program copies non-param/buffer/constant get_attr targets (torch 2.13+)."""
    from types import SimpleNamespace
    import torch.fx as fx
    from markat.frontend.ingest import _unwrap_exported_program

    ep_mod = nn.Module()
    g = fx.Graph()
    x = g.placeholder("x")
    c_plain = g.get_attr("plain_const")
    c_nested = g.get_attr("holder.scale")
    c_tensor = g.get_attr("raw_tensor")
    add1 = g.call_function(torch.add, (x, c_tensor))
    mul1 = g.call_function(torch.mul, (add1, c_plain))
    mul2 = g.call_function(torch.mul, (mul1, c_nested))
    g.output(mul2)
    ep_gm = SimpleNamespace(
        graph=g,
        named_parameters=lambda: [],
        named_buffers=lambda: [],
        named_modules=lambda: [],
        plain_const=2.0,
        holder=SimpleNamespace(scale=3.0),
        raw_tensor=torch.tensor([1.0, 2.0]),
    )

    fake_ep = SimpleNamespace(
        module=lambda: ep_gm,
        constants={},
        call_spec=None,
    )
    gm = _unwrap_exported_program(fake_ep)
    out = gm(torch.tensor([3.0, 4.0]))
    assert torch.allclose(out, torch.tensor([24.0, 36.0]))

    # Missing attr on both root and ep_gm is skipped cleanly by our helper (then caught by FX).
    g_miss = fx.Graph()
    g_miss.output(g_miss.get_attr("does_not_exist"))
    ep_miss = SimpleNamespace(
        graph=g_miss,
        named_parameters=lambda: [],
        named_buffers=lambda: [],
        named_modules=lambda: [],
    )
    import pytest
    with pytest.raises(AttributeError, match="does_not_exist"):
        _unwrap_exported_program(SimpleNamespace(module=lambda: ep_miss, constants={}, call_spec=None))
    _ = ep_mod



