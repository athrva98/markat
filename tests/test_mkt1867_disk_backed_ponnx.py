# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MKT-1867 zero-copy disk-backed external-data .ponnx workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from markat.backends import TargetBackendProfile
from markat.benchmark.oracle import OrtEpOracle, compute_latency_stats
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    export_ponnx,
    make_choice_site_node,
    materialize_onnx,
    validate_ponnx,
)
from markat.ponnx.external_data import (
    DISK_BACKED_WEIGHT_THRESHOLD_BYTES,
    DiskBackedWorkspace,
    ExternalWeightStore,
    collect_external_locations,
    make_external_tensor_proto,
    model_has_external_tensors,
    model_total_weight_bytes,
    parse_external_data_info,
    stream_external_tensor_to_hash,
    tensor_proto_to_torch,
    torch_tensor_to_proto,
    torch_tensor_to_raw_bytes,
    write_model_external_streaming,
    write_torch_weights_external,
)
from markat.resolve import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    TimingCache,
    canonical_model_hash,
    extract_choice_group_candidates,
    resolve_ponnx,
)
from markat.resolve.screener import Stage1ScreeningResult, screen_choice_groups
from markat.resolve.stage2 import _check_model_safe, _run_ort_outputs, resolve_whole_graph


class _TwoLayerMLP(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _export_disk_ponnx(
    tmp_path: Path,
    *,
    dim: int = 32,
    enable_precision: bool = True,
    precision_choices: tuple[str, ...] = ("fp16",),
) -> tuple[Path, Path, torch.Tensor, np.ndarray]:
    torch.manual_seed(7)
    model = _TwoLayerMLP(dim=dim).eval()
    x = torch.randn(2, dim)
    with torch.no_grad():
        ref = model(x).numpy()
    ponnx_path = tmp_path / "model.ponnx"
    ext_path = tmp_path / "model.ponnx.data"
    _, report = export_ponnx(
        model,
        (x,),
        target_profile=TargetBackendProfile.tensorrt_orin(),
        enable_precision_choices=enable_precision,
        precision_choices=precision_choices,
        max_k=4,
        external_data_path=ext_path,
        output_path=ponnx_path,
    )
    assert report.external_data_path == ext_path
    assert ponnx_path.is_file()
    assert ext_path.is_file()
    assert validate_ponnx(ponnx_path).valid
    return ponnx_path, ext_path, x, ref


def test_parse_external_data_info_and_validation_errors() -> None:
    inline = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), name="w_in")
    assert parse_external_data_info(inline) is None

    valid = make_external_tensor_proto("w", TensorProto.FLOAT, [2, 2], "weights.data", 16, 16)
    assert parse_external_data_info(valid) == ("weights.data", 16, 16)

    missing_loc = TensorProto(name="m", data_type=TensorProto.FLOAT, dims=[2])
    missing_loc.data_location = TensorProto.EXTERNAL
    with pytest.raises(ValueError, match="missing 'location'"):
        parse_external_data_info(missing_loc)

    bad_abs = make_external_tensor_proto("a", TensorProto.FLOAT, [2], "/abs/path.data", 0, 8)
    with pytest.raises(ValueError, match="unsafe location"):
        parse_external_data_info(bad_abs)

    bad_trav = make_external_tensor_proto("t", TensorProto.FLOAT, [2], "../up.data", 0, 8)
    with pytest.raises(ValueError, match="unsafe location"):
        parse_external_data_info(bad_trav)

    bad_off = make_external_tensor_proto("o", TensorProto.FLOAT, [2], "ok.data", -4, 8)
    with pytest.raises(ValueError, match="negative offset"):
        parse_external_data_info(bad_off)

    bad_len = make_external_tensor_proto("l", TensorProto.FLOAT, [2], "ok.data", 0, -1)
    with pytest.raises(ValueError, match="negative length"):
        parse_external_data_info(bad_len)


def test_external_tensor_roundtrip_dtypes_and_error_paths(tmp_path: Path) -> None:
    weights: dict[str, torch.Tensor] = {
        "bf16": torch.tensor([1.0, -2.5, 3.25], dtype=torch.bfloat16),
        "bool": torch.tensor([True, False, True], dtype=torch.bool),
        "empty": torch.empty((0, 4), dtype=torch.float32),
        "fp16": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16),
        "fp32": torch.tensor([0.5, -1.5, 2.5], dtype=torch.float32),
        "i8": torch.tensor([-5, 0, 12], dtype=torch.int8),
    }
    ext_path = tmp_path / "weights.data"
    descriptors = write_torch_weights_external(weights, ext_path)
    assert len(descriptors) == len(weights)
    assert all(d.data_location == TensorProto.EXTERNAL for d in descriptors)
    assert all(not d.raw_data for d in descriptors)

    for desc in descriptors:
        got = tensor_proto_to_torch(desc, base_dir=tmp_path)
        expected = weights[desc.name]
        assert got.dtype == expected.dtype
        assert tuple(got.shape) == tuple(expected.shape)
        assert torch.equal(got, expected)

    # Read-to-EOF when length metadata is omitted.
    last_desc = TensorProto()
    last_desc.CopyFrom(descriptors[-1])
    keep = [e for e in last_desc.external_data if e.key != "length"]
    del last_desc.external_data[:]
    last_desc.external_data.extend(keep)
    assert torch.equal(tensor_proto_to_torch(last_desc, base_dir=tmp_path), weights[last_desc.name])

    # Inline bfloat16 (raw_data + float_data fallback) roundtrip.
    bf_tp = torch_tensor_to_proto("bf_inline", weights["bf16"])
    assert bf_tp.data_type == TensorProto.BFLOAT16
    assert torch.equal(tensor_proto_to_torch(bf_tp), weights["bf16"])
    bf_nonraw = TensorProto(name="bf_nr", data_type=TensorProto.BFLOAT16, dims=[2])
    bf_nonraw.int32_data.extend([0x3F80, 0x4000])
    assert tensor_proto_to_torch(bf_nonraw).dtype == torch.bfloat16

    # Error branches.
    with pytest.raises(ValueError, match="Unsupported torch dtype"):
        torch_tensor_to_raw_bytes(torch.tensor([1 + 2j], dtype=torch.complex64))
    with pytest.raises(ValueError, match="without a base_dir"):
        tensor_proto_to_torch(descriptors[0], base_dir=None)
    bad_dt = make_external_tensor_proto("u", TensorProto.COMPLEX64, [1], "weights.data", 0, 8)
    with pytest.raises(ValueError, match="Unsupported ONNX data_type"):
        tensor_proto_to_torch(bad_dt, base_dir=tmp_path)
    trunc = make_external_tensor_proto("tr", TensorProto.FLOAT, [100], "weights.data", 0, 10**6)
    with pytest.raises(ValueError, match="truncated"):
        tensor_proto_to_torch(trunc, base_dir=tmp_path)


def test_model_external_inspection_and_streaming_save(tmp_path: Path) -> None:
    ext_file = tmp_path / "src.data"
    raw_w = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).tobytes()
    ext_file.write_bytes(raw_w)

    t_ext = make_external_tensor_proto("w_ext", TensorProto.FLOAT, [2, 2], "src.data", 0, len(raw_w))
    t_ext_nolen = TensorProto(name="w_nolen", data_type=TensorProto.FLOAT, dims=[2, 2])
    t_ext_nolen.data_location = TensorProto.EXTERNAL
    e = t_ext_nolen.external_data.add()
    e.key, e.value = "location", "src.data"
    t_ext_missing = make_external_tensor_proto("w_miss", TensorProto.FLOAT, [2], "missing.data", 0, 8)
    t_ext_miss_nolen = TensorProto(name="w_miss2", data_type=TensorProto.FLOAT, dims=[2])
    t_ext_miss_nolen.data_location = TensorProto.EXTERNAL
    em = t_ext_miss_nolen.external_data.add()
    em.key, em.value = "location", "missing.data"
    t_inline = helper.make_tensor("b", TensorProto.FLOAT, [2], [1.0, 2.0], raw=False)

    sub_g = helper.make_graph([], "sub", [], [], initializer=[t_ext])
    node_attrs = helper.make_node("Dummy", [], ["z"], t=t_ext, ts=[t_inline], g=sub_g, gs=[sub_g])
    plain_g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "plain", [], [], initializer=[t_inline])
    assert model_has_external_tensors(plain_g) is False

    g_nested_t = helper.make_graph([helper.make_node("D", [], ["y"], t=t_ext)], "nt", [], [])
    g_nested_ts = helper.make_graph([helper.make_node("D", [], ["y"], ts=[t_ext])], "nts", [], [])
    g_nested_g = helper.make_graph([helper.make_node("D", [], ["y"], g=sub_g)], "ng", [], [])
    g_nested_gs = helper.make_graph([helper.make_node("D", [], ["y"], gs=[sub_g])], "ngs", [], [])
    for sub in (g_nested_t, g_nested_ts, g_nested_g, g_nested_gs):
        assert model_has_external_tensors(sub) is True

    m_inspect = helper.make_model(
        helper.make_graph(
            [node_attrs],
            "top",
            [],
            [],
            initializer=[t_ext_nolen, t_ext_miss_nolen, t_inline],
        )
    )
    assert collect_external_locations(m_inspect.graph) == ["missing.data", "src.data"]
    assert model_total_weight_bytes(m_inspect, base_dir=tmp_path) >= len(raw_w)

    # stream_external_tensor_to_hash handles inline / missing / valid cleanly.
    import hashlib

    assert stream_external_tensor_to_hash(hashlib.sha256(), t_inline, tmp_path) is False
    assert stream_external_tensor_to_hash(hashlib.sha256(), t_ext_missing, tmp_path) is False
    h1 = hashlib.sha256()
    assert stream_external_tensor_to_hash(h1, t_ext, tmp_path) is True
    assert h1.hexdigest() == hashlib.sha256(raw_w).hexdigest()
    h2 = hashlib.sha256()
    assert stream_external_tensor_to_hash(h2, t_ext_nolen, tmp_path) is True
    assert h2.hexdigest() == h1.hexdigest()

    # write_model_external_streaming combines external + inline into one self-contained sidecar.
    g_stream = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w_ext"], ["m"]),
            helper.make_node("Add", ["m", "b"], ["y"]),
        ],
        "stream_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[t_ext, t_inline],
    )
    m_stream = helper.make_model(g_stream, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    out_onnx = tmp_path / "self_contained.onnx"
    with pytest.raises(ValueError, match="without source_dir"):
        write_model_external_streaming(m_stream, tmp_path / "fail.onnx", source_dir=None)
    assert not list(tmp_path.glob(".fail.onnx.*.tmp"))

    data_path = write_model_external_streaming(m_stream, out_onnx, source_dir=tmp_path)
    assert data_path == tmp_path / "self_contained.onnx.data"
    assert data_path.stat().st_size == len(raw_w) + 8
    onnx.checker.check_model(str(out_onnx))
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": np.array([[1.0, 1.0]], dtype=np.float32)})[0]
    assert np.allclose(got, np.array([[5.0, 8.0]], dtype=np.float32))

    # Streaming with missing length metadata also works.
    m_nolen = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w_nolen"], ["y"])],
            "nl",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[t_ext_nolen],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    out_nl = tmp_path / "nl.onnx"
    write_model_external_streaming(m_nolen, out_nl, source_dir=tmp_path)
    onnx.checker.check_model(str(out_nl))


def test_external_weight_store_recipes_and_caching(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    derived_dir = tmp_path / "derived"
    base_dir.mkdir()
    derived_dir.mkdir()
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    b = torch.tensor([0.5, -0.5], dtype=torch.float32)
    s = torch.tensor([2.0, 3.0], dtype=torch.float32)
    var = torch.tensor([1.0, 4.0], dtype=torch.float32)
    ext_descs = write_torch_weights_external({"w": w, "b": b, "s": s, "var": var}, base_dir / "b.data")

    const_node = helper.make_node(
        "Constant",
        [],
        ["c_one"],
        value=numpy_helper.from_array(np.array([1.0, 1.0], dtype=np.float32), "c_one"),
    )
    graph = helper.make_graph([const_node], "g", [], [], initializer=ext_descs)

    store = ExternalWeightStore(
        graph,
        base_dir=base_dir,
        base_weights={
            "np_w": np.array([1.0, 2.0], dtype=np.float32),
            "tp_w": numpy_helper.from_array(np.array([3.0, 4.0], dtype=np.float32), "tp_w"),
            "t_w": torch.tensor([5.0, 6.0], dtype=torch.float32),
        },
        derived_path=derived_dir / "recipes.data",
    )
    assert store.derived_location == "recipes.data"
    assert store.has("w") is True
    assert store.has("c_one") is True
    assert store.has("missing") is False
    assert store.get_proto("w").data_location == TensorProto.EXTERNAL
    assert torch.allclose(store.get_torch("np_w"), torch.tensor([1.0, 2.0]))
    assert torch.allclose(store.get_torch("tp_w"), torch.tensor([3.0, 4.0]))
    assert torch.allclose(store.get_torch("t_w"), torch.tensor([5.0, 6.0]))

    with pytest.raises(TypeError, match="Unsupported weight tensor type"):
        ExternalWeightStore(graph, base_weights={"bad": "nope"})
    with pytest.raises(KeyError):
        store.get_proto("missing")
    with pytest.raises(KeyError):
        store.get_torch("missing")

    table = WeightRecipeTable(
        recipes={
            "r_ref": WeightRecipe(op="w_ref", inputs=("w",)),
            "r_fp16": WeightRecipe(op="w_cast_fp16", inputs=("w",)),
            "r_bf16": WeightRecipe(op="w_cast_bf16", inputs=("w",)),
            "r_neg": WeightRecipe(op="w_neg", inputs=("b",)),
            "r_mm": WeightRecipe(op="w_matmul", inputs=("w", "w")),
            "r_add": WeightRecipe(op="w_add", inputs=("b", "c_one")),
            "r_sub": WeightRecipe(op="w_sub", inputs=("b", "c_one")),
            "r_mul": WeightRecipe(op="w_mul", inputs=("b", "c_one")),
            "r_div": WeightRecipe(op="w_div", inputs=("b", "s")),
            "r_scale": WeightRecipe(op="w_scale", inputs=("w", "s"), params={"axis": 0}),
            "r_cat": WeightRecipe(op="w_cat", inputs=("w", "w"), params={"axis": 0}),
            "r_bn": WeightRecipe(op="w_fold_bn", inputs=("w", "s", "var"), params={"eps": 1e-5}),
            "r_svdu": WeightRecipe(op="w_svd_u", inputs=("w",), params={"rank": 1}),
            "r_svdv": WeightRecipe(op="w_svd_v", inputs=("w",), params={"rank": 1}),
            "r_reshape": WeightRecipe(op="w_reshape", inputs=("w",), params={"shape": [4]}),
            "r_trans": WeightRecipe(op="w_transpose", inputs=("w",), params={"perm": [1, 0]}),
            "r_q": WeightRecipe(op="w_quant_int8", inputs=("w",), params={"axis": 0, "qdq_safe": True}),
            "r_qs": WeightRecipe(op="w_quant_int8_scale", inputs=("w",), params={"axis": 0, "qdq_safe": True}),
            "r_bshift": WeightRecipe(op="w_bias_shift", inputs=("b", "c_one")),
            "r_cyc_a": WeightRecipe(op="w_neg", inputs=("r_cyc_b",)),
            "r_cyc_b": WeightRecipe(op="w_neg", inputs=("r_cyc_a",)),
        }
    )

    for rname in (
        "r_ref",
        "r_fp16",
        "r_bf16",
        "r_neg",
        "r_mm",
        "r_add",
        "r_sub",
        "r_mul",
        "r_div",
        "r_scale",
        "r_cat",
        "r_bn",
        "r_svdu",
        "r_svdv",
        "r_reshape",
        "r_trans",
        "r_q",
        "r_qs",
        "r_bshift",
    ):
        desc = store.evaluate_recipe_to_proto(rname, table)
        assert desc.data_location == TensorProto.EXTERNAL
        assert not desc.raw_data
        assert store.is_derived(rname) is True
        # Cached hit returns identical descriptor.
        assert store.evaluate_recipe_to_proto(rname, table) == desc

    # Direct read of cached derived tensor across distinct base_dir vs derived_dir.
    assert torch.allclose(store.get_torch("r_fp16"), w.to(torch.float16))
    assert store.evaluate_recipe_tensor("r_fp16", table).dtype == torch.float16
    assert store.evaluate_recipe_to_proto("w", table).name == "w"

    with pytest.raises(ValueError, match="Cyclic weight recipe"):
        store.evaluate_recipe_to_proto("r_cyc_a", table)

    # In-memory store fallback (derived_path=None).
    mem_store = ExternalWeightStore(graph, base_dir=base_dir, derived_path=None)
    in_mem_desc = mem_store.store_derived("m_fp16", w.to(torch.float16))
    assert in_mem_desc.data_location != TensorProto.EXTERNAL
    assert mem_store.is_derived("m_fp16") is True


def test_disk_backed_workspace_writable_and_readonly_fallback(tmp_path: Path) -> None:
    ponnx_path, ext_path, _, _ = _export_disk_ponnx(tmp_path, dim=16, enable_precision=False)
    model = onnx.load(str(ponnx_path), load_external_data=False)

    # Workspace always uses an isolated temp dir so source_dir is never polluted.
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        assert ws.work_dir != tmp_path
        spilled = ws.spill_inline_model(model)
        assert model_has_external_tensors(spilled) is True
        assert (ws.work_dir / ext_path.name).is_file()
        cand_p = ws.write_model_skeleton(spilled, label="c0")
        assert cand_p.is_file()
        assert cand_p.parent == ws.work_dir
        ws.remove_file(cand_p)
        assert not cand_p.exists()
        ws_dir = ws.work_dir
    assert not ws_dir.exists()
    assert ponnx_path.is_file()
    assert ext_path.is_file()
    assert not list(tmp_path.glob(".markat_resolve_*"))

    # Missing sidecar raises FileNotFoundError instead of silently skipping.
    missing_dir = tmp_path / "missing_sidecar"
    missing_dir.mkdir()
    with DiskBackedWorkspace(base_dir=missing_dir) as ws_miss:
        with pytest.raises(FileNotFoundError, match="Missing external data sidecar"):
            ws_miss.spill_inline_model(model)

    # Inline model spill into temp workspace replaces raw_data with EXTERNAL descriptors.
    inline_w = numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")
    inline_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "in_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[inline_w],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    with DiskBackedWorkspace(base_dir=None) as ws_in:
        skel = ws_in.spill_inline_model(inline_m)
        assert model_has_external_tensors(skel) is True
        assert all(not init.raw_data for init in skel.graph.initializer)
        p = ws_in.write_model_skeleton(skel, label="spilled")
        onnx.checker.check_model(str(p))


def test_materialize_and_cache_zero_copy_external_data(tmp_path: Path) -> None:
    ponnx_path, _, x, ref = _export_disk_ponnx(tmp_path, dim=32, enable_precision=True)
    model = onnx.load(str(ponnx_path), load_external_data=False)
    groups = [
        next(a.s.decode() for a in n.attribute if a.name == "choice_group_id")
        for n in model.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert groups
    choices = {gid: 1 for gid in groups}

    # materialize_onnx with keep_external_data=True never calls load_external_data_for_model.
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        store = ws.create_weight_store(model)
        skel_out = ws.allocate_candidate_path("fp16_cand")
        with patch("markat.ponnx.materializer.load_external_data_for_model") as spy_load:
            mat_m, rep = materialize_onnx(
                ponnx_path,
                choices,
                output_path=skel_out,
                keep_external_data=True,
                derived_weight_store=store,
                check_model=True,
            )
            assert spy_load.call_count == 0
        assert rep.used_external_data is True
        assert model_has_external_tensors(mat_m) is True
        sess = ort.InferenceSession(str(skel_out), providers=["CPUExecutionProvider"])
        got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        assert np.allclose(got, ref, rtol=1e-2, atol=1e-2)

        # In-memory check_model path with keep_external_data=True validates cleanly.
        mat_mem, rep_mem = materialize_onnx(
            ponnx_path,
            choices,
            output_path=None,
            keep_external_data=True,
            derived_weight_store=store,
            check_model=True,
        )
        assert rep_mem.used_external_data is True
        assert model_has_external_tensors(mat_mem) is True

        # CachedRuntimeOracle hashes external payload bytes and hands Path to OrtEpOracle.
        cache = TimingCache(cache_dir=tmp_path / "cache")
        fp = HardwareFingerprint.detect(ep_name="CPUExecutionProvider")
        oracle = CachedRuntimeOracle(OrtEpOracle(providers=["CPUExecutionProvider"]), cache, fingerprint=fp)
        feed = {sess.get_inputs()[0].name: x.numpy()}
        s1 = oracle.benchmark(skel_out, feed, warmup_iters=1, timed_iters=2)
        s2 = oracle.benchmark(skel_out, feed, warmup_iters=1, timed_iters=2)
        assert oracle.misses == 1
        assert oracle.hits == 1
        assert s1.p50_ms == s2.p50_ms

        # Self-contained streaming output from external-data inputs.
        final_onnx = tmp_path / "final.onnx"
        _, final_rep = materialize_onnx(
            ponnx_path,
            choices,
            output_path=final_onnx,
            external_data=True,
            keep_external_data=True,
            derived_weight_store=store,
            check_model=True,
        )
        assert final_rep.used_external_data is True
        assert (tmp_path / "final.onnx.data").is_file()

    # Verify self-contained final.onnx works even after workspace cleanup.
    sess_final = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    got_final = sess_final.run(None, {sess_final.get_inputs()[0].name: x.numpy()})[0]
    assert np.allclose(got_final, ref, rtol=1e-2, atol=1e-2)

    # Verify canonical_model_hash hashes external content bytes (not just filename/offset).
    dir_a = tmp_path / "ha"
    dir_b = tmp_path / "hb"
    dir_a.mkdir()
    dir_b.mkdir()
    for d, val in ((dir_a, 1.0), (dir_b, 2.0)):
        raw = np.full((2, 2), val, dtype=np.float32).tobytes()
        (d / "same.data").write_bytes(raw)
        tp = make_external_tensor_proto("w", TensorProto.FLOAT, [2, 2], "same.data", 0, len(raw))
        m = helper.make_model(
            helper.make_graph(
                [helper.make_node("MatMul", ["x", "w"], ["y"])],
                "hg",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                initializer=[tp],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 17)],
        )
        onnx.save_model(m, str(d / "m.onnx"))
    assert canonical_model_hash(dir_a / "m.onnx") != canonical_model_hash(dir_b / "m.onnx")


def test_cast_push_through_on_external_initializer(tmp_path: Path) -> None:
    """_eliminate_redundant_cast_pairs casts external FLOAT initializers via ExternalWeightStore."""
    from markat.ponnx.materializer import _eliminate_redundant_cast_pairs

    b = torch.tensor([1.0, 2.0], dtype=torch.float32)
    b_desc = write_torch_weights_external({"b": b}, tmp_path / "base.data")[0]
    g = helper.make_graph(
        [
            helper.make_node("Cast", ["x_fp16"], ["x_fp32"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
            helper.make_node("Add", ["x_fp32", "b"], ["a"]),
            helper.make_node("Cast", ["a"], ["mid_fp16"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
            helper.make_node("Relu", ["mid_fp16"], ["y_fp16"]),
        ],
        "ext_cast_push",
        [helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, [1, 2])],
        [helper.make_tensor_value_info("y_fp16", TensorProto.FLOAT16, [1, 2])],
        initializer=[b_desc],
    )
    store = ExternalWeightStore(g, base_dir=tmp_path, derived_path=tmp_path / "drv.data")
    removed = _eliminate_redundant_cast_pairs(g, base_dir=tmp_path, weight_store=store)
    assert removed >= 1
    assert any(init.name == "b_cast_fp16" and init.data_location == TensorProto.EXTERNAL for init in g.initializer)
    assert torch.allclose(store.get_torch("b_cast_fp16"), b.to(torch.float16))


def test_resolve_ponnx_disk_backed_end_to_end_and_zero_ram_duplication(tmp_path: Path) -> None:
    ponnx_path, ext_path, x, ref = _export_disk_ponnx(tmp_path, dim=32, enable_precision=True)
    model_skel = onnx.load(str(ponnx_path), load_external_data=False)
    in_name = model_skel.graph.input[0].name
    out_onnx = tmp_path / "resolved.onnx"
    lock_path = tmp_path / "resolved.ponnx.lock.json"

    # Candidate extraction on disk-backed .ponnx emits external descriptors with zero raw_data.
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        store = ws.create_weight_store(model_skel)
        extracted = extract_choice_group_candidates(
            model_skel, base_dir=tmp_path, external_weight_store=store
        )
        assert extracted
        for cands in extracted.values():
            for cand in cands:
                assert all(not init.raw_data for init in cand.graph.initializer)

    # Full resolve_ponnx never calls load_external_data_for_model or _extract_base_weights.
    with (
        patch("markat.ponnx.materializer.load_external_data_for_model") as spy_mat_load,
        patch("markat.resolve.stage2._extract_base_weights") as spy_stage2_extract,
    ):
        res = resolve_ponnx(
            ponnx_path,
            backend="cpu",
            budget=6,
            input_feed={in_name: x.numpy()},
            warmup_iters=1,
            initial_iters=2,
            max_iters=2,
            output_path=out_onnx,
            lock_path=lock_path,
            cache_dir=tmp_path / "cache",
        )
        assert spy_mat_load.call_count == 0
        assert spy_stage2_extract.call_count == 0

    assert out_onnx.is_file()
    assert (tmp_path / "resolved.onnx.data").is_file()
    assert lock_path.is_file()
    assert ponnx_path.is_file()
    assert ext_path.is_file()
    assert not list(tmp_path.glob(".markat_resolve_*"))
    assert res.stage2_result.rejected_for_parity == 0
    onnx.checker.check_model(str(out_onnx))
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    got = sess.run(None, {in_name: x.numpy()})[0]
    assert np.allclose(got, ref, rtol=1e-2, atol=1e-2)

    # Direct Path helpers in stage2 execute cleanly without cloning.
    outs = _run_ort_outputs(out_onnx, {in_name: x.numpy()}, providers=["CPUExecutionProvider"])
    assert outs is not None
    assert np.allclose(outs[0], ref, rtol=1e-2, atol=1e-2)
    _check_model_safe(out_onnx)
    assert _run_ort_outputs(out_onnx, {"wrong": x.numpy()}, providers=["CPUExecutionProvider"]) is None


def test_resolve_ponnx_auto_disk_backed_threshold_and_edge_paths(tmp_path: Path) -> None:
    # Build inline model and trigger disk-backed mode via disk_backed_threshold_bytes=1.
    torch.manual_seed(0)
    model = _TwoLayerMLP(dim=16).eval()
    x = torch.randn(1, 16)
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
    in_name = pm.graph.input[0].name

    # When output_path is None and model is below 2 GiB, returns self-contained winning_model.
    res_mem = resolve_ponnx(
        pm,
        backend="cpu",
        budget=4,
        input_feed={in_name: x.numpy()},
        warmup_iters=1,
        initial_iters=2,
        max_iters=2,
        cache_dir=tmp_path / "cache1",
        disk_backed_threshold_bytes=1,
    )
    assert res_mem.winning_model is not None
    sess_mem = ort.InferenceSession(res_mem.winning_model.SerializeToString(), providers=["CPUExecutionProvider"])
    assert np.allclose(sess_mem.run(None, {in_name: x.numpy()})[0], ref, rtol=1e-2, atol=1e-2)
    assert DISK_BACKED_WEIGHT_THRESHOLD_BYTES == 128 * 1024 * 1024

    # Disk-backed model exceeding external_data_threshold_bytes with output_path=None fails explicitly.
    ponnx_path, _, x_big, _ = _export_disk_ponnx(tmp_path / "big", dim=16, enable_precision=False)
    pm_ext = onnx.load(str(ponnx_path), load_external_data=False)
    with pytest.raises(ValueError, match="pass output_path"):
        resolve_whole_graph(
            pm_ext,
            Stage1ScreeningResult(winner_choices={}, rankings={}, relative_latency_shares={}),
            OrtEpOracle(providers=["CPUExecutionProvider"]),
            {pm_ext.graph.input[0].name: x_big.numpy()},
            max_evaluations=1,
            base_dir=tmp_path / "big",
            external_data_threshold_bytes=1,
        )

    # Zero-group disk-backed model completes Stage-1 and Stage-2 cleanly.
    plain_ponnx = tmp_path / "plain.ponnx"
    plain_ext = tmp_path / "plain.ponnx.data"
    export_ponnx(
        nn.Linear(8, 8).eval(),
        (torch.randn(1, 8),),
        external_data_path=plain_ext,
        output_path=plain_ponnx,
    )
    res_plain = resolve_ponnx(
        plain_ponnx,
        backend="cpu",
        budget=2,
        warmup_iters=1,
        initial_iters=2,
        max_iters=2,
        output_path=tmp_path / "plain.onnx",
        cache_dir=tmp_path / "cache2",
    )
    assert res_plain.stage2_result.winning_choices == {}
    assert (tmp_path / "plain.onnx.data").is_file()


def test_disk_backed_stage2_seeds_pair_swap_and_floor_fallback(tmp_path: Path) -> None:
    """Exercise Stage-2 disk-backed c_init, uniform seeds, coordinate descent, pair swap, and parity."""

    def _cg(op: str, tag: str):
        return helper.make_graph(
            [helper.make_node(op, ["x"], ["y"], name=f"{tag}_{op}")],
            f"c_{tag}",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )

    w_t = torch.eye(4, dtype=torch.float32)
    ext_descs = write_torch_weights_external({"w_eye": w_t}, tmp_path / "eye.data")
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
        inputs=["mid0"],
        outputs=["mid1"],
    )
    node_b = make_choice_site_node(
        site_id="sb",
        choice_group_id="gb",
        candidates=[_cg("Relu", "b0"), _cg("Sigmoid", "b1"), _cg("Identity", "b2"), _cg("Tanh", "b3")],
        candidate_meta=[
            {"is_baseline": True},
            {"is_baseline": False},
            {"is_baseline": False, "precision": "fp16", "precision_source": "baseline"},
            {"is_baseline": False, "precision": "fp16", "precision_source": "structural"},
        ],
        inputs=["mid1"],
        outputs=["out"],
    )
    g = helper.make_graph(
        [helper.make_node("MatMul", ["inp", "w_eye"], ["mid0"]), node_a, node_b],
        "s2_db",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=ext_descs,
    )
    pm = helper.make_model(
        g,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    attach_weight_recipes(pm, WeightRecipeTable(recipes={}))

    class _MockOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, target: Any, input_feed: Any, warmup_iters: int = 1, timed_iters: int = 5, enable_profiling: bool = False):
            m = onnx.load(str(target), load_external_data=False) if isinstance(target, (Path, str)) else target
            ops = tuple(n.op_type for n in m.graph.node if n.name.startswith(("sa__", "sb__")))
            table = {
                ("Relu", "Relu"): 10.0,
                ("Sigmoid", "Sigmoid"): 9.0,
                ("Tanh", "Tanh"): 8.0,
                ("Identity", "Identity"): 4.0,
            }
            val = table.get(ops, 11.0)
            return compute_latency_stats([val] * 6, seed=0)

    s1 = Stage1ScreeningResult(
        winner_choices={"ga": 1, "gb": 1},
        rankings={"ga": [1, 2, 3, 0], "gb": [1, 2, 3, 0]},
        relative_latency_shares={"ga": 0.5, "gb": 0.5},
    )
    inp = {"inp": np.ones((1, 4), dtype=np.float32)}
    res = resolve_whole_graph(
        pm,
        s1,
        _MockOracle(),
        inp,
        max_evaluations=12,
        base_dir=tmp_path,
        output_path=tmp_path / "best.onnx",
        min_sqnr_db=0.0,
        check_output_finite=True,
    )
    assert res.winning_choices == {"ga": 2, "gb": 2}
    assert res.winning_stats.p50_ms == 4.0
    assert (tmp_path / "best.onnx.data").is_file()

    # Budget=1 forces fallback to baseline when c_init != c_base.
    res_b1 = resolve_whole_graph(
        pm,
        s1,
        _MockOracle(),
        inp,
        max_evaluations=1,
        base_dir=tmp_path,
        output_path=tmp_path / "b1.onnx",
        check_output_finite=False,
    )
    assert res_b1.winning_choices == {"ga": 0, "gb": 0}
    assert res_b1.fell_back_to_baseline is True

    # Invalid Stage-1 choice raises ValueError.
    with pytest.raises(ValueError, match="out of range"):
        resolve_whole_graph(
            pm,
            Stage1ScreeningResult(winner_choices={"ga": 99, "gb": 0}, rankings={}, relative_latency_shares={}),
            _MockOracle(),
            inp,
            max_evaluations=2,
            base_dir=tmp_path,
        )

    # screen_choice_groups streaming path with DiskBackedWorkspace removes temp skeletons cleanly.
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        s1_out = screen_choice_groups(
            pm,
            _MockOracle(),
            inp,
            initial_iters=2,
            max_iters=4,
            warmup_iters=0,
            disk_workspace=ws,
            base_dir=tmp_path,
        )
        assert set(s1_out.winner_choices.keys()) == {"ga", "gb"}
    assert not list(tmp_path.glob(".markat_resolve_*"))

    # Pair-swap win, coordinate-descent budget stop, and parity rejection fallback.
    class _PairSwapOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, target: Any, input_feed: Any, warmup_iters: int = 1, timed_iters: int = 5, enable_profiling: bool = False):
            m = onnx.load(str(target), load_external_data=False) if isinstance(target, (Path, str)) else target
            ops = tuple(n.op_type for n in m.graph.node if n.name.startswith(("sa__", "sb__")))
            table = {
                ("Relu", "Relu"): 10.0,
                ("Sigmoid", "Tanh"): 2.0,
            }
            val = table.get(ops, 11.0)
            return compute_latency_stats([val] * 6, seed=0)

    res_ps = resolve_whole_graph(
        pm,
        Stage1ScreeningResult(
            winner_choices={"ga": 0, "gb": 0},
            rankings={"ga": [1, 2, 3, 0], "gb": [3, 2, 1, 0]},
            relative_latency_shares={"ga": 0.5, "gb": 0.5},
        ),
        _PairSwapOracle(),
        inp,
        max_evaluations=30,
        adjacent_pairs=[("ga", "gb")],
        base_dir=tmp_path,
        output_path=tmp_path / "ps.onnx",
        check_output_finite=False,
    )
    assert res_ps.winning_choices == {"ga": 1, "gb": 3}
    assert res_ps.winning_stats.p50_ms == 2.0

    # Budget exhaustion during coordinate descent.
    res_cd_cut = resolve_whole_graph(
        pm,
        Stage1ScreeningResult(
            winner_choices={"ga": 0, "gb": 0},
            rankings={"ga": [1, 2, 3, 0], "gb": [3, 2, 1, 0]},
            relative_latency_shares={"ga": 0.5, "gb": 0.5},
        ),
        _PairSwapOracle(),
        inp,
        max_evaluations=4,
        base_dir=tmp_path,
        output_path=tmp_path / "cd_cut.onnx",
        check_output_finite=False,
    )
    assert res_cd_cut.evaluations_used == 4

    # Strict SQNR rejection falls back to baseline cleanly.
    res_sqnr = resolve_whole_graph(
        pm,
        Stage1ScreeningResult(
            winner_choices={"ga": 1, "gb": 3},
            rankings={"ga": [1, 0], "gb": [3, 0]},
            relative_latency_shares={"ga": 0.5, "gb": 0.5},
        ),
        _PairSwapOracle(),
        inp,
        max_evaluations=4,
        base_dir=tmp_path,
        output_path=tmp_path / "sqnr.onnx",
        min_sqnr_db=200.0,
        check_output_finite=True,
    )
    assert res_sqnr.winning_choices == {"ga": 0, "gb": 0}
    assert res_sqnr.rejected_for_parity >= 1
    assert res_sqnr.fell_back_to_baseline is True

    # Parity gate fails closed (RuntimeError) when base_ref_outputs is unavailable (U2-F-003).
    with patch("markat.resolve.stage2._run_ort_outputs", return_value=None):
        with pytest.raises(RuntimeError, match="Baseline model failed to execute"):
            resolve_whole_graph(
                pm,
                Stage1ScreeningResult(
                    winner_choices={"ga": 1, "gb": 3},
                    rankings={"ga": [1, 0], "gb": [3, 0]},
                    relative_latency_shares={"ga": 0.5, "gb": 0.5},
                ),
                _PairSwapOracle(),
                inp,
                max_evaluations=2,
                base_dir=tmp_path,
                output_path=tmp_path / "noref.onnx",
                check_output_finite=True,
            )

    # Floor parity check fails after accepting a fast candidate.
    call_counter = {"n": 0}

    def _flaky_ort(*args: Any, **kwargs: Any) -> list[np.ndarray] | None:
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return [np.ones((1, 4), dtype=np.float32)]
        if call_counter["n"] == 2:
            return [np.ones((1, 4), dtype=np.float32)]
        return [np.full((1, 4), np.nan, dtype=np.float32)]

    with patch("markat.resolve.stage2._run_ort_outputs", side_effect=_flaky_ort):
        res_floor = resolve_whole_graph(
            pm,
            Stage1ScreeningResult(
                winner_choices={"ga": 1, "gb": 3},
                rankings={"ga": [1, 0], "gb": [3, 0]},
                relative_latency_shares={"ga": 0.5, "gb": 0.5},
            ),
            _PairSwapOracle(),
            inp,
            max_evaluations=2,
            base_dir=tmp_path,
            output_path=tmp_path / "floor.onnx",
            check_output_finite=True,
        )
    assert res_floor.winning_choices == {"ga": 0, "gb": 0}
    assert res_floor.fell_back_to_baseline is True

    # Missing file path in _run_ort_outputs returns None cleanly.
    assert _run_ort_outputs(tmp_path / "does_not_exist.onnx", inp, providers=["CPUExecutionProvider"]) is None

    # Base-ref-missing branch raises RuntimeError (fail closed per U2-F-003).
    nr_seq = iter([None, [np.full((1, 4), np.nan, dtype=np.float32)]])
    with patch("markat.resolve.stage2._run_ort_outputs", side_effect=lambda *a, **k: next(nr_seq)):
        with pytest.raises(RuntimeError, match="Baseline model failed to execute"):
            resolve_whole_graph(
                pm,
                Stage1ScreeningResult(
                    winner_choices={"ga": 1, "gb": 3},
                    rankings={"ga": [1, 0], "gb": [3, 0]},
                    relative_latency_shares={"ga": 0.5, "gb": 0.5},
                ),
                _PairSwapOracle(),
                inp,
                max_evaluations=2,
                base_dir=tmp_path,
                output_path=tmp_path / "nan.onnx",
                check_output_finite=True,
            )

    nr_seq2 = iter([None, [np.ones((1, 4), dtype=np.float32)]])
    with patch("markat.resolve.stage2._run_ort_outputs", side_effect=lambda *a, **k: next(nr_seq2)):
        with pytest.raises(RuntimeError, match="Baseline model failed to execute"):
            resolve_whole_graph(
                pm,
                Stage1ScreeningResult(
                    winner_choices={"ga": 1, "gb": 3},
                    rankings={"ga": [1, 0], "gb": [3, 0]},
                    relative_latency_shares={"ga": 0.5, "gb": 0.5},
                ),
                _PairSwapOracle(),
                inp,
                max_evaluations=2,
                base_dir=tmp_path,
                output_path=tmp_path / "nr_sqnr.onnx",
                check_output_finite=False,
                min_sqnr_db=10.0,
            )

    # Disk-backed resolve_ponnx skip_stage1_with_priors path.
    cache_dir = tmp_path / "warm_cache"
    ponnx_w, _, x_w, _ = _export_disk_ponnx(tmp_path / "warm", dim=16, enable_precision=True)
    in_w = onnx.load(str(ponnx_w), load_external_data=False).graph.input[0].name
    resolve_ponnx(
        ponnx_w,
        backend="cpu",
        budget=2,
        input_feed={in_w: x_w.numpy()},
        warmup_iters=1,
        initial_iters=2,
        max_iters=2,
        output_path=tmp_path / "warm_out1.onnx",
        cache_dir=cache_dir,
    )
    res_warm = resolve_ponnx(
        ponnx_w,
        backend="cpu",
        budget=2,
        input_feed={in_w: x_w.numpy()},
        warmup_iters=1,
        initial_iters=2,
        max_iters=2,
        output_path=tmp_path / "warm_out2.onnx",
        cache_dir=cache_dir,
        skip_stage1_with_priors=True,
    )
    assert res_warm.cache_hits >= 1

    # Inline bfloat16 recipe materialization and inline cast push-through.
    bf_init = torch_tensor_to_proto("w_in", torch.tensor([[1.0, 2.0]], dtype=torch.float32))
    bf_g = helper.make_graph(
        [helper.make_node("Identity", ["w_bf16"], ["y"])],
        "bf_rec",
        [],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 2])],
        initializer=[bf_init],
    )
    bf_m = helper.make_model(bf_g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    attach_weight_recipes(bf_m, WeightRecipeTable(recipes={"w_bf16": WeightRecipe(op="w_cast_bf16", inputs=("w_in",))}))
    bf_mat, _ = materialize_onnx(bf_m, {}, check_model=False)
    assert bf_mat.graph.initializer[0].data_type == TensorProto.BFLOAT16

    from markat.ponnx.materializer import _eliminate_redundant_cast_pairs

    b_in = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), name="b_in")
    cg_in = helper.make_graph(
        [
            helper.make_node("Cast", ["x_fp16"], ["x_fp32"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
            helper.make_node("Add", ["x_fp32", "b_in"], ["a"]),
            helper.make_node("Cast", ["a"], ["mid_fp16"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
            helper.make_node("Relu", ["mid_fp16"], ["y_fp16"]),
        ],
        "in_cast_push",
        [helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, [1, 2])],
        [helper.make_tensor_value_info("y_fp16", TensorProto.FLOAT16, [1, 2])],
        initializer=[b_in],
    )
    assert _eliminate_redundant_cast_pairs(cg_in) >= 1


def test_small_int_shape_initializers_stay_inline_across_spill_and_streaming(tmp_path: Path) -> None:
    """Small INT64/INT32/BOOL shape initializers stay inline so ORT Reshape shape inference succeeds."""
    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")
    shape_const = numpy_helper.from_array(
        np.array([1, 2, 2], dtype=np.int64), name="shape_const"
    )
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("Reshape", ["m", "shape_const"], ["y"]),
        ],
        "reshape_ext_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2])],
        initializer=[w, shape_const],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    x_val = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

    with DiskBackedWorkspace(base_dir=None) as ws:
        skel = ws.spill_inline_model(m)
        by_name = {init.name: init for init in skel.graph.initializer}
        assert by_name["w"].data_location == TensorProto.EXTERNAL
        assert by_name["shape_const"].data_location != TensorProto.EXTERNAL

        out_onnx = tmp_path / "streamed_reshape.onnx"
        write_model_external_streaming(skel, out_onnx, source_dir=ws.work_dir)
        loaded_meta = onnx.load(str(out_onnx), load_external_data=False)
        loaded_by_name = {init.name: init for init in loaded_meta.graph.initializer}
        assert loaded_by_name["w"].data_location == TensorProto.EXTERNAL
        assert loaded_by_name["shape_const"].data_location != TensorProto.EXTERNAL

        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"x": x_val})[0]
        assert np.allclose(got, x_val.reshape(1, 2, 2))

    # Also verify streaming re-inlines a small INT64 initializer that was already external.
    ext_shape_path = tmp_path / "ext_shape.data"
    raw_shape = np.array([1, 2, 2], dtype=np.int64).tobytes()
    raw_w = np.eye(4, dtype=np.float32).tobytes()
    ext_shape_path.write_bytes(raw_w + raw_shape)
    ext_w = make_external_tensor_proto(
        name="w", data_type=TensorProto.FLOAT, dims=[4, 4], location=ext_shape_path.name, offset=0, length=len(raw_w)
    )
    ext_sc = make_external_tensor_proto(
        name="shape_const",
        data_type=TensorProto.INT64,
        dims=[3],
        location=ext_shape_path.name,
        offset=len(raw_w),
        length=len(raw_shape),
    )
    m_ext = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "w"], ["m"]),
                helper.make_node("Reshape", ["m", "shape_const"], ["y"]),
            ],
            "reshape_preext_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2])],
            initializer=[ext_w, ext_sc],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    out_onnx2 = tmp_path / "streamed_preext.onnx"
    write_model_external_streaming(m_ext, out_onnx2, source_dir=tmp_path)
    meta2 = onnx.load(str(out_onnx2), load_external_data=False)
    by_name2 = {init.name: init for init in meta2.graph.initializer}
    assert by_name2["w"].data_location == TensorProto.EXTERNAL
    assert by_name2["shape_const"].data_location != TensorProto.EXTERNAL
    sess2 = ort.InferenceSession(str(out_onnx2), providers=["CPUExecutionProvider"])
    assert np.allclose(sess2.run(None, {"x": x_val})[0], x_val.reshape(1, 2, 2))
