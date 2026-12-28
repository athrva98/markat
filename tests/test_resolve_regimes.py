# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for MKT-1822 multi-regime resolution and C++20 dispatch."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

from markat.benchmark import LatencyStats, compute_latency_stats
from markat.cli import main
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    make_choice_site_node,
    read_lockfile,
)
from markat.resolve import (
    RegimeArtifact,
    RegimeManifest,
    RegimeSpec,
    resolve_regimes,
    select_regime_for_shape,
)
from markat.robotics import generate_regime_dispatch_header


def _cand_graph(op_types: list[str], tag: str) -> onnx.GraphProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq"])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", "seq"])
    nodes: list[onnx.NodeProto] = []
    cur = "x"
    for idx, op in enumerate(op_types):
        out = "y" if idx == len(op_types) - 1 else f"tmp_{tag}_{idx}"
        nodes.append(helper.make_node(op, [cur], [out], name=f"{tag}_{idx}_{op}"))
        cur = out
    return helper.make_graph(nodes, f"cand_{tag}", [x_vi], [y_vi])


def _make_dynamic_ponnx_model(
    *,
    group_id: str = "grp_dyn",
    site_id: str = "site_dyn",
    candidate_ops: list[list[str]] | None = None,
    input_dims: list[int | str] | None = None,
    elem_type: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    dims: list[int | str] = input_dims if input_dims is not None else ["batch", "seq"]
    ops_list = candidate_ops or [["Relu"], ["Tanh"]]
    cands = [_cand_graph(ops, f"c{idx}") for idx, ops in enumerate(ops_list)]
    choice_node = make_choice_site_node(
        site_id=site_id,
        choice_group_id=group_id,
        candidates=cands,
        candidate_meta=[{"idx": i} for i in range(len(cands))],
        inputs=["model_in"],
        outputs=["model_out"],
    )
    in_vi = helper.make_tensor_value_info("model_in", elem_type, dims)
    out_vi = helper.make_tensor_value_info("model_out", elem_type, dims)
    graph = helper.make_graph([choice_node], "ponnx_dyn_graph", [in_vi], [out_vi])
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )


class _ShapeAwareOracle:
    """Oracle whose fastest op depends on the sequence length in input_feed."""

    ep_name = "CPUExecutionProvider"

    def __init__(self) -> None:
        self.recorded_shapes: list[tuple[int, ...]] = []

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        arr = np.asarray(next(iter(input_feed.values())))
        self.recorded_shapes.append(tuple(arr.shape))
        seq_len = int(arr.shape[-1])
        model = (
            model_path_or_proto
            if isinstance(model_path_or_proto, onnx.ModelProto)
            else onnx.load(str(model_path_or_proto), load_external_data=False)
        )
        ops = [n.op_type for n in model.graph.node]
        if seq_len <= 16:
            latency = 1.0 if "Relu" in ops else 5.0
        else:
            latency = 1.0 if "Tanh" in ops else 5.0
        n = max(1, timed_iters)
        return compute_latency_stats([latency + (i % 2) * 0.01 for i in range(n)])


def test_regime_spec_and_manifest_roundtrip_and_validation(tmp_path: Path) -> None:
    default_bounds = RegimeSpec("fixed", {"x": [1, 8]})
    assert default_bounds.min_bounds == {"x": (1, 8)}
    assert default_bounds.max_bounds == {"x": (1, 8)}
    assert default_bounds.matches({"x": (1, 8)}) is True
    assert default_bounds.matches({"x": (1, 9)}) is False
    assert default_bounds.matches({"y": (1, 8)}) is False
    assert default_bounds.matches({"x": (1, 8, 1)}) is False
    assert RegimeSpec.from_dict(default_bounds.to_dict()) == default_bounds

    manifest = RegimeManifest(
        regimes=[
            default_bounds,
            RegimeArtifact(
                spec=RegimeSpec("wide", {"x": (2, 16)}, {"x": (1, 9)}, {"x": (4, 32)}),
                onnx_path="wide.onnx",
                lock_path="wide.ponnx.lock.json",
                measured_latency_ms=2.5,
                hardware_fingerprint="fp123",
            ),
        ],
        default_regime="fixed",
    )
    saved = manifest.save(tmp_path / "model.regimes.json")
    loaded = RegimeManifest.load(saved)
    assert loaded == manifest
    assert loaded.get_regime("wide").measured_latency_ms == 2.5
    with pytest.raises(KeyError, match="Unknown regime"):
        loaded.get_regime("missing")

    # Validation error paths
    with pytest.raises(ValueError, match="Regime name"):
        RegimeSpec("bad/name", {"x": (1, 4)})
    with pytest.raises(ValueError, match="non-empty mapping"):
        RegimeSpec("ok", {})
    with pytest.raises(ValueError, match="non-empty strings"):
        RegimeSpec("ok", {"": (1, 4)})
    with pytest.raises(ValueError, match="non-empty sequence"):
        RegimeSpec("ok", {"x": []})
    with pytest.raises(ValueError, match="positive ints"):
        RegimeSpec("ok", {"x": (1, 0)})
    with pytest.raises(ValueError, match="positive ints"):
        RegimeSpec("ok", {"x": (True, 4)})
    with pytest.raises(ValueError, match="min_bounds keys"):
        RegimeSpec("ok", {"x": (1, 4)}, {"y": (1, 4)}, {"x": (1, 4)})
    with pytest.raises(ValueError, match="max_bounds keys"):
        RegimeSpec("ok", {"x": (1, 4)}, {"x": (1, 4)}, {"y": (1, 4)})
    with pytest.raises(ValueError, match="rank mismatch"):
        RegimeSpec("ok", {"x": (1, 4)}, {"x": (1,)}, {"x": (1, 4)})
    with pytest.raises(ValueError, match="violates"):
        RegimeSpec("ok", {"x": (1, 4)}, {"x": (1, 5)}, {"x": (1, 8)})
    with pytest.raises(ValueError, match="must be a mapping"):
        RegimeSpec.from_dict("bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="at least one regime"):
        RegimeManifest([], "fixed")
    with pytest.raises(ValueError, match="Duplicate regime name"):
        RegimeManifest([default_bounds, default_bounds], "fixed")
    with pytest.raises(ValueError, match="default_regime"):
        RegimeManifest([default_bounds], "unknown")
    with pytest.raises(ValueError, match="must be an object"):
        RegimeManifest.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'regimes' must be a list"):
        RegimeManifest.from_dict({"regimes": "bad", "default_regime": "fixed"})
    with pytest.raises(ValueError, match="'default_regime' must be a string"):
        RegimeManifest.from_dict({"regimes": [default_bounds.to_dict()], "default_regime": 1})


def test_select_regime_for_shape_boundaries_and_errors() -> None:
    short = RegimeSpec("short", {"x": (1, 8)}, {"x": (1, 1)}, {"x": (1, 16)})
    medium = RegimeSpec("medium", {"x": (1, 24)}, {"x": (1, 16)}, {"x": (1, 32)})
    wide = RegimeSpec("wide", {"x": (1, 16)}, {"x": (1, 1)}, {"x": (1, 64)})
    manifest = RegimeManifest([wide, short, medium], default_regime="medium")

    # Tighter bounding box wins over wider fallback bucket
    assert select_regime_for_shape(manifest, {"x": (1, 8)}) == "short"
    assert select_regime_for_shape(manifest, {"x": (1, 24)}) == "medium"

    # Boundary (1, 16) matches short (vol=16), medium (vol=17), wide (vol=64) -> short (tightest vol)
    assert select_regime_for_shape(manifest, {"x": (1, 16)}) == "short"

    # Equal volume tie-breaking: L1 distance then default_regime
    eq_a = RegimeSpec("eq_a", {"x": (1, 4)}, {"x": (1, 1)}, {"x": (1, 10)})
    eq_b = RegimeSpec("eq_b", {"x": (1, 8)}, {"x": (1, 1)}, {"x": (1, 10)})
    tie_manifest = RegimeManifest([eq_a, eq_b], default_regime="eq_b")
    assert select_regime_for_shape(tie_manifest, {"x": (1, 4)}) == "eq_a"
    assert select_regime_for_shape(tie_manifest, {"x": (1, 6)}) == "eq_b"  # equal L1 -> default_regime

    # Error paths
    with pytest.raises(TypeError, match="RegimeManifest"):
        select_regime_for_shape("bad", {"x": (1, 4)})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="do not match expected model inputs"):
        select_regime_for_shape(manifest, {"z": (1, 8)})
    with pytest.raises(ValueError, match="does not match expected rank"):
        select_regime_for_shape(manifest, {"x": (1, 8, 1)})
    with pytest.raises(ValueError, match="No regime matches"):
        select_regime_for_shape(manifest, {"x": (1, 128)})


def test_resolve_regimes_end_to_end_and_errors(tmp_path: Path) -> None:
    ponnx_model = _make_dynamic_ponnx_model(candidate_ops=[["Relu"], ["Tanh"]])
    regimes = [
        RegimeSpec("short", {"model_in": (1, 8)}, {"model_in": (1, 1)}, {"model_in": (1, 16)}),
        RegimeSpec("long", {"model_in": (1, 32)}, {"model_in": (1, 17)}, {"model_in": (1, 64)}),
    ]
    oracle = _ShapeAwareOracle()
    out_dir = tmp_path / "resolved_regimes"

    manifest = resolve_regimes(
        ponnx_model,
        regimes,
        oracle,
        output_dir=out_dir,
        model_name="policy",
        default_regime="short",
        budget=4,
    )

    assert len(manifest.regimes) == 2
    assert (out_dir / "policy.regimes.json").is_file()
    assert select_regime_for_shape(manifest, {"model_in": (1, 12)}) == "short"
    assert select_regime_for_shape(manifest, {"model_in": (1, 40)}) == "long"

    # Verify per-regime .onnx, .ponnx.lock.json, static shapes, and zero ONNX If ops
    short_art = manifest.get_regime("short")
    long_art = manifest.get_regime("long")
    assert Path(short_art.onnx_path).is_file()
    assert Path(short_art.lock_path).is_file()
    assert Path(long_art.onnx_path).is_file()
    assert Path(long_art.lock_path).is_file()

    assert read_lockfile(short_art.lock_path).choices == {"grp_dyn": 0}  # Relu
    assert read_lockfile(long_art.lock_path).choices == {"grp_dyn": 1}   # Tanh

    for art, expected_shape in ((short_art, (1, 8)), (long_art, (1, 32))):
        resolved_m = onnx.load(art.onnx_path)
        assert all(node.op_type != "If" for node in resolved_m.graph.node)
        sess = ort.InferenceSession(art.onnx_path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        assert tuple(inp.shape) == expected_shape
        out = sess.run(None, {inp.name: np.ones(expected_shape, dtype=np.float32)})
        assert out[0].shape == expected_shape

    # Error paths for resolve_regimes
    with pytest.raises(ValueError, match="non-empty sequence"):
        resolve_regimes(ponnx_model, [], oracle, output_dir=out_dir)
    with pytest.raises(ValueError, match="model_name"):
        resolve_regimes(ponnx_model, regimes, oracle, output_dir=out_dir, model_name="bad/name")
    with pytest.raises(ValueError, match="Duplicate regime names"):
        resolve_regimes(ponnx_model, [regimes[0], regimes[0]], oracle, output_dir=out_dir)
    with pytest.raises(ValueError, match="default_regime"):
        resolve_regimes(ponnx_model, regimes, oracle, output_dir=out_dir, default_regime="missing")
    with pytest.raises(ValueError, match="unknown model inputs"):
        resolve_regimes(
            ponnx_model,
            [RegimeSpec("bad_in", {"wrong_name": (1, 4)})],
            oracle,
            output_dir=out_dir,
        )
    with pytest.raises(ValueError, match="does not match model input rank"):
        resolve_regimes(
            ponnx_model,
            [RegimeSpec("bad_rank", {"model_in": (1, 4, 2)})],
            oracle,
            output_dir=out_dir,
        )

    bad_type_model = _make_dynamic_ponnx_model(elem_type=TensorProto.STRING)
    with pytest.raises(ValueError, match="unsupported ONNX elem_type"):
        resolve_regimes(bad_type_model, regimes, oracle, output_dir=out_dir)


def test_generate_regime_dispatch_header_and_validation() -> None:
    manifest = RegimeManifest(
        regimes=[
            RegimeArtifact(
                spec=RegimeSpec("short-seq", {"x": (1, 8)}, {"x": (1, 1)}, {"x": (1, 16)}),
                onnx_path=r"engines\model.short-seq.onnx",
                lock_path=r"engines\model.short-seq.ponnx.lock.json",
            ),
            RegimeArtifact(
                spec=RegimeSpec("long_seq", {"x": (1, 32)}, {"x": (1, 17)}, {"x": (1, 64)}),
                onnx_path="engines/model.long_seq.onnx",
                lock_path="engines/model.long_seq.ponnx.lock.json",
            ),
        ],
        default_regime="short-seq",
    )

    header = generate_regime_dispatch_header(
        manifest,
        namespace="av::dispatch",
        enum_name="PolicyRegime",
    )
    assert "#pragma once" in header
    assert "namespace av::dispatch {" in header
    assert "enum class PolicyRegime : std::uint32_t {" in header
    assert "kShortSeq = 0," in header
    assert "kLongSeq = 1," in header
    assert "kDefaultRegime = PolicyRegime::kShortSeq;" in header
    assert "SelectRegimeForShapes(" in header
    assert "MultiRegimeDispatchRunner" in header
    assert r"engines\\model.short-seq.onnx" in header
    assert "Zero ONNX If ops" in header

    with pytest.raises(TypeError, match="RegimeManifest"):
        generate_regime_dispatch_header("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid C\\+\\+ namespace"):
        generate_regime_dispatch_header(manifest, namespace="1bad")
    with pytest.raises(ValueError, match="Invalid C\\+\\+ enum_name"):
        generate_regime_dispatch_header(manifest, enum_name="bad-enum")

    mismatch_names = RegimeManifest(
        [
            RegimeSpec("r1", {"x": (1, 4)}),
            RegimeSpec("r2", {"y": (1, 4)}),
        ],
        default_regime="r1",
    )
    with pytest.raises(ValueError, match="input names"):
        generate_regime_dispatch_header(mismatch_names)

    mismatch_ranks = RegimeManifest(
        [
            RegimeSpec("r1", {"x": (1, 4)}),
            RegimeSpec("r2", {"x": (1, 4, 2)}),
        ],
        default_regime="r1",
    )
    with pytest.raises(ValueError, match="input ranks"):
        generate_regime_dispatch_header(mismatch_ranks)

    colliding = RegimeManifest(
        [
            RegimeSpec("a-b", {"x": (1, 4)}),
            RegimeSpec("a_b", {"x": (1, 8)}),
        ],
        default_regime="a-b",
    )
    with pytest.raises(ValueError, match="collide"):
        generate_regime_dispatch_header(colliding)


def test_cli_resolve_with_regimes_inline_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ponnx_path = tmp_path / "dyn_policy.ponnx"
    onnx.save(_make_dynamic_ponnx_model(input_dims=[1, 4]), str(ponnx_path))

    # 1. Inline JSON list with directory output
    out_dir_inline = tmp_path / "out_inline"
    inline_spec = json.dumps(
        [
            {
                "name": "small",
                "input_shapes": {"model_in": [1, 4]},
                "min_bounds": {"model_in": [1, 1]},
                "max_bounds": {"model_in": [1, 8]},
            },
            {
                "name": "large",
                "input_shapes": {"model_in": [1, 16]},
                "min_bounds": {"model_in": [1, 9]},
                "max_bounds": {"model_in": [1, 32]},
            },
        ]
    )
    assert len(inline_spec) > 255
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--regimes",
            inline_spec,
            "--budget",
            "2",
            "-o",
            str(out_dir_inline),
        ],
    )
    main()

    manifest_inline = RegimeManifest.load(out_dir_inline / "regimes.manifest.json")
    assert manifest_inline.default_regime == "small"
    assert (out_dir_inline / "dyn_policy.small.onnx").is_file()
    assert (out_dir_inline / "dyn_policy.large.ponnx.lock.json").is_file()

    # 2. JSON file with explicit default_regime and .onnx output path
    spec_file = tmp_path / "regimes.spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "default_regime": "large",
                "regimes": json.loads(inline_spec),
            }
        ),
        encoding="utf-8",
    )
    out_named = tmp_path / "out_file" / "custom.onnx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--regimes",
            str(spec_file),
            "--budget",
            "2",
            "-o",
            str(out_named),
        ],
    )
    main()

    manifest_file = RegimeManifest.load(tmp_path / "out_file" / "regimes.manifest.json")
    assert manifest_file.default_regime == "large"
    assert (tmp_path / "out_file" / "custom.small.onnx").is_file()

    # 3. CLI error paths
    for bad_args in (
        ["markat", "resolve"],
        ["markat", "resolve", str(tmp_path / "missing.ponnx"), "--regimes", inline_spec],
        ["markat", "resolve", str(ponnx_path), "--regimes", inline_spec, "--replay-lock", "x.lock"],
        ["markat", "resolve", str(ponnx_path), "--regimes", inline_spec, "--budget", "0"],
        ["markat", "resolve", str(ponnx_path), "--regimes", "{not-json"],
        ["markat", "resolve", str(ponnx_path), "--regimes", "123"],
        ["markat", "resolve", str(ponnx_path), "--regimes", "[]"],
        ["markat", "resolve", str(ponnx_path), "--regimes", '{"regimes": [], "default_regime": 5}'],
        ["markat", "resolve", str(ponnx_path), "--regimes", "x" * 300],
    ):
        monkeypatch.setattr(sys, "argv", bad_args)
        with pytest.raises(SystemExit):
            main()


def test_regimes_external_data_partial_inputs_and_if_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onnx import numpy_helper
    from markat.resolve.regimes import _load_validated_ponnx, _specialize_model_for_regime

    # 58: _load_validated_ponnx loads external data from base_dir
    base_model = _make_dynamic_ponnx_model()
    ext_tensor = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), name="ext_w")
    base_model.graph.initializer.append(ext_tensor)
    ext_dir = tmp_path / "ext_ponnx"
    ext_dir.mkdir()
    ponnx_file = ext_dir / "model.ponnx"
    onnx.save_model(
        base_model,
        str(ponnx_file),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    loaded = _load_validated_ponnx(ponnx_file, base_dir=ext_dir)
    loaded_init = next(i for i in loaded.graph.initializer if i.name == "ext_w")
    assert loaded_init.data_location != TensorProto.EXTERNAL

    # 433-437: _specialize_model_for_regime falls back to graph dims for unmentioned inputs
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["b", 4])
    aux_vi = helper.make_tensor_value_info("aux", TensorProto.FLOAT, [2, "d"])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["b", 4])
    c0 = _cand_graph(["Relu"], "r0")
    site = make_choice_site_node("s0", "g0", [c0, c0], [{}, {}], ["x"], ["y"])
    two_in_model = helper.make_model(
        helper.make_graph([site], "two_in", [x_vi, aux_vi], [y_vi]),
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    regime = RegimeSpec(name="r1", input_shapes={"x": (3, 4)})
    _, feed = _specialize_model_for_regime(two_in_model, regime)
    assert feed["x"].shape == (3, 4)
    assert feed["aux"].shape == (2, 1)

    # 471: invalid budget raises ValueError
    with pytest.raises(ValueError, match="budget must be an integer >= 1"):
        resolve_regimes(base_model, [regime], _ShapeAwareOracle(), output_dir=tmp_path / "b0", budget=0)
    with pytest.raises(ValueError, match="budget must be an integer >= 1"):
        resolve_regimes(base_model, [regime], _ShapeAwareOracle(), output_dir=tmp_path / "bt", budget=True)

    # 522: RuntimeError if winning_model unexpectedly contains an If node
    if_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    then_g = helper.make_graph([], "then_g", [], [if_out])
    else_g = helper.make_graph([], "else_g", [], [if_out])
    if_node = helper.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g)
    if_model = helper.make_model(
        helper.make_graph([if_node], "if_g", [helper.make_tensor_value_info("cond", TensorProto.BOOL, [1])], [if_out]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )

    class _FakeStage2:
        winning_model = if_model
        winning_choices = {"grp_dyn": 0}
        winning_site_overrides: dict[str, int] = {}
        winning_stats = compute_latency_stats([1.0])
        evaluations_used = 1
        fell_back_to_baseline = False
        rejected_for_parity = 0
        bisect_probes_used = 0

    monkeypatch.setattr(
        "markat.resolve.pipeline.resolve_whole_graph",
        lambda *args, **kwargs: _FakeStage2(),
    )
    with pytest.raises(RuntimeError, match="unexpectedly contains ONNX If ops"):
        resolve_regimes(
            _make_dynamic_ponnx_model(),
            [RegimeSpec(name="s", input_shapes={"model_in": (1, 4)})],
            _ShapeAwareOracle(),
            output_dir=tmp_path / "if_err",
            budget=1,
        )
