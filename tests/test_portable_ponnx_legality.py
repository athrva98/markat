# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for portable multi-backend .ponnx export and resolve-time YAML legality filtering."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper
import pytest
import torch
from torch import nn
import yaml

from markat.backends.probe import EpProbeResult
from markat.backends.profiles import TargetBackendProfile
from markat.benchmark.oracle import LatencyStats, compute_latency_stats
from markat.config import QuantScheme
from markat.ponnx import export_ponnx
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN, PONNX_OPSET_VERSION
from markat.resolve import (
    TimingCache,
    extract_backend_preferred_seeds,
    filter_candidates_for_backend,
    resolve_ponnx,
)


class _StubOracle:
    """Deterministic stub oracle recording executed candidate op tuples."""

    def __init__(self, preferred_ops: set[str] | None = None, *, ep_name: str | None = None) -> None:
        self.preferred_ops = preferred_ops or set()
        self.ep_name = ep_name
        self.seen_op_tuples: list[tuple[str, ...]] = []
        self.call_count = 0

    def run_outputs(self, model_path_or_proto: Any, input_feed: Any) -> list[np.ndarray]:
        import onnxruntime as ort

        src = (
            model_path_or_proto.SerializeToString()
            if isinstance(model_path_or_proto, ModelProto)
            else str(model_path_or_proto)
        )
        sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        return [np.asarray(o) for o in sess.run(None, input_feed)]

    def benchmark(
        self,
        model_path_or_proto: Path | str | ModelProto,
        input_feed: Any,
        warmup_iters: int = 1,
        timed_iters: int = 4,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        model = (
            model_path_or_proto
            if isinstance(model_path_or_proto, ModelProto)
            else onnx.load(str(model_path_or_proto), load_external_data=False)
        )
        ops = tuple(n.op_type for n in model.graph.node)
        self.seen_op_tuples.append(ops)
        self.call_count += 1
        lat = 0.5 if (self.preferred_ops and any(op in self.preferred_ops for op in ops)) else 2.0
        n = max(1, timed_iters)
        return compute_latency_stats([lat for _ in range(n)])


def _make_cand_model(
    nodes: list[onnx.NodeProto],
    *,
    input_elem: int = TensorProto.FLOAT,
    output_elem: int = TensorProto.FLOAT,
    initializers: list[TensorProto] | None = None,
    name: str = "cand",
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", input_elem, [1, 4])],
        [helper.make_tensor_value_info("y", output_elem, [1, 4])],
        initializer=initializers or [],
    )
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )


def _make_ponnx_with_candidates(
    group_specs: list[tuple[str, str, list[tuple[onnx.GraphProto, dict[str, Any]]]]],
) -> ModelProto:
    nodes: list[onnx.NodeProto] = []
    prev = "x"
    for idx, (site_id, group_id, cands) in enumerate(group_specs):
        out = "y" if idx == len(group_specs) - 1 else f"mid_{idx}"
        node = helper.make_node(
            CHOICE_SITE_OP,
            inputs=[prev],
            outputs=[out],
            name=site_id,
            domain=PONNX_DOMAIN,
            site_id=site_id,
            choice_group_id=group_id,
            candidates=[g for g, _ in cands],
            candidate_meta_json=[json.dumps(m) for _, m in cands],
        )
        nodes.append(node)
        prev = out
    graph = helper.make_graph(
        nodes,
        "test_ponnx",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 19),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )


def test_zero_unwired_target_yaml_keys() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    targets_dir = repo_root / "src" / "markat" / "backends" / "targets"
    yaml_files = sorted(targets_dir.glob("*.yaml"))
    assert yaml_files

    all_keys: set[str] = set()
    for path in yaml_files:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        all_keys.update(data.keys())

    src_root = repo_root / "src" / "markat"
    corpus_parts: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        if py_path.name == "profiles.py" and py_path.parent.name == "backends":
            continue
        corpus_parts.append(py_path.read_text(encoding="utf-8"))
    corpus = "\n".join(corpus_parts)

    unwired = sorted(
        key for key in all_keys if not re.search(rf"\b{re.escape(key)}\b", corpus)
    )
    assert unwired == [], f"Unwired target YAML key(s) outside profiles.py: {unwired}"


def test_target_profile_for_backend_aliases_and_errors() -> None:
    assert TargetBackendProfile.for_backend("cpu").name == "mlas_cpu"
    assert TargetBackendProfile.for_backend("mlas").name == "mlas_cpu"
    assert TargetBackendProfile.for_backend("cpu_mlas").name == "mlas_cpu"
    assert TargetBackendProfile.for_backend("CPUExecutionProvider").name == "mlas_cpu"

    assert TargetBackendProfile.for_backend("openvino").name == "openvino_cpu"
    assert TargetBackendProfile.for_backend("cpu_openvino").name == "openvino_cpu"
    assert TargetBackendProfile.for_backend("OpenVINOExecutionProvider").name == "openvino_cpu"

    assert TargetBackendProfile.for_backend("cuda").name == "cuda_gpu"
    assert TargetBackendProfile.for_backend("gpu_cuda").name == "cuda_gpu"
    assert TargetBackendProfile.for_backend("CUDAExecutionProvider").name == "cuda_gpu"

    assert TargetBackendProfile.for_backend("trt").name == "tensorrt_gpu"
    assert TargetBackendProfile.for_backend("tensorrt").name == "tensorrt_gpu"
    assert TargetBackendProfile.for_backend("gpu_trt").name == "tensorrt_gpu"
    assert TargetBackendProfile.for_backend("TensorrtExecutionProvider").name == "tensorrt_gpu"

    assert TargetBackendProfile.for_backend("tpu").name == "tpu_xla"
    assert TargetBackendProfile.for_backend("xla").name == "tpu_xla"
    assert TargetBackendProfile.for_backend("jax").name == "tpu_xla"
    assert TargetBackendProfile.for_backend("XlaExecutionProvider").name == "tpu_xla"
    assert TargetBackendProfile.for_backend("JaxXlaExecutionProvider").name == "tpu_xla"

    assert TargetBackendProfile.for_backend("qnn").name == "qnn_htp"
    assert TargetBackendProfile.for_backend("QnnExecutionProvider").name == "qnn_htp"
    assert TargetBackendProfile.for_backend("QNNExecutionProvider").name == "qnn_htp"

    for bad in ("", "   ", "unknown_npu_xyz"):
        with pytest.raises(ValueError, match="Unknown backend or execution provider"):
            TargetBackendProfile.for_backend(bad)


def test_filter_candidates_all_legality_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    w_f16 = numpy_helper.from_array(np.ones((4, 4), dtype=np.float16), "w_f16")
    w_bf16_raw = torch.ones((4, 4), dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes()
    w_bf16 = helper.make_tensor("w_bf16", TensorProto.BFLOAT16, [4, 4], w_bf16_raw, raw=True)
    w_i8 = numpy_helper.from_array(np.ones((4, 4), dtype=np.int8), "w_i8")
    scale_f32 = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s_f32")
    zp_i8 = numpy_helper.from_array(np.array(0, dtype=np.int8), "zp_i8")

    # 0: baseline (DOUBLE Cos allowed on baseline slot 0 even on OpenVINO!)
    c0_base = _make_cand_model(
        [helper.make_node("Cos", ["x"], ["y"])],
        input_elem=TensorProto.DOUBLE,
        output_elem=TensorProto.DOUBLE,
        name="c0",
    )
    # 1: DynamicQuantizeLinear + MatMulInteger
    c1_dyn = _make_cand_model(
        [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"]),
            helper.make_node("MatMulInteger", ["xq", "w_i8", "xzp", "zp_i8"], ["yi"]),
            helper.make_node("Cast", ["yi"], ["y"], to=TensorProto.FLOAT),
        ],
        initializers=[w_i8, zp_i8],
        name="c1",
    )
    # 2: Static QDQ (QuantizeLinear / DequantizeLinear)
    c2_qdq = _make_cand_model(
        [
            helper.make_node("QuantizeLinear", ["x", "s_f32", "zp_i8"], ["xq"]),
            helper.make_node("DequantizeLinear", ["xq", "s_f32", "zp_i8"], ["xdq"]),
            helper.make_node("Identity", ["xdq"], ["y"]),
        ],
        initializers=[scale_f32, zp_i8],
        name="c2",
    )
    # 3: FP16 Conv
    c3_conv_fp16 = _make_cand_model(
        [
            helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
            helper.make_node("Conv", ["x16", "w_f16"], ["c16"]),
            helper.make_node("Cast", ["c16"], ["y"], to=TensorProto.FLOAT),
        ],
        initializers=[w_f16],
        name="c3",
    )
    # 4: BF16 Conv (via Constant tensor dtype)
    c4_conv_bf16 = _make_cand_model(
        [
            helper.make_node("Cast", ["x"], ["xb"], to=TensorProto.BFLOAT16),
            helper.make_node("Constant", [], ["wb"], value=w_bf16),
            helper.make_node("Conv", ["xb", "wb"], ["cb"]),
            helper.make_node("Cast", ["cb"], ["y"], to=TensorProto.FLOAT),
        ],
        name="c4",
    )
    # 5: FP16 MatMul
    c5_mm_fp16 = _make_cand_model(
        [
            helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
            helper.make_node("MatMul", ["x16", "w_f16"], ["m16"]),
            helper.make_node("Cast", ["m16"], ["y"], to=TensorProto.FLOAT),
        ],
        initializers=[w_f16],
        name="c5",
    )
    # 6: BF16 MatMul
    c6_mm_bf16 = _make_cand_model(
        [
            helper.make_node("Cast", ["x"], ["xb"], to=TensorProto.BFLOAT16),
            helper.make_node("MatMul", ["xb", "w_bf16"], ["mb"]),
            helper.make_node("Cast", ["mb"], ["y"], to=TensorProto.FLOAT),
        ],
        initializers=[w_bf16],
        name="c6",
    )
    # 7: DOUBLE Cos (non-baseline)
    c7_double_cos = _make_cand_model(
        [
            helper.make_node("Cast", ["x"], ["xd"], to=TensorProto.DOUBLE),
            helper.make_node("Cos", ["xd"], ["cd"]),
            helper.make_node("Cast", ["cd"], ["y"], to=TensorProto.FLOAT),
        ],
        name="c7",
    )
    # 8: Scan op (disallowed when unroll_fixed_scan=True)
    c8_scan = _make_cand_model(
        [helper.make_node("Scan", ["x"], ["y"])],
        name="c8",
    )
    # 9: Clean Relu with disallowed precision meta "bf16" on non-BF16 backend
    c9_meta_bf16 = _make_cand_model([helper.make_node("Relu", ["x"], ["y"])], name="c9")
    # 10: Clean Relu with precision meta "fp16"
    c10_meta_fp16 = _make_cand_model([helper.make_node("Relu", ["x"], ["y"])], name="c10")
    # 11: Clean Relu with precision meta "int8_dynamic"
    c11_meta_dyn = _make_cand_model([helper.make_node("Relu", ["x"], ["y"])], name="c11")
    # 12: Clean Relu with precision meta "int8_static_qdq"
    c12_meta_sqdq = _make_cand_model([helper.make_node("Relu", ["x"], ["y"])], name="c12")

    all_cands = [
        (c0_base.graph, {"is_baseline": True}),
        (c1_dyn.graph, {}),
        (c2_qdq.graph, {}),
        (c3_conv_fp16.graph, {}),
        (c4_conv_bf16.graph, {}),
        (c5_mm_fp16.graph, {}),
        (c6_mm_bf16.graph, {}),
        (c7_double_cos.graph, {}),
        (c8_scan.graph, {}),
        (c9_meta_bf16.graph, {"precision": "bf16"}),
        (c10_meta_fp16.graph, {"precision": "fp16"}),
        (c11_meta_dyn.graph, {"precision": "int8_dynamic"}),
        (c12_meta_sqdq.graph, {"precision": "int8_static_qdq"}),
    ]
    ponnx = _make_ponnx_with_candidates([("s0", "grp0", all_cands)])
    cands_by_group = {
        "grp0": [m for m in [
            c0_base, c1_dyn, c2_qdq, c3_conv_fp16, c4_conv_bf16, c5_mm_fp16,
            c6_mm_bf16, c7_double_cos, c8_scan, c9_meta_bf16, c10_meta_fp16,
            c11_meta_dyn, c12_meta_sqdq,
        ]]
    }

    # MLAS CPU: allows dynamic quant, QDQ, fp64 trig, Scan; rejects fp16/bf16 Conv & MatMul, meta bf16/fp16/int8_static_qdq
    allowed_mlas, rep_mlas = filter_candidates_for_backend(ponnx, cands_by_group, "mlas")
    assert allowed_mlas["grp0"] == [0, 1, 2, 7, 8, 11]
    assert rep_mlas["target_profile_name"] == "mlas_cpu"
    assert rep_mlas["filtered_count"] == 7
    assert "allow_dynamic_quant" in rep_mlas["rejected_reasons"] or 3 in rep_mlas["rejected_reasons"]["grp0"]

    # OpenVINO CPU: rejects fp64 trig (7), bf16 conv/matmul (4, 6), meta bf16/fp16 (9, 10)
    allowed_ov, rep_ov = filter_candidates_for_backend(ponnx, cands_by_group, "openvino")
    assert 0 in allowed_ov["grp0"]
    assert 7 not in allowed_ov["grp0"]
    assert 4 not in allowed_ov["grp0"]
    assert 6 not in allowed_ov["grp0"]
    assert 1 in allowed_ov["grp0"]
    assert 2 in allowed_ov["grp0"]
    assert 11 in allowed_ov["grp0"]
    assert 12 in allowed_ov["grp0"]
    assert rep_ov["supports_fp64_trig"] is False

    # TensorRT GPU: rejects dynamic quant (1, 11), Scan (8), bf16 conv (4), meta bf16 (9); keeps QDQ (2), fp16 conv/mm (3, 5), bf16 mm (6)
    allowed_trt, _ = filter_candidates_for_backend(ponnx, cands_by_group, "trt")
    assert allowed_trt["grp0"] == [0, 2, 3, 5, 6, 7, 10, 12]

    # TPU / XLA: rejects dynamic quant (1, 11), QDQ (2), fp16 conv/mm (3, 5), bf16 conv (4), Scan (8); keeps bf16 mm (6), meta bf16 (9)
    allowed_tpu, _ = filter_candidates_for_backend(ponnx, cands_by_group, "tpu")
    assert allowed_tpu["grp0"] == [0, 6, 7, 9]

    # Custom profile with quant_format="qoperator" rejects QDQ nodes.
    qop_prof = TargetBackendProfile.mlas_cpu()
    qop_prof.quant_format = "qoperator"
    allowed_qop, _ = filter_candidates_for_backend(
        ponnx, cands_by_group, "mlas", target_profile=qop_prof
    )
    assert 2 not in allowed_qop["grp0"]

    # Custom profile with allow_dynamic_quant=False while keeping int8_dynamic in ponnx_precision_candidates.
    no_dyn_prof = TargetBackendProfile.mlas_cpu()
    no_dyn_prof.allow_dynamic_quant = False
    allowed_nodyn, rep_nodyn = filter_candidates_for_backend(
        ponnx, cands_by_group, "mlas", target_profile=no_dyn_prof
    )
    assert 1 not in allowed_nodyn["grp0"]
    assert 11 not in allowed_nodyn["grp0"]
    assert "allow_dynamic_quant=False" in rep_nodyn["rejected_reasons"]["grp0"][11]

    # Custom profile with int8_kernels=False while keeping int8_dynamic in ponnx_precision_candidates.
    no_int8_prof = TargetBackendProfile.mlas_cpu()
    no_int8_prof.int8_kernels = False
    allowed_noint8, rep_noint8 = filter_candidates_for_backend(
        ponnx, cands_by_group, "mlas", target_profile=no_int8_prof
    )
    assert 11 not in allowed_noint8["grp0"]
    assert "int8_kernels=True" in rep_noint8["rejected_reasons"]["grp0"][11]

    # Custom profile with allowed_schemes missing INT8_DYNAMIC rejects meta int8_dynamic.
    no_scheme_prof = TargetBackendProfile.mlas_cpu()
    no_scheme_prof.allowed_schemes = [QuantScheme.FP32]
    allowed_noscheme, rep_noscheme = filter_candidates_for_backend(
        ponnx, cands_by_group, "mlas", target_profile=no_scheme_prof
    )
    assert 11 not in allowed_noscheme["grp0"]
    assert "allowed_schemes" in rep_noscheme["rejected_reasons"]["grp0"][11]

    # Optional live probe_ep=True rejects precisions unsupported by probe_ep_capabilities().
    monkeypatch.setattr(
        "markat.resolve.legality.probe_ep_capabilities",
        lambda ep_name, **_kwargs: EpProbeResult(
            ep_name=ep_name,
            active=True,
            supports_fp16=False,
            supports_bf16=False,
            supports_int8_dynamic=False,
            supports_int8_static_qdq=True,
        ),
    )
    allowed_probed, rep_probed = filter_candidates_for_backend(
        ponnx, cands_by_group, "openvino", probe_ep=True
    )
    assert 11 not in allowed_probed["grp0"]
    assert 12 in allowed_probed["grp0"]
    assert rep_probed["probed_precisions"] == ["int8_static_qdq"]


def test_filter_candidates_edge_cases_and_seed_extraction() -> None:
    relu = _make_cand_model([helper.make_node("Relu", ["x"], ["y"])])
    ponnx_bad_meta = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    CHOICE_SITE_OP,
                    inputs=["x"],
                    outputs=["y"],
                    name="s_bad",
                    domain=PONNX_DOMAIN,
                    site_id="s_bad",
                    choice_group_id="g_bad",
                    candidates=[relu.graph, relu.graph],
                    candidate_meta_json=["{not json", json.dumps(["not", "dict"])],
                ),
                helper.make_node(
                    CHOICE_SITE_OP,
                    inputs=["y"],
                    outputs=["z"],
                    name="s_nometa",
                    domain=PONNX_DOMAIN,
                    site_id="s_nometa",
                    choice_group_id="g_nometa",
                    candidates=[relu.graph],
                ),
                helper.make_node(
                    CHOICE_SITE_OP,
                    inputs=["z"],
                    outputs=["w"],
                    name="s_dup",
                    domain=PONNX_DOMAIN,
                    site_id="s_dup",
                    choice_group_id="g_bad",
                    candidates=[relu.graph, relu.graph],
                    candidate_meta_json=["{}", "{}"],
                ),
            ],
            "edge_ponnx",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("w", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 19),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    allowed, _ = filter_candidates_for_backend(
        ponnx_bad_meta,
        {"g_bad": [relu, relu], "g_empty": []},
        "cpu",
    )
    assert allowed == {"g_bad": [0, 1], "g_empty": []}
    assert extract_backend_preferred_seeds(
        ponnx_bad_meta, {}, TargetBackendProfile.cuda_gpu()
    ) == []

    # Test seed preference: baseline precision_source beats structural; structural used as fallback.
    ponnx_seeds = _make_ponnx_with_candidates(
        [
            (
                "s1",
                "g1",
                [
                    (relu.graph, {"is_baseline": True}),
                    (relu.graph, {"precision": "fp16", "precision_source": "structural"}),
                    (relu.graph, {"precision": "fp16", "precision_source": "baseline"}),
                ],
            ),
            (
                "s2",
                "g2",
                [
                    (relu.graph, {"is_baseline": True}),
                    (relu.graph, {"precision": "fp16", "precision_source": "structural"}),
                ],
            ),
        ]
    )
    seeds = extract_backend_preferred_seeds(
        ponnx_seeds,
        {"g1": [relu, relu, relu], "g2": [relu, relu]},
        TargetBackendProfile.cuda_gpu(),
    )
    assert seeds == [{"g1": 2, "g2": 1}]

    # When allowed excludes all fp16 indices, no all-zero seed is emitted.
    assert extract_backend_preferred_seeds(
        ponnx_seeds,
        {"g1": [relu, relu, relu], "g2": [relu, relu]},
        TargetBackendProfile.cuda_gpu(),
        allowed_candidates_by_group={"g1": [0], "g2": [0]},
    ) == []


class _ConvLinearRelu(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def _collect_group_precisions(ponnx: ModelProto) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for node in ponnx.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        gid = next(a.s.decode("utf-8") for a in node.attribute if a.name == "choice_group_id")
        meta_attr = next(a for a in node.attribute if a.name == "candidate_meta_json")
        precs = set()
        for raw in meta_attr.strings:
            parsed = json.loads(raw.decode("utf-8"))
            if "precision" in parsed:
                precs.add(parsed["precision"])
        out[gid] = precs
    return out


def test_single_portable_ponnx_exports_all_dialects_and_resolves_per_backend(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    model = _ConvLinearRelu().eval()
    x = torch.randn(1, 3, 8, 8)
    cal = [torch.randn(1, 3, 8, 8) for _ in range(2)]

    # Export ONE portable .ponnx even with small max_k=2 (auto-raised to hold all dialects).
    portable_model, report = export_ponnx(
        model,
        x,
        max_k=2,
        portable=True,
        calibration_data=cal,
        precision_choices=("bf16",),
    )
    assert report.choice_site_count >= 1

    group_precs = _collect_group_precisions(portable_model)
    all_precs = set().union(*group_precs.values())
    assert {"fp16", "int8_dynamic", "int8_static_qdq", "bf16"}.issubset(all_precs)

    # Confirm dialect tags exist on portable export.
    found_dialects: set[str] = set()
    for node in portable_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            meta_attr = next(a for a in node.attribute if a.name == "candidate_meta_json")
            for raw in meta_attr.strings:
                parsed = json.loads(raw.decode("utf-8"))
                if "dialect" in parsed:
                    found_dialects.add(parsed["dialect"])
    assert {"fp32", "fp16", "ort_dynamic_int8", "static_qdq_int8"}.issubset(found_dialects)

    # Backwards-compatible portable=False leaves dialect unset.
    default_model, _ = export_ponnx(model, x, max_k=2, portable=False)
    for node in default_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            meta_attr = next(a for a in node.attribute if a.name == "candidate_meta_json")
            for raw in meta_attr.strings:
                assert "dialect" not in json.loads(raw.decode("utf-8"))

    # Save the SINGLE portable .ponnx and resolve it for CUDA, TRT, MLAS, and OpenVINO!
    ponnx_path = tmp_path / "portable.ponnx"
    onnx.save(portable_model, ponnx_path)
    feed = {"x": x.numpy()}

    # 1. CUDA -> prefers fp16, filters out int8_dynamic / int8_static_qdq / bf16
    cuda_oracle = _StubOracle()
    res_cuda = resolve_ponnx(
        ponnx_path,
        backend="cuda",
        oracle=cuda_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=8,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_cuda.lockfile.metadata["target_profile_name"] == "cuda_gpu"
    assert res_cuda.lockfile.metadata["legality_candidates_filtered"] > 0
    assert res_cuda.lockfile.metadata["backend_seeds_generated"] >= 1
    assert all(
        "DynamicQuantizeLinear" not in ops and "QuantizeLinear" not in ops
        for ops in cuda_oracle.seen_op_tuples
    )

    # 2. TRT -> filters out dynamic quant & bf16 conv, keeps fp16 & int8_static_qdq
    trt_oracle = _StubOracle()
    res_trt = resolve_ponnx(
        ponnx_path,
        backend="trt",
        oracle=trt_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=8,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        trt_prune_candidates=False,
    )
    assert res_trt.lockfile.metadata["target_profile_name"] == "tensorrt_gpu"
    assert res_trt.lockfile.metadata["legality_candidates_filtered"] > 0
    assert res_trt.lockfile.metadata["backend_seeds_generated"] >= 1
    assert all("DynamicQuantizeLinear" not in ops for ops in trt_oracle.seen_op_tuples)

    # 3. MLAS CPU -> filters out fp16 / bf16 / int8_static_qdq, keeps & seeds int8_dynamic
    mlas_oracle = _StubOracle()
    res_mlas = resolve_ponnx(
        ponnx_path,
        backend="cpu",
        oracle=mlas_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=8,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_mlas.lockfile.metadata["target_profile_name"] == "mlas_cpu"
    assert res_mlas.lockfile.metadata["legality_candidates_filtered"] > 0
    assert res_mlas.lockfile.metadata["backend_seeds_generated"] >= 1
    assert all("QuantizeLinear" not in ops for ops in mlas_oracle.seen_op_tuples)

    # 4. OpenVINO CPU -> keeps & seeds int8_static_qdq & int8_dynamic, filters fp16 / bf16
    ov_oracle = _StubOracle()
    res_ov = resolve_ponnx(
        ponnx_path,
        backend="openvino",
        oracle=ov_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=8,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_ov.lockfile.metadata["target_profile_name"] == "openvino_cpu"
    assert res_ov.lockfile.metadata["legality_candidates_filtered"] > 0
    assert res_ov.lockfile.metadata["backend_seeds_generated"] >= 1

    # 5. Disk-backed branch also applies legality filtering & metadata cleanly.
    disk_oracle = _StubOracle()
    res_disk = resolve_ponnx(
        ponnx_path,
        backend="cpu",
        oracle=disk_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=6,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        disk_backed_threshold_bytes=1,
    )
    assert res_disk.lockfile.metadata["target_profile_name"] == "mlas_cpu"
    assert res_disk.lockfile.metadata["legality_candidates_filtered"] > 0

    # 6. Unknown backend with target_profile=None fails closed (U2-F-012).
    custom_oracle = _StubOracle()
    with pytest.raises(ValueError, match="Unknown backend or execution provider"):
        resolve_ponnx(
            ponnx_path,
            backend="CustomMockEP",
            oracle=custom_oracle,
            cache=TimingCache(),
            input_feed=feed,
            budget=4,
            initial_iters=1,
            max_iters=2,
            warmup_iters=0,
        )

    # 7. Explicit target_profile overrides backend alias cleanly.
    override_oracle = _StubOracle()
    res_override = resolve_ponnx(
        ponnx_path,
        backend="CustomMockEP",
        target_profile=TargetBackendProfile.cuda_gpu(),
        oracle=override_oracle,
        cache=TimingCache(),
        input_feed=feed,
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_override.lockfile.metadata["target_profile_name"] == "cuda_gpu"
    assert res_override.lockfile.metadata["legality_candidates_filtered"] > 0
