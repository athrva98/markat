# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1824: Corpus & real-model ``.ponnx`` parity harness and gap audit tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from onnx import TensorProto, helper
import pytest
import torch
import torch.nn as nn
import torchvision

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from corpus.builders import CORPUS  # noqa: E402
from corpus.runner import _entry_config, _entry_inputs  # noqa: E402

from markat.benchmark.oracle import LatencyStats, OrtEpOracle, compute_latency_stats  # noqa: E402
from markat.config import QuantizationConfig, SimplificationConfig, StructuralConfig  # noqa: E402
from markat.ponnx.corpus_audit import (  # noqa: E402
    AuditModelSpec,
    CorpusGapReport,
    ModelAuditResult,
    _clamp_ir_version,
    _compute_cosine,
    _compute_sqnr_db,
    _evaluate_ort_parity,
    audit_model,
    format_gap_report_markdown,
    run_corpus_audit,
)

# Real torchvision models included in the full .ponnx CI parity gate.
_REAL_MODEL_BUILDERS: dict[str, Any] = {
    "real_resnet18": lambda: torchvision.models.resnet18(weights=None),
    "real_convnext_tiny": lambda: torchvision.models.convnext_tiny(weights=None),
    "real_vit_b_32": lambda: torchvision.models.vit_b_32(weights=None, image_size=128),
}

# Known non-exportable / control-flow / dynamic-shape corpus entries whose
# .ponnx export or subgraph resolution fails deterministically at a documented stage.
_EXPECTED_NON_EXPORTABLE_PONNX: dict[str, tuple[str, str]] = {
    "arch100_symbolic_dyn_shapes": ("export_ponnx", "export_failures"),
    "arch10_cond_early_exit": ("resolve_ponnx", "resolve_failures"),
    "arch23_while_loop_act": ("resolve_ponnx", "resolve_failures"),
    "arch80_pointnet2_knn": ("export_ponnx", "export_failures"),
    "dynamic_shapes_mlp_vit": ("export_ponnx", "export_failures"),
    "egraph_slice_prune_1x1_conv": ("export_ponnx", "export_failures"),
}

# Representative gap entries exposing unsupported FX/nn ops and export/parity gaps.
_GAP_CORPUS_SAMPLE: tuple[str, ...] = (
    "arch01_repvgg_block",
    "arch08_qwen25_gqa_bias",
    "arch11_mobilenetv3_se",
    "attention_vit_mha_stack",
    "vision_convnext_like",
    "vision_resnet_like",
)


def _spec_from_name(name: str) -> AuditModelSpec:
    if name in _REAL_MODEL_BUILDERS:
        real_cfg = SimplificationConfig(
            quantization=QuantizationConfig(enabled=False),
            structural=StructuralConfig(
                enabled=True,
                enable_block_diagonal_linear=False,
                enable_low_rank_svd=False,
            ),
        )
        torch.manual_seed(1234)
        return AuditModelSpec(
            name=name,
            family="real_models",
            config_kind="fp32",
            seed=1234,
            build=_REAL_MODEL_BUILDERS[name],
            inputs=(torch.randn(1, 3, 128, 128),),
            config=real_cfg,
        )
    return _spec_from_corpus(name)


def _spec_from_corpus(name: str) -> AuditModelSpec:
    entry = CORPUS[name]
    torch.manual_seed(entry.seed)
    return AuditModelSpec(
        name=name,
        family=entry.family,
        config_kind=entry.config_kind,
        seed=entry.seed,
        build=entry.build,
        inputs=_entry_inputs(entry),
        config=_entry_config(entry.config_kind),
        dynamic_shapes=entry.dynamic_shapes,
    )


def _ort_cpu_oracle() -> OrtEpOracle:
    return OrtEpOracle(
        providers=["CPUExecutionProvider"],
        adaptive_warmup=False,
        warmup_cv_threshold=0.5,
    )


@pytest.mark.parametrize("name", [*sorted(CORPUS), *sorted(_REAL_MODEL_BUILDERS)])
def test_corpus_passing_models_ponnx_end_to_end_parity(name: str) -> None:
    """Full corpus + real models complete unified simplify -> .ponnx -> resolve -> ORT parity."""
    spec = _spec_from_name(name)
    atol = 1e-3 if spec.config_kind == "fp32" else 5e-3
    res = audit_model(spec, oracle=_ort_cpu_oracle(), max_k=3, budget=3, atol=atol)

    if name in _EXPECTED_NON_EXPORTABLE_PONNX:
        expected_stage, expected_cat = _EXPECTED_NON_EXPORTABLE_PONNX[name]
        assert res.passed is False
        assert res.stage_reached == expected_stage
        assert res.failure_category == expected_cat
        return

    assert res.passed is True, f"{name} failed at {res.stage_reached}: {res.error_message}"
    assert res.stage_reached == "complete"
    assert res.option0_zero_regression is True
    assert res.ort_max_abs_diff is not None and res.ort_max_abs_diff < atol
    assert res.ort_sqnr_db is not None and res.ort_sqnr_db >= 20.0
    assert res.ort_cosine is not None and res.ort_cosine >= 0.99
    assert res.failure_category is None


def test_corpus_and_real_models_gap_audit_deterministic_report() -> None:
    """Gap audit deterministically classifies unsupported_ops, missed_rewrites, and parity gaps."""
    specs: list[AuditModelSpec] = [
        _spec_from_corpus("mixer_concat_matmul_horizontal"),
        *(_spec_from_corpus(name) for name in _GAP_CORPUS_SAMPLE),
    ]
    real_cfg = SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )
    for rname, rbuilder in (
        ("real_resnet18", lambda: torchvision.models.resnet18(weights=None)),
        ("real_convnext_tiny", lambda: torchvision.models.convnext_tiny(weights=None)),
        ("real_vit_b_32", lambda: torchvision.models.vit_b_32(weights=None, image_size=128)),
    ):
        torch.manual_seed(1234)
        specs.append(
            AuditModelSpec(
                name=rname,
                family="real_models",
                config_kind="fp32",
                seed=1234,
                build=rbuilder,
                inputs=(torch.randn(1, 3, 128, 128),),
                config=real_cfg,
            )
        )

    report = run_corpus_audit(specs, oracle=_ort_cpu_oracle(), max_k=3, budget=3)
    assert isinstance(report, CorpusGapReport)
    assert report.total_models == len(specs)
    assert report.passed_models == report.total_models, (
        f"Expected all {report.total_models} models to pass, got "
        f"unsupported={report.unsupported_ops}, export={report.export_failures}, "
        f"ort={report.ort_parity_failures}"
    )
    assert report.failed_models == 0
    assert report.unsupported_ops == {}
    assert report.export_failures == {}
    assert report.ort_parity_failures == {}
    for expected_passing in (
        "mixer_concat_matmul_horizontal",
        "arch01_repvgg_block",
        "arch08_qwen25_gqa_bias",
        "arch11_mobilenetv3_se",
        "attention_vit_mha_stack",
        "vision_convnext_like",
        "vision_resnet_like",
        "real_resnet18",
        "real_convnext_tiny",
        "real_vit_b_32",
    ):
        assert expected_passing in report.passing_models

    # Serialization and Markdown rendering are deterministic and valid JSON.
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["total_models"] == report.total_models
    md = format_gap_report_markdown(report)
    assert "# .ponnx Corpus Gap Audit" in md
    assert "## Unsupported Ops" in md
    assert "## Missed Rewrites (Unified vs Legacy)" in md


def test_audit_error_paths_and_ort_parity_boundaries() -> None:
    """Cover failure stages, Option 0 regression, IR clamping, and ORT parity edge cases."""

    class _BrokenForward(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom in forward")

    class _TinyLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    class _MultiOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = self.fc(x)
            return y, y + 1.0

    class _DictOut(nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, str]:
            return {"bad": "not_a_tensor"}

    cfg = SimplificationConfig(quantization=QuantizationConfig(enabled=False))

    # 1. Unified simplify failure
    broken_spec = AuditModelSpec(
        name="broken_forward",
        family="test",
        config_kind="fp32",
        seed=0,
        build=_BrokenForward,
        inputs=(torch.randn(1, 4),),
        config=cfg,
    )
    broken_res = audit_model(broken_spec)
    assert broken_res.passed is False
    assert broken_res.stage_reached == "unified_simplify"
    assert broken_res.failure_category == "simplify_failures"

    # 2. Resolve failure when oracle raises
    class _FailingOracle:
        def benchmark(self, *args: Any, **kwargs: Any) -> LatencyStats:
            raise RuntimeError("oracle crashed")

    linear_spec = AuditModelSpec(
        name="tiny_linear",
        family="test",
        config_kind="fp32",
        seed=0,
        build=_TinyLinear,
        inputs=(torch.randn(1, 4),),
        config=cfg,
    )
    resolve_fail = audit_model(linear_spec, oracle=_FailingOracle())
    assert resolve_fail.passed is False
    assert resolve_fail.stage_reached == "resolve_ponnx"
    assert resolve_fail.failure_category == "resolve_failures"

    # 3. ORT parity failure via strict tolerance
    strict_fail = audit_model(
        linear_spec,
        oracle=_ort_cpu_oracle(),
        atol=-1.0,
        rtol=0.0,
    )
    assert strict_fail.passed is False
    assert strict_fail.stage_reached == "ort_parity"
    assert strict_fail.failure_category == "ort_parity_failures"
    assert strict_fail.option0_zero_regression is True

    # 4. IR version clamping
    dummy_graph = helper.make_graph([], "g", [], [])
    proto = helper.make_model(dummy_graph)
    proto.ir_version = 12
    _clamp_ir_version(proto, max_ir_version=10)
    assert proto.ir_version == 10
    proto.ir_version = 0
    _clamp_ir_version(proto, max_ir_version=10)
    assert proto.ir_version == 10

    # 5. SQNR / Cosine boundary math
    zeros = np.zeros((2, 2), dtype=np.float32)
    ones = np.ones((2, 2), dtype=np.float32)
    assert _compute_sqnr_db(zeros, zeros) == float("inf")
    assert _compute_sqnr_db(zeros, ones) == float("-inf")
    assert _compute_cosine(zeros, zeros) == 1.0
    assert _compute_cosine(zeros, ones) == 0.0

    # 6. _evaluate_ort_parity edge cases (non-tensor output, output count mismatch, shape mismatch)
    id_graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "id_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    id_model = helper.make_model(id_graph, opset_imports=[helper.make_opsetid("", 17)])
    _clamp_ir_version(id_model)

    ok_dict, *_ , err_dict = _evaluate_ort_parity(
        _DictOut(), id_model, (torch.randn(1, 4),),
        atol=1e-3, rtol=1e-3, min_sqnr_db=20.0, min_cosine=0.99,
    )
    assert ok_dict is False and "no tensor outputs" in (err_dict or "")

    ok_cnt, *_, err_cnt = _evaluate_ort_parity(
        _MultiOut(), id_model, (torch.randn(1, 4),),
        atol=1e-3, rtol=1e-3, min_sqnr_db=20.0, min_cosine=0.99,
    )
    assert ok_cnt is False and "Output count mismatch" in (err_cnt or "")

    bad_shape_graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "shape_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    bad_shape_model = helper.make_model(bad_shape_graph, opset_imports=[helper.make_opsetid("", 17)])
    _clamp_ir_version(bad_shape_model)
    ok_sh, *_, err_sh = _evaluate_ort_parity(
        nn.Linear(4, 2), bad_shape_model, (torch.randn(1, 4),),
        atol=1e-3, rtol=1e-3, min_sqnr_db=20.0, min_cosine=0.99,
    )
    assert ok_sh is False and "Shape mismatch" in (err_sh or "")
    assert isinstance(
        ModelAuditResult(name="x", family="f", config_kind="fp32", passed=True, stage_reached="complete").to_dict(),
        dict,
    )

    # 7. Empty gap report markdown formatting
    empty_report = run_corpus_audit([], oracle=_ort_cpu_oracle())
    empty_md = format_gap_report_markdown(empty_report)
    assert "(none)" in empty_md
    assert compute_latency_stats(np.array([1.0, 1.0]), seed=0).p50_ms == 1.0
