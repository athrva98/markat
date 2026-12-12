"""Tests for candidate evaluation, the precision knapsack, and end-to-end guardrails."""

from __future__ import annotations

import onnx
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    QuantScheme,
    SimplificationConfig,
    StructuralConfig,
)
from markat.quantization import planner as planner_module
from markat.quantization.ops import (
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    StaticINT8QDQLinear,
)
from markat.quantization.planner import (
    _CandidateEval,
    _evaluate_layer_candidates,
    _measure_end_to_end_fidelity,
    _solve_multiple_choice_knapsack,
    run_mixed_precision_quantization,
)


def _stats(sample: torch.Tensor) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        amplification_factor=1.0,
        max_abs_activation=float(sample.abs().max()),
        percentile_999_abs=float(sample.abs().flatten()[:65536].quantile(0.999)),
        min_activation=float(sample.min()),
        max_activation=float(sample.max()),
        outlier_ratio=1.0,
    )


def test_evaluate_conv2d_candidates_without_stats() -> None:
    conv = nn.Conv2d(4, 8, 3, padding=1)
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ, QuantScheme.FP8_E4M3_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    orig, candidates = _evaluate_layer_candidates("conv", conv, config, profile=None)
    assert orig == conv.weight.numel() * 4 + conv.bias.numel() * 4
    # INT8 static QDQ is skipped without calibration stats; FP8 is unsupported on Conv2d.
    assert [c.scheme for c in candidates] == [QuantScheme.FP32]


def test_evaluate_linear_candidates_zero_error_and_protected() -> None:
    lin = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        protected_module_patterns=["action_head"],
        protected_allowed_schemes=[QuantScheme.FP32],
    )
    orig, candidates = _evaluate_layer_candidates(
        "policy.action_head.proj", lin, config, profile=None
    )
    assert len(candidates) == 1 and candidates[0].scheme == QuantScheme.FP32
    assert candidates[0].quantized_bytes == orig

    _, unprotected = _evaluate_layer_candidates("trunk.proj", lin, config, profile=None)
    quantized = next(c for c in unprotected if c.scheme == QuantScheme.INT8_WEIGHT_ONLY)
    assert quantized.sqnr_db == 120.0  # zero error path
    # Benefit is deterministic byte savings only: no speed multiplier.
    assert quantized.benefit_score == orig - quantized.quantized_bytes


def test_candidate_build_failure_is_recorded_and_other_candidates_survive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MKT-1315: one scheme's build failure must not abort candidate evaluation."""
    torch.manual_seed(143)
    lin = nn.Linear(16, 8, bias=False)
    x = torch.randn(8, 16)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    real_build = planner_module.build_quantized_module

    def flaky_build(mod, scheme, *args, **kwargs):
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            raise RuntimeError("expected scalar type Int but found Long")
        return real_build(mod, scheme, *args, **kwargs)

    monkeypatch.setattr(planner_module, "build_quantized_module", flaky_build)
    failures: list = []
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, failures=failures
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY]
    assert len(failures) == 1
    assert failures[0].layer_name == "fc"
    assert failures[0].scheme == QuantScheme.INT8_STATIC_QDQ
    assert "RuntimeError" in failures[0].error
    assert "Int but found Long" in failures[0].error
    # Without a failures sink the same failure is still isolated per candidate.
    _, unrecorded = _evaluate_layer_candidates("fc", lin, config, profile)
    assert [c.scheme for c in unrecorded] == [QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY]


def test_candidate_eval_failure_falls_back_to_fp32_with_visible_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MKT-1315: an eval-time failure (the reported traceback path) is isolated.

    Simplification completes on the always-available FP32 candidate and the
    failure is recorded as a quantization RewriteEvent, never swallowed.
    """
    torch.manual_seed(144)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)))
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)
    profile = CalibrationProfile(layer_stats={"0": _stats(x)}, reference_outputs=[ref])
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=False,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
    )
    real_evaluate = planner_module._evaluate_quantized

    def flaky_evaluate(module, inputs):
        if isinstance(module, StaticINT8QDQLinear):
            raise RuntimeError("expected scalar type Int but found Long")
        return real_evaluate(module, inputs)

    monkeypatch.setattr(planner_module, "_evaluate_quantized", flaky_evaluate)
    qmap: dict = {}
    events = run_mixed_precision_quantization(gm, config, profile=profile, quantization_map=qmap)
    assert qmap["0"].scheme == QuantScheme.FP32
    assert type(gm.get_submodule("0")) is nn.Linear
    failure_events = [
        e for e in events if e.rule_name == "quantization_candidate_evaluation_failed"
    ]
    assert len(failure_events) == 1
    event = failure_events[0]
    assert event.phase == "quantization"
    assert event.target_nodes == ("0",)
    assert "int8_static_qdq" in event.description
    assert "RuntimeError" in event.description
    assert "Int but found Long" in event.description


def test_knapsack_zero_budget_and_infeasible() -> None:
    cheap = _CandidateEval(QuantScheme.FP32, 100, 0.0, 0.0, 120.0)
    expensive = _CandidateEval(QuantScheme.INT8_DYNAMIC, 50, 50.0, 100.0, 10.0)
    candidates = {"a": [cheap, expensive]}

    assert _solve_multiple_choice_knapsack(["a"], candidates, 0.0) == {"a": cheap}
    assert _solve_multiple_choice_knapsack([], candidates, 1.0) == {}

    # A single tiny bucket cannot fit the candidate's distortion -> infeasible fallback.
    chosen = _solve_multiple_choice_knapsack(["a"], candidates, 1e-6, num_buckets=1)
    assert chosen["a"] is cheap


def test_knapsack_selects_best_feasible_candidate() -> None:
    fp32 = _CandidateEval(QuantScheme.FP32, 100, 0.0, 0.0, 120.0)
    small = _CandidateEval(QuantScheme.INT8_WEIGHT_ONLY, 40, 60.0, 0.1, 30.0)
    large = _CandidateEval(QuantScheme.INT8_DYNAMIC, 20, 80.0, 5.0, 20.0)
    chosen = _solve_multiple_choice_knapsack(
        ["a"], {"a": [fp32, small, large]}, distortion_budget=1.0
    )
    assert chosen["a"] is small


def test_measure_end_to_end_fidelity_returns_none() -> None:
    gm = fx.symbolic_trace(nn.Linear(4, 2))
    x = torch.randn(2, 4)
    with torch.no_grad():
        ref = gm(x)
    assert _measure_end_to_end_fidelity(gm, [], [ref]) is None
    assert _measure_end_to_end_fidelity(gm, [(x,)], []) is None

    # Non-tensor output yields no comparable tensors.
    root = nn.Module()
    graph = fx.Graph()
    graph.placeholder("x")
    graph.output(42)
    scalar_gm = fx.GraphModule(root, graph)
    assert _measure_end_to_end_fidelity(scalar_gm, [(x,)], [ref]) is None


def test_quantization_guardrail_upgrades_until_fp32() -> None:
    torch.manual_seed(140)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)))
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)

    profile = CalibrationProfile(
        layer_stats={"0": _stats(x)},
        reference_outputs=[ref],
    )
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=True,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
    )
    events = run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        # Mismatched verification input keeps failing until the guardrail reaches FP32.
        verification_batches=[(x * 100.0,)],
    )
    assert isinstance(events, list)
    # The guardrail must have walked back to full precision for the only layer.
    assert type(gm.get_submodule("0")) is nn.Linear


def test_quantization_disabled_is_a_noop() -> None:
    gm = fx.symbolic_trace(nn.Linear(4, 4))
    assert run_mixed_precision_quantization(gm, QuantizationConfig(enabled=False)) == []


class _SingleLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _single_linear_setup() -> tuple[nn.Module, torch.Tensor, list[torch.Tensor]]:
    torch.manual_seed(141)
    model = _SingleLinear().eval()
    x = torch.randn(16, 64)
    return model, x, [x, x, x]


def _planner_only_config(min_sqnr_db: float) -> SimplificationConfig:
    """Algebra/structural passes off so the planner decision is the only rewrite."""
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(min_sqnr_db=min_sqnr_db),
    )


def test_default_config_filters_candidate_schemes_by_resolved_profile() -> None:
    cfg = SimplificationConfig()
    assert cfg.target_backend is None
    # Generic ONNX Runtime CPU has no BF16 GEMM, so the default pipeline may
    # not plan BF16. INT4_GROUPWISE is declared on the generic profile
    # (MKT-234) but is not a default candidate -- it is an explicit opt-in
    # while its ONNX lowering is defective (MKT-235) -- so it is absent here
    # too, now by opt-in rather than by silent candidate pruning.
    assert cfg.quantization.candidate_schemes == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]

    # A caller-supplied portable subset is preserved, not replaced.
    portable = SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.INT8_DYNAMIC, QuantScheme.INT8_WEIGHT_ONLY]
        )
    )
    assert portable.quantization.candidate_schemes == [
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]


def test_explicit_target_profile_keeps_bf16_candidate() -> None:
    cfg = SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_thor(),
        quantization=QuantizationConfig(candidate_schemes=[QuantScheme.FP32]),
    )
    # An explicit target defines the scheme set: Thor declares BF16 GEMM.
    assert QuantScheme.BF16 in cfg.quantization.candidate_schemes


def test_tensorrt_thor_admits_fp16_scheme_mirroring_orin() -> None:
    """MKT-1317: Thor's dtype matrix admits FP16, so its scheme list must too.

    Both TensorRT profiles declare FP16 in ``conv_dtypes`` and
    ``matmul_dtypes``; Orin already admits the FP16 scheme. Thor omitting it
    meant the planner could never select an FP16 candidate on Blackwell even
    though FP16 is the only reduced-precision scheme with an end-to-end
    ORT-Python/CPU-EP path (BF16 has no CPU-EP Gemm kernel).
    """
    thor = TargetBackendProfile.tensorrt_thor()
    orin = TargetBackendProfile.tensorrt_orin()
    assert QuantScheme.FP16 in orin.allowed_schemes
    assert QuantScheme.FP16 in thor.allowed_schemes
    # The pre-existing Thor schemes are unchanged apart from the FP16 addition.
    assert thor.allowed_schemes == [
        QuantScheme.FP32,
        QuantScheme.FP16,
        QuantScheme.BF16,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_STATIC_QDQ,
    ]


def test_tensorrt_float_dtypes_have_admitted_schemes() -> None:
    """Capability-matrix consistency: an admitted float dtype needs its scheme.

    For the FP32/FP16 dtypes both TensorRT profiles declare (Conv and
    MatMul), the matching scheme must be planner-admitted, otherwise the
    export gate accepts a dtype the planner can never produce. Thor also
    admits the BF16 scheme, so its full MatMul dtype set is covered. Orin's
    BF16 MatMul dtype is export-gate admission for pre-existing BF16 weights
    only: BF16 is deliberately not a planner-created scheme there because it
    has no ORT-Python/CPU-EP verification path, unlike FP16.
    """
    dtype_scheme = {
        torch.float32: QuantScheme.FP32,
        torch.float16: QuantScheme.FP16,
    }
    for profile in (
        TargetBackendProfile.tensorrt_orin(),
        TargetBackendProfile.tensorrt_thor(),
    ):
        declared = profile.conv_dtypes | profile.matmul_dtypes
        for dtype, scheme in dtype_scheme.items():
            if dtype in declared:
                assert scheme in profile.allowed_schemes, (
                    f"{profile.name} declares {dtype} but excludes {scheme}"
                )
    thor = TargetBackendProfile.tensorrt_thor()
    assert torch.bfloat16 in thor.matmul_dtypes
    assert QuantScheme.BF16 in thor.allowed_schemes


def test_planner_with_thor_profile_evaluates_fp16_candidate() -> None:
    """Behavioral: explicit Thor target makes the planner evaluate FP16.

    Covers both planner branches that reach the scheme list: an ordinary
    layer (all candidates) and a protected layer (candidates intersected
    with ``protected_allowed_schemes``, which already admits FP16).
    """
    cfg = SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_thor(),
        quantization=QuantizationConfig(candidate_schemes=[QuantScheme.FP32]),
    )
    assert QuantScheme.FP16 in cfg.quantization.candidate_schemes

    torch.manual_seed(1317)
    lin = nn.Linear(16, 8, bias=False)
    orig, candidates = _evaluate_layer_candidates(
        "fc", lin, cfg.quantization, profile=None
    )
    fp16 = next(c for c in candidates if c.scheme == QuantScheme.FP16)
    assert fp16.quantized_bytes == orig // 2
    assert fp16.benefit_score == orig - fp16.quantized_bytes

    _, protected = _evaluate_layer_candidates(
        "policy.action_head.proj", lin, cfg.quantization, profile=None
    )
    protected_schemes = {c.scheme for c in protected}
    assert QuantScheme.FP16 in protected_schemes
    assert QuantScheme.FP8_E4M3_QDQ not in protected_schemes
    assert QuantScheme.INT8_STATIC_QDQ not in protected_schemes


def test_default_pipeline_refuses_to_plan_bf16_and_exports_cleanly() -> None:
    model, x, cal = _single_linear_setup()
    # A strict budget where only a 16-bit scheme can fit, and generic ORT CPU
    # has no legal 16-bit GEMM in its candidate set.
    cfg = _planner_only_config(min_sqnr_db=50.0)
    assert QuantScheme.BF16 not in cfg.quantization.candidate_schemes

    gm, report = markat.simplify(
        model, example_inputs=x, calibration_data=cal, config=cfg
    )
    assert report.quantization_map["fc"].scheme == QuantScheme.FP32
    assert not any(isinstance(module, HalfPrecisionLinear) for module in gm.modules())

    proto, export_report = markat.export_onnx(
        gm, x, target_backend=None, verify_ort=False
    )
    assert export_report.onnx_checker_passed is True
    assert not any(
        initializer.data_type == onnx.TensorProto.BFLOAT16
        for initializer in proto.graph.initializer
    )


def test_unfiltered_bf16_candidate_would_have_been_planned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin the A4 scenario: this model does reach a BF16 decision without the filter.

    Evaluating the BF16 candidate on CPU must never hand a ``bfloat16`` tensor
    to ATen's GEMM: that dispatch raised ``STATUS_ILLEGAL_INSTRUCTION``
    (``0xc000001d``) on a Windows CI runner.
    """
    real_linear = torch.nn.functional.linear
    real_matmul = torch.matmul
    real_addmm = torch.addmm
    real_mm = torch.mm
    real_bmm = torch.bmm
    real_conv2d = torch.nn.functional.conv2d
    bf16_operands: list[str] = []
    calls: list[int] = []

    def guarded(name: str, real):
        def wrapper(*args, **kwargs):
            calls.append(name)
            for value in (*args, *kwargs.values()):
                if isinstance(value, torch.Tensor) and value.dtype is torch.bfloat16:
                    bf16_operands.append(name)
            return real(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(torch.nn.functional, "linear", guarded("linear", real_linear))
    monkeypatch.setattr(torch.nn.functional, "conv2d", guarded("conv2d", real_conv2d))
    monkeypatch.setattr(torch, "matmul", guarded("matmul", real_matmul))
    monkeypatch.setattr(torch, "addmm", guarded("addmm", real_addmm))
    monkeypatch.setattr(torch, "mm", guarded("mm", real_mm))
    monkeypatch.setattr(torch, "bmm", guarded("bmm", real_bmm))
    model, x, cal = _single_linear_setup()
    cfg = _planner_only_config(min_sqnr_db=50.0)
    # Emulate the pre-fix default list directly; construction already filtered it.
    cfg.quantization.candidate_schemes = [QuantScheme.FP32, QuantScheme.BF16]

    gm, report = markat.simplify(
        model, example_inputs=x, calibration_data=cal, config=cfg
    )
    assert report.quantization_map["fc"].scheme == QuantScheme.BF16
    planned = gm.get_submodule("fc")
    assert isinstance(planned, HalfPrecisionLinear)
    assert planned.scheme == QuantScheme.BF16
    # The BF16 candidate evaluation ran through the GEMM entry points, and no
    # bfloat16 tensor reached any of them (the eager FP32-emulation path).
    assert any(name in calls for name in ("linear", "matmul", "addmm", "mm", "bmm"))
    assert bf16_operands == []


def test_bf16_conv_candidate_evaluation_never_hands_bf16_to_aten_conv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same guard as the Linear case, through the Conv2d evaluation path.

    A BF16-planned Conv2d's candidate evaluation must not hand a bfloat16
    tensor to ``F.conv2d`` on CPU (the 0xc000001d dispatch trap), while the
    planner still records the BF16 decision.
    """
    real_conv2d = torch.nn.functional.conv2d
    bf16_operands: list[str] = []
    calls: list[int] = []

    def guarded_conv2d(*args, **kwargs):
        calls.append("conv2d")
        for value in (*args, *kwargs.values()):
            if isinstance(value, torch.Tensor) and value.dtype is torch.bfloat16:
                bf16_operands.append("conv2d")
        return real_conv2d(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "conv2d", guarded_conv2d)
    torch.manual_seed(142)

    class _SingleConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.conv(x))

    model = _SingleConv().eval()
    x = torch.randn(4, 3, 16, 16)
    cal = [x, x, x]
    # A small conv's BF16 candidate measures below the Linear case's 50 dB
    # (weight-rounding bound), so this gate sits at 40; the test's subject is
    # the operand guard, not the fidelity gate.
    cfg = _planner_only_config(min_sqnr_db=40.0)
    cfg.quantization.candidate_schemes = [QuantScheme.FP32, QuantScheme.BF16]
    cfg.quantization.quantize_conv2d = True
    # A 3x8x3x3 conv has 216 weights, below the 256-element default floor.
    cfg.quantization.min_weight_elements = 64

    gm, report = markat.simplify(
        model, example_inputs=x, calibration_data=cal, config=cfg
    )
    assert report.quantization_map["conv"].scheme == QuantScheme.BF16
    planned = gm.get_submodule("conv")
    assert isinstance(planned, HalfPrecisionConv2d)
    assert planned.scheme == QuantScheme.BF16
    assert calls
    assert bf16_operands == []
