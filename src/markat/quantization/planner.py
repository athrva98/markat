# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Sensitivity-aware mixed-precision planner with SmoothQuant, Conv2d QDQ, and kinematic head safety.

Scheme selection optimizes deterministic byte savings under a measured
calibration-distortion budget. Runtime speed is a property of the target
runtime and must be measured on it; this planner never assumes a speed factor.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import math
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends.profiles import QDQDialect, TargetBackendProfile
from markat.calibration.profiler import CalibrationProfile, _extract_primary_tensor
from markat.config import HardwareProfile, QuantScheme, QuantizationConfig
from markat.cost_model import _dtype_bytes
from markat.passes.folding import _set_submodule
from markat.quantization.ops import (
    _calibrated_activation_grid,
    _conv2d_spatial_extent,
    _evaluate_quantized,
    build_quantized_module,
    chunked_quantized_forwards,
)
from markat.quantization.gptq import GPTQ_SUPPORTED_SCHEMES, hessian_for_module
from markat.quantization.protection import is_protected_module
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
)
from markat.quantization.rotations import apply_residual_stream_rotations
from markat.quantization.scaling import apply_awq_scaling
from markat.report import FidelityMetrics, LayerQuantDecision, RewriteEvent


_MEET_QUALITY = "meet_quality_maximize_speed"
_MEET_LATENCY = "meet_latency_maximize_quality"

# MKT-1338: FP8 (E4M3) QDQ activation scales are calibrated to the observed
# activation range, so per-layer distortion is measured only on in-range
# calibration inputs. On an iterative (rollout) consumer the state drifts
# outside that range and clipped activations saturate: on the MKT-1338
# fixture (multi-layer velocity model, 10-step Euler rollout, single-batch
# calibration) measured rollout distortion energy exceeds the sum of
# isolated estimates by 12.5x (FP8-all) and the planner-selected mixed
# assignment's rollout SQNR sits 12.9 dB below its single-step SQNR
# (19.5x energy), while FP16 (no calibrated activation clip) measures
# 0.58x. The planner has no rollout semantics for arbitrary model
# signatures, so single-step verification cannot observe this; instead
# FP8 candidates are priced at 20x isolated distortion -- conservative
# against both fixture measurements -- until calibration covers the
# operating distribution.
_FP8_DISTORTION_INFLATION = 20.0

# MKT-1339: INT8-static QDQ shares the calibrated-clip class -- its
# per-tensor activation scale is ``amax / 127`` from the calibration batch
# (plus a calibrated output Q/DQ boundary), so activations that drift past
# that range saturate exactly as FP8's do; per-out-channel weight scales do
# not protect the activation clip. Measured on the same MKT-1338 fixture
# (single-batch calibration, 10-step rollout; ratio = rollout distortion
# energy / single-step distortion energy): 125.4x on the canonical seed,
# 33.0x / 37.2x / 10.5x / 142.0x / 91.9x on seeds 1339 / 42 / 7 / 2024 /
# 123 -- materially worse than FP8's 12.5x canonical because the in-range
# INT8 error is far smaller (single-step SQNR ~31 dB vs FP8 ~21 dB) while
# saturated rollout SQNR lands at the same ~11 dB. Oracle recalibration on
# the reference rollout states recovers 34-64x of the rollout error across
# seeds, so calibration drift, not error compounding, dominates. INT8-static
# candidates are therefore priced at 150x isolated distortion --
# conservative against every measured seed and within 2x of the canonical
# measurement -- until calibration covers the operating distribution.
_INT8_STATIC_DISTORTION_INFLATION = 150.0

# Calibrated-clip schemes priced at measured rollout distortion (above).
_DISTORTION_INFLATION: dict[QuantScheme, float] = {
    QuantScheme.FP8_E4M3_QDQ: _FP8_DISTORTION_INFLATION,
    QuantScheme.INT8_STATIC_QDQ: _INT8_STATIC_DISTORTION_INFLATION,
}

# MKT-1338: QDQ overhead sweeps over the activation tensors, counted from
# the exported ONNX census of each scheme's Linear lowering (one Gemm plus
# elementwise Cast/Div/Clip/Mul/QuantizeLinear/DequantizeLinear nodes;
# weight-side Cast/Mul on static initializers fold at export and are not
# priced). Each pass is one deterministic elementwise sweep (1 flop and
# 4 bytes of FP32 traffic per element) added to the roofline latency.
_QDQ_OVERHEAD_PASSES: dict[QuantScheme, tuple[int, int]] = {
    QuantScheme.FP32: (0, 0),
    QuantScheme.FP16: (1, 1),
    QuantScheme.BF16: (1, 1),
    QuantScheme.FP8_E4M3_QDQ: (5, 1),
    QuantScheme.INT8_STATIC_QDQ: (1, 2),
    QuantScheme.INT8_DYNAMIC: (5, 2),
    QuantScheme.INT8_WEIGHT_ONLY: (0, 0),
    QuantScheme.INT4_GROUPWISE: (1, 1),
}


def _qdq_overhead_work(
    scheme: QuantScheme, in_elems: int, out_elems: int
) -> tuple[float, float]:
    """Deterministic (flops, bytes) of a scheme's QDQ activation sweeps."""
    in_passes, out_passes = _QDQ_OVERHEAD_PASSES.get(scheme, (0, 0))
    elems = in_passes * int(in_elems) + out_passes * int(out_elems)
    return float(elems), float(elems * 4)


@dataclass
class _CandidateEval:
    scheme: QuantScheme
    quantized_bytes: int
    benefit_score: float
    distortion: float
    sqnr_db: float
    # MKT-305: deterministic roofline latency cost in ms (see
    # ``_roofline_latency_ms``); 0.0 for hand-built candidates.
    latency_ms: float = 0.0


@dataclass
class PlannerCostStats:
    """Exact deterministic planner work counters (MKT-1341, MKT-1347).

    ``layers`` is the eligible Linear/Conv2d count. ``scheme_slots`` sums the
    per-layer scheme list lengths (FP32 always included, protected layers
    restricted). ``candidate_attempts`` counts scheme-loop iterations that
    reached build/evaluation: FP32 plus every scheme not removed by analytic
    pre-forward pruning (the static-QDQ-without-stats skip excluded, as
    before). ``candidate_evals`` counts candidates actually appended (FP32
    included). ``forward_evals`` counts module forwards started: one
    reference forward per layer that evaluates at least one non-FP32
    candidate (skipped when FP32 is the sole survivor and the output shape
    is analytic) plus one quantized forward per non-FP32 candidate whose
    build succeeded and that was not pruned before its forward.
    ``candidate_failures`` counts build/evaluation exceptions.
    ``pruned_before_eval`` counts schemes removed before their forward by
    the MKT-1347 sound pruning rules, broken down by reason in
    ``pruned_before_eval_by_reason``; the identity
    ``scheme_slots == candidate_evals + candidate_failures +
    pruned_before_eval`` holds (a build returning ``None`` counts as pruned
    unsupported). ``end_to_end_measures`` counts guardrail verification
    rounds and ``guardrail_upgrades`` the upgrades they applied.
    """

    layers: int = 0
    scheme_slots: int = 0
    candidate_attempts: int = 0
    candidate_evals: int = 0
    forward_evals: int = 0
    candidate_failures: int = 0
    pruned_before_eval: int = 0
    pruned_before_eval_by_reason: dict[str, int] = field(default_factory=dict)
    end_to_end_measures: int = 0
    guardrail_upgrades: int = 0

    def record_prune(self, reason: str) -> None:
        """Record one scheme pruned before its forward eval (MKT-1347)."""
        self.pruned_before_eval += 1
        self.pruned_before_eval_by_reason[reason] = (
            self.pruned_before_eval_by_reason.get(reason, 0) + 1
        )

    def to_counters(self) -> dict[str, int]:
        """Plain ``planner_*`` counter dict for report attribution."""
        counters = {
            "planner_layers": self.layers,
            "planner_scheme_slots": self.scheme_slots,
            "planner_candidate_attempts": self.candidate_attempts,
            "planner_candidate_evals": self.candidate_evals,
            "planner_forward_evals": self.forward_evals,
            "planner_candidate_failures": self.candidate_failures,
            "planner_pruned_before_eval": self.pruned_before_eval,
            "planner_end_to_end_measures": self.end_to_end_measures,
            "planner_guardrail_upgrades": self.guardrail_upgrades,
        }
        for reason in sorted(self.pruned_before_eval_by_reason):
            counters[f"planner_pruned_{reason}"] = self.pruned_before_eval_by_reason[reason]
        return counters


@dataclass
class _CandidateEvalFailure:
    """One scheme's build/evaluation failure for one layer (MKT-1315).

    Recorded so the planner can surface it as a ``RewriteEvent`` instead of
    aborting simplification (or silently swallowing the failure); the FP32
    candidate remains available for the layer.
    """

    layer_name: str
    scheme: QuantScheme
    error: str


def _roofline_latency_ms(flops: float, mem_bytes: float, hardware: HardwareProfile) -> float:
    """Roofline latency in ms from the cost model's work units.

    Units mapping (the cost model emits FLOPs and bytes; the declared
    ``HardwareProfile`` peaks convert them): 1 TFLOP/s = 1e9 FLOP/ms and
    1 GB/s = 1e6 byte/ms, so ``latency = max(flops / peak_rate,
    mem_bytes / bandwidth) + launch_overhead``. These are declared-profile
    figures, never measured runtime values; the planner trades on this
    deterministic observable only.
    """
    flops_per_ms = max(float(hardware.peak_tflops_fp32), 1e-12) * 1e9
    bytes_per_ms = max(float(hardware.memory_bandwidth_gbps), 1e-12) * 1e6
    return max(flops / flops_per_ms, mem_bytes / bytes_per_ms) + float(
        hardware.kernel_launch_overhead_us
    ) / 1000.0


def _layer_work_flops(mod: nn.Module, x_eval: torch.Tensor, y_ref: torch.Tensor) -> float:
    """Exact MAC FLOPs for a Linear/Conv2d candidate evaluation batch."""
    assert isinstance(mod, (nn.Linear, nn.Conv2d))
    if isinstance(mod, nn.Linear):
        return 2.0 * x_eval.numel() * mod.out_features
    return (
        2.0
        * y_ref.numel()
        * (mod.in_channels // mod.groups)
        * math.prod(mod.kernel_size)
    )


# MKT-1347: pre-forward pruning reasons recorded in PlannerCostStats.
_PRUNE_NO_CALIBRATION_STATS = "no_calibration_stats"
_PRUNE_UNSUPPORTED_SCHEME = "unsupported_scheme"
_PRUNE_NO_BYTES_SAVED = "no_bytes_saved"
_PRUNE_LATENCY_UNREACHABLE = "latency_unreachable"
_PRUNE_DEGENERATE_DOMINATED = "degenerate_dominated"
_PRUNE_STATIC_GRID_DOMINATED = "static_grid_dominated"
_PRUNE_STATIC_GRID_OVER_BUDGET = "static_grid_over_budget"

# Conservative shrink for float grid-distance lower bounds (MKT-1347 fix):
# the distance itself is now computed to the float32-emitted set
# {fl32(k*s)} (see ``_emitted_lattice_distance``), so the bound is exact
# elementwise in real arithmetic. The (1 - eps) shrink is retained only
# against float64 rounding in the distance computation itself (the f64
# quotient y/s locating k0, and the f64 subtraction of two fp32 values),
# which is relative ~1e-16 -- far inside this margin. It is NOT what makes
# the bound sound: a value on the emitted set has distance exactly 0 here,
# whereas a real-arithmetic lattice distance can be > 0 there (the
# MKT-1347 review-round-1 adversarial case, regression-tested).
_GRID_LB_SHRINK = 1.0 - 1e-6

# Linear schemes whose output is *exactly* the reference output when the
# layer weight is all zero or the evaluation input is all zero (finite
# inputs/weights, round-to-nearest builds; see
# ``_exact_zero_distortion_degenerate``): their quantized weights dequantize
# to zero (zero weight) or are multiplied by a zero input, and their bias is
# stored unrounded, so y_q == y_ref elementwise and distortion is exactly 0.
_ZERO_DISTORTION_SCHEMES = frozenset(
    {
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT4_GROUPWISE,
    }
)


def _scheme_supported_on(mod: nn.Module, scheme: QuantScheme) -> bool:
    """Mirror ``build_quantized_module`` dispatch (MKT-1347 pre-pruning)."""
    if isinstance(mod, nn.Linear):
        return True
    if isinstance(mod, nn.Conv2d):
        return scheme in (
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.BF16,
            QuantScheme.INT8_STATIC_QDQ,
        )
    return False


def _quantized_bytes_lower_bound(
    mod: nn.Module, scheme: QuantScheme, int4_group_size: int
) -> int | None:
    """Lower bound on the built module's ``effective_parameter_bytes()``.

    Mirrors each constructor's stored buffers in ``ops.py`` (pinned by
    ``test_quantized_bytes_lower_bound_matches_built_modules``, which asserts
    equality with the built modules): quantized payload bytes plus the
    scale buffers and cloned-bias bytes the constructors register. Equality
    holds today; as a lower bound the no-bytes-saved prune stays sound if a
    constructor ever stores more. ``None`` when no bound is derivable
    (unsupported combo or shape-degenerate INT4), in which case callers do
    not prune on bytes.
    """
    if scheme == QuantScheme.FP32:
        return None
    weight_numel = mod.weight.numel()  # type: ignore[union-attr]
    bias = mod.bias  # type: ignore[union-attr]
    bias_orig_bytes = bias.numel() * _dtype_bytes(bias.dtype) if bias is not None else 0
    if isinstance(mod, nn.Linear):
        out_features = mod.out_features
    elif isinstance(mod, nn.Conv2d):
        out_features = mod.out_channels
    else:
        return None
    if scheme in (QuantScheme.FP16, QuantScheme.BF16):
        return weight_numel * 2 + (bias.numel() * 2 if bias is not None else 0)
    if scheme == QuantScheme.INT8_STATIC_QDQ:
        return weight_numel + out_features * 4 + bias_orig_bytes
    if not isinstance(mod, nn.Linear):
        return None
    if scheme in (QuantScheme.INT8_WEIGHT_ONLY, QuantScheme.INT8_DYNAMIC):
        return weight_numel + out_features * 4 + bias_orig_bytes
    if scheme == QuantScheme.FP8_E4M3_QDQ:
        return weight_numel + 8 + bias_orig_bytes
    if scheme == QuantScheme.INT4_GROUPWISE:
        if mod.in_features <= 0:
            return None
        group_size = min(int4_group_size, mod.in_features)
        if group_size <= 0:
            return None
        num_groups = math.ceil(mod.in_features / group_size)
        padded_in = num_groups * group_size
        if padded_in % 2 != 0:
            padded_in += 1
        return (
            mod.out_features * (padded_in // 2)
            + mod.out_features * num_groups * 2
            + bias_orig_bytes
        )
    return None


def _analytic_output_numel(mod: nn.Module, x_eval: torch.Tensor) -> int | None:
    """Output numel of ``mod(x_eval)`` derived from shapes alone (MKT-1347).

    ``None`` when the shape is not derivable (non-4D Conv input, unknown
    Conv padding spelling, non-positive extent); callers then fall back to
    the reference forward for work accounting and skip latency-based
    pruning.
    """
    if isinstance(mod, nn.Linear):
        if x_eval.dim() < 1:
            return None
        return math.prod(x_eval.shape[:-1]) * mod.out_features
    if isinstance(mod, nn.Conv2d):
        if x_eval.dim() != 4:
            return None

        def _pair(v: Any) -> tuple[Any, Any]:
            return v if isinstance(v, tuple) else (v, v)

        kernel = _pair(mod.kernel_size)
        stride = _pair(mod.stride)
        dilation = _pair(mod.dilation)
        padding = mod.padding
        paddings = padding if isinstance(padding, tuple) else (padding, padding)
        hout = _conv2d_spatial_extent(
            x_eval.shape[2], kernel[0], stride[0], paddings[0], dilation[0]
        )
        wout = _conv2d_spatial_extent(
            x_eval.shape[3], kernel[1], stride[1], paddings[1], dilation[1]
        )
        if hout is None or wout is None or hout <= 0 or wout <= 0:
            return None
        return x_eval.shape[0] * mod.out_channels * hout * wout
    return None


def _analytic_work_bytes(
    mod: nn.Module, x_eval: torch.Tensor, y_numel: int
) -> tuple[float, int]:
    """``(_layer_work_flops, activation_bytes)`` from numels alone (MKT-1347).

    Identical expressions to the reference-forward path in
    ``_evaluate_layer_candidates``, so analytic latencies match the
    evaluated candidates' latencies bit-for-bit given the same numels.
    """
    assert isinstance(mod, (nn.Linear, nn.Conv2d))
    if isinstance(mod, nn.Linear):
        work_flops = 2.0 * x_eval.numel() * mod.out_features
    else:
        work_flops = (
            2.0 * y_numel * (mod.in_channels // mod.groups) * math.prod(mod.kernel_size)
        )
    activation_bytes = (x_eval.numel() + y_numel) * _dtype_bytes(mod.weight.dtype)  # type: ignore[union-attr]
    return work_flops, activation_bytes


def _analytic_latency_ms(
    scheme: QuantScheme,
    qbytes: int,
    work_flops: float,
    activation_bytes: int,
    in_elems: int,
    out_elems: int,
    hardware: HardwareProfile,
) -> float:
    """Roofline latency a candidate with ``qbytes`` would be assigned."""
    ov_flops, ov_bytes = _qdq_overhead_work(scheme, in_elems, out_elems)
    return _roofline_latency_ms(
        work_flops + ov_flops, qbytes + activation_bytes + ov_bytes, hardware
    )


def _static_output_scale(
    stats: Any, asymmetric_activation: bool
) -> float | None:
    """Output Q/DQ scale the static-QDQ constructors would register.

    Mirrors ``StaticINT8QDQLinear``/``StaticINT8QDQConv2d`` calibration in
    ``ops.py`` (input grid mirrored when output stats are absent, default
    +/-4 grid when no input stats); pinned against the built modules'
    ``out_scale`` buffers by ``tests/test_planner_pruning.py``.
    """
    if stats is not None and stats.max_abs_activation > 0:
        act_scale, _act_zp, _, _ = _calibrated_activation_grid(
            stats.percentile_999_abs,
            stats.max_abs_activation,
            stats.min_activation,
            stats.max_activation,
            asymmetric_activation,
            calibrated_amax=stats.calibrated_amax_activation,
            calibrated_asym_min=stats.calibrated_asym_min_activation,
            calibrated_asym_max=stats.calibrated_asym_max_activation,
            calibrator=stats.calibrator,
        )
    else:
        act_scale, _act_zp, _, _ = _calibrated_activation_grid(
            4.0, 4.0, -4.0, 4.0, asymmetric_activation
        )
    if stats is not None and stats.out_max_abs_activation > 0:
        out_scale, _, _, _ = _calibrated_activation_grid(
            stats.out_percentile_999_abs,
            stats.out_max_abs_activation,
            stats.out_min_activation,
            stats.out_max_activation,
            asymmetric_activation,
            calibrated_amax=stats.out_calibrated_amax_activation,
            calibrated_asym_min=stats.out_calibrated_asym_min_activation,
            calibrated_asym_max=stats.out_calibrated_asym_max_activation,
            calibrator=stats.calibrator,
        )
    else:
        out_scale = act_scale
    # The constructors register the scale as a float32 tensor; round through
    # float32 so the lattice here is bit-identical to the module's.
    out_scale = float(torch.tensor(float(out_scale), dtype=torch.float32).item())
    return out_scale if math.isfinite(out_scale) and out_scale > 0 else None


def _emitted_lattice_distance(y: torch.Tensor, out_scale: float) -> torch.Tensor:
    """Elementwise float64 distance from ``y`` to the emitted set ``{fl32(k*s)}``.

    The static module's output fake-quantizer emits
    ``fl32((clamp(round(z/s) + zp) - zp) * s)`` for its (unknown without a
    forward) intermediate ``z``: an fp32 multiply of an integer-valued
    fp32 by the fp32 scale. Parametrizing over all integers ``k`` covers
    every zero-point shift (``k = q - zp``) and the clamp only shrinks the
    emitted set to ``k in [qmin - zp, qmax - zp]``, so the emitted value
    is always in ``{fl32(k*s) : k in Z}`` and
    ``|y - y_q| >= dist(y, emitted superset)`` elementwise regardless of
    ``z``, the zero point, or the clamp range. The nearest superset point
    lies at ``k0 = round(y/s)`` (computed in float64) up to the neighbours
    the fp32 rounding of ``k*s`` can shift, so the distance is the minimum
    over ``fl32((k0 + d)*s)`` for ``d in (-1, 0, 1)``, each evaluated with
    the same fp32 multiply the fake-quantizer emits; differences are taken
    in float64. A value that is itself an emitted point (e.g. a bias entry
    ``fl32(k*s)``) therefore has distance exactly 0, as the module's
    emitted output requires.
    """
    y64 = y.detach().double()
    scale32 = torch.tensor(out_scale, dtype=torch.float32, device=y.device)
    k0 = torch.round(y64 / out_scale)
    dist: torch.Tensor | None = None
    for offset in (-1, 0, 1):
        cand64 = ((k0 + offset).to(torch.float32) * scale32).double()
        d = (y64 - cand64).abs()
        dist = d if dist is None else torch.minimum(dist, d)
    assert dist is not None
    return dist


def _static_grid_distortion_lower_bound(
    y_ref: torch.Tensor,
    out_scale: float,
    scale_to_batch: float,
    amp: float,
    inflation: float,
) -> float:
    """Priced distortion lower bound for INT8-static QDQ (MKT-1347).

    Every emitted static output lies in the float32-emitted set of
    ``_emitted_lattice_distance`` (zero-point shifts and clamping only
    shrink that set), so elementwise ``|y_ref - y_q| >= dist(y_ref,
    emitted set)`` -- regardless of the intermediate activations a
    forward would compute, the weight rounding (including GPTQ), or the
    input quantization. Only applied to FP32 layers: other weight dtypes
    round the emitted output once more (``.to(orig_dtype)`` at the module
    boundary), off the emitted set by up to half an ulp of that dtype.
    """
    dist = _emitted_lattice_distance(y_ref, out_scale)
    lb_energy = float((dist * dist).sum().item()) * _GRID_LB_SHRINK
    return lb_energy * scale_to_batch * (amp**2) * inflation


# Element budget for the chunked all-finite / all-zero predicates below
# (MKT-1359): a full-tensor ``torch.isfinite(w)`` materializes a bool tensor
# of weight size before the reduction -- measured at +121 MB retained RSS for
# a single 4096x4096 fp32 weight (Windows, fresh subprocess), which drove the
# quantization peak-RSS gate to 1.93x parameter bytes. Chunking bounds the
# bool temporary to this many elements with identical elementwise semantics.
_PREDICATE_CHUNK_ELEMENTS = 262_144


def _predicate_chunks(t: torch.Tensor) -> Iterator[torch.Tensor]:
    """Yield views of ``t`` in bounded-element chunks.

    Contiguous tensors flatten to a view and split by element budget (so a
    single-row weight still bounds its temporaries); other tensors split
    along dim 0 instead, since a flattened reshape could copy the whole
    tensor -- their bound is one dim-0 slab of views.
    """
    if t.is_contiguous():
        yield from t.reshape(-1).split(_PREDICATE_CHUNK_ELEMENTS)
        return
    if t.dim() == 0:
        yield t
        return
    per_row = math.prod(t.shape[1:])
    rows = max(1, _PREDICATE_CHUNK_ELEMENTS // max(per_row, 1))
    yield from t.split(rows, dim=0)


def _all_finite_bounded(t: torch.Tensor) -> bool:
    """``torch.isfinite(t).all()`` without materializing a full-size bool."""
    return all(
        bool(torch.isfinite(chunk).all().item()) for chunk in _predicate_chunks(t)
    )


def _all_zero_bounded(t: torch.Tensor) -> bool:
    """``(t == 0).all()`` via fused per-chunk counts (NaN counts nonzero)."""
    return all(
        int(torch.count_nonzero(chunk).item()) == 0
        for chunk in _predicate_chunks(t)
    )


def _exact_zero_distortion_degenerate(mod: nn.Module, x_eval: torch.Tensor) -> bool:
    """True when ``_ZERO_DISTORTION_SCHEMES`` emit the reference exactly.

    Linear-only, finite weight/input/bias (a zero weight times a non-finite
    input is NaN in both outputs' matmul sums, so finiteness is required):
    an all-zero weight dequantizes to zero under every zero-distortion
    scheme's round-to-nearest codes, and an all-zero input contributes
    zero through any dequantized weight; both leave only the clone-exact
    bias, identical to the reference. The finiteness/zero predicates run
    chunked (MKT-1359) so a large weight never materializes a weight-sized
    bool temporary here.
    """
    if not isinstance(mod, nn.Linear):
        return False
    bias = mod.bias
    with torch.no_grad():
        if x_eval.numel() > 0 and not _all_finite_bounded(x_eval):
            return False
        if mod.weight.numel() > 0 and not _all_finite_bounded(mod.weight):
            return False
        if bias is not None and bias.numel() > 0 and not _all_finite_bounded(bias):
            return False
        x_zero = x_eval.numel() == 0 or _all_zero_bounded(x_eval)
        w_zero = mod.weight.numel() == 0 or _all_zero_bounded(mod.weight)
    return x_zero or w_zero


def _evaluate_layer_candidates(
    name: str,
    mod: nn.Module,
    config: QuantizationConfig,
    profile: CalibrationProfile | None,
    asymmetric_activation: bool = False,
    hardware: HardwareProfile | None = None,
    failures: list[_CandidateEvalFailure] | None = None,
    cost_stats: PlannerCostStats | None = None,
    latency_cap_ms: float | None = None,
    distortion_budget: float | None = None,
) -> tuple[int, list[_CandidateEval]]:
    """Measure byte savings and activation-aware distortion across Linear or Conv2d candidates.

    A single non-FP32 candidate whose build or evaluation raises
    (``RuntimeError``/``TypeError``/``ValueError``) is skipped and, when
    ``failures`` is supplied, recorded there; the remaining candidates —
    FP32 is always evaluated first — still decide the layer (MKT-1315).
    Failures in the shared setup before the scheme loop (reference output,
    work accounting) are not candidate failures and still propagate.

    MKT-1347: schemes are pruned before their forward eval only under
    bounds that dominate them in every consumer (quality/latency knapsack
    and the end-to-end guardrail), so selections are unchanged: the
    no-calibration-stats and unsupported-scheme skips (never candidates),
    no-bytes-saved (FP32 dominates: benefit 0, distortion 0, latency no
    greater), latency-unreachable in latency mode (latency above the cap
    and no lower than FP32's, so neither the feasible DP, its fallback,
    nor a guardrail upgrade within slack can reach it), degenerate
    domination (a retained scheme with provably zero distortion, no less
    benefit and no greater latency), and -- for INT8-static, built but
    evaluated last -- domination/over-budget via the output-grid
    distortion lower bound against an already-measured candidate. FP32 is
    always evaluated, and every pruned scheme's dominator stays in the
    candidate list, so the guardrail upgrade path is preserved.
    """
    assert isinstance(mod, (nn.Linear, nn.Conv2d))
    orig_bytes = mod.weight.numel() * _dtype_bytes(mod.weight.dtype)
    if mod.bias is not None:
        orig_bytes += mod.bias.numel() * _dtype_bytes(mod.bias.dtype)

    stats = profile.layer_stats.get(name) if profile is not None else None
    amp = stats.amplification_factor if stats is not None else 1.0
    # MKT-302: the layer's calibration Hessian feeds GPTQ candidate builds
    # when opted in; without a profile (or a recorded Hessian) candidates
    # round-to-nearest exactly as before.
    layer_hessian = hessian_for_module(mod, stats) if config.enable_gptq else None

    # Prepare evaluation input X
    if stats is not None and stats.sample_inputs.numel() > 0:
        x_eval = stats.sample_inputs.to(device=mod.weight.device, dtype=mod.weight.dtype)
    else:
        gen = torch.Generator(device="cpu").manual_seed(42)
        if isinstance(mod, nn.Linear):
            x_eval = torch.randn((64, mod.in_features), generator=gen, dtype=torch.float32).to(
                device=mod.weight.device, dtype=mod.weight.dtype
            )
        else:
            x_eval = torch.randn((4, mod.in_channels, 16, 16), generator=gen, dtype=torch.float32).to(
                device=mod.weight.device, dtype=mod.weight.dtype
            )

    hw = hardware if hardware is not None else HardwareProfile()

    is_protected = is_protected_module(name, config.protected_module_patterns)
    allowed_for_layer = (
        [s for s in config.candidate_schemes if s in config.protected_allowed_schemes]
        if is_protected
        else list(config.candidate_schemes)
    )
    schemes = list(dict.fromkeys([QuantScheme.FP32] + allowed_for_layer))
    if cost_stats is not None:
        cost_stats.scheme_slots += len(schemes)

    # --- MKT-1347 analytic pre-forward pruning (no forwards spent here) ---
    pruned_schemes: set[QuantScheme] = set()

    def _record_prune(scheme: QuantScheme, reason: str) -> None:
        pruned_schemes.add(scheme)
        if cost_stats is not None:
            cost_stats.record_prune(reason)

    bytes_lb: dict[QuantScheme, int] = {}
    for scheme in schemes:
        if scheme == QuantScheme.FP32:
            continue
        lb = _quantized_bytes_lower_bound(mod, scheme, config.int4_group_size)
        if lb is not None:
            bytes_lb[scheme] = lb

    y_numel_analytic = _analytic_output_numel(mod, x_eval)
    analytic_work: float | None = None
    analytic_activation: int | None = None
    fp32_latency_analytic: float | None = None
    if y_numel_analytic is not None:
        analytic_work, analytic_activation = _analytic_work_bytes(
            mod, x_eval, y_numel_analytic
        )
        fp32_latency_analytic = _analytic_latency_ms(
            QuantScheme.FP32,
            orig_bytes,
            analytic_work,
            analytic_activation,
            x_eval.numel(),
            y_numel_analytic,
            hw,
        )

    def _latency_of(scheme: QuantScheme, qbytes: int) -> float:
        assert analytic_work is not None and analytic_activation is not None
        assert y_numel_analytic is not None
        return _analytic_latency_ms(
            scheme,
            qbytes,
            analytic_work,
            analytic_activation,
            x_eval.numel(),
            y_numel_analytic,
            hw,
        )

    for scheme in schemes:
        if scheme == QuantScheme.FP32:
            continue
        # Static QDQ requires real calibration stats unless explicitly allowed
        if scheme == QuantScheme.INT8_STATIC_QDQ and stats is None:
            _record_prune(scheme, _PRUNE_NO_CALIBRATION_STATS)
            continue
        if not _scheme_supported_on(mod, scheme):
            # build_quantized_module returns None for these (Conv2d carries
            # no dynamic/weight-only/FP8/INT4 lowering): never a candidate.
            _record_prune(scheme, _PRUNE_UNSUPPORTED_SCHEME)
            continue
        lb = bytes_lb.get(scheme)
        if lb is not None and lb >= orig_bytes:
            # Benefit upper bound is 0 (actual benefit is clamped at 0);
            # FP32 dominates on benefit (tied 0), distortion (0) and latency
            # (no greater: qbytes and overhead work are both no smaller).
            _record_prune(scheme, _PRUNE_NO_BYTES_SAVED)
            continue
        if latency_cap_ms is not None and lb is not None and fp32_latency_analytic is not None:
            lat_b = _latency_of(scheme, lb)
            if lat_b > latency_cap_ms and lat_b >= fp32_latency_analytic:
                _record_prune(scheme, _PRUNE_LATENCY_UNREACHABLE)
                continue

    # Degenerate domination: retained zero-distortion schemes (maximal ones,
    # so a retained dominator always survives) prune every scheme they beat
    # on benefit and latency, with a strictness edge in at least the
    # dimension the operative solver tie-breaks on (quality DP: benefit or
    # a positive/distortion-bin edge; latency DP: latency or distortion;
    # unknown direct-call mode: at least two of benefit/latency/distortion).
    # Distortion of a pruned scheme is >= 0 in all cases, so a
    # zero-distortion dominator never loses distortion; equality on every
    # dimension would let DP order pick the pruned scheme, so it is kept.
    if (
        isinstance(mod, nn.Linear)
        and layer_hessian is None
        and analytic_work is not None
        and y_numel_analytic is not None
    ):
        zero_schemes = [
            s
            for s in schemes
            if s in _ZERO_DISTORTION_SCHEMES and s not in pruned_schemes and s in bytes_lb
        ]
        if zero_schemes and _exact_zero_distortion_degenerate(mod, x_eval):

            def _benefit_ub(s: QuantScheme) -> float:
                return float(max(orig_bytes - bytes_lb[s], 0))

            def _degenerate_distortion_positive(s: QuantScheme) -> bool:
                # Exact-distortion positivity in the degenerate case: static
                # emits Qout(bias) (grid-lattice distance of the bias), half
                # schemes emit the half-rounded bias; zero schemes emit the
                # reference exactly (distortion 0, never positive).
                if y_numel_analytic == 0 or mod.bias is None:
                    return False
                if s == QuantScheme.INT8_STATIC_QDQ:
                    if mod.weight.dtype is not torch.float32:
                        return False
                    out_scale = _static_output_scale(stats, asymmetric_activation)
                    if out_scale is None:
                        return False
                    # Emitted-set distance (review round 1): a bias entry
                    # equal to fl32(k*s) is emitted unchanged by Qout, so
                    # its exact degenerate distortion is 0 -- a
                    # real-arithmetic lattice distance would falsely
                    # report it positive. dist > 0 here implies the
                    # emitted (clamped) value differs, hence exact
                    # distortion > 0; dist == 0 is conservative (clamped
                    # out-of-range lattice points still report False).
                    dist = _emitted_lattice_distance(mod.bias, out_scale)
                    return float((dist * dist).sum().item()) > 0.0
                if s in (QuantScheme.FP16, QuantScheme.BF16):
                    half_dtype = (
                        torch.float16 if s == QuantScheme.FP16 else torch.bfloat16
                    )
                    rounded = mod.bias.detach().to(half_dtype).float()
                    return bool((mod.bias.detach().float() != rounded).any().item())
                return False

            def _dominates(a: QuantScheme, b: QuantScheme) -> bool:
                if _benefit_ub(a) < _benefit_ub(b):
                    return False
                lat_a = _latency_of(a, bytes_lb[a])
                lat_b = _latency_of(b, bytes_lb[b])
                if lat_a > lat_b:
                    return False
                ben_gt = _benefit_ub(a) > _benefit_ub(b)
                lat_lt = lat_a < lat_b
                dist_pos = _degenerate_distortion_positive(b)
                if distortion_budget is not None:
                    strict = ben_gt or dist_pos
                elif latency_cap_ms is not None:
                    strict = lat_lt or dist_pos
                else:
                    strict = (ben_gt + lat_lt + dist_pos) >= 2
                return bool(strict)

            maximal = [
                d
                for d in zero_schemes
                if not any(o != d and _dominates(o, d) for o in zero_schemes)
            ]
            if maximal:
                for scheme in schemes:
                    if (
                        scheme == QuantScheme.FP32
                        or scheme in pruned_schemes
                        or scheme in zero_schemes
                    ):
                        continue
                    if scheme not in bytes_lb:
                        continue
                    if any(_dominates(d, scheme) for d in maximal):
                        _record_prune(scheme, _PRUNE_DEGENERATE_DOMINATED)
                for scheme in zero_schemes:
                    if scheme not in maximal and any(
                        _dominates(d, scheme) for d in maximal
                    ):
                        _record_prune(scheme, _PRUNE_DEGENERATE_DOMINATED)

    retained_schemes = [s for s in schemes if s not in pruned_schemes]
    # Reference forward: skipped only when FP32 is the sole survivor and the
    # output shape is analytic (work/activation accounting is shape-only).
    # A deferred static candidate is a non-FP32 survivor, so its lower-bound
    # path always has y_ref.
    y_ref: torch.Tensor | None = None
    scale_to_batch = 1.0 / max(x_eval.shape[0], 1)
    if any(s != QuantScheme.FP32 for s in retained_schemes) or y_numel_analytic is None:
        if cost_stats is not None:
            cost_stats.forward_evals += 1
        with torch.no_grad():
            y_ref = mod(x_eval).float()
            ref_energy = float(y_ref.pow(2).sum().item())
            scale_to_batch = 1.0 / max(x_eval.shape[0], 1)
        work_flops = _layer_work_flops(mod, x_eval, y_ref)
        activation_bytes = (x_eval.numel() + y_ref.numel()) * _dtype_bytes(mod.weight.dtype)
    else:
        assert analytic_work is not None and analytic_activation is not None
        work_flops = analytic_work
        activation_bytes = analytic_activation
        ref_energy = 0.0

    candidates: list[_CandidateEval] = []
    deferred_static = False
    for scheme in retained_schemes:
        if scheme == QuantScheme.FP32:
            if cost_stats is not None:
                cost_stats.candidate_attempts += 1
            candidates.append(
                _CandidateEval(
                    scheme=QuantScheme.FP32,
                    quantized_bytes=orig_bytes,
                    benefit_score=0.0,
                    distortion=0.0,
                    sqnr_db=120.0,
                    latency_ms=_roofline_latency_ms(
                        work_flops, orig_bytes + activation_bytes, hw
                    ),
                )
            )
            if cost_stats is not None:
                cost_stats.candidate_evals += 1
            continue
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            # MKT-1347: static QDQ is built and evaluated last, after every
            # other retained scheme has a measured candidate, so the
            # output-grid distortion lower bound can dominate it (or prove
            # it over the quality budget) before its forward is spent. The
            # candidate list is restored to scheme order below.
            deferred_static = True
            continue

        if cost_stats is not None:
            cost_stats.candidate_attempts += 1
        try:
            qmod = build_quantized_module(
                mod,
                scheme,
                int4_group_size=config.int4_group_size,
                stats=stats,
                asymmetric_activation=asymmetric_activation,
                hessian=layer_hessian,
                gptq_damp_percent=config.gptq_damp_percent,
                gptq_block_size=config.gptq_block_size,
                gptq_act_order=config.gptq_act_order,
            )
            if qmod is None:
                if cost_stats is not None:
                    cost_stats.record_prune(_PRUNE_UNSUPPORTED_SCHEME)
                continue

            qbytes = (
                qmod.effective_parameter_bytes()
                if hasattr(qmod, "effective_parameter_bytes")
                else orig_bytes
            )
            if cost_stats is not None:
                cost_stats.forward_evals += 1
            with torch.no_grad():
                y_q = _evaluate_quantized(qmod, x_eval).float()
                err_energy = float((y_ref - y_q).pow(2).sum().item())

            if err_energy <= 1e-18:
                sqnr = 120.0
            else:
                sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)

            est_global_distortion = err_energy * scale_to_batch * (amp ** 2)
            inflation = _DISTORTION_INFLATION.get(scheme, 1.0)
            if inflation != 1.0:
                # MKT-1338/1339: price calibrated-clip schemes at their
                # measured rollout distortion, not their in-range isolated
                # distortion (see the constants).
                est_global_distortion *= inflation
                if sqnr < 120.0:
                    sqnr -= 10.0 * math.log10(inflation)
            bytes_saved = max(orig_bytes - qbytes, 0)
            # Benefit is deterministic byte savings only. A throughput multiplier
            # would be a fabricated speed claim: speed must be measured per target.
            benefit = float(bytes_saved)

            ov_flops, ov_bytes = _qdq_overhead_work(
                scheme, x_eval.numel(), y_ref.numel()
            )
            candidates.append(
                _CandidateEval(
                    scheme=scheme,
                    quantized_bytes=qbytes,
                    benefit_score=benefit,
                    distortion=est_global_distortion,
                    sqnr_db=sqnr,
                    latency_ms=_roofline_latency_ms(
                        work_flops + ov_flops,
                        qbytes + activation_bytes + ov_bytes,
                        hw,
                    ),
                )
            )
            if cost_stats is not None:
                cost_stats.candidate_evals += 1
        except (RuntimeError, TypeError, ValueError) as exc:
            # MKT-1315: one bad scheme must not abort simplification. Record
            # the failure for the report surface and keep the candidates
            # that did evaluate (FP32 first among them).
            if cost_stats is not None:
                cost_stats.candidate_failures += 1
            if failures is not None:
                failures.append(
                    _CandidateEvalFailure(
                        layer_name=name,
                        scheme=scheme,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            qmod = None
            continue
        # Release the candidate buffers before the next scheme is built; otherwise
        # one full quantized copy stays alive through the next construction.
        del y_q, qmod

    if deferred_static:
        scheme = QuantScheme.INT8_STATIC_QDQ
        if cost_stats is not None:
            cost_stats.candidate_attempts += 1
        try:
            qmod = build_quantized_module(
                mod,
                scheme,
                int4_group_size=config.int4_group_size,
                stats=stats,
                asymmetric_activation=asymmetric_activation,
                hessian=layer_hessian,
                gptq_damp_percent=config.gptq_damp_percent,
                gptq_block_size=config.gptq_block_size,
                gptq_act_order=config.gptq_act_order,
            )
            if qmod is None:
                if cost_stats is not None:
                    cost_stats.record_prune(_PRUNE_UNSUPPORTED_SCHEME)
            else:
                qbytes = (
                    qmod.effective_parameter_bytes()
                    if hasattr(qmod, "effective_parameter_bytes")
                    else orig_bytes
                )
                benefit_b = float(max(orig_bytes - qbytes, 0))
                assert y_ref is not None
                latency_b = _analytic_latency_ms(
                    scheme,
                    qbytes,
                    work_flops,
                    activation_bytes,
                    x_eval.numel(),
                    y_ref.numel(),
                    hw,
                )
                dlb: float | None = None
                if mod.weight.dtype is torch.float32:
                    try:
                        out_scale = _static_output_scale(stats, asymmetric_activation)
                        if out_scale is not None:
                            dlb = _static_grid_distortion_lower_bound(
                                y_ref,
                                out_scale,
                                scale_to_batch,
                                amp,
                                _DISTORTION_INFLATION.get(scheme, 1.0),
                            )
                    except (RuntimeError, TypeError, ValueError, OverflowError):
                        # A bound that cannot be computed cannot prune: fall
                        # through to the ordinary forward evaluation below.
                        dlb = None
                    if dlb is not None and not math.isfinite(dlb):
                        dlb = None
                prune_reason: str | None = None
                if dlb is not None and distortion_budget is not None and dlb > distortion_budget:
                    # Quality-mode DP can never admit a candidate whose
                    # distortion alone exceeds the total budget (its bucket
                    # count exceeds the DP width), and the guardrail only
                    # upgrades to strictly safer candidates, so this scheme
                    # is unreachable in both consumers. Latency mode passes
                    # no distortion budget (its objective ignores it).
                    prune_reason = _PRUNE_STATIC_GRID_OVER_BUDGET
                elif dlb is not None:
                    # Strictness (MKT-1347): weak dominance alone is not
                    # enough for bit-identical selections, because both
                    # solvers break exact ties by candidate order (bucketed
                    # DP strict-> updates; latency Pareto pruning keeps the
                    # first state). Require a strict edge on the dimension
                    # the operative solver breaks ties with: quality mode
                    # (benefit, or strictly fewer distortion bins than the
                    # lower bound -- hence than static's actual distortion);
                    # latency mode (latency, or distortion below the bound);
                    # unknown direct-call mode (benefit plus one of those).
                    def _strictly_dominates(c: _CandidateEval) -> bool:
                        if not (
                            c.benefit_score >= benefit_b
                            and c.latency_ms <= latency_b
                            and c.distortion <= dlb
                        ):
                            return False
                        assert dlb is not None
                        if distortion_budget is not None:

                            def _bins(d: float) -> int:
                                return (
                                    0
                                    if d == 0.0
                                    else int(
                                        math.ceil(
                                            (d / max(distortion_budget, 1e-18)) * 400
                                        )
                                    )
                                )

                            return c.benefit_score > benefit_b or _bins(
                                c.distortion
                            ) < _bins(dlb)
                        if latency_cap_ms is not None:
                            return c.latency_ms < latency_b or c.distortion < dlb
                        return c.benefit_score > benefit_b and (
                            c.latency_ms < latency_b or c.distortion < dlb
                        )

                    if any(_strictly_dominates(c) for c in candidates):
                        # A measured candidate dominates static on benefit and
                        # latency with distortion at or below static's priced
                        # lower bound, hence at or below its actual priced
                        # distortion, with a solver-visible strict edge:
                        # swapping static for it never worsens (and strictly
                        # improves the tie-broken reconstruction of) the
                        # knapsack objective/feasibility, the latency DP, or
                        # a guardrail upgrade (benefit loss and distortion
                        # relief both improve), and it stays in the list.
                        prune_reason = _PRUNE_STATIC_GRID_DOMINATED
                if prune_reason is not None:
                    if cost_stats is not None:
                        cost_stats.record_prune(prune_reason)
                else:
                    if cost_stats is not None:
                        cost_stats.forward_evals += 1
                    with torch.no_grad():
                        y_q = _evaluate_quantized(qmod, x_eval).float()
                        err_energy = float((y_ref - y_q).pow(2).sum().item())

                    if err_energy <= 1e-18:
                        sqnr = 120.0
                    else:
                        sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)

                    est_global_distortion = err_energy * scale_to_batch * (amp ** 2)
                    inflation = _DISTORTION_INFLATION.get(scheme, 1.0)
                    if inflation != 1.0:
                        est_global_distortion *= inflation
                        if sqnr < 120.0:
                            sqnr -= 10.0 * math.log10(inflation)
                    bytes_saved = max(orig_bytes - qbytes, 0)
                    benefit = float(bytes_saved)
                    ov_flops, ov_bytes = _qdq_overhead_work(
                        scheme, x_eval.numel(), y_ref.numel()
                    )
                    candidates.append(
                        _CandidateEval(
                            scheme=scheme,
                            quantized_bytes=qbytes,
                            benefit_score=benefit,
                            distortion=est_global_distortion,
                            sqnr_db=sqnr,
                            latency_ms=_roofline_latency_ms(
                                work_flops + ov_flops,
                                qbytes + activation_bytes + ov_bytes,
                                hw,
                            ),
                        )
                    )
                    if cost_stats is not None:
                        cost_stats.candidate_evals += 1
                    del y_q
                del qmod
        except (RuntimeError, TypeError, ValueError) as exc:
            if cost_stats is not None:
                cost_stats.candidate_failures += 1
            if failures is not None:
                failures.append(
                    _CandidateEvalFailure(
                        layer_name=name,
                        scheme=scheme,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            qmod = None

    # Restore scheme order: the deferred static candidate was appended last,
    # and knapsack tie-breaking depends on candidate order.
    scheme_order = {s: idx for idx, s in enumerate(schemes)}
    candidates.sort(key=lambda c: scheme_order[c.scheme])
    return orig_bytes, candidates


def _solve_latency_knapsack(
    layer_names: list[str],
    all_candidates: dict[str, list[_CandidateEval]],
    max_latency_ms: float,
) -> dict[str, _CandidateEval]:
    """Exact Pareto DP minimizing total distortion subject to a latency cap.

    States are ``(latency_ms, distortion, choices)``; dominated states
    (another state no slower and no more distorting) are pruned each layer,
    so the result is the budget-feasible optimum -- no bucket rounding.
    When even the cheapest assignment exceeds the cap, fall back to the
    per-layer minimum-latency candidate (the minimum total latency).
    """
    states: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]
    for name in layer_names:
        expanded: list[tuple[float, float, tuple[int, ...]]] = []
        for latency, distortion, choices in states:
            for c_idx, cand in enumerate(all_candidates[name]):
                total_latency = latency + cand.latency_ms
                if total_latency <= max_latency_ms:
                    expanded.append(
                        (total_latency, distortion + cand.distortion, choices + (c_idx,))
                    )
        if not expanded:
            return {
                n: min(all_candidates[n], key=lambda c: (c.latency_ms, c.distortion))
                for n in layer_names
            }
        expanded.sort(key=lambda s: (s[0], s[1]))
        states = []
        best_distortion = math.inf
        for state in expanded:
            if state[1] < best_distortion:
                states.append(state)
                best_distortion = state[1]

    _, _, best_choices = min(states, key=lambda s: (s[1], s[0]))
    return {
        name: all_candidates[name][c_idx]
        for name, c_idx in zip(layer_names, best_choices)
    }


def _solve_multiple_choice_knapsack(
    layer_names: list[str],
    all_candidates: dict[str, list[_CandidateEval]],
    distortion_budget: float,
    num_buckets: int = 400,
    *,
    mode: str = _MEET_QUALITY,
    max_latency_ms: float | None = None,
) -> dict[str, _CandidateEval]:
    """Multiple-choice knapsack in quality or latency mode.

    ``meet_quality_maximize_speed`` (default, legacy): bucketed DP
    maximizing benefit (deterministic byte savings) within
    ``distortion_budget`` -- decisions are unchanged from the pre-MKT-305
    solver. ``meet_latency_maximize_quality``: exact Pareto DP minimizing
    total distortion subject to total ``latency_ms <= max_latency_ms``
    (the distortion budget is then unused).
    """
    if mode not in (_MEET_QUALITY, _MEET_LATENCY):
        raise ValueError(
            f"mode must be {_MEET_QUALITY!r} or {_MEET_LATENCY!r}, got {mode!r}"
        )
    if mode == _MEET_LATENCY:
        if max_latency_ms is None or max_latency_ms <= 0:
            raise ValueError("max_latency_ms must be positive in latency mode")
        return _solve_latency_knapsack(layer_names, all_candidates, float(max_latency_ms))
    if distortion_budget <= 0 or not layer_names:
        return {name: all_candidates[name][0] for name in layer_names}

    neg_inf = -1e30
    dp: list[float] = [0.0] + [neg_inf] * num_buckets
    backptr: list[list[int]] = []

    for name in layer_names:
        cands = all_candidates[name]
        next_dp = [neg_inf] * (num_buckets + 1)
        layer_ptr = [0] * (num_buckets + 1)

        for b in range(num_buckets + 1):
            if dp[b] <= neg_inf / 2:
                continue
            for c_idx, cand in enumerate(cands):
                cost_bins = (
                    0
                    if cand.distortion == 0.0
                    else int(math.ceil((cand.distortion / max(distortion_budget, 1e-18)) * num_buckets))
                )
                nb = b + cost_bins
                if nb <= num_buckets:
                    val = dp[b] + cand.benefit_score
                    if val > next_dp[nb]:
                        next_dp[nb] = val
                        layer_ptr[nb] = c_idx

        dp = next_dp
        backptr.append(layer_ptr)

    best_b = max(range(num_buckets + 1), key=lambda b: dp[b])
    if dp[best_b] <= neg_inf / 2:
        return {name: all_candidates[name][0] for name in layer_names}

    chosen: dict[str, _CandidateEval] = {}
    curr_b = best_b
    for idx in range(len(layer_names) - 1, -1, -1):
        name = layer_names[idx]
        c_idx = backptr[idx][curr_b]
        cand = all_candidates[name][c_idx]
        chosen[name] = cand
        cost_bins = (
            0
            if cand.distortion == 0.0
            else int(math.ceil((cand.distortion / max(distortion_budget, 1e-18)) * num_buckets))
        )
        curr_b = max(curr_b - cost_bins, 0)

    return chosen


def _measure_end_to_end_fidelity(
    gm: fx.GraphModule,
    verification_batches: list[tuple[Any, ...]],
    reference_outputs: list[torch.Tensor],
) -> FidelityMetrics | None:
    if not verification_batches or not reference_outputs:
        return None
    ref_cat: list[torch.Tensor] = []
    approx_cat: list[torch.Tensor] = []
    with chunked_quantized_forwards(gm), torch.no_grad():
        for batch, ref_t in zip(verification_batches, reference_outputs):
            raw = gm(*batch)
            app_t = _extract_primary_tensor(raw)
            if app_t is not None:
                ref_cat.append(ref_t.detach().float().reshape(-1).cpu())
                approx_cat.append(app_t.detach().float().reshape(-1).cpu())
    if not ref_cat:
        return None
    return FidelityMetrics.compute(torch.cat(ref_cat), torch.cat(approx_cat))


def run_mixed_precision_quantization(
    gm: fx.GraphModule,
    config: QuantizationConfig,
    profile: CalibrationProfile | None = None,
    verification_batches: list[tuple[Any, ...]] | None = None,
    quantization_map: dict[str, LayerQuantDecision] | None = None,
    target_backend: TargetBackendProfile | None = None,
    skip_rewrites: set[str] | None = None,
    force_fp32_layers: set[str] | None = None,
    applied_items: set[str] | None = None,
    hardware: HardwareProfile | None = None,
    cost_stats: PlannerCostStats | None = None,
) -> list[RewriteEvent]:
    """Run SmoothQuant/Hadamard outlier smoothing and assign optimal per-op precision across Linear & Conv2d.

    Default quality mode maximizes byte savings subject to the measured
    distortion budget. Opt-in latency mode (``config.planner_mode`` =
    ``meet_latency_maximize_quality`` with ``config.max_latency_ms``)
    minimizes total distortion subject to the deterministic roofline
    latency cap (``_roofline_latency_ms``); the end-to-end guardrail then
    only upgrades assignments that keep the total within the cap.
    """
    if not config.enabled:
        return []

    if config.planner_mode not in (_MEET_QUALITY, _MEET_LATENCY):
        raise ValueError(
            f"planner_mode must be {_MEET_QUALITY!r} or {_MEET_LATENCY!r}, "
            f"got {config.planner_mode!r}"
        )
    latency_mode = config.planner_mode == _MEET_LATENCY
    if latency_mode and (config.max_latency_ms is None or config.max_latency_ms <= 0):
        raise ValueError(
            "max_latency_ms must be positive when planner_mode is "
            f"{_MEET_LATENCY!r}"
        )

    events: list[RewriteEvent] = []
    qmap = quantization_map if quantization_map is not None else {}

    # 1. Exact algebraic outlier smoothing prior to quantization!
    if config.enable_residual_rotation:
        events.extend(
            apply_residual_stream_rotations(
                gm,
                skip_rewrites=skip_rewrites,
                enable_fwht_insertion=config.enable_residual_fwht_insertion,
                fwht_min_sqnr_gain_db=config.residual_fwht_min_sqnr_gain_db,
                calibration_batches=list(verification_batches) if verification_batches else None,
            )
        )
    if config.enable_hadamard_rotation:
        events.extend(apply_hadamard_lowrank_smoothing(gm, skip_rewrites=skip_rewrites))
    if config.enable_smoothquant and profile is not None:
        events.extend(
            apply_smoothquant_migration(gm, profile, config, skip_rewrites=skip_rewrites)
        )
    if config.enable_awq_scaling and profile is not None:
        events.extend(apply_awq_scaling(gm, profile, config, skip_rewrites=skip_rewrites))

    asymmetric_act = bool(
        target_backend is not None and target_backend.qdq_dialect == QDQDialect.QNN_STATIC_ASYMMETRIC
    )

    forced_fp32 = set(force_fp32_layers or ())
    eligible_mods: dict[str, nn.Module] = {}
    for name, mod in gm.named_modules():
        if name in forced_fp32 or (
            skip_rewrites is not None and f"quant:{name}" in skip_rewrites
        ):
            continue
        if type(mod) is nn.Linear and mod.weight.numel() >= config.min_weight_elements:
            # Reference the graph's module, not a copy. Candidate evaluation and
            # quantized-module construction only read exact Linear/Conv2d state,
            # and the selected module replaces this one by name, so a private
            # copy would only duplicate storage for the whole planning phase.
            eligible_mods[name] = mod
        elif (
            config.quantize_conv2d
            and type(mod) is nn.Conv2d
            and mod.weight.numel() >= config.min_weight_elements
        ):
            eligible_mods[name] = mod

    if cost_stats is not None:
        cost_stats.layers = len(eligible_mods)
    if not eligible_mods:
        return events

    resolved_hardware = (
        hardware
        if hardware is not None
        else (target_backend.hardware if target_backend is not None else HardwareProfile())
    )

    # MKT-1347: the distortion budget depends only on reference outputs /
    # eligible weights, so it is computed before candidate evaluation and
    # handed to the per-layer evaluator (quality mode only) for the
    # static-grid over-budget prune; latency mode passes its cap instead.
    if profile is not None and profile.reference_outputs:
        sample_ref_energy = sum(
            float(t.float().pow(2).sum().item()) / max(t.shape[0], 1)
            for t in profile.reference_outputs
        ) / len(profile.reference_outputs)
    else:
        sample_ref_energy = sum(
            float(m.weight.detach().float().pow(2).sum().item())  # type: ignore[union-attr]
            for m in eligible_mods.values()
        )

    sqnr_ratio = 10.0 ** (-config.min_sqnr_db / 10.0)
    l2_ratio = config.max_relative_l2_error ** 2
    allowed_noise_ratio = min(sqnr_ratio, l2_ratio)
    distortion_budget = max(sample_ref_energy * allowed_noise_ratio, 1e-12)

    orig_bytes_map: dict[str, int] = {}
    candidates_map: dict[str, list[_CandidateEval]] = {}
    candidate_failures: list[_CandidateEvalFailure] = []
    for name, mod in eligible_mods.items():
        obytes, cands = _evaluate_layer_candidates(
            name, mod, config, profile, asymmetric_activation=asymmetric_act,
            hardware=resolved_hardware, failures=candidate_failures,
            cost_stats=cost_stats,
            latency_cap_ms=(
                float(config.max_latency_ms)
                if latency_mode and config.max_latency_ms is not None
                else None
            ),
            distortion_budget=None if latency_mode else distortion_budget,
        )
        orig_bytes_map[name] = obytes
        candidates_map[name] = cands

    for failure in candidate_failures:
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="quantization_candidate_evaluation_failed",
                description=(
                    f"Candidate {failure.scheme.value} evaluation failed for "
                    f"{failure.layer_name}: {failure.error}; continuing with "
                    "the remaining candidates (FP32 included)"
                ),
                target_nodes=(failure.layer_name,),
            )
        )

    layer_names = list(eligible_mods.keys())
    if latency_mode:
        selected = _solve_multiple_choice_knapsack(
            layer_names,
            candidates_map,
            distortion_budget,
            mode=config.planner_mode,
            max_latency_ms=config.max_latency_ms,
        )
    else:
        selected = _solve_multiple_choice_knapsack(layer_names, candidates_map, distortion_budget)

    compensated: list[str] = []
    for name, cand in selected.items():
        stats = profile.layer_stats.get(name) if profile is not None else None
        layer_hessian = hessian_for_module(eligible_mods[name], stats) if config.enable_gptq else None
        if layer_hessian is not None and cand.scheme in GPTQ_SUPPORTED_SCHEMES:
            compensated.append(name)
        qmod = build_quantized_module(
            eligible_mods[name],
            cand.scheme,
            int4_group_size=config.int4_group_size,
            stats=stats,
            asymmetric_activation=asymmetric_act,
            hessian=layer_hessian,
            gptq_damp_percent=config.gptq_damp_percent,
            gptq_block_size=config.gptq_block_size,
            gptq_act_order=config.gptq_act_order,
        )
        assert qmod is not None
        _set_submodule(gm, name, qmod)

    # End-to-end verification & automatic greedy precision upgrade guardrail
    if (
        config.verify_end_to_end
        and verification_batches
        and profile is not None
        and profile.reference_outputs
    ):
        while True:
            if cost_stats is not None:
                cost_stats.end_to_end_measures += 1
            fid = _measure_end_to_end_fidelity(gm, verification_batches, profile.reference_outputs)
            if fid is None:
                break
            if (
                fid.sqnr_db >= config.min_sqnr_db - 0.25
                and fid.relative_l2_error <= config.max_relative_l2_error * 1.02
            ):
                break

            # In latency mode a guardrail upgrade must not break the hard
            # cap: only targets whose latency delta fits the remaining slack
            # are eligible (quality mode slack is infinite, legacy path).
            latency_slack = (
                float(config.max_latency_ms)
                - sum(selected[n].latency_ms for n in layer_names)
                if latency_mode
                else math.inf
            )
            best_upgrade: tuple[float, str, _CandidateEval] | None = None
            for name in layer_names:
                curr = selected[name]
                if curr.scheme == QuantScheme.FP32:
                    continue
                safer_cands = [
                    c
                    for c in candidates_map[name]
                    if c.distortion < curr.distortion * 0.5
                    and c.latency_ms - curr.latency_ms <= latency_slack
                ]
                if not safer_cands:
                    fallback = candidates_map[name][0]
                    if fallback.latency_ms - curr.latency_ms <= latency_slack:
                        safer_cands = [fallback]
                if not safer_cands:
                    continue
                target_cand = min(
                    safer_cands,
                    key=lambda c: (curr.benefit_score - c.benefit_score)
                    / max(curr.distortion - c.distortion, 1e-15),
                )
                relief_score = (curr.distortion - target_cand.distortion) / max(
                    curr.benefit_score - target_cand.benefit_score, 1.0
                )
                if best_upgrade is None or relief_score > best_upgrade[0]:
                    best_upgrade = (relief_score, name, target_cand)

            if best_upgrade is None:
                break

            _, up_name, up_cand = best_upgrade
            if cost_stats is not None:
                cost_stats.guardrail_upgrades += 1
            selected[up_name] = up_cand
            stats = profile.layer_stats.get(up_name) if profile is not None else None
            up_mod = build_quantized_module(
                eligible_mods[up_name],
                up_cand.scheme,
                int4_group_size=config.int4_group_size,
                stats=stats,
                asymmetric_activation=asymmetric_act,
                hessian=hessian_for_module(eligible_mods[up_name], stats)
                if config.enable_gptq
                else None,
                gptq_damp_percent=config.gptq_damp_percent,
                gptq_block_size=config.gptq_block_size,
                gptq_act_order=config.gptq_act_order,
            )
            assert up_mod is not None
            _set_submodule(gm, up_name, up_mod)

    gm.recompile()

    scheme_counts: dict[str, int] = {}
    total_before = 0
    total_after = 0
    protected_count = 0
    for name in layer_names:
        cand = selected[name]
        ob = orig_bytes_map[name]
        total_before += ob
        total_after += cand.quantized_bytes
        scheme_counts[cand.scheme.value] = scheme_counts.get(cand.scheme.value, 0) + 1
        if is_protected_module(name, config.protected_module_patterns):
            protected_count += 1
        mod_obj = eligible_mods[name]
        qmap[name] = LayerQuantDecision(
            node_name=name,
            module_type=type(mod_obj).__name__,
            scheme=cand.scheme,
            weight_shape=tuple(mod_obj.weight.shape),  # type: ignore[union-attr]
            original_bytes=ob,
            quantized_bytes=cand.quantized_bytes,
            estimated_error=cand.distortion,
            estimated_sqnr_db=cand.sqnr_db,
        )
        if applied_items is not None and cand.scheme != QuantScheme.FP32:
            applied_items.add(f"quant:{name}")

    if compensated:
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="gptq_hessian_compensation",
                description=(
                    f"Hessian-compensated GPTQ rounding on {len(compensated)} layer(s) "
                    f"(damp_percent={config.gptq_damp_percent:g}, "
                    f"block_size={config.gptq_block_size}, "
                    f"act_order={'on' if config.gptq_act_order else 'off'})"
                ),
                target_nodes=tuple(compensated),
            )
        )

    if any(c.scheme != QuantScheme.FP32 for c in selected.values()) or protected_count > 0:
        prot_note = f", {protected_count} safety-protected head(s)" if protected_count else ""
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="sensitivity_knapsack_mixed_precision",
                description=(
                    f"Assigned mixed precision across {len(layer_names)} Linear/Conv2d op(s){prot_note}: "
                    f"{scheme_counts}, compressing weights "
                    f"{total_before / 1024:.1f} KB -> {total_after / 1024:.1f} KB "
                    f"(target min_sqnr={config.min_sqnr_db:.1f} dB)"
                ),
                bytes_delta=float(total_after - total_before),
            )
        )
    return events
