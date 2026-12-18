# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Quantized inference operators, SmoothQuant/Hadamard smoothing, and mixed-precision planner."""

from markat.quantization.ops import (
    FP8E4M3QDQLinear,
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    INT4GroupwiseLinear,
    INT8DynamicLinear,
    INT8WeightOnlyLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
)
from markat.quantization.gptq import (
    GPTQ_BLOCK_SIZE, GPTQ_DAMP_PERCENT, GPTQ_SUPPORTED_SCHEMES, GptqResult,
    HessianAccumulator, gptq_fp8_codes, gptq_groupwise_codes, gptq_per_row_codes,
    gptq_quantize, hessian_for_module,
)
from markat.quantization.planner import PlannerCostStats, run_mixed_precision_quantization
from markat.quantization.ponnx_choices import (
    PonnXQuantChoicePlan,
    PrecisionCandidateSpec,
    annotate_model_quant_choices,
    build_quant_choice_site,
    plan_quant_ponnx_choices,
)
from markat.quantization.rotations import apply_residual_stream_rotations
from markat.quantization.scaling import (
    ScalingSearchResult, apply_awq_scaling, migration_scales, quantized_output_mse, search_activation_scaling)
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
    build_block_hadamard,
)

__all__ = [
    "GPTQ_BLOCK_SIZE",
    "GPTQ_DAMP_PERCENT",
    "GPTQ_SUPPORTED_SCHEMES",
    "FP8E4M3QDQLinear",
    "GptqResult",
    "HessianAccumulator",
    "HalfPrecisionConv2d",
    "HalfPrecisionLinear",
    "INT4GroupwiseLinear",
    "INT8DynamicLinear",
    "INT8WeightOnlyLinear",
    "StaticINT8QDQConv2d",
    "StaticINT8QDQLinear",
    "ScalingSearchResult", "apply_awq_scaling", "migration_scales", "quantized_output_mse", "search_activation_scaling",
    "apply_hadamard_lowrank_smoothing",
    "apply_residual_stream_rotations",
    "apply_smoothquant_migration",
    "build_block_hadamard",
    "gptq_fp8_codes",
    "gptq_groupwise_codes",
    "gptq_per_row_codes",
    "gptq_quantize",
    "hessian_for_module",
    "PlannerCostStats",
    "PonnXQuantChoicePlan",
    "PrecisionCandidateSpec",
    "annotate_model_quant_choices",
    "build_quant_choice_site",
    "plan_quant_ponnx_choices",
    "run_mixed_precision_quantization",
]
