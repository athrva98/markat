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
from markat.quantization.planner import run_mixed_precision_quantization
from markat.quantization.rotations import apply_residual_stream_rotations
from markat.quantization.scaling import (
    ScalingSearchResult, apply_awq_scaling, migration_scales, quantized_output_mse, search_activation_scaling)
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
    build_block_hadamard,
)

__all__ = [
    "FP8E4M3QDQLinear",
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
    "run_mixed_precision_quantization",
]
