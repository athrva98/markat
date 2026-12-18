# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Markat v0.2: Algebraic, structural, Robotics/AV, and target-aware PyTorch-to-ONNX/QDQ compiler."""

from markat.backends.profiles import QDQDialect, TargetBackendProfile
from markat.benchmark import (
    BenchmarkResult,
    benchmark_onnx_artifact,
    benchmark_simplified,
)
from markat.config import (
    AlgebraicConfig,
    HardwareProfile,
    QuantScheme,
    QuantizationConfig,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.cost_model import RooflineCostModel
from markat.diagnostics.bisect import BisectResult, BisectSelection, bisect_regression
from markat.diagnostics.provenance import NodeLineage, RewriteRecord
from markat.exporter.onnx_export import (
    MultiRateBundleReport,
    ONNXExportReport,
    export_hoisted_bundle,
    export_onnx,
)
from markat.frontend.safetensors_store import (
    ingest_from_safetensors,
    materialize_from_safetensors,
)
from markat.ponnx.exporter import ExportPonnXReport, export_ponnx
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
from markat.quantization.rotations import apply_residual_stream_rotations
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
    build_block_hadamard,
)
from markat.report import (
    FidelityMetrics,
    GraphStats,
    LayerQuantDecision,
    PhaseCostRecord,
    RewriteEvent,
    SimplificationReport,
)
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    LoopHoistReport,
    SceneCacheQuantization,
    hoist_loop_invariant_conditioning,
)
from markat.robotics.multistream import vectorize_isomorphic_streams
from markat.simplifier import MarkatSimplifier, simplify
from markat.structure.ops import (
    BlockDiagonalLinear,
    BlockSparseAttention,
    DecomposedFastAttention,
    LowRankLinear,
)

__version__ = "0.5.0"

__all__ = [
    "AlgebraicConfig",
    "BenchmarkResult",
    "BisectResult",
    "BisectSelection",
    "BlockDiagonalLinear",
    "BlockSparseAttention",
    "DecomposedFastAttention",
    "ExportPonnXReport",
    "FP8E4M3QDQLinear",
    "FidelityMetrics",
    "GraphStats",
    "HalfPrecisionConv2d",
    "HalfPrecisionLinear",
    "HardwareProfile",
    "HoistedDiffusionRollout",
    "INT4GroupwiseLinear",
    "INT8DynamicLinear",
    "INT8WeightOnlyLinear",
    "LayerQuantDecision",
    "LoopHoistReport",
    "LowRankLinear",
    "MarkatSimplifier",
    "NodeLineage",
    "MultiRateBundleReport",
    "ONNXExportReport",
    "PhaseCostRecord",
    "QDQDialect",
    "QuantScheme",
    "QuantizationConfig",
    "RewriteEvent",
    "RewriteRecord",
    "RoboticsConfig",
    "RooflineCostModel",
    "SceneCacheQuantization",
    "SimplificationConfig",
    "SimplificationReport",
    "StaticINT8QDQConv2d",
    "StaticINT8QDQLinear",
    "StructuralConfig",
    "TargetBackendProfile",
    "apply_hadamard_lowrank_smoothing",
    "apply_residual_stream_rotations",
    "apply_smoothquant_migration",
    "benchmark_onnx_artifact",
    "benchmark_simplified",
    "bisect_regression",
    "build_block_hadamard",
    "export_hoisted_bundle",
    "export_onnx",
    "export_ponnx",
    "hoist_loop_invariant_conditioning",
    "ingest_from_safetensors",
    "materialize_from_safetensors",
    "simplify",
    "vectorize_isomorphic_streams",
]
