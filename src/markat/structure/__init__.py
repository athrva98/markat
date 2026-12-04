# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Structural analysis and specialization for attention masks and structured weights."""

from markat.structure.mask_analyzer import AttentionMaskAnalysis, MaskKind, analyze_attention_mask
from markat.structure.ops import (
    BlockDiagonalLinear,
    BlockSparseAttention,
    DecomposedFastAttention,
    LowRankLinear,
)
from markat.structure.specializer import run_structural_specialization

__all__ = [
    "AttentionMaskAnalysis",
    "BlockDiagonalLinear",
    "BlockSparseAttention",
    "DecomposedFastAttention",
    "LowRankLinear",
    "MaskKind",
    "analyze_attention_mask",
    "run_structural_specialization",
]
