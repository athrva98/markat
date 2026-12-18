# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-1, Stage-2, timing cache, multi-regime, and CLI resolution pipeline for ``.ponnx``."""

from markat.resolve.cache import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    TimingCache,
    TimingCacheKey,
    WarmStartPriors,
    canonical_ep_name,
    canonical_model_hash,
    extract_input_shapes,
    extract_op_signature,
)
from markat.resolve.pipeline import (
    ResolvePipelineResult,
    replay_lock,
    resolve_ponnx,
    synthesize_ponnx_input_feed,
)
from markat.resolve.regimes import (
    RegimeArtifact,
    RegimeManifest,
    RegimeSpec,
    resolve_regimes,
    select_regime_for_shape,
)
from markat.resolve.screener import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
    screen_choice_groups,
)
from markat.resolve.stage2 import (
    Stage2ResolutionResult,
    resolve_whole_graph,
)

__all__ = [
    "CachedRuntimeOracle",
    "HardwareFingerprint",
    "RegimeArtifact",
    "RegimeManifest",
    "RegimeSpec",
    "ResolvePipelineResult",
    "Stage1ScreeningResult",
    "Stage2ResolutionResult",
    "TimingCache",
    "TimingCacheKey",
    "WarmStartPriors",
    "canonical_ep_name",
    "canonical_model_hash",
    "extract_choice_group_candidates",
    "extract_input_shapes",
    "extract_op_signature",
    "replay_lock",
    "resolve_ponnx",
    "resolve_regimes",
    "resolve_whole_graph",
    "screen_choice_groups",
    "select_regime_for_shape",
    "synthesize_ponnx_input_feed",
]
