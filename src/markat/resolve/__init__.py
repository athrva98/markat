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
from markat.resolve.legality import (
    extract_backend_preferred_seeds,
    filter_candidates_for_backend,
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
from markat.resolve.trt import (
    DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    build_trt_provider_options,
    extract_trt_boundary_seeds,
    is_trt_backend,
    prune_trt_candidates,
    resolve_trt_cache_dir,
    score_trt_candidate,
)

__all__ = [
    "CachedRuntimeOracle",
    "DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP",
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
    "build_trt_provider_options",
    "canonical_ep_name",
    "canonical_model_hash",
    "extract_backend_preferred_seeds",
    "extract_choice_group_candidates",
    "extract_input_shapes",
    "extract_op_signature",
    "extract_trt_boundary_seeds",
    "filter_candidates_for_backend",
    "is_trt_backend",
    "prune_trt_candidates",
    "replay_lock",
    "resolve_ponnx",
    "resolve_regimes",
    "resolve_trt_cache_dir",
    "resolve_whole_graph",
    "score_trt_candidate",
    "screen_choice_groups",
    "select_regime_for_shape",
    "synthesize_ponnx_input_feed",
]
