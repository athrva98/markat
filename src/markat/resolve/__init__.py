# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 and Stage-2 polymorphic ONNX choice-group resolution."""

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
    "Stage1ScreeningResult",
    "Stage2ResolutionResult",
    "extract_choice_group_candidates",
    "resolve_whole_graph",
    "screen_choice_groups",
]
