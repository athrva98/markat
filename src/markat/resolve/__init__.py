# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 and Stage-2 polymorphic ONNX choice-group resolution."""

from markat.resolve.screener import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
    screen_choice_groups,
)

__all__ = [
    "Stage1ScreeningResult",
    "extract_choice_group_candidates",
    "screen_choice_groups",
]
