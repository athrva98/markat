# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Robotics, Autonomous Vehicle, and Diffusion/Flow-Matching graph optimization passes."""

from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    LoopHoistReport,
    RolloutConvention,
    SceneCacheQuantization,
    calibrate_scene_cache_quantization,
    hoist_loop_invariant_conditioning,
)
from markat.robotics.multistream import vectorize_isomorphic_streams

__all__ = [
    "HoistedDiffusionRollout",
    "LoopHoistReport",
    "RolloutConvention",
    "SceneCacheQuantization",
    "calibrate_scene_cache_quantization",
    "hoist_loop_invariant_conditioning",
    "vectorize_isomorphic_streams",
]
