# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Local equality saturation (e-graph) engine and FX algebraic pass runner."""

from markat.egraph.choice_partitioner import ChoiceSiteSpec, partition_choice_sites
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import (
    SYMBOLIC_WEIGHT_OPS,
    WeightRecipeEvaluator,
    propagate_weight_meta,
)
from markat.egraph.pass_runner import run_egraph_simplification

__all__ = [
    "ChoiceSiteSpec",
    "ClassMeta",
    "ENode",
    "SYMBOLIC_WEIGHT_OPS",
    "WeightRecipeEvaluator",
    "partition_choice_sites",
    "propagate_weight_meta",
    "run_egraph_simplification",
]
