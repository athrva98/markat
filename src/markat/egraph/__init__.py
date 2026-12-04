# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Local equality saturation (e-graph) engine and FX algebraic pass runner."""

from markat.egraph.core import ClassMeta, EGraph, ENode, PatOp, PatVar, RewriteRule
from markat.egraph.pass_runner import run_egraph_simplification

__all__ = [
    "ClassMeta",
    "EGraph",
    "ENode",
    "PatOp",
    "PatVar",
    "RewriteRule",
    "run_egraph_simplification",
]
