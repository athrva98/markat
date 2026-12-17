# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonical compiler IR primitives for Markat (ticket MKT-101)."""

from markat.ir.canonicalize import canonicalize_graph
from markat.ir.ops_registry import OP_REGISTRY, OpDescriptor, lookup_module_op, lookup_op
from markat.ir.regions import (
    Region,
    collect_lifted_region_constants,
    describe_regions,
    discover_regions,
    prune_unused_region_operands,
    transform_regions,
    unroll_scan_regions,
)

__all__ = [
    "OP_REGISTRY",
    "OpDescriptor",
    "Region",
    "canonicalize_graph",
    "collect_lifted_region_constants",
    "describe_regions",
    "discover_regions",
    "lookup_module_op",
    "lookup_op",
    "prune_unused_region_operands",
    "transform_regions",
    "unroll_scan_regions",
]
