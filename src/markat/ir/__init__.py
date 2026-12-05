# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonical compiler IR primitives for Markat (ticket MKT-101)."""

from markat.ir.canonicalize import canonicalize_graph
from markat.ir.ops_registry import OP_REGISTRY, OpDescriptor, lookup_op

__all__ = ["OP_REGISTRY", "OpDescriptor", "canonicalize_graph", "lookup_op"]
