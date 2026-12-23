# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Algebraic folding, constant evaluation, and horizontal fusion passes."""

from markat.passes.folding import fold_affine_norms, fold_constants
from markat.passes.fusion import (
    eliminate_identities_and_cse,
    fuse_horizontal_linears,
)

__all__ = [
    "eliminate_identities_and_cse",
    "fold_affine_norms",
    "fold_constants",
    "fuse_horizontal_linears",
]
