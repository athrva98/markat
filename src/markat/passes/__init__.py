# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Algebraic folding, constant evaluation, and horizontal fusion passes."""

from markat.passes.folding import fold_affine_norms, fold_constants
from markat.passes.fusion import (
    eliminate_identities_and_cse,
    fuse_horizontal_linears,
    lower_4d_linear_to_conv1x1,
)
from markat.passes.identities import eliminate_aten_scalar_identities

__all__ = [
    "eliminate_aten_scalar_identities",
    "eliminate_identities_and_cse",
    "fold_affine_norms",
    "fold_constants",
    "fuse_horizontal_linears",
    "lower_4d_linear_to_conv1x1",
]
