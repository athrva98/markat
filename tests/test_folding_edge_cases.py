# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Targeted branch-coverage tests for folding helper guards."""

from __future__ import annotations

import torch
import torch.fx as fx

from markat.passes.folding import _is_protected_target, _parse_einsum_call


def test_is_protected_target_and_parse_einsum_call_guards() -> None:
    assert _is_protected_target("layer1.weight", ()) is False
    assert _is_protected_target("head.proj", ("head",)) is True
    assert _is_protected_target("backbone.conv", ("head",)) is False

    g = fx.Graph()
    x = g.placeholder("x")
    n_short = g.call_function(torch.einsum, args=("ij->ji",))
    assert _parse_einsum_call(n_short) is None

    n_single_op = g.call_function(torch.einsum, args=("ij->ji", x))
    assert _parse_einsum_call(n_single_op) is None

    n_list_single = g.call_function(torch.einsum, args=("ij->ji", [x]))
    assert _parse_einsum_call(n_list_single) is None

    n_bad_eq = g.call_function(torch.einsum, args=("ij,jk", x, x))
    assert _parse_einsum_call(n_bad_eq) is None

    n_ellipsis = g.call_function(torch.einsum, args=("...ij,...jk->...ik", x, x))
    assert _parse_einsum_call(n_ellipsis) is None

    n_mismatch = g.call_function(torch.einsum, args=("ij,jk,kl->il", x, x))
    assert _parse_einsum_call(n_mismatch) is None

    n_nonalpha = g.call_function(torch.einsum, args=("12,23->13", x, x))
    assert _parse_einsum_call(n_nonalpha) is None

    n_bad_rhs = g.call_function(torch.einsum, args=("ij,jk->12", x, x))
    assert _parse_einsum_call(n_bad_rhs) is None

    n_unknown_rhs = g.call_function(torch.einsum, args=("ij,jk->iz", x, x))
    assert _parse_einsum_call(n_unknown_rhs) is None

    n_valid = g.call_function(torch.einsum, args=("ij,jk->ik", x, x))
    assert _parse_einsum_call(n_valid) == ("ij,jk->ik", [x, x])
