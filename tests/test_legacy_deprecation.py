# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for MKT-1830 deprecation warnings on the legacy external pass pipeline."""

from __future__ import annotations

from typing import Any
import warnings

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig
from markat.passes.folding import fold_affine_norms
from markat.passes.fusion import (
    eliminate_identities_and_cse,
    fuse_horizontal_convs,
    fuse_horizontal_linears,
)
from markat.passes.identities import eliminate_aten_scalar_identities
from markat.simplifier import MarkatSimplifier


class _TinyLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 4)
        self.fc2 = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(x) + self.fc2(x)


def _trace_tiny() -> fx.GraphModule:
    return fx.symbolic_trace(_TinyLinear())


def test_config_deprecation_warnings() -> None:
    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        SimplificationConfig(unified_egraph_mode=False)

    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        alg = AlgebraicConfig(unified_egraph_mode=False)
    cfg = SimplificationConfig(algebraic=alg)
    assert cfg.unified_egraph_mode is False
    assert alg.unified_egraph_mode is False


def test_config_default_no_deprecation_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cfg = SimplificationConfig()
        alg = AlgebraicConfig()

    assert cfg.unified_egraph_mode is True
    assert alg.unified_egraph_mode is True
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_simplifier_legacy_mode_emits_deprecation_warning() -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", DeprecationWarning)
        cfg = SimplificationConfig(
            unified_egraph_mode=False,
            quantization=QuantizationConfig(enabled=False),
        )

    model = _TinyLinear().eval()
    x = torch.randn(2, 4)
    cfg.unified_egraph_mode = False
    simplifier = MarkatSimplifier(cfg)
    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        gm, report = simplifier.simplify(model, (x,))

    assert gm is not None
    assert report is not None
    assert "multistream" not in report.cost_attribution
    assert "structural_attention" not in report.cost_attribution


def test_simplifier_default_and_disabled_egraph_no_deprecation_warning() -> None:
    model = _TinyLinear().eval()
    x = torch.randn(2, 4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cfg_default = SimplificationConfig(quantization=QuantizationConfig(enabled=False))
        gm_default, _ = MarkatSimplifier(cfg_default).simplify(model, (x,))

        cfg_no_egraph = SimplificationConfig(
            algebraic=AlgebraicConfig(enable_egraph=False),
            quantization=QuantizationConfig(enabled=False),
        )
        gm_no_egraph, _ = MarkatSimplifier(cfg_no_egraph).simplify(model, (x,))

    assert gm_default is not None
    assert gm_no_egraph is not None
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


@pytest.mark.parametrize(
    ("pass_fn", "pass_name"),
    [
        (fold_affine_norms, "fold_affine_norms"),
        (fuse_horizontal_linears, "fuse_horizontal_linears"),
        (fuse_horizontal_convs, "fuse_horizontal_convs"),
        (eliminate_identities_and_cse, "eliminate_identities_and_cse"),
        (eliminate_aten_scalar_identities, "eliminate_aten_scalar_identities"),
    ],
)
def test_direct_legacy_pass_calls_emit_deprecation_warning(
    pass_fn: Any, pass_name: str
) -> None:
    gm = _trace_tiny()
    with pytest.warns(DeprecationWarning, match=rf"{pass_name}\(\) is deprecated"):
        events = pass_fn(gm)
    assert isinstance(events, list)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        events_quiet = pass_fn(gm, _warn=False)
    assert isinstance(events_quiet, list)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
