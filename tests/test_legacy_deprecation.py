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


def test_config_deprecation_warnings_and_no_duplicates() -> None:
    with warnings.catch_warnings(record=True) as caught_cfg:
        warnings.simplefilter("always", DeprecationWarning)
        cfg_false = SimplificationConfig(unified_egraph_mode=False)
    dep_cfg = [w for w in caught_cfg if issubclass(w.category, DeprecationWarning)]
    assert len(dep_cfg) == 1
    assert "unified_egraph_mode=False is deprecated" in str(dep_cfg[0].message)
    assert cfg_false.unified_egraph_mode is False
    assert cfg_false.algebraic.unified_egraph_mode is False

    with warnings.catch_warnings(record=True) as caught_alg:
        warnings.simplefilter("always", DeprecationWarning)
        alg_false = AlgebraicConfig(unified_egraph_mode=False)
        cfg_from_alg = SimplificationConfig(algebraic=alg_false)
    dep_alg = [w for w in caught_alg if issubclass(w.category, DeprecationWarning)]
    assert len(dep_alg) == 1
    assert "unified_egraph_mode=False is deprecated" in str(dep_alg[0].message)
    assert cfg_from_alg.unified_egraph_mode is False
    assert alg_false.unified_egraph_mode is False


def test_config_default_no_deprecation_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        cfg = SimplificationConfig()
        alg = AlgebraicConfig()

    assert cfg.unified_egraph_mode is True
    assert alg.unified_egraph_mode is True
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize("target", ["top_level", "algebraic"])
def test_simplifier_legacy_mode_emits_deprecation_warning(target: str) -> None:
    cfg = SimplificationConfig(quantization=QuantizationConfig(enabled=False))
    if target == "top_level":
        cfg.unified_egraph_mode = False
    else:
        cfg.algebraic.unified_egraph_mode = False

    model = _TinyLinear().eval()
    x = torch.randn(2, 4)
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
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize(
    ("pass_fn", "pass_name"),
    [
        (fold_affine_norms, "fold_affine_norms"),
        (fuse_horizontal_linears, "fuse_horizontal_linears"),
        (fuse_horizontal_convs, "fuse_horizontal_convs"),
        (eliminate_identities_and_cse, "eliminate_identities_and_cse"),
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
