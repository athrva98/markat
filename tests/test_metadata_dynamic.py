"""Tests for ``torch.export.Dim`` factory support in dynamic-shape metadata parsing.

PyTorch 2.4-2.6 spell ``Dim(...)`` as a factory function whose products are the
private ``torch.export.dynamic_shapes._Dim`` class, not instances of a public
``Dim`` type; a plain ``isinstance(spec, torch.export.Dim)`` check silently
rejects them. These tests pin the version-tolerant acceptance logic in
``_is_export_dim`` and its wiring into dynamic-shape parsing and the loop
hoister.
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import pytest
from torch.export import Dim

from markat.frontend.metadata import (
    _is_export_dim,
    _parse_dynamic_shapes,
    propagate_metadata,
)
from markat.robotics.loop_hoister import _declared_dims_by_symbol


class _TwoAxisMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _install_dim_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spell ``torch.export.Dim`` as a factory function, as PyTorch 2.4-2.6 did.

    The public attribute is replaced by a plain function, so a public-class
    isinstance check can no longer recognize the products and the ``_Dim``
    fallback inside ``_is_export_dim`` must decide.
    """
    real_dim = torch.export.Dim
    monkeypatch.setattr(
        torch.export,
        "Dim",
        lambda name, *, min=None, max=None: real_dim(name, min=min, max=max),
    )


def test_is_export_dim_accepts_public_dim_and_rejects_scalars() -> None:
    """Public Dim instances are accepted; int/bool/str and Dim hints are not."""
    assert _is_export_dim(Dim("batch", min=1, max=8)) is True
    assert _is_export_dim(Dim("free")) is True

    # Scalars of every flavour travel through the _Dim fallback and are refused.
    assert _is_export_dim(4) is False
    assert _is_export_dim(True) is False
    assert _is_export_dim(False) is False
    assert _is_export_dim("batch") is False

    # Dim hints (Dim.AUTO/DYNAMIC/STATIC) are _DimHint objects, not Dims.
    assert _is_export_dim(Dim.AUTO) is False
    assert _is_export_dim(Dim.DYNAMIC) is False


def test_is_export_dim_accepts_dim_factory_products_via_private_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Dim built through the factory spelling is accepted via the _Dim check."""
    _install_dim_factory(monkeypatch)

    # torch.export.Dim is now a function; the product is only recognisable as _Dim.
    assert not isinstance(torch.export.Dim, type)
    spec = torch.export.Dim("batch", min=2, max=9)
    assert _is_export_dim(spec) is True

    # The fallback still refuses non-Dim specs.
    assert _is_export_dim("batch") is False


def test_parse_dynamic_shapes_parses_dim_axis_name_and_bounds() -> None:
    """Dim specs parse to (name, min, max); pinned ints and invalid specs stay distinct."""
    gm = fx.symbolic_trace(_TwoAxisMLP().eval())
    parsed = _parse_dynamic_shapes(gm, {"x": {0: Dim("batch", min=1, max=8), 1: 4}})

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert parsed[placeholder] == {0: ("batch", 1, 8), 1: (None, 4, None)}

    # The three-way branch refuses bools and strings: bools must not sneak
    # through the pinned-int arm, and strings are neither Dim nor int.
    for bad_spec in (True, False, "batch"):
        with pytest.raises(ValueError, match="statically pinned int"):
            _parse_dynamic_shapes(gm, {"x": {0: bad_spec}})


def test_parse_dynamic_shapes_and_propagate_accept_dim_factory_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The _parse_dynamic_shapes wiring honours factory-produced Dim specs."""
    _install_dim_factory(monkeypatch)
    spec = torch.export.Dim("batch", min=1, max=8)

    gm = fx.symbolic_trace(_TwoAxisMLP().eval())
    parsed = _parse_dynamic_shapes(gm, {"x": {0: spec}})
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert parsed[placeholder] == {0: ("batch", 1, 8)}

    # End-to-end through propagate_metadata the declared axis and bounds land
    # on the placeholder and module metadata exactly as with a public Dim.
    gm2 = fx.symbolic_trace(_TwoAxisMLP().eval())
    propagate_metadata(gm2, (torch.randn(4, 16),), dynamic_shapes={"x": {0: spec}})
    placeholder2 = next(node for node in gm2.graph.nodes if node.op == "placeholder")
    assert placeholder2.meta["markat_dynamic_dims"] == {0: "batch"}
    assert placeholder2.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
    assert gm2.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}


def test_declared_dims_by_symbol_accepts_dim_factory_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop hoister indexes factory-produced Dim specs by symbol name."""
    _install_dim_factory(monkeypatch)
    spec = torch.export.Dim("roll", min=2, max=12)

    assert _declared_dims_by_symbol({"act": {0: spec, 1: 4}, "scene": None}) == {
        "roll": spec
    }
    # Static ints and undeclared arguments contribute no symbols.
    assert _declared_dims_by_symbol({"act": {1: 4}, "scene": None}) == {}
