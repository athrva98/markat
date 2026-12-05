"""Tests for symbolic shape propagation and metadata fallbacks."""

from __future__ import annotations

import operator

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from markat.frontend.metadata import (
    _broadcast_shapes,
    _example_shapes,
    _max_optional,
    _min_optional,
    _parse_dynamic_shapes,
    _propagate_shapes_from_seeds,
    _typical_value,
    propagate_metadata,
    propagate_symbolic_shapes,
)


class _MetaModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.mha = nn.MultiheadAttention(32, 4, batch_first=True)
        self.ln = nn.LayerNorm(32)
        self.fc = nn.Linear(32, 16)
        self.w = nn.Parameter(torch.randn(16, 16))

    def forward(self, img: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        h = self.conv(img)
        flat = h.flatten(2).transpose(1, 2)
        attn, _ = self.mha(tokens, tokens, tokens, need_weights=False)
        y = self.fc(self.ln(attn))
        z = torch.matmul(y, self.w.t())
        q = y.permute(1, 0, 2)
        r = F.linear(z, self.w)
        s = torch.t(r)
        return z + q + s + flat.sum()


def test_symbolic_shape_propagation_covers_all_ops() -> None:
    gm = fx.symbolic_trace(_MetaModel().eval())
    gm.register_buffer("seq_hint", torch.zeros(8, 8))
    propagate_symbolic_shapes(gm)

    by_name = {node.name: node for node in gm.graph.nodes}
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    img, tokens = placeholders

    # Conv2d hint produces a symbolic batch, channel, and 64x64 spatial dimensions.
    assert img.meta["markat_shape"][1:] == (3, 64, 64)
    # Square mask buffer hints the sequence length on the token placeholder.
    assert tokens.meta["markat_shape"][1] == 8
    assert tokens.meta["markat_shape"][2] == 32

    conv_node = next(node for node in gm.graph.nodes if node.op == "call_module" and node.target == "conv")
    assert conv_node.meta["markat_shape"][1] == 8
    assert conv_node.meta["markat_shape"][2] == 32

    get_attrs = [node for node in gm.graph.nodes if node.op == "get_attr"]
    assert all(node.meta["is_static_const"] for node in get_attrs)
    w_node = next(node for node in get_attrs if node.target == "w")
    assert w_node.meta["markat_shape"] == (16, 16)

    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            assert "markat_shape" in node.meta
            assert "markat_dtype" in node.meta

    # `t` transpose and broadcasted add both carry inferred shapes.
    assert by_name["t"].meta["markat_shape"] is not None
    add_nodes = [
        node for node in gm.graph.nodes if getattr(node.target, "__name__", "") == "add"
    ]
    assert add_nodes and all(node.meta["markat_shape"] is not None for node in add_nodes)


def test_symbolic_shape_for_non_tensor_get_attr() -> None:
    root = nn.Module()
    root.flag = 7  # type: ignore[attr-defined]
    graph = fx.Graph()
    flag = graph.get_attr("flag")
    graph.output(flag)
    gm = fx.GraphModule(root, graph)
    propagate_symbolic_shapes(gm)
    assert "markat_shape" not in flag.meta
    assert flag.meta["is_static_const"] is True


def test_broadcast_shape_helper_branches() -> None:
    import sympy

    assert _broadcast_shapes(None, (2, 3)) == (2, 3)
    assert _broadcast_shapes((2, 3), None) == (2, 3)
    assert _broadcast_shapes((1, 3), (2, 3)) == (2, 3)
    assert _broadcast_shapes((2, 1), (3,)) == (2, 3)
    assert _broadcast_shapes((2, 4), (3, 4)) == (3, 4)

    a, b = sympy.Symbol("a"), sympy.Symbol("b")
    assert _broadcast_shapes((a, 3), (2, b)) == (a, b)


def test_symbolic_shape_for_manual_matmul_linear_and_transpose() -> None:
    root = nn.Module()
    root.register_buffer("w", torch.randn(8, 16))
    root.register_buffer("w2", torch.randn(8, 16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.get_attr("w")
    w2 = graph.get_attr("w2")
    mm = graph.call_function(torch.matmul, (x, w))
    lin = graph.call_function(F.linear, (mm, w2))
    tr = graph.call_method("transpose", (lin, 0, 1))
    t_op = graph.call_method("t", (mm,))
    add = graph.call_function(operator.add, (mm, mm))
    graph.output((tr, t_op, add))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(4, 8),))

    assert mm.meta["markat_shape"] == (4, 16)
    assert lin.meta["markat_shape"] == (4, 8)
    assert tr.meta["markat_shape"] == (8, 4)
    assert t_op.meta["markat_shape"] == (16, 4)
    assert add.meta["markat_shape"] == (4, 16)


def test_concrete_propagation_falls_back_on_execution_error() -> None:
    class Broken(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.matmul(x, x)

    gm = fx.symbolic_trace(Broken().eval())
    propagate_metadata(gm, (torch.randn(4, 8),))
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] is not None
    assert placeholder.meta["is_static_const"] is False


def test_concrete_propagation_annotates_tuples_and_modules() -> None:
    class TupleOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = self.lin(x)
            return y, torch.relu(y)

    gm = fx.symbolic_trace(TupleOut().eval())
    propagate_metadata(gm, (torch.randn(2, 8),))
    for node in gm.graph.nodes:
        if node.op == "call_module":
            assert node.meta["markat_shape"] == (2, 8)
            assert node.meta["markat_dtype"] is torch.float32
        elif node.op == "get_attr":
            assert node.meta["is_static_const"] is True


class _DynamicMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _dynamic_mlp() -> fx.GraphModule:
    return fx.symbolic_trace(_DynamicMLP().eval())


def test_dynamic_batch_symbol_propagates_and_records_bounds() -> None:
    gm = _dynamic_mlp()
    batch = Dim("batch", min=1, max=8)

    propagate_metadata(gm, (torch.randn(4, 16),), dynamic_shapes={"x": {0: batch}})

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    symbol = sympy.Symbol("batch", integer=True, positive=True)
    assert placeholder.meta["markat_shape"] == (symbol, 16)
    assert placeholder.meta["markat_dynamic_dims"] == {0: "batch"}
    assert placeholder.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}

    for node in gm.graph.nodes:
        if node.op in ("call_module", "call_function"):
            shape = node.meta.get("markat_shape")
            assert shape is not None
            assert shape[0] == symbol


def test_static_metadata_is_unchanged_without_dynamic_shapes() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(gm, (torch.randn(4, 16),))

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] == (4, 16)
    assert "markat_dynamic_dims" not in placeholder.meta
    assert "markat_dim_bounds" not in placeholder.meta
    assert "markat_dim_bounds" not in gm.meta


def test_dynamic_shapes_malformed_specs_raise_clear_errors() -> None:
    batch = Dim("batch", min=1, max=8)
    inverted = Dim("inverted", min=1, max=8)
    inverted.min = 8
    inverted.max = 2
    malformed = (
        ("x",),  # not a dict
        {"x": [0]},  # per-argument spec is not a dict
        {"x": {"0": batch}},  # axis is not an int
        {"x": {0: "batch"}},  # axis value is neither Dim nor int
        {"x": {0: Dim.DYNAMIC}},  # DimHint is not supported
        {"missing": {0: batch}},  # no matching placeholder
        {"x": {5: batch}},  # axis beyond the example rank
        {"x": {-1: batch}},  # negative axis
        {"x": {0: inverted}},  # inverted interval
        {0: {0: batch}},  # key is not a forward-argument name
    )
    for spec in malformed:
        gm = _dynamic_mlp()
        with pytest.raises(ValueError, match="dynamic_shapes"):
            propagate_metadata(
                gm, (torch.randn(4, 16),), dynamic_shapes=spec
            )


def test_static_int_axis_pins_shape_without_bounds() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(gm, (torch.randn(4, 16),), dynamic_shapes={"x": {0: 2}})

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] == (2, 16)
    assert "markat_dynamic_dims" not in placeholder.meta
    assert "markat_dim_bounds" not in placeholder.meta
    assert "markat_dim_bounds" not in gm.meta


def test_dynamic_bounds_without_example_inputs_use_midpoint() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(
        gm, dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}}
    )

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    symbol = sympy.Symbol("batch", integer=True, positive=True)
    assert placeholder.meta["markat_shape"] == (symbol, 16)
    assert placeholder.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}


def test_dynamic_out_of_range_example_uses_finite_midpoint() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(
        gm,
        (torch.randn(4, 16),),
        dynamic_shapes={"x": {0: Dim("batch", min=5, max=8)}},
    )

    assert gm.meta["markat_dim_bounds"] == {"batch": (5, 6, 8)}


def test_dynamic_unbounded_upper_bound_uses_example_and_none() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(
        gm,
        (torch.randn(6, 16),),
        dynamic_shapes={"x": {0: Dim("seq", min=4)}},
    )

    assert gm.meta["markat_dim_bounds"] == {"seq": (4, 6, None)}


def test_duplicate_symbol_unions_bounds_across_placeholders() -> None:
    class _TwoInputs(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

    gm = fx.symbolic_trace(_TwoInputs())
    batch = Dim("batch", min=1, max=8)
    propagate_metadata(
        gm,
        (torch.randn(4, 8), torch.randn(4, 8)),
        dynamic_shapes={"x": {0: batch}, "y": {0: batch}},
    )

    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    assert [node.meta["markat_shape"][0] for node in placeholders] == [
        sympy.Symbol("batch", integer=True, positive=True),
        sympy.Symbol("batch", integer=True, positive=True),
    ]
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
    assert all(
        node.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
        for node in placeholders
    )


def test_shared_symbol_name_with_identical_bounds_is_allowed() -> None:
    class _TwoInputs(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

    gm = fx.symbolic_trace(_TwoInputs())
    propagate_metadata(
        gm,
        (torch.randn(4, 8), torch.randn(4, 8)),
        dynamic_shapes={
            "x": {0: Dim("batch", min=1, max=8)},
            "y": {0: Dim("batch", min=1, max=8)},
        },
    )

    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}


def test_shared_symbol_name_with_conflicting_bounds_raises() -> None:
    gm = _dynamic_mlp()
    with pytest.raises(ValueError, match="inconsistent"):
        propagate_metadata(
            gm,
            (torch.randn(4, 16),),
            dynamic_shapes={
                "x": {
                    0: Dim("batch", min=1, max=8),
                    1: Dim("batch", min=1, max=16),
                }
            },
        )


def test_dynamic_rank_failure_leaves_placeholder_metadata_untouched() -> None:
    gm = _dynamic_mlp()
    with pytest.raises(ValueError, match="rank"):
        propagate_metadata(
            gm,
            (torch.randn(4, 16),),
            dynamic_shapes={"x": {5: Dim("batch", min=1, max=8)}},
        )

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert "markat_shape" not in placeholder.meta
    assert "markat_dynamic_dims" not in placeholder.meta
    assert "markat_dim_bounds" not in placeholder.meta
    assert "markat_dim_bounds" not in gm.meta


def test_seed_propagation_falls_back_to_two_fresh_symbols() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(x)
    gm = fx.GraphModule(nn.Module(), graph)

    _propagate_shapes_from_seeds(gm, {}, placeholder_dtype_default=True)
    shape = x.meta["markat_shape"]
    assert len(shape) == 2
    assert all(isinstance(dim, sympy.Symbol) for dim in shape)


def test_dynamic_shape_with_non_tensor_example_uses_declared_bounds() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(
        gm,
        (None,),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}


def test_dynamic_axis_beyond_inferred_rank_extends_without_example() -> None:
    gm = _dynamic_mlp()
    propagate_metadata(
        gm,
        dynamic_shapes={"x": {2: Dim("seq", min=2, max=4)}},
    )
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    shape = placeholder.meta["markat_shape"]
    assert len(shape) == 3
    assert shape[2] == sympy.Symbol("seq", integer=True, positive=True)
    assert gm.meta["markat_dim_bounds"] == {"seq": (2, 3, 4)}


def test_metadata_private_helpers_cover_edge_bounds() -> None:
    graph = fx.Graph()
    placeholder = graph.placeholder("x")
    assert _example_shapes([placeholder], torch.randn(2, 3)) == {
        placeholder: (2, 3)
    }
    assert _example_shapes([placeholder], 5) == {}

    assert _typical_value(None, 8, None) == 8
    assert _typical_value(4, None, None) == 4
    assert _typical_value(None, None, None) == 1
    assert _typical_value(1, 8, 10) == 4

    assert _min_optional(None, 5) is None
    assert _max_optional(None, 5) is None
    assert _parse_dynamic_shapes(fx.GraphModule(nn.Module(), fx.Graph()), {}) == {}
