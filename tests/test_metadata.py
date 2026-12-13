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
    _conv_out_dim,
    _example_shapes,
    _max_optional,
    _min_optional,
    _parse_dynamic_shapes,
    _propagate_shapes_from_seeds,
    _sigmoid_result_dtype,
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


def test_dynamic_shapes_none_entry_leaves_that_input_undeclared() -> None:
    """``None`` is the explicit "no declaration" used when one dict is split.

    ``torch.export`` rejects a ``dynamic_shapes`` dict that omits an argument,
    so callers sharing one declaration across subgraphs list every argument and
    pass ``None`` for the ones a subgraph does not declare. That must mean the
    same as omitting the key, not a malformed axis map.
    """

    class TwoInput(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.proj(x) + y

    gm = fx.symbolic_trace(TwoInput().eval())
    batch = Dim("batch", min=1, max=8)
    parsed = _parse_dynamic_shapes(gm, {"x": {0: batch}, "y": None})
    assert parsed == _parse_dynamic_shapes(gm, {"x": {0: batch}})

    x, y = [node for node in gm.graph.nodes if node.op == "placeholder"]
    propagate_metadata(
        gm,
        (torch.randn(2, 16), torch.randn(2, 4)),
        dynamic_shapes={"x": {0: batch}, "y": None},
    )
    symbol = sympy.Symbol("batch", integer=True, positive=True)
    assert x.meta["markat_shape"] == (symbol, 16)
    assert x.meta["markat_dynamic_dims"] == {0: "batch"}
    # The undeclared input keeps its concrete example shape and bounds.
    assert y.meta["markat_shape"] == (2, 4)
    assert "markat_dynamic_dims" not in y.meta
    assert "markat_dim_bounds" not in y.meta
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 2, 8)}


def test_dynamic_shapes_all_none_matches_an_absent_declaration() -> None:
    """An all-``None`` declaration keeps the concrete/static path intact."""
    gm = _dynamic_mlp()
    propagate_metadata(gm, (torch.randn(4, 16),), dynamic_shapes={"x": None})

    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] == (4, 16)
    assert placeholder.meta["is_static_const"] is False
    assert "markat_dynamic_dims" not in placeholder.meta
    assert "markat_dim_bounds" not in gm.meta


def test_dynamic_shapes_none_entry_still_validates_argument_names() -> None:
    """A ``None`` entry does not bypass the forward-argument-name check."""
    gm = _dynamic_mlp()
    with pytest.raises(ValueError, match="no matching placeholder"):
        _parse_dynamic_shapes(gm, {"missing": None})


def _conv_node(gm: fx.GraphModule) -> fx.Node:
    return next(node for node in gm.graph.nodes if node.op == "call_module")


def _single_module_graph(module: nn.Module) -> tuple[fx.GraphModule, fx.Node, fx.Node]:
    root = nn.Module()
    root.op = module  # type: ignore[attr-defined]
    graph = fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_module("op", (x,))
    graph.output(call)
    return fx.GraphModule(root, graph), x, call


def _seeded_module_shape(
    module: nn.Module, input_shape: tuple[int, ...]
) -> tuple[tuple[int, ...], torch.dtype]:
    """Run the symbolic (example-free) path so the shape formulas execute."""
    gm, x, call = _single_module_graph(module)
    _propagate_shapes_from_seeds(gm, {x: input_shape}, placeholder_dtype_default=True)
    shape = call.meta["markat_shape"]
    assert shape is not None
    return tuple(shape), call.meta["markat_dtype"]


def _seeded_function_shape(
    module: nn.Module,
    input_shapes: tuple[tuple[int, ...], ...],
    target: object,
) -> tuple[tuple[int, ...], torch.dtype]:
    """Trace, then re-run symbolic propagation so the op formula executes."""
    gm = fx.symbolic_trace(module.eval())
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    _propagate_shapes_from_seeds(
        gm, dict(zip(placeholders, input_shapes)), placeholder_dtype_default=True
    )
    node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is target
    )
    shape = node.meta["markat_shape"]
    assert shape is not None
    return tuple(shape), node.meta["markat_dtype"]


@pytest.mark.parametrize(
    ("module", "input_shape", "expected"),
    [
        (nn.Conv1d(3, 8, 3, stride=2, padding=1, dilation=2), (2, 3, 16), (2, 8, 7)),
        (nn.Conv3d(3, 8, 3, stride=2, padding=1), (2, 3, 8, 10, 12), (2, 8, 4, 5, 6)),
        (
            nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, output_padding=1),
            (2, 4, 8, 8),
            (2, 6, 16, 16),
        ),
        (nn.Conv2d(4, 4, 3, padding=1, groups=4), (2, 4, 8, 8), (2, 4, 8, 8)),
        (nn.Conv2d(3, 4, 3, padding=1), (2, 3, 8, 8), (2, 4, 8, 8)),
    ],
)
def test_conv_module_output_shapes(
    module: nn.Module, input_shape: tuple[int, ...], expected: tuple[int, ...]
) -> None:
    shape, dtype = _seeded_module_shape(module, input_shape)
    assert shape == expected
    assert dtype is module.weight.dtype


def test_conv_string_padding_and_rank_mismatch() -> None:
    shape, _ = _seeded_module_shape(nn.Conv2d(3, 4, 3, padding="same"), (2, 3, 8, 8))
    assert shape == (2, 4, 8, 8)

    shape, _ = _seeded_module_shape(nn.Conv2d(3, 4, 3, padding="valid"), (2, 3, 8, 8))
    assert shape == (2, 4, 6, 6)

    # A rank the module cannot consume keeps the input shape instead of
    # fabricating a convolution output.
    gm, x, call = _single_module_graph(nn.Conv2d(3, 4, 3))
    _propagate_shapes_from_seeds(gm, {x: (2, 3, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 3, 8)

    gm, x, call = _single_module_graph(nn.ConvTranspose2d(4, 6, 3))
    _propagate_shapes_from_seeds(gm, {x: (2, 4, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 4, 8)


def test_conv_out_dim_padding_modes_are_exact() -> None:
    height = sympy.Symbol("height", integer=True, positive=True)
    assert _conv_out_dim(8, 3, 1, "same", 1) == 8
    assert _conv_out_dim(8, 3, 2, "same", 1) == 4
    assert _conv_out_dim(height, 3, 1, "same", 1) == sympy.ceiling(height)
    assert _conv_out_dim(8, 3, 1, "valid", 1) == 6


@pytest.mark.parametrize(
    ("module", "input_shape"),
    [
        (nn.GroupNorm(2, 4), (2, 4, 8, 8)),
        (nn.InstanceNorm2d(4), (2, 4, 8, 8)),
        (nn.RMSNorm(8), (2, 4, 8)),
    ],
)
def test_norm_modules_preserve_shape(
    module: nn.Module, input_shape: tuple[int, ...]
) -> None:
    shape, dtype = _seeded_module_shape(module, input_shape)
    assert shape == input_shape
    weight = getattr(module, "weight", None)
    assert dtype is (weight.dtype if weight is not None else torch.float32)


def test_norm_module_dtype_follows_weight_then_input() -> None:
    gm, x, call = _single_module_graph(nn.GroupNorm(2, 4).to(torch.float16))
    _propagate_shapes_from_seeds(gm, {x: (2, 4, 8, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 4, 8, 8)
    assert call.meta["markat_dtype"] is torch.float16

    # InstanceNorm2d defaults to affine=False, so its dtype falls back to the
    # input dtype rather than a parameter that does not exist.
    gm, x, call = _single_module_graph(nn.InstanceNorm2d(4))
    _propagate_shapes_from_seeds(gm, {x: (2, 4, 8, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 4, 8, 8)
    assert call.meta["markat_dtype"] is torch.float32


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"size": (16, 12), "mode": "nearest"}, (2, 3, 16, 12)),
        (
            {"size": (16, 12), "mode": "bilinear", "align_corners": False},
            (2, 3, 16, 12),
        ),
        ({"scale_factor": 2.0, "mode": "nearest"}, (2, 3, 16, 16)),
        (
            {"scale_factor": 1.5, "mode": "bilinear", "align_corners": False},
            (2, 3, 12, 12),
        ),
        ({"scale_factor": (2, 3), "mode": "nearest"}, (2, 3, 16, 24)),
    ],
)
def test_interpolate_output_shapes(
    kwargs: dict[str, object], expected: tuple[int, ...]
) -> None:
    class Interp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, **kwargs)  # type: ignore[arg-type]

    shape, dtype = _seeded_function_shape(Interp(), ((2, 3, 8, 8),), F.interpolate)
    assert shape == expected
    assert dtype is torch.float32


def test_interpolate_one_and_three_spatial_dims() -> None:
    class OneDim(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=32, mode="nearest")

    shape, _ = _seeded_function_shape(OneDim(), ((2, 3, 16),), F.interpolate)
    assert shape == (2, 3, 32)

    class ThreeDim(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)

    shape, _ = _seeded_function_shape(ThreeDim(), ((2, 3, 4, 8, 8),), F.interpolate)
    assert shape == (2, 3, 8, 16, 16)


def test_interpolate_int_size_expands_to_all_spatial_dims() -> None:
    class IntSize(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=12, mode="nearest")

    # Concrete ShapeProp path.
    gm = fx.symbolic_trace(IntSize().eval())
    propagate_metadata(gm, (torch.randn(2, 3, 8, 8),))
    node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.interpolate
    )
    assert node.meta["markat_shape"] == (2, 3, 12, 12)

    # Symbolic dynamic path: the scalar size still expands across both
    # spatial axes while the declared batch symbol survives.
    gm = fx.symbolic_trace(IntSize().eval())
    propagate_metadata(
        gm,
        (torch.randn(2, 3, 8, 8),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.interpolate
    )
    batch = sympy.Symbol("batch", integer=True, positive=True)
    assert node.meta["markat_shape"] == (batch, 3, 12, 12)

    # Rank-3 input keeps its single spatial dimension.
    class OneDim(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, size=12, mode="nearest")

    shape, _ = _seeded_function_shape(OneDim(), ((2, 3, 16),), F.interpolate)
    assert shape == (2, 3, 12)


def test_interpolate_invalid_arguments_leave_shape_unchanged() -> None:
    # Neither size nor scale_factor: PyTorch rejects the call, so metadata
    # propagation must not invent a shape for it.
    graph = fx.Graph()
    seed = graph.placeholder("x")
    no_args = graph.call_function(F.interpolate, (seed,))
    graph.output(no_args)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(gm, {seed: (2, 3, 8, 8)}, placeholder_dtype_default=True)
    assert no_args.meta["markat_shape"] == (2, 3, 8, 8)

    # A size of the wrong rank is rejected by PyTorch as well.
    graph = fx.Graph()
    seed = graph.placeholder("x")
    bad_rank = graph.call_function(F.interpolate, (seed, (16,)))
    graph.output(bad_rank)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(gm, {seed: (2, 3, 8, 8)}, placeholder_dtype_default=True)
    assert bad_rank.meta["markat_shape"] == (2, 3, 8, 8)

    # A dynamic size node cannot be read as a concrete tuple.
    graph = fx.Graph()
    seed = graph.placeholder("x")
    dim = graph.placeholder("size")
    dynamic = graph.call_function(F.interpolate, (seed, dim))
    graph.output(dynamic)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(
        gm, {seed: (2, 3, 8, 8), dim: (16,)}, placeholder_dtype_default=True
    )
    assert dynamic.meta["markat_shape"] == (2, 3, 8, 8)

    # A scale_factor with the wrong rank is left untouched too.
    graph = fx.Graph()
    seed = graph.placeholder("x")
    bad_scale = graph.call_function(F.interpolate, (seed, None, (2,)))
    graph.output(bad_scale)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(gm, {seed: (2, 3, 8, 8)}, placeholder_dtype_default=True)
    assert bad_scale.meta["markat_shape"] == (2, 3, 8, 8)


def test_interpolate_rank_below_three_leaves_shape() -> None:
    graph = fx.Graph()
    seed = graph.placeholder("x")
    call = graph.call_function(F.interpolate, (seed, (16, 16)))
    graph.output(call)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(gm, {seed: (8, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (8, 8)


def test_grid_sample_output_shape_and_dtype() -> None:
    class GridSample(nn.Module):
        def forward(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(x, grid, align_corners=False)

    shape, dtype = _seeded_function_shape(
        GridSample(), ((2, 3, 8, 8), (2, 5, 6, 2)), F.grid_sample
    )
    assert shape == (2, 3, 5, 6)
    assert dtype is torch.float32

    # Output dtype follows the first (input) tensor, not the grid.
    graph = fx.Graph()
    x = graph.placeholder("x")
    grid_ph = graph.placeholder("grid")
    call = graph.call_function(F.grid_sample, (x, grid_ph))
    graph.output(call)
    gm = fx.GraphModule(nn.Module(), graph)
    x.meta["markat_dtype"] = torch.float64
    _propagate_shapes_from_seeds(
        gm, {x: (2, 3, 8, 8), grid_ph: (2, 5, 6, 2)}, placeholder_dtype_default=False
    )
    assert call.meta["markat_shape"] == (2, 3, 5, 6)
    assert call.meta["markat_dtype"] is torch.float64


def test_grid_sample_five_dimensional_grid_output_shape() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    grid = graph.placeholder("grid")
    call = graph.call_function(F.grid_sample, (x, grid))
    graph.output(call)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(
        gm,
        {x: (2, 3, 4, 8, 8), grid: (2, 4, 5, 6, 3)},
        placeholder_dtype_default=True,
    )
    assert call.meta["markat_shape"] == (2, 3, 4, 5, 6)


@pytest.mark.parametrize(
    "grid_shape",
    [
        (2, 3, 4, 5, 6, 3),  # rank 6, not a 4-D or 5-D grid
        (2, 5, 6, 3),  # 4-D input rejects a 3-coordinate grid
        (2, 4, 5, 6, 2),  # 5-D input rejects a 2-coordinate grid
    ],
)
def test_grid_sample_malformed_grids_are_left_untouched(
    grid_shape: tuple[int, ...],
) -> None:
    in_shape = (2, 3, 4, 8, 8) if len(grid_shape) == 5 else (2, 3, 8, 8)
    graph = fx.Graph()
    x = graph.placeholder("x")
    grid = graph.placeholder("grid")
    call = graph.call_function(F.grid_sample, (x, grid))
    graph.output(call)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(
        gm, {x: in_shape, grid: grid_shape}, placeholder_dtype_default=True
    )
    assert call.meta["markat_shape"] == in_shape


def test_grid_sample_without_grid_shape_leaves_input_shape() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_function(F.grid_sample, (x,))
    graph.output(call)
    gm = fx.GraphModule(nn.Module(), graph)
    _propagate_shapes_from_seeds(gm, {x: (2, 3, 8, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 3, 8, 8)


def test_interpolate_and_grid_sample_with_unknown_input_shape_stay_none() -> None:
    root = nn.Module()
    root.flag = 7  # type: ignore[attr-defined]
    graph = fx.Graph()
    flag = graph.get_attr("flag")
    interpolated = graph.call_function(F.interpolate, (flag, (8, 8)))
    grid = graph.placeholder("grid")
    sampled = graph.call_function(F.grid_sample, (flag, grid))
    graph.output((interpolated, sampled))
    gm = fx.GraphModule(root, graph)
    _propagate_shapes_from_seeds(
        gm, {grid: (2, 8, 8, 2)}, placeholder_dtype_default=True
    )
    assert interpolated.meta["markat_shape"] is None
    assert sampled.meta["markat_shape"] is None


def test_dynamic_conv_keeps_batch_symbol() -> None:
    class Conv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    gm = fx.symbolic_trace(Conv().eval())
    propagate_metadata(
        gm,
        (torch.randn(4, 3, 8, 8),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    batch = sympy.Symbol("batch", integer=True, positive=True)
    assert _conv_node(gm).meta["markat_shape"] == (batch, 8, 8, 8)


def test_dynamic_interpolate_keeps_batch_and_scaled_symbol() -> None:
    class Interp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    gm = fx.symbolic_trace(Interp().eval())
    propagate_metadata(
        gm,
        (torch.randn(4, 3, 8, 8),),
        dynamic_shapes={
            "x": {
                0: Dim("batch", min=1, max=8),
                2: Dim("height", min=4, max=16),
            }
        },
    )
    node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.interpolate
    )
    batch = sympy.Symbol("batch", integer=True, positive=True)
    height = sympy.Symbol("height", integer=True, positive=True)
    assert node.meta["markat_shape"][0] == batch
    assert node.meta["markat_shape"][2] == 2 * height
    assert node.meta["markat_shape"][3] == 16


def test_symbolic_view_reshape_slice_cat_reduce_handlers() -> None:
    """Op-specific symbolic handlers propagate expressions, not fallbacks."""
    from markat.frontend.metadata import (
        _cat_output_shape,
        _getitem_output_shape,
        _reduced_shape,
        _reshape_output_shape,
        _sliced_dim,
    )

    batch = sympy.Symbol("batch", integer=True, positive=True)
    tokens = sympy.Symbol("tokens", integer=True, positive=True)

    # view/reshape: -1 infers symbolically. Target dims are int arguments,
    # so the symbolic case enters through the -1 inference only.
    assert _reshape_output_shape((batch, 128), (2, -1)) == (2, batch * 64)
    assert _reshape_output_shape((batch, 8, 4, 2), (-1,)) == (batch * 64,)
    assert _reshape_output_shape((4, 8), (2, -1)) == (2, 16)
    # A non-divisible concrete reshape is invalid, not inferred.
    assert _reshape_output_shape((4, 8), (3, -1)) is None
    assert _reshape_output_shape((4, 8), (-1, -1)) is None

    # Slicing: concrete sizes resolve exactly, symbolic sizes stay symbolic.
    assert _sliced_dim(8, slice(1, None)) == 7
    assert _sliced_dim(8, slice(None, 6, 2)) == 3
    assert _sliced_dim(8, slice(-3, None)) == 3
    assert _sliced_dim(tokens, slice(1, None)) == tokens - 1
    assert _sliced_dim(tokens, slice(0, 5)) == sympy.Min(5, tokens)
    # Step != 1 over a symbolic size is not derived.
    assert _sliced_dim(tokens, slice(0, None, 2)) is None
    assert _getitem_output_shape((batch, tokens, 8), (slice(None), slice(1, None))) == (
        batch,
        tokens - 1,
        8,
    )
    assert _getitem_output_shape((batch, 8), (slice(None),)) == (batch, 8)
    # A bare-int index keeps the fallback (tuple-unpack ambiguity)...
    assert _getitem_output_shape((batch, 8), 0) is None
    # ...while an int inside a tuple is tensor indexing and drops the axis.
    assert _getitem_output_shape((batch, 8), (0, slice(1, None))) == (7,)

    # Reductions: dim removal, keepdim pinning, all-reduce.
    assert _reduced_shape((batch, tokens, 8), 1, False) == (batch, 8)
    assert _reduced_shape((batch, tokens, 8), -1, True) == (batch, tokens, 1)
    assert _reduced_shape((batch, tokens, 8), (1, 2), True) == (batch, 1, 1)
    assert _reduced_shape((batch, 8), None, False) == ()
    assert _reduced_shape((batch, 8), None, True) == (1, 1)
    assert _reduced_shape((batch, 8), 5, False) is None

    # Concatenation: the cat axis sums (symbolic sum included); every other
    # axis must match exactly.
    assert _cat_output_shape([(batch, 4), (batch, 6)], 1) == (batch, 10)
    assert _cat_output_shape([(batch, 4), (tokens, 4)], 0) == (batch + tokens, 4)
    assert _cat_output_shape([(batch, 4), (tokens, 5)], 1) is None
    assert _cat_output_shape([None, (batch, 4)], 0) is None


def test_reshape_with_zero_known_product_refuses_the_inferred_dim() -> None:
    """A ``-1`` target next to a zero known product has no inferred extent."""
    from markat.frontend.metadata import _reshape_output_shape

    batch = sympy.Symbol("batch", integer=True, positive=True)
    # The inferred extent is ``total / 0``: undefined, not zero. Recording a
    # ``sympy.zoo`` dim would corrupt every later shape and cost computation.
    assert _reshape_output_shape((batch, 4), (0, -1)) is None
    assert _reshape_output_shape((batch, 4), (0, 2, -1)) is None
    # A valid symbolic inference still resolves through exact arithmetic.
    assert _reshape_output_shape((batch, 4), (2, -1)) == (2, 2 * batch)


def test_symbolic_split_chunk_and_pool_arithmetic() -> None:
    """split/chunk first chunks and pool stride/padding arithmetic stay symbolic."""
    from markat.frontend.metadata import (
        _pool_output_shape,
        _propagate_shapes_from_seeds,
    )

    batch = sympy.Symbol("batch", integer=True, positive=True)

    # split(x, 4, dim=0) / chunk(x, 3, dim=0): markat_shape mirrors the first
    # chunk, matching the tensor_meta[0] shape the concrete path records.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    split = graph.call_function(torch.split, (x, 4), {"dim": 0})
    chunk = graph.call_function(torch.chunk, (x, 3), {"dim": 0})
    graph.output((split, chunk))
    gm = fx.GraphModule(root, graph)
    _propagate_shapes_from_seeds(gm, {x: (batch, 8)}, placeholder_dtype_default=True)
    nodes = {n.name: n for n in gm.graph.nodes}
    # The first chunk of split(x, 4, dim=0) is the size clamped to the
    # (symbolic) extent.
    assert nodes["split"].meta["markat_shape"] == (sympy.Min(4, batch), 8)
    # chunk extent over a symbolic batch is a ceiling expression.
    chunk_shape = nodes["chunk"].meta["markat_shape"]
    assert isinstance(chunk_shape[0], sympy.Expr)

    # Pool arithmetic reuses the conv floor formula; ceil_mode swaps in a
    # ceiling.
    max_pool = nn.MaxPool2d(2, stride=None)  # stride=None means kernel size
    assert _pool_output_shape(max_pool, (batch, 4, 9, 9)) == (batch, 4, 4, 4)
    avg_pool = nn.AvgPool2d(3, stride=2, padding=1)
    assert _pool_output_shape(avg_pool, (batch, 4, 8, 8)) == (batch, 4, 4, 4)
    assert _pool_output_shape(nn.MaxPool2d(2, ceil_mode=True), (4, 3, 5, 5)) == (4, 3, 3, 3)
    assert _pool_output_shape(nn.AdaptiveAvgPool2d(2), (batch, 4, 9, 9)) == (batch, 4, 2, 2)
    assert _pool_output_shape(nn.AdaptiveAvgPool2d((None, 3)), (batch, 4, 9, 9)) == (
        batch,
        4,
        9,
        3,
    )
    # Rank mismatches keep the caller on the input-shape fallback.
    assert _pool_output_shape(max_pool, (batch, 8)) is None


class _ViTStem(nn.Module):
    """Minimal ViT stem: patch-embed conv, token flatten, one attention block."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(8)
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        normed = self.norm(tokens)
        attn, _ = self.attn(normed, normed, normed, need_weights=False)
        return self.head(attn)


def test_vit_patch_embed_attention_propagates_symbolic_sequence() -> None:
    """ViT-shaped graphs keep Dim-symbol expressions on every handled op.

    The patch-embed convolution, the token flatten, the transpose, and the
    head must carry expressions over the declared symbols instead of the bare
    example shape, and the cost totals must scale exactly with the batch
    binding at a fixed image size.
    """
    from markat.cost_model import RooflineCostModel

    torch.manual_seed(4)
    gm = fx.symbolic_trace(_ViTStem().eval())
    example = torch.randn(2, 3, 32, 32)
    propagate_metadata(
        gm,
        (example,),
        dynamic_shapes={
            "x": {
                0: Dim("batch", min=1, max=8),
                2: Dim("height", min=8, max=64),
                3: Dim("width", min=8, max=64),
            }
        },
    )

    batch = sympy.Symbol("batch", integer=True, positive=True)
    height = sympy.Symbol("height", integer=True, positive=True)
    width = sympy.Symbol("width", integer=True, positive=True)

    def _node(target: str) -> fx.Node:
        return next(
            n
            for n in gm.graph.nodes
            if (n.op == "call_module" or n.op == "call_method") and n.target == target
        )

    # Patch-embed conv: stride/padding arithmetic over symbolic image dims.
    patch_shape = _node("patch").meta["markat_shape"]
    assert patch_shape[0] == batch and patch_shape[1] == 8
    assert patch_shape[2].free_symbols == {height}
    assert patch_shape[3].free_symbols == {width}

    # Token flatten: symbolic product expression, not the example extent.
    flat_shape = _node("flatten").meta["markat_shape"]
    assert flat_shape[0] == batch
    assert isinstance(flat_shape[2], sympy.Expr)
    assert flat_shape[2].free_symbols == {height, width}
    tokens = flat_shape[2]

    # Transpose and head keep the symbolic sequence axis.
    assert _node("transpose").meta["markat_shape"] == (batch, tokens, 8)
    assert _node("head").meta["markat_shape"] == (batch, tokens, 4)

    # Cost totals at a fixed image size scale exactly with the batch binding:
    # every op here (conv, norm, attention, linear) is batch-proportional in
    # FLOPs, so the symbolic prices are exact at both endpoints.
    model = RooflineCostModel()
    one = model.evaluate_graph(gm, bindings={"batch": 1, "height": 32, "width": 32})
    eight = model.evaluate_graph(gm, bindings={"batch": 8, "height": 32, "width": 32})
    assert one.estimated_flops > 0
    assert eight.estimated_flops == 8 * one.estimated_flops
    assert eight.estimated_mem_bytes > one.estimated_mem_bytes


def test_broadcast_shape_prefers_non_unit_operand() -> None:
    """A unit extent on the right contributes nothing, so the left extent wins.

    This is the mirror of the existing left-unit case: ``(2, 3) * (1, 3)`` must
    resolve to ``(2, 3)`` instead of taking the symbolic fallback.
    """
    assert _broadcast_shapes((2, 3), (1, 3)) == (2, 3)


def test_sliced_dim_rejects_invalid_steps_and_non_integer_bounds() -> None:
    """Only integer, non-zero steps and integer bounds can anchor an extent."""
    from markat.frontend.metadata import _sliced_dim

    tokens = sympy.Symbol("tokens", integer=True, positive=True)

    assert _sliced_dim(8, slice(None, None, 0)) is None
    assert _sliced_dim(8, slice(None, None, True)) is None
    assert _sliced_dim(8, slice(None, None, sympy.Symbol("s"))) is None
    # A symbolic size needs integer start and stop values to stay an interval.
    assert _sliced_dim(tokens, slice(1.5, None)) is None
    assert _sliced_dim(tokens, slice(0, 2.5)) is None


def test_getitem_shape_handles_slice_wrapper_ellipsis_and_refusals() -> None:
    """Slice-style indices are normalised; everything else keeps the fallback."""
    from markat.frontend.metadata import _getitem_output_shape

    batch = sympy.Symbol("batch", integer=True, positive=True)

    # A bare slice is the one-axis form of a tuple index.
    assert _getitem_output_shape((batch, 8), slice(1, None)) == (batch - 1, 8)
    # Ellipsis expands to full slices over the untouched leading axes.
    assert _getitem_output_shape((batch, 3, 8), (Ellipsis, slice(1, None))) == (
        batch,
        3,
        7,
    )
    # New-axis insertion, over-indexing, tensor indices, and non-tuple shapes
    # are not shape-derivable.
    assert _getitem_output_shape((batch, 8), (None, slice(None))) is None
    assert _getitem_output_shape((batch,), (slice(None), slice(None))) is None
    assert _getitem_output_shape((batch, 8), (torch.tensor([0]), slice(None))) is None
    assert _getitem_output_shape([2, 8], slice(None)) is None
    # An undecidable slice (non-unit step over a symbol) propagates the refusal.
    assert _getitem_output_shape((batch, 8), (slice(None, None, 2),)) is None


def test_reduced_shape_rejects_unknown_keepdim_and_non_integer_dims() -> None:
    """Reduction shapes require a real boolean keepdim and integer axes."""
    from markat.frontend.metadata import _reduced_shape

    assert _reduced_shape((4, 8), 0, None) is None
    assert _reduced_shape((4, 8), (0, sympy.Symbol("d")), False) is None


def test_reduced_shape_refuses_non_iterable_dims() -> None:
    """A bare symbolic or float ``dim`` is undecidable, not a ``TypeError``."""
    from markat.frontend.metadata import _reduced_shape

    batch = sympy.Symbol("batch", integer=True, positive=True)
    assert _reduced_shape((4, 8), batch, False) is None
    assert _reduced_shape((4, 8), 1.5, False) is None


def test_cat_output_shape_defaults_dim_and_rejects_non_integer_or_rank_mismatch() -> None:
    """``cat`` defaults to dim 0 and refuses uninterpretable axes/ranks."""
    from markat.frontend.metadata import _cat_output_shape

    assert _cat_output_shape([(2, 3), (4, 3)], None) == (6, 3)
    assert _cat_output_shape([(2, 3)], sympy.Symbol("d")) is None
    assert _cat_output_shape([(2, 3), (4, 3)], 5) is None
    assert _cat_output_shape([(2, 3), (4, 5, 6)], 0) is None


def test_pool_shape_ceil_symbolic_and_adaptive_refusals() -> None:
    """Ceil-mode pool arithmetic and the undecidable adaptive-pool forms."""
    from markat.frontend.metadata import _pool_out_dim, _pool_output_shape

    tokens = sympy.Symbol("tokens", integer=True, positive=True)

    # Ceil mode with real padding keeps the symbolic ceiling and applies the
    # "the last window must start inside the padded input" correction as an
    # unevaluated Piecewise over the declared symbol.
    ceiled = sympy.ceiling(tokens / 2)
    assert _pool_out_dim(tokens, 2, 2, 1, 1, True) == sympy.Piecewise(
        (ceiled + 1, ceiled * 2 < tokens + 1), (ceiled, True)
    )
    assert _pool_out_dim(8, 2, 2, 1, 1, True) == 5

    # Adaptive pooling without a rank match, with "keep input size", with an
    # over-long target, and on a non-pooling module stays undecided.
    assert _pool_output_shape(nn.AdaptiveAvgPool2d(2), (2, 8)) is None
    assert _pool_output_shape(nn.AdaptiveAvgPool2d(None), (2, 3, 8, 8)) == (
        2,
        3,
        8,
        8,
    )
    assert _pool_output_shape(nn.AdaptiveAvgPool2d((2, 2, 2)), (2, 3, 8, 8)) is None
    assert _pool_output_shape(nn.ReLU(), (2, 3, 8, 8)) is None


@pytest.mark.parametrize(
    ("size", "kernel", "stride", "padding", "dilation"),
    [
        # The reported regression: ceil-mode padding on an odd extent rounds
        # the window count up, but PyTorch drops the window that would start
        # outside the padded input, so 3x3 becomes 2x2 rather than 3x3.
        (3, 2, 2, 1, 1),
        (8, 2, 2, 1, 1),
        (5, 3, 2, 1, 1),
        (4, 3, 1, 1, 2),
        (6, 4, 3, 2, 1),
        (4, 2, 1, 0, 1),
    ],
)
def test_pool_ceil_mode_matches_torch_for_padded_windows(
    size: int,
    kernel: int,
    stride: int,
    padding: int,
    dilation: int,
) -> None:
    """Ceil-mode pool shaping equals real PyTorch, padding correction included."""
    from markat.frontend.metadata import _pool_out_dim, _pool_output_shape

    module = nn.MaxPool2d(
        kernel, stride=stride, padding=padding, dilation=dilation, ceil_mode=True
    )
    expected = tuple(module(torch.zeros(1, 1, size, size)).shape)
    assert _pool_output_shape(module, (1, 1, size, size)) == expected
    assert _pool_out_dim(size, kernel, stride, padding, dilation, True) == expected[2]


def test_pool_ceil_mode_symbolic_correction_reduces_to_torch() -> None:
    """Substituting a concrete extent into the symbolic pool dim hits PyTorch's value."""
    from markat.frontend.metadata import _pool_out_dim

    tokens = sympy.Symbol("tokens", integer=True, positive=True)
    padded = _pool_out_dim(tokens, 2, 2, 1, 1, True)
    for size in (1, 2, 3, 4, 5, 7, 8, 11):
        module = nn.MaxPool2d(2, stride=2, padding=1, ceil_mode=True)
        expected = module(torch.zeros(1, 1, size, size)).shape[2]
        assert padded.subs({tokens: size}) == expected


def test_split_first_output_shape_reads_keyword_and_positional_forms() -> None:
    """split/chunk first-chunk shaping covers keyword aliases and positional args."""
    from markat.frontend.metadata import _split_first_output_shape

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")

    split_kw = graph.call_function(
        torch.split, (x,), {"split_size_or_sections": 4, "dim": 0}
    )
    assert _split_first_output_shape(split_kw, (8, 4), False) == (4, 4)
    split_size_kw = graph.call_function(torch.split, (x,), {"split_size": 4})
    assert _split_first_output_shape(split_size_kw, (10, 4), False) == (4, 4)
    chunk_kw = graph.call_function(torch.chunk, (x,), {"chunks": 3})
    assert _split_first_output_shape(chunk_kw, (8, 4), True) == (3, 4)

    # dim may be the third positional argument, and an unusable dim means 0.
    split_pos = graph.call_function(torch.split, (x, 2, 1))
    assert _split_first_output_shape(split_pos, (4, 8), False) == (4, 2)
    chunk_none_dim = graph.call_function(torch.chunk, (x, 2), {"dim": None})
    assert _split_first_output_shape(chunk_none_dim, (8, 4), True) == (4, 4)

    # Concrete extents clamp split size and ceil chunk size exactly.
    chunk_concrete = graph.call_function(torch.chunk, (x, 2))
    assert _split_first_output_shape(chunk_concrete, (8, 4), True) == (4, 4)
    split_concrete = graph.call_function(torch.split, (x, 5))
    assert _split_first_output_shape(split_concrete, (3, 4), False) == (3, 4)

    # Section lists are symbolic splits and stay undecided.
    split_list = graph.call_function(torch.split, (x, [2, 2]))
    assert _split_first_output_shape(split_list, (4, 4), False) is None


def test_placeholder_hints_cover_conv_and_rank_preserving_norms() -> None:
    """Conv1d/Conv3d fix rank and channels; GroupNorm/InstanceNorm2d fix rank."""
    from markat.frontend.metadata import _infer_placeholder_hints

    root = nn.Module()
    root.add_module("conv1", nn.Conv1d(3, 4, 3))
    root.add_module("conv3", nn.Conv3d(3, 4, 3))
    root.add_module("group", nn.GroupNorm(1, 4))
    root.add_module("inst", nn.InstanceNorm2d(4))

    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    z = graph.placeholder("z")
    w = graph.placeholder("w")
    graph.call_module("conv1", (x,))
    graph.call_module("conv3", (y,))
    graph.call_module("group", (z,))
    graph.call_module("inst", (w,))
    graph.output((x, y, z, w))
    gm = fx.GraphModule(root, graph)

    hints = _infer_placeholder_hints(gm)
    assert len(hints[x]) == 3 and hints[x][1] == 3
    # Each convolution fixes the placeholder rank to its own spatial rank:
    # Conv1d consumes (N, C, L) and Conv3d consumes (N, C, D, H, W).
    assert len(hints[y]) == 5 and hints[y][1] == 3
    assert len(hints[z]) == 3
    assert len(hints[w]) == 4


def test_transpose_size_arg_dims_skip_literal_guards_in_metadata() -> None:
    """MKT-1357: size()-arg transpose dims are Node arguments, so the
    placeholder-hint scan contributes no literal rank hint for them and
    seed propagation keeps the input-shape fallback (the reshape
    precedent) instead of int()-ing a Node. Literal dims still swap."""
    from markat.frontend.metadata import _infer_placeholder_hints

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    graph.call_method("transpose", (x, 0, 2))
    size_node = graph.call_method("size", (y, 0))
    graph.call_method("transpose", (y, 0, size_node))
    graph.output((x, y))
    gm = fx.GraphModule(root, graph)

    hints = _infer_placeholder_hints(gm)
    # Literal transpose(0, 2) raises the rank hint to 3; the size()-arg
    # transpose contributes nothing and keeps the default rank 2.
    assert len(hints[x]) == 3
    assert len(hints[y]) == 2

    graph = fx.Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    literal = graph.call_method("transpose", (a, 0, 2))
    size_arg = graph.call_method(
        "transpose", (a, 0, graph.call_method("size", (a, 0)))
    )
    bool_dim = graph.call_method("transpose", (b, True, 1))
    graph.output((literal, size_arg, bool_dim))
    gm = fx.GraphModule(root, graph)

    _propagate_shapes_from_seeds(
        gm,
        {a: (2, 3, 4), b: (5, 6)},
        placeholder_dtype_default=True,
    )
    assert literal.meta["markat_shape"] == (4, 3, 2)
    # Non-literal dims keep the input shape, exactly like an undecidable
    # reshape target; the e-graph lift re-derives or declines from here.
    assert size_arg.meta["markat_shape"] == (2, 3, 4)
    assert bool_dim.meta["markat_shape"] == (5, 6)


def test_pool_module_propagation_uses_exact_shape_and_rank_fallback() -> None:
    """Pool modules propagate the exact window arithmetic; rank mismatch keeps input."""
    from markat.frontend.metadata import _propagate_shapes_from_seeds

    root = nn.Module()
    root.add_module("pool", nn.MaxPool2d(2, 2))
    root.add_module("adaptive", nn.AdaptiveAvgPool2d(2))

    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    pooled = graph.call_module("pool", (x,))
    adaptive = graph.call_module("adaptive", (y,))
    graph.output((pooled, adaptive))
    gm = fx.GraphModule(root, graph)

    _propagate_shapes_from_seeds(
        gm,
        {x: (2, 3, 8, 8), y: (2, 8)},
        placeholder_dtype_default=True,
    )
    assert pooled.meta["markat_shape"] == (2, 3, 4, 4)
    # AdaptiveAvgPool2d refuses a rank-2 input, so the input shape is kept.
    assert adaptive.meta["markat_shape"] == (2, 8)


def test_propagation_reads_positional_flatten_cat_and_reduction_arguments() -> None:
    """Positional forms of start/end dim, cat dim, and reduction axes are read."""
    from markat.frontend.metadata import _propagate_shapes_from_seeds

    root = nn.Module()
    graph = fx.Graph()
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    flat = graph.call_function(torch.flatten, (a, 0, -1))
    cat = graph.call_function(torch.cat, ([a, b], 0))
    total = graph.call_function(torch.sum, (a, 0, True))
    # A redundant explicit ``keepdim=None`` keyword must defer to the
    # positional axis argument rather than dropping the reduction shape.
    total_kw = graph.call_function(torch.sum, (a, 0, True), {"keepdim": None})
    dropped = graph.call_function(torch.sum, (a, 0))
    graph.output((flat, cat, total, total_kw, dropped))
    gm = fx.GraphModule(root, graph)

    _propagate_shapes_from_seeds(
        gm,
        {a: (2, 3, 4), b: (2, 3, 4)},
        placeholder_dtype_default=True,
    )
    assert flat.meta["markat_shape"] == (24,)
    assert cat.meta["markat_shape"] == (4, 3, 4)
    # keepdim is the third *positional* argument of ``torch.sum``; the
    # reduction must keep the reduced axis as an extent-1 dim.
    assert total.meta["markat_shape"] == (1, 3, 4)
    # An explicit ``keepdim=None`` keyword defers to that positional argument.
    assert total_kw.meta["markat_shape"] == (1, 3, 4)
    # An absent keyword and absent positional keepdim default to False.
    assert dropped.meta["markat_shape"] == (3, 4)


def test_subclassed_call_module_uses_its_registered_base_for_shaping() -> None:
    """Metadata shapes a Linear subclass by its inherited semantics.

    The lifting gate keeps its exact-type contract (a subclass stays opaque),
    but dropping the subclass from metadata dispatch would record the input
    feature extent instead of the module's output extent.
    """
    from torch.nn.modules.linear import NonDynamicallyQuantizableLinear

    gm, x, call = _single_module_graph(NonDynamicallyQuantizableLinear(8, 16))
    _propagate_shapes_from_seeds(gm, {x: (4, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (4, 16)
    assert call.meta["markat_dtype"] is torch.float32


def test_subclassed_conv_module_uses_its_registered_base_for_shaping() -> None:
    """A Conv2d subclass is shaped by the convolution arithmetic of its base."""

    class _SubclassedConv2d(nn.Conv2d):
        pass

    gm, x, call = _single_module_graph(_SubclassedConv2d(3, 4, 3, stride=2, padding=1))
    _propagate_shapes_from_seeds(gm, {x: (2, 3, 8, 8)}, placeholder_dtype_default=True)
    assert call.meta["markat_shape"] == (2, 4, 4, 4)


def test_elementwise_method_spellings_still_broadcast() -> None:
    """``x.add(y)``/``x.sub(y)``/``x.mul(y)``/``x.div(y)`` keep broadcast shaping.

    Those descriptors deliberately carry no ``method_names`` (adding them would
    widen the lifting gate's accepted set), so the metadata dispatcher resolves
    the method spellings locally instead of falling back to the input shape.
    """
    from markat.frontend.metadata import _propagate_shapes_from_seeds

    class _MethodOps(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (x.add(y), x.sub(y), x.mul(y), x.div(y))

    for name in ("add", "sub", "mul", "div"):
        traced = fx.symbolic_trace(_MethodOps().eval())
        placeholders = [n for n in traced.graph.nodes if n.op == "placeholder"]
        _propagate_shapes_from_seeds(
            traced,
            dict(zip(placeholders, ((1, 3, 4), (2, 3, 4)))),
            placeholder_dtype_default=True,
        )
        method_node = next(
            n for n in traced.graph.nodes if n.op == "call_method" and n.target == name
        )
        assert method_node.meta["markat_shape"] == (2, 3, 4), name


def _seeded_binary_result_dtype(target, x_dtype, arg) -> torch.dtype | None:
    """Result dtype the symbolic seeder stamps for ``x <op> arg``."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    if x_dtype is not None:
        x.meta["markat_dtype"] = x_dtype
    node = graph.call_function(target, (x, arg))
    graph.output(node)
    gm = fx.GraphModule(root, graph)
    _propagate_shapes_from_seeds(gm, {x: (4, 8)}, placeholder_dtype_default=False)
    return node.meta.get("markat_dtype")


@pytest.mark.parametrize(
    ("target", "x_dtype", "arg", "expected"),
    [
        # A float literal promotes an integral tensor (MKT-1302 round 2).
        (operator.add, torch.int32, 0.0, torch.float32),
        (operator.mul, torch.int32, 1.0, torch.float32),
        (operator.sub, torch.int64, 0.0, torch.float32),
        # Integer literals do not promote; float64 stays float64.
        (operator.add, torch.int32, 0, torch.int32),
        (operator.mul, torch.int32, 1, torch.int32),
        (operator.add, torch.float64, 0.0, torch.float64),
        (operator.mul, torch.float16, 1.0, torch.float16),
        # True division of an integral tensor yields the default float.
        (operator.truediv, torch.int32, 1, torch.float32),
        (operator.truediv, torch.int64, 1, torch.float32),
        (operator.truediv, torch.float16, 1, torch.float16),
        # Unknown operand dtype stays unknown (no manufactured float32).
        (operator.add, None, 0.0, None),
        (operator.truediv, None, 1, None),
    ],
)
def test_seeder_binary_dtype_is_true_promotion(
    target, x_dtype, arg, expected
) -> None:
    assert _seeded_binary_result_dtype(target, x_dtype, arg) is expected


def test_seeder_binary_dtype_promotes_tensor_operands() -> None:
    # A full-shape float32 tensor operand is not weak: float16 + float32
    # promotes to float32, while a 0-dim float32 tensor does not.
    root = nn.Module()
    root.register_buffer("c_full", torch.zeros(4, 8, dtype=torch.float32))
    root.register_buffer("c_row", torch.zeros(1, dtype=torch.float32))
    root.register_buffer("c_scalar", torch.tensor(0.0, dtype=torch.float32))
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_dtype"] = torch.float16
    full = graph.call_function(
        operator.add, (x, graph.get_attr("c_full"))
    )
    row = graph.call_function(operator.add, (x, graph.get_attr("c_row")))
    scalar = graph.call_function(operator.add, (x, graph.get_attr("c_scalar")))
    graph.output((full, row, scalar))
    gm = fx.GraphModule(root, graph)
    _propagate_shapes_from_seeds(gm, {x: (4, 8)}, placeholder_dtype_default=False)
    assert full.meta["markat_dtype"] is torch.float32
    assert row.meta["markat_dtype"] is torch.float32
    assert scalar.meta["markat_dtype"] is torch.float16


def test_symbolic_shapes_leave_unknown_placeholder_dtype_absent() -> None:
    class _AddZero(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.0

    gm = fx.symbolic_trace(_AddZero().eval())
    propagate_symbolic_shapes(gm)
    placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
    add = next(
        n for n in gm.graph.nodes if getattr(n.target, "__name__", "") == "add"
    )
    assert placeholder.meta.get("markat_dtype") is None
    assert add.meta.get("markat_dtype") is None

    # With a known placeholder dtype the seeder stamps the true promotion.
    gm2 = fx.symbolic_trace(_AddZero().eval())
    ph2 = next(n for n in gm2.graph.nodes if n.op == "placeholder")
    ph2.meta["markat_dtype"] = torch.int32
    propagate_symbolic_shapes(gm2)
    add2 = next(
        n for n in gm2.graph.nodes if getattr(n.target, "__name__", "") == "add"
    )
    assert add2.meta["markat_dtype"] is torch.float32


def test_promotion_probe_edge_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.frontend.metadata import (
        _promoted_binary_dtype,
        _promoted_cat_dtype,
    )

    graph = fx.Graph()
    zero_dim = graph.placeholder("zero_dim")
    zero_dim.meta["val"] = torch.tensor(1.0, dtype=torch.float64)
    row = graph.placeholder("row")
    row.meta["markat_dtype"] = torch.float32
    row.meta["markat_shape"] = (2,)
    flags = graph.placeholder("flags")
    flags.meta["markat_dtype"] = torch.bool
    flags.meta["markat_shape"] = (2,)
    unknown = graph.placeholder("unknown")
    graph.output((zero_dim, row, flags, unknown))

    # A 0-dim val operand is weak: float64 0-dim + float32 row -> float32.
    assert _promoted_binary_dtype("add", zero_dim, row) is torch.float32
    # Bool scalar probes as a bool; bool - True raises and stays unknown.
    assert _promoted_binary_dtype("add", flags, True) is torch.bool
    assert _promoted_binary_dtype("sub", flags, True) is None
    # Non-scalar literals and scalar+scalar probes stay unknown.
    assert _promoted_binary_dtype("add", row, "nope") is None
    assert _promoted_binary_dtype("add", 1, 2) is None
    # Cat degradation: bad container, non-node element, unknown dtype,
    # and a failing torch.cat all yield unknown rather than a guess.
    assert _promoted_cat_dtype(None) is None
    assert _promoted_cat_dtype(()) is None
    assert _promoted_cat_dtype((row, 1)) is None
    assert _promoted_cat_dtype((unknown,)) is None

    def _boom(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise RuntimeError("boom")

    monkeypatch.setattr(torch, "cat", _boom)
    assert _promoted_cat_dtype((row,)) is None


def test_dynamic_propagation_preserves_shapeprop_result_dtype() -> None:
    class _DivOne(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x / 1

    gm = fx.symbolic_trace(_DivOne().eval())
    sample = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    propagate_metadata(
        gm,
        (sample,),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
    div = next(
        n for n in gm.graph.nodes if getattr(n.target, "__name__", "") in ("truediv", "div")
    )
    assert placeholder.meta["markat_dtype"] is torch.int32
    assert div.meta["markat_dtype"] is torch.float32


def test_sigmoid_dtype_stamp_follows_torch_promotion() -> None:
    """MKT-1350: sigmoid preserves floating/complex dtypes, promotes
    integral inputs to the default float, and leaves an unknown input
    dtype unknown (no manufactured float32)."""

    class _Sigmoid(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x)

    def _sigmoid_node(gm: fx.GraphModule) -> fx.Node:
        return next(
            n
            for n in gm.graph.nodes
            if n.op in ("call_function", "call_method")
            and getattr(n.target, "__name__", n.target) == "sigmoid"
        )

    # Floating input: dtype and shape preserved.
    gm = fx.symbolic_trace(_Sigmoid().eval())
    propagate_metadata(gm, (torch.randn(4, 8, dtype=torch.float16),))
    node = _sigmoid_node(gm)
    assert node.meta["markat_dtype"] is torch.float16
    assert node.meta["markat_shape"] == (4, 8)

    # Integral input: torch promotes to the default float.
    gm = fx.symbolic_trace(_Sigmoid().eval())
    propagate_metadata(gm, (torch.tensor([[1, 2]], dtype=torch.int32),))
    assert _sigmoid_node(gm).meta["markat_dtype"] is torch.get_default_dtype()

    # Complex input: dtype preserved.
    gm = fx.symbolic_trace(_Sigmoid().eval())
    propagate_metadata(gm, (torch.randn(2, 2, dtype=torch.complex64),))
    assert _sigmoid_node(gm).meta["markat_dtype"] is torch.complex64

    # Unknown placeholder dtype stays absent.
    gm = fx.symbolic_trace(_Sigmoid().eval())
    propagate_symbolic_shapes(gm)
    assert _sigmoid_node(gm).meta.get("markat_dtype") is None

    # The shape seeder (no example run) applies the same promotion: an
    # integral placeholder dtype must not be stamped verbatim on sigmoid.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_dtype"] = torch.int32
    sig = graph.call_function(torch.sigmoid, (x,))
    graph.output(sig)
    seeded = fx.GraphModule(root, graph)
    _propagate_shapes_from_seeds(
        seeded, {x: (4, 8)}, placeholder_dtype_default=False
    )
    assert sig.meta["markat_dtype"] is torch.get_default_dtype()
    assert sig.meta["markat_shape"] == (4, 8)


def test_seeded_sigmoid_preserves_float_and_complex_dtype() -> None:
    """MKT-1361: the seeded sigmoid branch keeps floating/complex dtypes.

    ``propagate_metadata`` stamps the example-run dtype through a
    different path; the seed-only propagation must return the input dtype
    itself for floating/complex inputs (and the default float for
    integral/bool, ``None`` for unknown), never a fabricated stamp.
    """
    assert _sigmoid_result_dtype(torch.float16) is torch.float16
    assert _sigmoid_result_dtype(torch.float32) is torch.float32
    assert _sigmoid_result_dtype(torch.bfloat16) is torch.bfloat16
    assert _sigmoid_result_dtype(torch.complex128) is torch.complex128
    assert _sigmoid_result_dtype(torch.int64) is torch.get_default_dtype()
    assert _sigmoid_result_dtype(torch.bool) is torch.get_default_dtype()
    assert _sigmoid_result_dtype(None) is None

    for dtype in (torch.float16, torch.complex64):
        root = nn.Module()
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["markat_dtype"] = dtype
        sig = graph.call_function(torch.sigmoid, (x,))
        graph.output(sig)
        seeded = fx.GraphModule(root, graph)
        _propagate_shapes_from_seeds(
            seeded, {x: (4, 8)}, placeholder_dtype_default=False
        )
        assert sig.meta["markat_dtype"] is dtype
        assert sig.meta["markat_shape"] == (4, 8)


def test_seeded_expand_shapes_tuple_varargs_and_missing_sizes() -> None:
    """MKT-1361: seeded expand resolves right-aligned sizes in all spellings.

    The tuple spelling ``expand((8, 4))`` and the varargs spelling
    ``expand(8, 4)`` must agree; shorter size lists keep the leading
    input extents, longer lists pad with leading ones, ``-1`` keeps the
    aligned extent, and a missing/non-concrete size list falls back to
    the input shape instead of crashing.
    """

    def _seeded_expand(args: tuple, seed_shape: tuple) -> fx.Node:
        root = nn.Module()
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["markat_dtype"] = torch.float32
        node = graph.call_method("expand", (x, *args))
        graph.output(node)
        seeded = fx.GraphModule(root, graph)
        _propagate_shapes_from_seeds(
            seeded, {x: seed_shape}, placeholder_dtype_default=False
        )
        return node

    shorter_tuple = _seeded_expand(((8, 4),), (2, 3, 4))
    assert shorter_tuple.meta["markat_shape"] == (2, 8, 4)
    assert shorter_tuple.meta["markat_dtype"] is torch.float32
    assert _seeded_expand((8, 4), (2, 3, 4)).meta["markat_shape"] == (2, 8, 4)
    assert _seeded_expand(((-1, 4),), (2, 3, 4)).meta["markat_shape"] == (2, 3, 4)

    longer_tuple = _seeded_expand(((2, 3, 4),), (3, 4))
    assert longer_tuple.meta["markat_shape"] == (2, 3, 4)
    assert _seeded_expand(((2, -1, 4),), (3, 4)).meta["markat_shape"] == (2, 3, 4)
    assert _seeded_expand((2, -1), (3, 4)).meta["markat_shape"] == (2, 4)

    # No size argument at all, and a non-concrete size: keep the input shape.
    assert _seeded_expand((), (2, 3, 4)).meta["markat_shape"] == (2, 3, 4)
    assert _seeded_expand((("B", 4),), (2, 3, 4)).meta["markat_shape"] == (2, 3, 4)
