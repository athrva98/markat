"""MKT-205 acceptance: dead-output-channel pruning of a matmul.

``(X @ W)[:, :32]`` with ``W`` of shape ``[128, 256]`` must statically slice
the weight to ``[128, 32]`` at compile time. The emitted artifact is measured
-- its weight shape, its runtime contraction count, and its weight bytes -- and
the values are compared against the reference module.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import extract_node_shape_dtype
from markat.egraph import _rs_bridge
from markat.egraph.pass_runner import run_egraph_simplification
from markat.frontend.metadata import propagate_metadata, resolve_attr

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["python"] + (["rust"] if HAVE_RS else [])

ROWS, IN_FEATURES, OUT_FEATURES, KEEP = 8, 128, 256, 32


class _SliceHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(IN_FEATURES, OUT_FEATURES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.w)[:, :KEEP]


class _SharedHead(nn.Module):
    """The matmul has two consumers, so the pruning guard must decline."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(IN_FEATURES, OUT_FEATURES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full = x @ self.w
        return full, full[:, :KEEP]


def _artifact_work(gm: fx.GraphModule) -> tuple[int, int, list[tuple[int, ...]]]:
    """Measured ``(flops, weight_bytes, weight_shapes)`` of the emitted graph."""
    modules = dict(gm.named_modules())
    flops = 0.0
    weight_bytes = 0.0
    weight_shapes: list[tuple[int, ...]] = []
    for node in gm.graph.nodes:
        if node.op == "call_module":
            module = modules.get(str(node.target))
            if isinstance(module, nn.Linear):
                out_shape, _ = extract_node_shape_dtype(node)
                tokens = math.prod(out_shape[:-1]) if out_shape else 1
                flops += 2.0 * tokens * module.in_features * module.out_features
                weight_bytes += float(module.weight.numel() * module.weight.element_size())
                weight_shapes.append(tuple(module.weight.shape))
            continue
        if node.op != "call_function" or len(node.args) != 2:
            continue
        if not all(isinstance(arg, fx.Node) for arg in node.args):
            continue
        weight_node = node.args[1]
        if weight_node.op != "get_attr":
            continue
        weight = resolve_attr(gm, str(weight_node.target))
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        out_shape, _ = extract_node_shape_dtype(node)
        tokens = math.prod(out_shape[:-1]) if out_shape else 1
        flops += 2.0 * tokens * int(weight.shape[0]) * int(weight.shape[1])
        weight_bytes += float(weight.numel() * weight.element_size())
        weight_shapes.append(tuple(weight.shape))
    return int(flops), int(weight_bytes), weight_shapes


def _reference_work(module: nn.Module, sample: torch.Tensor) -> tuple[int, int, list[tuple[int, ...]]]:
    gm = fx.symbolic_trace(module.eval())
    propagate_metadata(gm, (sample,))
    return _artifact_work(gm)


@pytest.mark.parametrize("engine", ENGINES)
def test_slice_of_matmul_prunes_the_artifact_eight_times(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(202)
    sample = torch.randn(ROWS, IN_FEATURES)
    module = _SliceHead().eval()
    with torch.no_grad():
        reference = module(sample)
    pre_flops, pre_bytes, pre_shapes = _reference_work(module, sample)

    gm = fx.symbolic_trace(module)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)

    assert len(events) == 1
    assert "slice_matmul" in events[0].rule_name
    assert torch.allclose(output, reference, atol=1e-5), engine
    assert output.shape == (ROWS, KEEP)

    post_flops, post_bytes, post_shapes = _artifact_work(gm)

    # The emitted weight is the statically sliced one: [128, 32] in Linear's
    # [out, in] or a [128, 32] get_attr buffer.
    assert len(post_shapes) == 1, (engine, post_shapes)
    assert post_shapes[0] in {(KEEP, IN_FEATURES), (IN_FEATURES, KEEP)}
    assert math.prod(post_shapes[0]) == IN_FEATURES * KEEP
    assert pre_shapes == [(IN_FEATURES, OUT_FEATURES)]

    # Measured, exact work: one contraction per output element.
    assert pre_flops == 2 * ROWS * IN_FEATURES * OUT_FEATURES == 524_288
    assert post_flops == 2 * ROWS * IN_FEATURES * KEEP == 65_536
    assert pre_bytes == IN_FEATURES * OUT_FEATURES * 4 == 131_072
    assert post_bytes == IN_FEATURES * KEEP * 4 == 16_384
    assert pre_flops / post_flops == OUT_FEATURES / KEEP == 8
    assert pre_bytes / post_bytes == 8

    # The pruned artifact references no full-width weight storage.
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            value = resolve_attr(gm, str(node.target))
            assert value.numel() != IN_FEATURES * OUT_FEATURES
    for module in gm.modules():
        if isinstance(module, nn.Linear):
            assert module.weight.numel() == IN_FEATURES * KEEP


@pytest.mark.parametrize("engine", ENGINES)
def test_slice_of_a_shared_matmul_is_not_pruned(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """The single-consumer guard: a second consumer keeps the full weight."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(203)
    sample = torch.randn(ROWS, IN_FEATURES)
    module = _SharedHead().eval()
    with torch.no_grad():
        reference = module(sample)

    gm = fx.symbolic_trace(module)
    run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)

    for produced, expected in zip(output, reference):
        assert torch.allclose(produced, expected, atol=1e-5), engine
    weight_sizes = [
        tuple(value.shape)
        for name, value in gm.named_buffers()
        if isinstance(value, torch.Tensor) and value.ndim == 2
    ]
    assert any(math.prod(shape) == IN_FEATURES * OUT_FEATURES for shape in weight_sizes)
    assert (IN_FEATURES, KEEP) not in weight_sizes


@pytest.mark.parametrize("engine", ENGINES)
def test_integer_index_getitem_is_never_pruned(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """A bare-int index drops an axis; it is not a single-axis static slice."""

    class _IntegerHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(IN_FEATURES, OUT_FEATURES))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.w)[:, 0] + 0.0

    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(204)
    sample = torch.randn(ROWS, IN_FEATURES)
    module = _IntegerHead().eval()
    with torch.no_grad():
        reference = module(sample)
    gm = fx.symbolic_trace(module)
    run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    assert torch.allclose(output, reference, atol=1e-5), engine
    weight_sizes = [
        tuple(value.shape)
        for _name, value in list(gm.named_parameters()) + list(gm.named_buffers())
        if isinstance(value, torch.Tensor) and value.ndim == 2
    ]
    assert any(math.prod(shape) == IN_FEATURES * OUT_FEATURES for shape in weight_sizes)
