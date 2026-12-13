"""Unit and growth tests for the MKT-202 slot-map layout rules."""

from __future__ import annotations

import operator
import random

import torch
import torch.fx
import torch.fx as fx
import torch.nn as nn
import pytest

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, EGraph, ENode, RewriteRule
from markat.egraph.pass_runner import (
    _layout_has_symbolic_steps,
    _layout_steps,
    run_egraph_simplification,
)
from markat.frontend.metadata import propagate_metadata
from markat.egraph.rules import (
    LAYOUT_OPS,
    _adjusted_broadcast,
    _apply_layout_pushdown,
    apply_layout_node,
    build_standard_rules,
    canonical_slot_class,
    class_layout,
    slot_algebra_enabled,
)
from markat.egraph.slots import Block, Layout, symbolic_shape


def _leaf(eg: EGraph, name: str, shape, const: bool = False) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
    )


def _scalar(eg: EGraph, value: float) -> int:
    return eg.add(
        ENode("scalar", (), (value,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=value),
    )


def _rule(name: str) -> RewriteRule:
    return {rule.name: rule for rule in build_standard_rules()}[name]


def _layout_rules() -> list[RewriteRule]:
    return [rule for rule in build_standard_rules() if rule.name.startswith("layout_")]


def _saturate(eg: EGraph, rules: list[RewriteRule] | None = None, iterations: int = 8):
    return eg.saturate(rules if rules is not None else build_standard_rules(), max_iterations=iterations)


def test_rule_set_includes_every_layout_rule() -> None:
    names = {rule.name for rule in build_standard_rules()}
    for op in LAYOUT_OPS:
        assert f"layout_canonical_{op}" in names
    for layout_op in ("transpose", "permute", "reshape"):
        for ew_op in ("relu", "gelu", "silu", "neg", "mul", "add"):
            assert f"layout_pushdown_{layout_op}_{ew_op}" in names
    assert len(_layout_rules()) == 25


def test_slot_algebra_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "0")
    assert slot_algebra_enabled() is False
    assert not any(rule.name.startswith("layout_") for rule in build_standard_rules())
    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "off")
    assert slot_algebra_enabled() is False
    monkeypatch.delenv("MARKAT_SLOT_ALGEBRA")
    assert slot_algebra_enabled() is True
    assert any(rule.name.startswith("layout_") for rule in build_standard_rules())


def test_apply_layout_node_malformed_and_unknown() -> None:
    identity = Layout.identity((2, 3))
    assert identity is not None
    with pytest.raises(IndexError):
        apply_layout_node(identity, ENode("permute", (0,), ()))
    with pytest.raises(ValueError):
        apply_layout_node(identity, ENode("transpose", (0,), (0, 1, 2)))
    assert apply_layout_node(identity, ENode("mystery", (0,), ())) is None
    assert apply_layout_node(identity, ENode("flatten", (0,), ())) is not None
    assert apply_layout_node(identity, ENode("flatten", (0,), (1,))) is not None


def test_class_layout_root_layout_node_and_raw_nodes() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    assert class_layout(eg, x) == (x, Layout.identity((2, 3, 4)))

    permuted = eg.add(
        ENode("permute", (x,), ((2, 0, 1),)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    base, layout = class_layout(eg, permuted)
    assert base == eg.find(x)
    assert layout.permutation() == (2, 0, 1)

    # A canonical layout node is preferred over raw op nodes.
    canonical = canonical_slot_class(eg, x, layout)
    assert canonical is not None
    assert class_layout(eg, canonical) == (eg.find(x), layout)

    # Monomial symbolic shapes are representable (MKT-1383): named factors
    # canonicalise instead of disabling the layout algebra.
    symbolic = _leaf(eg, "s", ("B", 3))
    symbolic_layout = class_layout(eg, symbolic)
    assert symbolic_layout is not None
    assert symbolic_layout[0] == eg.find(symbolic)
    assert symbolic_layout[1].is_identity()
    permuted_symbolic = eg.add(
        ENode("permute", (symbolic,), ((1, 0),)),
        ClassMeta(shape=(3, "B"), dtype=torch.float32),
    )
    permuted_layout = class_layout(eg, permuted_symbolic)
    assert permuted_layout is not None
    assert permuted_layout[1].permutation() == (1, 0)

    # Non-monomial shapes are not representable and decline.
    non_monomial = _leaf(eg, "nm", ("B+C", 3))
    assert class_layout(eg, non_monomial) is None
    permuted_non_monomial = eg.add(
        ENode("permute", (non_monomial,), ((1, 0),)),
        ClassMeta(shape=(3, "B+C"), dtype=torch.float32),
    )
    assert class_layout(eg, permuted_non_monomial) is None

    # A self-referential class does not recurse forever.
    loop = eg.add(ENode("permute", (x,), ((0, 1, 2),)), ClassMeta(shape=(2, 3, 4)))
    eg.merge(loop, x)
    eg.rebuild()
    assert class_layout(eg, x) is not None


def test_canonical_slot_class_branches() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    identity = Layout.identity((2, 3, 4))
    assert identity is not None
    assert canonical_slot_class(eg, x, identity) == eg.find(x)

    wrong_base = Layout.identity((2, 3))
    assert wrong_base is not None
    assert canonical_slot_class(eg, x, wrong_base) is None

    permuted = Layout.identity((2, 3, 4)).permute((2, 0, 1))
    assert permuted is not None
    node = canonical_slot_class(eg, x, permuted)
    assert node is not None
    assert any(n.op == "permute" for n in eg.classes[eg.find(node)].nodes)

    merged = Layout.identity((2, 3, 4)).flatten(0, 1)
    assert merged is not None
    node = canonical_slot_class(eg, x, merged)
    assert node is not None
    assert any(n.op == "layout" for n in eg.classes[eg.find(node)].nodes)


def test_canonical_rules_compose_chains_to_the_identity() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    p1 = eg.add(
        ENode("permute", (x,), ((1, 2, 0),)),
        ClassMeta(shape=(3, 4, 2), dtype=torch.float32),
    )
    p2 = eg.add(
        ENode("permute", (p1,), ((1, 2, 0),)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    p3 = eg.add(
        ENode("permute", (p2,), ((1, 2, 0),)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    triggered = _saturate(eg, _layout_rules())
    assert "layout_canonical_permute" in triggered
    assert eg.find(p3) == eg.find(x)
    # Back-to-back transposes and a redundant reshape also collapse.
    t = eg.add(
        ENode("transpose", (x,), (0, 1)),
        ClassMeta(shape=(3, 2, 4), dtype=torch.float32),
    )
    tt = eg.add(ENode("transpose", (t,), (0, 1)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32))
    reshape = eg.add(
        ENode("reshape", (x,), ((6, 4),)),
        ClassMeta(shape=(6, 4), dtype=torch.float32),
    )
    flatten = eg.add(
        ENode("flatten", (reshape,), (0, 1)),
        ClassMeta(shape=(24,), dtype=torch.float32),
    )
    unflatten = eg.add(
        ENode("unflatten", (flatten,), (0, (2, 3, 4))),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    _saturate(eg, _layout_rules())
    assert eg.find(tt) == eg.find(x)
    assert eg.find(unflatten) == eg.find(x)


def test_canonical_rule_creates_a_layout_node_for_a_split() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (6,))
    split = eg.add(
        ENode("reshape", (x,), ((2, 3),)),
        ClassMeta(shape=(2, 3), dtype=torch.float32),
    )
    triggered = _saturate(eg, _layout_rules())
    assert "layout_canonical_reshape" in triggered
    root = eg.classes[eg.find(split)]
    assert any(node.op == "layout" for node in root.nodes)


def test_pushdown_unary_activations_across_every_layout() -> None:
    for layout_op, build_layout in (
        (
            "transpose",
            lambda child: ENode("transpose", (child,), (0, 2)),
        ),
        (
            "permute",
            lambda child: ENode("permute", (child,), ((2, 0, 1),)),
        ),
        (
            "reshape",
            lambda child: ENode("reshape", (child,), ((2, 12),)),
        ),
    ):
        for ew_op in ("relu", "gelu", "silu", "neg"):
            eg = EGraph()
            x = _leaf(eg, "x", (2, 3, 4))
            active = eg.add(
                ENode(ew_op, (x,)),
                ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
            )
            outer = eg.add(
                build_layout(active),
                ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
            )
            triggered = _saturate(eg, _layout_rules())
            assert f"layout_pushdown_{layout_op}_{ew_op}" in triggered
            # The pushed activation is present in the outer class.
            assert any(node.op == ew_op for node in eg.classes[eg.find(outer)].nodes)


def _outer_layout(layout_op: str, child: ENode) -> tuple[ENode, tuple[int, ...]]:
    """Wrap ``child`` in a layout op over a ``(2, 3, 4)`` input."""
    if layout_op == "transpose":
        return ENode("transpose", (child,), (0, 2)), (4, 3, 2)
    if layout_op == "permute":
        return ENode("permute", (child,), ((2, 0, 1),)), (4, 2, 3)
    if layout_op == "reshape":
        return ENode("reshape", (child,), ((6, 4),)), (6, 4)
    raise AssertionError(layout_op)


PUSHDOWN_LAYOUT_OPS = ("transpose", "permute", "reshape")
PUSHDOWN_ELEMENTWISE_OPS = ("relu", "gelu", "silu", "neg", "mul", "add")


@pytest.mark.parametrize("layout_op", PUSHDOWN_LAYOUT_OPS)
@pytest.mark.parametrize("ew_op", PUSHDOWN_ELEMENTWISE_OPS)
def test_every_layout_pushdown_rule_fires(layout_op: str, ew_op: str) -> None:
    """Every one of the 18 pushdown rules fires and materialises the pushed op."""
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    if ew_op in ("mul", "add"):
        combined = eg.add(
            ENode(ew_op, (x, _scalar(eg, 2.0))),
            ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
        )
    else:
        combined = eg.add(ENode(ew_op, (x,)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32))
    node, out_shape = _outer_layout(layout_op, combined)
    outer = eg.add(node, ClassMeta(shape=out_shape, dtype=torch.float32))
    triggered = _saturate(eg, _layout_rules())
    assert f"layout_pushdown_{layout_op}_{ew_op}" in triggered
    assert any(n.op == ew_op for n in eg.classes[eg.find(outer)].nodes)


@pytest.mark.parametrize("layout_op", PUSHDOWN_LAYOUT_OPS)
@pytest.mark.parametrize("ew_op", ("mul", "add"))
def test_pushdown_binary_scalar_both_orders(layout_op: str, ew_op: str) -> None:
    for layout_operand_first in (True, False):
        eg = EGraph()
        x = _leaf(eg, "x", (2, 3, 4))
        scalar = _scalar(eg, 2.0)
        args = (x, scalar) if layout_operand_first else (scalar, x)
        combined = eg.add(
            ENode(ew_op, args),
            ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
        )
        node, out_shape = _outer_layout(layout_op, combined)
        outer = eg.add(node, ClassMeta(shape=out_shape, dtype=torch.float32))
        triggered = _saturate(eg, _layout_rules())
        assert f"layout_pushdown_{layout_op}_{ew_op}" in triggered
        assert any(n.op == ew_op for n in eg.classes[eg.find(outer)].nodes)


@pytest.mark.parametrize("layout_op", ("transpose", "permute"))
@pytest.mark.parametrize("bias_shape", ((4,), (1, 1, 4)))
def test_pushdown_binary_broadcast_constant_fires(
    layout_op: str, bias_shape: tuple[int, ...]
) -> None:
    """A right-aligned broadcast operand is permuted with the layout operand."""
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    bias = _leaf(eg, "bias", bias_shape, const=True)
    combined = eg.add(
        ENode("mul", (x, bias)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    node, out_shape = _outer_layout(layout_op, combined)
    outer = eg.add(node, ClassMeta(shape=out_shape, dtype=torch.float32))
    triggered = _saturate(eg, _layout_rules())
    assert f"layout_pushdown_{layout_op}_mul" in triggered
    pushed = [n for n in eg.classes[eg.find(outer)].nodes if n.op == "mul"]
    assert pushed, "the pushed multiply must be present in the outer class"
    # The bias operand was reordered, so the pushed multiply cannot still refer
    # to the raw bias leaf.
    assert eg.find(bias) not in {eg.find(arg) for arg in pushed[0].args}


def test_pushdown_reshape_broadcast_non_scalar_declines() -> None:
    """A reshape-moved operand has no permutation to apply to a real broadcast."""
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    bias = _leaf(eg, "bias", (4,), const=True)
    combined = eg.add(
        ENode("mul", (x, bias)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    node, out_shape = _outer_layout("reshape", combined)
    outer = eg.add(node, ClassMeta(shape=out_shape, dtype=torch.float32))
    triggered = _saturate(eg, _layout_rules())
    assert "layout_pushdown_reshape_mul" not in triggered
    assert not any(n.op == "mul" for n in eg.classes[eg.find(outer)].nodes)


def test_pushdown_declines_unrepresentable_cases() -> None:
    # Symbolic shapes cannot be composed.
    eg = EGraph()
    symbolic = _leaf(eg, "s", ("B", 3))
    active = eg.add(ENode("relu", (symbolic,)), ClassMeta(shape=("B", 3)))
    eg.add(ENode("transpose", (active,), (0, 1)), ClassMeta(shape=(3, "B")))
    _saturate(eg, _layout_rules())

    # A non-scalar broadcast operand cannot be adjusted for a reshape layout.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    reshaped = eg.add(
        ENode("reshape", (x,), ((6, 4),)),
        ClassMeta(shape=(6, 4), dtype=torch.float32),
    )
    bias = _leaf(eg, "bias", (4,), const=True)
    combined = eg.add(
        ENode("mul", (reshaped, bias)),
        ClassMeta(shape=(6, 4), dtype=torch.float32),
    )
    eg.add(ENode("relu", (combined,)), ClassMeta(shape=(6, 4), dtype=torch.float32))
    _saturate(eg, _layout_rules())

    # The layout operand's shape must broadcast to the elementwise result.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    p = eg.add(
        ENode("permute", (x,), ((2, 0, 1),)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    wild = _leaf(eg, "w", (5, 7, 9))
    combined = eg.add(ENode("add", (p, wild)), ClassMeta(shape=(4, 2, 3)))
    eg.add(ENode("transpose", (combined,), (0, 2)), ClassMeta(shape=(3, 2, 4)))
    _saturate(eg, _layout_rules())


def _build_layout_chain(k: int) -> tuple[EGraph, int]:
    """k-deep 4-D layout chain: interleaved permutes/transposes and activations."""
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4, 5))
    current = x
    shape = (2, 3, 4, 5)
    for index in range(k):
        if index % 2 == 0:
            permutation = (0, 2, 1, 3) if index % 4 == 0 else (1, 0, 3, 2)
            shape = tuple(shape[permutation[axis]] for axis in range(4))
            current = eg.add(
                ENode("permute", (current,), (permutation,)),
                ClassMeta(shape=shape, dtype=torch.float32),
            )
        else:
            swapped = list(shape)
            swapped[1], swapped[2] = swapped[2], swapped[1]
            shape = tuple(swapped)
            current = eg.add(
                ENode("transpose", (current,), (1, 2)),
                ClassMeta(shape=shape, dtype=torch.float32),
            )
        activation = ("relu", "gelu", "silu")[index % 3]
        current = eg.add(
            ENode(activation, (current,)),
            ClassMeta(shape=shape, dtype=torch.float32),
        )
    return eg, current


# Measured on this host with the standard rule set and max_iterations=8:
#   k:        2   4   6   8   10  12   (16  24  48  96, extended probe)
#   nodes:    7  22  29  60  67  114  (176 300 672 1416)
# The largest measured ratio is 9.5 nodes per chain step at k=12 and 14.75 at
# k=96, so the bound below uses 16 for headroom. The count is linear in the
# chain depth: the slot map keeps one canonical representation per layout step
# instead of enumerating equivalent permutations.
LINEAR_NODE_CONSTANT = 16


@pytest.mark.parametrize("k", [2, 4, 6, 8, 10, 12])
def test_layout_chain_node_count_is_linear(k: int) -> None:
    eg, _ = _build_layout_chain(k)
    assert eg.num_nodes == 2 * k + 1  # input graph: one op + one activation per step
    triggered = _saturate(eg)
    assert any(name.startswith("layout_pushdown_") for name in triggered)
    assert eg.num_nodes <= LINEAR_NODE_CONSTANT * k


def _layout_reference(layout: Layout) -> torch.Tensor:
    """Materialise a layout by its index map (independent of ``_layout_steps``)."""
    base_shape = layout.base_shape
    size = 1
    for dim in base_shape:
        size *= dim
    base = torch.arange(size).reshape(base_shape)
    weights = {}
    for block_index, block in enumerate(layout.blocks):
        weight = 1
        for later in range(block_index + 1, len(layout.blocks)):
            if layout.blocks[later].base == block.base:
                weight *= layout.blocks[later].extent
        weights[block_index] = weight
    out_size = 1
    for dim in layout.shape:
        out_size *= dim
    coords = torch.zeros(out_size, dtype=torch.long)
    strides = []
    running = 1
    for dim in reversed(layout.shape):
        strides.append(running)
        running *= dim
    strides = list(reversed(strides))
    base_strides = []
    running = 1
    for dim in reversed(base_shape):
        base_strides.append(running)
        running *= dim
    base_strides = list(reversed(base_strides))
    flat = torch.arange(out_size)
    axis_indices = [None] * len(layout.shape)
    remaining = flat.clone()
    for axis in range(len(layout.shape) - 1, -1, -1):
        axis_indices[axis] = remaining % layout.shape[axis]
        remaining = torch.div(remaining, layout.shape[axis], rounding_mode="floor")
    base_flat = torch.zeros(out_size, dtype=torch.long)
    position = 0
    for axis, count in enumerate(layout.groups):
        index = axis_indices[axis]
        digits = [None] * count
        for k in range(count - 1, -1, -1):
            digits[k] = index % layout.blocks[position + k].extent
            index = torch.div(index, layout.blocks[position + k].extent, rounding_mode="floor")
        for k in range(count):
            block_index = position + k
            base_flat += digits[k] * weights[block_index] * base_strides[layout.blocks[block_index].base]
        position += count
    return base.flatten()[base_flat].reshape(layout.shape)


def _apply_layout_steps(layout: Layout) -> torch.Tensor:
    size = 1
    for dim in layout.base_shape:
        size *= dim
    tensor = torch.arange(size).reshape(layout.base_shape)
    for step in _layout_steps(layout):
        if step[0] == "reshape":
            tensor = tensor.reshape(step[1])
        else:
            tensor = tensor.permute(*step[1])
    return tensor


def test_layout_steps_reproduce_the_slot_mapping() -> None:
    layouts = []
    identity = Layout.identity((1, 2, 3, 4))
    assert identity is not None
    layouts.append(identity)
    layouts.append(identity.permute((0, 2, 3, 1)))
    layouts.append(identity.flatten(1, 3))
    layouts.append(identity.reshape((1, 24)))
    layouts.append(identity.unsqueeze(2))
    layouts.append(identity.squeeze(0))
    split = Layout.identity((12,)).reshape((3, 4))
    assert split is not None
    layouts.append(split)
    layouts.append(split.flatten(0, 1))
    unwrapped = Layout.identity((6,)).unflatten(0, (1, 2, 3))
    assert unwrapped is not None
    layouts.append(unwrapped)
    reordered_unit = Layout.identity((2, 3)).permute((1, 0))
    assert reordered_unit is not None
    layouts.append(reordered_unit.unsqueeze(0))
    for layout in layouts:
        assert torch.equal(_apply_layout_steps(layout), _layout_reference(layout))


def test_pre_slot_rule_set_does_not_compose_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measured contrast: without the slot rules nothing cancels at all.

    The shipped pre-slot rule set (``MARKAT_SLOT_ALGEBRA=0``) leaves the chain
    untouched, so its node count is the input count ``2k + 1`` and it performs
    no layout cancellation. The combinatorial growth the slot algebra removes is
    a property of *composition* strategies that enumerate equivalent layouts; it
    is not present in a baseline that never composes across activations. This
    test records that measurement instead of asserting a fabricated old bound.
    """
    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "0")
    for k in (2, 4, 6, 8, 10, 12):
        eg, _ = _build_layout_chain(k)
        triggered = _saturate(eg)
        assert not any(name.startswith("layout_") for name in triggered)
        assert eg.num_nodes == 2 * k + 1


class _GeluPermute(nn.Module):
    """The ticket's acceptance module: ``gelu(permute)`` then the inverse permute."""

    activation = staticmethod(torch.nn.functional.gelu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _ReluPermute(_GeluPermute):
    activation = staticmethod(torch.nn.functional.relu)


class _SiluPermute(_GeluPermute):
    activation = staticmethod(torch.nn.functional.silu)


def _run_gelu_case(
    monkeypatch: pytest.MonkeyPatch, engine: str, module_type: type[nn.Module] = _GeluPermute
):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(17)
    sample = torch.randn(2, 3, 4, 5)
    module = module_type().eval()
    gm = torch.fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    layout_targets = {torch.permute, torch.transpose}
    layout_ops = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target in layout_targets
    ]
    return layout_ops, output, reference, events


@pytest.mark.parametrize("module_type", [_GeluPermute, _ReluPermute, _SiluPermute])
def test_gelu_permute_roundtrip_eliminates_every_layout_op(
    monkeypatch: pytest.MonkeyPatch, module_type: type[nn.Module]
) -> None:
    engines = ["python"]
    if _rs_bridge.rust_extension_available():
        engines.append("rust")
    for engine in engines:
        layout_ops, output, reference, events = _run_gelu_case(monkeypatch, engine, module_type)
        assert events, engine
        assert not layout_ops, engine
        assert torch.allclose(output, reference, atol=1e-6), engine
        assert output.shape == reference.shape


def test_class_layout_skips_a_mismatched_layout_node() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3))
    wrong = Layout.identity((6,))
    assert wrong is not None
    node = eg.add(
        ENode("layout", (x,), wrong.to_attrs()),
        ClassMeta(shape=(6,), dtype=torch.float32),
    )
    base, layout = class_layout(eg, node)
    assert base == eg.find(node)  # falls back to the class as a layout root
    assert layout.is_identity()


def test_pushdown_helper_guards() -> None:
    # No matching layout node in the class.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3))
    active = eg.add(ENode("relu", (x,)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    assert _apply_layout_pushdown(eg, active, {"x": x}, "permute", "relu", False) is None
    # Binary elementwise node with the wrong arity.
    outer = eg.add(
        ENode("permute", (active,), ((1, 0),)),
        ClassMeta(shape=(3, 2), dtype=torch.float32),
    )
    broken = eg.add(ENode("mul", (x,)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    broken_outer = eg.add(
        ENode("permute", (broken,), ((1, 0),)),
        ClassMeta(shape=(3, 2), dtype=torch.float32),
    )
    assert (
        _apply_layout_pushdown(eg, broken_outer, {"x": x, "y": x}, "permute", "mul", True)
        is None
    )
    # Binary pushdown without the second substitution binding.
    mul = eg.add(ENode("mul", (x, x)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    mul_outer = eg.add(
        ENode("permute", (mul,), ((1, 0),)),
        ClassMeta(shape=(3, 2), dtype=torch.float32),
    )
    assert _apply_layout_pushdown(eg, mul_outer, {"x": x}, "permute", "mul", True) is None
    # The substitution operand must belong to the first matched elementwise node.
    assert (
        _apply_layout_pushdown(eg, outer, {"x": active, "y": active}, "permute", "relu", False)
        is None
    )


def test_adjusted_broadcast_guards() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    moved = class_layout(eg, x)
    assert moved is not None
    symbolic = _leaf(eg, "s", ("B", 3))
    assert _adjusted_broadcast(eg, symbolic, moved[1]) is None
    empty = _leaf(eg, "e", (0,), const=True)
    assert _adjusted_broadcast(eg, empty, moved[1]) is None


class _LayoutOpIsland(nn.Module):
    """Exercise every liftable layout op through the pass runner."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.unsqueeze(x, 1)
        b = torch.squeeze(a, 1)
        c = b.flatten(1, 2)
        d = c.unflatten(1, (3, 4))
        e = x.squeeze()  # no unit dimensions: a traced no-op squeeze
        f = d.transpose(1, 2).transpose(1, 2) + e
        return d.squeeze((0,)) * 1.0 + f * 0.0


def test_layout_op_lifting_and_emission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    torch.manual_seed(31)
    sample = torch.randn(2, 3, 4)
    gm = torch.fx.symbolic_trace(_LayoutOpIsland().eval())
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events
    with torch.no_grad():
        output = gm(sample)
    assert torch.allclose(output, reference, atol=1e-6)


def _engines() -> list[str]:
    engines = ["python"]
    if _rs_bridge.rust_extension_available():
        engines.append("rust")
    return engines


class _SplitTranspose(nn.Module):
    """Split the root axis into equal extents, then swap the halves."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(2, 2).transpose(0, 1) * 1.0 + 0.0


class _SplitPermute(nn.Module):
    """Equal-extent split of a 24-element root, then a block-reordering permute."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(6, 2, 2).permute(0, 2, 1) * 1.0 + 0.0


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("module_type,total", [(_SplitTranspose, 4), (_SplitPermute, 24)])
def test_split_then_permute_emits_the_reference_graph(
    monkeypatch: pytest.MonkeyPatch, engine: str, module_type: type[nn.Module], total: int
) -> None:
    """The slot value must encode the index map, not just the block extents.

    Swapping equal-extent blocks leaves every extent unchanged; the canonical
    layout must refuse to compose the reordering and the spliced graph must keep
    the real transpose/permute.
    """
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    sample = torch.arange(float(total))
    gm = torch.fx.symbolic_trace(module_type().eval())
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events, engine
    with torch.no_grad():
        output = gm(sample)
    assert output.shape == reference.shape, engine
    assert torch.equal(output, reference), engine


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("module_type,total", [(_SplitTranspose, 4), (_SplitPermute, 24)])
def test_split_then_permute_through_simplify_matches_the_reference(
    monkeypatch: pytest.MonkeyPatch, engine: str, module_type: type[nn.Module], total: int
) -> None:
    """The full pipeline must not silently rewrite the split transpose either."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    import markat
    from markat.config import SimplificationConfig

    sample = torch.arange(float(total))
    model = module_type().eval()
    with torch.no_grad():
        reference = model(sample)
    gm, _ = markat.simplify(
        model,
        example_inputs=sample,
        config=SimplificationConfig(algebraic=AlgebraicConfig(enabled=True)),
    )
    with torch.no_grad():
        output = gm(sample)
    assert output.shape == reference.shape, engine
    assert torch.equal(output, reference), engine


def _seeded_split_permute_case(seed: int) -> tuple[fx.GraphModule, torch.Tensor]:
    """Deterministic split-then-permute chain for the seeded layout fuzz."""
    rng = random.Random(seed)
    total = rng.choice([4, 6, 8, 12, 16, 24, 36])
    graph = fx.Graph()
    current = graph.placeholder("x")
    shape: tuple[int, ...] = (total,)

    factors = [(left, total // left) for left in range(2, total) if total % left == 0]
    if not factors:
        factors = [(1, total)]
    equal = [pair for pair in factors if pair[0] == pair[1]]
    split = rng.choice(equal) if equal and rng.random() < 0.7 else rng.choice(factors)
    current = graph.call_function(torch.reshape, (current, split))
    shape = split

    if rng.random() < 0.4:
        axis = rng.randrange(len(shape))
        extent = shape[axis]
        candidates = [
            (left, extent // left) for left in range(2, extent) if extent % left == 0
        ]
        if candidates:
            first, second = rng.choice(candidates)
            shape = shape[:axis] + (first, second) + shape[axis + 1 :]
            current = graph.call_function(torch.reshape, (current, shape))

    for _ in range(rng.randint(1, 3)):
        if len(shape) >= 2 and rng.random() < 0.75:
            permutation = list(range(len(shape)))
            rng.shuffle(permutation)
            current = graph.call_function(torch.permute, (current, tuple(permutation)))
            shape = tuple(shape[axis] for axis in permutation)
        else:
            flat = 1
            for dim in shape:
                flat *= dim
            current = graph.call_function(torch.reshape, (current, (flat,)))
            shape = (flat,)
            if rng.random() < 0.6 and flat >= 2:
                first = rng.choice([dim for dim in range(2, flat + 1) if flat % dim == 0])
                shape = (first, flat // first)
                current = graph.call_function(torch.reshape, (current, shape))

    current = graph.call_function(operator.mul, (current, 1.0))
    current = graph.call_function(operator.add, (current, 0.0))
    graph.output(current)
    return fx.GraphModule(nn.Module(), graph), torch.arange(float(total))


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("seed", range(24))
def test_seeded_split_permute_fuzz_matches_the_reference(
    monkeypatch: pytest.MonkeyPatch, engine: str, seed: int
) -> None:
    """Seeded split/permute chains must stay at zero divergences."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    gm, sample = _seeded_split_permute_case(seed)
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events, (engine, seed)
    with torch.no_grad():
        output = gm(sample)
    assert output.shape == reference.shape, (engine, seed)
    assert torch.equal(output, reference), (engine, seed)


def _run_island(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    module: nn.Module,
    sample: torch.Tensor,
) -> fx.GraphModule:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    gm = torch.fx.symbolic_trace(module.eval())
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events, engine
    with torch.no_grad():
        output = gm(sample)
    assert output.shape == reference.shape, engine
    assert torch.equal(output, reference), engine
    return gm


class _UnsqueezeIsland(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1) * 1.0 + 0.0


class _UnflattenIsland(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(0, (2, 3)) * 1.0 + 0.0


class _LayoutPermuteStepIsland(nn.Module):
    """A split + permute + flatten chain whose canonical map needs 2 steps.

    The raw chain has three layout ops, so the canonical ``layout`` node with a
    ``reshape`` then ``permute`` materialisation is strictly cheaper and the
    emitter must realise both steps.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.unflatten(0, (2, 2, 2))
        p = s.permute(3, 0, 1, 2)
        return p.flatten(2, 3) * 1.0 + 0.0


@pytest.mark.parametrize("engine", _engines())
def test_emission_realises_unsqueeze(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    gm = _run_island(monkeypatch, engine, _UnsqueezeIsland(), torch.arange(6.0).reshape(2, 3))
    targets = {
        node.target for node in gm.graph.nodes if node.op == "call_function"
    }
    assert torch.unsqueeze in targets


@pytest.mark.parametrize("engine", _engines())
def test_emission_realises_unflatten(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    gm = _run_island(monkeypatch, engine, _UnflattenIsland(), torch.arange(6.0))
    targets = {
        node.target for node in gm.graph.nodes if node.op == "call_function"
    }
    assert torch.unflatten in targets


@pytest.mark.parametrize("engine", _engines())
def test_emission_realises_a_layout_permute_step(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    gm = _run_island(
        monkeypatch, engine, _LayoutPermuteStepIsland(), torch.arange(24.0).reshape(8, 3)
    )
    nodes = [
        (node.target, node.args)
        for node in gm.graph.nodes
        if node.op == "call_function"
    ]
    shapes = [args[1] for target, args in nodes if target is torch.reshape]
    permutations = [args[1] for target, args in nodes if target is torch.permute]
    assert (2, 4, 3) in shapes
    assert (2, 0, 1) in permutations
    assert not any(target is torch.unflatten for target, _ in nodes)


class _MetadataLayoutOps(nn.Module):
    """Layout/activation spellings whose symbolic metadata branches need tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.unsqueeze(x, -1)
        b = torch.unsqueeze(a, 9)  # out of range: shape unchanged
        c = b.squeeze((0,))
        d = c.squeeze(-1)  # unit dimension: removed
        e = c.squeeze()  # every unit dimension: removed
        f = e.squeeze(9)  # out of range: shape unchanged
        g = d.unflatten(0, (-1, 3))
        h = f.unflatten(9, (2,))  # out of range: shape unchanged
        return torch.nn.functional.silu(torch.nn.functional.relu(h)).flatten(0, -1)


def test_layout_op_symbolic_metadata_branches() -> None:
    gm = torch.fx.symbolic_trace(_MetadataLayoutOps().eval())
    propagate_metadata(gm, None)
    tracked = {"unsqueeze", "squeeze", "unflatten", "relu", "flatten"}
    seen: dict[str, Any] = {}
    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method"):
            continue
        name = node.target if isinstance(node.target, str) else getattr(node.target, "__name__", "")
        if name in tracked:
            seen[name] = node.meta.get("markat_shape")
    assert set(seen) >= {"unsqueeze", "squeeze", "unflatten"}
    assert all(shape is not None for shape in seen.values())


# -- MKT-1383 slice 1: dynamic-shape layout rules ---------------------------


def test_dynamic_head_split_layout_census() -> None:
    """Canonical + pushdown layout rules fire on a dynamic head-split."""
    eg = EGraph()
    x = _leaf(eg, "x", ("B", "S", 768))
    u = eg.add(
        ENode("unflatten", (x,), (2, (12, 64))),
        ClassMeta(shape=("B", "S", 12, 64), dtype=torch.float32),
    )
    g = eg.add(ENode("gelu", (u,)), ClassMeta(shape=("B", "S", 12, 64), dtype=torch.float32))
    t = eg.add(
        ENode("transpose", (g,), (1, 2)),
        ClassMeta(shape=("B", 12, "S", 64), dtype=torch.float32),
    )
    t2 = eg.add(
        ENode("transpose", (t,), (1, 2)),
        ClassMeta(shape=("B", "S", 12, 64), dtype=torch.float32),
    )
    f = eg.add(
        ENode("flatten", (t2,), (2, 3)),
        ClassMeta(shape=("B", "S", 768), dtype=torch.float32),
    )
    triggered = _saturate(eg, _layout_rules())
    assert "layout_canonical_unflatten" in triggered
    assert "layout_canonical_transpose" in triggered
    assert "layout_canonical_flatten" in triggered
    assert "layout_pushdown_transpose_gelu" in triggered
    composed = class_layout(eg, f)
    assert composed is not None
    assert symbolic_shape(composed[1].shape) == symbolic_shape(("B", "S", 768))


def test_unprovable_symbolic_reshape_declines_composition() -> None:
    """An inexact ``-1`` inference declines loudly (no composition), never guesses."""
    eg = EGraph()
    x = _leaf(eg, "x", ("B", "S", 768))
    bad = eg.add(
        ENode("reshape", (x,), ((-1, 7),)),
        ClassMeta(shape=("B*S", 110), dtype=torch.float32),
    )
    triggered = _saturate(eg, _layout_rules())
    assert "layout_canonical_reshape" not in triggered
    composed = class_layout(eg, bad)
    assert composed is not None
    # The reshape class stays its own layout root: nothing was composed onto x.
    assert composed[0] == eg.find(bad)
    assert composed[1].is_identity()


class _DynamicHeadSplit(nn.Module):
    """Synthetic transformer head-split block with dynamic batch/sequence."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.unflatten(2, (12, 64)).transpose(1, 2)
        y = torch.nn.functional.gelu(y)
        return y.transpose(1, 2).flatten(2, 3)


@pytest.mark.parametrize("engine", _engines())
def test_dynamic_head_split_fires_and_matches_at_every_shape(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    from torch.export import Dim

    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(11)
    module = _DynamicHeadSplit().eval()
    gm = torch.fx.symbolic_trace(module)
    sample = torch.randn(2, 5, 768)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
        dynamic_shapes={
            "x": {0: Dim("B", min=1, max=8), 1: Dim("S", min=1, max=16)}
        },
    )
    assert events, engine
    assert "layout_" in events[0].rule_name, (engine, events[0].rule_name)
    transposes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_method" and node.target == "transpose"
    ]
    assert not transposes, engine
    for shape in [(2, 5, 768), (3, 7, 768), (1, 1, 768), (4, 16, 768)]:
        probe = torch.randn(shape)
        with torch.no_grad():
            reference = module(probe)
            output = gm(probe)
        assert output.shape == reference.shape, (engine, shape)
        assert torch.allclose(output, reference, atol=1e-6), (engine, shape)


def test_layout_steps_head_split_materialisation_pin() -> None:
    """Static materialisation of the straddled layout is unchanged."""
    moved = Layout.identity((2, 5, 768))
    assert moved is not None
    moved = moved.unflatten(2, (12, 64))
    assert moved is not None
    moved = moved.transpose(1, 2)
    assert moved is not None
    assert _layout_steps(moved) == [
        ("reshape", (2, 5, 12, 64)),
        ("permute", (0, 2, 1, 3)),
    ]
    assert torch.equal(_apply_layout_steps(moved), _layout_reference(moved))


def test_symbolic_layout_extraction_guard() -> None:
    """Slice 1: symbolic layout nodes compose but never extract (raw ops do)."""
    concrete = Layout.identity((2, 5, 768))
    assert concrete is not None
    concrete_moved = concrete.unflatten(2, (12, 64))
    assert concrete_moved is not None
    concrete_moved = concrete_moved.transpose(1, 2)
    assert concrete_moved is not None
    assert not _layout_has_symbolic_steps(concrete_moved)
    symbolic = Layout.identity(("B", "S", 768))
    assert symbolic is not None
    # The identity needs no materialisation step at all.
    assert not _layout_has_symbolic_steps(symbolic)
    split = symbolic.unflatten(2, (12, 64))
    assert split is not None and _layout_has_symbolic_steps(split)
    moved = split.transpose(1, 2)
    assert moved is not None and _layout_has_symbolic_steps(moved)
    # A pure symbolic permutation has no reshape step, so it stays concrete.
    permuted = symbolic.permute((2, 0, 1))
    assert permuted is not None and not _layout_has_symbolic_steps(permuted)


def test_gate_accepts_default_activation_kwargs_only() -> None:
    from markat.egraph.pass_runner import _is_algebraic_node

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    default = graph.call_function(torch.nn.functional.relu, (x,), {"inplace": False})
    inplace = graph.call_function(torch.nn.functional.relu, (x,), {"inplace": True})
    other = graph.call_function(torch.nn.functional.relu, (x,), {"approximate": "none"})
    assert _is_algebraic_node(default, {}) is True
    assert _is_algebraic_node(inplace, {}) is False
    assert _is_algebraic_node(other, {}) is False
