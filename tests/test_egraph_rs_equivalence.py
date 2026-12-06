"""Equivalence of the Rust-backed engine and the pure-Python reference.

Every scenario is built twice from identical operations and then saturated in
lockstep. After each saturation iteration the equivalence-class partition is
mapped through a canonical signature (colour refinement of the class graph, so
raw e-node and e-class identifiers are irrelevant) and compared. The triggered
rule sequence is compared too, because it encodes the order in which rewrites
enqueued merges.

The tests run with the compiled extension when it is importable and always run
against the reference engine; the wheels CI job installs the extension and
executes the same file with both engines active.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.pass_runner import run_egraph_simplification
from markat.egraph.core import ClassMeta, EGraph, ENode, PatOp, PatVar, RewriteRule
from markat.egraph.rules import build_standard_rules

RuleBuilder = Callable[[EGraph | Any], None]

RULES = {rule.name: rule for rule in build_standard_rules()}
ENGINE_NAMES = ["python"] + (["rust"] if _rs_bridge.rust_extension_available() else [])


def _engine(name: str) -> EGraph | Any:
    if name == "rust":
        return _rs_bridge.EGraphEngine()
    return EGraph()


def _leaf(eg: Any, name: str, shape: tuple[int, ...] | None, const: bool = False) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
    )


def _scalar(eg: Any, value: float) -> int:
    return eg.add(
        ENode("scalar", (), (value,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=value),
    )


def _partition_signature(engine: Any) -> tuple[Any, ...]:
    """Canonical, identifier-free description of the current e-class partition.

    One round of colour refinement is enough for these finite expression graphs:
    after refinement, two partitions compare equal exactly when their e-class
    membership is isomorphic under arbitrary e-node and e-class renaming.
    """
    roots = [cid for cid in engine.classes if engine.find(cid) == cid]
    nodes_by: dict[int, list[tuple[str, str, tuple[int, ...]]]] = {}
    for cid in roots:
        nodes_by[cid] = sorted(
            (node.op, repr(node.attrs), tuple(engine.find(arg) for arg in node.args))
            for node in engine.classes[cid].nodes
        )
    colors = {cid: 0 for cid in roots}
    for _ in range(len(roots) + 2):
        keys: dict[int, Any] = {}
        for cid in roots:
            keys[cid] = (
                colors[cid],
                tuple(
                    sorted(
                        (op, attrs, tuple(colors[child] for child in children))
                        for op, attrs, children in nodes_by[cid]
                    )
                ),
            )
        ranks = {key: index for index, key in enumerate(sorted(set(keys.values()), key=repr))}
        refined = {cid: ranks[keys[cid]] for cid in roots}
        if refined == colors:
            break
        colors = refined
    return tuple(
        sorted(
            (
                colors[cid],
                tuple(
                    sorted(
                        (op, attrs, tuple(colors[child] for child in children))
                        for op, attrs, children in nodes_by[cid]
                    )
                ),
            )
            for cid in roots
        )
    )


def _python_step(engine: EGraph, rules: list[RewriteRule], node_limit: int) -> list[str] | None:
    if engine.num_nodes >= node_limit:
        return None
    pending: list[tuple[int, int, str]] = []
    for rule in rules:
        for cid, subst in engine.ematch(rule.lhs):
            new_cid = rule.apply_fn(engine, cid, subst)
            if new_cid is not None and engine.find(new_cid) != engine.find(cid):
                pending.append((cid, new_cid, rule.name))
                if engine.num_nodes + len(pending) >= node_limit:
                    break
        if engine.num_nodes + len(pending) >= node_limit:
            break
    if not pending:
        return None
    any_merged = False
    triggered: list[str] = []
    for class1, class2, rule_name in pending:
        if engine.find(class1) != engine.find(class2):
            engine.merge(class1, class2)
            any_merged = True
            if rule_name not in triggered:
                triggered.append(rule_name)
    engine.rebuild()
    return triggered if any_merged else None


def _step(engine: Any, rules: list[RewriteRule], node_limit: int) -> list[str] | None:
    if hasattr(engine, "saturate_step"):
        return engine.saturate_step(rules, node_limit)
    return _python_step(engine, rules, node_limit)


def _run_sequence(
    builder: RuleBuilder, rule_names: list[str], max_iterations: int, node_limit: int, name: str
) -> tuple[list[list[str] | None], list[tuple[Any, ...]]]:
    engine = _engine(name)
    builder(engine)
    rules = [RULES[rule_name] for rule_name in rule_names]
    triggered: list[list[str] | None] = []
    signatures: list[tuple[Any, ...]] = []
    for _ in range(max_iterations):
        step = _step(engine, rules, node_limit)
        triggered.append(step)
        signatures.append(_partition_signature(engine))
        if step is None:
            break
    return triggered, signatures


def _assert_equivalent(name: str, builder: RuleBuilder, rule_names: list[str], max_iterations: int = 3, node_limit: int = 2500) -> None:
    py_triggered, py_signatures = _run_sequence(builder, rule_names, max_iterations, node_limit, "python")
    rs_triggered, rs_signatures = _run_sequence(builder, rule_names, max_iterations, node_limit, name)
    assert rs_triggered == py_triggered, f"{name}: triggered rule sequence differs"
    assert rs_signatures == py_signatures, f"{name}: equivalence-class partition differs"

    py_full = _engine("python")
    builder(py_full)
    rs_full = _engine(name)
    builder(rs_full)

    def _saturate(engine: Any) -> list[str]:
        return engine.saturate(
            [RULES[rule_name] for rule_name in rule_names],
            max_iterations=max_iterations,
            node_limit=node_limit,
        )

    assert _saturate(rs_full) == _saturate(py_full)
    assert _partition_signature(rs_full) == _partition_signature(py_full)


SCENARIOS: list[tuple[str, RuleBuilder, list[str], int, int]] = []


def scenario(
    rule_names: list[str], max_iterations: int = 3, node_limit: int = 2500
) -> Callable[[RuleBuilder], RuleBuilder]:
    def register(builder: RuleBuilder) -> RuleBuilder:
        SCENARIOS.append((builder.__name__, builder, rule_names, max_iterations, node_limit))
        return builder

    return register


@scenario(["double_neg", "redundant_contiguous", "sub_zero", "add_zero_right"])
def identity_and_involution(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    n = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("neg", (n,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("contiguous", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    zero = _scalar(eg, 0.0)
    eg.add(ENode("sub", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_one_right", "mul_one_left", "div_one"])
def multiplicative_identities(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    one = _scalar(eg, 1.0)
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (one, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["sub_self"])
def sub_self_scalar(eg: Any) -> None:
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(), dtype=torch.float32, scalar_val=2.0),
    )
    eg.add(ENode("sub", (x, x)), ClassMeta(shape=(), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"])
def div_const_becomes_mul_reciprocal(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 2.0)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"])
def div_by_zero_is_rejected(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    zero = _scalar(eg, 0.0)
    eg.add(ENode("div", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def scalar_scale_absorption_into_matmul(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _leaf(eg, "w", (8, 16), const=True)
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def per_channel_scale_absorption_into_matmul(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    scale = _leaf(eg, "scale", (8,), const=True)
    weight = _leaf(eg, "w", (8, 16), const=True)
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def scale_absorption_rejects_bad_shapes(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    dynamic_weight = _leaf(eg, "w", (8, 16), const=False)
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, dynamic_weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    channel = _leaf(eg, "s", (7,), const=True)
    scaled2 = eg.add(ENode("mul", (x, channel)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled2, dynamic_weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def scalar_const_chain_folding(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 2.0)
    c2 = _scalar(eg, 3.0)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_assoc_rejects_non_broadcastable(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (4, 1), const=True)
    c2 = _leaf(eg, "c2", (3, 1), const=True)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    dynamic = _leaf(eg, "d", (4, 1), const=False)
    eg.add(ENode("mul", (inner, dynamic)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["matmul_assoc_right", "matmul_assoc_left"])
def matmul_associativity_both_directions(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16), const=True)
    z = _leaf(eg, "z", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    inner2 = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    eg.add(ENode("matmul", (x, inner2)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["matmul_assoc_right", "matmul_assoc_left"])
def matmul_associativity_rejects_unknown_shapes(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", None, const=True)
    z = _leaf(eg, "z", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    x2 = _leaf(eg, "x2", (4, 8))
    y2 = _leaf(eg, "y2", (8, 16), const=True)
    z2 = _leaf(eg, "z2", (18, 32), const=True)
    inner2 = eg.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner2, z2)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    # A known right-hand product is still rejected when the left operand's shape
    # is unknown; the reference rule requires all three shapes.
    x3 = _leaf(eg, "x3", None)
    y3 = _leaf(eg, "y3", (8, 16), const=True)
    z3 = _leaf(eg, "z3", (16, 32), const=True)
    inner3 = eg.add(ENode("matmul", (x3, y3)), ClassMeta(shape=None))
    eg.add(ENode("matmul", (inner3, z3)), ClassMeta(shape=None))


@scenario(["affine_matmul_collapse"])
def affine_matmul_collapse_propagates_bias(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    bias = _leaf(eg, "bias", (16,), const=True)
    b = _leaf(eg, "b", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["affine_matmul_collapse"])
def affine_collapse_rejects_bad_bias(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    bad_bias = _leaf(eg, "bias", (5,), const=True)
    b = _leaf(eg, "b", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bad_bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["matmul_branch_merge", "affine_branch_lora_merge", "double_affine_branch_merge", "add_const_assoc"])
def branch_merges(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    b = _leaf(eg, "b", (8, 16), const=True)
    bias = _leaf(eg, "bias", (16,), const=True)
    mm1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (mm1, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    mm2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (affine, mm2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    mm3 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (mm3, mm2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["matmul_branch_merge"])
def branch_merge_rejects_shape_mismatch(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    b = _leaf(eg, "b", (8, 17), const=True)
    m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 17), dtype=torch.float32))
    eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["transpose_involution"])
def transpose_involution_positive_and_negative_dims(eg: Any) -> None:
    for dims in ((1, 2), (-1, -2)):
        x = _leaf(eg, f"x{dims[0]}", (2, 3, 4))
        inner = eg.add(
            ENode("transpose", (x,), dims), ClassMeta(shape=(2, 4, 3), dtype=torch.float32)
        )
        eg.add(
            ENode("transpose", (inner,), dims), ClassMeta(shape=(2, 3, 4), dtype=torch.float32)
        )


@scenario(["transpose_involution"])
def transpose_involution_skips_noise_nodes(eg: Any) -> None:
    base = _leaf(eg, "base", (2, 3, 4))
    inner = eg.add(ENode("transpose", (base,), (0, 1)), ClassMeta(shape=(3, 2, 4)))
    inner_noise = eg.add(ENode("add", (base, base)), ClassMeta(shape=(2, 3, 4)))
    eg.merge(inner, inner_noise)
    eg.rebuild()
    outer = eg.add(ENode("transpose", (inner,), (0, 2)), ClassMeta(shape=(4, 2, 3)))
    outer_noise = eg.add(ENode("add", (inner, base)), ClassMeta(shape=(3, 2, 4)))
    eg.merge(outer, outer_noise)
    eg.rebuild()


@scenario(["permute_composition"])
def permute_composition(eg: Any) -> None:
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("permute", (x,), ((1, 0, 2),)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.add(
        ENode("permute", (inner,), ((1, 2, 0),)), ClassMeta(shape=(2, 4, 3), dtype=torch.float32)
    )
    y = _leaf(eg, "y", (2, 3, 4))
    i1 = eg.add(ENode("permute", (y,), ((1, 0, 2),)), ClassMeta(shape=(3, 2, 4)))
    eg.add(ENode("permute", (i1,), ((1, 0, 2),)), ClassMeta(shape=(2, 3, 4)))


@scenario(["permute_composition"])
def permute_composition_rejects_mismatch(eg: Any) -> None:
    base = _leaf(eg, "base", (2, 3, 4))
    inner = eg.add(ENode("permute", (base,), ((1, 0),)), ClassMeta(shape=(3, 2, 4)))
    eg.add(ENode("permute", (inner,), ((2, 1, 0),)), ClassMeta(shape=(4, 2, 3)))


@scenario(["reshape_collapse", "reshape_identity"])
def reshape_collapse_and_identity(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("reshape", (x,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    eg.add(ENode("reshape", (inner,), ((32,),)), ClassMeta(shape=(32,)))
    y = _leaf(eg, "y", (4, 8))
    r1 = eg.add(ENode("reshape", (y,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    eg.add(ENode("reshape", (r1,), ((4, 8),)), ClassMeta(shape=(4, 8)))
    z = _leaf(eg, "z", (4, 8))
    eg.add(ENode("reshape", (z,), ((4, 8),)), ClassMeta(shape=(4, 8)))


@scenario(["reshape_collapse", "reshape_identity"])
def reshape_rules_reject_unknown_shapes(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    add = eg.add(ENode("add", (x, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("reshape", (add,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    y = _leaf(eg, "y", None)
    eg.add(ENode("reshape", (y,), ((4, 8),)), ClassMeta(shape=None))


@scenario(["transpose_matmul_duality"])
def transpose_matmul_duality(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32))
    x2 = _leaf(eg, "x2", (4, 8))
    add = eg.add(ENode("add", (x2, x2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("transpose", (add,), (0, 1)), ClassMeta(shape=(8, 4), dtype=torch.float32))


@scenario(["transpose_matmul_duality"])
def transpose_duality_rejects_non_matrix(eg: Any) -> None:
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(4, 2, 16), dtype=torch.float32))


@scenario(["add_const_assoc"])
def add_const_associativity(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (), const=True)
    c2 = _leaf(eg, "c2", (), const=True)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["double_neg"], max_iterations=0)
def zero_iterations(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("neg", (inner,)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"], node_limit=4)
def node_limit_stops_saturation(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 2.0)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["double_neg"], node_limit=1)
def one_node_budget_blocks_rewriting(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("neg", (inner,)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_zero_right", "mul_one_right", "matmul_assoc_right", "double_neg", "reshape_identity"])
def full_standard_rules_on_mixed_graph(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16), const=True)
    z = _leaf(eg, "z", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    zero = _scalar(eg, 0.0)
    one = _scalar(eg, 1.0)
    eg.add(ENode("add", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    n = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("neg", (n,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("reshape", (x,), ((4, 8),)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_zero_right", "mul_one_right", "div_one", "transpose_involution", "reshape_identity"])
def full_standard_rules_on_generated_terms(eg: Any) -> None:
    """Broad rewrite coverage on a graph with many independent rewritable terms."""
    for index in range(8):
        x = _leaf(eg, f"x{index}", (4, 8))
        zero = _scalar(eg, 0.0)
        one = _scalar(eg, 1.0)
        eg.add(ENode("add", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        t1 = eg.add(ENode("transpose", (x,), (0, 1)), ClassMeta(shape=(8, 4), dtype=torch.float32))
        eg.add(ENode("transpose", (t1,), (0, 1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        eg.add(ENode("reshape", (x,), ((4, 8),)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
def test_scenario_equivalence(engine_name: str) -> None:
    for name, builder, rule_names, max_iterations, node_limit in SCENARIOS:
        _assert_equivalent(name, builder, rule_names, max_iterations, node_limit)


def test_rebuild_merges_congruent_parents() -> None:
    """Merging two children makes their congruent parents one class."""
    for name in ENGINE_NAMES:
        eg = _engine(name)
        x = _leaf(eg, "x", (2, 2))
        y = _leaf(eg, "y", (2, 2))
        z = _leaf(eg, "z", (2, 2))
        left = eg.add(ENode("add", (x, z)), ClassMeta(shape=(2, 2)))
        right = eg.add(ENode("add", (y, z)), ClassMeta(shape=(2, 2)))
        assert eg.find(left) != eg.find(right)
        eg.merge(x, y)
        eg.rebuild()
        assert eg.find(left) == eg.find(right)


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
def test_rebuild_restores_constness(engine_name: str) -> None:
    eg = _engine(engine_name)
    x = _leaf(eg, "x", (2, 2))
    y = _leaf(eg, "y", (2, 2))
    add = eg.add(ENode("add", (x, y)), ClassMeta(shape=(2, 2), is_const=False))
    assert not eg.classes[eg.find(add)].meta.is_const
    cx = _leaf(eg, "cx", (2, 2), const=True)
    cy = _leaf(eg, "cy", (2, 2), const=True)
    eg.merge(x, cx)
    eg.merge(y, cy)
    eg.rebuild()
    assert eg.classes[eg.find(add)].meta.is_const is True


def test_generic_custom_rule_saturation_is_equivalent() -> None:
    """A non-standard rule uses the Python-driven path on both engines."""

    def _apply(graph: Any, cid: int, subst: dict[str, int]) -> int:
        return graph.add(ENode("mystery", ()), graph.classes[cid].meta)

    rule = RewriteRule("mystery_rule", PatOp("neg", (PatVar("x"),)), _apply)

    for name in ENGINE_NAMES:
        eg = _engine(name)
        x = _leaf(eg, "x", (4, 8))
        neg = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        assert eg.saturate([rule], max_iterations=3) == ["mystery_rule"]
        assert eg.find(neg) != eg.find(x)
        assert any(node.op == "mystery" for node in eg.classes[eg.find(neg)].nodes)


def test_extract_best_is_engine_equivalent() -> None:
    def _build(engine: Any) -> int:
        post_leaf = _leaf(engine, "post_leaf", (4,))
        cheap_typical = engine.add(
            ENode("cheap_typical", (post_leaf,)), ClassMeta(shape=(4,), dtype=torch.float32)
        )
        cheap_endpoint = engine.add(
            ENode("cheap_endpoint", (post_leaf,)), ClassMeta(shape=(4,), dtype=torch.float32)
        )
        return engine.merge(cheap_typical, cheap_endpoint)

    def cost(enode: ENode, graph: Any) -> float:
        return {"cheap_typical": 1.0, "cheap_endpoint": 10.0}.get(enode.op, 0.0)

    selections = {}
    for name in ENGINE_NAMES:
        eg = _engine(name)
        root = _build(eg)
        best = eg.extract_best(cost)
        selections[name] = (best[eg.find(root)][0], best[eg.find(root)][1].op)
    reference = selections["python"]
    for name, value in selections.items():
        assert value == reference, name


class _IntegrationModel(nn.Module):
    """Independent algebraic islands exercised through the FX pass runner."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        doubled = -(-x)
        scaled = doubled * 1.0
        weight = torch.ones(8, 8, dtype=x.dtype, device=x.device)
        return scaled + 0.0 + torch.matmul(x, weight) * 1.0


def _run_integration(monkeypatch: pytest.MonkeyPatch, engine_name: str):
    monkeypatch.setenv("MARKAT_EGRAPH", "python" if engine_name == "python" else "rust")
    torch.manual_seed(7)
    sample = torch.randn(4, 8)
    gm = fx.symbolic_trace(_IntegrationModel().eval())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    structure = [
        (node.op, getattr(node.target, "__name__", str(node.target)), len(node.args))
        for node in gm.graph.nodes
    ]
    summaries = [
        (event.rule_name, event.nodes_before, event.nodes_after) for event in events
    ]
    return structure, summaries, output


def test_end_to_end_pass_runner_is_engine_equivalent(monkeypatch: pytest.MonkeyPatch) -> None:
    results = {
        name: _run_integration(monkeypatch, name) for name in ENGINE_NAMES
    }
    reference_structure, reference_summaries, reference_output = results["python"]
    for name, (structure, summaries, output) in results.items():
        assert structure == reference_structure, name
        assert summaries == reference_summaries, name
        assert torch.allclose(output, reference_output, atol=1e-6), name


def test_environment_selects_python_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    assert type(_rs_bridge.make_egraph()) is EGraph


def test_default_selection_uses_extension_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    engine = _rs_bridge.make_egraph()
    if _rs_bridge.rust_extension_available():
        assert isinstance(engine, _rs_bridge.EGraphEngine)
    else:
        assert type(engine) is EGraph
