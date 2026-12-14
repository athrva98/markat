"""Equivalence of the Rust-backed engine and the pure-Python reference.

Every scenario is built twice from identical operations and then saturated in
lockstep. Two comparisons run after every saturation iteration:

* the **exact state** — class identifier, metadata, and the ordered e-node list
  of every live class. Both engines construct the graph from the same operation
  sequence, and the reference semantics fixes allocation, merge survivor choice,
  and e-node order, so the exact state must be bit-identical. This is strictly
  stronger than graph-isomorphism comparison and is the primary assertion.
* the **canonical signature** — metadata-aware colour refinement of the class
  graph. It is identifier-free, so it still detects divergence if an engine's
  identifiers ever differ while the partition is isomorphic. Metadata is part of
  every colour, because every rule guard and extraction reads shape, dtype,
  constness, and scalar value.

The triggered rule sequence is compared too, because it encodes the order in
which rewrites enqueued merges.

A seeded property test builds random well-formed tensor graphs — matmul chains,
same-shape elementwise ops, and scalar mul/div — at production saturation
defaults and compares both engines step by step. That closes the gap that pure
colour refinement leaves on symmetric hypergraphs, and it is the permanent form
of the fuzz that found the metadata-aliasing divergence.

The tests run with the compiled extension when it is importable and always run
against the reference engine. Setting ``MARKAT_REQUIRE_RS=1`` makes a missing
extension a hard failure rather than a silent reduction in coverage; the wheels
CI job sets it and executes this file against the built wheel.
"""

from __future__ import annotations

import random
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
ALL_RULE_NAMES = [rule.name for rule in build_standard_rules()]

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable: the "
        "Rust-engine parameterizations would silently degrade to the reference "
        "engine. Install the built wheel or unset MARKAT_REQUIRE_RS."
    )
ENGINE_NAMES = ["python"] + (["rust"] if HAVE_RS else [])

_PROD_ITERATIONS = 8
_PROD_NODE_LIMIT = 2500
RANDOM_SEEDS = 150


def _engine(name: str) -> EGraph | Any:
    if name == "rust":
        if not HAVE_RS:
            raise RuntimeError("the Rust engine was requested but is not installed")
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


def _typed_leaf(
    eg: Any,
    name: str,
    shape: tuple[int, ...] | None,
    dtype: Any,
    const: bool = False,
    scalar_val: float | None = None,
    const_bounds: tuple[float, float, bool] | None = None,
) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(
            shape=shape,
            dtype=dtype,
            is_const=const,
            scalar_val=scalar_val,
            const_bounds=const_bounds,
        ),
    )


def _dim_signature(dim: Any) -> Any:
    if isinstance(dim, int) and not isinstance(dim, bool):
        return ("int", dim)
    return ("sym", str(dim))


def _meta_signature(meta: ClassMeta) -> tuple[Any, ...]:
    """Canonical value of the class metadata every rule guard reads."""
    shape = None if meta.shape is None else tuple(_dim_signature(dim) for dim in meta.shape)
    scalar = None if meta.scalar_val is None else float(meta.scalar_val)
    bounds = meta.const_bounds
    return (
        shape,
        None if meta.dtype is None else str(meta.dtype),
        bool(meta.is_const),
        scalar,
        repr(bounds),
    )


def _node_descriptors(engine: Any, cid: int) -> tuple[tuple[Any, ...], ...]:
    """Distinct node descriptors of a class; duplicate stale spellings collapse."""
    return tuple(
        sorted(
            {
                (node.op, repr(node.attrs), tuple(engine.find(arg) for arg in node.args))
                for node in engine.classes[cid].nodes
            }
        )
    )


def _exact_state(engine: Any) -> tuple[Any, ...]:
    """Identifier-level state of the partition, including metadata and node order."""
    roots = sorted(cid for cid in engine.classes if engine.find(cid) == cid)
    return tuple(
        (
            cid,
            _meta_signature(engine.classes[cid].meta),
            tuple(
                (node.op, repr(node.attrs), tuple(engine.find(arg) for arg in node.args))
                for node in engine.classes[cid].nodes
            ),
            engine.slot_map(cid),
        )
        for cid in roots
    )


def _partition_signature(engine: Any) -> tuple[Any, ...]:
    """Canonical, identifier-free description of the partition, metadata included.

    Colours are refined from a metadata initial colour and a node-shape key, so
    shape, dtype, constness, and scalar value participate in every round. The
    result is compared as a multiset of coloured classes: equal signatures mean
    the partitions agree up to renaming of e-classes and e-nodes.
    """
    roots = sorted(cid for cid in engine.classes if engine.find(cid) == cid)
    metas = {cid: _meta_signature(engine.classes[cid].meta) for cid in roots}
    nodes_by = {cid: _node_descriptors(engine, cid) for cid in roots}
    colors: dict[int, Any] = {cid: metas[cid] for cid in roots}
    for _ in range(len(roots) + 2):
        keys = {
            cid: (
                metas[cid],
                tuple(
                    sorted(
                        (op, attrs, tuple(colors[child] for child in children))
                        for op, attrs, children in nodes_by[cid]
                    )
                ),
            )
            for cid in roots
        }
        ranks = {
            key: index for index, key in enumerate(sorted(set(keys.values()), key=repr))
        }
        refined = {cid: ranks[keys[cid]] for cid in roots}
        if refined == colors:
            break
        colors = refined
    return tuple(
        sorted(
            (
                colors[cid],
                metas[cid],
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
    builder: RuleBuilder,
    rule_names: list[str],
    max_iterations: int,
    node_limit: int,
    engine_name: str,
) -> tuple[list[list[str] | None], list[tuple[Any, ...]], list[tuple[Any, ...]], Any]:
    engine = _engine(engine_name)
    builder(engine)
    rules = [RULES[rule_name] for rule_name in rule_names]
    triggered: list[list[str] | None] = []
    states: list[tuple[Any, ...]] = []
    signatures: list[tuple[Any, ...]] = []
    for _ in range(max_iterations):
        step = _step(engine, rules, node_limit)
        triggered.append(step)
        states.append(_exact_state(engine))
        signatures.append(_partition_signature(engine))
        if step is None:
            break
    return triggered, states, signatures, engine


def _assert_equivalent(
    name: str,
    engine_name: str,
    builder: RuleBuilder,
    rule_names: list[str],
    max_iterations: int = 3,
    node_limit: int = 2500,
) -> None:
    # ``name`` is the scenario name (assertion messages only); ``engine_name``
    # selects the engine construction. These were conflated until MKT-1309
    # slice A fix round 1: the scenario name was passed to ``_engine``, which
    # returns the Rust engine only for the literal ``"rust"``, so every
    # scenario's "rs" run silently compared Python against Python. The
    # isinstance pins below fail loudly if that threading ever regresses.
    py_triggered, py_states, py_signatures, py_engine = _run_sequence(
        builder, rule_names, max_iterations, node_limit, "python"
    )
    rs_triggered, rs_states, rs_signatures, rs_engine = _run_sequence(
        builder, rule_names, max_iterations, node_limit, engine_name
    )
    assert isinstance(py_engine, EGraph), f"{name}: python run is not the reference engine"
    if engine_name == "rust":
        assert isinstance(rs_engine, _rs_bridge.EGraphEngine), (
            f"{name}: rs run did not construct the Rust engine"
        )
    assert rs_triggered == py_triggered, f"{name}: triggered rule sequence differs"
    for step, (py_state, rs_state) in enumerate(zip(py_states, rs_states)):
        assert rs_state == py_state, f"{name}: exact state differs after step {step}"
    assert rs_states == py_states, f"{name}: saturation ended at different steps"
    assert rs_signatures == py_signatures, f"{name}: equivalence-class partition differs"

    py_full = _engine("python")
    builder(py_full)
    rs_full = _engine(engine_name)
    if engine_name == "rust":
        assert isinstance(rs_full, _rs_bridge.EGraphEngine), (
            f"{name}: rs saturate run did not construct the Rust engine"
        )
    builder(rs_full)

    def _saturate(engine: Any) -> list[str]:
        return engine.saturate(
            [RULES[rule_name] for rule_name in rule_names],
            max_iterations=max_iterations,
            node_limit=node_limit,
        )

    assert _saturate(rs_full) == _saturate(py_full)
    assert _exact_state(rs_full) == _exact_state(py_full)
    assert _partition_signature(rs_full) == _partition_signature(py_full)


# -- seeded random well-formed tensor graphs ---------------------------------


def _random_script(seed: int) -> list[tuple[Any, ...]]:
    """Deterministic operation script for one random well-formed tensor graph.

    The script is built once and replayed on each engine, so both engines receive
    byte-identical operations. It mixes matmul chains over compatible extents,
    same-shape elementwise ops, and scalar ``mul``/``div`` (including a scalar-1
    ``div`` whose reciprocal class is also a rewrite candidate), plus the layout
    ops the standard rule set rewrites.
    """
    rng = random.Random(seed)
    ops: list[tuple[Any, ...]] = []
    pool: list[tuple[str, tuple[Any, ...]]] = []

    def add_leaf(kind: str, shape: tuple[Any, ...], const: bool = False) -> None:
        ops.append(("leaf", f"{kind}{len(ops)}", shape, const))
        pool.append((kind, shape))

    for shape in rng.sample([(4, 8), (8, 16), (16, 4), (2, 3, 8), (8, 8)], 3):
        add_leaf("t", shape)
    for _ in range(rng.randint(1, 2)):
        add_leaf("t", (rng.choice([4, 8, 16]),), const=True)
    for value in rng.sample([0.0, 1.0, 2.0, 3.0, 0.5], 2):
        ops.append(("scalar", value, ()))
        pool.append(("s", ()))

    for _ in range(rng.randint(18, 34)):
        choice = rng.random()
        tensors = [i for i, (kind, _) in enumerate(pool) if kind == "t"]
        scalars = [i for i, (kind, _) in enumerate(pool) if kind == "s"]
        if choice < 0.35 and tensors:
            candidates = []
            for a in tensors:
                sa = pool[a][1]
                for b in tensors:
                    sb = pool[b][1]
                    if len(sa) >= 2 and len(sb) >= 2 and sa[-1] == sb[-2]:
                        batch = sa[:-2] if len(sa) >= len(sb) else sb[:-2]
                        candidates.append((a, b, tuple(batch) + (sa[-2], sb[-1])))
            if candidates:
                a, b, shape = rng.choice(candidates)
                ops.append(("matmul", a, b, shape))
                pool.append(("t", shape))
                continue
        if choice < 0.65 and tensors:
            groups: dict[tuple[Any, ...], list[int]] = {}
            for index in tensors:
                groups.setdefault(pool[index][1], []).append(index)
            same_shape = [group for group in groups.values() if len(group) >= 2]
            if same_shape:
                group = rng.choice(same_shape)
                a, b = rng.sample(group, 2)
                op = rng.choice(["add", "mul"])
                ops.append((op, a, b, pool[a][1]))
                pool.append(("t", pool[a][1]))
                continue
        if choice < 0.8 and tensors and scalars:
            a = rng.choice(tensors)
            scalar = rng.choice(scalars)
            op = "div" if rng.random() < 0.5 and ops[scalar][1] != 0.0 else "mul"
            ops.append((op, a, scalar, pool[a][1]))
            pool.append(("t", pool[a][1]))
            continue
        if choice < 0.9 and tensors:
            a = rng.choice(tensors)
            shape = pool[a][1]
            if len(shape) >= 2:
                transposed = (shape[1], shape[0]) + tuple(shape[2:])
                ops.append(("transpose", a, (0, 1), transposed))
                pool.append(("t", transposed))
                continue
            ops.append(("neg", a, None, shape))
            pool.append(("t", shape))
            continue
        if tensors:
            a = rng.choice(tensors)
            shape = pool[a][1]
            total = 1
            for dim in shape:
                total *= dim
            target = rng.choice([(total,), (1, total), shape])
            ops.append(("reshape", a, (target,), target))
            pool.append(("t", target))

    # A deeper 4-D layout chain with interleaved activations: the MKT-202
    # workload that exercises every layout op the slot algebra models.
    add_leaf("t", (2, 3, 4, 5))
    index = len(pool) - 1
    shape = pool[index][1]
    for _ in range(rng.randint(6, 12)):
        rank = len(shape)
        kind = rng.choice(
            (
                "permute",
                "transpose",
                "flatten",
                "unsqueeze",
                "squeeze",
                "reshape",
                "relu",
                "gelu",
                "silu",
            )
        )
        if kind == "permute" and rank >= 1:
            permutation = list(range(rank))
            rng.shuffle(permutation)
            new_shape = tuple(shape[permutation[i]] for i in range(rank))
            ops.append(("permute", index, (tuple(permutation),), new_shape))
        elif kind == "transpose" and rank >= 1:
            dim0 = rng.randrange(rank)
            dim1 = rng.randrange(rank)
            new_shape = list(shape)
            new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
            ops.append(("transpose", index, (dim0, dim1), tuple(new_shape)))
        elif kind == "flatten":
            total = 1
            for dim in shape:
                total *= dim
            ops.append(("flatten", index, (0, -1), (total,)))
        elif kind == "unsqueeze":
            dim = rng.randrange(-rank - 1, rank + 1)
            position = dim if dim >= 0 else rank + 1 + dim
            new_shape = shape[:position] + (1,) + shape[position:]
            ops.append(("unsqueeze", index, (dim,), new_shape))
        elif kind == "squeeze":
            dim = rng.randrange(rank) if rank else 0
            if rank and shape[dim] == 1:
                new_shape = shape[:dim] + shape[dim + 1 :]
            else:
                new_shape = shape
            ops.append(("squeeze", index, (dim,), new_shape))
        elif kind == "reshape":
            total = 1
            for dim in shape:
                total *= dim
            divisors = [divisor for divisor in range(1, total + 1) if total % divisor == 0]
            first = rng.choice(divisors)
            target = (first, total // first)
            ops.append(("reshape", index, (target,), target))
        else:
            ops.append((kind, index, None, shape))
        index = len(pool)
        pool.append(("t", ops[-1][3]))

    # Split-then-permute chains: one root axis split into two (often equal)
    # extents and then reordered. Block identity, not extent, decides whether the
    # slot map composes, so these chains exercise the soundness barrier.
    split_total = rng.choice([4, 6, 8, 12, 16, 24, 36])
    add_leaf("t", (split_total,))
    index = len(pool) - 1
    shape = (split_total,)
    divisors = [dim for dim in range(2, split_total) if split_total % dim == 0]
    first = rng.choice(divisors) if divisors else 1
    target = (first, split_total // first)
    ops.append(("reshape", index, (target,), target))
    index = len(pool)
    pool.append(("t", target))
    shape = target
    for _ in range(rng.randint(1, 3)):
        if rng.random() < 0.7 and len(shape) >= 2:
            permutation = list(range(len(shape)))
            rng.shuffle(permutation)
            new_shape = tuple(shape[axis] for axis in permutation)
            ops.append(("permute", index, (tuple(permutation),), new_shape))
        else:
            flat = 1
            for dim in shape:
                flat *= dim
            new_shape = (flat,)
            ops.append(("flatten", index, (0, -1), new_shape))
        index = len(pool)
        pool.append(("t", new_shape))
        shape = new_shape

    # MKT-205 tail: the contraction/concat/slice/conv algebra. Shapes are
    # computed here from the script itself so both engines receive
    # byte-identical operations and every new rule has a live match.
    def add_tensor(tensor_shape: tuple[int, ...], const: bool = False) -> int:
        ops.append(("leaf", f"t{len(ops)}", tensor_shape, const))
        return len(ops) - 1

    def add_matmul(a: int, b: int, shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> int:
        out = shape_a[:-1] + (shape_b[-1],)
        ops.append(("matmul", a, b, out))
        return len(ops) - 1

    def add_cat(
        a: int, b: int, dim: int, shape_a: tuple[int, ...], shape_b: tuple[int, ...]
    ) -> int:
        axis = dim % len(shape_a)
        out = list(shape_a)
        out[axis] = shape_a[axis] + shape_b[axis]
        ops.append(("cat", a, b, (dim,), tuple(out)))
        return len(ops) - 1

    rows = rng.choice([2, 4, 8])
    k = rng.choice([4, 8, 16])
    shared = add_tensor((rows, k))
    n1, n2 = rng.choice([4, 8]), rng.choice([4, 8])
    left = add_matmul(shared, add_tensor((k, n1), const=True), (rows, k), (k, n1))
    right = add_matmul(shared, add_tensor((k, n2), const=True), (rows, k), (k, n2))
    add_cat(left, right, -1, (rows, n1), (rows, n2))  # matmul-concat fusion

    kx, ky, total = rng.choice([4, 8]), rng.choice([4, 8]), 8
    x = add_tensor((rows, kx))
    y = add_tensor((rows, ky))
    wx = add_tensor((kx, total), const=True)
    wy = add_tensor((ky, total), const=True)
    cx = add_cat(x, y, -1, (rows, kx), (rows, ky))
    cw = add_cat(wx, wy, 0, (kx, total), (ky, total))
    add_matmul(cx, cw, (rows, kx + ky), (kx + ky, total))  # concat-matmul fuse
    x2 = add_tensor((rows, kx))
    y2 = add_tensor((rows, ky))
    branch_a = add_matmul(x2, add_tensor((kx, total), const=True), (rows, kx), (kx, total))
    branch_b = add_matmul(y2, add_tensor((ky, total), const=True), (rows, ky), (ky, total))
    ops.append(("add", branch_a, branch_b, (rows, total)))  # concat-matmul split

    sliced_source = add_matmul(
        add_tensor((rows, 16)), add_tensor((16, 32), const=True), (rows, 16), (16, 32)
    )
    cut = rng.choice([4, 8, 16])
    ops.append(("slice", sliced_source, (1, 0, cut, 1), (rows, cut)))
    ops.append(("slice", sliced_source, (1, cut, 32, 0), (rows, 32 - cut)))

    cin, cout = 4, 6
    conv_x = add_tensor((2, cin, 2, 3))
    conv_w = add_tensor((cout, cin, 1, 1), const=True)
    ops.append(
        ("conv2d", conv_x, conv_w, None, (1, 1, 0, 0, 1, 1, 1), (2, cout, 2, 3))
    )
    conv_b = add_tensor((cout,), const=True)
    ops.append(
        ("conv2d", conv_x, conv_w, conv_b, (1, 1, 0, 0, 1, 1, 1), (2, cout, 2, 3))
    )
    return ops


def _build_from_script(engine: Any, ops: list[tuple[Any, ...]]) -> list[int]:
    ids: list[int] = []
    for op in ops:
        kind = op[0]
        if kind == "leaf":
            _, name, shape, const = op
            ids.append(
                engine.add(
                    ENode("leaf", (), (name,)),
                    ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
                )
            )
        elif kind == "scalar":
            _, value, shape = op
            ids.append(
                engine.add(
                    ENode("scalar", (), (value,)),
                    ClassMeta(shape=shape, dtype=torch.float32, is_const=True, scalar_val=value),
                )
            )
        elif kind == "matmul":
            _, a, b, shape = op
            left, right = ids[a], ids[b]
            is_const = (
                engine.classes[engine.find(left)].meta.is_const
                and engine.classes[engine.find(right)].meta.is_const
            )
            ids.append(
                engine.add(
                    ENode("matmul", (left, right)),
                    ClassMeta(shape=shape, dtype=torch.float32, is_const=is_const),
                )
            )
        elif kind in ("add", "mul", "div"):
            _, a, b, shape = op
            ids.append(
                engine.add(
                    ENode(kind, (ids[a], ids[b])),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "transpose":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("transpose", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "neg":
            _, a, _, shape = op
            ids.append(
                engine.add(
                    ENode("neg", (ids[a],)),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "reshape":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("reshape", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "permute":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("permute", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "flatten":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("flatten", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "unsqueeze":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("unsqueeze", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "squeeze":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("squeeze", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind in ("relu", "gelu", "silu"):
            _, a, _, shape = op
            ids.append(
                engine.add(
                    ENode(kind, (ids[a],)),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "cat":
            _, a, b, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("cat", (ids[a], ids[b]), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "slice":
            _, a, attrs, shape = op
            ids.append(
                engine.add(
                    ENode("slice", (ids[a],), attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        elif kind == "conv2d":
            _, a, b, bias, attrs, shape = op
            args = (ids[a], ids[b]) if bias is None else (ids[a], ids[b], ids[bias])
            ids.append(
                engine.add(
                    ENode("conv2d", args, attrs),
                    ClassMeta(shape=shape, dtype=torch.float32),
                )
            )
        else:  # pragma: no cover - the generator above only emits the listed ops
            raise AssertionError(f"unknown generated op: {kind}")
    return ids


def _run_random(engine: Any, ops: list[tuple[Any, ...]], steps: int) -> tuple[list[Any], list[Any]]:
    _build_from_script(engine, ops)
    rules = [RULES[name] for name in ALL_RULE_NAMES]
    triggered: list[Any] = []
    states: list[Any] = []
    for _ in range(steps):
        step = _step(engine, rules, _PROD_NODE_LIMIT)
        triggered.append(step)
        states.append(_exact_state(engine))
        if step is None:
            break
    return triggered, states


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


@scenario(["redundant_clone", "expand_identity", "layout_canonical_permute"])
def clone_expand_transparency(eg: Any) -> None:
    # MKT-1349: clone folds to its operand (the lift gate is what keeps
    # load-bearing clones out), identity expand folds, and a true-broadcast
    # expand (new leading extent) stays. The permute/clone/permute chain
    # then composes to the identity layout through the clone fold.
    x = _leaf(eg, "x", (2, 3, 4))
    p = eg.add(
        ENode("permute", (x,), ((0, 2, 1),)),
        ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
    )
    c = eg.add(
        ENode("clone", (p,), (0,)),
        ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
    )
    eg.add(
        ENode("permute", (c,), ((0, 2, 1),)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    eg.add(
        ENode("expand", (x,), ((2, 3, 4),)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    eg.add(
        ENode("expand", (x,), ((5, 2, 3, 4),)),
        ClassMeta(shape=(5, 2, 3, 4), dtype=torch.float32),
    )
    eg.add(
        ENode("expand", (x,), ((-1, 3, 4),)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )


@scenario(
    ["redundant_contiguous", "layout_canonical_transpose", "layout_canonical_permute"]
)
def select_congruence(eg: Any) -> None:
    # MKT-1353: the select e-node itself matches no rule, but both engines
    # hashcons it generically, so the contiguous fold below it and the
    # double-transpose layout composition above it land identically. The
    # permute pair around the select-rooted layout composes too.
    x = _leaf(eg, "x", (2, 3, 4))
    c = eg.add(
        ENode("contiguous", (x,)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    s = eg.add(
        ENode("select", (c,), (1, 2)),
        ClassMeta(shape=(2, 4), dtype=torch.float32),
    )
    t = eg.add(
        ENode("transpose", (s,), (0, 1)),
        ClassMeta(shape=(4, 2), dtype=torch.float32),
    )
    eg.add(
        ENode("transpose", (t,), (0, 1)),
        ClassMeta(shape=(2, 4), dtype=torch.float32),
    )
    p = eg.add(
        ENode("permute", (s,), ((1, 0),)),
        ClassMeta(shape=(4, 2), dtype=torch.float32),
    )
    eg.add(
        ENode("permute", (p,), ((1, 0),)),
        ClassMeta(shape=(2, 4), dtype=torch.float32),
    )


@scenario(["mul_one_right", "mul_one_left", "div_one"])
def multiplicative_identities(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    one = _scalar(eg, 1.0)
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (one, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(
    [
        "add_zero_right",
        "add_zero_left",
        "sub_zero",
        "mul_one_right",
        "mul_one_left",
        "div_one",
    ]
)
def identity_rules_refuse_dtype_promotion(eg: Any) -> None:
    # MKT-1302: int32 tensor + float32 constant promotes every identity
    # result to float32, so none of the identity rules may elide the op.
    x = _typed_leaf(eg, "x", (4, 8), torch.int32)
    zero = _typed_leaf(
        eg, "zero", (), torch.float32, const=True, scalar_val=0.0
    )
    one = _typed_leaf(eg, "one", (), torch.float32, const=True, scalar_val=1.0)
    eg.add(ENode("add", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (zero, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("sub", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (one, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(
    [
        "add_zero_right",
        "add_zero_left",
        "sub_zero",
        "mul_one_right",
        "mul_one_left",
        "div_one",
    ]
)
def identity_rules_fire_when_result_dtype_matches_tensor(eg: Any) -> None:
    # The constants keep the float32 stamp the lifter gives Python scalars;
    # the propagated result dtype equals the tensor dtype (int32 + Python
    # int, float64 + Python float), so the folds are dtype-preserving.
    zero = _typed_leaf(
        eg, "zero", (), torch.float32, const=True, scalar_val=0.0
    )
    one = _typed_leaf(eg, "one", (), torch.float32, const=True, scalar_val=1.0)
    xi = _typed_leaf(eg, "xi", (4, 8), torch.int32)
    eg.add(ENode("add", (xi, zero)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    eg.add(ENode("add", (zero, xi)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    eg.add(ENode("sub", (xi, zero)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    eg.add(ENode("mul", (xi, one)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    eg.add(ENode("mul", (one, xi)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    xf = _typed_leaf(eg, "xf", (4, 8), torch.float32)
    eg.add(ENode("add", (xf, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (xf, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (xf, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    xd = _typed_leaf(eg, "xd", (4, 8), torch.float64)
    eg.add(ENode("add", (xd, zero)), ClassMeta(shape=(4, 8), dtype=torch.float64))
    eg.add(ENode("div", (xd, one)), ClassMeta(shape=(4, 8), dtype=torch.float64))


@scenario(
    [
        "add_zero_right",
        "add_zero_left",
        "sub_zero",
        "mul_one_right",
        "mul_one_left",
        "div_one",
    ]
)
def identity_rules_refuse_unknown_dtypes(eg: Any) -> None:
    # Missing/empty dtype on either side refuses in both engines.
    zero = _typed_leaf(
        eg, "zero", (), torch.float32, const=True, scalar_val=0.0
    )
    one = _typed_leaf(eg, "one", (), torch.float32, const=True, scalar_val=1.0)
    x_none = _typed_leaf(eg, "x_none", (4, 8), "")
    eg.add(ENode("add", (x_none, zero)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("add", (zero, x_none)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("sub", (x_none, zero)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("mul", (x_none, one)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("mul", (one, x_none)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("div", (x_none, one)), ClassMeta(shape=(4, 8), dtype=""))
    x_int = _typed_leaf(eg, "x_int", (4, 8), torch.int32)
    eg.add(ENode("add", (x_int, zero)), ClassMeta(shape=(4, 8), dtype=""))
    x_float = _typed_leaf(eg, "x_float", (4, 8), torch.float32)
    eg.add(
        ENode("mul", (x_float, one)),
        ClassMeta(shape=(4, 8), dtype=""),
    )
    x_empty = _typed_leaf(eg, "x_empty", (4, 8), "")
    eg.add(ENode("div", (x_empty, one)), ClassMeta(shape=(4, 8), dtype=""))


@scenario(["sub_self"])
def sub_self_dtype_guard(eg: Any) -> None:
    # sub_self folds only for floating scalars: the emitted Python float
    # 0.0 would promote an integral scalar downstream (MKT-1302 audit).
    xf = _typed_leaf(eg, "xf", (), torch.float32, scalar_val=2.0)
    eg.add(ENode("sub", (xf, xf)), ClassMeta(shape=(), dtype=torch.float32))
    xd = _typed_leaf(eg, "xd", (), torch.float64, scalar_val=2.0)
    eg.add(ENode("sub", (xd, xd)), ClassMeta(shape=(), dtype=torch.float64))
    xi = _typed_leaf(eg, "xi", (), torch.int32, scalar_val=2.0)
    eg.add(ENode("sub", (xi, xi)), ClassMeta(shape=(), dtype=torch.int32))
    xn = _typed_leaf(eg, "xn", (), "", scalar_val=2.0)
    eg.add(ENode("sub", (xn, xn)), ClassMeta(shape=(), dtype=""))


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


@scenario(["div_const_to_mul_recip"])
def div_const_refuses_subnormal_reciprocal_bfloat16(eg: Any) -> None:
    # MKT-1324: 1 / 3e38 is subnormal in bfloat16, so the rewrite refuses
    # in both engines (eager rel diff 0.51% at x = 1e20, pinned in the
    # Python unit tests).
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(eg, "c", (), torch.bfloat16, const=True, scalar_val=3e38)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.bfloat16))


@scenario(["div_const_to_mul_recip"])
def div_const_refuses_reciprocal_overflow_float16(eg: Any) -> None:
    # MKT-1324: 1 / 1e-6 overflows float16 (folded form is inf where
    # sequential division is finite), so the rewrite refuses.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(eg, "c", (), torch.float16, const=True, scalar_val=1e-6)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float16))


@scenario(["div_const_to_mul_recip"])
def div_const_refuses_subnormal_operand_bfloat16(eg: Any) -> None:
    # MKT-1324 operand side: 5e-39 is subnormal in bfloat16 even though
    # the reciprocal 2e38 is a normal bfloat16, so the rewrite refuses.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(eg, "c", (), torch.bfloat16, const=True, scalar_val=5e-39)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.bfloat16))


@scenario(["div_const_to_mul_recip"])
def div_const_fires_at_reciprocal_min_normal(eg: Any) -> None:
    # MKT-1324 boundary: 1 / 2^126 is exactly the float32 smallest
    # normal, so the rewrite still fires in both engines.
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 2.0**126)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"])
def div_const_tensor_constant_unknown_bounds_declines(eg: Any) -> None:
    # MKT-1331 (MKT-1309 item (4)): a tensor constant without element
    # bounds declines in both engines; no element can be ruled safe.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(eg, "c", (), torch.float32, const=True, scalar_val=None)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"])
def div_const_tensor_constant_safe_bounds_fire(eg: Any) -> None:
    # Safe element bounds (ordinary reciprocal) fire in both engines.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(
        eg, "c", (8,), torch.float32, const=True, const_bounds=(4.0, 4.0, False)
    )
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["div_const_to_mul_recip"])
def div_const_tensor_constant_refuses_subnormal_reciprocal(eg: Any) -> None:
    # bf16 elements at 3e38 reciprocate subnormal (measured 0.51% eager
    # divergence): both engines refuse the tensor fold.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(
        eg, "c", (8,), torch.bfloat16, const=True, const_bounds=(3e38, 3e38, False)
    )
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.bfloat16))


@scenario(["div_const_to_mul_recip"])
def div_const_tensor_constant_fires_at_reciprocal_min_normal(eg: Any) -> None:
    # Boundary: elements at 16384 reciprocate at exactly the float16
    # smallest normal, so the tensor fold still fires in both engines.
    x = _leaf(eg, "x", (4, 8))
    c = _typed_leaf(
        eg, "c", (8,), torch.float16, const=True, const_bounds=(16384.0, 16384.0, False)
    )
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float16))


@scenario(["div_const_to_mul_recip"])
def div_const_unknown_dtype_keeps_legacy_gate(eg: Any) -> None:
    # No dtype anywhere: only the legacy |c| > 1e-12 gate decides, in
    # both engines (an ordinary constant fires; a tiny one refuses).
    x = _typed_leaf(eg, "x", (4, 8), None)
    c = _typed_leaf(eg, "c", (), None, const=True, scalar_val=2.0)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8)))
    tiny = _typed_leaf(eg, "tiny", (), None, const=True, scalar_val=1e-13)
    eg.add(ENode("div", (x, tiny)), ClassMeta(shape=(4, 8)))


@scenario(["absorb_scale_into_matmul"])
def scalar_scale_absorption_into_matmul(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def per_channel_scale_absorption_into_matmul(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    scale = _typed_leaf(
        eg, "scale", (8,), torch.float32, const=True, const_bounds=(2.0, 2.0, False)
    )
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def addmm_expansion_absorb_scale_into_matmul(eg: Any) -> None:
    # MKT-1348: an addmm(bias, mul(x, scale), w) node lifts to the canonical
    # add(matmul(mul(x, scale), w), bias) expansion; absorption fires on the
    # inner matmul in both engines, underneath the bias add.
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    bias = _typed_leaf(
        eg, "bias", (16,), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    mm = eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (mm, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def absorb_scale_refuses_overflowing_weight_product(eg: Any) -> None:
    # MKT-1331: scalar 1e20 times weight elements at 1e20 overflows float32
    # folded (measured finite-vs-inf eager): both engines refuse.
    x = _leaf(eg, "x", (4, 8))
    scale = _typed_leaf(eg, "scale", (), torch.float32, const=True, scalar_val=1e20)
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def absorb_scale_fires_at_max_finite_product(eg: Any) -> None:
    # Boundary: scale 2.0 times weight elements at half of float32 max is
    # exactly max finite folded, so absorption still fires in both engines.
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    half_max = 1.7014117331925683e38
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(half_max, half_max, False)
    )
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
def mul_const_assoc_refuses_overflowing_product(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 1e30)
    c2 = _scalar(eg, 1e30)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_assoc_refuses_underflowing_product_to_zero(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 1e-30)
    c2 = _scalar(eg, 1e-30)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_assoc_refuses_subnormal_product(eg: Any) -> None:
    # MKT-1309: 1e-22 * 1e-22 = 1e-44 is nonzero-subnormal in float32.
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 1e-22)
    c2 = _scalar(eg, 1e-22)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_assoc_fires_at_smallest_normal_product(eg: Any) -> None:
    # MKT-1309 boundary: 2^-63 * 2^-63 = 2^-126 is exactly the float32
    # smallest normal, so the fold still fires in both engines.
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 2.0**-63)
    c2 = _scalar(eg, 2.0**-63)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_assoc_refuses_subnormal_operand(eg: Any) -> None:
    # MKT-1309 operand-side: 1e-40 is subnormal in float32 even though the
    # folded product 1e-5 is a normal float32.
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 1e-40)
    c2 = _scalar(eg, 1e35)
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


@scenario(["matmul_assoc_right", "matmul_assoc_left"])
def batched_matmul_associativity_both_directions(eg: Any) -> None:
    # MKT-1352: equal batch prefixes on every operand fire in both directions.
    x = _leaf(eg, "bx", (2, 3, 4, 8))
    a = _leaf(eg, "ba", (2, 3, 8, 16), const=True)
    b = _leaf(eg, "bb", (2, 3, 16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, b)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))
    inner2 = eg.add(
        ENode("matmul", (a, b)), ClassMeta(shape=(2, 3, 8, 32), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (x, inner2)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))


@scenario(["matmul_assoc_right", "matmul_assoc_left"])
def batched_matmul_associativity_rejects(eg: Any) -> None:
    # Unequal (broadcastable) batch prefix on the middle operand.
    x = _leaf(eg, "rx", (2, 3, 4, 8))
    a = _leaf(eg, "ra", (1, 3, 8, 16), const=True)
    b = _leaf(eg, "rb", (2, 3, 16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, b)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))
    # Contraction mismatch on the second pair (left direction).
    x2 = _leaf(eg, "lx", (2, 3, 4, 8))
    a2 = _leaf(eg, "la", (2, 3, 8, 16), const=True)
    b2 = _leaf(eg, "lb", (2, 3, 15, 32), const=True)
    inner2 = eg.add(
        ENode("matmul", (a2, b2)), ClassMeta(shape=(2, 3, 8, 32), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (x2, inner2)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))
    # Symbolic extent is not concrete.
    x3 = _leaf(eg, "sx3", (2, 3, 4, 8))
    a3 = _leaf(eg, "sa3", ("B", 3, 8, 16), const=True)
    b3 = _leaf(eg, "sb3", (2, 3, 16, 32), const=True)
    inner3 = eg.add(
        ENode("matmul", (x3, a3)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (inner3, b3)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))
    # Result class shape is not the reassociated shape.
    x4 = _leaf(eg, "mx", (2, 3, 4, 8))
    a4 = _leaf(eg, "ma", (2, 3, 8, 16), const=True)
    b4 = _leaf(eg, "mb", (2, 3, 16, 32), const=True)
    inner4 = eg.add(
        ENode("matmul", (x4, a4)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (inner4, b4)), ClassMeta(shape=(2, 3, 4, 31), dtype=torch.float32))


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


@scenario(["matmul_assoc_right"])
def matmul_assoc_right_refuses_overflowing_const_intermediate(eg: Any) -> None:
    # MKT-1364: Y @ Z bound 16 * 1e40 crosses float32 max; both engines refuse.
    x = _leaf(eg, "x", (4, 8))
    y = _typed_leaf(
        eg, "y", (8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    z = _typed_leaf(
        eg, "z", (16, 32), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["matmul_assoc_right"])
def batched_matmul_assoc_right_refuses_overflowing_const_intermediate(eg: Any) -> None:
    x = _leaf(eg, "x", (2, 3, 4, 8))
    y = _typed_leaf(
        eg, "y", (2, 3, 8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    z = _typed_leaf(
        eg, "z", (2, 3, 16, 32), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    inner = eg.add(
        ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32))


@scenario(["matmul_assoc_right"])
def matmul_assoc_right_fires_at_max_finite_bound(eg: Any) -> None:
    # Boundary: Y @ Z bound 16 * 2.0 * (f32 max / 32) is exactly float32 max.
    x = _leaf(eg, "x", (4, 8))
    y = _typed_leaf(
        eg, "y", (8, 16), torch.float32, const=True, const_bounds=(2.0, 2.0, False)
    )
    z_max = 3.4028234663852886e38 / 32.0
    z = _typed_leaf(
        eg, "z", (16, 32), torch.float32, const=True, const_bounds=(z_max, z_max, False)
    )
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["matmul_assoc_left"])
def matmul_assoc_left_refuses_overflowing_const_intermediate(eg: Any) -> None:
    x = _typed_leaf(
        eg, "x", (4, 8), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    y = _typed_leaf(
        eg, "y", (8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    z = _leaf(eg, "z", (16, 32))
    inner = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    eg.add(ENode("matmul", (x, inner)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["affine_matmul_collapse"])
def affine_collapse_refuses_overflowing_weight_product(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _typed_leaf(
        eg, "a", (8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    b = _typed_leaf(
        eg, "b", (16, 32), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    bias = _typed_leaf(
        eg, "bias", (16,), torch.float32, const=True, const_bounds=(1.0, 1.0, False)
    )
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["affine_matmul_collapse"])
def affine_collapse_refuses_overflowing_bias_product(eg: Any) -> None:
    # Only b @ B overflows (A @ B bound is 16); the collapse still refuses.
    x = _leaf(eg, "x", (4, 8))
    a = _typed_leaf(
        eg, "a", (8, 16), torch.float32, const=True, const_bounds=(1e-20, 1e-20, False)
    )
    b = _typed_leaf(
        eg, "b", (16, 32), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    bias = _typed_leaf(
        eg, "bias", (16,), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))


@scenario(["matmul_branch_merge"])
def branch_merge_refuses_overflowing_weight_sum(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _typed_leaf(
        eg, "a", (8, 16), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    b = _typed_leaf(
        eg, "b", (8, 16), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["affine_branch_lora_merge", "double_affine_branch_merge"])
def affine_merges_refuse_overflowing_weight_sum(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _typed_leaf(
        eg, "a", (8, 16), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    b = _typed_leaf(
        eg, "b", (8, 16), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    bias = _typed_leaf(
        eg, "bias", (16,), torch.float32, const=True, const_bounds=(1.0, 1.0, False)
    )
    m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (m1, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (affine, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["double_affine_branch_merge"])
def double_affine_refuses_overflowing_bias_sum(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _typed_leaf(
        eg, "a", (8, 16), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    b = _typed_leaf(
        eg, "b", (8, 16), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    b1 = _typed_leaf(
        eg, "b1", (16,), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    b2 = _typed_leaf(
        eg, "b2", (16,), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    br1 = eg.add(ENode("add", (m1, b1)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    br2 = eg.add(ENode("add", (m2, b2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (br1, br2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["absorb_scale_into_matmul"])
def absorb_scale_declines_runtime_scale_with_bounded_weight(eg: Any) -> None:
    # MKT-1364 audit pin: a runtime scale can never be absorbed into a constant
    # weight (absorption requires both operands constant), in either engine.
    x = _leaf(eg, "x", (4, 8))
    scale = _leaf(eg, "scale", ())
    weight = _typed_leaf(
        eg, "w", (8, 16), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))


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


@scenario(["transpose_matmul_duality"])
def batched_transpose_matmul_duality(eg: Any) -> None:
    # MKT-1352: last-two-axes transpose of a batched matmul, both spellings.
    for tag, dims in (("n", (-2, -1)), ("p", (2, 3))):
        x = _leaf(eg, f"bx{tag}", (2, 3, 4, 8))
        y = _leaf(eg, f"by{tag}", (2, 3, 8, 16))
        mm = eg.add(
            ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
        )
        eg.add(
            ENode("transpose", (mm,), dims),
            ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
        )
    # Attention-style: permute K over batch/head dims, matmul, transpose scores.
    q = _leaf(eg, "aq", (2, 3, 5, 8))
    k = _leaf(eg, "ak", (2, 3, 5, 8))
    kp = eg.add(
        ENode("permute", (k,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 8, 5), dtype=torch.float32),
    )
    scores = eg.add(
        ENode("matmul", (q, kp)), ClassMeta(shape=(2, 3, 5, 5), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (scores,), (-2, -1)),
        ClassMeta(shape=(2, 3, 5, 5), dtype=torch.float32),
    )


@scenario(["transpose_matmul_duality"])
def batched_transpose_duality_rejects(eg: Any) -> None:
    # Wrong axes on a rank-4 result (batch dims swapped, not matrix dims).
    x = _leaf(eg, "wx", (2, 3, 4, 8))
    y = _leaf(eg, "wy", (2, 3, 8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(
        ENode("transpose", (mm,), (0, 1)),
        ClassMeta(shape=(3, 2, 4, 16), dtype=torch.float32),
    )
    # Unequal (broadcastable) batch prefix.
    x2 = _leaf(eg, "ux", (2, 3, 4, 8))
    y2 = _leaf(eg, "uy", (1, 3, 8, 16))
    mm2 = eg.add(
        ENode("matmul", (x2, y2)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (mm2,), (-2, -1)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    # Contraction axes disagree.
    x3 = _leaf(eg, "cx", (2, 3, 4, 8))
    y3 = _leaf(eg, "cy", (2, 3, 7, 16))
    mm3 = eg.add(
        ENode("matmul", (x3, y3)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (mm3,), (-2, -1)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    # Symbolic batch extent is not concrete.
    x4 = _leaf(eg, "sx4", ("B", 3, 4, 8))
    y4 = _leaf(eg, "sy4", ("B", 3, 8, 16))
    mm4 = eg.add(
        ENode("matmul", (x4, y4)), ClassMeta(shape=("B", 3, 4, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (mm4,), (-2, -1)),
        ClassMeta(shape=("B", 3, 16, 4), dtype=torch.float32),
    )
    # Result class does not carry the transposed shape.
    x5 = _leaf(eg, "rx5", (2, 3, 4, 8))
    y5 = _leaf(eg, "ry5", (2, 3, 8, 16))
    mm5 = eg.add(
        ENode("matmul", (x5, y5)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (mm5,), (-2, -1)),
        ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32),
    )


@scenario(["permute_matmul_duality"])
def permute_matmul_duality(eg: Any) -> None:
    # MKT-1377: the permute spelling of transpose-of-product pushdown.
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    bx = _leaf(eg, "bx", (2, 3, 4, 8))
    by = _leaf(eg, "by", (2, 3, 8, 16))
    bmm = eg.add(ENode("matmul", (bx, by)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (bmm,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    # A permute of a non-matmul class never fires.
    add = eg.add(ENode("add", (x, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(
        ENode("permute", (add,), ((1, 0),)), ClassMeta(shape=(8, 4), dtype=torch.float32)
    )


@scenario(["permute_matmul_duality"])
def permute_matmul_duality_rejects(eg: Any) -> None:
    # Batch axes swapped, not the last two matrix axes.
    x = _leaf(eg, "wx", (2, 3, 4, 8))
    y = _leaf(eg, "wy", (2, 3, 8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm,), ((0, 2, 1, 3),)),
        ClassMeta(shape=(2, 4, 3, 16), dtype=torch.float32),
    )
    # Negative permute dims are not the exact literal swap.
    x2 = _leaf(eg, "nx", (4, 8))
    y2 = _leaf(eg, "ny", (8, 16))
    mm2 = eg.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm2,), ((-1, -2),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    # Unequal (broadcastable) batch prefix.
    x3 = _leaf(eg, "ux", (2, 3, 4, 8))
    y3 = _leaf(eg, "uy", (1, 3, 8, 16))
    mm3 = eg.add(ENode("matmul", (x3, y3)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm3,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    # Symbolic batch extent is not concrete.
    x4 = _leaf(eg, "sx4", ("B", 4, 8))
    y4 = _leaf(eg, "sy4", ("B", 8, 16))
    mm4 = eg.add(
        ENode("matmul", (x4, y4)), ClassMeta(shape=("B", 4, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("permute", (mm4,), ((0, 2, 1),)),
        ClassMeta(shape=("B", 16, 4), dtype=torch.float32),
    )
    # Mixed operand dtypes are not proven.
    x5 = _leaf(eg, "mx5", (4, 8))
    y5 = _typed_leaf(eg, "my5", (8, 16), torch.float16)
    mm5 = eg.add(ENode("matmul", (x5, y5)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm5,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    # Unknown operand dtype is not proven.
    x6 = _typed_leaf(eg, "ux6", (4, 8), None)
    y6 = _leaf(eg, "uy6", (8, 16))
    mm6 = eg.add(ENode("matmul", (x6, y6)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(
        ENode("permute", (mm6,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )


@scenario(["matmul_transpose_assoc_right", "matmul_transpose_assoc_left"])
def matmul_transpose_assoc_both_directions(eg: Any) -> None:
    # Right: (X @ Y)^T @ Z -> Y^T @ (X^T @ Z)
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    z = _leaf(eg, "z", (4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    # Left: A @ (B @ C)^T -> (A @ C^T) @ B^T
    a = _leaf(eg, "a", (4, 32))
    b = _leaf(eg, "b", (8, 16))
    c = _leaf(eg, "c", (16, 32))
    inner2 = eg.add(ENode("matmul", (b, c)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    tr2 = eg.add(
        ENode("transpose", (inner2,), (0, 1)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (a, tr2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["matmul_transpose_assoc_right", "matmul_transpose_assoc_left"])
def batched_matmul_transpose_assoc_both_directions(eg: Any) -> None:
    x = _leaf(eg, "bx", (2, 3, 4, 8))
    y = _leaf(eg, "by", (2, 3, 8, 16))
    z = _leaf(eg, "bz", (2, 3, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (-2, -1)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(2, 3, 16, 32), dtype=torch.float32))
    a = _leaf(eg, "ba", (2, 3, 4, 32))
    b = _leaf(eg, "bb", (2, 3, 8, 16))
    c = _leaf(eg, "bc", (2, 3, 16, 32))
    inner2 = eg.add(ENode("matmul", (b, c)), ClassMeta(shape=(2, 3, 8, 32), dtype=torch.float32))
    tr2 = eg.add(
        ENode("transpose", (inner2,), (2, 3)),
        ClassMeta(shape=(2, 3, 32, 8), dtype=torch.float32),
    )
    eg.add(ENode("matmul", (a, tr2)), ClassMeta(shape=(2, 3, 4, 8), dtype=torch.float32))


@scenario(["matmul_permute_assoc_right", "matmul_permute_assoc_left"])
def matmul_permute_assoc_both_directions(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    z = _leaf(eg, "z", (4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    perm = eg.add(
        ENode("permute", (inner,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (perm, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    a = _leaf(eg, "a", (4, 32))
    b = _leaf(eg, "b", (8, 16))
    c = _leaf(eg, "c", (16, 32))
    inner2 = eg.add(ENode("matmul", (b, c)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    perm2 = eg.add(
        ENode("permute", (inner2,), ((1, 0),)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (a, perm2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    # Batched right with a two-axis batch prefix.
    bx = _leaf(eg, "bx", (2, 3, 4, 8))
    by = _leaf(eg, "by", (2, 3, 8, 16))
    bz = _leaf(eg, "bz", (2, 3, 4, 32))
    binner = eg.add(ENode("matmul", (bx, by)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    bperm = eg.add(
        ENode("permute", (binner,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    eg.add(ENode("matmul", (bperm, bz)), ClassMeta(shape=(2, 3, 16, 32), dtype=torch.float32))


@scenario(["matmul_transpose_assoc_right", "matmul_transpose_assoc_left"])
def matmul_transpose_assoc_rejects(eg: Any) -> None:
    # Transpose swaps batch/row axes (0,1) on a rank-3 product.
    x = _leaf(eg, "wx", (2, 4, 8))
    y = _leaf(eg, "wy", (2, 8, 16))
    z = _leaf(eg, "wz", (2, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(4, 2, 16), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(4, 2, 32), dtype=torch.float32))
    # Unequal batch prefix on Z.
    x2 = _leaf(eg, "ux2", (2, 4, 8))
    y2 = _leaf(eg, "uy2", (2, 8, 16))
    z2 = _leaf(eg, "uz2", (3, 4, 32))
    inner2 = eg.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    tr2 = eg.add(
        ENode("transpose", (inner2,), (1, 2)), ClassMeta(shape=(2, 16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr2, z2)), ClassMeta(shape=(2, 16, 32), dtype=torch.float32))
    # Outer contraction disagrees.
    x3 = _leaf(eg, "cx3", (4, 8))
    y3 = _leaf(eg, "cy3", (8, 16))
    z3 = _leaf(eg, "cz3", (9, 32))
    inner3 = eg.add(ENode("matmul", (x3, y3)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr3 = eg.add(
        ENode("transpose", (inner3,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr3, z3)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    # Symbolic batch extent is not concrete.
    x4 = _leaf(eg, "sx4", ("B", 4, 8))
    y4 = _leaf(eg, "sy4", ("B", 8, 16))
    z4 = _leaf(eg, "sz4", ("B", 4, 32))
    inner4 = eg.add(
        ENode("matmul", (x4, y4)), ClassMeta(shape=("B", 4, 16), dtype=torch.float32)
    )
    tr4 = eg.add(
        ENode("transpose", (inner4,), (1, 2)), ClassMeta(shape=("B", 16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr4, z4)), ClassMeta(shape=("B", 16, 32), dtype=torch.float32))
    # Result class does not carry the reassociated shape.
    x5 = _leaf(eg, "rx5", (4, 8))
    y5 = _leaf(eg, "ry5", (8, 16))
    z5 = _leaf(eg, "rz5", (4, 32))
    inner5 = eg.add(ENode("matmul", (x5, y5)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr5 = eg.add(
        ENode("transpose", (inner5,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr5, z5)), ClassMeta(shape=(16, 31), dtype=torch.float32))
    # Mixed operand dtype is not proven (left direction).
    a6 = _leaf(eg, "ma6", (4, 32))
    b6 = _leaf(eg, "mb6", (8, 16))
    c6 = _typed_leaf(eg, "mc6", (16, 32), torch.float16)
    inner6 = eg.add(ENode("matmul", (b6, c6)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    tr6 = eg.add(
        ENode("transpose", (inner6,), (0, 1)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (a6, tr6)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["matmul_transpose_assoc_right"])
def matmul_transpose_assoc_right_refuses_overflowing_intermediate(eg: Any) -> None:
    # MKT-1364 guard on the synthesized X^T @ Z intermediate: bound crosses f32 max.
    x = _typed_leaf(
        eg, "x", (4, 8), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    y = _leaf(eg, "y", (8, 16))
    z = _typed_leaf(
        eg, "z", (4, 32), torch.float32, const=True, const_bounds=(1e20, 1e20, False)
    )
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))


@scenario(["matmul_transpose_assoc_left"])
def matmul_transpose_assoc_left_refuses_subnormal_intermediate(eg: Any) -> None:
    # Whole X @ Z^T bound lies below the float32 smallest normal: refuse.
    x = _typed_leaf(
        eg, "x", (4, 32), torch.float32, const=True, const_bounds=(1e-20, 1e-20, False)
    )
    y = _leaf(eg, "y", (8, 16))
    z = _typed_leaf(
        eg, "z", (16, 32), torch.float32, const=True, const_bounds=(1e-20, 1e-20, False)
    )
    inner = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (x, tr)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["matmul_permute_assoc_right", "matmul_permute_assoc_left"])
def matmul_permute_assoc_rejects(eg: Any) -> None:
    # Permute swaps batch/head axes, not the last two matrix axes.
    x = _leaf(eg, "px", (2, 3, 4, 8))
    y = _leaf(eg, "py", (2, 3, 8, 16))
    z = _leaf(eg, "pz", (2, 3, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    perm = eg.add(
        ENode("permute", (inner,), ((0, 2, 1, 3),)),
        ClassMeta(shape=(2, 4, 3, 16), dtype=torch.float32),
    )
    eg.add(ENode("matmul", (perm, z)), ClassMeta(shape=(2, 4, 3, 32), dtype=torch.float32))


@scenario(["add_const_assoc"])
def add_const_associativity(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_leaf(eg, "c1", (), torch.float32, const=True, const_bounds=(1.0, 1.0, False))
    c2 = _typed_leaf(eg, "c2", (), torch.float32, const=True, const_bounds=(2.0, 2.0, False))
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_const_assoc"])
def add_const_tensor_refuses_overflowing_sum(eg: Any) -> None:
    # MKT-1331: tensor elements at 2e38 sum past float32 max folded
    # (measured finite-vs-inf eager): both engines refuse.
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_leaf(
        eg, "c1", (8,), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    c2 = _typed_leaf(
        eg, "c2", (8,), torch.float32, const=True, const_bounds=(2e38, 2e38, False)
    )
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_tensor_refuses_subnormal_product(eg: Any) -> None:
    # MKT-1331: tensor elements at 1e-22 multiply subnormal in float32
    # (measured 1.91% eager divergence): both engines refuse.
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_leaf(
        eg, "c1", (8,), torch.float32, const=True, const_bounds=(1e-22, 1e-22, False)
    )
    c2 = _typed_leaf(
        eg, "c2", (8,), torch.float32, const=True, const_bounds=(1e-22, 1e-22, False)
    )
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_const_assoc"])
def matmul_derived_const_add_fires_on_max_bound(eg: Any) -> None:
    # MKT-1331: a matmul-of-constants class carries a sound max bound
    # (K * max_a * max_b = 8.0 here) with the 0.0 min-nonzero sentinel;
    # the reshape view inherits the bounds and the add guard, which reads
    # only the max, still folds the bias add in both engines.
    a = _typed_leaf(
        eg, "a", (1, 32), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    w = _typed_leaf(
        eg, "w", (32, 8), torch.float32, const=True, const_bounds=(0.5, 0.25, False)
    )
    dyn = _leaf(eg, "dyn", (1, 8))
    xy = eg.add(
        ENode("matmul", (a, w)),
        ClassMeta(
            shape=(1, 8),
            dtype=torch.float32,
            is_const=True,
            const_bounds=(8.0, 0.0, True),
        ),
    )
    view = eg.add(
        ENode("reshape", (xy,), ((8,),)), ClassMeta(shape=(8,), dtype=torch.float32)
    )
    bias = _typed_leaf(
        eg, "bias", (8,), torch.float32, const=True, const_bounds=(0.25, 0.25, False)
    )
    inner = eg.add(ENode("add", (dyn, view)), ClassMeta(shape=(1, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(1, 8), dtype=torch.float32))


@scenario(["mul_const_assoc"])
def mul_const_tensor_fires_at_min_normal_product(eg: Any) -> None:
    # Boundary: 2^-63 elements multiply at exactly the float32 smallest
    # normal, so the tensor fold still fires in both engines.
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_leaf(
        eg, "c1", (8,), torch.float32, const=True, const_bounds=(2.0**-63, 2.0**-63, False)
    )
    c2 = _typed_leaf(
        eg, "c2", (8,), torch.float32, const=True, const_bounds=(2.0**-63, 2.0**-63, False)
    )
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_const_assoc"])
def add_const_assoc_refuses_overflowing_sum(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 2e38)
    c2 = _scalar(eg, 2e38)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_const_cancel", "sub_const_cancel"])
def const_cancel_integer_dtype(eg: Any) -> None:
    x = _typed_leaf(eg, "x", (4, 8), torch.int64)
    c = _scalar(eg, 3.0)
    inner = eg.add(ENode("add", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    eg.add(ENode("sub", (inner, c)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    x2 = _typed_leaf(eg, "x2", (4, 8), torch.int32)
    bias = _typed_leaf(eg, "bias", (8,), torch.int32, const=True)
    inner2 = eg.add(ENode("sub", (x2, bias)), ClassMeta(shape=(4, 8), dtype=torch.int32))
    eg.add(ENode("add", (inner2, bias)), ClassMeta(shape=(4, 8), dtype=torch.int32))


@scenario(["add_const_cancel", "sub_const_cancel"])
def const_cancel_float_refused(eg: Any) -> None:
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 3.0)
    inner = eg.add(ENode("add", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("sub", (inner, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    inner2 = eg.add(ENode("sub", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner2, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))


@scenario(["add_const_cancel", "sub_const_cancel"])
def const_cancel_mixed_width_rings_refused(eg: Any) -> None:
    # Round-1 blocking: inner ring != outer ring must refuse in both engines.
    # int8 inner / int64 outer with equal scalar constants 100.
    x = _typed_leaf(eg, "x", (4, 8), torch.int8)
    c1 = _typed_leaf(eg, "c1", (), torch.int8, const=True, scalar_val=100.0)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=100.0)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.int8))
    eg.add(ENode("sub", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    # Mirror order: int64 inner / int8 outer.
    x2 = _typed_leaf(eg, "x2", (4, 8), torch.int64)
    c3 = _typed_leaf(eg, "c3", (), torch.int64, const=True, scalar_val=100.0)
    c4 = _typed_leaf(eg, "c4", (), torch.int8, const=True, scalar_val=100.0)
    inner2 = eg.add(ENode("sub", (x2, c3)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    eg.add(ENode("add", (inner2, c4)), ClassMeta(shape=(4, 8), dtype=torch.int8))


@scenario(["add_const_cancel", "sub_const_cancel"])
def const_cancel_bool_and_empty_dtype_refused(eg: Any) -> None:
    x = _typed_leaf(eg, "xb", (4, 8), torch.bool)
    c = _scalar(eg, 1.0)
    inner = eg.add(ENode("add", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.bool))
    eg.add(ENode("sub", (inner, c)), ClassMeta(shape=(4, 8), dtype=torch.bool))
    x2 = _typed_leaf(eg, "xe", (4, 8), torch.int64)
    c2 = _scalar(eg, 3.0)
    inner2 = eg.add(ENode("add", (x2, c2)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    eg.add(ENode("sub", (inner2, c2)), ClassMeta(shape=(4, 8), dtype=""))
    x3 = _typed_leaf(eg, "xi", (4, 8), torch.int64)
    inner3 = eg.add(ENode("add", (x3, c2)), ClassMeta(shape=(4, 8), dtype=""))
    eg.add(ENode("sub", (inner3, c2)), ClassMeta(shape=(4, 8), dtype=torch.int64))


@scenario(["add_const_cancel", "sub_const_cancel"])
def const_cancel_rejects_mismatched_and_broadcast(eg: Any) -> None:
    x = _typed_leaf(eg, "x", (4, 8), torch.int64)
    c1 = _typed_leaf(eg, "c1", (), torch.int64, const=True, scalar_val=3.0)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=4.0)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    eg.add(ENode("sub", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    x2 = _typed_leaf(eg, "x2", (4, 1), torch.int64)
    bias = _typed_leaf(eg, "bias", (1, 8), torch.int64, const=True)
    inner2 = eg.add(ENode("add", (x2, bias)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    eg.add(ENode("sub", (inner2, bias)), ClassMeta(shape=(4, 8), dtype=torch.int64))


@scenario(["concat_matmul_fuse", "concat_matmul_split"])
def concat_matmul_directions(eg: Any) -> None:
    """Both spellings of the concat/matmul split exist as one equivalence class."""
    x = _leaf(eg, "cm_x", (4, 8))
    y = _leaf(eg, "cm_y", (4, 8))
    wx = _leaf(eg, "cm_wx", (8, 16), const=True)
    wy = _leaf(eg, "cm_wy", (8, 16), const=True)
    cat_x = eg.add(
        ENode("cat", (x, y), (1,)), ClassMeta(shape=(4, 16), dtype=torch.float32)
    )
    cat_w = eg.add(
        ENode("cat", (wx, wy), (0,)),
        ClassMeta(shape=(16, 16), dtype=torch.float32),
    )
    eg.add(
        ENode("matmul", (cat_x, cat_w)),
        ClassMeta(shape=(4, 16), dtype=torch.float32),
    )
    x2 = _leaf(eg, "cm_x2", (4, 8))
    y2 = _leaf(eg, "cm_y2", (4, 8))
    a2 = _leaf(eg, "cm_a2", (8, 16), const=True)
    b2 = _leaf(eg, "cm_b2", (8, 16), const=True)
    m1 = eg.add(
        ENode("matmul", (x2, a2)), ClassMeta(shape=(4, 16), dtype=torch.float32)
    )
    m2 = eg.add(
        ENode("matmul", (y2, b2)), ClassMeta(shape=(4, 16), dtype=torch.float32)
    )
    eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))


@scenario(["concat_matmul_fuse", "concat_matmul_split"])
def concat_matmul_guards(eg: Any) -> None:
    """Wrong axes, mismatched widths, and non-2-D weights are rejected."""
    x = _leaf(eg, "g_x", (4, 8))
    y = _leaf(eg, "g_y", (4, 8))
    wx = _leaf(eg, "g_wx", (8, 16), const=True)
    wy = _leaf(eg, "g_wy", (8, 17), const=True)
    cat_x = eg.add(
        ENode("cat", (x, y), (0,)), ClassMeta(shape=(8, 8), dtype=torch.float32)
    )
    cat_w = eg.add(
        ENode("cat", (wx, wy), (0,)), ClassMeta(shape=(16, 16), dtype=torch.float32)
    )
    eg.add(
        ENode("matmul", (cat_x, cat_w)),
        ClassMeta(shape=(8, 16), dtype=torch.float32),
    )
    x2 = _leaf(eg, "g_x2", (4, 8))
    y2 = _leaf(eg, "g_y2", (4, 8))
    a2 = _leaf(eg, "g_a2", (8, 16), const=True)
    b2 = _leaf(eg, "g_b2", (8, 17), const=True)
    m1 = eg.add(
        ENode("matmul", (x2, a2)), ClassMeta(shape=(4, 16), dtype=torch.float32)
    )
    m2 = eg.add(
        ENode("matmul", (y2, b2)), ClassMeta(shape=(4, 17), dtype=torch.float32)
    )
    eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    # Unknown shapes never fire: the split point is not provable.
    x3 = _leaf(eg, "g_x3", None)
    y3 = _leaf(eg, "g_y3", None)
    a3 = _leaf(eg, "g_a3", (8, 16), const=True)
    b3 = _leaf(eg, "g_b3", (8, 16), const=True)
    m3 = eg.add(ENode("matmul", (x3, a3)), ClassMeta(shape=None))
    m4 = eg.add(ENode("matmul", (y3, b3)), ClassMeta(shape=None))
    eg.add(ENode("add", (m3, m4)), ClassMeta(shape=None))


@scenario(["matmul_concat_fuse"])
def matmul_concat_horizontal_fusion(eg: Any) -> None:
    x = _leaf(eg, "mc_x", (4, 8))
    w1 = _leaf(eg, "mc_w1", (8, 16), const=True)
    w2 = _leaf(eg, "mc_w2", (8, 24), const=True)
    m1 = eg.add(
        ENode("matmul", (x, w1)), ClassMeta(shape=(4, 16), dtype=torch.float32)
    )
    m2 = eg.add(
        ENode("matmul", (x, w2)), ClassMeta(shape=(4, 24), dtype=torch.float32)
    )
    eg.add(
        ENode("cat", (m1, m2), (1,)),
        ClassMeta(shape=(4, 40), dtype=torch.float32),
    )
    # Wrong concat axis and mismatched contraction extents never fire.
    y = _leaf(eg, "mc_y", (4, 8))
    n1 = _leaf(eg, "mc_n1", (8, 5), const=True)
    n2 = _leaf(eg, "mc_n2", (9, 5), const=True)
    q1 = eg.add(ENode("matmul", (y, n1)), ClassMeta(shape=(4, 5), dtype=torch.float32))
    q2 = eg.add(ENode("matmul", (y, n2)), ClassMeta(shape=(4, 5), dtype=torch.float32))
    eg.add(ENode("cat", (q1, q2), (0,)), ClassMeta(shape=(8, 5), dtype=torch.float32))


@scenario(["slice_matmul"])
def slice_of_matmul_pruning(eg: Any) -> None:
    x = _leaf(eg, "sl_x", (4, 128))
    w = _leaf(eg, "sl_w", (128, 256), const=True)
    mm = eg.add(
        ENode("matmul", (x, w)), ClassMeta(shape=(4, 256), dtype=torch.float32)
    )
    eg.add(
        ENode("slice", (mm,), (1, 0, 32, 1)),
        ClassMeta(shape=(4, 32), dtype=torch.float32),
    )
    # A plain (non-prunable) slice never rewrites.
    x2 = _leaf(eg, "sl_x2", (4, 128))
    w2 = _leaf(eg, "sl_w2", (128, 256), const=True)
    mm2 = eg.add(
        ENode("matmul", (x2, w2)), ClassMeta(shape=(4, 256), dtype=torch.float32)
    )
    eg.add(
        ENode("slice", (mm2,), (1, 0, 32, 0)),
        ClassMeta(shape=(4, 32), dtype=torch.float32),
    )
    # Wrong axis, out-of-range bounds, and symbolic extents never fire.
    for name, shapes, attrs in (
        ("axis", ((4, 128), (128, 256)), (0, 0, 2, 1)),
        ("bounds", ((4, 128), (128, 256)), (1, 0, 300, 1)),
        ("empty", ((4, 128), (128, 256)), (1, 8, 8, 1)),
    ):
        xs = _leaf(eg, f"sl_{name}_x", shapes[0])
        ws = _leaf(eg, f"sl_{name}_w", shapes[1], const=True)
        mms = eg.add(
            ENode("matmul", (xs, ws)),
            ClassMeta(shape=(4, shapes[1][1]), dtype=torch.float32),
        )
        eg.add(ENode("slice", (mms,), attrs), ClassMeta(shape=(4, 1), dtype=torch.float32))
    x4 = _leaf(eg, "sl_sym_x", ("B", 128))
    w4 = _leaf(eg, "sl_sym_w", (128, 256), const=True)
    mm4 = eg.add(ENode("matmul", (x4, w4)), ClassMeta(shape=("B", 256), dtype=torch.float32))
    eg.add(
        ENode("slice", (mm4,), (1, 0, 32, 1)),
        ClassMeta(shape=("B", 32), dtype=torch.float32),
    )


@scenario(["conv2d_1x1_to_matmul", "conv2d_1x1_bias_to_matmul"])
def conv2d_1x1_equivalence(eg: Any) -> None:
    x = _leaf(eg, "cv_x", (2, 8, 5, 7))
    w = _leaf(eg, "cv_w", (16, 8, 1, 1), const=True)
    b = _leaf(eg, "cv_b", (16,), const=True)
    eg.add(
        ENode("conv2d", (x, w), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 16, 5, 7), dtype=torch.float32),
    )
    eg.add(
        ENode("conv2d", (x, w, b), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 16, 5, 7), dtype=torch.float32),
    )
    # A 3x3 kernel, a strided conv, and a grouped conv never fire.
    w3 = _leaf(eg, "cv_w3", (16, 8, 3, 3), const=True)
    eg.add(
        ENode("conv2d", (x, w3), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 16, 5, 7), dtype=torch.float32),
    )
    eg.add(
        ENode("conv2d", (x, w), (2, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 16, 3, 7), dtype=torch.float32),
    )
    eg.add(
        ENode("conv2d", (x, w), (1, 1, 0, 0, 1, 1, 2)),
        ClassMeta(shape=(2, 16, 5, 7), dtype=torch.float32),
    )
    # Wrong bias extent and unknown extents never fire.
    bad_bias = _leaf(eg, "cv_bad_b", (7,), const=True)
    eg.add(
        ENode("conv2d", (x, w, bad_bias), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 16, 5, 7), dtype=torch.float32),
    )
    x_sym = _leaf(eg, "cv_sym_x", ("N", 8, 5, 7))
    eg.add(
        ENode("conv2d", (x_sym, w), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=None),
    )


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


@scenario(
    [
        "layout_canonical_permute",
        "layout_canonical_transpose",
        "layout_canonical_reshape",
        "layout_canonical_flatten",
        "layout_canonical_unflatten",
        "layout_canonical_unsqueeze",
        "layout_canonical_squeeze",
        "permute_composition",
        "transpose_involution",
        "reshape_collapse",
        "reshape_identity",
    ]
)
def layout_slot_algebra_chain(eg: Any) -> None:
    x = _leaf(eg, "x", (2, 3, 4, 5))
    p1 = eg.add(
        ENode("permute", (x,), ((0, 2, 3, 1),)),
        ClassMeta(shape=(2, 4, 5, 3), dtype=torch.float32),
    )
    t = eg.add(
        ENode("transpose", (p1,), (1, 2)),
        ClassMeta(shape=(2, 5, 4, 3), dtype=torch.float32),
    )
    r = eg.add(
        ENode("reshape", (t,), ((2, 60),)),
        ClassMeta(shape=(2, 60), dtype=torch.float32),
    )
    f = eg.add(
        ENode("flatten", (r,), (0, 1)),
        ClassMeta(shape=(120,), dtype=torch.float32),
    )
    u = eg.add(
        ENode("unflatten", (f,), (0, (2, 5, 4, 3))),
        ClassMeta(shape=(2, 5, 4, 3), dtype=torch.float32),
    )
    s = eg.add(
        ENode("unsqueeze", (u,), (1,)),
        ClassMeta(shape=(2, 1, 5, 4, 3), dtype=torch.float32),
    )
    eg.add(
        ENode("squeeze", (s,), (1,)),
        ClassMeta(shape=(2, 5, 4, 3), dtype=torch.float32),
    )
    # A round-trip chain that composes back to the identity value.
    y = _leaf(eg, "y", (2, 3, 4))
    yp = eg.add(
        ENode("permute", (y,), ((2, 0, 1),)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    yt = eg.add(
        ENode("transpose", (yp,), (0, 2)),
        ClassMeta(shape=(3, 2, 4), dtype=torch.float32),
    )
    eg.add(
        ENode("permute", (yt,), ((1, 2, 0),)),
        ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
    )


@scenario(["layout_canonical_reshape", "layout_canonical_unflatten", "layout_canonical_flatten"])
def layout_slot_algebra_barriers(eg: Any) -> None:
    # A reshape boundary that cuts through two root axes is not representable and
    # both engines keep the raw e-node (no divergence, just no composition).
    y = _leaf(eg, "y", (4, 3))
    eg.add(
        ENode("reshape", (y,), ((3, 4),)),
        ClassMeta(shape=(3, 4), dtype=torch.float32),
    )
    # Symbolic extents are layout roots.
    z = _leaf(eg, "z", ("B", 3))
    eg.add(
        ENode("permute", (z,), ((1, 0),)),
        ClassMeta(shape=(3, "B"), dtype=torch.float32),
    )
    # A base axis split by a single-block reshape may not later be permuted apart.
    w = _leaf(eg, "w", (12,))
    split = eg.add(
        ENode("reshape", (w,), ((3, 4),)),
        ClassMeta(shape=(3, 4), dtype=torch.float32),
    )
    eg.add(
        ENode("permute", (split,), ((1, 0),)),
        ClassMeta(shape=(4, 3), dtype=torch.float32),
    )


@scenario(
    [
        "layout_pushdown_transpose_relu",
        "layout_pushdown_transpose_gelu",
        "layout_pushdown_transpose_silu",
        "layout_pushdown_transpose_neg",
        "layout_pushdown_permute_relu",
        "layout_pushdown_permute_gelu",
        "layout_pushdown_permute_silu",
        "layout_pushdown_permute_neg",
        "layout_canonical_transpose",
        "layout_canonical_permute",
        "transpose_involution",
        "layout_canonical_reshape",
    ]
)
def layout_pushdown_unary_activations(eg: Any) -> None:
    for index, activation in enumerate(("relu", "gelu", "silu", "neg")):
        x = _leaf(eg, f"x{index}", (2, 3, 4))
        p = eg.add(
            ENode("permute", (x,), ((2, 0, 1),)),
            ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
        )
        active = eg.add(
            ENode(activation, (p,)),
            ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
        )
        eg.add(
            ENode("transpose", (active,), (1, 2)),
            ClassMeta(shape=(4, 3, 2), dtype=torch.float32),
        )


@scenario(
    [
        "layout_pushdown_transpose_mul",
        "layout_pushdown_transpose_add",
        "layout_pushdown_permute_mul",
        "layout_pushdown_permute_add",
        "layout_canonical_permute",
        "layout_canonical_transpose",
    ]
)
def layout_pushdown_binary_activations(eg: Any) -> None:
    scalar = _scalar(eg, 2.0)
    for index, op in enumerate(("mul", "add")):
        x = _leaf(eg, f"x{index}", (2, 3, 4))
        p = eg.add(
            ENode("permute", (x,), ((2, 0, 1),)),
            ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
        )
        if index == 0:
            combined = eg.add(
                ENode(op, (p, scalar)),
                ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
            )
        else:
            # A broadcast constant along the last axis, right-aligned to (4, 2, 3).
            bias = _leaf(eg, "bias", (3,), const=True)
            combined = eg.add(
                ENode(op, (p, bias)),
                ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
            )
        eg.add(
            ENode("transpose", (combined,), (0, 2)),
            ClassMeta(shape=(3, 2, 4), dtype=torch.float32),
        )


def _outer_layout_node(layout_op: str, child: int) -> tuple[ENode, tuple[int, ...]]:
    if layout_op == "transpose":
        return ENode("transpose", (child,), (0, 2)), (4, 3, 2)
    if layout_op == "permute":
        return ENode("permute", (child,), ((2, 0, 1),)), (4, 2, 3)
    return ENode("reshape", (child,), ((6, 4),)), (6, 4)


@scenario(
    [
        f"layout_pushdown_{layout_op}_{ew_op}"
        for layout_op in ("transpose", "permute", "reshape")
        for ew_op in ("relu", "gelu", "silu", "neg", "mul", "add")
    ]
    + [
        "layout_canonical_transpose",
        "layout_canonical_permute",
        "layout_canonical_reshape",
    ]
)
def layout_pushdown_every_rule(eg: Any) -> None:
    """All 18 pushdown rules fire on identical islands in both engines."""
    for layout_rank, layout_op in enumerate(("transpose", "permute", "reshape")):
        for ew_rank, ew_op in enumerate(("relu", "gelu", "silu", "neg", "mul", "add")):
            x = _leaf(eg, f"x_{layout_rank}_{ew_rank}", (2, 3, 4))
            if ew_op in ("mul", "add"):
                inner_args = (x, _scalar(eg, 2.0))
            else:
                inner_args = (x,)
            combined = eg.add(
                ENode(ew_op, inner_args),
                ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
            )
            node, shape = _outer_layout_node(layout_op, combined)
            eg.add(node, ClassMeta(shape=shape, dtype=torch.float32))
    # A right-aligned broadcast constant exercises the adjusted-operand path in
    # both engines; reshape declines it because it has no permutation.
    for layout_rank, layout_op in enumerate(("transpose", "permute")):
        x = _leaf(eg, f"broadcast_x_{layout_rank}", (2, 3, 4))
        bias = _leaf(eg, f"broadcast_bias_{layout_rank}", (4,), const=True)
        combined = eg.add(
            ENode("mul", (x, bias)),
            ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
        )
        node, shape = _outer_layout_node(layout_op, combined)
        eg.add(node, ClassMeta(shape=shape, dtype=torch.float32))


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
def test_scenario_equivalence(engine_name: str) -> None:
    for name, builder, rule_names, max_iterations, node_limit in SCENARIOS:
        _assert_equivalent(name, engine_name, builder, rule_names, max_iterations, node_limit)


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


@pytest.mark.parametrize("seed", range(RANDOM_SEEDS))
def test_seeded_random_graph_equivalence(seed: int) -> None:
    """Seeded well-formed graphs must produce identical engines at production defaults."""
    ops = _random_script(seed)
    py_triggered, py_states = _run_random(EGraph(), ops, _PROD_ITERATIONS)

    # The reference must itself be deterministic: replaying the same script is
    # the same graph, which is what makes a divergence blameable on the engine.
    replay_triggered, replay_states = _run_random(EGraph(), ops, _PROD_ITERATIONS)
    assert replay_triggered == py_triggered, f"seed {seed}: reference is not deterministic"
    assert replay_states == py_states, f"seed {seed}: reference is not deterministic"

    if not HAVE_RS:
        return
    rs_triggered, rs_states = _run_random(_rs_bridge.EGraphEngine(), ops, _PROD_ITERATIONS)
    assert rs_triggered == py_triggered, f"seed {seed}: triggered sequence differs"
    assert rs_states == py_states, f"seed {seed}: exact state differs"


class _IntegrationModel(nn.Module):
    """Independent algebraic islands exercised through the FX pass runner."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        doubled = -(-x)
        scaled = doubled * 1.0
        weight = torch.ones(8, 8, dtype=x.dtype, device=x.device)
        return scaled + 0.0 + torch.matmul(x, weight) * 1.0


def _run_integration(monkeypatch: pytest.MonkeyPatch, engine_name: str):
    # Selecting the Python engine is only valid without MARKAT_REQUIRE_RS; the
    # two requests conflict by design (see make_egraph).
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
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


def _run_addmm_integration(
    monkeypatch: pytest.MonkeyPatch, engine_name: str
):
    # MKT-1348: the addmm lift lives in the pass runner, so both engines
    # receive the identical expanded e-graph; this runs the decomposed
    # spelling end to end on each engine and compares structure, rule
    # summaries, and values.
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python" if engine_name == "python" else "rust")
    torch.manual_seed(1348)
    root = nn.Module()
    root.register_buffer("w", torch.randn(16, 8))
    root.register_buffer("b", torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    scaled = graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0))
    wt = graph.call_function(
        torch.ops.aten.permute.default, (graph.get_attr("w"), (1, 0))
    )
    out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("b"), scaled, wt)
    )
    graph.output(out)
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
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
    structure = [
        (node.op, getattr(node.target, "__name__", str(node.target)), len(node.args))
        for node in gm.graph.nodes
    ]
    summaries = [
        (event.rule_name, event.nodes_before, event.nodes_after) for event in events
    ]
    return structure, summaries, reference, output


def test_addmm_pass_runner_is_engine_equivalent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = {
        name: _run_addmm_integration(monkeypatch, name) for name in ENGINE_NAMES
    }
    reference_structure, reference_summaries, reference_values, reference_output = (
        results["python"]
    )
    assert reference_summaries and "absorb_scale_into_matmul" in reference_summaries[0][0]
    assert torch.allclose(reference_output, reference_values, atol=1e-6)
    for name, (structure, summaries, _values, output) in results.items():
        assert structure == reference_structure, name
        assert summaries == reference_summaries, name
        assert torch.allclose(output, reference_output, atol=1e-6), name


class _IntConstCancelModel(nn.Module):
    """(x * two + three) - three over integers: the constant pair cancels.

    The constants are int64 buffers, not literals: the lifter materializes
    literal scalars as float32 classes, which would change the result dtype
    on emission independent of this rule.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("two", torch.tensor(2, dtype=torch.int64))
        self.register_buffer("three", torch.tensor(3, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.two + self.three - self.three


class _FloatConstCancelModel(nn.Module):
    """(x * 2 + 3) - 3 over floats: cancelling would change rounding."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 3.0 - 3.0


def _run_cancel_integration(
    monkeypatch: pytest.MonkeyPatch, engine_name: str, model: nn.Module, sample: torch.Tensor
):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python" if engine_name == "python" else "rust")
    gm = fx.symbolic_trace(model.eval())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    arith = [
        getattr(node.target, "__name__", str(node.target))
        for node in gm.graph.nodes
        if node.op in ("call_function", "call_method")
    ]
    return events, output, arith


def test_const_cancel_end_to_end_integer_both_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    # Values include int64 wrap-around range: (x * 2 + 3) - 3 == x * 2 holds
    # in Z/2^64 even where x * 2 overflows, so the output must be bit-equal.
    sample = torch.tensor(
        [[0, 1, -1, 2**62, -(2**62), 123456789, -987654321, 7]], dtype=torch.int64
    )
    model = _IntConstCancelModel()
    with torch.no_grad():
        reference = model(sample)
    for name in ENGINE_NAMES:
        events, output, arith = _run_cancel_integration(monkeypatch, name, model, sample)
        assert torch.equal(output, reference), name
        assert any("add_const_cancel" in event.rule_name for event in events), name
        assert "add" not in arith and "sub" not in arith, name
        assert arith.count("mul") == 1, name


def test_const_cancel_end_to_end_float_pair_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    # Adversarial float32 boundary: x = 2.5 + 2^-22 makes 2x = 5 + 2^-21, and
    # fl(fl(2x + 3) - 3) rounds the half-ulp tie at 8.0 down to 5.0 != 2x, so
    # a float cancellation would change the output bits. The pair must stay.
    sample = torch.tensor([[2.5 + 2.0**-22]], dtype=torch.float32)
    model = _FloatConstCancelModel()
    with torch.no_grad():
        reference = model(sample)
    assert reference.item() != (sample * 2.0).item()
    for name in ENGINE_NAMES:
        _, output, arith = _run_cancel_integration(monkeypatch, name, model, sample)
        assert torch.equal(output, reference), name
        assert arith.count("add") == 1, name
        assert arith.count("sub") == 1, name


class _DivOneModel(nn.Module):
    """``x / 1``: integer true division promotes to the default float."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / 1


class _MulOneFloatModel(nn.Module):
    """``x * 1.0``: a float literal promotes an integral tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1.0


class _AddZeroFloatModel(nn.Module):
    """``x + 0.0``: a float literal promotes an integral tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.0


# ---------------------------------------------------------------------------
# Signed-zero identity rules (MKT-1306)
# ---------------------------------------------------------------------------
#
# ``x + (+0.0)`` flips a -0.0 input to +0.0 while ``x + (-0.0)`` is exact;
# dually ``x - (+0.0)`` is exact and ``x - (-0.0)`` flips. ``x * 1`` and
# ``x / 1`` preserve the sign of zero. Both engines must encode the same
# sign logic: only the exact spelling fires.


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
@pytest.mark.parametrize(
    "rule_name,op,const_first,scalar_value,should_fire",
    [
        ("add_zero_right", "add", False, 0.0, False),
        ("add_zero_right", "add", False, -0.0, True),
        ("add_zero_left", "add", True, 0.0, False),
        ("add_zero_left", "add", True, -0.0, True),
        ("sub_zero", "sub", False, 0.0, True),
        ("sub_zero", "sub", False, -0.0, False),
        ("mul_one_right", "mul", False, 1.0, True),
        ("mul_one_left", "mul", True, 1.0, True),
        ("div_one", "div", False, 1.0, True),
    ],
)
def test_signed_zero_identity_rules_both_engines(
    engine_name, rule_name, op, const_first, scalar_value, should_fire
) -> None:
    eg = _engine(engine_name)
    x = _leaf(eg, "x", (4, 8))
    const = _scalar(eg, scalar_value)
    args = (const, x) if const_first else (x, const)
    node = eg.add(
        ENode(op, args), ClassMeta(shape=(4, 8), dtype=torch.float32)
    )

    triggered = eg.saturate([RULES[rule_name]], max_iterations=1)

    assert (rule_name in triggered) is should_fire, (engine_name, rule_name, scalar_value)
    assert (eg.find(node) == eg.find(x)) is should_fire, (
        engine_name,
        rule_name,
        scalar_value,
    )


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
def test_signed_zero_scalars_do_not_hashcons_together(engine_name) -> None:
    # -0.0 == 0.0 in Python and in Rust ``f64`` equality, so the scalar
    # e-nodes need sign-aware identity; otherwise the first zero added
    # decides the sign for both spellings and ``x + 0.0`` can be elided
    # through a ``-0.0`` scalar class.
    eg = _engine(engine_name)
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (4, 8))
    neg_zero = _scalar(eg, -0.0)
    pos_zero = _scalar(eg, 0.0)
    assert eg.find(neg_zero) != eg.find(pos_zero), engine_name
    add_pos = eg.add(
        ENode("add", (x, pos_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32)
    )
    add_neg = eg.add(
        ENode("add", (y, neg_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32)
    )

    triggered = eg.saturate([RULES["add_zero_right"]], max_iterations=1)

    assert "add_zero_right" in triggered, engine_name
    assert eg.find(add_neg) == eg.find(y), engine_name
    assert eg.find(add_pos) != eg.find(x), engine_name


@pytest.mark.parametrize("engine_name", ENGINE_NAMES)
@pytest.mark.parametrize(
    "rule_name,op",
    [
        ("add_zero_right", "add"),
        ("sub_zero", "sub"),
        ("mul_one_right", "mul"),
        ("div_one", "div"),
    ],
)
def test_signed_zero_identity_rules_refuse_complex(engine_name, rule_name, op) -> None:
    # torch complex arithmetic does not preserve component zero signs for
    # these constants, so the rules must not fire on complex classes. The
    # add/sub constants use the sign that would be exact for real floats.
    eg = _engine(engine_name)
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(4, 8), dtype=torch.complex64),
    )
    scalar_value = -0.0 if op == "add" else (0.0 if op == "sub" else 1.0)
    const = eg.add(
        ENode("scalar", (), (scalar_value,)),
        ClassMeta(shape=(), dtype=torch.complex64, is_const=True, scalar_val=scalar_value),
    )
    node = eg.add(
        ENode(op, (x, const)), ClassMeta(shape=(4, 8), dtype=torch.complex64)
    )

    triggered = eg.saturate([RULES[rule_name]], max_iterations=1)

    assert rule_name not in triggered, (engine_name, rule_name)
    assert eg.find(node) != eg.find(x), (engine_name, rule_name)


class _SignedZeroAddPosModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.0


def _run_identity_promotion_integration(
    monkeypatch: pytest.MonkeyPatch,
    engine_name: str,
    model: nn.Module,
    sample: torch.Tensor,
    *,
    example_inputs: tuple[Any, ...] | None,
    dynamic_shapes: Any = None,
) -> torch.Tensor:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python" if engine_name == "python" else "rust")
    gm = fx.symbolic_trace(model.eval())
    run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=example_inputs,
        dynamic_shapes=dynamic_shapes,
    )
    with torch.no_grad():
        return gm(sample)


def test_identity_promotion_no_example_inputs_both_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MKT-1302 round 2: with no example inputs the symbolic seeder must not
    # manufacture a float32 placeholder/result dtype that makes the
    # identity guard fire. The operations stay, so an int32 runtime input
    # still promotes to float32 exactly as torch does.
    sample = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    for model in (_DivOneModel(), _MulOneFloatModel(), _AddZeroFloatModel()):
        with torch.no_grad():
            reference = model(sample)
        assert reference.dtype == torch.float32
        for name in ENGINE_NAMES:
            output = _run_identity_promotion_integration(
                monkeypatch, name, model, sample, example_inputs=None
            )
            assert output.dtype == reference.dtype, (type(model).__name__, name)
            assert torch.equal(output, reference), (type(model).__name__, name)


def test_identity_promotion_dynamic_shapes_both_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The dynamic branch must not overwrite ShapeProp's promoted result
    # dtype with the first operand's dtype.
    from torch.export import Dim

    sample = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    model = _DivOneModel()
    with torch.no_grad():
        reference = model(sample)
    for name in ENGINE_NAMES:
        output = _run_identity_promotion_integration(
            monkeypatch,
            name,
            model,
            sample,
            example_inputs=(sample,),
            dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
        )
        assert output.dtype == reference.dtype, name
        assert torch.equal(output, reference), name


def test_identity_promotion_public_simplify_no_example(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Public simplify() runs the identities pass before the e-graph; with
    # example_inputs=None neither pass may elide ``x + 0.0`` on an
    # integral input.
    from markat.config import QuantizationConfig, SimplificationConfig
    from markat.simplifier import simplify

    sample = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    model = _AddZeroFloatModel()
    with torch.no_grad():
        reference = model(sample)
    for name in ENGINE_NAMES:
        monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
        monkeypatch.setenv(
            "MARKAT_EGRAPH", "python" if name == "python" else "rust"
        )
        simplified, _report = simplify(
            model.eval(),
            example_inputs=None,
            config=SimplificationConfig(
                quantization=QuantizationConfig(enabled=False)
            ),
        )
        with torch.no_grad():
            output = simplified(sample)
        assert output.dtype == reference.dtype, name
        assert torch.equal(output, reference), name
class _SignedZeroAddNegModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + -0.0


class _SignedZeroSubPosModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - 0.0


class _SignedZeroSubNegModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - -0.0


def _run_signed_zero_pass_runner(
    monkeypatch: pytest.MonkeyPatch, engine_name: str, model: nn.Module
):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python" if engine_name == "python" else "rust")
    sample = torch.tensor([-0.0, 0.0, 1.0, -1.0])
    gm = fx.symbolic_trace(model.eval())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    arith = [
        getattr(node.target, "__name__", str(node.target))
        for node in gm.graph.nodes
        if node.op in ("call_function", "call_method")
    ]
    return events, output, arith


@pytest.mark.parametrize(
    "model,op_name,kept",
    [
        (_SignedZeroAddPosModel(), "add", True),
        (_SignedZeroAddNegModel(), "add", False),
        (_SignedZeroSubPosModel(), "sub", False),
        (_SignedZeroSubNegModel(), "sub", True),
    ],
)
def test_pass_runner_signed_zero_both_engines(
    monkeypatch: pytest.MonkeyPatch, model, op_name, kept
) -> None:
    sample = torch.tensor([-0.0, 0.0, 1.0, -1.0])
    with torch.no_grad():
        reference = model(sample)
    for name in ENGINE_NAMES:
        _events, output, arith = _run_signed_zero_pass_runner(monkeypatch, name, model)
        assert torch.equal(output, reference), (name, op_name)
        assert torch.signbit(output).tolist() == torch.signbit(reference).tolist(), (
            name,
            op_name,
        )
        assert (op_name in arith) is kept, (name, op_name, arith)


class _SizeArgReshapeEquivModel(nn.Module):
    """MKT-1351: ``size()``-arg reshape chain ending in a Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(12, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.reshape(x.size(0), -1)
        b = a.view(a.size(0), a.size(1), 1)
        c = b.reshape(b.size(0), -1)
        d = torch.reshape(c, (c.size(0), -1))
        e = d.view((d.size(0), d.size(-1)))
        f = e.reshape(e.size(-2), e.size(-1))
        return self.lin(f)


def test_size_arg_reshape_lift_equivalent_both_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both engines lift the size()-arg reshapes from concrete metadata and
    collapse the chain to the same literal reshape; outputs are exact."""
    torch.manual_seed(1351)
    model = _SizeArgReshapeEquivModel().eval()
    sample = torch.randn(2, 3, 4)
    with torch.no_grad():
        reference = model(sample)
    emitted_shapes: dict[str, list[tuple[int, ...]]] = {}
    for name in ENGINE_NAMES:
        monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
        monkeypatch.setenv("MARKAT_EGRAPH", "python" if name == "python" else "rust")
        gm = fx.symbolic_trace(model)
        events = run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(sample,),
        )
        assert events, name
        assert "reshape_collapse" in events[0].rule_name, (name, events[0].rule_name)
        with torch.no_grad():
            output = gm(sample)
        assert torch.equal(output, reference), name
        assert not any(
            node.op == "call_method" and node.target == "size"
            for node in gm.graph.nodes
        ), name
        emitted_shapes[name] = sorted(
            tuple(node.args[1])
            for node in gm.graph.nodes
            if node.op == "call_function"
            and getattr(node.target, "__name__", "") == "reshape"
            and isinstance(node.args[1], tuple)
        )
    assert len({tuple(v) for v in emitted_shapes.values()}) == 1, emitted_shapes
    assert all(emitted_shapes[name] for name in ENGINE_NAMES), emitted_shapes


def test_environment_python_warns_and_selects_rust(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MARKAT_EGRAPH=python`` is deprecated: warn once, Rust still runs."""
    if not HAVE_RS:
        monkeypatch.setattr(_rs_bridge, "_rs", None)
        monkeypatch.setattr(_rs_bridge, "_python_engine_warned", True)
        monkeypatch.setenv("MARKAT_EGRAPH", "python")
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()
        return
    monkeypatch.setattr(_rs_bridge, "_python_engine_warned", False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    with pytest.warns(RuntimeWarning, match="MARKAT_EGRAPH=python is deprecated"):
        engine = _rs_bridge.make_egraph()
    assert isinstance(engine, _rs_bridge.EGraphEngine)


def test_environment_selects_rust_engine_or_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MARKAT_EGRAPH=rust`` is recognised and never degrades to Python."""
    monkeypatch.setenv("MARKAT_EGRAPH", "rust")
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    if HAVE_RS:
        assert isinstance(_rs_bridge.make_egraph(), _rs_bridge.EGraphEngine)
    else:
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()


def test_environment_rejects_unknown_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARKAT_EGRAPH", "torchscript")
    with pytest.raises(ValueError, match="not a supported engine"):
        _rs_bridge.make_egraph()


def test_require_rs_no_longer_affects_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MARKAT_REQUIRE_RS`` is harness-only now: selection is always Rust."""
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    monkeypatch.setenv("MARKAT_REQUIRE_RS", "1")
    assert _rs_bridge.require_rust_extension() is True
    assert _rs_bridge.rust_extension_available() is False
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.make_egraph()


def test_missing_extension_raises_instead_of_python_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the extension there is no Python fallback engine any more."""
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    monkeypatch.setattr(_rs_bridge, "_python_engine_warned", True)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.make_egraph()


def test_default_selection_is_rust_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    if _rs_bridge.rust_extension_available():
        assert isinstance(_rs_bridge.make_egraph(), _rs_bridge.EGraphEngine)
    else:
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()


def test_rust_names_path_matches_objects_path() -> None:
    """Real Rust engine: standard rule names saturate exactly like objects."""
    if not HAVE_RS:
        return
    by_name = _rs_bridge.EGraphEngine()
    by_object = _rs_bridge.EGraphEngine()
    for engine in (by_name, by_object):
        x = _leaf(engine, "x", (4,))
        zero = _scalar(engine, 0.0)
        inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("sub", (x, zero)), ClassMeta(shape=(4,), dtype=torch.float32))
    names = [name for name in _rs_bridge.standard_rule_names() if name in ("double_neg", "sub_zero")]
    triggered_by_name = by_name.saturate(names, max_iterations=3)
    triggered_by_object = by_object.saturate(
        [RULES[name] for name in names], max_iterations=3
    )
    assert triggered_by_name == triggered_by_object
    assert set(triggered_by_name) == {"double_neg", "sub_zero"}
    assert _partition_signature(by_name) == _partition_signature(by_object)


def test_rust_extension_rejects_unknown_class_ids() -> None:
    """Ids that were never allocated raise ``ValueError``, never a panic."""
    if not HAVE_RS:
        return
    graph = _rs_bridge._rs.RustEGraph()
    with pytest.raises(ValueError, match="unknown e-class id"):
        graph.find(5)
    with pytest.raises(ValueError, match="unknown e-class id"):
        graph.merge(0, 1)
    with pytest.raises(ValueError, match="unknown e-class id"):
        graph.class_meta(3)
    with pytest.raises(ValueError, match="unknown e-class id"):
        graph.class_nodes(3)
    with pytest.raises(ValueError, match="unknown e-class id"):
        graph.canonical(0)

    cid = graph.add("leaf", [], (), None, None, False, None)
    assert graph.find(cid) == cid
    assert graph.canonical(cid) == cid
    assert graph.saturate([], 8, 2500) == []
    assert graph.saturate_step([], 2500) is None


def test_seeded_fuzz_exercises_every_new_rule() -> None:
    """The generated tail must actually fire each MKT-205 rule on both engines.

    Without this, a regression in the generator or a rule guard could silently
    turn the seeded fuzz into a no-op for one of the new rules while both
    engines stay trivially equal.
    """
    new_rules = {
        "concat_matmul_fuse",
        "concat_matmul_split",
        "matmul_concat_fuse",
        "slice_matmul",
        "conv2d_1x1_to_matmul",
        "conv2d_1x1_bias_to_matmul",
    }
    fired = {name: set() for name in ["python"] + (["rust"] if HAVE_RS else [])}
    for seed in range(12):
        ops = _random_script(seed)
        for name in fired:
            engine = _engine(name)
            _build_from_script(engine, ops)
            rules = [RULES[rule_name] for rule_name in ALL_RULE_NAMES]
            triggered = engine.saturate(
                rules, max_iterations=_PROD_ITERATIONS, node_limit=_PROD_NODE_LIMIT
            )
            fired[name].update(rule for rule in triggered if rule in new_rules)
    for name, rules in fired.items():
        assert rules == new_rules, (name, sorted(new_rules - rules))
