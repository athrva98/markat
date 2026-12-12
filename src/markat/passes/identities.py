# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Provable ATen scalar/tensor identity elimination (ticket MKT-104).

``torch.export`` keeps the arithmetic a user wrote, including inference
no-ops such as ``x + 0`` or ``x * 1`` inside a ``cond`` branch or a ``scan``
combine body. Those nodes are legal PyTorch but they surface as extra ONNX
``Add``/``Mul`` nodes and can block a backend's fast path. This pass removes
only identities that are proven from the node itself:

* ``x + 0`` / ``0 + x``, ``x - 0``, ``x * 1`` / ``1 * x`` and ``x / 1`` for a
  literal scalar operand;
* the same rules for a registered ``get_attr`` constant tensor whose values are
  all zero (add/sub) or all one (mul/div), and only when the constant has the
  input's dtype and does not broadcast the output beyond the input shape;
* ``operator.add/sub/mul/truediv`` and ``torch.add/sub/mul/div`` spellings.

Anything that could change semantics is refused and left untouched: calls with
any keyword argument (``alpha=``/``rounding_mode=``/``out=``), non-literal
Python operands, symbolic or missing shapes, broadcast expansion, dtype
promotion, missing input dtype metadata, and integer true division (which
returns a float tensor).

``torch.cond`` forbids a branch whose output aliases one of its inputs. When a
removed identity is the branch's direct output and its surviving input is a
branch placeholder, the pass inserts an alias-breaking ``clone`` so the branch
still returns a fresh tensor and can be re-exported. Only that direct case is
protected: a deeper view chain that still returns an alias of an input is left
alone, so ``torch.export`` rejects it loudly at re-export rather than Markat
silently miscompiling it.
"""

from __future__ import annotations

import operator
from typing import Any

import torch
import torch.fx as fx

from markat.diagnostics.provenance import next_rewrite_key
from markat.frontend.metadata import resolve_attr
from markat.report import RewriteEvent

__all__ = ["eliminate_aten_scalar_identities"]

#: Target object -> arithmetic kind (``add``/``sub``/``mul``/``div``).
_TARGET_KIND: dict[Any, str] = {}
#: String spelling -> arithmetic kind, for graphs recorded from an ATen op.
_TEXT_KIND: dict[str, str] = {}

for _name in ("add", "sub", "mul", "div"):
    _packet = getattr(torch.ops.aten, _name, None)
    if _packet is None:  # pragma: no cover - every supported torch build has these
        continue
    for _overload in ("Tensor", "Scalar", "Tensor_mode", "Scalar_mode"):
        _op = getattr(_packet, _overload, None)
        if _op is None:
            continue
        _TARGET_KIND[_op] = _name
        _TEXT_KIND[f"aten.{_name}.{_overload}"] = _name
        _TEXT_KIND[f"torch.ops.aten.{_name}.{_overload}"] = _name

for _fn, _name in (
    (operator.add, "add"),
    (operator.sub, "sub"),
    (operator.mul, "mul"),
    (operator.truediv, "div"),
    (torch.add, "add"),
    (torch.sub, "sub"),
    (torch.mul, "mul"),
    (torch.div, "div"),
    (torch.true_divide, "div"),
):
    _TARGET_KIND[_fn] = _name


def _arithmetic_kind(target: Any) -> str | None:
    """Arithmetic kind of ``target``, or ``None`` when it is not one of ours."""
    try:
        kind = _TARGET_KIND.get(target)
    except TypeError:
        kind = None
    if kind is not None:
        return kind
    return _TEXT_KIND.get(str(target))


def _is_literal(value: Any) -> bool:
    """True for a Python ``int``/``float`` that is not a ``bool``.

    ``bool`` is an ``int`` subclass and ``x + True`` is not a zero identity, so
    it is excluded explicitly. Complex scalars are excluded too: PyTorch
    promotes a real tensor to complex even for ``1 + 0j``.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _literal_equals(value: Any, expected: int) -> bool:
    return _is_literal(value) and value == expected


def _static_tensor(gm: fx.GraphModule, value: Any) -> torch.Tensor | None:
    """Resolve a ``get_attr`` operand to a detached tensor, or ``None``."""
    if not isinstance(value, fx.Node) or value.op != "get_attr":
        return None
    try:
        resolved = resolve_attr(gm, str(value.target))
    except (AttributeError, KeyError, TypeError):
        return None
    if isinstance(resolved, torch.Tensor):
        return resolved.detach()
    return None


def _concrete_shape(node: Any) -> tuple[int, ...] | None:
    """All-integer shape of ``node``, from ``markat_shape`` or export metadata."""
    if not isinstance(node, fx.Node):
        return None
    shape = node.meta.get("markat_shape")
    if not isinstance(shape, (tuple, list)) or not shape:
        tensor_meta = node.meta.get("tensor_meta")
        shape = getattr(tensor_meta, "shape", None) if tensor_meta is not None else None
        if not isinstance(shape, (tuple, list)) or not shape:
            value = node.meta.get("val")
            shape = value.shape if isinstance(value, torch.Tensor) else None
    if not isinstance(shape, (tuple, list)) or not shape:
        return None
    concrete: list[int] = []
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool):
            return None
        concrete.append(dim)
    return tuple(concrete)


def _dtype(node: Any) -> torch.dtype | None:
    """Dtype of ``node``: exact export metadata first, then ``markat_dtype``.

    Exact ``tensor_meta``/``val`` is authoritative over the propagated
    ``markat_dtype``, which symbolic seeding may have derived (or, before
    MKT-1302 round 2, fabricated). Trusting a manufactured float32 tag
    over an exact int32 ``val`` would elide a promoting identity.
    """
    if not isinstance(node, fx.Node):
        return None
    tensor_meta = node.meta.get("tensor_meta")
    dtype = getattr(tensor_meta, "dtype", None) if tensor_meta is not None else None
    if isinstance(dtype, torch.dtype):
        return dtype
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return value.dtype
    dtype = node.meta.get("markat_dtype")
    return dtype if isinstance(dtype, torch.dtype) else None


def _all_equal(value: torch.Tensor, expected: int) -> bool:
    """True when every element of a non-empty tensor equals ``expected``."""
    if value.numel() == 0:
        return False
    try:
        return bool(torch.all(value == expected).item())
    except (RuntimeError, TypeError):
        return False


def _tensor_identity(
    gm: fx.GraphModule,
    node: fx.Node,
    surviving: fx.Node,
    constant_node: Any,
    kind: str,
    expected: int,
) -> bool:
    """Whether a ``get_attr`` constant is a provable identity operand."""
    constant = _static_tensor(gm, constant_node)
    if constant is None or not _all_equal(constant, expected):
        return False

    input_shape = _concrete_shape(surviving)
    output_shape = _concrete_shape(node)
    if input_shape is None or output_shape is None or input_shape != output_shape:
        return False

    input_dtype = _dtype(surviving)
    if input_dtype is None or constant.dtype != input_dtype:
        return False
    output_dtype = _dtype(node)
    if output_dtype is not None and output_dtype != input_dtype:
        return False
    if kind == "div" and not (input_dtype.is_floating_point or input_dtype.is_complex):
        return False
    return True


def _scalar_identity(node: fx.Node, surviving: fx.Node, kind: str, value: Any) -> bool:
    """Whether a literal scalar identity is provably dtype preserving.

    Metadata is required: without an input dtype, ``bool + 0``, integer
    ``x + 0.0`` and integer true division can all change the result dtype, so an
    unknown input dtype is refused rather than assumed to be a float.
    """
    input_dtype = _dtype(surviving)
    if input_dtype is None:
        return False
    output_dtype = _dtype(node)
    if isinstance(value, float) and not (
        input_dtype.is_floating_point or input_dtype.is_complex
    ):
        # A Python float literal promotes an integral tensor to a float dtype.
        return False
    if output_dtype is not None and output_dtype != input_dtype:
        return False
    if kind == "div":
        # Integer true division returns a floating tensor, so ``x / 1`` is only
        # an identity for a real or complex input of the same output dtype.
        if not (input_dtype.is_floating_point or input_dtype.is_complex):
            return False
    return True


def _identity_plan(
    gm: fx.GraphModule, node: fx.Node
) -> tuple[fx.Node, str, str] | None:
    """Return ``(surviving_input, kind, description)`` for an identity node."""
    if node.op != "call_function" or len(node.args) != 2 or node.kwargs:
        return None
    kind = _arithmetic_kind(node.target)
    if kind is None:
        return None

    lhs, rhs = node.args
    candidates: list[tuple[Any, Any]] = []
    if kind in ("add", "mul"):
        # Constant on either operand: both operations are commutative.
        candidates = [(lhs, rhs), (rhs, lhs)]
    elif kind in ("sub", "div"):
        # Only ``x - 0`` and ``x / 1`` are identities; ``0 - x`` and ``1 / x``
        # are different operations.
        candidates = [(lhs, rhs)]

    for surviving, other in candidates:
        if not isinstance(surviving, fx.Node):
            continue
        if kind in ("add", "sub"):
            matches = _literal_equals(other, 0)
        else:
            matches = _literal_equals(other, 1)
        if matches:
            if not _scalar_identity(node, surviving, kind, other):
                continue
            return surviving, kind, "literal"
        expected = 0 if kind in ("add", "sub") else 1
        if _tensor_identity(gm, node, surviving, other, kind, expected):
            return surviving, kind, "tensor"
    return None


def eliminate_aten_scalar_identities(
    gm: fx.GraphModule, skip_rewrites: set[str] | None = None
) -> list[RewriteEvent]:
    """Remove provable ``+0``/``-0``/``*1``/``/1`` arithmetic from ``gm``.

    Returns one :class:`RewriteEvent` per removed node and recompiles the graph
    (after dead-code elimination) only when at least one rewrite happened.

    ``torch.cond`` forbids a branch whose output aliases one of its inputs. If
    the removed identity was the branch's direct output and its surviving input
    is a branch placeholder, a ``torch.clone`` is inserted so the branch still
    returns a fresh tensor and can be re-exported.
    """
    events: list[RewriteEvent] = []
    graph = gm.graph
    output_node = next((node for node in graph.nodes if node.op == "output"), None)

    for node in list(graph.nodes):
        plan = _identity_plan(gm, node)
        if plan is None:
            continue
        surviving, kind, operand = plan
        rule_name = f"{kind}_identity_elision"
        key = next_rewrite_key(gm, "identity_folding", rule_name)
        if skip_rewrites and key in skip_rewrites:
            continue
        lineage_raw = node.meta.get("markat_lineage")
        lineage = (lineage_raw,) if lineage_raw is not None else ()
        aliases_output = (
            surviving.op == "placeholder"
            and output_node is not None
            and node in output_node.all_input_nodes
        )
        if aliases_output:
            with graph.inserting_before(node):
                replacement = graph.call_function(torch.clone, (surviving,))
            replacement.meta.update(node.meta)
            detail = "cloned branch output"
        else:
            replacement = surviving
            detail = f"uses rewired to {surviving.name}"
        node.replace_all_uses_with(replacement)
        for meta_key, value in node.meta.items():
            surviving.meta.setdefault(meta_key, value)
        events.append(
            RewriteEvent(
                phase="identity_folding",
                rule_name=rule_name,
                description=(
                    f"Removed {node.target} identity ({operand} operand) at "
                    f"{node.name}; {detail}"
                ),
                nodes_before=1,
                nodes_after=0,
                rewrite_id=key,
                target_nodes=(replacement.name,),
                carried_lineage=lineage,
            )
        )
        graph.erase_node(node)

    if events:
        graph.eliminate_dead_code()
        gm.recompile()
    return events
