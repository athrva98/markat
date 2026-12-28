# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonical operator registry for Markat's algebraic IR (ticket MKT-101).

Single source of truth mapping the FX ``call_function`` and ``call_method``
targets handled by the algebraic lifting gate
(``markat.egraph.pass_runner._is_algebraic_node``) and the Roofline cost
model (``markat.cost_model.RooflineCostModel.estimate_node_cost``) to
immutable canonical :class:`OpDescriptor` entries, replacing
``getattr(target, "__name__", ...)`` string heuristics with typed lookups.

Deliberate slice limits:

- ``call_module`` targets are resolved by exact module-type identity through
  :attr:`OpDescriptor.module_targets`: the registered set is exactly the
  module types the metadata propagator shapes and the cost model prices
  (linear, the convolution modules, the normalizing modules, and
  ``nn.MultiheadAttention``). Only the linear descriptor is ``liftable``,
  mirroring the lifting pass's exact-``nn.Linear`` gate; the rest are
  cost-only, so registering them changes no lifting decision. Metadata
  propagation accepts subclasses of a registered type through
  :func:`lookup_module_op`; the lifting gate keeps the exact-type contract, and
  the cost model classifies module instances by ``isinstance`` itself.
- ``torch.export`` graphs carry ``torch.ops.aten.*`` overloads as their
  ``call_function`` targets. The layout, selection, copy, and SDPA overloads
  below are registered alongside their function/method spellings so every
  frontend resolves to one descriptor. They are resolved defensively: a torch
  build that lacks an overload simply registers the remaining spellings.
- ``arity`` and the FLOP/memory callables are descriptive metadata. The
  lifting gate consults only target membership and ``liftable``, and the
  cost model dispatches on the canonical name while keeping its own
  formulas as the latency authority.
- Layout ops (``t``, ``transpose``, ``permute``, ``reshape``, ``view``)
  intentionally have no ``mem_bytes_fn``: they are strided views that move
  no data; ``contiguous`` is the only layout op that materializes and
  models its copy.
- Layout-transparency invariant (MKT-214): every ``liftable`` descriptor is
  stride-transparent -- ATen/functional semantics that never observe memory
  layout, with exact ``nn.Linear`` the only liftable module spelling.
  ``contiguous`` and ``clone`` (MKT-1349) are the guarded liftable
  exceptions that materialize a copy, and the lifting pass's
  opaque-consumer gates (``pass_runner._is_load_bearing_contiguous`` and
  ``_is_load_bearing_clone``) keep their folds value-preserving.

MKT-202 addition: the functional activation spellings (``relu``, ``gelu``,
``silu``) and the ``unsqueeze``/``squeeze``/``unflatten`` layout ops are
``liftable`` so the slot-map layout rules can push elementwise activations
across layout ops. Activation *modules* (``nn.ReLU`` and friends) remain
opaque: the ``call_module`` gate still accepts exactly ``nn.Linear``.

Slice-3 addition: :attr:`OpDescriptor.liftable` separates the algebraic ops
(the gate's fixed accepted set) from cost-only descriptors the cost model
classifies (``addmm``, ``scaled_dot_product_attention``, ``clone``).
Cost-only ops never lift into the e-graph; they exist so the cost model
resolves the same targets through this registry instead of ``__name__``
strings.

MKT-205 addition: the tensor-contraction descriptors are liftable. ``einsum``
lowers to a matmul chain, ``cat`` to a binary cat e-node chain, ``getitem`` to
a static ``slice`` e-node, ``split``/``chunk`` to the static slices of their
tuple projections, and ``F.conv2d`` to a ``conv2d`` e-node. The module
spellings (``nn.Conv2d`` and friends) stay cost-only: only the functional
``F.conv2d`` form has an e-graph lowering, exactly like the linear descriptor's
function/module split.

MKT-1342 addition: the ATen elementwise overloads (``add``/``sub``/``mul``/
``div`` in their ``Tensor`` and ``Scalar`` forms, plus ``neg.default``) join
the existing liftable elementwise descriptors. A census of decomposed
exported transformer graphs showed these spellings resolving to no
descriptor at all, so every residual add, gating mul and scale div was an
opaque leaf and no elementwise rule could match across it, while the
equivalent FX-traced graph fired ``div_const_to_mul_recip`` and
``absorb_scale_into_matmul``. The descriptor name set is unchanged (the
overloads join reviewed liftable names); ``alpha`` on add/sub is validated
to numeric 1 by the lifting gate, and in-place overloads stay unregistered.

MKT-1348 addition: the ``addmm`` descriptor joins the liftable set. The
passing gate validates ``beta``/``alpha`` to numeric 1 (positional or
keyword, defaults 1) and the lifting pass lowers the call to the canonical
``add(matmul(mat1, mat2), input)`` expansion -- the same canonical form
``linear``/``nn.Linear`` lower to -- so no new e-node kind exists and both
e-graph engines share the lift. Any other scale spelling stays opaque.

MKT-1350 addition: the ``sigmoid`` descriptor joins the liftable set
(``aten.sigmoid.default``, ``torch.sigmoid``, and the ``Tensor.sigmoid``
method spelling; the in-place ``sigmoid_`` and ``out`` overloads stay
unregistered). The decomposed census showed decomposed SiLU spelling the
gate half of a SwiGLU as ``mul(x, sigmoid(x))`` with the sigmoid node
resolving to no descriptor at all, so it stayed an opaque leaf. The lifting
pass now lowers sigmoid to a canonical ``sigmoid`` e-node and, when a mul
operand is exactly that sigmoid applied to the mul's other operand
(single-use, matching real floating dtypes), canonicalizes the mul to the
fused ``silu`` e-node at lift time -- the same lift-time placement as the
addmm expansion, so both engines share one lift and no new rule exists.
MKT-1379 addition: the functional ``scaled_dot_product_attention`` and
``layer_norm`` spellings (``F.*`` and the ATen default overloads ``torch.export``
emits) join the liftable set as transparent whole-block e-nodes (``sdpa`` /
``layer_norm``). A census of the real SmolVLA e-graph entry graphs showed
``aten.scaled_dot_product_attention.default`` x36 (bool mask operand,
``scale`` kwarg) and ``aten.layer_norm.default`` x75 (weight/bias ``None``)
splitting every attention block into disconnected islands, while the module
spellings (``nn.LayerNorm`` etc.) never reach the e-graph on the export path
and stay cost-only, mirroring the ``conv2d``/``conv2d_functional`` split. The
lifting gate validates each spelling syntactically and the lowering pass
re-validates concrete shapes/dtypes before lifting (see
``pass_runner._sdpa_spelling`` / ``_layer_norm_spelling``); no rule matches the
new e-nodes by name, so existing rules refuse to rewrite across them while
congruence merges the islands on both sides.

MKT-1349 addition: ``clone`` joins the liftable set as the second guarded
materializer beside ``contiguous`` -- the gate accepts only the preserve and
contiguous memory formats, and ``_is_load_bearing_clone`` keeps a clone
opaque when a direct consumer is opaque, the graph output, or a contraction
kernel -- and a new ``expand`` descriptor (a broadcast view) joins as
liftable layout-only. Identity-size expands fold in the rule set; true
broadcasts stay expand e-nodes and never enter the slot layout algebra.

MKT-1353 addition: ``select`` (``aten.select.int`` / ``torch.select`` / the
``Tensor.select`` method) joins as a liftable axis-dropping view. The gate
accepts only the three-positional-argument spelling with literal int
``dim``/``index``; the lowering pass re-validates both against the concrete
propagated input shape (negative spellings normalize to absolute attrs,
like the static ``slice`` bounds) and declines symbolic/non-concrete
shapes, so no new rule exists and both engines share the one lift.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

# Torch-only operator module: safe to import from every import order (see the
# module docstring of markat.fwht).
from markat.fwht import FastWalshHadamard

__all__ = [
    "GRID_SAMPLE_TARGETS",
    "LIFT_BLOCKER_REASONS",
    "OP_REGISTRY",
    "OpDescriptor",
    "lookup_module_op",
    "lookup_op",
]


#: Closed set of documented reason codes explaining why a cost-only
#: (``liftable=False``) descriptor stays outside the e-graph lifting gate
#: (issue #329 / MKT-1701). Every ``liftable=False`` entry must declare one
#: of these codes; every ``liftable=True`` entry must leave
#: ``lift_blocker=None``.
LIFT_BLOCKER_REASONS: Final[frozenset[str]] = frozenset(
    {
        # Module spelling has a liftable functional twin (and unified-mode
        # lifting in pass_runner._is_unified_liftable_module).
        "functional_twin_liftable",
        # Module spelling is lifted only in unified mode; no functional
        # descriptor is registered yet.
        "unified_mode_only",
        # Cost models (RooflineCostModel and Rust cost.rs) and metadata
        # propagation are ready, but pass_runner lacks a lifter/extractor
        # and Python fallback pricing arm.
        "missing_module_lifter",
        # No e-graph node lowering or Rust/Python e-graph cost branch exists.
        "missing_egraph_lowering",
        # Multi-op or multi-output composite module not represented as a
        # single e-node.
        "composite_module",
        # Metadata-only view emitted by the e-graph splicer for static slice
        # e-nodes; kept cost-only to avoid re-lifting spliced output.
        "splicer_output_view",
    }
)


#: Shape handed to the metadata callables; ``None`` marks an unknown shape.
ShapeArg = tuple[int, ...] | None
#: ``(input_shapes) -> estimated floating-point operations``.
FlopsFn = Callable[[Sequence[ShapeArg]], float]
#: ``(input_shapes, dtype_bytes) -> estimated bytes read + written``.
MemBytesFn = Callable[[Sequence[ShapeArg], int], float]


def _safe_dim(dim: Any) -> int:
    """Coerce one shape entry to a positive int (symbolic dims count as 64)."""
    try:
        return max(int(dim), 1)
    except (TypeError, ValueError):
        return 64


def _numel(shape: ShapeArg) -> int:
    """Number of elements in ``shape``; unknown shapes contribute 0."""
    if shape is None:
        return 0
    total = 1
    for dim in shape:
        total *= _safe_dim(dim)
    return total


def _elementwise_flops(shapes: Sequence[ShapeArg]) -> float:
    """One flop per output element (largest input, per the cost-model convention)."""
    counts = [_numel(shape) for shape in shapes]
    return float(max(counts, default=0))


def _elementwise_mem_bytes(shapes: Sequence[ShapeArg], dtype_bytes: int) -> float:
    """Elementwise traffic: read every input once, write the output once."""
    counts = [_numel(shape) for shape in shapes]
    return float(sum(counts) + max(counts, default=0)) * dtype_bytes


def _matmul_out_numel(shapes: Sequence[ShapeArg]) -> int:
    """Element count of the matmul/bmm result, broadcast batch included."""
    if len(shapes) < 2 or shapes[0] is None or shapes[1] is None:
        return 0
    a, b = shapes[0], shapes[1]
    if not a or not b:
        return 0
    if len(b) == 1:
        # (..., m, k) @ (k,): dot product / matrix-vector.
        return _numel(a[:-1])
    batch = 1
    batch_a, batch_b = a[:-2], b[:-2]
    for dim_a, dim_b in zip(reversed(batch_a), reversed(batch_b)):
        batch *= max(_safe_dim(dim_a), _safe_dim(dim_b), 1)
    if len(batch_a) > len(batch_b):
        batch *= _numel(batch_a[: len(batch_a) - len(batch_b)])
    elif len(batch_b) > len(batch_a):
        batch *= _numel(batch_b[: len(batch_b) - len(batch_a)])
    m = _safe_dim(a[-2]) if len(a) >= 2 else 1
    return batch * m * _safe_dim(b[-1])


def _matmul_flops(shapes: Sequence[ShapeArg]) -> float:
    """Canonical ``2 * out_numel * k`` contraction FLOPs.

    Mirrors ``RooflineCostModel.matmul_flops`` for concrete shapes; the cost
    model remains the latency authority until it consumes this registry
    (later MKT-101 slices).
    """
    if len(shapes) < 2:
        return 0.0
    a, b = shapes[0], shapes[1]
    if a is None or b is None or not a or not b:
        return 0.0
    k = b[0] if len(b) == 1 else a[-1]
    return 2.0 * _matmul_out_numel(shapes) * _safe_dim(k)


def _matmul_mem_bytes(shapes: Sequence[ShapeArg], dtype_bytes: int) -> float:
    """Contraction traffic: read both operands once, write the result once."""
    if len(shapes) < 2 or shapes[0] is None or shapes[1] is None:
        return 0.0
    return (
        float(_numel(shapes[0]) + _numel(shapes[1]) + _matmul_out_numel(shapes))
        * dtype_bytes
    )


def _addmm_flops(shapes: Sequence[ShapeArg]) -> float:
    """``addmm`` contracts its last two operands: ``input + mat1 @ mat2``.

    Mirrors the cost model's addmm rule for the canonical 3-input form: the
    first shape is the broadcast bias/input and only ``shapes[1]`` and
    ``shapes[2]`` participate in the contraction. Fewer than three shapes
    model no contraction (the cost model keeps its own 2-input fallback).
    """
    if len(shapes) < 3:
        return 0.0
    return _matmul_flops((shapes[1], shapes[2]))


def _zero_flops(shapes: Sequence[ShapeArg]) -> float:
    """Layout, selection, and copy ops execute no arithmetic."""
    return 0.0


def _fwht_flops(shapes: Sequence[ShapeArg]) -> float:
    """``numel * log2(D)`` additions for a power-of-two last axis ``D``; 0.0 otherwise
    (the operator itself rejects non-power-of-two inputs, so callers never execute it)."""
    if not shapes or shapes[0] is None or not shapes[0]:
        return 0.0
    dim = _safe_dim(shapes[0][-1])
    if dim < 2 or dim & (dim - 1) != 0:
        return 0.0
    return float(_numel(shapes[0])) * math.log2(dim)


def _copy_mem_bytes(shapes: Sequence[ShapeArg], dtype_bytes: int) -> float:
    """``contiguous()``/``clone`` materialize a dense copy: read + write every element."""
    numel = _numel(shapes[0]) if shapes else 0
    return 2.0 * numel * dtype_bytes


def _aten_overload(name: str, overload: str) -> Any | None:
    """Resolve ``torch.ops.aten.<name>.<overload>`` defensively.

    Returns ``None`` when the operator packet or its requested overload is not
    available in the running torch build, so callers can filter it out of
    target tuples instead of failing at import time.
    """
    packet = getattr(torch.ops.aten, name, None)
    if packet is None:
        return None
    return getattr(packet, overload, None)


def _aten_default_overload(name: str) -> Any | None:
    """Resolve ``torch.ops.aten.<name>.default`` defensively."""
    return _aten_overload(name, "default")


def _resolved_targets(
    *targets: Any, aten: tuple[tuple[str, str], ...] = ()
) -> tuple[Callable[..., Any], ...]:
    """Return the non-``None`` function/method targets plus defensive ATen overloads."""
    resolved: list[Callable[..., Any]] = [target for target in targets if target is not None]
    for name, overload in aten:
        candidate = _aten_overload(name, overload)
        if candidate is not None:
            resolved.append(candidate)
    return tuple(resolved)


def _assert_unique_call_targets(descriptors: tuple[OpDescriptor, ...]) -> None:
    """Raise if any call target is claimed by more than one descriptor.

    Single-source-of-truth build-time check over the descriptor tuple: every
    ``call_function`` target and ``call_method`` name must resolve to exactly
    one canonical op.
    """
    seen: dict[Any, str] = {}
    for descriptor in descriptors:
        for target in descriptor.function_targets:
            if target in seen:
                raise ValueError(
                    f"call_function target {target!r} is claimed by both "
                    f"{seen[target]!r} and {descriptor.name!r}"
                )
            seen[target] = descriptor.name
        for name in descriptor.method_names:
            if name in seen:
                raise ValueError(
                    f"call_method name {name!r} is claimed by both "
                    f"{seen[name]!r} and {descriptor.name!r}"
                )
            seen[name] = descriptor.name
        for module_type in descriptor.module_targets:
            if module_type in seen:
                raise ValueError(
                    f"call_module module type {module_type!r} is claimed by both "
                    f"{seen[module_type]!r} and {descriptor.name!r}"
                )
            seen[module_type] = descriptor.name


@dataclass(frozen=True)
class OpDescriptor:
    """Immutable canonical description of one operator.

    Attributes:
        name: Canonical op name, following the ATen core op the accepted
            forms lower to (``div`` for ``operator.truediv``/``torch.div``,
            ``t``, ``mm``, ``bmm``, ``view``).
        function_targets: Exact ``call_function`` targets accepted, matched by
            identity like the previous ``target in (...)`` gate.
        method_names: Exact ``call_method`` target strings accepted.
        module_targets: Exact ``call_module`` module types accepted, matched by
            type identity (``type(mod) is target``) like the lifting pass's
            exact-``nn.Linear`` check; subclasses deliberately miss here, and
            only the metadata resolver :func:`lookup_module_op` accepts them.
        arity: ``(min, max)`` accepted positional argument counts across the
            listed call forms; ``max=None`` marks a variadic upper bound.
            Descriptive metadata only in this slice.
        commutative: ``f(a, b) == f(b, a)`` elementwise.
        batch_equivariant: Prepending one batch dimension to every tensor
            input yields the batched result. ``False`` for exact-rank ops
            (``mm``, ``bmm``, ``t``) and ops whose dim indices shift under
            batching (``transpose``, ``permute``, ``reshape``, ``view``).
        pure: No side effects, no in-place mutation, deterministic.
        layout_only: Changes layout/shape/strides but never element values.
        liftable: Eligible for algebraic lifting into the e-graph. ``False``
            marks cost-only descriptors: registered so the cost model can
            resolve the target, but opaque to the lifting gate, whose
            accepted set is unchanged.
        lift_blocker: Required reason code from :data:`LIFT_BLOCKER_REASONS`
            when ``liftable`` is ``False``; must be ``None`` when ``liftable``
            is ``True``.
        flops_fn: Op-intrinsic FLOP estimate from input shapes; ``None`` when
            not modelled in this slice (``linear`` is canonically matmul+add).
        mem_bytes_fn: Op-intrinsic bytes-moved estimate from input shapes and
            dtype width; ``None`` when not modelled in this slice.
    """

    name: str
    function_targets: tuple[Callable[..., Any], ...] = ()
    method_names: tuple[str, ...] = ()
    module_targets: tuple[type[nn.Module], ...] = ()
    arity: tuple[int, int | None] = (1, 1)
    commutative: bool = False
    batch_equivariant: bool = False
    pure: bool = True
    layout_only: bool = False
    liftable: bool = True
    lift_blocker: str | None = None
    flops_fn: FlopsFn | None = None
    mem_bytes_fn: MemBytesFn | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OpDescriptor.name must be a non-empty string")
        if not self.function_targets and not self.method_names and not self.module_targets:
            raise ValueError(f"OpDescriptor {self.name!r} must accept at least one call form")
        low, high = self.arity
        if low < 1 or (high is not None and high < low):
            raise ValueError(
                f"OpDescriptor {self.name!r} has invalid arity {self.arity!r}: "
                "expected (min, max) with 1 <= min <= max, or max=None"
            )
        if self.liftable and self.lift_blocker is not None:
            raise ValueError(
                f"OpDescriptor {self.name!r} is liftable=True and must not set "
                f"lift_blocker={self.lift_blocker!r}"
            )
        if not self.liftable and self.lift_blocker not in LIFT_BLOCKER_REASONS:
            raise ValueError(
                f"OpDescriptor {self.name!r} is liftable=False and must set "
                f"lift_blocker to one of {sorted(LIFT_BLOCKER_REASONS)!r}, "
                f"got {self.lift_blocker!r}"
            )


_OP_DESCRIPTORS: Final[tuple[OpDescriptor, ...]] = (
    OpDescriptor(
        name="add",
        function_targets=_resolved_targets(
            operator.add,
            torch.add,
            aten=(("add", "Tensor"), ("add", "Scalar")),
        ),
        arity=(2, 2),
        commutative=True,
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="sub",
        function_targets=_resolved_targets(
            operator.sub,
            torch.sub,
            aten=(("sub", "Tensor"), ("sub", "Scalar")),
        ),
        arity=(2, 2),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="mul",
        function_targets=_resolved_targets(
            operator.mul,
            torch.mul,
            aten=(("mul", "Tensor"), ("mul", "Scalar")),
        ),
        arity=(2, 2),
        commutative=True,
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="div",
        function_targets=_resolved_targets(
            operator.truediv,
            torch.div,
            aten=(("div", "Tensor"), ("div", "Scalar")),
        ),
        arity=(2, 2),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="neg",
        function_targets=_resolved_targets(
            operator.neg,
            torch.neg,
            aten=(("neg", "default"),),
        ),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        # Functional activation spellings only. Module spellings (nn.ReLU and
        # friends) stay opaque at the lifting gate, which still accepts exactly
        # nn.Linear as a call_module target.
        name="relu",
        function_targets=_resolved_targets(
            F.relu, torch.relu, aten=(("relu", "default"),)
        ),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="gelu",
        function_targets=_resolved_targets(
            F.gelu, aten=(("gelu", "default"),)
        ),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="silu",
        function_targets=_resolved_targets(
            F.silu, aten=(("silu", "default"),)
        ),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        # MKT-1350: the decomposed-export spelling of the silu gate half.
        # ``aten.sigmoid.default`` is what ``run_decompositions`` emits for
        # silu's sigmoid factor; ``torch.sigmoid``/``Tensor.sigmoid`` are
        # the auto-FX spellings of the same op. The in-place ``sigmoid_``
        # overload and the ``out`` variant stay unregistered (mutation /
        # aliasing spellings must never lift).
        name="sigmoid",
        function_targets=_resolved_targets(
            torch.sigmoid, aten=(("sigmoid", "default"),)
        ),
        method_names=("sigmoid",),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_elementwise_flops,
        mem_bytes_fn=_elementwise_mem_bytes,
    ),
    OpDescriptor(
        name="matmul",
        function_targets=_resolved_targets(
            operator.matmul, torch.matmul, aten=(("matmul", "default"),)
        ),
        method_names=("matmul",),
        arity=(2, 2),
        batch_equivariant=True,
        flops_fn=_matmul_flops,
        mem_bytes_fn=_matmul_mem_bytes,
    ),
    OpDescriptor(
        name="mm",
        function_targets=_resolved_targets(torch.mm, aten=(("mm", "default"),)),
        method_names=("mm",),
        arity=(2, 2),
        flops_fn=_matmul_flops,
        mem_bytes_fn=_matmul_mem_bytes,
    ),
    OpDescriptor(
        name="bmm",
        function_targets=_resolved_targets(torch.bmm, aten=(("bmm", "default"),)),
        method_names=("bmm",),
        arity=(2, 2),
        flops_fn=_matmul_flops,
        mem_bytes_fn=_matmul_mem_bytes,
    ),
    OpDescriptor(
        # Two-operand einsum. The lifting pass lowers the supported
        # contraction forms (a single contracted index, no repeated index
        # within one operand, optional leading ``...`` batch axes shared by
        # both operands) to a permute/matmul chain; every other equation
        # stays an opaque leaf.
        name="einsum",
        function_targets=(torch.einsum,),
        arity=(2, None),
        batch_equivariant=False,
    ),
    OpDescriptor(
        name="transpose",
        function_targets=_resolved_targets(
            torch.transpose, aten=(("transpose", "int"),)
        ),
        method_names=("transpose",),
        arity=(3, 3),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="t",
        function_targets=_resolved_targets(torch.t, aten=(("t", "default"),)),
        method_names=("t",),
        arity=(1, 1),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="permute",
        function_targets=_resolved_targets(
            torch.permute, aten=(("permute", "default"),)
        ),
        method_names=("permute",),
        arity=(2, None),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="reshape",
        function_targets=_resolved_targets(
            torch.reshape, aten=(("view", "default"), ("reshape", "default"))
        ),
        method_names=("reshape",),
        arity=(2, None),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="view",
        method_names=("view",),
        arity=(2, None),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # torch.flatten (call_function), the Tensor.flatten method spelling,
        # and the aten.flatten.using_ints overload torch.export emits.
        # Flatten is a view: it only reinterprets a contiguous run of
        # dimensions, so it is layout-only with no memory of its own. Like
        # view/reshape it is not batch-equivariant -- a positive start_dim
        # indexes dimensions, which shift under a prepended batch axis.
        name="flatten",
        function_targets=_resolved_targets(
            torch.flatten, aten=(("flatten", "using_ints"),)
        ),
        method_names=("flatten",),
        arity=(1, None),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # Layout-transparency invariant (MKT-214). This is one of two guarded
        # liftable descriptors whose output materializes a fresh copy
        # (``clone`` is the other, MKT-1349): every remaining liftable
        # descriptor is an ATen/functional op (or exact nn.Linear, the only
        # liftable call_module spelling) whose semantics never observe
        # strides. That invariant is what makes
        # ``pass_runner._is_load_bearing_contiguous``'s use of
        # ``_is_algebraic_node`` sound: folding ``contiguous(x) == x`` is
        # value-preserving exactly when every consumer is layout-transparent.
        # ``tests/test_ops_registry.py`` pins this contract by enumeration,
        # exactly: the closed reviewed liftable name set; the callable
        # provenance rule (ATen-namespace overloads or ``torch``/``torch.*``/
        # operator-layer callables -- plugin overloads are rejected by their
        # op namespace, their ``__module__`` is torch-prefixed); exact
        # ``nn.Linear`` as the only liftable module spelling; and
        # ``contiguous``/``clone`` as the only copy-modeling liftables, each
        # behind its load-bearing gate. A future composite module or plugin
        # op that reads raw pointers must NOT be registered with
        # ``liftable=True``: it fails that test until the reviewed set and
        # the gate's guard are consciously extended together.
        name="contiguous",
        function_targets=_resolved_targets(
            aten=(("contiguous", "default"),)
        ),
        method_names=("contiguous",),
        arity=(1, 1),
        batch_equivariant=True,
        layout_only=True,
        flops_fn=_zero_flops,
        mem_bytes_fn=_copy_mem_bytes,
    ),
    OpDescriptor(
        # MKT-1349: a clone copies every element without changing values --
        # the same read + write traffic contiguous() models, and the second
        # guarded materializer. The gate accepts only preserve/contiguous
        # memory formats and ``_is_load_bearing_clone`` declines direct
        # opaque/output/contraction consumers, so the ``redundant_clone``
        # fold (``clone(x) == x``) is value-preserving exactly where it is
        # lifted. ``layout_only`` stays False: this materializes a copy, it
        # is not a view.
        name="clone",
        function_targets=_resolved_targets(
            torch.clone, aten=(("clone", "default"),)
        ),
        method_names=("clone",),
        arity=(1, 1),
        batch_equivariant=True,
        flops_fn=_zero_flops,
        mem_bytes_fn=_copy_mem_bytes,
    ),
    OpDescriptor(
        # Broadcast view (MKT-1349): a stride-0 view that duplicates
        # elements, so it never enters the slot layout algebra (which is
        # bijective). Lifted so congruence propagates rewrites beneath it
        # and identity-size expands fold; true broadcasts are re-emitted
        # verbatim. Sizes are absolute, so a prepended batch axis does not
        # preserve meaning (``batch_equivariant=False``).
        name="expand",
        function_targets=_resolved_targets(aten=(("expand", "default"),)),
        method_names=("expand",),
        arity=(2, None),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # Axis-dropping selection view (MKT-1353): ``x.select(dim, index)``
        # fixes one coordinate and removes that axis. Like ``expand`` it
        # stays outside the slot layout algebra (the map is not bijective:
        # elements are dropped and the surviving coordinates shift by the
        # fixed index) and re-emits verbatim under its normalized attrs.
        # ``dim``/``index`` are absolute positions in the tensor being
        # indexed, so a prepended batch axis changes their meaning
        # (``batch_equivariant=False``). The gate in
        # ``pass_runner._is_algebraic_node`` accepts only literal-int
        # positional spellings; range/concreteness validation against the
        # propagated input shape lives in the lowering pass.
        name="select",
        function_targets=_resolved_targets(
            torch.select, aten=(("select", "int"),)
        ),
        method_names=("select",),
        arity=(3, 3),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="unsqueeze",
        function_targets=_resolved_targets(
            torch.unsqueeze, aten=(("unsqueeze", "default"),)
        ),
        method_names=("unsqueeze",),
        arity=(2, 2),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="squeeze",
        function_targets=_resolved_targets(
            torch.squeeze,
            aten=(("squeeze", "default"), ("squeeze", "dim"), ("squeeze", "dims")),
        ),
        method_names=("squeeze",),
        arity=(1, 2),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="unflatten",
        function_targets=_resolved_targets(
            torch.unflatten, aten=(("unflatten", "int"),)
        ),
        method_names=("unflatten",),
        arity=(3, 3),
        layout_only=True,
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="linear",
        function_targets=_resolved_targets(F.linear, aten=(("linear", "default"),)),
        # The call_module spelling of the same op: exact nn.Linear modules are
        # lifted as ``matmul (+ add)`` by the passing gate, so the module form
        # joins the liftable linear descriptor instead of a separate one.
        module_targets=(nn.Linear,),
        arity=(2, 3),
        batch_equivariant=True,
    ),
    OpDescriptor(
        # MKT-1348: torch.addmm(input, mat1, mat2[, beta, alpha]) and the
        # Tensor.addmm method spelling (self + mat1 @ mat2) lift to the
        # canonical ``add(matmul(mat1, mat2), input)`` expansion -- the same
        # form ``linear`` lowers to -- when beta/alpha are numeric 1. The
        # gate in ``pass_runner._is_algebraic_node`` owns that validation;
        # arity records the accepted 3-arg and full-schema 5-arg positional
        # spellings (the MKT-1337 resynthesis census forms).
        name="addmm",
        function_targets=_resolved_targets(torch.addmm, aten=(("addmm", "default"),)),
        method_names=("addmm",),
        arity=(3, 5),
        flops_fn=_addmm_flops,
    ),
    # ------------------------------------------------------------------
    # Whole-block descriptors (MKT-1379): functional SDPA and LayerNorm lift
    # as transparent e-nodes so the algebraic islands on both sides of an
    # attention/norm wall merge into one connected island. No rewrite rule
    # matches these e-nodes by name (rules refuse to cross them); congruence
    # through them is the deliverable of this slice. The lifting gate owns
    # spelling validation and the lowering pass re-validates concrete
    # shapes/dtypes (``pass_runner._sdpa_spelling`` /
    # ``_layer_norm_spelling``); every other spelling stays an opaque leaf.
    # Intrinsic FLOP metadata stays ``None`` on the descriptor: the causal
    # factor depends on call kwargs, which the shape-only FLOP signature
    # cannot see, and the cost model keeps its own SDPA accounting.
    # ------------------------------------------------------------------
    OpDescriptor(
        # The ATen default overload is registered alongside the F.* form
        # because torch.export graphs carry it as the call_function target;
        # it is resolved defensively so builds without it register the F.*
        # form alone.
        name="scaled_dot_product_attention",
        function_targets=_resolved_targets(
            F.scaled_dot_product_attention,
            aten=(("scaled_dot_product_attention", "default"),),
        ),
        arity=(3, None),
    ),
    OpDescriptor(
        # The functional spelling of LayerNorm. It is the only norm form with
        # an e-graph lowering (a ``layer_norm`` e-node); the ``nn.LayerNorm``
        # module spelling below stays cost-only because a lifted module would
        # have to reconstruct its parameters inside the e-graph, and the
        # export path already decomposes modules to this ATen form (census:
        # x75 at e-graph entry, module spelling x0). Mirrors the
        # ``conv2d``/``conv2d_functional`` split.
        name="layer_norm_functional",
        function_targets=_resolved_targets(
            F.layer_norm,
            aten=(("layer_norm", "default"),),
        ),
        arity=(2, 6),
        batch_equivariant=True,
    ),
    # ------------------------------------------------------------------
    # Cost-only descriptors (liftable=False): the Roofline cost model
    # classifies these targets, but they stay opaque to the e-graph
    # lifting gate. Intrinsic FLOP/memory metadata is attached only where
    # it is derivable from input shapes alone.
    # ------------------------------------------------------------------
    OpDescriptor(
        # Selection by index: no arithmetic, and the output shape depends
        # on the index argument, not on the input shape alone. Liftable only
        # for the static single-axis slices the ``slice`` e-node represents;
        # the lifting pass keeps every other index form (integer, advanced,
        # symbolic, multi-axis) opaque.
        name="getitem",
        function_targets=(operator.getitem,),
        arity=(2, 2),
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # Tuple-valued ops: each selected component lifts as a static slice
        # of the pre-split tensor (see the e-graph lifting pass). The tuple
        # itself has no tensor representation.
        name="split",
        function_targets=_resolved_targets(
            torch.split,
            aten=(("split", "Tensor"), ("split_with_sizes", "default")),
        ),
        method_names=("split",),
        arity=(2, None),
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        name="chunk",
        function_targets=_resolved_targets(
            torch.chunk, aten=(("chunk", "default"),)
        ),
        method_names=("chunk",),
        arity=(2, None),
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # Selection view the e-graph splicer emits for a static slice e-node
        # (MKT-236). Cost-only like split/chunk: registered so the cost model
        # prices every spelling (functional, method, ATen overload) as the
        # metadata-only view it is, while ``liftable=False`` keeps the
        # lifting gate's accepted set unchanged.
        name="narrow",
        function_targets=_resolved_targets(
            torch.narrow, aten=(("narrow", "default"),)
        ),
        method_names=("narrow",),
        arity=(3, 4),
        layout_only=True,
        liftable=False,
        lift_blocker="splicer_output_view",
        flops_fn=_zero_flops,
    ),
    # ------------------------------------------------------------------
    # call_module-only descriptors (module_targets, no function/method
    # call form): exactly the module types the metadata propagator shapes
    # and the Roofline cost model prices with dedicated branches. All stay
    # cost-only (``liftable=False``) at the default lifting gate; each
    # declares its exact ``lift_blocker`` from ``LIFT_BLOCKER_REASONS``.
    # The lifting pass lifts exact ``nn.Linear`` through the linear
    # descriptor's module target (and lifts Conv1d/2d/3d/ConvTranspose2d,
    # BatchNorm1d/2d, LayerNorm, and RMSNorm modules only when
    # ``unified_mode=True, allow_module_lifting=True``). Convolution and
    # normalizing modules keep their per-sample meaning under a prepended
    # batch axis (eval-mode norms use running statistics, never batch
    # statistics), so they are batch-equivariant; ``nn.MultiheadAttention``
    # interprets a prepended axis as sequence, so it is not.
    # ------------------------------------------------------------------
    OpDescriptor(
        name="conv1d",
        module_targets=(nn.Conv1d,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        name="conv2d",
        module_targets=(nn.Conv2d,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        name="conv1d_functional",
        function_targets=_resolved_targets(
            F.conv1d,
            aten=(("conv1d", "default"),),
        ),
        arity=(2, 7),
        batch_equivariant=True,
    ),
    OpDescriptor(
        # The functional spelling of a 2-D convolution. It is the only form
        # with an e-graph lowering (a ``conv2d`` e-node that the 1x1 rule
        # rewrites to a matmul); the nn.Conv2d module stays cost-only because
        # a lifted module would have to reconstruct its parameters inside the
        # e-graph.
        name="conv2d_functional",
        function_targets=_resolved_targets(
            F.conv2d,
            aten=(("conv2d", "default"),),
        ),
        arity=(2, 7),
        batch_equivariant=True,
    ),
    OpDescriptor(
        name="conv3d",
        module_targets=(nn.Conv3d,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        name="conv3d_functional",
        function_targets=_resolved_targets(
            F.conv3d,
            aten=(("conv3d", "default"),),
        ),
        arity=(2, 7),
        batch_equivariant=True,
    ),
    OpDescriptor(
        name="conv_transpose2d",
        module_targets=(nn.ConvTranspose2d,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        name="conv_transpose2d_functional",
        function_targets=_resolved_targets(
            F.conv_transpose2d,
            aten=(("conv_transpose2d", "input"),),
        ),
        arity=(2, 8),
        batch_equivariant=True,
    ),
    OpDescriptor(
        name="layer_norm",
        module_targets=(nn.LayerNorm,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        # Cost-model ready in both RooflineCostModel and Rust cost.rs; awaits
        # a module/functional lifter, extraction arm, and Python cost fallback
        # in pass_runner.py (#329).
        name="group_norm",
        module_targets=(nn.GroupNorm,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="missing_module_lifter",
    ),
    OpDescriptor(
        name="instance_norm",
        module_targets=(nn.InstanceNorm2d,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="missing_egraph_lowering",
    ),
    OpDescriptor(
        # Lifted in pass_runner.py under unified_mode=True, allow_module_lifting=True;
        # no functional rms_norm descriptor is registered yet.
        name="rms_norm",
        module_targets=(nn.RMSNorm,),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="unified_mode_only",
    ),
    OpDescriptor(
        # nn.BatchNorm1d/2d share the native_batch_norm ATen op and the
        # cost model's norm branch; nn.BatchNorm3d has no dedicated branch
        # anywhere, so it stays unregistered.
        name="batch_norm",
        module_targets=(nn.BatchNorm1d, nn.BatchNorm2d),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="functional_twin_liftable",
    ),
    OpDescriptor(
        name="batch_norm_functional",
        function_targets=_resolved_targets(
            F.batch_norm,
            aten=(("batch_norm", "default"),),
        ),
        arity=(3, 9),
        batch_equivariant=True,
    ),
    OpDescriptor(
        name="multihead_attention",
        module_targets=(nn.MultiheadAttention,),
        liftable=False,
        lift_blocker="composite_module",
    ),
    OpDescriptor(
        # MKT-301 slice 2: explicit y = Q x butterfly, inserted in counter-rotation
        # pairs where a stream nonlinearity blocks weight folding. It CHANGES element
        # values (not layout_only) and is a composite of plain ATen ops, so it stays
        # cost-only (opaque to the e-graph) like the other module spellings.
        name="fwht",
        module_targets=(FastWalshHadamard,),
        arity=(1, 1),
        batch_equivariant=True,
        liftable=False,
        lift_blocker="composite_module",
        flops_fn=_fwht_flops,
    ),
    OpDescriptor(
        # torch.cat (call_function) and the aten.cat.default overload
        # torch.export emits. Lifted as a binary ``cat`` e-node; a
        # multi-input call lowers to a left-associated chain of binary cats.
        name="cat",
        function_targets=_resolved_targets(torch.cat, aten=(("cat", "default"),)),
        arity=(1, None),
        flops_fn=_zero_flops,
    ),
    OpDescriptor(
        # torch.mean / Tensor.mean / aten.mean.dim reductions: shape-only
        # descriptors for the metadata dispatch, mirroring the cost-only
        # split/chunk precedent (the reduction constant stays a cost-model
        # decision).
        name="mean",
        function_targets=_resolved_targets(torch.mean, aten=(("mean", "dim"),)),
        method_names=("mean",),
        arity=(1, None),
        liftable=False,
        lift_blocker="missing_egraph_lowering",
    ),
    OpDescriptor(
        name="sum",
        function_targets=_resolved_targets(torch.sum, aten=(("sum", "dim_IntList"),)),
        method_names=("sum",),
        arity=(1, None),
        liftable=False,
        lift_blocker="missing_egraph_lowering",
    ),
)

# Build-time single-source-of-truth check: no call target is claimed twice.
_assert_unique_call_targets(_OP_DESCRIPTORS)

#: Canonical name -> descriptor. Immutable.
OP_REGISTRY: Final[Mapping[str, OpDescriptor]] = MappingProxyType(
    {descriptor.name: descriptor for descriptor in _OP_DESCRIPTORS}
)

#: ``call_function`` target -> descriptor (identity-keyed).
_FUNCTION_TARGETS: Final[Mapping[Any, OpDescriptor]] = MappingProxyType(
    {
        target: descriptor
        for descriptor in _OP_DESCRIPTORS
        for target in descriptor.function_targets
    }
)

#: ``call_method`` name -> descriptor.
_METHOD_NAMES: Final[Mapping[str, OpDescriptor]] = MappingProxyType(
    {
        name: descriptor
        for descriptor in _OP_DESCRIPTORS
        for name in descriptor.method_names
    }
)

#: Exact ``call_module`` module type -> descriptor.
_MODULE_TARGETS: Final[Mapping[type[nn.Module], OpDescriptor]] = MappingProxyType(
    {
        module_type: descriptor
        for descriptor in _OP_DESCRIPTORS
        for module_type in descriptor.module_targets
    }
)

#: Every spelling of the grid-sampler op: eager ``F.grid_sample`` plus the
#: ATen overloads ``torch.export`` emits (the generic ``grid_sampler``
#: composite with integer interpolation/padding modes, and the rank-specific
#: ``grid_sampler_2d``/``grid_sampler_3d`` forms). Resolved defensively so a
#: build without an overload registers the remaining spellings. The metadata
#: propagator, the cost model, and the multi-stream vectorizer key on this
#: tuple so exported VLA graphs route into the same grid-sample path as
#: eager ``F.grid_sample`` calls.
GRID_SAMPLE_TARGETS: Final[tuple[Any, ...]] = tuple(
    target
    for target in (
        F.grid_sample,
        _aten_overload("grid_sampler", "default"),
        _aten_overload("grid_sampler_2d", "default"),
        _aten_overload("grid_sampler_3d", "default"),
    )
    if target is not None
)


def lookup_op(
    node: object, modules: Mapping[str, nn.Module] | None = None
) -> OpDescriptor | None:
    """Return the canonical descriptor for an FX node's call target, or ``None``.

    Pure registry lookup: ``call_function`` targets are matched by identity
    (exactly like the previous ``target in (...)`` gate), ``call_method``
    targets by name, and ``call_module`` targets by exact module-type identity
    through the caller's module table (``modules`` is only consulted for
    ``call_module`` nodes; a target that resolves to no module stays unknown).
    Keyword-bearing nodes and ``arity`` are deliberately NOT consulted here --
    rejecting exotic kwargs is lifting-pass policy and stays in
    ``_is_algebraic_node``.
    """
    if not isinstance(node, fx.Node):
        return None
    if node.op == "call_function":
        try:
            return _FUNCTION_TARGETS.get(node.target)
        except TypeError:
            # Unhashable call targets cannot be created through the FX Graph
            # API on current torch, but the previous tuple-membership gate
            # treated any that appeared as unknown ops; keep that behaviour.
            return None
    if node.op == "call_method":
        # fx.Node.__init__ validates call_method targets to be str on current
        # torch; mirror the function branch's guard so a node violating the
        # contract (or an unhashable one) falls through to unknown instead of
        # crashing, matching the previous tuple-membership gate.
        try:
            return _METHOD_NAMES.get(node.target)
        except TypeError:
            return None
    if node.op == "call_module":
        if modules is None:
            return None
        module = modules.get(str(node.target))
        if module is None:
            return None
        return _MODULE_TARGETS.get(type(module))
    return None


def lookup_module_op(module: nn.Module | None) -> OpDescriptor | None:
    """Return the descriptor for a module instance, accepting subclasses.

    ``lookup_op`` matches ``call_module`` targets by exact module-type identity
    because that is the lifting gate's contract: the e-graph lowers a real
    ``nn.Linear``, and a subclass (for example
    ``torch.nn.modules.linear.NonDynamicallyQuantizableLinear``) has no
    lowering. Metadata propagation only needs a module's shape semantics, which
    a subclass inherits, so this resolver walks the MRO and returns the
    most-derived registered base instead of silently dropping the subclass's
    features. The cost model does not consult this resolver: it classifies
    module instances with ``isinstance``, so subclasses are already priced.

    ``None`` (an unresolved ``call_module`` target) stays unknown.
    """
    if module is None:
        return None
    for module_type in type(module).__mro__:
        descriptor = _MODULE_TARGETS.get(module_type)
        if descriptor is not None:
            return descriptor
    return None
