# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Declarative e-graph rule specification (MKT-1386 spike).

A :class:`RuleSpec` is the single source for one rewrite rule: a typed
left-hand side, conjunctive meta guards, optional attribute scan, and a
right-hand side action.  ``scripts/generate_egraph_rules.py`` compiles these
specifications into both the Python reference rules
(:mod:`markat.egraph.generated_rules`) and the Rust rules
(``crates/markat-egraph/src/generated_rules.rs``) so the two engines cannot
drift on the rules covered here.

The DSL is deliberately closed: guard predicates, transforms, attribute
kinds, meta kinds, and conditional predicates are named registries.  The
validator rejects anything outside them loudly instead of emitting a
best-effort translation.  Known unrepresentable classes (multi-root
conjuncts, slot-algebra layout rules, tensor-constant bounds algebra such
as ``add_const_assoc``/``mul_const_assoc``, and computed-shape contraction
rules) are rejected or absent by design; see the spike evidence in the
pull request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from markat.egraph.core import PatOp, PatVar, Pattern

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SoundnessTier(Enum):
    """Static soundness classification carried by every rule (EPIC 13)."""

    BITWISE_EXACT = "bitwise_exact"
    REAL_EXACT_FP_BOUNDED = "real_exact_fp_bounded"
    QUANTIZATION_APPROXIMATION = "quantization_approximation"


@dataclass(frozen=True)
class PatternSpec:
    """One node of a left-hand-side pattern: an operator or a variable."""

    op: str | None = None
    var: str | None = None
    args: tuple[PatternSpec, ...] = ()


def V(name: str) -> PatternSpec:
    """Pattern variable constructor for readable specifications."""

    return PatternSpec(var=name)


def O(op: str, *args: PatternSpec) -> PatternSpec:
    """Pattern operator constructor for readable specifications."""

    return PatternSpec(op=op, args=args)


@dataclass(frozen=True)
class AttrSpec:
    """Attribute extraction declared by a scan conjunct.

    ``kind`` is ``int``, ``int_tuple``, or ``any``.  A scanned node is
    well-formed for the rule only when it carries exactly as many
    attributes as the spec declares and each attribute has the declared
    kind; malformed nodes are skipped identically by both engines.
    """

    kind: str
    name: str


@dataclass(frozen=True)
class ScanSpec:
    """Node-scan conjunct over the matched class and its first child class.

    The outer node is scanned in the matched (root) class; when
    ``inner_op`` is set, nodes of that operator are scanned in the class
    of the outer node's first argument.  This mirrors the node re-scan
    the hand-written attribute rules perform because the core pattern
    language does not bind attributes.
    """

    outer_op: str
    outer_attrs: tuple[AttrSpec, ...] = ()
    inner_op: str | None = None
    inner_attrs: tuple[AttrSpec, ...] = ()


@dataclass(frozen=True)
class TransformSpec:
    """Named computed binding over scanned attributes (e.g. permutation composition)."""

    name: str
    result: str
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class GuardSpec:
    """One conjunctive guard: a registered predicate over bound variables."""

    predicate: str
    var: str | None = None
    var2: str | None = None
    value: float | int | None = None
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class AttrValueSpec:
    """One right-hand-side attribute entry of a constructed node."""

    kind: str
    name: str | None = None
    value: float | int | None = None


@dataclass(frozen=True)
class MetaSpec:
    """How the metadata of a constructed node is derived."""

    kind: str
    var: str | None = None
    var2: str | None = None
    value: float | None = None


@dataclass(frozen=True)
class ConstructStep:
    """One node construction in a right-hand-side sequence."""

    temp: str
    op: str
    args: tuple[str, ...] = ()
    attrs: tuple[AttrValueSpec, ...] = ()
    meta: MetaSpec = MetaSpec(kind="cid_meta")


@dataclass(frozen=True)
class RhsSpec:
    """Right-hand-side action: return a variable, construct a sequence, or branch."""

    kind: str
    var: str | None = None
    steps: tuple[ConstructStep, ...] = ()
    predicate: str | None = None
    predicate_var: str | None = None
    predicate_args: tuple[str, ...] = ()
    then_rhs: RhsSpec | None = None
    else_rhs: RhsSpec | None = None


def _return(var: str) -> RhsSpec:
    return RhsSpec(kind="return_var", var=var)


def _construct(*steps: ConstructStep) -> RhsSpec:
    return RhsSpec(kind="construct_seq", steps=steps)


@dataclass(frozen=True)
class RuleSpec:
    """One declarative rewrite rule definition."""

    name: str
    tier: SoundnessTier
    lhs_conjuncts: tuple[PatternSpec, ...]
    guards: tuple[GuardSpec, ...] = ()
    rhs: RhsSpec | None = None
    scan: ScanSpec | None = None
    transforms: tuple[TransformSpec, ...] = ()


# -- Closed registries: the validator and both code generators share these. --

#: Guard predicate -> (requires a literal ``value``, number of attribute args).
GUARD_PREDICATES: dict[str, tuple[bool, int]] = {
    "scalar_close": (True, 0),
    "scalar_zero_sign": (True, 0),
    "not_complex": (False, 0),
    "identity_preserves_dtype": (False, 0),
    "sub_self_preserves_dtype": (False, 0),
    "cid_shape_is_scalar": (False, 0),
    "shape_equal_all_int": (False, 0),
    "shape_len2": (False, 0),
    "shapes_equal_len2": (False, 0),
    "normalized_transpose_axes_equal": (False, 4),
    "transpose_axes_mod2_pair": (False, 2),
}

#: Conditional right-hand-side predicates: name -> number of attribute/transform args.
CONDITIONAL_PREDICATES: dict[str, int] = {
    "permutation_is_identity": 1,
    "base_shape_equals_cid_shape": 0,
}

#: Named transforms over scanned attributes: name -> arity.
TRANSFORMS: dict[str, int] = {"compose_permutations": 2}

#: Attribute extraction kinds.
ATTR_KINDS = frozenset({"int", "int_tuple", "any"})

#: Right-hand-side attribute entry kinds.
ATTR_VALUE_KINDS = frozenset({"const_int", "const_float", "attr_var", "transform_result"})

#: Constructed-node metadata kinds.
META_KINDS = frozenset({"cid_meta", "const_scalar", "var_const_and", "swapped_shape"})


class RuleSpecError(ValueError):
    """Raised when a rule specification cannot be translated to both engines."""


def _pattern_vars(pattern: PatternSpec, rule: str) -> set[str]:
    if (pattern.op is None) == (pattern.var is None):
        raise RuleSpecError(f"{rule}: pattern node needs exactly one of op/var: {pattern!r}")
    if pattern.var is not None:
        if not _VAR_RE.match(pattern.var) or pattern.args:
            raise RuleSpecError(f"{rule}: malformed pattern variable {pattern!r}")
        return {pattern.var}
    if not _NAME_RE.match(pattern.op or ""):
        raise RuleSpecError(f"{rule}: malformed pattern operator {pattern!r}")
    bound: set[str] = set()
    for arg in pattern.args:
        bound |= _pattern_vars(arg, rule)
    return bound


def _validate_attrs(attrs: tuple[AttrSpec, ...], rule: str, taken: set[str]) -> set[str]:
    bound: set[str] = set()
    for attr in attrs:
        if attr.kind not in ATTR_KINDS:
            raise RuleSpecError(f"{rule}: unknown attribute kind {attr.kind!r}")
        if not _VAR_RE.match(attr.name) or attr.name in taken or attr.name in bound:
            raise RuleSpecError(f"{rule}: attribute name collision {attr.name!r}")
        bound.add(attr.name)
    return bound


def _validate_guard(
    guard: GuardSpec, rule: str, bound: set[str], attr_bound: set[str]
) -> None:
    if guard.predicate not in GUARD_PREDICATES:
        raise RuleSpecError(f"{rule}: unknown guard predicate {guard.predicate!r}")
    requires_value, n_args = GUARD_PREDICATES[guard.predicate]
    if requires_value and guard.value is None:
        raise RuleSpecError(f"{rule}: guard {guard.predicate!r} requires a value")
    if not requires_value and guard.value is not None:
        raise RuleSpecError(f"{rule}: guard {guard.predicate!r} takes no value")
    if len(guard.args) != n_args:
        raise RuleSpecError(f"{rule}: guard {guard.predicate!r} needs {n_args} args")
    for arg in guard.args:
        if arg not in attr_bound:
            raise RuleSpecError(f"{rule}: guard arg {arg!r} is not a scanned attribute")
    if guard.predicate == "cid_shape_is_scalar":
        if guard.var is not None or guard.var2 is not None:
            raise RuleSpecError(f"{rule}: cid_shape_is_scalar takes no variable")
        return
    if guard.var is None and n_args > 0:
        return
    if guard.var is None or guard.var not in bound:
        raise RuleSpecError(f"{rule}: guard var {guard.var!r} is not bound by the LHS")
    if guard.predicate == "shapes_equal_len2" and (guard.var2 is None or guard.var2 not in bound):
        raise RuleSpecError(f"{rule}: guard var2 {guard.var2!r} is not bound by the LHS")


def _validate_meta(meta: MetaSpec, rule: str, available: set[str]) -> None:
    if meta.kind not in META_KINDS:
        raise RuleSpecError(f"{rule}: unknown meta kind {meta.kind!r}")
    if meta.kind in ("var_const_and", "swapped_shape"):
        if meta.var is None or meta.var not in available:
            raise RuleSpecError(f"{rule}: meta var {meta.var!r} is not available")
    if meta.kind == "var_const_and" and (meta.var2 is None or meta.var2 not in available):
        raise RuleSpecError(f"{rule}: meta var2 {meta.var2!r} is not available")
    if meta.kind == "const_scalar" and meta.value is None:
        raise RuleSpecError(f"{rule}: const_scalar meta requires a value")
    if meta.kind != "const_scalar" and meta.value is not None:
        raise RuleSpecError(f"{rule}: meta kind {meta.kind!r} takes no value")


def _validate_rhs(
    rhs: RhsSpec | None, rule: str, bound: set[str], attr_bound: set[str], scope: str
) -> None:
    if rhs is None:
        raise RuleSpecError(f"{rule}: missing right-hand side ({scope})")
    if rhs.kind == "return_var":
        if rhs.var is None or rhs.var not in bound:
            raise RuleSpecError(f"{rule}: RHS returns unbound variable {rhs.var!r}")
        return
    if rhs.kind == "conditional":
        if rhs.predicate not in CONDITIONAL_PREDICATES:
            raise RuleSpecError(f"{rule}: unknown conditional predicate {rhs.predicate!r}")
        if len(rhs.predicate_args) != CONDITIONAL_PREDICATES[rhs.predicate]:
            raise RuleSpecError(f"{rule}: conditional {rhs.predicate!r} arg count mismatch")
        for arg in rhs.predicate_args:
            if arg not in attr_bound:
                raise RuleSpecError(f"{rule}: conditional arg {arg!r} is not bound")
        if rhs.predicate == "base_shape_equals_cid_shape" and rhs.predicate_var not in bound:
            raise RuleSpecError(f"{rule}: conditional var {rhs.predicate_var!r} is not bound")
        _validate_rhs(rhs.then_rhs, rule, bound, attr_bound, "then")
        _validate_rhs(rhs.else_rhs, rule, bound, attr_bound, "else")
        return
    if rhs.kind != "construct_seq" or not rhs.steps:
        raise RuleSpecError(f"{rule}: unknown or empty RHS kind {rhs.kind!r}")
    available = set(bound)
    for step in rhs.steps:
        if not _VAR_RE.match(step.temp) or step.temp in bound or step.temp in available - bound:
            raise RuleSpecError(f"{rule}: construction temp collision {step.temp!r}")
        if not _NAME_RE.match(step.op):
            raise RuleSpecError(f"{rule}: malformed constructed op {step.op!r}")
        for arg in step.args:
            if arg not in available:
                raise RuleSpecError(f"{rule}: constructed arg {arg!r} is not available")
        for attr in step.attrs:
            if attr.kind not in ATTR_VALUE_KINDS:
                raise RuleSpecError(f"{rule}: unknown RHS attribute kind {attr.kind!r}")
            if attr.kind in ("attr_var", "transform_result") and attr.name not in attr_bound:
                raise RuleSpecError(f"{rule}: RHS attribute {attr.name!r} is not bound")
            if attr.kind in ("const_int", "const_float") and attr.value is None:
                raise RuleSpecError(f"{rule}: RHS attribute {attr.kind!r} requires a value")
        _validate_meta(step.meta, rule, available)
        available.add(step.temp)


def validate_spec(spec: RuleSpec) -> None:
    """Reject a rule specification that cannot be translated identically.

    Raises :class:`RuleSpecError` naming the first defect.  This is the
    loud-failure path the spike requires: an untranslatable rule must
    never silently degrade to a partial hand port.
    """

    rule = spec.name or "<unnamed>"
    if not _NAME_RE.match(spec.name):
        raise RuleSpecError(f"{rule}: malformed rule name {spec.name!r}")
    if not isinstance(spec.tier, SoundnessTier):
        raise RuleSpecError(f"{rule}: unknown soundness tier {spec.tier!r}")
    if len(spec.lhs_conjuncts) != 1:
        raise RuleSpecError(
            f"{rule}: spike translator supports exactly one LHS conjunct, "
            f"got {len(spec.lhs_conjuncts)} (multi-root conjuncts are deferred)"
        )
    lhs = spec.lhs_conjuncts[0]
    bound = _pattern_vars(lhs, rule)
    if lhs.op is None:
        raise RuleSpecError(f"{rule}: LHS root must be an operator pattern")
    attr_bound: set[str] = set()
    if spec.scan is not None:
        scan = spec.scan
        if scan.outer_op != lhs.op:
            raise RuleSpecError(f"{rule}: scan outer op {scan.outer_op!r} != LHS root {lhs.op!r}")
        attr_bound |= _validate_attrs(scan.outer_attrs, rule, bound)
        if scan.inner_op is not None:
            if not lhs.args or lhs.args[0].op != scan.inner_op:
                raise RuleSpecError(f"{rule}: scan inner op does not match LHS child")
            attr_bound |= _validate_attrs(scan.inner_attrs, rule, bound | attr_bound)
        elif scan.inner_attrs:
            raise RuleSpecError(f"{rule}: inner attributes without an inner scan op")
    for transform in spec.transforms:
        if transform.name not in TRANSFORMS:
            raise RuleSpecError(f"{rule}: unknown transform {transform.name!r}")
        if len(transform.args) != TRANSFORMS[transform.name]:
            raise RuleSpecError(f"{rule}: transform {transform.name!r} arg count mismatch")
        for arg in transform.args:
            if arg not in attr_bound:
                raise RuleSpecError(f"{rule}: transform arg {arg!r} is not a scanned attribute")
        if not _VAR_RE.match(transform.result) or transform.result in bound | attr_bound:
            raise RuleSpecError(f"{rule}: transform result collision {transform.result!r}")
        attr_bound.add(transform.result)
    for guard in spec.guards:
        _validate_guard(guard, rule, bound, attr_bound)
    _validate_rhs(spec.rhs, rule, bound, attr_bound, "root")


def validate_theory(specs: tuple[RuleSpec, ...] | list[RuleSpec]) -> None:
    """Validate a whole theory: every spec valid, names unique."""

    seen: set[str] = set()
    for spec in specs:
        if spec.name in seen:
            raise RuleSpecError(f"duplicate rule name {spec.name!r}")
        seen.add(spec.name)
        validate_spec(spec)


def pattern_of(pattern: PatternSpec) -> Pattern:
    """Convert a specification pattern to a core engine pattern (attrs not bound)."""

    if pattern.var is not None:
        return PatVar(pattern.var)
    return PatOp(pattern.op or "", tuple(pattern_of(arg) for arg in pattern.args))


# -- The fifteen spike specifications, in handwritten canonical order. -------
#
# Guard-complexity spread: unconditional identities (double_neg,
# redundant_contiguous), scalar signed-zero / scalar-close folds with the
# dtype-preservation and complex refusals (the add_zero/mul_one class),
# shape/result guards (sub_self, reshape_identity), the attribute-scan
# family (transpose_involution, permute_composition, reshape_collapse,
# transpose_matmul_duality), and one multi-subpattern branch merge with an
# intermediate construction (matmul_branch_merge).  The remaining 42
# handwritten rules are deferred: layout slot algebra, tensor-constant
# bounds folds, slice/conv/concat scans, and affine chains need DSL
# extensions the spike deliberately does not invent.

_BITWISE = SoundnessTier.BITWISE_EXACT
_FP_BOUNDED = SoundnessTier.REAL_EXACT_FP_BOUNDED

_X, _Y, _Z = V("x"), V("y"), V("z")


def _identity_guards(zero_sign: int | None = None, close: bool = False) -> tuple[GuardSpec, ...]:
    guards: list[GuardSpec] = []
    if zero_sign is not None:
        guards.append(GuardSpec("scalar_zero_sign", var="y", value=zero_sign))
    if close:
        guards.append(GuardSpec("scalar_close", var="y", value=1.0))
    guards.append(GuardSpec("not_complex", var="x"))
    guards.append(GuardSpec("identity_preserves_dtype", var="x"))
    return tuple(guards)


def _cid_meta() -> MetaSpec:
    return MetaSpec(kind="cid_meta")


SPIKE_SPECS: tuple[RuleSpec, ...] = (
    RuleSpec(
        "add_zero_right", _BITWISE, (O("add", _X, _Y),),
        guards=_identity_guards(zero_sign=-1), rhs=_return("x"),
    ),
    RuleSpec(
        "add_zero_left", _BITWISE, (O("add", _Y, _X),),
        guards=_identity_guards(zero_sign=-1), rhs=_return("x"),
    ),
    RuleSpec(
        "sub_zero", _BITWISE, (O("sub", _X, _Y),),
        guards=_identity_guards(zero_sign=1), rhs=_return("x"),
    ),
    RuleSpec(
        "sub_self", _FP_BOUNDED, (O("sub", _X, _X),),
        guards=(
            GuardSpec("cid_shape_is_scalar"),
            GuardSpec("sub_self_preserves_dtype", var="x"),
        ),
        rhs=_construct(
            ConstructStep(
                "result", "scalar", (),
                attrs=(AttrValueSpec("const_float", value=0.0),),
                meta=MetaSpec("const_scalar", value=0.0),
            )
        ),
    ),
    RuleSpec(
        "mul_one_right", _BITWISE, (O("mul", _X, _Y),),
        guards=_identity_guards(close=True), rhs=_return("x"),
    ),
    RuleSpec(
        "mul_one_left", _BITWISE, (O("mul", _Y, _X),),
        guards=_identity_guards(close=True), rhs=_return("x"),
    ),
    RuleSpec(
        "div_one", _BITWISE, (O("div", _X, _Y),),
        guards=_identity_guards(close=True), rhs=_return("x"),
    ),
    RuleSpec("double_neg", _BITWISE, (O("neg", O("neg", _X)),), rhs=_return("x")),
    RuleSpec(
        "redundant_contiguous", _BITWISE, (O("contiguous", _X),), rhs=_return("x")
    ),
    RuleSpec(
        "reshape_identity", _BITWISE, (O("reshape", _X),),
        guards=(GuardSpec("shape_equal_all_int", var="x"),), rhs=_return("x"),
    ),
    RuleSpec(
        "transpose_involution", _BITWISE,
        (O("transpose", O("transpose", _X)),),
        guards=(
            GuardSpec(
                "normalized_transpose_axes_equal", var="x",
                args=("d_inner0", "d_inner1", "d_outer0", "d_outer1"),
            ),
        ),
        rhs=_return("x"),
        scan=ScanSpec(
            "transpose",
            outer_attrs=(AttrSpec("int", "d_outer0"), AttrSpec("int", "d_outer1")),
            inner_op="transpose",
            inner_attrs=(AttrSpec("int", "d_inner0"), AttrSpec("int", "d_inner1")),
        ),
    ),
    RuleSpec(
        "permute_composition", _BITWISE,
        (O("permute", O("permute", _X)),),
        rhs=RhsSpec(
            kind="conditional", predicate="permutation_is_identity",
            predicate_args=("composed",),
            then_rhs=_return("x"),
            else_rhs=_construct(
                ConstructStep(
                    "result", "permute", ("x",),
                    attrs=(AttrValueSpec("transform_result", name="composed"),),
                    meta=_cid_meta(),
                )
            ),
        ),
        scan=ScanSpec(
            "permute",
            outer_attrs=(AttrSpec("int_tuple", "p_outer"),),
            inner_op="permute",
            inner_attrs=(AttrSpec("int_tuple", "p_inner"),),
        ),
        transforms=(
            TransformSpec("compose_permutations", "composed", ("p_inner", "p_outer")),
        ),
    ),
    RuleSpec(
        "reshape_collapse", _BITWISE,
        (O("reshape", O("reshape", _X)),),
        rhs=RhsSpec(
            kind="conditional", predicate="base_shape_equals_cid_shape",
            predicate_var="x",
            then_rhs=_return("x"),
            else_rhs=_construct(
                ConstructStep(
                    "result", "reshape", ("x",),
                    attrs=(AttrValueSpec("attr_var", name="target_shape"),),
                    meta=_cid_meta(),
                )
            ),
        ),
        scan=ScanSpec(
            "reshape",
            outer_attrs=(AttrSpec("any", "target_shape"),),
            inner_op="reshape",
        ),
    ),
    RuleSpec(
        "transpose_matmul_duality", _BITWISE,
        (O("transpose", O("matmul", _X, _Y)),),
        guards=(
            GuardSpec("shape_len2", var="x"),
            GuardSpec("shape_len2", var="y"),
            GuardSpec("transpose_axes_mod2_pair", args=("d0", "d1")),
        ),
        rhs=_construct(
            ConstructStep(
                "ty", "transpose", ("y",),
                attrs=(AttrValueSpec("const_int", value=0), AttrValueSpec("const_int", value=1)),
                meta=MetaSpec("swapped_shape", var="y"),
            ),
            ConstructStep(
                "tx", "transpose", ("x",),
                attrs=(AttrValueSpec("const_int", value=0), AttrValueSpec("const_int", value=1)),
                meta=MetaSpec("swapped_shape", var="x"),
            ),
            ConstructStep("result", "matmul", ("ty", "tx"), meta=_cid_meta()),
        ),
        scan=ScanSpec(
            "transpose",
            outer_attrs=(AttrSpec("int", "d0"), AttrSpec("int", "d1")),
        ),
    ),
    RuleSpec(
        "matmul_branch_merge", _FP_BOUNDED,
        (O("add", O("matmul", _X, _Y), O("matmul", _X, _Z)),),
        guards=(GuardSpec("shapes_equal_len2", var="y", var2="z"),),
        rhs=_construct(
            ConstructStep(
                "apb", "add", ("y", "z"),
                meta=MetaSpec("var_const_and", var="y", var2="z"),
            ),
            ConstructStep("result", "matmul", ("x", "apb"), meta=_cid_meta()),
        ),
    ),
)

validate_theory(SPIKE_SPECS)
