#!/usr/bin/env python3
"""Compile ``theory_dsl.SPIKE_SPECS`` into the generated Python and Rust rules.

The generator is the spike's measured cost center: every guard predicate,
transform, attribute kind, and metadata kind needs one Python template and
one Rust template here.  Adding a rule that only recombines existing
registries is a one-spec edit in ``theory_dsl.py``; adding a new registry
entry costs one template pair in this file.  Output is deterministic:
spec order is the handwritten canonical order and no set iteration leaks
into the emitted text.

Usage:
    python scripts/generate_egraph_rules.py           # rewrite both files
    python scripts/generate_egraph_rules.py --check   # fail if either drifted
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from markat.egraph.theory_dsl import (  # noqa: E402
    SPIKE_SPECS,
    ConstructStep,
    GuardSpec,
    MetaSpec,
    PatternSpec,
    RuleSpec,
    RhsSpec,
    validate_theory,
)

PY_PATH = ROOT / "src" / "markat" / "egraph" / "generated_rules.py"
RS_PATH = ROOT / "crates" / "markat-egraph" / "src" / "generated_rules.rs"

PY_HELPERS = '''
def _dtype_tag(dtype: object) -> str:
    tag = str(dtype)
    return tag[len("torch."):] if tag.startswith("torch.") else tag


def _known_dtype_tag(dtype: object) -> str:
    if dtype is None:
        return ""
    return _dtype_tag(dtype)


def _is_scalar_close(meta: ClassMeta, target: float) -> bool:
    return meta.scalar_val is not None and abs(float(meta.scalar_val) - target) <= 1e-9


def _scalar_zero_sign(meta: ClassMeta) -> int:
    if meta.scalar_val is None:
        return 0
    value = float(meta.scalar_val)
    if value != 0.0:
        return 0
    return -1 if math.copysign(1.0, value) < 0.0 else 1


def _is_complex_meta(meta: ClassMeta) -> bool:
    return _dtype_tag(meta.dtype) in ("complex64", "complex128")


def _identity_preserves_dtype(eg: EGraph, cid: int, x: int) -> bool:
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    x_tag = _known_dtype_tag(eg.classes[x].meta.dtype)
    return (
        bool(result_tag)
        and result_tag == x_tag
        and eg.classes[x].meta.shape == eg.classes[cid].meta.shape
    )


def _sub_self_preserves_dtype(eg: EGraph, cid: int, x: int) -> bool:
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    x_tag = _known_dtype_tag(eg.classes[x].meta.dtype)
    return result_tag in _FLOAT_DTYPES and result_tag == x_tag


_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64"})


def _shape_len2(shape: tuple[Any, ...] | None) -> bool:
    return shape is not None and len(shape) == 2


def _shapes_equal_len2(
    first: tuple[Any, ...] | None, second: tuple[Any, ...] | None
) -> bool:
    return first is not None and first == second and len(first) == 2


def _shape_equal_all_int(base_shape: Any, out_shape: Any) -> bool:
    return (
        base_shape is not None
        and out_shape is not None
        and base_shape == out_shape
        and all(isinstance(dim, int) for dim in base_shape)
    )


def _normalize_axis(dim: int, ndim: int) -> int:
    return dim if dim >= 0 else ndim + dim


def _transpose_axes_match(
    base_shape: Any, inner: tuple[int, int], outer: tuple[int, int]
) -> bool:
    ndim = len(base_shape) if base_shape is not None else 0
    if ndim > 0:
        inner_axes = {_normalize_axis(inner[0], ndim), _normalize_axis(inner[1], ndim)}
        outer_axes = {_normalize_axis(outer[0], ndim), _normalize_axis(outer[1], ndim)}
        return inner_axes == outer_axes
    return {inner[0], inner[1]} == {outer[0], outer[1]}


def _transpose_axes_mod2_pair(d0: int, d1: int) -> bool:
    return {d0 % 2, d1 % 2} == {0, 1}


def _int_pair_attrs(node: ENode) -> tuple[int, int] | None:
    if len(node.attrs) != 2:
        return None
    d0, d1 = node.attrs
    if isinstance(d0, bool) or not isinstance(d0, int):
        return None
    if isinstance(d1, bool) or not isinstance(d1, int):
        return None
    return (d0, d1)


def _int_tuple_attr(node: ENode) -> tuple[int, ...] | None:
    if len(node.attrs) != 1:
        return None
    values = node.attrs[0]
    if not isinstance(values, tuple):
        return None
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
    return values


def _compose_permutations(
    first: tuple[int, ...], second: tuple[int, ...]
) -> tuple[int, ...] | None:
    if len(first) != len(second):
        return None
    composed: list[int] = []
    for index in second:
        if index < 0 or index >= len(first):
            return None
        composed.append(first[index])
    return tuple(composed)
'''

RS_HELPERS = r'''
use crate::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use crate::ematching::{subst_get, Pattern, Subst};

fn meta(eg: &mut EGraph, cid: usize) -> ClassMeta {
    eg.meta(cid).clone()
}

fn dtype_tag_of(dtype: &Option<String>) -> &str {
    dtype
        .as_deref()
        .map(|d| d.strip_prefix("torch.").unwrap_or(d))
        .unwrap_or("")
}

fn known_dtype_tag_of(dtype: &Option<String>) -> &str {
    dtype_tag_of(dtype)
}

fn is_complex_meta(meta: &ClassMeta) -> bool {
    matches!(dtype_tag_of(&meta.dtype), "complex64" | "complex128")
}

fn scalar_close(value: Option<f64>, target: f64) -> bool {
    match value {
        Some(scalar) => (scalar - target).abs() <= 1e-9,
        None => false,
    }
}

fn scalar_zero_sign(value: Option<f64>) -> i32 {
    match value {
        Some(scalar) if scalar == 0.0 => {
            if scalar.is_sign_negative() {
                -1
            } else {
                1
            }
        }
        _ => 0,
    }
}

fn identity_preserves_dtype(eg: &mut EGraph, cid: usize, x: usize) -> bool {
    let result_tag = known_dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let x_tag = known_dtype_tag_of(&meta(eg, x).dtype).to_string();
    !result_tag.is_empty() && result_tag == x_tag && meta(eg, x).shape == meta(eg, cid).shape
}

fn sub_self_preserves_dtype(eg: &mut EGraph, cid: usize, x: usize) -> bool {
    let result_tag = known_dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let x_tag = known_dtype_tag_of(&meta(eg, x).dtype).to_string();
    matches!(
        result_tag.as_str(),
        "float16" | "bfloat16" | "float32" | "float64"
    ) && result_tag == x_tag
}

fn shape_len2(shape: &Option<Vec<Dim>>) -> bool {
    matches!(shape, Some(dims) if dims.len() == 2)
}

fn shapes_equal_len2(first: &Option<Vec<Dim>>, second: &Option<Vec<Dim>>) -> bool {
    matches!(first, Some(dims) if Some(dims) == second.as_ref() && dims.len() == 2)
}

fn shape_equal_all_int(base: &Option<Vec<Dim>>, out: &Option<Vec<Dim>>) -> bool {
    match (base, out) {
        (Some(base_dims), Some(out_dims)) => {
            base_dims == out_dims
                && base_dims.iter().all(|dim| matches!(dim, Dim::Int(_)))
        }
        _ => false,
    }
}

fn normalize_axis(dim: i64, ndim: i64) -> i64 {
    if dim >= 0 {
        dim
    } else {
        ndim + dim
    }
}

fn transpose_axes_match(base: &Option<Vec<Dim>>, inner: (i64, i64), outer: (i64, i64)) -> bool {
    let ndim = base.as_ref().map(Vec::len).unwrap_or(0) as i64;
    if ndim > 0 {
        let inner_first = normalize_axis(inner.0, ndim);
        let inner_second = normalize_axis(inner.1, ndim);
        let outer_first = normalize_axis(outer.0, ndim);
        let outer_second = normalize_axis(outer.1, ndim);
        (inner_first == outer_first && inner_second == outer_second)
            || (inner_first == outer_second && inner_second == outer_first)
    } else {
        (inner.0 == outer.0 && inner.1 == outer.1) || (inner.0 == outer.1 && inner.1 == outer.0)
    }
}

fn transpose_axes_mod2_pair(d0: i64, d1: i64) -> bool {
    let first = d0.rem_euclid(2);
    let second = d1.rem_euclid(2);
    (first == 0 && second == 1) || (first == 1 && second == 0)
}

fn int_pair_attrs(node: &ENode) -> Option<(i64, i64)> {
    if node.attrs.len() != 2 {
        return None;
    }
    Some((node.attrs[0].as_int()?, node.attrs[1].as_int()?))
}

fn int_tuple_attr(node: &ENode) -> Option<Vec<i64>> {
    if node.attrs.len() != 1 {
        return None;
    }
    node.attrs[0].as_int_tuple()
}

fn compose_permutations(first: &[i64], second: &[i64]) -> Option<Vec<i64>> {
    if first.len() != second.len() {
        return None;
    }
    let mut composed = Vec::with_capacity(second.len());
    for index in second {
        let position = usize::try_from(*index).ok()?;
        composed.push(*first.get(position)?);
    }
    Some(composed)
}

fn add_node(eg: &mut EGraph, op: &str, args: Vec<usize>, meta: ClassMeta) -> usize {
    eg.add(ENode::new(op, args, Vec::new()), Some(meta))
}

fn add_node_attrs(
    eg: &mut EGraph,
    op: &str,
    args: Vec<usize>,
    attrs: Vec<Attr>,
    meta: ClassMeta,
) -> usize {
    eg.add(ENode::new(op, args, attrs), Some(meta))
}

fn tuple_attr(values: Vec<i64>) -> Attr {
    Attr::Tuple(values.into_iter().map(Attr::Int).collect())
}
'''



def _fail(message: str) -> None:
    raise SystemExit(f"generate_egraph_rules: {message}")


# -- Shared spec walks ---------------------------------------------------------


def _pattern_vars_in_order(pattern: PatternSpec, out: list[str]) -> None:
    if pattern.var is not None:
        if pattern.var not in out:
            out.append(pattern.var)
        return
    for arg in pattern.args:
        _pattern_vars_in_order(arg, out)


def _pattern_var_counts(pattern: PatternSpec, out: dict[str, int]) -> None:
    if pattern.var is not None:
        out[pattern.var] = out.get(pattern.var, 0) + 1
        return
    for arg in pattern.args:
        _pattern_var_counts(arg, out)


def _needed_vars(spec: RuleSpec) -> list[str]:
    """Bound variables referenced by guards, right-hand side, or meta specs."""

    order: list[str] = []
    _pattern_vars_in_order(spec.lhs_conjuncts[0], order)
    needed: list[str] = []

    def note(name: str | None) -> None:
        if name is not None and name in order and name not in needed:
            needed.append(name)

    def walk_rhs(rhs: RhsSpec | None) -> None:
        if rhs is None:
            return
        note(rhs.var)
        note(rhs.predicate_var)
        for step in rhs.steps:
            for arg in step.args:
                note(arg)
            note(step.meta.var)
            note(step.meta.var2)
        walk_rhs(rhs.then_rhs)
        walk_rhs(rhs.else_rhs)

    for guard in spec.guards:
        note(guard.var)
        note(guard.var2)
    if spec.scan is not None:
        # Scan RHS return_var refers to the innermost pattern variable.
        walk_rhs(spec.rhs)
        if spec.rhs is not None and spec.rhs.kind == "return_var":
            note(spec.rhs.var)
    else:
        walk_rhs(spec.rhs)
    return [name for name in order if name in needed]


def _py_pattern(pattern: PatternSpec) -> str:
    if pattern.var is not None:
        return f'PatVar("{pattern.var}")'
    if not pattern.args:
        return f'PatOp("{pattern.op}", ())'
    inner = ", ".join(_py_pattern(arg) for arg in pattern.args)
    return f'PatOp("{pattern.op}", ({inner},))'


def _rs_pattern(
    pattern: PatternSpec, seen: dict[str, int], totals: dict[str, int]
) -> str:
    if pattern.var is not None:
        seen[pattern.var] = seen.get(pattern.var, 0) + 1
        if seen[pattern.var] < totals[pattern.var]:
            return f"{pattern.var}.clone()"
        return pattern.var
    inner = ", ".join(_rs_pattern(arg, seen, totals) for arg in pattern.args)
    return f'Pattern::op("{pattern.op}", vec![{inner}])'


# -- Python emission -----------------------------------------------------------


def _py_guard_failure(guard: GuardSpec) -> str:
    """Python condition that is true exactly when ``guard`` fails."""

    var = f's["{guard.var}"]'
    if guard.predicate == "scalar_close":
        return f"not _is_scalar_close(eg.classes[{var}].meta, {guard.value!r})"
    if guard.predicate == "scalar_zero_sign":
        return f"_scalar_zero_sign(eg.classes[{var}].meta) != {guard.value!r}"
    if guard.predicate == "not_complex":
        return f"_is_complex_meta(eg.classes[{var}].meta)"
    if guard.predicate == "identity_preserves_dtype":
        return f"not _identity_preserves_dtype(eg, cid, {var})"
    if guard.predicate == "sub_self_preserves_dtype":
        return f"not _sub_self_preserves_dtype(eg, cid, {var})"
    if guard.predicate == "cid_shape_is_scalar":
        return "eg.classes[cid].meta.shape != ()"
    if guard.predicate == "shape_equal_all_int":
        return f"not _shape_equal_all_int(eg.classes[{var}].meta.shape, eg.classes[cid].meta.shape)"
    if guard.predicate == "shape_len2":
        return f"not _shape_len2(eg.classes[{var}].meta.shape)"
    if guard.predicate == "shapes_equal_len2":
        return f"not _shapes_equal_len2(eg.classes[{var}].meta.shape, eg.classes[s[\"{guard.var2}\"]].meta.shape)"
    if guard.predicate == "normalized_transpose_axes_equal":
        a = guard.args
        return (
            f"not _transpose_axes_match(eg.classes[{var}].meta.shape, "
            f"({a[0]}, {a[1]}), ({a[2]}, {a[3]}))"
        )
    if guard.predicate == "transpose_axes_mod2_pair":
        return f"not _transpose_axes_mod2_pair({guard.args[0]}, {guard.args[1]})"
    _fail(f"python codegen has no guard template for {guard.predicate!r}")
    raise AssertionError  # unreachable; _fail exits


def _py_meta(meta: MetaSpec, bound: set[str], indent: str) -> list[str]:
    pad = indent + "    "
    if meta.kind == "cid_meta":
        return ["eg.classes[cid].meta"]
    if meta.kind == "const_scalar":
        return [
            f"ClassMeta(shape=eg.classes[cid].meta.shape, is_const=True, scalar_val={meta.value!r})"
        ]
    if meta.kind == "var_const_and":
        first = f'eg.classes[s["{meta.var}"]].meta'
        second = f'eg.classes[s["{meta.var2}"]].meta'
        return [
            "ClassMeta(",
            f"{pad}shape={first}.shape,",
            f"{pad}dtype={first}.dtype,",
            f"{pad}is_const={first}.is_const and {second}.is_const,",
            f"{indent})",
        ]
    if meta.kind == "swapped_shape":
        source = f'eg.classes[s["{meta.var}"]].meta'
        return [
            "ClassMeta(",
            f"{pad}shape=({source}.shape[1], {source}.shape[0]),",
            f"{pad}dtype={source}.dtype,",
            f"{pad}is_const={source}.is_const,",
            f"{indent})",
        ]
    _fail(f"python codegen has no meta template for {meta.kind!r}")
    raise AssertionError


def _py_ref(name: str, bound: set[str]) -> str:
    return f's["{name}"]' if name in bound else name


def _py_attrs(step: ConstructStep) -> str:
    parts: list[str] = []
    for attr in step.attrs:
        if attr.kind == "const_int":
            parts.append(repr(attr.value))
        elif attr.kind == "const_float":
            parts.append(repr(attr.value))
        elif attr.kind in ("attr_var", "transform_result"):
            parts.append(attr.name or "")
        else:
            _fail(f"python codegen has no RHS attribute template for {attr.kind!r}")
    if not parts:
        return "()"
    if len(parts) == 1:
        return f"({parts[0]},)"
    return "(" + ", ".join(parts) + ")"


def _py_steps(steps: tuple[ConstructStep, ...], bound: set[str], indent: str) -> list[str]:
    lines: list[str] = []
    available = set(bound)
    for index, step in enumerate(steps):
        args = "(" + ", ".join(_py_ref(arg, bound) for arg in step.args) + ("," if len(step.args) == 1 else "") + ")"
        node = f'ENode("{step.op}", {args}, {_py_attrs(step)})'
        meta_lines = _py_meta(step.meta, available, indent + "    ")
        lines.append(f"{indent}{step.temp} = eg.add(")
        lines.append(f"{indent}    {node},")
        for position, meta_line in enumerate(meta_lines):
            suffix = "," if position == len(meta_lines) - 1 else ""
            if position == 0:
                lines.append(f"{indent}    {meta_line}{suffix}")
            else:
                lines.append(f"{meta_line}{suffix}")
        lines.append(f"{indent})")
        if index == len(steps) - 1:
            lines.append(f"{indent}return {step.temp}")
        available.add(step.temp)
    return lines


def _py_rhs(rhs: RhsSpec, bound: set[str], indent: str, fail_line: str) -> list[str]:
    if rhs.kind == "return_var":
        return [f"{indent}return {_py_ref(rhs.var or '', bound)}"]
    if rhs.kind == "construct_seq":
        return _py_steps(rhs.steps, bound, indent)
    if rhs.kind == "conditional":
        lines: list[str] = []
        if rhs.predicate == "permutation_is_identity":
            composed = rhs.predicate_args[0]
            lines.append(f"{indent}if {composed} == tuple(range(len({composed}))):")
        elif rhs.predicate == "base_shape_equals_cid_shape":
            var = rhs.predicate_var or ""
            lines.append(f"{indent}base_shape = eg.classes[s[\"{var}\"]].meta.shape")
            lines.append(f"{indent}if base_shape is not None and base_shape == eg.classes[cid].meta.shape:")
        else:
            _fail(f"python codegen has no conditional template for {rhs.predicate!r}")
        assert rhs.then_rhs is not None and rhs.else_rhs is not None
        lines.extend(_py_rhs(rhs.then_rhs, bound, indent + "    ", fail_line))
        # The else branch is the fallthrough after the conditional return.
        lines.extend(_py_rhs(rhs.else_rhs, bound, indent, fail_line))
        return lines
    _fail(f"python codegen has no RHS template for {rhs.kind!r}")
    raise AssertionError


def _py_extract_attrs(
    node_name: str, attrs: tuple, indent: str, fail_stmt: str
) -> list[str]:
    """Validate and bind scanned attributes; ``fail_stmt`` runs on malformed input."""

    lines: list[str] = []
    if not attrs:
        return lines
    kinds = {attr.kind for attr in attrs}
    if kinds == {"int"} and len(attrs) == 2:
        names = ", ".join(attr.name for attr in attrs)
        lines.append(f"{indent}attrs_{node_name} = _int_pair_attrs({node_name})")
        lines.append(f"{indent}if attrs_{node_name} is None:")
        lines.append(f"{indent}    {fail_stmt}")
        lines.append(f"{indent}{names} = attrs_{node_name}")
        return lines
    if kinds == {"int_tuple"} and len(attrs) == 1:
        name = attrs[0].name
        lines.append(f"{indent}{name} = _int_tuple_attr({node_name})")
        lines.append(f"{indent}if {name} is None:")
        lines.append(f"{indent}    {fail_stmt}")
        return lines
    if kinds == {"any"} and len(attrs) == 1:
        name = attrs[0].name
        lines.append(f"{indent}if len({node_name}.attrs) != 1:")
        lines.append(f"{indent}    {fail_stmt}")
        lines.append(f"{indent}{name} = {node_name}.attrs[0]")
        return lines
    _fail(f"python codegen cannot extract attributes {[a.kind for a in attrs]!r}")
    raise AssertionError


def _py_rule(spec: RuleSpec) -> list[str]:
    lhs = spec.lhs_conjuncts[0]
    bound: set[str] = set()
    _pattern_vars_in_order(lhs, [])
    order: list[str] = []
    _pattern_vars_in_order(lhs, order)
    bound = set(order)
    lines = [f"def apply_{spec.name}(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:"]
    if spec.scan is None:
        for guard in spec.guards:
            lines.append(f"    if {_py_guard_failure(guard)}:")
            lines.append("        return None")
        assert spec.rhs is not None
        lines.extend(_py_rhs(spec.rhs, bound, "    ", "return None"))
    else:
        scan = spec.scan
        lines.append(f"    for outer_n in eg.classes[cid].nodes:")
        lines.append(f'        if outer_n.op != "{scan.outer_op}" or len(outer_n.args) != 1:')
        lines.append("            continue")
        lines.extend(_py_extract_attrs("outer_n", scan.outer_attrs, "        ", "continue"))
        inner_indent = "        "
        if scan.inner_op is not None:
            lines.append("        inner_cid = eg.find(outer_n.args[0])")
            lines.append("        for inner_n in eg.classes[inner_cid].nodes:")
            lines.append(f'            if inner_n.op != "{scan.inner_op}" or len(inner_n.args) != 1:')
            lines.append("                continue")
            lines.extend(_py_extract_attrs("inner_n", scan.inner_attrs, "            ", "continue"))
            inner_indent = "            "
        for transform in spec.transforms:
            if transform.name != "compose_permutations":
                _fail(f"python codegen has no transform template for {transform.name!r}")
            args = ", ".join(transform.args)
            lines.append(f"{inner_indent}{transform.result} = _compose_permutations({args})")
            lines.append(f"{inner_indent}if {transform.result} is None:")
            lines.append(f"{inner_indent}    continue")
        for guard in spec.guards:
            lines.append(f"{inner_indent}if {_py_guard_failure(guard)}:")
            lines.append(f"{inner_indent}    continue")
        assert spec.rhs is not None
        lines.extend(_py_rhs(spec.rhs, bound, inner_indent, "continue"))
        lines.append("    return None")
    lines.append("")
    lines.append("")
    return lines


def emit_python(specs: tuple[RuleSpec, ...]) -> str:
    names = "\n".join(f'    "{spec.name}",' for spec in specs)
    out: list[str] = [
        "# Copyright 2026 Athrva Pandhare",
        "# SPDX-License-Identifier: Apache-2.0",
        "",
        '"""Generated tensor rewrite rules (MKT-1386 spike).',
        "",
        "Generated by scripts/generate_egraph_rules.py from",
        "markat.egraph.theory_dsl.SPIKE_SPECS. Do not edit by hand.",
        "",
        "This module coexists with the hand-written rules in rules.py; it is",
        "not wired into build_standard_rules. Malformed attributes are skipped",
        "(the rule declines) here and in the generated Rust twin, unifying the",
        "documented divergence in crates/markat-egraph/src/lib.rs.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import functools",
        "import math",
        "from typing import Any, Callable",
        "",
        "from markat.egraph.core import (",
        "    ClassMeta,",
        "    EGraph,",
        "    ENode,",
        "    FrozenMatch,",
        "    PatOp,",
        "    PatVar,",
        "    RewriteRule,",
        "    freeze_match,",
        ")",
        "",
        "GENERATED_RULE_NAMES: tuple[str, ...] = (",
        names,
        ")",
        PY_HELPERS,
        "",
    ]
    for spec in specs:
        out.extend(_py_rule(spec))
    out.extend(
        [
            "def _frozen(fn: Callable[[EGraph, int, dict[str, int]], int | None]) -> Callable[..., int | None]:",
            "    @functools.wraps(fn)",
            "    def apply(eg: EGraph, cid: int, subst: dict[str, int]) -> int | None:",
            "        view: FrozenMatch = freeze_match(eg, cid, subst)",
            "        return fn(view, cid, subst)  # type: ignore[arg-type]",
            "",
            "    return apply",
            "",
            "",
            "def build_generated_rules() -> list[RewriteRule]:",
            '    """Rules compiled from theory_dsl.SPIKE_SPECS (spike; see module docstring)."""',
            "",
        ]
    )
    out.append("    return [")
    for spec in specs:
        lhs = _py_pattern(spec.lhs_conjuncts[0])
        out.append("        RewriteRule(")
        out.append(f'            name="{spec.name}",')
        out.append(f"            lhs={lhs},")
        out.append(f"            apply_fn=_frozen(apply_{spec.name}),")
        out.append("        ),")
    out.append("    ]")
    out.append("")
    return "\n".join(out)


# -- Rust emission -------------------------------------------------------------


def _rs_guard_failure(guard: GuardSpec) -> str:
    """Rust condition that is true exactly when ``guard`` fails (clippy-clean)."""

    if guard.predicate == "scalar_close":
        return f"!scalar_close(meta(eg, {guard.var}).scalar_val, {guard.value!r})"
    if guard.predicate == "scalar_zero_sign":
        return f"scalar_zero_sign(meta(eg, {guard.var}).scalar_val) != {guard.value!r}"
    if guard.predicate == "not_complex":
        return f"is_complex_meta(&meta(eg, {guard.var}))"
    if guard.predicate == "identity_preserves_dtype":
        return f"!identity_preserves_dtype(eg, cid, {guard.var})"
    if guard.predicate == "sub_self_preserves_dtype":
        return f"!sub_self_preserves_dtype(eg, cid, {guard.var})"
    if guard.predicate == "cid_shape_is_scalar":
        return "meta(eg, cid).shape.as_deref() != Some(&[] as &[Dim])"
    if guard.predicate == "shape_equal_all_int":
        return f"!shape_equal_all_int(&meta(eg, {guard.var}).shape, &meta(eg, cid).shape)"
    if guard.predicate == "shape_len2":
        return f"!shape_len2(&meta(eg, {guard.var}).shape)"
    if guard.predicate == "shapes_equal_len2":
        return f"!shapes_equal_len2(&meta(eg, {guard.var}).shape, &meta(eg, {guard.var2}).shape)"
    if guard.predicate == "normalized_transpose_axes_equal":
        a = guard.args
        return f"!transpose_axes_match(&meta(eg, {guard.var}).shape, ({a[0]}, {a[1]}), ({a[2]}, {a[3]}))"
    if guard.predicate == "transpose_axes_mod2_pair":
        return f"!transpose_axes_mod2_pair({guard.args[0]}, {guard.args[1]})"
    _fail(f"rust codegen has no guard template for {guard.predicate!r}")
    raise AssertionError


def _rs_meta(meta: MetaSpec) -> str:
    if meta.kind == "cid_meta":
        return "cid_meta"
    if meta.kind == "const_scalar":
        return (
            "ClassMeta { shape: cid_meta.shape.clone(), dtype: None, is_const: true, "
            f"scalar_val: Some({float(meta.value or 0.0)!r}), const_bounds: None }}"
        )
    if meta.kind == "var_const_and":
        return (
            f"ClassMeta {{ shape: meta_{meta.var}.shape.clone(), "
            f"dtype: meta_{meta.var}.dtype.clone(), "
            f"is_const: meta_{meta.var}.is_const && meta_{meta.var2}.is_const, "
            "scalar_val: None, const_bounds: None }"
        )
    if meta.kind == "swapped_shape":
        return (
            f"ClassMeta {{ shape: Some(vec![shape_{meta.var}[1].clone(), shape_{meta.var}[0].clone()]), "
            f"dtype: meta_{meta.var}.dtype.clone(), is_const: meta_{meta.var}.is_const, "
            "scalar_val: None, const_bounds: None }"
        )
    _fail(f"rust codegen has no meta template for {meta.kind!r}")
    raise AssertionError


def _rs_ref(name: str, bound: set[str]) -> str:
    return name


def _rs_attrs(step: ConstructStep) -> tuple[str, str]:
    """Return (add helper name, attrs expression)."""
    if not step.attrs:
        return "add_node", None  # type: ignore[return-value]
    parts: list[str] = []
    for attr in step.attrs:
        if attr.kind == "const_int":
            parts.append(f"Attr::Int({attr.value})")
        elif attr.kind == "const_float":
            parts.append(f"Attr::float({float(attr.value or 0.0)!r})")
        elif attr.kind == "attr_var":
            parts.append(attr.name or "")
        elif attr.kind == "transform_result":
            parts.append(f"tuple_attr({attr.name or ''})")
        else:
            _fail(f"rust codegen has no RHS attribute template for {attr.kind!r}")
    return "add_node_attrs", "vec![" + ", ".join(parts) + "]"


def _rs_steps(steps: tuple[ConstructStep, ...], indent: str) -> list[str]:
    lines: list[str] = []
    for index, step in enumerate(steps):
        helper, attrs = _rs_attrs(step)
        args = "vec![" + ", ".join(step.args) + "]"
        meta = _rs_meta(step.meta)
        if attrs is None:
            call = f'{helper}(eg, "{step.op}", {args}, {meta})'
        else:
            call = f'{helper}(eg, "{step.op}", {args}, {attrs}, {meta})'
        if index == len(steps) - 1:
            lines.append(f"{indent}Some({call})")
        else:
            lines.append(f"{indent}let {step.temp} = {call};")
    return lines


def _rs_rhs(rhs: RhsSpec, indent: str, ret: bool = True) -> list[str]:
    """Emit Rust RHS.  ``ret`` selects ``return Some(..)`` inside scan loops."""
    if rhs.kind == "return_var":
        expr = f"return Some({rhs.var});" if ret else f"Some({rhs.var})"
        return [f"{indent}{expr}"]
    if rhs.kind == "construct_seq":
        lines = _rs_steps(rhs.steps, indent)
        if ret and lines and lines[-1].startswith(f"{indent}Some("):
            lines[-1] = f"{indent}return " + lines[-1][len(indent) :] + ";"
        return lines
    if rhs.kind == "conditional":
        lines: list[str] = []
        if rhs.predicate == "permutation_is_identity":
            composed = rhs.predicate_args[0]
            lines.append(f"{indent}if {composed}.iter().enumerate().all(|(index, value)| *value == index as i64) {{")
        elif rhs.predicate == "base_shape_equals_cid_shape":
            lines.append(f"{indent}let base_shape = meta(eg, {rhs.predicate_var}).shape;")
            lines.append(f"{indent}if base_shape.is_some() && base_shape == cid_shape {{")
        else:
            _fail(f"rust codegen has no conditional template for {rhs.predicate!r}")
            raise AssertionError
        assert rhs.then_rhs is not None and rhs.else_rhs is not None
        lines.extend(_rs_rhs(rhs.then_rhs, indent + "    ", ret=True))
        lines.append(f"{indent}}}")
        lines.extend(_rs_rhs(rhs.else_rhs, indent, ret=ret))
        return lines
    _fail(f"rust codegen has no RHS template for {rhs.kind!r}")
    raise AssertionError


def _rs_extract_attrs(node_name: str, attrs: tuple, indent: str) -> list[str]:
    lines: list[str] = []
    kinds = {attr.kind for attr in attrs}
    if kinds == {"int"} and len(attrs) == 2:
        first, second = attrs[0].name, attrs[1].name
        lines.append(f"{indent}let Some(({first}, {second})) = int_pair_attrs(&{node_name}) else {{")
        lines.append(f"{indent}    continue;")
        lines.append(f"{indent}}};")
        return lines
    if kinds == {"int_tuple"} and len(attrs) == 1:
        name = attrs[0].name
        lines.append(f"{indent}let Some({name}) = int_tuple_attr(&{node_name}) else {{")
        lines.append(f"{indent}    continue;")
        lines.append(f"{indent}}};")
        return lines
    if kinds == {"any"} and len(attrs) == 1:
        name = attrs[0].name
        lines.append(f"{indent}if {node_name}.attrs.len() != 1 {{")
        lines.append(f"{indent}    continue;")
        lines.append(f"{indent}}}")
        lines.append(f"{indent}let {name} = {node_name}.attrs[0].clone();")
        return lines
    if not attrs:
        return lines
    _fail(f"rust codegen cannot extract attributes {[a.kind for a in attrs]!r}")
    raise AssertionError


def _rs_captures(spec: RuleSpec, indent: str) -> list[str]:
    """Meta captures needed by construct steps (before any ``eg.add``)."""

    lines: list[str] = []
    rhs = spec.rhs
    steps: list[ConstructStep] = []

    def collect(node: RhsSpec | None) -> None:
        if node is None:
            return
        steps.extend(node.steps)
        collect(node.then_rhs)
        collect(node.else_rhs)

    collect(rhs)
    kinds = {step.meta.kind for step in steps}
    vars_needed: list[str] = []
    for step in steps:
        for name in (step.meta.var, step.meta.var2):
            if name is not None and name not in vars_needed:
                vars_needed.append(name)
    for name in vars_needed:
        if any(s.meta.kind == "swapped_shape" and s.meta.var == name for s in steps):
            lines.append(f"{indent}let shape_{name} = meta(eg, {name}).shape.clone()?;")
    if "cid_meta" in kinds or "const_scalar" in kinds or (
        rhs is not None
        and rhs.kind == "conditional"
        and rhs.predicate == "base_shape_equals_cid_shape"
    ):
        lines.append(f"{indent}let cid_meta = meta(eg, cid);")
    if rhs is not None and rhs.kind == "conditional" and rhs.predicate == "base_shape_equals_cid_shape":
        lines.append(f"{indent}let cid_shape = cid_meta.shape.clone();")
    for name in vars_needed:
        if any(s.meta.kind in ("var_const_and", "swapped_shape") and name in (s.meta.var, s.meta.var2) for s in steps):
            lines.append(f"{indent}let meta_{name} = meta(eg, {name});")
    return lines


def _rs_rule(spec: RuleSpec) -> list[str]:
    order: list[str] = []
    _pattern_vars_in_order(spec.lhs_conjuncts[0], order)
    bound = set(order)
    unconditional = (
        not spec.guards
        and spec.scan is None
        and spec.rhs is not None
        and spec.rhs.kind == "return_var"
    )
    eg_param = "_eg" if unconditional else "eg"
    cid_param = "_cid" if unconditional else "cid"
    lines = [
        f"fn apply_{spec.name}({eg_param}: &mut EGraph, {cid_param}: usize, subst: &Subst) -> Option<usize> {{"
    ]
    for name in _needed_vars(spec):
        lines.append(f'    let {name} = subst_get(subst, "{name}")?;')
    if spec.scan is None:
        lines.extend(_rs_captures(spec, "    "))
        for guard in spec.guards:
            lines.append(f"    if {_rs_guard_failure(guard)} {{")
            lines.append("        return None;")
            lines.append("    }")
        assert spec.rhs is not None
        lines.extend(_rs_rhs(spec.rhs, "    ", ret=False))
        # _rs_rhs with ret=False emitted ``Some(..)`` as the tail expression.
    else:
        scan = spec.scan
        lines.extend(_rs_captures(spec, "    "))
        lines.append("    let outer_nodes: Vec<ENode> = eg")
        lines.append("        .class(cid)")
        lines.append("        .map(|class| class.nodes.iter().cloned().collect())")
        lines.append("        .unwrap_or_default();")
        lines.append("    for outer_n in outer_nodes {")
        lines.append(f'        if outer_n.op != "{scan.outer_op}" || outer_n.args.len() != 1 {{')
        lines.append("            continue;")
        lines.append("        }")
        lines.extend(_rs_extract_attrs("outer_n", scan.outer_attrs, "        "))
        indent = "        "
        if scan.inner_op is not None:
            lines.append("        let inner_cid = eg.find(outer_n.args[0]);")
            lines.append("        let inner_nodes: Vec<ENode> = eg")
            lines.append("            .class(inner_cid)")
            lines.append("            .map(|class| class.nodes.iter().cloned().collect())")
            lines.append("            .unwrap_or_default();")
            lines.append("        for inner_n in inner_nodes {")
            lines.append(f'            if inner_n.op != "{scan.inner_op}" || inner_n.args.len() != 1 {{')
            lines.append("                continue;")
            lines.append("            }")
            lines.extend(_rs_extract_attrs("inner_n", scan.inner_attrs, "            "))
            indent = "            "
        for transform in spec.transforms:
            if transform.name != "compose_permutations":
                _fail(f"rust codegen has no transform template for {transform.name!r}")
            first, second = transform.args
            lines.append(f"{indent}let Some({transform.result}) = compose_permutations(&{first}, &{second}) else {{")
            lines.append(f"{indent}    continue;")
            lines.append(f"{indent}}};")
        for guard in spec.guards:
            lines.append(f"{indent}if {_rs_guard_failure(guard)} {{")
            lines.append(f"{indent}    continue;")
            lines.append(f"{indent}}}")
        assert spec.rhs is not None
        lines.extend(_rs_rhs(spec.rhs, indent, ret=True))
        if scan.inner_op is not None:
            lines.append("        }")
        lines.append("    }")
        lines.append("    None")
    lines.append("}")
    lines.append("")
    return lines


def emit_rust(specs: tuple[RuleSpec, ...]) -> str:
    used_vars: list[str] = []
    for spec in specs:
        _pattern_vars_in_order(spec.lhs_conjuncts[0], used_vars)
        # _pattern_vars_in_order appends duplicates guarded by ``not in out``.
    out: list[str] = [
        "//! Generated tensor rewrite rules (MKT-1386 spike).",
        "//!",
        "//! Generated by `scripts/generate_egraph_rules.py` from",
        "//! `markat.egraph.theory_dsl.SPIKE_SPECS`. Do not edit by hand.",
        "//!",
        "//! This module coexists with the hand-written rules in `rules.rs`; it",
        "//! is not wired into `apply_rule`. Malformed attributes are skipped",
        "//! here and in the generated Python twin, unifying the documented",
        "//! divergence in this crate's root module.",
        RS_HELPERS,
        "",
        "/// The generated rule names in their canonical application order.",
        f"pub const GENERATED_RULE_NAMES: [&str; {len(specs)}] = [",
    ]
    for spec in specs:
        out.append(f'    "{spec.name}",')
    out.append("];")
    out.append("")
    out.append("/// Build the left-hand-side pattern for a generated rule.")
    out.append("pub fn pattern_for_generated(name: &str) -> Option<Pattern> {")
    for var in used_vars:
        out.append(f'    let {var} = Pattern::var("{var}");')
    out.append("    let pattern = match name {")
    for spec in specs:
        seen: dict[str, int] = {}
        totals: dict[str, int] = {}
        _pattern_var_counts(spec.lhs_conjuncts[0], totals)
        pattern = _rs_pattern(spec.lhs_conjuncts[0], seen, totals)
        out.append(f'        "{spec.name}" => {pattern},')
    out.append("        _ => return None,")
    out.append("    };")
    out.append("    Some(pattern)")
    out.append("}")
    out.append("")
    for spec in specs:
        out.extend(_rs_rule(spec))
    out.append("/// Apply one generated rule by name.")
    out.append("pub fn apply_generated_rule(")
    out.append("    eg: &mut EGraph,")
    out.append("    name: &str,")
    out.append("    cid: usize,")
    out.append("    subst: &Subst,")
    out.append(") -> Option<usize> {")
    out.append("    match name {")
    for spec in specs:
        out.append(f'        "{spec.name}" => apply_{spec.name}(eg, cid, subst),')
    out.append("        _ => None,")
    out.append("    }")
    out.append("}")
    out.append("")
    return "\n".join(out)


def _format_rust(text: str) -> str:
    """Run ``rustfmt`` over the emitted Rust when available.

    The checked-in file is the formatted form (``cargo fmt --check`` in
    CI).  Without a Rust toolchain the generator still writes stable,
    unformatted output, but ``--check`` against the formatted file then
    reports drift; formatting is the one deliberate environment
    dependency of the Rust target.
    """

    rustfmt = shutil.which("rustfmt")
    if rustfmt is None:
        return text
    result = subprocess.run(
        [rustfmt, "--edition", "2021"],
        input=text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        return text
    return result.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if generated files drifted")
    args = parser.parse_args(argv)
    validate_theory(SPIKE_SPECS)
    outputs = {
        PY_PATH: emit_python(SPIKE_SPECS),
        RS_PATH: _format_rust(emit_rust(SPIKE_SPECS)),
    }
    drifted: list[str] = []
    for path, text in outputs.items():
        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else None
            if current != text:
                drifted.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(ROOT)}")
    if drifted:
        print("drifted generated files: " + ", ".join(drifted), file=sys.stderr)
        return 1
    if args.check:
        print("generated rules up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
