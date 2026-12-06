//! Native ports of the tensor rewrite rules.
//!
//! Every rule here has a one-to-one counterpart in `src/markat/egraph/rules.py`.
//! The rule list order, the pattern order, the shape/metadata guards, and the
//! order in which new e-nodes are added are all preserved so that a saturation
//! run enqueues the same equivalence-class merges as the reference engine.
//!
//! Two reference divergences are intentional and documented in the crate root:
//! malformed attributes (a Python `IndexError`/`ValueError`) are skipped here
//! instead of raised, and symbolic dims/attrs are identified by their textual
//! form, so distinct symbols that print identically collapse.

use crate::egraph::{dim_to_attr, Attr, ClassMeta, Dim, EGraph, ENode};
use crate::ematching::{subst_get, Pattern, Subst};

/// The standard rule names in their canonical application order.
pub const RULE_NAMES: [&str; 24] = [
    "add_zero_right",
    "add_zero_left",
    "sub_zero",
    "sub_self",
    "mul_one_right",
    "mul_one_left",
    "div_one",
    "double_neg",
    "redundant_contiguous",
    "mul_const_assoc",
    "div_const_to_mul_recip",
    "absorb_scale_into_matmul",
    "matmul_assoc_right",
    "matmul_assoc_left",
    "affine_matmul_collapse",
    "matmul_branch_merge",
    "affine_branch_lora_merge",
    "double_affine_branch_merge",
    "add_const_assoc",
    "transpose_involution",
    "permute_composition",
    "reshape_collapse",
    "reshape_identity",
    "transpose_matmul_duality",
];

/// Return `true` when `name` is a natively implemented standard rule.
pub fn is_native_rule(name: &str) -> bool {
    RULE_NAMES.contains(&name)
}

/// Build the left-hand-side pattern for a standard rule.
pub fn pattern_for(name: &str) -> Option<Pattern> {
    let x = Pattern::var("x");
    let y = Pattern::var("y");
    let z = Pattern::var("z");
    let w = Pattern::var("w");
    let pattern = match name {
        "add_zero_right" => Pattern::op("add", vec![x, y]),
        "add_zero_left" => Pattern::op("add", vec![y, x]),
        "sub_zero" => Pattern::op("sub", vec![x, y]),
        "sub_self" => Pattern::op("sub", vec![x.clone(), x.clone()]),
        "mul_one_right" => Pattern::op("mul", vec![x, y]),
        "mul_one_left" => Pattern::op("mul", vec![y, x]),
        "div_one" => Pattern::op("div", vec![x, y]),
        "double_neg" => Pattern::op("neg", vec![Pattern::op("neg", vec![x])]),
        "redundant_contiguous" => Pattern::op("contiguous", vec![x]),
        "mul_const_assoc" => Pattern::op("mul", vec![Pattern::op("mul", vec![x, y]), z]),
        "div_const_to_mul_recip" => Pattern::op("div", vec![x, y]),
        "absorb_scale_into_matmul" => {
            Pattern::op("matmul", vec![Pattern::op("mul", vec![x, y]), z])
        }
        "matmul_assoc_right" => Pattern::op("matmul", vec![Pattern::op("matmul", vec![x, y]), z]),
        "matmul_assoc_left" => Pattern::op("matmul", vec![x, Pattern::op("matmul", vec![y, z])]),
        "affine_matmul_collapse" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x, y]), w]),
                z,
            ],
        ),
        "matmul_branch_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("matmul", vec![x.clone(), y]),
                Pattern::op("matmul", vec![x, z]),
            ],
        ),
        "affine_branch_lora_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x.clone(), y]), w]),
                Pattern::op("matmul", vec![x, z]),
            ],
        ),
        "double_affine_branch_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x.clone(), y]), w]),
                Pattern::op(
                    "add",
                    vec![Pattern::op("matmul", vec![x, z]), Pattern::var("b2")],
                ),
            ],
        ),
        "add_const_assoc" => Pattern::op("add", vec![Pattern::op("add", vec![x, y]), z]),
        "transpose_involution" => Pattern::op("transpose", vec![Pattern::op("transpose", vec![x])]),
        "permute_composition" => Pattern::op("permute", vec![Pattern::op("permute", vec![x])]),
        "reshape_collapse" => Pattern::op("reshape", vec![Pattern::op("reshape", vec![x])]),
        "reshape_identity" => Pattern::op("reshape", vec![x]),
        "transpose_matmul_duality" => {
            Pattern::op("transpose", vec![Pattern::op("matmul", vec![x, y])])
        }
        _ => return None,
    };
    Some(pattern)
}

fn meta(eg: &mut EGraph, cid: usize) -> ClassMeta {
    eg.meta(cid).clone()
}

fn shape(eg: &mut EGraph, cid: usize) -> Option<Vec<Dim>> {
    meta(eg, cid).shape
}

fn scalar_close(value: Option<f64>, target: f64) -> bool {
    match value {
        Some(scalar) => (scalar - target).abs() <= 1e-9,
        None => false,
    }
}

fn scalar_of(meta: &ClassMeta) -> Option<f64> {
    meta.scalar_val
}

/// Broadcast two shapes using the same right-aligned rules as the reference
/// engine, preserving the longer operand's leading axes.
fn infer_broadcast_shape(a: &Option<Vec<Dim>>, b: &Option<Vec<Dim>>) -> Option<Vec<Dim>> {
    match (a, b) {
        (None, other) => other.clone(),
        (other, None) => other.clone(),
        (Some(left), Some(right)) => {
            let mut out = Vec::new();
            for (d1, d2) in left.iter().rev().zip(right.iter().rev()) {
                if *d1 == Dim::Int(1) {
                    out.push(d2.clone());
                } else if *d2 == Dim::Int(1) || d1 == d2 {
                    out.push(d1.clone());
                } else {
                    return None;
                }
            }
            let longer = if left.len() > right.len() {
                left
            } else {
                right
            };
            let diff = left.len().abs_diff(right.len());
            let mut result: Vec<Dim> = longer[..diff].to_vec();
            result.extend(out.into_iter().rev());
            Some(result)
        }
    }
}

fn attr_int(node: &ENode, index: usize) -> Option<i64> {
    node.attrs.get(index).and_then(Attr::as_int)
}

fn attr_int_tuple(node: &ENode, index: usize) -> Option<Vec<i64>> {
    node.attrs.get(index).and_then(Attr::as_int_tuple)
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

fn tuple_attr_dims(values: Vec<Dim>) -> Attr {
    Attr::Tuple(values.iter().map(dim_to_attr).collect())
}

/// Apply a rule to a match, returning the equivalent class when the rule fires.
pub fn apply_rule(eg: &mut EGraph, name: &str, cid: usize, subst: &Subst) -> Option<usize> {
    let x = subst_get(subst, "x")?;
    let y = subst_get(subst, "y");
    let z = subst_get(subst, "z");
    let w = subst_get(subst, "w");

    match name {
        "add_zero_right" => {
            let y = y?;
            if scalar_close(scalar_of(&meta(eg, y)), 0.0) && shape(eg, x) == shape(eg, cid) {
                Some(x)
            } else {
                None
            }
        }
        "add_zero_left" => {
            let y = y?;
            if scalar_close(scalar_of(&meta(eg, y)), 0.0) && shape(eg, x) == shape(eg, cid) {
                Some(x)
            } else {
                None
            }
        }
        "sub_zero" => {
            let y = y?;
            if scalar_close(scalar_of(&meta(eg, y)), 0.0) && shape(eg, x) == shape(eg, cid) {
                Some(x)
            } else {
                None
            }
        }
        "sub_self" => {
            if shape(eg, cid).as_deref() == Some(&[] as &[Dim]) {
                let meta = ClassMeta {
                    shape: Some(Vec::new()),
                    dtype: None,
                    is_const: true,
                    scalar_val: Some(0.0),
                };
                Some(eg.add(
                    ENode::new("scalar", Vec::new(), vec![Attr::float(0.0)]),
                    Some(meta),
                ))
            } else {
                None
            }
        }
        "mul_one_right" | "mul_one_left" => {
            let y = y?;
            if scalar_close(scalar_of(&meta(eg, y)), 1.0) && shape(eg, x) == shape(eg, cid) {
                Some(x)
            } else {
                None
            }
        }
        "div_one" => {
            let y = y?;
            if scalar_close(scalar_of(&meta(eg, y)), 1.0) {
                Some(x)
            } else {
                None
            }
        }
        "double_neg" | "redundant_contiguous" => Some(x),
        "mul_const_assoc" => {
            let (y, z) = (y?, z?);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            if !(my.is_const && mz.is_const) {
                return None;
            }
            let comb_shape = infer_broadcast_shape(&my.shape, &mz.shape);
            if comb_shape.is_none() && (my.shape.is_some() || mz.shape.is_some()) {
                return None;
            }
            let comb_val = match (my.scalar_val, mz.scalar_val) {
                (Some(a), Some(b)) => Some(a * b),
                _ => None,
            };
            let yz = add_node(
                eg,
                "mul",
                vec![y, z],
                ClassMeta {
                    shape: comb_shape,
                    dtype: my.dtype,
                    is_const: true,
                    scalar_val: comb_val,
                },
            );
            Some(add_node(eg, "mul", vec![x, yz], cid_meta))
        }
        "div_const_to_mul_recip" => {
            let y = y?;
            let my = meta(eg, y);
            let cid_meta = meta(eg, cid);
            if !(my.is_const && (my.scalar_val.is_none() || my.scalar_val.unwrap().abs() > 1e-12)) {
                return None;
            }
            let one = eg.add(
                ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]),
                Some(ClassMeta {
                    shape: Some(Vec::new()),
                    dtype: None,
                    is_const: true,
                    scalar_val: Some(1.0),
                }),
            );
            let inv_val = my.scalar_val.map(|value| 1.0 / value);
            let recip = add_node(
                eg,
                "div",
                vec![one, y],
                ClassMeta {
                    shape: my.shape,
                    dtype: my.dtype,
                    is_const: true,
                    scalar_val: inv_val,
                },
            );
            Some(add_node(eg, "mul", vec![x, recip], cid_meta))
        }
        "absorb_scale_into_matmul" => {
            let (y, z) = (y?, z?);
            let ms = meta(eg, y);
            let mw = meta(eg, z);
            let cid_meta = meta(eg, cid);
            if !(ms.is_const && mw.is_const) {
                return None;
            }
            let weight_shape = mw.shape?;
            if weight_shape.len() != 2 {
                return None;
            }
            let scalar_scale = matches!(ms.shape.as_deref(), Some([]) | Some([Dim::Int(1)]));
            if scalar_scale {
                let sw = add_node(
                    eg,
                    "mul",
                    vec![z, y],
                    ClassMeta {
                        shape: Some(weight_shape),
                        dtype: mw.dtype,
                        is_const: true,
                        scalar_val: None,
                    },
                );
                return Some(add_node(eg, "matmul", vec![x, sw], cid_meta));
            }
            if let Some(channel) = ms.shape.as_ref() {
                if channel.len() == 1 && channel[0] == weight_shape[0] {
                    let s_col = add_node_attrs(
                        eg,
                        "reshape",
                        vec![y],
                        vec![tuple_attr_dims(vec![channel[0].clone(), Dim::Int(1)])],
                        ClassMeta {
                            shape: Some(vec![channel[0].clone(), Dim::Int(1)]),
                            dtype: ms.dtype,
                            is_const: true,
                            scalar_val: None,
                        },
                    );
                    let sw = add_node(
                        eg,
                        "mul",
                        vec![s_col, z],
                        ClassMeta {
                            shape: Some(weight_shape),
                            dtype: mw.dtype,
                            is_const: true,
                            scalar_val: None,
                        },
                    );
                    return Some(add_node(eg, "matmul", vec![x, sw], cid_meta));
                }
            }
            None
        }
        "matmul_assoc_right" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            mx.shape.as_ref()?;
            let (sy, sz) = (my.shape.as_ref()?, mz.shape.as_ref()?);
            if sy.len() == 2 && sz.len() == 2 && sy[1] == sz[0] {
                let yz = add_node(
                    eg,
                    "matmul",
                    vec![y, z],
                    ClassMeta {
                        shape: Some(vec![sy[0].clone(), sz[1].clone()]),
                        dtype: my.dtype.clone(),
                        is_const: my.is_const && mz.is_const,
                        scalar_val: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![x, yz], cid_meta))
            } else {
                None
            }
        }
        "matmul_assoc_left" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let (sx, sy, sz) = (mx.shape.as_ref()?, my.shape.as_ref()?, mz.shape.as_ref()?);
            if sx.len() >= 2 && sy.len() == 2 && sz.len() == 2 && sx[sx.len() - 1] == sy[0] {
                let mut xy_shape = sx[..sx.len() - 1].to_vec();
                xy_shape.push(sy[1].clone());
                let xy = add_node(
                    eg,
                    "matmul",
                    vec![x, y],
                    ClassMeta {
                        shape: Some(xy_shape),
                        dtype: mx.dtype.clone(),
                        is_const: mx.is_const && my.is_const,
                        scalar_val: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![xy, z], cid_meta))
            } else {
                None
            }
        }
        "affine_matmul_collapse" => {
            let (y, z, w) = (y?, z?, w?);
            let mx = meta(eg, x);
            let ma = meta(eg, y);
            let mb1 = meta(eg, w);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let (sa, sb1, sb) = (ma.shape.as_ref()?, mb1.shape.as_ref()?, mb.shape.as_ref()?);
            if !(sa.len() == 2
                && sb.len() == 2
                && sb1.len() == 1
                && sa[1] == sb[0]
                && sb1[0] == sb[0])
            {
                return None;
            }
            let ab = add_node(
                eg,
                "matmul",
                vec![y, z],
                ClassMeta {
                    shape: Some(vec![sa[0].clone(), sb[1].clone()]),
                    dtype: ma.dtype.clone(),
                    is_const: ma.is_const && mb.is_const,
                    scalar_val: None,
                },
            );
            let x_ab = add_node(
                eg,
                "matmul",
                vec![x, ab],
                ClassMeta {
                    shape: cid_shape,
                    dtype: mx.dtype.clone(),
                    is_const: false,
                    scalar_val: None,
                },
            );
            let b1_2d = add_node_attrs(
                eg,
                "reshape",
                vec![w],
                vec![tuple_attr_dims(vec![Dim::Int(1), sb1[0].clone()])],
                ClassMeta {
                    shape: Some(vec![Dim::Int(1), sb1[0].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const,
                    scalar_val: None,
                },
            );
            let b_prod_2d = add_node(
                eg,
                "matmul",
                vec![b1_2d, z],
                ClassMeta {
                    shape: Some(vec![Dim::Int(1), sb[1].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb.is_const,
                    scalar_val: None,
                },
            );
            let b_prod = add_node_attrs(
                eg,
                "reshape",
                vec![b_prod_2d],
                vec![tuple_attr_dims(vec![sb[1].clone()])],
                ClassMeta {
                    shape: Some(vec![sb[1].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb.is_const,
                    scalar_val: None,
                },
            );
            Some(add_node(eg, "add", vec![x_ab, b_prod], cid_meta))
        }
        "matmul_branch_merge" => {
            let (y, z) = (y?, z?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            match ma.shape.as_ref() {
                Some(shape) if Some(shape) == mb.shape.as_ref() && shape.len() == 2 => {
                    let apb = add_node(
                        eg,
                        "add",
                        vec![y, z],
                        ClassMeta {
                            shape: Some(shape.clone()),
                            dtype: ma.dtype.clone(),
                            is_const: ma.is_const && mb.is_const,
                            scalar_val: None,
                        },
                    );
                    Some(add_node(eg, "matmul", vec![x, apb], cid_meta))
                }
                _ => None,
            }
        }
        "affine_branch_lora_merge" => {
            let (y, z, w) = (y?, z?, w?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            match ma.shape.as_ref() {
                Some(shape) if Some(shape) == mb.shape.as_ref() && shape.len() == 2 => {
                    let apb = add_node(
                        eg,
                        "add",
                        vec![y, z],
                        ClassMeta {
                            shape: Some(shape.clone()),
                            dtype: ma.dtype.clone(),
                            is_const: ma.is_const && mb.is_const,
                            scalar_val: None,
                        },
                    );
                    let x_apb = add_node(
                        eg,
                        "matmul",
                        vec![x, apb],
                        ClassMeta {
                            shape: cid_shape,
                            dtype: ma.dtype.clone(),
                            is_const: false,
                            scalar_val: None,
                        },
                    );
                    Some(add_node(eg, "add", vec![x_apb, w], cid_meta))
                }
                _ => None,
            }
        }
        "double_affine_branch_merge" => {
            let b2 = subst_get(subst, "b2")?;
            let (y, z, w) = (y?, z?, w?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let mb1 = meta(eg, w);
            let mb2 = meta(eg, b2);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let shapes_match = match ma.shape.as_ref() {
                Some(shape) => Some(shape) == mb.shape.as_ref() && shape.len() == 2,
                None => false,
            };
            let bias_shape = infer_broadcast_shape(&mb1.shape, &mb2.shape);
            if !(shapes_match && bias_shape.is_some()) {
                return None;
            }
            let weight_shape = ma.shape.clone().unwrap();
            let apb = add_node(
                eg,
                "add",
                vec![y, z],
                ClassMeta {
                    shape: Some(weight_shape),
                    dtype: ma.dtype.clone(),
                    is_const: ma.is_const && mb.is_const,
                    scalar_val: None,
                },
            );
            let b_sum = add_node(
                eg,
                "add",
                vec![w, b2],
                ClassMeta {
                    shape: bias_shape,
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb2.is_const,
                    scalar_val: None,
                },
            );
            let x_apb = add_node(
                eg,
                "matmul",
                vec![x, apb],
                ClassMeta {
                    shape: cid_shape,
                    dtype: ma.dtype.clone(),
                    is_const: false,
                    scalar_val: None,
                },
            );
            Some(add_node(eg, "add", vec![x_apb, b_sum], cid_meta))
        }
        "add_const_assoc" => {
            let (y, z) = (y?, z?);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            if !(my.is_const && mz.is_const) {
                return None;
            }
            let comb_shape = infer_broadcast_shape(&my.shape, &mz.shape)?;
            let inner = add_node(
                eg,
                "add",
                vec![y, z],
                ClassMeta {
                    shape: Some(comb_shape),
                    dtype: my.dtype.clone(),
                    is_const: true,
                    scalar_val: None,
                },
            );
            Some(add_node(eg, "add", vec![x, inner], cid_meta))
        }
        "transpose_involution" => {
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "transpose" || outer.args.len() != 1 {
                    continue;
                }
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "transpose" || inner.args.len() != 1 {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    let base_shape = shape(eg, base_cid);
                    let ndim = base_shape.as_ref().map(Vec::len).unwrap_or(0);
                    let (d0a, d1a) = (attr_int(&inner, 0), attr_int(&inner, 1));
                    let (d0b, d1b) = (attr_int(&outer, 0), attr_int(&outer, 1));
                    let (Some(d0a), Some(d1a), Some(d0b), Some(d1b)) = (d0a, d1a, d0b, d1b) else {
                        continue;
                    };
                    let swap_matches = if ndim > 0 {
                        let normalize = |dim: i64| {
                            if dim >= 0 {
                                dim
                            } else {
                                ndim as i64 + dim
                            }
                        };
                        let (p0a, p1a) = (normalize(d0a), normalize(d1a));
                        let (p0b, p1b) = (normalize(d0b), normalize(d1b));
                        (p0a == p0b && p1a == p1b) || (p0a == p1b && p1a == p0b)
                    } else {
                        (d0a == d0b && d1a == d1b) || (d0a == d1b && d1a == d0b)
                    };
                    if swap_matches {
                        return Some(base_cid);
                    }
                }
            }
            None
        }
        "permute_composition" => {
            let cid_meta = meta(eg, cid);
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "permute" {
                    continue;
                }
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "permute" {
                        continue;
                    }
                    let (Some(p1), Some(p2)) =
                        (attr_int_tuple(&inner, 0), attr_int_tuple(&outer, 0))
                    else {
                        continue;
                    };
                    if p1.len() != p2.len() {
                        continue;
                    }
                    let mut composed = Vec::with_capacity(p2.len());
                    let mut valid = true;
                    for index in &p2 {
                        match usize::try_from(*index).ok().and_then(|i| p1.get(i)) {
                            Some(value) => composed.push(*value),
                            None => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    if composed
                        .iter()
                        .enumerate()
                        .all(|(index, value)| *value == index as i64)
                    {
                        return Some(base_cid);
                    }
                    return Some(add_node_attrs(
                        eg,
                        "permute",
                        vec![base_cid],
                        vec![tuple_attr(composed)],
                        cid_meta,
                    ));
                }
            }
            None
        }
        "reshape_collapse" => {
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "reshape" {
                    continue;
                }
                // Python raises IndexError when a reshape node has no attrs; the
                // port skips the node instead (crate-level divergence note).
                let target_shape = outer.attrs.first().cloned()?;
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "reshape" {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    let base_shape = shape(eg, base_cid);
                    if base_shape.is_some() && base_shape == cid_shape {
                        return Some(base_cid);
                    }
                    return Some(add_node_attrs(
                        eg,
                        "reshape",
                        vec![base_cid],
                        vec![target_shape],
                        cid_meta,
                    ));
                }
            }
            None
        }
        "reshape_identity" => {
            let base_shape = shape(eg, x);
            let out_shape = shape(eg, cid);
            match (base_shape, out_shape) {
                (Some(base), Some(out))
                    if base == out && base.iter().all(|dim| matches!(dim, Dim::Int(_))) =>
                {
                    Some(x)
                }
                _ => None,
            }
        }
        "transpose_matmul_duality" => {
            let y = y?;
            let cid_meta = meta(eg, cid);
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "transpose" {
                    continue;
                }
                let (Some(d0), Some(d1)) = (attr_int(&outer, 0), attr_int(&outer, 1)) else {
                    continue;
                };
                let mx = meta(eg, x);
                let my = meta(eg, y);
                let (Some(sx), Some(sy)) = (mx.shape.as_ref(), my.shape.as_ref()) else {
                    continue;
                };
                if sx.len() != 2 || sy.len() != 2 {
                    continue;
                }
                let axes = {
                    let a = d0.rem_euclid(2);
                    let b = d1.rem_euclid(2);
                    (a == 0 && b == 1) || (a == 1 && b == 0)
                };
                if !axes {
                    continue;
                }
                let ty = add_node_attrs(
                    eg,
                    "transpose",
                    vec![y],
                    vec![Attr::Int(0), Attr::Int(1)],
                    ClassMeta {
                        shape: Some(vec![sy[1].clone(), sy[0].clone()]),
                        dtype: my.dtype.clone(),
                        is_const: my.is_const,
                        scalar_val: None,
                    },
                );
                let tx = add_node_attrs(
                    eg,
                    "transpose",
                    vec![x],
                    vec![Attr::Int(0), Attr::Int(1)],
                    ClassMeta {
                        shape: Some(vec![sx[1].clone(), sx[0].clone()]),
                        dtype: mx.dtype.clone(),
                        is_const: mx.is_const,
                        scalar_val: None,
                    },
                );
                return Some(add_node(eg, "matmul", vec![ty, tx], cid_meta));
            }
            None
        }
        _ => None,
    }
}
