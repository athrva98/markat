# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Profiler-guided structural ONNX subgraph rewrites for TensorRT 10 (EPIC 21).

All transforms operate on single ``ChoiceSite`` candidate ``GraphProto`` objects
without mutating their inputs, store synthesized weights in ``extra_outer_weights``
so base initializers are never duplicated across candidates, and preserve exact
dataflow boundaries for Stage-1/Stage-2 parity verification.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
from onnx import GraphProto, NodeProto, TensorProto, helper, numpy_helper
import torch


def _int_attr(node: NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _ints_attr(node: NodeProto, name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    for attr in node.attribute:
        if attr.name == name:
            return tuple(int(v) for v in attr.ints)
    return default


def _str_attr(node: NodeProto, name: str, default: str = "") -> str:
    for attr in node.attribute:
        if attr.name == name:
            raw = attr.s
            return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    return default


def _const_scalar_map(graph: GraphProto) -> dict[str, float]:
    out: dict[str, float] = {}
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.size == 1 and np.issubdtype(arr.dtype, np.number):
            out[init.name] = float(arr.reshape(-1)[0])
    for node in graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                    if arr.size == 1 and np.issubdtype(arr.dtype, np.number):
                        out[node.output[0]] = float(arr.reshape(-1)[0])
                    break
    return out


def _is_close_scalar(
    tensor_name: str,
    consts: Mapping[str, float],
    target: float,
    tol: float = 1e-3,
) -> bool:
    val = consts.get(tensor_name)
    return val is not None and math.isfinite(val) and abs(val - target) <= tol


def _make_tanh_gelu_nodes(
    x_name: str,
    out_name: str,
    prefix: str,
) -> list[NodeProto]:
    """Emit pure FP16-safe ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``."""
    c_half = f"{prefix}_half"
    c_one = f"{prefix}_one"
    c_k = f"{prefix}_k"
    c_coef = f"{prefix}_coef"
    x2 = f"{prefix}_x2"
    x3 = f"{prefix}_x3"
    cx3 = f"{prefix}_cx3"
    inner = f"{prefix}_inner"
    scaled = f"{prefix}_scaled"
    th = f"{prefix}_tanh"
    one_p = f"{prefix}_one_p"
    half_x = f"{prefix}_half_x"
    return [
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_half],
            name=f"{prefix}_c_half",
            value=numpy_helper.from_array(np.array(0.5, dtype=np.float32), name=c_half),
        ),
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_one],
            name=f"{prefix}_c_one",
            value=numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=c_one),
        ),
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_k],
            name=f"{prefix}_c_k",
            value=numpy_helper.from_array(
                np.array(math.sqrt(2.0 / math.pi), dtype=np.float32), name=c_k
            ),
        ),
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_coef],
            name=f"{prefix}_c_coef",
            value=numpy_helper.from_array(np.array(0.044715, dtype=np.float32), name=c_coef),
        ),
        helper.make_node("Mul", inputs=[x_name, x_name], outputs=[x2], name=f"{prefix}_x2"),
        helper.make_node("Mul", inputs=[x2, x_name], outputs=[x3], name=f"{prefix}_x3"),
        helper.make_node("Mul", inputs=[x3, c_coef], outputs=[cx3], name=f"{prefix}_cx3"),
        helper.make_node("Add", inputs=[x_name, cx3], outputs=[inner], name=f"{prefix}_inner"),
        helper.make_node("Mul", inputs=[inner, c_k], outputs=[scaled], name=f"{prefix}_scaled"),
        helper.make_node("Tanh", inputs=[scaled], outputs=[th], name=f"{prefix}_tanh"),
        helper.make_node("Add", inputs=[th, c_one], outputs=[one_p], name=f"{prefix}_one_p"),
        helper.make_node("Mul", inputs=[x_name, c_half], outputs=[half_x], name=f"{prefix}_half_x"),
        helper.make_node("Mul", inputs=[half_x, one_p], outputs=[out_name], name=f"{prefix}_out"),
    ]


def _match_one_plus_erf(
    tensor_name: str,
    producer: Mapping[str, NodeProto],
    consts: Mapping[str, float],
) -> tuple[str, set[int]] | None:
    """Match ``1 + erf(x / sqrt(2))`` or ``1 + erf(x * inv_sqrt2)`` in either operand order."""
    add_node = producer.get(tensor_name)
    if add_node is None or add_node.op_type != "Add" or len(add_node.input) != 2:
        return None
    for o_in, e_in in (
        (add_node.input[0], add_node.input[1]),
        (add_node.input[1], add_node.input[0]),
    ):
        if not _is_close_scalar(o_in, consts, 1.0):
            continue
        erf_node = producer.get(e_in)
        if erf_node is None or erf_node.op_type != "Erf" or len(erf_node.input) != 1:
            continue
        emul = producer.get(erf_node.input[0])
        if emul is None or emul.op_type not in ("Mul", "Div") or len(emul.input) != 2:
            continue
        if emul.op_type == "Div":
            if not _is_close_scalar(emul.input[1], consts, math.sqrt(2.0)):
                continue
            x_cand = emul.input[0]
        elif _is_close_scalar(emul.input[1], consts, 1.0 / math.sqrt(2.0)):
            x_cand = emul.input[0]
        elif _is_close_scalar(emul.input[0], consts, 1.0 / math.sqrt(2.0)):
            x_cand = emul.input[1]
        else:
            continue
        return x_cand, {id(add_node), id(erf_node), id(emul)}
    return None


def _match_decomposed_erf_gelu(
    mul_node: NodeProto,
    producer: Mapping[str, NodeProto],
    consts: Mapping[str, float],
) -> tuple[str, set[int]] | None:
    """Match all 3 associative forms of ``0.5 * x * (1 + erf(x / sqrt(2)))``."""
    if mul_node.op_type != "Mul" or len(mul_node.input) != 2:
        return None
    a_name, b_name = mul_node.input[0], mul_node.input[1]
    for lhs, rhs in ((a_name, b_name), (b_name, a_name)):
        # Form A: Mul(Mul(x, 0.5), 1 + erf(x / sqrt(2)))
        m_erf = _match_one_plus_erf(rhs, producer, consts)
        if m_erf is not None:
            x_cand, erf_ids = m_erf
            half_node = producer.get(lhs)
            if half_node is not None and half_node.op_type == "Mul" and len(half_node.input) == 2:
                if (half_node.input[0] == x_cand and _is_close_scalar(half_node.input[1], consts, 0.5)) or (
                    half_node.input[1] == x_cand and _is_close_scalar(half_node.input[0], consts, 0.5)
                ):
                    return x_cand, {id(mul_node), id(half_node), *erf_ids}

        # Form B: Mul(Mul(x, 1 + erf(x / sqrt(2))), 0.5)  (PyTorch opset-18 default!)
        if _is_close_scalar(rhs, consts, 0.5):
            inner = producer.get(lhs)
            if inner is not None and inner.op_type == "Mul" and len(inner.input) == 2:
                for il, ir in ((inner.input[0], inner.input[1]), (inner.input[1], inner.input[0])):
                    m_erf_b = _match_one_plus_erf(ir, producer, consts)
                    if m_erf_b is not None and m_erf_b[0] == il:
                        return il, {id(mul_node), id(inner), *m_erf_b[1]}

        # Form C: Mul(x, Mul(0.5, 1 + erf(x / sqrt(2))))
        inner_c = producer.get(rhs)
        if inner_c is not None and inner_c.op_type == "Mul" and len(inner_c.input) == 2:
            for il, ir in ((inner_c.input[0], inner_c.input[1]), (inner_c.input[1], inner_c.input[0])):
                if not _is_close_scalar(il, consts, 0.5):
                    continue
                m_erf_c = _match_one_plus_erf(ir, producer, consts)
                if m_erf_c is not None and m_erf_c[0] == lhs:
                    return lhs, {id(mul_node), id(inner_c), *m_erf_c[1]}
    return None


def rewrite_gelu_erf_to_tanh(
    src_graph: GraphProto,
    *,
    site_id: str,
    cand_idx: int,
) -> GraphProto | None:
    """Replace exact ``Gelu`` / decomposed ``Erf``-GELU with pure ``Tanh`` GELU."""
    consts = _const_scalar_map(src_graph)
    producer: dict[str, NodeProto] = {}
    for node in src_graph.node:
        for out in node.output:
            if out:
                producer[out] = node

    replace_by_id: dict[int, list[NodeProto]] = {}
    dead_ids: set[int] = set()
    replaced = 0

    for n_idx, node in enumerate(src_graph.node):
        if node.op_type == "Gelu" and node.input and node.output:
            approx = _str_attr(node, "approximate", "none")
            if approx == "tanh":
                continue
            prefix = f"{site_id}_c{cand_idx}_gt{replaced}"
            replace_by_id[id(node)] = _make_tanh_gelu_nodes(node.input[0], node.output[0], prefix)
            replaced += 1
            continue
        matched = _match_decomposed_erf_gelu(node, producer, consts)
        if matched is not None and node.output:
            x_name, sub_ids = matched
            if any(sid in dead_ids or sid in replace_by_id for sid in sub_ids):
                continue
            prefix = f"{site_id}_c{cand_idx}_gt{replaced}"
            replace_by_id[id(node)] = _make_tanh_gelu_nodes(x_name, node.output[0], prefix)
            dead_ids.update(sub_ids - {id(node)})
            replaced += 1

    if replaced == 0:
        return None

    # Only drop intermediate Erf/Add/Mul nodes whose outputs are not referenced externally.
    kept_consumers: dict[str, int] = {}
    out_names = {o.name for o in src_graph.output if o.name}
    for node in src_graph.node:
        if id(node) in dead_ids or id(node) in replace_by_id:
            continue
        for inp in node.input:
            if inp:
                kept_consumers[inp] = kept_consumers.get(inp, 0) + 1
    for new_nodes in replace_by_id.values():
        for nn_node in new_nodes:
            for inp in nn_node.input:
                if inp:
                    kept_consumers[inp] = kept_consumers.get(inp, 0) + 1

    new_body: list[NodeProto] = []
    for node in src_graph.node:
        nid = id(node)
        if nid in replace_by_id:
            new_body.extend(replace_by_id[nid])
            continue
        if nid in dead_ids:
            if any(o in out_names or kept_consumers.get(o, 0) > 0 for o in node.output if o):
                cloned = NodeProto()
                cloned.CopyFrom(node)
                new_body.append(cloned)
            continue
        cloned = NodeProto()
        cloned.CopyFrom(node)
        new_body.append(cloned)

    used_inputs = {inp for n in new_body for inp in n.input if inp}
    kept_inits = [init for init in src_graph.initializer if init.name in used_inputs]

    return helper.make_graph(
        nodes=new_body,
        name=f"{site_id}_c{cand_idx}_gelu_tanh",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=kept_inits,
    )


def rewrite_grouped_depthwise_multiplier(
    src_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    extra_outer_weights: dict[str, torch.Tensor],
    site_id: str,
    cand_idx: int,
    min_groups: int = 16,
    max_multiplier: int = 8,
) -> GraphProto | None:
    """Split ``Conv(in=G, out=G*M, group=G)`` into ``M`` pure depthwise convs + exact interleave.

    TensorRT 10's fast FP16 NHWC depthwise HMMA kernel requires ``out_ch == in_ch == group``;
    ``M > 1`` multiplier convs (e.g. FastViT downsamples) otherwise explode into ``G`` separate
    FP32 NCHW ``g1`` kernel launches. Channel interleaving via ``Unsqueeze(2) -> Concat(2) ->
    Reshape([0, G*M, 0, 0])`` is bit-exact for dynamic batch and spatial shapes.
    """
    new_nodes: list[NodeProto] = []
    rewritten = 0

    for n_idx, orig in enumerate(src_graph.node):
        if orig.op_type != "Conv" or len(orig.input) < 2 or not orig.output:
            cloned = NodeProto()
            cloned.CopyFrom(orig)
            new_nodes.append(cloned)
            continue
        grp = _int_attr(orig, "group", 1)
        w_name = orig.input[1]
        w = base_weights.get(w_name)
        if (
            grp < min_groups
            or w is None
            or w.ndim != 4
            or w.dtype != torch.float32
            or int(w.shape[1]) != 1
            or int(w.shape[0]) <= grp
            or int(w.shape[0]) % grp != 0
        ):
            cloned = NodeProto()
            cloned.CopyFrom(orig)
            new_nodes.append(cloned)
            continue
        mult = int(w.shape[0]) // grp
        if mult < 2 or mult > max_multiplier:
            cloned = NodeProto()
            cloned.CopyFrom(orig)
            new_nodes.append(cloned)
            continue

        b_tensor: torch.Tensor | None = None
        if len(orig.input) >= 3 and orig.input[2]:
            b_tensor = base_weights.get(orig.input[2])
            if b_tensor is None or b_tensor.ndim != 1 or int(b_tensor.shape[0]) != grp * mult:
                cloned = NodeProto()
                cloned.CopyFrom(orig)
                new_nodes.append(cloned)
                continue

        prefix = f"{site_id}_c{cand_idx}_dwsplit_{rewritten}"
        rewritten += 1
        unsq_outs: list[str] = []
        axes_name = f"{prefix}_axes"
        concat_out = f"{prefix}_concat"
        y_shape_name = f"{prefix}_y0_shape"
        s0_name = f"{prefix}_s0"
        s23_name = f"{prefix}_s23"
        c_gm_name = f"{prefix}_gm"
        c_0_name = f"{prefix}_i0"
        c_1_name = f"{prefix}_i1"
        c_2_name = f"{prefix}_i2"
        c_4_name = f"{prefix}_i4"
        target_shape_name = f"{prefix}_target_shape"

        new_nodes.append(
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[axes_name],
                name=f"{prefix}_axes_c",
                value=numpy_helper.from_array(np.array([2], dtype=np.int64), name=axes_name),
            )
        )

        # Grouped conv outputs channels contiguous per group: [g0_m0, ..., g0_m{M-1}, g1_m0, ...].
        first_y = ""
        for m_idx in range(mult):
            w_slice_name = f"__ponnx_w_{prefix}_w{m_idx}"
            extra_outer_weights[w_slice_name] = w[m_idx::mult].detach().contiguous().clone()
            c_inputs = [orig.input[0], w_slice_name]
            if b_tensor is not None:
                b_slice_name = f"__ponnx_w_{prefix}_b{m_idx}"
                extra_outer_weights[b_slice_name] = b_tensor[m_idx::mult].detach().contiguous().clone()
                c_inputs.append(b_slice_name)
            y_m = f"{prefix}_y{m_idx}"
            if m_idx == 0:
                first_y = y_m
            u_m = f"{prefix}_u{m_idx}"
            conv_node = NodeProto()
            conv_node.op_type = "Conv"
            conv_node.name = f"{prefix}_conv{m_idx}"
            conv_node.input.extend(c_inputs)
            conv_node.output.append(y_m)
            for attr in orig.attribute:
                if attr.name == "group":
                    conv_node.attribute.append(helper.make_attribute("group", grp))
                else:
                    copied_attr = conv_node.attribute.add()
                    copied_attr.CopyFrom(attr)
            new_nodes.append(conv_node)
            new_nodes.append(
                helper.make_node(
                    "Unsqueeze",
                    inputs=[y_m, axes_name],
                    outputs=[u_m],
                    name=f"{prefix}_unsq{m_idx}",
                )
            )
            unsq_outs.append(u_m)

        new_nodes.extend(
            [
                helper.make_node(
                    "Concat",
                    inputs=unsq_outs,
                    outputs=[concat_out],
                    name=f"{prefix}_cat",
                    axis=2,
                ),
                helper.make_node("Shape", inputs=[first_y], outputs=[y_shape_name], name=f"{prefix}_shape"),
                helper.make_node("Constant", inputs=[], outputs=[c_0_name], name=f"{prefix}_c0", value=numpy_helper.from_array(np.array([0], dtype=np.int64), name=c_0_name)),
                helper.make_node("Constant", inputs=[], outputs=[c_1_name], name=f"{prefix}_c1", value=numpy_helper.from_array(np.array([1], dtype=np.int64), name=c_1_name)),
                helper.make_node("Constant", inputs=[], outputs=[c_2_name], name=f"{prefix}_c2", value=numpy_helper.from_array(np.array([2], dtype=np.int64), name=c_2_name)),
                helper.make_node("Constant", inputs=[], outputs=[c_4_name], name=f"{prefix}_c4", value=numpy_helper.from_array(np.array([4], dtype=np.int64), name=c_4_name)),
                helper.make_node("Constant", inputs=[], outputs=[c_gm_name], name=f"{prefix}_cgm", value=numpy_helper.from_array(np.array([grp * mult], dtype=np.int64), name=c_gm_name)),
                helper.make_node("Slice", inputs=[y_shape_name, c_0_name, c_1_name], outputs=[s0_name], name=f"{prefix}_sl0"),
                helper.make_node("Slice", inputs=[y_shape_name, c_2_name, c_4_name], outputs=[s23_name], name=f"{prefix}_sl23"),
                helper.make_node("Concat", inputs=[s0_name, c_gm_name, s23_name], outputs=[target_shape_name], name=f"{prefix}_tshape", axis=0),
                helper.make_node("Reshape", inputs=[concat_out, target_shape_name], outputs=[orig.output[0]], name=f"{prefix}_reshape"),
            ]
        )

    if rewritten == 0:
        return None

    return helper.make_graph(
        nodes=new_nodes,
        name=f"{site_id}_c{cand_idx}_dwsplit",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=list(src_graph.initializer),
    )


def _pad_kernel_to_shape(w: torch.Tensor, target_kh: int, target_kw: int) -> torch.Tensor:
    kh, kw = int(w.shape[2]), int(w.shape[3])
    if kh == target_kh and kw == target_kw:
        return w
    ph = (target_kh - kh) // 2
    pw = (target_kw - kw) // 2
    return torch.nn.functional.pad(w, (pw, target_kw - kw - pw, ph, target_kh - kh - ph))


def _conv_identity_kernel(out_c: int, in_c_per_g: int, grp: int, kh: int, kw: int, dtype: torch.dtype) -> torch.Tensor:
    k = torch.zeros((out_c, in_c_per_g, kh, kw), dtype=dtype)
    cy, cx = kh // 2, kw // 2
    for ch in range(out_c):
        k[ch, ch % in_c_per_g, cy, cx] = 1.0
    return k


def rewrite_parallel_conv_reparam(
    src_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    extra_outer_weights: dict[str, torch.Tensor],
    site_id: str,
    cand_idx: int,
) -> GraphProto | None:
    """Algebraically fuse parallel same-stride ``Conv + Conv`` (and ``Conv + x``) branches."""
    producer: dict[str, NodeProto] = {}
    consumers: dict[str, int] = {}
    out_names = {o.name for o in src_graph.output if o.name}
    for node in src_graph.node:
        for out in node.output:
            if out:
                producer[out] = node
        for inp in node.input:
            if inp:
                consumers[inp] = consumers.get(inp, 0) + 1

    def _conv_info(node: NodeProto) -> tuple[str, torch.Tensor, torch.Tensor | None, tuple[int, int], tuple[int, int, int, int], tuple[int, int], int] | None:
        if node.op_type != "Conv" or len(node.input) < 2 or not node.output:
            return None
        w = base_weights.get(node.input[1])
        if w is None or w.ndim != 4 or w.dtype != torch.float32:
            return None
        kh, kw = int(w.shape[2]), int(w.shape[3])
        if kh % 2 == 0 or kw % 2 == 0:
            return None
        b: torch.Tensor | None = None
        if len(node.input) >= 3 and node.input[2]:
            b = base_weights.get(node.input[2])
            if b is None or b.ndim != 1 or int(b.shape[0]) != int(w.shape[0]):
                return None
        strides = _ints_attr(node, "strides", (1, 1))
        dilations = _ints_attr(node, "dilations", (1, 1))
        pads = _ints_attr(node, "pads", (0, 0, 0, 0))
        grp = _int_attr(node, "group", 1)
        if len(strides) != 2 or len(dilations) != 2 or len(pads) != 4:
            return None
        if dilations != (1, 1):
            return None
        return node.input[0], w, b, (strides[0], strides[1]), (pads[0], pads[1], pads[2], pads[3]), (dilations[0], dilations[1]), grp

    replace_by_id: dict[int, NodeProto] = {}
    dead_ids: set[int] = set()
    fused = 0

    for node in src_graph.node:
        if node.op_type != "Add" or len(node.input) != 2 or not node.output:
            continue
        lhs, rhs = node.input[0], node.input[1]
        n_l = producer.get(lhs)
        n_r = producer.get(rhs)
        if n_l is not None and n_r is not None and id(n_l) not in dead_ids and id(n_r) not in dead_ids:
            il = _conv_info(n_l)
            ir = _conv_info(n_r)
            if il is not None and ir is not None:
                xl, wl, bl, sl, pl, dl, gl = il
                xr, wr, br, sr, pr, dr, gr = ir
                same_pad_delta = (
                    (pl[0] - int(wl.shape[2]) // 2) == (pr[0] - int(wr.shape[2]) // 2)
                    and (pl[1] - int(wl.shape[3]) // 2) == (pr[1] - int(wr.shape[3]) // 2)
                    and pl[0] == pl[2]
                    and pl[1] == pl[3]
                    and pr[0] == pr[2]
                    and pr[1] == pr[3]
                )
                if (
                    xl == xr
                    and sl == sr
                    and gl == gr
                    and wl.shape[0] == wr.shape[0]
                    and wl.shape[1] == wr.shape[1]
                    and same_pad_delta
                    and consumers.get(lhs, 0) == 1
                    and consumers.get(rhs, 0) == 1
                    and lhs not in out_names
                    and rhs not in out_names
                ):
                    tkh = max(int(wl.shape[2]), int(wr.shape[2]))
                    tkw = max(int(wl.shape[3]), int(wr.shape[3]))
                    w_sum = _pad_kernel_to_shape(wl, tkh, tkw) + _pad_kernel_to_shape(wr, tkh, tkw)
                    tph = max(pl[0], pr[0])
                    tpw = max(pl[1], pr[1])
                    prefix = f"{site_id}_c{cand_idx}_reparam_{fused}"
                    w_out = f"__ponnx_w_{prefix}_w"
                    extra_outer_weights[w_out] = w_sum.detach().contiguous().clone()
                    c_inputs = [xl, w_out]
                    if bl is not None or br is not None:
                        b_zero = torch.zeros((int(w_sum.shape[0]),), dtype=torch.float32)
                        b_sum = (bl if bl is not None else b_zero) + (br if br is not None else b_zero)
                        b_out = f"__ponnx_w_{prefix}_b"
                        extra_outer_weights[b_out] = b_sum.detach().contiguous().clone()
                        c_inputs.append(b_out)
                    replace_by_id[id(node)] = helper.make_node(
                        "Conv",
                        inputs=c_inputs,
                        outputs=[node.output[0]],
                        name=f"{prefix}_conv",
                        strides=list(sl),
                        pads=[tph, tpw, tph, tpw],
                        dilations=list(dl),
                        group=gl,
                    )
                    dead_ids.add(id(n_l))
                    dead_ids.add(id(n_r))
                    fused += 1
                    continue

        # Check Conv(x) + x identity skip fusion.
        for c_in, id_in in ((lhs, rhs), (rhs, lhs)):
            nc = producer.get(c_in)
            if nc is None or id(nc) in dead_ids:
                continue
            ic = _conv_info(nc)
            if ic is None:
                continue
            xc, wc, bc, sc, pc, dc, gc = ic
            out_c, in_c_per_g, kh, kw = (int(d) for d in wc.shape)
            if (
                xc == id_in
                and sc == (1, 1)
                and pc == (kh // 2, kw // 2, kh // 2, kw // 2)
                and out_c == in_c_per_g * gc
                and consumers.get(c_in, 0) == 1
                and c_in not in out_names
            ):
                w_sum = wc + _conv_identity_kernel(out_c, in_c_per_g, gc, kh, kw, wc.dtype)
                prefix = f"{site_id}_c{cand_idx}_reparam_{fused}"
                w_out = f"__ponnx_w_{prefix}_w"
                extra_outer_weights[w_out] = w_sum.detach().contiguous().clone()
                c_inputs = [xc, w_out]
                if bc is not None:
                    b_out = f"__ponnx_w_{prefix}_b"
                    extra_outer_weights[b_out] = bc.detach().contiguous().clone()
                    c_inputs.append(b_out)
                replace_by_id[id(node)] = helper.make_node(
                    "Conv",
                    inputs=c_inputs,
                    outputs=[node.output[0]],
                    name=f"{prefix}_conv_id",
                    strides=[1, 1],
                    pads=list(pc),
                    dilations=list(dc),
                    group=gc,
                )
                dead_ids.add(id(nc))
                fused += 1
                break

    if fused == 0:
        return None

    new_body: list[NodeProto] = []
    for node in src_graph.node:
        nid = id(node)
        if nid in replace_by_id:
            new_body.append(replace_by_id[nid])
            continue
        if nid in dead_ids:
            continue
        cloned = NodeProto()
        cloned.CopyFrom(node)
        new_body.append(cloned)

    return helper.make_graph(
        nodes=new_body,
        name=f"{site_id}_c{cand_idx}_reparam",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=list(src_graph.initializer),
    )


def build_trt_structural_variants(
    base_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    extra_outer_weights: dict[str, torch.Tensor],
    site_id: str,
    start_cand_idx: int,
) -> list[tuple[GraphProto, str]]:
    """Build deterministic profiler-targeted structural ONNX variants for ``base_graph``."""
    variants: list[tuple[GraphProto, str]] = []
    next_idx = start_cand_idx

    # 1. Parallel-branch Conv2d reparameterization (MobileOne/RepVGG/RepViT).
    reparam = rewrite_parallel_conv_reparam(
        base_graph,
        base_weights=base_weights,
        extra_outer_weights=extra_outer_weights,
        site_id=site_id,
        cand_idx=next_idx,
    )
    if reparam is not None:
        next_idx += 1

    # 2. Grouped depthwise-multiplier split (compose on top of reparam when both fire,
    #    and place the combined graph FIRST so precision candidates build on top of it).
    dw_src = reparam if reparam is not None else base_graph
    dw_split = rewrite_grouped_depthwise_multiplier(
        dw_src,
        base_weights={**base_weights, **extra_outer_weights},
        extra_outer_weights=extra_outer_weights,
        site_id=site_id,
        cand_idx=next_idx,
    )
    if dw_split is not None:
        variants.append((dw_split, "grouped_depthwise_split"))
        next_idx += 1
    if reparam is not None:
        variants.append((reparam, "parallel_conv_reparam"))

    # 3. Pure-Tanh GELU lowering (compose on top of dw_split/reparam when both match).
    gt_src = dw_split if dw_split is not None else (reparam if reparam is not None else base_graph)
    gt = rewrite_gelu_erf_to_tanh(
        gt_src,
        site_id=site_id,
        cand_idx=next_idx,
    )
    if gt is not None:
        variants.insert(0, (gt, "gelu_erf_to_tanh"))
        next_idx += 1

    return variants
