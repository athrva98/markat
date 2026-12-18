"""MKT-1805 (GH #590): Tier-2 idiom recognition, attention specialization & structured weight rules."""

from __future__ import annotations

import math

import pytest

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.scheduler import RuleTier, classify_rule_tier

HAVE_RS = _rs_bridge.rust_extension_available()

MKT_1805_RULES = (
    "decomposed_attn_to_sdpa",
    "sdpa_to_decomposed_attn",
    "decomposed_attn_masked_to_sdpa",
    "sdpa_masked_to_decomposed_attn",
    "decomposed_rms_to_rms_norm",
    "rms_norm_to_decomposed_rms",
    "decomposed_rope_to_rope",
    "rope_to_decomposed_rope",
    "sinusoidal_pe_loop_to_batched_sin",
    "batched_sin_to_sinusoidal_pe_loop",
    "sdpa_to_block_sparse_attn",
    "block_sparse_attn_to_sdpa",
    "linear_to_svd",
    "svd_to_linear",
    "linear_block_diag_to_block_linear",
    "block_linear_to_linear_block_diag",
)


def _var(eg: _rs_bridge.EGraphEngine, name: str, shape: tuple[int, ...], dtype: str = "torch.float32") -> int:
    return eg.add(ENode("var", (), (name,)), ClassMeta(shape=shape, dtype=dtype))


def _ops_in_class(eg: _rs_bridge.EGraphEngine, cid: int) -> set[str]:
    return {node.op for node in eg.classes[eg.find(cid)].nodes}


def test_mkt_1805_rules_are_tier2_in_python_and_rust() -> None:
    """Every MKT-1805 rule classifies as Tier 2 and is opt-in (excluded from standard_rule_names)."""
    if HAVE_RS:
        assert set(_rs_bridge.idiom_structured_rule_names()) == set(MKT_1805_RULES)
        std_names = set(_rs_bridge.standard_rule_names())
        t1_names = set(_rs_bridge.tier1_rule_names())
        t2_names = set(_rs_bridge.tier2_rule_names())
    for name in MKT_1805_RULES:
        assert classify_rule_tier(name) is RuleTier.TIER2
        if HAVE_RS:
            assert _rs_bridge.classify_rule_tier(name) == "tier2"
            assert name not in std_names
            assert name not in t1_names
            assert name not in t2_names


def test_idiom_rules_bidirectional_and_keep_baselines_alive() -> None:
    """Happy path: decomposed <-> canonical idiom rules keep both derivations alive."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    q = _var(eg, "q", (2, 4, 16, 32))
    k = _var(eg, "k", (2, 4, 16, 32))
    v = _var(eg, "v", (2, 4, 16, 32))
    m = _var(eg, "m", (1, 1, 16, 16))
    attn = eg.add(
        ENode("decomposed_attn", (q, k, v), (0.0,)),
        ClassMeta(shape=(2, 4, 16, 32), dtype="torch.float32"),
    )
    masked = eg.add(
        ENode("decomposed_attn", (q, k, v, m), (0.0,)),
        ClassMeta(shape=(2, 4, 16, 32), dtype="torch.float32"),
    )

    x_rms = _var(eg, "x_rms", (2, 16, 64))
    w_rms = _var(eg, "w_rms", (64,))
    rms = eg.add(
        ENode("decomposed_rms", (x_rms, w_rms), (1e-5,)),
        ClassMeta(shape=(2, 16, 64), dtype="torch.float32"),
    )

    cos = _var(eg, "cos", (1, 16, 32))
    sin = _var(eg, "sin", (1, 16, 32))
    rope = eg.add(
        ENode("decomposed_rope", (q, cos, sin), ()),
        ClassMeta(shape=(2, 4, 16, 32), dtype="torch.float32"),
    )

    pos = _var(eg, "pos", (16, 1))
    inv = _var(eg, "inv", (1, 32))
    pe = eg.add(
        ENode("sinusoidal_pe_loop", (pos, inv), ()),
        ClassMeta(shape=(16, 32), dtype="torch.float32"),
    )

    eg.saturate_stratified(
        [
            "decomposed_attn_to_sdpa",
            "sdpa_to_decomposed_attn",
            "decomposed_attn_masked_to_sdpa",
            "sdpa_masked_to_decomposed_attn",
            "decomposed_rms_to_rms_norm",
            "rms_norm_to_decomposed_rms",
            "decomposed_rope_to_rope",
            "rope_to_decomposed_rope",
            "sinusoidal_pe_loop_to_batched_sin",
            "batched_sin_to_sinusoidal_pe_loop",
        ],
        tier1_max_iterations=2,
        tier2_max_iterations=4,
    )

    assert {"decomposed_attn", "sdpa"} <= _ops_in_class(eg, attn)
    assert {"decomposed_attn", "sdpa"} <= _ops_in_class(eg, masked)
    assert {"decomposed_rms", "rms_norm"} <= _ops_in_class(eg, rms)
    assert {"decomposed_rope", "rope"} <= _ops_in_class(eg, rope)
    assert {"sinusoidal_pe_loop", "batched_sin"} <= _ops_in_class(eg, pe)


def test_idiom_rules_decline_invalid_shapes_and_complex_dtypes() -> None:
    """Boundary/invalid inputs: mismatched shapes and complex dtypes decline cleanly."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    q = _var(eg, "q", (2, 4, 16, 32))
    k_bad = _var(eg, "k_bad", (2, 4, 16, 64))
    v = _var(eg, "v", (2, 4, 16, 32))
    bad_attn = eg.add(ENode("decomposed_attn", (q, k_bad, v), ()))

    qc = _var(eg, "qc", (2, 4, 16, 32), dtype="torch.complex64")
    cplx_attn = eg.add(ENode("decomposed_attn", (qc, qc, qc), ()))

    x_rms = _var(eg, "x", (2, 16, 64))
    w_bad = _var(eg, "w_bad", (32,))
    bad_rms = eg.add(ENode("decomposed_rms", (x_rms, w_bad), ()))

    cos = _var(eg, "cos", (1, 16, 32))
    sin_bad = _var(eg, "sin_bad", (1, 8, 32))
    bad_rope = eg.add(ENode("decomposed_rope", (q, cos, sin_bad), ()))

    triggered = eg.saturate(
        [
            "decomposed_attn_to_sdpa",
            "decomposed_rms_to_rms_norm",
            "decomposed_rope_to_rope",
        ]
    )
    assert triggered == []
    assert _ops_in_class(eg, bad_attn) == {"decomposed_attn"}
    assert _ops_in_class(eg, cplx_attn) == {"decomposed_attn"}
    assert _ops_in_class(eg, bad_rms) == {"decomposed_rms"}
    assert _ops_in_class(eg, bad_rope) == {"decomposed_rope"}


def test_sdpa_block_sparse_specialization_and_error_bound() -> None:
    """Happy path + declines: sdpa <-> block_sparse_attn propagates error_bound."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    q = _var(eg, "q", (1, 4, 64, 32))
    k = _var(eg, "k", (1, 4, 64, 32))
    v = _var(eg, "v", (1, 4, 64, 32))
    mask = eg.add(
        ENode("block_mask", (), (16, 16, 0.75, 0.015)),
        ClassMeta(shape=(1, 1, 64, 64), dtype="torch.bool"),
    )
    sdpa = eg.add(
        ENode("sdpa", (q, k, v, mask), (0.0, 0, 0.125)),
        ClassMeta(shape=(1, 4, 64, 32), dtype="torch.float32"),
    )
    causal = eg.add(ENode("sdpa", (q, k, v, mask), (0.0, 1, 0.125)))
    dropout = eg.add(ENode("sdpa", (q, k, v, mask), (0.1, 0, 0.125)))
    dense_mask = eg.add(ENode("block_mask", (), (16, 16, 0.0)))
    dense_sdpa = eg.add(ENode("sdpa", (q, k, v, dense_mask), ()))

    eg.saturate(["sdpa_to_block_sparse_attn", "block_sparse_attn_to_sdpa"])

    assert {"sdpa", "block_sparse_attn"} <= _ops_in_class(eg, sdpa)
    assert eg.class_error_bound(sdpa) == pytest.approx(0.015)
    assert _ops_in_class(eg, causal) == {"sdpa"}
    assert _ops_in_class(eg, dropout) == {"sdpa"}
    assert _ops_in_class(eg, dense_sdpa) == {"sdpa"}


def test_structured_svd_and_block_diag_rules_and_error_bound_propagation() -> None:
    """Structured weight rules keep baselines alive and propagate error_bound downstream."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    x = _var(eg, "x", (2, 16, 64))
    w = eg.add(
        ENode("w_ref", (), ("lin.weight",)),
        ClassMeta(shape=(32, 64), dtype="torch.float32", is_const=True, error_bound=0.0),
    )
    lin = eg.add(
        ENode("linear", (x, w), (8, 0.025)),
        ClassMeta(shape=(2, 16, 32), dtype="torch.float32"),
    )
    eg.saturate(["linear_to_svd", "svd_to_linear"])

    assert eg.class_error_bound(lin) == pytest.approx(0.025)
    nodes = list(eg.classes[eg.find(lin)].nodes)
    assert any(n.op == "linear" and eg.find(n.args[0]) == eg.find(x) for n in nodes)
    assert any(n.op == "linear" and eg.find(n.args[0]) != eg.find(x) for n in nodes)

    # Downstream op inherits error_bound automatically via add().
    act = eg.add(ENode("relu", (lin,), ()), ClassMeta(shape=(2, 16, 32), dtype="torch.float32"))
    assert eg.class_error_bound(act) == pytest.approx(0.025)

    # Block-diagonal linear specialization (bidirectional, exact 0.0 error_bound).
    xb = _var(eg, "xb", (2, 16, 16))
    b0 = _var(eg, "b0", (8, 8))
    b1 = _var(eg, "b1", (8, 8))
    w_bd = eg.add(ENode("w_block_diag", (b0, b1), ()))
    lin_bd = eg.add(ENode("linear", (xb, w_bd), ()))
    eg.saturate(["linear_block_diag_to_block_linear", "block_linear_to_linear_block_diag"])
    assert {"linear", "block_diag_linear"} <= _ops_in_class(eg, lin_bd)
    assert eg.class_error_bound(lin_bd) == pytest.approx(0.0)


def test_rs_bridge_error_bound_forwarding_and_nan_propagation() -> None:
    """_rs_bridge forwards error_bound and propagates child error_bound including NaN."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    a = eg.add(ENode("var", (), ("a",)), ClassMeta(shape=(4, 4), error_bound=0.05))
    b = eg.add(ENode("relu", (a,), ()))
    assert abs((eg.class_error_bound(b) or 0.0) - 0.05) < 1e-12

    c_nan = eg.add(ENode("var", (), ("c_nan",)), ClassMeta(shape=(4, 4), error_bound=float("nan")))
    d = eg.add(ENode("add", (a, c_nan), ()))
    err_d = eg.class_error_bound(d)
    assert err_d is not None and math.isnan(err_d)
