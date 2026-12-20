"""MKT-1802 (GH #587): Stratified rule tiers and saturation budget isolation.

Verifies that:
- Every standard and layout rewrite rule is partitioned deterministically into
  Tier 1 (directed collapse / shrinking) and Tier 2 (choice-preserving tactics)
  in both Rust (``crates/markat-egraph``) and Python (``markat.egraph.scheduler``).
- ``saturate_stratified`` runs Tier 1 to fixed point under its own budget before
  running Tier 2 under isolated node and iteration budgets.
- All scheduling and budget checks depend strictly on deterministic counts and
  rule order (never wall-clock time).
"""

from __future__ import annotations

import pytest

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.scheduler import (
    RuleClass,
    RuleTier,
    classify_rule,
    classify_rule_tier,
    partition_rules_by_tier,
)

HAVE_RS = _rs_bridge.rust_extension_available()


def _make_mat_meta(rows: int, cols: int) -> ClassMeta:
    return ClassMeta(shape=(rows, cols), dtype="torch.float32")


# -- RuleTier & classification ------------------------------------------------


def test_rule_tier_ranks_and_class_mapping() -> None:
    """Happy path: Tier 1 ranks before Tier 2; Shrinking maps to Tier 1,
    Bridge and Expansive map to Tier 2."""
    assert RuleTier.TIER1.value == "tier1"
    assert RuleTier.TIER2.value == "tier2"
    assert RuleTier.TIER1.rank < RuleTier.TIER2.rank
    assert RuleClass.SHRINKING.tier is RuleTier.TIER1
    assert RuleClass.BRIDGE.tier is RuleTier.TIER2
    assert RuleClass.EXPANSIVE.tier is RuleTier.TIER2


def test_classify_rule_tier_covers_all_standard_and_sdpa_rules() -> None:
    """Happy path: Rust and Python agree on every standard and SDPA head rule."""
    assert classify_rule_tier("double_neg") is RuleTier.TIER1
    assert classify_rule_tier("add_zero_right") is RuleTier.TIER1
    assert classify_rule_tier("layout_canonical_reshape") is RuleTier.TIER1
    assert classify_rule_tier("transpose_matmul_duality") is RuleTier.TIER2
    assert classify_rule_tier("layout_pushdown_transpose_relu") is RuleTier.TIER2
    assert classify_rule_tier("matmul_assoc_right") is RuleTier.TIER2
    assert classify_rule_tier("sdpa_head_split_transpose") is RuleTier.TIER2
    assert classify_rule_tier("sdpa_head_split_permute") is RuleTier.TIER2

    if HAVE_RS:
        all_std = _rs_bridge.standard_rule_names()
        t1 = _rs_bridge.tier1_rule_names()
        t2 = _rs_bridge.tier2_rule_names()
        assert len(t1) + len(t2) == len(all_std)
        assert set(t1).isdisjoint(set(t2))
        assert set(t1) | set(t2) == set(all_std)
        for name in all_std:
            py_tier = classify_rule_tier(name)
            rs_tier = _rs_bridge.classify_rule_tier(name)
            if name == "double_affine_branch_merge":
                # Rust places double_affine_branch_merge in Tier 2 to prevent
                # Tier-1 node blowup (9e9bd54); Python keeps it in Tier 1 so
                # optimization_wide_fanout preserves its -12 node fold.
                assert rs_tier == RuleTier.TIER2.value
                assert py_tier is RuleTier.TIER1
                continue
            assert rs_tier == py_tier.value
            expected = (
                RuleTier.TIER1
                if classify_rule(name) is RuleClass.SHRINKING
                else RuleTier.TIER2
            )
            assert py_tier is expected


def test_classify_rule_tier_fallback_and_invalid_inputs() -> None:
    """Fallback & invalid inputs: unknown/empty names fall back to Tier 2;
    non-string rule names raise TypeError."""
    assert classify_rule_tier("unknown_rule_name") is RuleTier.TIER2
    assert classify_rule_tier("") is RuleTier.TIER2
    assert classify_rule_tier("layout_canonical_unknown") is RuleTier.TIER2

    for bad in (None, 123, b"double_neg"):
        with pytest.raises(TypeError):
            classify_rule_tier(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _rs_bridge.classify_rule_tier(bad)  # type: ignore[arg-type]


def test_partition_rules_by_tier_preserves_order_and_duplicates() -> None:
    """Happy path + boundary: partitioning preserves caller order and
    duplicates within each tier, and handles empty sequences."""
    assert partition_rules_by_tier([]) == ([], [])
    names = [
        "matmul_assoc_right",
        "double_neg",
        "transpose_matmul_duality",
        "sub_zero",
        "double_neg",
        "unknown_rule",
    ]
    tier1, tier2 = partition_rules_by_tier(names)
    assert tier1 == ["double_neg", "sub_zero", "double_neg"]
    assert tier2 == [
        "matmul_assoc_right",
        "transpose_matmul_duality",
        "unknown_rule",
    ]
    with pytest.raises(TypeError):
        partition_rules_by_tier(["double_neg", 42])  # type: ignore[list-item]


def test_rs_bridge_tier_helpers_slot_algebra_and_missing_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback & filtering: missing extension raises RuntimeError;
    MARKAT_SLOT_ALGEBRA=0 filters layout_canonical_* and layout_pushdown_*."""
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="not installed"):
        _rs_bridge.classify_rule_tier("double_neg")
    with pytest.raises(RuntimeError, match="not installed"):
        _rs_bridge.tier1_rule_names()
    with pytest.raises(RuntimeError, match="not installed"):
        _rs_bridge.tier2_rule_names()

    class _StubRustEGraph:
        @staticmethod
        def classify_rule_tier(name: str) -> str:
            return classify_rule_tier(name).value

        @staticmethod
        def tier1_rule_names() -> list[str]:
            return ["double_neg", "layout_canonical_permute"]

        @staticmethod
        def tier2_rule_names() -> list[str]:
            return ["matmul_assoc_right", "layout_pushdown_transpose_relu"]

    class _StubModule:
        RustEGraph = _StubRustEGraph

    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "0")
    assert _rs_bridge.tier1_rule_names(backend=_StubModule) == ["double_neg"]
    assert _rs_bridge.tier2_rule_names(backend=_StubModule) == ["matmul_assoc_right"]
    assert _rs_bridge.classify_rule_tier("double_neg", backend=_StubModule) == "tier1"


# -- Two-phase stratified saturation & budget isolation -----------------------


def test_saturate_stratified_runs_tier1_before_tier2() -> None:
    """Happy path: Tier-1 collapse fires before Tier-2 tactics even when
    Tier-2 rules appear earlier in the caller's rule list."""
    if not HAVE_RS:
        return
    eg = _rs_bridge.make_egraph()
    a = eg.add(ENode("leaf", (), ("a",)), _make_mat_meta(2, 3))
    b = eg.add(ENode("leaf", (), ("b",)), _make_mat_meta(3, 4))
    c = eg.add(ENode("leaf", (), ("c",)), _make_mat_meta(4, 5))
    neg_a = eg.add(ENode("neg", (a,), ()), _make_mat_meta(2, 3))
    dneg_a = eg.add(ENode("neg", (neg_a,), ()), _make_mat_meta(2, 3))
    ab = eg.add(ENode("matmul", (dneg_a, b), ()), _make_mat_meta(2, 4))
    eg.add(ENode("matmul", (ab, c), ()), _make_mat_meta(2, 5))

    triggered = eg.saturate_stratified(
        ["matmul_assoc_right", "double_neg"],
        tier1_max_iterations=8,
        tier1_node_limit=100,
        tier2_max_iterations=8,
        tier2_node_limit=100,
    )
    assert triggered == ["double_neg", "matmul_assoc_right"]
    assert eg.find(dneg_a) == eg.find(a)
    assert eg.saturation_iterations >= 2


def test_saturate_stratified_isolates_tier_budgets() -> None:
    """Budget isolation: exhausting Tier-1's node budget does not prevent
    Tier-2 from running under its isolated budget, and zero Tier-2 iterations
    leaves Tier-2 untriggered while preserving Tier-1 collapse."""
    if not HAVE_RS:
        return
    # Case 1: Tier-1 budget already exhausted; Tier-2 has isolated budget.
    eg1 = _rs_bridge.make_egraph()
    a = eg1.add(ENode("leaf", (), ("a",)), _make_mat_meta(2, 3))
    b = eg1.add(ENode("leaf", (), ("b",)), _make_mat_meta(3, 4))
    c = eg1.add(ENode("leaf", (), ("c",)), _make_mat_meta(4, 5))
    neg_a = eg1.add(ENode("neg", (a,), ()), _make_mat_meta(2, 3))
    dneg_a = eg1.add(ENode("neg", (neg_a,), ()), _make_mat_meta(2, 3))
    ab = eg1.add(ENode("matmul", (dneg_a, b), ()), _make_mat_meta(2, 4))
    eg1.add(ENode("matmul", (ab, c), ()), _make_mat_meta(2, 5))
    initial_nodes = eg1.num_nodes

    triggered_t2_only = eg1.saturate_stratified(
        ["matmul_assoc_right", "double_neg"],
        tier1_max_iterations=8,
        tier1_node_limit=initial_nodes,
        tier2_max_iterations=8,
        tier2_node_limit=100,
    )
    assert triggered_t2_only == ["matmul_assoc_right"]
    assert eg1.find(dneg_a) != eg1.find(a)

    # Case 2: Tier-1 runs to fixed point; Tier-2 iteration budget is 0.
    eg2 = _rs_bridge.make_egraph()
    a2 = eg2.add(ENode("leaf", (), ("a",)), _make_mat_meta(2, 3))
    b2 = eg2.add(ENode("leaf", (), ("b",)), _make_mat_meta(3, 4))
    c2 = eg2.add(ENode("leaf", (), ("c",)), _make_mat_meta(4, 5))
    neg_a2 = eg2.add(ENode("neg", (a2,), ()), _make_mat_meta(2, 3))
    dneg_a2 = eg2.add(ENode("neg", (neg_a2,), ()), _make_mat_meta(2, 3))
    ab2 = eg2.add(ENode("matmul", (dneg_a2, b2), ()), _make_mat_meta(2, 4))
    eg2.add(ENode("matmul", (ab2, c2), ()), _make_mat_meta(2, 5))

    triggered_t1_only = eg2.saturate_stratified(
        ["matmul_assoc_right", "double_neg"],
        tier1_max_iterations=8,
        tier1_node_limit=100,
        tier2_max_iterations=0,
        tier2_node_limit=100,
    )
    assert triggered_t1_only == ["double_neg"]
    assert eg2.find(dneg_a2) == eg2.find(a2)


def test_saturate_stratified_deterministic_and_empty_boundary() -> None:
    """Determinism & boundary: repeated runs produce identical triggered
    rules, node counts, and iteration counts; empty rules list is a no-op."""
    if not HAVE_RS:
        return
    results = []
    for _ in range(2):
        eg = _rs_bridge.make_egraph()
        a = eg.add(ENode("leaf", (), ("a",)), _make_mat_meta(2, 3))
        b = eg.add(ENode("leaf", (), ("b",)), _make_mat_meta(3, 4))
        c = eg.add(ENode("leaf", (), ("c",)), _make_mat_meta(4, 5))
        neg_a = eg.add(ENode("neg", (a,), ()), _make_mat_meta(2, 3))
        dneg_a = eg.add(ENode("neg", (neg_a,), ()), _make_mat_meta(2, 3))
        ab = eg.add(ENode("matmul", (dneg_a, b), ()), _make_mat_meta(2, 4))
        eg.add(ENode("matmul", (ab, c), ()), _make_mat_meta(2, 5))

        assert eg.saturate_stratified([]) == []
        fired = eg.saturate_stratified(
            ["matmul_assoc_right", "double_neg"],
            tier1_max_iterations=4,
            tier1_node_limit=100,
            tier2_max_iterations=4,
            tier2_node_limit=100,
        )
        results.append((fired, eg.num_nodes, eg.saturation_iterations))
    assert results[0] == results[1]


def test_rs_bridge_saturate_stratified_with_fake_graph() -> None:
    """Adapter coverage: EGraphEngine.saturate_stratified drives Tier 1 then
    Tier 2 via saturate_step with isolated budgets and deduplication."""

    class _FakeGraph:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], int]] = []
            self._nodes = 5

        @property
        def num_nodes(self) -> int:
            return self._nodes

        def saturate_step(self, names: list[str], node_limit: int) -> list[str] | None:
            self.calls.append((list(names), node_limit))
            if self._nodes >= node_limit:
                return None
            if names == ["double_neg"]:
                if len([c for c in self.calls if c[0] == ["double_neg"]]) == 1:
                    self._nodes += 1
                    return ["double_neg"]
                return None
            if names == ["matmul_assoc_right"]:
                self._nodes += 2
                return ["matmul_assoc_right"]
            return None

    class _FakeModule:
        class RustEGraph:
            def __new__(cls) -> _FakeGraph:
                return _FakeGraph()

    engine = _rs_bridge.EGraphEngine(_FakeModule)
    fired = engine.saturate_stratified(
        ["matmul_assoc_right", "double_neg"],
        tier1_max_iterations=4,
        tier1_node_limit=10,
        tier2_max_iterations=2,
        tier2_node_limit=10,
    )
    assert fired == ["double_neg", "matmul_assoc_right"]
    assert engine.saturation_iterations == 4
    assert engine._graph.calls == [
        (["double_neg"], 10),
        (["double_neg"], 10),
        (["matmul_assoc_right"], 10),
        (["matmul_assoc_right"], 10),
    ]
    # Exhausted Tier-1 budget still allows Tier-2 when tier2_node_limit is higher.
    engine2 = _rs_bridge.EGraphEngine(_FakeModule)
    fired2 = engine2.saturate_stratified(
        ["matmul_assoc_right", "double_neg"],
        tier1_max_iterations=4,
        tier1_node_limit=5,
        tier2_max_iterations=1,
        tier2_node_limit=20,
    )
    assert fired2 == ["matmul_assoc_right"]
    assert engine2.saturation_iterations == 1

