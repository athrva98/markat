"""MKT-1385 slice 1: deterministic CERES-style saturation scheduling.

The scheduler is a pure deterministic core (rule classification, stable
scheduled order, exponential backoff quotas/bans, structural match utility)
mirrored in Python (``markat.egraph.scheduler``) and Rust
(``crates/markat-egraph/src/scheduler.rs``). The Rust saturation driver
consults it only under node-budget pressure (``is_pressured``); with a
generous budget the legacy caller order runs unchanged, so selections and
golden signatures stay byte-identical on the non-pressured path.

Integration contract pinned here with deterministic observables only (node
counts, triggered order, class merges -- never wall-clock): under a tight
node limit that pressures the budget, a shrinking rule listed *after* an
expansive associative rule still fires in iteration 1, where the legacy
flat order exhausts the budget on the expansive rule first and the
shrinking rule never runs.
"""

from __future__ import annotations

import pytest
import torch

from markat.config import AlgebraicConfig
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.scheduler import (
    BASE_EXPANSIVE_QUOTA,
    RuleClass,
    SchedulerState,
    classify_rule,
    expansive_quota,
    is_pressured,
    match_utility,
    scheduled_rule_names,
)

HAVE_RS = _rs_bridge.rust_extension_available()


# -- classification ----------------------------------------------------------


def test_classification_covers_every_standard_rule_exactly_once() -> None:
    """Success path: every native rule name classifies, and the three
    classes partition the standard set (Rust list is the oracle when the
    extension is present; the scheduler's own shrinking/bridge/expansive
    samples carry the contract in extension-free runs)."""
    assert classify_rule("double_neg") is RuleClass.SHRINKING
    assert classify_rule("matmul_assoc_right") is RuleClass.EXPANSIVE
    assert classify_rule("transpose_matmul_duality") is RuleClass.BRIDGE
    assert classify_rule("layout_pushdown_transpose_relu") is RuleClass.BRIDGE
    assert classify_rule("layout_canonical_reshape") is RuleClass.SHRINKING
    # Per-rewrite reads (rules.rs): concat_matmul_fuse turns one matmul over
    # cats into add(matmul, matmul) -- expansive; concat_matmul_split and
    # matmul_concat_fuse each collapse two matmuls into one -- shrinking.
    assert classify_rule("concat_matmul_fuse") is RuleClass.EXPANSIVE
    assert classify_rule("concat_matmul_split") is RuleClass.SHRINKING
    assert classify_rule("matmul_concat_fuse") is RuleClass.SHRINKING
    # MKT-1387 ortho rewrites, by behavior: cancel and sdpa-boundary drop
    # collapse orthos away (Shrinking); add/rms_norm/conv2d/matmul are
    # pushdown/form changes (Bridge). MKT-1405 head-split folds are Bridge
    # form changes, like the sdpa batch rules.
    assert classify_rule("ortho_mul_cancel") is RuleClass.SHRINKING
    assert classify_rule("ortho_mul_sdpa") is RuleClass.SHRINKING
    assert classify_rule("ortho_mul_add") is RuleClass.BRIDGE
    assert classify_rule("ortho_mul_rms_norm") is RuleClass.BRIDGE
    assert classify_rule("ortho_mul_conv2d") is RuleClass.BRIDGE
    assert classify_rule("ortho_mul_matmul") is RuleClass.BRIDGE
    assert classify_rule("sdpa_head_split_transpose") is RuleClass.BRIDGE
    assert classify_rule("sdpa_head_split_permute") is RuleClass.BRIDGE
    for h_rule in (
        "horizontal_linear_fuse",
        "horizontal_linear_bias_fuse",
        "horizontal_conv1d_fuse",
        "horizontal_conv1d_bias_fuse",
        "horizontal_conv2d_fuse",
        "horizontal_conv2d_bias_fuse",
    ):
        assert classify_rule(h_rule) is RuleClass.BRIDGE
    if HAVE_RS:
        names = _rs_bridge.standard_rule_names()
        assert len(names) == 82
        classes = {name: classify_rule(name) for name in names}
        assert set(classes.values()) == set(RuleClass)
        expansive = {n for n, c in classes.items() if c is RuleClass.EXPANSIVE}
        assert expansive == {
            "matmul_assoc_right",
            "matmul_assoc_left",
            "affine_matmul_collapse",
            "matmul_transpose_assoc_right",
            "matmul_transpose_assoc_left",
            "matmul_permute_assoc_right",
            "matmul_permute_assoc_left",
            "concat_matmul_fuse",
        }
        counts = {
            rule_class: sum(1 for c in classes.values() if c is rule_class)
            for rule_class in RuleClass
        }
        assert counts == {
            RuleClass.SHRINKING: 34,
            RuleClass.BRIDGE: 40,
            RuleClass.EXPANSIVE: 8,
        }


def test_classification_unknown_and_malformed_names_fall_back_to_bridge() -> None:
    """Fallback path: unknown names (inert in the native loop) schedule as
    bridge rules -- after shrinking, before expansive -- never first."""
    assert classify_rule("no_such_rule") is RuleClass.BRIDGE
    assert classify_rule("") is RuleClass.BRIDGE
    assert classify_rule("layout_canonical_nope") is RuleClass.BRIDGE
    assert classify_rule("layout_pushdown_whatever") is RuleClass.BRIDGE


def test_classify_rejects_non_string_names() -> None:
    """Invalid input: classification is typed; a non-string is a TypeError,
    matching the bridge's rule-name contract."""
    for bad in (None, 7, b"double_neg"):
        with pytest.raises(TypeError):
            classify_rule(bad)  # type: ignore[arg-type]


# -- scheduled order ----------------------------------------------------------


def test_scheduled_order_is_stable_shrinking_bridge_expansive() -> None:
    """Success path: stable partition by class rank; caller order inside a
    class and duplicates are preserved."""
    names = [
        "matmul_assoc_left",
        "double_neg",
        "transpose_matmul_duality",
        "matmul_assoc_right",
        "sub_zero",
        "double_neg",
        "no_such_rule",
    ]
    assert scheduled_rule_names(names) == [
        "double_neg",
        "sub_zero",
        "double_neg",
        "transpose_matmul_duality",
        "no_such_rule",
        "matmul_assoc_left",
        "matmul_assoc_right",
    ]
    assert scheduled_rule_names([]) == []


def test_scheduled_order_rejects_non_string_names() -> None:
    with pytest.raises(TypeError):
        scheduled_rule_names(["double_neg", object()])  # type: ignore[list-item]


# -- pressure gate -------------------------------------------------------------


def test_is_pressured_boundary_is_exact() -> None:
    """Boundary: pressured iff the remaining budget fits at most the
    current graph again (2 * num_nodes >= node_limit), with a non-empty
    graph. A zero/negative limit never pressures (the driver stops before
    iterating anyway); an empty graph never pressures."""
    assert is_pressured(20, 40) is True
    assert is_pressured(19, 40) is False
    assert is_pressured(10, 2500) is False
    assert is_pressured(0, 10) is False
    assert is_pressured(10, 0) is False
    assert is_pressured(10, -5) is False


def test_is_pressured_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        is_pressured(-1, 40)
    for bad in (True, 1.5, "3"):
        with pytest.raises(TypeError):
            is_pressured(bad, 40)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            is_pressured(20, bad)  # type: ignore[arg-type]


# -- backoff state machine ------------------------------------------------------


def test_expansive_quota_halves_exponentially_to_floor_of_one() -> None:
    assert expansive_quota(0) == BASE_EXPANSIVE_QUOTA
    assert expansive_quota(1) == BASE_EXPANSIVE_QUOTA // 2
    assert expansive_quota(2) == BASE_EXPANSIVE_QUOTA // 4
    assert expansive_quota(3) == 1
    assert expansive_quota(30) == 1
    with pytest.raises(ValueError):
        expansive_quota(-1)
    with pytest.raises(TypeError):
        expansive_quota(True)  # type: ignore[arg-type]


def test_backoff_ban_window_is_two_to_the_exponent_iterations() -> None:
    """A deferred (rule, class) pair is banned for exactly 2**e scheduled
    iterations following the exceed iteration (e = run-lifetime exceed
    count for the pair, capped); expiry ends the window only."""
    state = SchedulerState()
    assert state.quota("matmul_assoc_right") == BASE_EXPANSIVE_QUOTA
    state.begin_iteration()  # iteration 1
    state.record_exceed("matmul_assoc_right", [7])
    assert state.banned_until("matmul_assoc_right", 7) == 3
    assert state.is_banned("matmul_assoc_right", 7)
    assert state.is_banned("matmul_assoc_right", 8) is False
    assert state.quota("matmul_assoc_right") == BASE_EXPANSIVE_QUOTA // 2
    assert state.begin_iteration() == 2
    assert state.is_banned("matmul_assoc_right", 7)  # 2**1 == 2 iterations: t=2,3
    assert state.begin_iteration() == 3
    assert state.is_banned("matmul_assoc_right", 7)
    assert state.begin_iteration() == 4
    assert state.iteration == 4
    assert state.is_banned("matmul_assoc_right", 7) is False  # expired at t=4
    assert state.banned_until("matmul_assoc_right", 7) is None  # pruned
    assert state.banned_until("matmul_assoc_right", 99) is None  # never banned
    # The exponent is run-lifetime memory: expiry ends the ban window, not
    # the backoff level, so a later exceed bans for 2**2 iterations.
    assert state.ban_exponent("matmul_assoc_right", 7) == 1
    # The per-rule quota exponent is run-lifetime: no decay back to base.
    assert state.quota("matmul_assoc_right") == BASE_EXPANSIVE_QUOTA // 2


def test_backoff_reexceed_bans_longer_and_caps_exponent() -> None:
    state = SchedulerState()
    for expected_exponent in (1, 2, 3, 4, 5, 6, 6):
        # Re-banning requires the previous ban to have expired in the pure
        # state machine's terms: advance past it before recording again.
        while state.is_banned("r", 1):
            state.begin_iteration()
        state.begin_iteration()
        state.record_exceed("r", [1])
        assert state.ban_exponent("r", 1) == expected_exponent


def test_record_exceed_empty_and_invalid_inputs() -> None:
    state = SchedulerState()
    state.begin_iteration()
    state.record_exceed("matmul_assoc_right", [])  # no-op, quota untouched
    assert state.quota("matmul_assoc_right") == BASE_EXPANSIVE_QUOTA
    # Duplicate deferred classes are one exceed for that pair, not two:
    # several deferred matches can share a root class in one iteration.
    state.record_exceed("matmul_assoc_right", [7, 7, 7])
    assert state.ban_exponent("matmul_assoc_right", 7) == 1
    assert state.rule_exponent("matmul_assoc_right") == 1
    with pytest.raises(ValueError):
        state.record_exceed("r", [-1])
    with pytest.raises(TypeError):
        state.record_exceed("r", [True])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        state.record_exceed(7, [1])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        state.is_banned("r", "x")  # type: ignore[arg-type]
    for probe in (state.is_banned, state.ban_exponent, state.banned_until):
        with pytest.raises(ValueError, match="non-negative"):
            probe("r", -1)
    with pytest.raises(TypeError):
        state.banned_until(7, 1)  # type: ignore[arg-type]


def test_match_utility_orders_const_unlocking_matches_first() -> None:
    """Utility is a pure integer score: const-constant unlocks dominate,
    then a const class root, then shared-substitution siblings."""
    unlocked = match_utility(cid_is_const=False, const_subst_count=2, shared_subst=False)
    shared = match_utility(cid_is_const=True, const_subst_count=0, shared_subst=True)
    plain = match_utility(cid_is_const=False, const_subst_count=0, shared_subst=False)
    assert unlocked > shared > plain
    assert match_utility(cid_is_const=True, const_subst_count=1, shared_subst=True) == (
        4 * 1 + 2 + 1
    )
    with pytest.raises(ValueError):
        match_utility(cid_is_const=False, const_subst_count=-1, shared_subst=False)


# -- driver integration (Rust engine) ------------------------------------------


def _leaf(engine, name: str) -> int:
    return engine.add(
        ENode("leaf", (), (name,)), ClassMeta(shape=(8, 8), dtype=torch.float32)
    )


def _build_tight_workload(engine) -> tuple[int, int]:
    """8-matrix left-nested matmul chain (40-tight starves double_neg under
    the legacy flat order) plus one double negation (the shrinking rule)."""
    current = _leaf(engine, "X")
    for index in range(8):
        factor = _leaf(engine, f"M{index}")
        current = engine.add(
            ENode("matmul", (current, factor)),
            ClassMeta(shape=(8, 8), dtype=torch.float32),
        )
    neg_leaf = _leaf(engine, "dnx")
    inner = engine.add(
        ENode("neg", (neg_leaf,)), ClassMeta(shape=(8, 8), dtype=torch.float32)
    )
    double_neg_top = engine.add(
        ENode("neg", (inner,)), ClassMeta(shape=(8, 8), dtype=torch.float32)
    )
    assert engine.num_nodes == 20
    return double_neg_top, neg_leaf


def _require_rs() -> bool:
    """Extension guard in the benchmark-suite idiom: fail loudly under the
    harness gate, otherwise report False and let the caller return (the
    wheels job re-runs this file against the built extension)."""
    if HAVE_RS:
        return True
    if _rs_bridge.require_rust_extension():
        raise AssertionError(
            "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable"
        )
    return False


def test_pressured_budget_runs_shrinking_rule_before_expansive() -> None:
    """Success path under pressure: caller order lists the expansive assoc
    rule first, but at 20 nodes under a 40 cap the budget is pressured, so
    the scheduler runs double_neg first -- it merges in iteration 1 while
    the legacy order never reaches it (measured: triggered == only the
    assoc rule, nodes pinned at the cap, double_neg unmerged)."""
    if not _require_rs():
        return
    engine = _rs_bridge.EGraphEngine()
    top, neg_leaf = _build_tight_workload(engine)
    triggered = engine.saturate(
        ["matmul_assoc_right", "matmul_assoc_left", "double_neg"],
        max_iterations=8,
        node_limit=40,
    )
    assert engine.find(top) == engine.find(neg_leaf)
    assert triggered[0] == "double_neg"
    # Scheduled saturation fixpoints at 38 e-nodes, under the cap; the
    # legacy order pins at the 40 cap with the chain unexplored.
    assert engine.num_nodes == 38


def test_unpressured_budget_keeps_legacy_caller_order_byte_identical() -> None:
    """Fallback/regression path: with a generous budget the driver runs the
    caller order unchanged (triggered order == legacy order on the same
    workload), preserving every golden signature."""
    if not _require_rs():
        return
    engine = _rs_bridge.EGraphEngine()
    top, neg_leaf = _build_tight_workload(engine)
    triggered = engine.saturate(
        ["matmul_assoc_right", "matmul_assoc_left", "double_neg"],
        max_iterations=8,
        node_limit=2500,
    )
    assert triggered[0] == "matmul_assoc_right"
    assert engine.find(top) == engine.find(neg_leaf)


def test_pressured_step_matches_one_shot() -> None:
    """Stepped and one-shot saturation agree under pressure (the bridge
    drives the native step loop; both paths share the Rust scheduler)."""
    if not _require_rs():
        return

    def run(stepped: bool):
        engine = _rs_bridge.EGraphEngine()
        top, neg_leaf = _build_tight_workload(engine)
        rules = ["matmul_assoc_right", "matmul_assoc_left", "double_neg"]
        if stepped:
            out: list[str] = []
            for _ in range(8):
                step = engine.saturate_step(rules, node_limit=40)
                if step is None:
                    break
                for name in step:
                    if name not in out:
                        out.append(name)
            return out, engine.num_nodes, engine.find(top) == engine.find(neg_leaf)
        triggered = engine.saturate(rules, max_iterations=8, node_limit=40)
        return triggered, engine.num_nodes, engine.find(top) == engine.find(neg_leaf)

    assert run(stepped=True) == run(stepped=False)


# -- benchmark-gated limit raise -------------------------------------------------


def test_default_egraph_limits_are_the_benchmark_gated_raise() -> None:
    """The raised defaults (25_000 nodes / 16 iterations) are gated on the
    measured Rust benchmark fixture saturating a 10,000-e-node workload
    deterministically (tests/test_egraph_rs_benchmark.py pins the exact
    triggered rule and node count at those limits); explicit user values
    are preserved verbatim."""
    config = AlgebraicConfig()
    assert config.egraph_node_limit == 25_000
    assert config.egraph_max_iterations == 16
    explicit = AlgebraicConfig(egraph_node_limit=40, egraph_max_iterations=3)
    assert explicit.egraph_node_limit == 40
    assert explicit.egraph_max_iterations == 3
