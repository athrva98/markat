# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Deterministic CERES-style saturation scheduler (MKT-1385, slice 1).

This module is the Python mirror of ``crates/markat-egraph/src/scheduler.rs``.
The Rust saturation driver (``saturation.rs``) consults the mirrored core
under node-budget pressure; this pure-Python twin pins the same decisions
for callers and tests that run without driving a saturation step, and the
two implementations are kept decision-identical by
``tests/test_egraph_scheduler.py``.

Design (deterministic observables only -- counts, never wall-clock):

* **Rule classification.** Every standard rule is Shrinking/Canonicalising
  (identity collapses, const folds, branch merges, layout canonicalisation:
  unlimited, always first), Bridge (equivalence-preserving form changes:
  transpose/permute duality, layout pushdowns, conv-to-matmul spellings), or
  Expansive (associativity and split rules that multiply parenthesizations).
  Unknown names -- inert in the native loop -- classify as Bridge.
* **Scheduled order.** A stable partition by class rank
  (Shrinking < Bridge < Expansive) preserving caller order and duplicates
  inside a class.
* **Pressure gate.** Scheduling engages only when the remaining node budget
  fits at most the current graph again (``2 * num_nodes >= node_limit`` and
  a non-empty graph). With a generous budget the driver keeps the legacy
  caller order exactly, so non-pressured selections and golden signatures
  are byte-identical to the pre-scheduler engine.
* **Expansive quota + utility.** Under pressure an expansive rule applies
  at most ``expansive_quota(exponent)`` matches per iteration: its matches
  are scored by :func:`match_utility` (const-constant unlocks first) and
  the longest prefix wins deterministically.
* **Exponential backoff.** Matches deferred by the quota ban their
  ``(rule, class)`` pair for ``2**e`` scheduled iterations, where ``e`` is
  the pair's run-lifetime exceed count (capped); the rule's quota halves
  per exceed (floor 1). All state is integer and per-engine.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Sequence


class RuleTier(Enum):
    """Stratification tier of a rewrite rule (MKT-1802)."""

    TIER1 = "tier1"
    TIER2 = "tier2"

    @property
    def rank(self) -> int:
        """Priority rank: Tier 1 runs before Tier 2."""
        return {
            RuleTier.TIER1: 0,
            RuleTier.TIER2: 1,
        }[self]


class RuleClass(Enum):
    """Scheduling class of a rewrite rule (see the module docstring)."""

    SHRINKING = "shrinking"
    BRIDGE = "bridge"
    EXPANSIVE = "expansive"

    @property
    def rank(self) -> int:
        """Scheduling priority: lower runs earlier."""
        return {
            RuleClass.SHRINKING: 0,
            RuleClass.BRIDGE: 1,
            RuleClass.EXPANSIVE: 2,
        }[self]

    @property
    def tier(self) -> RuleTier:
        """Stratification tier of this rule class (MKT-1802)."""
        if self is RuleClass.SHRINKING:
            return RuleTier.TIER1
        return RuleTier.TIER2


#: Per-iteration match quota for an expansive rule at backoff exponent 0.
BASE_EXPANSIVE_QUOTA = 8

#: Cap on the per-(rule, class) backoff exponent (ban window ``2**6``).
MAX_BACKOFF_EXPONENT = 6

_LAYOUT_CANONICAL_OPS = frozenset(
    {"permute", "transpose", "reshape", "flatten", "unflatten", "unsqueeze", "squeeze"}
)

_SHRINKING_RULES = frozenset(
    {
        "add_zero_right",
        "add_zero_left",
        "sub_zero",
        "sub_self",
        "mul_one_right",
        "mul_one_left",
        "div_one",
        "double_neg",
        "redundant_contiguous",
        "redundant_clone",
        "expand_identity",
        "mul_const_assoc",
        "absorb_scale_into_matmul",
        "matmul_branch_merge",
        "affine_branch_lora_merge",
        "add_const_assoc",
        "add_const_cancel",
        "sub_const_cancel",
        "transpose_involution",
        "permute_composition",
        "reshape_collapse",
        "reshape_identity",
        "concat_matmul_split",
        "matmul_concat_fuse",
        "ortho_mul_cancel",
        "ortho_mul_sdpa",
    }
)

_EXPANSIVE_RULES = frozenset(
    {
        "matmul_assoc_right",
        "double_affine_branch_merge",
        "matmul_assoc_left",
        "affine_matmul_collapse",
        "matmul_transpose_assoc_right",
        "matmul_transpose_assoc_left",
        "matmul_permute_assoc_right",
        "matmul_permute_assoc_left",
        "concat_matmul_fuse",
    }
)

_BRIDGE_RULES = frozenset(
    {
        "div_const_to_mul_recip",
        "transpose_matmul_duality",
        "permute_matmul_duality",
        "slice_matmul",
        "conv2d_1x1_to_matmul",
        "conv2d_1x1_bias_to_matmul",
        "layer_norm_transpose_outer",
        "sdpa_transpose_batch",
        "layer_norm_permute_outer",
        "sdpa_permute_batch",
        "layer_norm_reshape_outer",
        "sdpa_reshape_batch",
        "ortho_mul_add",
        "ortho_mul_rms_norm",
        "ortho_mul_conv2d",
        "ortho_mul_matmul",
        "sdpa_head_split_transpose",
        "sdpa_head_split_permute",
        "horizontal_linear_fuse",
        "horizontal_linear_bias_fuse",
        "horizontal_conv1d_fuse",
        "horizontal_conv1d_bias_fuse",
        "horizontal_conv2d_fuse",
        "horizontal_conv2d_bias_fuse",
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
        "multistream_zipper_linear_batch",
        "multistream_zipper_linear_bias_batch",
        "multistream_zipper_conv1d_batch",
        "multistream_zipper_conv1d_bias_batch",
        "multistream_zipper_conv2d_batch",
        "multistream_zipper_conv2d_bias_batch",
        "multistream_zipper_layer_norm_batch",
        "multistream_zipper_rms_norm_batch",
        "multistream_zipper_whole_block_batch",
        "multistream_zipper_unbatch",
    }
)


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    return value


def _require_int(value: object, what: str) -> int:
    # ``bool`` subclasses ``int``; a boolean count is a caller bug, not a 0/1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, got {type(value).__name__}")
    return value


def classify_rule(name: str) -> RuleClass:
    """Scheduling class of one rule name.

    Layout families resolve by prefix exactly as in the Rust mirror:
    ``layout_canonical_<op>`` for a known layout op is Shrinking and every
    ``layout_pushdown_*`` name is Bridge. Any other unknown name (including
    the empty string) falls back to Bridge.
    """
    _require_str(name, "rule name")
    if name in _SHRINKING_RULES:
        return RuleClass.SHRINKING
    if name in _EXPANSIVE_RULES:
        return RuleClass.EXPANSIVE
    if name in _BRIDGE_RULES:
        return RuleClass.BRIDGE
    if name.startswith("layout_canonical_"):
        suffix = name.removeprefix("layout_canonical_")
        if suffix in _LAYOUT_CANONICAL_OPS:
            return RuleClass.SHRINKING
        return RuleClass.BRIDGE
    return RuleClass.BRIDGE


def classify_rule_tier(name: str) -> RuleTier:
    """Stratification tier of one rule name (MKT-1802)."""
    return classify_rule(name).tier


def partition_rules_by_tier(names: Sequence[str]) -> tuple[list[str], list[str]]:
    """Partition rule names into ``(tier1, tier2)`` preserving order (MKT-1802)."""
    tier1: list[str] = []
    tier2: list[str] = []
    for name in names:
        if classify_rule_tier(name) is RuleTier.TIER1:
            tier1.append(name)
        else:
            tier2.append(name)
    return tier1, tier2


def scheduled_rule_names(names: Sequence[str]) -> list[str]:
    """Stable scheduled order: Shrinking, then Bridge, then Expansive.

    Caller order and duplicates inside each class are preserved, so the
    scheduled order of an already-classified list is the list itself.
    """
    materialised = [_require_str(name, "rule name") for name in names]
    return sorted(materialised, key=lambda name: classify_rule(name).rank)


def is_pressured(num_nodes: int, node_limit: int) -> bool:
    """Whether the node budget is pressured enough to engage scheduling.

    Pressured iff the graph is non-empty and the remaining budget fits at
    most the current graph again (``2 * num_nodes >= node_limit``). A
    non-positive limit never pressures: the driver stops before iterating
    on an exhausted budget regardless of order.
    """
    _require_int(num_nodes, "num_nodes")
    _require_int(node_limit, "node_limit")
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    if node_limit <= 0 or num_nodes == 0:
        return False
    return 2 * num_nodes >= node_limit


def expansive_quota(exponent: int) -> int:
    """Per-iteration expansive match quota at a backoff exponent.

    Halves per exponent from :data:`BASE_EXPANSIVE_QUOTA`, floored at 1.
    """
    _require_int(exponent, "exponent")
    if exponent < 0:
        raise ValueError("exponent must be non-negative")
    return max(1, BASE_EXPANSIVE_QUOTA >> exponent)


def match_utility(
    *, cid_is_const: bool, const_subst_count: int, shared_subst: bool
) -> int:
    """Structural utility of one expansive match, as a pure integer score.

    Const-constant unlocks dominate (``4`` per const substitution value):
    folding constants early unblocks further collapses. A const root class
    scores ``2`` and sharing a substitution class with a sibling match
    scores ``1`` (the sibling-merge signal). Higher wins; ties break by
    match sequence in the driver.
    """
    _require_int(const_subst_count, "const_subst_count")
    if const_subst_count < 0:
        raise ValueError("const_subst_count must be non-negative")
    return (
        4 * const_subst_count
        + (2 if cid_is_const else 0)
        + (1 if shared_subst else 0)
    )


class SchedulerState:
    """Run-lifetime exponential-backoff state for one engine.

    ``iteration`` counts scheduled (pressured) iterations only: the driver
    calls :meth:`begin_iteration` once per pressured saturation iteration,
    so ban windows measure scheduled iterations, never wall-clock. Ban
    windows expire in :meth:`begin_iteration`; per-pair exponents and
    per-rule quota exponents are run-lifetime memory (expiry ends a ban,
    not the backoff level).
    """

    def __init__(self) -> None:
        self._iteration = 0
        # (rule, class id) -> last banned iteration (inclusive).
        self._bans: dict[tuple[str, int], int] = {}
        # (rule, class id) -> run-lifetime exceed count, capped.
        self._ban_exponents: dict[tuple[str, int], int] = {}
        # rule -> run-lifetime exceed count driving its quota.
        self._rule_exponents: dict[str, int] = {}

    @property
    def iteration(self) -> int:
        """Scheduled iterations begun so far."""
        return self._iteration

    def begin_iteration(self) -> int:
        """Advance to the next scheduled iteration, pruning expired bans."""
        self._iteration += 1
        expired = [
            key for key, until in self._bans.items() if until < self._iteration
        ]
        for key in expired:
            del self._bans[key]
        return self._iteration

    def is_banned(self, rule: str, cid: int) -> bool:
        """Whether ``(rule, cid)`` is banned in the current iteration."""
        _require_str(rule, "rule name")
        _require_int(cid, "cid")
        if cid < 0:
            raise ValueError("cid must be non-negative")
        until = self._bans.get((rule, cid))
        return until is not None and self._iteration <= until

    def ban_exponent(self, rule: str, cid: int) -> int:
        """Run-lifetime exceed count for ``(rule, cid)`` (0 if never)."""
        _require_str(rule, "rule name")
        _require_int(cid, "cid")
        if cid < 0:
            raise ValueError("cid must be non-negative")
        return self._ban_exponents.get((rule, cid), 0)

    def banned_until(self, rule: str, cid: int) -> int | None:
        """Last banned iteration for ``(rule, cid)``, or None if unbanned."""
        _require_str(rule, "rule name")
        _require_int(cid, "cid")
        if cid < 0:
            raise ValueError("cid must be non-negative")
        return self._bans.get((rule, cid))

    def rule_exponent(self, rule: str) -> int:
        """Run-lifetime exceed count driving ``rule``'s quota."""
        _require_str(rule, "rule name")
        return self._rule_exponents.get(rule, 0)

    def quota(self, rule: str) -> int:
        """Current per-iteration match quota for ``rule``."""
        return expansive_quota(self.rule_exponent(rule))

    def record_exceed(self, rule: str, deferred_cids: Iterable[int]) -> None:
        """Record one quota exceed for ``rule`` and its deferred classes.

        The rule's quota exponent rises by one (capped) and each deferred
        class is banned through ``iteration + 2**e`` inclusive, where ``e``
        is that pair's new exceed count: the ban covers exactly ``2**e``
        scheduled iterations following the current one. An empty deferred
        set is a no-op (no exceed happened).
        """
        _require_str(rule, "rule name")
        # Several deferred matches can share one root class in an iteration;
        # that is one exceed for the pair, so duplicates collapse first.
        deferred = list(
            dict.fromkeys(_require_int(cid, "cid") for cid in deferred_cids)
        )
        for cid in deferred:
            if cid < 0:
                raise ValueError("cid must be non-negative")
        if not deferred:
            return
        self._rule_exponents[rule] = min(
            MAX_BACKOFF_EXPONENT, self._rule_exponents.get(rule, 0) + 1
        )
        for cid in deferred:
            key = (rule, cid)
            exponent = min(
                MAX_BACKOFF_EXPONENT, self._ban_exponents.get(key, 0) + 1
            )
            self._ban_exponents[key] = exponent
            self._bans[key] = self._iteration + (1 << exponent)


__all__ = [
    "BASE_EXPANSIVE_QUOTA",
    "MAX_BACKOFF_EXPONENT",
    "RuleClass",
    "RuleTier",
    "SchedulerState",
    "classify_rule",
    "classify_rule_tier",
    "expansive_quota",
    "is_pressured",
    "match_utility",
    "partition_rules_by_tier",
    "scheduled_rule_names",
]
