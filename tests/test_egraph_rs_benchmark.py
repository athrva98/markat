"""Measured saturation benchmark: Rust engine versus the Python reference.

The workload is a deterministic 10,000-e-node tensor graph. Each of 1,500
independent `neg(neg(x))` towers is a redundant double negation that the
`double_neg` rewrite collapses (4,500 e-nodes); the remaining 5,500 e-nodes are
independent leaves. The graph therefore exercises matching, enqueueing, merging,
and upward congruence rebuilding at a realistic size without hiding the work
behind a trivial pattern.

The speedup compares two whole engines, not two languages: the Rust engine
consults an operator-to-class index when matching an operator pattern, while the
Python reference scans every live class. Part of the measured ratio is therefore
the matching algorithm, and the rest is the native execution of hashconsing,
union-find, and congruence rebuilding. The number is reported as an end-to-end
engine speedup and must not be read as a language-only comparison.

The timed region is the saturation call on each engine. Every number asserted
here comes from a real `time.perf_counter` run of the engine in this process;
the best of several trials is used to reject scheduler noise.
"""

from __future__ import annotations

import time

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph.core import EGraph, ENode, ClassMeta
from markat.egraph.rules import build_standard_rules

TRIPLES = 1_500
TOTAL_NODES = 10_000
RUST_WALL_LIMIT_S = 0.015
MINIMUM_SPEEDUP = 25.0

RULES = build_standard_rules()


def _build(engine) -> None:
    for index in range(TRIPLES):
        x = engine.add(
            ENode("leaf", (), (f"x{index}",)),
            ClassMeta(shape=(4,), dtype=torch.float32),
        )
        inner = engine.add(
            ENode("neg", (x,)),
            ClassMeta(shape=(4,), dtype=torch.float32),
        )
        engine.add(
            ENode("neg", (inner,)),
            ClassMeta(shape=(4,), dtype=torch.float32),
        )
    for index in range(TOTAL_NODES - 3 * TRIPLES):
        engine.add(
            ENode("leaf", (), (f"e{index}",)),
            ClassMeta(shape=(4,), dtype=torch.float32),
        )


def _measure(engine_factory, trials: int) -> tuple[float, list[str], int]:
    best = float("inf")
    triggered: list[str] = []
    nodes = 0
    for _ in range(trials):
        engine = engine_factory()
        _build(engine)
        assert engine.num_nodes == TOTAL_NODES
        start = time.perf_counter()
        triggered = engine.saturate(
            RULES, max_iterations=8, node_limit=1_000_000
        )
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        nodes = engine.num_nodes
    return best, triggered, nodes


def _python_measurement() -> tuple[float, list[str], int]:
    return _measure(EGraph, trials=3)


def test_reference_engine_saturates_the_benchmark_workload() -> None:
    elapsed, triggered, nodes = _python_measurement()
    assert triggered == ["double_neg"]
    assert nodes == TOTAL_NODES
    assert elapsed > 0.0


def test_rust_engine_is_fast_and_much_faster_than_python() -> None:
    if not _rs_bridge.rust_extension_available():
        if _rs_bridge.require_rust_extension():
            raise AssertionError(
                "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable; "
                "the Rust benchmark would silently measure nothing"
            )
        # Without the optional extension there is no Rust engine to measure.
        # The wheels CI job installs it and executes this assertion for real.
        assert type(_rs_bridge.make_egraph()) is EGraph
        return

    python_elapsed, python_triggered, python_nodes = _python_measurement()
    rust_elapsed, rust_triggered, rust_nodes = _measure(_rs_bridge.EGraphEngine, trials=5)

    print(
        f"egraph benchmark: rust={rust_elapsed * 1e3:.3f} ms, "
        f"python={python_elapsed * 1e3:.3f} ms, "
        f"speedup={python_elapsed / rust_elapsed:.1f}x"
    )

    assert python_triggered == ["double_neg"]
    assert rust_triggered == ["double_neg"]
    assert python_nodes == TOTAL_NODES
    assert rust_nodes == TOTAL_NODES

    # Both limits are measurements, never estimates. A failure here is a real
    # signal to fix the engine, not to relax the number.
    assert rust_elapsed < RUST_WALL_LIMIT_S
    assert python_elapsed / rust_elapsed >= MINIMUM_SPEEDUP
