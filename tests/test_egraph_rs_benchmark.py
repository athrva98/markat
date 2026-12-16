"""Measured saturation benchmark for the Rust e-graph engine.

The workload is a deterministic 10,000-e-node tensor graph. Each of 600
independent `neg(neg(x))` towers is a redundant double negation that the
`double_neg` rewrite collapses (1,800 e-nodes); the remaining 8,200 e-nodes are
independent leaves. The graph therefore exercises matching, enqueueing, merging,
and upward congruence rebuilding at a realistic size.

The timed region is the saturation call. Every number reported here comes
from a real measurement of the engine in this process, and the best of
several trials is used to reject noise. The number is **reported, never
gated** (MKT-217): a single-shot pass/fail on a wall-clock bound is a banned
flaky assertion (MKT-406 owns the tracked trend). The pass/fail contract of
this file is fully deterministic: the engine must fire exactly the
``double_neg`` rewrite on the benchmark graph and end with exactly
``TOTAL_NODES`` e-nodes.

The metric is **process CPU time**, not wall time, for the reasons recorded
in the MKT-217/MKT-406 clock work (co-scheduled load must not inflate a
short native saturation). The clock shim below is measurement
infrastructure for the reported number; no assertion depends on it.
"""

from __future__ import annotations

import sys
import time

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode

TRIPLES = 600
TOTAL_NODES = 10_000
TRIALS = 10


def _make_cpu_clock():
    """Return a callable measuring CPU seconds at the finest clock available.

    Windows' `time.process_time` has scheduler-tick resolution (~15.6 ms), too
    coarse for the ~8 ms Rust saturation. `QueryThreadCycleTime` reports executed
    cycles at cycle resolution; the rate is calibrated with a short busy loop on
    the same thread, so it uses exactly the clock the engine runs on. Every other
    platform uses `time.process_time` directly.
    """
    if sys.platform != "win32":  # pragma: no cover - the Windows branch is CI-only
        return time.process_time
    try:  # pragma: no cover - Windows-only clock
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.restype = wintypes.HANDLE
        query = kernel32.QueryThreadCycleTime
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulonglong)]
        query.restype = wintypes.BOOL
        handle = kernel32.GetCurrentThread()
        value = ctypes.c_ulonglong()

        def cycles() -> int | None:
            if not query(handle, ctypes.byref(value)):
                return None
            return value.value

        start_cycles = cycles()
        if start_cycles is None:
            return time.process_time
        start = time.perf_counter()
        while time.perf_counter() - start < 0.05:
            pass
        rate = (cycles() - start_cycles) / (time.perf_counter() - start)
    except (AttributeError, OSError):  # pragma: no cover - old Windows fallback
        return time.process_time

    def cpu_seconds() -> float:  # pragma: no cover - Windows-only clock
        current = cycles()
        return time.process_time() if current is None else current / rate

    return cpu_seconds


_CPU_SECONDS = _make_cpu_clock()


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


def _measure(
    engine_factory, trials: int, max_iterations: int = 8, node_limit: int = 1_000_000
) -> tuple[float, list[str], int]:
    best = float("inf")
    triggered: list[str] = []
    nodes = 0
    for _ in range(trials):
        engine = engine_factory()
        _build(engine)
        assert engine.num_nodes == TOTAL_NODES
        start = _CPU_SECONDS()
        triggered = engine.saturate(
            ["double_neg"], max_iterations=max_iterations, node_limit=node_limit
        )
        elapsed = _CPU_SECONDS() - start
        best = min(best, elapsed)
        nodes = engine.num_nodes
    return best, triggered, nodes


def test_rust_engine_saturates_the_benchmark_workload() -> None:
    if not _rs_bridge.rust_extension_available():
        if _rs_bridge.require_rust_extension():
            raise AssertionError(
                "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable; "
                "the Rust benchmark would silently measure nothing"
            )
        # Without the optional extension there is no engine to measure:
        # construction raises the missing-install error the pass runner
        # declines on. The wheels CI job installs it and reports this
        # number for real.
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()
        return

    rust_elapsed, rust_triggered, rust_nodes = _measure(_rs_bridge.EGraphEngine, trials=TRIALS)
    if rust_elapsed > 0.0:
        print(f"egraph benchmark (cpu): rust={rust_elapsed * 1e3:.3f} ms (reported, not gated)")
    else:
        print("egraph benchmark (cpu): clock resolution swallowed the measurement; not reportable")
    assert rust_triggered == ["double_neg"]
    assert rust_nodes == TOTAL_NODES

    # MKT-1385 benchmark gate for the raised default limits: the same
    # deterministic workload must saturate identically at the production
    # ``AlgebraicConfig`` defaults (25_000 nodes / 16 iterations), which
    # the 10,000-e-node fixture exceeds the old 2,500 cap by design. The
    # elapsed number stays reported-only; the gate is the exact triggered
    # rule and node count.
    from markat.config import AlgebraicConfig

    defaults = AlgebraicConfig()
    _, gated_triggered, gated_nodes = _measure(
        _rs_bridge.EGraphEngine,
        trials=1,
        max_iterations=defaults.egraph_max_iterations,
        node_limit=defaults.egraph_node_limit,
    )
    assert gated_triggered == ["double_neg"]
    assert gated_nodes == TOTAL_NODES
