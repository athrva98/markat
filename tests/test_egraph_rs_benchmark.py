"""Measured saturation benchmark: Rust engine versus the Python reference.

The workload is a deterministic 10,000-e-node tensor graph. Each of 600
independent `neg(neg(x))` towers is a redundant double negation that the
`double_neg` rewrite collapses (1,800 e-nodes); the remaining 8,200 e-nodes are
independent leaves. The graph therefore exercises matching, enqueueing, merging,
and upward congruence rebuilding at a realistic size without hiding the work
behind a trivial pattern. The majority of leaves also keeps the Python
reference's full-class scan in the timed region, where its cost grows with the
whole graph rather than with the number of rewritable towers, so the reported
engine ratio stays far from clock noise when the machine is busy.

The speedup compares two whole engines, not two languages: the Rust engine
consults an operator-to-class index when matching an operator pattern, while the
Python reference scans every live class. Part of the measured ratio is therefore
the matching algorithm, and the rest is the native execution of hashconsing,
union-find, and congruence rebuilding. The number is reported as an end-to-end
engine speedup and must not be read as a language-only comparison.

The timed region is the saturation call on each engine. Every number reported
here comes from a real measurement of the engine in this process, and the best
of several trials is used to reject noise. The numbers are **reported, never
gated** (MKT-217): a single-shot pass/fail on a wall-clock bound or a speedup
ratio is a banned flaky assertion (MKT-406 owns the tracked trend). The
pass/fail contract of this file is fully deterministic: both engines must fire
exactly the ``double_neg`` rewrite on the benchmark graph and end with exactly
``TOTAL_NODES`` e-nodes.

The metric is **process CPU time**, not wall time. Wall time made the reported
speedup load-sensitive: a concurrent suite run measured 25.1x against the old
25.0 floor because the short Rust saturation was interrupted, while the longer
Python saturation absorbed the same interference. CPU time counts only cycles
the engine actually executes, so a co-scheduled process cannot inflate it.

On Windows, `time.process_time` advances in ~15.6 ms scheduler ticks, coarser
than the ~8 ms Rust saturation, so the clock uses the kernel's
`QueryThreadCycleTime` and converts cycles to seconds with a cycle rate
calibrated on the same thread. Linux already provides sub-microsecond
`process_time`. The clock shim is measurement infrastructure for the reported
numbers; no assertion depends on it.
"""

from __future__ import annotations

import sys
import time

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph.core import EGraph, ENode, ClassMeta
from markat.egraph.rules import build_standard_rules

TRIPLES = 600
TOTAL_NODES = 10_000
TRIALS = 10

RULES = build_standard_rules()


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


def _measure(engine_factory, trials: int) -> tuple[float, list[str], int]:
    best = float("inf")
    triggered: list[str] = []
    nodes = 0
    for _ in range(trials):
        engine = engine_factory()
        _build(engine)
        assert engine.num_nodes == TOTAL_NODES
        start = _CPU_SECONDS()
        triggered = engine.saturate(
            RULES, max_iterations=8, node_limit=1_000_000
        )
        elapsed = _CPU_SECONDS() - start
        best = min(best, elapsed)
        nodes = engine.num_nodes
    return best, triggered, nodes


def _python_measurement() -> tuple[float, list[str], int]:
    return _measure(EGraph, trials=TRIALS)


def test_reference_engine_saturates_the_benchmark_workload() -> None:
    elapsed, triggered, nodes = _python_measurement()
    assert triggered == ["double_neg"]
    assert nodes == TOTAL_NODES
    print(f"python reference benchmark (cpu): {elapsed * 1e3:.3f} ms (reported, not gated)")


def test_rust_engine_matches_the_reference_and_reports_the_speedup() -> None:
    if not _rs_bridge.rust_extension_available():
        if _rs_bridge.require_rust_extension():
            raise AssertionError(
                "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable; "
                "the Rust benchmark would silently measure nothing"
            )
        # Without the optional extension there is no Rust engine to measure
        # (and no Python fallback any more): construction raises the
        # missing-install error the pass runner declines on. The wheels CI
        # job installs it and reports this number for real.
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()
        return

    python_elapsed, python_triggered, python_nodes = _python_measurement()
    rust_elapsed, rust_triggered, rust_nodes = _measure(_rs_bridge.EGraphEngine, trials=TRIALS)

    # A zero reading means the clock was too coarse to observe an engine at
    # all; it invalidates the reported speedup, not the deterministic contract.
    if python_elapsed > 0.0 and rust_elapsed > 0.0:
        print(
            f"egraph benchmark (cpu): rust={rust_elapsed * 1e3:.3f} ms, "
            f"python={python_elapsed * 1e3:.3f} ms, "
            f"speedup={python_elapsed / rust_elapsed:.1f}x (reported, not gated)"
        )
    else:
        print(
            f"egraph benchmark (cpu): clock resolution swallowed a measurement "
            f"(python={python_elapsed * 1e3:.3f} ms, "
            f"rust={rust_elapsed * 1e3:.3f} ms); speedup not reportable"
        )

    assert python_triggered == ["double_neg"]
    assert rust_triggered == ["double_neg"]
    assert python_nodes == TOTAL_NODES
    assert rust_nodes == TOTAL_NODES
