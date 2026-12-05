"""Regression guards against fabricated performance numbers in the source tree.

Markat reports deterministic work units (FLOPs and bytes) and measures runtime
performance separately. A latency or speedup estimate that is not a measurement
must never come back into the codebase, so these tests scan the shipped source.
"""

from __future__ import annotations

from pathlib import Path

import markat

_SRC_ROOT = Path(markat.__file__).resolve().parent

#: Fields/properties that encoded a fabricated latency or speedup channel.
_FORBIDDEN_ESTIMATE_TOKENS = (
    "estimated_latency_ms",
    "estimated_speedup",
    "compute_speedup_factor",
)

#: Hardware constants that must not leak back into a deterministic cost model.
_HARDWARE_COST_TOKENS = (
    "peak_tflops_fp32",
    "memory_bandwidth_gbps",
    "kernel_launch_overhead_us",
)


def test_no_fabricated_latency_or_speedup_channels_in_source() -> None:
    offenders: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in _FORBIDDEN_ESTIMATE_TOKENS:
            if token in text:
                offenders.append(f"{path.relative_to(_SRC_ROOT)}: {token}")
    assert offenders == []


def test_cost_estimators_contain_no_hardware_constants() -> None:
    # ``HardwareProfile`` keeps its declared figures for target metadata, but
    # neither the graph cost model nor the e-graph extraction cost may consult
    # them.
    for relative in ("cost_model.py", "egraph/pass_runner.py"):
        text = (_SRC_ROOT / relative).read_text(encoding="utf-8")
        for token in _HARDWARE_COST_TOKENS:
            assert token not in text, f"{relative} still references {token}"
