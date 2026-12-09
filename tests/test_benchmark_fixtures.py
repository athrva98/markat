# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-229 record-only benchmark fixtures: four scale axes as structured records.

Each axis builds a deterministic workload, runs the full production pipeline
(:func:`markat.simplify` -> :func:`markat.export_onnx` -> ONNX Runtime (CPU)
execution), and RECORDS the measured times, counts, and sizes as one entry of
a structured JSON file. The binding no-wall-clock norm (MKT-217/MKT-229) holds
here exactly as everywhere else in the suite: **no test asserts anything about
a measured time.** Times exist in the records only, so MKT-406 can track their
trend across runs; the pass/fail contract of this file is fully deterministic
(exact extraction mode, counts, and axis monotonicity of records where the
property is structurally guaranteed).

The four axes:

* Axis A — template amortization: ViT-style isomorphic stacks at block counts
  1 / 4 / 12 / 24. The deterministic observable is the template census: the
  isomorphic stack is exactly ONE template whose instance count equals the
  block count (and a single block cannot form a template at all).
* Axis B — extraction budget pressure: the shared-QKV deep DAG at 2 / 4 / 8
  consumers. Deterministic observables: the extractor's Solution provenance
  (mode / exactness / B&B expansions, captured on the reference engine whose
  search is fully deterministic — the corpus precedent for
  ``shared_qkv_deep_dag`` pins the same values) and the single-payment
  property (exactly one QKV projection call at every fanout width).
* Axis C — slot-algebra linearity: layout chains of depth 3 / 8 / 16.
  Deterministic observables: the rule-fire multiset (identical at every depth:
  consecutive layouts compose in the slot algebra, so the fires do not
  compound) while the e-graph node count grows with every added link.
* Axis D — e-node scale: the ``test_egraph_rs_benchmark`` 10k workload
  recorded at 1k / 5k / 10k e-nodes on both engines. Deterministic contract
  identical to that module: exactly ``double_neg`` fires and exactly the built
  node count survives, per engine and per size.

Structured output: ONE JSON file per run (``_bench_records/bench-<utc>-<pid>.json``)
carrying per-axis entries (fixture id, engine, recorded times, counts, sizes)
plus host provenance (torch/onnxruntime/python versions, hostname, timestamp).
GOVERNANCE NOTE (MKT-229): uploading that JSON as a CI workflow artifact
requires a workflow change, which is forbidden in this slice — the upload is a
governance-gated follow-up. Until it lands, records accumulate in the
gitignored ``_bench_records/`` directory for manual collection by MKT-406.

CI-speed conventions follow the existing benchmark modules: fixture sizes are
the module-level parameter tuples below (``test_egraph_rs_benchmark`` uses the
same style; no pytest marker infrastructure exists, and registering one would
touch the governance-gated pytest section of ``pyproject.toml``). The heavy
parameters are the top of each tuple (24 blocks, 8 consumers, depth 16, 10k
e-nodes); the whole module adds well under three minutes per engine.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import time
from types import SimpleNamespace

import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

import markat
from corpus.builders import _SharedQKVDeep, _ViTBlock, fp32_config
from corpus.runner import _rule_multiset, _run_extract_stats
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.rules import build_standard_rules
from test_egraph_rs_benchmark import _CPU_SECONDS

_AXIS_A_BLOCKS = (1, 4, 12, 24)
_AXIS_B_CONSUMERS = (2, 4, 8)
_AXIS_C_DEPTHS = (3, 8, 16)
_AXIS_D_TOTALS = (1_000, 5_000, 10_000)
_AXIS_D_TRIALS = 5

_SEED_AXIS_A = 2290
_SEED_AXIS_B = 2291
_SEED_AXIS_C = 2292

_AXIS_D_RULES = build_standard_rules()


# ---------------------------------------------------------------------------
# Record sink: ONE JSON file per run in _bench_records/
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _bench_record_sink():
    """Collect this run's records and write the run's JSON file at teardown.

    The file lands in the gitignored ``_bench_records/`` directory; see the
    module docstring for why the workflow-artifact upload is a follow-up.
    """
    records: list[dict] = []
    yield records
    if not records:
        return
    records_dir = Path(__file__).resolve().parent.parent / "_bench_records"
    records_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = records_dir / f"bench-{stamp}-{os.getpid()}.json"
    payload = {
        "schema": "markat.bench_records/1",
        "run_id": path.stem,
        "provenance": _provenance(),
        "entries": records,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record(
    sink: list[dict],
    *,
    axis: str,
    fixture: str,
    engine: str,
    parameters: dict,
    measurement: dict,
    extra: dict | None = None,
) -> None:
    entry = {
        "axis": axis,
        "fixture": fixture,
        "engine": engine,
        "parameters": parameters,
        **measurement,
    }
    if extra:
        entry.update(extra)
    sink.append(entry)


def _engine_name() -> str:
    """Name the e-graph engine the pipeline selected (mirrors ``make_egraph``)."""
    requested = _rs_bridge.requested_engine()
    if requested == "python":
        return "python"
    if requested == "rust" or _rs_bridge.require_rust_extension():
        return "rust"
    return "rust" if _rs_bridge.rust_extension_available() else "python"


def _provenance() -> dict:
    from _ort_host_probe import describe_host

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "markat": markat.__version__,
        "engine": _engine_name(),
        "host_probe": describe_host(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Instrumented pipeline: timed, spied, never asserted
# ---------------------------------------------------------------------------


class _SaturationSpy:
    """E-graph wrapper recording node counts and rule names at every saturation.

    Same instrumentation point as the corpus's capture spy: the pipeline
    saturates the whole graph, a template representative, and per-block
    fallbacks, and every one of those calls is observed.
    """

    def __init__(self, inner, peaks: list[int], fires: Counter) -> None:
        self._inner = inner
        self._peaks = peaks
        self._fires = fires

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def saturate(self, rules, **kwargs):
        triggered = self._inner.saturate(rules, **kwargs)
        self._peaks.append(self._inner.num_nodes)
        self._fires.update(triggered)
        return triggered


def _simplify_with_spy(model, inputs, *, seed: int):
    """Run :func:`markat.simplify` with the peak-e-graph instrumentation on."""
    import markat.egraph.pass_runner as pass_runner

    torch.manual_seed(seed)
    peaks: list[int] = []
    fires: Counter = Counter()
    real_make = pass_runner.make_egraph

    def spy_make():
        return _SaturationSpy(real_make(), peaks, fires)

    pass_runner.make_egraph = spy_make
    try:
        start = time.perf_counter()
        gm, report = markat.simplify(
            model, example_inputs=inputs, config=fp32_config()
        )
        elapsed = time.perf_counter() - start
    finally:
        pass_runner.make_egraph = real_make
    return gm, report, peaks, fires, elapsed


def _run_pipeline(tmp_path, model, inputs, *, seed: int):
    """Full production pipeline with recorded timings; nothing here is asserted.

    simplify -> export_onnx -> an independent ONNX Runtime (CPU) session run,
    each stage timed with :func:`time.perf_counter`. Returns the simplified
    graph, its report, the export report, the measurement record, and the
    executed ORT output (for the callers' deterministic shape checks).
    """
    gm, report, peaks, fires, simplify_seconds = _simplify_with_spy(
        model, inputs, seed=seed
    )

    artifact = Path(tmp_path) / "bench_fixture.onnx"
    start = time.perf_counter()
    _proto, export_report = markat.export_onnx(gm, inputs, output_path=artifact)
    export_seconds = time.perf_counter() - start

    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    feeds = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(
            [meta.name for meta in session.get_inputs()], inputs
        )
    }
    start = time.perf_counter()
    ort_output = session.run(None, feeds)[0]
    ort_seconds = time.perf_counter() - start

    measurement = {
        "times": {
            "simplify_seconds": round(simplify_seconds, 6),
            "export_seconds": round(export_seconds, 6),
            "ort_seconds": round(ort_seconds, 6),
        },
        "counts": {
            "peak_egraph_nodes": max(peaks) if peaks else 0,
            "rule_multiset": _rule_multiset(report.rewrites),
            "saturation_rule_multiset": dict(sorted(fires.items())),
        },
        "sizes": {"model_proto_bytes": artifact.stat().st_size},
    }
    return gm, report, export_report, measurement, ort_output


# ---------------------------------------------------------------------------
# Axis A — template amortization (block count 1 / 4 / 12 / 24)
# ---------------------------------------------------------------------------


class _IsoViTStack(nn.Module):
    """A pure isomorphic ViT-style stack: the block count is the only variable.

    Blocks reuse the corpus's ``_ViTBlock`` unchanged, so this fixture measures
    exactly the template-amortization axis: every block is isomorphic to every
    other, and the whole stack must be ONE template.
    """

    def __init__(self, blocks: int, dim: int = 16, heads: int = 2, seq: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ViTBlock(dim, heads) for _ in range(blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


@pytest.mark.parametrize("blocks", _AXIS_A_BLOCKS)
def test_axis_a_template_amortization(blocks, tmp_path, _bench_record_sink) -> None:
    """One isomorphic template at every block count; its census recorded."""
    torch.manual_seed(_SEED_AXIS_A)
    model = _IsoViTStack(blocks).eval()
    inputs = (torch.randn(1, 4, 16),)
    with torch.no_grad():
        reference = model(*inputs)

    gm, report, export_report, measurement, ort_output = _run_pipeline(
        tmp_path, model, inputs, seed=_SEED_AXIS_A
    )

    stats = report.template_stats
    assert stats is not None, "the e-graph/template phase did not run"
    if blocks == 1:
        # A single instance cannot form a template (discovery needs >= 2).
        assert stats["templates"] == 0
        assert stats["instances"] == 0
    else:
        # The amortization property MKT-406 tracks: the template count is
        # constant at exactly one while the instance count tracks the stack.
        assert stats["templates"] == 1
        assert stats["instances"] == blocks
        assert stats["fallback_templates"] == 0
        assert stats["fallback_instances"] == 0

        assert stats["saturated_templates"] == 1
    assert export_report.onnx_checker_passed is True
    assert ort_output.shape == reference.shape

    _record(
        _bench_record_sink,
        axis="A",
        fixture="template_amortization",
        engine=_engine_name(),
        parameters={"blocks": blocks},
        measurement=measurement,
        extra={"template_stats": stats},
    )


# ---------------------------------------------------------------------------
# Axis B — extraction budget pressure (2 / 4 / 8 consumers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("consumers", _AXIS_B_CONSUMERS)
def test_axis_b_extraction_budget_pressure(consumers, tmp_path, _bench_record_sink) -> None:
    """Shared-QKV fanout: single payment and pinned exact-mode provenance."""
    config = fp32_config()
    entry = SimpleNamespace(
        name=f"bench_shared_qkv_{consumers}",
        seed=_SEED_AXIS_B,
        build=lambda count=consumers: _SharedQKVDeep(consumers=count).eval(),
        input_shapes=((1, 16, 16),),
        dynamic_shapes=None,
    )
    # The extractor's Solution provenance is a deterministic observable of the
    # search (corpus precedent). The capture forces the reference engine,
    # whose B&B search is fully deterministic; the native solver does not
    # report an expansion counter.
    extract_props = _run_extract_stats(entry, config)

    model = entry.build()
    inputs = (torch.randn(1, 16, 16),)
    gm, _report, export_report, measurement, _ort_output = _run_pipeline(
        tmp_path, model, inputs, seed=_SEED_AXIS_B
    )

    # Single payment at every fanout width: the shared QKV projection is
    # materialized exactly once no matter how many sites consume it.
    modules = dict(gm.named_modules())
    qkv_calls = [
        node
        for node in gm.graph.nodes
        if node.op == "call_module"
        and isinstance(modules.get(str(node.target)), nn.Linear)
        and str(node.target).endswith("qkv")
    ]
    assert len(qkv_calls) == 1

    # Exact-mode extraction provenance, pinned like the corpus manifest pins
    # ``shared_qkv_deep_dag``: both islands close at the root bound.
    assert extract_props["modes"] == ["exact", "exact"]
    assert extract_props["exact"] == [True, True]
    assert extract_props["expansions"] == [1, 1]
    assert export_report.onnx_checker_passed is True

    _record(
        _bench_record_sink,
        axis="B",
        fixture="extraction_budget_pressure",
        engine=_engine_name(),
        parameters={"consumers": consumers},
        measurement=measurement,
        extra={
            "extract_engine": "python",
            "extract_props": extract_props,
            "qkv_projection_calls": len(qkv_calls),
        },
    )


# ---------------------------------------------------------------------------
# Axis C — slot-algebra linearity (layout chain depth 3 / 8 / 16)
# ---------------------------------------------------------------------------


class _LayoutChain(nn.Module):
    """Rotating permute->relu->add links: each link is an independent layout site.

    The rotating non-batch permutations and the scaled-add separator keep every
    link a distinct site (no two links compose to identity or hashcons onto one
    another), so the chain's depth is the only variable.
    """

    PERMS = ((0, 2, 3, 1), (0, 3, 1, 2))

    def __init__(self, depth: int, dim: int = 4, seq: int = 8, extra: int = 3) -> None:
        super().__init__()
        self.depth = depth
        self.scales = nn.ParameterList(
            [nn.Parameter(torch.tensor(1.0)) for _ in range(depth)]
        )
        self.head = nn.Linear(dim * seq * extra, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(self.depth):
            x = torch.relu(torch.permute(x, self.PERMS[index % len(self.PERMS)]))
            x = x + self.scales[index]
        return self.head(x.reshape(x.shape[0], -1))


def _layout_chain_inputs():
    return (torch.randn(2, 4, 8, 3),)


@pytest.mark.parametrize("depth", _AXIS_C_DEPTHS)
def test_axis_c_slot_algebra_linearity(depth, tmp_path, _bench_record_sink) -> None:
    """Layout chain at `depth`: fire multiset and node growth recorded."""
    torch.manual_seed(_SEED_AXIS_C)
    model = _LayoutChain(depth).eval()
    inputs = _layout_chain_inputs()
    with torch.no_grad():
        reference = model(*inputs)

    _gm, report, export_report, measurement, ort_output = _run_pipeline(
        tmp_path, model, inputs, seed=_SEED_AXIS_C
    )

    layout_fires = {
        key: count
        for key, count in measurement["counts"]["rule_multiset"].items()
        if "layout_" in key
    }
    assert layout_fires, "no slot-algebra layout rule fired"
    assert export_report.onnx_checker_passed is True
    assert ort_output.shape == reference.shape

    _record(
        _bench_record_sink,
        axis="C",
        fixture="slot_algebra_linearity",
        engine=_engine_name(),
        parameters={"chain_depth": depth},
        measurement=measurement,
        extra={"graph_nodes_after": report.after.num_nodes},
    )


def test_axis_c_chain_nodes_grow_while_fires_stay_constant(_bench_record_sink) -> None:
    """Cross-depth invariants of the slot-algebra axis.

    Consecutive layouts compose in the slot algebra, so exactly the same two
    pushdown rules fire at every depth (the multiset is constant — the algebra
    absorbs the chain instead of compounding) while the e-graph itself grows
    with every added link. Both properties are deterministic and pinned; the
    saturation time is recorded by the per-depth fixture and never asserted.
    """
    observed = {}
    for depth in _AXIS_C_DEPTHS:
        model = _LayoutChain(depth).eval()
        _gm, report, peaks, fires, _elapsed = _simplify_with_spy(
            model, _layout_chain_inputs(), seed=_SEED_AXIS_C
        )
        observed[depth] = (max(peaks), dict(sorted(fires.items())), report.after.num_nodes)

    depths = list(_AXIS_C_DEPTHS)
    for lower, higher in zip(depths, depths[1:]):
        assert observed[higher][0] > observed[lower][0], (
            f"peak e-graph nodes did not grow with chain depth "
            f"({observed[lower][0]} at depth {lower} vs {observed[higher][0]} at depth {higher})"
        )
        assert observed[higher][2] > observed[lower][2], (
            f"graph node count did not grow with chain depth "
            f"({observed[lower][2]} at depth {lower} vs {observed[higher][2]} at depth {higher})"
        )

    distinct_fire_multisets = {
        json.dumps(observed[depth][1], sort_keys=True) for depth in depths
    }
    assert len(distinct_fire_multisets) == 1, (
        f"slot-algebra rule fires are not depth-invariant: {distinct_fire_multisets}"
    )
    (fire_multiset,) = distinct_fire_multisets
    assert fire_multiset, "no slot-algebra rule fired at any depth"

    _record(
        _bench_record_sink,
        axis="C",
        fixture="slot_algebra_linearity_invariants",
        engine=_engine_name(),
        parameters={"chain_depths": list(_AXIS_C_DEPTHS)},
        measurement={
            "times": {},
            "counts": {
                "peak_egraph_nodes": observed[depths[-1]][0],
                "graph_nodes_after": observed[depths[-1]][2],
                "layout_fire_multiset": fire_multiset,
            },
            "sizes": {},
        },
    )


# ---------------------------------------------------------------------------
# Axis D — e-node scale (1k / 5k / 10k)
# ---------------------------------------------------------------------------


def _build_benchmark_graph(engine, total: int) -> None:
    """The ``test_egraph_rs_benchmark`` workload scaled to `total` e-nodes.

    Same shape as the 10k benchmark graph: 6% of the e-nodes are the 600-per-
    10k ``neg(neg(x))`` towers that ``double_neg`` collapses, the rest are
    independent leaves, so the 10k record here describes the identical graph.
    """
    triples = (total // 1_000) * 60
    for index in range(triples):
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
    for index in range(total - 3 * triples):
        engine.add(
            ENode("leaf", (), (f"e{index}",)),
            ClassMeta(shape=(4,), dtype=torch.float32),
        )


def _measure_saturation(factory, total: int, trials: int):
    """Best-of-`trials` saturation CPU time; deterministic contract asserted."""
    best = float("inf")
    triggered: list[str] = []
    nodes = 0
    for _ in range(trials):
        engine = factory()
        _build_benchmark_graph(engine, total)
        assert engine.num_nodes == total
        start = _CPU_SECONDS()
        triggered = engine.saturate(
            _AXIS_D_RULES, max_iterations=8, node_limit=1_000_000
        )
        best = min(best, _CPU_SECONDS() - start)
        nodes = engine.num_nodes
    return best, triggered, nodes


@pytest.mark.parametrize("total", _AXIS_D_TOTALS)
def test_axis_d_enode_scale(total, _bench_record_sink) -> None:
    """E-node scale axis: both engines recorded; deterministic contract pinned."""
    python_seconds, python_fired, python_nodes = _measure_saturation(
        EGraph, total, _AXIS_D_TRIALS
    )
    assert python_fired == ["double_neg"]
    assert python_nodes == total

    times = {"python": round(python_seconds, 6)}
    counts = {"nodes": python_nodes}
    if not _rs_bridge.rust_extension_available():
        if _rs_bridge.require_rust_extension():
            raise AssertionError(
                "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable; "
                "the Rust benchmark would silently measure nothing"
            )
        # Without the optional extension there is no Rust engine to measure;
        # the wheels CI job installs it and records this entry for real.
        times["rust"] = None
        counts["rust_nodes"] = None
    else:
        rust_seconds, rust_fired, rust_nodes = _measure_saturation(
            _rs_bridge.EGraphEngine, total, _AXIS_D_TRIALS
        )
        assert rust_fired == ["double_neg"]
        assert rust_nodes == total
        times["rust"] = round(rust_seconds, 6)
        counts["rust_nodes"] = rust_nodes

    _record(
        _bench_record_sink,
        axis="D",
        fixture="enode_scale",
        engine=_engine_name(),
        parameters={"total_enodes": total},
        measurement={
            "times": times,
            "counts": counts,
            "sizes": {"model_proto_bytes": None},
        },
    )
