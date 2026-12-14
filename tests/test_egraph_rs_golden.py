"""Golden triggered/partition signatures for the Rust e-graph engine.

The fixtures in ``tests/golden/egraph_rs_equivalence_signatures.json`` were
generated from the Rust side of ``test_egraph_rs_equivalence.py`` scenarios
(reusing its builders via :func:`_run_sequence` on the ``"rust"`` engine):
per scenario, the per-step triggered rule lists and the final canonical
partition signature. These goldens pin the Rust behaviour independently of
the Python reference engine, so they remain the oracle once the reference
saturation surface is removed.

Regenerate (from the repository root, with the compiled extension built):

    PYTHONPATH=src python tests/test_egraph_rs_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from markat.egraph import _rs_bridge
from test_egraph_rs_equivalence import SCENARIOS, _run_sequence

_GOLDEN_PATH = (
    Path(__file__).resolve().parent / "golden" / "egraph_rs_equivalence_signatures.json"
)


def _encode(value: Any) -> Any:
    """JSON encoding of a signature: tuples become lists, scalars pass through."""
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if isinstance(value, list):
        return [_encode(item) for item in value]
    return value


def _entry(
    builder: Any, rule_names: list[str], max_iterations: int, node_limit: int
) -> dict[str, Any]:
    triggered, _states, signatures, engine = _run_sequence(
        builder, rule_names, max_iterations, node_limit, "rust"
    )
    assert isinstance(engine, _rs_bridge.EGraphEngine)
    return {
        "rules": list(rule_names),
        "triggered": triggered,
        "partition": _encode(signatures[-1] if signatures else ()),
    }


def _generate() -> None:
    if not _rs_bridge.rust_extension_available():
        raise RuntimeError("markat._egraph_rs is not importable; build it with maturin first")
    lines = ["{"]
    entries = []
    for index, (name, builder, rule_names, max_iterations, node_limit) in enumerate(SCENARIOS):
        entry = _entry(builder, rule_names, max_iterations, node_limit)
        comma = "," if index < len(SCENARIOS) - 1 else ""
        entries.append(f"  {json.dumps(name)}: {json.dumps(entry, separators=(',', ':'))}{comma}")
    lines.extend(entries)
    lines.append("}")
    _GOLDEN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_rust_bridge_reproduces_golden_signatures() -> None:
    if not _rs_bridge.rust_extension_available():
        return
    goldens = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))
    assert set(goldens) == {name for name, _builder, _rules, _mi, _nl in SCENARIOS}
    for name, builder, rule_names, max_iterations, node_limit in SCENARIOS:
        golden = goldens[name]
        assert golden["rules"] == list(rule_names), name
        entry = _entry(builder, rule_names, max_iterations, node_limit)
        assert entry["triggered"] == golden["triggered"], name
        assert entry["partition"] == golden["partition"], name


if __name__ == "__main__":
    _generate()
