# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Additional unit tests for markat.benchmark.profiler_attribution edge branches."""

from __future__ import annotations

import json

import numpy as np

from markat.benchmark import CostVec, KernelTiming, attribute_timings_to_sites
from markat.benchmark.profiler_attribution import (
    _coerce_feature_matrix,
    _load_json_payload,
    _parse_auto_trace,
    _sites_from_mapping_value,
)
from markat.diagnostics.provenance import NodeLineage, RewriteRecord


def test_profiler_attribution_edge_branches() -> None:
    # 92-93: long JSON string (> 260 chars) triggers OSError in Path.is_file() on Windows
    long_payload = json.dumps([{"name": "n" * 300, "averageMs": 1.25, "percentage": 100.0}])
    parsed_long = _load_json_payload(long_payload)
    assert isinstance(parsed_long, list) and len(parsed_long) == 1

    # 226->228, 229->228: NodeLineage with empty origin_module, empty rewrite_id, and duplicate rewrite_id
    lineage = NodeLineage(
        origin_module="",
        rewrites=[
            RewriteRecord(phase="p", rule_name="r0", detail="d", rewrite_id=""),
            RewriteRecord(phase="p", rule_name="r1", detail="d", rewrite_id="site_dup"),
            RewriteRecord(phase="p", rule_name="r2", detail="d", rewrite_id="site_dup"),
        ],
    )
    assert _sites_from_mapping_value(lineage) == ["site_dup"]
    attributed = attribute_timings_to_sites(
        [KernelTiming(name="n0", op_type="Relu", duration_ms=4.0)],
        {"n0": lineage},
    )
    assert attributed == {"site_dup": 4.0}

    # 273: single CostVec -> (1, 5)
    cv = CostVec(compute=1.0, memory_bytes=2.0, latency_ms=3.0, launch_overhead=0.5, fusion_penalty=0.1)
    mat_cv = _coerce_feature_matrix(cv)
    assert mat_cv.shape == (1, 5)
    assert mat_cv[0, 2] == 3.0

    # 281->287: 2D sequence -> (1, 5)
    mat_2d = _coerce_feature_matrix([[1.0, 2.0, 3.0, 4.0, 5.0]])
    assert mat_2d.shape == (1, 5)
    assert mat_2d[0, 4] == 5.0

    # 286: 1D numpy ndarray -> (1, 5)
    mat_1d = _coerce_feature_matrix(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    assert mat_1d.shape == (1, 5)
    assert mat_1d[0, 0] == 1.0

    # 405: _parse_auto_trace with dict containing "layers"
    trt_timings = _parse_auto_trace(
        {"layers": [{"name": "conv_layer", "averageMs": 2.5, "percentage": 50.0}]}
    )
    assert len(trt_timings) == 1
    assert trt_timings[0].name == "conv_layer"
    assert trt_timings[0].duration_ms == 2.5
