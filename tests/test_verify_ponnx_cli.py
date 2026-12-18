# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free CI verification CLI & corpus choice-graph regression harness (MKT-1815)."""

from __future__ import annotations

from collections.abc import Callable
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.cli import main
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    BranchVerificationResult,
    PonnXVerificationReport,
    export_ponnx,
    make_choice_site_node,
    verify_ponnx,
)


class _CorpusMLP(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(dim, dim) * 0.2)
        self.w2 = nn.Parameter(torch.randn(dim, dim) * 0.2)
        self.head = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([torch.matmul(x, self.w1), torch.matmul(x, self.w2)], dim=-1)
        return self.head(F.relu(h))


class _CorpusConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.proj = nn.Linear(4 * 4 * 4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn(self.conv(x)))
        return self.proj(h.reshape(x.shape[0], -1))


class _CorpusAttentionBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.w_q = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.w_k = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.w_v = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = torch.matmul(x, self.w_q)
        k = torch.matmul(x, self.w_k)
        v = torch.matmul(x, self.w_v)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        return self.out_proj(torch.matmul(attn, v))


class _CorpusRepeatedTransformer(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_CorpusAttentionBlock(dim), _CorpusAttentionBlock(dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.blocks[0](x)
        return h + self.blocks[1](h)


def _make_handcrafted_ponnx(
    *,
    cand1_scale: float = 1.0,
    extra_output_in_cand1: bool = False,
    wrong_shape_in_cand1: bool = False,
    bad_op_in_cand1: bool = False,
) -> onnx.ModelProto:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w_init = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w_eye")

    cx0 = helper.make_tensor_value_info("cx", TensorProto.FLOAT, [1, 4])
    cy0 = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 4])
    cand0 = helper.make_graph(
        [helper.make_node("MatMul", ["cx", "w_eye"], ["cy"], name="mm0")],
        "cand0",
        [cx0],
        [cy0],
    )

    cx1 = helper.make_tensor_value_info("cx", TensorProto.FLOAT, [1, 4])
    cy1 = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 4])
    if bad_op_in_cand1:
        cand1 = helper.make_graph(
            [helper.make_node("NonExistentCustomOpXYZ", ["cx"], ["cy"], name="bad")],
            "cand1",
            [cx1],
            [cy1],
        )
    elif wrong_shape_in_cand1:
        c_shape = numpy_helper.from_array(np.array([2, 2], dtype=np.int64), name="shape_2x2")
        cand1 = helper.make_graph(
            [helper.make_node("Reshape", ["cx", "shape_2x2"], ["cy"], name="reshape_bad")],
            "cand1",
            [cx1],
            [cy1],
            initializer=[c_shape],
        )
    elif extra_output_in_cand1:
        cand1 = helper.make_graph(
            [helper.make_node("Identity", ["cx"], ["cy"], name="id1")],
            "cand1",
            [cx1],
            [cy1],
        )
    else:
        scale_init = numpy_helper.from_array(
            np.full((4, 4), cand1_scale, dtype=np.float32) * np.eye(4, dtype=np.float32),
            name="w_scale1",
        )
        cand1 = helper.make_graph(
            [helper.make_node("MatMul", ["cx", "w_scale1"], ["cy"], name="mm1")],
            "cand1",
            [cx1],
            [cy1],
            initializer=[scale_init],
        )

    choice_node = make_choice_site_node(
        site_id="site_0",
        choice_group_id="grp_0",
        candidates=[cand0, cand1],
        candidate_meta=[{"id": 0}, {"id": 1}],
        inputs=["x"],
        outputs=["y"],
    )
    graph = helper.make_graph([choice_node], "test_ponnx", [x_in], [y_out], initializer=[w_init])
    model = helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 19),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    prop = model.metadata_props.add()
    prop.key = PONNX_VERSION_PROP
    prop.value = PONNX_VERSION
    return model


@pytest.mark.parametrize(
    ("name", "builder", "input_shape"),
    [
        ("mlp", lambda: _CorpusMLP(16), (1, 16)),
        ("conv", _CorpusConvNet, (1, 3, 4, 4)),
        ("attention", lambda: _CorpusAttentionBlock(16), (1, 4, 16)),
        ("transformer", lambda: _CorpusRepeatedTransformer(16), (1, 4, 16)),
    ],
)
def test_corpus_export_verify_and_cli_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    builder: Callable[[], nn.Module],
    input_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(42)
    model = builder().eval()
    example_x = torch.randn(*input_shape)

    ponnx_path = tmp_path / f"{name}.ponnx"
    proto1, _ = export_ponnx(model, example_x, max_k=3, output_path=ponnx_path)
    proto2, _ = export_ponnx(model, example_x, max_k=3)

    report = verify_ponnx(
        ponnx_path,
        check_determinism_against=proto2,
    )
    assert isinstance(report, PonnXVerificationReport)
    assert report.schema_valid is True
    assert len(report.deterministic_hash) == 64
    assert report.passed is True
    assert all(isinstance(r, BranchVerificationResult) for r in report.branch_results)
    assert all(r.valid_onnx and r.passed for r in report.branch_results)

    # Also verify CLI --json mode exits 0 and emits valid JSON report.
    monkeypatch.setattr(sys, "argv", ["markat", "verify-ponnx", str(ponnx_path), "--json"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_valid"] is True
    assert payload["passed"] is True
    assert payload["deterministic_hash"] == report.deterministic_hash

    # Verify in-memory ModelProto with explicit torch.Tensor input_feed and hash determinism.
    in_name = proto1.graph.input[0].name
    report_mem = verify_ponnx(
        proto1,
        input_feed={in_name: example_x},
        check_determinism_against=report.deterministic_hash,
    )
    assert report_mem.passed is True


def test_verify_ponnx_negative_corrupt_schema(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.ponnx"
    corrupt_path.write_bytes(b"not-a-valid-protobuf-ponnx")

    report = verify_ponnx(corrupt_path)
    assert report.schema_valid is False
    assert report.deterministic_hash == ""
    assert report.branch_results == ()
    assert report.passed is False


def test_verify_ponnx_negative_failing_numerical_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_proto = _make_handcrafted_ponnx(cand1_scale=5.0)
    bad_path = tmp_path / "bad_branch.ponnx"
    onnx.save_model(bad_proto, str(bad_path))

    report = verify_ponnx(bad_path)
    assert report.schema_valid is True
    assert report.passed is False
    assert len(report.branch_results) == 2
    assert report.branch_results[0].passed is True
    assert report.branch_results[1].passed is False
    assert "sqnr_db" in report.branch_results[1].reason
    assert "max_abs_err" in report.branch_results[1].reason

    # CLI must exit non-zero on failing branch, and exercise Rich table output.
    monkeypatch.setattr(sys, "argv", ["markat", "verify-ponnx", str(bad_path)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_verify_ponnx_negative_non_determinism(tmp_path: Path) -> None:
    p1 = _make_handcrafted_ponnx(cand1_scale=1.0)
    p2 = _make_handcrafted_ponnx(cand1_scale=1.0)
    # Alter candidate_count in p2 by adding a 3rd candidate to change structural hash.
    p2_node = p2.graph.node[0]
    for attr in p2_node.attribute:
        if attr.name == "candidates":
            extra = onnx.GraphProto()
            extra.CopyFrom(attr.graphs[0])
            extra.name = "cand2"
            attr.graphs.append(extra)
        elif attr.name == "candidate_meta_json":
            attr.strings.append(b'{"id":2}')

    report_mismatch = verify_ponnx(p1, check_determinism_against=p2)
    assert report_mismatch.schema_valid is True
    assert report_mismatch.passed is False

    report_bad_hash = verify_ponnx(p1, check_determinism_against="0" * 64)
    assert report_bad_hash.passed is False

    report_missing_file = verify_ponnx(p1, check_determinism_against=tmp_path / "missing.ponnx")
    assert report_missing_file.passed is False


def test_verify_ponnx_edge_cases_and_cli_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Invalid ONNX op in candidate 1 -> valid_onnx=False
    invalid_op = _make_handcrafted_ponnx(bad_op_in_cand1=True)
    rep_invalid = verify_ponnx(invalid_op)
    assert rep_invalid.passed is False
    assert rep_invalid.branch_results[1].valid_onnx is False

    # 2. Output shape mismatch in candidate 1 -> ORT succeeds or shape mismatch detected
    shape_mismatch = _make_handcrafted_ponnx(wrong_shape_in_cand1=True)
    rep_shape = verify_ponnx(shape_mismatch)
    assert rep_shape.passed is False
    assert rep_shape.branch_results[1].passed is False

    # 3. Synthesize inputs across int64, bool, float16, and dynamic dims + subgraph traversal
    x_f16 = helper.make_tensor_value_info("xf16", TensorProto.FLOAT16, [None, 2])
    x_i64 = helper.make_tensor_value_info("xi64", TensorProto.INT64, [1, 2])
    x_bool = helper.make_tensor_value_info("xbool", TensorProto.BOOL, [1, 2])
    y_out = helper.make_tensor_value_info("yout", TensorProto.FLOAT16, [1, 2])
    plain_graph = helper.make_graph(
        [helper.make_node("Identity", ["xf16"], ["yout"], name="id_f16")],
        "plain_multi_input",
        [x_f16, x_i64, x_bool],
        [y_out],
    )
    plain_model = helper.make_model(
        plain_graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    prop = plain_model.metadata_props.add()
    prop.key = PONNX_VERSION_PROP
    prop.value = PONNX_VERSION
    rep_plain = verify_ponnx(plain_model)
    assert rep_plain.schema_valid is True
    assert rep_plain.passed is True
    assert rep_plain.branch_results == ()

    # 4. Negative cosine similarity -> cosine_sim failure
    cx0 = helper.make_tensor_value_info("cx", TensorProto.FLOAT, [1, 4])
    cy0 = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 4])
    cand0_id = helper.make_graph([helper.make_node("Identity", ["cx"], ["cy"], name="id0")], "c0", [cx0], [cy0])
    cand1_neg = helper.make_graph([helper.make_node("Neg", ["cx"], ["cy"], name="neg1")], "c1", [cx0], [cy0])
    neg_node = make_choice_site_node("s0", "g0", [cand0_id, cand1_neg], [{}, {}], ["x"], ["y"])
    neg_model = helper.make_model(
        helper.make_graph(
            [neg_node],
            "neg_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    neg_model.metadata_props.add(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    rep_neg = verify_ponnx(neg_model, input_feed={"x": np.ones((1, 4), dtype=np.float32)})
    assert rep_neg.passed is False
    assert "cosine_sim" in rep_neg.branch_results[1].reason

    # 5. Option 0 failure (bad op in candidate 0)
    bad_opt0 = _make_handcrafted_ponnx(cand1_scale=1.0)
    cand_attr = next(a for a in bad_opt0.graph.node[0].attribute if a.name == "candidates")
    cand_attr.graphs[0].node[0].op_type = "NonExistentOp0"
    rep_opt0 = verify_ponnx(bad_opt0)
    assert rep_opt0.passed is False
    assert "Option 0 baseline failed" in rep_opt0.branch_results[0].reason

    # 6. Invalid check_determinism_against ModelProto
    invalid_det = onnx.ModelProto()
    assert verify_ponnx(neg_model, check_determinism_against=invalid_det).passed is False

    # 7. Signed int8 synthesis + unsupported elem_type + _compute_output_fidelity edge cases
    from markat.ponnx.verifier import _compute_output_fidelity, _synthesize_input_feed

    int8_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["xi8"], ["yi8"], name="id_i8")],
            "i8",
            [helper.make_tensor_value_info("xi8", TensorProto.INT8, [1, 2])],
            [helper.make_tensor_value_info("yi8", TensorProto.INT8, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    int8_model.metadata_props.add(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    assert verify_ponnx(int8_model).passed is True

    str_model = helper.make_model(
        helper.make_graph(
            [],
            "str_in",
            [helper.make_tensor_value_info("xs", TensorProto.STRING, [1])],
            [],
        ),
        ir_version=10,
    )
    with pytest.raises(ValueError, match="unsupported ONNX elem_type"):
        _synthesize_input_feed(str_model)

    m_empty, err_empty = _compute_output_fidelity([], [])
    assert err_empty == "" and m_empty.sqnr_db == 120.0
    _, err_cnt = _compute_output_fidelity([np.zeros(2)], [np.zeros(2), np.zeros(2)])
    assert "output count mismatch" in err_cnt
    _, err_shp = _compute_output_fidelity([np.zeros((1, 4))], [np.zeros((2, 2))])
    assert "shape mismatch" in err_shp

    # 8. CLI missing model_path -> SystemExit(2)
    monkeypatch.setattr(sys, "argv", ["markat", "verify-ponnx"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2
