"""MKT-1373: FP32-compute contract for bf16/float64 elementwise islands.

A bf16 (schema-invalid at opset 19) or float64 (no ORT CPU kernel for the
transcendental family, measured on ORT 1.23.2/1.32.0) tensor reaching an
elementwise op must be recomputed in float32 at export time, with casts back
to the boundary dtype. These tests pin the executed form: exported graphs
run on the CPU EP with parity against the eager quantized module, fp16/fp32
graphs stay untouched, and the decline path is recorded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper

from markat.exporter.onnx_export import (
    ONNXExportReport,
    _upcast_fp32_elementwise,
    export_onnx,
)
from markat.quantization.ops import FP8E4M3QDQLinear, StaticINT8QDQLinear


class _SinusoidalStep(nn.Module):
    """SmolVLA-shaped timestep embedding: fp16 ``t`` promotes against the
    frequency buffer's dtype (bf16 or float64), feeds sin/cos, then a head."""

    def __init__(self, head: nn.Module, freqs: torch.Tensor) -> None:
        super().__init__()
        self.head = head
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Cast to the buffer dtype first, mirroring the exported SmolVLA
        # denoise graph (Cast -> bf16/fp64 Mul -> Sin/Cos island).
        ang = t.unsqueeze(-1).to(self.freqs.dtype) * self.freqs
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.head(emb.float())


def _bf16_island_module(kind: str) -> _SinusoidalStep:
    torch.manual_seed(1373)
    lin = nn.Linear(16, 4)
    head: nn.Module = (
        StaticINT8QDQLinear(lin)
        if kind == "int8"
        else FP8E4M3QDQLinear(lin)
        if kind == "fp8"
        else lin
    )
    freqs = torch.exp(torch.arange(8).float() * -0.5).to(torch.bfloat16)
    return _SinusoidalStep(head, freqs).eval()


def _fp64_island_module() -> _SinusoidalStep:
    torch.manual_seed(1373)
    freqs = torch.exp(torch.arange(8, dtype=torch.float64) * -0.5)
    return _SinusoidalStep(nn.Linear(16, 4), freqs).eval()


def _run_cpu(path: Path, feed: dict[str, np.ndarray]) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, feed)[0]


@pytest.mark.parametrize("kind", ["int8", "fp8", "fp32"])
def test_bf16_sinusoidal_island_executes_on_cpu_with_parity(
    tmp_path: Path, kind: str
) -> None:
    module = _bf16_island_module(kind)
    example = (torch.rand(2, dtype=torch.float16),)
    with torch.no_grad():
        eager = module(*example)

    out_path = tmp_path / f"island_{kind}.onnx"
    proto, report = export_onnx(
        module, example, output_path=out_path, verify_ort=True
    )

    # Mul (CPU-tier bf16 binary), Sin and Cos (schema-invalid bf16) are all
    # recomputed in float32; the head's QDQ/fp8 emission is untouched.
    assert report.num_fp32_compute_upcasts >= 3
    assert report.num_fp32_compute_declined == 0
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.max_abs_error < 1e-5
    assert report.ort_fidelity.cosine_similarity > 0.999999

    cos = next(n for n in proto.graph.node if n.op_type == "Cos")
    producers = {}
    for node in proto.graph.node:
        for output_name in node.output:
            producers[output_name] = node
    cos_producer = producers[cos.input[0]]
    assert cos_producer.op_type == "Cast"
    assert cos_producer.attribute[0].i == TensorProto.FLOAT

    for level in (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    ):
        options = ort.SessionOptions()
        options.graph_optimization_level = level
        options.log_severity_level = 3
        sess = ort.InferenceSession(
            str(out_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"t": example[0].numpy()})[0]
        assert np.max(np.abs(got - eager.numpy())) < 1e-5

    if "CUDAExecutionProvider" in ort.get_available_providers():
        sess = ort.InferenceSession(
            str(out_path), providers=["CUDAExecutionProvider"]
        )
        if "CUDAExecutionProvider" in sess.get_providers():
            got = sess.run(None, {"t": example[0].numpy()})[0]
            assert np.max(np.abs(got - eager.numpy())) < 1e-4


def test_fp64_sinusoidal_island_upcasts_cos_only_and_executes(
    tmp_path: Path,
) -> None:
    """The SmolVLA denoise shape: fp64 freq buffer x fp16 timestep.

    On ORT 1.23.2 the CPU EP has no float64 Cos kernel (the lane failure);
    Sin/Mul/Concat float64 kernels exist and must stay untouched.
    """
    module = _fp64_island_module()
    example = (torch.rand(2, dtype=torch.float16),)
    with torch.no_grad():
        eager = module(*example)

    out_path = tmp_path / "fp64_island.onnx"
    proto, report = export_onnx(
        module, example, output_path=out_path, verify_ort=True
    )

    assert report.num_fp32_compute_upcasts == 1
    assert report.num_fp32_compute_declined == 0
    producers = {}
    for node in proto.graph.node:
        for output_name in node.output:
            producers[output_name] = node
    cos = next(n for n in proto.graph.node if n.op_type == "Cos")
    sin = next(n for n in proto.graph.node if n.op_type == "Sin")
    assert producers[cos.input[0]].op_type == "Cast"
    assert producers[sin.input[0]].op_type == "Mul"

    got = _run_cpu(out_path, {"t": example[0].numpy()})
    assert np.max(np.abs(got - eager.numpy())) < 1e-5


class _PlainCos(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.lin = nn.Linear(8, 8, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cos(self.lin(x)) + torch.exp(x.float()).to(x.dtype) * 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fp32_and_fp16_graphs_are_never_rewritten(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    torch.manual_seed(1373)
    module = _PlainCos(dtype).eval()
    example = (torch.randn(2, 8, dtype=dtype),)
    with torch.no_grad():
        eager = module(*example)
    out_path = tmp_path / f"plain_{dtype}.onnx"
    proto, report = export_onnx(
        module, example, output_path=out_path, verify_ort=True
    )
    assert report.num_fp32_compute_upcasts == 0
    assert report.num_fp32_compute_declined == 0
    assert not any(
        node.name.startswith("markat_fp32") for node in proto.graph.node
    )
    got = _run_cpu(out_path, {"x": example[0].numpy()})
    # fp16 transcendental kernels may differ from ATen by ~1 fp16 ulp
    # (measured 4.9e-4 at magnitude ~1); fp32 graphs agree far tighter.
    tolerance = 2e-3 if dtype == torch.float16 else 1e-5
    assert np.max(np.abs(got - eager.numpy())) < tolerance


def _unary_proto(op: str, elem: int, *, name: str = "n") -> onnx.GraphProto:
    graph = helper.make_graph(
        [helper.make_node(op, ["x"], ["y"], name=name)],
        "g",
        [helper.make_tensor_value_info("x", elem, [2])],
        [helper.make_tensor_value_info("y", elem, [2])],
    )
    graph.value_info.append(helper.make_tensor_value_info("x", elem, [2]))
    return graph


def _cast_targets(graph: onnx.GraphProto) -> list[int]:
    return [
        node.attribute[0].i
        for node in graph.node
        if node.op_type == "Cast" and node.attribute
    ]


def test_bf16_schema_invalid_unary_always_upcast_even_without_cpu_tier() -> None:
    graph = _unary_proto("Cos", TensorProto.BFLOAT16)
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])
    assert [n.op_type for n in graph.node] == ["Cast", "Cos", "Cast"]
    assert _cast_targets(graph) == [TensorProto.FLOAT, TensorProto.BFLOAT16]


def test_bf16_binary_and_exp_only_upcast_in_cpu_tier() -> None:
    binary = helper.make_graph(
        [helper.make_node("Mul", ["a", "b"], ["y"], name="m")],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("b", TensorProto.BFLOAT16, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        binary, cpu_full_family=False
    )
    assert (rewritten, declined) == (0, [])
    assert [n.op_type for n in binary.node] == ["Mul"]

    rewritten, declined = _upcast_fp32_elementwise(
        binary, cpu_full_family=True
    )
    assert (rewritten, declined) == (1, [])
    assert [n.op_type for n in binary.node] == ["Cast", "Cast", "Mul", "Cast"]
    assert _cast_targets(binary) == [
        TensorProto.FLOAT,
        TensorProto.FLOAT,
        TensorProto.BFLOAT16,
    ]

    exp_graph = _unary_proto("Exp", TensorProto.BFLOAT16)
    rewritten, _ = _upcast_fp32_elementwise(exp_graph, cpu_full_family=False)
    assert rewritten == 0
    rewritten, _ = _upcast_fp32_elementwise(exp_graph, cpu_full_family=True)
    assert rewritten == 1


def test_fp64_family_membership() -> None:
    sin_graph = _unary_proto("Sin", TensorProto.DOUBLE)
    rewritten, declined = _upcast_fp32_elementwise(
        sin_graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (0, [])

    erf_graph = _unary_proto("Erf", TensorProto.DOUBLE)
    rewritten, declined = _upcast_fp32_elementwise(
        erf_graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])
    assert _cast_targets(erf_graph) == [
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
    ]

    mul_graph = helper.make_graph(
        [helper.make_node("Mul", ["a", "b"], ["y"], name="m")],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("b", TensorProto.DOUBLE, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        mul_graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (0, [])


def test_pow_int_exponent_is_not_cast() -> None:
    graph = helper.make_graph(
        [helper.make_node("Pow", ["base", "exp"], ["y"], name="p")],
        "g",
        [
            helper.make_tensor_value_info("base", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("exp", TensorProto.INT64, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (1, [])
    pow_node = next(n for n in graph.node if n.op_type == "Pow")
    assert list(pow_node.input)[1] == "exp"
    assert _cast_targets(graph) == [TensorProto.FLOAT, TensorProto.BFLOAT16]


def test_mixed_bf16_fp16_binary_promotes_all_float_inputs() -> None:
    graph = helper.make_graph(
        [helper.make_node("Add", ["a", "b"], ["y"], name="add")],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT16, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (1, [])
    add = next(n for n in graph.node if n.op_type == "Add")
    producers = {}
    for node in graph.node:
        for output_name in node.output:
            producers[output_name] = node
    assert producers[add.input[0]].op_type == "Cast"
    assert producers[add.input[1]].op_type == "Cast"
    assert _cast_targets(graph)[-1] == TensorProto.BFLOAT16


def test_mixed_bf16_fp64_mul_casts_back_to_fp64_and_executes() -> None:
    # Reviewer pin (PR #324): torch promotion ranks float64 above bf16, so a
    # hypothetical mixed bf16+fp64 Mul (unreachable via the dynamo exporter
    # today, whose promotion casts materialize upstream) must cast back to
    # DOUBLE, not BF16, and execute with the correct promoted result.
    bits = np.array([0x3FC0, 0xC000], dtype=np.uint16)  # bf16 1.5, -2.0
    a_init = onnx.numpy_helper.from_array(bits, "a")
    a_init.data_type = TensorProto.BFLOAT16
    graph = helper.make_graph(
        [helper.make_node("Mul", ["a", "b"], ["y"], name="mul")],
        "g",
        [helper.make_tensor_value_info("b", TensorProto.DOUBLE, [2])],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [2])],
    )
    graph.initializer.append(a_init)

    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (1, [])
    assert [n.op_type for n in graph.node] == [
        "Cast",
        "Cast",
        "Mul",
        "Cast",
    ]
    assert _cast_targets(graph) == [
        TensorProto.FLOAT,
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
    ]

    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19)]
    )
    model.ir_version = 8
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    got = sess.run(None, {"b": np.array([2.0, 0.25], dtype=np.float64)})[0]
    a_fp64 = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    expected = a_fp64 * np.array([2.0, 0.25], dtype=np.float64)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, expected)  # [3.0, -0.5], exact


def test_unresolved_dtype_is_declined_and_warned() -> None:
    graph = helper.make_graph(
        [
            helper.make_node("MysteryOp", ["x"], ["h"], name="mystery"),
            helper.make_node("Identity", ["h"], ["h2"], name="ident"),
            helper.make_node("Cos", ["h2"], ["y"], name="cos"),
            helper.make_node("Identity", [], ["z"], name="empty"),
            helper.make_node("Identity", ["x"], [], name="noout"),
            helper.make_node("Cast", ["x"], [], name="castnoout", to=TensorProto.FLOAT),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    with pytest.warns(RuntimeWarning, match="declined"):
        rewritten, declined = _upcast_fp32_elementwise(
            graph, cpu_full_family=True
        )
    assert rewritten == 0
    assert declined == ["cos"]
    assert [n.op_type for n in graph.node] == [
        "MysteryOp",
        "Identity",
        "Cos",
        "Identity",
        "Identity",
        "Cast",
    ]


def test_undeclared_value_info_and_cast_attributes_are_tolerated() -> None:
    # A bare ValueInfoProto (no tensor_type) and a Cast carrying a
    # non-``to`` attribute must not break dtype resolution.
    bare = onnx.ValueInfoProto()
    bare.name = "bare"
    cast = helper.make_node("Cast", ["x"], ["xb"], name="c", to=TensorProto.BFLOAT16)
    cast.attribute.append(helper.make_attribute("saturate", 1))
    graph = helper.make_graph(
        [cast, helper.make_node("Cos", ["xb"], ["y"], name="cos")],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    graph.value_info.append(bare)
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])


def test_bf16_initializer_input_without_value_info_upcasts() -> None:
    graph = helper.make_graph(
        [helper.make_node("Cos", ["w"], ["y"], name="cos")],
        "g",
        [],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    graph.initializer.append(
        helper.make_tensor("w", TensorProto.BFLOAT16, [2], [0, 0])
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])
    assert [n.op_type for n in graph.node] == ["Cast", "Cos", "Cast"]
    assert not any(v.name.endswith("_f32") for v in graph.value_info)


def test_name_collision_and_unnamed_node_get_fresh_labels() -> None:
    graph = helper.make_graph(
        [
            helper.make_node("Cos", ["x"], ["x_f32"], name=""),
            helper.make_node("Identity", ["x_f32"], ["y"], name="keep"),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [2])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])
    cos = next(n for n in graph.node if n.op_type == "Cos")
    assert cos.input[0] == "x_f32_1"
    cast_names = [n.name for n in graph.node if n.name.startswith("markat_fp32")]
    assert cast_names == ["markat_fp32_Cos_0_in0", "markat_fp32_Cos_0_out0"]


def test_graph_output_family_op_casts_back_to_output_name() -> None:
    graph = _unary_proto("Tanh", TensorProto.BFLOAT16, name="tanh")
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=True
    )
    assert (rewritten, declined) == (1, [])
    last = graph.node[-1]
    assert last.op_type == "Cast"
    assert list(last.output) == ["y"]
    assert last.attribute[0].i == TensorProto.BFLOAT16


def test_if_subgraph_body_is_rewritten_with_outer_types() -> None:
    body = helper.make_graph(
        [helper.make_node("Cos", ["x"], ["then_out"], name="cos")],
        "then",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.BFLOAT16, [2])],
    )
    other = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["else_out"], name="id")],
        "else",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.BFLOAT16, [2])],
    )
    branch = helper.make_node(
        "If", ["cond"], ["y"], name="branch", then_branch=body, else_branch=other
    )
    graph = helper.make_graph(
        [branch],
        "g",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])
    # ``make_graph`` copies nodes, so read the attribute graph back from the
    # node actually stored in the graph.
    stored_branch = graph.node[0]
    attribute_graphs = [
        attr.g
        for attr in stored_branch.attribute
        if attr.name == "then_branch"
    ]
    assert [n.op_type for n in attribute_graphs[0].node] == [
        "Cast",
        "Cos",
        "Cast",
    ]


def test_loop_output_dtype_seeded_from_body_feeds_cos() -> None:
    body = helper.make_graph(
        [helper.make_node("Identity", ["state_in"], ["state_out"], name="id")],
        "loop_body",
        [
            helper.make_tensor_value_info("iter", TensorProto.INT64, []),
            helper.make_tensor_value_info("state_in", TensorProto.BFLOAT16, [2]),
        ],
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("state_out", TensorProto.BFLOAT16, [2]),
        ],
    )
    loop = helper.make_node(
        "Loop",
        ["max_trip", "state0"],
        ["n_out", "loop_state"],
        name="loop",
        body=body,
    )
    graph = helper.make_graph(
        [loop, helper.make_node("Cos", ["loop_state"], ["y"], name="cos")],
        "g",
        [
            helper.make_tensor_value_info("max_trip", TensorProto.INT64, []),
            helper.make_tensor_value_info("state0", TensorProto.BFLOAT16, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [2])],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    assert (rewritten, declined) == (1, [])


def test_if_and_scan_output_dtypes_seed_downstream_cos() -> None:
    then_body = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["t_out"], name="id")],
        "then",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.DOUBLE, [2])],
    )
    else_body = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["e_out"], name="id")],
        "else",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.DOUBLE, [2])],
    )
    branch = helper.make_node(
        "If",
        ["cond"],
        ["if_out"],
        name="branch",
        then_branch=then_body,
        else_branch=else_body,
    )
    scan_body = helper.make_graph(
        [helper.make_node("Identity", ["state_in"], ["scan_out"], name="id")],
        "scan_body",
        [
            helper.make_tensor_value_info("state_in", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("xs", TensorProto.BFLOAT16, [3, 2]),
        ],
        [
            helper.make_tensor_value_info("state_next", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("scan_out", TensorProto.BFLOAT16, [3, 2]),
        ],
    )
    scan = helper.make_node(
        "Scan",
        ["state0", "xs_all"],
        ["scan_state"],
        name="scan",
        body=scan_body,
    )
    graph = helper.make_graph(
        [
            branch,
            scan,
            helper.make_node("Cos", ["if_out"], ["c1"], name="cos_if"),
            helper.make_node("Identity", ["scan_state"], ["s1"], name="id_scan"),
            helper.make_node("Cos", ["s1"], ["c2"], name="cos_scan"),
        ],
        "g",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("state0", TensorProto.BFLOAT16, [2]),
            helper.make_tensor_value_info("xs_all", TensorProto.BFLOAT16, [3, 2]),
        ],
        [
            helper.make_tensor_value_info("c1", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("c2", TensorProto.BFLOAT16, [3, 2]),
        ],
    )
    rewritten, declined = _upcast_fp32_elementwise(
        graph, cpu_full_family=False
    )
    # Cos over the If output (fp64) resolves via branch seeding; Cos over the
    # Scan output resolves via the trailing-body-output mapping + Identity
    # propagation. The Identity between them is not a candidate op.
    assert rewritten == 2
    assert declined == []


def test_report_summary_records_upcasts_and_declines() -> None:
    report = ONNXExportReport(
        onnx_path=Path("m.onnx"),
        model_size_bytes=16,
        total_nodes=1,
        num_fp32_compute_upcasts=3,
        num_fp32_compute_declined=1,
    )
    summary = report.summary()
    assert "FP32-Compute Upcasts: 3" in summary
    assert "FP32-Compute Declined: 1" in summary

    clean = ONNXExportReport(
        onnx_path=Path("m.onnx"), model_size_bytes=16, total_nodes=1
    )
    assert "FP32-Compute" not in clean.summary()
