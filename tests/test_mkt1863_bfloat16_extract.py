from __future__ import annotations

import torch
from onnx import TensorProto, helper

from markat.ponnx.materializer import _extract_base_weights


def test_extract_base_weights_decodes_bfloat16_raw_and_constant() -> None:
    expected = torch.tensor([[1.0, -2.5], [3.25, 0.0]], dtype=torch.bfloat16)
    raw = expected.view(torch.uint16).numpy().tobytes()
    init_tp = helper.make_tensor(
        name="w_bf16",
        data_type=TensorProto.BFLOAT16,
        dims=[2, 2],
        vals=raw,
        raw=True,
    )
    const_tp = helper.make_tensor(
        name="c_bf16",
        data_type=TensorProto.BFLOAT16,
        dims=[2, 2],
        vals=raw,
        raw=True,
    )
    const_node = helper.make_node("Constant", [], ["c_out"], value=const_tp)
    graph = helper.make_graph([const_node], "g", [], [], [init_tp])

    weights = _extract_base_weights(graph)
    assert weights["w_bf16"].dtype == torch.bfloat16
    assert weights["c_out"].dtype == torch.bfloat16
    assert torch.equal(weights["w_bf16"], expected)
    assert torch.equal(weights["c_out"], expected)
