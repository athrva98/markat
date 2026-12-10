"""MKT-235: INT4 artifacts must export and execute in ONNX Runtime.

Regression gate for the mixed-dtype nibble unpacking defect: the packed
``uint8`` weight was combined with a ``uint8`` mask scalar while the exported
initializer carried ``int8``, so ORT rejected the graph at type inference
(``BitwiseAnd bound to int8 and uint8``). The dequantizer must unpack through
a single integer dtype, stay numerically identical to the uint8 reference
semantics for every possible packed byte, and keep the 2-weights-per-byte
packed storage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import symbolic_trace

import markat
from markat.passes.folding import _set_submodule
from markat.quantization.ops import INT4GroupwiseLinear, build_quantized_module


def _uint8_reference_dequant(module: INT4GroupwiseLinear, target_dtype: torch.dtype) -> torch.Tensor:
    """Independent reference: unpack the packed bytes with NumPy uint8 semantics."""
    packed = module.packed_weight.detach().cpu().numpy()
    unpacked = np.empty((packed.shape[0], module.padded_in), dtype=np.int32)
    unpacked[:, 0::2] = (packed & 0x0F).astype(np.int32) - 8
    unpacked[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    valid = unpacked[:, : module.num_groups * module.group_size].reshape(
        module.out_features, module.num_groups, module.group_size
    )
    scales = module.scales.detach().cpu().numpy().astype(np.float32)
    deq = valid.astype(np.float32) * scales[:, :, None]
    result = torch.from_numpy(deq.reshape(module.out_features, -1)[:, : module.in_features])
    return result.to(target_dtype)


def test_int4_unpack_matches_uint8_reference_for_every_byte_value() -> None:
    """Every packed byte 0..255 (both nibbles, incl. 0x80/0xFF) dequantizes identically."""
    torch.manual_seed(235)
    module = INT4GroupwiseLinear(nn.Linear(16, 32), group_size=8).eval()
    # 32 rows x 8 packed bytes = all 256 byte values exactly once.
    module.packed_weight = torch.arange(256, dtype=torch.uint8).reshape(32, 8)
    scales = (0.25 + 0.125 * torch.arange(64, dtype=torch.float32)).reshape(32, 2)
    module.scales = scales.to(torch.float16)

    for target_dtype in (torch.float32, torch.float16, torch.bfloat16):
        reference = _uint8_reference_dequant(module, target_dtype)
        assert torch.equal(module.unpack_dequantize(target_dtype), reference), target_dtype
        # The chunked row-slice path must produce the same dequantized weight.
        assert torch.equal(module._unpack_dequantize_rows(0, 32, target_dtype), reference), target_dtype
        assert torch.equal(module._unpack_dequantize_rows(3, 7, target_dtype), reference[3:7]), target_dtype

    x = torch.randn(5, 16)
    expected = F.linear(x, _uint8_reference_dequant(module, torch.float32), module.bias)
    assert torch.equal(module(x), expected)
    assert torch.equal(module.forward_chunked(x), expected)

    # Export the all-bytes module itself: packed bytes >= 0x80 exercise the
    # int8-initializer sign-extension path in the exported graph, so this is
    # deterministic rather than dependent on random weights producing them.
    export_x = torch.randn(3, 16, generator=torch.Generator().manual_seed(237))
    with torch.no_grad():
        export_expected = module(export_x)
    proto, report = markat.export_onnx(module, (export_x,), verify_ort=True)
    assert report.onnx_checker_passed is True
    assert report.ort_fidelity is not None
    # Outputs are O(100) for these synthetic scales, so bound relatively.
    assert report.ort_fidelity.relative_l2_error <= 1e-5
    session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {meta.name: export_x.cpu().numpy() for meta in session.get_inputs()}
    ort_output = torch.from_numpy(session.run(None, feed)[0])
    torch.testing.assert_close(ort_output, export_expected, rtol=1e-5, atol=1e-6)


def _assert_bitwise_nodes_single_typed(proto: onnx.ModelProto) -> None:
    """Every bitwise node's operands must resolve to one element type (MKT-235)."""
    elem_types: dict[str, int] = {}
    for tensor in proto.graph.initializer:
        elem_types[tensor.name] = tensor.data_type
    for value_info in proto.graph.value_info:
        elem_types[value_info.name] = value_info.type.tensor_type.elem_type
    for value in list(proto.graph.input) + list(proto.graph.output):
        elem_types[value.name] = value.type.tensor_type.elem_type
    for node in proto.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    for output_name in node.output:
                        elem_types[output_name] = attribute.t.data_type
    for node in proto.graph.node:
        if not node.op_type.startswith("Bitwise"):
            continue
        resolved = [elem_types[name] for name in node.input if name]
        assert len(resolved) == len(node.input), (node.op_type, list(node.input))
        assert len(set(resolved)) == 1, (
            f"{node.op_type} binds mixed dtypes {resolved} for inputs {list(node.input)}"
        )


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size", "bias"),
    [(128, 64, 64, True), (65, 32, 64, True), (7, 4, 3, False)],
)
def test_int4_export_passes_checker_and_ort_execution(
    tmp_path: Path, in_features: int, out_features: int, group_size: int, bias: bool
) -> None:
    """export_onnx(verify_ort=True) succeeds; an independent ORT session matches Torch."""
    torch.manual_seed(3311 + in_features)
    linear = nn.Linear(in_features, out_features, bias=bias)
    if in_features > 27:
        with torch.no_grad():
            linear.weight[:, 9] *= 64.0
            linear.weight[:, 27] *= 48.0
    int4 = INT4GroupwiseLinear(linear, group_size=group_size).eval()

    class Wrapper(nn.Module):
        def __init__(self, fc: INT4GroupwiseLinear) -> None:
            super().__init__()
            self.fc = fc

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = Wrapper(int4)
    x = torch.randn(2, in_features, generator=torch.Generator().manual_seed(3312 + in_features))
    with torch.no_grad():
        expected = model(x)

    # Packed storage is the point of INT4: 2 weights per byte, uint8.
    assert int4.packed_weight.dtype == torch.uint8
    assert int4.packed_weight.shape == (out_features, int4.padded_in // 2)

    artifact = tmp_path / f"int4_{in_features}_{out_features}.onnx"
    proto, report = markat.export_onnx(
        model, (x,), output_path=str(artifact), verify_ort=True
    )
    assert report.onnx_checker_passed is True
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.max_abs_error <= 1e-5
    _assert_bitwise_nodes_single_typed(proto)

    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    feed = {meta.name: x.cpu().numpy() for meta in session.get_inputs()}
    ort_output = torch.from_numpy(session.run(None, feed)[0])
    torch.testing.assert_close(ort_output, expected, rtol=1e-5, atol=1e-6)


def test_int4_export_from_fx_graph_module_executes_in_ort(tmp_path: Path) -> None:
    """The production shape: INT4 leaves inside an FX GraphModule export and run."""
    torch.manual_seed(235)

    class Plain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(128, 64)
            self.fc2 = nn.Linear(64, 6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.gelu(self.fc1(x)))

    gm = symbolic_trace(Plain().eval())
    for name, mod in list(gm.named_modules()):
        if type(mod) is nn.Linear:
            quantized = build_quantized_module(mod, markat.QuantScheme.INT4_GROUPWISE, int4_group_size=64)
            assert quantized is not None, name
            _set_submodule(gm, name, quantized)
    gm.recompile()

    x = torch.randn(2, 128, generator=torch.Generator().manual_seed(236))
    with torch.no_grad():
        expected = gm(x)
    artifact = tmp_path / "int4_fx.onnx"
    proto, report = markat.export_onnx(gm, (x,), output_path=str(artifact), verify_ort=True)
    assert report.onnx_checker_passed is True
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.max_abs_error <= 1e-5
    _assert_bitwise_nodes_single_typed(proto)

    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    feed = {meta.name: x.cpu().numpy() for meta in session.get_inputs()}
    ort_output = torch.from_numpy(session.run(None, feed)[0])
    torch.testing.assert_close(ort_output, expected, rtol=1e-5, atol=1e-6)
