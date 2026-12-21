from __future__ import annotations

import torch
import torch.nn as nn
import torch.fx as fx
from onnx import TensorProto, helper
from torch.fx.passes.shape_prop import ShapeProp

from markat.ponnx import export_ponnx
from markat.ponnx.exporter import _build_whole_site_precision_candidate, _is_nchw_layernorm


class _ChannelFirstLN(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.layer_norm(
            x.permute(0, 2, 3, 1),
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps,
        ).permute(0, 3, 1, 2)


class _PoolFormerBlock(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.norm = _ChannelFirstLN(c)
        self.conv = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(self.norm(x))


class _LeafLNTracer(fx.Tracer):
    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, _ChannelFirstLN) or super().is_leaf_module(m, module_qualified_name)


def test_nchw_layernorm_subclass_detected_and_exported() -> None:
    model = _PoolFormerBlock(16).eval()
    x = torch.randn(1, 16, 8, 8)
    graph = _LeafLNTracer().trace(model)
    gm = fx.GraphModule(model, graph)
    ShapeProp(gm).propagate(x)
    ln_node = next(n for n in gm.graph.nodes if n.target == "norm")
    assert _is_nchw_layernorm(model.norm, ln_node.args[0])

    # Vanilla nn.LayerNorm must never be treated as channel-first.
    vanilla = nn.LayerNorm(16)
    assert not _is_nchw_layernorm(vanilla, ln_node.args[0])

    proto, report = export_ponnx(model, (x,), enable_precision_choices=True)
    assert report.choice_site_count >= 1
    assert proto.graph.node


def test_precision_candidate_casts_untracked_float_weight_for_conv() -> None:
    src_graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], pads=[0, 0, 0, 0])],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 4, 1, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        site_id="s0",
        cand_idx=1,
        precision="fp16",
        act_input_names=["x"],
        weight_names_set={"w"},
        base_weights={},
        recipe_table={},
        site_recipes={},
    )
    assert cand is not None
    conv = next(n for n in cand.node if n.op_type == "Conv")
    cast_outputs = {n.output[0] for n in cand.node if n.op_type == "Cast"}
    assert conv.input[0] in cast_outputs
    assert conv.input[1] in cast_outputs
