from __future__ import annotations

import torch
import torch.nn as nn
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp

from markat.egraph.choice_partitioner import partition_choice_sites
from markat.egraph.extract import build_island
from markat.ponnx.exporter import (
    RooflineCostModel,
    _compute_island_node_costs,
    _lift_site_to_egraph,
    _ponnx_rule_names,
)


class _PWConvBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(64, 128, 1, bias=True)
        self.act = nn.SiLU()
        self.c2 = nn.Conv2d(128, 64, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(self.act(self.c1(x)))


def test_conv2d_flops_match_equivalent_matmul_and_const_layouts_are_free() -> None:
    model = _PWConvBlock().eval()
    x = torch.randn(1, 64, 28, 28)
    gm = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    site = partition_choice_sites(gm)[0]
    lifted = _lift_site_to_egraph(gm, site, dict(model.named_parameters()))
    lifted.eg.saturate(_ponnx_rule_names(), max_iterations=8, node_limit=2048)

    island = build_island(lifted.eg, lambda _en, _m: 1.0, roots=lifted.sink_cids)
    costs = _compute_island_node_costs(island, lifted.eg, RooflineCostModel())

    conv_flops = sorted(
        costs[i][0] for i, n in enumerate(island.nodes) if n.enode.op == "conv2d"
    )
    mm_flops = sorted(
        costs[i][0] for i, n in enumerate(island.nodes) if n.enode.op == "matmul"
    )
    assert len(conv_flops) == 2
    assert conv_flops == mm_flops
    assert conv_flops[0] == 2 * 1 * 128 * 28 * 28 * 64

    const_layout_costs = [
        costs[i]
        for i, n in enumerate(island.nodes)
        if n.enode.op in ("reshape", "transpose", "permute", "layout")
        and n.refs
        and all(bool(lifted.eg.classes[island.class_ids[c]].meta.is_const) for c in n.refs)
    ]
    assert const_layout_costs
    assert all(c == (0.0, 0.0, 0.0, 0.0, 0.0) for c in const_layout_costs)
