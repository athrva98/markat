from __future__ import annotations

import torch
import torch.nn as nn
import torch.fx as fx

from markat.egraph.choice_partitioner import (
    _MAX_UNCLAIMED_SCOPE_SIZE,
    partition_choice_sites,
)


class _SmallStageCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.s0 = nn.Sequential(
            *[
                nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
                for _ in range(15)
            ]
        )
        self.s1 = nn.Sequential(
            *[
                nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
                for _ in range(14)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.s1(self.s0(x))


def test_large_multi_block_stages_do_not_collapse_into_single_sites() -> None:
    model = _SmallStageCNN().eval()
    gm = fx.symbolic_trace(model)
    # Attach nn_module_stack simulating two 30-node stages (s0, s1)
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        stage = "s0" if str(node.target).startswith("s0") else "s1"
        node.meta["nn_module_stack"] = {stage: (stage, nn.Sequential)}

    sites = partition_choice_sites(gm)
    # Without the cap, both 30-node stages collapse into only 2 sites.
    assert _MAX_UNCLAIMED_SCOPE_SIZE == 24
    assert len(sites) >= 10
    assert all(len(s.nodes) <= _MAX_UNCLAIMED_SCOPE_SIZE for s in sites)


def test_small_module_scopes_still_group_together() -> None:
    model = nn.Sequential(
        nn.Conv2d(8, 8, 1),
        nn.ReLU(),
        nn.Conv2d(8, 8, 1),
        nn.ReLU(),
    ).eval()
    gm = fx.symbolic_trace(model)
    compute = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output", "get_attr")]
    for idx, node in enumerate(compute):
        scope = "b0" if idx < 2 else "b1"
        node.meta["nn_module_stack"] = {scope: (scope, nn.Module)}

    sites = partition_choice_sites(gm)
    assert len(sites) == 2
