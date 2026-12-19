"""The Qwen3-ViT blocks and Omni's mergers sharded over two gloo ranks match them unsharded.

CPU, a tiny Qwen3-Omni tower with random weights: each rank loads the same
checkpoint into a tower built with the TP group, runs the block loop and the
mergers, and must reproduce the unsharded tower's outputs. Attention is a
stand-in that attends over all patches, per head, as the ragged kernel does
for one segment.
"""
from __future__ import annotations

import os
from datetime import timedelta

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.qwen3_vit import VisionAttention, VisionMLP
from mstar.model.loader import load_hf_weights
from mstar.model.qwen3_omni.components.vision import Qwen3OmniVisionTower
from mstar.model.qwen3_omni.config import VISION_ATTN, VISION_TOKENS, VisionEncoderConfig
from mstar.model.utils import check_loaded

VISION = dict(
    depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4,
    temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=24,
    num_position_embeddings=16, deepstack_visual_indexes=[0, 2],
)
PATCHES = 16


class WholeSequenceAttention:
    def run(self, q, k, v, label=None):
        out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return out.transpose(0, 1)


def _tower(comm_group: CommGroup | None) -> Qwen3OmniVisionTower:
    tower = Qwen3OmniVisionTower(
        VisionEncoderConfig.from_dict(VISION), attn_key=VISION_ATTN, array=VISION_TOKENS, comm_group=comm_group,
    )
    for block in tower.blocks:
        block.attn.ragged_attn = WholeSequenceAttention()
    return tower.eval()


def _checkpoint() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    tower = _tower(None)
    return {name: torch.randn_like(p) * 0.1 for name, p in tower.named_parameters()}


def _run(tower: Qwen3OmniVisionTower) -> list[torch.Tensor]:
    torch.manual_seed(1)
    hidden = torch.randn(PATCHES, VISION["hidden_size"])
    head_dim = VISION["hidden_size"] // VISION["num_heads"]
    cos, sin = torch.randn(PATCHES, head_dim), torch.randn(PATCHES, head_dim)
    with torch.no_grad():
        merged, deepstack = tower.merge(*tower.encode(hidden, cos, sin))
    return [merged, *deepstack]


def _rank(rank: int, store: str, out_dir: str):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    group = CommGroup(my_global_rank=rank, my_group_rank=rank, group_members=[0, 1])
    group.device_group = group.cpu_group = dist.group.WORLD
    group.initialized = True
    group.init_all_reduce()
    checkpoint = _checkpoint()
    tower = _tower(group)
    check_loaded(tower, load_hf_weights(tower, checkpoint.items()), "sharded tower")
    result = {
        "outputs": _run(tower),
        "heads": [block.attn.num_heads for block in tower.blocks],
        "block_numel": sum(p.numel() for p in tower.blocks.parameters()),
        "merger_numel": sum(p.numel() for p in tower.merger.parameters()),
    }
    torch.save(result, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


def test_two_ranks_reproduce_the_unsharded_tower(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_rank, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=2, join=True)
    torch.set_num_threads(1)
    whole = _tower(None)
    check_loaded(whole, load_hf_weights(whole, _checkpoint().items()), "tower")
    want = _run(whole)
    whole_block_numel = sum(p.numel() for p in whole.blocks.parameters())
    whole_merger_numel = sum(p.numel() for p in whole.merger.parameters())
    for r in range(2):
        got = torch.load(tmp_path / f"rank{r}.pt")
        assert got["heads"] == [VISION["num_heads"] // 2] * VISION["depth"]
        # the linears halve; norms and the row-parallel biases (kept whole, added once) don't
        assert got["block_numel"] < whole_block_numel * 0.6
        assert got["merger_numel"] < whole_merger_numel * 0.6
        for g, w in zip(got["outputs"], want, strict=True):
            torch.testing.assert_close(g, w, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("comm_group", [None, CommGroup(0, 0, [0])], ids=["no_group", "one_rank"])
def test_without_tp_the_blocks_build_todays_layers(comm_group):
    """Qwen3.5, Muse and glm5_next build the same modules (and LoRA targets) as before."""
    config = VisionEncoderConfig.from_dict(VISION)
    attn = VisionAttention(config, VISION_ATTN, comm_group=comm_group)
    mlp = VisionMLP(config, comm_group)
    assert type(attn.qkv) is FusedColumnLinear and type(attn.proj) is nn.Linear
    assert type(mlp.linear_fc1) is nn.Linear and type(mlp.linear_fc2) is nn.Linear
    assert attn.num_heads == VISION["num_heads"]
