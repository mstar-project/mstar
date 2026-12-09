"""A TP rank's K/V projections load exactly the KV heads `kv_heads_of_rank` gives that rank.

The K/V weight loaders and LoRA's `slice_rows` take a rank's KV heads from `kv_heads_of_rank`, and so do the fp8
scales the next PR adds. A loader that took other heads would pair each head's K and V with another head's scales.
With fewer ranks than KV heads, each rank loads a block of heads. With more, a block of consecutive ranks loads one
head.
"""

from functools import partial

import pytest
import torch

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import kv_heads_of_rank
from mstar.model.components.distributed.linear import KVColumnParallelLinear, QKVParallelLinear

KV_HEADS, Q_HEADS, HEAD_DIM, V_HEAD_DIM, HIDDEN = 4, 8, 2, 3, 4
HELD = {2: [[0, 1], [2, 3]], 4: [[0], [1], [2], [3]], 8: [[0], [0], [1], [1], [2], [2], [3], [3]]}


def _group(tp: int, rank: int) -> CommGroup:
    return CommGroup(my_global_rank=rank, my_group_rank=rank, group_members=list(range(tp)))


def _labeled(head_dim: int) -> torch.Tensor:
    """A checkpoint weight whose every row holds the index of its KV head."""
    return torch.arange(KV_HEADS).repeat_interleave(head_dim)[:, None].expand(-1, HIDDEN).float()


def _heads(rows: torch.Tensor, head_dim: int) -> list[int]:
    return rows[::head_dim, 0].long().tolist()


def _fused_qkv(group: CommGroup, shard: str) -> list[int]:
    qkv = QKVParallelLinear(
        comm_group=group, hidden_size=HIDDEN, head_size=HEAD_DIM, total_num_heads=Q_HEADS,
        total_num_kv_heads=KV_HEADS, bias=False, v_head_size=V_HEAD_DIM,
    )
    dim = HEAD_DIM if shard == "k" else V_HEAD_DIM
    qkv.weight_loader(qkv.weight, _labeled(dim), shard)
    start = qkv.num_heads * HEAD_DIM + (0 if shard == "k" else qkv.num_kv_heads * HEAD_DIM)
    return _heads(qkv.weight[start:start + qkv.num_kv_heads * dim], dim)


def _kv_column(group: CommGroup) -> list[int]:
    proj = KVColumnParallelLinear(comm_group=group, input_size=HIDDEN, head_size=HEAD_DIM, total_num_kv_heads=KV_HEADS)
    proj.weight_loader(proj.weight, _labeled(HEAD_DIM))
    return _heads(proj.weight, HEAD_DIM)


@pytest.mark.parametrize("load", [partial(_fused_qkv, shard="k"), partial(_fused_qkv, shard="v"), _kv_column],
                         ids=["qkv_k", "qkv_v", "kv_column"])
@pytest.mark.parametrize("tp", [2, 4, 8], ids=lambda tp: f"tp{tp}")
def test_each_rank_of_a_kv_projection_loads_the_heads_kv_heads_of_rank_gives(load, tp):
    for rank, held in enumerate(HELD[tp]):
        given = list(kv_heads_of_rank(KV_HEADS, tp, rank))
        assert given == held, f"kv_heads_of_rank gives rank {rank} of {tp} KV heads {given}, not {held}"
        loaded = load(_group(tp, rank))
        assert loaded == held, f"rank {rank} of {tp} loaded KV heads {loaded}, not {held}"
