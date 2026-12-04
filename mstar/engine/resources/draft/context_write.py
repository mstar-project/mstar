"""A drafter's context write: K/V a stack writes into the pool without attending with them."""
from __future__ import annotations

import torch

from mstar.engine.resources.convenience import AttentionCallable


@torch.compiler.disable
def norm_rope_write(
    attend: AttentionCallable, k: torch.Tensor, v: torch.Tensor, k_norm: torch.nn.Module, pos_ids: torch.Tensor,
    rope_theta: float,
) -> None:
    """``AttentionCallable.norm_rope_attend``'s write without the attention, through the same helper
    (`AttentionCallable.norm_rope_kv`) over no query heads: k's per-head RMSNorm and RoPE and the KV write in one
    launch, or, through the attention's exchange, k normed and rotated in place and written through it."""
    no_q = k.new_empty(k.shape[0], 0, k.shape[2])
    if not attend.norm_rope_kv(no_q, k, v, k_norm, k_norm, pos_ids, rope_theta):
        attend.write(k, v)
