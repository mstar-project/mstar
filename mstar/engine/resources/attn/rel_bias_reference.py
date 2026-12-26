"""The rel_bias backend's math in torch (`rel_bias`): the layout of the sheared bias a read passes, and the attention
itself, for references and tests.

Each query token ``t`` and head ``h`` scores the key at distance ``d`` (the query's position minus the key's, among
its row's keys) as ``q . k * scale + bias[t, h, d]`` for ``0 <= d < E``, and as ``q . k * scale`` past ``E``: the
bias adds after the scale. A read passes the bias sheared as tml-fa4 reads it, ``bias_logits`` ``[tokens + 128,
heads, E + 256]``: distance ``d`` of token ``t`` at column ``bias_columns(t) - d``, which every kernel of the backend
reads. With sinks, one more logit ``sinks[t, h]`` joins the softmax and weighs no value; with a gate, the output is
``out * sigmoid(gate)``. A window ``W`` above 0 sees the keys at distances ``[0, W)``, and 0 sees every earlier key.
"""

from __future__ import annotations

import torch

# tml-fa4's query and key tile, which the sheared bias is laid out for
FA4_TILE = 128


def bias_columns(cu_seqlens_q: torch.Tensor, seqused_k: torch.Tensor, extent: int) -> torch.Tensor:
    """The column of distance 0 in each token's row of a sheared bias, (tokens,) int64: as tml-fa4's ``ShearingBias``
    lays a row out for its 128-token query tiles, column ``c`` holding the key ``c + 128 * (n_block_max - 10)`` of the
    token's tile (vLLM 01aeb8a ops/norm.py ``qr_clip_rel_tokens``). Distance ``d`` sits at this column minus ``d``.
    The rows' token counts and key counts as the read's kernel sees them (`read_rows`)."""
    q_lens = cu_seqlens_q.diff().long()
    row = torch.repeat_interleave(torch.arange(q_lens.shape[0], device=q_lens.device), q_lens)
    q_idx = torch.arange(row.shape[0], device=row.device) - cu_seqlens_q[row].long()
    past = seqused_k.long()[row] - q_lens[row]
    tile_end = torch.minimum((q_idx // FA4_TILE + 1) * FA4_TILE, q_lens[row])
    return past + q_idx + extent + 2 * FA4_TILE - (past + tile_end + FA4_TILE - 1) // FA4_TILE * FA4_TILE


def shear_bias(
    bias: torch.Tensor, cu_seqlens_q: torch.Tensor, seqused_k: torch.Tensor, window: int = 0,
) -> torch.Tensor:
    """``bias`` [tokens, heads, E], each token's bias by distance, sheared into the read's ``bias_logits``
    [tokens + 128, heads, E + 256] (`bias_columns`): -inf right of the diagonal and, under a window, at distances from
    E on; zero elsewhere. For tests and references; a model writes the sheared form itself."""
    tokens, heads, extent = bias.shape
    diag = bias_columns(cu_seqlens_q, seqused_k, extent)
    dist = diag[:, None] - torch.arange(extent + 2 * FA4_TILE, device=bias.device)
    inside = (dist >= 0) & (dist < extent)
    taken = bias.gather(2, dist.clamp(0, extent - 1)[:, None, :].expand(-1, heads, -1))
    pad = torch.where((dist < 0) | ((dist >= extent) & bool(window)), float("-inf"), 0.0)
    out = bias.new_zeros(tokens + FA4_TILE, heads, extent + 2 * FA4_TILE)
    out[: diag.shape[0]] = torch.where(inside[:, None], taken.float(), pad[:, None]).to(bias.dtype)
    return out


def rel_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    *,
    scale: float,
    window: int = 0,
    bias_logits: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """The attention in fp32 torch, one row at a time, over a layer's keys and values ``[pages, page_size, kv_heads,
    head_dim]`` at any strides: ``block_table`` holds each row's pages from its first, under a window too, and
    ``seqused_k`` each row's key count, this step's tokens included."""
    out = torch.zeros_like(q, dtype=torch.float32)
    group = q.shape[1] // k_cache.shape[2]
    page = k_cache.shape[1]
    if bias_logits is not None:
        e = bias_logits.shape[2] - 2 * FA4_TILE
        diag = bias_columns(cu_seqlens_q, seqused_k, e)
    cu, lens = cu_seqlens_q.tolist(), seqused_k.tolist()
    for r in range(block_table.shape[0]):
        q0, q1, n = cu[r], cu[r + 1], lens[r]
        if q1 == q0:
            continue
        pages = block_table[r, : -(-n // page)].long()
        k = k_cache[pages].flatten(0, 1)[:n].float().repeat_interleave(group, dim=1)
        v = v_cache[pages].flatten(0, 1)[:n].float().repeat_interleave(group, dim=1)
        qr = q[q0:q1].float()
        s = torch.einsum("thd,khd->htk", qr, k) * scale
        q_pos = torch.arange(n - (q1 - q0), n, device=q.device)
        dist = q_pos[:, None] - torch.arange(n, device=q.device)[None, :]
        valid = dist >= 0
        if window:
            valid &= dist < window
        if bias_logits is not None:
            b = bias_logits[q0:q1].float().permute(1, 0, 2)  # h, t, columns
            idx = (diag[q0:q1, None] - dist.clamp(0, e - 1)).expand(b.shape[0], -1, -1)
            s = s + torch.where((dist >= 0) & (dist < e), b.gather(-1, idx), 0.0)
        s = s.masked_fill(~valid, float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks[q0:q1].float().T.unsqueeze(-1)], dim=-1)
            p = s.softmax(-1)[..., :-1]
        else:
            p = s.softmax(-1)
        out[q0:q1] = torch.einsum("htk,khd->thd", p, v)
    if gate is not None:
        out = out * torch.sigmoid(gate.float().reshape(out.shape))
    return out.to(q.dtype)
