"""Paged attention with a per-query distance bias and per-query sinks (Triton).

Each query token ``t`` and head ``h`` scores the key at distance ``d`` (the query's position
minus the key's, among its row's keys) as ``(q . k + bias[t, h, d]) * scale`` for ``0 <= d < E``,
and as ``q . k * scale`` past ``E``: the bias adds before the scale, as the bounded KV's does.
With sinks, one more logit ``sinks[t, h]`` joins the softmax and weighs no value. A window
``W`` above 0 sees the keys at distances ``[0, W)``, and 0 sees every earlier key.

The cache is one layer of a paged pool, ``[pages, page_size, kv_heads, head_dim]`` for keys
and the same for values, at any strides, so the pages of a pool group that keeps a window
read as any other. A row's keys are its block table's pages in order; positions count from
the first slot of its first page, which is all distances need.

A program owns ``BLOCK_Q`` query tokens of one row and one KV head, as ``BLOCK_Q * G_PAD``
rows: each token's ``G`` query heads of that KV head, padded to a power of two. Programs map
to rows the way a varlen grid does: row ``r``'s query blocks start at program
``cu_seqlens_q[r] // BLOCK_Q + r``, so the grid depends only on the token and row counts and
holds for every replay of a captured step.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _find_row(cu_seqlens_q, pid, num_rows, BLOCK_Q: tl.constexpr):
    """The row whose query blocks hold program ``pid``: the last ``r`` with
    ``cu_seqlens_q[r] // BLOCK_Q + r <= pid``."""
    lo = 0
    hi = num_rows
    while lo < hi:
        mid = (lo + hi) // 2
        start = tl.load(cu_seqlens_q + mid) // BLOCK_Q + mid
        if start <= pid:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@triton.jit
def _rel_paged_attention_kernel(
    Q, K, V, Out, Bias, Sinks, BlockTable, CuSeqlensQ, SequsedK,
    sm_scale, num_rows,
    s_qt, s_qh,
    s_kp, s_ks, s_kh,
    s_vp, s_vs, s_vh,
    s_ot, s_oh,
    s_bt, s_bh,
    s_st, s_sh,
    s_table,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, E: tl.constexpr, PAGE: tl.constexpr,
    WINDOW: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SINKS: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    hk = tl.program_id(1)
    r = _find_row(CuSeqlensQ, pid, num_rows, BLOCK_Q)
    q_start = tl.load(CuSeqlensQ + r)
    q_len = tl.load(CuSeqlensQ + r + 1) - q_start
    qblk = pid - (q_start // BLOCK_Q + r)
    if qblk * BLOCK_Q >= q_len:
        return
    kv_len = tl.load(SequsedK + r)

    offs_m = tl.arange(0, BLOCK_Q * G_PAD)
    offs_d = tl.arange(0, D)
    q_idx = qblk * BLOCK_Q + offs_m // G_PAD
    g = offs_m % G_PAD
    valid_m = (q_idx < q_len) & (g < G)
    token = (q_start + q_idx).to(tl.int64)
    hq = hk * G + g
    # a query's position among its row's keys: the step's tokens are the row's last
    q_pos = kv_len - q_len + q_idx

    q = tl.load(Q + token[:, None] * s_qt + hq[:, None] * s_qh + offs_d[None, :], mask=valid_m[:, None], other=0.0)

    first_pos = kv_len - q_len + qblk * BLOCK_Q
    last_pos = kv_len - q_len + tl.minimum(qblk * BLOCK_Q + BLOCK_Q, q_len) - 1
    k_end = last_pos + 1
    k_begin = 0
    if WINDOW > 0:
        k_begin = tl.maximum(first_pos - WINDOW + 1, 0)
    k_begin = (k_begin // BLOCK_N) * BLOCK_N

    m_i = tl.full([BLOCK_Q * G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q * G_PAD], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q * G_PAD, D], dtype=tl.float32)
    bias_rows = Bias + token[:, None] * s_bt + hq[:, None] * s_bh
    table = BlockTable + r.to(tl.int64) * s_table

    for start in range(k_begin, k_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        in_row = offs_n < k_end
        page = tl.load(table + offs_n // PAGE, mask=in_row, other=0).to(tl.int64)
        slot = offs_n % PAGE
        k = tl.load(K + page[:, None] * s_kp + slot[:, None] * s_ks + hk * s_kh + offs_d[None, :],
                    mask=in_row[:, None], other=0.0)
        v = tl.load(V + page[:, None] * s_vp + slot[:, None] * s_vs + hk * s_vh + offs_d[None, :],
                    mask=in_row[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k))
        dist = q_pos[:, None] - offs_n[None, :]
        valid = valid_m[:, None] & in_row[None, :] & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        if HAS_BIAS:
            biased = valid & (dist < E)
            s += tl.load(bias_rows + dist, mask=biased, other=0.0).to(tl.float32)
        s = tl.where(valid, s * sm_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # a row that has seen no key yet keeps a finite base, so exp(-inf - base) is 0, not NaN
        base = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - base[:, None])
        alpha = tl.exp(m_i - base)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if HAS_SINKS:
        sink = tl.load(Sinks + token * s_st + hq * s_sh, mask=valid_m, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m_i, sink)
        base = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - base)
        l_i = l_i * alpha + tl.exp(sink - base)
        acc = acc * alpha[:, None]

    l_i = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_i[:, None]
    tl.store(Out + token[:, None] * s_ot + hq[:, None] * s_oh + offs_d[None, :], out.to(Out.dtype.element_ty),
             mask=valid_m[:, None])


def rel_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    *,
    scale: float,
    window: int = 0,
    bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    single_query_rows: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention of ``q`` [tokens, q_heads, D] over a paged layer (see the module docstring).

    ``k_cache``/``v_cache``: [pages, page_size, kv_heads, D], any strides but a contiguous last
    axis. ``block_table`` [rows, width] int32, ``cu_seqlens_q`` [rows + 1] int32 and
    ``seqused_k`` [rows] int32, each row's key count including this step's tokens. ``bias``
    [tokens, q_heads, E], entry ``d`` added at distance ``d`` before the scale; ``sinks`` [tokens, q_heads].
    ``single_query_rows``: every row holds one query token, which picks the decode tiling; it
    is a property of the step, so a captured step passes the same value on every replay.
    The grid covers ``q``'s tokens, which may be more than ``cu_seqlens_q`` names (a bucket's
    padding); those programs return without writing.
    """
    tokens, q_heads, head_dim = q.shape
    kv_heads = k_cache.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"{q_heads} query heads is not a multiple of {kv_heads} KV heads")
    if head_dim not in (64, 128, 256) or k_cache.shape[-1] != head_dim:
        raise ValueError(f"head_dim {head_dim} (cache {k_cache.shape[-1]}): the kernel tiles 64, 128 or 256")
    for name, t in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache)):
        if t.stride(-1) != 1:
            raise ValueError(f"{name} needs a contiguous last axis")
    group = q_heads // kv_heads
    g_pad = triton.next_power_of_2(group)
    block_q = max(16 // g_pad, 1) if single_query_rows else max(64 // g_pad, 1)
    block_n = 64 if head_dim <= 128 else 32
    num_rows = block_table.shape[0]
    if out is None:
        out = torch.empty_like(q)
    if bias is not None:
        if bias.shape[:2] != (tokens, q_heads) or bias.stride(-1) != 1:
            raise ValueError(f"bias must be [tokens, q_heads, E] with a contiguous last axis, got {tuple(bias.shape)}")
        extent, s_bt, s_bh = bias.shape[2], bias.stride(0), bias.stride(1)
    else:
        extent, s_bt, s_bh = 1, 0, 0
    if sinks is not None:
        if sinks.shape != (tokens, q_heads):
            raise ValueError(f"sinks must be [tokens, q_heads], got {tuple(sinks.shape)}")
        s_st, s_sh = sinks.stride(0), sinks.stride(1)
    else:
        s_st, s_sh = 0, 0
    grid = (tokens // block_q + num_rows, kv_heads)
    _rel_paged_attention_kernel[grid](
        q, k_cache, v_cache, out, bias if bias is not None else q, sinks if sinks is not None else q,
        block_table, cu_seqlens_q, seqused_k,
        scale, num_rows,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        out.stride(0), out.stride(1),
        s_bt, s_bh,
        s_st, s_sh,
        block_table.stride(0),
        G=group, G_PAD=g_pad, D=head_dim, E=extent, PAGE=k_cache.shape[1],
        WINDOW=window, HAS_BIAS=bias is not None, HAS_SINKS=sinks is not None,
        BLOCK_Q=block_q, BLOCK_N=block_n,
        num_warps=4, num_stages=2,
    )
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
    bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """The kernel's math in fp32 torch, one row at a time, for tests."""
    out = torch.zeros_like(q, dtype=torch.float32)
    group = q.shape[1] // k_cache.shape[2]
    page = k_cache.shape[1]
    cu, lens = cu_seqlens_q.tolist(), seqused_k.tolist()
    for r in range(block_table.shape[0]):
        q0, q1, n = cu[r], cu[r + 1], lens[r]
        if q1 == q0:
            continue
        pages = block_table[r, : -(-n // page)].long()
        k = k_cache[pages].flatten(0, 1)[:n].float().repeat_interleave(group, dim=1)
        v = v_cache[pages].flatten(0, 1)[:n].float().repeat_interleave(group, dim=1)
        qr = q[q0:q1].float()
        s = torch.einsum("thd,khd->htk", qr, k)
        q_pos = torch.arange(n - (q1 - q0), n, device=q.device)
        dist = q_pos[:, None] - torch.arange(n, device=q.device)[None, :]
        valid = dist >= 0
        if window:
            valid &= dist < window
        if bias is not None:
            e = bias.shape[-1]
            b = bias[q0:q1].float().permute(1, 0, 2)  # h, t, e
            idx = dist.clamp(0, e - 1).expand(b.shape[0], -1, -1)
            s = s + torch.where((dist >= 0) & (dist < e), b.gather(-1, idx), 0.0)
        s = (s * scale).masked_fill(~valid, float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks[q0:q1].float().T.unsqueeze(-1)], dim=-1)
            p = s.softmax(-1)[..., :-1]
        else:
            p = s.softmax(-1)
        out[q0:q1] = torch.einsum("htk,khd->thd", p, v)
    return out.to(q.dtype)
