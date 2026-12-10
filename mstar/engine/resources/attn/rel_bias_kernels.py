"""Paged attention with a low-rank per-query distance bias and per-query sinks (Triton).

Each query token ``t`` and head ``h`` scores the key at distance ``d`` (the query's position
minus the key's, among its row's keys) as ``q . k * scale + bias_query[t, h] . bias_table[:, d]``
for ``0 <= d < E``, and as ``q . k * scale`` past ``E``: the bias adds after the scale. A caller
passes its two factors (``R`` values a query and head, an ``R x E`` table a layer); the launcher
multiplies them into a ``[tokens, heads, E]`` product for the call (384 MiB for an 8,192-token step
of 24 heads and E = 1024, freed after it) and the kernel reads it, since building the bias per key
block inside the kernel ran 2x slower. With sinks, one more logit ``sinks[t, h]`` joins the softmax
and weighs no value. A window ``W`` above 0 sees the keys at distances
``[0, W)``, and 0 sees every earlier key.

The cache is one layer of a paged pool, ``[pages, page_size, kv_heads, head_dim]`` for keys
and the same for values, at any strides, so the pages of a pool group that keeps a window
read as any other. A row's keys are its block table's pages in order, positions counting from
the first slot of its first page. Under a window a row's table starts at the page of its first
visible key, ``max(kv_len - q_len - W + 1, 0) // page`` (`window_first_page`), so it is as wide
as the window and the step, not the longest row.

A program owns ``BLOCK_Q`` query tokens of one row and one KV head, as ``BLOCK_Q * G_PAD``
rows: each token's ``G`` query heads of that KV head, padded to a power of two. Programs map
to rows the way a varlen grid does: row ``r``'s query blocks start at program
``cu_seqlens_q[r] // BLOCK_Q + r``, so the grid depends only on the token and row counts and
holds for every replay of a captured step.

A step of one query a row (decode) splits each row's keys over ``splits`` programs a KV head,
each writing its part's output and log-sum-exp, and a second kernel merges them (with the
sinks): one row's keys otherwise run on ``kv_heads`` programs, a few of the GPU's SMs.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

# the most parts a decode row's keys split into
MAX_SPLITS = 16


def window_first_page(kv_len, q_len, window: int, page: int):
    """The page of a row's block table that a windowed table starts at: that of the first key its
    first query sees. Works on ints, numpy arrays and tensors alike."""
    first = kv_len - q_len - window + 1
    return (first * (first > 0)) // page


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
    Q, K, V, Out, Lse, Bias, Sinks, BlockTable, CuSeqlensQ, SequsedK,
    sm_scale, num_rows,
    s_qt, s_qh,
    s_kp, s_ks, s_kh,
    s_vp, s_vs, s_vh,
    s_ot, s_oh, s_os,
    s_lt, s_lh, s_ls,
    s_bt, s_bh,
    s_st, s_sh,
    s_table,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, E: tl.constexpr, PAGE: tl.constexpr,
    WINDOW: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SINKS: tl.constexpr, SPLITS: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    hk = tl.program_id(1) // SPLITS
    split = tl.program_id(1) % SPLITS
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
    row_first = 0
    if WINDOW > 0:
        k_begin = tl.maximum(first_pos - WINDOW + 1, 0)
        # the table starts at the page of the row's first visible key (`window_first_page`)
        row_first = tl.maximum(kv_len - q_len - WINDOW + 1, 0) // PAGE
    k_begin = (k_begin // BLOCK_N) * BLOCK_N
    if SPLITS > 1:
        # this program's part of the key blocks
        per = tl.cdiv(tl.cdiv(k_end - k_begin, BLOCK_N), SPLITS)
        k_begin = k_begin + split * per * BLOCK_N
        k_end = tl.minimum(k_end, k_begin + per * BLOCK_N)

    m_i = tl.full([BLOCK_Q * G_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q * G_PAD], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q * G_PAD, D], dtype=tl.float32)
    table = BlockTable + r.to(tl.int64) * s_table
    bias_rows = Bias + token[:, None] * s_bt + hq[:, None] * s_bh

    for start in range(k_begin, k_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        entry = offs_n // PAGE - row_first
        in_row = (offs_n < k_end) & (entry >= 0)
        page = tl.load(table + entry, mask=in_row, other=0).to(tl.int64)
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
        # the bias adds after the scale: (q.k + bias / scale) * scale, the scale applied last; scaling the product
        # first, or skipping the read on blocks past E, ran the kernel 2.4-2.7x slower (an 8,192-token prompt, H100)
        if HAS_BIAS:
            s += tl.load(bias_rows + dist, mask=valid & (dist < E), other=0.0).to(tl.float32) * (1.0 / sm_scale)
        s = tl.where(valid, s * sm_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # a row that has seen no key yet keeps a finite base, so exp(-inf - base) is 0, not NaN
        base_m = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - base_m[:, None])
        alpha = tl.exp(m_i - base_m)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if SPLITS > 1:
        # this part's output and log-sum-exp; `_merge_parts_kernel` weighs the parts (and the sinks)
        lse = tl.where(l_i > 0.0, m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)), float("-inf"))
        out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        tl.store(Out + split * s_os + token[:, None] * s_ot + hq[:, None] * s_oh + offs_d[None, :], out,
                 mask=valid_m[:, None])
        tl.store(Lse + split * s_ls + token * s_lt + hq * s_lh, lse, mask=valid_m)
    else:
        if HAS_SINKS:
            sink = tl.load(Sinks + token * s_st + hq * s_sh, mask=valid_m, other=float("-inf")).to(tl.float32)
            m_new = tl.maximum(m_i, sink)
            base_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - base_m)
            l_i = l_i * alpha + tl.exp(sink - base_m)
            acc = acc * alpha[:, None]
        l_i = tl.where(l_i == 0.0, 1.0, l_i)
        out = acc / l_i[:, None]
        tl.store(Out + token[:, None] * s_ot + hq[:, None] * s_oh + offs_d[None, :], out.to(Out.dtype.element_ty),
                 mask=valid_m[:, None])


@triton.jit
def _merge_parts_kernel(
    Part, Lse, Sinks, Out, CuSeqlensQ, num_rows,
    s_ps, s_pt, s_ph,
    s_ls, s_lt, s_lh,
    s_st, s_sh,
    s_ot, s_oh,
    H: tl.constexpr, H_PAD: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, HAS_SINKS: tl.constexpr,
):
    """One token's heads: the parts weighed by their log-sum-exp, the sink joining the softmax. A token past the
    plan's (a bucket's padding) writes zeros."""
    t = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H_PAD)
    offs_d = tl.arange(0, D)
    valid_h = offs_h < H
    out_ptrs = Out + t * s_ot + offs_h[:, None] * s_oh + offs_d[None, :]
    if t >= tl.load(CuSeqlensQ + num_rows):
        tl.store(out_ptrs, tl.zeros([H_PAD, D], dtype=Out.dtype.element_ty), mask=valid_h[:, None])
        return
    m = tl.full([H_PAD], float("-inf"), dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        m = tl.maximum(m, tl.load(Lse + s * s_ls + t * s_lt + offs_h * s_lh, mask=valid_h, other=float("-inf")))
    if HAS_SINKS:
        sink = tl.load(Sinks + t * s_st + offs_h * s_sh, mask=valid_h, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, sink)
    base = tl.where(m == float("-inf"), 0.0, m)
    denom = tl.zeros([H_PAD], dtype=tl.float32)
    acc = tl.zeros([H_PAD, D], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        w = tl.exp(tl.load(Lse + s * s_ls + t * s_lt + offs_h * s_lh, mask=valid_h, other=float("-inf")) - base)
        part = tl.load(Part + s * s_ps + t * s_pt + offs_h[:, None] * s_ph + offs_d[None, :],
                       mask=valid_h[:, None], other=0.0)
        denom += w
        acc += w[:, None] * part
    if HAS_SINKS:
        denom += tl.exp(sink - base)
    out = acc / tl.where(denom == 0.0, 1.0, denom)[:, None]
    tl.store(out_ptrs, out.to(Out.dtype.element_ty), mask=valid_h[:, None])


@functools.lru_cache(maxsize=None)
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def decode_splits(num_rows: int, kv_heads: int, device: torch.device) -> int:
    """The parts a decode step splits each row's keys into: doubled while the programs fit one wave of the GPU's
    SMs, up to `MAX_SPLITS`. A function of the step's row count, so a captured step keeps its split."""
    if device.type != "cuda":
        return 1
    splits, programs = 1, max(num_rows * kv_heads, 1)
    while splits < MAX_SPLITS and programs * splits * 2 <= _sm_count(device):
        splits *= 2
    return splits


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
    bias_query: torch.Tensor | None = None,
    bias_table: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    single_query_rows: bool = False,
    splits: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention of ``q`` [tokens, q_heads, D] over a paged layer (see the module docstring).

    ``k_cache``/``v_cache``: [pages, page_size, kv_heads, D], any strides but a contiguous last
    axis. ``block_table`` [rows, width] int32, from each row's first page, or under a window from
    `window_first_page`; ``cu_seqlens_q`` [rows + 1] int32 and ``seqused_k`` [rows] int32, each
    row's key count including this step's tokens. ``bias_query`` [tokens, q_heads, R] and
    ``bias_table`` [R, E]: the key at distance ``d < E`` gains ``bias_query[t, h] . bias_table[:, d]``
    after the scale. ``sinks`` [tokens, q_heads].
    ``single_query_rows``: every row holds one query token, which picks the decode tiling and
    splits each row's keys (`decode_splits`, or ``splits``); it is a property of the step, so a
    captured step passes the same value on every replay. The grid covers ``q``'s tokens, which
    may be more than ``cu_seqlens_q`` names (a bucket's padding); those tokens' outputs are left
    unwritten, or zero when the step splits.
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
    if (bias_query is None) != (bias_table is None):
        raise ValueError("bias_query and bias_table go together")
    bias = None
    if bias_query is not None:
        rank, extent = bias_table.shape
        if bias_query.shape != (tokens, q_heads, rank):
            raise ValueError(f"bias_query must be [tokens, q_heads, {rank}], got {tuple(bias_query.shape)}")
        # the bias of every distance, one product: a Triton kernel that builds it per key block from the factors
        # ran 2x slower on a prompt (8,192 tokens, H100), the gather or sum it needs per score costing more than
        # this read
        bias = torch.matmul(bias_query, bias_table)
        extent, s_bt, s_bh = bias.shape[2], bias.stride(0), bias.stride(1)
    else:
        extent, s_bt, s_bh = 1, 0, 0
    if sinks is not None:
        if sinks.shape != (tokens, q_heads):
            raise ValueError(f"sinks must be [tokens, q_heads], got {tuple(sinks.shape)}")
        s_st, s_sh = sinks.stride(0), sinks.stride(1)
    else:
        s_st, s_sh = 0, 0
    if splits is None:
        splits = decode_splits(num_rows, kv_heads, q.device) if single_query_rows else 1
    if splits > 1:
        parts = torch.empty(splits, tokens, q_heads, head_dim, dtype=torch.float32, device=q.device)
        lse = torch.empty(splits, tokens, q_heads, dtype=torch.float32, device=q.device)
        dest = parts
        s_ot, s_oh, s_os = parts.stride(1), parts.stride(2), parts.stride(0)
        s_lt, s_lh, s_ls = lse.stride(1), lse.stride(2), lse.stride(0)
    else:
        dest, lse = out, q
        s_ot, s_oh, s_os = out.stride(0), out.stride(1), 0
        s_lt, s_lh, s_ls = 0, 0, 0
    grid = (tokens // block_q + num_rows, kv_heads * splits)
    _rel_paged_attention_kernel[grid](
        q, k_cache, v_cache, dest, lse, bias if bias is not None else q, sinks if sinks is not None else q,
        block_table, cu_seqlens_q, seqused_k,
        scale, num_rows,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        s_ot, s_oh, s_os,
        s_lt, s_lh, s_ls,
        s_bt, s_bh,
        s_st, s_sh,
        block_table.stride(0),
        G=group, G_PAD=g_pad, D=head_dim, E=extent, PAGE=k_cache.shape[1], WINDOW=window,
        HAS_BIAS=bias is not None, HAS_SINKS=sinks is not None, SPLITS=splits, BLOCK_Q=block_q, BLOCK_N=block_n,
        num_warps=4, num_stages=2,
    )
    if splits > 1:
        _merge_parts_kernel[(tokens,)](
            parts, lse, sinks if sinks is not None else q, out, cu_seqlens_q, num_rows,
            parts.stride(0), parts.stride(1), parts.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            s_st, s_sh,
            out.stride(0), out.stride(1),
            H=q_heads, H_PAD=triton.next_power_of_2(q_heads), D=head_dim, SPLITS=splits,
            HAS_SINKS=sinks is not None, num_warps=4,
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
    bias_query: torch.Tensor | None = None,
    bias_table: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """The kernel's math in fp32 torch, one row at a time, for tests. ``block_table`` holds each row's
    pages from its first, under a window too."""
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
        s = torch.einsum("thd,khd->htk", qr, k) * scale
        q_pos = torch.arange(n - (q1 - q0), n, device=q.device)
        dist = q_pos[:, None] - torch.arange(n, device=q.device)[None, :]
        valid = dist >= 0
        if window:
            valid &= dist < window
        if bias_query is not None:
            e = bias_table.shape[-1]
            b = (bias_query[q0:q1].float() @ bias_table.float()).permute(1, 0, 2)  # h, t, e
            idx = dist.clamp(0, e - 1).expand(b.shape[0], -1, -1)
            s = s + torch.where((dist >= 0) & (dist < e), b.gather(-1, idx), 0.0)
        s = s.masked_fill(~valid, float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks[q0:q1].float().T.unsqueeze(-1)], dim=-1)
            p = s.softmax(-1)[..., :-1]
        else:
            p = s.softmax(-1)
        out[q0:q1] = torch.einsum("htk,khd->thd", p, v)
    return out.to(q.dtype)
