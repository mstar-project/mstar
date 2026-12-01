"""Absorbed MLA over each row's picked latents (Triton): flash decoding split over the picks, with an optional
value-less logit per head (a sink) in the softmax.

Row t's query, ``q_nope (T, H, rank)`` and ``q_pe (T, H, rope)``, attends the latents ``kv[slots[t, k]]`` of the
flat pool layer ``kv (slots, rank + rope)`` whose slot is not negative, scored ``(q_nope . c + q_pe . r) * scale``
and averaging ``c``, the first ``rank`` channels. A row whose picks are all dead gets zeros. Stage one runs a split
of each row's picks per program, a block of heads at once, and keeps its running max, sum and unnormalized output;
stage two merges the splits with the sink. Scores and sums are fp32, the products bf16 on the tensor cores.

`sparse_mla_paged` takes the picks as positions instead and finds their slots itself, from each row's page table:
the picks a selection names, or a window of the positions up to the row's own, so a decode's addressing is in the
two launches too.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

# picks per inner step, heads per program
_BLOCK_N = 32
_BLOCK_H = 16


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


# how a program finds its picks' slots: given in `slots`, from positions a selection names, or a window's positions
_SLOTS, _PICKS, _WINDOW = tl.constexpr(0), tl.constexpr(1), tl.constexpr(2)


@triton.jit
def _split_kernel(
    qn_ptr, qp_ptr, kv_ptr, slots_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, part_o_ptr, part_ml_ptr,
    H, K, per_split, sm_scale,
    s_qn_t, s_qn_h, s_qp_t, s_qp_h, s_kv, s_sl_t, s_po_t, s_po_h, s_po_s, s_ml_t, s_ml_h, s_ml_s,
    RANK: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, MODE: tl.constexpr,
    PAGE: tl.constexpr,
):
    # 64-bit row offsets: a long prefill's rows x heads x rank passes 2**31
    t = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1) * BLOCK_H
    split = tl.program_id(2)
    heads = h0 + tl.arange(0, BLOCK_H)
    live_h = heads < H
    d = tl.arange(0, RANK)
    r = tl.arange(0, ROPE)
    q_nope = tl.load(qn_ptr + t * s_qn_t + heads[:, None] * s_qn_h + d[None, :], mask=live_h[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * s_qp_t + heads[:, None] * s_qp_h + r[None, :], mask=live_h[:, None], other=0.0)
    m = tl.full([BLOCK_H], -1.0e30, dtype=tl.float32)
    s = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, RANK], dtype=tl.float32)
    start = split * per_split
    stop = tl.minimum(start + per_split, K)
    if MODE != _SLOTS:
        # the row's position, where its page table starts, and the slot its request's first token takes in it
        pos = tl.load(pos_ptr + t).to(tl.int64)
        table = tl.load(table_ptr + t).to(tl.int64)
        first = tl.load(first_ptr + t).to(tl.int64)
    for n0 in range(start, stop, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        if MODE == _SLOTS:
            slot = tl.load(slots_ptr + t * s_sl_t + n, mask=n < stop, other=-1).to(tl.int64)
            live = slot >= 0
        else:
            if MODE == _PICKS:
                pick = tl.load(slots_ptr + t * s_sl_t + n, mask=n < stop, other=-1).to(tl.int64)
            else:
                pick = pos - K + 1 + n
            # a pick past the row's own position is dead, as one before position 0 is
            live = (n < stop) & (pick >= 0) & (pick <= pos)
            at = tl.where(live, pick, 0) + first
            page = tl.load(pages_ptr + table + at // PAGE, mask=live, other=0).to(tl.int64)
            slot = page * PAGE + at % PAGE
        row = tl.where(live, slot, 0) * s_kv
        c = tl.load(kv_ptr + row[:, None] + d[None, :], mask=live[:, None], other=0.0)
        rp = tl.load(kv_ptr + row[:, None] + RANK + r[None, :], mask=live[:, None], other=0.0)
        qk = tl.dot(q_nope, tl.trans(c)) + tl.dot(q_pe, tl.trans(rp))
        qk = tl.where(live[None, :], qk * sm_scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(qk, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(qk - m_new[:, None])
        s = s * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(c.dtype), c)
        m = m_new
    tl.store(part_o_ptr + t * s_po_t + heads[:, None] * s_po_h + split * s_po_s + d[None, :], acc,
             mask=live_h[:, None])
    base = part_ml_ptr + t * s_ml_t + heads * s_ml_h + split * s_ml_s
    tl.store(base, m, mask=live_h)
    tl.store(base + 1, s, mask=live_h)


@triton.jit
def _merge_kernel(
    part_o_ptr, part_ml_ptr, sinks_ptr, out_ptr, SPLITS,
    s_po_t, s_po_h, s_po_s, s_ml_t, s_ml_h, s_ml_s, s_o_t, s_o_h,
    RANK: tl.constexpr, HAS_SINKS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    d = tl.arange(0, RANK)
    big = tl.full([1], -1.0e30, dtype=tl.float32)
    for i in range(0, SPLITS):
        big = tl.maximum(big, tl.load(part_ml_ptr + t * s_ml_t + h * s_ml_h + i * s_ml_s))
    # no sink is a logit that weighs nothing
    sink = tl.full([1], -1.0e30, dtype=tl.float32)
    if HAS_SINKS:
        sink = tl.load(sinks_ptr + h + tl.zeros([1], dtype=tl.int32)).to(tl.float32)
    big = tl.maximum(big, sink)
    total = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([RANK], dtype=tl.float32)
    for i in range(0, SPLITS):
        at = part_ml_ptr + t * s_ml_t + h * s_ml_h + i * s_ml_s
        w = tl.exp(tl.load(at) - big)
        total += tl.load(at + 1) * w
        acc += tl.load(part_o_ptr + t * s_po_t + h * s_po_h + i * s_po_s + d) * w
    if HAS_SINKS:
        total += tl.exp(sink - big)
    out = tl.where(total > 0, acc / tl.maximum(total, 1.0e-30), 0.0)
    tl.store(out_ptr + t * s_o_t + h * s_o_h + d, out.to(out_ptr.dtype.element_ty))


def _unit_last(x: torch.Tensor) -> torch.Tensor:
    """``x`` with unit stride in its last dim, the kernels' one assumption about the query's layout."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _launch(q_nope, q_pe, kv, K, mode, slots, paging, sm_scale, sinks, splits, out) -> torch.Tensor:
    T, H, rank = q_nope.shape
    rope = q_pe.shape[-1]
    if out is None:
        out = torch.empty(T, H, rank, dtype=q_nope.dtype, device=q_nope.device)
    if T == 0:
        return out
    if K == 0:
        return out.zero_()
    head_blocks = triton.cdiv(H, _BLOCK_H)
    if splits is None:
        # enough programs to fill the GPU at a few rows, each over at least two inner steps
        splits = max(1, min(triton.cdiv(K, 2 * _BLOCK_N), triton.cdiv(2 * _sms(q_nope.device), T * head_blocks)))
    per_split = triton.cdiv(triton.cdiv(K, splits), _BLOCK_N) * _BLOCK_N
    splits = triton.cdiv(K, per_split)
    part_o = torch.empty(T, H, splits, rank, dtype=torch.float32, device=q_nope.device)
    part_ml = torch.empty(T, H, splits, 2, dtype=torch.float32, device=q_nope.device)
    q_nope, q_pe = _unit_last(q_nope), _unit_last(q_pe)
    if slots is not None:
        slots = _unit_last(slots)
    pages, table, first, pos, page = paging if paging is not None else (part_ml, part_ml, part_ml, part_ml, 1)
    _split_kernel[(T, head_blocks, splits)](
        q_nope, q_pe, kv, slots if slots is not None else part_ml, pages, table, first, pos, part_o, part_ml,
        H, K, per_split, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_pe.stride(0), q_pe.stride(1), kv.stride(0),
        slots.stride(0) if slots is not None else 0,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_ml.stride(0), part_ml.stride(1),
        part_ml.stride(2),
        RANK=rank, ROPE=rope, BLOCK_H=_BLOCK_H, BLOCK_N=_BLOCK_N, MODE=mode, PAGE=page, num_warps=8, num_stages=2,
    )
    _merge_kernel[(T, H)](
        part_o, part_ml, sinks if sinks is not None else part_ml, out, splits,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_ml.stride(0), part_ml.stride(1),
        part_ml.stride(2), out.stride(0), out.stride(1),
        RANK=rank, HAS_SINKS=sinks is not None, num_warps=4,
    )
    return out


def sparse_mla(
    q_nope: torch.Tensor, q_pe: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, sm_scale: float,
    sinks: torch.Tensor | None = None, splits: int | None = None,
) -> torch.Tensor:
    """``(T, H, rank)``: each row's absorbed MLA over ``kv[slots[t]]`` (``slots (T, K)``, negative for none), with a
    sink per head when ``sinks (H,)`` is given."""
    return _launch(q_nope, q_pe, kv, slots.shape[1], _SLOTS.value, slots, None, sm_scale, sinks, splits, None)


def sparse_mla_paged(
    q_nope: torch.Tensor, q_pe: torch.Tensor, kv: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
    row_first: torch.Tensor, row_position: torch.Tensor, page_size: int, sm_scale: float, *,
    picks: torch.Tensor | None = None, window: int = 0, sinks: torch.Tensor | None = None,
    splits: int | None = None, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`sparse_mla` over positions: row t's ``picks[t] (T, K)`` (negative for none), or with ``window`` its last
    ``window`` positions, each at slot ``pages[row_table[t] + a // page_size] * page_size + a % page_size`` of the
    flat ``kv`` for ``a = pick + row_first[t]``. A pick past ``row_position[t]`` or before 0 is dead. Writes ``out``
    when given (any strides, unit in the last dim)."""
    if (picks is None) == (window <= 0):
        raise ValueError("sparse_mla_paged takes picks or a window, one of them")
    K = window if picks is None else picks.shape[1]
    paging = (pages, row_table, row_first, row_position, page_size)
    mode = _WINDOW if picks is None else _PICKS
    return _launch(q_nope, q_pe, kv, K, mode.value, picks, paging, sm_scale, sinks, splits, out)


# a prefill window tile: rows (consecutive positions of one request) x heads per program, keys per inner step, and
# the launch's stages and warps. On an H200 at 8000 rows (64 / 32 heads) 3.7 / 1.9 ms against the split kernel's
# 11.3 / 5.7; 4x16 rows by heads with 64 keys a step was the fastest of 1x16, 2x16, 4x16 (32 or 64 keys), 8x8 and
# 16x4. On a B300 (Triton 3.7) a tile of 64 queries (4x16) faults with a misaligned address at every key block and
# stage count tried, and 2x16 with 32 keys is the fastest that runs: 8000 rows at 32 heads 2.1 ms against 4.8. Every
# GPU but Hopper takes the small tile: sm80-class shared memory (<= 164 KB) holds no two stages of 64 keys beside a
# 64-query tile's queries
_TILE_HEADS = 16
_TILE_SHAPES = {"sm90": (4, 64, 2, 8), "other": (2, 32, 2, 4)}


@functools.cache
def _tile_shape(device: torch.device) -> tuple[int, int, int, int]:
    """(rows, keys a step, stages, warps) of the window tile on ``device``'s GPU."""
    return _TILE_SHAPES["sm90" if torch.cuda.get_device_capability(device)[0] == 9 else "other"]


def tile_rows(device: torch.device) -> int:
    """The rows of a window tile on ``device``'s GPU, which `window_tile_bounds` cuts spans by."""
    return _tile_shape(torch.device(device))[0]


def window_tile_bounds(q_starts, q_lens, rows: int):
    """Each span of consecutive rows (a request's rows of the step, at consecutive positions; numpy int64 arrays of
    its first row and its rows) cut into tiles of up to ``rows`` rows: the tiles' first rows and row counts (int64)."""
    import numpy as np

    q_starts, q_lens = np.asarray(q_starts, dtype=np.int64), np.asarray(q_lens, dtype=np.int64)
    n_tiles = -(-q_lens // rows)
    span = np.repeat(np.arange(len(q_lens)), n_tiles)
    within = (np.arange(int(n_tiles.sum()), dtype=np.int64) - np.repeat(np.cumsum(n_tiles) - n_tiles, n_tiles)) * rows
    return q_starts[span] + within, np.minimum(q_lens[span] - within, rows)


@triton.jit
def _window_tile_kernel(
    qn_ptr, qp_ptr, kv_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, tile_row_ptr, tile_n_ptr, sinks_ptr, out_ptr,
    H, W, sm_scale, s_qn_t, s_qn_h, s_qp_t, s_qp_h, s_kv, s_o_t, s_o_h,
    RANK: tl.constexpr, ROPE: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr, BLOCK_N: tl.constexpr,
    PAGE: tl.constexpr, HAS_SINKS: tl.constexpr,
):
    """One tile of up to BT rows at consecutive positions of one request, BH heads: flash attention over the keys
    the tile's windows reach, each read once for all its rows (the split kernel reads a row's window per row)."""
    tile = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    r0 = tl.load(tile_row_ptr + tile).to(tl.int64)
    nrows = tl.load(tile_n_ptr + tile)
    m = tl.arange(0, BT * BH)
    i = m // BH
    head = h0 + m % BH
    live_m = (i < nrows) & (head < H)
    row = r0 + i
    d = tl.arange(0, RANK)
    r = tl.arange(0, ROPE)
    q_nope = tl.load(qn_ptr + row[:, None] * s_qn_t + head[:, None] * s_qn_h + d[None, :], mask=live_m[:, None],
                     other=0.0)
    q_pe = tl.load(qp_ptr + row[:, None] * s_qp_t + head[:, None] * s_qp_h + r[None, :], mask=live_m[:, None],
                   other=0.0)
    # each query's position; the tile's rows share their request's table and first slot
    p_row = tl.load(pos_ptr + row, mask=live_m, other=0).to(tl.int64)
    table = tl.load(table_ptr + r0).to(tl.int64)
    first = tl.load(first_ptr + r0).to(tl.int64)
    pos0 = tl.load(pos_ptr + r0).to(tl.int64)
    lo = tl.maximum(pos0 - W + 1, 0)
    hi = pos0 + nrows - 1
    m_i = tl.full([BT * BH], -1.0e30, dtype=tl.float32)
    s_i = tl.zeros([BT * BH], dtype=tl.float32)
    acc = tl.zeros([BT * BH, RANK], dtype=tl.float32)
    for n0 in range(lo - lo % BLOCK_N, hi + 1, BLOCK_N):
        k = n0 + tl.arange(0, BLOCK_N)
        k_live = (k >= lo) & (k <= hi)
        at = tl.where(k_live, k, 0) + first
        page = tl.load(pages_ptr + table + at // PAGE, mask=k_live, other=0).to(tl.int64)
        slot = tl.where(k_live, page * PAGE + at % PAGE, 0) * s_kv
        c = tl.load(kv_ptr + slot[:, None] + d[None, :], mask=k_live[:, None], other=0.0)
        rp = tl.load(kv_ptr + slot[:, None] + RANK + r[None, :], mask=k_live[:, None], other=0.0)
        qk = tl.dot(q_nope, tl.trans(c)) + tl.dot(q_pe, tl.trans(rp))
        live = k_live[None, :] & (k[None, :] <= p_row[:, None]) & (k[None, :] > p_row[:, None] - W)
        qk = tl.where(live, qk * sm_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        s_i = s_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(c.dtype), c)
        m_i = m_new
    if HAS_SINKS:
        # the sink, a value-less logit per head, in the softmax's denominator
        sink = tl.load(sinks_ptr + head, mask=live_m, other=-1.0e30).to(tl.float32)
        big = tl.maximum(m_i, sink)
        acc = acc * tl.exp(m_i - big)[:, None]
        s_i = s_i * tl.exp(m_i - big) + tl.exp(sink - big)
    o = tl.where(s_i[:, None] > 0, acc / tl.maximum(s_i, 1.0e-30)[:, None], 0.0)
    tl.store(out_ptr + row[:, None] * s_o_t + head[:, None] * s_o_h + d[None, :], o.to(out_ptr.dtype.element_ty),
             mask=live_m[:, None])


def window_tiles(q_starts: list[int], q_lens: list[int], device: torch.device,
                 rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The tiles of `window_mla_tiles` for spans of consecutive rows (`window_tile_bounds`, by default the device's
    tile rows), on the device: ``(first rows, row counts, rows)``. A plan stages its own with its tables."""
    import numpy as np

    rows = rows or tile_rows(device)
    starts, lens = window_tile_bounds(q_starts, q_lens, rows)
    both = torch.from_numpy(np.concatenate([starts, lens])).to(device)
    return both[:len(starts)], both[len(starts):], rows


def window_mla_tiles(
    q_nope: torch.Tensor, q_pe: torch.Tensor, kv: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
    row_first: torch.Tensor, row_position: torch.Tensor, page_size: int, sm_scale: float, window: int,
    tiles: tuple[torch.Tensor, torch.Tensor, int], *, sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`sparse_mla_paged` with ``window``, for a prefill: ``tiles`` (`window_tiles`: first rows, row counts and the
    rows they were cut by) cover every row with tiles at consecutive positions of one request, and a tile reads the
    keys its rows' windows reach once for all of them. Writes ``out`` when given (any strides, unit in the last
    dim)."""
    T, H, rank = q_nope.shape
    if out is None:
        out = torch.empty(T, H, rank, dtype=q_nope.dtype, device=q_nope.device)
    tile_row, tile_n, rows = tiles
    if T == 0 or tile_row.numel() == 0:
        return out
    q_nope, q_pe = _unit_last(q_nope), _unit_last(q_pe)
    _, block_n, stages, warps = _tile_shape(q_nope.device)
    _window_tile_kernel[(tile_row.numel(), triton.cdiv(H, _TILE_HEADS))](
        q_nope, q_pe, kv, pages, row_table, row_first, row_position, tile_row, tile_n,
        sinks if sinks is not None else row_position, out, H, window, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_pe.stride(0), q_pe.stride(1), kv.stride(0), out.stride(0),
        out.stride(1), RANK=rank, ROPE=q_pe.shape[-1], BT=rows, BH=_TILE_HEADS, BLOCK_N=block_n,
        PAGE=page_size, HAS_SINKS=sinks is not None, num_warps=warps, num_stages=stages,
    )
    return out
