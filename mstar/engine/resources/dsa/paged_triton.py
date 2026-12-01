"""Triton kernels for a decode's grouped `TopK` on the latent pool's pages (`PagedDSAManager`): each finds its rows'
slots from the staged page tables itself, so a step's addressing, scoring and picking take a few launches.

A row's position ``p`` sits at ``a = p + first`` slots into its page table: page ``pages[table + a // page]``, slot
``a % page``. A run of ``group`` positions starts at a multiple of ``group`` and stays in one page (pages hold whole
runs, and a request's first token starts a run), so its pooled key sits at slot ``(a % page) // group`` of the
pooled pages.

* `store_key_run`: each row's key at its slot, and the row's run as it stands, ``(T, group, D)``, its own key in
  place, for the model's pooling.
* `store_pooled`: each row's pooled run at its run's slot.
* `select_runs`: each row's scores of the complete runs before its own, ``sum_h w[h] relu(q[h] . key)`` in fp32,
  then in one program per row the best ``count // group - 1`` of them, ties to the earlier run as the stable sort
  takes them, as positions, the row's own run after them and -1s after that. A row with no more complete runs than
  that takes them all with no score computed.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# the most runs a row's selection holds in one block's registers
_ONE_BLOCK = 8192


@triton.jit
def _slot(pages_ptr, table, first, p, live, PAGE: tl.constexpr):
    """The flat slot (page * PAGE + slot) of a row's position ``p``, where ``live``."""
    at = tl.where(live, p, 0) + first
    page = tl.load(pages_ptr + table + at // PAGE, mask=live, other=0).to(tl.int64)
    return page * PAGE + at % PAGE


@triton.jit
def _store_key_run_kernel(
    keys_ptr, new_ptr, run_ptr, run_first_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, s_new,
    D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    table = tl.load(table_ptr + t).to(tl.int64)
    first = tl.load(first_ptr + t).to(tl.int64)
    d = tl.arange(0, D)
    key = tl.load(new_ptr + t * s_new + d).to(keys_ptr.dtype.element_ty)
    slot = _slot(pages_ptr, table, first, pos, pos >= 0, PAGE)
    tl.store(keys_ptr + slot * D + d, key)
    # the run's slots precede and follow this one in its page; this row's own key from the registers
    o = tl.arange(0, G)
    run_slots = slot - pos % G + o
    keys = tl.load(keys_ptr + run_slots[:, None] * D + d[None, :])
    keys = tl.where((o == pos % G)[:, None], key[None, :], keys)
    tl.store(run_ptr + t * G * D + o[:, None] * D + d[None, :], keys)
    tl.store(run_first_ptr + t, pos - pos % G)


@triton.jit
def _store_pooled_kernel(
    pooled_ptr, new_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, s_new,
    D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    table = tl.load(table_ptr + t).to(tl.int64)
    first = tl.load(first_ptr + t).to(tl.int64)
    d = tl.arange(0, D)
    slot = _slot(pages_ptr, table, first, pos - pos % G, pos >= 0, PAGE)
    tl.store(pooled_ptr + (slot // G) * D + d, tl.load(new_ptr + t * s_new + d).to(pooled_ptr.dtype.element_ty))


@triton.jit
def _run_scores_kernel(
    q_ptr, w_ptr, pooled_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, out_ptr,
    H, R, B, s_q_t, s_q_h, s_w_t, s_o_t,
    HP: tl.constexpr, D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, BLOCK_R: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    j0 = tl.program_id(1) * BLOCK_R
    pos = tl.load(pos_ptr + t).to(tl.int64)
    # the complete runs before the row's own that were asked for, which `_top_runs_kernel` reads only for a row of
    # more than B of them (its ``reach``): a block past them, or of a row of B or fewer, scores nothing
    n = tl.minimum(pos // G, R)
    if (j0 < n) & (n > B):
        j = j0 + tl.arange(0, BLOCK_R)
        table = tl.load(table_ptr + t).to(tl.int64)
        first = tl.load(first_ptr + t).to(tl.int64)
        live = j < n
        slot = _slot(pages_ptr, table, first, j * G, live, PAGE)
        d = tl.arange(0, D)
        keys = tl.load(pooled_ptr + (slot // G)[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        h = tl.arange(0, HP)
        q = tl.load(q_ptr + t * s_q_t + h[:, None] * s_q_h + d[None, :], mask=(h < H)[:, None], other=0.0)
        dots = tl.dot(q.to(tl.float32), tl.trans(keys.to(tl.float32)), input_precision="ieee")
        w = tl.load(w_ptr + t * s_w_t + h, mask=h < H, other=0.0).to(tl.float32)
        score = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + t * s_o_t + j, tl.where(live, score, float("-inf")), mask=j < R)


@triton.jit
def _nonnegative_zero(s):
    """-0.0 as +0.0, which the sort ties with it (a score is -0.0 or +0.0 by its sum's order)."""
    return tl.where(s == 0.0, 0.0, s)


@triton.jit
def _order_key(s):
    """fp32 scores as int64 keys in [0, 2**32) whose order is the scores' order."""
    i = s.to(tl.int32, bitcast=True)
    return (i ^ ((i >> 31) & 0x7FFFFFFF)).to(tl.int64) + 2147483648


@triton.jit
def _top_runs_kernel(
    scores_ptr, pos_ptr, out_ptr, R, B, s_s_t, s_o_t,
    COUNT: tl.constexpr, COUNTP: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr, ONE: tl.constexpr,
):
    """Row t's B best live runs (score above -inf), ties to the earlier run, as the stable descending sort picks
    them, written as positions in run order, then the row's own run up to its position, then -1s. A row of B or
    fewer complete runs before its own takes them all: each position up to its own, read from no score (none is
    written for it, `_run_scores_kernel`). A longer row searches (`_search_runs`)."""
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    reach = tl.minimum(pos // G, R).to(tl.int32)
    if reach <= B:
        c = tl.arange(0, COUNTP)
        tl.store(out_ptr + t * s_o_t + c, tl.where(c <= pos, c, -1).to(tl.int32), mask=c < COUNT)
    else:
        _search_runs(scores_ptr + t * s_s_t, out_ptr + t * s_o_t, pos, reach, B, COUNT, COUNTP, G, BLOCK, ONE)


@triton.jit
def _search_runs(row, out, pos, reach, B, COUNT: tl.constexpr, COUNTP: tl.constexpr, G: tl.constexpr,
                 BLOCK: tl.constexpr, ONE: tl.constexpr):
    """`_top_runs_kernel` for a row of more than B complete runs before its own, ``reach`` of them scored in ``row``:
    with more than B live, the B-th best key (a byte-wise radix select on a row that fits one block, a bit-wise
    binary search over passes on a longer one), then every run above it and the earliest of those equal to it; with B
    or fewer, every live run."""
    # below every live key: a row of B or fewer live runs keeps them all, with no search
    best = tl.full([], -1, tl.int64)
    if ONE:
        # the row in one block, kept in registers through the search
        j = tl.arange(0, BLOCK)
        s = _nonnegative_zero(tl.load(row + j, mask=j < reach, other=float("-inf")))
        live = s > float("-inf")
        key = _order_key(s)
        live_n = tl.sum(live.to(tl.int32), 0)
        target = tl.minimum(live_n, B)
        if live_n > B:
            # the target-th best key a byte at a time from the top: each pass counts the live keys that share the
            # bytes found so far by their next byte (the rest in bins past 255), and keeps the byte where the count
            # from the top reaches what is still needed
            best = tl.zeros([], tl.int64)
            need = target
            b = tl.arange(0, 512)
            for shift in tl.static_range(24, -8, -8):
                same = live & ((key >> (shift + 8)) == (best >> (shift + 8)))
                hist = tl.histogram(tl.where(same, (key >> shift) & 255, 256).to(tl.int32), 512)
                hist = tl.where(b < 256, hist, 0)
                from_top = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist
                d = tl.max(tl.where((from_top >= need) & (b < 256), b, -1), 0)
                need -= tl.sum(tl.where(b > d, hist, 0), 0)
                best = best | (d.to(tl.int64) << shift)
        above = tl.sum(((key > best) & live).to(tl.int32), 0)
    else:
        live_n = tl.zeros([], tl.int32)
        for c0 in range(0, reach, BLOCK):
            j = c0 + tl.arange(0, BLOCK)
            s = tl.load(row + j, mask=j < reach, other=float("-inf"))
            live_n += tl.sum((s > float("-inf")).to(tl.int32), 0)
        target = tl.minimum(live_n, B)
        if live_n > B:
            best = tl.zeros([], tl.int64)
            for bit in tl.static_range(31, -1, -1):
                cand = best | (1 << bit)
                n = tl.zeros([], tl.int32)
                for c0 in range(0, reach, BLOCK):
                    j = c0 + tl.arange(0, BLOCK)
                    s = _nonnegative_zero(tl.load(row + j, mask=j < reach, other=float("-inf")))
                    n += tl.sum(((_order_key(s) >= cand) & (s > float("-inf"))).to(tl.int32), 0)
                best = tl.where(n >= target, cand, best)
        above = tl.zeros([], tl.int32)
        for c0 in range(0, reach, BLOCK):
            j = c0 + tl.arange(0, BLOCK)
            s = _nonnegative_zero(tl.load(row + j, mask=j < reach, other=float("-inf")))
            above += tl.sum(((_order_key(s) > best) & (s > float("-inf"))).to(tl.int32), 0)
    ties = target - above
    o = tl.arange(0, G)
    tied = tl.zeros([], tl.int32)
    taken = tl.zeros([], tl.int32)
    for c0 in range(0, reach, BLOCK):
        j = c0 + tl.arange(0, BLOCK)
        s = _nonnegative_zero(tl.load(row + j, mask=j < reach, other=float("-inf")))
        key = _order_key(s)
        live = s > float("-inf")
        eq = (key == best) & live
        rank = tied + tl.cumsum(eq.to(tl.int32), 0) - 1
        sel = ((key > best) & live) | (eq & (rank < ties))
        at = taken + tl.cumsum(sel.to(tl.int32), 0) - 1
        tl.store(out + at[:, None] * G + o[None, :], (j[:, None] * G + o[None, :]).to(tl.int32), mask=sel[:, None])
        tied += tl.sum(eq.to(tl.int32), 0)
        taken += tl.sum(sel.to(tl.int32), 0)
    # the row's own run, up to its position, right after the picks, then -1s
    own = pos - pos % G + o
    tl.store(out + taken * G + o, tl.where(own <= pos, own, -1).to(tl.int32))
    c = tl.arange(0, COUNTP)
    tl.store(out + c, tl.full([COUNTP], -1, tl.int32), mask=(c >= taken * G + G) & (c < COUNT))


def store_key_run(keys: torch.Tensor, new: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
                  row_first: torch.Tensor, row_position: torch.Tensor, page_size: int,
                  group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Write ``new (T, D)`` into one layer's ``keys (pages, page_size, D)`` at each row's slot, and return each row's
    run ``(T, group, D)`` in ``keys``' dtype and its first position ``(T,)`` int64. One row per request: a row's run
    holds no other row's key."""
    T, D = new.shape
    new = new if new.stride(-1) == 1 else new.contiguous()
    run = keys.new_empty(T, group, D)
    run_first = torch.empty(T, dtype=torch.int64, device=new.device)
    if T:
        _store_key_run_kernel[(T,)](keys, new, run, run_first, pages, row_table, row_first, row_position,
                                    new.stride(0), D=D, G=group, PAGE=page_size, num_warps=4)
    return run, run_first


def store_pooled(pooled: torch.Tensor, new: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
                 row_first: torch.Tensor, row_position: torch.Tensor, page_size: int, group: int) -> None:
    """Write ``new (T, D)``, each row's pooled run, into one layer's ``pooled (pages, page_size // group, D)``."""
    T, D = new.shape
    new = new if new.stride(-1) == 1 else new.contiguous()
    if T:
        _store_pooled_kernel[(T,)](pooled, new, pages, row_table, row_first, row_position, new.stride(0),
                                   D=D, G=group, PAGE=page_size, num_warps=4)


def select_runs(q: torch.Tensor, weights: torch.Tensor, pooled: torch.Tensor, pages: torch.Tensor,
                row_table: torch.Tensor, row_first: torch.Tensor, row_position: torch.Tensor, page_size: int,
                group: int, runs: int, count: int) -> torch.Tensor:
    """`grouped_topk` for rows of one request each: ``q (T, H, D)`` and ``weights (T, H)`` score the first ``runs``
    runs' pooled keys of one layer's ``pooled``; ``(T, count)`` int32 positions, -1s after them. The same picks as
    the sort's, ties to the earlier run, in run order rather than score order, the row's own run after them."""
    assert q.stride(-1) == 1 and weights.stride(-1) == 1, "select_runs reads q and weights with unit last strides"
    T, H, D = q.shape
    out = torch.empty(T, count, dtype=torch.int32, device=q.device)
    if T == 0:
        return out
    block, budget = 64, count // group - 1
    # a row's scores past its complete runs, and every score of a row of no more than the budget, stay unwritten:
    # the selection reads none of them
    scores = torch.empty(T, runs, dtype=torch.float32, device=q.device)
    _run_scores_kernel[(T, triton.cdiv(runs, block))](
        q, weights, pooled, pages, row_table, row_first, row_position, scores,
        H, runs, budget, q.stride(0), q.stride(1), weights.stride(0), scores.stride(0),
        HP=max(16, triton.next_power_of_2(H)), D=D, G=group, PAGE=page_size, BLOCK_R=block, num_warps=4)
    # a row of up to _ONE_BLOCK runs sits in one block's registers through the search; a longer one is read per pass
    block = min(_ONE_BLOCK, triton.next_power_of_2(runs))
    _top_runs_kernel[(T,)](scores, row_position, out, runs, budget, scores.stride(0), out.stride(0),
                           COUNT=count, COUNTP=triton.next_power_of_2(count), G=group, BLOCK=block,
                           ONE=runs <= block, num_warps=8 if block >= 2048 else 4)
    return out
