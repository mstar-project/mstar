"""The KV pool's resident tables: each request's block table row and stored length."""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.engine.resources.kv.plan import SINK_PAGE, PagedIndptrs
from mstar.engine.resources.resident import (
    CapturedResidentStep,
    ResidentPlan,
    ResidentPlanner,
    ResidentTable,
    ResidentWrites,
    advance_column,
    gather_column,
)

_NO_INDICES = torch.empty(0, dtype=torch.int32)


@triton.jit
def _gather_write_slots_kernel(
    slots_ptr, kv_len_ptr, store_ptr, page_ptr, offset_ptr,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, SPAN: tl.constexpr,
):
    t = tl.program_id(0)
    i = t // SPAN
    n = tl.load(kv_len_ptr + i) + t % SPAN
    tl.store(page_ptr + t, tl.load(store_ptr + tl.load(slots_ptr + i) * STRIDE + BLOCK + n // PAGE))
    tl.store(offset_ptr + t, n % PAGE)


@triton.jit
def _gather_rows_kernel(
    slots_ptr, kv_len_ptr, store_ptr, table_ptr, lens_ptr, cu_ptr,
    STRIDE: tl.constexpr, COL: tl.constexpr, COLS: tl.constexpr, WIDTH: tl.constexpr,
    PAGE: tl.constexpr, SPAN: tl.constexpr, PAD: tl.constexpr, SINK: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(slots_ptr + i)
    end = tl.load(kv_len_ptr + i) + SPAN
    length = tl.maximum(end, 1) if SPAN == 0 else end
    tl.store(lens_ptr + i, length.to(tl.int32))
    q_span: tl.constexpr = SPAN if SPAN else 1
    tl.store(cu_ptr + i + 1, ((i + 1) * q_span).to(tl.int32))
    if i == 0:
        tl.store(cu_ptr, 0)
    pages = (end + PAGE - 1) // PAGE
    for start in tl.range(0, pages + PAD, 64):
        j = start + tl.arange(0, 64)
        values = tl.load(store_ptr + slot * STRIDE + COL + j, mask=(j < pages) & (j < COLS), other=SINK)
        tl.store(table_ptr + i * WIDTH + j, values.to(tl.int32), mask=(j < pages + PAD) & (j < WIDTH))


def gather_rows(
    store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, table: ResidentTable, page_size: int,
    span: int, out_table: torch.Tensor, out_lens: torch.Tensor, out_cu: torch.Tensor, pad: int,
) -> None:
    """Gather each row's live pages, a sink tile, key length and query offsets in one launch.
    A zero span is a single query reading a fixed context. Its empty padding rows see one sink token."""
    rows, width = out_table.shape
    if store.is_cuda:
        _gather_rows_kernel[(rows,)](
            slots, kv_len, store, out_table, out_lens, out_cu,
            STRIDE=table.stride, COL=table.col, COLS=table.width, WIDTH=width, PAGE=page_size, SPAN=span,
            PAD=pad, SINK=SINK_PAGE, num_warps=1,
        )
        return
    end = kv_len + span
    out_lens.copy_(end if span else end.clamp_min(1))
    out_cu.copy_(torch.arange(rows + 1, device=store.device) * max(span, 1))
    pages = (end + page_size - 1) // page_size
    cols = torch.arange(width, device=store.device)
    live = (cols < pages[:, None]) & (cols < table.width)
    indices = slots[:, None] * table.stride + table.col + cols.clamp_max(table.width - 1)
    out_table.copy_(torch.where(live, store[indices], SINK_PAGE))


class KVResidentTables:
    """``block_table[slot, col]`` is a stream's col-th page, ``kv_len[slot]`` its
    stored length: what a step appending one token per row reads to find where
    it writes and what it attends to.

    A step that only reads the stream (declared at span 0, as a context is)
    leaves it where it is: the row holds the stream's pages and length, and
    has no write addressing, no advance and no crossings.

    The stream stays the truth. ``host_len`` advances by the rule the graph
    does, so nothing comes back from the device, and ``host_cols`` counts the
    columns a row holds, which is how the host sees a crossing.

    A verify step appends a block of ``span`` entries a row and its settle
    keeps the first ones (`KVManager.resident_settle`): the graph advances
    ``kv_len`` by those, and ``host_len`` by the span, as the stream does.
    Its correction lowers both host lengths at the admit it falls due at
    (`correct`). Until then ``host_len`` runs ahead of the device's, so the
    columns it stages cover every entry the device writes, and a rewrite of
    the row keeps the device's length cell (`ResidentWrites.held`).
    """

    def __init__(self, planner: ResidentPlanner, key: str, page_size: int, max_pages: int):
        self.planner = planner
        self.key = key
        self.page_size = page_size
        self.block_table = planner.table(max_pages)
        # a row's entries of one step reach at most this many columns past the one it holds last
        self.new_cols = (planner.max_span + page_size - 2) // page_size + 1
        self.kv_len = planner.length_table(key, self.new_cols)
        self.host_len = np.zeros(planner.max_slots, dtype=np.int64)
        self.host_cols = np.zeros(planner.max_slots, dtype=np.int64)
        self._qo_indptr: dict[int, torch.Tensor] = {}
        # the capture being recorded, whose verify settle writes `ResidentBuffers.advance`, and whether it has
        self._capturing: CapturedResidentStep | None = None
        self._settled = False

    def row(
        self, stored_len: int, pages: list[int], slot: int, row: list[int], writes: ResidentWrites,
        keep_len: bool = False,
    ) -> None:
        """The cells of a stream about to append its step's span a row, or to
        be read. Its host mirrors move here, not at the flush: a plan that never
        runs leaves the row stale. With ``keep_len`` the device's length cell
        stays as it is: a row holding a verify correction, which only it holds
        the length after."""
        if len(pages) > self.block_table.width:
            raise ValueError(f"{len(pages)} pages of a stream don't fit a block table row of {self.block_table.width}")
        page = self.page_size
        stream = writes.streams[self.key]
        # a stream that appends holds the pages its next entries go to, too: its span each replay
        cols = -(-stored_len // page) if stream.reads else (stored_len + stream.span * writes.repeats - 1) // page + 1
        if keep_len:
            writes.kept.append(self.kv_len.col)
        else:
            row[self.kv_len.col] = stored_len
        writes.kv_len[self.key] = stored_len
        if cols:
            writes.run(slot, self.block_table.col, pages[:cols])
        self.host_len[slot] = stored_len
        self.host_cols[slot] = cols

    def refresh_len(self, stored_len: int, slot: int, writes: ResidentWrites) -> None:
        """A row a host-planned step advanced; its columns stay until `stage_step`.
        A cell, which rides the graph's scatter; a step that repeats writes it
        once, ahead of the replays, since `cells` replay with the graph."""
        if writes.repeats == 1:
            writes.put(self.kv_len.cell(slot), stored_len)
        else:
            writes.run(slot, self.kv_len.col, [stored_len])
        self.host_len[slot] = stored_len

    def correct(self, rid: int, delta: int) -> None:
        """A verify step's correction of ``rid``'s stream applied: the host's
        length of its row moves with the stream's. The device's length cell
        already holds it, and the columns stay, since the stream keeps its
        pages; a correction that gives pages back marks the row stale instead.
        Under the planner's lock, as a plan reads the mirrors, and taken after
        the pool's, as `ResidentPlanner.mark_stale` is."""
        with self.planner._lock:
            slot = self.planner.slot_of(rid)
            if slot is not None:
                self.host_len[slot] += delta

    def stage_step(self, plan: ResidentPlan, stream_len, stream_pages, rewrite) -> None:
        """Bring each row's columns up to this step. The usual case, one new
        column, rides the graph's scatter, ahead of its gather: only columns
        past the row's length change, so a step still replaying reads none of
        them. A row further behind (a host-planned step took its pages) is
        rewritten whole.

        A stream the step only reads moves only under a host-planned step, so
        just the rows one moved are compared, and one that changed is
        rewritten whole."""
        if plan.writes.streams[self.key].reads:
            slot_of = self.planner.slot_of
            for rid in plan.moved:
                slot = slot_of(rid)
                if self.host_len[slot] != stream_len(rid):
                    plan.taken.add(rid)
                    rewrite(rid, slot, plan.writes)
            return
        slots = plan.slots
        cols = self.host_cols[slots]
        # The page of the last entry the step writes, over every replay of a step that repeats. A row's host length
        # is at least its device one, so these columns cover what the device writes.
        span = plan.writes.streams[self.key].span
        need = (self.host_len[slots] + span * plan.repeats - 1) // self.page_size + 1
        rows = np.flatnonzero(need > cols)
        if not rows.size:
            return
        for i in rows.tolist():
            rid, slot, first, last = plan.rids[i], int(slots[i]), int(cols[i]), int(need[i]) - 1
            if last >= self.block_table.width:
                raise ValueError(f"page {last} of a stream doesn't fit a block table row of {self.block_table.width}")
            if last - first >= self.new_cols:
                plan.taken.add(rid)
                rewrite(rid, slot, plan.writes)
            else:
                pages = stream_pages(rid)
                for col in range(first, last + 1):
                    plan.writes.put(self.block_table.cell(slot, col), pages[col])
        plan.crossed[self.key] = (rows, need[rows])

    def decode_indptrs(self, plan: ResidentPlan, bs: int) -> PagedIndptrs:
        """The host half of a step whose graph builds the page arrays: each
        row's page count and length, in its row order, with the step's token
        unless it only reads the stream. A row with nothing to read, as a
        padding row on the trash row, reads one sink page token, as the graph
        does. No page indices. A step that repeats plans its last replay: the
        graph fills each replay's own arrays, and a shorter row fits the plan."""
        stream = plan.writes.streams[self.key]
        if stream.span > 1:
            # one query a row; a verify step's attention reads its pages and lengths in the graph alone
            raise ValueError(f"KV {self.key!r}: a host plan of lengths for a resident step of {stream.span} entries a "
                             "row, whose attention reads one query a row")
        stored = self.host_len[plan.slots]
        n = stored.shape[0]
        appends = not stream.reads
        lens = np.ones(bs, dtype=np.int32)
        lens[:n] = np.maximum(stored + appends * plan.repeats, 1)
        pages = (lens - 1) // self.page_size + 1
        indptr = np.zeros(bs + 1, dtype=np.int32)
        np.cumsum(pages, out=indptr[1:])
        qo = self._qo_indptr.get(bs)
        if qo is None:
            qo = self._qo_indptr[bs] = torch.arange(bs + 1, dtype=torch.int32)
        return PagedIndptrs(
            qo_indptr=qo,
            paged_kv_indptr=torch.from_numpy(indptr),
            paged_kv_indices=_NO_INDICES,
            paged_kv_last_page_len=torch.from_numpy(lens - (pages - 1) * self.page_size),
            kv_lens=torch.from_numpy(lens),
        )

    def advance(self, plan: ResidentPlan) -> None:
        stream = plan.writes.streams[self.key]
        if stream.reads:
            return
        self.host_len[plan.slots] += stream.span * plan.repeats
        crossed = plan.crossed.get(self.key)
        if crossed is not None:
            rows, need = crossed
            self.host_cols[plan.slots[rows]] = need

    def gather(
        self, step: CapturedResidentStep, token_to_page: torch.Tensor | None, token_to_cache: torch.Tensor | None,
    ) -> None:
        """The rows' stored lengths, and where each of their entries goes
        unless the step only reads. The planner has scattered the step's single
        cells already."""
        store, table = self.planner.store, self.block_table
        stride, page_size = table.stride, self.page_size
        step.block_tables[self.key] = table
        kv_len = step.buffers.kv_len[self.key]
        gather_column(store, step.slots, stride, self.kv_len.col, kv_len)
        stream = step.streams[self.key]
        self._capturing, self._settled = (step if stream.span > 1 else None), False
        if stream.reads:
            return
        span, bs = stream.span, step.bucket.bs
        if store.is_cuda:
            _gather_write_slots_kernel[(bs * span,)](
                step.slots, kv_len, store, token_to_page, token_to_cache,
                STRIDE=stride, BLOCK=table.col, PAGE=page_size, SPAN=span, num_warps=1,
            )
            return
        # entry j of row i goes at the row's length plus j
        at = (kv_len[:, None] + torch.arange(span, device=kv_len.device)).reshape(-1)
        col = torch.div(at, page_size, rounding_mode="floor")
        slots = step.slots.repeat_interleave(span) if span > 1 else step.slots
        torch.index_select(store, 0, slots * stride + col + table.col, out=token_to_page[: bs * span])
        token_to_cache[: bs * span].copy_(at - col * page_size)

    def settle(self, kept: torch.Tensor) -> None:
        """A verify step's entries each row keeps, in the graph of the capture
        being recorded: its commit advances the lengths by them. A step
        outside a resident capture leaves its rows to the host."""
        step = self._capturing
        if step is None:
            return
        bs = step.bucket.bs
        if kept.shape[0] < bs:
            raise ValueError(f"KV {self.key!r}: a settle of {kept.shape[0]} rows in a resident capture of {bs}")
        step.buffers.advance[self.key].copy_(kept[:bs])
        self._settled = True

    def commit(self, step: CapturedResidentStep) -> None:
        stream = step.streams[self.key]
        capturing, settled = self._capturing, self._settled
        self._capturing, self._settled = None, False
        if stream.reads:
            return
        if stream.span == 1:
            advance_column(self.planner.store, step.slots, self.kv_len.stride, self.kv_len.col)
            return
        if capturing is not step or not settled:
            # the lengths would advance by whatever the buffer last held
            raise ValueError(f"KV {self.key!r}: a resident step of {stream.span} entries a row on walk "
                             f"{step.bucket.graph_walk!r} commits with no settle; only a verify step appends a block")
        advance_column(
            self.planner.store, step.slots, self.kv_len.stride, self.kv_len.col, step.buffers.advance[self.key],
        )

    def abandon(self, step: CapturedResidentStep) -> None:
        """The capture's forward raised before its commit: a verify step's settle after it, eager, must not write
        this step's buffer, or raise for a batch smaller than its bucket."""
        del step
        self._capturing, self._settled = None, False
