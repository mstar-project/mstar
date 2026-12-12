"""The KV pool's resident tables: each request's block table row and stored length."""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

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
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, SPAN: tl.constexpr, RING: tl.constexpr,
):
    t = tl.program_id(0)
    i = t // SPAN
    n = tl.load(kv_len_ptr + i) + t % SPAN
    col = n // PAGE
    if RING:
        col = col % RING
    tl.store(page_ptr + t, tl.load(store_ptr + tl.load(slots_ptr + i) * STRIDE + BLOCK + col))
    tl.store(offset_ptr + t, n % PAGE)


def _write_slots(
    store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, table: ResidentTable, page_size: int, ring: int,
    span: int, token_to_page: torch.Tensor, token_to_cache: torch.Tensor,
) -> None:
    """Where entry ``j`` of row ``i`` goes, at the row's length plus ``j``: its page, off the row's block table
    (logical page ``p`` at column ``p``, or with ``ring`` at ``p % ring``), and its offset in the page."""
    n = slots.numel() * span
    if store.is_cuda:
        _gather_write_slots_kernel[(n,)](
            slots, kv_len, store, token_to_page, token_to_cache,
            STRIDE=table.stride, BLOCK=table.col, PAGE=page_size, SPAN=span, RING=ring, num_warps=1,
        )
        return
    at = (kv_len[:, None] + torch.arange(span, device=kv_len.device)).reshape(-1)
    col = torch.div(at, page_size, rounding_mode="floor")
    rows = slots.repeat_interleave(span) if span > 1 else slots
    torch.index_select(store, 0, rows * table.stride + (col % ring if ring else col) + table.col,
                       out=token_to_page[:n])
    token_to_cache[:n].copy_(at - col * page_size)


@triton.jit
def _gather_rows_kernel(
    slots_ptr, kv_len_ptr, store_ptr, table_ptr, lens_ptr, cu_ptr,
    STRIDE: tl.constexpr, COL: tl.constexpr, COLS: tl.constexpr, RING: tl.constexpr, WIDTH: tl.constexpr,
    PAGE: tl.constexpr, SPAN: tl.constexpr, WINDOW: tl.constexpr, BLOCK: tl.constexpr, PAD: tl.constexpr,
    SINK: tl.constexpr,
):
    i = tl.program_id(0)
    if BLOCK:
        r = i // SPAN
    else:
        r = i
    slot = tl.load(slots_ptr + r)
    end = tl.load(kv_len_ptr + r) + SPAN
    first = 0
    if WINDOW > 0:
        if BLOCK:
            first = tl.maximum(end - WINDOW, 0) // PAGE
        else:
            first = tl.maximum(end - SPAN - WINDOW + 1, 0) // PAGE
    tl.store(lens_ptr + i, (end - first * PAGE).to(tl.int32))
    if not BLOCK:
        tl.store(cu_ptr + i + 1, ((i + 1) * SPAN).to(tl.int32))
        if i == 0:
            tl.store(cu_ptr, 0)
    pages = (end + PAGE - 1) // PAGE - first
    for start in tl.range(0, pages + PAD, 64):
        j = start + tl.arange(0, 64)
        col = first + j
        keep = (j < pages) & (j < WIDTH)
        if RING > 0:
            col = col % RING
        else:
            keep = keep & (col < COLS)
        sink = (j >= pages) & (j < pages + PAD) & (j < WIDTH)
        values = tl.load(store_ptr + slot * STRIDE + COL + col, mask=keep, other=SINK)
        tl.store(table_ptr + i * WIDTH + j, values.to(tl.int32), mask=keep | sink)


def gather_rows(
    store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, table: ResidentTable, ring: int, page_size: int,
    span: int, window: int, block: bool, out_table: torch.Tensor, out_lens: torch.Tensor,
    out_cu: torch.Tensor | None = None, pad: int = 0,
) -> None:
    """An attention's rows of a resident step appending ``span`` entries a row, off the device's lengths and a group's
    ``table`` (logical page ``p`` of a row at column ``p``, or with ``ring`` at ``p % ring``): each row's pages from the
    one holding the first key it sees, ``window`` keys back (0: every key) from its first query, its key count with its
    entries from that page on, and in ``out_cu``, ``rows + 1`` long, its queries' offsets. Under ``block``, a block
    whose queries see the same keys, each query is a row of its own, its window counted back from its row's end, and
    there are no offsets to write (no ``out_cu``). ``pad`` columns past a row's pages hold ``SINK_PAGE``, for a kernel
    whose last key block reads past them; later columns keep what they held, which no kernel reads. One program a
    row, as one launch: torch's index ops take a dozen."""
    rows, width = out_table.shape
    if block != (out_cu is None) or (out_cu is not None and out_cu.shape[0] != rows + 1):
        raise ValueError(f"gather_rows: {rows} rows of a step's rows take {rows + 1} query offsets (out_cu), and rows "
                         f"of one query each (block) none; got {None if out_cu is None else out_cu.shape[0]} "
                         f"with block={block}")
    if store.is_cuda:
        _gather_rows_kernel[(rows,)](
            slots, kv_len, store, out_table, out_lens, out_lens if block else out_cu,
            STRIDE=table.stride, COL=table.col, COLS=table.width, RING=ring, WIDTH=width, PAGE=page_size, SPAN=span,
            WINDOW=window, BLOCK=block, PAD=pad, SINK=SINK_PAGE, num_warps=1,
        )
        return
    r = torch.arange(rows, device=store.device)
    if block:
        r = torch.div(r, span, rounding_mode="floor")
    end = kv_len[r] + span
    first = torch.zeros_like(end)
    if window:
        first = torch.clamp(end - window if block else end - span - window + 1, min=0) // page_size
    out_lens.copy_(end - first * page_size)
    if not block:
        out_cu.copy_(torch.arange(rows + 1, device=store.device) * span)
    j = torch.arange(width, device=store.device)
    col = first[:, None] + j
    pages = (end[:, None] + page_size - 1) // page_size - first[:, None]
    keep = j < pages
    if ring:
        col = col % ring
    else:
        keep &= col < table.width
    cells = slots[r, None] * table.stride + table.col + torch.where(keep, col, 0)
    sink = (j >= pages) & (j < pages + pad)
    out_table.copy_(torch.where(keep, store[cells], torch.where(sink, SINK_PAGE, out_table.long())))


@dataclass(frozen=True, slots=True)
class GroupTable:
    """One group's block table of a pool, as an attention reading that group addresses it: the table of its pages in
    ``page_size`` pages, logical page ``p`` of a row at column ``p``, or with ``ring`` at ``p % ring``."""
    table: ResidentTable
    page_size: int
    ring: int = 0


class _WindowGroup:
    """A later group of a pool (`PagedKVConfig.groups`), which keeps a window: its pages in a ring of ``ring``
    columns a row, logical page ``p`` (a page of the row's absolute positions) at column ``p % ring``.

    The window releases the front of its stream at each commit, and the host's commit runs ahead of the
    device under a verify planned ahead, so a row addressed from its first held page would shift under the graph.
    By logical page, a release writes nothing: a released page's column is only overwritten by the page
    ``ring`` further, which no step stages while a step still reads it, since a step reads and stages
    only pages from the row's first held page (the host's, which no device read precedes: the window's retention
    keeps the unsettled tails, `PagedKVConfig.keep_window`) to its last, at most ``ring`` of them. The released page
    itself goes back to the pool at once: that relies on whatever writes a page next (a later step, a prefill)
    running on the compute stream behind the steps that still read it."""

    __slots__ = ("page_size", "ring", "table", "host_end", "new_cols")

    def __init__(self, planner: ResidentPlanner, page_size: int, ring: int):
        self.page_size = page_size
        self.ring = ring
        self.table = planner.table(ring)
        # one past the last logical page each row holds in its ring
        self.host_end = np.zeros(planner.max_slots, dtype=np.int64)
        self.new_cols = (planner.max_span + page_size - 2) // page_size + 1

    def put_run(self, slot: int, first: int, pages: Sequence[int], writes: ResidentWrites) -> None:
        """Logical pages ``first, first + 1, ...`` of ``slot``'s row: a run of the ring's columns, two where they
        wrap."""
        ring, at = self.ring, 0
        while at < len(pages):
            col = (first + at) % ring
            n = min(len(pages) - at, ring - col)
            writes.run(slot, self.table.col + col, list(pages[at: at + n]))
            at += n

    def check(self, first: int, end: int) -> None:
        if end - first > self.ring:
            raise ValueError(f"a window group's row holds logical pages {first} to {end - 1}, past its ring of "
                             f"{self.ring} columns")


class KVResidentTables:
    """``block_table[slot, col]`` is a stream's col-th page, ``kv_len[slot]`` its
    stored length: what a step appending one token per row reads to find where
    it writes and what it attends to.

    A step that only reads the stream (declared at span 0, as a context is)
    leaves it where it is: the row holds the stream's pages and length, and
    has no write addressing, no advance and no crossings.

    The stream stays the truth. ``host_len`` (the planner's copy of the length
    cells, `ResidentPlanner.mirror`) advances by the rule the graph does, so
    nothing comes back from the device, and ``host_cols`` counts the columns a
    row holds of the stream ``cols_of`` names, which is how the host sees a
    crossing. A row compared with the stream (`rows`) takes the stream's length,
    and `stage_step` brings its columns up from those it holds of that stream:
    pages a row holds never change under it, and whatever changes them forgets
    the row's columns (`forget`). Only a commit adds columns (`advance`), and
    only to a row still holding its plan's stream, so a forget, or a later step
    planned ahead onto another stream, stands whatever commits after it.

    A verify step appends a block of ``span`` entries a row and its settle
    keeps the first ones (`KVManager.resident_settle`): the graph advances
    ``kv_len`` by those, and ``host_len`` by the span, as the stream does.
    Its correction lowers both host lengths at the admit it falls due at
    (`correct`). Until then ``host_len`` runs ahead of the device's, so the
    columns it stages cover every entry the device writes, and a comparison of
    the row leaves the device's length cell as it is (`ResidentWrites.held`).
    ``awaiting`` counts those replays (`count_corrections`), so a correction of
    a host-planned verify step, whose block the device never saw, moves nothing
    here. A length the host doesn't know is negative (`ResidentPlanner.mirror`),
    and stays so.

    A pool of several groups (sliding-window layers beside full ones) keeps one length a row, its absolute
    stored length, which every group shares, and a block table a group: the first group's as above, and each
    window group's as a ring (`_WindowGroup`), ``windows`` giving each one's (page size, ring columns).
    """

    def __init__(
        self, planner: ResidentPlanner, key: str, page_size: int, max_pages: int,
        windows: Sequence[tuple[int, int]] = (),
    ):
        self.planner = planner
        self.key = key
        self.page_size = page_size
        self.block_table = planner.table(max_pages)
        # a row's entries of one step reach at most this many columns past the one it holds last
        self.new_cols = (planner.max_span + page_size - 2) // page_size + 1
        self.windows = tuple(_WindowGroup(planner, page, ring) for page, ring in windows)
        # a row's single cells of one step: its length and the new columns of every group
        # Each slot's resident verify replays whose corrections haven't applied, under the planner lock.
        self.awaiting = np.zeros(planner.max_slots, dtype=np.int64)
        self.kv_len = planner.length_table(key, self.awaiting, self.new_cols + sum(w.new_cols for w in self.windows))
        self.host_cols = np.zeros(planner.max_slots, dtype=np.int64)
        # the stream (label) whose length each row's cell holds, by its index in `_labels` (-1: none): a request's
        # walks may append to streams of different labels of the pool
        self.host_label = np.full(planner.max_slots, -1, dtype=np.int64)
        # the stream whose pages each row's columns hold, its first ``host_cols`` (and each window ring up to
        # ``host_end``), likewise (-1: none known)
        self.cols_of = np.full(planner.max_slots, -1, dtype=np.int64)
        self._labels: dict[str, int] = {}
        self._qo_indptr: dict[int, torch.Tensor] = {}
        # the capture being recorded, whose verify settle writes `ResidentBuffers.advance`, and whether it has
        self._capturing: CapturedResidentStep | None = None
        self._settled = False

    @property
    def host_len(self) -> np.ndarray:
        """Each row's length cell, the planner's copy of it, by slot: the device's, or under a verify correction
        not applied yet the stream's, ahead of it by the entries the correction drops."""
        return self.planner.mirror(self.kv_len)

    def _label(self, label: str) -> int:
        return self._labels.setdefault(label, len(self._labels))

    def group_tables(self) -> tuple[GroupTable, ...]:
        """Each group's table, in the pool's group order (`CapturedResidentStep.group_tables`)."""
        return (GroupTable(self.block_table, self.page_size),
                *(GroupTable(w.table, w.page_size, w.ring) for w in self.windows))

    def rows(
        self, stored: np.ndarray, slots: np.ndarray, rows: np.ndarray, writes: ResidentWrites,
        held_labels: Sequence[Collection[str]] = (),
    ) -> None:
        """Compare rows with their streams, which the step appends its span to
        or reads: each stream's length (``stored``) into its row's length cell,
        which the planner writes if it differs (`ResidentPlanner._sync`). The
        columns are `stage_step`'s, from those each row holds of its stream.
        ``held_labels``: each row's labels of its request's streams holding a
        verify correction not applied yet, whose length only the device has, or
        empty where none does. A row leaves that length cell as it is while it
        holds such a stream, and moves to another stream, or takes one, only once
        its correction has applied (`correct`), the host's length then the
        stream's."""
        stream = writes.streams[self.key]
        label = self._label(stream.label)
        col = self.kv_len.col
        if held_labels:
            held_ids = [{self._labels.get(name) for name in names} for names in held_labels]
            holding = self.host_label[slots]
            for i in np.flatnonzero(holding != label).tolist():
                if holding[i] in held_ids[i] or label in held_ids[i]:
                    raise ValueError(f"KV {self.key!r}: a row moves to stream {stream.label!r} while it or the "
                                     "stream it holds has a verify correction not applied yet, whose length only the "
                                     "device has")
            free = np.array([label not in ids for ids in held_ids], dtype=bool)
            if (rows[~free, col] < 0).any():
                raise ValueError(f"KV {self.key!r}: a row holding a verify correction not applied yet lost its length, "
                                 "which only the device had, to a step that failed")
            rows[free, col] = stored[free]
        else:
            rows[:, col] = stored
        self.host_label[slots] = label
        writes.kv_len[self.key] = stored

    def _forget(self, slot) -> None:
        """The rows at ``slot`` (one or several) hold no columns of any stream known: `stage_step` writes them all,
        and a step planned before this adds none at its commit."""
        self.cols_of[slot] = -1
        self.host_cols[slot] = 0
        for group in self.windows:
            group.host_end[slot] = 0

    def vacate(self, slot: int) -> None:
        """`ResidentHooks.resident_vacate`: the slot's columns name its last tenant's pages. Under the planner's
        lock."""
        self.host_label[slot] = -1
        self.awaiting[slot] = 0
        self._forget(slot)

    def forget(self, rid: int) -> None:
        """Something other than a commit changed ``rid``'s pages (a fork, a rewind giving pages back): its row's
        columns are written again at its next plan, which compares it with its streams (`ResidentPlanner.touch`).
        Taken after the pool's lock, as `correct` is."""
        planner = self.planner
        with planner._lock:
            slot = planner.slot_of(rid)
            if slot is None:
                return
            self._forget(slot)
            planner._touch(rid)

    def correct(self, rid: int, label: str, delta: int) -> None:
        """A verify step's correction of ``rid``'s ``label`` stream applied, of
        ``delta`` entries (0 too), if the row's length cell holds that stream
        (`rows` moves it to no other while the correction is held). A resident
        replay's: the device's length cell already holds it, and the host's copy
        moves with the stream. A host-planned step's, the replays awaiting none:
        the device never saw its block, so its copy stays and the row is compared
        with the stream. The columns stay either way, since the stream keeps its
        pages; a correction that gives pages back forgets them (`forget`). Under
        the planner's lock, as a plan reads the mirrors, and taken after the
        pool's, as `forget` is."""
        planner = self.planner
        with planner._lock:
            slot = planner.slot_of(rid)
            if slot is None or self.host_label[slot] != self._labels.get(label):
                return
            if self.awaiting[slot]:
                self.awaiting[slot] -= 1
                if self.host_len[slot] >= 0:
                    self.host_len[slot] += delta
            elif delta:
                planner._touch(rid)

    def count_corrections(self, plan: ResidentPlan) -> None:
        """``plan``'s verify step commits on the pool, a correction a row, which the replay already applied to the
        device's lengths. Under the pool's lock, ahead of the step's in-flight marks: a correction applies under that
        lock, at an admit after the commit or at a drop or an offload's claim once the marks are gone, so it finds
        the count."""
        stream = plan.writes.streams.get(self.key)
        if stream is not None and stream.span > 1 and not stream.reads:
            with self.planner._lock:
                self.awaiting[plan.slots] += 1

    def stage_step(
        self, plan: ResidentPlan, stream_pages: Callable[[int], Sequence[int]],
        window_pages: Callable[[int, int], tuple[int, Sequence[int]]] | None,
    ) -> None:
        """Bring each row's columns up to this step, from the ones it holds to
        those its stream's length and the step's entries reach. The usual case,
        one new column, rides the graph's scatter, ahead of its gather: only
        columns past the row's length change, so a step still replaying reads
        none of them. A row further behind (a host-planned step took its pages,
        or it holds none of the stream's yet) takes them as a run. The columns a
        row holds move at commit (`advance`), so a plan that never runs leaves
        them as they were.

        ``window_pages(rid, g)``: window group ``g``'s (tokens released, pages held) of ``rid``'s stream, whose
        ring takes each new logical page at its column (None for a pool of one group)."""
        stream = plan.writes.streams[self.key]
        slots = plan.slots
        label = self._label(stream.label)
        other = self.cols_of[slots] != label
        if other.any():
            # rows whose columns hold another stream's pages, or none known: they hold none of this one's, which is
            # true of the device whatever runs, and the step stages them all
            with self.planner._lock:
                fresh = slots[other]
                self._forget(fresh)
                self.cols_of[fresh] = label
        # a stream that appends holds the pages its next entries go to, too: its span each replay
        end = self.host_len[slots] + (0 if stream.reads else stream.span * plan.repeats)
        self._stage_first(plan, end, stream_pages)
        for g, group in enumerate(self.windows):
            cols = group.host_end[slots]
            need = -(-end // group.page_size)
            rows = np.flatnonzero(need > cols)
            for i in rows.tolist():
                rid, slot = plan.rids[i], int(slots[i])
                released, held = window_pages(rid, g)
                first, last = released // group.page_size, int(need[i])
                group.check(first, last)
                if last - first > len(held):
                    raise ValueError(f"KV {self.key!r}: a window group's row needs logical pages {first} to "
                                     f"{last - 1}, and its stream holds {len(held)}")
                # pages the window released before the row's first are no step's
                start = max(int(cols[i]), first)
                if last - start > group.new_cols:
                    group.put_run(slot, start, held[start - first: last - first], plan.writes)
                    continue
                for p in range(start, last):
                    plan.writes.put(group.table.cell(slot, p % group.ring), held[p - first])
            plan.crossed[(self.key, g)] = (rows, need[rows])

    def _stage_first(self, plan: ResidentPlan, end: np.ndarray, stream_pages) -> None:
        """`stage_step` of the first group. ``end``: each row's length once the step's entries are on it. A row's host
        length is at least its device one, so these columns cover what the device writes."""
        slots = plan.slots
        cols = self.host_cols[slots]
        need = -(-end // self.page_size)
        rows = np.flatnonzero(need > cols)
        if not rows.size:
            return
        for i in rows.tolist():
            slot, first, last = int(slots[i]), int(cols[i]), int(need[i])
            if last > self.block_table.width:
                raise ValueError(f"{last} pages of a stream don't fit a block table row of {self.block_table.width}")
            pages = stream_pages(plan.rids[i])
            if last - first > self.new_cols:
                plan.writes.run(slot, self.block_table.col + first, list(pages[first:last]))
                continue
            for col in range(first, last):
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
        """The step's commit: its rows' lengths move as the graph moved them, and the columns it staged are held,
        on each row still holding the step's stream. One that doesn't was forgotten since the plan (a post-fork in
        the pool's commit, which runs ahead of this) or planned ahead onto another stream, and holds none."""
        stream = plan.writes.streams[self.key]
        if not stream.reads:
            # A drop or offload can apply the correction once the pool commits. Serialize the entire indexed
            # read-modify-write with `correct` so neither can overwrite the other's change.
            with self.planner._lock:
                self.host_len[plan.slots] += stream.span * plan.repeats
        label = self._labels[stream.label]
        crossed = plan.crossed.get(self.key)
        if crossed is not None:
            rows, need = crossed
            slots = plan.slots[rows]
            mine = self.cols_of[slots] == label
            self.host_cols[slots[mine]] = need[mine]
        for g, group in enumerate(self.windows):
            crossed = plan.crossed.get((self.key, g))
            if crossed is not None:
                rows, need = crossed
                slots = plan.slots[rows]
                mine = self.cols_of[slots] == label
                group.host_end[slots[mine]] = need[mine]

    def gather(
        self, step: CapturedResidentStep, token_to_page: torch.Tensor | None, token_to_cache: torch.Tensor | None,
        windows: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    ) -> None:
        """The rows' stored lengths, and where each of their entries goes
        unless the step only reads: in the first group's pages, and in each window group's (``windows``, its
        pages and offsets of each entry). The planner has scattered the step's single cells already."""
        store, table = self.planner.store, self.block_table
        step.group_tables[self.key] = self.group_tables()
        kv_len = step.buffers.kv_len[self.key]
        gather_column(store, step.slots, table.stride, self.kv_len.col, kv_len)
        stream = step.streams[self.key]
        self._capturing, self._settled = (step if stream.span > 1 else None), False
        if stream.reads:
            return
        _write_slots(store, step.slots, kv_len, table, self.page_size, 0, stream.span, token_to_page, token_to_cache)
        if windows:
            for group, (pages, offsets) in zip(self.windows, windows, strict=True):
                _write_slots(store, step.slots, kv_len, group.table, group.page_size, group.ring, stream.span, pages,
                             offsets)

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
