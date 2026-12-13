"""Request state kept on the device across decode steps.

Two steps of one batch differ by "every length +1" and "a row crossed a page
boundary", yet a host plan rebuilds each row's write location, position and
recurrent slot every step, and the plan thread shares a core with the other two
step threads. Here each request holds a slot, a row in fixed-address tables on
the device. The owner of a state keeps its own table (the KV cache its block
table and lengths, the recurrent pool its slot, positions their offset), and a
captured step reads them by a per-step row of slots, updates them itself, and
needs from the host only what changed.

Every table write lands on the node's stream in step order: the graph's own
scatters, and the row copies `ResidentPlanner.flush` issues right before a
replay. The plan stream only ever writes a step's own staging buffers. So a row
is never rewritten under a graph that reads it, an abandoned pre-plan leaves the
tables alone, and nothing on the host path needs a kernel: a slot's fields sit
side by side in one row of one store, so rewriting it is one H2D.

The host stays the source of truth. A row is written whole the first time a
step reads it and whenever something other than a resident commit changed it
(a host-planned step, a fork); see `mark_stale`. An offload gives the slot up,
so a reload starts over as a new request does.

The exception is a verify step, which appends a block of ``span`` entries a
row and keeps only the first ones its settle names (`RewindRun`). The graph
advances each row's KV length by what it kept, while the host's stream holds
the whole block until the step's correction falls due at a later admit. Until
then only the device knows the row's length: the row keeps its slot, and a
rewrite of it leaves its length cell alone (`ResidentHooks.resident_held`).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.engine.resources.base import Resource
from mstar.engine.resources.step import BucketKey, SubmoduleStep
from mstar.utils.h2d import PinnedStager
from mstar.utils.profiler import PhaseLaps

logger = logging.getLogger(__name__)

# Row 0 of every table, never a request's. Padding rows read and write it: its
# cells stay zero, which every owner's table takes to mean the sink.
TRASH_SLOT = 0


# What a captured step records: a small kernel apiece. The torch ops for the same
# work take several times the GPU time, and the replay's launch on the GPU thread.

@triton.jit
def _scatter_cells_kernel(cells_ptr, values_ptr, store_ptr):
    i = tl.program_id(0)
    tl.store(store_ptr + tl.load(cells_ptr + i), tl.load(values_ptr + i))


@triton.jit
def _gather_column_kernel(
    slots_ptr, store_ptr, out_ptr, plus_ptr,
    STRIDE: tl.constexpr, COL: tl.constexpr, PLUS: tl.constexpr, SPAN: tl.constexpr,
):
    t = tl.program_id(0)
    i = t // SPAN
    value = tl.load(store_ptr + tl.load(slots_ptr + i) * STRIDE + COL) + t % SPAN
    if PLUS:
        value += tl.load(plus_ptr + i)
    tl.store(out_ptr + t, value.to(out_ptr.dtype.element_ty))


@triton.jit
def _advance_column_kernel(
    slots_ptr, store_ptr, by_ptr, STRIDE: tl.constexpr, COL: tl.constexpr, TRASH: tl.constexpr, BY: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(slots_ptr + i)
    cell = slot * STRIDE + COL
    if BY:
        by = tl.load(by_ptr + i)
    else:
        by = 1
    tl.store(store_ptr + cell, tl.load(store_ptr + cell) + tl.where(slot != TRASH, by, 0))


@triton.jit
def _swap_columns_kernel(
    slots_ptr, store_ptr, STRIDE: tl.constexpr, COL_A: tl.constexpr, COL_B: tl.constexpr, TRASH: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(slots_ptr + i)
    if slot != TRASH:
        cell_a = slot * STRIDE + COL_A
        cell_b = slot * STRIDE + COL_B
        a = tl.load(store_ptr + cell_a)
        b = tl.load(store_ptr + cell_b)
        tl.store(store_ptr + cell_a, b)
        tl.store(store_ptr + cell_b, a)


def scatter_cells(store: torch.Tensor, cells: torch.Tensor) -> None:
    """``store[cells[0]] = cells[1]``."""
    if store.is_cuda:
        _scatter_cells_kernel[(cells.shape[1],)](cells[0], cells[1], store, num_warps=1)
    else:
        store.index_copy_(0, cells[0], cells[1])


def gather_column(
    store: torch.Tensor, slots: torch.Tensor, stride: int, col: int, out: torch.Tensor,
    plus: torch.Tensor | None = None, span: int = 1,
) -> None:
    """``out[i * span + j] = store[slots[i], col] + plus[i] + j`` for ``j < span``: each row's value, and with
    ``span`` above 1 the run of the ``span`` tokens it appends."""
    n = slots.numel()
    if store.is_cuda:
        _gather_column_kernel[(n * span,)](
            slots, store, out, plus if plus is not None else slots,
            STRIDE=stride, COL=col, PLUS=plus is not None, SPAN=span, num_warps=1,
        )
        return
    value = store.index_select(0, slots * stride + col)
    if plus is not None:
        value = value + plus
    if span == 1:
        out[:n].copy_(value)
        return
    out[: n * span].view(n, span).copy_(value[:, None] + torch.arange(span, device=value.device))


def advance_column(
    store: torch.Tensor, slots: torch.Tensor, stride: int, col: int, by: torch.Tensor | None = None,
) -> None:
    """``store[slots[i], col] += by[i]`` (1 without ``by``) for every row but the trash row's."""
    if store.is_cuda:
        _advance_column_kernel[(slots.numel(),)](
            slots, store, by if by is not None else slots,
            STRIDE=stride, COL=col, TRASH=TRASH_SLOT, BY=by is not None, num_warps=1,
        )
    else:
        cells = slots * stride + col
        live = slots != TRASH_SLOT
        store.index_copy_(0, cells, store.index_select(0, cells) + (live if by is None else torch.where(live, by, 0)))


def swap_columns(
    store: torch.Tensor, slots: torch.Tensor, stride: int, col_a: int, col_b: int,
) -> None:
    """Swap ``store[slots[i], col_a]`` and ``store[slots[i], col_b]`` for every non-trash row."""
    if store.is_cuda:
        _swap_columns_kernel[(slots.numel(),)](
            slots, store, STRIDE=stride, COL_A=col_a, COL_B=col_b, TRASH=TRASH_SLOT, num_warps=1,
        )
    else:
        live_slots = slots[slots != TRASH_SLOT].long()
        if live_slots.numel():
            cells_a = live_slots * stride + col_a
            cells_b = live_slots * stride + col_b
            vals_a = store.index_select(0, cells_a)
            vals_b = store.index_select(0, cells_b)
            store.index_copy_(0, cells_a, vals_b)
            store.index_copy_(0, cells_b, vals_a)


class ResidentTable:
    """``width`` columns of the planner's store, one cell per slot per column."""

    __slots__ = ("col", "width", "stride", "view")

    def __init__(self, width: int):
        self.width = width
        # set when the planner seals the store
        self.col = 0
        self.stride = 0
        self.view: torch.Tensor | None = None  # `[slots, width]`

    def cell(self, slot: int, col: int = 0) -> int:
        """A column's cell in the flat store."""
        return slot * self.stride + self.col + col


class ResidentStream:
    """One resource's stream on a resident bucket's steps, fixed by its capture."""

    __slots__ = ("label", "reads", "span")

    def __init__(self, label: str, reads: bool, span: int = 1):
        self.label = label
        # declared at span 0: the step reads the stream and appends nothing
        self.reads = reads
        # the entries a row appends: 1, or a verify step's block
        self.span = span


class ResidentWrites:
    """What one step changes. ``rows`` are runs (slot, first column, cells)
    that `flush` writes whole; ``cells`` and ``values`` are single cells, which
    ride the graph's own scatter. ``streams`` is each resource's stream, by
    resource key. ``held``: the requests whose length only the device knows
    (`ResidentHooks.resident_held`), by the resource key of the owner holding
    them: a rewrite keeps a row's length cell only in that owner's tables."""

    __slots__ = ("streams", "rows", "cells", "values", "kv_len", "repeats", "held", "kept")

    def __init__(
        self, streams: Mapping[str, ResidentStream], repeats: int = 1,
        held: Mapping[str, frozenset[int]] = MappingProxyType({}),
    ):
        self.repeats = repeats
        self.streams = streams
        self.held = held
        self.rows: list[tuple[int, int, list[int]]] = []
        self.cells: list[int] = []
        self.values: list[int] = []
        # each KV pool's stored length of the row being rewritten, for the owners after it
        self.kv_len: dict[str, int] = {}
        # narrow columns of the row being rewritten that the rewrite leaves as they are
        self.kept: list[int] = []

    def put(self, cell: int, value: int) -> None:
        self.cells.append(cell)
        self.values.append(value)

    def run(self, slot: int, col: int, cells: list[int]) -> None:
        """``slot``'s row from column ``col``. A run that starts where the one
        before it ends joins it, so a row of narrow cells and one block table
        is still one copy. Takes ``cells``, which a later run may extend."""
        rows = self.rows
        if rows:
            last_slot, last_col, last = rows[-1]
            if last_slot == slot and last_col + len(last) == col:
                last.extend(cells)
                return
        rows.append((slot, col, cells))


@dataclass(slots=True)
class ResidentBuffers:
    """What one (bucket, slot) capture reads per step. ``cells`` is flat cells
    then values, so a step's single-cell writes are one copy: a row has at most
    a length and its new columns to write per KV pool. Unused entries write zero
    to cell zero, a trash cell, and ``dirty`` says whether any entry is in use."""
    slots: torch.Tensor
    cells: torch.Tensor
    # each KV pool's stored lengths of the rows this step, by resource key: the
    # graph writes them, for what reads them after
    kv_len: dict[str, torch.Tensor]
    # each verifying KV pool's entries each row keeps, by resource key, which the
    # pool's settle writes in the graph and its commit advances the lengths by;
    # empty on a step of one entry a row
    advance: dict[str, torch.Tensor] = field(default_factory=dict)
    # the host row ``slots`` holds: a steady batch keeps one array, so no H2D and no compare
    staged: np.ndarray | None = None
    dirty: bool = False


@dataclass(slots=True)
class ResidentPlan:
    """One step's row of slots and what it changes."""
    key: tuple
    rids: tuple[int, ...]
    slots: np.ndarray
    seq: int
    commits: int
    writes: ResidentWrites
    # rows written whole by this plan, and rows whose length alone it refreshes
    taken: set[int]
    moved: set[int]
    # each KV pool's (rows, pages after the step) of its crossings, for `resident_advance`
    crossed: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # how many replays the step runs (`StepContext.repeats`)
    repeats: int = 1


@dataclass(slots=True)
class CapturedResidentStep:
    """What one capture's kernels share, at warmup and capture only."""
    bucket: BucketKey
    slot: int
    slots: torch.Tensor
    buffers: ResidentBuffers
    store: torch.Tensor
    # each resource's stream, by resource key
    streams: Mapping[str, ResidentStream]
    # each KV pool's block table, by resource key, for attention that reads a row's pages itself
    block_tables: dict[str, ResidentTable] = field(default_factory=dict)
    # How each attention read its pages: off the tables alone, or through a
    # host plan of the step. Nothing plans the bucket only if none needed one.
    reads_tables: bool = False
    host_planned: bool = False
    # KV pools whose attention builds its page arrays in the graph: the host plans their lengths only
    lengths_only: set[str] = field(default_factory=set)
    # A reader needing actual host pages takes precedence over a sibling needing only lengths.
    host_pages: set[str] = field(default_factory=set)


def _step_segments(step: SubmoduleStep) -> list:
    """A step's rows: its own segments, else its resources' steps'."""
    return step.segments or [seg for s in step.steps.values() for seg in s.segments or ()]


class ResidentPlanner:
    """One node's request slots, tables and per-step rows.

    Slots are a cache, not something a request can run out of. Every cell of a
    row mirrors host state, so a request can lose its slot whenever no step needs
    it, and it takes another with a whole-row rewrite when it next runs, as a new
    request does. ``2 * max_bs`` slots, ``max_bs`` being the widest capture of a
    resident walk, always hold a step, on every rank and whatever the commit
    timing: a slot is free, cooling or held, and a step can take any of them but
    its own rows, at most ``max_bs``, and those of the one earlier step that may
    still commit, at most ``max_bs``. Slot numbers are private to a rank's
    planner, and no collective reads one.
    """

    def __init__(
        self, node: str, walks: Collection[str], resources: Mapping[str, Resource],
        device: torch.device, max_bs: int, max_span: int = 1,
    ):
        self.node = node
        self.walks = frozenset(walks)
        self.device = device
        # the most entries a row of a step appends: a verify step's block, else 1
        self.max_span = max_span
        # Request rows plus the trash row: a step's, and those of the plan before it, which may still commit. A verify
        # step's rows also keep theirs until its correction applies (`held`), which a step planned while it runs
        # applies only after its own commit, so with a plan abandoned between them that's a third step's rows.
        self.max_slots = (3 if max_span > 1 else 2) * max_bs + 1
        self._keys = tuple(resources)
        self._owners = tuple(resources.values())
        self._tables: list[ResidentTable] = []
        # the KV pools whose stored lengths a capture gathers, as they bind
        self._length_keys: list[str] = []
        # block table columns a row of one step can gain, at most, over the KV pools
        self._new_cols = 1
        self._store: torch.Tensor | None = None
        # columns of the one-cell tables, which a rewritten row always covers
        self.narrow_cols = 0
        self._buffers: dict[tuple[BucketKey, int], ResidentBuffers] = {}
        # each resource's stream on a bucket's steps, by bucket then resource key, from its capture
        self._streams: dict[BucketKey, dict[str, ResidentStream]] = {}
        # buckets whose steps need no host plan at all
        self.host_plan_free: set[BucketKey] = set()
        # walk -> the step its captures declare, for the load-time repeat check
        self.captured_steps: dict[str, SubmoduleStep] = {}
        # (bucket, pool) whose attention reads its pages off the tables: the
        # pool's KV plan hands it host lengths and no page indices
        self.lengths_only: set[tuple[BucketKey, str]] = set()
        # Each host-planned bucket and the pools whose readers also need page indices.
        self._host_pages: dict[BucketKey, set[str]] = {}

        self._lock = threading.Lock()
        # rid -> slot. Handle-keyed: `release` purges it.
        self._slot_of: dict[int, int] = {}
        self._free: list[int] = list(range(self.max_slots - 1, TRASH_SLOT, -1))
        # (slot, seq of the last step that read it), freed under a step not yet committed
        self._cooling: list[tuple[int, int]] = []
        self._last_read = np.zeros(self.max_slots, dtype=np.int64)
        # Handle-keyed, like `_slot_of`. Rows to write whole, and rows a
        # host-planned step only advanced as a resident one would have.
        self._stale: set[int] = set()
        self._moved: set[int] = set()
        self._plan_seq = 0
        self._committed_seq = 0
        self._commits = 0
        self._staged: ResidentPlan | None = None
        # the last batch's rows, so a steady batch skips the per-row lookup
        self._last_rids: tuple[int, ...] | None = None
        self._last_slots: np.ndarray | None = None

        for key, resource in resources.items():
            resource.bind_resident(self, key)
        self._seal()
        # the largest flush up front, plus a cells row: growing the stager waits
        # out its copies, which on the GPU thread would be a sync in the step path
        self._stager = PinnedStager(torch.long, numel=max_bs * self._stride + 2 * self._cells_width(max_bs))

    # Tables

    def table(self, width: int = 1) -> ResidentTable:
        """A table of ``width`` columns. Only from `bind_resident`."""
        if self._store is not None:
            raise RuntimeError("resident tables are fixed once the planner is built")
        table = ResidentTable(width)
        self._tables.append(table)
        return table

    def length_table(self, key: str, new_cols: int = 1) -> ResidentTable:
        """KV pool ``key``'s table of stored lengths, which each capture
        gathers into a buffer of its own (`ResidentBuffers.kv_len`).
        ``new_cols``: the block table columns a row of one step can gain."""
        self._length_keys.append(key)
        self._new_cols = max(self._new_cols, new_cols)
        return self.table()

    def _seal(self) -> None:
        # The narrow tables first, then a span per wide table, so a row's used
        # cells are a run per span and the narrow cells join the first one.
        wide = [t for t in self._tables if t.width > 1]
        narrow = [t for t in self._tables if t.width == 1]
        self.narrow_cols = len(narrow)
        stride = self._stride = sum(t.width for t in self._tables)
        # int64: what the KV write addressing and the positions are, and index ops take
        self._store = torch.zeros(self.max_slots * stride, dtype=torch.long, device=self.device)
        rows = self._store.view(self.max_slots, stride)
        col = 0
        for t in (*narrow, *wide):
            t.col, t.stride = col, stride
            t.view = rows[:, col: col + t.width]
            col += t.width
        logger.info(
            "resident planning on %s: %d slots of %d cells, %.1f MiB, walks %s",
            self.node, self.max_slots - 1, stride, self._store.nbytes / 2**20, sorted(self.walks),
        )

    @property
    def store(self) -> torch.Tensor:
        return self._store

    def covers(self, bucket: BucketKey) -> bool:
        return bucket.graph_walk in self.walks

    def host_planned(self, walk: str) -> list[BucketKey]:
        """The captured buckets of ``walk`` whose steps still plan a resource on the host (`host_plan_free`)."""
        return sorted((b for b in self._streams if b.graph_walk == walk and b not in self.host_plan_free), key=repr)

    def verify_ahead_refusals(self) -> list[str]:
        """Reasons any resource refuses lag-2 asynchronous verify plan-ahead.

        Collected unconditionally over every owner in this planner regardless of
        which walk a resource serves, so an unvalidated backend (such as AITER)
        refuses lag-2 anywhere on the planner until validated.
        """
        return [
            f"resource {key!r}: {reason}"
            for key, resource in zip(self._keys, self._owners, strict=True)
            if (reason := resource.verify_ahead_refusal()) is not None
        ]

    # Slots

    def slot_of(self, rid: int) -> int | None:
        return self._slot_of.get(rid)

    def _take_slots(self, n: int, seq: int, held: frozenset[int] = frozenset()) -> list[int]:
        """``n`` slots for the new rows of plan ``seq``, whose held rows carry
        its stamp already. Caller holds the lock. A slot is taken only once the
        last step that read it has committed, or can't: until then that step's
        commit still advances the slot's host lengths. A step is planned behind
        the commit of the one before it, so only the newest earlier plan can
        still be waiting on one, however many before it never ran. Nor is a
        slot taken from a request in ``held``, whose length only it holds."""
        settled = max(self._committed_seq, seq - 2)
        if self._cooling:
            ready = [slot for slot, read in self._cooling if read <= settled]
            if ready:
                self._cooling = [(slot, read) for slot, read in self._cooling if read > settled]
                self._free.extend(ready)
        free = self._free
        taken = [free.pop() for _ in range(min(n, len(free)))]
        if len(taken) < n:
            taken += self._displace(n - len(taken), settled, held)
        return taken

    def _displace(self, n: int, settled: int, held_rids: frozenset[int] = frozenset()) -> list[int]:
        """The slots of the ``n`` least recently run requests. Each loses its
        slot and takes another when it next runs; the slot's host mirrors go to
        the new tenant. Ordered by plan, not by clock or slot number, and a
        step's rows in the order they took their slots, so a rank with the same
        history picks the same requests. Nothing depends on that: a displaced
        row is host state and one H2D, and no collective sees it. A request in
        ``held_rids`` keeps its slot: its row isn't host state yet."""
        held = self._slot_of
        reads = self._last_read[np.fromiter(held.values(), dtype=np.int64, count=len(held))]
        open_mask = reads <= settled
        if held_rids:
            open_mask &= np.fromiter((rid not in held_rids for rid in held), dtype=bool, count=len(held))
        open_rows = np.flatnonzero(open_mask)
        if open_rows.size < n:
            raise RuntimeError(
                f"resident planning on {self.node}: {n} rows found no slot among {self.max_slots - 1}, "
                f"{open_rows.size} of the {len(held)} held open, {len(held_rids)} of them holding verify corrections. "
                "A step's rows, those of the plan behind it and those of the step whose correction is held can't "
                "hold them all, so the slot accounting is wrong"
            )
        rids = list(held)
        slots = []
        for i in open_rows[np.argsort(reads[open_rows], kind="stable")][:n].tolist():
            rid = rids[i]
            slots.append(held.pop(rid))
            self._stale.discard(rid)
            self._moved.discard(rid)
        return slots

    def release(self, rid: int) -> None:
        """The request is gone, or offloaded: a reload is written whole anyway.
        Its slot cools until the last step that read it has committed; on the
        device the row is only read again behind that step, by stream order."""
        with self._lock:
            self._stale.discard(rid)
            self._moved.discard(rid)
            slot = self._slot_of.pop(rid, None)
            if slot is None:
                return
            # a handle comes back as another request, under a batch tuple equal to the old one
            self._last_rids = None
            if self._staged is not None and rid in self._staged.rids:
                self._staged.commits = -1
            seq = int(self._last_read[slot])
            if seq <= self._committed_seq:
                self._free.append(slot)
            else:
                self._cooling.append((slot, seq))

    def mark_stale(self, rid: int) -> None:
        """Something other than a resident commit changed ``rid``'s row."""
        if rid in self._slot_of:
            with self._lock:
                self._stale.add(rid)

    # The step

    def _cells_width(self, bs: int) -> int:
        """Single-cell writes a step of ``bs`` rows can queue: a length and its
        new columns a row per KV pool."""
        return (1 + self._new_cols) * bs * max(1, len(self._length_keys))

    def buffers(self, bucket: BucketKey, slot: int) -> ResidentBuffers:
        """The per-step rows of one capture, every slot at the trash row until staged."""
        key = (bucket, slot)
        found = self._buffers.get(key)
        if found is None:
            bs, device = bucket.bs, self.device
            found = self._buffers[key] = ResidentBuffers(
                slots=torch.full((bs,), TRASH_SLOT, dtype=torch.long, device=device),
                cells=torch.zeros((2, self._cells_width(bs)), dtype=torch.long, device=device),
                kv_len={pool: torch.zeros(bs, dtype=torch.long, device=device) for pool in self._length_keys},
            )
        return found

    def plan(self, step: SubmoduleStep, ctx) -> None:
        """Stage this step's rows; on the plan thread for a pre-plan. Its admit
        has run, so every page the step writes is on its stream."""
        lease = ctx.slot_lease
        rids = tuple(ctx.request_ids)
        key = (rids, lease.bucket, lease.slot)
        staged = self._staged
        if staged is not None:
            self._staged = None
            # Replay count determines reservations and the parity of recurrent slot swaps.
            if (not ctx.is_preplan and staged.key == key and staged.repeats == ctx.repeats
                    and staged.commits == self._commits):
                ctx.resident_plan = staged
                return
            # the step it was for never ran, or something ran first
            self._restore(staged)
        plan = self._build(rids, key, self._streams[lease.bucket], ctx)
        ctx.resident_plan = plan
        if ctx.is_preplan:
            self._staged = plan

    def drop_stage(self) -> None:
        """The pages a pre-plan's stage names were given back (a refused admit,
        an abandoned pre-plan): a retry over the same rows reserves its own, so
        it plans afresh instead of promoting cells that name the old ones."""
        staged, self._staged = self._staged, None
        if staged is not None:
            self._restore(staged)

    def _restore(self, plan: ResidentPlan) -> None:
        """Hand back the rows of a plan that won't run: it wrote nothing but its
        staging. The next plan stages its row again, even an equal one: this
        one's copy is on the plan stream, and the replacing step waits on no
        event for it."""
        with self._lock:
            self._stale |= {rid for rid in plan.taken if rid in self._slot_of}
            self._moved |= {rid for rid in plan.moved if rid in self._slot_of}
        buffers = self._buffers.get(plan.key[1:])
        if buffers is not None:
            buffers.staged = None

    def held(self) -> dict[str, frozenset[int]]:
        """The requests whose length only the device knows, by the resource key of the owner holding them
        (`ResidentHooks.resident_held`). Asked outside the planner's lock, since an owner takes its own."""
        return {key: more for key, resource in zip(self._keys, self._owners, strict=True)
                if (more := resource.resident_held())}

    def _build(self, rids: tuple[int, ...], key: tuple, streams: Mapping[str, ResidentStream], ctx) -> ResidentPlan:
        lease = ctx.slot_lease
        laps = PhaseLaps(f"{ctx.plan_phase}.resident.")
        # a request any owner holds a correction of keeps its slot; a rewrite keeps the length only that owner's has
        held_by = self.held()
        held = frozenset().union(*held_by.values()) if held_by else frozenset()
        with self._lock:
            self._plan_seq += 1
            seq = self._plan_seq
            if rids == self._last_rids:
                slots = self._last_slots
            else:
                get = self._slot_of.get
                row = [get(rid) for rid in rids]
                if None in row:
                    # stamped first: a row of this step is no one's victim
                    self._last_read[[slot for slot in row if slot is not None]] = seq
                    new = [i for i, slot in enumerate(row) if slot is None]
                    lost = [rids[i] for i in new if rids[i] in held]
                    if lost:
                        raise RuntimeError(
                            f"resident planning on {self.node}: requests {lost} hold verify corrections not applied "
                            "yet and have no slot, so their device lengths, the only true ones, are gone"
                        )
                    for i, slot in zip(new, self._take_slots(len(new), seq, held), strict=True):
                        row[i] = self._slot_of[rids[i]] = slot
                        self._stale.add(rids[i])
                slots = np.array(row, dtype=np.int64)
                self._last_rids, self._last_slots = rids, slots
            stale = self._stale
            taken = stale.intersection(rids) if stale else set()
            stale -= taken
            moved = self._moved
            refreshed = moved.intersection(rids) if moved else set()
            moved -= refreshed
            refreshed -= taken
            self._last_read[slots] = seq
            rows = [(rid, self._slot_of[rid]) for rid in taken]
        plan = ResidentPlan(
            key, rids, slots, seq, self._commits, ResidentWrites(streams, ctx.repeats, held_by), taken, refreshed,
            repeats=ctx.repeats,
        )
        laps.lap("rows")
        try:
            for rid, slot in rows:
                self.rewrite(rid, slot, plan.writes)
            laps.lap("rewrites")
            buffers = self.buffers(lease.bucket, lease.slot)
            if buffers.staged is not slots:
                self._stager.copy_(buffers.slots, slots, pad_value=TRASH_SLOT)
                buffers.staged = slots
            laps.lap("slot_row")
            for resource in self._owners:
                resource.resident_stage(plan)
            laps.lap("stage")
            self._stage_cells(plan, buffers)
            laps.lap("cells")
        except BaseException:
            # nothing wrote these rows, so the next step that reads them must
            self._restore(plan)
            raise
        return plan

    def rewrite(self, rid: int, slot: int, writes: ResidentWrites) -> None:
        """Queue ``rid``'s row whole: the narrow columns as one run, which the
        owners fill, and each wide table's used cells as a run its owner adds."""
        row = [0] * self.narrow_cols
        first = len(writes.rows)
        if row:
            writes.run(slot, 0, row)
        for resource in self._owners:
            resource.resident_row(rid, slot, row, writes)
        if writes.kept:
            # cut the cells an owner keeps out of the row's run of narrow cells
            _, col, cells = writes.rows[first]
            runs, begin = [], 0
            for kept in sorted(writes.kept):
                runs.append((begin, kept))
                begin = kept + 1
            runs.append((begin, len(cells)))
            writes.rows[first: first + 1] = [(slot, col + a, cells[a:b]) for a, b in runs if b > a]
            writes.kept.clear()

    def _stage_cells(self, plan: ResidentPlan, buffers: ResidentBuffers) -> None:
        """One copy, on the plan stream: the graph scatters these first thing."""
        cells = plan.writes.cells
        if not cells and not buffers.dirty:
            return
        n = buffers.cells.shape[1]
        staged = np.zeros(2 * n, dtype=np.int64)
        staged[: len(cells)] = cells
        staged[n: n + len(cells)] = plan.writes.values
        buffers.dirty = bool(cells)
        self._stager.copy_(buffers.cells, staged)

    def flush(self, plan: ResidentPlan) -> None:
        """The rows `plan` rewrites, on the step's stream: behind every earlier
        step, ahead of this one. On the GPU thread, right before the replay."""
        rows = plan.writes.rows
        if not rows:
            return
        stride, store = self._stride, self._store
        dsts = [store[slot * stride + col: slot * stride + col + len(cells)] for slot, col, cells in rows]
        self._stager.copy_runs_(dsts, np.fromiter(chain.from_iterable(c for _, _, c in rows), dtype=np.int64))

    def commit(self, step: SubmoduleStep, ctx) -> None:
        """After the resources' commit, before the step's commit event: the
        next pre-plan reads what this leaves."""
        plan = ctx.resident_plan if ctx.resident is not None else None
        self._commits += 1
        if plan is None:
            self._note_host_step(step, ctx)
            return
        for resource in self._owners:
            resource.resident_advance(plan)
        self._committed_seq = plan.seq

    def note_foreign_step(self, step: SubmoduleStep, ctx) -> None:
        """A host-planned step of another node sharing these tables' resources:
        a row of this planner's that it moved is marked as one of this node's
        own host steps would mark it. No pre-plan can be staged here, since the
        step commits before its commit event, and the plan thread pre-plans the
        next step only after that event."""
        if self._slot_of:
            self._note_host_step(step, ctx)

    def _note_host_step(self, step: SubmoduleStep, ctx) -> None:
        """A host-planned step moved its rows without their tables. A
        one-token row moved as a resident step would have, and needs only its
        length and any new column; anything else is written whole."""
        held = self._slot_of
        if not held:
            return
        segments = _step_segments(step)
        one = [seg.request_id for seg in segments if seg.span == 1 and seg.request_id in held]
        rest = [seg.request_id for seg in segments if seg.span != 1 and seg.request_id in held]
        with self._lock:
            self._moved.update(one)
            self._stale.update(rest)

    # The capture

    def capture_step(self, bucket: BucketKey, slot: int, step: SubmoduleStep) -> CapturedResidentStep:
        """What a capture of ``bucket`` records around its forward. Refuses a
        walk whose declared step isn't, for each resource, one stream that it
        appends one token a row to or only reads, each row advancing alone: a
        captured step can't hold anything else."""
        if step is None:
            raise ValueError(f"resident walk {bucket.graph_walk!r} on {self.node} declares no step")
        # once per bucket: each of its captures, and every step it replays, reads these
        streams = self._streams.get(bucket) or self._declared_streams(bucket, step)
        for key, resource_step in step.steps.items():
            refusal = next(
                (
                    name for name in ("pre_forks", "post_forks", "retention", "sink", "advance", "pos_ids", "fork_rids")
                    if getattr(resource_step, name, None)
                ),
                # a step that keeps no tokens: the table's commit would advance past its stream
                "commit=False" if getattr(resource_step, "commit", True) is False else None,
            )
            if refusal is not None:
                raise ValueError(
                    f"resident walk {bucket.graph_walk!r} on {self.node}: resource {key!r} declares "
                    f"{refusal}, which a resident step can't carry"
                )
        eager = sorted(name for name, declared in step.state.items() if getattr(declared, "eager_add", False))
        if eager:
            raise ValueError(
                f"resident walk {bucket.graph_walk!r} on {self.node}: the step sets eager_add on {', '.join(eager)}, "
                "whose calls outside the graph read the host's plan, which a resident step doesn't make"
            )
        self._streams[bucket] = streams
        buffers = self.buffers(bucket, slot)
        for key in self._length_keys:
            stream = streams.get(key)
            if stream is not None and stream.span > 1 and not stream.reads and key not in buffers.advance:
                # zero until the pool's settle writes it (`KVManager.resident_settle`), which a verify step's capture
                # must call; one a pool, since two arrays may keep different counts
                buffers.advance[key] = torch.zeros(bucket.bs, dtype=torch.long, device=self.device)
        self.captured_steps[bucket.graph_walk] = step
        return CapturedResidentStep(
            bucket, slot, buffers.slots, buffers, self._store, streams,
        )

    def _declared_streams(self, bucket: BucketKey, step: SubmoduleStep) -> dict[str, ResidentStream]:
        """Each resource's stream on ``bucket``'s steps: the label of its own
        segments, or of the step's when it names none, and whether every row
        appends the same entries to it (1, or a verify step's block of at most
        `max_span`) or only reads it (span 0)."""
        streams = {}
        for key in self._keys:
            resource_step = step.steps.get(key)
            segments = (resource_step.segments if resource_step is not None else None) or step.segments or ()
            labels = {seg.label for seg in segments}
            spans = {seg.span for seg in segments}
            span = next(iter(spans)) if len(spans) == 1 else -1
            if len(labels) != 1 or not 0 <= span <= self.max_span:
                raise ValueError(
                    f"resident walk {bucket.graph_walk!r} on {self.node}: resource {key!r} declares "
                    f"{len(segments)} segments over labels {sorted(labels)} and spans {sorted(spans)}; "
                    f"a resident step is one token per row, or a verify step's block of at most {self.max_span}, "
                    "in one stream a resource, or a stream it only reads"
                )
            streams[key] = ResidentStream(labels.pop(), reads=span == 0, span=max(span, 1))
        return streams

    def gather(self, step: CapturedResidentStep) -> None:
        if self._length_keys:
            # before the owners' reads: a row that crossed writes into its new
            # page. Only a KV pool queues single cells.
            scatter_cells(self._store, step.buffers.cells)
        for resource in self._owners:
            resource.resident_gather(step)
        # These two shortcuts are keyed by bucket, so a host reader on any slot wins.
        if step.host_planned:
            self._host_pages.setdefault(step.bucket, set()).update(step.host_pages)
            self.host_plan_free.discard(step.bucket)
            self.lengths_only.difference_update((step.bucket, pool) for pool in step.host_pages)
        elif step.reads_tables and step.bucket not in self._host_pages:
            self.host_plan_free.add(step.bucket)
        for pool in step.lengths_only:
            if pool not in self._host_pages.get(step.bucket, ()):
                self.lengths_only.add((step.bucket, pool))

    def commit_in_graph(self, step: CapturedResidentStep) -> None:
        for resource in self._owners:
            resource.resident_commit(step)

    @contextmanager
    def recording(self, step: CapturedResidentStep) -> Iterator[None]:
        """Around a resident step's forward, at warm-up and in its capture: `gather` before it and `commit_in_graph`
        after it. A gather or forward that raises commits nothing, and no owner keeps the step for a commit that won't
        come (`resident_abandon`, which an owner whose gather never ran takes as well): the capture is dropped, and the
        eager steps after it run on the host's plan. A gather raises where an owner refuses the step after another
        has kept it, as the position manager's label check can after the KV pool's."""
        try:
            self.gather(step)
            yield
        except BaseException:
            for resource in self._owners:
                resource.resident_abandon(step)
            raise
        self.commit_in_graph(step)


def build_planner(
    node: str, walks: Iterable[str], resources: Mapping[str, Resource],
    resource_nodes: Mapping[str, Collection[str]], device: torch.device, max_bs: int,
    resident_nodes: Collection[str] = (), sharded_nodes: Collection[str] = (),
) -> tuple[ResidentPlanner | None, str]:
    """A planner for ``node``, or None and why not. Every resource of the node
    must be able to, since a capture is one graph: a resource that reads
    another's host plan would need the row a resident step no longer stages. One
    that addresses its rows from the step alone (the sampler without cells, the
    LoRA pool) keeps its host plan and doesn't refuse.

    A resource shared with other nodes binds this one planner, so it is refused
    when another node sharing it names resident walks too (``resident_nodes``),
    and, for now, when any node sharing it runs in lockstep (``sharded_nodes``):
    offloads are journalled per node, so a follower could replay one node's
    offload and another's reload in either order. The other nodes' steps stay
    host-planned; an offload any of them causes gives up the slot here too
    (``Engine._release_resident_slot``)."""
    walks = frozenset(walks)
    if not walks:
        return None, "its submodule names no resident walk"
    if max_bs < 1:
        return None, f"nothing captures its resident walks {sorted(walks)}"
    for key, resource in resources.items():
        sharers = set(resource_nodes.get(key, ())) - {node}
        if sharers & set(resident_nodes):
            return None, (
                f"resource {key!r} is shared with resident node(s) {sorted(sharers & set(resident_nodes))}, "
                "and binds one planner"
            )
        if sharers and ({node} | sharers) & set(sharded_nodes):
            return None, f"resource {key!r} is shared by nodes {sorted({node} | sharers)}, one of them in lockstep"
        refusal = resource.resident_refusal()
        if refusal is not None:
            return None, f"resource {key!r}: {refusal}"
    max_span = max((resource.resident_span() for resource in resources.values()), default=1)
    return ResidentPlanner(node, walks, resources, device, max_bs, max_span), ""
