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

The host stays the source of truth, and keeps what each row holds on the
device: the planner each narrow cell (`ResidentPlanner._mirror`), an owner of
a wide table that table's columns. A row's next plan compares it with the
host's state, and writes the cells that differ, when something other than its
own resident steps changed that state (a host-planned step, a fork, a new
tenant; see `ResidentPlanner.touch`) or the row last ran other streams. No
event decides what changed: the values do. An offload gives the slot up, so a
reload starts over as a new request does.

The exception is a verify step, which appends a block of ``span`` entries a
row and keeps only the first ones its settle names (`RewindRun`). The graph
advances each row's KV length by what it kept, while the host's stream holds
the whole block until the step's correction falls due at a later admit. Until
then only the device knows the row's length: the row keeps its slot, and its
length cell isn't written (`ResidentHooks.resident_held`).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.engine.resources.base import Resource
from mstar.engine.resources.step import BucketKey, SubmoduleStep
from mstar.utils.h2d import PinnedStager
from mstar.utils.profiler import PhaseLaps

if TYPE_CHECKING:
    # `kv.resident` builds its tables on this module's
    from mstar.engine.resources.kv.resident import GroupTable

logger = logging.getLogger(__name__)

# Row 0 of every table, never a request's. Padding rows read and write it: its
# cells stay zero, which every owner's table takes to mean the sink.
TRASH_SLOT = 0

# A mirrored cell whose device value isn't known (`ResidentPlanner._restore`): no host value equals it
_UNKNOWN = np.iinfo(np.int64).min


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


@dataclass(eq=False, slots=True)
class StreamSet:
    """The streams a bucket's steps declare, one object for every bucket declaring the same ones, each with the same
    label, span and reads: a row is compared with the host for the streams it runs when they aren't the ones it ran
    last (`ResidentPlanner._row_set`), which is a test of identity."""
    # each resource's stream, by resource key
    streams: Mapping[str, ResidentStream]
    # (resource key, label) of each stream
    pairs: frozenset[tuple[str, str]]
    # some stream appends a verify step's block
    verifies: bool
    # KV pools whose graph advances every real row by its settled count
    verify_pools: tuple[str, ...]
    # the KV pools whose lengths another of these resources computes its cells from (positions over their pool's)
    leans_on: frozenset[str] = frozenset()


def _signature(sset: StreamSet) -> list[tuple[str, str, bool, int]]:
    """Each stream of ``sset`` as (resource key, label, reads, span), for a message."""
    return sorted((key, s.label, s.reads, s.span) for key, s in sset.streams.items())


class ResidentWrites:
    """What one step changes. ``rows`` are runs (slot, first column, cells)
    that `flush` writes whole; ``cells`` and ``values`` are single cells, which
    ride the graph's own scatter. ``streams`` is each resource's stream, by
    resource key. ``held`` lists unapplied verify corrections by owner, request
    and stream label (`ResidentHooks.resident_held`). A comparison of a stream
    with a pending correction leaves its device length alone."""

    __slots__ = ("streams", "rows", "cells", "values", "kv_len", "repeats", "held")

    def __init__(
        self, streams: Mapping[str, ResidentStream], repeats: int = 1,
        held: Mapping[str, Mapping[int, frozenset[str]]] = MappingProxyType({}),
    ):
        self.repeats = repeats
        self.streams = streams
        self.held = held
        self.rows: list[tuple[int, int, list[int]]] = []
        self.cells: list[int] = []
        self.values: list[int] = []
        # each KV pool's stored lengths of the rows being compared, in their order, for the owners after it
        self.kv_len: dict[str, np.ndarray] = {}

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
    # rows this plan compared with the host, writing the cells that differ (`ResidentPlanner._sync`)
    synced: set[int]
    # each KV pool's (rows, pages after the step) of its crossings, for `resident_advance`
    crossed: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # how many replays the step runs (`StepContext.repeats`)
    repeats: int = 1
    # the touches its comparison took in (`ResidentPlanner.touch`): a pre-plan is promoted only if none of its rows
    # has been touched since
    touches: int = 0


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
    # the resources the walk's step declares, which alone gather and commit in its graph: the runner plans no other
    # (`StepRunner._keys_for`), so another owner of the node, an attention read on prefill only say, has nothing here
    active: frozenset[str] = frozenset()
    # each KV pool's table of each of its groups, by resource key (`kv.resident.GroupTable`), for attention that reads
    # a group's pages itself: the first group's block table, then each window group's ring
    group_tables: dict[str, tuple[GroupTable, ...]] = field(default_factory=dict)
    # How each attention read its pages: off the tables alone, or through a
    # host plan of the step. Nothing plans this capture's steps only if none needed one.
    reads_tables: bool = False
    host_planned: bool = False
    # KV pools an attention plans on the host off their lengths alone, its graph building the page arrays, and those
    # an attention reads the page ids of off the host plan. A pool's plan holds lengths only where no attention over
    # it in this capture reads its page ids (`ResidentPlanner.lengths_only`).
    lengths_only: set[str] = field(default_factory=set)
    host_pages: set[str] = field(default_factory=set)


class ResidentPlanner:
    """One node's request slots, tables and per-step rows.

    Slots are a cache, not something a request can run out of. Every cell of a
    row mirrors host state, so a request can lose its slot whenever no step needs
    it, and it takes another, its row written whole, when it next runs.
    ``2 * max_bs`` slots, ``max_bs`` being the widest capture of a resident walk,
    always hold a step, on every rank and whatever the commit timing: a slot is
    free, cooling or held, and a step can take any of them but its own rows, at
    most ``max_bs``, and those of the one earlier step that may still commit, at
    most ``max_bs``. A node that verifies keeps a third batch for replayed
    rows awaiting correction. Every resident KV verify admits the same verifying
    pools (`capture_step`), so at lag 1 it retires the previous batch across all
    of them. At lag 2 every resident step uses the same streams (`ahead_refusal`)
    and its admit leaves only the last batch outstanding. Slot numbers are
    private to a rank's planner, and no collective reads one.

    The host's copy of the narrow cells (`mirror`) is what the device holds,
    where the host knows it (a KV length under a verify correction runs ahead by
    the entries the correction drops, `KVResidentTables`), and `_UNKNOWN` where it
    doesn't: a new tenant's row, a plan that never ran, a step that failed. No
    host value equals it, so the next comparison writes the cell.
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
        # the resource key that bound each table
        self._owner_of: list[str | None] = []
        # The KV pools whose stored lengths a capture gathers, each with its count of outstanding replays by slot.
        self._length_keys: dict[str, np.ndarray] = {}
        self._verify_pools: tuple[str, ...] = ()
        # block table columns a row of one step can gain, at most, over the KV pools
        self._new_cols = 1
        self._store: torch.Tensor | None = None
        # columns of the one-cell tables, which the planner mirrors and compares (`_sync`)
        self.narrow_cols = 0
        self._buffers: dict[tuple[BucketKey, int], ResidentBuffers] = {}
        # each bucket's streams, from its captures: only the resources the bucket's step declares, which alone have
        # their rows compared, staged and advanced on its steps
        self._set_of: dict[BucketKey, StreamSet] = {}
        # every distinct StreamSet, by its streams' (resource key, label, reads, span). Under one, every row is always
        # its; under more, a row a step of another runs is compared with the host for it (`_build`)
        self._sets: dict[frozenset, StreamSet] = {}
        self._binding: str | None = None
        # captures (bucket, slot) whose steps need no host plan at all. Each slot's capture decides for itself: an
        # attention's kernel may differ between the slots of one bucket (`FlashInferManager._block_wrapper`)
        self.host_plan_free: set[tuple[BucketKey, int]] = set()
        # walk -> the step its captures declare, for the load-time repeat check
        self.captured_steps: dict[str, SubmoduleStep] = {}
        # (bucket, slot, pool) whose attentions in that capture all read the pool's pages off the tables: the pool's
        # KV plan hands them host lengths and no page indices
        self.lengths_only: set[tuple[BucketKey, int, str]] = set()

        self._lock = threading.Lock()
        # rid -> slot. Handle-keyed: `release` purges it.
        self._slot_of: dict[int, int] = {}
        self._free: list[int] = list(range(self.max_slots - 1, TRASH_SLOT, -1))
        # (slot, seq of the last step that read it), freed under a step not yet committed
        self._cooling: list[tuple[int, int]] = []
        self._last_read = np.zeros(self.max_slots, dtype=np.int64)
        # Handle-keyed, like `_slot_of`. Rows whose state something other than their resident steps changed since
        # their last plan (`touch`), and how many touches there have been, so a steady batch checks nothing.
        self._touched: set[int] = set()
        self._touches = 0
        self._seen_touches = 0
        # Handle-keyed. The streams each request's row was last compared for (`_sync`). Its resident steps since kept
        # it in step on those; a stream of another set may have moved without it (a KV stream a step of positions'
        # offset over it didn't run), so a row that runs another set is compared again.
        self._row_set: dict[int, StreamSet] = {}
        # the last plan's streams, which a steady batch's rows all hold
        self._last_set: StreamSet | None = None
        self._plan_seq = 0
        self._committed_seq = 0
        self._commits = 0
        self._staged: ResidentPlan | None = None
        # the last batch's rows, so a steady batch skips the per-row lookup
        self._last_rids: tuple[int, ...] | None = None
        self._last_slots: np.ndarray | None = None

        for key, resource in resources.items():
            self._binding = key
            resource.bind_resident(self, key)
        self._binding = None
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
        self._owner_of.append(self._binding)
        return table

    def length_table(self, key: str, awaiting: np.ndarray, new_cols: int = 1) -> ResidentTable:
        """KV pool ``key``'s table of stored lengths, which each capture
        gathers into a buffer of its own (`ResidentBuffers.kv_len`).
        ``awaiting`` counts replay corrections per slot under the planner lock.
        ``new_cols``: the block table columns a row of one step can gain."""
        self._length_keys[key] = awaiting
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
        # What the device holds in each slot's narrow cells, as of the steps planned so far: zeros, as the store
        # starts, and `_UNKNOWN` where a plan that never ran wrote. A KV pool's length cells advance with its steps,
        # by its own rule (`KVResidentTables.advance`).
        self._mirror = np.zeros((self.max_slots, self.narrow_cols), dtype=np.int64)
        logger.info(
            "resident planning on %s: %d slots of %d cells, %.1f MiB, walks %s",
            self.node, self.max_slots - 1, stride, self._store.nbytes / 2**20, sorted(self.walks),
        )

    @property
    def store(self) -> torch.Tensor:
        return self._store

    def mirror(self, table: ResidentTable) -> np.ndarray:
        """The host's copy of a narrow table's cells as the device holds them, by slot: a view, which an owner whose
        cells the graph advances moves by the same rule."""
        if table.width != 1:
            raise ValueError("only a narrow table's cells are mirrored by the planner")
        return self._mirror[:, table.col]

    def covers(self, bucket: BucketKey) -> bool:
        return bucket.graph_walk in self.walks

    def host_planned(self, walk: str) -> list[tuple[BucketKey, int]]:
        """The captures (bucket, slot) of ``walk`` whose steps still plan a resource on the host (`host_plan_free`):
        a step planned ahead replays any slot of its bucket, so every one must qualify."""
        return sorted((key for key in self._buffers if key[0].graph_walk == walk and key not in self.host_plan_free),
                      key=repr)

    # Slots

    def slot_of(self, rid: int) -> int | None:
        return self._slot_of.get(rid)

    def _take_slots(self, n: int, seq: int, current: Sequence[int | None] = ()) -> list[int]:
        """``n`` slots for the new rows of plan ``seq``, keeping its own rows
        (``current``). Caller holds the lock. A slot is taken only once the
        last step that read it has committed, or can't: until then that step's
        commit still advances the slot's host lengths. A step is planned behind
        the commit of the one before it, so only the newest earlier plan can
        still be waiting on one, however many before it never ran."""
        settled = max(self._committed_seq, seq - 2)
        ready = [slot for slot, read in self._cooling if read <= settled]
        free = self._free
        # Check capacity before changing any list. A failed displacement must leave even a smaller retry its slots.
        short = n - len(free) - len(ready)
        displaced = self._displace(short, settled, current) if short > 0 else []
        if ready:
            self._cooling = [(slot, read) for slot, read in self._cooling if read > settled]
            free.extend(ready)
        return [free.pop() for _ in range(n - len(displaced))] + displaced

    def _displace(self, n: int, settled: int, current: Sequence[int | None] = ()) -> list[int]:
        """The slots of the ``n`` least recently run requests. Each loses its
        slot and takes another when it next runs; the slot's host mirrors go to
        the new tenant. Ordered by plan, not by clock or slot number, and a
        step's rows in the order they took their slots, so a rank with the same
        history picks the same requests. Nothing depends on that: a displaced
        row is host state and one H2D, and no collective sees it."""
        held = self._slot_of
        indices = np.fromiter(held.values(), dtype=np.int64, count=len(held))
        open_mask = self._last_read <= settled
        open_mask[[slot for slot in current if slot is not None]] = False
        # A replay's length lives only in its slot until its correction applies. An eager step never wrote the
        # slot, so its host correction can still apply at the pool's next admit even if the slot is gone.
        if self.max_span > 1:
            for awaiting in self._length_keys.values():
                open_mask &= awaiting == 0
        open_rows = np.flatnonzero(open_mask[indices])
        if open_rows.size < n:
            raise RuntimeError(
                f"resident planning on {self.node}: {n} rows found no slot among {self.max_slots - 1}, "
                f"{open_rows.size} of the {len(held)} held open. "
                "A step's rows, those of the plan behind it and those of the step whose correction is held can't "
                "hold them all, so the slot accounting is wrong"
            )
        rids = list(held)
        slots = []
        reads = self._last_read[indices[open_rows]]
        for i in open_rows[np.argsort(reads, kind="stable")][:n].tolist():
            rid = rids[i]
            slots.append(held.pop(rid))
            self._touched.discard(rid)
            self._row_set.pop(rid, None)
        return slots

    def release(self, rid: int) -> None:
        """The request is gone, or offloaded: a reload takes a slot as a new request does.
        Its slot cools until the last step that read it has committed; on the
        device the row is only read again behind that step, by stream order."""
        with self._lock:
            self._touched.discard(rid)
            self._row_set.pop(rid, None)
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

    def touch(self, rid: int) -> None:
        """Something other than ``rid``'s resident steps may have changed its state: its next plan compares its row
        with the host's (`_sync`). An owner whose wide table's columns changed under it forgets them first (as
        `KVResidentTables.forget` does), since the planner compares only the narrow cells."""
        if rid in self._slot_of:
            with self._lock:
                self._touch(rid)

    def _touch(self, rid: int) -> None:
        """`touch`, under the lock."""
        if rid in self._slot_of:
            self._touched.add(rid)
            self._touches += 1

    # The step

    def _cells_width(self, bs: int) -> int:
        """Single-cell writes a step of ``bs`` rows can queue: a row's narrow
        cells that differ from the host's (`_sync`), and its new columns per KV
        pool."""
        return (self.narrow_cols + self._new_cols * max(1, len(self._length_keys))) * bs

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
        sset = self._set_of[lease.bucket]
        if sset.verify_pools:
            self._check_verify_rows(step, ctx, sset)
        key = (rids, lease.bucket, lease.slot)
        staged = self._staged
        if staged is not None:
            self._staged = None
            if not ctx.is_preplan and staged.key == key and staged.commits == self._commits:
                with self._lock:
                    # a row touched since its comparison would replay what it held then
                    fresh = staged.touches == self._touches or self._touched.isdisjoint(rids)
                if fresh:
                    ctx.resident_plan = staged
                    return
            # the step it was for never ran, something ran first, or a row of it changed
            self._restore(staged)
        plan = self._build(rids, key, sset, ctx)
        ctx.resident_plan = plan
        if ctx.is_preplan:
            self._staged = plan

    def _check_verify_rows(self, step: SubmoduleStep, ctx, sset: StreamSet) -> None:
        """The graph advances every real slot. RewindRun must hold a correction for each, in that same order."""
        shared = None
        padded = ctx.padded_request_ids
        for key in sset.verify_pools:
            stream = sset.streams[key]
            part = step.get(key)
            if part is None or (key in step.state and not step.state[key].verify):
                raise ValueError(f"resident verify on {self.node}: replay must verify KV pool {key!r}")
            segments = part.segments
            label, span = stream.label, stream.span
            # Arrays normally share the step's segments. Check those rows once per common layout.
            if segments is step.segments and shared is not None and label == shared.label and span == shared.span:
                continue
            if segments is None or not len(ctx.request_ids) <= len(segments) <= len(padded):
                raise ValueError(
                    f"resident verify on {self.node}: KV pool {key!r} must cover all {len(ctx.request_ids)} real "
                    f"rows in order, got {len(segments or ())} segments"
                )
            for rid, (request, actual_label, actual_span) in zip(padded, segments, strict=False):
                if request != rid or actual_label != label or actual_span != span:
                    raise ValueError(
                        f"resident verify on {self.node}: KV pool {key!r} expected {(rid, label, span)} in "
                        f"replay order, got {(request, actual_label, actual_span)}"
                    )
            if segments is step.segments:
                shared = stream

    def drop_stage(self) -> None:
        """The pages a pre-plan's stage names were given back (a refused admit,
        an abandoned pre-plan): a retry over the same rows reserves its own, so
        it plans afresh instead of promoting cells that name the old ones."""
        staged, self._staged = self._staged, None
        if staged is not None:
            self._restore(staged)

    def fail(self, plan: ResidentPlan) -> None:
        """``plan``'s step raised between its plan and its commit (`Engine._drive_step`): the device holds what it
        ran of the step, its writes, its replays' advances or neither, and the host can't say which. Its rows' narrow
        cells are unknown and each is compared with the host at its next plan, a whole-row write. A row holding a
        verify correction kept its length on the device alone, so it keeps none (`KVResidentTables.rows` refuses it);
        its batch fails, and the request with it. A wide table's owner adds columns only at commit, so those hold."""
        with self._lock:
            if plan.seq <= self._committed_seq:
                return
            self._mirror[plan.slots] = _UNKNOWN
            for rid in plan.rids:
                self._touch(rid)
        buffers = self._buffers.get(plan.key[1:])
        if buffers is not None:
            buffers.staged = None

    def _restore(self, plan: ResidentPlan) -> None:
        """Hand back the rows of a plan that won't run: it wrote nothing but its
        staging. The narrow cells it would have written hold what they did, which
        isn't known, and the rows it compared are compared again. A wide table's
        owner adds the columns a row holds only at commit, to a row still on the
        committed step's stream (`KVResidentTables.advance`), so what it holds
        stays true whichever plan runs. The next plan stages its row again, even an
        equal one: this one's copy is on the plan stream, and the replacing step
        waits on no event for it."""
        narrow, stride = self.narrow_cols, self._stride
        with self._lock:
            for slot, col, cells in plan.writes.rows:
                if col < narrow:
                    self._mirror[slot, col: min(col + len(cells), narrow)] = _UNKNOWN
            for cell in plan.writes.cells:
                slot, col = divmod(cell, stride)
                if col < narrow:
                    self._mirror[slot, col] = _UNKNOWN
            for rid in plan.synced:
                self._touch(rid)
        buffers = self._buffers.get(plan.key[1:])
        if buffers is not None:
            buffers.staged = None

    def held(self) -> dict[str, Mapping[int, frozenset[str]]]:
        """The requests with unapplied corrections, each with its streams' labels, by the resource key of the
        owner holding them (`ResidentHooks.resident_held`). Asked outside the planner's lock, since an owner takes its
        own."""
        return {key: more for key, resource in zip(self._keys, self._owners, strict=True)
                if (more := resource.resident_held())}

    def _steady(self, rids: tuple[int, ...], sset: StreamSet) -> bool:
        """The last plan's rows on its streams, which nothing has touched since: each holds what the host does."""
        return rids == self._last_rids and sset is self._last_set and self._touches == self._seen_touches

    def _rows(
        self, rids: tuple[int, ...], sset: StreamSet, held_by: Mapping[str, Mapping[int, frozenset[str]]] | None,
    ) -> tuple[set[int], np.ndarray, int, int]:
        """`_build`'s look at its rows, under the lock: the rows to compare with the host, each row's slot (a new row
        takes one, its last tenant's cells unknown), the plan's seq and the touches it takes in. ``held_by`` is None
        for a batch that was steady when `_build` looked: a touch since is the next plan's, as one racing this plan
        would be, and stays in `_touched`."""
        if held_by and sset.leans_on and len(self._sets) > 1:
            # A row switching streams is compared with the host. A KV pool leaves a length it holds a correction of
            # as the device has it (`ResidentWrites.held`), but a resource computing its cells from that length would
            # take the host's, which runs ahead. Streams that read no such length switch freely.
            row_set = self._row_set
            leaned = [rows for key, rows in held_by.items() if key in sset.leans_on]
            stuck = [rid for rid in rids if row_set.get(rid) is not sset and any(rid in rows for rows in leaned)]
            if stuck:
                # `ahead_refusal` keeps a node from planning its verify steps ahead where this can happen
                raise ValueError(
                    f"resident planning on {self.node}: requests {stuck} run the streams {_signature(sset)} while "
                    "they hold verify corrections of the lengths these compute from, which only the device has"
                )
        steady = held_by is None or self._steady(rids, sset)
        seq = self._plan_seq + 1
        if rids == self._last_rids:
            slots = self._last_slots
        else:
            get = self._slot_of.get
            row = [get(rid) for rid in rids]
            if None in row:
                new = [i for i, slot in enumerate(row) if slot is None]
                # A length these streams read or compute from, held: its pool's admit before this plan applied every
                # correction due, so one left waits for counts still to land, the device's length the only true one.
                # Another pool's applies at its own next admit, ahead of the plan that first reads it on the new slot.
                read = [rows for key, rows in (held_by or {}).items() if key in sset.streams or key in sset.leans_on]
                lost = [rids[i] for i in new if any(rids[i] in rows for rows in read)]
                if lost:
                    raise RuntimeError(
                        f"resident planning on {self.node}: requests {lost} hold verify corrections of lengths these "
                        "streams read, not applied yet, and have no slot, so their device lengths, the only true ones, "
                        "are gone"
                    )
                taken = self._take_slots(len(new), seq, row)
                # the last tenant's cells, which a correction it never applied or a step that failed may have left
                # unlike the host's copy: the row is written whole
                self._mirror[taken] = _UNKNOWN
                for i, slot in zip(new, taken, strict=True):
                    row[i] = self._slot_of[rids[i]] = slot
                    # a wide table's columns name the last tenant's pages
                    for resource in self._owners:
                        resource.resident_vacate(slot)
                    self._touch(rids[i])
            slots = np.array(row, dtype=np.int64)
            self._last_rids, self._last_slots = rids, slots
        synced: set[int] = set()
        if not steady:
            touched = self._touched
            if touched:
                synced = touched.intersection(rids)
                touched -= synced
            row_set = self._row_set
            if len(self._sets) > 1:
                # a row that ran other streams last: one of these may have moved without it
                synced.update(rid for rid in rids if row_set.get(rid) is not sset)
            for rid in synced:
                row_set[rid] = sset
            self._last_set = sset
            self._seen_touches = self._touches
        self._plan_seq = seq
        self._last_read[slots] = seq
        return synced, slots, seq, self._seen_touches

    def _build(self, rids: tuple[int, ...], key: tuple, sset: StreamSet, ctx) -> ResidentPlan:
        lease = ctx.slot_lease
        streams = sset.streams
        laps = PhaseLaps(f"{ctx.plan_phase}.resident.")
        # Ask about held corrections outside the lock, since an owner takes its own. A steady batch neither
        # compares rows nor takes slots, so it needs no lookup.
        held_by = None
        while True:
            if held_by is None and not self._steady(rids, sset):
                held_by = self.held()
            with self._lock:
                if held_by is None and not (rids == self._last_rids and sset is self._last_set):
                    # a release between the two looks: ask again
                    continue
                synced, slots, seq, touches = self._rows(rids, sset, held_by)
                compared = list(synced)
                slot_of = self._slot_of
                compared_slots = np.fromiter((slot_of[rid] for rid in compared), dtype=np.int64, count=len(compared))
            break
        writes = ResidentWrites(streams, ctx.repeats, held_by or MappingProxyType({}))
        plan = ResidentPlan(key, rids, slots, seq, self._commits, writes, synced, repeats=ctx.repeats, touches=touches)
        laps.lap("rows")
        try:
            if compared:
                self._sync(compared, compared_slots, plan.writes)
            laps.lap("syncs")
            buffers = self.buffers(lease.bucket, lease.slot)
            if buffers.staged is not slots:
                self._stager.copy_(buffers.slots, slots, pad_value=TRASH_SLOT)
                buffers.staged = slots
            laps.lap("slot_row")
            for resource in self._active(streams):
                resource.resident_stage(plan)
            laps.lap("stage")
            self._stage_cells(plan, buffers)
            laps.lap("cells")
        except BaseException:
            # nothing wrote these rows, so the next step that reads them must
            self._restore(plan)
            raise
        return plan

    def _sync(self, rids: list[int], slots: np.ndarray, writes: ResidentWrites) -> None:
        """Compare the rows of ``rids`` (at ``slots``) with the host's state for the step's resources
        (``writes.streams``), and queue the narrow cells that differ from what the device holds. Each resource sets
        its cells of every row from the host (`ResidentHooks.resident_rows`) over what the device holds; one that
        leaves a cell, as a KV pool leaves a length only the device knows, writes nothing there. An owner of a wide
        table brings its columns up itself (`resident_rows`, then `resident_stage`). Another resource's cells are
        left as they are.

        A step of one replay takes them as single cells on the graph's scatter, where its capture has one (a KV pool's
        crossings need it), so a few changed cells flush nothing. A step that repeats takes them as runs, written once
        ahead of its replays, since the scatter replays with the graph and the graph advances a length cell.

        Only the cells written move in the host's copy: a pre-plan can run beside the last step's commit, whose
        advance moves a length cell this leaves, and a plan that commit overtakes never runs (`_restore`)."""
        keys = writes.streams
        held = self._mirror[slots]
        rows = held.copy()
        for key, resource in zip(self._keys, self._owners, strict=True):
            if key in keys:
                resource.resident_rows(rids, slots, rows, writes)
        at, col = np.nonzero(rows != held)
        if not at.size:
            return
        values = rows[at, col]
        slot = slots[at]
        if writes.repeats == 1 and self._length_keys:
            writes.cells.extend((slot * self._stride + col).tolist())
            writes.values.extend(values.tolist())
        else:
            # runs over consecutive columns of a row: nonzero's order is row-major
            breaks = np.flatnonzero((np.diff(at) != 0) | (np.diff(col) != 1)) + 1
            for start, end in zip([0, *breaks.tolist()], [*breaks.tolist(), at.size], strict=True):
                writes.run(int(slot[start]), int(col[start]), values[start:end].tolist())
        self._mirror[slot, col] = values

    def _stage_cells(self, plan: ResidentPlan, buffers: ResidentBuffers) -> None:
        """One copy, on the plan stream: the graph scatters these first thing."""
        cells = plan.writes.cells
        if not cells and not buffers.dirty:
            return
        n = buffers.cells.shape[1]
        staged = np.zeros(2 * n, dtype=np.int64)
        staged[: len(cells)] = cells
        staged[n: n + len(cells)] = plan.writes.values
        # clean only once a clear is issued: a copy that raises may leave the last step's cells, or part of these
        buffers.dirty = True
        self._stager.copy_(buffers.cells, staged)
        buffers.dirty = bool(cells)

    def flush(self, plan: ResidentPlan) -> None:
        """The runs `plan` writes, on the step's stream: behind every earlier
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
        for resource in self._active(plan.writes.streams):
            resource.resident_advance(plan)
        self._committed_seq = plan.seq

    def note_foreign_step(self, step: SubmoduleStep, ctx) -> None:
        """A host-planned step of another node sharing these tables' resources:
        a row of this planner's that it names is touched as one of this node's
        own host steps would touch it. No pre-plan can be staged here, since the
        step commits before its commit event, and the plan thread pre-plans the
        next step only after that event."""
        if self._slot_of:
            self._note_host_step(step, ctx)

    def _note_host_step(self, step: SubmoduleStep, ctx) -> None:
        """A host-planned step moved its rows without their tables: each row it names is touched, whatever the step
        did to it, and its next plan compares it with the host (`_sync`)."""
        del ctx
        slotted = self._slot_of
        if not slotted:
            return
        named = {
            seg.request_id
            for segments in (step.segments, *(resource_step.segments for resource_step in step.steps.values()))
            for seg in segments or ()
        }
        with self._lock:
            for rid in named:
                self._touch(rid)

    # The capture

    def capture_step(self, bucket: BucketKey, slot: int, step: SubmoduleStep) -> CapturedResidentStep:
        """Record one stream per resource. Each row reads the stream or appends
        one token or a fixed-span verify block. Every verifying KV pool must
        cover the real rows in replay order on its captured stream and span."""
        if step is None:
            raise ValueError(f"resident walk {bucket.graph_walk!r} on {self.node} declares no step")
        streams = self._declared_streams(bucket, step)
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
        # In pool registration order. Independently verifying pools could each pin a different batch until
        # their next admit, exhausting the slots even with synchronous verification.
        verifying = tuple(
            key for key in self._length_keys if key in streams and streams[key].span > 1 and not streams[key].reads
        )
        if verifying and self._verify_pools and verifying != self._verify_pools:
            raise ValueError(
                f"resident walk {bucket.graph_walk!r} on {self.node} verifies {verifying}. An earlier capture "
                f"verifies {self._verify_pools}. Resident verify steps must verify the same KV pools so the "
                "next verify admits all pools holding the previous batch's corrections"
            )
        self._set_of[bucket] = sset = self._stream_set(bucket, slot, streams, verifying)
        buffers = self.buffers(bucket, slot)
        if verifying:
            self._verify_pools = verifying
        for key in verifying:
            if key not in buffers.advance:
                # zero until the pool's settle writes it (`KVManager.resident_settle`), which a verify step's capture
                # must call; one a pool, since two arrays may keep different counts
                buffers.advance[key] = torch.zeros(bucket.bs, dtype=torch.long, device=self.device)
        self.captured_steps[bucket.graph_walk] = step
        return CapturedResidentStep(
            bucket, slot, buffers.slots, buffers, self._store, sset.streams, active=frozenset(step.keys()),
        )

    def _declared_streams(self, bucket: BucketKey, step: SubmoduleStep) -> dict[str, ResidentStream]:
        """The stream on ``bucket``'s steps of each resource the step declares (no other's rows are written, staged or
        advanced on them): the label of its own segments, or of the step's when it names none, and whether every row
        appends the same entries to it (1, or a verify step's block of at most `max_span`) or only reads it (span
        0)."""
        streams = {}
        for key in self._keys:
            resource_step = step.steps.get(key)
            if resource_step is None:
                continue
            segments = resource_step.segments or step.segments or ()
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

    def _stream_set(
        self, bucket: BucketKey, slot: int, streams: dict[str, ResidentStream], verifying: tuple[str, ...],
    ) -> StreamSet:
        """The one StreamSet of ``streams``, each resource's stream by its label, reads and span, which every capture
        of ``bucket`` must declare."""
        sig = frozenset((key, stream.label, stream.reads, stream.span) for key, stream in streams.items())
        found = self._sets.get(sig)
        held = self._set_of.get(bucket)
        if held is not None and held is not found:
            raise ValueError(
                f"resident walk {bucket.graph_walk!r} on {self.node}: slot {slot} of bucket {bucket} declares the "
                f"streams {sorted(sig)}, and an earlier slot of it {_signature(held)}: a step planned ahead replays "
                "any slot of its bucket"
            )
        if found is None:
            owner = dict(zip(self._keys, self._owners, strict=True))
            found = self._sets[sig] = StreamSet(
                streams,
                frozenset((key, stream.label) for key, stream in streams.items()),
                any(stream.span > 1 and not stream.reads for stream in streams.values()),
                verifying,
                frozenset(dep for key in streams for dep in owner[key].depends_on() if dep in self._length_keys),
            )
        return found

    def ahead_refusal(self) -> str | None:
        """Why this node's verify steps can't be planned ahead of the last one's counts (`Engine._plan_verify_ahead`),
        or None. Its captures declare another stream set beside a verify step's: a row switching between them is
        compared with the host, which learns a verify step's lengths only at the admit its counts land by, and a step
        planned ahead runs its plan before that admit. A position's offset over such a length has no value the host
        can write. Planned once the last step's counts are in, a correction applies at the next admit on its pool,
        and a step on streams that compute from no pool's length runs before it (`_rows`)."""
        sets = list(self._sets.values())
        if len(sets) < 2 or not any(s.verifies for s in sets):
            return None
        return (f"its resident captures declare the stream sets {sorted(_signature(s) for s in sets)}, one of them a "
                "verify step's, and a row switching between them needs the lengths only the last step's counts give")

    def _active(self, keys: Collection[str]) -> Iterator[Resource]:
        """The owners of ``keys``: a step's resources, which alone gather, commit, stage and advance on it."""
        return (resource for key, resource in zip(self._keys, self._owners, strict=True) if key in keys)

    def gather(self, step: CapturedResidentStep) -> None:
        if self._length_keys:
            # before the owners' reads: the narrow cells a comparison changed, and a crossing row's new column, which
            # its write goes to. Only a capture over a KV pool has the scatter, and a plan for one that hasn't writes
            # runs (`_sync`).
            scatter_cells(self._store, step.buffers.cells)
        for resource in self._active(step.active):
            resource.resident_gather(step)
        if step.reads_tables and not step.host_planned:
            self.host_plan_free.add((step.bucket, step.slot))
        self.lengths_only.update((step.bucket, step.slot, pool) for pool in step.lengths_only - step.host_pages)

    def commit_in_graph(self, step: CapturedResidentStep) -> None:
        for resource in self._active(step.active):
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
