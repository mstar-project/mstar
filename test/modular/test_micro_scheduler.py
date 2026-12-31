"""MicroScheduler batching, backlog and fairness.

The scheduler cuts a ready set down to one step and keeps the rest in a
backlog. Three things have to hold across that split:

* the cap covers the whole batch the caller will run, including rows it
  already has (the speculation path merges continuing rids with fresh ones);
* a backlogged chunk is re-checked before it goes out again — after a KV OOM
  the pages it needs may be gone, and it must not skip the hold backoff;
* every batch handed out counts as scheduling its (node, walk), or round-robin
  stops rotating.
"""

from __future__ import annotations

import collections
import itertools
import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest

from mstar.engine.chunking import ChunkingManagement, ChunkRange
from mstar.engine.resources import Residency
from mstar.engine.resources.step import (
    FULL_ADMIT_NOT_READY,
    FULL_ADMIT_OK,
    FULL_ADMIT_QUEUED,
    AdmitOutcome,
    AdmitRuntimeError,
    FullAdmitOutcome,
)
from mstar.graph.runtime.base import (
    ColumnarEdgeSpecs,
    PopRidsOutput,
    ReadyNodeSpec,
    RequestWalks,
)
from mstar.model.submodule_base import InputSeqLenInfo, StepOrder
from mstar.testing_utils.worker import bound, make_scheduler
from mstar.utils.containers import ParallelList
from mstar.worker.batch_builder import (
    BatchBuildRequest,
    BatchBuildResult,
    FairShareBatchBuilder,
    FIFOBatchBuilder,
    LineOrder,
    StepCandidates,
    StepPick,
    fill_token_budget,
)
from mstar.worker.micro_scheduler import MicroScheduler, MidPrefillRow, ScheduledBatch


def _edge_block(rids) -> ColumnarEdgeSpecs:
    """One ready input per rid, so the split / drop paths that re-slice the
    columns have something to re-slice."""
    block = ColumnarEdgeSpecs.empty()
    for i, rid in enumerate(rids):
        block.add(rid, "token", [i + 1], False)
    return block

NODE = "LLM"
WALK = "decode"


class _Queue:
    def __init__(self, rids, node=NODE):
        self._ready = {rid: {node} for rid in rids}

    def get_ready_node_names(self):
        return {rid: set(names) for rid, names in self._ready.items()}

    def pop_ready_nodes(self, rid, node_names):
        if rid not in self._ready:
            return []
        self._ready.pop(rid)
        return [SimpleNamespace(name=node_names[0])]


class _Runtime:
    """Graph-level ready scan, over the manager's queues.

    The real runtime owns the queues; this stand-in reads the manager's.
    """

    def __init__(self, manager: _Manager):
        self._manager = manager

    # what the worker constructs the real runtime with
    combined_walk_of: dict = {}

    @staticmethod
    def get_rid_handle(wire_rid):
        return wire_rid

    @staticmethod
    def get_rid_string(handle):
        return handle

    def _names(self, target, node_name, walk):
        return target[0] == node_name and target[1] in (
            walk, self.combined_walk_of.get((node_name, walk)),
        )

    def _scan(self, exclude_rids, target, exclude_target):
        for queue in self._manager.queues.values():
            for rid, node_names in queue.get_ready_node_names().items():
                if rid in exclude_rids \
                        or rid not in self._manager.per_request_info:
                    continue
                walk = self._manager.walk_of(rid)
                for node_name in node_names:
                    if target is not None and not self._names(target, node_name, walk):
                        continue
                    if exclude_target is not None \
                            and self._names(exclude_target, node_name, walk):
                        continue
                    yield node_name, walk, rid

    def get_ready_nodes(self, exclude_rids, target=None, exclude_target=None):
        grouped: dict[tuple[str, str], list] = {}
        for node_name, walk, rid in self._scan(
            exclude_rids, target, exclude_target,
        ):
            grouped.setdefault((node_name, walk), []).append(rid)
        return [
            ReadyNodeSpec(node_name, walk, rids)
            for (node_name, walk), rids in grouped.items()
        ]

    def has_ready_excluding(self, exclude_rids, exclude_target=None):
        for _ in self._scan(exclude_rids, None, exclude_target):
            return True
        return False

    def get_worker_graph_id_for_node(self, node_name, graph_walk):
        del node_name, graph_walk
        return "wg0"

    def pop_rids(self, node_name, graph_walk, request_ids, check_ready=False):
        return self.pop_walk_rids(
            node_name, RequestWalks(request_ids, [graph_walk], [0] * len(request_ids)),
            check_ready,
        )

    def pop_walk_rids(self, node_name, rows, check_ready=False):
        self._manager.pops.append((tuple(rows.walks), list(rows.rids)))
        assert all(
            self._manager.walk_of(r) == rows.walks[w]
            for r, w in zip(rows.rids, rows.walk_idx, strict=True)
        ), "each rid pops under its own walk's worker graph"
        queue = self._manager.queues["wg0"]
        if check_ready:
            ready = queue.get_ready_node_names()
            for rid in rows.rids:
                if node_name not in ready.get(rid, ()):
                    return None
        rids, wg_ids, walk_idx = [], [], []
        for rid, w in zip(rows.rids, rows.walk_idx, strict=True):
            if queue.pop_ready_nodes(rid, [node_name]):
                rids.append(rid)
                wg_ids.append("wg0")
                walk_idx.append(w)
        signals = tuple((f"out_{walk}",) for walk in rows.walks)
        return PopRidsOutput(
            wg_ids=ParallelList(rids, wg_ids),
            input_edges=_edge_block(rids),
            output_signals=signals[0],
            rid_walk_idx=walk_idx,
            walk_output_signals=signals,
        )

    def get_output_signals(self, node_name, graph_walk):
        del node_name
        return [f"out_{graph_walk}"]

    def get_nodes(self, node_name, rids, wg_ids):
        del wg_ids
        return [SimpleNamespace(name=node_name) for _ in rids]

    def push_back_node(self, node_name, rids, wg_ids):
        del wg_ids
        queue = self._manager.queues["wg0"]
        for rid in rids:
            queue._ready.setdefault(rid, set()).add(node_name)

    def set_loop_caps(self, node_name, rids, graph_walks, loop_names, caps):
        del node_name, graph_walks
        for rid, name, cap in zip(rids, loop_names, caps, strict=True):
            self._manager.loops.setdefault((rid, name), [0, None])[1] = cap

    def loop_progress(self, node_name, rids, graph_walks, loop_names):
        from mstar.model.submodule_base import CHUNK_LOOP_END

        del node_name, graph_walks
        loops = [self._manager.loops.get((rid, name), [0, None]) for rid, name in zip(rids, loop_names, strict=True)]
        return [c for c, _ in loops], [CHUNK_LOOP_END if cap is None else cap for _, cap in loops]

    def set_in_flight(self, node_name, rids, wg_ids, in_flight):
        del wg_ids
        for rid in rids:
            if in_flight:
                self._manager.in_flight.add((rid, node_name))
            else:
                self._manager.in_flight.discard((rid, node_name))


class _Manager:
    """Stands in for RequestStateManager: one worker graph, one node."""

    def __init__(self, rids, node=NODE, walk=WALK, walks=None):
        self.queues = {"wg0": _Queue(rids, node)}
        self.per_request_info = dict.fromkeys(rids, object())
        self._walk = walk
        # rid -> real walk, overriding ``walk``
        self.walks = dict(walks or {})
        self.pops: list = []
        self.runtime = _Runtime(self)
        # (rid, node) pairs marked in flight
        self.in_flight: set = set()
        # (rid, loop name) -> [count, cap] of a chunk Loop
        self.loops: dict = {}

    def land(self, batch):
        """``batch``'s chunks land: each moves its row's chunk Loop by its
        stride, and one reaching its cap ends the Loop (a new walk starts the
        count again)."""
        from mstar.model.submodule_base import chunk_loop_name

        for rid, chunk in batch.chunk_ranges.items():
            loop = self.loops.setdefault((rid, chunk_loop_name(batch.node_name, batch.walk_of(rid))), [0, None])
            loop[0] += chunk.stride
            if loop[1] is not None and loop[0] >= loop[1]:
                loop[0] = 0

    def ingest(self, rid, node=NODE):
        """An input landing for a node whose inputs are already satisfied:
        the graph re-readies it unless it is in flight."""
        if (rid, node) not in self.in_flight:
            self.queues["wg0"]._ready.setdefault(rid, set()).add(node)

    def get_partition_for_node(self, node_name):
        del node_name
        return "default"

    def ingested_stream_chunks(self, rid, node_name):
        del node_name
        return getattr(self, "stream_chunks", {}).get(rid, {})

    def get_graph_walk(self, rid, partition):
        del partition
        return self.walk_of(rid)

    def walk_of(self, rid):
        return self.walks.get(rid, self._walk)

    def get_fwd_info(self, rid, partition):
        del partition
        return SimpleNamespace(graph_walk=self.walk_of(rid))


class _Engine:
    def __init__(
        self, max_bs=None, not_ready=frozenset(), unservable=frozenset(),
        groups=None, row_caps=None, offloaded=frozenset(), order=StepOrder.ARRIVAL,
    ):
        self._max_bs = max_bs
        # the submodule's `step_order`
        self.order = order
        # rids whose pages are off the device: ready only once a reload runs
        self.offloaded = set(offloaded)
        self.reloads = []
        # real walk -> rows of it a mixed step may hold
        self._row_caps = dict(row_caps or {})
        self.not_ready = set(not_ready)
        # rids a resource rejects outright, as opposed to "not yet"
        self.unservable = set(unservable)
        # rid -> capture group; a rid not named here has none
        self.groups = dict(groups or {})
        # rids check_ready was asked about, in order
        self.checked = []
        # rid -> the input metadata capture_group was last handed
        self.metadata = {}

    def get_max_rows_in_combined(self, node_name, graph_walk):
        del node_name
        return self._row_caps.get(graph_walk)

    def batch_cap_varies(self, node_name, graph_walk):
        del node_name, graph_walk
        return False

    def get_step_order(self, node_name, graph_walk):
        del node_name, graph_walk
        return self.order

    def get_max_batch_size(self, node_name, graph_walk):
        del node_name
        if isinstance(self._max_bs, dict):
            return self._max_bs.get(graph_walk)
        return self._max_bs

    def step_capacity(self, node_name, graph_walk):
        return None

    def splits_by_capture_key(self, node_name, graph_walk):
        del node_name, graph_walk
        return True

    def get_max_batch_tokens(self, node_name, graph_walk):
        del node_name, graph_walk

    def supports_chunked_prefill(self, node_name, graph_walk):
        del node_name, graph_walk
        return False

    def capture_group(self, node_name, graph_walk, rid, fwd_info, input_metadata=None):
        del node_name, graph_walk, fwd_info
        self.metadata[rid] = input_metadata
        return self.groups.get(rid)

    def residency(self, node_name, rid):
        return Residency.RESIDENT

    def check_ready(self, node_name, rid, fwd_info, allow_reload=True):
        del node_name, fwd_info
        self.checked.append(rid)
        if rid in self.unservable:
            return FullAdmitOutcome(
                AdmitOutcome(
                    ok=False, ready=False,
                    reason=AdmitRuntimeError(f"{rid} is doomed"),
                ),
                "kv",
            )
        if rid in self.not_ready:
            return FULL_ADMIT_NOT_READY
        if rid in self.offloaded:
            if not allow_reload:
                return FULL_ADMIT_NOT_READY
            self.reloads.append(rid)
        return FULL_ADMIT_OK


class _QueuingEngine(_Engine):
    """Queues the rids in ``queued`` until `admit` lets them in, as the runner does."""

    def __init__(self, queued):
        super().__init__()
        self.queued, self.admitted = set(queued), []

    def check_ready(self, node_name, rid, fwd_info, allow_reload=True):
        if rid in self.queued:
            self.checked.append(rid)
            return FULL_ADMIT_QUEUED
        return super().check_ready(node_name, rid, fwd_info, allow_reload)

    def admit(self, rid):
        self.queued.discard(rid)
        self.admitted.append((NODE, rid))

    def admit_waiting(self, published_of):
        admitted, self.admitted = self.admitted, []
        return admitted


def _scheduler(engine: _Engine) -> MicroScheduler:
    return make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: engine),
        parallel_leader_nodes={NODE},
    )


def _admitted(sched: MicroScheduler, *rids) -> MicroScheduler:
    """``sched`` with ``rids`` admitted, as only an admitted request can fail."""
    for rid in rids:
        sched.lifecycle.add(rid, rid)
    return sched


def _clear(rid, sched: MicroScheduler) -> None:
    """A teardown's four clears, by rid in a test where handle and wire id are one."""
    sched.lifecycle.removed(rid, rid)
    sched.clear_rid(rid)
    sched.admission.clear(rid)
    sched.lockstep.clear(rid, rid)


def _next_batch(sched: MicroScheduler, manager: _Manager, **kwargs):
    """Bind the runtime that scans this manager's queues, then schedule.

    The worker installs the runtime once at startup; these tests build a fresh
    manager per call, so the binding happens here instead.
    """
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of
    return bound(sched, manager).next_batch(**kwargs)


def _chain(
    sched: MicroScheduler, manager: _Manager, continuing, target=(NODE, WALK),
    mid_prefill=(), seq_lens=None,
):
    """A speculation chain's step at ``target``: the pick, then the waiting
    rows it takes, as ``Speculator._try_speculate_next`` drives the two.
    ``seq_lens`` estimates the chain's rows' spans for a token budget."""
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of
    # the chain's rows are in flight, but still this worker's requests
    manager.per_request_info.update(dict.fromkeys(continuing, object()))
    chain = bound(sched, manager).pick_chain_step(target, list(continuing), mid_prefill)
    return chain.pick, bound(sched, manager).take_chain_step(chain, len(continuing), seq_lens)


def _chain_rows(n):
    """``n`` rows of a speculation chain, in flight at its target."""
    return [f"c{i}" for i in range(n)]


def _has_ready(sched: MicroScheduler, manager: _Manager, exclude_target=None):
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of
    return bound(sched, manager).has_ready_excluding(exclude_target)


def _batch(rids, node=NODE, walk=WALK) -> ScheduledBatch:
    return ScheduledBatch(
        node_name=node, graph_walk=walk,
        input_edges=_edge_block(rids),
        request_to_worker_graph=dict.fromkeys(rids, "wg0"),
    )


# ── capping ─────────────────────────────────────────────────────────────


def test_an_uncapped_node_takes_the_whole_ready_set():
    """`get_max_batch_size` returns None for a node with no cap; that must
    stay None all the way down rather than becoming an arithmetic operand."""
    sched = _scheduler(_Engine(max_bs=None))

    batch = _next_batch(sched, _Manager([f"r{i}" for i in range(5)]))

    assert len(batch) == 5
    assert not sched.backlog


def test_an_uncapped_chain_keeps_its_rows_and_takes_every_waiting_one():
    sched = _scheduler(_Engine(max_bs=None))

    pick, batch = _chain(sched, _Manager([f"r{i}" for i in range(3)]), ["c0", "c1"])

    assert pick.room is None
    assert len(batch) == 3


def test_the_cap_counts_the_chains_own_rows():
    """The regression: continuing and fresh rids were each capped, their
    union was not, so a merged batch could pass the node's max."""
    sched = _scheduler(_Engine(max_bs=4))
    manager = _Manager([f"r{i}" for i in range(4)])
    sched.note_ran(_batch(["c0", "c1", "c2"]))  # the chain holds the step

    pick, batch = _chain(sched, manager, ["c0", "c1", "c2"])

    assert pick.room + len(batch) == 4
    # the rows the step left are not popped: they wait on their queues
    assert not sched.backlog
    assert len(manager.queues["wg0"].get_ready_node_names()) == 4 - len(batch)


def test_a_chain_that_keeps_its_step_leaves_the_queue_alone():
    """Under ARRIVAL the rows holding the step keep it. The waiting rows stay
    queued rather than being parked in a backlog the chain cannot drain."""
    sched = _scheduler(_Engine(max_bs=4, order=StepOrder.ARRIVAL))
    manager = _Manager([f"r{i}" for i in range(2)])
    continuing = [f"c{i}" for i in range(4)]
    sched.note_ran(_batch(continuing))

    pick, batch = _chain(sched, manager, continuing)

    assert (pick.room, batch) == (4, None)
    assert sched.backlog == {}
    assert set(manager.queues["wg0"]._ready) == {"r0", "r1"}


def test_a_fully_drained_ready_set_leaves_no_backlog_entry():
    """A None remainder must not be stored: `_drop_backlogged_rid` walks these."""
    sched = _scheduler(_Engine(max_bs=8))

    _next_batch(sched, _Manager(["r0", "r1"]))

    assert sched.backlog == {}
    sched._drop_backlogged_rid("r0")  # would raise on a stored None


# ── backlog ─────────────────────────────────────────────────────────────


def test_a_backlogged_chunk_is_rechecked_before_going_back_out():
    """After a KV OOM the rest of a split ready set must not go straight back
    against the same exhausted pages."""
    engine = _Engine(max_bs=2, not_ready={"r2"})
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch(["r2", "r3"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r3"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r2"]


@pytest.mark.parametrize("path", ["scan", "chain"])
def test_a_raising_scheduling_pass_fails_the_rows_it_took(path, monkeypatch):
    """The popped rows are in no queue and no step, and a ready row left queued
    would raise the pass again every time, so if the pass raises they fail or
    their requests hang, as a rebuild the log would offer again does. The scan
    raises before it pops the queued row, the chain's step after; a rejection
    recorded earlier stands."""
    sched = _admitted(_scheduler(_Engine(max_bs=5)), "r2", "r3", "r4", "r5")
    sched.backlog[(NODE, WALK)] = _batch(["r2", "r3"])
    sched.lifecycle.fail({"r2": "unservable"})
    manager = _Manager(["r4"])
    monkeypatch.setattr(sched, "_rebuild_rows", lambda *a, **kw: [MidPrefillRow("r5", 0, WALK, 0, 4)])
    manager.per_request_info["r5"] = object()

    def blow_up(*args, **kwargs):
        raise RuntimeError("blew up")

    with pytest.raises(RuntimeError, match="blew up"):
        if path == "scan":
            monkeypatch.setattr(sched.batch_builder, "pick", blow_up)
            _next_batch(sched, manager)
        else:
            monkeypatch.setattr(sched, "_build_step", blow_up)
            _chain(sched, manager, ["c0"])

    errors = sched.lifecycle.take_failures()
    assert set(errors) == {"r2", "r3", "r4", "r5"} and errors["r2"] == "unservable"
    assert {"r2", "r3", "r4", "r5"} <= sched.lifecycle.failed_rids


def test_an_uncapped_node_can_be_served_from_the_backlog():
    """The backlog path resolves the cap itself, and `None` has to survive
    that resolution rather than being subtracted from."""
    sched = _scheduler(_Engine(max_bs=None))
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1"])

    _, batch = _chain(sched, _Manager([]), ["c0"])

    assert list(batch.request_to_worker_graph) == ["r0", "r1"]
    assert sched.backlog == {}


def test_a_backlogged_chunk_that_is_wholly_unready_stays_put():
    engine = _Engine(max_bs=2, not_ready={"r2", "r3"})
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch(["r2", "r3"])

    assert _next_batch(sched, _Manager([])) is None
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r2", "r3"]


def test_a_blocked_chunk_is_skipped_for_the_next_one():
    """A walk whose pages went to an eviction must not hold the worker idle
    behind it when another backlogged walk is runnable."""
    sched = _scheduler(_Engine(max_bs=8, not_ready={"r0"}))
    sched.backlog[("A", WALK)] = _batch(["r0"], node="A")
    sched.backlog[("B", WALK)] = _batch(["r1"], node="B")

    batch = _next_batch(sched, _Manager([]))

    assert batch.node_name == "B"
    # the blocked one is kept, for a later pass
    assert list(sched.backlog[("A", WALK)].request_to_worker_graph) == ["r0"]


def test_skipping_does_not_lose_a_blocked_chunk_when_nothing_else_runs():
    sched = _scheduler(_Engine(max_bs=8, not_ready={"r0", "r1"}))
    sched.backlog[("A", WALK)] = _batch(["r0"], node="A")
    sched.backlog[("B", WALK)] = _batch(["r1"], node="B")

    assert _next_batch(sched, _Manager([])) is None
    assert set(sched.backlog) == {("A", WALK), ("B", WALK)}


def test_a_chain_does_not_skip_to_another_walk():
    """The chain's target is a hard filter: the speculation path merges what
    it gets into a batch labelled with its own node, so a different walk's
    chunk would be mislabelled."""
    sched = _scheduler(_Engine(max_bs=8, not_ready={"r0"}))
    sched.backlog[("A", WALK)] = _batch(["r0"], node="A")
    sched.backlog[("B", WALK)] = _batch(["r1"], node="B")

    assert _chain(sched, _Manager([]), ["c0"], target=("A", WALK))[1] is None
    assert set(sched.backlog) == {("A", WALK), ("B", WALK)}


def test_a_backlogged_chunk_still_respects_the_nodes_cap():
    """The backlog path resolves the cap itself; dropping it on the floor
    sends an oversized batch out, which fails `can_batch` and degrades to one
    eager forward per request."""
    sched = _scheduler(_Engine(max_bs=2))
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1", "r2", "r3"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r0", "r1"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r2", "r3"]


def test_the_hold_backoff_expires_before_the_backlog_is_taken():
    """The expiry used to sit after the backlog's early return, so a
    backlogged chunk skipped it entirely."""
    sched = _scheduler(_Engine(max_bs=8))
    sched.admission.hold(["r0"])
    sched.admission.held_until["r0"] = 0.0  # already elapsed
    sched.backlog[(NODE, WALK)] = _batch(["r0"])

    _next_batch(sched, _Manager([]))

    assert "r0" not in sched.admission.held_until


def test_a_row_whose_hold_ran_out_joins_the_chains_next_step():
    """The queue scan leaves out every key of ``held_until``, so only the
    expiry lets the row back in, and the fairness peek doesn't break the chain
    for it. One whose hold is still running stays out."""
    sched = _scheduler(_Engine(max_bs=8))
    sched.admission.hold(["r1", "r2"])
    sched.admission.held_until["r1"] = 0.0  # already elapsed
    manager = _Manager(["r1", "r2"])

    pick, fresh = _chain(sched, manager, ["r0"])

    assert pick.taken == ["r0", "r1"]
    assert list(fresh.request_to_worker_graph) == ["r1"]
    assert "r1" not in sched.admission.held_until and "r2" in sched.admission.held_until


def test_a_parked_row_whose_capacity_freed_joins_the_chains_next_step():
    """Readiness answers for a parked row without asking the engine, so only
    the unpark lets it back in, and the fairness peek reads it as not ready.
    One the engine has yet to admit stays parked."""
    engine = _Engine(max_bs=8)
    engine.admit_waiting = lambda published_of: [(NODE, "r1")]
    sched = _scheduler(engine)
    sched.admission.parked = {NODE: {"r1", "r2"}}
    manager = _Manager(["r1", "r2"])
    manager.get_fwd_info = lambda rid, partition: SimpleNamespace(resource_publish_info=None)

    pick, fresh = _chain(sched, manager, ["r0"])

    assert pick.taken == ["r0", "r1"]
    assert list(fresh.request_to_worker_graph) == ["r1"]
    assert sched.admission.parked[NODE] == {"r2"}


@pytest.mark.parametrize("park", ["held", "pending_remove"])
def test_a_held_or_removed_backlog_row_waits_without_a_readiness_check(park):
    """Asking the engine reloads an offloaded row, which would OOM it again
    straight after the hold that offloaded it."""
    engine = _Engine(max_bs=8)
    sched = _scheduler(engine)
    if park == "held":
        # a garbage collection can outlast the 50 ms hold
        sched.admission.HOLD_BACKOFF_SECONDS = 60.0
        sched.admission.hold(["r0"])
    else:
        sched.lifecycle.pending_removes["r0"] = -1
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r1"]
    assert "r0" not in engine.checked
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r0"]


def test_the_oldest_backlog_entry_goes_first():
    """FIFO, as the deque was. `popitem` takes the newest, which starves an
    entry that keeps being overtaken."""
    sched = _scheduler(_Engine(max_bs=8))
    sched.backlog[("A", WALK)] = _batch(["r0"], node="A")
    sched.backlog[("B", WALK)] = _batch(["r1"], node="B")

    assert _next_batch(sched, _Manager([])).node_name == "A"
    assert _next_batch(sched, _Manager([])).node_name == "B"


def test_a_chain_takes_only_its_own_backlog_entry():
    sched = _scheduler(_Engine(max_bs=8))
    sched.backlog[("A", WALK)] = _batch(["r0"], node="A")
    sched.backlog[("B", WALK)] = _batch(["r1"], node="B")

    _, batch = _chain(sched, _Manager([]), ["c0"], target=("B", WALK))

    assert batch.node_name == "B"
    assert ("A", WALK) in sched.backlog


def test_a_chain_that_keeps_its_step_does_not_clobber_the_backlog():
    """The regression: with the chain holding the whole step nothing can be
    scheduled — but the scan still popped fresh nodes off the ready queues
    and parked them under the backlog's own key, dropping the chunk that was
    already there. Those rids are off the queues, so they never run again."""
    sched = _scheduler(_Engine(max_bs=16, order=StepOrder.ARRIVAL))
    backlogged = [f"b{i}" for i in range(8)]
    sched.backlog[(NODE, WALK)] = _batch(backlogged)
    continuing = [f"c{i}" for i in range(16)]
    sched.note_ran(_batch(continuing))

    pick, batch = _chain(sched, _Manager(["f0", "f1"]), continuing)

    assert (pick.room, batch) == (16, None)
    still_queued = set(sched.backlog[(NODE, WALK)].request_to_worker_graph)
    assert set(backlogged) <= still_queued, (
        f"lost {sorted(set(backlogged) - still_queued)} from the backlog"
    )


def test_a_chain_that_keeps_its_step_checks_nothing():
    """Speculation asks every step; when the rows holding the step keep it,
    checking the rows waiting behind them only to leave them is wasted work."""
    engine = _Engine(max_bs=16, order=StepOrder.ARRIVAL)
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch([f"b{i}" for i in range(8)])
    continuing = [f"c{i}" for i in range(16)]
    sched.note_ran(_batch(continuing))

    pick, batch = _chain(sched, _Manager(["f0", "f1"]), continuing)

    assert (pick.room, batch) == (16, None)
    assert engine.checked == []
    assert len(sched.backlog[(NODE, WALK)]) == 8


def test_a_chain_filled_by_its_backlog_checks_no_queued_row():
    """Under TURNS the backlog waited longer than the chain's rows, so it
    takes the step; the rows on the queue behind it are not asked about."""
    engine = _Engine(max_bs=16, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    backlogged = [f"b{i}" for i in range(8)]
    sched.note_ran(_batch(backlogged))
    sched.backlog[(NODE, WALK)] = _batch(backlogged)
    continuing = [f"c{i}" for i in range(16)]
    sched.note_ran(_batch(continuing))
    for rid in ["f0", "f1"]:
        sched.note_ran(_batch([rid]))  # ran since: behind the chain's rows

    pick, batch = _chain(sched, _Manager(["f0", "f1"]), continuing)

    assert pick.room == 8
    assert set(batch.request_to_worker_graph) == set(backlogged)
    assert not {"f0", "f1"} & set(engine.checked), "the ready queue was scanned"


def test_a_row_holding_the_step_keeps_it_over_a_backlog_that_fills_it():
    """Under ARRIVAL: the holder's step landed and its row is back on its
    queue, while a later request parked in the backlog fills the step on its
    own. The holder goes first; skipping the scan would hand it the step."""
    engine = _Engine(max_bs=1, order=StepOrder.ARRIVAL)
    sched = _scheduler(engine)
    sched.lifecycle.add("h", "h")
    sched.lifecycle.add("b", "b")
    _turns(sched, ["h"])
    sched.backlog[(NODE, WALK)] = _batch(["b"])
    manager = _Manager(["h"])

    batch = _next_batch(sched, manager)

    assert list(batch.request_to_worker_graph) == ["h"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b"]


@pytest.mark.parametrize("order", [StepOrder.ARRIVAL, StepOrder.TURNS])
def test_a_yield_away_leaves_the_chains_backlog_to_it_under_arrival(order):
    """A yield-away from the chain running a key: under ARRIVAL the chain's
    rows hold that step, so the yield-away runs another node rather than a
    request parked there; under TURNS the parked rows waited, and drain."""
    sched = _scheduler(_Engine(max_bs=1, order=order))
    sched.backlog[(NODE, WALK)] = _batch(["b0"])
    sched.backlog[("B", WALK)] = _batch(["x0"], node="B")

    batch = _next_batch(sched, _Manager([]), exclude_target=(NODE, WALK))

    if order is StepOrder.ARRIVAL:
        assert (batch.node_name, list(batch.request_to_worker_graph)) == ("B", ["x0"])
        assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b0"]
    else:
        assert (batch.node_name, list(batch.request_to_worker_graph)) == (NODE, ["b0"])


def test_a_backlog_that_waited_still_drains_first_under_turns():
    """The split set ran before the queued rows did, so it is first in line."""
    sched = _scheduler(_Engine(max_bs=4, order=StepOrder.TURNS))
    _turns(sched, [f"b{i}" for i in range(4)], ["f0", "f1"])
    sched.backlog[(NODE, WALK)] = _batch([f"b{i}" for i in range(4)])
    manager = _Manager(["f0", "f1"])

    batch = _next_batch(sched, manager)

    assert set(batch.request_to_worker_graph) == {f"b{i}" for i in range(4)}
    # popped by the scan, pushed out by the cap: back to their queue
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"f0", "f1"}

def test_a_held_backlog_row_waits_out_of_the_chains_pick():
    engine = _Engine(max_bs=16)
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch([f"b{i}" for i in range(8)])
    sched.admission.hold(["b0"])

    _, batch = _chain(sched, _Manager(["f0", "f1"]), [f"c{i}" for i in range(8)])

    assert {"b1", "f0"} <= set(batch.request_to_worker_graph)
    assert "b0" not in batch.request_to_worker_graph


def test_fresh_work_does_not_evict_a_blocked_backlog_chunk():
    """Capacity remains, but a wholly-blocked chunk is already parked under
    this key. The scan's leftovers must fold in beside it — replacing drops
    rids whose graph nodes are already off the ready queues."""
    sched = _scheduler(_Engine(max_bs=2, not_ready={"b0", "b1"}))
    sched.backlog[(NODE, WALK)] = _batch(["b0", "b1"])
    manager = _Manager(["f0", "f1", "f2"])

    batch = _next_batch(sched, manager)

    assert set(batch.request_to_worker_graph) == {"f0", "f1"}
    held = set(sched.backlog[(NODE, WALK)].request_to_worker_graph)
    assert held == {"b0", "b1"}, f"lost the blocked chunk: {held}"
    # f2 was pushed out by the cap, not blocked, so it goes back rather than
    # joining the parked chunk
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"f2"}


def test_fresh_work_merges_into_an_existing_backlog_entry():
    sched = _scheduler(_Engine(max_bs=2, not_ready={"b0", "b1"}))
    sched.backlog[(NODE, WALK)] = _batch(["b0", "b1"])

    _next_batch(sched, _Manager(["f0", "f1", "f2", "f3"]))

    held = set(sched.backlog[(NODE, WALK)].request_to_worker_graph)
    assert {"b0", "b1"} <= held, "the older chunk must survive"


def test_rows_a_chain_leaves_stay_on_their_queues():
    """Popping nodes we cannot schedule is what makes the loss possible."""
    sched = _scheduler(_Engine(max_bs=16, order=StepOrder.ARRIVAL))
    manager = _Manager(["f0", "f1"])
    continuing = [f"c{i}" for i in range(16)]
    sched.note_ran(_batch(continuing))

    _chain(sched, manager, continuing)

    assert set(manager.queues["wg0"]._ready) == {"f0", "f1"}, (
        "fresh nodes were popped off the queue with nowhere to put them"
    )


# ── the step policy: the chain, the backlog and the queues ──────────────


def _turns(sched, *steps):
    """Admitted steps of (NODE, WALK), in order: each a list of rids."""
    for rids in steps:
        sched.note_ran(_batch(list(rids)))


def test_a_backlog_that_waited_takes_the_chains_whole_step():
    """32 decodes at a cap of 16, under TURNS: the 16 waiting take the whole
    next step, so the chain keeps none of its own. Without this the chain
    re-speculates the same 16 forever and the other half never runs."""
    sched = _scheduler(_Engine(max_bs=16, order=StepOrder.TURNS))
    backlogged = [f"b{i}" for i in range(16)]
    continuing = [f"c{i}" for i in range(16)]
    _turns(sched, backlogged, continuing)
    sched.backlog[(NODE, WALK)] = _batch(backlogged)

    pick, batch = _chain(sched, _Manager([]), continuing)

    assert pick.room == 0
    assert list(batch.request_to_worker_graph) == backlogged
    assert not sched.backlog


def test_a_partial_backlog_shares_the_step_with_the_chain():
    sched = _scheduler(_Engine(max_bs=16, order=StepOrder.TURNS))
    backlogged = [f"b{i}" for i in range(6)]
    continuing = [f"c{i}" for i in range(16)]
    _turns(sched, backlogged, continuing)
    sched.backlog[(NODE, WALK)] = _batch(backlogged)

    pick, batch = _chain(sched, _Manager([]), continuing)

    assert pick.room == 10
    # the rows that took the step before are the next in line
    assert pick.continuing[:10] == continuing[:10]
    assert set(batch.request_to_worker_graph) == set(backlogged)


def test_an_uncapped_chain_keeps_every_row():
    sched = _scheduler(_Engine(max_bs=None, order=StepOrder.TURNS))
    sched.backlog[(NODE, WALK)] = _batch(["b0"])

    pick, batch = _chain(sched, _Manager([]), ["c0"])

    assert pick.room is None
    assert list(batch.request_to_worker_graph) == ["b0"]


@pytest.mark.parametrize("order", [StepOrder.TURNS, StepOrder.ARRIVAL])
def test_a_row_on_the_queue_gets_the_step_in_turn_or_after_the_holder(order):
    """At a cap of one: under TURNS the chain gives the step to the row that
    waited; under ARRIVAL the row holding the step keeps it, and the waiting
    row isn't asked about."""
    engine = _Engine(max_bs=1, order=order)
    sched = _scheduler(engine)
    _turns(sched, ["w0"], ["c0"])

    pick, batch = _chain(sched, _Manager(["w0"]), ["c0"])

    if order is StepOrder.TURNS:
        assert pick.room == 0
        assert list(batch.request_to_worker_graph) == ["w0"]
    else:
        assert (pick.room, batch) == (1, None)
        assert engine.checked == []


def test_an_earlier_request_waits_for_the_holder_under_arrival():
    """First come, first served to completion: a request that arrived first
    but reaches the node later doesn't take the step from the one holding it."""
    sched = _scheduler(_Engine(max_bs=1, order=StepOrder.ARRIVAL))
    sched.lifecycle.add("w0", "w0")
    sched.lifecycle.add("c0", "c0")
    _turns(sched, ["c0"])

    pick, batch = _chain(sched, _Manager(["w0"]), ["c0"])

    assert (pick.room, batch) == (1, None)


def test_with_nobody_holding_the_step_the_earliest_request_goes_first():
    """Under ARRIVAL, not the handle order the runtime scans in."""
    sched = _scheduler(_Engine(max_bs=1, order=StepOrder.ARRIVAL))
    for rid in ["r2", "r0", "r1"]:
        sched.lifecycle.add(rid, str(rid))

    batch = _next_batch(sched, _Manager(["r0", "r1", "r2"]))

    assert list(batch.request_to_worker_graph) == ["r2"]


def test_a_backlog_that_fills_the_step_leaves_no_room_not_less():
    """The room goes to the runtime as an unsigned count."""
    engine = _Engine(max_bs=1, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    _turns(sched, ["b0"], ["c0"], ["w0", "w1"])
    sched.backlog[(NODE, WALK)] = _batch(["b0"])

    pick, _ = _chain(sched, _Manager(["w0", "w1"]), ["c0"])

    assert pick.room == 0
    assert engine.checked == ["b0"]


def test_a_full_chain_gives_way_only_as_far_as_rows_wait():
    """The chain's rows that took the step first are first in line again;
    the one that joined last gives way."""
    sched = _scheduler(_Engine(max_bs=4, order=StepOrder.TURNS))
    continuing = ["c0", "c1", "c2", "c3"]
    _turns(sched, ["w0"], continuing)

    pick, batch = _chain(sched, _Manager(["w0"]), continuing)

    assert pick.room == 3
    assert pick.continuing == ["c0", "c1", "c2", "c3"]
    assert list(batch.request_to_worker_graph) == ["w0"]


def test_a_chain_with_room_to_spare_keeps_its_rows_and_merges_the_rest():
    """Under the cap nothing is ordered: the chain keeps its rows in their
    order and the waiting rows join behind them."""
    sched = _scheduler(_Engine(max_bs=4, order=StepOrder.TURNS))
    _turns(sched, ["c0", "c1"])

    pick, batch = _chain(sched, _Manager(["w0", "w1"]), ["c1", "c0"])

    assert (pick.room, pick.continuing, pick.ordered) == (2, ["c1", "c0"], False)
    assert list(batch.request_to_worker_graph) == ["w0", "w1"]


def test_a_full_chain_keeps_its_rows_with_nothing_waiting():
    sched = _scheduler(_Engine(max_bs=1, order=StepOrder.TURNS))

    pick, batch = _chain(sched, _Manager([]), ["c0"])

    assert (pick.room, batch) == (1, None)


def test_a_chain_holding_every_request_skips_the_scan():
    engine = _Engine(max_bs=1)
    sched = _scheduler(engine)
    manager = _Manager([])
    manager.runtime.get_ready_nodes = None  # a scan would raise

    pick, _ = _chain(sched, manager, ["c0"])

    assert pick.room == 1


def test_a_row_that_cannot_run_yet_does_not_displace_the_chain():
    engine = _Engine(max_bs=1, not_ready={"w0"}, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    _turns(sched, ["w0"], ["c0"])

    pick, batch = _chain(sched, _Manager(["w0"]), ["c0"])

    assert (pick.room, batch) == (1, None)
    assert engine.checked == ["w0"]


def test_an_offloaded_row_reloads_to_take_its_turn():
    """The check reloads a row whose pages fit, as a merge's always did."""
    engine = _Engine(max_bs=1, offloaded={"w0"}, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    _turns(sched, ["w0"], ["c0"])

    pick, batch = _chain(sched, _Manager(["w0"]), ["c0"])

    assert pick.room == 0
    assert list(batch.request_to_worker_graph) == ["w0"]
    assert engine.reloads == ["w0"]


def test_a_row_of_another_capture_group_first_in_line_takes_the_step():
    """Past the cap the row first in line sets the step's group; the chain's
    rows, of another group, give it the step, and the rows of their group
    behind it park for the chain to yield to next."""
    engine = _Engine(max_bs=2, groups={"c0": "g", "c1": "g", "w0": "u", "w1": "g"}, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    _turns(sched, ["w0"], ["w1"], ["c0", "c1"])

    pick, batch = _chain(sched, _Manager(["w0", "w1"]), ["c0", "c1"])

    assert pick.room == 0
    assert list(batch.request_to_worker_graph) == ["w0"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["w1"]


def test_under_arrival_no_row_passes_one_of_another_capture_group():
    """First come, first served: a request that came later doesn't join the
    holder's step ahead of an earlier one that can't, or it would hold the
    step too and the earlier one could wait for as long as the load lasts."""
    engine = _Engine(max_bs=2, groups={"c0": "g", "u0": "u", "g1": "g"}, order=StepOrder.ARRIVAL)
    sched = _scheduler(engine)
    for rid in ["c0", "u0", "g1"]:
        sched.lifecycle.add(rid, str(rid))
    _turns(sched, ["c0"])
    manager = _Manager(["u0", "g1"])

    pick, batch = _chain(sched, manager, ["c0"])

    assert (pick.room, batch) == (1, None)
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"u0", "g1"}


def test_each_waiting_row_is_asked_about_once():
    """The pick checks the rows it reaches, and the take pops what it chose
    without asking again."""
    engine = _Engine(max_bs=2, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    _turns(sched, ["w0", "w1", "w2"], ["c0", "c1"])

    pick, batch = _chain(sched, _Manager(["w0", "w1", "w2"]), ["c0", "c1"])

    assert pick.room == 0
    assert list(batch.request_to_worker_graph) == ["w0", "w1"]
    assert engine.checked == ["w0", "w1"]


def test_a_capped_step_takes_the_rows_that_waited_longest():
    """The scan order is the runtime's (handles, on the Rust one), not how
    long a row has waited; past the cap, the step follows each row's turn."""
    sched = _scheduler(_Engine(max_bs=1, order=StepOrder.TURNS))
    _turns(sched, ["r2"], ["r0"], ["r1"])  # r2 has waited longest

    batch = _next_batch(sched, _Manager(["r0", "r1", "r2"]))

    assert list(batch.request_to_worker_graph) == ["r2"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r0", "r1"]


def test_a_step_that_had_to_choose_hands_out_turns_in_its_order():
    """Round-robin needs the turns in the order the step took its rows, not
    the batch's: a speculation chain lists its own rows first."""
    sched = _scheduler(_Engine(max_bs=2, order=StepOrder.TURNS))
    _turns(sched, ["a"], ["b", "c"])
    step = _batch(["b", "a"])
    step.turn_order = ["a", "b"]

    sched.note_ran(step)

    assert sched.last_ran[(NODE, WALK)] == {"a": 4, "b": 5, "c": 3}


def test_a_row_that_ran_another_node_keeps_its_place_at_a_capped_one():
    """Turns are per scheduling key: a request ready on two nodes of one
    worker has still waited at the capped one while it ran the other."""
    sched = _scheduler(_Engine(max_bs=1, order=StepOrder.TURNS))
    _turns(sched, ["r0"], ["r1"], ["r2"])  # r0 has waited longest here
    sched.note_ran(_batch(["r0"], node="talker", walk="stream"))

    batch = _next_batch(sched, _Manager(["r0", "r1", "r2"]))

    assert list(batch.request_to_worker_graph) == ["r0"]


@pytest.mark.parametrize("order, last", [(StepOrder.TURNS, "r1"), (StepOrder.ARRIVAL, "r2")])
def test_last_in_line_is_the_row_the_pick_would_reach_last(order, last):
    """Each ran a step here, r1 after r0, and r2 ran another node. Under
    TURNS r2 is new to the key, so first; under ARRIVAL r1 holds the step and
    r2 arrived last."""
    sched = _scheduler(_Engine(order=order))
    for rid in ("r0", "r1", "r2"):
        sched.lifecycle.add(rid, str(rid))
    _turns(sched, ["r0"], ["r1"])
    sched.note_ran(_batch(["r2"], node="talker", walk="stream"))

    assert sched.last_in_line(NODE, WALK, ["r0", "r1", "r2"]) == last


def test_a_refused_step_of_a_real_walk_reads_its_combined_walks_line():
    """Eviction asks with the step's label, which may be a real walk's."""
    sched = _combined_scheduler(_Engine(order=StepOrder.TURNS))
    sched.note_ran(_batch(["r0"], walk="prefill"))
    sched.note_ran(_batch(["r1"], walk=WALK))

    assert sched.last_in_line(NODE, "prefill", ["r0", "r1"]) == "r1"
    assert sched.last_in_line(NODE, WALK, ["r0", "r1"]) == "r1"
    assert sched.last_in_line(NODE, MIXED, ["r0", "r1"]) == "r1"


def test_a_combined_walk_takes_turns_if_any_of_its_walks_does():
    engine = _Engine()
    engine.get_step_order = lambda node, walk: StepOrder.TURNS if walk == WALK else StepOrder.ARRIVAL
    sched = _combined_scheduler(engine)

    assert sched._order_of(sched._key(NODE, "prefill")) is StepOrder.TURNS
    assert sched._order_of(sched._key(NODE, WALK)) is StepOrder.TURNS
    assert sched._order_of((NODE, MIXED)) is StepOrder.TURNS
    assert sched._order_of((NODE, "unrelated")) is StepOrder.ARRIVAL


def test_rows_that_all_fit_keep_the_scan_order():
    sched = _scheduler(_Engine(max_bs=8))
    sched.note_ran(_batch(["r1"]))

    batch = _next_batch(sched, _Manager(["r0", "r1", "r2"]))

    assert list(batch.request_to_worker_graph) == ["r0", "r1", "r2"]


def test_clear_rid_forgets_the_rids_turn_and_arrival():
    """Handles are recycled: the next request given this one must not
    inherit its place in line, at any node."""
    sched = _scheduler(_Engine(max_bs=1))
    sched.lifecycle.add("r0", "r0")
    sched.note_ran(_batch(["r0", "r1"]))
    sched.note_ran(_batch(["r0"], node="talker", walk="stream"))

    _clear("r0", sched)

    assert sched.last_ran == {(NODE, WALK): {"r1": 2}, ("talker", "stream"): {}}
    assert sched.lifecycle.arrivals == {}


def test_the_room_left_is_exactly_what_the_backlog_then_fills():
    """The two halves have to agree: whatever room the pick gives the backlog,
    the take fills, and the chain keeps the rest."""
    sched = _scheduler(_Engine(max_bs=16, order=StepOrder.TURNS))
    backlogged = [f"b{i}" for i in range(6)]
    continuing = [f"c{i}" for i in range(16)]
    _turns(sched, backlogged, continuing)
    sched.backlog[(NODE, WALK)] = _batch(backlogged)

    pick, batch = _chain(sched, _Manager([]), continuing)

    assert pick.room + len(batch) == 16
    assert not sched.backlog


def test_the_peek_ignores_the_speculated_walks_own_backlog():
    """That chunk is absorbed by the merge (`room_for_continuing`), so it is
    not a reason to break the chain."""
    sched = _scheduler(_Engine(max_bs=8))
    sched.backlog[(NODE, WALK)] = _batch(["b0"])

    assert _has_ready(sched, _Manager([]), (NODE, WALK)) is False


def test_the_peek_ignores_a_backlog_of_failed_rids():
    sched = _scheduler(_Engine(max_bs=8))
    sched.backlog[("other", "prefill")] = _batch(["b0"], node="other", walk="prefill")
    sched.lifecycle.failed_rids.add("b0")

    assert _has_ready(sched, _Manager([]), (NODE, WALK)) is False


# ── capture groups ──────────────────────────────────────────────────────

# chatterbox T3: guided (cfg_weight > 0) and unguided requests replay
# different decode captures, so a batch of both runs eager
_MIXED = {"g0": True, "u0": False, "g1": True, "u1": False}


def test_a_mixed_ready_set_schedules_one_capture_group():
    """The regression: a mixed batch ran T3 eager one request at a time."""
    sched = _scheduler(_Engine(max_bs=16, groups=_MIXED))

    batch = _next_batch(sched, _Manager(list(_MIXED)))

    assert list(batch.request_to_worker_graph) == ["g0", "g1"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["u0", "u1"]


def test_the_other_group_runs_next_from_the_backlog():
    sched = _scheduler(_Engine(max_bs=16, groups=_MIXED))
    _next_batch(sched, _Manager(list(_MIXED)))

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["u0", "u1"]
    assert sched.backlog == {}


def test_a_mixed_backlog_is_split_too():
    sched = _scheduler(_Engine(max_bs=16, groups=_MIXED))
    sched.backlog[(NODE, WALK)] = _batch(["u0", "g0", "u1", "g1"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["u0", "u1"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["g0", "g1"]


def test_an_unready_head_does_not_set_the_group():
    """The group comes from the first rid that can run, not one that waits."""
    sched = _scheduler(_Engine(max_bs=16, groups=_MIXED, not_ready={"u0"}))
    sched.backlog[(NODE, WALK)] = _batch(["u0", "g0", "u1", "g1"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["g0", "g1"]


def test_without_capture_groups_nothing_is_split():
    sched = _scheduler(_Engine(max_bs=16))

    batch = _next_batch(sched, _Manager(list(_MIXED)))

    assert len(batch) == 4
    assert sched.backlog == {}


def test_the_speculation_merge_takes_only_the_chains_group():
    """Fresh rids merged into a guided chain must be guided; the rest wait."""
    sched = _scheduler(_Engine(max_bs=16, groups={**_MIXED, "c0": True}))

    _, batch = _chain(sched, _Manager(["u0", "g0", "u1", "g1"]), ["c0"])

    assert list(batch.request_to_worker_graph) == ["g0", "g1"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["u0", "u1"]


def test_a_merge_with_nothing_in_its_group_backlogs_the_rest():
    sched = _scheduler(_Engine(max_bs=16, groups={**_MIXED, "c0": True}))

    _, batch = _chain(sched, _Manager(["u0", "u1"]), ["c0"])

    assert batch is None
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["u0", "u1"]


def test_a_chain_yields_to_another_groups_backlog():
    """The merge never takes those rids, so without a yield they starve."""
    sched = _scheduler(_Engine(max_bs=16, groups={**_MIXED, "c0": True}))
    sched.backlog[(NODE, WALK)] = _batch(["u0", "g0"])

    assert bound(sched, _Manager([])).backlog_splits_from((NODE, WALK), "c0") is True


def test_a_chain_keeps_going_over_its_own_groups_backlog():
    sched = _scheduler(_Engine(max_bs=16, groups={**_MIXED, "c0": True}))
    sched.backlog[(NODE, WALK)] = _batch(["g0", "g1"])

    assert bound(sched, _Manager([])).backlog_splits_from((NODE, WALK), "c0") is False


def test_a_chain_does_not_yield_to_a_failed_rid():
    sched = _scheduler(_Engine(max_bs=16, groups={**_MIXED, "c0": True}))
    sched.backlog[(NODE, WALK)] = _batch(["u0"])
    sched.lifecycle.failed_rids.add("u0")
    sched.drop_backlogged({"u0"})

    assert bound(sched, _Manager([])).backlog_splits_from((NODE, WALK), "c0") is False



class _StepScheduleEngine(_Engine):
    """A capture group by denoise step, as a step schedule's dtype is: step 0 one group, the rest another."""

    def capture_group(self, node_name, graph_walk, rid, fwd_info, input_metadata=None):
        del node_name, graph_walk
        loops = fwd_info.dynamic_loop_iter_counts
        if input_metadata is not None and "loop" in input_metadata.dynamic_loop_iter_counts:
            loops = input_metadata.dynamic_loop_iter_counts
        return "first" if loops["loop"] < 1 else "rest"


class _StepManager(_Manager):
    def __init__(self, rids, steps):
        super().__init__(rids)
        self.steps = steps

    def get_fwd_info(self, rid, partition):
        del partition
        return SimpleNamespace(dynamic_loop_iter_counts={"loop": self.steps[rid]})


def _step_chain(continuing, waiting, steps, next_iter_of="loop"):
    sched = _scheduler(_StepScheduleEngine(max_bs=16))
    manager = _StepManager(waiting, steps)
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of
    manager.per_request_info.update(dict.fromkeys(continuing, object()))
    chain = bound(sched, manager).pick_chain_step((NODE, WALK), list(continuing), (), next_iter_of)
    return sched, chain.pick, bound(sched, manager).take_chain_step(chain, len(continuing))


def test_a_chain_crossing_into_another_group_leaves_the_rows_of_its_old_one():
    """The chain's rows run its step one iteration on, at step 1; fresh rows at step 0 would mix the two."""
    sched, pick, batch = _step_chain(["c0", "c1"], ["f0", "f1"], {"c0": 0, "c1": 0, "f0": 0, "f1": 0})
    assert pick.taken == ["c0", "c1"] and batch is None
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["f0", "f1"]
    # read at the step in flight, the chain's group was the fresh rows'
    _, pick, batch = _step_chain(["c0", "c1"], ["f0", "f1"], {"c0": 0, "c1": 0, "f0": 0, "f1": 0}, next_iter_of=None)
    assert list(batch.request_to_worker_graph) == ["f0", "f1"]


def test_a_chain_crossing_into_another_group_takes_that_groups_rows():
    _, pick, batch = _step_chain(["c0"], ["f0", "w2"], {"c0": 0, "f0": 0, "w2": 2})
    assert pick.taken == ["c0", "w2"] and list(batch.request_to_worker_graph) == ["w2"]


def test_a_chain_yields_by_the_group_it_crosses_into():
    sched = _scheduler(_StepScheduleEngine(max_bs=16))
    steps = {"c0": 0, "f0": 0, "w2": 2}
    sched.backlog[(NODE, WALK)] = _batch(["f0"])
    assert bound(sched, _StepManager([], steps)).backlog_splits_from((NODE, WALK), "c0", "loop") is True
    assert bound(sched, _StepManager([], steps)).backlog_splits_from((NODE, WALK), "c0") is False
    sched.backlog[(NODE, WALK)] = _batch(["w2"])
    assert bound(sched, _StepManager([], steps)).backlog_splits_from((NODE, WALK), "c0", "loop") is False

# ── round robin ─────────────────────────────────────────────────────────


def test_an_empty_step_falls_through_to_the_next_node():
    """Only the first round-robin pick used to be tried, so a node whose step
    came out empty left the worker idle for the pass -- and since it is not
    marked scheduled, round robin picked it again every pass. Under a
    colocated model that starves the node which frees the first one's pages:
    snac_decoder waits behind Orpheus's LLM, whose pages only come back once
    snac_decoder finishes the request."""
    engine = _Engine(max_bs=8)
    sched = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: engine),
        parallel_leader_nodes={NODE, "B"},
    )
    manager = _Manager(["r0"])
    manager.per_request_info["r1"] = object()
    manager.ingest("r1", node="B")
    # the first key scanned is NODE's; make its step come out empty
    real = sched._schedule_key
    sched._schedule_key = lambda key, entries, **kw: (
        None if key[0] == NODE else real(key, entries, **kw)
    )

    batch = _next_batch(sched, manager)

    assert batch is not None, "idled behind the node whose step was empty"
    assert batch.node_name == "B"


def test_scheduling_a_batch_advances_the_round_robin_cursor():
    """The regression: the bookkeeping moved out of batch assembly, so every
    (node, walk) stayed at 0 and round robin kept trying it first."""
    sched = _scheduler(_Engine(max_bs=2))

    _next_batch(sched, _Manager([f"r{i}" for i in range(4)]))

    assert sched.node_and_walk_to_last_batch_num[(NODE, WALK)] > 0


def test_serving_from_the_backlog_also_advances_the_cursor():
    sched = _scheduler(_Engine(max_bs=1))
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1"])

    _next_batch(sched, _Manager([]))
    first = sched.node_and_walk_to_last_batch_num[(NODE, WALK)]
    _next_batch(sched, _Manager([]))

    assert sched.node_and_walk_to_last_batch_num[(NODE, WALK)] > first


def test_the_cursor_does_not_advance_when_nothing_is_scheduled():
    sched = _scheduler(_Engine(max_bs=4, order=StepOrder.ARRIVAL))
    continuing = [f"c{i}" for i in range(4)]
    sched.note_ran(_batch(continuing))
    sched.node_and_walk_to_last_batch_num.clear()

    _chain(sched, _Manager(["r0"]), continuing)

    assert (NODE, WALK) not in sched.node_and_walk_to_last_batch_num


@pytest.mark.parametrize("exclude", [None, set()])
def test_split_off_first_accepts_an_empty_exclusion(exclude):
    first, rest = _batch(["r0", "r1", "r2"]).split_off_first(2, exclude)

    assert list(first.request_to_worker_graph) == ["r0", "r1"]
    assert list(rest.request_to_worker_graph) == ["r2"]


# ── terminal admit failures ─────────────────────────────────────────────


def test_an_unservable_rid_fails_for_the_worker_to_report():
    """A resource that rejects a request outright (a failed KV transfer) must
    not leave it rescanned forever: the rid fails, which drops it from
    scheduling, and the worker reports it to the conductor."""
    sched = _admitted(_scheduler(_Engine(max_bs=4, unservable={"r0"})), "r0", "r1")

    batch = _next_batch(sched, _Manager(["r0", "r1"]))

    assert list(batch.request_to_worker_graph) == ["r1"]
    assert sched.lifecycle.failed_rids == {"r0"}, "a scan would take it again"
    errors = sched.lifecycle.take_failures()
    assert set(errors) == {"r0"}
    assert "r0 is doomed" in errors["r0"]
    # taken exactly once, so the worker does not re-report it every iteration
    assert sched.lifecycle.take_failures() == {}


def test_an_unservable_rid_leaves_the_backlog_when_the_worker_fails_it():
    sched = _admitted(_scheduler(_Engine(max_bs=4, unservable={"r0"})), "r0", "r1")
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r1"]
    errors = sched.lifecycle.take_failures()
    assert set(errors) == {"r0"}
    # what ``StepPipeline._report_failures`` does with them
    sched.drop_backlogged(errors)
    assert sched.backlog == {}


def test_clearing_a_rid_forgets_its_unreported_failure():
    sched = _admitted(_scheduler(_Engine(max_bs=4, unservable={"r0"})), "r0")
    _next_batch(sched, _Manager(["r0"]))

    _clear("r0", sched)

    assert sched.lifecycle.take_failures() == {}
    assert sched.lifecycle.failed_rids == set()


# ── engine capture-group gate ───────────────────────────────────────────


class _Submodule:
    def __init__(self, split):
        self._split = split

    def split_batches_by_capture_key(self, graph_walk):
        del graph_walk
        return self._split

    def cg_key_info(self, graph_walk, per_request_info):
        del graph_walk
        (info,) = per_request_info.values()
        return info.guided


def _capture_group(split=True, captured=(WALK,)):
    from mstar.testing_utils.engine import make_engine, make_mgmt

    runner = SimpleNamespace(captures_walk=lambda walk: walk in captured)
    engine = make_engine(
        _submodules={
            NODE: make_mgmt(_Submodule(split), accelerator_graph_runner=runner),
        },
    )
    return engine.capture_group(NODE, WALK, 0, SimpleNamespace(guided=True))


def test_an_opted_in_submodule_groups_by_its_capture_key():
    assert _capture_group() is True


def test_a_submodule_that_does_not_opt_in_is_never_split():
    """The default: a mixed batch keeps whatever path it ran before."""
    assert _capture_group(split=False) is None


def test_a_walk_without_a_capture_is_never_split():
    assert _capture_group(captured=()) is None


class _StreamKeyedSubmodule:
    """A codec whose capture is its window size, read off the stream chunk."""

    def split_batches_by_capture_key(self, graph_walk):
        del graph_walk
        return True

    def cg_key_info(self, graph_walk, per_request_info, per_request_input_metadata=None):
        del graph_walk
        ((rid, _),) = per_request_info.items()
        meta = (per_request_input_metadata or {}).get(rid)
        return None if meta is None else meta.stream_chunks["codes"].num_items


def _stream_engine():
    from mstar.testing_utils.engine import make_engine, make_mgmt

    runner = SimpleNamespace(captures_walk=lambda walk: walk == WALK)
    grouping = make_engine(_submodules={
        NODE: make_mgmt(_StreamKeyedSubmodule(), accelerator_graph_runner=runner),
    })
    engine = _Engine(max_bs=16)  # readiness and the cap; the grouping is the real Engine's
    engine.splits_by_capture_key = grouping.splits_by_capture_key
    engine.capture_group = grouping.capture_group
    return engine


def _chunk(num_items):
    from mstar.streaming.stream_buffer import StreamChunkInfo

    return StreamChunkInfo(start_offset=0, context_items=0, num_items=num_items, is_final=False)


def test_capture_group_hands_the_stream_chunk_to_cg_key_info():
    from mstar.model.submodule_base import InputMetadata

    engine = _stream_engine()
    meta = InputMetadata(stream_chunks={"codes": _chunk(9)})
    assert engine.capture_group(NODE, WALK, 0, object(), input_metadata=meta) == 9
    assert engine.capture_group(NODE, WALK, 0, object()) is None


def test_the_scheduler_groups_streamed_rows_by_the_chunk_they_ingested():
    """The regression: codec windows of different sizes shared a step and ran eager."""
    sched = _scheduler(_stream_engine())
    manager = _Manager(["a", "b", "c", "d"])
    manager.stream_chunks = {rid: {"codes": _chunk(n)} for rid, n in zip("abcd", (9, 4, 9, 4), strict=True)}

    batch = _next_batch(sched, manager)

    assert list(batch.request_to_worker_graph) == ["a", "c"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b", "d"]


def test_a_walk_that_does_not_split_never_reads_stream_chunks():
    """`capture_group` is asked per row on every build: rows of a walk that
    does not split must not pay for the stream lookup."""
    engine = SimpleNamespace(splits_by_capture_key=lambda node, walk: False)
    sched = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: engine), parallel_leader_nodes={NODE},
    )
    manager = SimpleNamespace(ingested_stream_chunks=lambda rid, node: pytest.fail("read stream chunks"))
    assert bound(sched, manager)._capture_group(NODE, WALK, 0) is None


def test_request_state_reports_the_chunk_each_input_stream_ingested():
    from mstar.streaming.chunk_policy import FixedChunkPolicy
    from mstar.streaming.stream_buffer import StreamBuffer
    from mstar.worker.node_manager_utils import PerRequestInfo, RequestStateManager

    sbuf = StreamBuffer(request_id=0, edge_name="codes", from_partition="P", policy=FixedChunkPolicy(2))
    state = RequestStateManager(per_request_info={0: PerRequestInfo(
        stream_buffers={"codes": sbuf}, stream_buffers_by_consumer={NODE: {"codes": sbuf}},
    )})
    assert state.ingested_stream_chunks(0, NODE) == {}
    sbuf.ingested_chunk = _chunk(2)
    assert state.ingested_stream_chunks(0, NODE) == {"codes": _chunk(2)}
    assert state.ingested_stream_chunks(0, "other") == {}
    assert state.ingested_stream_chunks(7, NODE) == {}


# ── bounded readiness checks on the backlog ──────────────────────────────


# _Engine already records every rid check_ready was asked about, in order; a
# subclass that appends as well would count each call twice.


def test_the_backlog_is_checked_only_up_to_a_steps_worth():
    """A step takes the first `max_bs` ready rids in backlog order; the rids
    past that point are not asked (an engine sweep each) and keep their place."""
    engine = _Engine(max_bs=2)
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch([f"r{i}" for i in range(8)])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r0", "r1"]
    assert engine.checked == ["r0", "r1"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == [
        f"r{i}" for i in range(2, 8)
    ]


def test_an_unready_rid_is_skipped_and_the_scan_goes_one_further():
    engine = _Engine(max_bs=2, not_ready={"r1"})
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch([f"r{i}" for i in range(6)])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r0", "r2"]
    assert engine.checked == ["r0", "r1", "r2"]
    # the unready rid keeps its place in line
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == [
        "r1", "r3", "r4", "r5",
    ]


def test_a_chain_that_keeps_its_step_checks_nothing_in_the_backlog():
    engine = _Engine(max_bs=2, order=StepOrder.ARRIVAL)
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1", "r2"])
    _turns(sched, ["c0", "c1"])

    pick, batch = _chain(sched, _Manager([]), ["c0", "c1"])

    assert (pick.room, batch) == (2, None)
    assert engine.checked == []
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r0", "r1", "r2"]


def test_the_group_anchor_is_applied_to_the_checked_rids_only():
    """Under TURNS a row of another group lets the rows behind it pass."""
    engine = _Engine(max_bs=2, groups={"r0": "a", "r1": "b", "r2": "a", "r3": "a"}, order=StepOrder.TURNS)
    sched = _scheduler(engine)
    sched.backlog[(NODE, WALK)] = _batch(["r0", "r1", "r2", "r3"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["r0", "r2"]
    assert engine.checked == ["r0", "r1", "r2"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["r1", "r3"]
# ── pluggable batch builder ─────────────────────────────────────────────


class _ReturnOddBuilder(FIFOBatchBuilder):
    """Runs the even-numbered rids and hands the odd ones back to the queue."""

    def __init__(self):
        self.requests: list[BatchBuildRequest] = []

    def build_batch(self, request):
        self.requests.append(request)
        batch = request.fresh
        odd = {rid for rid in batch.request_to_worker_graph if int(rid[1:]) % 2}
        scheduled, returned = batch.split_off_first(None, exclude_rids=odd)
        return BatchBuildResult(scheduled, returned=returned.request_to_worker_graph)


def test_the_scheduler_runs_the_configured_builder():
    sched = _scheduler(_Engine(max_bs=8))
    builder = sched.batch_builder = _ReturnOddBuilder()
    manager = _Manager(["r0", "r1", "r2", "r3"])

    batch = _next_batch(sched, manager)

    assert list(batch.request_to_worker_graph) == ["r0", "r2"]
    (request,) = builder.requests
    assert (request.node_name, request.graph_walk) == (NODE, WALK)
    assert request.pick.taken == ["r0", "r1", "r2", "r3"]


def test_returned_rows_go_back_to_their_ready_queue_not_the_backlog():
    sched = _scheduler(_Engine(max_bs=8))
    sched.batch_builder = _ReturnOddBuilder()
    manager = _Manager(["r0", "r1", "r2", "r3"])

    _next_batch(sched, manager)

    assert not sched.backlog
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"r1", "r3"}


def test_fifo_puts_the_backlog_ahead_of_fresh_rows():
    """Rows that tie in the node's order keep the backlog's first claim."""
    builder = FIFOBatchBuilder()
    pick = builder.pick(StepCandidates(
        graph_walk=WALK, backlog=["b0", "b1"], queued=["f0", "f1"], walk_caps={WALK: 3},
    ))
    result = builder.build_batch(BatchBuildRequest(
        node_name=NODE, graph_walk=WALK,
        backlog=_batch(["b0", "b1"]),
        fresh=_batch(["f0", "f1"]),
        pick=pick,
    ))

    assert list(result.scheduled.request_to_worker_graph) == ["b0", "b1", "f0"]
    # f1 arrived fresh and the cap pushed it out, so it is handed back to its
    # ready queue instead of parking and keeping this key served first
    assert result.backlog is None
    assert list(result.returned) == ["f1"]


# ── one builder call per step ───────────────────────────────────────────


def test_fresh_rows_join_a_short_backlog_in_one_step():
    """A one-row remainder must not run alone while its walk has fresh rows
    queued: that step would run at a fraction of the batch."""
    sched = _scheduler(_Engine(max_bs=3))
    sched.backlog[(NODE, WALK)] = _batch(["b0"])
    manager = _Manager(["f0", "f1", "f2"])

    batch = _next_batch(sched, manager)

    assert list(batch.request_to_worker_graph) == ["b0", "f0", "f1"]
    # the backlog drains instead of refilling with f2
    assert (NODE, WALK) not in sched.backlog
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"f2"}


def test_a_backlogged_walk_goes_before_a_less_recent_fresh_one():
    sched = _scheduler(_Engine(max_bs=8))
    sched.node_and_walk_to_last_batch_num[("B", WALK)] = 5
    sched.backlog[("B", WALK)] = _batch(["b0"], node="B")

    batch = _next_batch(sched, _Manager(["f0"]))

    assert (batch.node_name, list(batch.request_to_worker_graph)) == ("B", ["b0"])


def test_a_blocked_backlog_falls_through_to_the_ready_scan():
    sched = _scheduler(_Engine(max_bs=8, not_ready={"b0"}))
    sched.backlog[("B", WALK)] = _batch(["b0"], node="B")

    batch = _next_batch(sched, _Manager(["f0"]))

    assert (batch.node_name, list(batch.request_to_worker_graph)) == (NODE, ["f0"])
    assert list(sched.backlog[("B", WALK)].request_to_worker_graph) == ["b0"]


def test_a_chain_that_keeps_its_step_pops_neither_the_backlog_nor_the_queue():
    sched = _scheduler(_Engine(max_bs=2, order=StepOrder.ARRIVAL))
    sched.backlog[(NODE, WALK)] = _batch(["b0"])
    manager = _Manager(["f0"])
    _turns(sched, ["c0", "c1"])

    pick, batch = _chain(sched, manager, ["c0", "c1"])

    assert (pick.room, batch) == (2, None)
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b0"]
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"f0"}


def test_a_tp_follow_batch_goes_before_the_backlog():
    """The leader already sits in the collective for it."""
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = _scheduler(_Engine(max_bs=8))
    sched.backlog[("B", WALK)] = _batch(["b0"], node="B")
    sched.lockstep.enqueue_follow(
        ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["t0"]),
    )

    batch = _next_batch(sched, _Manager(["t0"]))

    assert (batch.node_name, list(batch.request_to_worker_graph)) == (NODE, ["t0"])
    assert ("B", WALK) in sched.backlog


def test_a_follower_does_not_hold_a_head_back_for_rows_rank_0_has_not_sent():
    """A follower of two lockstep nodes has the other node's rows graph-ready
    (its own step of the first node routed them) long before rank 0 sends
    their head. They are no work this rank can take, so they must not make it
    pass over the head rank 0 is waiting on in the collective."""
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: _Engine(max_bs=8)),
        parallel_leader_nodes=set(),
    )
    manager = _Manager(["t0", "t1"])
    manager.queues["wg0"]._ready["b0"] = {"B"}
    manager.per_request_info["b0"] = object()
    for rid in ("t0", "t1"):
        sched.lockstep.enqueue_follow(ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=[rid]))

    assert list(_next_batch(sched, manager).request_to_worker_graph) == ["t0"]
    second = _next_batch(sched, manager)
    assert second is not None and list(second.request_to_worker_graph) == ["t1"]


def test_a_chains_step_never_pops_the_tp_follow_fifo():
    """The chain may drop rows from the batch it takes, and a popped
    ScheduleTPNode has no re-queue path, so the chain leaves the FIFO alone
    and FIFO order survives for ``next_batch``."""
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: _Engine(max_bs=8)),
        parallel_leader_nodes=set(),
    )
    manager = _Manager(["r0", "r1", "r2", "r3"])
    sched.lockstep.enqueue_follow(ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["r0", "r1"]))
    sched.lockstep.enqueue_follow(ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["r2", "r3"]))

    assert _chain(sched, manager, ["r9"])[1] is None
    assert len(sched.lockstep._follow_fifo) == 2

    first = _next_batch(sched, manager)
    second = _next_batch(sched, manager)
    assert list(first.request_to_worker_graph) == ["r0", "r1"]
    assert list(second.request_to_worker_graph) == ["r2", "r3"]
    assert len(sched.lockstep._follow_fifo) == 0


def test_exclude_target_skips_the_tp_follow_head_and_leaves_it_queued():
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: _Engine(max_bs=8)),
        parallel_leader_nodes=set(),
    )
    manager = _Manager(["r0", "r1"])
    sched.lockstep.enqueue_follow(ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["r0", "r1"]))

    assert _next_batch(sched, manager, exclude_target=(NODE, WALK)) is None
    assert len(sched.lockstep._follow_fifo) == 1

    batch = _next_batch(sched, manager)
    assert batch is not None and list(batch.request_to_worker_graph) == ["r0", "r1"]


def test_an_input_landing_on_a_backlogged_row_does_not_ready_it_again():
    """A backlogged row's node is off its ready queue but not yet running. A
    streamed input arriving for it then re-readied it, the next scan popped it
    again, and the rid ran twice."""
    sched = _scheduler(_Engine(max_bs=1))
    manager = _Manager(["r0"])
    bound(sched, runtime=manager.runtime)  # as _next_batch does, for _backlog below
    # Parked through the real path, which claims the row like a running batch.
    # A fresh row the cap pushes out no longer parks, so a row that genuinely
    # waits is the case worth pinning here.
    sched._backlog((NODE, WALK), _batch(["r1"]))
    assert ("r1", NODE) in manager.in_flight

    manager.ingest("r1")
    assert "r1" not in manager.queues["wg0"].get_ready_node_names(), \
        "a streamed input re-readied a parked row"

    ran: list[str] = []
    for _ in range(4):
        batch = _next_batch(sched, manager)
        if batch is None:
            break
        ran.extend(batch.request_to_worker_graph)
    assert sorted(ran) == ["r0", "r1"], f"each row must run exactly once: {ran}"


def test_returned_rows_are_no_longer_in_flight():
    sched = _scheduler(_Engine(max_bs=8))
    sched.batch_builder = _ReturnOddBuilder()
    manager = _Manager(["r0", "r1"])
    manager.in_flight.add(("r1", NODE))

    _next_batch(sched, manager)

    assert ("r1", NODE) not in manager.in_flight


class _DroppingBuilder(FIFOBatchBuilder):
    """Runs the first row and loses the rest."""

    def build_batch(self, request):
        scheduled, _ = request.fresh.split_off_first(1)
        return BatchBuildResult(scheduled)


def test_a_builder_that_loses_a_row_is_refused():
    """A row missing from scheduled, backlog and returned has already come off
    its ready queue and is marked in flight, so nothing would ever schedule it
    again -- the request would hang with no evidence of where it went."""
    sched = _scheduler(_Engine(max_bs=8))
    sched.batch_builder = _DroppingBuilder()

    with pytest.raises(AssertionError, match="dropped rows"):
        _next_batch(sched, _Manager(["r0", "r1", "r2"]))


# ── combined walks ──────────────────────────────────────────────────────

MIXED = "mixed"


def _combined_scheduler(engine: _Engine, mixes=None) -> MicroScheduler:
    return make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda name: engine),
        parallel_leader_nodes={NODE},
        combined_walk_of={(NODE, "prefill"): MIXED, (NODE, WALK): MIXED},
        speculation_mixes_walks=mixes,
    )


def test_a_combined_walk_batches_its_walks_together():
    sched = _combined_scheduler(_Engine(max_bs=8))
    manager = _Manager(["p0", "d0", "d1"], walks={"p0": "prefill"})

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == MIXED
    assert batch.request_walks == {"p0": "prefill", "d0": WALK, "d1": WALK}
    assert [sorted(walks) for walks, _ in manager.pops] == [["decode", "prefill"]]  # one call


def test_a_combined_batch_of_one_walk_keeps_its_real_label():
    """A pure-decode step still replays the decode captures."""
    sched = _combined_scheduler(_Engine(max_bs=8))

    batch = _next_batch(sched, _Manager(["d0", "d1"]))

    assert batch.graph_walk == WALK
    assert batch.request_walks == {}


def test_the_backlog_and_round_robin_key_on_the_combined_walk():
    sched = _combined_scheduler(_Engine(max_bs=2))
    manager = _Manager(["p0", "d0", "d1"], walks={"p0": "prefill"})
    bound(sched, runtime=manager.runtime)  # as _next_batch does, for _backlog below
    # a parked chunk is filed under the combined key, not either real walk,
    # and carries each row's real walk as the assembly would
    parked = _batch(["b0"], walk=MIXED)
    parked.request_walks = {"b0": WALK}
    sched._backlog((NODE, MIXED), parked)
    assert set(sched.backlog) == {(NODE, MIXED)}

    first = _next_batch(sched, manager)
    assert (NODE, MIXED) in sched.node_and_walk_to_last_batch_num
    # the step was full: the decode rows it had no room for go back to their
    # queue, as on a key of one walk, since it served a backlog
    assert not sched.backlog
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"d0", "d1"}
    second = _next_batch(sched, manager)

    assert len(first) + len(second) == 4
    assert second.walk_of("d1") == WALK


def test_excluding_a_real_walk_excludes_only_that_walk():
    """A chain on one walk yields to another walk of its combined walk: the
    peek counts that walk's rows, and the yield-away takes them."""
    sched = _combined_scheduler(_Engine(max_bs=8))
    manager = _Manager(["p0", "d0"], walks={"p0": "prefill"})

    assert _has_ready(sched, manager, exclude_target=(NODE, WALK))
    batch = _next_batch(sched, manager, exclude_target=(NODE, WALK))
    assert list(batch.request_to_worker_graph) == ["p0"] and batch.graph_walk == "prefill"


def test_a_split_keeps_each_halfs_walks():
    batch = _batch(["p0", "d0", "d1"], walk=MIXED)
    batch.request_walks = {"p0": "prefill", "d0": WALK, "d1": WALK}

    first, rest = batch.split_off_first(2)

    assert first.request_walks == {"p0": "prefill", "d0": WALK}
    assert rest.request_walks == {"d1": WALK}


def test_a_follower_pops_each_walk_of_a_combined_head():
    sched = _combined_scheduler(_Engine(max_bs=8))
    manager = _Manager(["p0", "d0"], walks={"p0": "prefill"})
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of

    popped = bound(sched, manager).lockstep.pop_ready_rids(
        NODE, MIXED, ["p0", "d0"], walks=["prefill", WALK], walk_idx=[0, 1],
    )

    assert set(popped.wg_ids) == {"p0", "d0"}
    assert popped.request_walks == {"p0": "prefill", "d0": WALK}
    assert popped.walk_output_signals == {"prefill": ["out_prefill"], WALK: [f"out_{WALK}"]}
    assert len(manager.pops) == 1


def test_a_follower_pop_is_all_or_none_across_walks():
    sched = _combined_scheduler(_Engine(max_bs=8))
    manager = _Manager(["p0"], walks={"p0": "prefill", "d0": WALK})
    manager.per_request_info["d0"] = object()  # known, but its node is not ready
    bound(sched, runtime=manager.runtime)
    manager.runtime.combined_walk_of = sched.combined_walk_of

    assert bound(sched, manager).lockstep.pop_ready_rids(
        NODE, MIXED, ["p0", "d0"], walks=["prefill", WALK], walk_idx=[0, 1],
    ) is None
    assert "p0" in manager.queues["wg0"].get_ready_node_names()


def test_a_walk_that_would_shrink_the_step_waits_its_turn():
    """With no cap of its own, a mixed step takes the smallest of its walks'.
    Six decode rows fit a decode step of 8; taking the prompt would cap the
    step at its walk's 2. It is left out, and runs first next step."""
    sched = _combined_scheduler(_Engine(max_bs={WALK: 8, "prefill": 2}))
    rids = [f"d{i}" for i in range(3)] + ["p0"] + [f"d{i}" for i in range(3, 6)]
    manager = _Manager(rids, walks={"p0": "prefill"})

    first = _next_batch(sched, manager)
    assert first.graph_walk == WALK and len(first) == 6
    assert list(sched.backlog[(NODE, MIXED)].request_to_worker_graph) == ["p0"]

    manager.queues["wg0"]._ready.update({f"d{i}": {NODE} for i in range(6)})
    second = _next_batch(sched, manager)
    assert second.graph_walk == MIXED and len(second) == 2
    assert next(iter(second.request_to_worker_graph)) == "p0"


def test_a_combined_walks_own_cap_overrides_its_walks():
    """The combined walk's own cap (its own captures) bounds a mixed step, not
    a smaller cap of one of the walks in it: the prompt joins the six."""
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 2}))
    rids = [f"d{i}" for i in range(3)] + ["p0"] + [f"d{i}" for i in range(3, 6)]
    manager = _Manager(rids, walks={"p0": "prefill"})

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == MIXED and len(batch) == 7
    assert (NODE, MIXED) not in sched.backlog


def test_a_walk_joins_when_it_costs_nothing():
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 4}))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == MIXED and len(batch) == 3


def test_a_one_walk_step_takes_its_walks_cap_not_the_combined_walks():
    """Decode-only steps replay the decode graphs, so a smaller mixed cap (the
    packed captures') must not hold them back."""
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 4, WALK: 8, "prefill": 4}))
    manager = _Manager([f"d{i}" for i in range(6)])

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == WALK and len(batch) == 6


def test_a_mixed_step_takes_the_combined_walks_cap():
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 4, WALK: 8, "prefill": 8}))
    manager = _Manager(["p0"] + [f"d{i}" for i in range(6)], walks={"p0": "prefill"})

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == MIXED and len(batch) == 4


def test_a_mixed_step_takes_at_most_its_row_cap_of_prompts():
    """Three prompts ready beside decode rows, two allowed in a mixed step:
    the third is left out and parked, first in line next time."""
    sched = _combined_scheduler(_Engine(
        max_bs={MIXED: 8, WALK: 8, "prefill": 8}, row_caps={"prefill": 2},
    ))
    manager = _Manager(
        ["d0", "p0", "p1", "p2", "d1"], walks={"p0": "prefill", "p1": "prefill", "p2": "prefill"},
    )

    batch = _next_batch(sched, manager)

    assert batch.graph_walk == MIXED
    assert sorted(batch.request_to_worker_graph) == ["d0", "d1", "p0", "p1"]
    assert list(sched.backlog[(NODE, MIXED)].request_to_worker_graph) == ["p2"]


def _mixed_pick(rows: list[str], line: list[str]) -> StepPick:
    """Over walks ``a`` and ``b``, capped at 2 and 8 and at 8 mixed: a row's
    walk is its first letter, and ``line`` is who goes first."""
    return FIFOBatchBuilder().pick(StepCandidates(
        graph_walk=MIXED, queued=rows, walk_of=lambda rid: rid[0],
        walk_caps={"a": 2, "b": 8, MIXED: 8},
        line_order=lambda: LineOrder(line.index, strict=False),
    ))


def test_a_walks_own_cap_is_part_of_what_fits_a_mixed_step():
    """The a-rows stop at their own cap before b1 mixes the step, so these
    don't all fit: the earliest a-rows go, not the first two on the queue."""
    pick = _mixed_pick(["a1", "a2", "a3", "b1"], line=["a3", "a1", "a2", "b1"])

    assert pick.ordered
    assert pick.taken == ["a3", "a1", "b1"]


def test_rows_a_mixed_step_can_hold_in_their_order_keep_it():
    """b1 mixes the step first, so its cap of 8 takes all three a-rows."""
    pick = _mixed_pick(["b1", "a1", "a2", "a3"], line=["a3", "a1", "a2", "b1"])

    assert not pick.ordered
    assert pick.taken == ["b1", "a1", "a2", "a3"]


def _loaded_pick(loads: dict[str, tuple[int, ...]], capacity=(8, 4), **candidates) -> StepPick:
    return FIFOBatchBuilder().pick(StepCandidates(
        graph_walk=WALK, one_walk=WALK, queued=list(loads), capacity=capacity, load_of=loads.__getitem__,
        **candidates,
    ))


def test_a_step_takes_the_rows_its_capacity_holds():
    """Under every limit: "c" is over the first, "d" over the second."""
    pick = _loaded_pick({"a": (3, 1), "b": (3, 1), "c": (3, 1), "d": (1, 3), "e": (2, 2)})

    assert pick.taken == ["a", "b", "e"]


def test_a_row_over_a_steps_capacity_takes_a_step_of_its_own():
    """First in line it runs, with no other row; behind another it waits."""
    assert _loaded_pick({"big": (9, 1), "a": (1, 1)}).taken == ["big"]
    assert _loaded_pick({"a": (1, 1), "big": (9, 1), "b": (1, 1)}).taken == ["a", "b"]


def test_a_row_a_step_has_no_room_for_parks_only_if_no_backlog_waited():
    """Parked it leads the next step. On a step that served a backlog it goes back to its queue, as a row over the
    cap does, so a backlog under steady arrivals drains and other nodes get their turn."""
    builder = FIFOBatchBuilder()
    loads = {"a": (5, 1), "b": (5, 1)}

    result = builder.build_batch(BatchBuildRequest(
        node_name=NODE, graph_walk=WALK, fresh=_batch(["a", "b"]), pick=_loaded_pick(loads),
    ))
    assert list(result.backlog.request_to_worker_graph) == ["b"] and not result.returned

    result = builder.build_batch(BatchBuildRequest(
        node_name=NODE, graph_walk=WALK, backlog=_batch(["a"]), fresh=_batch(["b"]),
        pick=_loaded_pick(loads),
    ))
    assert result.backlog is None and list(result.returned) == ["b"]


def test_the_scheduler_weighs_each_waiting_row_against_the_engines_capacity():
    engine = _Engine(max_bs=8)
    engine.step_capacity = lambda node, walk: (8,) if (node, walk) == (NODE, WALK) else None
    asked = []

    def step_load(node, walk, info):
        asked.append((node, walk))
        return (3,)

    engine.step_load = step_load
    sched = _scheduler(engine)
    batch = _next_batch(sched, _Manager(["r0", "r1", "r2", "r3"]))

    assert list(batch.request_to_worker_graph) == ["r0", "r1"]
    assert set(asked) == {(NODE, WALK)}


def test_under_arrival_no_row_passes_one_a_step_has_no_room_for():
    loads = {"a": (5, 1), "b": (5, 1), "c": (1, 1)}
    pick = _loaded_pick(
        loads, walk_caps={WALK: 2}, line_order=lambda: LineOrder("abc".index, strict=True),
    )

    assert pick.taken == ["a"]


@pytest.mark.parametrize("order", [StepOrder.TURNS, StepOrder.ARRIVAL])
def test_a_mixed_steps_row_cap_takes_the_prompts_first_in_line(order):
    """The step's own cap decides whether rows are left out, not the largest
    walk's: under a row cap of two the prompts that go are the first in line
    (here, the earliest requests), not the lowest handles."""
    sched = _combined_scheduler(_Engine(
        max_bs={MIXED: 8, WALK: 8, "prefill": 8}, row_caps={"prefill": 2}, order=order,
    ))
    for rid in ["p2", "p1", "d0", "d1", "p0"]:
        sched.lifecycle.add(rid, str(rid))
    sched.note_ran(_batch(["d0", "d1"], walk=WALK))  # decode holds the step
    manager = _Manager(
        ["d0", "p0", "p1", "p2", "d1"], walks={"p0": "prefill", "p1": "prefill", "p2": "prefill"},
    )

    batch = _next_batch(sched, manager)

    prompts = [rid for rid in batch.request_to_worker_graph if rid.startswith("p")]
    if order is StepOrder.ARRIVAL:
        assert batch.graph_walk == MIXED
        assert sorted(batch.request_to_worker_graph) == ["d0", "d1", "p1", "p2"]
    else:
        # the prompts waited and the decode rows just ran: the prompts go,
        # and without the decode rows a step of one walk takes all three
        assert batch.graph_walk == "prefill"
    assert set(prompts) >= {"p1", "p2"}


def test_a_one_walk_step_is_not_bound_by_its_row_cap():
    """The cap is on a step mixing walks: prompts alone fill their own step."""
    sched = _combined_scheduler(_Engine(
        max_bs={MIXED: 8, WALK: 8, "prefill": 8}, row_caps={"prefill": 2},
    ))
    manager = _Manager(["p0", "p1", "p2"], walks={"p0": "prefill", "p1": "prefill", "p2": "prefill"})

    batch = _next_batch(sched, manager)

    assert len(batch) == 3 and batch.graph_walk == "prefill"


def test_a_merge_takes_only_its_own_walk():
    """A speculation merge on the decode walk takes ready decode rows and
    leaves a prompt on its queue, where the peek reports it for a yield."""
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}))
    manager = _Manager(["p0", "d6"], walks={"p0": "prefill"})

    _, merged = _chain(sched, manager, [f"d{i}" for i in range(6)])

    assert list(merged.request_to_worker_graph) == ["d6"]
    assert (NODE, MIXED) not in sched.backlog
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"p0"}
    assert _has_ready(sched, manager, exclude_target=(NODE, WALK))


def test_a_yield_away_leaves_the_chains_own_parked_rows():
    """Decode rows parked under the combined walk beside a waiting prompt: a
    yield-away from decode runs the prompt alone, not a mixed step, and the
    decode rows stay parked for the chain's next merge."""
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}))
    parked = _batch(["d0", "d1"], walk=MIXED)
    parked.request_walks = {"d0": WALK, "d1": WALK}
    sched.backlog[(NODE, MIXED)] = parked
    manager = _Manager(["p0"], walks={"p0": "prefill"})

    batch = _next_batch(sched, manager, exclude_target=(NODE, WALK))

    assert list(batch.request_to_worker_graph) == ["p0"] and batch.graph_walk == "prefill"
    assert sorted(sched.backlog[(NODE, MIXED)].request_to_worker_graph) == ["d0", "d1"]


def test_a_yield_away_checks_the_rows_behind_the_chains_parked_ones():
    """The chain's parked decode rows fill no part of the step's worth, so
    the scan reaches the prompts behind them, and the one not ready stays."""
    engine = _Engine(max_bs={MIXED: 4, WALK: 4, "prefill": 4}, not_ready={"p0"})
    sched = _combined_scheduler(engine)
    parked = _batch(["d0", "d1", "d2", "d3", "p0", "p1"], walk=MIXED)
    parked.request_walks = {**{f"d{i}": WALK for i in range(4)}, "p0": "prefill", "p1": "prefill"}
    sched.backlog[(NODE, MIXED)] = parked

    batch = _next_batch(sched, _Manager([]), exclude_target=(NODE, WALK))

    assert list(batch.request_to_worker_graph) == ["p1"]
    assert engine.checked == ["p0", "p1"]
    assert sorted(sched.backlog[(NODE, MIXED)].request_to_worker_graph) == [
        "d0", "d1", "d2", "d3", "p0",
    ]


def test_a_chain_holding_its_step_leaves_every_row_queued():
    """Continuing rows at the decode cap holding the step under ARRIVAL: the
    merge pops nothing, another walk's rows included, and the chain keeps
    its whole cap."""
    sched = _combined_scheduler(_Engine(
        max_bs={MIXED: 8, WALK: 8, "prefill": 8}, order=StepOrder.ARRIVAL,
    ))
    manager = _Manager(["p0", "d9"], walks={"p0": "prefill"})
    continuing = [f"d{i}" for i in range(8)]
    sched.note_ran(_batch(continuing, walk=WALK))

    pick, merged = _chain(sched, manager, continuing)

    assert (pick.room, merged) == (8, None)
    assert not sched.backlog
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"p0", "d9"}


def test_a_relabelled_step_routes_with_its_own_walks_outputs():
    """The merged batch keeps its first walk's output names; a step that turns
    out to be one walk must route with that walk's, or a decode row loses its
    loop-back edge."""
    sched = _combined_scheduler(_Engine(max_bs=8, not_ready={"p0"}))
    backlogged = _batch(["p0"], walk=MIXED)
    backlogged.request_walks = {"p0": "prefill"}
    backlogged.output_signals = ["out_prefill"]
    backlogged.walk_output_signals = {"prefill": ["out_prefill"]}
    sched.backlog[(NODE, MIXED)] = backlogged

    batch = _next_batch(sched, _Manager(["d0", "d1"]))

    assert batch.graph_walk == WALK
    assert list(batch.output_signals) == [f"out_{WALK}"]


# --- speculation_mixes_walks: a chain that merges its combined walk's other walks


@pytest.mark.parametrize("mixes", [{NODE: True}, {NODE: {WALK: True}}])
def test_a_mixing_merge_takes_another_walks_rows(mixes):
    """With the setting on for the decode walk, its merge takes a ready
    prompt too, and the peek no longer counts the prompt as a reason to yield."""
    sched = _combined_scheduler(_Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}), mixes)
    manager = _Manager(["p0", "d6"], walks={"p0": "prefill"})

    assert not _has_ready(sched, manager, exclude_target=(NODE, WALK))
    _, merged = _chain(sched, manager, [f"d{i}" for i in range(6)])

    assert sorted(merged.request_to_worker_graph) == ["d6", "p0"]
    assert merged.request_walks == {"p0": "prefill", "d6": WALK}


def test_mixing_is_per_walk():
    """On for the prompt walk only: the decode chain still keeps to its own walk."""
    sched = _combined_scheduler(
        _Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}), {NODE: {"prefill": True}},
    )
    manager = _Manager(["p0", "d6"], walks={"p0": "prefill"})

    _, merged = _chain(sched, manager, [f"d{i}" for i in range(6)])

    assert list(merged.request_to_worker_graph) == ["d6"]
    assert sched.speculation_mixes(NODE, "prefill") and not sched.speculation_mixes(NODE, WALK)


def test_a_full_mixing_chain_lines_up_another_walks_rows():
    """A mixing chain at its cap never yields for its combined walk's other
    rows, so they are in its line: under TURNS a waiting prompt takes a place
    in the chain's step."""
    sched = _combined_scheduler(
        _Engine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}, order=StepOrder.TURNS),
        {NODE: {WALK: True}},
    )
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    continuing = [f"d{i}" for i in range(8)]
    sched.note_ran(_batch(continuing, walk=WALK))

    pick, merged = _chain(sched, manager, continuing)

    assert pick.room == 7
    assert (merged.graph_walk, list(merged.request_to_worker_graph)) == ("prefill", ["p0"])


class _BudgetedEngine(_Engine):
    """A combined walk under a token budget, as a chunking node's is."""

    def get_max_batch_tokens(self, node_name, graph_walk):
        del node_name
        return 2048 if graph_walk == MIXED else None


def test_mixing_defaults_on_where_the_combined_walk_has_a_budget():
    sched = _combined_scheduler(_BudgetedEngine(max_bs={MIXED: 8, WALK: 8, "prefill": 8}))
    manager = _Manager(["p0", "d6"], walks={"p0": "prefill"})

    merged = _chain(
        sched, manager, _chain_rows(6), target=(NODE, WALK),
    )[1]

    assert sorted(merged.request_to_worker_graph) == ["d6", "p0"]
    assert sched.speculation_mixes(NODE, "prefill")


def test_a_walk_chunks_where_its_scheduling_key_has_a_budget():
    """A walk of a combined walk runs under the combined walk's budget."""
    sched = _combined_scheduler(_BudgetedEngine(max_bs=8))

    assert sched.chunks(NODE, WALK) and sched.chunks(NODE, "prefill")
    assert not _combined_scheduler(_Engine(max_bs=8)).chunks(NODE, WALK)


def test_under_a_budget_a_row_mid_prefill_lines_up_ahead_of_older_unstarted_prompts():
    """Back from an OOM hold, say, four older requests' prompts that haven't
    started would otherwise take a mixed step's prompt rows ahead of it."""
    sched = _combined_scheduler(_BudgetedEngine(max_bs=8))
    for rid in ("o0", "o1", "o2", "o3", "p0", "h0"):
        sched.lifecycle.add(rid, str(rid))
    sched.chunk_started[("p0", NODE)] = 0
    sched.note_ran(ScheduledBatch(node_name=NODE, graph_walk=WALK, request_to_worker_graph={"h0": 0}))
    line = sched._line_order(sched._key(NODE, WALK))

    # the row holding the step stays first, then the row mid-prefill
    assert sorted(["o0", "o1", "o2", "o3", "p0", "h0"], key=line.key)[:3] == ["h0", "p0", "o0"]
    unbudgeted = _combined_scheduler(_Engine(max_bs=8))
    for rid in ("o0", "p0"):
        unbudgeted.lifecycle.add(rid, str(rid))
    unbudgeted.chunk_started[("p0", NODE)] = 0
    plain = unbudgeted._line_order(unbudgeted._key(NODE, WALK))
    assert sorted(["p0", "o0"], key=plain.key) == ["o0", "p0"], "without a budget, arrival order"


def test_mixing_defaults_off_without_a_budget():
    """A merged prompt would run whole, so a chain without a budget keeps to its walk."""
    sched = _combined_scheduler(_Engine(max_bs=8))

    assert not sched.speculation_mixes(NODE, WALK)
    assert not sched.speculation_mixes(NODE, "prefill")


def test_the_config_turns_default_mixing_off():
    sched = _combined_scheduler(_BudgetedEngine(max_bs=8), {NODE: {WALK: False}})

    assert not sched.speculation_mixes(NODE, WALK)
    assert sched.speculation_mixes(NODE, "prefill")


def test_a_mixing_yield_away_skips_the_whole_combined_walk():
    sched = _combined_scheduler(_Engine(max_bs=8), {NODE: True})
    manager = _Manager(["p0", "d0"], walks={"p0": "prefill"})

    assert not _has_ready(sched, manager, exclude_target=(NODE, WALK))


@pytest.mark.parametrize("mixes, error", [
    ({"other": True}, "has no combined walk"),
    ({NODE: {"nope": True}}, "in none of its combined walks"),
    ({NODE: {WALK: "yes"}}, "is not a bool"),
    ({NODE: 1}, "is not a bool"),
])
def test_a_bad_mixing_setting_is_refused(mixes, error):
    with pytest.raises(ValueError, match=error):
        _combined_scheduler(_Engine(max_bs=8), mixes)


# ── measured rows ───────────────────────────────────────────────────────


class _SizedEngine(_Engine):
    """Reports each row's length; ``unready`` rows the engine cannot take.

    Readiness does not key on the reported length: admission is the admit
    path's job, so a declared length never makes a row not-ready.
    """

    def __init__(self, unready, max_batch_tokens=1024, **kw):
        super().__init__(**kw)
        self.unready = set(unready)
        self.measured = []
        # wide enough to cut nothing: these tests are about what gets measured
        self._max_batch_tokens = max_batch_tokens
        # the real chunk floor, at the serving config's default
        self._chunking = ChunkingManagement({})

    def get_max_batch_tokens(self, node_name, graph_walk):
        del node_name, graph_walk
        return self._max_batch_tokens

    def min_chunk_tokens(self, budget, align=1):
        return self._chunking.min_chunk_tokens(budget, align)

    def chunk_alignment(self, node_name):
        del node_name
        return 1

    def walk_token_caps(self, node_name, graph_walk):
        del node_name, graph_walk

    def declares_input_sequence_len(self, node_name):
        del node_name
        return True

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        del node_name, graph_walk, request_info
        self.measured.append(len(inputs))
        return InputSeqLenInfo(len(inputs))

    def check_ready(self, node_name, rid, fwd_info, allow_reload=True):
        if rid in self.unready:
            return FULL_ADMIT_NOT_READY
        return super().check_ready(node_name, rid, fwd_info, allow_reload)


def test_a_measured_row_is_not_gated_on_its_length():
    """Every row goes in: a declared length is carried for the step build, it
    is not an admission decision. The gate that used to live here deadlocked
    decode, which holds every page and so can never run to free one."""
    sched = _scheduler(_SizedEngine(unready=set(), max_bs=8))
    sched.get_tensor = lambda uuid: uuid
    manager = _Manager(["r0", "r1", "r2"])

    batch = _next_batch(sched, manager)

    assert list(batch.request_to_worker_graph) == ["r0", "r1", "r2"]
    assert not sched.backlog


def test_a_backlogged_row_the_engine_cannot_take_stays_parked():
    sched = _scheduler(_SizedEngine(unready={"b1"}, max_bs=8))
    sched.get_tensor = lambda uuid: uuid
    sched.backlog[(NODE, WALK)] = _batch(["b0", "b1"])

    batch = _next_batch(sched, _Manager([]))

    assert list(batch.request_to_worker_graph) == ["b0"]
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b1"]


def test_a_parked_row_is_measured_only_once_a_step_takes_it():
    engine = _SizedEngine(unready={"b1"}, max_bs=8)
    sched = _scheduler(engine)
    sched.get_tensor = lambda uuid: uuid
    sched.backlog[(NODE, WALK)] = _batch(["b0", "b1"])

    _next_batch(sched, _Manager([]))
    _next_batch(sched, _Manager([]))

    assert len(engine.measured) == 1, "b0, which ran; not b1, though it waited two passes"
    assert engine.checked == ["b0"], "one check per row, with its length"
    assert list(sched.backlog[(NODE, WALK)].request_to_worker_graph) == ["b1"]


def test_a_walk_with_no_budget_measures_nothing():
    """Row lengths only size chunks, so a walk with no budget skips the work:
    an input build and a cached-prefix probe per fresh row, and a walk of the
    backlog every pass. Turning chunking off in the config gets main's path."""
    engine = _SizedEngine(unready=set(), max_bs=8, max_batch_tokens=None)
    sched = _scheduler(engine)
    sched.get_tensor = lambda uuid: uuid
    sched.backlog[(NODE, WALK)] = _batch(["b0"])

    batch = _next_batch(sched, _Manager(["r0"]))

    assert list(batch.request_to_worker_graph) == ["b0", "r0"]
    assert engine.measured == []


# ── chunked prefill ─────────────────────────────────────────────────────


@pytest.fixture
def no_chunk_floor(monkeypatch):
    """Cut rows as small as the share says: these tests are about how a budget
    of a few tokens is shared, which the chunk floor would round up."""
    import mstar.engine.chunking

    monkeypatch.setattr(mstar.engine.chunking, "DEFAULT_MIN_CHUNK_TOKENS", 1)


class _ChunkingEngine(_SizedEngine):
    """A 4-token budget; ``p0``'s walk can be chunked and it is 10 tokens long."""

    def __init__(self, cached=None, walk_caps=None, budget=4, **kw):
        super().__init__(unready=(), **kw)
        self.cached = cached or {}
        self.walk_caps = walk_caps
        self.budget = budget

    def get_max_batch_tokens(self, node_name, graph_walk):
        del node_name, graph_walk
        return self.budget

    def walk_token_caps(self, node_name, graph_walk):
        del node_name, graph_walk
        return self.walk_caps

    def supports_chunked_prefill(self, node_name, graph_walk):
        del node_name
        return graph_walk == "prefill"

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        del node_name, request_info, inputs
        if graph_walk != "prefill":
            return InputSeqLenInfo(1)
        cached = self.cached.get(rid, 0)
        return InputSeqLenInfo(10 - cached, cached_prefix=cached)

    def give_back_cached_prefix(self, node_name, rid, graph_walk):
        # one rank: the lease waits with the row
        return False


class _AlignedEngine(_ChunkingEngine):
    """``_ChunkingEngine`` with rows of ``lengths``, a floor of ``floor`` and a node whose
    resources declare a chunk alignment of ``align``, binding the rows in ``aligned`` (every row
    when None)."""

    def __init__(self, align, floor, lengths, aligned=None, **kw):
        super().__init__(**kw)
        self.align, self.lengths, self.aligned = align, lengths, aligned
        self._chunking.set_budgets({}, set(), min_chunk_tokens=floor)

    def chunk_alignment(self, node_name):
        del node_name
        return self.align

    def unaligned_rows(self, node_name, rids):
        del node_name
        return frozenset() if self.aligned is None else frozenset(rids) - self.aligned

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        del node_name, graph_walk, request_info, inputs
        return InputSeqLenInfo(self.lengths[rid])


def _chunking_scheduler(engine, mixes=None) -> MicroScheduler:
    """A scheduler whose node runs ``prefill`` in a chunk Loop."""
    sched = _combined_scheduler(engine, mixes)
    sched.get_tensor = lambda uuid: uuid
    sched.chunk_loop_walks = {NODE: frozenset({"prefill"})}
    return sched


def _cap_of(manager, rid, walk="prefill"):
    from mstar.model.submodule_base import chunk_loop_name

    return manager.loops.get((rid, chunk_loop_name(NODE, walk)), [0, None])[1]


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_long_prompt_runs_a_chunk_per_step_beside_decode_rows():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})

    first = _next_batch(sched, manager)
    assert first.chunk_ranges == {"p0": (0, 2, 10, 2)}
    assert first.incomplete_node_rids == {"p0"}
    assert _cap_of(manager, "p0") == 10, "the first chunk caps the Loop at the prompt"

    # the chunk lands: the Loop counts it and readies the node again
    manager.land(first)
    manager.queues["wg0"]._ready.update({"p0": {NODE}, "d0": {NODE}, "d1": {NODE}})
    second = _next_batch(sched, manager)
    assert second.chunk_ranges == {"p0": (2, 4, 10, 2)}


@pytest.mark.usefixtures("no_chunk_floor")
def test_prompts_left_out_of_a_step_start_in_arrival_order():
    """A prompt the budget leaves out keeps its place: it is parked ahead of
    the rows the row cap pushed out, not sent back behind them."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=4))
    rids = [f"p{i}" for i in range(8)]
    manager = _Manager(rids, walks=dict.fromkeys(rids, "prefill"))
    queue = manager.queues["wg0"]._ready
    started = []
    for _ in range(40):
        batch = _next_batch(sched, manager)
        if batch is None:
            break
        manager.land(batch)
        for rid, chunk in batch.chunk_ranges.items():
            if chunk.start == 0:
                started.append(rid)
            if not chunk.is_final:
                queue[rid] = {NODE}
    assert started == rids


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_prompt_finishes_before_the_next_one_starts():
    """Start order: the prompt already mid-prefill takes the budget again,
    even queued behind one that has not started."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})
    first = _next_batch(sched, manager)
    assert first.chunk_ranges == {"p0": (0, 4, 10, 4)}

    manager.land(first)
    queue = manager.queues["wg0"]._ready
    queue.pop("p0", None)
    queue["p0"] = {NODE}  # readied after p1
    second = _next_batch(sched, manager)
    assert second.chunk_ranges == {"p0": (4, 8, 10, 4)}

    manager.land(second)
    queue["p0"] = {NODE}
    third = _next_batch(sched, manager)
    assert third.chunk_ranges == {"p0": (8, 10, 10, 2), "p1": (0, 2, 10, 2)}, "p1 takes what p0 leaves"


@pytest.mark.parametrize("rid, cut", [("plain", 10), ("keyed", 8)])
def test_a_prompt_whose_chunk_ends_keep_no_state_is_cut_at_the_budget_not_the_alignment(rid, cut):
    """The alignment puts a keyed prompt's chunk ends where the node keeps its state (`Engine.unaligned_rows`); a
    prompt the prefix cache doesn't key (``prefix_cache: false``) keeps none there, so it takes the whole budget."""
    engine = _AlignedEngine(align=4, floor=2, lengths={rid: 40}, aligned={"keyed"}, max_bs=8, budget=10)
    manager = _Manager([rid], walks={rid: "prefill"})
    assert _next_batch(_chunking_scheduler(engine), manager).chunk_ranges == {rid: (0, cut, 40, cut)}


def test_short_prompts_cannot_starve_a_prompt_mid_prefill_under_an_alignment():
    """The prompt mid-prefill keeps the floor of each step, rounded up to the node's alignment:
    a floor of 2 under an alignment of 4 would leave it 2 tokens, too few to cut, while short
    prompts take the rest of the step."""
    rids = ["old", "s0", "s1", "s2"]
    engine = _AlignedEngine(align=4, floor=2, lengths={"old": 40, "s0": 3, "s1": 3, "s2": 3}, max_bs=8, budget=8)
    sched = _chunking_scheduler(engine)
    manager = _Manager(rids, walks=dict.fromkeys(rids, "prefill"))
    queue = manager.queues["wg0"]._ready
    shorts = {rid: queue.pop(rid) for rid in rids[1:]}
    first = _next_batch(sched, manager)
    assert first.chunk_ranges == {"old": (0, 8, 40, 8)}

    manager.land(first)
    queue["old"] = {NODE}
    queue.update(shorts)
    second = _next_batch(sched, manager)
    assert second.chunk_ranges.get("old") == (8, 12, 40, 4)


def test_short_prompts_arriving_every_step_cannot_starve_a_prompt_that_has_not_started():
    """Short prompts that each fit leave less than the floor, rounded up to the node's
    alignment, in every step, as a KV page_size of 256 does at a 512-token budget. The first
    prompt in line keeps the floor whether it has started or not: queued behind them, the
    long prompt never got its first chunk."""
    lengths = collections.defaultdict(lambda: 3, old=40)
    sched = _chunking_scheduler(_AlignedEngine(align=4, floor=2, lengths=lengths, max_bs=64, budget=8))
    manager = _Manager([])
    queue = manager.queues["wg0"]._ready
    shorts = (f"s{i}" for i in itertools.count())

    def arrive(rid):
        manager.per_request_info[rid] = object()
        manager.walks[rid] = "prefill"
        queue[rid] = {NODE}

    arrive(next(shorts))
    arrive("old")
    ran = []
    for _ in range(20):
        for _ in range(3):
            arrive(next(shorts))
        batch = _next_batch(sched, manager)
        manager.land(batch)
        chunk = batch.chunk_ranges.get("old")
        if chunk is not None:
            ran.append(chunk.stride)
            if not chunk.is_final:
                queue["old"] = {NODE}
    assert sum(ran) == 40, f"the long prompt ran {sum(ran)} of its 40 tokens in 20 steps"


@pytest.mark.parametrize("builder", [FIFOBatchBuilder, FairShareBatchBuilder], ids=["fifo", "fair_share"])
@pytest.mark.parametrize("keyed", [True, False], ids=["keyed", "not_keyed"])
def test_short_prompts_that_fill_the_equal_share_every_step_cannot_starve_the_first_prompt_in_line(builder, keyed):
    """Short prompts that each fit an equal share of the budget go in whole and can leave less than the long
    prompt's floor every step. The first prompt in line keeps its own floor (the alignment's if the prefix
    cache keys it, the plain one if not) before the shares are handed out."""
    lengths = collections.defaultdict(lambda: 4, old=40)
    shorts = [f"s{i}" for i in range(80)]
    engine = _AlignedEngine(
        align=8, floor=2, lengths=lengths, aligned=None if keyed else set(shorts), max_bs=4, budget=16,
    )
    sched = _chunking_scheduler(engine)
    sched.batch_builder = builder()
    manager = _Manager([])
    queue = manager.queues["wg0"]._ready
    arrivals = iter(shorts)

    def arrive(rid):
        manager.per_request_info[rid] = object()
        manager.walks[rid] = "prefill"
        queue[rid] = {NODE}

    arrive("old")
    ran = []
    for _ in range(20):
        for _ in range(3):
            arrive(next(arrivals))
        batch = _next_batch(sched, manager)
        manager.land(batch)
        chunk = batch.chunk_ranges.get("old")
        if chunk is not None:
            ran.append(chunk.stride)
            if not chunk.is_final:
                queue["old"] = {NODE}
    assert sum(ran) == 40, f"the long prompt ran {sum(ran)} of its 40 tokens in 20 steps"


def test_a_walk_cap_under_the_floor_cuts_its_rows_to_the_alignment():
    """A walk capped under the chunk floor takes the cap as its floor, rounded down to the
    node's alignment: a cap between two multiples would cut nothing while another row shares it."""
    engine = _AlignedEngine(
        align=4, floor=8, lengths={"p0": 40, "s0": 1}, max_bs=8, budget=16, walk_caps={"prefill": 7},
    )
    sched = _chunking_scheduler(engine)
    first = _next_batch(sched, _Manager(["p0", "s0"], walks={"p0": "prefill", "s0": "prefill"}))
    assert first.chunk_ranges == {"p0": (0, 4, 40, 4)}


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_fair_share_builder_advances_every_prompt_each_step():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    sched.batch_builder = FairShareBatchBuilder()
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})

    assert _next_batch(sched, manager).chunk_ranges == {"p0": (0, 2, 10, 2), "p1": (0, 2, 10, 2)}


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_refused_chunk_waits_out_its_hold_and_runs_the_same_range():
    """An OOM refusal holds the rows and readies them again; nothing landed,
    so the Loop has not moved and the retry runs the same tokens."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (0, 2, 10, 2)}

    sched.admission.hold(["p0"])
    manager.queues["wg0"]._ready.update({"p0": {NODE}, "d0": {NODE}, "d1": {NODE}})
    held = _next_batch(sched, manager)
    assert "p0" not in held.request_to_worker_graph and not held.chunk_ranges

    sched.admission.held_until["p0"] = 0.0  # the backoff ran out
    manager.queues["wg0"]._ready.update({"d0": {NODE}, "d1": {NODE}})
    retry = _next_batch(sched, manager)
    assert retry.chunk_ranges == {"p0": (0, 2, 10, 2)}


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_refused_chunk_mid_prefill_retries_from_where_the_loop_stands():
    """A refused or abandoned step leaves nothing behind to undo: the next
    chunk is cut from the Loop's count, which only a landed chunk moves."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    queue = manager.queues["wg0"]._ready
    manager.land(_next_batch(sched, manager))
    queue["p0"] = {NODE}
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (4, 8, 10, 4)}

    queue["p0"] = {NODE}  # pushed back: the [4, 8) step never ran
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (4, 8, 10, 4)}


def test_a_prompt_that_runs_whole_caps_no_loop():
    """No range: the row's stride ends its Loop, so nothing needs a cap."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, budget=64))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})

    batch = _next_batch(sched, manager)
    assert "p0" in batch.request_to_worker_graph and not batch.chunk_ranges, "it ran whole"
    assert _cap_of(manager, "p0") is None


def test_a_request_removed_mid_prompt_leaves_no_chunk_state():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, cached={"p1": 4}))
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})
    _next_batch(sched, manager)
    assert ("p0", NODE) in sched.chunk_started

    for rid in ("p0", "p1"):
        _clear(rid, sched)

    assert not sched.chunk_started and not sched.cached_prefix


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_walk_cap_holds_its_rows_within_the_steps_budget():
    """can_override_mixed_max_tokens: the prompt's walk is capped at 1 token a
    step inside a budget of 4, where it would otherwise take the 2 the two
    decode rows leave."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, walk_caps={"prefill": 1}))

    first = _next_batch(sched, _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"}))

    assert first.chunk_ranges == {"p0": (0, 1, 10, 1)}
    assert sorted(first.request_to_worker_graph) == ["d0", "d1", "p0"]


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_walk_cap_goes_to_its_first_row():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, walk_caps={"prefill": 2}))
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})

    first = _next_batch(sched, manager)

    assert first.chunk_ranges == {"p0": (0, 2, 10, 2)}


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_fair_share_walk_cap_shares_itself_among_its_rows():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, walk_caps={"prefill": 2}))
    sched.batch_builder = FairShareBatchBuilder()
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})

    first = _next_batch(sched, manager)

    assert first.chunk_ranges == {"p0": (0, 1, 10, 1), "p1": (0, 1, 10, 1)}


def test_fair_share_keeps_short_prompts_when_decode_already_leaves_less_than_floor():
    """When decode rows already leave less than the oldest long prompt's floor, short prompts that fit
    must keep their share instead of being given back for nothing."""
    decode = {f"d{i}": 1 for i in range(8)}
    tokens = {**decode, "p0": 10, "p1": 1}
    # the decode rows leave 2 of 10 tokens, under p0's floor of 4 even with p1 given back
    take, dropped = fill_token_budget(list(tokens), tokens, {"p0", "p1"}, budget=10, min_chunk=4)
    assert take == {**decode, "p1": 1} and dropped == {"p0"}


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_chunked_row_starts_past_its_cached_prefix():
    """Its first chunk moves the Loop from 0 to the chunk's end, so the Loop's
    count is where the next chunk starts."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, cached={"p0": 4}))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})

    first = _next_batch(sched, manager)

    assert first.chunk_ranges == {"p0": (4, 6, 10, 6)}
    assert _cap_of(manager, "p0") == 10
    assert not sched.cached_prefix

    manager.land(first)
    manager.queues["wg0"]._ready.update({"p0": {NODE}, "d0": {NODE}, "d1": {NODE}})
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (6, 8, 10, 2)}


class _TPLeaderEngine(_ChunkingEngine):
    """Rank 0 of a TP instance, whose measure of a row past a cached prefix leases it."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.measured_rows = []
        self.given_back = []

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        if graph_walk == "prefill":
            self.measured_rows.append(rid)
        return super().input_sequence_len(node_name, graph_walk, request_info, inputs, rid)

    def give_back_cached_prefix(self, node_name, rid, graph_walk):
        self.given_back.append(rid)
        return True


@pytest.mark.usefixtures("no_chunk_floor")
def test_on_a_tp_leader_a_row_its_step_leaves_out_gives_back_its_lease_and_is_measured_again():
    """Held while the row waits, rank 0's lease would pin pages its followers don't, and the
    ranks would evict apart. The step that takes the row measures it, and leases, again."""
    engine = _TPLeaderEngine(max_bs=8, cached={"p0": 4, "p1": 4})
    sched = _chunking_scheduler(engine)
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})

    first = _next_batch(sched, manager)

    assert first.chunk_ranges == {"p0": (4, 8, 10, 8)}
    assert engine.given_back == ["p1"] and not sched.cached_prefix

    manager.land(first)
    manager.queues["wg0"]._ready.update({"p0": {NODE}})
    second = _next_batch(sched, manager)

    assert second.chunk_ranges == {"p0": (8, 10, 10, 2), "p1": (4, 6, 10, 6)}
    assert engine.measured_rows == ["p0", "p1", "p1"]
    assert engine.given_back == ["p1"]


def test_a_row_the_cache_holds_whole_is_not_chunked():
    """It runs nothing, so it takes no budget and no range: prepare serves it
    from the cache whole, as it would a row the budget never touched."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, cached={"p0": 10}))
    manager = _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"})

    first = _next_batch(sched, manager)

    assert "p0" in first.request_to_worker_graph and not first.chunk_ranges
    assert not sched.chunk_started and not sched.cached_prefix


@pytest.mark.parametrize("seq_lens,chunk", [
    ([3], (0, 1, 10, 1)),   # the continuing row ran 3 tokens last step: 1 of the 4 is left
    ([-1], (0, 3, 10, 3)),  # unknown: guessed at one token
])
@pytest.mark.usefixtures("no_chunk_floor")
def test_a_merge_charges_its_rows_their_previous_lengths(seq_lens, chunk):
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))

    # a merge takes only its own walk, so the continuing row is a prompt too
    merged = _chain(
        sched, _Manager(["p0"], walks={"p0": "prefill"}), _chain_rows(1),
        target=(NODE, "prefill"), seq_lens=lambda: seq_lens,
    )[1]

    assert merged.chunk_ranges == {"p0": chunk}


def test_a_decode_merge_measures_none_of_the_prompts_parked_under_it():
    """Prompts parked under the combined walk cannot join a decode merge, so
    measuring them would only make every merge estimate its continuing rows
    (one call per row) while the backlog persists."""
    engine = _ChunkingEngine(max_bs=8)
    sched = _chunking_scheduler(engine, {NODE: False})
    parked = _batch(["p0", "p1"], walk=MIXED)
    parked.request_walks = {"p0": "prefill", "p1": "prefill"}
    sched.backlog[(NODE, MIXED)] = parked

    def estimate():
        raise AssertionError("a decode-only merge estimated its continuing rows")

    _chain(
        sched, _Manager([]), _chain_rows(4), target=(NODE, WALK), seq_lens=estimate,
    )[1]

    assert engine.measured == []
    assert sorted(sched.backlog[(NODE, MIXED)].request_to_worker_graph) == ["p0", "p1"]


def test_rows_that_use_up_the_budget_leave_a_prompt_the_chunk_floor():
    """A merge whose continuing rows ran the whole budget of 4 leaves the
    prompt nothing; it still runs the floor (the whole budget here, which is
    under the default min_chunk_tokens), not a token a step."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))

    merged = _chain(
        sched, _Manager(["p0"], walks={"p0": "prefill"}), _chain_rows(4),
        target=(NODE, "prefill"), seq_lens=lambda: [1, 1, 1, 1],
    )[1]

    assert merged.chunk_ranges == {"p0": (0, 4, 10, 4)}


def test_a_last_chunk_under_the_floor_waits_rather_than_running_the_step_over():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, cached={"p0": 7}))

    first = _next_batch(sched, _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"}))

    # the decode rows leave 2 of 4, under the floor of 4: the prompt's last 3
    # wait for the next step rather than run the step over its budget
    assert first.chunk_ranges == {}
    assert sorted(first.request_to_worker_graph) == ["d0", "d1"]


def test_a_last_chunk_that_fits_runs_whole_and_takes_no_range():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8, cached={"p0": 8}))

    first = _next_batch(sched, _Manager(["d0", "p0", "d1"], walks={"p0": "prefill"}))

    # the prompt's last 2 fit what the decode rows leave, so it takes no range.
    # The worker reads that as running whole, whose stride ends the row's
    # chunk Loop (test_chunk_loop_stop.py).
    assert first.chunk_ranges == {}
    assert sorted(first.request_to_worker_graph) == ["d0", "d1", "p0"]


def test_a_merge_with_no_rows_to_size_never_estimates_its_own():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))

    def estimate():
        raise AssertionError("estimated the continuing rows with nothing to size")

    # a steady decode merge: nothing fresh, so the estimate is never asked for
    assert _chain(
        sched, _Manager([]), _chain_rows(1), target=(NODE, "prefill"), seq_lens=estimate,
    )[1] is None


# --- a row mid-prefill takes its next chunk in the speculation merge


def _mid(rid, start, walk="prefill"):
    return MidPrefillRow(rid, "wg0", walk, start, 10)


def test_a_mixing_merge_runs_the_next_chunk_of_a_row_whose_chunk_is_in_flight():
    """Its node is off the ready queue until the chunk lands, so the merge is
    handed it, and cuts from where the chunk in flight ends."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8), {NODE: True})
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (0, 4, 10, 4)}

    merged = _chain(
        sched, manager, _chain_rows(1), target=(NODE, WALK),
        mid_prefill=[_mid("p0", 4)], seq_lens=lambda: [1],
    )[1]

    assert merged.chunk_ranges == {"p0": (4, 8, 10, 4)}
    assert merged.incomplete_node_rids == {"p0"}
    assert not manager.pops[1:], "nothing popped: the row's node is in flight"


def _in_flight_step_with_a_row_mid_prefill() -> ScheduledBatch:
    batch = _batch(["d0", "p0", "p1"])
    batch.request_walks = {"p0": "prefill", "p1": "prefill"}
    batch.chunk_ranges = {"p0": ChunkRange(0, 4, 10, 4), "p1": ChunkRange(0, 6, 6, 6)}
    batch.incomplete_node_rids = {"p0"}
    return batch


def test_continuing_rows_split_loop_back_from_mid_prefill():
    """A row mid-prefill runs again from its held inputs, from where N's chunk
    ends; the others continue from the loop-back, and a finished prompt (p1)
    is left to the target walk's own rows."""
    batch = _in_flight_step_with_a_row_mid_prefill()

    rows = batch.get_continuing_rows(NODE, ["d0", "p1"], None, {(NODE, "prefill")})

    assert rows.loop_back == ["d0", "p1"]
    assert rows.mid_prefill == [MidPrefillRow("p0", "wg0", "prefill", 4, 10)]


def test_continuing_rows_leave_out_a_row_tearing_down_and_a_walk_not_speculated():
    batch = _in_flight_step_with_a_row_mid_prefill()

    torn = batch.get_continuing_rows(NODE, ["d0"], {"p0"}.__contains__, {(NODE, "prefill")})
    off = batch.get_continuing_rows(NODE, ["d0"], None, set())
    other_node = batch.get_continuing_rows("other", ["d0"], None, {("other", "prefill")})

    assert torn == (["d0"], []) and off == (["d0"], []) and other_node == (["d0"], [])


def test_a_merge_that_keeps_to_its_walk_leaves_a_row_mid_prefill_to_its_chunk_landing():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8), {NODE: False})
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    _next_batch(sched, manager)

    merged = _chain(
        sched, manager, _chain_rows(1), target=(NODE, WALK),
        mid_prefill=[_mid("p0", 4)], seq_lens=lambda: [1],
    )[1]

    assert merged is None


@pytest.mark.usefixtures("no_chunk_floor")
def test_a_row_mid_prefill_the_merge_leaves_out_is_neither_parked_nor_readied():
    """Left out by the cap, it waits for its chunk to land, which readies it."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs={MIXED: 2, WALK: 8, "prefill": 8}), {NODE: True})
    sched.batch_builder = FairShareBatchBuilder()  # so both rows are mid-prefill
    manager = _Manager(["p0", "p1"], walks={"p0": "prefill", "p1": "prefill"})
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (0, 2, 10, 2), "p1": (0, 2, 10, 2)}
    # the step takes the chain's row, which holds the step, then the earliest prompt
    for rid in ("c0", "p0", "p1"):
        sched.lifecycle.add(rid, str(rid))
    sched.note_ran(ScheduledBatch(node_name=NODE, graph_walk=WALK, request_to_worker_graph={"c0": 0}))

    merged = _chain(
        sched, manager, _chain_rows(1), target=(NODE, WALK),
        mid_prefill=[_mid("p0", 2), _mid("p1", 2)], seq_lens=lambda: [1],
    )[1]

    assert list(merged.request_to_worker_graph) == ["p0"]
    assert not sched.backlog
    assert not manager.queues["wg0"].get_ready_node_names()


def test_the_last_chunk_of_a_row_mid_prefill_runs_whole_in_the_merge():
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8), {NODE: True})
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    _next_batch(sched, manager)

    merged = _chain(
        sched, manager, _chain_rows(1), target=(NODE, WALK),
        mid_prefill=[_mid("p0", 8)], seq_lens=lambda: [1],
    )[1]

    assert merged.chunk_ranges == {"p0": (8, 10, 10, 2)}
    assert not merged.incomplete_node_rids


def test_a_prompt_chain_alone_runs_the_next_chunk_of_its_row_in_flight():
    """A chunk-only step speculates with no continuing row: the merge is
    handed only the rows mid-prefill, and keeps to their walk."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8), {NODE: False})
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (0, 4, 10, 4)}
    # a decode row comes ready behind it
    manager.per_request_info["d0"], manager.walks["d0"] = object(), WALK
    manager.ingest("d0")

    merged = _chain(
        sched, manager, _chain_rows(0), target=(NODE, "prefill"),
        mid_prefill=[_mid("p0", 4)],
    )[1]

    assert merged.chunk_ranges == {"p0": (4, 8, 10, 4)}
    assert list(merged.request_to_worker_graph) == ["p0"], "a decode row is another walk's"


def test_a_cleared_speculative_chunk_leaves_nothing_to_undo():
    """A speculation cut [4, 8) and was cleared: the next chunk is cut from
    the Loop, which counted only what landed."""
    sched = _chunking_scheduler(_ChunkingEngine(max_bs=8))
    manager = _Manager(["p0"], walks={"p0": "prefill"})
    first = _next_batch(sched, manager)
    _chain(
        sched, manager, _chain_rows(0), target=(NODE, "prefill"),
        mid_prefill=[_mid("p0", 4)],
    )[1]

    manager.land(first)
    manager.queues["wg0"]._ready["p0"] = {NODE}
    assert _next_batch(sched, manager).chunk_ranges == {"p0": (4, 8, 10, 4)}


def test_a_queued_request_is_not_asked_again_until_the_engine_admits_it():
    engine = _QueuingEngine(queued={"b"})
    sched = _scheduler(engine)
    for _ in range(3):
        assert not sched.admission.check_ready(NODE, "b", None)
    assert engine.checked == ["b"], "every pass asked the engine about a request it had queued"

    engine.admit("b")
    bound(sched, _Manager(["b"])).admission._unpark()

    assert sched.admission.check_ready(NODE, "b", None), "an admitted request stayed parked"


def test_removal_forgets_a_parked_request():
    sched = _scheduler(_QueuingEngine(queued={"b"}))
    assert not sched.admission.check_ready(NODE, "b", None)

    _clear("b", sched)

    assert not any(sched.admission.parked.values()), "a recycled handle would start parked"


def test_a_follower_runs_the_leaders_chunks():
    """The leader alone cuts chunks; a follower takes them off the head, so
    its chunk Loop ends on the same step as the leader's."""
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = _scheduler(_Engine(max_bs=8))
    sched.lockstep.enqueue_follow(ScheduleTPNode(
        node_name=NODE, graph_walk=WALK, request_ids=["t0", "t1", "t2"],
        chunk_starts=[0, -1, 6], chunk_ends=[8, -1, 10], chunk_totals=[10, -1, 10],
        chunk_strides=[8, -1, 4],
    ))
    manager = _Manager(["t0", "t1", "t2"])
    sched.chunk_loop_walks = {NODE: frozenset({WALK})}
    sched.lockstep._chunk_loop_walks = sched.chunk_loop_walks

    batch = _next_batch(sched, manager)

    assert batch.chunk_ranges == {"t0": (0, 8, 10, 8), "t2": (6, 10, 10, 4)}
    assert batch.incomplete_node_rids == {"t0"}
    assert _cap_of(manager, "t0", WALK) == 10, "t0's first chunk caps its Loop, as on the leader"
    assert _cap_of(manager, "t2", WALK) is None, "t2 was capped on its first chunk"


def test_a_follower_step_without_chunks_takes_no_ranges():
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = _scheduler(_Engine(max_bs=8))
    sched.lockstep.enqueue_follow(ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["t0", "t1"]))

    batch = _next_batch(sched, _Manager(["t0", "t1"]))

    assert (batch.chunk_ranges, batch.incomplete_node_rids) == ({}, set())


def test_a_follower_refuses_chunk_lists_that_do_not_match_its_rows():
    """The ranks disagree on the step: it raises before any row is popped."""
    from mstar.utils.ipc_format import ScheduleTPNode

    sched = _scheduler(_Engine(max_bs=8))
    head = ScheduleTPNode(
        node_name=NODE, graph_walk=WALK, request_ids=["t0", "t1"],
        chunk_starts=[4], chunk_ends=[8], chunk_totals=[10], chunk_strides=[4],
    )
    sched.lockstep.enqueue_follow(head)
    manager = _Manager(["t0", "t1"])

    with pytest.raises(ValueError):
        _next_batch(sched, manager)

    assert sched.lockstep.follow_head() is head
    assert set(manager.queues["wg0"].get_ready_node_names()) == {"t0", "t1"}
