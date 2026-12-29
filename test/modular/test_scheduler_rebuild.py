"""A rebuild runs as rows mid-prefill that the worker's log holds, offered where a chunk in flight is.

Readiness answers a dropped request with a rebuild. The scheduler opens the rebuild in the log, and the request's
decode row waits until the log lands it, even if the request is let back in for room meanwhile. From then on the
log offers the rebuild's next chunk
the way the scheduler offers a speculation's chunk in flight, so the walk's caps, token budget and pick treat it
as a prompt mid-prefill. Nothing popped it, so nothing pushes it back or parks it in a backlog, and a chunk in
flight is offered again only as its step's continuation.
"""

from __future__ import annotations

import math
import sys
from array import array
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from test_rebuild_policy import POLICY, _graphs, _kept, _record
from test_scheduler_room import NODE, _rids
from test_scheduler_room import _Engine as _RoomEngine
from test_scheduler_room import _Runtime as _RoomRuntime
from test_scheduler_room import _State as _RoomState

from mstar.engine.chunking import ChunkRange
from mstar.engine.resources import Residency
from mstar.engine.resources.step import FULL_ADMIT_OK, FULL_ADMIT_REBUILD
from mstar.model.submodule_base import InputSeqLenInfo
from mstar.testing_utils.worker import make_scheduler
from mstar.worker.chunk_loops import ChunkLoops
from mstar.worker.host_pool import HostPool
from mstar.worker.micro_scheduler import MidPrefillRow
from mstar.worker.rebuild import PlannedRow, RebuildCursor, Rebuilds
from mstar.worker.scheduled_batch import ScheduledBatch

(PREFILL,), DECODE, MIXED = POLICY.walks, "decode", "mixed"
R = "r"
SIGNALS = ("new_token",)


class _Runtime(_RoomRuntime):
    """Pops that report the walk's output signals, as the graph runtime's do."""

    def pop_rids(self, node_name, graph_walk, request_ids, check_ready=False):
        return super().pop_rids(node_name, graph_walk, request_ids, check_ready)._replace(output_signals=SIGNALS)

    def pop_walk_rids(self, node_name, rows):
        popped = super().pop_rids(node_name, None, rows.rids)
        return popped._replace(
            rid_walk_idx=[rows.walks.index(self.walks[rid]) for rid in popped.wg_ids.keys],
            walk_output_signals=[SIGNALS] * len(rows.walks),
        )

    def get_output_signals(self, node_name, graph_walk):
        return list(SIGNALS)


class _State(_RoomState):
    """Forward-pass infos that name each request's walk, which a rebuild starts from."""

    def get_fwd_info(self, rid, partition):
        return SimpleNamespace(graph_walk=self.runtime.walks.get(rid))


class _Engine(_RoomEngine):
    """Readiness that answers ``dropped`` with a rebuild, a token budget, ``cached`` tokens of every rebuild in the
    prefix cache, and at most ``prompts`` prompt rows in a step beside decode rows."""

    def __init__(self, max_bs=8, budget=None, chunkable=True, cached=0, dropped=(), prompts=None):
        super().__init__(max_bs)
        self.budget, self.chunkable, self.cached, self.dropped = budget, chunkable, cached, set(dropped)
        self.prompts = prompts
        self.readied, self.prepared = [], []

    def get_max_rows_in_combined(self, node_name, graph_walk):
        return self.prompts if graph_walk == PREFILL else None

    def residency(self, node_name, rid):
        return Residency.DROPPED if rid in self.dropped else Residency.RESIDENT

    def get_max_batch_tokens(self, node_name, graph_walk):
        return self.budget

    def supports_chunked_prefill(self, node_name, graph_walk):
        return self.chunkable

    def min_chunk_tokens(self, budget, align=1):
        return 1

    def chunk_alignment(self, node_name):
        return 1

    def walk_token_caps(self, node_name, graph_walk):
        return None

    def unserved_len(self, node_name, graph_walk, info, rid, length, end):
        return InputSeqLenInfo(end - self.cached, cached_prefix=self.cached)

    def check_ready(self, node_name, rid, fwd_info, allow_reload=True):
        self.readied.append(rid)
        return FULL_ADMIT_REBUILD if rid in self.dropped else FULL_ADMIT_OK

    def prepare_rebuild(self, node_name, rid, rebuild):
        self.prepared.append((rid, list(rebuild.sampled)))

    def admit_waiting(self, published_of):
        return []


def _scheduler(walks, combined=False, runtime_type=None, chunk_loops=None, **engine):
    engine = _Engine(**engine)
    runtime = (runtime_type or _Runtime)(walks)
    state = _State(runtime)
    sched = make_scheduler(
        SimpleNamespace(get_engine=lambda name: engine), parallel_leader_nodes={NODE},
        combined_walk_of={(NODE, PREFILL): MIXED, (NODE, DECODE): MIXED} if combined else None,
        graph_runtime=runtime, request_state=state,
        rebuilds=Rebuilds({NODE: POLICY}, _graphs(), HostPool(1 << 10, torch.device("cpu"))),
        chunk_loops=chunk_loops,
    )
    return sched, runtime, state, engine


def _rebuilding(sched, rid=R, total=20, done=0):
    """``rid``'s rebuild on ``NODE``, ``done`` of its ``total`` tokens in."""
    row = PlannedRow(PREFILL, total, total, _record(range(total)))
    sched.rebuilds._cursors[(NODE, rid)] = RebuildCursor((row,), array("i", [total]), done=done)


def test_a_dropped_requests_decode_row_waits_and_starts_one_rebuild():
    sched, runtime, state, engine = _scheduler({"d0": DECODE}, dropped={"d0"})
    sched.rebuilds._kept[NODE]["d0"] = _kept([1, 2, 3], 4)

    sched.next_batch()
    sched.next_batch()

    assert engine.prepared == [("d0", [4])], "the KV would lay the stream out twice, or not at all"
    assert sched.rebuilds.rebuilding("d0", NODE) and "d0" in runtime.ready, "the decode row ran before its KV"
    assert engine.readied.count("d0") == 1, "a waiting decode row asks the engine on every pass"


def test_a_decode_row_runs_once_its_rebuild_lands():
    sched, runtime, state, engine = _scheduler({"d0": DECODE})
    _rebuilding(sched, "d0")

    assert sched.next_batch().rebuild_rids == {"d0"} and not engine.readied
    sched.rebuilds.land_chunk("d0", NODE, None)

    assert _rids(sched.next_batch()) == ["d0"], "the rebuilt request would never decode again"


def test_a_request_let_back_in_for_room_mid_rebuild_starts_no_second_rebuild():
    sched, runtime, state, engine = _scheduler({"d0": DECODE}, dropped={"d0"})
    _rebuilding(sched, "d0")
    sched.admission.parked[NODE] = {"d0"}  # it asked for room again, and the room is there now
    engine.admit_waiting = lambda published_of: [(NODE, "d0")]

    batch = sched.next_batch()

    assert batch.rebuild_rids == {"d0"} and not engine.readied, "the decode row would run before its KV is back"


def test_a_rebuild_row_shares_a_step_with_its_walks_decode_rows():
    sched, runtime, state, _ = _scheduler({"d0": DECODE}, combined=True)
    _rebuilding(sched)

    batch = sched.next_batch()

    assert _rids(batch) == [R, "d0"] and batch.rebuild_rids == {R}, "the rebuild would take a step of its own"
    assert batch.graph_rows() == {"d0": "wg0"}, "the graph runtime would be handed a row it holds no node of"


def test_a_long_rebuild_is_cut_by_the_walks_budget_and_resumes_where_it_stopped():
    sched, _, state, _ = _scheduler({}, budget=8)
    _rebuilding(sched, total=20)

    first = sched.next_batch()
    sched.rebuilds.land_chunk(R, NODE, first.chunk_ranges[R])
    second = sched.next_batch()

    assert first.chunk_ranges[R] == ChunkRange(0, 8, 20, 8) and first.incomplete_node_rids == {R}
    assert second.chunk_ranges[R] == ChunkRange(8, 16, 20, 8), "the rebuild would run past the budget, or again"


@pytest.mark.parametrize("engine", [{"budget": None}, {"budget": 8, "chunkable": False}])
def test_a_rebuild_of_a_walk_the_deployment_doesnt_chunk_runs_whole(engine):
    sched, _, state, _ = _scheduler({}, **engine)
    _rebuilding(sched, total=20)

    batch = sched.next_batch()

    assert _rids(batch) == [R] and not batch.chunk_ranges, "a walk that can't be cut would be split"


def test_a_rebuild_starts_past_its_cached_prefix():
    sched, _, state, _ = _scheduler({}, budget=8, cached=8)
    _rebuilding(sched, total=20)

    batch = sched.next_batch()

    assert batch.chunk_ranges[R] == ChunkRange(8, 16, 20, 16), "the rebuild would recompute what the cache holds"


class _Prefilling(_Runtime):
    """Every prompt stands 4 tokens into its 10 on its chunk Loop."""

    def loop_progress(self, node_name, rids, graph_walks, loop_names):
        return [4] * len(rids), [10] * len(rids)


def test_a_prompt_dropped_mid_prefill_runs_its_chunks_again_up_to_where_its_loop_stands():
    sched, _, _, engine = _scheduler(
        {R: PREFILL}, runtime_type=_Prefilling, chunk_loops=ChunkLoops({(NODE, PREFILL)}), budget=8, dropped={R},
    )
    # its one prefill step was recorded on its first chunk
    sched.rebuilds._kept[NODE][R] = _kept(range(10))

    rebuild = sched.next_batch()

    assert sched.rebuilds.rebuilding(R, NODE) and not engine.prepared, (
        "the KV would lay the prompt out again over unkept ids"
    )
    assert rebuild.rebuild_rids == {R} and rebuild.chunk_ranges[R] == ChunkRange(0, 4, 4, 4), (
        "the rebuild would run past where the prompt stood, or whole, with no input of its own"
    )
    assert (R, NODE) in sched.chunk_started, "the prompt's next chunk would lose its place ahead of newer prompts"


def test_a_prompt_rebuilt_mid_prefill_keeps_its_place_ahead_of_prompts_that_started_after_it():
    sched, _, _, _ = _scheduler(
        {R: PREFILL}, runtime_type=_Prefilling, chunk_loops=ChunkLoops({(NODE, PREFILL)}), budget=8, dropped={R},
    )
    sched.rebuilds._kept[NODE][R] = _kept(range(10))
    for rid in (R, "p"):
        sched.chunk_started[(rid, NODE)] = next(sched._chunk_starts)

    sched.next_batch()

    assert sched.chunk_started[(R, NODE)] < sched.chunk_started[("p", NODE)], (
        "the rebuild's first chunk put R's prompt behind p's, which started after it"
    )


def test_a_chunk_in_flight_is_offered_only_as_its_steps_continuation():
    sched, _, state, _ = _scheduler({}, budget=8)
    _rebuilding(sched, total=20, done=8)
    sched.in_flight_rids.add(R)

    assert sched.next_batch() is None, "a chunk in flight would run a second time"
    chain = sched.pick_chain_step((NODE, PREFILL), [], [MidPrefillRow(R, "wg0", PREFILL, 16, 20)])
    batch = sched.take_chain_step(chain)

    assert batch.chunk_ranges[R] == ChunkRange(16, 20, 20, 4) and batch.rebuild_rids == {R}


@pytest.mark.parametrize("why", ["held", "failed", "removing", "waiting for room"])
def test_a_rebuild_whose_request_the_scheduler_wouldnt_run_waits(why):
    sched, _, state, _ = _scheduler({})
    _rebuilding(sched)
    if why == "held":
        sched.admission.held_until[R] = math.inf
    elif why == "failed":
        sched.lifecycle.failed_rids.add(R)
    elif why == "waiting for room":
        sched.admission.parked[NODE] = {R}
    else:
        sched.lifecycle.pending_removes[R] = -1

    assert sched.next_batch() is None, "a torn-down, held or waiting request would prefill again"
    assert sched.rebuilds.rebuilding(R, NODE), "the rebuild left the log before anything decided its request"


def test_a_rebuild_left_out_of_a_full_step_stays_in_the_log():
    sched, _, state, _ = _scheduler({"p0": PREFILL}, max_bs=1)
    sched.lifecycle.add("p0", "p0")
    sched.lifecycle.add(R, R)
    _rebuilding(sched)

    assert _rids(sched.next_batch()) == ["p0"]
    assert not any(R in batch.request_to_worker_graph for batch in sched.backlog.values()), (
        "a backlog would hold a row no queue gave it"
    )
    assert _rids(sched.next_batch()) == [R], "the rebuild would never run"


@pytest.mark.parametrize("step", ["its_own", "parked_behind_it", "a_chains"])
def test_a_prompt_popped_beside_a_rebuild_row_routes_its_walks_outputs(step):
    parked = step == "parked_behind_it"
    sched, _, state, _ = _scheduler({R: DECODE, "p0": PREFILL}, max_bs=1 if parked else 8)
    sched.lifecycle.add(R, R)
    sched.lifecycle.add("p0", "p0")
    _rebuilding(sched)

    if step == "a_chains":
        batch = sched.take_chain_step(sched.pick_chain_step((NODE, PREFILL), []))
    else:
        batch = sched.next_batch()
    if parked:
        sched.rebuilds.land_chunk(R, NODE, None)
        batch = sched.next_batch()

    assert _rids(batch) == (["p0"] if parked else [R, "p0"])
    assert batch.output_signals == list(SIGNALS), "the prompt's first token would reach its decode row as no tensor"


def test_a_mixing_chain_takes_a_waiting_rebuild_row():
    sched, _, state, _ = _scheduler({}, combined=True, budget=64)
    _rebuilding(sched)

    chain = sched.pick_chain_step((NODE, DECODE), ["c0"])
    batch = sched.take_chain_step(chain, pre_existing_batch_size=1)

    assert [row.request_id for row in chain.rebuilds] == [R] and batch.rebuild_rids == {R}, (
        "decode would sit out every chunk of the rebuild"
    )


def test_a_chain_that_doesnt_mix_yields_to_a_rebuild_of_another_walk():
    sched, runtime, state, _ = _scheduler({})
    runtime.has_ready_excluding = lambda exclude, exclude_target: False  # nothing on the queues
    _rebuilding(sched)

    assert sched.has_ready_excluding((NODE, DECODE)), "a decode chain would speculate past the rebuild"
    assert not sched.has_ready_excluding((NODE, PREFILL)), "a chain of the rebuild's walk takes it itself"
    sched.in_flight_rids.add(R)
    assert not sched.has_ready_excluding((NODE, DECODE)), "a chain would yield to a chunk in flight"


def test_no_chunk_loop_is_capped_for_a_rebuild_row():
    sched, runtime, state, _ = _scheduler({}, budget=8)
    sched.chunk_loop_walks = {NODE: frozenset({PREFILL})}
    capped = []
    runtime.set_loop_caps = lambda node, rids, walks, loops, caps: capped.extend(rids)
    _rebuilding(sched)

    sched.next_batch()

    assert not capped, "the walk's chunk Loop would be capped for a request that left it"


def test_pending_rows_and_a_refill_count_waiting_rebuilds():
    sched, _, state, _ = _scheduler({"p0": PREFILL})
    _rebuilding(sched)
    _rebuilding(sched, "r1")
    sched.in_flight_rids.add("r1")

    assert sched.pending_rows()[NODE] == 2, "the worker would report its node idle with a rebuild waiting"
    assert sched.could_refill(NODE, PREFILL, {"p0"}), "a refused step would hold its row though the rebuild refills it"


def test_a_chain_takes_a_rebuild_and_leaves_the_requests_parked_decode_row_queued():
    sched, runtime, state, _ = _scheduler({"c0": DECODE, "d0": DECODE, "d1": DECODE}, combined=True, budget=64)
    queues = runtime.get_ready_nodes
    runtime.get_ready_nodes = lambda exclude, target=None, exclude_target=None: queues(exclude)  # all one mixed key
    runtime.ready.discard("c0")  # the chain's own row, in flight
    _rebuilding(sched, "d0")

    chain = sched.pick_chain_step((NODE, DECODE), ["c0"])
    batch = sched.take_chain_step(chain, pre_existing_batch_size=1)

    assert _rids(batch) == ["d0", "d1"] and batch.rebuild_rids == {"d0"}
    assert "d0" in runtime.ready, "the parked decode row would be popped into its own rebuild's step"


def _mixing_chain(prompts, dropped=(R,), room=1):
    """A decode chain over ``c0`` whose mixed steps have ``room`` for prompt rows, with ``prompts`` waiting in arrival
    order, all mid-prefill, those in ``dropped`` out of the KV. ``step`` builds the chain's next step."""
    sched, runtime, _, engine = _scheduler(
        {"c0": DECODE, **dict.fromkeys(prompts, PREFILL)}, combined=True, runtime_type=_Prefilling,
        chunk_loops=ChunkLoops({(NODE, PREFILL)}), budget=64, dropped=dropped, prompts=room,
    )
    queues = runtime.get_ready_nodes
    runtime.get_ready_nodes = lambda exclude, target=None, exclude_target=None: queues(exclude)  # all one mixed key
    runtime.ready.discard("c0")  # in flight
    for rid in ("c0", *prompts):
        sched.lifecycle.add(rid, rid)
    for rid in dropped:
        sched.rebuilds._kept[NODE][rid] = _kept(range(10))
    sched.note_ran(ScheduledBatch(NODE, DECODE, request_to_worker_graph={"c0": "wg0"}))  # it holds the step

    def step():
        chain = sched.pick_chain_step((NODE, DECODE), ["c0"])
        return sched.take_chain_step(chain, pre_existing_batch_size=1)
    return sched, runtime, engine, step


def _parked(sched):
    return [rid for batch in sched.backlog.values() for rid in batch.request_to_worker_graph]


def _land(sched, engine, batch):
    """``batch``'s rebuild rows have run, as `StepExecutor` lands them."""
    for rid in batch.rebuild_rids:
        sched.rebuilds.land_chunk(rid, NODE, batch.chunk_ranges.get(rid))
        if not sched.rebuilds.rebuilding(rid, NODE):
            engine.dropped.discard(rid)


def test_a_dropped_prompt_a_mixed_step_has_no_room_for_is_not_parked_beside_its_rebuild():
    """A Qwen3.5-9B server with a full KV pool failed all of its 120 running requests at once. A mixed step takes four
    prompt rows, and the chain parked the ones past them without asking if they were ready. For a dropped prompt, the
    next readiness check started a rebuild, and the step after held the request twice, from the log and the backlog."""
    sched, runtime, engine, step = _mixing_chain(["p0", R])

    assert _rids(step()) == ["p0"]
    assert step() is None and sched.rebuilds.rebuilding(R, NODE), "nothing started the rebuild"
    rebuild = step()  # raised "a rid is in both halves of a merge"

    assert _rids(rebuild) == [R] and rebuild.rebuild_rids == {R}
    assert R in runtime.ready and not _parked(sched), "the prompt's row left its queue before its rebuild landed"
    _land(sched, engine, rebuild)

    prompt = step()
    assert _rids(prompt) == [R] and not prompt.rebuild_rids, "the prompt never went on from where it stood"
    assert R not in runtime.ready and not _parked(sched), "the prompt would run its next chunk twice"


def test_a_step_built_after_the_chain_ends_takes_a_left_out_prompts_rebuild_once():
    sched, runtime, engine, step = _mixing_chain(["p0", R])
    step()  # leaves R out

    batch = sched.next_batch() or sched.next_batch()  # raised "a rid is in both halves of a merge"

    assert _rids(batch) == [R] and batch.rebuild_rids == {R}
    assert R in runtime.ready and not _parked(sched), "the prompt's row left its queue before its rebuild landed"


def test_a_prompt_whose_rebuild_chunk_is_in_flight_is_not_parked():
    """The log doesn't offer a rebuild whose chunk is in flight, so the scan sees the request's queued row."""
    sched, runtime, engine, step = _mixing_chain(["p0", R])
    rows = tuple(PlannedRow(PREFILL, 4, 4, _record(range(4))) for _ in range(2))
    sched.rebuilds._cursors[(NODE, R)] = RebuildCursor(rows, array("i"))
    sched.in_flight_rids.add(R)

    assert _rids(step()) == ["p0"]
    sched.rebuilds.land_chunk(R, NODE, None)  # its first row, of two
    sched.in_flight_rids.clear()
    batch = step()  # raised "a rid is in both halves of a merge"

    assert _rids(batch) == [R] and batch.rebuild_rids == {R}
    assert R in runtime.ready and not _parked(sched), "the prompt's row left its queue before its rebuild landed"


def test_a_chains_step_takes_its_own_parked_fresh_and_rebuild_rows_once_each():
    sched, runtime, engine, step = _mixing_chain(["p0", "p1", R, "p2"], room=2)
    assert _rids(step()) == ["p0", "p1"] and _parked(sched) == ["p2"], "a prompt with its KV still waits in line"
    assert not sched._readiness(NODE)(R) and sched.rebuilds.rebuilding(R, NODE)
    runtime.walks["d0"] = DECODE
    runtime.ready.add("d0")
    sched.request_state.per_request_info["d0"] = object()
    sched.lifecycle.add("d0", "d0")

    batch = step()

    assert sorted(_rids(batch)) == ["d0", "p2", R] and batch.rebuild_rids == {R}
    assert not _parked(sched) and runtime.ready == {R}, "a row was lost, or left where it would run again"


def test_a_rebuilt_prompt_is_parked_like_any_other():
    sched, runtime, engine, step = _mixing_chain([R, "p0"])
    assert _rids(step()) == ["p0"], "a dropped prompt held up the ones behind it"
    _land(sched, engine, step())
    runtime.walks["p1"] = PREFILL
    runtime.ready.add("p1")
    sched.chunk_started[("p1", NODE)] = -1  # an older prompt

    assert _rids(step()) == ["p1"] and _parked(sched) == [R]
    assert _rids(step()) == [R] and not _parked(sched), "its prompt never went on"


@pytest.mark.parametrize("steps", [1, 2, 3], ids=["left out of a step", "its rebuild waiting", "its rebuild run"])
def test_a_dropped_prompt_cancelled_midway_leaves_nothing_behind(steps):
    sched, runtime, engine, step = _mixing_chain(["p0", R])
    for _ in range(steps):
        batch = step()
    if steps == 3:
        _land(sched, engine, batch)

    sched.rebuilds.remove_request(R)
    sched.clear_rid(R)
    sched.admission.clear(R)
    runtime.ready.discard(R)

    assert not _parked(sched) and not sched.rebuilds.cursors() and not sched.pending_rows()[NODE]
    assert (R, NODE) not in sched.chunk_started and step() is None, "a cancelled request would run"
