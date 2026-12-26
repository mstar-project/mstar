"""A fresh rid merged into a speculative step keeps its final stream chunk.

A stream-consuming node in a loop with no stop of its own (nemotron_duplex's
``nano_llm``) ends when it consumes its stream's final chunk:
``ExecutingBatch.final_stream_rids`` stops the loop in postprocess and
``partition_done_rids`` reports the partition done. A rid that left the
speculation chain (it caught up with its stream, or waited in the backlog) has
its final chunk ingested by the plain stream poll, and can then join another
chain's speculative step as a FRESH rid. Its final flag rides on the fresh
batch's edges, not on the chunks the speculation polls itself, so the step has
to take it from there; dropping it leaves the loop waiting forever for a chunk
the stream will never send.

Drives the real ``Speculator._try_speculate_next`` / ``Speculator.follow``,
``SpeculationBuilder.assemble`` and ``StreamBufferManager.settle_final``; the scheduler, graph
runtime and tensor store are stubs that hand back one continuing and one fresh
rid.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from mstar.conductor.request_info import CurrentForwardPassInfo  # noqa: E402
from mstar.engine.chunking import ChunkRange  # noqa: E402
from mstar.graph.runtime.base import (  # noqa: E402
    ColumnarEdgeSpecs,
    SpeculationOutput,
    SpeculationPrepOutput,
)
from mstar.streaming.chunk_policy import FixedChunkPolicy  # noqa: E402
from mstar.testing_utils.worker import make_services  # noqa: E402
from mstar.worker.batch_builder import StepPick, fill_token_budget_in_start_order  # noqa: E402
from mstar.worker.micro_scheduler import (  # noqa: E402
    ChainPick,
    MicroScheduler,
    PopReadyResult,
    ScheduledBatch,
)
from mstar.worker.rebuild import Rebuilds  # noqa: E402
from mstar.worker.request_lifecycle import RequestLifecycle  # noqa: E402
from mstar.worker.services import WorkerLayout  # noqa: E402
from mstar.worker.speculation import SpeculationTarget, Speculator  # noqa: E402
from mstar.worker.stream_buffers import StreamBufferManager  # noqa: E402

NODE, WALK, LOOP, PART, STREAM = "nano_llm", "decode", "decode_loop", "LLM", "audio_frame"
CONTINUING, FRESH = 1, 2


def _edges(rows) -> ColumnarEdgeSpecs:
    """``rows``: (rid, signal, is_final) per edge, one tensor each."""
    block = ColumnarEdgeSpecs.empty()
    for i, (rid, signal, is_final) in enumerate(rows):
        block.add(rid, signal, [i + 1], is_final)
    return block


def _fresh_edges(final: bool) -> ColumnarEdgeSpecs:
    # what the plain poll ingested for FRESH: its fed-back token and its
    # stream's last chunk
    return _edges([(FRESH, "prev_text", False), (FRESH, STREAM, final)])


def _prep() -> SpeculationPrepOutput:
    # CONTINUING's loop-back; its own next chunk is not in yet
    return SpeculationPrepOutput(
        consumed_streaming_edge_idxs=[], ready_rids=[CONTINUING], wg_ids=[0],
        input_edges=_edges([(CONTINUING, "prev_text", False)]),
    )


def _speculator(scheduler, runtime, lockstep=None):
    def stream_state():
        sbuf = SimpleNamespace(policy=FixedChunkPolicy(chunk_size=1))
        return SimpleNamespace(stream_buffers={STREAM: sbuf}, ended_streams=set())

    fwd = {
        rid: CurrentForwardPassInfo(
            request_id=rid, graph_walk=WALK, fwd_index=0, random_seed=0, max_tokens=0,
        ) for rid in (CONTINUING, FRESH)
    }
    tensor_manager = SimpleNamespace(
        get_tensor=lambda uuid: torch.tensor([uuid]),
        get_tensors=lambda uuids: [torch.tensor([u]) for u in uuids],
    )
    request_state = SimpleNamespace(
        per_request_info={rid: stream_state() for rid in fwd},
        get_fwd_info=lambda rid, partition: fwd[rid],
    )
    streams = StreamBufferManager(request_state, tensor_manager, [])
    streams.consumer_node = {STREAM: NODE}
    streams._partition = {STREAM: PART}
    streams._rids = {CONTINUING, FRESH}
    streams.poll_for = lambda rid, node: []
    streams.chunks_for = lambda rid, node, inputs: None
    services = make_services(
        graph_runtime=runtime, streams=streams, tensor_manager=tensor_manager, request_state=request_state,
    )
    layout = WorkerLayout()
    return Speculator(
        services=services, layout=layout, scheduler=scheduler,
        lifecycle=RequestLifecycle(layout=layout, graph_runtime=runtime), lockstep=lockstep, admission=None,
    )


def _runtime():
    target = SpeculationOutput(
        node_name=NODE, graph_walk=WALK, is_new_loop_iter=True, loop_name=LOOP,
        output_signals=("prev_text",),
    )
    return SimpleNamespace(
        prep_spec_rids=lambda inp: _prep(),
        prep_follow_spec_rids=lambda inp: _prep(),
        get_spec_target=lambda *a: target,
        get_consumed_edges=lambda *a: [("prev_text", NODE)],
    ), target


def _pending():
    return SimpleNamespace(
        batch=ScheduledBatch(
            node_name=NODE, graph_walk=WALK, request_to_worker_graph={CONTINUING: 0},
        ),
        node_name=NODE, graph_walk=WALK, partition=PART, tp_seq=5,
        node_batch=SimpleNamespace(commit_done=SimpleNamespace(is_set=lambda: True)),
    )


def _leader_speculation(final: bool):
    fresh = ScheduledBatch(
        node_name=NODE, graph_walk=WALK, request_to_worker_graph={FRESH: 0},
        input_edges=_fresh_edges(final),
    )
    scheduler = SimpleNamespace(
        backlog_splits_from=lambda *a: False,
        pick_chain_step=lambda target, continuing, mid_prefill=(), next_iter_of=None: ChainPick(target, StepPick(
            taken=[*continuing, FRESH], continuing=list(continuing), room=None,
            held_back=set(), ordered=False,
        ), []),
        take_chain_step=lambda chain, *_: fresh,
        rebuilds=Rebuilds({}, {}),
    )
    runtime, target = _runtime()
    speculator = _speculator(scheduler, runtime)
    return speculator._try_speculate_next(_pending(), SpeculationTarget(target, [CONTINUING]))


def _follower_speculation(final: bool):
    head = SimpleNamespace(
        speculative=True, spec_from_seq=5, spec_seq=6, node_name=NODE, graph_walk=WALK,
        walks=[], walk_idx=[], request_ids=[CONTINUING, FRESH], read_check=False,
        chunk_starts=[], chunk_ends=[], chunk_totals=[], chunk_strides=[],
    )
    lockstep = SimpleNamespace(
        follow_head=lambda: head,
        settle_delta=lambda caught_up: True,
        unread_rows=lambda h, rids: set(),
        tp_rids=lambda h: list(h.request_ids),
        pop_ready_rids=lambda *a, **k: PopReadyResult(
            {FRESH: 0}, _fresh_edges(final), ("prev_text",),
        ),
        pop_follow_head=lambda: head,
        follow_rebuilds=lambda node, rids: frozenset(),
    )
    scheduler = SimpleNamespace(combined_walk_of={}, note_follow_pop=lambda key: None, rebuilds=Rebuilds({}, {}))
    scheduler._key = MicroScheduler._key.__get__(scheduler)
    runtime, _ = _runtime()
    return _speculator(scheduler, runtime, lockstep).follow(_pending())


def test_leader_fresh_rid_final_chunk_ends_its_stream():
    spec = _leader_speculation(final=True)

    assert list(spec.scheduled_batch.request_to_worker_graph) == [CONTINUING, FRESH]
    assert spec.node_batch.final_stream_rids == {FRESH}
    assert spec.node_batch.partition_done_rids == {FRESH}


def test_follower_fresh_rid_final_chunk_ends_its_stream():
    spec = _follower_speculation(final=True)

    assert list(spec.scheduled_batch.request_to_worker_graph) == [CONTINUING, FRESH]
    assert spec.node_batch.final_stream_rids == {FRESH}
    assert spec.node_batch.partition_done_rids == {FRESH}


def test_fresh_rid_without_a_final_chunk_keeps_its_stream_open():
    for build in (_leader_speculation, _follower_speculation):
        spec = build(final=False)
        assert FRESH in spec.scheduled_batch.request_to_worker_graph
        assert not spec.node_batch.final_stream_rids
        assert not spec.node_batch.partition_done_rids


def _mid_prefill_speculation(fresh):
    pending = _pending()
    pending.graph_walk = pending.batch.graph_walk = "prefill"
    pending.batch.incomplete_node_rids = {CONTINUING}
    pending.batch.chunk_ranges = {CONTINUING: ChunkRange(start=0, end=2, total=6, stride=2)}

    def pick_chain_step(target, continuing, mid_prefill, next_iter_of):
        taken = [row.request_id for row in mid_prefill] + [FRESH]
        pick = StepPick(taken=taken, continuing=continuing, room=None, held_back=set(), ordered=False)
        return ChainPick(target, pick, [], mid_prefill)

    scheduler = SimpleNamespace(
        backlog_splits_from=lambda *a: False,
        pick_chain_step=pick_chain_step,
        take_chain_step=lambda chain, *_: fresh,
        label_for=lambda node, walks: (WALK, {}),
        rebuilds=Rebuilds({}, {}),
    )
    runtime, target = _runtime()
    runtime.prep_spec_rids = lambda inp: SpeculationPrepOutput([], [], [], ColumnarEdgeSpecs.empty())
    speculator = _speculator(scheduler, runtime)
    speculator.chunk_loops.speculated = frozenset({(NODE, pending.graph_walk)})
    speculator.request_state.get_partition_for_node = lambda node: PART
    target = target._replace(graph_walk=pending.graph_walk)
    return speculator._try_speculate_next(pending, SpeculationTarget(target, [CONTINUING]))


def test_a_step_the_budget_leaves_with_no_row_of_its_parent_runs_on_its_own():
    # The decode row takes one token, leaving less than the minimum prefill chunk.
    taken, dropped = fill_token_budget_in_start_order(
        [CONTINUING, FRESH], {CONTINUING: 4, FRESH: 1}, {CONTINUING}, budget=2, min_chunk=2,
    )
    assert dropped == {CONTINUING}
    fresh = ScheduledBatch(NODE, WALK, request_to_worker_graph=dict.fromkeys(taken, 0), output_signals=["token"])

    spec = _mid_prefill_speculation(fresh)

    assert spec.is_yield_away and spec.scheduled_batch is fresh
    assert spec.gave_way


def test_a_mid_prefill_step_with_no_scheduled_rows_does_not_speculate():
    assert _mid_prefill_speculation(None) is None
