"""A TP follower builds the leader's speculative head for another lockstep node of its instance during the step it
follows from, as it does a loop-back: an encoder step's rows continue into the LLM's prefill."""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

from mstar.engine.resources import Residency
from mstar.graph.runtime.base import ColumnarEdgeSpecs, SpeculationPrepOutput
from mstar.testing_utils.worker import make_scheduler, make_worker
from mstar.utils.ipc_format import ScheduleTPNode
from mstar.worker.scheduled_batch import ScheduledBatch
from mstar.worker.speculation import Speculator
from mstar.worker.stream_buffers import StreamBufferManager

ENCODER, LLM, WALK = "encoder", "LLM", "prefill_vision"
_ENGINE = SimpleNamespace(residency=lambda node, rid: Residency.RESIDENT)


def _follower(head: ScheduleTPNode) -> Speculator:
    """A real ``Speculator`` with only what ``follow`` reads, as far as assembling the step."""
    scheduler = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda node: _ENGINE), parallel_leader_nodes=set(),
        graph_runtime=SimpleNamespace(
            get_rid_handle=lambda wire_rid: wire_rid, get_worker_graph_id_for_node=lambda node, walk: 0,
        ),
    )
    calls = SimpleNamespace(targets=[], prepped=[], assembled=None)

    def get_spec_target(curr, spec, walk):
        calls.targets.append((curr, spec, walk))
        return SimpleNamespace(node_name=spec, graph_walk=walk)

    def prep(prep_input):
        calls.prepped.append((prep_input.curr_node_name, prep_input.spec_node_name, list(prep_input.rids)))
        return SpeculationPrepOutput(
            consumed_streaming_edge_idxs=[], ready_rids=list(prep_input.rids),
            wg_ids=[0] * len(prep_input.rids), input_edges=ColumnarEdgeSpecs.empty(),
        )

    tensor_manager = SimpleNamespace(get_tensor=lambda uuid: uuid, get_tensors=list)
    request_state = SimpleNamespace(per_request_info={})
    worker = make_worker(
        worker_id="worker_1", scheduler=scheduler, lockstep=scheduler.lockstep, admission=scheduler.admission,
        graph_runtime=SimpleNamespace(get_spec_target=get_spec_target, prep_follow_spec_rids=prep),
        tensor_manager=tensor_manager, request_state=request_state,
        streams=StreamBufferManager(request_state, tensor_manager, []),
    )
    follower = worker.speculator
    follower.lockstep.enqueue_follow(head)
    follower.calls = calls

    def assemble(pending, target, rid_to_wg, inputs, consumed, continuing, fresh_final, **kwargs):
        calls.assembled = dict(rid_to_wg=rid_to_wg, continuing=list(continuing), **kwargs)
        batch = ScheduledBatch(node_name=target.node_name, graph_walk=target.graph_walk,
                               request_to_worker_graph=dict(rid_to_wg))
        return SimpleNamespace(continuing_rids=set(continuing), node_batch=SimpleNamespace(), scheduled_batch=batch)

    follower._spec_builder = SimpleNamespace(assemble=assemble)
    return follower


def _pending(node: str, walk: str) -> SimpleNamespace:
    batch = ScheduledBatch(node_name=node, graph_walk=walk, request_to_worker_graph={"v0": 0, "v1": 0})
    return SimpleNamespace(
        batch=batch, node_name=node, graph_walk=walk, tp_seq=5,
        node_batch=SimpleNamespace(commit_done=SimpleNamespace(is_set=lambda: True)),
    )


def _head(node: str, walk: str, read_check: bool = False) -> ScheduleTPNode:
    return ScheduleTPNode(
        node_name=node, graph_walk=walk, request_ids=["v0", "v1"], speculative=True, spec_seq=6, spec_from_seq=5,
        read_check=read_check,
    )


def test_a_follower_builds_a_head_for_another_node_of_its_instance_during_the_step():
    follower = _follower(_head(LLM, WALK))

    speculation = follower.follow(_pending(ENCODER, WALK))

    assert speculation is not None
    assert follower.calls.targets == [(ENCODER, LLM, WALK)]
    assert follower.calls.prepped == [(ENCODER, LLM, ["v0", "v1"])], "N's rows thread its outputs into the LLM step"
    assert follower.calls.assembled["continuing"] == ["v0", "v1"]
    assert follower.calls.assembled["is_same_node"] is False
    assert follower.lockstep.follow_head() is None, "the head is taken off the FIFO"


def test_a_loop_back_head_in_another_scheduling_key_is_left_to_the_serial_path():
    """A same-node head stays in its node's key; a mismatch means the ranks disagree on the step."""
    follower = _follower(_head(LLM, "other"))
    follower.scheduler._key = lambda node, walk: (node, walk)

    assert follower.follow(_pending(LLM, WALK)) is None
    assert follower.calls.prepped == []
    assert follower.lockstep.follow_head() is not None


def test_a_row_whose_read_failed_here_rides_the_head_unprepped():
    """It stays in the step for the read check to take out on every rank, so the head is built without it."""
    follower = _follower(_head(LLM, WALK, read_check=True))
    follower.lockstep.read_failed_rids.add("v0")

    speculation = follower.follow(_pending(ENCODER, WALK))

    assert speculation is not None
    assert follower.calls.prepped == [(ENCODER, LLM, ["v1"])]
    assert follower.calls.assembled["rid_to_wg"] == {"v0": 0, "v1": 0}
    assert speculation.node_batch.read_check_rids == ("v0", "v1")
