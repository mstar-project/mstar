"""Worker- and preprocess-worker-side teardown drain.

DRAIN_REQUEST stops scheduling a request and ACKs READS_DONE once no read for it
is in flight; no read may start after that. The hard cleanup
(force_cleanup_request) waits for the conductor's REMOVE_REQUEST.
"""

from concurrent.futures import Future
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
import torch

from mstar.communication.tensors import StoredOutputs
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.engine import ExecutingBatch
from mstar.engine.resources import StepContext
from mstar.graph.base import GraphEdge, TensorPointerInfo
from mstar.graph.runtime.base import FreedTensors, PhasedPostprocess, RouteOutput
from mstar.model.submodule_base import BatchedModelOutput
from mstar.streaming.chunk_policy import FixedChunkPolicy
from mstar.streaming.stream_buffer import StreamBuffer
from mstar.streaming.topology import CLIENT
from mstar.testing_utils.worker import deliver, make_worker
from mstar.utils.device import DeviceCapability
from mstar.utils.ipc_format import (
    ConductorMessageType,
    DrainRequest,
    InputSignals,
    MessageSource,
    NewRequest,
    RemoveRequest,
    ScheduleTPNode,
    StopLoops,
    WorkerMessage,
    WorkerMessageType,
)
from mstar.worker.micro_scheduler import ScheduledBatch
from mstar.worker.rid_table import RidTable
from mstar.worker.step_executor import PendingBatch
from mstar.worker.stream_buffers import StreamBufferManager

# ── worker ──────────────────────────────────────────────────────────────────

class _StubRuntime(SimpleNamespace, PhasedPostprocess):
    """Stubbed phase methods under the reference begin / resume."""

    supports_inline_emit = False


def _worker(
    known_rids=("X",), in_flight=(), draining=(), reads_done=(),
    pending_drains=(), inflight_reads=False, is_follower=False, tp_follow=(), **fields,
):
    sent = []
    # Identity interning: these tests use the rid string as its own handle, so
    # the string/handle split is exercised without a real runtime.
    runtime = _StubRuntime(
        get_rid_handle=lambda r: r if r in known_rids else None,
        register_stop_limits=lambda rid, info: None,
        get_rid_string=lambda h: h,
        remove_request=lambda h: None,
        # The TP fan-out reads the sharding config off the runtime now; no
        # groups means no followers, which is what these tests assume.
        get_sharding_config=lambda r: (
            SimpleNamespace(groups=[]) if r in known_rids else None
        ),
    )
    request_state = SimpleNamespace(
        per_request_info={
            rid: SimpleNamespace(sharding_config=SimpleNamespace(groups=[]))
            for rid in known_rids
        },
        remove_request=lambda rid: None,
    )
    forced = []
    tensor_manager = SimpleNamespace(
        has_inflight_reads=lambda rid: inflight_reads,
        force_cleanup_request=lambda rid: forced.append(rid), # noqa: PLW0108
        needs_cpu_tensor=False,
    )
    cleared = []
    w = make_worker(
        is_tp_follower=is_follower, graph_runtime=runtime,
        communicator=SimpleNamespace(send=lambda e, m: sent.append((e, m))),
        request_state=request_state, tensor_manager=tensor_manager,
        engine_manager=SimpleNamespace(remove_request=lambda rid: None),
        streams=StreamBufferManager(request_state, tensor_manager, []),
        wakeup_event=SimpleNamespace(register_futures=lambda futures: None),
        scheduler=SimpleNamespace(clear_rid=cleared.append, drop_backlogged=lambda rids: None),
        profile_info=SimpleNamespace(pop_request=lambda rid: None),
        **fields,
    )
    w.sent = sent
    w.cleared = cleared
    w.forced = forced
    for rid in known_rids:
        w.lifecycle.add(rid, rid)
    for rid in tp_follow:
        w.lockstep.enqueue_follow(ScheduleTPNode(node_name="n", graph_walk="w", request_ids=[rid]))
    w.pipeline.in_flight_rids.update(in_flight)
    w.lifecycle.pending_drains.update(pending_drains)
    w.lifecycle.draining.update(draining)
    w.lifecycle._reads_done_sent.update(reads_done)
    return w


def _drain(w, **kwargs):
    deliver(w, WorkerMessage(WorkerMessageType.DRAIN_REQUEST, DrainRequest(**kwargs)))


def _remove(w, **kwargs):
    deliver(w, WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest(**kwargs)))


def _reads_done(w):
    return [
        m for e, m in w.sent
        if e == "conductor" and m.message_type == ConductorMessageType.READS_DONE
    ]


def test_long_forward_services_other_requests_teardown_before_it_finishes():
    w = _worker(known_rids=("old", "busy"), in_flight=("busy",))
    future = Future()
    admitted = Event()
    admitted.set()
    pending = SimpleNamespace(future=future, node_batch=SimpleNamespace(launch_started_event=admitted))
    polls = []

    def messages():
        assert not future.done()
        polls.append(True)
        if len(polls) == 1:
            return [WorkerMessage(WorkerMessageType.DRAIN_REQUEST, DrainRequest(rid))
                    for rid in ("old", "busy")]
        assert [m.body.request_id for m in _reads_done(w)] == ["old"]
        assert w.forced == [], "draining must retain tensors until REMOVE"
        return [WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest(rid))
                for rid in ("old", "busy")]

    def release(rid):
        assert rid == "old" and not future.done()
        future.set_result(BatchedModelOutput())

    w.communicator.get_all_new_messages = messages
    w.engine_manager.remove_request = release
    w.pipeline._wait_with_teardown(pending)

    assert w.forced == ["old"]
    assert "busy" not in w.lifecycle.pending_drains
    assert "busy" not in w.lifecycle.pending_removes
    assert w.pipeline._step_result(pending) == future.result()
    w.communicator.get_all_new_messages = list
    w.ingest.process_messages()
    assert "busy" in w.lifecycle.pending_drains
    assert "busy" in w.lifecycle.pending_removes


@pytest.mark.parametrize("speculation,side_lane", [(object(), False), (None, True)])
def test_forward_wait_keeps_existing_fences_for_speculation_and_side_steps(speculation, side_lane):
    w = _worker()
    w.pipeline._speculation = speculation
    w.pipeline._has_side_lane = side_lane
    # These paths must not touch even the future until their usual wait.
    w.pipeline._wait_with_teardown(SimpleNamespace())


@pytest.mark.parametrize("unsettled", ["current", "next", "side", "preplan"])
def test_gpu_wait_defers_teardown_until_admission_and_preplan_settle(unsettled):
    w = _worker()
    polled = []
    w.communicator.get_all_new_messages = lambda: polled.append(True) or []
    admitted = Event()
    step = SimpleNamespace(
        node_batch=SimpleNamespace(launch_started_event=admitted),
        batch=ScheduledBatch(node_name="n", graph_walk="w", request_to_worker_graph={}),
    )
    if unsettled == "preplan":
        w.pipeline._speculation = SimpleNamespace(plan_future=Future())
    else:
        setattr(w.pipeline, {"current": "pending", "next": "_spec_pending", "side": "side_pending"}[unsettled], step)

    w.pipeline._service_gpu_teardown()
    assert polled == []
    if unsettled == "preplan":
        w.pipeline._speculation.plan_future.set_result(None)
        w.pipeline._service_gpu_teardown()
        assert polled == [], "a finished pre-plan still owns its reserved state"

    admitted.set()
    if unsettled == "preplan":
        w.pipeline._speculation.plan_future = None
    w.pipeline._service_gpu_teardown()
    assert polled == [True]


def test_gpu_wait_ready_event_does_not_start_a_waiter():
    w = _worker(device=torch.device("cuda"))
    step = SimpleNamespace(node_batch=SimpleNamespace(completion_event=SimpleNamespace(query=lambda: True)))
    w.executor.wait_for_step(step, while_waiting=lambda: pytest.fail("already complete"))
    assert w.executor._wait_pool is None


@pytest.mark.parametrize("wait_kind", ["cpu", "gpu"])
def test_wait_defers_duplex_stream_end_walk_and_loop_stop_until_postprocess(wait_kind):
    """Late realtime inputs must not change what N's stop check and route see."""
    w = _worker(known_rids=("busy", "old"), in_flight=("busy",))
    sbuf = StreamBuffer("busy", "audio_frame", "Encoder", FixedChunkPolicy(chunk_size=1))
    old_info = CurrentForwardPassInfo("busy", "decode", 0, 0, 10)
    next_info = CurrentForwardPassInfo("busy", "prefill", 1, 0, 20)
    state = w.request_state.per_request_info["busy"]
    state.stream_buffers = {"audio_frame": sbuf}
    state.current_fwd_info = old_info
    walks, stops, seen = [], [], []
    w._graph_runtime.set_walk = lambda *args: walks.append(args)
    w._graph_runtime.apply_peer_loop_stops = lambda *args: stops.append(args)
    w._graph_runtime.get_dynamic_loop_iters = lambda *args, **kwargs: []
    w._graph_runtime.ingest_inputs_batch = lambda *args, **kwargs: None
    w.request_state.update_request_info = lambda rid, current_fwd_info, **kwargs: setattr(
        state, "current_fwd_info", current_fwd_info,
    )
    w.tensor_manager.start_read_tensors = lambda *args, **kwargs: []
    messages = [
        WorkerMessage(WorkerMessageType.INPUT_SIGNALS, InputSignals(
            "busy", [], None, producer_done={"Encoder"}, producer_done_items={"audio_frame": 0},
        )),
        WorkerMessage(WorkerMessageType.INPUT_SIGNALS, InputSignals(
            "busy", [GraphEdge(name="go", next_node="LLM")], next_info,
        )),
        WorkerMessage(WorkerMessageType.STOP_LOOPS, StopLoops(
            "busy", {"decode"}, "default", loop_stop_times={"decode": (1,)},
        )),
        # Recording either active teardown would suppress publication by the
        # unfinished step, even though _teardown cannot release its rows yet.
        WorkerMessage(WorkerMessageType.DRAIN_REQUEST, DrainRequest("busy")),
        WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("old")),
        WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("busy")),
    ]
    w.communicator.get_all_new_messages = lambda: messages
    future = Future()
    admitted = Event()
    admitted.set()
    w.engine_manager.remove_request = lambda rid: future.set_result(BatchedModelOutput())
    if wait_kind == "cpu":
        w.pipeline._wait_with_teardown(SimpleNamespace(
            future=future, node_batch=SimpleNamespace(launch_started_event=admitted),
        ))
    else:
        w.pipeline._service_gpu_teardown()
    assert w.forced == ["old"]

    # Exercise the stop-check entry point after the completion wait. The
    # model reads its step's info; routing reads the worker's current info.
    node_batch = ExecutingBatch(
        node_name="LLM", per_request_info={"busy": old_info},
        step_context=StepContext(request_ids=("busy",), graph_walk="decode", slot=0, capture=False),
    )
    node_batch.request_ids = ["busy"]
    batch = ScheduledBatch(node_name="LLM", graph_walk="decode", request_to_worker_graph={"busy": 0})
    pending = SimpleNamespace(batch=batch, node_batch=node_batch, node_name="LLM", partition="default")

    def check_stop(batch, outputs, **kwargs):
        seen.append("check_stop")
        assert not sbuf.producer_done
        assert batch.per_request_info["busy"] is state.current_fwd_info is old_info
        assert w.lifecycle.publishable(batch) == ["busy"]
        return {}

    checked = w.executor._check_stops(
        pending, BatchedModelOutput(), {}, None, SimpleNamespace(check_stop_for_batch=check_stop),
    )
    assert checked.stops == {} and seen == ["check_stop"]
    assert walks == stops == []  # no runtime routing change during the wait
    assert state.current_fwd_info.graph_walk == batch.graph_walk == "decode"

    w.communicator.get_all_new_messages = list
    w.ingest.process_messages()
    assert sbuf.producer_done and state.current_fwd_info is next_info
    assert walks == [("busy", "default", "prefill")]
    assert stops == [("busy", "default", {"decode": (1,)})]
    assert "busy" in w.lifecycle.pending_drains and "busy" in w.lifecycle.pending_removes


def test_wait_keeps_new_request_and_removals_in_order_across_polls():
    w = _worker(known_rids=("old",))
    new = WorkerMessage(WorkerMessageType.NEW_REQUEST, NewRequest(
        "new", [], {}, [], CurrentForwardPassInfo("new", "decode", 0, 0, 10), {},
    ))
    first = [new, WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("new"))]
    second = [WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("old"))]
    polls = iter([first, second, []])
    w.communicator.get_all_new_messages = lambda: next(polls)
    w.pipeline._service_gpu_teardown()
    w.pipeline._service_gpu_teardown()
    assert w.forced == []
    assert not w.lifecycle.pending_removes
    assert w.lifecycle.park(WorkerMessage(WorkerMessageType.INPUT_SIGNALS, InputSignals("new", [], None)))
    delivered = []
    w.ingest._handlers[WorkerMessageType.NEW_REQUEST] = lambda body: delivered.append(("new", body.request_id))
    w.ingest._handlers[WorkerMessageType.REMOVE_REQUEST] = lambda body: delivered.append(("remove", body.request_id))
    w.ingest.process_messages()
    assert delivered == [("new", "new"), ("remove", "new"), ("remove", "old")]


def _pass_after_a_wait(w, messages, seen):
    """One pass whose wait on step N reads ``messages``; ``seen`` runs where the next step is picked."""
    inbox = [messages]
    w.communicator.get_all_new_messages = lambda: inbox.pop() if inbox else []
    refused = SimpleNamespace(admit_error=ValueError())  # so the pass counts no turn for it
    w.pipeline.pending = SimpleNamespace(node_name="LLM", node_batch=refused)

    def finish(laps):
        w.pipeline.pending = None
        w.pipeline._service_gpu_teardown()

    preamble = w.pipeline._preamble
    w.pipeline._preamble = lambda laps: None if w.pipeline.pending is not None else preamble(laps)
    w.pipeline._await_admit_settled = lambda pending: None
    w.pipeline._finish_chain_step = finish
    w.speculator.build = lambda pending: (None, None)
    w.pipeline._next_batch = lambda target: seen()
    w.communicator.wait_for_work = lambda ms: None
    w.ingest.check_ready_tensors = w.ingest.poll_stream_buffers = lambda: None
    w.pipeline._pass()


def _new_request(rid):
    return WorkerMessage(WorkerMessageType.NEW_REQUEST, NewRequest(
        rid, [], {}, [], CurrentForwardPassInfo(rid, "decode", 0, 0, 10), {},
    ))


def test_a_remove_held_in_a_wait_lands_before_a_follower_picks_its_next_step():
    """Rank 0 sent the step after the REMOVE, and may have given it the room the REMOVE frees."""
    w = _worker(known_rids=("old", "next"), is_follower=True)
    w.lockstep._last_popped_seq = 7
    w.ingest._handlers[WorkerMessageType.NEW_REQUEST] = lambda body: None
    at_pick = []
    _pass_after_a_wait(w, [
        _new_request("other"),
        WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("old", MessageSource.TP_RANK_0, 7)),
        WorkerMessage(WorkerMessageType.SCHEDULE_TP, ScheduleTPNode("LLM", "prefill", ["next"], spec_seq=8)),
    ], lambda: at_pick.append((list(w.forced), w.lockstep.follow_head().spec_seq)))
    assert at_pick == [(["old"], 8)]


def test_a_request_held_in_a_wait_is_seen_by_the_next_pick():
    w = _worker()
    admitted, at_pick = [], []
    w.ingest._handlers[WorkerMessageType.NEW_REQUEST] = lambda body: admitted.append(body.request_id)
    _pass_after_a_wait(w, [_new_request("new")], lambda: at_pick.append(list(admitted)))
    assert at_pick == [["new"]]


def test_wait_queues_tp_heads_before_acking_drains():
    w = _worker(known_rids=("old",), is_follower=True)
    head = ScheduleTPNode(node_name="LLM", graph_walk="decode", request_ids=["old"])
    messages = [
        WorkerMessage(WorkerMessageType.DRAIN_REQUEST, DrainRequest("old", source=MessageSource.TP_RANK_0)),
        WorkerMessage(WorkerMessageType.SCHEDULE_TP, head),
    ]
    w.communicator.get_all_new_messages = lambda: messages
    w.pipeline._service_gpu_teardown()
    assert w.lockstep.follow_head() is head
    assert not _reads_done(w), "READS_DONE must wait for the queued TP step"


@pytest.mark.parametrize("previous_wait", [None, 0.001, 0.01, 0.02], ids=["unknown", "short", "threshold", "long"])
def test_serial_gpu_wait_stays_on_main_thread(previous_wait):
    w = _worker(device=torch.device("cuda"))
    w.executor._serial_steps = True
    if previous_wait is not None:
        w.executor._gpu_wait_s[("Encoder", "encode")] = previous_wait
    threads = []
    step = SimpleNamespace(
        node_name="Encoder", graph_walk="encode",
        node_batch=SimpleNamespace(completion_event=SimpleNamespace(
            query=lambda: False, synchronize=lambda: threads.append(get_ident()),
        )),
    )
    try:
        w.executor.wait_for_step(step, while_waiting=lambda: pytest.fail("serial wait serviced teardown"))
        assert threads == [get_ident()]
        assert w.executor._wait_pool is None
    finally:
        if w.executor._wait_pool is not None:
            w.executor._wait_pool.shutdown()


def test_short_gpu_waits_stay_on_main_thread_and_relearn_long_waits(monkeypatch):
    """Each walk learns independently, and a slower step restores callbacks."""
    w = _worker(device=torch.device("cuda"))
    clock = iter([0.0, 0.001, 1.0, 1.001, 2.0, 2.02, 3.0, 3.02, 4.0, 4.001])
    monkeypatch.setattr("mstar.worker.step_executor._time.perf_counter", lambda: next(clock))
    threads = []
    step = SimpleNamespace(
        node_name="LLM", graph_walk="decode",
        node_batch=SimpleNamespace(completion_event=SimpleNamespace(
            query=lambda: False, synchronize=lambda: threads.append(get_ident()),
        )),
    )
    main = get_ident()
    try:
        for _ in range(4):
            w.executor.wait_for_step(step, while_waiting=lambda: None)
        step.graph_walk = "prefill"
        w.executor.wait_for_step(step, while_waiting=lambda: None)
    finally:
        w.executor._wait_pool.shutdown()
    assert threads[0] != main  # unknown: cooperative
    assert threads[1:3] == [main, main]  # short, then the first newly long wait
    assert threads[3] != main  # long: cooperative again
    assert threads[4] != main  # a different walk has no short-wait history


@pytest.mark.parametrize("callback_raises", [False, True])
def test_long_gpu_wait_services_cleanup_and_keeps_completion_fence(callback_raises):
    w = _worker(device=torch.device("cuda"))
    release, finished = Event(), Event()
    callbacks = []

    def synchronize():
        assert release.wait(5), "cleanup was not serviced during the GPU wait"
        finished.set()

    def service():
        callbacks.append(True)
        release.set()
        if callback_raises:
            raise ValueError("cleanup failed")

    step = SimpleNamespace(
        node_name="Encoder", graph_walk="encode",
        node_batch=SimpleNamespace(completion_event=SimpleNamespace(query=lambda: False, synchronize=synchronize)),
    )
    try:
        if callback_raises:
            with pytest.raises(ValueError, match="cleanup failed"):
                w.executor.wait_for_step(step, while_waiting=service)
        else:
            w.executor.wait_for_step(step, while_waiting=service)
        assert callbacks and finished.is_set()
    finally:
        release.set()
        w.executor._wait_pool.shutdown()


@pytest.mark.parametrize("failure_site,error,isolated", [
    ("request_state", ValueError("bad request bookkeeping"), True),
    ("profile_info", KeyError("missing request bookkeeping"), True),
    ("engine_manager", ValueError("bad shared resource state"), False),
    ("tensor_manager", ValueError("bad tensor store state"), False),
    ("_rebuilds", ValueError("bad shared host pool state"), False),
    ("scheduler", ValueError("bad shared batch state"), False),
    ("_graph_runtime", ValueError("bad runtime state"), False),
    ("request_state", RuntimeError("device failure"), False),
    ("request_state", MemoryError("host allocation failure"), False),
])
def test_gpu_wait_cleanup_failure_isolation_through_postprocess(failure_site, error, isolated, caplog):
    w = _worker(known_rids=("old", "busy", "next"), device=torch.device("cuda"))
    # the completion event is a stand-in, which a real GPU's copy stream can't wait on
    w.executor._host_copies.device_capability = DeviceCapability.of(torch.device("cpu"))
    release, finished = Event(), Event()
    cleaned, stored, routed, sent, completed = [], [], [], [], []
    runtime, tensors = w._graph_runtime, w.tensor_manager
    runtime.remove_request = cleaned.append
    runtime.cleanup_consumed_inputs = lambda *args: FreedTensors.none()
    runtime.clear_pending_loop_stops = lambda: None
    runtime.get_dynamic_loop_iters = lambda *args: []
    runtime.update_dynamic_loop_iters = lambda *args: None
    runtime.complete_and_route_batch = lambda request: routed.append(request) or RouteOutput(
        completion_id=42, register_uuids=[], register_rids=[], new_token_output_idxs=[],
        local_streaming_by_signal={},
    )
    runtime.send_outputs = lambda request: sent.append(request) or ["busy"]
    tensors.cleanup_collectable = lambda *args: None
    tensors.increment_ref_batch_uniform = lambda *args: None
    tensors.drop_host_copies = lambda: None
    token = torch.tensor([17])

    def store(rids, outputs, signals, **kwargs):
        assert finished.is_set(), "outputs must wait for GPU completion"
        assert rids == ["busy"] and signals == ["new_token"]
        stored.append(outputs.get("busy")["new_token"][0])
        return StoredOutputs([123], ["busy"], [0], [1])

    tensors.store_and_return_tensor_info_batch = store
    w.engine_manager.get_engine = lambda node: SimpleNamespace(
        check_stop_for_batch=lambda *args, **kwargs: {},
        step_finished=lambda *args, **kwargs: None,
        after_output_copy=lambda batch: None,
        materialize_publish=lambda batch, rids: None,
    )
    w.request_state.get_fwd_info = lambda rid, partition: None
    w.request_state.get_pending_publish_info = lambda rid, partition: {}
    w.request_state.flush_publish_info = lambda rid, partition: completed.append(rid)
    messages = [WorkerMessage(WorkerMessageType.REMOVE_REQUEST, RemoveRequest("old"))]
    w.communicator.get_all_new_messages = lambda: [messages.pop()] if messages else []

    def cleanup(rid):
        assert rid == "old" and not finished.is_set()
        release.set()
        raise error

    method = {
        "profile_info": "pop_request", "tensor_manager": "force_cleanup_request", "scheduler": "clear_rid",
    }.get(
        failure_site, "remove_request",
    )
    setattr(getattr(w, failure_site), method, cleanup)

    def synchronize():
        assert release.wait(5), "teardown was not serviced during the GPU wait"
        finished.set()

    node_batch = ExecutingBatch(
        node_name="LLM", per_request_info={},
        step_context=StepContext(request_ids=("busy",), graph_walk="decode", slot=0, capture=False),
    )
    node_batch.request_ids = ["busy"]
    node_batch.completion_event = SimpleNamespace(query=lambda: False, synchronize=synchronize)
    pending = PendingBatch(
        batch=ScheduledBatch(
            node_name="LLM", graph_walk="decode", request_to_worker_graph={"busy": 0},
            output_signals=["new_token"],
        ),
        node_batch=node_batch, node_name="LLM", partition="default", graph_walk="decode", future=Future(),
    )
    w.pipeline._set_pending(pending)
    w.pipeline._spec_pending = SimpleNamespace(
        batch=ScheduledBatch(node_name="LLM", graph_walk="decode", request_to_worker_graph={"next": 0}),
        node_batch=SimpleNamespace(launch_started_event=None),
    )
    outputs = BatchedModelOutput(per_rid_outputs={"busy": {"new_token": [token]}})
    try:
        if isolated:
            w.pipeline._finish_step(pending, outputs)
        else:
            with pytest.raises(type(error)) as caught:
                w.pipeline._finish_step(pending, outputs)
            assert caught.value is error
        assert finished.is_set(), "even a fatal callback error must fence the GPU work"
    finally:
        release.set()
        if w.executor._wait_pool is not None:
            w.executor._wait_pool.shutdown()

    assert w.lifecycle.failed_rids == {"old"}
    assert not w.lifecycle.pending_removes, "a partial teardown must not be retried"
    assert cleaned == [], "a partial teardown must not recycle its handle"
    assert not [m for _, m in w.sent if m.message_type == ConductorMessageType.FAIL_REQUESTS]
    if isolated:
        assert stored == [token] and completed == ["busy"]
        assert list(routed[0].wg_ids.keys) == ["busy"] and routed[0].tensors == [123]
        assert sent[0].completion_id == 42
        assert "old" in caplog.text and str(error) in caplog.text
    else:
        assert stored == routed == sent == completed == []


@pytest.mark.parametrize("enable_nvtx", [False, True])
def test_stopped_speculative_batch_cleans_inputs_without_unmatched_nvtx(
    monkeypatch, enable_nvtx,
):
    """A speculative step may finish after its request's decode loop stopped."""
    w = _worker(enable_nvtx=enable_nvtx)
    collected = []
    w.tensor_manager.cleanup_collectable = lambda *args: collected.append(args)
    w._graph_runtime.cleanup_consumed_inputs = lambda *args: ({}, {})
    w._graph_runtime.pending_loop_stop_rids = lambda *args: {7}
    pending = SimpleNamespace(
        # the real batch: postprocess groups its rids by walk and discards
        # through it, which a namespace cannot answer for
        batch=ScheduledBatch(
            node_name="LLM", graph_walk="decode", request_to_worker_graph={7: 0},
        ),
        node_batch=SimpleNamespace(
            node_name="LLM", request_ids=[7], per_request_info={7: object()}, no_forward_rids=set(),
            final_stream_rids={7}, partition_done_rids={7},
        ),
        speculative_new_iter=True, node_name="LLM", graph_walk="decode", loop_name="decode",
    )
    outputs = BatchedModelOutput(per_rid_outputs={7: {}})
    ranges, markers = [], []

    def push(name, **kwargs):
        assert enable_nvtx, "NVTX must not run while profiling is disabled"
        ranges.append(name)
        markers.append("push")

    def pop(**kwargs):
        assert enable_nvtx, "NVTX must not run while profiling is disabled"
        ranges.pop()
        markers.append("pop")

    monkeypatch.setattr("mstar.worker.step_executor.range_push", push)
    monkeypatch.setattr("mstar.worker.step_executor.range_pop", pop)

    w.executor.postprocess(pending, outputs)

    assert collected == [({}, {})]
    assert outputs.per_rid_outputs == {}
    assert pending.node_batch.request_ids == []
    assert pending.node_batch.per_request_info == {}
    assert pending.node_batch.final_stream_rids == set()
    assert pending.node_batch.partition_done_rids == set()
    assert pending.batch.request_to_worker_graph == {}
    assert ranges == []
    assert markers == (["push", "pop", "push", "pop"] if enable_nvtx else [])


@pytest.mark.parametrize("has_event", [True, False])
@pytest.mark.parametrize("cooperative", [False, True])
def test_stopped_speculative_batch_still_waits_for_its_gpu_work(monkeypatch, has_event, cooperative):
    """No output of the step leaves, but a later step reuses its slot while
    its kernels may still run, so postprocess waits for them anyway."""
    w = _worker(device=torch.device("cuda"))
    w._graph_runtime.cleanup_consumed_inputs = lambda *args: FreedTensors.none()
    w.tensor_manager.cleanup_collectable = lambda *args: None
    w._graph_runtime.pending_loop_stop_rids = lambda *args: {7}
    waits = []
    event = SimpleNamespace(synchronize=lambda: waits.append("event"), query=lambda: False) if has_event else None
    pending = SimpleNamespace(
        batch=ScheduledBatch(
            node_name="LLM", graph_walk="decode", request_to_worker_graph={7: 0},
        ),
        node_batch=SimpleNamespace(
            node_name="LLM", request_ids=[7], per_request_info={7: object()}, no_forward_rids=set(),
            final_stream_rids=set(), partition_done_rids=set(),
            completion_event=event,
        ),
        speculative_new_iter=True, node_name="LLM", graph_walk="decode", loop_name="decode",
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: waits.append("device"))

    try:
        w.executor.postprocess(
            pending, BatchedModelOutput(per_rid_outputs={7: {}}),
            while_waiting=(lambda: None) if cooperative else None,
        )
    finally:
        if w.executor._wait_pool is not None:
            w.executor._wait_pool.shutdown()

    assert waits == ["event" if has_event else "device"]
    assert pending.batch.request_to_worker_graph == {}


def test_a_walk_the_cache_served_whole_is_still_routed():
    """A served walk runs no forward, but the conductor moves a request to its
    next walk only once every worker graph reports its node done."""
    w = _worker()
    routed = []
    runtime, tensors = w._graph_runtime, w.tensor_manager
    runtime.cleanup_consumed_inputs = lambda *args: FreedTensors.none()
    runtime.clear_pending_loop_stops = lambda: None
    runtime.get_dynamic_loop_iters = lambda rids, partition: []
    runtime.update_dynamic_loop_iters = lambda per_request_info, partition: None
    runtime.send_outputs = lambda send_input: []
    runtime.complete_and_route_batch = lambda route_input: routed.append(route_input) or RouteOutput(
        completion_id=0, register_uuids=[], register_rids=[], new_token_output_idxs=[], local_streaming_by_signal={},
    )
    tensors.cleanup_collectable = lambda *freed: None
    tensors.increment_ref_batch_uniform = tensors.dereference_batch_uniform = lambda *args: None
    tensors.drop_host_copies = lambda: None
    # counts each rid's outputs and stores none of them
    tensors.store_and_return_tensor_info_batch = lambda rids, outputs, signals, **kwargs: StoredOutputs(
        flat_uuids=[], flat_rids=[], signal_idxs=[],
        num_tensors=[len((outputs.get(rid) or {}).get(signal, ())) for rid in rids for signal in signals],
    )
    w.engine_manager.get_engine = lambda node: SimpleNamespace(
        check_stop_for_batch=lambda batch, outputs, **kwargs: {},
        after_output_copy=lambda batch: None,
        step_finished=lambda batch, outputs, **kwargs: None,
        materialize_publish=lambda batch, rids: None,
    )
    w.request_state.get_fwd_info = lambda rid, partition: None
    w.request_state.get_pending_publish_info = lambda rid, partition: {}
    pending = SimpleNamespace(
        batch=ScheduledBatch(
            node_name="LLM", graph_walk="prefill", request_to_worker_graph={7: 0},
            output_signals=["new_token"],
        ),
        node_batch=ExecutingBatch(
            node_name="LLM", per_request_info={}, cached_rids={7},
            step_context=StepContext(request_ids=(), graph_walk="prefill", slot=0, capture=False),
        ),
        node_name="LLM", partition="default", graph_walk="prefill", loop_name=None, speculative_new_iter=False,
    )

    w.executor.postprocess(pending, BatchedModelOutput())

    assert routed and list(routed[0].wg_ids.keys) == [7], (
        "a walk the cache served was never routed, so its node never "
        "completes and the request never reaches its next walk"
    )
    assert routed[0].num_tensors == [0], "a served walk routed tensors it never produced"


def test_draining_and_pending_removal_rids_are_not_published():
    w = _worker(known_rids=("healthy", "draining", "pending", "failed"))
    w.lifecycle.draining.add("draining")
    w.lifecycle.pending_removes["pending"] = -1
    w.lifecycle.failed_rids.add("failed")
    batch = SimpleNamespace(
        request_ids=["healthy", "draining", "pending", "failed"],
        step_context=SimpleNamespace(rebuild_rids=frozenset()),
        per_request_info={
            rid: SimpleNamespace(request_id=rid)
            for rid in ("healthy", "draining", "pending", "failed")
        },
    )

    assert w.lifecycle.publishable(batch) == ["healthy"]


def test_drain_acks_reads_done_when_no_inflight_reads():
    w = _worker(inflight_reads=False)
    _drain(w, request_id="X")

    assert "X" in w.lifecycle.draining  # reads gated until REMOVE
    assert "X" in w.lifecycle._reads_done_sent
    assert "X" in w.lifecycle.failed_rids  # scheduler stopped from starting new leader work
    assert "X" not in w.cleared  # but state kept until REMOVE
    acks = _reads_done(w)
    assert len(acks) == 1
    assert acks[0].body.request_id == "X"
    assert acks[0].body.entity_id == "w0"


def test_drain_waits_for_inflight_reads_then_acks():
    w = _worker(inflight_reads=True)
    _drain(w, request_id="X")
    assert "X" in w.lifecycle.draining and not _reads_done(w)

    # Async reads finish; the run-loop hook re-checks and now ACKs.
    w.tensor_manager.has_inflight_reads = lambda rid: False
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert len(_reads_done(w)) == 1


def test_drain_waits_for_committed_tp_follow_batches():
    """A queued TP-follow batch (leader already sent the ZMQ) must drain before
    READS_DONE, or REMOVE tears the worker-graph queues out from under it."""
    w = _worker(tp_follow=("X",))
    _drain(w, request_id="X")
    assert "X" in w.lifecycle.draining and not _reads_done(w)

    # The follow batch gets scheduled; count drops to 0.
    w.lockstep.pop_follow_head()
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert len(_reads_done(w)) == 1


def test_drain_waits_for_a_follow_that_arrived_before_new_request():
    """The follow rode a different edge and beat NEW_REQUEST, so this rank has
    no handle for the rid yet. The count is keyed by the wire string exactly so
    this case still gates READS_DONE -- ACKing here would bring the REMOVE that
    strands the batch at the head of the TP FIFO."""
    w = _worker(known_rids=(), tp_follow=("X",))
    _drain(w, request_id="X")
    assert "X" in w.lifecycle.draining and not _reads_done(w)

    # NEW_REQUEST lands, the batch runs, the count drops.
    w.lockstep.pop_follow_head()
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert len(_reads_done(w)) == 1


def test_never_admitted_rid_with_no_follow_acks_at_once():
    w = _worker(known_rids=())
    _drain(w, request_id="X")
    assert len(_reads_done(w)) == 1


def test_remove_of_a_never_admitted_rid_clears_its_wire_keyed_state():
    """No handle to clear anything else with, but the TP-follow count is keyed
    by the string and nothing else would ever pop it."""
    w = _worker(known_rids=(), tp_follow=("X",))
    assert w.lockstep.pending_follow_count("X") == 1
    _remove(w, request_id="X")
    assert w.lockstep.pending_follow_count("X") == 0


def test_drain_deferred_behind_inflight_gpu_step():
    w = _worker(in_flight=("X",))
    _drain(w, request_id="X")
    # Held until the GPU step referencing the rid is gone.
    assert "X" in w.lifecycle.pending_drains and "X" not in w.lifecycle.draining
    assert not _reads_done(w)

    w.pipeline.in_flight_rids.clear()  # step finished
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert "X" in w.lifecycle.draining and len(_reads_done(w)) == 1


def test_speculation_stops_for_a_rid_being_torn_down():
    """A same-node speculation chain keeps its rids in flight every step, so a
    drain deferred behind it only fires once the chain lets the rid go."""
    w = _worker(known_rids=("X", "Y"), in_flight=("X", "Y"))
    assert not w.lifecycle.is_tearing_down("X")

    _drain(w, request_id="X")
    assert "X" in w.lifecycle.pending_drains
    assert w.lifecycle.is_tearing_down("X")
    assert not w.lifecycle.is_tearing_down("Y")

    w.lifecycle.pending_drains.clear()
    w.pipeline.in_flight_rids.clear()
    _drain(w, request_id="X")
    assert "X" in w.lifecycle.draining and "X" in w.lifecycle.failed_rids
    assert w.lifecycle.is_tearing_down("X")

    w.lifecycle.pending_removes["Y"] = -1
    assert w.lifecycle.is_tearing_down("Y")


def test_follower_ignores_conductor_drain():
    w = _worker(is_follower=True)
    _drain(w, request_id="X")  # source=CONDUCTOR
    assert "X" not in w.lifecycle.draining and not w.sent

    # ... but honors the leader's forwarded drain.
    _drain(w, request_id="X", source=MessageSource.TP_RANK_0)
    assert "X" in w.lifecycle.draining and len(_reads_done(w)) == 1


def test_follower_honors_conductor_drain_of_a_request_it_never_admitted():
    """The leader has no handle either, so it forwards nothing: without this the
    teardown barrier waits out the drain TTL for this rank's READS_DONE."""
    w = _worker(is_follower=True, known_rids=())
    _drain(w, request_id="X")  # source=CONDUCTOR
    assert "X" in w.lifecycle.draining and len(_reads_done(w)) == 1


def test_drain_acks_only_once():
    w = _worker(inflight_reads=False)
    _drain(w, request_id="X")
    _drain(w, request_id="X")
    assert len(_reads_done(w)) == 1


def test_remove_force_cleans_and_clears_drain_state():
    w = _worker(draining=("X",), reads_done=("X",))
    _remove(w, request_id="X")
    assert w.forced == ["X"]
    assert "X" not in w.lifecycle.draining
    assert "X" not in w.lifecycle._reads_done_sent


def _input(uuid, streaming=True):
    """An input for request X: a stream item, or a plain one-pass input."""
    info = TensorPointerInfo(
        dims=[4], dtype=torch.float32, nbytes=16, address=0, stride=[1], uuid=uuid,
        source_session_id="s", source_entity="api_server_preprocess_worker",
    )
    return InputSignals(
        request_id="X", partition_name="Ear",
        inputs=[GraphEdge(next_node="ear", name="audio_in" if streaming else "prompt",
                          tensor_info=[info], is_streaming=streaming)],
        request_info=CurrentForwardPassInfo(
            request_id="X", graph_walk="listen", fwd_index=0, random_seed=0, max_tokens=0,
        ),
    )


def test_a_follower_takes_in_a_new_request_that_follows_rank_0s_drain_without_reading_it():
    """A TP follower can handle rank 0's DRAIN, and send READS_DONE, before the conductor's NEW_REQUEST. Rank 0's
    moves for the request wait until the follower holds the request, so the follower takes it in with no read and
    nothing scheduled. Rank 0's parked REMOVE then tears it down."""
    known, ingested = [], []
    w = _worker(known_rids=known, is_follower=True)
    w._graph_runtime.add_request = lambda request_id, **kw: known.append(request_id) or request_id
    w.request_state.add_request = lambda rid, info: w.request_state.per_request_info.update(
        {rid: SimpleNamespace(stream_buffers={})}
    )
    w.engine_manager.add_request = lambda rid, cfgs, info: ingested.append(rid)
    w.engine_manager.engine = SimpleNamespace(publisher_nodes={})
    w.tensor_manager.register_request = lambda rid, cfg: None
    w.tensor_manager.start_read_tensors = lambda *a, **kw: pytest.fail("a drained request started a read")

    _drain(w, request_id="X", source=MessageSource.TP_RANK_0)
    assert len(_reads_done(w)) == 1
    _remove(w, request_id="X", source=MessageSource.TP_RANK_0)
    info = SimpleNamespace(resource_configs={}, graph_walk="g", partition_name="p")
    w.ingest._add_new_request(SimpleNamespace(
        request_id="X", request_info=info, initial_inputs=[],
        partition_worker_graph_ids=[], worker_graph_to_workers={}, loop_caps={},
    ))

    assert ingested == ["X"], "rank 0's moves for a drained request would wait for good"
    assert w.lifecycle.failed_rids == {"X"} and "X" in w.lifecycle.pending_removes and not w.lifecycle._parked
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert w.forced == ["X"]


def _input_worker(**kwargs):
    """A worker whose request X takes ``audio_in`` through a StreamBuffer;
    ``reads`` gets the uuids of each read it starts."""
    w = _worker(**kwargs)
    w._graph_runtime.set_walk = lambda rid, partition, walk: None
    w._graph_runtime.get_dynamic_loop_iters = lambda rids, partition: []
    w.request_state.update_request_info = lambda rid, current_fwd_info, partition_name: None
    sbuf = StreamBuffer(request_id="X", edge_name="audio_in", from_partition=CLIENT,
                        policy=FixedChunkPolicy(chunk_size=1))
    w.request_state.per_request_info["X"].stream_buffers = {"audio_in": sbuf}
    reads = []
    w.tensor_manager.start_read_tensors = lambda rid, edges, graph_walk=None: edges and reads.append(
        [info.uuid for edge in edges for info in edge.tensor_info]
    ) or []
    return w, sbuf, reads


@pytest.mark.parametrize("streaming", [True, False])
def test_a_follower_draining_before_its_input_arrives_still_reads_it(streaming):
    """Rank 0 committed a step on an input, then forwarded the drain; the
    follower's copy of the input, sent by its producer or the conductor on
    another FIFO, lands behind the drain. Dropped, the committed step would
    wait for it for ever, and READS_DONE behind that step."""
    w, sbuf, reads = _input_worker(is_follower=True, tp_follow=("X",))
    _drain(w, request_id="X", source=MessageSource.TP_RANK_0)
    assert not _reads_done(w)  # behind the committed step

    w.ingest._process_new_inputs(_input(1, streaming))
    assert reads == [[1]] and [tid for tid, _walk in sbuf._tensor_ids_in_order] == ([1] if streaming else [])

    # the step runs on it, READS_DONE goes, and no read starts after it
    w.lockstep.pop_follow_head()
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert len(_reads_done(w)) == 1
    w.ingest._process_new_inputs(_input(2, streaming))
    assert reads == [[1]]


def test_a_new_request_behind_the_drain_is_admitted_until_reads_done():
    """A follower gets rank 0's forwarded drain before the conductor's
    NEW_REQUEST, with a step rank 0 committed on the request. READS_DONE waits
    for that step, so the NEW_REQUEST is admitted (its handle failed) and the
    step can run; refused, the step's head would wait for the handle for ever."""
    known = []
    w = _worker(known_rids=known, is_follower=True, tp_follow=("X",))
    w._graph_runtime.add_request = lambda request_id, **kw: known.append(request_id) or request_id
    w.request_state.add_request = lambda rid, info: w.request_state.per_request_info.update(
        {rid: SimpleNamespace(stream_buffers={})}
    )
    w.engine_manager.add_request = lambda rid, cfgs, info: None
    w.engine_manager.engine = SimpleNamespace(publisher_nodes={})
    w.tensor_manager.register_request = lambda rid, cfg: None
    w.tensor_manager.start_read_tensors = lambda rid, inputs, graph_walk: []

    _drain(w, request_id="X", source=MessageSource.TP_RANK_0)
    assert not _reads_done(w)
    info = SimpleNamespace(resource_configs={}, graph_walk="g", partition_name="p")
    w.ingest._add_new_request(SimpleNamespace(
        request_id="X", request_info=info, initial_inputs=[],
        partition_worker_graph_ids=[], worker_graph_to_workers={}, loop_caps={},
    ))
    # failed by the drain check, not by an ingest error
    assert known == ["X"] and w.lifecycle.failed_rids == {"X"}
    assert not [m for _e, m in w.sent if m.message_type == ConductorMessageType.FAIL_REQUESTS]

    # the step runs, and READS_DONE goes once
    w.lockstep.pop_follow_head()
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert len(_reads_done(w)) == 1


def test_add_new_request_hands_off_the_handle_not_the_string():
    rids = RidTable()
    rids.intern("other")  # so X's handle is 1, not 0
    runtime = SimpleNamespace(
        add_request=lambda request_id, **kw: rids.intern(request_id),
        get_rid_handle=rids.handle, get_rid_string=rids.name,
        get_sharding_config=lambda h: None,
        register_stop_limits=lambda rid, info: None,
    )
    seen = {}
    per_request_info = {}

    def _state_add(request_id, request_info):
        seen["state"] = request_id
        per_request_info[request_id] = SimpleNamespace(sharding_config=None, stream_buffers={})

    request_state = SimpleNamespace(per_request_info=per_request_info, add_request=_state_add)
    tensor_manager = SimpleNamespace(
        get_tensor=None,
        register_request=lambda rid, cfg: seen.setdefault("tensors", rid),
        start_read_tensors=lambda rid, inputs, graph_walk: [],
    )
    w = make_worker(
        graph_runtime=runtime, request_state=request_state, tensor_manager=tensor_manager,
        engine_manager=SimpleNamespace(
            engine=SimpleNamespace(publisher_nodes={}, skip_publish=lambda rid, keys: None),
            add_request=lambda rid, cfgs, info: seen.setdefault("engine", rid),
        ),
        wakeup_event=SimpleNamespace(register_futures=lambda f: None),
        streams=StreamBufferManager(request_state, tensor_manager, []),
    )
    info = SimpleNamespace(resource_configs={}, graph_walk="g", partition_name="p")
    w.ingest._add_new_request(SimpleNamespace(
        request_id="X", request_info=info, initial_inputs=[],
        partition_worker_graph_ids=[], worker_graph_to_workers={}, loop_caps={},
    ))

    handle = w._graph_runtime.get_rid_handle("X")
    assert handle == 1
    assert info.rid_handle == handle
    assert list(w.lifecycle.arrivals) == [handle]
    assert seen == {"state": handle, "engine": handle, "tensors": handle}


# ── preprocess worker ───────────────────────────────────────────────────────

def _preprocess(inflight_reads=False):
    from mstar.api_server.data_worker import PreprocessWorkerThread

    wt = PreprocessWorkerThread.__new__(PreprocessWorkerThread)
    wt._draining_rids = set()
    wt._reads_done_sent = set()
    wt._live_requests = {"X": 1}
    wt.sent = []
    wt.forced = []
    wt.communicator = SimpleNamespace(send=lambda e, m: wt.sent.append((e, m)))
    wt.tensor_manager = SimpleNamespace(
        has_inflight_reads=lambda rid: inflight_reads,
        force_cleanup_request=lambda rid: wt.forced.append(rid), # noqa: PLW0108
    )
    wt.tensor_uuid_to_metadata_per_request = {}
    wt.request_model_kwargs = {}
    wt.in_flight_requests = set()
    wt.request_output_state = {}
    return wt


def _pw_reads_done(wt):
    return [
        m for e, m in wt.sent
        if e == "conductor" and m.message_type == ConductorMessageType.READS_DONE
    ]


def test_preprocess_drain_acks_when_reads_done():
    wt = _preprocess(inflight_reads=False)
    wt._begin_drain("X")
    assert "X" in wt._reads_done_sent
    acks = _pw_reads_done(wt)
    assert len(acks) == 1
    assert acks[0].body.entity_id == "api_server_preprocess_worker"


def test_preprocess_drain_waits_for_reads():
    wt = _preprocess(inflight_reads=True)
    wt._begin_drain("X")
    assert "X" in wt._draining_rids and not _pw_reads_done(wt)

    wt.tensor_manager.has_inflight_reads = lambda rid: False
    wt._complete_drain_if_ready("X")
    assert len(_pw_reads_done(wt)) == 1


def test_preprocess_reads_done_idempotent():
    wt = _preprocess()
    wt._send_reads_done("X")
    wt._send_reads_done("X")
    assert len(_pw_reads_done(wt)) == 1


def test_preprocess_finished_reading_acks_immediately_when_drained():
    """Happy path: delivery completed and no read is in flight, so the ACK
    goes out at once, without a drain."""
    wt = _preprocess(inflight_reads=False)
    wt._finish_reading("X", drained=True)
    assert len(_pw_reads_done(wt)) == 1
    assert "X" not in wt._draining_rids


def test_preprocess_finished_reading_gates_ack_when_not_drained():
    """Abandoned delivery (TTL / client gone): reads may still be in flight, so
    the ACK must wait for them rather than let the conductor unlink under one."""
    wt = _preprocess(inflight_reads=True)
    wt._finish_reading("X", drained=False)
    assert not _pw_reads_done(wt)
    assert "X" in wt._draining_rids

    wt.tensor_manager.has_inflight_reads = lambda rid: False
    wt._complete_drain_if_ready("X")
    assert len(_pw_reads_done(wt)) == 1


def test_preprocess_hard_cleanup_force_drops_and_clears():
    from mstar.api_server.data_worker import RequestOutputState

    wt = _preprocess()
    wt._draining_rids.add("X")
    wt._reads_done_sent.add("X")
    wt.tensor_uuid_to_metadata_per_request["X"] = {"u": {}}
    wt.request_model_kwargs["X"] = {}
    wt.in_flight_requests.add("X")
    # the completed-request path ends here, so the output-order state must go too
    wt.request_output_state["X"] = RequestOutputState(
        order={"u": (0, None)}, next_sequence=2, next_emit=1,
        pending={1: object()}, frame_index=8,
    )

    wt._hard_cleanup("X")
    assert wt.forced == ["X"]
    assert "X" not in wt._draining_rids
    assert "X" not in wt._reads_done_sent
    assert "X" not in wt.tensor_uuid_to_metadata_per_request
    assert "X" not in wt.request_model_kwargs
    assert "X" not in wt.in_flight_requests
    assert "X" not in wt.request_output_state
