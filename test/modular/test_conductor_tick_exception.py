"""One request's exception must not take down the rest of a conductor tick.

``Conductor.run`` drains every message off the socket, then advances every
partition whose pass finished. Those messages are gone from the socket, so a
request whose handling raises must fail on its own: its client gets the
error, its concurrency slot is freed, and every other request in the same
tick carries on.
"""
import re
from collections import deque
from types import SimpleNamespace

import pytest

import mstar.conductor.conductor as conductor_mod
from mstar.conductor.conductor import Conductor, RequestData
from mstar.conductor.request_info import (
    PartitionDefinition,
    PartitionState,
    WalkStep,
)
from mstar.utils.ipc_format import (
    ConductorMessage,
    ConductorMessageType,
    FailRequests,
    ReadsDone,
    WorkerGraphsDone,
    WorkerMessageType,
)

PREPROCESS = Conductor.PREPROCESS_WORKER


class _StopLoop(BaseException):
    """Ends ``run`` after the scripted ticks; a BaseException, so the loop's
    error handling must let it through."""


def _request(raise_=None) -> RequestData:
    """A request on its plan's one step; with ``raise_``, moving its plan on
    raises that, as a plan whose next walk the model doesn't have does."""
    rd = RequestData(
        persist_signals={}, persist_signal_ref_cnt={},
        worker_graph_to_workers={0: ["worker_0"]}, all_worker_graph_ids={0},
        max_output_tokens=100, random_seed=0, resource_configs={},
    )
    rd.dispatched = True
    rd.partition_definitions = {
        "default": PartitionDefinition(name="default", graph_walks={"decode"}),
    }
    rd.partition_states = {
        "default": PartitionState(
            partition_name="default", graph_walk="decode", current_worker_graph_ids={0},
            plan=[WalkStep("decode", step_metadata={"raise": raise_})],
        ),
    }
    return rd


def _done(rid, wg_id=0):
    return ConductorMessage(
        message_type=ConductorMessageType.WORKER_GRAPHS_DONE,
        body=WorkerGraphsDone(request_id=rid, worker_graph_ids=[wg_id], is_first_tp_rank=True),
    )


def _reads_done(rid, entity):
    return ConductorMessage(
        message_type=ConductorMessageType.READS_DONE,
        body=ReadsDone(request_id=rid, entity_id=entity),
    )


def _conductor(*ticks, requests):
    """A conductor whose socket yields one scripted batch per tick, then
    leaves ``run`` once the batches are spent."""
    c = Conductor.__new__(Conductor)
    c.sent = []
    batches = [list(t) for t in ticks]
    c.communicator = SimpleNamespace(
        send=lambda entity, msg: c.sent.append((entity, msg)),
        get_all_new_messages=lambda: batches.pop(0) if batches else [],
        poll_for_messages=lambda timeout_ms: bool(batches),
        flush=lambda: False,
    )
    c._declaration_digests = {}
    c._walk_inputs = {"decode": ()}
    c._repeating_walks = frozenset()

    def _next_plan_args(request_data, partition_name, done):
        pstate = request_data.partition_states[partition_name]
        raise_ = pstate.plan[pstate.cursor].step_metadata["raise"]
        if raise_ is not None:
            raise raise_("this request's step failed")
        return Conductor._next_plan_args(c, request_data, partition_name, done)
    c._next_plan_args = _next_plan_args
    c.enable_nvtx = False
    c.enable_prof = False
    c._startup_message_backlog = []
    c.requests = dict(requests)
    c.draining = {}
    c.waiting_queue = []
    c.max_concurrent_requests = None
    c._early_reads_done = {}
    c._early_abort_requests = set()
    c._draining_deadlines = deque()
    c._early_reads_done_deadlines = deque()
    c._early_abort_deadlines = deque()
    c._drain_ttl_s = 120.0
    c.worker_graphs = {0: SimpleNamespace(graph_walks={"decode"})}
    c.producer_triggered_partitions = set()
    c._client_streams = {}
    c._all_worker_graph_ids_to_graph_walks = {0: {"decode"}}
    c._wait_for_workers_ready = lambda: None

    def _poll():
        if not batches:
            raise _StopLoop
    c._poll_worker_liveness = _poll
    c._next_liveness_check = 0.0
    return c


@pytest.fixture(autouse=True)
def _no_freeze(monkeypatch):
    monkeypatch.setattr(conductor_mod, "freeze_after_setup", lambda _n: None)


def _to_client(c, kind):
    return {
        m.body.request_id: m.body for entity, m in c.sent
        if entity == "api_server" and m.message_type == kind
    }


def _run(c):
    with pytest.raises(_StopLoop):
        c.run()


def test_two_healthy_requests_complete_in_one_tick():
    c = _conductor([_done("a"), _done("b")], requests={"a": _request(), "b": _request()})
    _run(c)
    assert set(_to_client(c, "request_complete")) == {"a", "b"}
    assert _to_client(c, "request_failed") == {}


def test_a_failing_pass_does_not_strand_the_other_requests_in_its_tick():
    c = _conductor(
        [_done("bad"), _done("good")],
        requests={"bad": _request(raise_=ValueError), "good": _request()},
    )
    _run(c)
    assert "good" in _to_client(c, "request_complete")
    assert "bad" not in _to_client(c, "request_complete")


def test_a_failing_message_does_not_drop_the_rest_of_the_batch():
    # The first done names a worker graph the request was never assigned:
    # handling it raises before the pass is even queued.
    c = _conductor(
        [_done("bad", wg_id=7), _done("good")],
        requests={"bad": _request(), "good": _request()},
    )
    _run(c)
    assert "good" in _to_client(c, "request_complete")
    assert "bad" in c.draining


def test_the_failing_request_gets_an_error_and_frees_its_slot():
    c = _conductor(
        [_done("bad")],
        [_reads_done("bad", "worker_0"), _reads_done("bad", PREPROCESS)],
        requests={"bad": _request(raise_=ValueError)},
    )
    admitted = []
    c.max_concurrent_requests = 1
    c.waiting_queue = [SimpleNamespace(request_id="queued")]
    c._admit_request = lambda body: admitted.append(body.request_id)
    _run(c)
    failed = _to_client(c, "request_failed")
    assert "this request's step failed" in failed["bad"].error_message
    assert failed["bad"].status == 500
    assert "bad" not in c.requests and "bad" not in c.draining
    # The freed slot goes to the request that was waiting for it.
    assert admitted == ["queued"]


def test_a_completion_that_raises_after_notifying_is_torn_down_quietly():
    c = _conductor(
        [_done("a")],
        [_reads_done("a", "worker_0"), _reads_done("a", PREPROCESS)],
        requests={"a": _request()},
    )
    calls = {"n": 0}
    request_workers = c._request_workers

    def _raise_once(request_data):
        calls["n"] += 1
        if calls["n"] == 1:  # inside _process_request_done, after request_complete
            raise RuntimeError("teardown bookkeeping failed")
        return request_workers(request_data)
    c._request_workers = _raise_once
    _run(c)
    # The client already has its result; it must not get a failure after it.
    assert "a" in _to_client(c, "request_complete")
    assert _to_client(c, "request_failed") == {}
    assert "a" not in c.requests and "a" not in c.draining


def _fail_ab():
    return ConductorMessage(
        message_type=ConductorMessageType.FAIL_REQUESTS,
        body=FailRequests(errors={"a": "worker failed a", "b": "worker failed b"}),
    )


def _drained_ab():
    return [_reads_done(rid, entity) for rid in "ab" for entity in ("worker_0", PREPROCESS)]


def test_a_failure_batch_whose_handling_raises_fails_every_request_it_names(caplog):
    # A FAIL_REQUESTS body has no request_id, only ``errors``.
    c = _conductor([_fail_ab()], _drained_ab(), requests={"a": _request(), "b": _request()})

    def _raise(body):
        raise RuntimeError("bookkeeping failed")
    c._fail_requests = _raise
    _run(c)
    failed = _to_client(c, "request_failed")
    assert set(failed) == {"a", "b"}
    for rid in "ab":
        # the client gets an error id; the exception text stays in the log
        (error_id,) = re.fullmatch(
            r"Conductor error handling FAIL_REQUESTS: internal error \(error id ([0-9a-f]{12})\)",
            failed[rid].error_message,
        ).groups()
        (record,) = [r for r in caplog.records if f"[error id {error_id}]" in r.getMessage()]
        assert "bookkeeping failed" in record.getMessage()
    assert not c.requests and not c.draining


def test_one_request_that_raises_in_a_failure_batch_keeps_the_others_errors():
    c = _conductor([_fail_ab()], _drained_ab(), requests={"a": _request(), "b": _request()})
    remove_request = c._remove_request

    def _raise_once_for_a(rid, request_data, failure_error=None):
        if rid == "a" and failure_error == "worker failed a":
            raise RuntimeError("could not tear a down")
        remove_request(rid, request_data, failure_error=failure_error)
    c._remove_request = _raise_once_for_a
    _run(c)
    failed = [
        m.body for entity, m in c.sent
        if entity == "api_server" and m.message_type == "request_failed"
    ]
    assert sorted(f.request_id for f in failed) == ["a", "b"], "a request was answered twice"
    by_rid = {f.request_id: f.error_message for f in failed}
    assert re.search(r"^Conductor error .*: internal error \(error id [0-9a-f]{12}\)$", by_rid["a"])
    assert "could not tear a down" not in by_rid["a"]
    assert by_rid["b"] == "worker failed b"


def test_a_drain_send_that_raises_is_finished_by_the_drain_ttl(monkeypatch):
    # A dead peer makes a send block, not raise; the one raise seen from a
    # send is the Rust transport's EINTR on a signal.
    clock = [0.0]
    monkeypatch.setattr(conductor_mod.time, "perf_counter", lambda: clock[0])
    c = _conductor(
        [_done("bad")],
        [_reads_done("bad", PREPROCESS)],
        requests={"bad": _request(raise_=ValueError)},
    )
    send = c.communicator.send

    def _send(entity, msg):
        if entity == "worker_0" and msg.message_type == WorkerMessageType.DRAIN_REQUEST:
            raise RuntimeError("zmq: Interrupted system call")
        send(entity, msg)
    c.communicator.send = _send
    _run(c)
    # worker_0 never got its DRAIN_REQUEST, so its READS_DONE never comes
    assert "bad" in c.draining and _to_client(c, "request_failed") == {}

    clock[0] = c._drain_ttl_s
    c._sweep_expiry()
    failed = _to_client(c, "request_failed")
    assert "this request's step failed" in failed["bad"].error_message
    assert "bad" not in c.requests and "bad" not in c.draining
    assert ("worker_0", "bad") in [
        (entity, m.body.request_id) for entity, m in c.sent
        if m.message_type == WorkerMessageType.REMOVE_REQUEST
    ]


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (RuntimeError, 500, r"Ingest failed: internal error \(error id [0-9a-f]{12}\)"),
        (ValueError, 400, r"cannot read x\.bin"),
    ],
)
def test_new_request_error_before_registration_reaches_client(error, status, message):
    new = ConductorMessage(
        message_type=ConductorMessageType.NEW_REQUEST,
        body=SimpleNamespace(request_id="new"),
    )
    c = _conductor([new, _done("good")], requests={"good": _request()})

    def _raise(body):
        raise error("cannot read /srv/models/x.bin")
    c._ingest_request = _raise
    _run(c)
    failed = _to_client(c, "request_failed")
    assert set(failed) == {"new"}
    assert failed["new"].status == status
    assert re.fullmatch(message, failed["new"].error_message)
    assert (PREPROCESS, "new") in [
        (entity, m.body.request_id) for entity, m in c.sent
        if m.message_type == WorkerMessageType.REMOVE_REQUEST
    ]
    assert "good" in _to_client(c, "request_complete")


def test_a_base_exception_is_not_swallowed():
    c = _conductor(
        [_done("bad"), _done("good")],
        requests={"bad": _request(raise_=KeyboardInterrupt), "good": _request()},
    )
    with pytest.raises(KeyboardInterrupt):
        c.run()
