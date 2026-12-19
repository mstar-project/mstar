"""TP async scheduling — a follower must always SETTLE the leader's decision
about step N before it post-processes N, and it must never guess.

The leader broadcasts its speculation DURING its forward N; a follower can
finish N first (faster rank, slow leader build). If a follower went serial
whenever the head had not arrived yet, a head landing later could reach the
serial path with a continuing rid whose loop ended at N — a batch the serial
readiness check can never build, while the leader runs it (one wasted
forward) and then hangs in the collective. So:

* the leader ALWAYS sends one of {speculative head from N, ``TPNoSpeculation``
  marker for N} for every lockstep step it looked at speculating from;
* the follower's ``StepPipeline._await_tp_follow_step`` — one loop that both waits for N
  and watches the FIFO — builds a head the moment it lands (during N, the
  point of the flag), and once N has finished does not return without a
  decision: builds the head from N's real outputs, or goes serial on the
  marker; N's verdict — ``admit_error`` / ``failed_requests`` on its
  ``ExecutingBatch``, written by the GPU thread before N's future resolves —
  turns a head into a step of moves alone without building it (the verdicts
  on which the leader clears its own speculation before threading), unless
  the prefix cache is open, where the leader pre-planned the head and the
  follower builds it too;
* a step whose forward raised is closed (``Lockstep.close_follow_step``): a head from it,
  queued or arriving later, becomes a step of moves alone.

Drives a real ``Worker`` and its real ``Lockstep``, which holds the FIFO.
``Speculator.follow`` is stubbed per test — its own build logic
is exercised against the graph API elsewhere; here we pin the protocol.
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from test_loop_turns import NODE as LOOP_NODE  # noqa: E402
from test_loop_turns import _looping_worker, _Runtime, _scheduler, _StopLoopError  # noqa: E402

from mstar.engine.resources import Residency  # noqa: E402
from mstar.engine.resources.step import FULL_ADMIT_OK  # noqa: E402
from mstar.model.submodule_base import StepOrder  # noqa: E402
from mstar.testing_utils.worker import bound, make_scheduler, make_worker  # noqa: E402
from mstar.utils.ipc_format import (  # noqa: E402
    MoveKind,
    OffloadDelta,
    RemoveRequest,
    ScheduleTPNode,
    TPNoSpeculation,
    WorkerMessageType,
)
from mstar.worker import speculation as speculation_mod  # noqa: E402
from mstar.worker import step_pipeline as pipeline_mod  # noqa: E402
from mstar.worker.lockstep import (  # noqa: E402
    _TP_NOSPEC_KEEP,
    parse_tp_async_sched,
    tp_async_sched_setting,
)
from mstar.worker.scheduled_batch import ScheduledBatch  # noqa: E402

NODE = "LLM"
WALK = "decode"


class _FakeEngineManager:
    def __init__(self, cache_open: bool = False):
        self.cache_open = cache_open
        self.applied = []

    def get_engine(self, node_name):
        return types.SimpleNamespace(
            check_ready=lambda *a: FULL_ADMIT_OK, drop_cached_prefix=lambda head: None,
            prefix_cache_open=lambda node: self.cache_open, apply_resident_delta=self._apply,
            residency=lambda node, rid: Residency.RESIDENT,
        )

    def _apply(self, delta, rebuilding, caught_up):
        while (move := delta.pop_left()) is not None:
            self.applied.append((move.rid, move.kind))
        return True


class _Communicator:
    """wait_for_work delivers one queued message batch per call; the test
    pushes messages via ``inbox`` (drained by the next ``process_messages``)
    or schedules them in ``deliveries`` (wait number -> messages that land on
    that wait). Raises if the follower keeps waiting after everything was
    delivered — that would be a hang."""

    def __init__(self):
        self.inbox = []
        self.deliveries = {}
        self.waits = 0
        self.max_waits = 50

    def wait_for_work(self, timeout_ms=50):
        self.waits += 1
        if self.waits > self.max_waits:
            raise TimeoutError("follower waited too long — would hang")
        self.inbox.extend(self.deliveries.pop(self.waits, []))


def _stub(cache_open: bool = False, async_sched=(True, None)):
    """A follower of NODE: a real ``Worker``, ``Lockstep`` and ``MicroScheduler``."""
    engine_manager = _FakeEngineManager(cache_open)
    scheduler = make_scheduler(
        engine_manager=engine_manager, parallel_leader_nodes=set(), parallel_nodes={NODE},
        async_sched=async_sched,
    )
    stub = make_worker(
        worker_id="w1", scheduler=scheduler, lockstep=scheduler.lockstep,
        admission=scheduler.admission, engine_manager=engine_manager,
        communicator=_Communicator(),
    )
    stub.ingest.check_ready_tensors = lambda: None
    stub.ingest.poll_stream_buffers = lambda: None
    stub.build_results = []   # what ``Speculator.follow`` returns, in order

    def _process_messages():
        while stub.communicator.inbox:
            msg = stub.communicator.inbox.pop(0)
            if isinstance(msg, TPNoSpeculation):
                stub.lockstep.enqueue_no_spec(msg)
            else:
                stub.lockstep.enqueue_follow(msg)

    def _try_follow(pending):
        # like the real one: a successful build consumes the FIFO head
        if stub.build_results:
            res = stub.build_results.pop(0)
            if res is not None and stub.lockstep.follow_head() is not None:
                stub.lockstep.pop_follow_head()
            return res
        return None

    stub.ingest.process_messages = _process_messages
    stub.speculator.follow = _try_follow
    stub.yield_away_results = []   # what ``Speculator.follow_yield_away`` returns, in order

    def _follow_yield_away(pending):
        res = stub.yield_away_results.pop(0) if stub.yield_away_results else None
        if res is not None:
            stub.lockstep.pop_follow_head()
        return res

    stub.speculator.follow_yield_away = _follow_yield_away
    return stub


def _leader(leads: bool = True, async_nodes=None, async_sched: bool = True):
    """Rank 0 of NODE's instance, or with ``leads`` off a follower shard of it. Its
    ``Lockstep`` is real; what it sends lands in ``.sent``."""
    sent = []
    group = types.SimpleNamespace(_workers=["w0", "w1"])
    return types.SimpleNamespace(sent=sent, lockstep=make_worker(
        parallel_nodes={NODE}, parallel_leader_nodes={NODE} if leads else set(), is_tp_follower=not leads,
        async_sched=(async_sched, async_nodes),
        graph_runtime=types.SimpleNamespace(get_sharding_config=lambda rid: types.SimpleNamespace(
            get_sharding_group=lambda node, walk: group,
        )),
        communicator=types.SimpleNamespace(send=lambda dest, msg: sent.append((dest, msg))),
    ).lockstep)


def _markers(leader, pending, speculation) -> list[tuple[str, int]]:
    """Who the leader tells that no head follows ``pending``, and which step it names."""
    leader.sent.clear()
    leader.lockstep.maybe_broadcast_nospec(pending, speculation)
    assert all(msg.message_type == WorkerMessageType.TP_NO_SPEC for _, msg in leader.sent)
    return [(dest, msg.body.spec_from_seq) for dest, msg in leader.sent]


def _pending(tp_seq, future=None, admit_error=None, failed_requests=()):
    """``admit_error`` / ``failed_requests`` are N's verdict, on its
    ``ExecutingBatch`` the way the GPU thread leaves them."""
    return types.SimpleNamespace(
        node_name=NODE, graph_walk=WALK, tp_seq=tp_seq, future=future,
        batch=ScheduledBatch(node_name=NODE, graph_walk=WALK, request_to_worker_graph={"r0": "wg0"}),
        node_batch=types.SimpleNamespace(
            admit_error=admit_error,
            failed_requests={rid: "boom" for rid in failed_requests},
        ),
    )


def _spec():
    """What a successful ``Speculator.follow`` builds; the wait holds its rows."""
    return types.SimpleNamespace(scheduled_batch=ScheduledBatch(
        node_name=NODE, graph_walk=WALK, request_to_worker_graph={"r0": "wg0"},
    ))


def _future(stub, output, done_after=0):
    """N's future: done once the follower has waited ``done_after`` times."""
    return types.SimpleNamespace(
        done=lambda: stub.communicator.waits >= done_after,
        result=lambda: output,
    )


def _output():
    """N's outputs: rid -> name -> tensors. Carries no verdict (see _pending)."""
    return {"r0": {}}


def _head(rids, seq, from_seq):
    return ScheduleTPNode(
        node_name=NODE, graph_walk=WALK, request_ids=list(rids),
        speculative=True, spec_seq=seq, spec_from_seq=from_seq,
    )


def _nospec(from_seq):
    return TPNoSpeculation(node_name=NODE, graph_walk=WALK, spec_from_seq=from_seq)


# ------------------------------------------------------------- the switch

def test_env_parses_master_switch_and_node_list():
    assert parse_tp_async_sched("0") == (False, None)
    assert parse_tp_async_sched("") == (False, None)
    assert parse_tp_async_sched("1") == (True, None)
    assert parse_tp_async_sched("thinker, talker") == (
        True, frozenset({"thinker", "talker"}),
    )


@pytest.mark.parametrize("env, config, want", [
    (None, None, (True, None)),  # on by default
    (None, True, (True, None)),
    (None, False, (False, None)),
    (None, ["thinker", "talker"], (True, frozenset({"thinker", "talker"}))),
    (None, "LLM", (True, frozenset({"LLM"}))),
    ("0", True, (False, None)),  # the env var overrides the config
    ("1", ["talker"], (True, None)),
    ("", True, (True, None)),  # empty env falls through to the config
])
def test_config_key_and_env_override(env, config, want):
    assert tp_async_sched_setting(env, config) == want


@pytest.mark.parametrize("env, config, want", [
    # a quoted yaml boolean is a string, not a node named "true"
    (None, "true", (True, None)),
    (None, "yes", (True, None)),
    (None, "false", (False, None)),
    (None, "No", (False, None)),
    ("off", True, (False, None)),
    ("True", None, (True, None)),
])
def test_boolean_words_are_the_switch_not_node_names(env, config, want):
    assert tp_async_sched_setting(env, config) == want


def test_node_list_narrows_which_parallel_nodes_take_part():
    """Per-node control: a rank whose list excludes NODE behaves exactly as
    with the flag off for NODE — leader owes no marker, follower records
    nothing and queues heads verbatim for the serial path."""
    assert _markers(_leader(async_nodes=frozenset({"talker"})), _pending(4), None) == []
    assert _markers(_leader(async_nodes=frozenset({NODE})), _pending(4), None) == [("w1", 4)]

    s = _stub(async_sched=(True, frozenset({"talker"})))
    s.lockstep.enqueue_no_spec(_nospec(4))
    assert not s.lockstep.is_no_spec(4)
    h = _head(["r0"], seq=5, from_seq=4)
    s.lockstep.enqueue_follow(h)
    assert s.lockstep.follow_head() is h


# ------------------------------------------------------- the leader's duty

def test_leader_owes_a_marker_whenever_no_head_went_out():
    """A follower settles on {head from s, marker for s}; the leader must send
    one of them for EVERY lockstep step it looked at speculating from — also
    when it did speculate, but into a non-parallel node, which is never
    broadcast (tp_seq stays -1). Missing that marker hangs the followers."""
    ld = _leader()
    p = _pending(4)
    assert _markers(ld, p, None) == [("w1", 4)]
    assert _markers(ld, p, types.SimpleNamespace(tp_seq=-1, is_yield_away=False)) == [("w1", 4)]
    assert _markers(ld, p, types.SimpleNamespace(tp_seq=5)) == []


def test_only_the_leader_of_a_lockstep_node_owes_a_marker():
    assert _markers(_leader(leads=False), _pending(4), None) == []
    assert _markers(_leader(async_sched=False), _pending(4), None) == []


def _tp_loop(monkeypatch, forward_raises=()):
    """The real ``Worker.run`` on the leader of a TP-async instance of
    test_loop_turns' node (``_looping_worker``), rows 0 and 1 ready and one row
    per step. Step 0's seq is 0. Records the rows each forward ran, the
    markers sent, the rows failed and what reached the loop's error handler.
    A forward of a row in ``forward_raises`` raises."""
    runtime = _Runtime()
    loop_sched, state = _scheduler(runtime, StepOrder.TURNS)
    engine = loop_sched.engine_manager.get_engine(LOOP_NODE)
    engine.owes_moves = lambda: False  # the journal holds no moves, so no step with no rows goes out
    sched = make_scheduler(
        engine_manager=types.SimpleNamespace(get_engine=lambda name: engine),
        parallel_leader_nodes={LOOP_NODE}, parallel_nodes={LOOP_NODE},
        async_sched=(True, None),
    )
    bound(sched, runtime=runtime)
    for rid in (0, 1):
        runtime.requests[rid] = None
        sched.lifecycle.add(rid, str(rid))
    runtime.ready |= {0, 1}
    w = _looping_worker(monkeypatch, sched, state)
    # the yield-away step builds its batch the way the pipeline's fresh path does
    monkeypatch.setattr(speculation_mod, "build_executing_batch", pipeline_mod.build_executing_batch)
    w.speculator.parallel_nodes = {LOOP_NODE}
    w.speculator.prefix_cache_open = lambda node: False  # ``plans_ahead`` asks before the pre-plan switch
    w.lockstep.verify_async_sched_agrees = lambda: None  # one rank here: nothing to agree with
    w.speculator._graph_runtime = w.pipeline._graph_runtime = types.SimpleNamespace(
        is_async_schedulable=lambda node, walk: True, push_back_node=lambda *a: None,
    )
    w.speculator.settle = lambda *a, **k: None
    w.lockstep.broadcast = lambda node_batch, **k: 0
    rec = types.SimpleNamespace(ran=[], markers=[], failed={}, errors=[])
    w.lockstep.maybe_broadcast_nospec = lambda pending, speculation: rec.markers.append(pending.tp_seq)
    w.pipeline._handle_error = lambda exc, *a: rec.errors.append(exc)
    w.pipeline._fail_requests = rec.failed.update
    forward = w.executor._body

    def gpu(batch, node_batch, plan_future):
        rids = list(batch.request_to_worker_graph)
        rec.ran.append(rids)
        if set(rids) & set(forward_raises):
            raise RuntimeError("CUDA error")
        return forward(batch, node_batch, plan_future)

    w.executor._body = gpu
    return w, sched, state, rec


def _builds_step_1(w, sched, state, head=False):
    """``Speculator.build`` on a leader: from step 0, step 1 (row 1), sent
    as seq 1, as a head or a yield-away; nothing after that."""
    def build(pending):
        if pending is None or pending.tp_seq != 0:
            return None, None
        spec = w.speculator._yield_away_speculation(sched.next_batch())
        spec.is_yield_away = not head
        spec.tp_seq = 1
        return spec, None
    return build


@pytest.mark.parametrize("raise_in", ["build", "finish_step"])
def test_a_leader_sends_the_marker_for_a_step_it_drops_before_its_decision(monkeypatch, raise_in):
    """The real run loop on a TP leader: step 0 runs and the yield-away step 1
    is built beside it. Then building step 1's successor raises (``build``),
    or post-processing step 0 raises with step 1 already submitted
    (``finish_step``). Either way no decision for step 1 went out, so its
    marker must, or the followers await step 1 for good (and a drain deferred
    behind it with them)."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    build_step_1 = _builds_step_1(w, sched, state)

    def finish_step(pending, outputs):
        if raise_in == "finish_step":
            raise RuntimeError("boom")

    def build(pending):
        if pending is not None and pending.tp_seq == 1:
            raise RuntimeError("boom")
        return build_step_1(pending)

    w.pipeline._finish_step, w.speculator.build = finish_step, build
    with pytest.raises(_StopLoopError):
        w.run()

    assert [str(e) for e in rec.errors] == ["boom"]
    assert rec.markers == [1]


def _raises(*a, **k):
    raise RuntimeError("boom")


def _raises_once(after=0):
    """Raises on call ``after + 1`` only."""
    calls = []

    def call(*a, **k):
        calls.append(None)
        if len(calls) == after + 1:
            raise RuntimeError("boom")
    return call


@pytest.mark.parametrize("head", [False, True], ids=["yield-away", "head"])
def test_a_forward_that_raised_fails_its_rows_and_the_loop_goes_on(monkeypatch, head):
    """Step 0's forward raises on every rank alike. Its rows fail as its
    verdict, which voids a head built on it on every rank, while a yield-away
    step (independent of step 0, and run by the followers whatever its
    verdict) still runs. Nothing reaches the error handler or stops."""
    w, sched, state, rec = _tp_loop(monkeypatch, forward_raises={0})
    w.speculator.build = _builds_step_1(w, sched, state, head=head)
    with pytest.raises(_StopLoopError):
        w.run()
    assert rec.errors == []
    assert set(rec.failed) == {0}
    assert rec.ran == ([[0]] if head else [[0], [1]])


@pytest.mark.parametrize("raise_at", ["threading", "clearing N's flag", "settling"])
def test_a_leader_that_drops_a_step_after_its_head_went_out_stops(monkeypatch, raise_at):
    """Head 1 went out during step 0, step 0 ran clean, and something on the
    leader alone raises before step 1 is submitted. The follower runs step 1,
    so the leader can't drop it and go on: its next step would wait on a rank
    that waits on step 1's collectives (#1171's live test). It stops."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    w.speculator.build = _builds_step_1(w, sched, state, head=True)
    if raise_at == "threading":
        w.speculator.thread_outputs = _raises
    else:
        w.speculator.thread_outputs = lambda *a: None
    if raise_at == "clearing N's flag":
        w.executor.clear_in_flight = _raises_once()
    if raise_at == "settling":
        w.speculator.settle = _raises
    with pytest.raises(SystemExit, match="seq 1"):
        w.run()
    assert rec.ran == [[0]]


def test_a_leader_that_drops_a_step_it_broadcast_on_the_serial_path_stops(monkeypatch):
    w, sched, state, rec = _tp_loop(monkeypatch)
    w.speculator.build = lambda *a: (None, None)
    w.executor.submit = _raises
    with pytest.raises(SystemExit, match="seq 0"):
        w.run()


@pytest.mark.parametrize("raise_in", ["post-processing", "clearing N's flag", "voiding the head"])
def test_a_leader_goes_on_after_a_raise_past_a_head_every_rank_voided(monkeypatch, raise_in):
    """Step 0 failed, so no rank runs head 1, and a raise that follows, even
    while the leader is still dropping the head, costs step 0's rows alone."""
    w, sched, state, rec = _tp_loop(monkeypatch, forward_raises={0})
    w.speculator.build = _builds_step_1(w, sched, state, head=True)
    if raise_in == "post-processing":
        w.pipeline._finish_step = _raises
    elif raise_in == "clearing N's flag":
        w.executor.clear_in_flight = _raises_once()
    else:
        w.speculator.settle = _raises
    with pytest.raises(_StopLoopError):
        w.run()
    assert [str(e) for e in rec.errors] == ["boom"]


def test_a_leader_goes_on_after_a_raise_past_a_head_whose_rows_every_rank_dropped(monkeypatch):
    """Every row of head 1 was dropped on every rank, as a request's last step
    routinely does, so nothing runs: the raise that follows costs step 0 only."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    w.speculator.build = _builds_step_1(w, sched, state, head=True)

    def thread(speculation, outputs):
        for rid in list(speculation.scheduled_batch.request_to_worker_graph):
            speculation.scheduled_batch.discard_rid(rid)

    w.speculator.thread_outputs = thread
    w.pipeline._finish_step = _raises
    with pytest.raises(_StopLoopError):
        w.run()
    assert [str(e) for e in rec.errors] == ["boom"]


def test_a_leader_goes_on_after_a_raise_past_a_step_it_submitted(monkeypatch):
    """Step 0 runs on every rank, so a raise after its submit drops nothing the
    followers run: they get its marker instead."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    w.speculator.build = lambda *a: (None, None)
    hold = w.pipeline._hold_rows

    def hold_raising_once(lane, rids):
        hold(lane, rids)
        if rids and not rec.errors:
            raise RuntimeError("boom")

    w.pipeline._hold_rows = hold_raising_once
    with pytest.raises(_StopLoopError):
        w.run()
    assert [str(e) for e in rec.errors] == ["boom"] and rec.markers == [0]


def test_a_followers_own_raise_does_not_stop_it(monkeypatch):
    """Only a leader knows the step it dropped was broadcast. A follower stays
    on the handler's path, however its step was taken."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    w.pipeline.is_tp_follower = True  # its step took seq 1 off the leader's FIFO
    w.speculator.build = _builds_step_1(w, sched, state)
    w.speculator.settle = _raises
    with pytest.raises(_StopLoopError):
        w.run()
    assert [str(e) for e in rec.errors] == ["boom"]


# ------------------------------------------------------------- registration

def test_nospec_marker_is_recorded_and_never_queued():
    s = _stub()
    s.lockstep.enqueue_no_spec(_nospec(4))
    assert s.lockstep.is_no_spec(4)
    assert s.lockstep.follow_head() is None


def test_a_head_for_a_closed_step_is_queued_as_a_step_of_moves_alone():
    """Rank 0 made the head's moves, and stamps the removals it makes next with the head's seq, before it
    learns the step failed."""
    s = _stub()
    s.lockstep.close_follow_step(_pending(4))
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))

    head = s.lockstep.follow_head()
    assert head.spec_seq == 5 and not head.request_ids and not head.speculative, "the follower skipped rank 0's step"


def test_close_turns_an_already_queued_head_for_that_step_alone_into_a_step_of_moves():
    s = _stub()
    other = _head(["r9"], seq=9, from_seq=8)
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))
    s.lockstep.enqueue_follow(other)
    s.lockstep.close_follow_step(_pending(4))
    head = s.lockstep.pop_follow_head()
    assert (head.spec_seq, head.request_ids, head.speculative) == (5, [], False), "the head's seq counted as consumed"
    assert s.lockstep.follow_head() is other
    assert s.lockstep.pending_follow_count("r0") == 0, "the voided head's rows still hold the drain"


def test_plain_and_unrelated_speculative_messages_queue_normally():
    s = _stub()
    plain = ScheduleTPNode(NODE, WALK, ["r0"], spec_seq=3)
    h = _head(["r0"], seq=5, from_seq=4)
    s.lockstep.enqueue_follow(plain)
    s.lockstep.enqueue_follow(h)
    assert list(s.lockstep._follow_fifo) == [plain, h]


def test_flag_off_ignores_markers_and_queues_heads_verbatim():
    """A rank running with the flag off records nothing and never
    second-guesses a head: the serial path runs whatever the leader sent."""
    s = _stub(async_sched=(False, None))
    s.lockstep.enqueue_no_spec(_nospec(4))
    assert not s.lockstep.is_no_spec(4)
    h = _head(["r0"], seq=5, from_seq=4)
    s.lockstep.enqueue_follow(h)
    assert s.lockstep.follow_head() is h


def test_a_step_with_no_rows_or_moves_is_queued_and_consumed():
    """When a request leaves before its victims are dropped, its victims run on, and rank 0's flush still sends a
    step with no rows and no moves. Rank 0 stamps its next removal with that step's seq, so this rank consumes the
    step too."""
    s = _stub()
    s.lockstep.enqueue_follow(ScheduleTPNode(NODE, WALK, [], spec_seq=3))
    assert s.scheduler._try_schedule_tp_follow() is None
    removal = RemoveRequest(request_id="gone", after_tp_seq=3)
    assert removal.after_tp_seq <= s.lockstep.last_consumed_seq, (
        "the removal waits until this rank admits the next step"
    )


def test_a_message_of_moves_alone_is_queued():
    s = _stub()
    moves = ScheduleTPNode(NODE, WALK, [], spec_seq=3)
    moves.resident_delta.add(MoveKind.DROP, "r0", count=2, node=NODE)
    s.lockstep.enqueue_follow(moves)

    assert list(s.lockstep._follow_fifo) == [moves], "rank 0 ran a step this rank skips"


def test_nospec_store_is_bounded():
    s = _stub()
    for i in range(_TP_NOSPEC_KEEP + 10):
        s.lockstep.enqueue_no_spec(_nospec(i))
    assert len(s.lockstep._no_spec) == _TP_NOSPEC_KEEP
    assert not s.lockstep.is_no_spec(0) and not s.lockstep.is_no_spec(9)
    assert s.lockstep.is_no_spec(_TP_NOSPEC_KEEP + 9)


# ------------------------------------------------------------------- await

def _await(s, pending, arm=None):
    s.pipeline._arm = arm or (lambda sp: None)
    return s.pipeline._await_tp_follow_step(pending)


def test_await_builds_a_queued_head_and_arms_it():
    s = _stub()
    spec = _spec()
    s.build_results = [spec]
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))
    armed = []
    out = _output()
    assert _await(s, _pending(4, _future(s, out)), armed.append) == (out, spec)
    assert armed == [spec]
    assert s.communicator.waits == 0


def test_await_goes_serial_on_the_marker_without_waiting():
    s = _stub()
    s.lockstep.enqueue_no_spec(_nospec(4))
    out = _output()
    assert _await(s, _pending(4, _future(s, out))) == (out, None)
    assert s.communicator.waits == 0


def test_await_builds_a_head_that_lands_while_N_runs():
    """The point of the flag: the head is built DURING N. The call returns
    (output None) so the caller awaits N with the speculation already armed."""
    s = _stub()
    spec = _spec()
    s.build_results = [spec]
    s.communicator.deliveries = {1: [_head(["r0"], seq=5, from_seq=4)]}
    armed = []
    got = _await(s, _pending(4, _future(s, _output(), done_after=10)), armed.append)
    assert got == (None, spec) and armed == [spec]
    assert s.communicator.waits == 1


def test_await_returns_on_the_marker_while_N_runs():
    s = _stub()
    s.communicator.deliveries = {1: [_nospec(4)]}
    got = _await(s, _pending(4, _future(s, _output(), done_after=10)))
    assert got == (None, None)
    assert s.communicator.waits == 1


def test_await_keeps_waiting_after_N_finished_until_a_decision():
    """N finished first (fast rank, slow leader build). No guessing: wait for
    the head, then build it from N's real outputs."""
    s = _stub()
    spec = _spec()
    s.build_results = [spec]
    out = _output()
    s.communicator.deliveries = {4: [_head(["r0"], seq=5, from_seq=4)]}
    assert _await(s, _pending(4, _future(s, out, done_after=2))) == (out, spec)
    assert s.communicator.waits == 4
    assert s.lockstep.follow_head() is None   # consumed by the build


def test_await_waits_for_a_late_marker_then_goes_serial():
    s = _stub()
    out = _output()
    s.communicator.deliveries = {3: [_nospec(4)]}
    assert _await(s, _pending(4, _future(s, out))) == (out, None)
    assert s.communicator.waits == 3


def test_await_drops_the_head_on_allocation_failure_without_building():
    s = _stub()
    s.build_results = [object()]   # would build if asked — it must not be
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))
    out = _output()
    pending = _pending(4, _future(s, out), admit_error="kv cache: out of pages")
    assert _await(s, pending) == (out, None)
    head = s.lockstep.follow_head()
    assert (head.spec_seq, head.request_ids, head.speculative) == (5, [], False), "the head's seq counted as consumed"
    assert s.build_results, "the head was built"


def test_await_drops_the_head_on_failed_rids_without_building():
    """Same verdict class as allocation failure: the leader clears its whole
    speculation on ``failed_requests`` before threading, so the follower must
    not build (and then unwind) what the leader will not run."""
    s = _stub()
    s.build_results = [object()]
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))
    out = _output()
    pending = _pending(4, _future(s, out), failed_requests=["r0"])
    assert _await(s, pending) == (out, None)
    head = s.lockstep.follow_head()
    assert (head.spec_seq, head.request_ids, head.speculative) == (5, [], False), "the head's seq counted as consumed"
    assert s.build_results, "the head was built"


def test_await_has_no_verdict_to_apply_while_N_still_runs():
    """admit_error is N's verdict; while N runs there is none yet, so a
    head that lands early is built (the leader built it during N too — the
    shared clear-or-thread flow after N voids it on both ranks alike). The
    verdict is only read once ``future.done()``, never before."""
    s = _stub()
    spec = _spec()
    s.build_results = [spec]
    s.communicator.deliveries = {1: [_head(["r0"], seq=5, from_seq=4)]}
    pending = _pending(
        4, _future(s, _output(), done_after=10), admit_error="kv cache: out of pages",
    )
    assert _await(s, pending) == (None, spec)


@pytest.mark.parametrize("verdict", [
    {"admit_error": "kv cache: out of pages"}, {"failed_requests": ["r0"]},
])
def test_with_the_prefix_cache_open_await_builds_and_arms_a_head_its_step_voids(verdict):
    s = _stub(cache_open=True)
    spec = _spec()
    s.build_results = [spec]
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))
    armed = []
    out = _output()
    assert _await(s, _pending(4, _future(s, out), **verdict), armed.append) == (out, spec)
    assert armed == [spec], "the leader pre-planned this head, and this rank did not"


def test_await_retries_until_the_head_is_buildable():
    """Fresh rid not ready on this rank yet: keep polling readiness, do not
    go serial (the leader will run that composition)."""
    s = _stub()
    spec = _spec()
    s.build_results = [None, None, spec]
    s.lockstep.enqueue_follow(_head(["r0", "f1"], seq=5, from_seq=4))
    out = _output()
    assert _await(s, _pending(4, _future(s, out))) == (out, spec)
    assert s.communicator.waits == 2


def test_await_goes_serial_when_the_leader_moved_past_the_step():
    """The decision about s is sent before anything the leader broadcasts
    after s (per-peer FIFO). A later message at the FIFO front with no
    decision recorded therefore means none is coming — e.g. the leader runs
    with the flag off — so the follower goes serial instead of spinning."""
    s = _stub()
    later = ScheduleTPNode(NODE, WALK, ["r0"], spec_seq=6)   # plain, later
    s.lockstep.enqueue_follow(later)
    out = _output()
    assert _await(s, _pending(4, _future(s, out))) == (out, None)
    assert s.communicator.waits == 0
    assert s.lockstep.follow_head() is later   # left for the serial path
    assert s.lockstep.is_no_spec(4)


def test_await_treats_a_later_head_at_the_front_the_same_way():
    s = _stub()
    later = _head(["r9"], seq=9, from_seq=8)
    s.lockstep.enqueue_follow(later)
    got = _await(s, _pending(4, _future(s, _output(), done_after=10)))
    assert got == (None, None)                     # N still runs; caller awaits it
    assert s.lockstep.follow_head() is later


def test_a_forward_that_raised_is_the_steps_verdict_and_voids_its_head():
    """N's forward raised: every row of N fails and the head built on N becomes
    a step of moves alone, as the leader drops it on the same verdict, instead
    of the raise reaching the loop's handler."""
    s = _stub()
    s.lockstep.enqueue_follow(_head(["r0"], seq=5, from_seq=4))

    def raises():
        raise RuntimeError("CUDA error")

    p = _pending(4, types.SimpleNamespace(done=lambda: True, result=raises))
    outputs, spec = _await(s, p)
    assert spec is None and not outputs.per_rid_outputs
    assert set(p.node_batch.failed_requests) == {"r0"}
    head = s.lockstep.follow_head()
    assert (head.spec_seq, head.request_ids, head.speculative) == (5, [], False), "the head's seq counted as consumed"


def test_await_never_returns_without_a_decision_once_N_finished():
    s = _stub()   # nothing ever arrives
    with pytest.raises(TimeoutError):
        _await(s, _pending(4, _future(s, _output())))


def _head_with_moves(seq, from_seq):
    """A head carrying a reservation rank 0 made while N ran."""
    head = _head(["r0"], seq=seq, from_seq=from_seq)
    head.resident_delta = OffloadDelta.new()
    head.resident_delta.add(MoveKind.RESERVE, "r9", "kv", 3)
    return head


def test_a_head_a_follower_drops_unbuilt_counts_as_consumed_only_once_its_moves_land():
    """With the cache off, a failed request voids the head, and the follower drops the head without building
    it."""
    s = _stub(cache_open=False)
    s.build_results = [object()]
    s.lockstep.enqueue_follow(_head_with_moves(seq=5, from_seq=4))
    out = _output()
    assert _await(s, _pending(4, _future(s, out), failed_requests=["r0"])) == (out, None)
    assert s.build_results, "the head was built"
    head = s.lockstep.follow_head()
    assert (head.spec_seq, head.request_ids, head.speculative) == (5, [], False), "the head's seq counted as consumed"
    assert s.lockstep.settle_delta(caught_up=True)
    assert s.engine_manager.applied == [("r9", MoveKind.RESERVE)], "the dropped head's moves were lost"


def test_with_the_prefix_cache_open_a_follower_takes_a_voided_heads_moves_before_it_builds_the_head():
    """With the cache open, N's verdict voids the head, and the follower builds the head and then unwinds it.
    The head's moves land at the settle before the build, whether the build goes ahead or not, and its pop
    doesn't take them again."""
    s = _stub(cache_open=True)
    s.lockstep.enqueue_follow(_head_with_moves(seq=5, from_seq=4))
    pending = _pending(4, failed_requests=["r0"])
    pending.node_batch.commit_done = types.SimpleNamespace(is_set=lambda: True)
    pending.batch.request_to_worker_graph = {}   # nothing to continue, so nothing is built
    bound(s.scheduler, runtime=types.SimpleNamespace(get_rid_handle=lambda wire_rid: wire_rid))

    assert speculation_mod.Speculator.follow(s.speculator, pending) is None
    assert s.engine_manager.applied == [("r9", MoveKind.RESERVE)], "the build ran ahead of the head's moves"
    s.lockstep.pop_follow_head()
    assert s.engine_manager.applied == [("r9", MoveKind.RESERVE)], "the pop applied the head's moves twice"


# ------------------------------------------- a yield-away built during N

def _nospec_then(from_seq, yield_away_seq):
    return TPNoSpeculation(node_name=NODE, graph_walk=WALK, spec_from_seq=from_seq, yield_away_seq=yield_away_seq)


def _plain(rids, seq):
    return ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=list(rids), spec_seq=seq)


def _yield_away(node=NODE):
    return types.SimpleNamespace(tp_seq=-1, is_yield_away=True, node_batch=types.SimpleNamespace(node_name=node))


def test_the_marker_names_the_yield_away_sent_next_to_the_followers_that_take_it():
    ld = _leader()
    ld.lockstep._followers = {NODE: ["w1"], "other": ["w2"]}
    ld.lockstep._broadcast_seq = 7
    p = _pending(4)

    ld.lockstep.maybe_broadcast_nospec(p, _yield_away())
    assert [m.body.yield_away_seq for _, m in ld.sent] == [7]
    # a yield-away w1 does not follow, or of a node this rank does not lead, is none of w1's
    for speculation in (_yield_away("other"), _yield_away("not-led"), None):
        ld.sent.clear()
        ld.lockstep.maybe_broadcast_nospec(p, speculation)
        assert [m.body.yield_away_seq for _, m in ld.sent] == [-1]


def test_a_follower_remembers_which_yield_away_a_marker_names():
    s = _stub()
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_no_spec(_nospec(6))
    assert s.lockstep.is_no_spec(4) and s.lockstep.yield_away_after(4) == 5
    assert s.lockstep.yield_away_after(6) == -1


def test_await_builds_and_arms_the_yield_away_during_N():
    s = _stub()
    spec = _spec()
    s.yield_away_results = [spec]
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_follow(_plain(["r1"], 5))
    armed = []
    assert _await(s, _pending(4, _future(s, _output(), done_after=10)), armed.append) == (None, spec)
    assert armed == [spec] and s.lockstep.follow_head() is None
    assert s.communicator.waits == 0


def test_await_waits_during_N_for_the_yield_away_the_marker_names():
    s = _stub()
    spec = _spec()
    s.yield_away_results = [spec]
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.communicator.deliveries = {2: [_plain(["r1"], 5)]}
    assert _await(s, _pending(4, _future(s, _output(), done_after=10))) == (None, spec)
    assert s.communicator.waits == 2


def test_await_waits_for_the_yield_away_behind_a_marker_that_lands_after_N_is_done():
    """The marker wakes the follower before the step sent right behind it lands."""
    s = _stub()
    spec = _spec()
    s.yield_away_results = [spec]
    s.communicator.deliveries = {2: [_nospec_then(4, 5)], 3: [_plain(["r1"], 5)]}
    # as the real one: nothing to build until the step it names is here
    build = s.speculator.follow_yield_away
    s.speculator.follow_yield_away = lambda pending: build(pending) if s.lockstep.follow_head() else None
    out = _output()
    assert _await(s, _pending(4, _future(s, out, done_after=1))) == (out, spec)
    assert s.communicator.waits == 3


def test_await_stops_waiting_for_a_yield_away_the_leader_failed_to_send():
    """The leader's error handler sends N's marker again, naming no step."""
    s = _stub()
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.communicator.deliveries = {2: [_nospec(4)]}
    out = _output()
    assert _await(s, _pending(4, _future(s, out, done_after=1))) == (out, None)
    assert s.communicator.waits == 2


def test_await_does_not_wait_for_a_yield_away_that_came_with_no_rows():
    """The builder takes such a step off the FIFO and builds nothing."""
    s = _stub()
    s.speculator.follow_yield_away = lambda pending: s.lockstep.pop_follow_head() and None
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_follow(_plain([], 5))
    out = _output()
    assert _await(s, _pending(4, _future(s, out, done_after=1))) == (out, None)
    assert s.communicator.waits == 1


def test_await_retries_a_yield_away_not_yet_buildable_while_N_runs():
    s = _stub()
    spec = _spec()
    s.yield_away_results = [None, None, spec]
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_follow(_plain(["r1"], 5))
    assert _await(s, _pending(4, _future(s, _output(), done_after=10))) == (None, spec)
    assert s.communicator.waits == 2


def test_await_leaves_a_yield_away_it_cannot_build_during_N_to_the_serial_path():
    s = _stub()
    head = _plain(["r1"], 5)
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_follow(head)
    out = _output()
    assert _await(s, _pending(4, _future(s, out, done_after=2))) == (out, None)
    assert s.communicator.waits == 2
    assert s.lockstep.follow_head() is head


def test_await_builds_only_the_step_the_marker_names():
    """A step the leader built after N may take N's outputs: it waits for the serial path."""
    s = _stub()
    s.yield_away_results = [_spec()]
    head = _plain(["r1"], 6)
    s.lockstep.enqueue_no_spec(_nospec_then(4, 5))
    s.lockstep.enqueue_follow(head)
    out = _output()
    assert _await(s, _pending(4, _future(s, out, done_after=1))) == (out, None)
    assert s.lockstep.follow_head() is head


def test_a_leader_sends_the_marker_after_building_the_yield_away_and_just_before_it(monkeypatch):
    """The real ``Speculator.build``: during step 0 nothing loops back, so row 1's step is built as a
    yield-away; the marker for step 0 names it and goes out right before it."""
    w, sched, state, rec = _tp_loop(monkeypatch)
    sent = []
    w.speculator._choose_spec_target = lambda batch: None

    def broadcast(node_batch, **k):
        sent.append(("step", list(node_batch.request_ids)))
        return len(sent)

    def marker(pending, speculation):
        sent.append(("marker", pending.tp_seq, getattr(speculation, "is_yield_away", False)))

    w.lockstep.broadcast, w.lockstep.maybe_broadcast_nospec = broadcast, marker
    # ``_looping_worker`` stubs the build out; this test is about the real one
    w.speculator.build = speculation_mod.Speculator.build.__get__(w.speculator)
    with pytest.raises(_StopLoopError):
        w.run()
    i = sent.index(("step", [1]))
    assert sent[i - 1][0] == "marker" and sent[i - 1][2], (sent, rec.errors)
