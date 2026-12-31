"""Every rank of a TP instance tears a request down after its admit of the step rank 0
stamped the teardown with, before its admit of the next, and in the order rank 0 did.

A teardown releases pages, so the side of an admit it lands on decides what that admit finds
free, and once the pool is full a follower can refuse an admit rank 0 grants. Rank 0
forwards each teardown stamped with the last step it has broadcast. A follower holds it
until it has popped that step, and reads no message between popping a step and the admit
fence at the top of the next pass, so it lands after that admit. Rank 0 lands it there too.
When the follower drops a step it popped, it tears the held ones down before it takes the
next. A removal deferred behind step N is torn down at the next pass's teardown point, behind
N+1's admit fence. A removal that reaches rank 0 once N is done, with nothing in flight, lands before
N+1 is sent; a follower still running N defers it, and tears it down once N is done, before
it takes N+1. The order matters as well: the free list hands pages back out in the order
they were freed, so another order gives a follower other page ids than rank 0's. Where a
step's commit frees pages too, as a sliding window's does, a teardown waits for the commit.

Drives ``Worker.run`` and the real ``StepPipeline`` over stubs. The GPU thread is a stub that holds N+1's admit back
until a request is torn down, or a while.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mstar.engine.resources.kv.cache import PageAllocator  # noqa: E402
from mstar.testing_utils.worker import make_worker
from mstar.utils.ipc_format import (  # noqa: E402
    MessageSource,
    RemoveRequest,
    ScheduleTPNode,
    WorkerMessageType,
)
from mstar.utils.profiler import PhaseLaps  # noqa: E402
from mstar.worker import step_pipeline as pipeline_mod  # noqa: E402
from mstar.worker import worker as worker_mod  # noqa: E402
from mstar.worker.micro_scheduler import ScheduledBatch  # noqa: E402
from mstar.worker.stream_buffers import StreamBufferManager  # noqa: E402

NODE, WALK = "LLM", "decode"
# wire id -> handle. All but "idle" run in step N (seq 0); only "kept" goes on into N+1
# (seq 1)
HANDLES = {"gone": 1, "kept": 2, "also": 3, "idle": 4}
STEP_N = [HANDLES[rid] for rid in ("gone", "kept", "also")]
# how long the GPU thread holds N+1's admit back for a teardown that would jump it
HOLD_S = 0.25


class _Stop(BaseException):
    """Ends ``run`` at the pass after N+1 went out."""


def _batch(seq: int, rids: list[int]):
    """A step's scheduled and executing halves."""
    scheduled = ScheduledBatch(
        node_name=NODE, graph_walk=WALK, tp_seq=seq, request_to_worker_graph={rid: 0 for rid in rids},
    )
    executing = SimpleNamespace(
        node_name=NODE, request_ids=list(rids), admit_error=None, failed_requests={},
        launch_started_event=None, commit_done=threading.Event(), read_check_rids=None,
    )
    return scheduled, executing


def _speculation(seq: int, rids: list[int]):
    scheduled, executing = _batch(seq, rids)
    return SimpleNamespace(
        scheduled_batch=scheduled, node_batch=executing, is_yield_away=False,
        plan_future=None, partition="p", is_new_iter=False, loop_name=None,
        tp_seq=seq, dropped=set(),
    )


def _step_message(seq: int, **kwargs) -> ScheduleTPNode:
    return ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=["kept"], spec_seq=seq, **kwargs)


class _Scheduler:
    """Takes each plain step off the real FIFO, the rows of ``steps[seq]``."""

    def __init__(self, serial: bool = False):
        self.steps = [STEP_N] + ([[HANDLES["kept"]]] if serial else [])

    def next_batch(self, **kwargs):
        head = self.lockstep.follow_head()
        if head is None or head.speculative:
            return None
        self.lockstep.pop_follow_head()
        if not head.request_ids:
            # a step of moves alone, popped after its settle with no batch to build
            return None
        return _batch(head.spec_seq, self.steps[head.spec_seq])[0]

    def note_ran(self, batch):
        del batch

    def clear_rid(self, rid):
        pass


def _rank(
    monkeypatch, *, tp_rank: int, inbox: list[list[RemoveRequest]], serial: bool = False, frees_at_commit: bool = False,
):
    """A worker at TP rank ``tp_rank`` that runs N and then N+1, speculated or, with
    ``serial``, sent after rank 0 marked N as not speculated from. Each pass of
    ``process_messages`` takes the next entry of ``inbox``. Returns the worker and its
    log of admits, teardowns and forwarded removals, in the order they happened."""
    monkeypatch.setattr(worker_mod, "gc", SimpleNamespace(
        collect=lambda: None, freeze=lambda: None, get_freeze_count=lambda: 0,
    ))
    log: list[tuple] = []
    torn_down = threading.Event()
    group = SimpleNamespace(tp_size=2, _tp_rank=tp_rank, _workers=["rank0", "rank1"])
    wire = {handle: rid for rid, handle in HANDLES.items()}

    def _tear_down(handle):
        log.append(("teardown", wire[handle]))
        torn_down.set()

    def _send(worker, msg):
        if msg.message_type == WorkerMessageType.REMOVE_REQUEST:
            log.append(("forward", msg.body.request_id, msg.body.after_tp_seq))

    request_state = SimpleNamespace(
        remove_request=lambda rid: None, get_partition_for_node=lambda node: "p",
    )
    tensor_manager = SimpleNamespace(force_cleanup_request=lambda rid: None)
    scheduler = _Scheduler(serial)
    w = make_worker(
        worker_id=f"rank{tp_rank}", is_tp_follower=tp_rank > 0, scheduler=scheduler,
        profile_info=SimpleNamespace(pop_request=lambda rid: None),
        graph_runtime=SimpleNamespace(
            get_rid_handle=HANDLES.get, get_rid_string=wire.get,
            get_sharding_config=lambda rid: SimpleNamespace(groups=[group]),
            remove_request=lambda rid: None,
        ),
        engine_manager=SimpleNamespace(
            warmup_all=lambda: None, boot_memory=lambda: None, remove_request=_tear_down,
            get_engine=lambda node: SimpleNamespace(
                frees_at_commit=lambda node: frees_at_commit, owes_moves=lambda: False,
                order_host_copies=lambda: log.append(("host copies",)),
            ),
        ),
        communicator=SimpleNamespace(send=_send, wait_for_work=lambda timeout: None),
        request_state=request_state, tensor_manager=tensor_manager,
        streams=StreamBufferManager(request_state, tensor_manager, []),
        wakeup_event=SimpleNamespace(register_future=lambda future: None),
        parallel_groups=SimpleNamespace(
            barrier_all=lambda: None, restore_default_timeout=lambda: None,
        ),
    )
    scheduler.lockstep = w.lockstep
    for rid, handle in HANDLES.items():
        w.lifecycle.add(handle, rid)
    w.lockstep.enqueue_follow(_step_message(0))
    if serial:
        w.lockstep._no_spec.add(0)
        w.lockstep.enqueue_follow(_step_message(1))
    elif tp_rank:
        w.lockstep.enqueue_follow(_step_message(1, speculative=True, spec_from_seq=0))

    def _broadcast(node_batch, **kwargs):
        if tp_rank:
            return -1
        w.lockstep._broadcast_seq += 1
        return w.lockstep._broadcast_seq - 1

    def _build_speculation(pending):
        if pending is not None and pending.tp_seq == 1:
            raise _Stop
        if pending is None or tp_rank:
            return None, None  # a follower takes N+1 off its FIFO instead
        spec = _speculation(1, [HANDLES["kept"]])
        spec.tp_seq = _broadcast(spec.node_batch, speculative=True, spec_from_seq=0)
        return spec, None

    def _follow(pending):
        w.lockstep.pop_follow_head()
        return _speculation(1, [HANDLES["kept"]])

    def _gpu(batch, node_batch, plan_future=None):
        if plan_future is not None:
            plan_future.result()
        if batch.tp_seq == 1:
            torn_down.wait(HOLD_S)
        log.append(("admit", batch.tp_seq))
        node_batch.launch_started_event.set()
        return {}

    passes = iter(inbox)

    def _process_messages():
        for body in next(passes, []):
            w.ingest._remove_request(body)

    w.ingest.process_messages = _process_messages
    w.build_executing = lambda batch: _batch(batch.tp_seq, list(batch.request_to_worker_graph))[1]
    monkeypatch.setattr(pipeline_mod, "build_executing_batch", lambda services, batch: w.build_executing(batch))
    w.lockstep.broadcast = _broadcast
    w.speculator.build = _build_speculation
    w.speculator.follow = _follow
    w.speculator.is_tp_follow_pending = lambda pending: bool(tp_rank)
    w.executor._body = _gpu
    w.executor._preplan_spec = lambda pending, spec: False

    def _nothing(*a, **k):
        return None

    w.pipeline._report_failures = _nothing
    for name in ("_init_engine_thread", "_set_in_flight", "clear_in_flight", "copy_to_host", "postprocess"):
        setattr(w.executor, name, _nothing)
    for name in ("thread_outputs", "settle"):
        setattr(w.speculator, name, _nothing)
    for name in ("check_ready_tensors", "poll_stream_buffers"):
        setattr(w.ingest, name, _nothing)

    def _fail_loudly(error, *args):
        raise error

    w.pipeline._handle_error = _fail_loudly
    return w, log


def _run(w) -> None:
    try:
        w.run()
    except _Stop:
        return
    raise AssertionError("run returned")


def test_rank_0_tears_down_after_admitting_the_step_its_stamp_names(monkeypatch):
    """The removal arrives while N runs, so it waits on N, and N+1 goes out without the
    request. The teardown is stamped with N+1, so it lands after N+1's admit, though N is
    post-processed before that admit can have run."""
    w, log = _rank(monkeypatch, tp_rank=0, inbox=[[], [RemoveRequest(request_id="gone")]])
    _run(w)

    assert ("forward", "gone", 1) in log
    assert log.index(("admit", 1)) < log.index(("teardown", "gone")), log


def test_rank_0_holds_a_removal_until_a_step_carries_its_journal(monkeypatch):
    """A refused step can leave rank 0's journal holding a victim's drop when "idle" is removed. Each follower
    replays the drop with the next step and tears "idle" down after the step the removal is stamped with, so rank 0
    holds the removal until N goes out with the drop."""
    w, log = _rank(monkeypatch, tp_rank=0, inbox=[[RemoveRequest(request_id="idle")]])
    w.lockstep._led, w.lockstep._followers = frozenset({NODE}), {NODE: ["rank1"]}
    owed = set()
    w.engine_manager.get_engine = lambda node: SimpleNamespace(
        owes_moves=lambda: bool(owed), frees_at_commit=lambda node: False, order_host_copies=lambda: None,
    )
    broadcast, process = w.lockstep.broadcast, w.ingest.process_messages

    def _logged(node_batch, **kwargs):
        owed.clear()
        log.append(("broadcast", broadcast(node_batch, **kwargs), len(node_batch.request_ids)))
        return log[-1][1]

    def _process_messages():
        owed.add(NODE)  # the drop, journaled at the refusal of the step before N
        process()

    w.lockstep.broadcast, w.ingest.process_messages = _logged, _process_messages
    _run(w)

    assert log.index(("broadcast", 0, len(STEP_N))) < log.index(("teardown", "idle")), log
    assert ("forward", "idle", 0) in log, log


def test_a_follower_tears_down_what_a_head_with_no_rows_released_before_it_builds_the_next_step():
    """Rank 0 sent a step with no rows, tore "gone" down stamped with it, and then sent N+1 into the room "gone"
    freed. A follower whose first try at a step away from its own chain takes the step with no rows tears "gone"
    down before its second try builds N+1, as rank 0 did before it sent N+1."""
    log = []
    w = make_worker(is_tp_follower=True)
    w.lifecycle.add(HANDLES["gone"], "gone")
    removal = RemoveRequest(request_id="gone", source=MessageSource.TP_RANK_0, after_tp_seq=0)
    w.lifecycle.remove(HANDLES["gone"], removal, w.lockstep.last_consumed_seq)
    wire = {handle: rid for rid, handle in HANDLES.items()}
    w.pipeline._tear_down_request = lambda rid: log.append(("teardown", wire[rid]))

    def _next_batch(exclude_target=None):
        if exclude_target is not None:
            w.lockstep._last_popped_seq = 0
            log.append(("took", 0))
            return None
        log.append(("built", 1))
        return "N+1"

    w.pipeline.scheduler = SimpleNamespace(next_batch=_next_batch)

    assert w.pipeline._next_batch((NODE, WALK)) == "N+1"
    assert log == [("took", 0), ("teardown", "gone"), ("built", 1)], "N+1 would admit with gone's pages held here"


def test_a_follower_tears_down_after_admitting_the_step_rank_0_stamped(monkeypatch):
    """Here before this rank has even popped N+1: held until it has, then torn down behind
    the admit fence of the next pass."""
    removal = RemoveRequest(request_id="gone", source=MessageSource.TP_RANK_0, after_tp_seq=1)
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [removal]])
    _run(w)

    assert log.index(("admit", 1)) < log.index(("teardown", "gone")), log


def test_a_follower_holds_a_stamped_removal_until_it_has_consumed_the_step(monkeypatch):
    """Rank 0 tore "idle" down after sending N+1 (seq 1), so it released pages between the
    two steps. This rank, with nothing in flight, would otherwise tear it down at once,
    before it has even popped N+1; it waits for the step."""
    removal = RemoveRequest(request_id="idle", source=MessageSource.TP_RANK_0, after_tp_seq=1)
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[])
    w.ingest._remove_request(removal)

    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert ("teardown", "idle") not in log, log

    w.lockstep.pop_follow_head()  # N
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert ("teardown", "idle") not in log, log

    w.lockstep.pop_follow_head()  # N+1
    w.pipeline._teardown(w.pipeline.in_flight_rids)
    assert [entry for entry in log if entry[0] == "teardown"] == [("teardown", "idle")], log


def test_a_follower_tears_down_in_the_order_rank_0_did(monkeypatch):
    """Rank 0 tore "gone" down, then "also", both after N+1. "gone" reaches this rank
    before it pops N+1 and is held; "also" after, when its step is already reached. The
    free list hands pages back out in the order they were freed, so "gone" goes first."""
    gone, also = (
        RemoveRequest(request_id=rid, source=MessageSource.TP_RANK_0, after_tp_seq=1)
        for rid in ("gone", "also")
    )
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [gone], [also]])
    _run(w)

    assert [entry[1] for entry in log if entry[0] == "teardown"] == ["gone", "also"], log


def test_a_follower_tears_down_what_it_deferred_in_the_order_rank_0_did(monkeypatch):
    """Rank 0 had nothing in flight and tore "also" down, then "gone", after N; here N
    still runs both, so both wait on it. Handles are this rank's own, so an order kept by
    handle is not rank 0's, and the free list would come out other than rank 0's."""
    pages = {HANDLES["gone"]: [1, 2], HANDLES["also"]: [3, 4], HANDLES["kept"]: [5]}
    also, gone = (
        RemoveRequest(request_id=rid, source=MessageSource.TP_RANK_0, after_tp_seq=0)
        for rid in ("also", "gone")
    )
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [also, gone]], serial=True)
    freed, on_rank_0 = PageAllocator(6), PageAllocator(6)
    for allocator in (freed, on_rank_0):
        allocator.allocate(6)
    tear_down = w.engine_manager.remove_request

    def _release(handle):
        tear_down(handle)
        freed.free(pages[handle])

    w.engine_manager.remove_request = _release
    _run(w)

    for rid in ("also", "gone"):
        on_rank_0.free(pages[HANDLES[rid]])
    assert [entry[1] for entry in log if entry[0] == "teardown"] == ["also", "gone"], log
    assert list(freed.free_pages.queue) == list(on_rank_0.free_pages.queue)


def test_a_follower_tears_down_nothing_ahead_of_one_it_deferred(monkeypatch):
    """Rank 0 tore "gone" down, then "idle", after N. Here N still runs "gone", so it waits
    on N; "idle" runs in no step, but waits behind it, as on rank 0."""
    gone, idle = (
        RemoveRequest(request_id=rid, source=MessageSource.TP_RANK_0, after_tp_seq=0)
        for rid in ("gone", "idle")
    )
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [gone, idle]], serial=True)
    _run(w)

    assert [entry[1] for entry in log if entry[0] == "teardown"] == ["gone", "idle"], log


def test_a_follower_tears_down_what_it_deferred_before_it_takes_the_next_step(monkeypatch):
    """Rank 0 had nothing in flight when it tore "gone" down, so it did before it sent
    N+1; here N still runs it. Once N is done the teardown goes, before this rank admits
    N+1, which rank 0 admitted against the pages "gone" let go."""
    gone = RemoveRequest(request_id="gone", source=MessageSource.TP_RANK_0, after_tp_seq=0)
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [gone]], serial=True)
    _run(w)

    assert log.index(("teardown", "gone")) < log.index(("admit", 1)), log


@pytest.mark.parametrize("cache_open", [False, True])
def test_a_follower_that_drops_a_step_tears_down_before_it_takes_the_next(monkeypatch, cache_open):
    """N fails "also", so both ranks drop the speculative N+1 built on it. Rank 0 stamped
    "gone" with N+1 and tore it down before it sent N+2. Here "gone" is held until this
    rank pops N+1. On the serial path this rank pops N+1 once the voided head's moves land,
    after building N+1 when the prefix cache is open. "gone" is then torn down before N+2's
    admit."""
    removal = RemoveRequest(request_id="gone", source=MessageSource.TP_RANK_0, after_tp_seq=1)
    w, log = _rank(monkeypatch, tp_rank=1, inbox=[[], [removal]])
    w.engine_manager.get_engine = lambda node: SimpleNamespace(
        prefix_cache_open=lambda node: cache_open, drop_cached_prefix=lambda head: None,
        frees_at_commit=lambda node: False,
    )
    # N+1 is voided, so after it the serial path's next step is N+2
    w.scheduler.steps += [None, [HANDLES["kept"]]]
    w.lockstep.enqueue_follow(_step_message(2))
    build_executing, build_speculation = w.build_executing, w.speculator.build

    def _executing(batch):
        node_batch = build_executing(batch)
        if batch.tp_seq == 0:
            node_batch.failed_requests = {HANDLES["also"]: "failed"}
        return node_batch

    def _speculation_or_stop(pending):
        if pending is not None and pending.tp_seq == 2:
            raise _Stop
        return build_speculation(pending)

    follow = w.speculator.follow

    def _follow(pending):
        spec = follow(pending)
        spec.continuing_rids = {HANDLES["kept"]}
        return spec

    w.build_executing = _executing
    w.speculator.build = _speculation_or_stop
    w.speculator.follow = _follow
    w.executor.drop_failed_rids = lambda *args: None
    w.executor.reset_skip_plan_flags = lambda node_batch: None
    w._graph_runtime.push_back_node = lambda *args: None
    _run(w)

    assert log.index(("teardown", "gone")) < log.index(("admit", 2)), log


def test_the_admit_fence_waits_out_a_slow_admit(monkeypatch):
    """The fence waits past any number of warning intervals; it never gives up.
    A lone-rank step (``tp_seq=-1``) is the case that used to."""
    tp_seq = -1
    monkeypatch.setattr(pipeline_mod, "_ADMIT_FENCE_WARN_S", 0.001)
    admitted = threading.Event()
    warnings = []

    def warn(*args):
        warnings.append(args)
        if len(warnings) == 3:
            admitted.set()  # the admit lands during the third interval

    monkeypatch.setattr(pipeline_mod.logger, "warning", warn)
    w = make_worker(worker_id="rank0")
    _, executing = _batch(tp_seq, [HANDLES["kept"]])
    executing.launch_started_event = admitted
    w.engine_manager = w.pipeline.engine_manager = SimpleNamespace(
        get_engine=lambda node: SimpleNamespace(frees_at_commit=lambda node: False),
    )
    pending = SimpleNamespace(
        tp_seq=tp_seq, node_name=NODE, graph_walk=WALK, node_batch=executing,
    )

    w.pipeline._await_admit_settled(pending)

    assert admitted.is_set() and len(warnings) == 3


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_a_teardown_waits_for_a_commit_that_frees_pages(monkeypatch, tp_rank):
    """"idle" is removed while N runs. N's commit frees the pages that left a sliding window, on the GPU thread, so a
    teardown between N's admit and its commit would come before those pages on one rank and after them on another."""
    stamp = {"source": MessageSource.TP_RANK_0, "after_tp_seq": 0} if tp_rank else {}
    inbox = [[], [RemoveRequest(request_id="idle", **stamp)]]
    w, log = _rank(monkeypatch, tp_rank=tp_rank, inbox=inbox, frees_at_commit=True)
    torn_down, tear_down = threading.Event(), w.engine_manager.remove_request

    def _tear_down(handle):
        tear_down(handle)
        torn_down.set()

    def _gpu(batch, node_batch, plan_future=None):
        if plan_future is not None:
            plan_future.result()
        node_batch.launch_started_event.set()
        if batch.tp_seq == 0:
            torn_down.wait(HOLD_S)
        log.append(("commit", batch.tp_seq))
        node_batch.commit_done.set()
        return {}

    w.engine_manager.remove_request, w.executor._body = _tear_down, _gpu
    _run(w)

    assert log.index(("commit", 0)) < log.index(("teardown", "idle")), "the teardown jumped N's commit"


def test_rank_0_orders_its_host_copies_between_a_commit_and_the_next_step(monkeypatch):
    """Rank 0 journals them for the followers, which replay the journal once they have committed the same step and
    before they build the next."""
    w, log = _rank(monkeypatch, tp_rank=0, inbox=[], frees_at_commit=True)
    w.lockstep._led = frozenset({NODE})
    gpu, build = w.executor._body, w.speculator.build

    def _gpu(batch, node_batch, plan_future=None):
        outputs = gpu(batch, node_batch, plan_future)
        log.append(("commit", batch.tp_seq))
        node_batch.commit_done.set()
        return outputs

    def _build(pending):
        log.append(("next step",))
        return build(pending)

    w.executor._body, w.speculator.build = _gpu, _build
    _run(w)

    committed = log.index(("commit", 0))
    assert log[committed:committed + 3] == [("commit", 0), ("host copies",), ("next step",)]


@pytest.mark.parametrize("tp_rank", [0, 1], ids=["rank_0", "follower"])
def test_every_rank_gives_back_a_refused_steps_leases_before_it_moves_a_page(monkeypatch, tp_rank):
    """Rank 0 measures the rows again for the retry, and gives back the lease of one it leaves out. A follower that kept
    its own would hold pages rank 0 can evict. The followers replay rank 0's next moves after they give theirs back, so
    rank 0 does it before those moves too."""
    w, log = _rank(monkeypatch, tp_rank=tp_rank, inbox=[])
    engine = w.engine_manager.get_engine(NODE)
    engine.release_cached_prefix = lambda node_batch: log.append(("leases", node_batch.request_ids))
    w.engine_manager.get_engine = lambda node: engine
    w.lockstep._parallel_nodes = frozenset({NODE})
    w.lockstep._led = frozenset({NODE} if tp_rank == 0 else ())
    w.pipeline._apply_removes = lambda in_flight: log.append(("removals",))
    scheduled, executing = _batch(0, STEP_N)
    executing.admit_error = RuntimeError("out of pages")
    w.pipeline.pending = SimpleNamespace(
        node_name=NODE, graph_walk=WALK, batch=scheduled, node_batch=executing, tp_seq=0,
    )

    w.pipeline._deferred_teardown(PhaseLaps())

    moves = [("removals",), ("host copies",)] if tp_rank == 0 else [("removals",)]
    assert log == [("leases", STEP_N), *moves]
