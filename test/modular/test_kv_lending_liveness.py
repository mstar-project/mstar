"""Every request finishes on a pool where guaranteed requests lend what they haven't written (`Pool.borrowable`).

A preemptible request that no drop can free and the host can't take whole may have to turn guaranteed
(`KVAdmission.cover_move`), which takes room no one lends, so only a request a drop can always take off the device
borrows. The drivers here run requests the way the worker does: a readiness check for every row on every pass, one step
for every ready row (or one per row), a refused step rolled back whole and its rows asked again, the refused row
preempted and its moves made, then `make_room`.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import test_kv_host_index as host
from test_kv_admission import _RUNNERS, _remove, _runner
from test_kv_preemption import _drop, _make_room, _offload, _pool, _preempt, _ready, _request, _running, _step
from test_kv_prefix_lease import NODE, PAGE_SIZE, WALK, _ctx, _manager, _StubTransfer
from test_resident_delta import _admits, _ingest, _pool_rank, _rebuilds_none

from mstar.engine.resources.base import MoveKind
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.admission import ShortGrant, Victims
from mstar.engine.resources.kv.config import KVStep, PagedKVConfig
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.step import ASKS, Segment
from mstar.testing_utils.resource import StubResource


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _droppable(kv):
    return lambda rid: kv._overrides[rid].rebuildable and kv.check_drop(rid, kv._laid_out_tokens(rid)) is None


def _admit(kv, rows: dict[str, int]):
    """One step of ``rows``' tokens, committed when it is admitted and rolled back whole when it isn't."""
    step = KVStep(segments=tuple(Segment(rid, "main", tokens) for rid, tokens in rows.items()))
    ctx = replace(_ctx(*rows), graph_walk=WALK)
    outcome = kv.admit(step, ctx)
    if outcome.ok:
        kv.plan(step, ctx)
        kv.commit(step, ctx)
    else:
        kv.rollback_admit(step, ctx)
    return outcome


def _move(kv, victims, owner: str, rows: dict[str, "_Row"]) -> bool:
    if victims is None:
        return False
    for rid in victims.to_host:
        _offload(kv, rid)
    for rid in victims.to_drop:
        _drop(kv, rid)
        # its rebuild writes what it had written, alone, before it decodes on
        rows[rid].rebuilding = True
    for rid in victims.to_ask:
        _runner(kv).readmit(rid, NODE)
    if victims.queued:
        _runner(kv).readmit(owner, NODE)
    return bool(victims.to_host or victims.to_drop or victims.to_ask or victims.queued)


class _Row:
    """A request's next step: its prompt (or its rebuild) first, then a page of decode per step."""

    def __init__(self, prompt_pages: int, decode_pages: int, written: int = 0, step: int = PAGE_SIZE):
        self.prompt, self.written, self.rebuilding = prompt_pages * PAGE_SIZE, written, False
        self.left, self.step = decode_pages * PAGE_SIZE // step, step

    def tokens(self) -> int:
        return self.written if self.rebuilding else self.prompt if not self.written else self.step


def _drive(kv, rows: dict[str, _Row], arrivals=(), batched: bool = True, passes: int = 600, decode: int = PAGE_SIZE,
           refuse=(), on_ready=None) -> int:
    """Run ``rows`` (already running, oldest first) and ``arrivals``, (pass, rid, prompt pages, decode pages,
    guaranteed, rebuildable), decoding ``decode`` tokens a step, to the end, and return the passes it took. ``refuse``
    holds the (pass, rid) at which `KVManager.refuse_drops` marks a row. `on_ready` sees the pass, live rows and
    ready ids before the first step. Raise once preempt answers a refusal with no
    move twice over the same state, or once no pass makes progress for a while."""
    arrivals, arrival, refuse = sorted(arrivals), len(rows), dict(refuse)
    last_empty, idle = None, 0
    for n in range(passes):
        while arrivals and arrivals[0][0] <= n:
            _, rid, prompt, decodes, guaranteed, rebuildable = arrivals.pop(0)
            _request(kv, rid, prompt, arrival, guaranteed=guaranteed, rebuildable=rebuildable,
                     decodes=decodes * PAGE_SIZE)
            rows[rid], arrival = _Row(prompt, decodes, step=decode), arrival + 1
        if refuse.get(n) in rows:
            kv.refuse_drops(refuse[n])
        if not rows and not arrivals:
            return n
        if kv._cpu_pool is not None:
            kv._cpu_pool.land()
        progressed = False
        ready = [rid for rid in rows if _ready(kv, rid)]
        if on_ready is not None:
            on_ready(n, rows, ready)
        rebuilds = [[rid] for rid in ready if rows[rid].rebuilding]
        steps = rebuilds + ([[rid for rid in ready if not rows[rid].rebuilding]] if batched else
                            [[rid] for rid in ready if not rows[rid].rebuilding])
        for step in [step for step in steps if step]:
            if not batched and not _ready(kv, step[0]):
                # a move an earlier row's refusal made this pass
                continue
            outcome = _admit(kv, {rid: rows[rid].tokens() for rid in step})
            if outcome.ok:
                progressed, last_empty = True, None
                for rid in step:
                    row = rows[rid]
                    if row.rebuilding:
                        kv.land_rebuild(rid)
                        row.rebuilding = False
                        continue
                    row.left -= bool(row.written)
                    row.written += row.tokens()
                    if not row.left:
                        _remove(kv, rid)
                        del rows[rid]
                continue
            rid = outcome.reason.request_id
            victims = _preempt(kv, rid, outcome.reason.pages_short, _droppable(kv))
            if victims is not None and not (victims.to_host or victims.to_drop or victims.to_ask or victims.queued):
                state = (rid, kv.pool.room(), kv.pool.borrowable, tuple((r, row.left) for r, row in rows.items()))
                assert state != last_empty, (
                    f"pass {n}: {rid} ran short again with nothing moved since preempt answered that the room "
                    f"covers its grant: room {kv.pool.room()}, lent {kv.pool.borrowable}, asks {kv.admission.asks}"
                )
                last_empty = state
            progressed |= _move(kv, victims, rid, rows)
            if batched:
                break
        progressed |= _move(kv, _make_room(kv, _droppable(kv)), "make_room", rows)
        idle = 0 if progressed or arrivals else idle + 1
        assert idle < 30, (
            f"stalled at pass {n} with {({rid: row.left for rid, row in rows.items()})} left: "
            f"asks {kv.admission.asks}, room {kv.pool.room()}, lent {kv.pool.borrowable}, "
            f"kept {kv.admission._kept}, "
            f"request pages {kv.config.request_pages}"
        )
    raise AssertionError(f"not done after {passes} passes")


def _lender_and_borrower(host_pages: int = 1):
    """g, guaranteed, lends the 6 pages it hasn't written. p can't be dropped and outgrows what the host sets aside."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(host_pages)
    _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=6 * PAGE_SIZE)
    _running(kv, "p", 1, arrival=1, rebuildable=False, decodes=4 * PAGE_SIZE)
    return kv


def test_only_a_request_a_drop_can_always_take_off_the_device_borrows():
    kv = _lender_and_borrower(host_pages=8)
    _running(kv, "r", 1, arrival=2, decodes=2 * PAGE_SIZE)
    assert kv.pool.borrowable == 6

    assert kv.admission.room_for("p") == kv.pool.room(), "p, which may have to turn guaranteed, borrows what g lends"
    assert kv.admission.room_for("r") == kv.pool.room() + kv.pool.borrowable, (
        "r, which a drop frees, doesn't borrow what g lends"
    )
    assert kv._cpu_pool.reserve("p", kv.admission.footprint("p"))
    assert kv.admission.room_for("p") == kv.pool.room(), "p borrows what g lends once the host sets its footprint aside"


@pytest.mark.parametrize("batched", [False, True])
def test_a_request_that_turns_guaranteed_asks_for_no_page_its_lender_lent(batched):
    """p1 ran short turning guaranteed and asked for its growth and the 6 pages g lent, 12 pages of a pool of 11. It
    moved itself to the host and never fit again."""
    kv = _manager(max_num_pages=12)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(1)
    _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=6 * PAGE_SIZE)
    _running(kv, "p1", 1, arrival=1, rebuildable=False, decodes=3 * PAGE_SIZE)
    _running(kv, "p2", 1, arrival=2, rebuildable=False, decodes=3 * PAGE_SIZE)
    asks = []
    wait = kv.admission._wait

    def waits(rid, pages):
        wait(rid, pages)
        asks.append((rid, kv.admission._admitted[rid].asks_again, kv.admission.footprint(rid)))
    kv.admission._wait = waits

    _drive(kv, {"g": _Row(1, 6, PAGE_SIZE), "p1": _Row(1, 3, PAGE_SIZE), "p2": _Row(1, 3, PAGE_SIZE)}, batched=batched)

    assert asks and all(again <= footprint for _, again, footprint in asks), f"asked past the footprint: {asks}"


@pytest.mark.parametrize("order", [["g", "q", "p"], ["q", "g", "p"]])
@pytest.mark.parametrize("q_rebuildable", [True, False])
def test_a_borrower_ahead_in_the_step_doesnt_hold_off_a_request_turning_guaranteed(order, q_rebuildable):
    """p back from the host holds every page it grows into, and turns guaranteed once the room is at zero. q, ahead
    of it in the step, borrows a lent page first. Every request finishes, and the step never runs short on p twice
    with nothing moved in between."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(1 if q_rebuildable else 5)
    _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=3 * PAGE_SIZE)
    _running(kv, "q", 1, arrival=1, rebuildable=q_rebuildable, decodes=2 * PAGE_SIZE)
    _running(kv, "p", 1, arrival=2, rebuildable=False, decodes=(4 if q_rebuildable else 3) * PAGE_SIZE)

    pages = {"g": 3, "q": 2, "p": 4 if q_rebuildable else 3}
    _drive(kv, {rid: _Row(1, pages[rid], PAGE_SIZE) for rid in order})


def test_a_follower_replays_the_guarantee_preempt_makes():
    """Rank 0 alone turns p guaranteed in `preempt`. A follower, from the same counts, replays it from the journal."""
    leader, follower = (_pool(growth_room=False) for _ in range(2))
    for kv in (leader, follower):
        kv._cpu_pool = host._HostPool(1)
        _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=3 * PAGE_SIZE)
        _running(kv, "q", 1, arrival=1, decodes=2 * PAGE_SIZE)
        _running(kv, "p", 1, arrival=2, rebuildable=False, decodes=4 * PAGE_SIZE)
    moves = []
    leader.journal = lambda kind, rid, count, victims=(): moves.append((kind, rid, count, list(victims)))
    for _ in range(20):
        outcomes = [_admit(kv, dict.fromkeys(["g", "q", "p"], PAGE_SIZE)) for kv in (leader, follower)]
        assert outcomes[0].ok == outcomes[1].ok
        if outcomes[0].ok:
            continue
        reason = outcomes[0].reason
        moves.clear()
        victims = _preempt(leader, reason.request_id, reason.pages_short, lambda rid: False)
        if (MoveKind.GUARANTEE, "p") in [(kind, rid) for kind, rid, *_ in moves]:
            break
        _preempt(follower, reason.request_id, reason.pages_short, lambda rid: False)
        for kv in (leader, follower):
            _move(kv, victims, reason.request_id, {})
            assert _ready(kv, "p")
    else:
        raise AssertionError("preempt never turned p guaranteed")
    assert [kind for kind, *_ in moves] == [MoveKind.GUARANTEE], f"rank 0 journaled moves the guarantee undoes: {moves}"

    for kind, rid, count, victims in moves:
        follower.replay(kind, rid, count, victims)

    assert "p" in follower.pool.guaranteed
    assert follower.pool.allotments["p"] == leader.pool.allotments["p"]
    assert follower.admission._admitted["p"] == leader.admission._admitted["p"]
    counts = [(kv.pool.unused, kv.pool.borrowable, kv.admission.asks, kv.pool.guaranteed) for kv in (leader, follower)]
    assert counts[0] == counts[1]
    assert all(_admit(kv, dict.fromkeys(["g", "q", "p"], PAGE_SIZE)).ok for kv in (leader, follower)), (
        "p ran short again once guaranteed"
    )


def _state(kv) -> tuple:
    """Every count a rank's next admit, preempt or replay reads, raw, but for the room rank 0 alone keeps."""
    admission = kv.admission
    return (
        {rid: replace(allotment, grown_from=0) for rid, allotment in kv.pool.allotments.items()},
        {rid: replace(admitted, kept=0) for rid, admitted in admission._admitted.items()},
        kv.pool.unused, kv.pool.borrowable, kv.pool.room(), dict(admission.asks),
        set(admission._stalled),
        set(kv.pool.guaranteed), set(admission._hosted), dict(kv._cpu_pool.reserved),
        {rid: (earmark.pages, set(earmark.victims), earmark.granted) for rid, earmark in admission._earmarks.items()},
        {rid for rid, earmark in admission._victims.items() if earmark is not None}, set(kv._dropped),
        {rid: kv.pool.held(rid) for rid in kv._streams}, kv._arena.free_pages(),
    )


def test_a_flip_after_a_teardown_journals_only_the_guarantee():
    """p, first in the step, runs short turning guaranteed. x, finished outside the step, is torn down before preempt,
    as the worker runs held teardowns first (`StepPipeline._handle_admit_failure`), so preempt finds more room than p's
    grant counted. Rank 0 claimed that room and journaled the claim, then turned p guaranteed, which sets the allotment
    the claim grew."""
    leader, follower = _pool(), _pool()
    for kv in (leader, follower):
        kv._cpu_pool = host._HostPool(1)
        _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=3 * PAGE_SIZE)
        _running(kv, "q", 1, arrival=1, decodes=2 * PAGE_SIZE)
        _running(kv, "x", 4, arrival=2, decodes=PAGE_SIZE)
        _running(kv, "p", 1, arrival=3, rebuildable=False, decodes=4 * PAGE_SIZE)
    moves = []
    leader.journal = lambda kind, rid, count=0, victims=(): moves.append((kind, rid, count, list(victims)))
    rows = dict.fromkeys(["p", "g", "q"], PAGE_SIZE)
    outcomes = [_admit(kv, rows) for kv in (leader, follower)]
    assert not outcomes[0].ok and not outcomes[1].ok
    reason = outcomes[0].reason
    assert reason.request_id == "p" and leader.admission._ran_short["p"].flip
    for kv in (leader, follower):
        _remove(kv, "x")
    assert leader.admission.room_for("p") > max(0, leader.admission._ran_short["p"].room), (
        "no room for preempt to claim"
    )

    assert _preempt(leader, "p", reason.pages_short, lambda rid: False) == Victims([], [], [])
    for kind, rid, count, victims in moves:
        follower.replay(kind, rid, count, victims)

    assert "p" in leader.pool.guaranteed
    assert _state(follower) == _state(leader)
    assert all(_admit(kv, rows).ok for kv in (leader, follower)), "p ran short again once guaranteed"
    assert [kind for kind, *_ in moves] == [MoveKind.GUARANTEE], f"rank 0 journaled a claim it then overwrote: {moves}"


@pytest.mark.parametrize("allotted", [True, False], ids=["holding an allotment", "asking for one"])
def test_a_follower_stops_on_a_guarantee_for_a_request_it_already_guarantees(allotted):
    """Rank 0 journals a guarantee only for a request it doesn't guarantee yet, so a follower that already does has
    diverged from it. It raises, as for any move that doesn't fit its counts, rather than apply the move again."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(1)
    if allotted:
        _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=3 * PAGE_SIZE)
    else:
        _request(kv, "g", 1, 0, guaranteed=True, decodes=3 * PAGE_SIZE)
        assert kv.ask("g", NODE, WALK) is not None and "g" in kv.pool.guaranteed
    before = _state(kv)

    with pytest.raises(RuntimeError, match="already guarantees"):
        kv.replay(MoveKind.GUARANTEE, "g", kv.admission.footprint("g"), [])
    assert _state(kv) == before


class _Refuses(StubResource):
    """A resource after the KV pool that asks for the requests in ``refuse`` and refuses each one's next reservation,
    and every reservation of those in ``hold``, so admission gives back what the KV pool reserved."""

    def __init__(self):
        self.refuse: set[str] = set()
        self.hold: set[str] = set()

    def ask(self, rid, node_name, graph_walk):
        return ASKS if rid in self.refuse or rid in self.hold else None

    def reserve(self, rid, node_name, graph_walk, published):
        if rid in self.refuse or rid in self.hold:
            self.refuse.discard(rid)
            return 0
        return None


def test_a_reservation_given_back_after_a_wait_for_no_page_keeps_the_allotment():
    """p waits holding its allotment for 0 pages, as `preempt` has a request wait that can't turn guaranteed until
    borrowers give back the room. Its reservation grows the allotment by nothing, and another resource refuses it."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(8)
    refuses = _Refuses()
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "zz": refuses}, node_resources={NODE: ["kv", "zz"]}))
    _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=6 * PAGE_SIZE)
    _running(kv, "p", 1, arrival=1, rebuildable=False, decodes=4 * PAGE_SIZE)
    allotment = kv.pool.allotments["p"]
    before = (allotment.pages, allotment.remaining, kv.pool.unused, kv.pool.borrowable)
    with kv._lock:
        kv.admission._wait("p", 0)
    refuses.refuse.add("p")
    _runner(kv).readmit("p", NODE)

    assert not _ready(kv, "p")
    assert kv.pool.allotments.get("p") is allotment, (
        "giving back a reservation of no page gave back p's whole allotment"
    )
    assert kv.admission.asks["p"] == 0 and "p" in kv.admission._stalled, "p no longer waits for the room borrowers took"
    assert _ready(kv, "p")
    assert (allotment.pages, allotment.remaining, kv.pool.unused, kv.pool.borrowable) == before


@pytest.mark.parametrize("drop", [False, True], ids=["alone", "a drop between"])
@pytest.mark.parametrize("to_host", [False, True], ids=["queued", "moved to the host"])
def test_a_follower_replays_a_wait_for_no_page_and_no_reservation_given_back(monkeypatch, to_host, drop):
    """Rank 0's preempt has p, whose grant ran short turning guaranteed while borrowers hold the room that takes, claim
    the room the grant counted and wait for 0 pages, or move itself to the host when the host takes it whole. Another
    resource refuses p's next reservation: one of no page for p waiting holding its allotment, which p keeps, or p's
    return from the host. The one after admits p. With ``drop``, rank 0 drops v for r's shortage in between. A
    follower replays every move, and its counts are rank 0's after each replay. p's short grant is set by hand to one
    `_alloc` doesn't record here (it would send preempt to choose victims), to force the flip site's claim before a
    0-page wait, which is defensive and no natural run reached, and the reservation of no page after it, which no
    sweep reached."""
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=2, head_dim=8, max_seq_len=4096, max_num_pages=12,
                        page_size=PAGE_SIZE)
    ranks = [_pool_rank(monkeypatch, rank, cfg, growth_room=False) for rank in (0, 1)]
    (leader, lead), (follower, follow) = ranks
    refuses = _Refuses()
    for kv, engine in ranks:
        kv._cpu_pool = host._HostPool(1)
        engine._runner = StepRunner(
            {"kv": kv, "zz": refuses if kv is leader else _Refuses()}, node_resources={NODE: ["kv", "zz"]},
        )

    def ready(rid: str) -> bool:
        """Rank 0's readiness check, as the worker makes it: admission, then a reload for a request on the host."""
        lead.admit_waiting(lambda other, node: None)
        return lead.check_ready(NODE, rid, SimpleNamespace(graph_walk="decode", resource_publish_info=None)).ready

    def replay() -> list[tuple]:
        delta = lead.take_resident_delta()
        moves = list(zip(delta.kinds, delta.rids, delta.counts, strict=True))
        assert follow.apply_resident_delta(delta, _rebuilds_none)
        assert _state(follower) == _state(leader), f"the follower's counts left rank 0's on {moves}"
        assert not follower.admission._kept, "only rank 0 admits, so only it keeps room"
        return moves

    rows = {"g": 1, "p": 1, "r": 1, "v": 3}
    for arrival, (rid, pages) in enumerate(rows.items()):
        _ingest((leader, follower), rid, pages, arrival, rebuildable=rid != "p", guaranteed=rid == "g")
        assert _admits(leader, rid)
    replay()
    for rid, pages in rows.items():
        assert _step(leader, rid, pages * PAGE_SIZE).ok and _step(follower, rid, pages * PAGE_SIZE).ok
    room = leader.admission.room_for("p")
    assert room > 0 and leader.pool.borrowable, "nothing for p to claim, or nothing lent"

    # a step of p's own in flight on another node keeps it off the host
    leader._streams["p"]["main"].step_in_flight = not to_host
    leader.admission._ran_short["p"] = ShortGrant(room - 1, room, flip=True)
    newer, older = lead._runner.newer_than("p"), lead._runner.older_than("p")
    victims = leader.admission.preempt("p", 1, newer, older, lambda rid: False)
    leader._streams["p"]["main"].step_in_flight = False
    refuses.refuse.add("p")
    if to_host:
        assert victims == Victims(["p"], [], [])
        lead.offload_request(NODE, "p")
    else:
        assert victims == Victims([], [], [], queued=True)
        lead.readmit_request(NODE, "p")
    moves = replay()
    assert moves[:2] == [(MoveKind.ALLOT, "p", room), (MoveKind.WAIT, "p", 0)]
    # the move to the host gives back the allotment p waited holding, and p asks to return
    assert ((MoveKind.OFFLOAD, "p", 0) in moves) == to_host and ("p" in leader.pool.allotments) != to_host

    if drop:
        victims = leader.admission.preempt("r", 1, lead._runner.newer_than("r"), lead._runner.older_than("r"),
                                 lambda rid: rid == "v")
        assert victims.to_drop == ["v"]
        # v's return waits on the other resource, or it borrows the room p waits for
        refuses.hold.add("v")
        lead.drop_request(NODE, "v", leader._laid_out_tokens("v"))
        assert {(kind, rid) for kind, rid, _ in replay()} >= {(MoveKind.EARMARK, "r"), (MoveKind.DROP, "v")}

    held = None if to_host else replace(leader.pool.allotments["p"])
    assert not ready("p")
    assert not any(kind == MoveKind.RESERVE for kind, *_ in replay()), "a reservation rank 0 gave back went out"
    if not to_host:
        allotment = leader.pool.allotments.get("p")
        assert allotment is not None, "giving back a reservation of no page gave back p's allotment"
        assert (allotment.pages, allotment.remaining, leader.admission.asks["p"]) == (held.pages, held.remaining, 0)

    assert ready("p")
    replay()


# configs from CPU sweeps that stalled in at least one mode while a request that may turn guaranteed borrowed lent
# pages, (pool, host, rows) with rows
# (rid, prompt pages, decode pages, guaranteed, rebuildable, arrival pass)
_TABLE = [
    (11, 1, [("g", 1, 6, True, False, 0), ("p1", 1, 3, False, False, 0), ("p2", 1, 3, False, False, 0)]),
    (11, 1, [("p", 1, 5, False, False, 0), ("g", 1, 6, True, False, 1), ("g2", 1, 2, True, False, 3)]),
    (9, 1, [("g", 1, 7, True, False, 0), ("p", 1, 3, False, False, 0)]),
    (10, 3, [("p0", 1, 1, False, False, 4), ("p1", 1, 4, False, False, 4), ("p2", 3, 2, False, False, 1),
             ("g3", 3, 3, True, False, 1)]),
    (8, 2, [("p0", 1, 3, False, False, 3), ("g1", 2, 2, True, False, 1), ("p2", 2, 2, False, False, 2),
            ("g3", 2, 4, True, False, 2), ("g4", 2, 3, True, False, 0), ("g5", 2, 4, True, False, 4)]),
    (11, 1, [("p0", 2, 1, False, False, 3), ("p1", 1, 5, False, False, 1), ("p2", 3, 4, False, False, 3),
             ("p3", 2, 7, False, False, 0), ("p4", 3, 2, False, False, 0), ("p5", 1, 2, False, False, 4)]),
]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("pool,host_pages,rows", _TABLE)
def test_requests_arriving_over_passes_all_finish(pool, host_pages, rows, batched):
    kv = _manager(max_num_pages=pool + 1)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(host_pages)

    _drive(kv, {}, [(at, rid, prompt, decodes, g, rb) for rid, prompt, decodes, g, rb, at in rows], batched)


# Four-row reproducer for #1584, in _drive arrival order. r2 passes g1 using pages g0 lends. Once g1
# takes its own pages back, r2 returns ahead of g6, a newer prompt.
_PASSER_ARRIVALS = [
    (0, "g0", 1, 10, True, False),
    (1, "g1", 2, 5, True, False),
    (1, "r2", 3, 8, False, True),
    (2, "g6", 4, 8, True, False),
]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("pool,host_pages,decode", [
    pytest.param(14, 1, 8, id="5034-pool14-host1"),
    pytest.param(13, 6, 4, id="170-pool13-host6"),
    pytest.param(13, 0, 4, id="170-pool13-empty-host"),
    pytest.param(13, None, 4, id="170-pool13-no-host"),
])
def test_a_returning_passer_and_a_newer_prompt_both_finish(pool, host_pages, decode, batched):
    kv = _manager(max_num_pages=pool + 1)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = None if host_pages is None else host._HostPool(host_pages)
    returned = []

    def observe(n, rows, ready):
        # its first reservation passed g1, and covered its growth
        if "r2" in ready and not kv.admission._admitted["r2"].passed:
            returned.append(n)

    _drive(kv, {}, _PASSER_ARRIVALS, batched, decode=decode, on_ready=observe)

    assert returned, "r2 never returned past g1, so this checks nothing"
    assert kv.pool.room() == pool and not kv.pool.allotments and not kv.admission.asks
    kv.assert_pages_conserved()


@pytest.mark.parametrize("batched", [False, True])
def test_g6_finishes_while_younger_rebuildable_passers_keep_arriving(batched):
    kv = _manager(max_num_pages=15)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(1)
    arrivals = _PASSER_ARRIVALS + [(n, f"y{n}", 1, 1, False, True) for n in range(3, 101)]
    passed = set()
    finished = None

    def observe(n, rows, ready):
        nonlocal finished
        if "g6" in kv.admission.asks:
            passed.update(rid for rid in ready if rid.startswith("y") and kv.admission._admitted[rid].passed)
        if n > 2 and "g6" not in rows and finished is None:
            finished = n - 1

    _drive(kv, {}, arrivals, batched, decode=8, on_ready=observe)

    assert len(passed) >= 2, "no sustained passing while g6 waited"
    assert finished is not None and finished < arrivals[-1][0], "g6 needed the younger arrivals to stop"
    kv.assert_pages_conserved()


@pytest.mark.parametrize("batched", [
    False,
    pytest.param(True, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "open liveness gap, unreachable while no RebuildPolicy sets pad_ids: a borrower that loses its drops "
        "(`KVManager.refuse_drops`, world size 1) holding lent pages it can't turn guaranteed past waits on room "
        "only its lenders could give back"
    ))),
])
def test_a_borrower_refused_its_drops_holding_lent_pages(batched):
    """b1 holds 4 lent pages when it loses its drops, with no host."""
    kv = _manager(max_num_pages=26)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(0)
    rows = [(0, "b1", 3, 5, False, True), (0, "g3", 3, 6, False, False), (0, "g5", 3, 7, False, False),
            (5, "r0", 1, 2, False, True)]

    _drive(kv, {}, rows, batched, decode=PAGE_SIZE // 2, refuse=[(9, "b1")])


def _held_elsewhere(kv) -> _Refuses:
    """Another resource of ``kv``'s node refuses h. A request on ``solo`` asks only the KV cache."""
    refuses = _Refuses()
    refuses.hold.add("h")
    # h is passed only while nothing it waits for has changed
    refuses.grew_since = lambda mark: not refuses.hold
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "zz": refuses}, node_resources={NODE: ["kv", "zz"], "solo": ["kv"]}))
    return refuses


def test_a_guaranteed_request_leaves_the_pages_kept_for_one_another_resource_refuses():
    """g counted the pages v could give back as room, and took the free ones, which were kept for h."""
    kv = _pool(growth_room=False)
    refuses = _held_elsewhere(kv)
    _running(kv, "v", 4, arrival=0)
    _request(kv, "h", 4, arrival=1)
    _request(kv, "g", 4, arrival=2, guaranteed=True, decodes=PAGE_SIZE)
    assert not _ready(kv, "h")

    assert _runner(kv).admit_retrieve("g", "solo", WALK).queued, "g took pages kept for h"
    refuses.hold.clear()
    assert _ready(kv, "h")


@pytest.mark.parametrize("guaranteed", [False, True], ids=["moves would cover it", "no move covers it"])
def test_a_request_that_would_turn_guaranteed_to_pass_leaves_the_pages_kept_for_an_older_one(guaranteed):
    """p can move only to the host, which is full, so it has to reserve every page of its footprint, and not only the 2
    its hit on s's pages leaves. It counted what moving s could free as room, and took the free pages kept for h."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(1)
    refuses = _held_elsewhere(kv)
    shared = list(range(3 * PAGE_SIZE))
    # a guaranteed s reserves a page for its reply too
    _running(kv, "v", 1 if guaranteed else 2, arrival=0)
    _running(kv, "s", 3, arrival=1, keyed=shared, guaranteed=guaranteed, decodes=1)
    _request(kv, "h", 3, arrival=2)
    _request(kv, "p", 4, arrival=3, keyed=shared + list(range(100, 100 + PAGE_SIZE)), rebuildable=False, decodes=1)
    assert not _ready(kv, "h")

    assert _runner(kv).admit_retrieve("p", "solo", WALK).queued, "p took pages kept for h"

    assert "p" not in kv.pool.guaranteed, "p turned guaranteed though it isn't its turn yet"
    refuses.hold.clear()
    assert _ready(kv, "h")


def test_a_request_refused_as_it_turned_guaranteed_to_pass_is_tried_again_once_it_fits_so():
    """p, which has to turn guaranteed, was refused the pages kept for h. Once h starts in them, what moves could free
    is room for p. The room p asked in before it turned doesn't change with that, so p waited behind q."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(1)
    refuses = _held_elsewhere(kv)
    shared = list(range(3 * PAGE_SIZE))
    _running(kv, "v", 2, arrival=0)
    _running(kv, "s", 3, arrival=1, keyed=shared, decodes=1)
    _request(kv, "h", 3, arrival=2)
    _request(kv, "q", 8, arrival=3)
    _request(kv, "p", 4, arrival=4, keyed=shared + list(range(100, 100 + PAGE_SIZE)), rebuildable=False, decodes=1)
    assert not _ready(kv, "h") and not _ready(kv, "q")
    assert _runner(kv).admit_retrieve("p", "solo", WALK).queued

    refuses.hold.clear()

    assert _runner(kv).admit_waiting(lambda rid, node: None) == [(NODE, "h")]
    assert _runner(kv).admit_waiting(lambda rid, node: None) == [("solo", "p")]


def test_a_guaranteed_request_leaves_the_pages_kept_for_an_older_one_that_returns():
    """a waits to return from its drop, and the pages v frees are kept for it. g is first in the queue and counted what
    moving x could free as room, and took one of them."""
    kv = _pool(growth_room=False)
    _running(kv, "x", 4, arrival=0)
    _running(kv, "a", 4, arrival=1)
    _running(kv, "v", 2, arrival=2)
    _drop(kv, "a")
    assert _step(kv, "x", 3 * PAGE_SIZE).ok
    assert not _ready(kv, "a")
    _remove(kv, "v")
    assert kv.admission._kept == {"a": 2} and kv.pool.room() == 3
    _request(kv, "g", 1, arrival=3, guaranteed=True, decodes=1)

    assert not _ready(kv, "g"), "g took a page kept for a"
    _remove(kv, "x")
    assert _ready(kv, "a") and _ready(kv, "g")


def test_the_pages_kept_for_a_request_the_host_has_no_room_for_cover_what_it_grows_into():
    """h can move only to the host, which is full, so it reserves its footprint of 6 pages and not its prompt of 2."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(1)
    refuses = _held_elsewhere(kv)
    _request(kv, "h", 2, arrival=0, rebuildable=False, decodes=4 * PAGE_SIZE)
    _request(kv, "p", 5, arrival=1, decodes=1)
    assert not _ready(kv, "h")

    assert _runner(kv).admit_retrieve("p", "solo", WALK).queued, "p took pages h needs"
    assert "h" not in kv.pool.guaranteed, "h turned guaranteed though it can't start yet"
    refuses.hold.clear()
    assert _ready(kv, "h") and "h" in kv.pool.guaranteed
