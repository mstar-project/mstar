"""A request whose grant runs short moves newer requests off the device and takes the pages they free.

A new prompt waits in the runner's queue for room, since a pool admits only its oldest waiting request.
A request that grows past what it was allotted can't wait that way: every request beside it
may be growing too, and nothing would ever finish. The newest requests go to the host when the host holds
them whole, and are otherwise dropped if they can be rebuilt from their token ids. A request on the host or dropped
waits outside the queue and is tried ahead of it, oldest first, and returns once its history and one more page fit.
While it is the oldest request, no newer prompt starts before it. So the oldest request always gets its page and
finishes.
"""

from __future__ import annotations

import sys
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, ".")

import pytest
import test_kv_host_index as host
from test_kv_admission import _RUNNERS, _Picky, _remove, _runner
from test_kv_prefix_layout_lease import IMAGE, IMAGE_WALK, RID, TAIL, TEXT, TEXT_WALK
from test_kv_prefix_layout_lease import _Node as _LayoutNode
from test_kv_prefix_lease import NODE, PAGE_SIZE, WALK, _ctx, _keys, _manager, _StubTransfer
from test_kv_prefix_lease import _grow as _grow_kv
from test_kv_prefix_lease import _window_manager as _cached_window_manager
from test_kv_prefix_lease import _write as _cache
from test_kv_release import _window_manager
from test_kv_row_passes import backend  # noqa: F401, the Rust and the Python page arena
from test_runner_admission import _StubPool

from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.engine import Engine
from mstar.engine.resources import Residency
from mstar.engine.resources.base import CachedPrefix, Rebuild
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.admission import Victims
from mstar.engine.resources.kv.cache import GroupPages
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.pool import Allotment, Pool
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.step import AdmitOutcome, Segment
from mstar.engine.state.adapters import StateSetup
from mstar.model.submodule_base import ARNodeInputs


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _pool(max_num_pages: int = 11, growth_room: bool = True):
    """A pool where requests can hold every page but the sink page, 10 by default, on a worker that runs the decode
    loop. Without ``growth_room``, admission leaves running requests no page, for a test about something else that
    counts on every one."""
    kv = _manager(max_num_pages=max_num_pages)
    kv.admission.local_loops = {"decode"}
    if not growth_room:
        kv.admission._growth_room = lambda: 0
    return kv


def _request(
    kv, rid: str, pages: int, arrival: int | None, keyed: list[int] | None = None, guaranteed=False, rebuildable=True,
    decodes: int = 4 * PAGE_SIZE,
) -> None:
    """``rid``'s prompt fills ``pages`` pages, and it decodes one token per iteration, up to ``decodes`` tokens."""
    tokens = pages * PAGE_SIZE
    layout = StreamLayout(
        spans=(PrefixSpan(tokens, tokens, WALK),), growth=(("decode", 1),), keyed_spans=int(bool(keyed)),
    )
    _runner(kv).ingest_request(rid, {"kv": KVReqConfig(
        prefix_keys={"main": _keys(keyed)} if keyed else None, kv_layout={"main": layout},
        loop_caps={"decode": decodes}, unpausable=guaranteed, rebuildable=rebuildable,
    )}, arrival)


def _admitted(kv, rid: str) -> bool:
    """Whether the runner has admitted ``rid``, once it takes whatever has since been admitted."""
    runner = _runner(kv)
    runner.admit_waiting(lambda other, node: None)
    return runner.admit_request(rid, NODE, WALK) is None


def _ready(kv, rid: str) -> bool:
    """A readiness check as the engine makes it: admission, a reload for a request on the host, then retrieve."""
    if not _admitted(kv, rid):
        return False
    if kv.is_offloaded(rid) and not (kv.can_reload(rid) and kv.reload(rid)):
        return False
    return _runner(kv).admit_retrieve(rid, NODE, WALK, None).ready


def _drop(kv, rid: str) -> int:
    freed = kv.drop(rid, kv._laid_out_tokens(rid))
    _runner(kv).readmit(rid, NODE)
    return freed


def _offload(kv, rid: str) -> int:
    freed = kv.offload(rid)
    _runner(kv).readmit(rid, NODE)
    return freed


def _preempt(kv, rid: str, pages_short: int, droppable) -> Victims | None:
    """`KVAdmission.preempt` over the runner's arrival order, as the worker calls it."""
    return kv.admission.preempt(rid, pages_short, _runner(kv).newer_than(rid), _runner(kv).older_than(rid), droppable)


def _queue(kv) -> list[str]:
    return _runner(kv)._admission._queues["kv"]


def _returns(kv) -> list[str]:
    return list(_runner(kv)._admission._returns)


def _step(kv, rid: str, tokens: int, label: str = "main", walk: str = WALK) -> AdmitOutcome:
    """One step of ``tokens`` for ``rid``, committed when it is admitted."""
    step, ctx = KVStep(segments=(Segment(rid, label, tokens),)), replace(_ctx(rid), graph_walk=walk)
    outcome = kv.admit(step, ctx)
    if outcome.ok:
        kv.plan(step, ctx)
        kv.commit(step, ctx)
    else:
        kv.rollback_admit(step, ctx)
    return outcome


def _running(kv, rid: str, pages: int, arrival: int, **kwargs) -> None:
    """Admit ``rid`` and prefill its prompt of ``pages`` pages, ending on a full page. `_growth_room` is stubbed to 0
    for its admission, so that a test's requests can fill the pool."""
    _request(kv, rid, pages, arrival, **kwargs)
    with patch.object(kv.admission, "_growth_room", lambda: 0):
        assert _ready(kv, rid)
    assert _step(kv, rid, pages * PAGE_SIZE).ok


def test_a_dropped_request_returns_ahead_of_the_queue():
    kv = _pool()
    _running(kv, "x", 8, arrival=0)
    for rid, pages, arrival in (("c", 5, 3), ("a", 3, 1), ("b", 3, 2)):
        _request(kv, rid, pages, arrival)
        assert not _ready(kv, rid)
    assert _queue(kv) == ["a", "b", "c"], "the queue kept the order of the readiness checks"

    _remove(kv, "x")
    assert _ready(kv, "a") and _ready(kv, "b") and not _ready(kv, "c")
    assert _step(kv, "a", 3 * PAGE_SIZE).ok and _step(kv, "b", 2 * PAGE_SIZE).ok
    kv.drop("b", 2 * PAGE_SIZE)
    assert "b" not in kv.pool.allotments and kv.pool.unused == 0, "the drop kept part of b's allotment"
    _runner(kv).readmit("b", NODE)

    assert not _ready(kv, "c") and "b" in kv.pool.allotments, (
        "c took the room the request dropped ahead of it returns into"
    )


def test_a_request_on_the_host_holds_up_no_newer_prompt():
    """A request on the host returns with its history and a page, which can take long to fit. Waiting at its
    arrival, it held back every newer prompt, though they fit."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).to_host == ["v"]
    _offload(kv, "v")
    _request(kv, "c", 1, arrival=3)

    assert _ready(kv, "c") and not _admitted(kv, "v"), "c waited behind v, which can't return yet"


@pytest.mark.parametrize("moved", ["dropped", "to the host"])
def test_a_request_that_moved_holds_back_newer_prompts_once_it_is_the_oldest(moved):
    """v returns with its whole history and a page. Waiting outside the queue for that, it was passed by every newer
    prompt that fit, and a steady stream of small ones kept it waiting until it timed out. Newer prompts pass it only
    while an older request runs."""
    kv = _pool()
    if moved == "to the host":
        kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v", 6, arrival=2)
    victims = _preempt(kv, "r", _step(kv, "r", 2 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True)
    if moved == "dropped":
        assert victims.to_drop == ["v"]
        _drop(kv, "v")
    else:
        assert victims.to_host == ["v"]
        _offload(kv, "v")
    assert _step(kv, "r", 2 * PAGE_SIZE).ok
    _running(kv, "c1", 4, arrival=3)
    _remove(kv, "r")
    _request(kv, "c2", 1, arrival=4)

    assert not _ready(kv, "c2"), "c2 passed v, the oldest request, which waits to return"
    _remove(kv, "c1")
    assert _admitted(kv, "v") and _ready(kv, "c2")


def test_small_prompts_pass_a_dropped_request_with_pages_free_while_an_older_request_runs():
    """A dropped request waited in the queue at its arrival, so six 1-page prompts waited behind v with 6 pages free.
    It holds newer prompts back only once it is the oldest."""
    kv = _pool(growth_room=False)
    _running(kv, "r", 2, arrival=1)
    _running(kv, "v", 7, arrival=2)
    assert _preempt(kv, "r", _step(kv, "r", 2 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True).to_drop == [
        "v"
    ]
    _drop(kv, "v")
    assert _step(kv, "r", 2 * PAGE_SIZE).ok

    started = []
    for arrival in range(3, 9):
        _request(kv, f"c{arrival}", 1, arrival)
        if _ready(kv, f"c{arrival}"):
            started.append(arrival)

    assert len(started) == 6, "the 1-page prompts waited behind v with pages free"


def test_the_engine_orders_requests_by_the_arrival_their_request_info_carries():
    kv = _pool()
    engine = Engine.__new__(Engine)
    engine._runner, engine._submodules, engine._state_setup = _runner(kv), {}, StateSetup()
    # a's second partition sends it again
    for rid, arrival in (("v", 2), ("r", 0), ("a", 1), ("x", None), ("a", 1)):
        info = CurrentForwardPassInfo(rid, WALK, 0, 0, 1, arrival=arrival)
        Engine.add_request(engine, rid, {"kv": KVReqConfig()}, info)

    assert engine.newer_than("x") is None, "a request the conductor gave no number was offered victims"
    assert engine.newer_than("r") == ["v", "a"], "the requests after r aren't listed newest first"


def _short(kv, rid: str) -> int:
    """Step ``rid``'s next token, which needs a page past its allotment, and return how many pages ``rid`` is short."""
    outcome = _step(kv, rid, 1)
    assert not outcome.ok
    return outcome.reason.pages_short


def test_a_newer_victim_waits_until_the_older_request_has_its_page():
    kv = _pool()
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v", 5, arrival=2)
    assert _step(kv, "r", 2 * PAGE_SIZE).ok, "r grows past its allotment into the room"

    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")

    assert kv.pool.allotments["r"].remaining == 1, "the page v freed isn't reserved for r"
    assert _step(kv, "r", 1).ok, "the older request didn't get the page its victim freed"
    assert not _admitted(kv, "v"), "v came back into the room r needs to grow"
    _remove(kv, "r")
    # its history is the prompt's 5 pages and the sample its next step writes
    assert _admitted(kv, "v") and kv.pool.allotments["v"].pages == 7, "v didn't reserve its history and a page"


def test_each_victim_sets_aside_what_it_frees_before_the_next_one_moves():
    kv = _pool()
    # two pages stay free, so the room v2's drop frees would hold v2's return
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v1", 3, arrival=2)
    _running(kv, "v2", 2, arrival=3)
    short = _step(kv, "r", 6 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: True).to_drop == ["v2", "v1"]

    _drop(kv, "v2")
    _admitted(kv, "v2")
    _drop(kv, "v1")

    assert kv.pool.room() >= 0, (
        f"the pool promises {kv.pool.unused} pages, {-kv.pool.room()} more than free and evictable"
    )


def test_a_dropped_request_with_an_image_returns_with_pages_for_the_image_too():
    kv = _pool()
    image = PrefixSpan(3 * PAGE_SIZE, 4, WALK, kind="digest", opens_step=False)
    text = (PrefixSpan(PAGE_SIZE - 1, PAGE_SIZE - 1, WALK), PrefixSpan(1, 1, WALK, opens_step=False))
    layout, caps = StreamLayout(spans=(text[0], image, text[1]), growth=(("decode", 1),)), {"decode": 4 * PAGE_SIZE}
    _runner(kv).ingest_request("v", {"kv": KVReqConfig(kv_layout={"main": layout}, loop_caps=caps)}, arrival=1)
    assert _ready(kv, "v") and _step(kv, "v", 4 * PAGE_SIZE).ok
    _drop(kv, "v")

    # its rebuild writes the image's rows too: the 4 pages its KV held, a page for its next sample and one more
    assert _admitted(kv, "v") and kv.pool.allotments["v"].pages == 6, "the rebuild would run out of pages in the image"


@pytest.mark.parametrize("flight", ["step_in_flight", "read_pending"])
def test_a_request_with_a_step_or_read_in_flight_isnt_chosen(flight):
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    setattr(kv._streams["v"]["main"], flight, True)

    victims = _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False)

    assert "v" not in victims.to_host + victims.to_drop, f"v was chosen with its {flight}, so its move would be refused"


def test_a_dropped_request_admitted_again_isnt_chosen_before_its_rebuild_lands():
    """A dropped request admitted again holds an allotment and no page until its rebuild writes. Asked to give the
    allotment back, it would leave its rebuild row running on none, and the worker would keep offering that row."""
    kv = _pool()
    _running(kv, "o", 4, arrival=0)
    _running(kv, "r", 2, arrival=1)
    _running(kv, "v", 2, arrival=2)
    assert _step(kv, "r", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    assert _step(kv, "r", 1).ok
    _remove(kv, "o")
    assert _admitted(kv, "v")
    short = _step(kv, "r", 4 * PAGE_SIZE).reason.pages_short

    victims = _preempt(kv, "r", short, droppable=lambda rid: True)

    assert "v" not in victims.to_ask, "v gave back the allotment its rebuild runs on"
    assert victims.waits and not victims.to_drop, "r dropped its history for room that only newer requests take"


def test_a_request_holding_a_served_walk_in_its_lease_isnt_chosen():
    """A walk the cache serves whole never admits, so its KV lives only in the stream's lease. A newer request with
    that lease and no page, asked to give back its allotment, would release the lease, and once eviction took those
    pages its next walks would write from slot 0."""
    node = _LayoutNode()
    kv = node.kv
    _request(kv, "o", 1, arrival=0)
    assert _ready(kv, "o") and _ready(kv, RID)
    answers = [node.walk(TEXT_WALK, len(TEXT))]
    node.runner.remove_request("seed")

    kv.admission.preempt("o", 1, [RID], [], droppable=lambda rid: False)
    # the older request's growth evicts the pages only the index holds
    kv.evict(len(kv._index.evictable()))
    answers += [node.walk(IMAGE_WALK, IMAGE), node.walk(TEXT_WALK, len(TAIL))]

    assert answers == [len(TEXT), IMAGE, 4 * PAGE_SIZE - len(TEXT) - IMAGE], "a move released the served walk's KV"


def test_a_request_whose_probe_holds_a_lease_isnt_chosen():
    """A probe moves the position counter as it takes its lease, before its walk's step admits. A newer request whose
    step was refused in between gave the lease back and came back to a smaller hit, and its walk wrote from where the
    first probe had moved the counter, which never moves back."""
    node = _LayoutNode()
    kv = node.kv
    _request(kv, "o", 1, arrival=0)
    assert _ready(kv, "o") and _ready(kv, RID)
    node.probe(TEXT_WALK, len(TEXT))
    node.runner.remove_request("seed")

    kv.admission.preempt("o", 1, [RID], [], droppable=lambda rid: False)
    kv.evict(len(kv._index.evictable()))
    node.walk(TEXT_WALK, len(TEXT))

    assert node.rope.position(RID, "main") == len(TEXT), "the walk wrote past where its probe had moved the counter"


def test_a_victim_whose_move_fails_comes_off_the_earmark():
    kv = _pool()
    kv._cpu_pool = host._HostPool(4)
    _running(kv, "x", 2, arrival=0)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 3, arrival=2)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).to_host == ["v"]
    # an offload no victim chose fills the host before v moves
    assert kv.offload("x") == 2

    assert _offload(kv, "v") == 0
    assert "r" not in kv.admission._earmarks and not kv.admission._victims, (
        "v's failed move left r's earmark open, so r can't choose again"
    )


@pytest.mark.parametrize("moves", ["is dropped", "moves to the host"])
def test_a_passer_moved_for_an_older_request_keeps_for_the_head_what_the_earmark_leaves(moves):
    kv = _pool()
    if moves == "moves to the host":
        kv._cpu_pool = host._HostPool(64)
    _running(kv, "x", 4, arrival=0)
    _request(kv, "head", 7, arrival=1)
    assert not _ready(kv, "head")
    _request(kv, "p", 1, arrival=2)
    assert _ready(kv, "p") and _step(kv, "p", PAGE_SIZE).ok
    short = _step(kv, "x", 2 * PAGE_SIZE).reason.pages_short
    victims = _preempt(kv, "x", short, droppable=lambda rid: True)
    assert victims.to_drop + victims.to_host == ["p"]
    (_drop if moves == "is dropped" else _offload)(kv, "p")
    _request(kv, "q", 1, arrival=3)

    assert not _ready(kv, "p"), "p, which passed the head, returned into the pages kept for it"
    assert not _ready(kv, "q"), "a request behind the head took what the passer's move freed past x's shortage"
    assert _step(kv, "x", 2 * PAGE_SIZE).ok, "x didn't get the page its victim freed"
    _remove(kv, "x")
    assert _ready(kv, "head"), "the head waits though the room, the pages kept for it included, covers it"


def test_a_request_dropped_before_its_victim_lands_returns_with_what_its_drop_recorded():
    """b runs short and moves v, then o runs short and moves b before v lands. b returns with its history, not with the
    shortage it ran short by."""
    kv = _pool(growth_room=False)
    _running(kv, "o", 2, arrival=0)
    _running(kv, "b", 3, arrival=1)
    _running(kv, "v", 4, arrival=2)
    assert _preempt(kv, "b", _step(kv, "b", 3 * PAGE_SIZE).reason.pages_short, lambda rid: True).to_drop == ["v"]
    short = _step(kv, "o", 3 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "o", short, droppable=lambda rid: rid == "b").to_drop == ["b"]

    _drop(kv, "b")
    returns = kv.admission.asks["b"]
    _drop(kv, "v")

    assert _admitted(kv, "b") and kv.pool.allotments["b"].pages == returns, (
        "v's move let b back with the shortage it ran short by, not what it returns with"
    )


@pytest.mark.parametrize("then", ["waits", "waits, then is dropped"])
def test_a_request_with_nothing_newer_to_move_waits_for_room(then):
    """A request that ran short with nothing newer to move dropped itself. Nothing older waited for the room, so it
    went to newer prompts, or back to the request itself, which ran short again."""
    kv = _pool()
    _running(kv, "older", 5, arrival=0)
    _running(kv, "r", 5, arrival=1)

    victims = _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True)

    assert victims == Victims([], [], [], waits=1, queued=True), "r moved itself"
    _runner(kv).readmit("r", NODE)
    assert _returns(kv) == ["r"] and not _admitted(kv, "r"), "r didn't wait for its shortage"
    if then == "waits, then is dropped":
        _drop(kv, "r")
        returns = kv.admission.asks["r"]
        assert kv.admission._need("r", NODE, WALK, None) == returns, "r's wait for its shortage outlived its drop"
        _remove(kv, "older")
        assert _admitted(kv, "r"), "r didn't return once its history and a page fit"
    elif then == "waits":
        _remove(kv, "older")
        assert _admitted(kv, "r") and _step(kv, "r", 1).ok, "r kept waiting after the room grew"


def test_a_request_with_nothing_newer_to_move_waits_on_the_host_when_it_fits_there():
    """Waiting holding its pages, r kept them from the requests beside it. On the host it frees them, as main's
    offload-and-hold does, and it never drops itself."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "older", 5, arrival=0)
    _running(kv, "r", 5, arrival=1)

    victims = _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True)

    assert victims == Victims(["r"], [], []), "r didn't move itself to the host"
    assert _offload(kv, "r") == 5 and _returns(kv) == ["r"] and "r" not in kv.pool.allotments
    _remove(kv, "older")
    assert _ready(kv, "r") and _step(kv, "r", 1).ok, "r didn't return once its history and a page fit"


def test_a_request_the_host_cant_take_whole_waits_holding_its_pages():
    kv = _pool()
    kv._cpu_pool = host._HostPool(4)
    _running(kv, "older", 5, arrival=0)
    _running(kv, "r", 5, arrival=1)

    victims = _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True)

    assert victims == Victims([], [], [], waits=1, queued=True), "r moved to a host that can't hold it"


def test_a_request_back_from_the_host_runs_the_grant_it_moved_for():
    """r's grant needs two pages past its allotment, and one is free. Returning with its history and one page, r went
    to the host and straight back on every pass, and its grant ran short again each time. It returns only once its
    history and both pages fit."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "a", 4, arrival=0)
    _running(kv, "r", 5, arrival=1)
    short = _step(kv, "r", PAGE_SIZE + 1).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).to_host == ["r"]
    _offload(kv, "r")

    assert not _admitted(kv, "r"), "r came straight back into the room it freed, short of its grant"
    _remove(kv, "a")
    assert _ready(kv, "r") and _step(kv, "r", PAGE_SIZE + 1).ok, "r came back without the pages its grant needed"


@pytest.mark.usefixtures("backend")
def test_a_request_back_from_the_host_with_a_shared_prefix_runs_the_grant_it_moved_for():
    """r reads 3 of its 5 pages from a's prefix and needs two pages past its allotment, with one free. Its return
    counted the pages r holds without those 3, but its reload counts them, so r came back a page short and went to
    the host again."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(64)
    shared = list(range(3 * PAGE_SIZE))
    _running(kv, "b", 3, arrival=0)
    _request(kv, "a", 4, arrival=1, keyed=shared + list(range(100, 100 + PAGE_SIZE)))
    assert _ready(kv, "a") and _step(kv, "a", 4 * PAGE_SIZE).ok
    _request(kv, "r", 5, arrival=2, keyed=shared + list(range(200, 200 + 2 * PAGE_SIZE)))
    assert _ready(kv, "r")
    inputs = ARNodeInputs(input_seq_len=5 * PAGE_SIZE)
    kv.apply_cached_prefix("r", NODE, WALK, inputs, kv.resolve_cached_prefix("r", NODE, WALK, inputs))
    assert _step(kv, "r", 2 * PAGE_SIZE).ok and kv._arena.num_free == 1
    moves = []
    for _ in range(2):
        outcome = _step(kv, "r", PAGE_SIZE + 1)
        if outcome.ok:
            break
        assert _preempt(kv, "r", outcome.reason.pages_short, droppable=lambda rid: False).to_host == ["r"]
        moves.append(_offload(kv, "r"))
        if not _ready(kv, "r"):
            _remove(kv, "b")
            assert _ready(kv, "r")

    assert len(moves) == 1, f"r went to the host {len(moves)} times for one grant"


def _make_room(kv, droppable) -> Victims | None:
    """`KVAdmission.make_room` for the oldest waiting request the pool refused that moves can let in, as the worker
    calls it."""
    runner = _runner(kv)
    for refusal in runner.refusals():
        if refusal.key != "kv":
            continue
        newer, older = runner.newer_than(refusal.rid), runner.older_than(refusal.rid)
        victims = kv.admission.make_room(refusal.mark, newer, older, droppable)
        if victims is not None:
            return victims
    return None


def test_a_request_whose_reload_doesnt_fit_gives_its_allotment_to_an_older_one_that_waits_for_it():
    """v is admitted back from the host, and before it is reloaded, g is admitted into the pages that moving v would
    free. x can't move, so g runs short and waits for x's pages and v's. With x gone, v's allotment was all g still
    waited for, and v's reload waited for the pages g had reserved."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 8, arrival=0)
    _running(kv, "v", 2, arrival=3)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).to_host == ["v"]
    _offload(kv, "v")
    _remove(kv, "r")
    _running(kv, "x", 4, arrival=1)
    assert _admitted(kv, "v")
    _request(kv, "g", 9, arrival=2, guaranteed=True, decodes=PAGE_SIZE)
    assert _ready(kv, "g")
    kv._streams["x"]["main"].step_in_flight = True
    outcome = _step(kv, "g", 9 * PAGE_SIZE)
    assert not outcome.ok and _preempt(kv, "g", outcome.reason.pages_short, lambda rid: False).waits
    _runner(kv).readmit("g", NODE)
    kv._streams["x"]["main"].step_in_flight = False
    _remove(kv, "x")
    assert not _ready(kv, "g") and not kv.can_reload("v")

    victims = _make_room(kv, lambda rid: False)

    assert victims is not None and victims.to_ask == ["v"], "g and v wait for each other"
    _runner(kv).readmit("v", NODE)
    assert _ready(kv, "g") and _step(kv, "g", 9 * PAGE_SIZE).ok


def test_a_removal_that_raises_leaves_no_move_to_wait_for(monkeypatch):
    """v is to move for r when it is removed, and releasing its pages raises. r then waited for a move that never
    comes."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    monkeypatch.setattr(kv, "_release_hold", lambda rid, stream: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        kv.remove_request("v")

    assert not kv.admission._victims and not kv.admission._earmarks, "r waits for v, which is gone"


def test_two_waiting_requests_each_have_room_kept_for_them():
    """What o2's drop frees is kept for o1, which no moves cover, and then b is moved for o2. A pool kept room for one
    request at a time, so a newer prompt could take what one of them waits for."""
    kv = _pool(growth_room=False)
    for rid, pages, arrival in (("o2", 2, 2), ("x", 3, 3), ("b", 5, 4)):
        _running(kv, rid, pages, arrival=arrival)
    assert _preempt(kv, "b", _short(kv, "b"), droppable=lambda rid: False).waits
    _runner(kv).readmit("b", NODE)
    _request(kv, "o1", 9, arrival=1)
    assert not _admitted(kv, "o1")
    _drop(kv, "o2")
    assert not _admitted(kv, "o2") and kv.admission._kept == {"o1": 2}

    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["b"]
    _drop(kv, "b")

    assert kv.admission._kept == {"o1": 3, "o2": 4} and kv.pool.room() == 7
    _request(kv, "n", 1, arrival=5)
    assert not _admitted(kv, "n"), "n took a page kept for o1 or o2"
    assert _admitted(kv, "o2") and kv.admission._kept == {"o1": 3}


def test_a_return_that_holds_what_an_older_request_waits_for_takes_the_room_kept_for_it():
    """w asks late and is refused, so x and y are dropped for it. x keeps its slot in another pool while it is dropped,
    and w then waits for that slot. With the pages still kept for w, x never came back to give the slot up."""
    kv, slots = _pool(), _Picky()
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "slots": slots}, node_resources={NODE: ["kv", "slots"]}))
    for arrival, rid in enumerate(("x", "y"), start=1):
        _running(kv, rid, 5, arrival=arrival)
    slots.refused.add("w")
    _request(kv, "w", 8, arrival=0)
    assert not _admitted(kv, "w")
    for rid in ("y", "x"):
        _drop(kv, rid)
    assert kv.admission._kept == {"w": 8}

    assert not _admitted(kv, "w") and _runner(kv).refusals()[0].key == "slots"

    assert _admitted(kv, "x"), "x waits for the pages kept for w, and w for the slot x holds"


def test_room_kept_for_a_request_that_waits_its_turn_holds_back_no_return():
    """p has pages kept for it when w, older, asks. w then waits for the slot that x, dropped, still holds, and p for
    its turn behind w. x never came back, since it left p's pages alone."""
    kv, slots = _pool(), _Picky()
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "slots": slots}, node_resources={NODE: ["kv", "slots"]}))
    for rid, arrival in (("x", 2), ("y", 3)):
        _running(kv, rid, 5, arrival=arrival)
    slots.refused |= {"p", "w"}
    _request(kv, "p", 4, arrival=1)
    assert not _admitted(kv, "p")
    _drop(kv, "y")
    _request(kv, "w", 5, arrival=0)
    assert not _admitted(kv, "w") and not _admitted(kv, "p")
    _drop(kv, "x")
    assert kv.admission._kept == {"p": 4, "w": 5}

    assert _admitted(kv, "x")


@pytest.mark.parametrize("waiting, kept", [
    ({"w1": 1, "w2": 2}, {"w1": 4}),
    ({"n": 5}, {}),
], ids=["two older", "one newer"])
def test_what_a_finished_request_frees_is_kept_for_the_oldest_one_ahead_of_it(waiting, kept):
    kv = _pool()
    _running(kv, "r", 4, arrival=3)
    _running(kv, "x", 4, arrival=4)
    for rid, arrival in waiting.items():
        _request(kv, rid, 8, arrival=arrival)
        assert not _admitted(kv, rid)

    _remove(kv, "r")

    assert kv.admission._kept == kept


def test_a_running_request_grows_into_room_kept_for_a_waiting_one():
    """Only rank 0 knows what is kept, so refusing r the page there would set the ranks apart."""
    kv = _pool()
    _running(kv, "r", 3, arrival=2)
    _running(kv, "x", 4, arrival=3)
    _request(kv, "o", 8, arrival=1)
    assert not _admitted(kv, "o")
    _remove(kv, "x")
    assert kv.admission._kept == {"o": 4} and kv.pool.room() == 7

    assert _step(kv, "r", 5 * PAGE_SIZE).ok


def test_a_guaranteed_request_that_waits_takes_back_what_it_lent_and_leaves_what_is_kept_for_an_older_one():
    kv = _pool()
    _running(kv, "g", 1, arrival=2, guaranteed=True)
    _running(kv, "x", 2, arrival=3)
    _request(kv, "o", 8, arrival=1)
    assert not _admitted(kv, "o")
    _remove(kv, "x")
    assert kv.pool.allotments["g"].lends == 4 and kv.admission._kept == {"o": 2} and kv.pool.room() == 5

    with kv._lock:
        kv.admission._wait("g", 5)

    assert kv.admission.room_for("g") == 4 + (5 - 2)


def test_an_older_waiting_request_moves_a_newer_one_that_waits_holding_pages():
    """With nothing newer to move, r waits holding its pages. o, older and dropped, waits to return into pages only r
    holds, and r runs no step that could run short again. o moves r, and the room r's drop frees is kept for o, so r
    can't take it back first."""
    kv = _pool()
    _running(kv, "x", 2, arrival=0)
    _running(kv, "o", 3, arrival=1)
    _running(kv, "r", 5, arrival=2)
    kv._streams["r"]["main"].step_in_flight = True
    assert _preempt(kv, "x", _short(kv, "x"), droppable=lambda rid: True).to_drop == ["o"]
    kv._streams["r"]["main"].step_in_flight = False
    _drop(kv, "o")
    assert _step(kv, "r", 2 * PAGE_SIZE).ok, "r grows into what room is left"
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).waits, "r moved itself"
    _runner(kv).readmit("r", NODE)
    assert not _admitted(kv, "o")

    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["r"]
    _drop(kv, "r")

    assert set(kv.admission._kept) == {"o"}, "the room r's drop freed wasn't kept for o"
    assert _admitted(kv, "o") and not _admitted(kv, "r")


def test_requests_each_short_by_several_pages_dont_wait_on_each_other_for_good():
    """Each runs short by four pages while the newer ones have a step in flight, and w1 and w2 can each free only
    three. Moving only for an older request that one move lets in, all three waited, and nothing ran again. The
    oldest moves both."""
    kv = _pool()
    rids = ["w0", "w1", "w2"]
    for arrival, (rid, pages) in enumerate(zip(rids, (4, 3, 3), strict=True)):
        _running(kv, rid, pages, arrival)
    for i, rid in enumerate(rids):
        short = _step(kv, rid, 4 * PAGE_SIZE).reason.pages_short
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = True
        assert _preempt(kv, rid, short, droppable=lambda rid: True).waits
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = False
        _runner(kv).readmit(rid, NODE)
    assert not any(_admitted(kv, rid) for rid in ("w0", "w1", "w2"))

    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["w2", "w1"]
    _drop(kv, "w2")
    _drop(kv, "w1")

    assert _admitted(kv, "w0") and _step(kv, "w0", 4 * PAGE_SIZE).ok, "w0 didn't get the pages w1 and w2 freed"


def test_a_waiting_request_admitted_before_its_last_victim_moves_takes_no_more_room():
    """w0 waits for 4 pages and moves w2 and w1. A host move lands before a drop, so w1's 5 pages can admit w0 before
    w2 moves. w2's page then went into w0's allotment too, past what w0 asked for."""
    kv = _pool()
    rids = ["w0", "w1", "w2"]
    for arrival, (rid, pages) in enumerate(zip(rids, (4, 5, 1), strict=True)):
        _running(kv, rid, pages, arrival)
    for i, rid in enumerate(rids):
        short = _step(kv, rid, 4 * PAGE_SIZE).reason.pages_short
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = True
        assert _preempt(kv, rid, short, droppable=lambda rid: True).waits
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = False
        _runner(kv).readmit(rid, NODE)
    assert not any(_admitted(kv, rid) for rid in rids)
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["w2", "w1"]

    _drop(kv, "w1")
    pages = kv.pool.allotments["w0"].pages
    _drop(kv, "w2")

    assert kv.pool.allotments["w0"].pages == pages, "w2's move grew the allotment of a request it already admitted"
    assert _admitted(kv, "w0") and _step(kv, "w0", 4 * PAGE_SIZE).ok


def test_a_waiting_request_the_runner_admits_before_its_victims_land_takes_no_more_room():
    """w0 waits for 4 pages and moves w2 and w1. x's removal frees those 4 pages first, and the runner admits w0 into
    them. The pages w2 and w1 freed then went into w0's allotment too."""
    kv = _pool()
    rids = ["w0", "w1", "w2"]
    _running(kv, "x", 4, arrival=0)
    for arrival, rid in enumerate(rids, start=1):
        _running(kv, rid, 2, arrival)
    for i, rid in enumerate(rids):
        short = _step(kv, rid, 4 * PAGE_SIZE).reason.pages_short
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = True
        assert _preempt(kv, rid, short, droppable=lambda rid: True).waits
        for other in rids[i + 1:]:
            kv._streams[other]["main"].step_in_flight = False
        _runner(kv).readmit(rid, NODE)
    assert not any(_admitted(kv, rid) for rid in rids)
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["w2", "w1"]
    _remove(kv, "x")
    assert _admitted(kv, "w0")
    pages = kv.pool.allotments["w0"].pages

    _drop(kv, "w2")
    _drop(kv, "w1")

    assert kv.pool.allotments["w0"].pages == pages, (
        "the victims' moves grew the allotment of a request already admitted"
    )


@pytest.mark.parametrize("moves", ["is dropped", "moves to the host"])
def test_an_older_request_that_asks_after_starts_in_the_room_moves_made_for_a_newer_one(moves):
    """b waits in the queue and moves w, which waits holding pages. Then a, older, asks for the first time and waits
    ahead of b. b once took its allotment as w's move landed, and waited behind a, which waited for b's pages."""
    kv = _pool()
    if moves == "moves to the host":
        kv._cpu_pool = host._HostPool(64)
    _running(kv, "x", 3, arrival=0)
    _running(kv, "w", 5, arrival=3)
    short = _step(kv, "w", 4 * PAGE_SIZE).reason.pages_short
    kv._streams["w"]["main"].step_in_flight = True
    assert _preempt(kv, "w", short, droppable=lambda rid: True).waits
    kv._streams["w"]["main"].step_in_flight = False
    _runner(kv).readmit("w", NODE)
    _request(kv, "b", 4, arrival=2)
    assert not _admitted(kv, "b")
    assert _make_room(kv, droppable=lambda rid: True) is not None
    (_drop if moves == "is dropped" else _offload)(kv, "w")
    assert kv.admission._kept == {"b": 4}
    _request(kv, "a", 5, arrival=1)

    assert _runner(kv).admit_request("a", NODE, WALK) is None, "a waited for the pages kept for b"
    assert not _admitted(kv, "b")


def test_an_older_dropped_request_returns_into_the_room_moves_made_for_a_newer_one():
    """b's moves made its room, then a, older, was dropped and, as the oldest request, holds back b's queue. b once took
    its allotment as its move landed, so a waited for b's pages and b behind a."""
    kv = _pool(growth_room=False)
    _running(kv, "x", 1, arrival=0)
    _running(kv, "a", 6, arrival=1)
    _running(kv, "w", 3, arrival=3)
    assert _preempt(kv, "w", _short(kv, "w"), droppable=lambda rid: True).waits
    _runner(kv).readmit("w", NODE)
    _request(kv, "b", 3, arrival=2)
    assert not _admitted(kv, "b")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["w"]
    _drop(kv, "w")
    assert kv.admission._kept == {"b": 3}
    _drop(kv, "a")
    _remove(kv, "x")
    assert _queue(kv) == ["b"] and set(_returns(kv)) == {"a", "w"}

    started = _runner(kv).admit_waiting(lambda rid, node: None)

    assert (NODE, "a") in started, "a waited for the pages kept for b, and b behind a"


def test_no_moves_are_made_for_a_request_that_an_older_return_holds_back():
    """a, dropped, is the oldest request, and what moving r would free doesn't cover it. b waits behind a, so room made
    for b would stand empty while r, which gave it up, waits too."""
    kv = _pool()
    _running(kv, "a", 5, arrival=0)
    _running(kv, "r", 3, arrival=2)
    _running(kv, "z", 2, arrival=3, decodes=8 * PAGE_SIZE)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).waits
    _runner(kv).readmit("r", NODE)
    _request(kv, "b", 3, arrival=1)
    assert not _admitted(kv, "b")
    _drop(kv, "a")
    assert _step(kv, "z", 5 * PAGE_SIZE).ok
    assert not _admitted(kv, "a") and _runner(kv).refusals()

    assert _make_room(kv, droppable=lambda rid: True) is None, "r gave up its pages for b, which can't start"


def test_a_victim_that_held_no_page_holds_back_no_newer_prompt_while_an_older_request_runs():
    """p gave back its allotment for r before it wrote anything, and asks for its prompt again as a prompt does.
    Waiting first in the queue at its arrival, it held back every newer prompt, with pages free for them."""
    kv = _pool(growth_room=False)
    _running(kv, "r", 5, arrival=0)
    _request(kv, "p", 5, arrival=1)
    assert _admitted(kv, "p")
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_ask == ["p"]
    _runner(kv).readmit("p", NODE)
    _request(kv, "s", 1, arrival=2)

    assert _ready(kv, "s") and not _admitted(kv, "p"), "s waited behind p with pages free, though r is older than p"


def test_the_pages_kept_for_a_waiting_request_stop_at_what_it_asks_for():
    """h asks for 2 pages and the move made for it frees 20. All 20 were kept from passers, h took 2, and the other 18
    stayed hidden until a request admitted in order took them, so p was refused with 18 pages free."""
    kv = _pool(max_num_pages=25)
    _running(kv, "x", 4, arrival=0)
    _running(kv, "v", 20, arrival=3)
    assert _preempt(kv, "v", _short(kv, "v"), droppable=lambda rid: True).waits
    _runner(kv).readmit("v", NODE)
    _request(kv, "h", 2, arrival=1)
    assert not _admitted(kv, "h")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    assert _admitted(kv, "h")
    _request(kv, "b", 19, arrival=2)
    _request(kv, "p", 1, arrival=4)

    assert not _ready(kv, "b") and _ready(kv, "p"), "p was refused with the pages h didn't take kept from it"
    assert not kv.admission._kept


def test_a_passer_back_from_a_drop_takes_none_of_the_pages_kept_for_the_head():
    """h, the first request, doesn't fit, and p passed it. Dropped for x, older, p left the pages it freed past x's
    shortage kept for h, then returned into them once x finished."""
    kv = _pool(growth_room=False)
    _running(kv, "x", 5, arrival=0)
    _request(kv, "h", 8, arrival=1)
    assert not _admitted(kv, "h")
    _request(kv, "p", 4, arrival=2, decodes=1)
    assert _ready(kv, "p") and _step(kv, "p", 4 * PAGE_SIZE).ok
    assert _preempt(kv, "x", _short(kv, "x"), droppable=lambda rid: True).to_drop == ["p"]
    _drop(kv, "p")
    kept = dict(kv.admission._kept)
    _remove(kv, "x")

    _runner(kv).admit_waiting(lambda rid, node: None)

    assert kept == {"h": 4} and kv.admission._kept == kept, "p returned into the pages kept for h"


@pytest.mark.parametrize("moves", ["is dropped", "moves to the host"])
def test_a_passer_returns_once_the_head_it_left_pages_kept_for_leaves(moves):
    """p passed h and, moved for x, left the pages it freed kept for h. Nothing tied them to h, so they stayed kept
    once h was aborted. p can't take them, and as the oldest asker it held back q, with the whole pool free."""
    kv = _pool(growth_room=False)
    if moves == "moves to the host":
        kv._cpu_pool = host._HostPool(64)
    _running(kv, "x", 4, arrival=0)
    _request(kv, "h", 8, arrival=1)
    assert not _admitted(kv, "h")
    _request(kv, "p", 5, arrival=2, decodes=1)
    assert _ready(kv, "p") and _step(kv, "p", 5 * PAGE_SIZE).ok
    victims = _preempt(kv, "x", _short(kv, "x"), droppable=lambda rid: True)
    assert victims.to_drop + victims.to_host == ["p"]
    (_drop if moves == "is dropped" else _offload)(kv, "p")
    assert kv.admission._kept
    _remove(kv, "h")
    _remove(kv, "x")
    _request(kv, "q", 1, arrival=3)

    assert _ready(kv, "p") and _ready(kv, "q"), "p and q wait with every page free"


def test_a_waiting_request_that_leaves_before_its_moves_land_leaves_nothing_kept():
    """h's first move freed 4 pages into `_kept`, and h left before the second move landed. The 4 pages stayed kept
    from passers with no request to take them."""
    kv = _pool(max_num_pages=21, growth_room=False)
    _running(kv, "x", 12, arrival=0)
    _running(kv, "v1", 4, arrival=5)
    _running(kv, "v2", 4, arrival=6)
    for rid in ("v1", "v2"):
        assert _preempt(kv, rid, _short(kv, rid), droppable=lambda rid: False).waits
        _runner(kv).readmit(rid, NODE)
    _request(kv, "h", 8, arrival=2)
    assert not _admitted(kv, "h")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["v2", "v1"]
    _drop(kv, "v2")
    assert kv.admission._kept == {"h": 4}

    _remove(kv, "h")

    assert not kv.admission._kept, "the pages kept for h stayed kept after h left"


def test_moves_chosen_again_for_a_waiting_request_keep_no_more_than_it_asks_for():
    """h's first move kept 4 of the 8 pages it asks for. The moves chosen for it again once counted from none kept, so
    v1's move kept all 6 pages it freed."""
    kv = _pool(max_num_pages=21)
    _running(kv, "x", 10, arrival=0)
    _running(kv, "v1", 6, arrival=5)
    _running(kv, "v2", 4, arrival=6)
    for rid in ("v1", "v2"):
        assert _preempt(kv, rid, _short(kv, rid), droppable=lambda rid: False).waits
        _runner(kv).readmit(rid, NODE)
    _request(kv, "h", 8, arrival=2)
    assert not _admitted(kv, "h")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["v2", "v1"]
    _drop(kv, "v2")
    assert kv.admission._kept == {"h": 4}
    # before v1's move, the walk chooses it for h again
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["v1"]

    _drop(kv, "v1")

    assert kv.admission._kept == {"h": 8}
    assert _admitted(kv, "h") and not kv.admission._kept, "h left pages kept with no request to take them"


def test_a_request_no_move_covers_waits_until_its_whole_shortage_fits():
    kv = _pool()
    _running(kv, "a", 1, arrival=0)
    _running(kv, "b", 4, arrival=1)
    _running(kv, "r", 5, arrival=2)
    short = _step(kv, "r", PAGE_SIZE + 1).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).waits
    _runner(kv).readmit("r", NODE)

    _remove(kv, "a")
    assert not _admitted(kv, "r"), f"r was let go once one page freed, though it was short by {short}"
    _remove(kv, "b")
    assert _admitted(kv, "r") and _step(kv, "r", PAGE_SIZE + 1).ok, "r wasn't admitted once its shortage fit"


def test_a_rollback_keeps_the_allotment_of_a_request_that_waits_for_its_shortage():
    """r holds 6 of the pool's 10 pages and waits for 2 more. Once they fit, a pool on another node refused r, and the
    rollback gave back r's allotment and asked for its 6 pages and the 2 again, on top of the 6 it holds. The pool
    never had room for that."""
    kv, slots = _pool(), _StubPool(0)
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "slots": slots}, node_resources={NODE: ["kv"], "other": ["slots"]}))
    _running(kv, "o", 3, arrival=0)
    _running(kv, "r", 6, arrival=1)
    short = _step(kv, "r", PAGE_SIZE + 1).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).waits == 2
    _runner(kv).readmit("r", NODE)
    assert _runner(kv).admit_request("r", "other", WALK) is not None
    _remove(kv, "o")
    assert not _admitted(kv, "r"), "r started though the other node's pool refused it"

    slots.free = 1

    assert _admitted(kv, "r"), "r's pool asked for its whole history after the rollback"
    assert _step(kv, "r", PAGE_SIZE + 1).ok


def test_a_waiting_request_asks_for_the_room_its_grant_counted_too():
    """A grant two pages past its allotment, with one page free, is one page short. Asking for that page alone, the
    request was let go at once into the free page, and its next grant failed the same way."""
    kv = _pool()
    _running(kv, "a", 4, arrival=0)
    _running(kv, "r", 5, arrival=1)
    short = _step(kv, "r", PAGE_SIZE + 1).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).waits == 2, "r asked for less than its grant needs"
    _runner(kv).readmit("r", NODE)

    assert not _admitted(kv, "r"), "r was let go into the one free page, though its grant needs two"


@pytest.mark.parametrize("cover", ["a victim's move", "room freed since"])
def test_the_room_a_short_grant_counted_is_set_aside_for_it(cover):
    """A grant two pages past its allotment, with one page free, is one page short. Setting aside only the page a
    move freed, or nothing once the room had grown to cover the grant, left the free page to another request's
    growth, and the grant failed again."""
    kv = _pool()
    _running(kv, "a", 3, arrival=0)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 1, arrival=2)
    short = _step(kv, "r", PAGE_SIZE + 1).reason.pages_short
    if cover == "room freed since":
        _remove(kv, "v")
    victims = _preempt(kv, "r", short, droppable=lambda rid: True)
    if cover == "a victim's move":
        assert victims.to_drop == ["v"]
        _drop(kv, "v")
    _step(kv, "a", PAGE_SIZE)

    assert _step(kv, "r", PAGE_SIZE + 1).ok, "a grew into the room r's grant counted, and r's grant failed again"


@pytest.mark.parametrize("state", ["pending victim", "dropped", "rebuilding", "earmark's request"])
def test_removing_a_request_in_any_state_leaks_nothing(monkeypatch, state):
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool()
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v", 5, arrival=2)
    assert _step(kv, "r", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    if state in ("dropped", "rebuilding"):
        _drop(kv, "v")
    if state == "rebuilding":
        _remove(kv, "r")
        assert _admitted(kv, "v")
    gone = "r" if state == "earmark's request" else "v"

    _remove(kv, gone)

    admission = _runner(kv)._admission
    left = [
        state for state in (
            kv.admission._earmarks, kv.admission._victims, kv.admission._ran_short, kv.admission.asks,
            kv.admission._admitted, kv._dropped, kv.pool.allotments,
            admission._waiting, admission._admitted, admission._arrival, admission._numbered, admission._queues["kv"],
        ) if gone in state
    ]
    assert not left and not kv.admission._earmarks and not kv.admission._victims, f"{gone} left preemption state behind"
    assert kv.pool.unused == sum(allotment.remaining for allotment in kv.pool.allotments.values())


def test_a_request_dropped_partway_through_its_prompt_returns_with_its_whole_prompt():
    kv = _pool()
    _request(kv, "v", 5, arrival=1)
    assert _ready(kv, "v") and _step(kv, "v", 2 * PAGE_SIZE).ok

    kv.drop("v", 2 * PAGE_SIZE)

    assert kv.admission.asks["v"] == 5, "v would return with room for the pages it wrote and run short on the rest"


def test_a_request_dropped_on_a_pool_that_keeps_a_window_returns_with_its_window_pages_too():
    """A drop counted the first group's pages alone, where a return from the host counts every group's, so a request
    whose window held pages returned with too few and ran short again once its rebuild wrote them."""
    kv = _window_manager()
    kv.admission.local_loops = {"decode"}
    page = kv.config.tokens_per_page
    layout = StreamLayout(spans=(PrefixSpan(2 * page, 2 * page, WALK),), growth=(("decode", 1),))
    _runner(kv).ingest_request("r", {"kv": KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 4 * page})}, 0)
    assert _ready(kv, "r") and _step(kv, "r", 2 * page).ok
    for _ in range(2 * page):
        assert _step(kv, "r", 1).ok
    window = len(kv._streams["r"]["main"].later[0].page_indices)

    kv.drop("r", kv._laid_out_tokens("r"))

    # its rebuild writes all 32 tokens in one step: 4 pages of the first group and 8 of the window's
    assert 0 < window < 8 and kv.admission.asks["r"] == 12, "r would return without room for its window's pages"


def test_a_dropped_request_on_a_window_pool_returns_only_once_its_whole_rebuild_fits():
    """Decoding keeps a window short, while a rebuild writes the prompt and every token sampled since in one step,
    before the window lets any go. Back with room for the prompt alone, a request ran short on its rebuild and waited
    holding its pages, where no older request short of a page could move it, so neither ever finished."""
    kv = _window_manager()
    kv.admission.local_loops = {"decode"}

    def starts(rid: str, prompt: int, arrival: int) -> bool:
        layout = StreamLayout(spans=(PrefixSpan(prompt, prompt, WALK),), growth=(("decode", 1),))
        req = KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 48})
        _runner(kv).ingest_request(rid, {"kv": req}, arrival)
        return _ready(kv, rid) and _step(kv, rid, prompt).ok

    assert starts("v", 64, arrival=99)
    for _ in range(40):
        assert _step(kv, "v", 1).ok
    older = ["o0"]
    while starts(older[-1], 4, arrival=len(older)):
        older.append(f"o{len(older)}")
    _remove(kv, older.pop())
    held = kv._laid_out_tokens("v")
    _drop(kv, "v")

    while not _admitted(kv, "v"):
        _remove(kv, older.pop())

    assert older and _step(kv, "v", held).ok, "v returned without room for its rebuild"


@pytest.mark.parametrize("pages", [13, 32])
def test_a_window_pool_runs_a_rebuild_step_exactly_where_it_says_the_rebuild_fits(pages):
    """A rebuild takes the pages of a dropped request's whole history at once, a window's too. 13 pages hold r but not
    its rebuild, so dropping r there would fail it. 32 pages hold both."""
    kv = _window_manager(max_num_pages=pages)
    kv.admission.local_loops = {"decode"}
    page = kv.config.tokens_per_page
    layout = StreamLayout(spans=(PrefixSpan(2 * page, 2 * page, WALK),), growth=(("decode", 1),))
    config = KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 100})
    _runner(kv).ingest_request("r", {"kv": config}, 0)
    assert _ready(kv, "r") and _step(kv, "r", 2 * page).ok
    for _ in range(100):
        assert _step(kv, "r", 1).ok
    _drop(kv, "r")
    assert _admitted(kv, "r")
    kv.prepare_rebuild("r", Rebuild(array("i", range(101))))

    fits = kv.admission.rebuild_fits(config)
    assert _step(kv, "r", 2 * page + 100).ok == fits, "rebuild_fits disagrees with r's rebuild step"


def test_a_rebuilt_request_moved_to_the_host_asks_for_what_it_holds_then():
    """A rebuild on a window pool holds the whole history at once, and the request a window of it afterwards. It asked
    for the rebuild's pages at each later return too, and kept what it didn't use."""
    kv = _window_manager()
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(64)
    layout = StreamLayout(spans=(PrefixSpan(64, 64, WALK),), growth=(("decode", 1),))
    _runner(kv).ingest_request("r", {"kv": KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 160})}, 0)
    assert _ready(kv, "r") and _step(kv, "r", 64).ok
    for _ in range(100):
        assert _step(kv, "r", 1).ok
    held = kv._laid_out_tokens("r")
    _drop(kv, "r")
    rebuild = kv.admission.asks["r"]
    assert _admitted(kv, "r") and _step(kv, "r", held).ok
    kv.land_rebuild("r")
    assert _step(kv, "r", 1).ok
    pages = kv.pool.held("r")

    kv.admission._host("r", ["r"])
    _offload(kv, "r")

    assert kv.admission.asks["r"] == pages + 1 < rebuild


@pytest.mark.parametrize("dropped", ["a", "b"])
def test_a_drop_of_a_request_sharing_cached_window_pages_keeps_the_count_and_its_rebuild_hits_the_window(
    monkeypatch, dropped,
):
    """a and b hit the same cached window pages, so the pool keeps room for the second holder (`Pool.shared`).
    Preemption drops either one, which gives that room back, the other decodes its window past those pages, and the
    dropped one's rebuild probes the window pool again and hits it, with every page counted throughout."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _cached_window_manager()
    shared = list(range(100))
    _cache(kv, "seed", shared)
    _remove(kv, "seed")
    prompts = {rid: shared[:96] + list(range(own, own + 8)) for rid, own in (("a", 1000), ("b", 2000))}
    for rid, prompt in prompts.items():
        layout = StreamLayout(spans=(PrefixSpan(104, 104, WALK),), keyed_spans=1, growth=(("decode", 1),))
        kv.ingest_request(rid, KVReqConfig(
            prefix_keys={"main": _keys(prompt)}, kv_layout={"main": layout}, loop_caps={"decode": 32},
        ))
        assert _admitted(kv, rid)
        inputs = ARNodeInputs(input_seq_len=104)
        kv.apply_cached_prefix(rid, NODE, WALK, inputs, kv.resolve_cached_prefix(rid, NODE, WALK, inputs))
    for rid in prompts:
        _grow_kv(kv, rid, 8)
        for _ in range(4):
            _grow_kv(kv, rid, 1)
    window = [set(kv._streams[rid]["main"].later[0].page_indices) for rid in prompts]
    assert window[0] & window[1] and kv.pool.shared, "a and b share none of the cached window pages"
    kept = "b" if dropped == "a" else "a"

    room, frees = kv.pool.room(), kv.pool.frees([dropped])
    assert kv.admission._choose(frees, [dropped], lambda rid: True) == Victims([], [dropped], [])
    _drop(kv, dropped)
    assert kv.pool.room() - room == frees, "preemption counts the drop's room wrong"
    for _ in range(24):
        _grow_kv(kv, kept, 1)

    assert _admitted(kv, dropped)
    kv.prepare_rebuild(dropped, Rebuild(array("i", range(3000, 3005))))
    inputs = ARNodeInputs(input_seq_len=108)
    prefix = kv.resolve_cached_prefix(dropped, NODE, WALK, inputs)
    kv.apply_cached_prefix(dropped, NODE, WALK, inputs, prefix)
    assert prefix.tokens == 96, "the rebuild missed the window pages the cache holds"
    _grow_kv(kv, dropped, 108 - prefix.tokens)
    kv.land_rebuild(dropped)
    kv.assert_pages_conserved()


def test_lent_hits_on_a_window_pool_respects_missing_window_pages_and_hit_unit():
    """A dropped request's `PrefixCache.lent_hits` counts only first-group pages up to the longest hit boundary whose
    window pages exist and that aligns with `hit_unit`, so returning requests are never under-reserved."""
    # Case 1: missing window page caps lent hits below the held full pages.
    kv = _cached_window_manager()
    tokens = list(range(100))
    _cache(kv, "a", tokens)
    kv.ingest_request("v", KVReqConfig(
        prefix_keys={"main": _keys(tokens)},
        kv_layout={"main": StreamLayout(spans=(PrefixSpan(100, 100, WALK),), keyed_spans=1)},
    ))
    kv.prefix_cache.root_chain(kv._streams["v"]["main"].chain)
    # a holds all 6 full pages (tokens 0-96) and window pages 9-12 (72-100); remove window page 10 (80-88) from index.
    rooted = kv._streams["v"]["main"].chain.rooted
    kv._index._remove(kv._index.page_for(kv.prefix_cache._window_key(rooted[kv.prefix_cache._ends_on(1, 10)], 1, 10)))
    assert kv.prefix_cache.lent_hits("v", 10, 100) == 5, (
        "lent_hits counted full page 5 whose window page 10 was missing"
    )

    # Case 2: non-divisible hit_unit=24 (page_size=12, window_page=8) floors lent hits to 2 full pages (24), not 3.
    import torch

    from mstar.engine.resources.kv.config import PagedKVConfig

    cfg = PagedKVConfig(
        num_layers=5, num_kv_heads=1, head_dim=4, max_seq_len=512, max_num_pages=64, page_size=12,
    )
    cfg.keep_window(16, (2, 3, 4))
    kv2 = KVManager(
        cfg=cfg, name="kv2", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv2.enable_prefix_cache(b"root")
    t2 = list(range(40))
    from mstar.engine.resources.kv.keys import page_key as _pk

    k2 = []
    prev = b""
    for at in range(0, len(t2), 12):
        prev = _pk(prev, t2[at:at + 12])
        k2.append(prev)
    layout2 = {"main": StreamLayout(spans=(PrefixSpan(40, 40, WALK),), keyed_spans=1)}
    kv2.ingest_request("a", KVReqConfig(prefix_keys={"main": k2}, kv_layout=layout2))
    _grow_kv(kv2, "a", 40)
    kv2.ingest_request("v", KVReqConfig(prefix_keys={"main": k2}, kv_layout=layout2))
    kv2.prefix_cache.root_chain(kv2._streams["v"]["main"].chain)
    assert kv2.prefix_cache.lent_hits("v", 6, 40) == 2, (
        "lent_hits counted 3 full pages (36 tokens) instead of flooring to hit_unit=24 (2 full pages)"
    )


@pytest.mark.usefixtures("backend")
def test_a_dropped_request_is_charged_nothing_for_hits_another_request_holds():
    """v reads 3 of its 4 pages from a's prefix. Dropped, it asked to return with its whole history and a page, though
    a holds those 3 pages, which can't be evicted, and the rebuild's probe takes them for nothing. With a shared
    prefix, that let one return into the pool at a time."""
    kv = _pool(growth_room=False)
    shared = list(range(3 * PAGE_SIZE))
    tokens = shared + list(range(200, 200 + PAGE_SIZE))
    _request(kv, "a", 4, arrival=0, keyed=shared + list(range(100, 100 + PAGE_SIZE)))
    assert _ready(kv, "a") and _step(kv, "a", 4 * PAGE_SIZE).ok
    _running(kv, "r", 2, arrival=1)
    _running(kv, "s", 3, arrival=2)
    _request(kv, "v", 4, arrival=3, keyed=tokens)
    assert _ready(kv, "v")
    inputs = ARNodeInputs(input_seq_len=4 * PAGE_SIZE)
    kv.apply_cached_prefix("v", NODE, WALK, inputs, kv.resolve_cached_prefix("v", NODE, WALK, inputs))
    assert _step(kv, "v", PAGE_SIZE).ok and kv._arena.num_free == 0
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    assert _step(kv, "r", 1).ok
    _remove(kv, "s")

    assert _admitted(kv, "v"), "v waited for room for the 3 pages a holds"
    kv.prepare_rebuild("v", Rebuild(array("i", [0])))
    kv.apply_cached_prefix("v", NODE, WALK, inputs, kv.resolve_cached_prefix("v", NODE, WALK, inputs))
    assert _step(kv, "v", PAGE_SIZE).ok and _step(kv, "v", PAGE_SIZE + 1).ok, "v ran short of its allotment"


def _hit(kv, rid: str, pages: int) -> None:
    inputs = ARNodeInputs(input_seq_len=pages * PAGE_SIZE)
    kv.apply_cached_prefix(rid, NODE, WALK, inputs, kv.resolve_cached_prefix(rid, NODE, WALK, inputs))


@pytest.mark.usefixtures("backend")
def test_a_dropped_request_refused_before_its_rebuild_is_measured_on_the_chain_the_rebuild_lays_out():
    """v is dropped and refused, and readiness then lays out its rebuild's chain. `make_room` measured v's refusal
    against that chain before the next `reserve` rooted it, and raised ``TypeError``."""
    kv = _pool(growth_room=False)
    shared = list(range(3 * PAGE_SIZE))
    tokens = shared + list(range(200, 200 + PAGE_SIZE))
    _request(kv, "a", 4, arrival=0, keyed=shared + list(range(100, 100 + PAGE_SIZE)))
    assert _ready(kv, "a") and _step(kv, "a", 4 * PAGE_SIZE).ok
    _running(kv, "r", 2, arrival=1)
    _running(kv, "s", 2, arrival=2)
    _request(kv, "v", 4, arrival=3, keyed=tokens)
    assert _ready(kv, "v")
    _hit(kv, "v", 4)
    assert _step(kv, "v", PAGE_SIZE).ok
    _running(kv, "w", 1, arrival=4)
    kv._streams["w"]["main"].step_in_flight = True
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    kv._streams["w"]["main"].step_in_flight = False
    _drop(kv, "v")
    assert _step(kv, "r", 1).ok
    assert not _admitted(kv, "v")
    outcome = _step(kv, "w", PAGE_SIZE + 1)
    assert _preempt(kv, "w", outcome.reason.pages_short, droppable=lambda rid: False).waits
    _runner(kv).readmit("w", NODE)

    kv.prepare_rebuild("v", Rebuild(array("i", [0])))

    assert _make_room(kv, droppable=lambda rid: True) is None, "moving w frees less than v's return needs"
    assert kv.admission._need("v", NODE, WALK, None) == kv.admission.asks["v"] - 3, "v paid for the 3 pages a holds"


@pytest.mark.usefixtures("backend")
def test_a_waiting_request_whose_victim_held_its_hits_is_charged_for_them_once_the_victim_moves():
    """v, dropped, shares 3 prompt pages with h, which holds them, so they cost v's return nothing. v moves h, which
    waits for its shortage. h's drop leaves those pages to the index alone, where eviction can take them, so v's probe
    pays for them. v was admitted with the count from before the move, 3 pages short."""
    kv = _pool(growth_room=False)
    shared = list(range(3 * PAGE_SIZE))
    _request(kv, "a", 4, arrival=0, keyed=shared + list(range(100, 100 + PAGE_SIZE)))
    assert _ready(kv, "a") and _step(kv, "a", 4 * PAGE_SIZE).ok
    _remove(kv, "a")
    _running(kv, "r", 2, arrival=1)
    for rid, arrival, own in (("v", 2, 200), ("h", 3, 300)):
        _request(kv, rid, 4, arrival=arrival, keyed=shared + list(range(own, own + PAGE_SIZE)))
        assert _ready(kv, rid)
        _hit(kv, rid, 4)
        assert _step(kv, rid, PAGE_SIZE).ok
    _running(kv, "w", 3, arrival=4)
    for rid in ("h", "w"):
        kv._streams[rid]["main"].step_in_flight = True
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    kv._streams["h"]["main"].step_in_flight = False
    _drop(kv, "v")
    assert _step(kv, "r", 1).ok
    assert _preempt(kv, "h", _step(kv, "h", PAGE_SIZE + 1).reason.pages_short, droppable=lambda rid: True).waits
    _runner(kv).readmit("h", NODE)
    assert not _admitted(kv, "v")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["h"]

    _drop(kv, "h")

    assert kv.admission._need("v", NODE, WALK, None) == kv.admission.asks["v"], "v isn't charged for the hits h held"
    assert not _admitted(kv, "v"), "v came back short of its hits"


def test_a_rollback_puts_back_the_allotment_of_a_request_past_it():
    """r grew a page past its allotment of 6 and then waits for 1 more. The grow counted from the 7 pages r holds, and
    a pool on another node refusing r took back only the page r asked for, so r's allotment grew to 7."""
    kv, slots = _pool(), _StubPool(0)
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "slots": slots}, node_resources={NODE: ["kv"], "other": ["slots"]}))
    _running(kv, "o", 3, arrival=0)
    _running(kv, "r", 6, arrival=1)
    assert _step(kv, "r", PAGE_SIZE).ok and kv.pool.allotments["r"].pages == 6
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).waits
    _runner(kv).readmit("r", NODE)
    assert _runner(kv).admit_request("r", "other", WALK) is not None

    _remove(kv, "o")

    assert not _admitted(kv, "r")
    assert kv.pool.allotments["r"].pages == 6, "the rollback left r an allotment of the pages it holds"


@pytest.mark.usefixtures("backend")
def test_victims_that_share_pages_are_preempted_together():
    kv = _pool(growth_room=False)
    shared, tokens = list(range(3 * PAGE_SIZE)), {"a": range(100, 116), "b": range(200, 216)}
    _running(kv, "r", 5, arrival=1)
    _request(kv, "a", 4, arrival=2, keyed=shared + list(tokens["a"]))
    assert _ready(kv, "a") and _step(kv, "a", 4 * PAGE_SIZE).ok
    _request(kv, "b", 4, arrival=3, keyed=shared + list(tokens["b"]))
    assert _ready(kv, "b")
    inputs = ARNodeInputs(input_seq_len=4 * PAGE_SIZE)
    kv.apply_cached_prefix("b", NODE, WALK, inputs, kv.resolve_cached_prefix("b", NODE, WALK, inputs))
    assert _step(kv, "b", PAGE_SIZE).ok and kv._arena.num_free == 0, "b writes only its page past the shared three"
    short = _step(kv, "r", 2 * PAGE_SIZE).reason.pages_short

    assert _preempt(kv, "r", short, droppable=lambda rid: True).to_drop == ["b", "a"], "a victim alone frees one page"
    alone, both = kv.pool.frees(["a"]), kv.pool.frees(["b", "a"])
    before = kv._arena.num_free + len(kv._index.evictable())
    _drop(kv, "b")
    _drop(kv, "a")

    assert alone == 1, "the shared pages counted as freed while b still holds them"
    assert kv._arena.num_free + len(kv._index.evictable()) - before == both == 5, "the drops freed other than counted"


def test_a_page_the_failing_step_gives_back_is_no_release():
    kv = _pool()
    for rid, arrival in (("a", 0), ("r", 1), ("v", 2)):
        _running(kv, rid, 3, arrival)
    step, ctx = KVStep(segments=(Segment("a", "main", 1), Segment("r", "main", 1))), _ctx("a", "r")
    outcome = kv.admit(step, ctx)
    kv.rollback_admit(step, ctx)

    assert _preempt(kv, "r", outcome.reason.pages_short, droppable=lambda rid: True).to_drop == ["v"], (
        "the page a's row gave back counted as room, so r waits on the step that will fail again"
    )


@pytest.mark.parametrize("guaranteed, local_loops", [(False, {"decode"}), (True, {"decode"}), (True, set())])
def test_a_guaranteed_request_reserves_what_it_grows_into_on_this_worker(guaranteed, local_loops):
    kv, whole = _pool(), guaranteed and bool(local_loops)
    kv.admission.local_loops = local_loops
    # guaranteed, so that a guaranteed r's room doesn't count what moving x would free
    _running(kv, "x", 5, arrival=0, guaranteed=True)
    _request(kv, "r", 2, arrival=1, guaranteed=guaranteed)
    assert _ready(kv, "r") is not whole, "the request was admitted into room sized for another class"
    _remove(kv, "x")
    caps = kv._overrides["r"].loop_caps if whole else {"decode": 0}
    reserved = kv._overrides["r"].pages(None, caps, kv.config)
    assert _ready(kv, "r") and kv.pool.allotments["r"].pages == reserved, "the reservation doesn't match the class"


def test_a_guaranteed_hit_on_pages_another_request_releases_still_grants_within_its_reservation():
    kv, tokens = _pool(), list(range(3 * PAGE_SIZE))
    _running(kv, "h", 3, arrival=0, keyed=tokens)
    _request(kv, "g", 3, arrival=1, keyed=tokens, guaranteed=True)
    assert _ready(kv, "g")
    _remove(kv, "h")
    kv._index.evict(3)  # as a third request's grant does when no page is free
    room = kv.pool.room()
    assert _step(kv, "g", 7 * PAGE_SIZE).ok and kv.pool.room() == room, "g's hit on h's pages left it short once h left"


def test_a_guaranteed_lease_of_pages_another_request_holds_gives_their_charge_back():
    kv, tokens = _pool(), list(range(3 * PAGE_SIZE))
    _running(kv, "h", 3, arrival=0, keyed=tokens)
    _request(kv, "g", 3, arrival=1, keyed=tokens, guaranteed=True)
    assert _ready(kv, "g")
    room, inputs = kv.pool.room(), ARNodeInputs(input_seq_len=3 * PAGE_SIZE)

    kv.apply_cached_prefix("g", NODE, WALK, inputs, kv.resolve_cached_prefix("g", NODE, WALK, inputs))
    lease = kv._streams["g"]["main"].lease
    leased = len(lease.pages()) if lease else 0
    assert _step(kv, "g", PAGE_SIZE).ok
    assert leased and kv.pool.room() == room + leased, "g's charge for the pages it leases stayed out of the room"


@pytest.mark.parametrize("hit", ["held", "evictable"])
def test_a_guaranteed_request_whose_lease_is_cut_writes_the_cut_pages_within_its_reservation(hit):
    """Qwen3.5's recurrent snapshots cut a hit to what they cover, and the walk writes the cut pages itself. The
    probe charged a guaranteed request for its hits and gave that room to the pool, and a cut page another request
    still held came off the guaranteed request's allotment. That request then ran short and could neither move nor
    be dropped."""
    kv, tokens = _pool(), list(range(3 * PAGE_SIZE))
    _running(kv, "h", 3, arrival=0, keyed=tokens)
    if hit == "evictable":
        _remove(kv, "h")
    _request(kv, "g", 3, arrival=1, keyed=tokens, guaranteed=True)
    assert _ready(kv, "g")
    inputs = ARNodeInputs(input_seq_len=3 * PAGE_SIZE)
    kv.resolve_cached_prefix("g", NODE, WALK, inputs)
    if hit == "evictable":
        # "b" leases the pages "g" leased, so they stay held once "g" lets go of them
        _request(kv, "b", 3, arrival=2, keyed=tokens)
        assert _ready(kv, "b") and kv.resolve_cached_prefix("b", NODE, WALK, inputs).tokens == 2 * PAGE_SIZE
    # "x" is admitted into whatever room the probe left
    _request(kv, "x", 2, arrival=3)
    _ready(kv, "x")

    kv.apply_cached_prefix("g", NODE, WALK, inputs, CachedPrefix("main", PAGE_SIZE, PAGE_SIZE))

    assert _step(kv, "g", 2 * PAGE_SIZE).ok
    pages = kv.pool.allotments["g"].pages
    for _ in range(4):
        outcome = _step(kv, "g", PAGE_SIZE)
        if not outcome.ok:
            # x borrowed what g lends, and gives it back
            assert _preempt(kv, "g", outcome.reason.pages_short, droppable=lambda rid: True).to_ask == ["x"]
            outcome = _step(kv, "g", PAGE_SIZE)
        assert outcome.ok and kv.pool.allotments["g"].pages == pages, (
            "g ran short of the pages its reservation held for the cut ones"
        )


def test_a_guaranteed_request_hits_evictable_pages_while_preemptible_requests_borrow_what_it_lends():
    """o borrowed what g hasn't written, so the room was below zero, and g's probe took none of the cached pages only
    the index held. g recomputed its cached prefix whenever anything was borrowed."""
    kv, tokens = _pool(), list(range(3 * PAGE_SIZE))
    _running(kv, "h", 3, arrival=0, keyed=tokens)
    _remove(kv, "h")
    _request(kv, "g", 3, arrival=1, keyed=tokens, guaranteed=True)
    assert _ready(kv, "g")
    _running(kv, "o", 1, arrival=2, decodes=8 * PAGE_SIZE)
    assert _step(kv, "o", 4 * PAGE_SIZE).ok and kv.pool.room() < 0

    inputs = ARNodeInputs(input_seq_len=3 * PAGE_SIZE)
    prefix = kv.resolve_cached_prefix("g", NODE, WALK, inputs)

    assert prefix is not None and prefix.tokens == 2 * PAGE_SIZE, "g recomputed pages it could hit"


def test_a_guaranteed_request_with_no_allotment_hits_only_pages_the_room_has():
    """g's admission room counts what moving p would free, and its hit allowance took that room too, so a hit before
    g held an allotment could take evictable pages that are no room at all."""
    kv = _pool()
    _running(kv, "x", 4, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    _running(kv, "p", 3, arrival=1)
    _request(kv, "g", 2, arrival=2, guaranteed=True)
    assert not _ready(kv, "g") and kv.pool.room() == 2

    assert kv.admission.hit_allowance("g") == 2, "g's hits could take what moving p would free"


def test_a_waiting_guaranteed_requests_hits_take_none_of_the_pages_kept_for_an_older_one():
    """One page is kept for h, which waits ahead of g. g's room leaves the kept page out, and so must what its hits may
    take."""
    kv = _pool()
    _running(kv, "x", 4, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    _running(kv, "p", 3, arrival=1)
    _request(kv, "h", 9, arrival=2)
    _request(kv, "g", 2, arrival=3, guaranteed=True)
    assert not _ready(kv, "h") and not _ready(kv, "g") and kv.pool.room() == 2 and "g" not in kv.pool.allotments
    kv.admission._kept["h"] = 1

    assert kv.admission.hit_allowance("g") == 1, "g's hits could take the page kept for h"


class _StubRanks:
    """Two ranks, the other of which agrees on each value but whether the pool moves requests, which it does."""

    world_size = 2

    def agree(self, values: list[int]) -> list[int]:
        other = [*values[:2], 1, -1][:len(values)]
        return [min(mine, theirs) for mine, theirs in zip(values, other, strict=True)]


def test_ranks_that_disagree_on_whether_their_pool_lends_are_refused_at_startup():
    """A follower reads what each guaranteed request lends in its grants and its room. A rank whose pool lent while
    another's didn't would count different room from the same moves."""
    kv = _pool()
    kv.moves = False
    kv._comm_group = _StubRanks()

    with pytest.raises(RuntimeError, match="lends what guaranteed requests haven't written on some ranks"):
        kv.post_warmup_validate()


def test_a_guaranteed_request_counts_its_pages_as_reclaimable_and_is_no_eviction_candidate():
    """`reclaimable` answered 0 for a guaranteed request only on the rank that decides, so a follower's replay read
    the request's pages instead, and a teardown needed a second hook to count them."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "g", 2, arrival=0, guaranteed=True)

    assert kv.reclaimable("g") == len(kv._streams["g"]["main"].pages()), "reclaimable answered by class"
    assert not kv.can_offload("g"), "the offload of the least recently active request could move g to the host"


def test_a_request_grows_into_pages_a_guaranteed_request_was_allotted_and_hasnt_written():
    """On Orpheus with half the requests streamed, preemptible requests that ran short dropped newer ones while the
    pages they needed sat free in the allotments of guaranteed requests, which hadn't written them yet."""
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    _running(kv, "v", 1, arrival=2)

    assert _step(kv, "o", 2 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"
    assert kv.residency("v") is Residency.RESIDENT and kv.pool.allotments["g"].remaining == 4


def test_the_page_counts_show_what_borrowers_hold_of_what_guaranteed_requests_lend():
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    assert kv.page_counts().lent == 0

    assert _step(kv, "o", 4 * PAGE_SIZE).ok

    assert kv.page_counts().lent == kv.config.pages_of(2), "the counts don't show the 2 pages o borrowed from g"


class _WalkedAllotments(dict):
    """Counts the walks over the allotments."""

    walks = 0

    def __iter__(self):
        self.walks += 1
        return super().__iter__()

    def items(self):
        self.walks += 1
        return super().items()

    def values(self):
        self.walks += 1
        return super().values()


def test_a_grant_past_an_allotment_walks_no_allotment(monkeypatch):
    """Each grant past an allotment summed what every guaranteed request lends, 30 us at 256 allotments against
    0.2 us for the room alone on main, though nothing changed what they lend between two grants."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "g", 1, arrival=0, guaranteed=True)
    _running(kv, "o", 3, arrival=1)
    kv.pool.allotments = _WalkedAllotments(kv.pool.allotments)

    assert _step(kv, "o", 2 * PAGE_SIZE).ok

    assert kv.pool.allotments.walks == 0, "o's grant past its allotment walked every allotment"


def test_moves_for_a_guaranteed_request_that_runs_past_its_footprint_take_nothing_back(monkeypatch):
    """g wrote its whole footprint, so it lends nothing, and its grant past that runs short like any other. Its victims
    counted as take-backs since g is guaranteed."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "g", 1, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    assert _step(kv, "g", PAGE_SIZE).ok and kv.pool.allotments["g"].lends == 0
    _running(kv, "v", 8, arrival=1)

    victims = _preempt(kv, "g", _step(kv, "g", PAGE_SIZE).reason.pages_short, droppable=lambda rid: True)

    assert victims.to_drop == ["v"] and not victims.takes_back, "moves for a grant past g's footprint took back"


def test_a_take_back_whose_victims_wrote_nothing_counts_as_one():
    """o borrowed what g hasn't written, and v, the newest, wrote nothing yet. g's grant moves v, whose allotment
    covers all g still lends, and the move wasn't counted as a take-back."""
    kv = _pool()
    _running(kv, "o", 3, arrival=0, decodes=8 * PAGE_SIZE)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    _request(kv, "v", 2, arrival=2)
    assert _ready(kv, "v") and kv.admission.unwritten("v")
    assert _step(kv, "o", 2 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"

    victims = _preempt(kv, "g", _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True)

    assert victims.to_ask == ["v"] and kv.pool.allotments["g"].lends == 0
    assert victims.takes_back, "moving v took back what g lent but didn't count"


def test_a_preemptible_grant_past_its_allotment_reads_no_waiting_request_while_nothing_is_lent():
    """Nothing is guaranteed, so nothing is lent, but each grant past an allotment still read every waiting request
    to see whether one was taking pages back."""
    kv = _pool()
    _running(kv, "r", 3, arrival=0, decodes=8 * PAGE_SIZE)
    read = []
    kv.admission._taking_back = lambda: read.append(True) or False

    assert _step(kv, "r", 4 * PAGE_SIZE).ok
    assert not read, "a grant past r's allotment read the waiting requests with nothing lent"


def test_a_guaranteed_request_takes_back_what_it_lent_by_moving_the_newest_preemptible_request(monkeypatch):
    """o borrowed what g hasn't written. g's grant then moves v, the newest, and keeps every page v frees, so o can't
    borrow them again before g writes them."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    _running(kv, "v", 1, arrival=2)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"
    pages = kv.pool.allotments["g"].pages

    short = _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "g", short, droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")

    assert kv.pool.spare() == 0, "o can borrow the pages g took back"
    assert _step(kv, "g", 4 * PAGE_SIZE).ok and kv.pool.allotments["g"].pages == pages, "g grew instead of taking back"


def test_a_refused_step_leaves_a_guaranteed_request_holding_back_what_it_took_back(monkeypatch):
    """g took back what v freed, and a step whose grant to g writes one of those pages is refused at o's row. Undone,
    the grant left g lending that page, so o borrowed a page g had taken back."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    _running(kv, "v", 1, arrival=2)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok
    short = _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "g", short, droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    taken_back = kv.pool.allotments["g"].taken_back
    assert taken_back and kv.pool.spare() == 0
    step, ctx = KVStep(segments=(Segment("g", "main", PAGE_SIZE), Segment("o", "main", 4 * PAGE_SIZE))), _ctx("g", "o")

    assert not kv.admit(step, ctx).ok
    kv.rollback_admit(step, ctx)

    assert kv.pool.allotments["g"].taken_back == taken_back and kv.pool.spare() == 0, "o can borrow a page g took back"


def test_a_guaranteed_request_another_resource_holds_back_lends_again_what_its_grant_took_back():
    """g waits holding its allotment for what o borrowed, and once o finishes the runner grants g that shortage, which
    takes back what g lent. Another resource then holds g back and the grant is undone. g still counted those pages as
    taken back, so it lent them no more, and its next grant grew its allotment past its footprint by them."""
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    assert _step(kv, "o", 3 * PAGE_SIZE).ok
    short = _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "g", short, droppable=lambda rid: False).waits
    _runner(kv).readmit("g", NODE)
    _remove(kv, "o")
    allotment = kv.pool.allotments["g"]
    counts = allotment.pages, allotment.remaining, allotment.taken_back, kv.pool.borrowable
    assert _admitted(kv, "g") and allotment.taken_back

    kv.unreserve("g")

    assert (allotment.pages, allotment.remaining, allotment.taken_back, kv.pool.borrowable) == counts
    assert _admitted(kv, "g") and allotment.pages == counts[0], "g's allotment grew past its footprint"


def test_a_request_that_turns_guaranteed_as_it_is_refused_is_tried_again_once_it_fits():
    """h can't be dropped and the host is full, so no move frees it, and its refused admission turns it guaranteed.
    Its mark kept the room it was measured against before, which counted what g lends and was the whole pool, so
    nothing tried h again once g left."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(0)
    _request(kv, "g", 1, arrival=0, guaranteed=True)
    assert _ready(kv, "g")
    _request(kv, "h", 3, arrival=1, rebuildable=False)
    assert not _admitted(kv, "h") and "h" in kv.pool.guaranteed

    _remove(kv, "g")

    assert _admitted(kv, "h"), "h fits the empty pool and nothing tried it again"


@pytest.mark.parametrize("moves", ["is dropped", "moves to the host"])
def test_a_guaranteed_request_takes_back_what_it_lent_from_an_older_borrower(moves):
    """o arrived before g and borrowed what g hasn't written. A request that runs short moves only newer ones, so g
    would have waited for o to finish, a gap in its stream."""
    kv = _pool()
    if moves == "moves to the host":
        kv._cpu_pool = host._HostPool(64)
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    assert _step(kv, "o", 3 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"

    victims = _preempt(kv, "g", _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True)

    assert (victims.to_drop, victims.to_host) == ((["o"], []) if moves == "is dropped" else ([], ["o"]))
    (_drop if moves == "is dropped" else _offload)(kv, "o")
    assert _step(kv, "g", 4 * PAGE_SIZE).ok, "g couldn't take back what o borrowed"


def test_an_older_return_borrows_what_a_guaranteed_request_hasnt_written_and_gives_it_back():
    """o, older and dropped, needs 6 pages to return, and once x finishes only g's allotment, admitted and not yet
    written, covers them. g can't be moved once admitted, so o waited for g to finish. o now returns into the pages g
    hasn't written, and g takes them back from o when it writes them."""
    kv = _pool()
    _running(kv, "x", 3, arrival=0)
    _running(kv, "o", 5, arrival=1)
    assert _preempt(kv, "x", _step(kv, "x", 3 * PAGE_SIZE).reason.pages_short, lambda rid: rid == "o").to_drop == ["o"]
    _drop(kv, "o")
    assert _step(kv, "x", 3 * PAGE_SIZE).ok
    _request(kv, "g", 1, arrival=3, guaranteed=True)
    assert _ready(kv, "g") and not _admitted(kv, "o")
    _remove(kv, "x")

    assert _admitted(kv, "o") and kv.pool.allotments["g"].remaining == 5, "o waited for the pages g hasn't written"
    assert _step(kv, "o", 5 * PAGE_SIZE).ok
    kv.land_rebuild("o")
    victims = _preempt(kv, "g", _step(kv, "g", 5 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True)
    assert victims.to_drop == ["o"], "g couldn't take back what o borrowed"


def test_a_guaranteed_request_whose_borrower_cant_move_yet_lends_nothing_more_until_it_takes_back():
    """o borrowed what g hasn't written, and has a step in flight when g needs the pages, so g waits holding its
    allotment. Had lending gone on, o and newer prompts would have taken the room as it came free, and g would have
    waited for o to finish. o instead runs short at its next page and waits too, and g moves it."""
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    assert _step(kv, "o", 3 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"
    short = _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short
    kv._streams["o"]["main"].step_in_flight = True
    assert _preempt(kv, "g", short, droppable=lambda rid: True).waits
    kv._streams["o"]["main"].step_in_flight = False
    _runner(kv).readmit("g", NODE)
    _request(kv, "p", 1, arrival=2)

    assert not _ready(kv, "p"), "p borrowed what g waits to take back"
    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: True).waits
    _runner(kv).readmit("o", NODE)
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["o"], "g waited for o to finish"
    _drop(kv, "o")
    assert _admitted(kv, "g") and _step(kv, "g", 4 * PAGE_SIZE).ok


def test_a_guaranteed_request_that_waits_to_take_back_goes_ahead_of_an_older_one_that_borrows():
    """g's first grant needs pages o borrowed, and o has a step in flight, so g waits. o's move frees the page, and y,
    older, runs short too. Nothing more is lent until g has its page, so y waits, and g starts within its footprint."""
    kv = _pool()
    _running(kv, "o", 3, arrival=0, decodes=8 * PAGE_SIZE)
    _running(kv, "y", 2, arrival=1, decodes=8 * PAGE_SIZE)
    _request(kv, "g", 1, arrival=2, guaranteed=True)
    assert _ready(kv, "g")
    assert _step(kv, "o", 5 * PAGE_SIZE).ok, "o ran short with the pages it needs free in g's allotment"
    short = _step(kv, "g", PAGE_SIZE).reason.pages_short
    kv._streams["o"]["main"].step_in_flight = True
    assert _preempt(kv, "g", short, droppable=lambda rid: rid != "y").waits
    kv._streams["o"]["main"].step_in_flight = False
    _runner(kv).readmit("g", NODE)
    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: rid != "y").waits
    _runner(kv).readmit("o", NODE)
    assert not _admitted(kv, "g")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["o"]
    _drop(kv, "o")
    assert kv.admission._kept == {"g": 1}
    assert _preempt(kv, "y", _step(kv, "y", 8 * PAGE_SIZE).reason.pages_short, lambda rid: False).waits
    _runner(kv).readmit("y", NODE)

    assert _admitted(kv, "g") and _step(kv, "g", 5 * PAGE_SIZE).ok, "g waited for y, which waits for g's pages"


def test_a_guaranteed_request_is_admitted_against_what_moving_preemptible_requests_frees():
    """g1's footprint doesn't fit in the free pages, but it can take back every page x holds. g2's footprint fits only
    in what g1 was allotted, which nothing can take back."""
    kv = _pool()
    _running(kv, "x", 5, arrival=0)
    _request(kv, "g1", 2, arrival=1, guaranteed=True)
    _request(kv, "g2", 2, arrival=2, guaranteed=True)

    assert _ready(kv, "g1"), "g1 waited for x, whose pages it can take back"
    assert not _ready(kv, "g2"), "g2 was admitted into pages g1 was allotted"


def test_a_guaranteed_request_waiting_for_admission_counts_what_moves_free_under_the_lock(monkeypatch):
    """g's room walks the streams of every preemptible request, and `grew_since` read it without the lock. The GPU
    thread opens a label in those streams during an admit, so the walk could raise "dictionary changed size during
    iteration" on the main thread."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "x", 4, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    _running(kv, "p", 3, arrival=1)
    _request(kv, "g", 2, arrival=2, guaranteed=True)
    assert not _ready(kv, "g")
    locked, frees = [], Pool.frees
    monkeypatch.setattr(Pool, "frees", lambda pool, rids: locked.append(kv._lock._is_owned()) or frees(pool, rids))
    assert _step(kv, "p", 1).ok

    _runner(kv).admit_waiting(lambda rid, node: None)

    assert locked and all(locked), "the walk over the preemptible requests' streams ran without the lock"


def test_a_passer_that_holds_an_allotment_is_refused_without_a_walk_by_a_mark_that_never_grows(monkeypatch):
    """A request that holds an allotment is refused while passing whatever the room. Its mark still measured the
    room of its class, which for g walks every preemptible request's pages, and grew whenever that room did."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "o", 3, arrival=0)
    _running(kv, "g", 1, arrival=1, guaranteed=True)
    assert _step(kv, "o", 3 * PAGE_SIZE).ok
    kv._streams["o"]["main"].step_in_flight = True
    assert _preempt(kv, "g", _step(kv, "g", 4 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True).waits
    walks, frees = [], Pool.frees
    monkeypatch.setattr(Pool, "frees", lambda pool, rids: walks.append(rids) or frees(pool, rids))

    mark = kv.reserve_past("g", NODE, WALK, None)
    _remove(kv, "o")

    assert not walks and not kv.grew_since(mark), "g's refusal walked the pool, or its mark grew"


@pytest.mark.usefixtures("backend")
def test_an_admission_pass_that_changed_nothing_walks_no_preemptible_request(monkeypatch):
    """g's room walks the streams of every preemptible request, and each pass walked them again for g and for each
    guaranteed passer: 67 us at 256 pages and 984 us at 4,096 per mark, under the lock the GPU thread allocates in."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "x", 4, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    _running(kv, "p", 3, arrival=1)
    for rid, arrival in (("g", 2), ("g2", 3)):
        _request(kv, rid, 2, arrival=arrival, guaranteed=True)
        assert not _ready(kv, rid)
    walks, frees = [], Pool.frees
    monkeypatch.setattr(Pool, "frees", lambda pool, rids: walks.append(rids) or frees(pool, rids))

    _runner(kv).admit_waiting(lambda rid, node: None)

    assert not walks, f"a pass that changed nothing walked the preemptible requests {len(walks)} times"


def test_a_guaranteed_request_waiting_for_admission_reads_the_room_and_the_walk_under_one_lock(monkeypatch):
    """`grew_since` read the room without the lock and then walked the preemptible requests under it, so a page freed
    on the GPU thread between the two was counted in both."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    kv = _pool()
    _running(kv, "x", 4, arrival=0, guaranteed=True, decodes=PAGE_SIZE)
    _running(kv, "p", 3, arrival=1)
    _request(kv, "g", 2, arrival=2, guaranteed=True)
    assert not _ready(kv, "g")
    (refusal,) = _runner(kv).refusals()
    locked, room = [], Pool.room
    monkeypatch.setattr(Pool, "room", lambda pool: locked.append(kv._lock._is_owned()) or room(pool))

    kv.grew_since(refusal.mark)

    assert locked and all(locked), "the room was read outside the lock the walk takes"


def test_a_passer_borrows_what_a_guaranteed_request_lends_but_none_of_the_pages_kept_for_the_head():
    kv = _pool()
    _running(kv, "g", 2, arrival=0, guaranteed=True)
    _request(kv, "h", 9, arrival=1)
    assert not _admitted(kv, "h")
    _request(kv, "p", 5, arrival=2, decodes=1)
    assert _ready(kv, "p"), "p passed h only into room no allotment counts"
    _remove(kv, "p")
    _request(kv, "q", 3, arrival=3, decodes=1)

    assert kv.admission._kept == {"h": 6} and not _ready(kv, "q"), "q borrowed the pages p left kept for h"


def test_a_request_no_move_can_free_borrows_nothing():
    """u can be neither dropped nor moved to a host, so it is guaranteed, and whatever it borrowed could never be
    taken back. Past its footprint it takes only the room."""
    kv = _pool()
    _running(kv, "g", 1, arrival=0, guaranteed=True)
    _running(kv, "u", 1, arrival=1, rebuildable=False, decodes=PAGE_SIZE)
    _running(kv, "x", 3, arrival=2)
    assert _step(kv, "u", PAGE_SIZE).ok

    assert not _step(kv, "u", 1).ok, "u borrowed what g lends"


def test_a_page_an_earlier_row_gives_back_is_no_release():
    """Run row by row, a step admits each row as a step of its own and rolls back the rows ahead of one that fails,
    after that row has rolled back. r's grant counted the page a then gave back as room it had seen, took it, and a's
    retry ran short, which would move r for nothing."""
    kv = _pool()
    _running(kv, "a", 4, arrival=0)
    _running(kv, "r", 5, arrival=1)
    rows = {rid: (KVStep(segments=(Segment(rid, "main", 1),)), _ctx(rid)) for rid in ("a", "r")}
    assert kv.admit(*rows["a"]).ok
    outcome = kv.admit(*rows["r"])
    kv.rollback_admit(*rows["r"])
    kv.rollback_admit(*rows["a"])

    _preempt(kv, "r", outcome.reason.pages_short, droppable=lambda rid: False)

    assert _step(kv, "a", 1).ok, "r took the page a's rollback gave back, so a's retry ran short"


def test_the_host_counts_as_room_only_the_cached_pages_place_can_evict():
    """A host fetch holds a run of cached pages that starts below the root, and eviction takes leaves only, so the
    pages above that run stay. Counting those pages as room would send a victim to a host that can't take
    it."""
    cpu = host._HostPool(6)
    cached, keys = cpu.arena.acquire(4), [bytes([i]) * 32 for i in range(4)]
    cpu.index.insert_run(keys, cached, None)
    cpu.arena.release(cached)
    cpu.retain_run(keys[2:])
    room = cpu.room()

    assert cpu.place("v", "main", (GroupPages(list(range(room))),), [], position=0) is not None, (
        f"the host counted {room} pages of room and couldn't place them"
    )


def test_room_the_host_set_aside_stays_when_a_host_fetch_holds_the_cached_pages_it_counted():
    """The host set a request's room aside out of cached pages, and a host fetch then held them, leaving the room
    at -3 and the request with no way off the device."""
    cpu = host._HostPool(6)
    cached, keys = cpu.arena.acquire(4), [bytes([i]) * 32 for i in range(4)]
    cpu.index.insert_run(keys, cached, None)
    cpu.arena.release(cached)
    assert cpu.reserve("r", 5)
    cpu.free_reserved()

    cpu.retain_run(keys)

    assert cpu.room() >= 0 and cpu.place("r", "main", (GroupPages(list(range(5))),), [], position=0) is not None, (
        "a host fetch held the pages set aside for r's move"
    )


def test_room_the_host_set_aside_stays_when_a_host_fetch_holds_the_cached_pages_a_reload_left():
    """A reload gave its keyed host pages back to the host index, where they count as room without being free, and a
    host fetch then held them, leaving the room at -3 until the next request reserved."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(6)
    _running(kv, "r", 3, arrival=0, keyed=list(range(3 * PAGE_SIZE)), rebuildable=False)
    _running(kv, "s", 3, arrival=1, rebuildable=False)
    assert _offload(kv, "r")
    keys = kv._cpu_pool.offloaded["r"]["main"].keys
    assert kv.reload("r")

    kv._cpu_pool.retain_run(keys)

    assert kv._cpu_pool.room() >= 0, "a host fetch held the pages set aside for r's and s's moves"


def test_the_page_check_catches_a_host_page_counted_as_room_that_eviction_cant_free():
    """The host's room counts the evictable set its arena keeps current, so a page counted there that eviction
    can't free would send a victim to a host that can't take it."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    kv.assert_pages_conserved()
    kv._cpu_pool.index.evictable().add(0)

    with pytest.raises(AssertionError, match="eviction reaches 0 of the 1 pages"):
        kv.assert_pages_conserved()


def test_the_page_check_catches_a_request_on_the_host_that_kept_a_device_page():
    """A request waiting on the host holds no page on the device. A move that copied only some of its
    pages would leave the request holding a device page, which the debug page check raises on."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    short = _step(kv, "r", 1).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).to_host == ["v"]
    _offload(kv, "v")
    assert "v" in kv.admission.asks and kv.is_offloaded("v")
    kv.assert_pages_conserved()
    kv._streams["v"]["main"].page_indices = kv._arena.acquire(1)

    with pytest.raises(AssertionError, match="v waits on the host, holding pages"):
        kv.assert_pages_conserved()


def test_an_older_request_on_the_host_returns_before_a_newer_one():
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 4, arrival=1)
    _running(kv, "a", 3, arrival=2)
    _running(kv, "b", 3, arrival=3)
    short = _step(kv, "r", 4 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "r", short, droppable=lambda rid: False).to_host == ["b", "a"]
    _offload(kv, "b")
    _offload(kv, "a")
    assert sorted(_returns(kv)) == ["a", "b"] and not kv.pool.allotments.keys() & {"a", "b"}, (
        "a victim kept its allotment"
    )

    _remove(kv, "r")

    assert _runner(kv).admit_waiting(lambda rid, node: None) == [(NODE, "a"), (NODE, "b")], "b returned ahead of a"
    assert _ready(kv, "a") and kv.pool.allotments["a"].remaining == 1, "a didn't reserve its reload and a page"
    assert _ready(kv, "b") and not _returns(kv)


def _back_from_the_host_and_short(kv) -> int:
    """z moves to the host for x, comes back beside y once x finishes, and grows until the pool is full. Returns how
    many pages z is short."""
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "x", 3, arrival=0)
    _running(kv, "y", 5, arrival=1)
    _running(kv, "z", 2, arrival=3)
    assert _preempt(kv, "x", _short(kv, "x"), droppable=lambda rid: False) == Victims(["z"], [], [])
    _offload(kv, "z")
    _remove(kv, "x")
    assert _ready(kv, "z"), "z didn't come back once its pages and a page fit"
    while (outcome := _step(kv, "z", PAGE_SIZE)).ok:
        pass
    return outcome.reason.pages_short


def test_a_request_back_from_the_host_and_short_again_waits_there_for_its_shortage():
    """A request came back from the host once its pages and one more page fit, and its next page found no room. It
    moves to the host again, and comes back only once its history and that page fit, not into the room it freed."""
    kv = _pool()
    short = _back_from_the_host_and_short(kv)

    assert _preempt(kv, "z", short, droppable=lambda rid: False) == Victims(["z"], [], [])
    _offload(kv, "z")

    assert not _admitted(kv, "z"), "z came straight back into the room it freed"
    _remove(kv, "y")
    assert _ready(kv, "z") and _step(kv, "z", PAGE_SIZE).ok


def test_a_request_back_from_the_host_moves_again_for_an_older_request_waiting_in_the_queue():
    """A request that came back waited for its shortage holding its pages, while an older request waited in the
    queue for room those pages would make. The queue admits the older request first, so neither was admitted."""
    kv = _pool()
    short = _back_from_the_host_and_short(kv)
    _request(kv, "p", 3, arrival=2)
    assert not _ready(kv, "p")
    # another request's pages fill the host while z runs short
    filled = kv._cpu_pool.arena.acquire(kv._cpu_pool.room())
    assert _preempt(kv, "z", short, droppable=lambda rid: False).waits
    kv._cpu_pool.arena.release(filled)
    _runner(kv).readmit("z", NODE)

    assert _make_room(kv, droppable=lambda rid: False) == Victims(["z"], [], []), (
        "z waited for its shortage behind p, which waits for z's pages"
    )
    _offload(kv, "z")
    assert _ready(kv, "p"), "p didn't get the room z made"


def _rebuilt(kv) -> None:
    """``v``, dropped for ``o``, is rebuilt beside ``a``, which arrived before it."""
    _running(kv, "o", 4, arrival=0)
    _running(kv, "v", 2, arrival=2)
    assert _step(kv, "o", 4 * PAGE_SIZE).ok
    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    _request(kv, "a", 4, arrival=1)
    _remove(kv, "o")
    assert _ready(kv, "a") and _admitted(kv, "v")
    assert _step(kv, "v", 2 * PAGE_SIZE).ok
    kv.land_rebuild("v")


def test_a_request_back_from_a_drop_is_still_a_victim_for_an_older_request():
    kv = _pool()
    _rebuilt(kv)
    assert _step(kv, "v", 1).ok
    while (outcome := _step(kv, "a", PAGE_SIZE)).ok:
        pass

    victims = _preempt(kv, "a", outcome.reason.pages_short, droppable=lambda rid: True)

    assert "v" in (*victims.to_host, *victims.to_drop, *victims.to_ask), "v held back pages an older request needed"


def test_a_rebuilt_request_isnt_dropped_again_until_it_writes_a_token():
    """A rebuilt request lands as the newest request holding pages, so the next older request that ran short dropped
    it again before it kept a token, and the whole rebuild was wasted. With requests going around more than once,
    that could repeat for as long as older requests ran short."""
    kv = _pool()
    _rebuilt(kv)
    while (outcome := _step(kv, "a", PAGE_SIZE)).ok:
        pass

    victims = _preempt(kv, "a", outcome.reason.pages_short, _droppable(kv))

    assert "v" not in (*victims.to_host, *victims.to_drop, *victims.to_ask), "v's rebuild was thrown away unused"
    assert victims.waits, "a took room that v's next step needs"
    assert _step(kv, "v", 1).ok, "v's first step after its rebuild ran short"


def _droppable(kv):
    """Whether the KV allows a drop, as the worker asks through the engine."""
    return lambda rid: kv.check_drop(rid, kv._laid_out_tokens(rid)) is None


def test_an_older_request_short_of_pages_moves_a_rebuilt_one_to_the_host_rather_than_itself():
    """A rebuilt request was held back from every move until it wrote a token, though a move to the host keeps its
    rebuilt KV. An older request that ran short then copied itself to the host for the newer one."""
    kv = _pool()
    _rebuilt(kv)
    kv._cpu_pool = host._HostPool(16)
    while (outcome := _step(kv, "a", PAGE_SIZE)).ok:
        pass

    victims = _preempt(kv, "a", outcome.reason.pages_short, _droppable(kv))

    assert victims == Victims(["v"], [], []), "a moved itself to the host for a newer request"


def test_a_rebuilt_request_back_from_the_host_gives_back_its_allotment_before_it_reloads():
    """The hold read the tokens written past the rebuild, which an offload sets to 0 until the reload. A rebuilt
    request that had moved to the host and been let back in then held its allotment against every older request
    until it reloaded."""
    kv = _pool()
    _rebuilt(kv)
    kv._cpu_pool = host._HostPool(16)
    _offload(kv, "v")
    assert _admitted(kv, "v") and kv.residency("v") is Residency.ON_HOST
    while (outcome := _step(kv, "a", PAGE_SIZE)).ok:
        pass

    victims = _preempt(kv, "a", outcome.reason.pages_short, _droppable(kv))

    assert victims == Victims([], [], ["v"]), "v kept the allotment for a reload while an older request ran short"


def test_a_rebuilt_request_stays_undroppable_through_a_trip_to_the_host_until_it_writes():
    kv = _pool()
    _rebuilt(kv)
    kv._cpu_pool = host._HostPool(16)
    _offload(kv, "v")
    assert _ready(kv, "v")

    assert not _droppable(kv)("v"), "a drop would throw away the rebuild before it kept a token"
    assert _step(kv, "v", 1).ok
    assert _droppable(kv)("v"), "v stayed undroppable after writing past its rebuild"


def test_a_failed_reload_puts_a_request_back_from_the_host_on_the_host_again():
    """`Engine.reload_request` undoes a partial reload by offloading what it reloaded, which the KV's offload must not
    refuse for a request that came back from the host."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "o", 5, arrival=0)
    _running(kv, "z", 3, arrival=1)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: False) == Victims(["z"], [], [])
    _offload(kv, "z")
    _remove(kv, "o")
    assert _admitted(kv, "z")
    refusing = SimpleNamespace(
        supports_eviction=True, residency=lambda rid: Residency.ON_HOST, can_reload=lambda rid: True,
        reload=lambda rid: False,
    )
    engine = Engine.__new__(Engine)
    engine._tp_follower_nodes, engine._submodules = set(), {NODE: SimpleNamespace(resources={"kv": kv, "x": refusing})}

    assert not engine.reload_request(NODE, "z")
    assert kv.residency("z") is Residency.ON_HOST, "z stayed resident in one pool and on the host in the other"


@pytest.mark.parametrize("decides", [False, True], ids=["a pool that doesn't decide", "an offload no victim chose"])
def test_an_offload_outside_preemption_reloads_as_before(decides):
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    kv.admission.decides = decides
    _running(kv, "r", 5, arrival=1)
    _request(kv, "w", 8, arrival=0)
    _ready(kv, "w")
    remaining = kv.pool.allotments.get("r", Allotment(0)).remaining

    assert _offload(kv, "r") == 5 and "r" not in _returns(kv)

    assert kv.can_reload("r") and kv.reload("r"), "r waited to return behind w"
    assert kv.pool.allotments.get("r", Allotment(0)).remaining == remaining, (
        "the reload changed r's allotment"
    )


def test_a_guaranteed_request_is_never_moved_to_the_host():
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 3, arrival=0)
    _running(kv, "g", 4, arrival=1, guaranteed=True)
    short = _step(kv, "r", 4 * PAGE_SIZE).reason.pages_short

    victims = _preempt(kv, "r", short, droppable=lambda rid: False)

    assert "g" not in victims.to_host, "a guaranteed request was moved to the host"


@pytest.mark.parametrize("host_pages, guaranteed", [(None, True), (1, True), (64, False)], ids=[
    "no host pool", "a host pool short of its prompt", "a host pool with room",
])
def test_a_request_no_drop_can_free_reserves_its_footprint_only_when_the_host_cant_set_it_aside(
    host_pages, guaranteed,
):
    """qwen3_asr_realtime's sessions can't be rebuilt, since the model declares no rebuild policy. Reserving each
    one's whole decode cap fits 29 of its 64 sessions, though a host pool could take any of them back."""
    kv = _pool()
    kv._cpu_pool = None if host_pages is None else host._HostPool(host_pages)
    _request(kv, "r", 2, arrival=0, rebuildable=False)

    assert _ready(kv, "r")
    assert ("r" in kv.pool.guaranteed, kv.pool.allotments["r"].pages) == (guaranteed, 6 if guaranteed else 2), (
        "the class didn't follow the room the host can set aside"
    )
    assert host_pages is None or kv._cpu_pool.reserved == ({} if guaranteed else {"r": 2})


def test_a_request_that_refuses_drops_without_a_host_turns_guaranteed_when_it_asks_again():
    kv = _pool()
    assert kv._cpu_pool is None
    _running(kv, "x", 5, arrival=0)
    _request(kv, "r", 2, arrival=1)
    assert _ready(kv, "r") and kv._overrides["r"].rebuildable

    kv.refuse_drops("r")
    assert not kv._overrides["r"].rebuildable and "r" not in kv.pool.guaranteed
    kv.unreserve("r")
    assert "r" not in kv.pool.allotments and kv.admission.asks["r"] == 2
    _remove(kv, "x")
    _runner(kv).readmit("r", NODE)

    assert _ready(kv, "r")
    assert "r" in kv.pool.guaranteed and kv.pool.allotments["r"].pages == 6


@pytest.mark.parametrize("rebuildable", [False, True])
def test_refuse_drops_only_covers_the_move_when_rebuildability_changes(monkeypatch, rebuildable):
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 2, arrival=0, rebuildable=rebuildable)
    cover_move = Mock(wraps=kv.admission.cover_move)
    monkeypatch.setattr(kv.admission, "cover_move", cover_move)

    kv.refuse_drops("r")
    kv.refuse_drops("r")

    assert cover_move.call_count == int(rebuildable)
    assert not kv._overrides["r"].rebuildable and "r" not in kv.pool.guaranteed
    assert kv.pool.allotments["r"].pages == 2 and kv._cpu_pool.reserved == {"r": 2}


def test_a_victim_that_can_be_rebuilt_never_moves_into_room_set_aside_on_the_host():
    kv = _pool()
    kv._cpu_pool = host._HostPool(4)
    _running(kv, "o", 3, arrival=0)
    _running(kv, "r", 2, arrival=1, rebuildable=False)
    _running(kv, "v", 3, arrival=2)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok
    short = _step(kv, "o", PAGE_SIZE).reason.pages_short

    assert _preempt(kv, "o", short, droppable=lambda rid: True) == Victims([], ["v"], []), (
        "v moved into the host room set aside for r"
    )


def test_a_request_no_drop_can_free_moves_into_its_own_room_on_a_full_host():
    kv = _pool()
    kv._cpu_pool = host._HostPool(4)
    _running(kv, "o", 4, arrival=0)
    _running(kv, "r", 2, arrival=1, rebuildable=False)
    _running(kv, "x", 2, arrival=2)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "o", _step(kv, "o", PAGE_SIZE).reason.pages_short, droppable=lambda rid: False) == (
        Victims(["x"], [], [])
    )
    assert _offload(kv, "x")
    while (outcome := _step(kv, "o", PAGE_SIZE)).ok:
        pass

    victims = _preempt(kv, "o", outcome.reason.pages_short, droppable=lambda rid: False)

    assert victims == Victims(["r"], [], []) and _offload(kv, "r"), "r had no way off the device once the host was full"


def test_the_host_sets_room_aside_when_a_request_is_admitted_and_not_while_it_waits():
    """Room set aside at a request's first ask held host room for requests still waiting in the queue."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "x", 9, arrival=0)
    _request(kv, "r", 2, arrival=1, rebuildable=False)
    assert not _ready(kv, "r")
    assert kv._cpu_pool.reserved == {}, "r held room on the host while it waited in the queue"

    _remove(kv, "x")

    assert _ready(kv, "r") and kv._cpu_pool.reserved == {"r": 2}, "the host didn't set room aside for r's prompt"


def test_a_request_whose_admission_is_undone_waits_with_no_room_set_aside_on_the_host():
    """A request is admitted in every pool it asks or in none, so a pool that admitted it gives the allotment back
    when another can't."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _request(kv, "r", 2, arrival=0, rebuildable=False)
    assert _ready(kv, "r")

    kv.unreserve("r")

    assert kv._cpu_pool.reserved == {}, "r held room on the host while it waited for another pool"


def test_a_victim_that_holds_nothing_waits_with_no_room_set_aside_on_the_host():
    """A victim admitted but not yet run gave back its allotment and kept its room on the host, so r's next page found
    the host full and r was short of a guarantee it didn't need."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(4)
    _running(kv, "o", 6, arrival=0)
    _running(kv, "r", 2, arrival=1, rebuildable=False)
    _request(kv, "a", 2, arrival=2, rebuildable=False)
    assert _ready(kv, "a") and kv._cpu_pool.reserved == {"r": 2, "a": 2}

    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: False).to_ask == ["a"]

    assert "a" not in kv._cpu_pool.reserved and _step(kv, "r", PAGE_SIZE).ok, (
        "a held room on the host while it waited in the queue"
    )


def test_the_room_the_host_sets_aside_grows_with_each_page_a_request_takes():
    """qwen3_asr_realtime's sessions each set their whole decode cap aside on the host at their first ask, so few of
    them got room, and the host's prefix tier was left little."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 2, arrival=0, rebuildable=False)

    assert _step(kv, "r", PAGE_SIZE).ok

    assert kv._cpu_pool.reserved == {"r": 3}, "the room set aside isn't the pages r holds"


def test_the_host_counts_no_room_set_aside_once_a_request_that_moved_into_it_reloads_and_is_removed(monkeypatch):
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=0, rebuildable=False)
    assert _step(kv, "r", PAGE_SIZE).ok and kv._cpu_pool.reserved == {"r": 3}
    assert _offload(kv, "r") == 3 and kv._cpu_pool._unmoved == 0
    assert kv.can_reload("r") and kv.reload("r")

    _remove(kv, "r")

    assert kv._cpu_pool._unmoved == 0, "the host still counts room set aside for a request that is gone"


def test_a_request_the_full_host_cant_cover_turns_guaranteed_at_that_page_and_is_counted(caplog):
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=0, rebuildable=False)
    # s sets aside the host's last page
    _running(kv, "s", 1, arrival=1, rebuildable=False)
    assert "r" not in kv.pool.guaranteed and kv._cpu_pool.reserved == {"r": 2, "s": 1}

    assert _step(kv, "r", PAGE_SIZE).ok

    assert "r" in kv.pool.guaranteed and kv._cpu_pool.reserved == {"s": 1}, "r took a page its move had no room for"
    assert kv._cpu_pool.guaranteed == 1 and "no room to set aside for r's move" in caplog.text
    for _ in range(3):
        assert _step(kv, "r", PAGE_SIZE).ok, "r turned guaranteed without reserving what it grows into"


def test_a_request_the_full_host_turns_guaranteed_before_it_adopts_its_lease_grows_within_its_allotment():
    """`cover_move` left the lease's lent pages out of the allotment it guaranteed, and the admit that converts the
    lease took them off again, so x took room g's guarantee covered."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(4)
    tokens = list(range(3 * PAGE_SIZE))
    _running(kv, "h", 2, arrival=0, keyed=tokens[:2 * PAGE_SIZE])
    main = StreamLayout(spans=(PrefixSpan(3 * PAGE_SIZE, 3 * PAGE_SIZE, WALK),), growth=(("decode", 1),), keyed_spans=1)
    other = StreamLayout(spans=(PrefixSpan(PAGE_SIZE, PAGE_SIZE, "other"),), growth=(("decode", 1),))
    _runner(kv).ingest_request("g", {"kv": KVReqConfig(
        prefix_keys={"main": _keys(tokens)}, kv_layout={"main": main, "other": other},
        needed_labels_per_node_walk={(NODE, WALK): ["main"], (NODE, "other"): ["other"]},
        loop_caps={"decode": 2 * PAGE_SIZE}, rebuildable=False,
    )}, 1)
    assert _ready(kv, "g")
    inputs = ARNodeInputs(input_seq_len=3 * PAGE_SIZE)
    kv.apply_cached_prefix("g", NODE, WALK, inputs, kv.resolve_cached_prefix("g", NODE, WALK, inputs))
    assert kv._streams["g"]["main"].lent == set(kv._streams["g"]["main"].lease.pages())
    # the third page is one the host can't cover
    for _ in range(3):
        assert _step(kv, "g", PAGE_SIZE, label="other", walk="other").ok
    assert "g" in kv.pool.guaranteed
    assert _step(kv, "g", PAGE_SIZE).ok
    _running(kv, "x", kv.pool.room(), arrival=2)

    for _ in range(2):
        assert _step(kv, "g", PAGE_SIZE).ok, "g ran short of pages its guarantee covered"


def test_a_request_neither_the_host_nor_the_device_can_cover_is_short_of_its_footprint_and_can_still_move():
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=1, rebuildable=False)
    _running(kv, "s", 1, arrival=2, rebuildable=False)
    _running(kv, "x", 6, arrival=3)

    outcome = _step(kv, "r", PAGE_SIZE)

    # the 4 pages it grows into, less the 1 page of room
    assert not outcome.ok and outcome.reason.pages_short == 3, "r took a page its move had no room for"
    # the refusal read as one page asked of a room that had it
    assert "available 1 " in outcome.reason.message and "turns guaranteed, which needs 3 pages more than the room" in (
        outcome.reason.message
    )
    assert _preempt(kv, "r", 3, droppable=lambda rid: False) == Victims(["r"], [], []) and _offload(kv, "r"), (
        "r had no way off the device"
    )


def test_a_pre_admit_due_a_host_reservation_is_refused_for_it_and_not_for_a_guarantee():
    """A pre-admit grows no host reservation, so `cover_move` refuses it whenever one is due, though the host and
    the device have room. Its refusal said the host had none and the request turned guaranteed."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 2, arrival=0, rebuildable=False)

    outcome = kv._alloc("r", "main", 2 * PAGE_SIZE + 1, undoable=True)

    assert not outcome.success and "its host reservation has to grow" in outcome.error.message
    assert "turns guaranteed" not in outcome.error.message and "r" not in kv.pool.guaranteed


def test_a_request_short_of_its_guarantee_returns_from_the_host_while_newer_guaranteed_prompts_keep_arriving():
    """r moved itself to the host, short of its guarantee, and asks to return with its whole footprint. Each newer
    guaranteed prompt started in the room the last one left, so r waited until it timed out."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=1, rebuildable=False)
    _running(kv, "s", 1, arrival=2, rebuildable=False)
    _running(kv, "x", 6, arrival=3)
    assert _preempt(kv, "r", _step(kv, "r", PAGE_SIZE).reason.pages_short, droppable=lambda rid: False) == (
        Victims(["r"], [], [])
    )
    assert _offload(kv, "r")

    finished = "x"
    for arrival in range(4, 24):
        _remove(kv, finished)
        finished = f"g{arrival}"
        _request(kv, finished, 1, arrival, guaranteed=True)
        _runner(kv).admit_request(finished, NODE, WALK)
        if _admitted(kv, "r"):
            break

    assert "r" in kv.pool.allotments, "r waited on the host while newer guaranteed prompts kept passing it"


def test_a_waiting_request_the_full_host_turns_guaranteed_is_admitted_against_what_it_can_take_back():
    """p asks the host to set room aside for its prompt only once z2's drop has made room for that prompt. The host
    has none, so p turns guaranteed and asks for its whole footprint, which z2's pages don't cover. Its room counts
    what moving z1 would free, which it takes back as it writes."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(1)
    _running(kv, "o", 2, arrival=0)
    _running(kv, "z1", 4, arrival=2)
    _running(kv, "z2", 4, arrival=3)
    # z1 waits for more than z2's drop frees, so its return doesn't take that room first
    for rid, tokens in (("z2", 1), ("z1", 5 * PAGE_SIZE)):
        short = _step(kv, rid, tokens).reason.pages_short
        assert _preempt(kv, rid, short, droppable=lambda rid: False).waits
        _runner(kv).readmit(rid, NODE)
    _request(kv, "p", 2, arrival=1, rebuildable=False)
    assert not _ready(kv, "p")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["z2"]
    _drop(kv, "z2")

    assert _admitted(kv, "p") and "p" in kv.pool.guaranteed and kv.pool.allotments["p"].pages == 6, (
        "p waited for z1 to move once it turned guaranteed"
    )


def test_a_waiting_request_that_turns_guaranteed_as_one_victim_lands_isnt_admitted_short_by_the_next():
    """p asks for its 2-page prompt and moves z2 and z1. z1's move lands first and covers the prompt, but the host has
    no room for it, so p turns guaranteed and is admitted with its 6-page footprint. z2's move then covered the prompt
    again, and p was admitted, guaranteed, with 2 pages."""
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(0)
    _running(kv, "o", 7, arrival=0)
    _running(kv, "z1", 2, arrival=2)
    _running(kv, "z2", 1, arrival=3)
    for rid in ("z2", "z1"):
        short = _step(kv, rid, 1).reason.pages_short
        assert _preempt(kv, rid, short, droppable=lambda rid: False).waits
        _runner(kv).readmit(rid, NODE)
    _request(kv, "p", 2, arrival=1, rebuildable=False)
    assert not _ready(kv, "p")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["z2", "z1"]

    _drop(kv, "z1")
    assert _admitted(kv, "p") and "p" in kv.pool.guaranteed
    _drop(kv, "z2")

    assert kv.pool.allotments["p"].pages == 6, "p was admitted guaranteed with other than its footprint"


def test_a_waiting_request_that_turns_guaranteed_on_its_own_admission_isnt_admitted_short_by_its_next_victim(
    monkeypatch,
):
    """q's end grows the room to p's 2-page prompt, so the runner admits p, the host has no room to set aside for it,
    and p is admitted with its 6-page footprint. Its earmark still asked for the prompt, so z2's drop then admitted p,
    guaranteed, with 2 pages."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool(growth_room=False)
    kv._cpu_pool = host._HostPool(0)
    _running(kv, "o", 5, arrival=0)
    _running(kv, "z1", 2, arrival=2)
    _running(kv, "z2", 1, arrival=3)
    _running(kv, "q", 2, arrival=4)
    for rid in ("z2", "z1"):
        short = _step(kv, rid, 3 * PAGE_SIZE).reason.pages_short
        assert _preempt(kv, rid, short, droppable=lambda rid: False).waits
        _runner(kv).readmit(rid, NODE)
    _request(kv, "p", 2, arrival=1, rebuildable=False)
    assert not _ready(kv, "p")
    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["z2", "z1"]
    _remove(kv, "q")
    assert _admitted(kv, "p") and "p" in kv.pool.guaranteed

    _drop(kv, "z2")

    assert kv.pool.allotments["p"].pages == 6, "p was admitted guaranteed with other than its footprint"


class _StubHostRefusingB(host._HostPool):
    """Refuses stream ``b``, as a host whose room runs out partway through a move does."""

    def place(self, rid, label, *args, **kwargs):
        return None if label == "b" else super().place(rid, label, *args, **kwargs)


def _moved_in_part(kv) -> None:
    """o runs short, and v, whose stream ``b`` the host refuses, moves its other stream there for o."""
    kv._cpu_pool = _StubHostRefusingB(64)
    _running(kv, "o", 3, arrival=0)
    layout = StreamLayout(spans=(PrefixSpan(3 * PAGE_SIZE, 3 * PAGE_SIZE, WALK),), growth=(("decode", 1),))
    _runner(kv).ingest_request("v", {"kv": KVReqConfig(
        kv_layout={"main": layout, "b": StreamLayout(spans=(PrefixSpan(2 * PAGE_SIZE, 2 * PAGE_SIZE, WALK),))},
        needed_labels_per_node_walk={(NODE, WALK): ["main", "b"]}, loop_caps={"decode": 4 * PAGE_SIZE},
    )}, 1)
    assert _ready(kv, "v")
    step, ctx = KVStep(segments=(Segment("v", "main", 3 * PAGE_SIZE), Segment("v", "b", 2 * PAGE_SIZE))), _ctx("v")
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    assert _step(kv, "o", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "o", _short(kv, "o"), droppable=lambda rid: False) == Victims(["v"], [], [])
    assert _offload(kv, "v") and kv._streams["v"]["b"].pages()


def test_a_victim_the_host_took_only_part_of_keeps_its_allotment():
    """A victim whose second stream the host refused was still vacated, so it asked again for its footprint on top
    of the pages that stream held, and never came back even alone."""
    kv = _pool()
    _moved_in_part(kv)

    _remove(kv, "o")

    assert _ready(kv, "v"), "v, still holding b's pages, never came back even alone"


def test_a_victim_the_host_took_only_part_of_sets_what_it_freed_aside_for_the_request_it_moved_for():
    """`offload` settled such a victim with nothing freed, so the head of the queue could take the room its move
    made before the request it moved for grew into it."""
    kv = _pool()
    _moved_in_part(kv)
    _request(kv, "p", 3, arrival=2)

    _admitted(kv, "p")

    assert _step(kv, "o", 1).ok, "p took the room v's move made for o, and o ran short again"


def test_a_request_short_of_its_guarantee_asks_for_every_page_it_grows_into():
    """The host has no room to grow what it set aside for r, so r runs short of its guarantee: 4 pages past its
    allotment, of which the room covers 1. Counted as short of its grant's one page, r had s moved to the host for a
    page, and ran short of its guarantee again on its next step."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=0, rebuildable=False)
    _running(kv, "s", 1, arrival=1, rebuildable=False)
    _running(kv, "x", 6, arrival=2)
    outcome = _step(kv, "r", PAGE_SIZE)
    kv._streams["r"]["main"].step_in_flight = True

    victims = _preempt(kv, "r", outcome.reason.pages_short, droppable=lambda rid: False)

    assert victims == Victims([], [], [], waits=4, queued=True), (
        "r asked for its grant's page, not the 4 pages it grows into"
    )


def test_a_refused_step_gives_back_the_host_room_it_set_aside(monkeypatch):
    """#1585: in a 3-page pool, p0 takes the last page and p1's grant is refused. `cover_move` had already grown the
    host reservation of each by its new page, and the rollback kept both."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _manager(max_num_pages=4)
    kv.admission.local_loops = {"decode"}
    kv._cpu_pool = host._HostPool(6)
    _running(kv, "p0", 1, arrival=0, rebuildable=False, decodes=2 * PAGE_SIZE)
    _running(kv, "p1", 1, arrival=1, rebuildable=False, decodes=PAGE_SIZE)
    assert kv._cpu_pool.reserved == {"p0": 1, "p1": 1} and kv._arena.num_free == 1
    step, ctx = KVStep(segments=(Segment("p0", "main", 4), Segment("p1", "main", 4))), _ctx("p0", "p1")

    assert not kv.admit(step, ctx).ok
    assert kv._cpu_pool.reserved == {"p0": 2, "p1": 2}
    kv.rollback_admit(step, ctx)

    assert kv._cpu_pool.reserved == {"p0": 1, "p1": 1}, "the host still sets aside room for pages given back"
    assert kv._cpu_pool._unmoved == 2 and kv._arena.num_free == 1
    assert _step(kv, "p0", 4).ok and kv._cpu_pool.reserved == {"p0": 2, "p1": 1}


def test_a_refused_step_keeps_a_guarantee_the_full_host_forced_and_gives_back_the_host_room_it_set_aside(
    monkeypatch,
):
    """The host has no room for r's next page, so r turns guaranteed and gives up its host room, which s's next page
    then takes. s's grant is refused. The rollback gives back r's page and s's growth, and keeps r guaranteed with its
    footprint allotted."""
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    kv = _pool()
    kv._cpu_pool = host._HostPool(3)
    _running(kv, "r", 2, arrival=0, rebuildable=False)
    _running(kv, "s", 1, arrival=1, rebuildable=False)
    _running(kv, "x", 3, arrival=2)
    assert kv._cpu_pool.reserved == {"r": 2, "s": 1} and not kv.pool.guaranteed
    assert (kv._arena.num_free, kv.pool.unused, kv.pool.borrowable) == (4, 0, 0)
    step, ctx = KVStep(segments=(Segment("r", "main", PAGE_SIZE), Segment("s", "main", PAGE_SIZE))), _ctx("r", "s")

    assert not kv.admit(step, ctx).ok
    assert "r" in kv.pool.guaranteed and kv._cpu_pool.reserved == {"s": 2}
    kv.rollback_admit(step, ctx)

    allotments = kv.pool.allotments.values()
    assert kv._cpu_pool.reserved == {"s": 1} and kv._cpu_pool._unmoved == 1, "s kept the host room r gave up"
    assert "r" in kv.pool.guaranteed and kv._cpu_pool.guaranteed == 1
    r = kv.pool.allotments["r"]
    assert (r.pages, r.remaining, r.lends) == (6, 4, 4), "r's guarantee lost what it grows into"
    assert kv._arena.num_free == 4
    assert kv.pool.unused == sum(a.remaining for a in allotments) == 4
    assert kv.pool.borrowable == sum(a.lends for a in allotments) == 4
    assert _step(kv, "r", PAGE_SIZE).ok and kv._cpu_pool.guaranteed == 1, "r turned guaranteed again"
