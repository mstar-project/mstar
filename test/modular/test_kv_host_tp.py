"""Host pages under the prefix cache above one rank.

A hit names its pages on every rank, so the ranks have to keep handing out and evicting the same ones. Copies to and
from the host finish at another time on each rank. If a rank acted on its own copies, one could evict a page another
still kept, and the next hit would read another request's KV there. So rank 0 orders them for every rank.
"""

from __future__ import annotations

import random
import sys
from functools import partial
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from test_kv_host_index import _Event, _HostPool
from test_kv_prefix_tp import (
    NODE,
    PAGE_SIZE,
    WALK,
    _batch,
    _ctx,
    _engine,
    _ingest,
    _manager,
    _pages,
    _stub_transfer,  # noqa: F401
    _tokens,
)

import mstar.communication.wire_types  # noqa: F401  (registers the tags)
from mstar.communication import wire
from mstar.engine.resources.kv.config import KVStep
from mstar.engine.resources.step import Segment
from mstar.model.submodule_base import ARNodeInputs
from mstar.testing_utils.worker import make_scheduler
from mstar.utils.ipc_format import OffloadDelta, ScheduleTPNode


class _Copy(_Event):
    """A copy that moves its bytes only as it lands, the latest a stream could."""

    def __init__(self, stream: list, move):
        super().__init__()
        self._stream, self._move = stream, move
        stream.append(self)

    def synchronize(self):
        while not self.done:
            copy = self._stream.pop(0)
            copy._move()
            copy.done = True


class _LateHost(_HostPool):
    def __init__(self, pages: int, device: torch.Tensor):
        super().__init__(pages)
        self._device, self._host = device, torch.zeros(device.shape[0], pages, *device.shape[2:])
        self.reads, self.writes = [], []

    def _move(self, dst, at, src, of):
        dst[:, at] = src[:, of]

    def fetch(self, gpu_kv_cache, copies):
        return _Copy(self.reads, partial(self._move, self._device, copies.gpu, self._host, copies.cpu))

    def write(self, gpu_kv_cache, copies):
        self._written = partial(self._move, self._host, copies.cpu, self._device, copies.gpu)

    def record_write(self):
        return _Copy(self.writes, self._written)

    def hold_writes(self):
        pass


class _Ranks:
    """Two ranks of one node, each with host pages. ``step`` runs one step the way the worker does: rank 0 orders the
    copies, checks which requests are ready, leases and sends, and the follower replays its moves first."""

    def __init__(self, pages: int = 24, host_pages: int = 48):
        self.leader, self.follower = self.ranks = _manager(0, pages), _manager(1, pages)
        for kv in self.ranks:
            kv._cpu_pool = _LateHost(host_pages, kv.kv_cache.tensor)
            kv._arena.trail = kv._cpu_pool.arena.trail = (0, 0)
            kv._open_host_writes()
        self._sender, engine = _engine(self.leader), _engine(self.follower)
        self._sender._tp_leader_nodes, self._sender._resident_delta = {NODE}, OffloadDelta.new()
        self.leader.journal = partial(self._sender._journal, pool="kv")
        self._lockstep = make_scheduler(
            engine_manager=SimpleNamespace(get_engine=lambda node: engine), parallel_leader_nodes=set(),
        ).lockstep

    def ready(self, rid: str) -> bool:
        return self._sender._runner.admit_retrieve(rid, NODE, WALK).ready

    def send(self, rid: str | None = None) -> None:
        """Rank 0's next step for ``rid``, or one with no rows, and what the follower does before it builds it."""
        moves, trails = self._sender.take_resident_delta(), self._sender.page_trails(NODE)
        hits = {} if rid is None else self._sender.decide_cached_prefix(_batch(rid))
        rids = [] if rid is None else [f"wire-{rid}"]
        self._lockstep.enqueue_follow(wire.decode(wire.encode(ScheduleTPNode(
            NODE, WALK, rids, spec_seq=self._lockstep._last_delta_seq + 1, resident_delta=moves, prefix_hits=hits,
            page_trails=trails,
        ))))
        assert self._lockstep.settle_delta(caught_up=True)
        self._lockstep.pop_follow_head()

    def run(self, rid: str, prompt: list[int]) -> None:
        """Run ``rid``'s prompt on every rank, checking what its hit holds and writing the rest. The ranks refuse a
        step that runs short of pages alike."""
        self.send(rid)
        inputs, admitted = ARNodeInputs(input_seq_len=len(prompt)), set()
        for kv in self.ranks:
            prefix = kv.resolve_cached_prefix(rid, NODE, WALK, inputs)
            kv.apply_cached_prefix(rid, NODE, WALK, inputs, prefix)
            hit = 0 if prefix is None else prefix.tokens
            step = KVStep(segments=(Segment(rid, "main", len(prompt) - hit),))
            admitted.add(kv.admit(step, _ctx(rid)).ok)
            if admitted != {True}:
                continue
            kv.plan(step, _ctx(rid))
            pages, cells = _pages(kv, rid), kv.kv_cache.tensor[0]
            for at in range(0, len(prompt), PAGE_SIZE):
                mark = float(hash(tuple(prompt[:at + PAGE_SIZE])) % 9973)
                if at < hit:
                    assert (cells[pages[at // PAGE_SIZE]] == mark).all(), f"{rid} hit a page that holds other KV"
                cells[pages[at // PAGE_SIZE]] = mark
            kv.commit(step, _ctx(rid))
            kv.after_output_copy(step)
        assert len(admitted) == 1, "one rank refused a step the other ran"

    def serve(self, rid: str, prompt: list[int]) -> None:
        self.leader.order_host_copies()
        for kv in self.ranks:
            _ingest(kv, rid, prompt)
        self.wait(rid)
        self.run(rid, prompt)
        for kv in self.ranks:
            kv.remove_request(rid)

    def wait(self, rid: str) -> None:
        while not self.ready(rid):
            self.send()
            self.land(self.leader)
            self.leader.order_host_copies()

    def copy(self, kv) -> None:
        """Start the next piece of ``kv``'s copies to the host."""
        kv._host_writes._allowance.refill()
        kv.start_host_copy()

    def land(self, kv) -> None:
        for stream in (kv._cpu_pool.reads, kv._cpu_pool.writes):
            if stream:
                stream[-1].synchronize()

    def copy_all(self) -> None:
        """Copy everything queued to the host, on rank 0 alone, and have the follower file it too."""
        self.leader.order_host_copies()
        self.land(self.leader)
        while self.leader._host_writes.backlog:
            self.copy(self.leader)
            self.land(self.leader)
        self.leader.order_host_copies()
        self.send()

    def assert_alike(self) -> None:
        def held(kv):
            host, writes = kv._cpu_pool, kv._host_writes
            return {
                "the device's free pages": kv._arena.free_pages(), "the host's free pages": host.arena.free_pages(),
                "the device's index": _entries(kv._index), "the host's index": _entries(host.index),
                "the queue for the host": list(writes.queued),
                "the copies under way": {key: key in write.cancelled for key, write in writes._writing.items()},
                "the allotments": {rid: (a.pages, a.remaining) for rid, a in kv.pool.allotments.items()},
            }

        ours, theirs = map(held, self.ranks)
        for what, mine in ours.items():
            assert mine == theirs[what], f"the ranks differ in {what}"
        for kv in self.ranks:
            kv.assert_pages_conserved()


def _entries(index) -> dict:
    """Every entry's page, its parent and its place in the eviction order."""
    return {key: (page, index._parent[page], index._stamp[page]) for key, page in index._by_key.items()}


def _chat(seed: int, pages: int = 4) -> list[int]:
    return _tokens(pages * PAGE_SIZE + 3, seed)


def test_a_chat_comes_back_from_the_host_on_every_rank():
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._evict(24)
        assert not kv._index.num_pages()

    ranks.leader.order_host_copies()
    for kv in ranks.ranks:
        _ingest(kv, "b", _chat(1) + [7])
    ranks.wait("b")
    ranks.run("b", _chat(1) + [7])

    for kv in ranks.ranks:
        assert kv._streams["b"]["main"].chain.from_host == 4, "a rank computed pages the host had"
    ranks.assert_alike()


@pytest.mark.parametrize("behind", ["leader", "follower"])
def test_a_copy_one_rank_has_finished_is_dropped_on_both_when_its_page_is_evicted(behind):
    """Before the copy is filed, a rank can't tell whether the other's has landed."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.leader.order_host_copies()
    ranks.send()
    for kv in ranks.ranks:
        ranks.copy(kv)
        if kv is not getattr(ranks, behind):
            ranks.land(kv)
        kv._evict(1)

    ranks.copy_all()

    assert [kv._cpu_pool.cancelled for kv in ranks.ranks] == [1, 1]
    ranks.assert_alike()


def test_a_copy_back_waits_for_a_lease_the_other_ranks_dont_hold():
    """Beside a lease that no step has carried, rank 0 would pass over the leased pages as it evicts for the copy, and
    the other ranks, which replay the copy first, would evict them."""
    ranks = _Ranks(pages=12)
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._evict(4)
    ranks.serve("c", _chat(2))
    ranks.leader.order_host_copies()
    for kv in ranks.ranks:
        _ingest(kv, "e", _tokens(3, 3))
        _ingest(kv, "b", _chat(1) + [7])
        _ingest(kv, "d", _chat(2) + [7])
    assert ranks.ready("d")
    assert ranks.leader.lease_cached_prefix("d", NODE, WALK)

    assert not ranks.ready("b") and not ranks.leader._host_copies, "a copy started beside the lease"
    assert ranks.ready("e"), "a prompt the host has nothing of waited too"

    ranks.leader.release_cached_prefix("d", NODE, WALK)
    assert not ranks.ready("b") and ranks.leader._host_copies, "the lease was given back, and no copy started"
    ranks.send()
    ranks.assert_alike()


def test_a_reload_waits_for_a_lease_the_other_ranks_dont_hold():
    """It evicts too, so it waits as a copy back does."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.leader.order_host_copies()
    for kv in ranks.ranks:
        for rid, chat in ("b", 2), ("c", 1):
            _ingest(kv, rid, _chat(chat) + [7])
    ranks.wait("b")
    ranks.run("b", _chat(2) + [7])
    ranks.leader.order_host_copies()
    assert ranks.leader.offload("b") and ranks.leader.can_reload("b"), "no lease is about"

    assert ranks.ready("c") and ranks.leader.lease_cached_prefix("c", NODE, WALK)
    assert not ranks.leader.can_reload("b")

    ranks.leader.release_cached_prefix("c", NODE, WALK)
    assert ranks.leader.can_reload("b")


def test_a_taken_page_isnt_copied_before_the_step_that_wrote_it_has_run():
    ranks = _Ranks()
    kv = ranks.leader
    steps, ran = [], kv.after_output_copy
    kv.after_output_copy = steps.append
    ranks.serve("a", _chat(1))
    kv.order_host_copies()
    assert kv._host_writes.backlog and kv.start_host_copy() is None

    ran(steps[0])
    assert not kv._host_writes.backlog


def test_a_lease_rank_0_gives_back_leaves_every_rank_the_same_counts_and_queue():
    """b takes a's pages out of its allotment, and c leases the same pages as lent. Once b gives its lease back, c
    alone holds pages b paid for, so b's allotment loses them, on the follower too."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._cpu_pool.index.evict(48)  # so a page queued again would go to the host again
        _ingest(kv, "b", _chat(1) + [7])
        _ingest(kv, "c", _chat(1) + [8])
    assert ranks.ready("b") and ranks.ready("c")
    allotted = ranks.leader.pool.allotments["b"].pages
    for rid in "bc":
        assert ranks.leader.lease_cached_prefix(rid, NODE, WALK)

    ranks.leader.release_cached_prefix("b", NODE, WALK)
    ranks.leader.release_cached_prefix("c", NODE, WALK)
    ranks.send()

    assert ranks.leader.pool.allotments["b"].pages == allotted - 4
    ranks.assert_alike()


def test_a_prompt_that_disagrees_with_its_layout_loses_its_keys_on_every_rank_at_once():
    """Rank 0 can find that as it measures the prompt, with a lease no other rank has. It gives that one back, and the
    step drops the layout on every rank."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._cpu_pool.index.evict(48)  # so a page queued again would go to the host again
        _ingest(kv, "b", _chat(1) + [7])
        _ingest(kv, "c", _chat(1) + [8])
    longer = ARNodeInputs(input_seq_len=len(_chat(1)) + 2)
    assert ranks.ready("b") and ranks.ready("c")
    for rid in "bc":
        assert ranks.leader.lease_cached_prefix(rid, NODE, WALK)

    assert ranks.leader.resolve_cached_prefix("b", NODE, WALK, longer).tokens == 0
    for rid in "bc":
        ranks.leader.release_cached_prefix(rid, NODE, WALK)
    ranks.send()
    ranks.assert_alike()

    ranks.send("b")
    for kv in ranks.ranks:
        kv.apply_cached_prefix("b", NODE, WALK, longer, kv.resolve_cached_prefix("b", NODE, WALK, longer))
        assert kv._streams["b"]["main"].chain is None and kv._streams["b"]["main"].lease is None
    ranks.assert_alike()


def test_pages_a_full_host_has_no_room_for_leave_the_queue_on_every_rank():
    """The chat is longer than two pieces of copies, so what doesn't fit would wait at the front of the queue."""
    ranks = _Ranks(pages=40, host_pages=8)
    ranks.serve("a", _chat(1, pages=30))
    ranks.leader.order_host_copies()
    ranks.send()
    assert sum(len(write.keys) for write in ranks.leader._host_writes._in_flight) == 8
    assert len(ranks.leader._host_writes.queued) == 22, "the copies under way could make room"
    ranks.assert_alike()
    for kv in ranks.ranks:
        ranks.copy(kv)
    ranks.leader.order_host_copies()
    assert not ranks.leader._host_writes.backlog
    assert not ranks._sender.owes_moves(), "the followers get a message each step the pages wait"

    ranks.copy_all()

    assert not ranks.leader._host_writes.queued
    ranks.assert_alike()


def test_a_rank_whose_copy_to_the_host_fails_stops():
    """The other ranks file theirs, and a chat that comes back would read this rank's pages with nothing in them."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.leader.order_host_copies()
    ranks.leader._cpu_pool.write = lambda *args: 1 / 0

    with pytest.raises(SystemExit, match="Copying 4 cached pages to the host failed"):
        ranks.copy(ranks.leader)


def test_a_rank_whose_copy_back_from_the_host_fails_stops():
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._evict(24)
        _ingest(kv, "b", _chat(1) + [7])
    ranks.leader._cpu_pool.fetch = lambda *args: 1 / 0

    with pytest.raises(SystemExit, match="copying 4 cached pages back from the host failed"):
        ranks.ready("b")


def test_a_chat_cancelled_while_a_late_follower_copies_it_back_leaves_the_ranks_the_same_pages():
    """Rank 0's copies have landed and been filed before the follower's have moved a byte."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.copy_all()
    for kv in ranks.ranks:
        kv._evict(24)
        _ingest(kv, "b", _chat(1) + [7])
    assert not ranks.ready("b")
    ranks.send()
    assert [len(kv._host_copies) for kv in ranks.ranks] == [1, 1]
    for kv in ranks.ranks:
        kv.remove_request("b")
    ranks.assert_alike()
    ranks.land(ranks.leader)
    ranks.leader.order_host_copies()
    assert not ranks.leader._host_copies and not ranks.follower._host_copies[0].event.done

    ranks.send()

    assert not ranks.follower._host_copies and ranks.follower._index.num_pages() == 4
    ranks.assert_alike()
    ranks.serve("c", _chat(1) + [8])
    ranks.assert_alike()


@pytest.mark.parametrize("move", ["FILE", "ARRIVE"])
def test_a_follower_with_fewer_copies_than_rank_0_files_stops(move):
    """Rank 0's count says how many of a rank's oldest copies to file, and a rank with none has filed none."""
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    if move == "FILE":
        ranks.leader.order_host_copies()
        ranks.send()
        ranks.copy(ranks.leader)
        ranks.follower._host_writes._in_flight.clear()
    else:
        ranks.copy_all()
        for kv in ranks.ranks:
            kv._evict(24)
            _ingest(kv, "b", _chat(1) + [7])
        assert not ranks.ready("b")
        ranks.send()
        ranks.follower._host_copies.clear()
    ranks.land(ranks.leader)
    ranks.leader.order_host_copies()

    with pytest.raises(SystemExit, match=f"rank 0's {move} counts 1 copies between the device and the host, and this "
                                         "rank's 0"):
        ranks.send()


def test_a_follower_whose_queue_differs_from_rank_0s_stops():
    ranks = _Ranks()
    ranks.serve("a", _chat(1))
    ranks.follower._host_writes.queued.popitem()
    ranks.leader.order_host_copies()

    with pytest.raises(SystemExit, match="TP ranks diverged: KV kv: rank 0's TAKE counts 4"):
        ranks.send()


def test_ranks_stay_alike_whenever_their_copies_land():
    """Chats that come back, in pools that hold a few of them, with each rank's copies landing at its own time."""
    fetched = cancelled = 0
    for seed in range(20):
        ranks = _Ranks(pages=20, host_pages=30)
        fetched += _random_chats(ranks, random.Random(seed))
        cancelled += ranks.leader._cpu_pool.cancelled
    assert fetched > 50 and cancelled > 50, "too few chats came back from the host, or too few copies were cut short"


def _random_chats(ranks: _Ranks, rng: random.Random) -> int:
    """150 steps over 8 chats, 3 live at a time. Returns how many copies from the host rank 0 landed."""
    chats, live, fetched = [_chat(n, rng.randrange(1, 6)) for n in range(8)], {}, 0
    for n in range(150):
        waiting_for = len(ranks.leader._host_copies)
        ranks.leader.order_host_copies()
        fetched += waiting_for - len(ranks.leader._host_copies)
        if len(live) < 3:
            chat, rid = rng.randrange(8), f"r{n}"
            live[rid] = chat, chats[chat] + _tokens(rng.randrange(1, 2 * PAGE_SIZE), n)
            for kv in ranks.ranks:
                _ingest(kv, rid, live[rid][1])
        ready = [rid for rid in live if ranks.ready(rid)]
        for rid in live:  # a follower's own check starts no copy
            ranks.follower.admit_retrieve(rid, NODE, WALK, None)
        for other in ready[1:]:  # measured for the step, and left out of it
            if rng.random() < 0.5 and ranks.leader.lease_cached_prefix(other, NODE, WALK):
                ranks.leader.release_cached_prefix(other, NODE, WALK)
        if ready:
            chat, prompt = live.pop(ready[0])
            ranks.run(ready[0], prompt)
            chats[chat] = prompt if len(prompt) < 9 * PAGE_SIZE else _chat(100 + n, 2)
        else:
            ranks.send()
        for kv in ranks.ranks:
            for rid in ready[:1]:
                kv.remove_request(rid)
            if rng.random() < 0.5:
                ranks.copy(kv)
            for stream in (kv._cpu_pool.reads, kv._cpu_pool.writes):
                if stream and rng.random() < 0.3:
                    stream[rng.randrange(len(stream))].synchronize()
        ranks.assert_alike()
    return fetched
