"""Prefix reuse under TP: rank 0 decides each hit, and the other ranks take the same pages."""

from __future__ import annotations

import sys
import threading
from array import array
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from test_kv_prefix_correctness import NODE, PAGE_SIZE, ROOT, WALK
from test_kv_prefix_layout_lease import ASK, IMAGE, IMAGE_WALK, OTHER_ASK, TEXT, _config, _walks
from test_kv_prefix_lease import _Holding, _StubTransfer
from test_resident_delta import _Commit
from test_tp_async_teardown_order import HOLD_S, _rank, _Stop
from test_tp_async_teardown_order import _run as _run_worker
from test_tp_rebuild_land import _Rank
from test_worker_rebuild import _kept

import mstar.communication.wire_types  # noqa: F401  (registers the tags)
from mstar.communication import wire
from mstar.engine.engine import Engine
from mstar.engine.resources import Rebuild, StepAllowance, StepRunner, apply_yaml_overrides
from mstar.engine.resources.base import KeyedWalks
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import (
    KVSpec,
    KVStep,
    PagedKVConfig,
    RetentionPolicy,
    mark_pools_shut_over_ranks,
    opening_prefix_caches,
)
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.recurrent.config import RecurrentBlockConfig, RecurrentStateConfig, RecurrentStateSpec
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.model.submodule_base import ARNodeInputs, ARNodeSubmodule
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.worker import make_scheduler, make_worker
from mstar.utils.ipc_format import MessageSource, MoveKind, RemoveRequest, ScheduleTPNode
from mstar.worker.worker import Worker

WALKS = {"main": KeyedWalks((WALK, IMAGE_WALK), ("decode",))}


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(
    rank: int, max_num_pages: int = 32, opt_in: bool | None = True,
    world_size: int = 2, shared: bool = False, window: int | None = None, **overrides,
) -> KVManager:
    cfg = dict(
        num_layers=1 if window is None else 3, num_kv_heads=1, head_dim=8, max_seq_len=4096, num_qo_heads=2,
        max_num_pages=max_num_pages, page_size=PAGE_SIZE, prefix_cache_tp=opt_in,
    )
    cfg.update(overrides)
    cfg = PagedKVConfig(**cfg)
    if opt_in is None:
        cfg.deployed_shut = None  # as a placement on one group of ranks marks it
    if window is not None:
        # layers 1 and 2 keep the last ``window`` tokens, in pages of half the first layer's
        cfg.keep_window(window, (1, 2))
    # what `KVManager.build` does first
    cfg.shard(world_size)
    kv = KVManager(
        cfg=cfg,
        name="kv", joint_comm_group=SimpleNamespace(rank=rank, world_size=world_size),
        transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
        needs_remote_transfer=shared, host_allowance=StepAllowance(),
    )
    kv.enable_prefix_cache(ROOT, WALKS)
    return kv


def _tokens(n: int, seed: int) -> list[int]:
    return [(seed * 7919 + i * 31) % 1000 for i in range(n)]


def _ingest(kv: KVManager, rid: str, *parts) -> None:
    kv.ingest_request(rid, _config(list(parts)))


def _ctx(rid: str, walk: str = WALK) -> StepContext:
    return StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False)


def _step(kv: KVManager, rid: str, length: int, walk: str = WALK) -> KVStep | None:
    inputs = ARNodeInputs(input_seq_len=length)
    prefix = kv.resolve_cached_prefix(rid, NODE, walk, inputs)
    kv.apply_cached_prefix(rid, NODE, walk, inputs, prefix)
    held = prefix.tokens if prefix is not None else 0
    if held == length:
        kv.complete_cached_walk(rid, NODE, walk)
        return None
    step = KVStep(segments=(Segment(rid, "main", length - held),))
    assert kv.admit(step, _ctx(rid, walk)).ok
    kv.plan(step, _ctx(rid, walk))
    return step


def _run(kv: KVManager, rid: str, *parts) -> None:
    for walk, length in _walks(list(parts)):
        step = _step(kv, rid, length, walk)
        if step is not None:
            kv.commit(step, _ctx(rid, walk))


def _cache(ranks, rid: str, tokens: list[int]) -> None:
    for kv in ranks:
        _ingest(kv, rid, tokens)
        _run(kv, rid, tokens)


def _pages(kv: KVManager, rid: str) -> list[int]:
    return kv._streams[rid]["main"].page_indices


class _Submodule:
    def split_inputs(self, graph_walk, fwd_info, inputs, start, end):
        return ARNodeSubmodule.split_inputs(self, graph_walk, fwd_info, inputs, start, end)


def _engine(kv: KVManager) -> Engine:
    resources = {"kv": kv}
    return make_engine(
        _resources=resources,
        _resource_nodes={"kv": frozenset({NODE})},
        _runner=StepRunner(resources, node_resources={NODE: ["kv"]}),
        _submodules={NODE: make_mgmt(submodule=_Submodule(), resources=resources)},
        _keyed_walks={NODE: {WALK, IMAGE_WALK}},
        _prefix_model="_Model",
        _graph_runtime=SimpleNamespace(
            get_rid_string=lambda rid: f"wire-{rid}", get_rid_handle=lambda wire_rid: wire_rid.removeprefix("wire-"),
        ),
    )


def _batch(rid: str, walk: str = WALK) -> SimpleNamespace:
    return SimpleNamespace(
        node_name=NODE, request_ids=(rid,), step_context=_ctx(rid, walk),
        per_request_info_wrapped={rid: None}, cached_rids=set(), chunk_ranges={},
    )


def _send(leader: KVManager, rid: str) -> ScheduleTPNode:
    """Rank 0's head for ``rid``'s step, as a follower decodes it."""
    engine = _engine(leader)
    return wire.decode(wire.encode(ScheduleTPNode(
        NODE, WALK, [f"wire-{rid}"],
        prefix_hits=engine.decide_cached_prefix(_batch(rid)), page_trails=engine.page_trails(NODE),
    )))


def _follow(follower: KVManager, head: ScheduleTPNode, caught_up: bool = True) -> bool:
    engine = _engine(follower)
    scheduler = make_scheduler(
        engine_manager=SimpleNamespace(get_engine=lambda node: engine), parallel_leader_nodes=set(),
    )
    scheduler.lockstep.enqueue_follow(head)
    return scheduler.lockstep.settle_delta(caught_up)


def _abandon(kv: KVManager, rid: str, walk: str = WALK) -> None:
    engine = _engine(kv)
    worker = make_worker(
        engine_manager=SimpleNamespace(get_engine=lambda node: engine),
        graph_runtime=SimpleNamespace(commit_speculation=lambda *args, **kwargs: None),
    )
    speculation = SimpleNamespace(
        scheduled_batch=SimpleNamespace(node_name=NODE), node_batch=_batch(rid, walk), spec_id=0,
        consumed_streaming_edges={},
    )
    worker.speculator.settle(speculation, success=False)


def _follower_worker(follower: KVManager) -> Worker:
    engine = _engine(follower)
    engine_manager = SimpleNamespace(get_engine=lambda node: engine)
    sched = make_scheduler(engine_manager=engine_manager, parallel_leader_nodes=set())
    return make_worker(
        engine_manager=engine_manager, scheduler=sched, lockstep=sched.lockstep, admission=sched.admission,
    )


@pytest.mark.parametrize("window", [None, 24])
def test_a_follower_takes_rank_0s_hit_and_never_probes_itself(window):
    ranks = leader, follower = _manager(0, window=window), _manager(1, window=window)
    shared = _tokens(5 * PAGE_SIZE + 3, seed=0)
    prompt = shared[:5 * PAGE_SIZE] + _tokens(20, seed=1)
    _cache(ranks, "a", shared)
    for kv in ranks:
        _ingest(kv, "b", prompt)

    assert follower.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=len(prompt))).tokens == 0
    assert _follow(follower, _send(leader, "b"))

    for kv in ranks:
        _run(kv, "b", prompt)
    assert leader._streams["b"]["main"].pages() == follower._streams["b"]["main"].pages()
    assert _pages(leader, "b")[:5] == _pages(leader, "a")[:5], "b missed the prefix a cached"
    if window is not None:
        # The window page of tokens 72-80: a, at 83 tokens, holds window pages 7-10, and b, at 100, 9-12.
        a, b = (leader._streams[rid]["main"].later[0] for rid in "ab")
        assert a.page_indices[2] == b.page_indices[0], "b's sliding layers missed the window a cached"


def test_ranks_cut_a_window_lease_alike_when_one_index_has_dropped_a_page():
    """A cut below a window lease's end needs window pages the lease doesn't hold, and a follower's index can be
    ahead of rank 0's, so the ranks cut from the lease's own pages rather than looking them up."""
    ranks = leader, follower = _manager(0, window=24), _manager(1, window=24)
    shared = _tokens(6 * PAGE_SIZE + 4, seed=0)
    _cache(ranks, "a", shared)
    for kv in ranks:
        _ingest(kv, "b", shared)
    assert _follow(follower, _send(leader, "b"))
    # the follower's index has dropped the window page of tokens 64-72, which a cut to 80 needs
    rooted = follower._streams["b"]["main"].chain.rooted
    key = follower.prefix_cache._window_key(rooted[follower.prefix_cache._ends_on(1, 8)], 1, 8)
    follower._index._remove(follower._index.page_for(key))

    answers = [
        StepRunner({"kv": kv, "other": _Holding(80)}, node_resources={NODE: ["kv", "other"]})
        .resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=len(shared)))
        for kv in ranks
    ]

    assert answers[0] == answers[1], "the ranks cut the lease to different lengths"
    assert leader._streams["b"]["main"].lease == follower._streams["b"]["main"].lease


@pytest.mark.parametrize("holder", [False, True], ids=["alone", "beside_a_holder"])
def test_ranks_keep_the_walks_a_window_lease_served_when_a_later_walk_drops_it(holder):
    """A window lease holds the window's pages at its end. A later walk that writes unprobed cuts it back to the
    walks it served, and above one rank only the lease's own pages count, so it holds the window there too. With
    ``holder``, c holds the window pages at the first walk's end already, which b's lease holds as walk starts."""
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    parts = [_tokens(3 * PAGE_SIZE, seed=1), 3 * PAGE_SIZE, _tokens(52, seed=2)]
    for kv in ranks:
        _ingest(kv, "a", *parts)
        _run(kv, "a", *parts)
        kv.remove_request("a")
    if holder:
        c = parts[0] + _tokens(4, seed=3)
        for kv in ranks:
            _ingest(kv, "c", c)
        assert _follow(follower, _send(leader, "c"))
        for kv in ranks:
            _run(kv, "c", c)
    for kv in ranks:
        _ingest(kv, "b", *parts)
    assert _follow(follower, _send(leader, "b"))
    for kv in ranks:
        assert kv.pool.shared == (3 if holder else 0), "the pool keeps no room for the window pages b's lease shares"
        for walk, length in _walks(parts)[:2]:
            assert _step(kv, "b", length, walk) is None, "the cache didn't serve the first two walks whole"

        kv.apply_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=52), None)

        stream = kv._streams["b"]["main"]
        assert (stream.stored_len, stream.later[0].stored_len) == (6 * PAGE_SIZE, 24), "the served walks' KV went"
        kv.assert_pages_conserved()
    assert [part.page_indices for part in leader._streams["b"]["main"].groups] == [
        part.page_indices for part in follower._streams["b"]["main"].groups
    ]
    for kv in ranks:
        for rid in ("b", "c") if holder else ("b",):
            kv.remove_request(rid)
        assert kv.pool.shared == 0


@pytest.mark.parametrize("made, cached, frees", [
    ({"window": 24}, True, True),
    ({}, True, False),
    ({"window": 24}, False, False),
    ({"window": 24, "world_size": 1}, True, False),
    ({"cpu_offload_pages": 4}, True, True),
    ({"cpu_offload_pages": 4}, False, False),
], ids=["window", "no_window", "cache_closed", "one_rank", "host_pages", "host_pages_cache_closed"])
def test_a_pool_frees_at_commit_only_when_its_ranks_have_to_move_pages_alike(monkeypatch, made, cached, frees):
    """The worker waits for each step's commit where a pool says so, and no other pool should pay for it."""
    # the real host pool pins memory, which needs a device
    monkeypatch.setattr(manager_mod, "CPUPagePool", lambda **kwargs: SimpleNamespace(arena=SimpleNamespace()))
    if not cached:
        monkeypatch.setattr(KVManager, "enable_prefix_cache", lambda *args: None)
    ranks = _manager(0, **made), _manager(1, **made)
    assert [_engine(kv).frees_at_commit(NODE) for kv in ranks] == [frees, frees]


def test_a_layout_with_a_retention_frees_at_commit_while_its_request_lives():
    """Its commits free the pages the retention no longer keeps, on a pool with no window of its own."""
    kv, config = _manager(0), _config([_tokens(40, 1)])
    config.kv_layout["main"] = replace(config.kv_layout["main"], retention=RetentionPolicy(24, 0))
    kv.ingest_request("a", config)
    assert kv.frees_at_commit
    kv.remove_request("a")
    assert not kv.frees_at_commit


def test_a_removal_before_a_windows_commit_on_one_rank_leaves_its_free_pages_in_another_order():
    """What `KVManager.frees_at_commit` is for: a's commit frees the pages that left its window, and b's removal frees
    b's. The free list hands pages out in the order they were freed, so the ranks would give c different pages, and a
    hit on them stops the follower."""
    ranks = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    _cache(ranks, "a", _tokens(40, 1))
    _cache(ranks, "b", _tokens(40, 2))
    free = []
    for kv, removes_first in zip(ranks, (False, True), strict=True):
        step = _step(kv, "a", 24, "decode")
        if removes_first:
            kv.remove_request("b")
        kv.commit(step, _ctx("a", "decode"))
        if not removes_first:
            kv.remove_request("b")
        free.append(kv._arena.free_pages())

    assert sorted(free[0]) == sorted(free[1]), "the ranks freed different pages"
    assert free[0] != free[1], "the order no longer matters, so no pool needs the worker to wait"


def test_a_cancelled_window_hit_waits_for_the_commit_in_flight_on_every_rank(monkeypatch):
    """"idle" took a hit on a window and ran the rest of its prompt, and it's cancelled while "kept"'s step still has
    pages to free at its commit. Rank 0's commit comes late and the follower's doesn't, so a teardown that didn't wait
    would free the two in another order on rank 0."""
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    shared = _tokens(5 * PAGE_SIZE + 3, seed=0)
    prompt = shared[:5 * PAGE_SIZE] + _tokens(20, seed=1)
    _cache(ranks, "a", shared)
    _cache(ranks, "kept", _tokens(40, seed=2))
    for kv in ranks:
        kv.remove_request("a")
        _ingest(kv, "idle", prompt)
    assert _follow(follower, _send(leader, "idle"))
    for rank, kv in enumerate(ranks):
        assert kv._streams["idle"]["main"].lease is not None
        _run(kv, "idle", prompt)
        step, torn_down = _step(kv, "kept", 24, "decode"), threading.Event()
        stamp = {"source": MessageSource.TP_RANK_0, "after_tp_seq": 0} if rank else {}
        w, _ = _rank(monkeypatch, tp_rank=rank, inbox=[[], [RemoveRequest(request_id="idle", **stamp)]])

        def _tear_down(handle, kv=kv, torn_down=torn_down):
            kv.remove_request("idle")
            torn_down.set()

        def _gpu(batch, node_batch, plan_future=None, kv=kv, step=step, torn_down=torn_down, late=rank == 0):
            if plan_future is not None:
                plan_future.result()
            node_batch.launch_started_event.set()
            if batch.tp_seq == 0:
                if late:
                    torn_down.wait(HOLD_S)
                kv.commit(step, _ctx("kept", "decode"))
            node_batch.commit_done.set()
            return {}

        engine = _engine(kv)
        engine.owes_moves = lambda: False
        w.engine_manager.get_engine = lambda node, engine=engine: engine
        w.engine_manager.remove_request, w.executor._body = _tear_down, _gpu
        _run_worker(w)
        kv.assert_pages_conserved()

    assert leader._arena.free_pages() == follower._arena.free_pages(), "the next step's pages would differ"
    for kv in ranks:
        _ingest(kv, "next", prompt)
    assert _follow(follower, _send(leader, "next"))
    for kv in ranks:
        _run(kv, "next", prompt)
    assert leader._streams["next"]["main"].pages() == follower._streams["next"]["main"].pages()


def test_ranks_evict_alike_however_their_probes_and_commits_interleave():
    ranks = leader, follower = _manager(0, max_num_pages=12), _manager(1, max_num_pages=12)
    x, y, z = (_tokens(2 * PAGE_SIZE + 1, seed=s) for s in (6, 7, 8))
    hits = {"hx": x[:2 * PAGE_SIZE] + _tokens(3, seed=9), "hy": y[:2 * PAGE_SIZE] + _tokens(3, seed=10)}
    _cache(ranks, "x", x)
    _cache(ranks, "y", y)
    x_pages = {kv: _pages(kv, "x")[:2] for kv in ranks}
    z_steps = {}
    for kv in ranks:
        kv.remove_request("x")
        kv.remove_request("y")
        for rid, tokens in (("z", z), *hits.items()):
            _ingest(kv, rid, tokens)
        z_steps[kv] = _step(kv, "z", len(z))

    heads = [_send(leader, rid) for rid in hits]
    for kv in ranks:
        kv.commit(z_steps[kv], _ctx("z"))
    for head in heads:
        assert _follow(follower, head)
    for kv in ranks:
        _run(kv, "hx", hits["hx"])
        for rid in ("hx", "hy", "z"):
            kv.remove_request(rid)

    big = _tokens(9 * PAGE_SIZE, seed=11)
    for kv in ranks:
        _ingest(kv, "big", big)
        _run(kv, "big", big)
    assert _pages(leader, "big") == _pages(follower, "big"), "the ranks evicted different pages, or in another order"
    for kv in ranks:
        assert not set(x_pages[kv]) & set(_pages(kv, "big")), "big evicted the pages hx ran on before older ones"


def test_a_head_that_wont_run_leaves_both_ranks_evicting_alike():
    ranks = leader, follower = _manager(0, max_num_pages=12), _manager(1, max_num_pages=12)
    a = _tokens(3 * PAGE_SIZE, seed=33)
    for rid, tokens in (("x", _tokens(3 * PAGE_SIZE, seed=32)), ("a", a), ("z", _tokens(3 * PAGE_SIZE, seed=34))):
        _cache(ranks, rid, tokens)
    for kv in ranks:
        for rid in ("x", "a", "z"):
            kv.remove_request(rid)
        _ingest(kv, "b", a[:2 * PAGE_SIZE] + _tokens(7, seed=35))
    head = _send(leader, "b")
    head.speculative, head.spec_from_seq = True, 4
    worker = _follower_worker(follower)
    worker.lockstep.enqueue_follow(head)
    assert worker.lockstep.settle_delta(caught_up=False)
    worker.lockstep.close_follow_step(SimpleNamespace(tp_seq=4))
    _abandon(leader, "b")

    big = _tokens(8 * PAGE_SIZE, seed=36)
    for kv in ranks:
        _ingest(kv, "big", big)
        _run(kv, "big", big)
    assert _pages(leader, "big") == _pages(follower, "big"), "one rank kept pages the other evicted"


def test_ranks_evict_alike_when_a_lease_straddles_a_commit_that_files_under_a_page_only_the_index_holds():
    ranks = leader, follower = _manager(0, max_num_pages=12), _manager(1, max_num_pages=12)
    x = _tokens(2 * PAGE_SIZE + 1, seed=40)
    z, h = (x[:2 * PAGE_SIZE] + _tokens(n, seed=s) for n, s in ((PAGE_SIZE + 3, 41), (3, 42)))
    steps = {}
    for kv in ranks:
        for rid, tokens in (("x", x), ("z", z), ("h", h)):
            _ingest(kv, rid, tokens)
        # x and z prefill in one step, so z finds nothing cached and loses x's keys at commit
        steps[kv] = (_step(kv, "x", len(x)), _step(kv, "z", len(z)))
        kv.commit(steps[kv][0], _ctx("x"))
        kv.remove_request("x")
    head = _send(leader, "h")  # rank 0 leases x's pages before z commits, the follower adopts after
    head.speculative, head.spec_from_seq = True, 4
    for kv in ranks:
        kv.commit(steps[kv][1], _ctx("z"))
    worker = _follower_worker(follower)
    worker.lockstep.enqueue_follow(head)
    assert worker.lockstep.settle_delta(caught_up=True)
    worker.lockstep.close_follow_step(SimpleNamespace(tp_seq=4))
    _abandon(leader, "h")
    for kv in ranks:
        kv.remove_request("z")
        kv.remove_request("h")

    big = _tokens(9 * PAGE_SIZE, seed=43)
    for kv in ranks:
        _ingest(kv, "big", big)
        _run(kv, "big", big)

    assert _pages(leader, "big") == _pages(follower, "big"), "the ranks linked z's page differently and evicted apart"


def test_a_pre_plan_rank_0_throws_away_evicts_no_cached_page_a_follower_keeps():
    """Rank 0 pre-plans r's next page with no page free, and throws the stage away. A follower never planned the
    step. Undoing the admit gives the page back to the free list, so a cached page evicted for it left rank 0's index
    without a key the follower still holds, and a later hit on that key stopped the follower."""
    ranks = leader, follower = _manager(0, max_num_pages=8), _manager(1, max_num_pages=8)
    r = _tokens(4 * PAGE_SIZE, seed=53)
    _cache(ranks, "x", _tokens(3 * PAGE_SIZE, seed=52))
    for kv in ranks:
        kv.remove_request("x")
        kv.ingest_request("r", _config([r], decode=PAGE_SIZE))
        _run(kv, "r", r)
    assert not leader._arena.num_free, "a page is free, so the test checks nothing"
    runner = StepRunner({"kv": leader}, node_resources={NODE: ["kv"]})
    step = SubmoduleStep({"kv": KVStep()}, segments=[Segment("r", "main", 1)])
    step.set_ctx(StepContext(["r"], "decode", 0, False, is_preplan=True))

    runner.pre_admit(step)
    runner.clear_preplan()

    assert sorted(leader._index.pages()) == sorted(follower._index.pages()), (
        "rank 0 evicted a cached page for a stage it threw away, which the follower still holds"
    )
    assert "r" not in leader.admission._ran_short, "a refused pre-admit counted as a grant that ran short"


def test_a_served_walks_lease_stays_when_the_next_walk_wont_run():
    ranks = leader, follower = _manager(0), _manager(1)
    for kv in ranks:
        _ingest(kv, "seed", TEXT, IMAGE, ASK)
        _run(kv, "seed", TEXT, IMAGE, ASK)
        _ingest(kv, "repeat", TEXT, IMAGE, OTHER_ASK)
    assert _follow(follower, _send(leader, "repeat"))
    for kv in ranks:
        assert _step(kv, "repeat", len(TEXT)) is None, "the cache didn't serve the text walk whole"
    leases = [kv._streams["repeat"]["main"].lease for kv in ranks]

    for kv in ranks:
        _abandon(kv, "repeat", IMAGE_WALK)
    assert leases[0] and [kv._streams["repeat"]["main"].lease for kv in ranks] == leases, (
        "giving back the lease would lose the text walk's KV"
    )


def test_a_prompt_that_disagrees_with_its_layout_loses_its_keys_on_every_rank_at_once():
    """Rank 0 can find that as it measures the prompt, with a lease no other rank has. It gives that one back, and the
    step drops the layout on every rank."""
    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(3 * PAGE_SIZE + 4, seed=0)
    _cache(ranks, "a", shared)
    for kv in ranks:
        _ingest(kv, "b", shared)
    longer = ARNodeInputs(input_seq_len=len(shared) + 2)
    assert leader.lease_cached_prefix("b", NODE, WALK)

    assert leader.resolve_cached_prefix("b", NODE, WALK, longer).tokens == 0
    leader.release_cached_prefix("b", NODE, WALK)
    assert leader._streams["b"]["main"].chain is not None, "rank 0 dropped the layout before the step that drops it"

    assert _follow(follower, _send(leader, "b"))
    for kv in ranks:
        kv.apply_cached_prefix("b", NODE, WALK, longer, kv.resolve_cached_prefix("b", NODE, WALK, longer))
        assert kv._streams["b"]["main"].chain is None and kv._streams["b"]["main"].lease is None
        kv.assert_pages_conserved()


def test_under_tp_a_stream_keys_its_prompt_only():
    assert _manager(0, world_size=1).prefix_cache._keyed_walks["main"] == {WALK, IMAGE_WALK, "decode"}
    assert _manager(1).prefix_cache._keyed_walks["main"] == {WALK, IMAGE_WALK}, (
        "every keyed walk stays keyed above one rank"
    )


def test_above_one_rank_a_commit_caches_no_image_end():
    kv = _manager(0)
    _ingest(kv, "seed", TEXT, IMAGE, ASK)
    _run(kv, "seed", TEXT, IMAGE, ASK)

    assert set(kv._index.pages()) <= set(_pages(kv, "seed")), (
        "a copy of the page up to the image's end took a free page, though serving it would allocate on rank 0 alone"
    )


_TP2 = {"node_names": [NODE], "ranks": [0, 1], "tp_size": 2}
_SP2 = {"node_names": [NODE], "ranks": [0, 1], "sp_size": 2}
_RECURRENT = RecurrentStateSpec("state", {NODE}, RecurrentStateConfig(
    num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)}, kv_cache="kv",
))
_SHARD = SeqShardSpec("shard", {NODE}, ("main",), 0)
_COPIES = SeqShardSpec("shard", {NODE}, ("main",), 0)
_COPIES.splits = False
_ON_ANOTHER_NODE = [replace(_RECURRENT, nodes={"other"}), SeqShardSpec("shard", {"other"}, ("main",), 0)]


@pytest.mark.parametrize("kv, groups, beside, keyed, why", [
    ({}, [_TP2], [], True, None),
    ({}, [_TP2 | {"ranks": [0, 1, 2, 3]}], [], True, None),
    ({}, [_TP2, _TP2 | {"ranks": [2, 3]}], [], True, "its nodes run on different ranks"),
    ({}, [_TP2], [_RECURRENT], True, None),
    ({}, [_SP2], [_SHARD], True, None),
    ({}, [_SP2], [_RECURRENT, _COPIES], True, None),
    ({}, [_SP2], [_RECURRENT, _SHARD], True, "a step split over SP ranks saves no recurrent state (state)"),
    ({}, [_TP2], [_RECURRENT, _SHARD], True, None),
    ({}, [_SP2 | {"node_names": [NODE, "other"]}], _ON_ANOTHER_NODE, True, None),
    ({"cpu_offload_pages": 8}, [_TP2], [], True, None),
    ({"prefix_cache_tp": False}, [_TP2], [], True, "prefix_cache_tp is false"),
    ({}, [_TP2], [], False, "none of its labels is keyed"),
], ids=[
    "tp", "replicas", "prefill_and_decode_apart", "recurrent_over_tp", "split", "recurrent_copied",
    "recurrent_split", "recurrent_whose_shard_has_one_rank", "recurrent_on_another_node", "host_pool", "turned_off",
    "unkeyed",
])
def test_above_one_rank_the_cache_opens_unless_there_is_a_reason_not_to(kv, groups, beside, keyed, why):
    """The startup log prints the reason, so it has to be the one that applies."""
    spec = KVSpec(resource_key="kv", nodes={NODE}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096, num_qo_heads=2, max_num_pages=32,
        page_size=PAGE_SIZE,
    ))
    apply_yaml_overrides([spec], {"resources": {"kv": kv}})
    mark_pools_shut_over_ranks([spec, *beside], groups, keyed={"kv"} if keyed else ())
    shut = spec.config.shut_over_ranks
    assert shut is None if why is None else why in shut
    assert ("kv" in opening_prefix_caches([spec], {NODE: 2}, checkpoint_named=True)) == (why is None)
    assert "kv" in opening_prefix_caches([spec], {NODE: 1}, checkpoint_named=True)


@pytest.mark.parametrize("exchange", ["all_gather", "ring"])
@pytest.mark.parametrize("size", [1, 8])
def test_the_thinkers_cache_stays_open_under_a_sequence_shard(size, exchange):
    """Qwen3-Omni's Thinker with its pool stored by position and a sequence shard over the node. A
    ring makes the shard depend on the pool, whose stored positions stripe each step: an edge from
    the shard, not the pool, so the pool's prefix cache opens on one rank and on the 8-rank
    instance alike."""
    from mstar.engine.resources.sequence_shard import SeqShardSpec
    from mstar.engine.resources.spec import resolve_spec_dependencies
    from mstar.engine.state.adapters import node_resources
    from mstar.model.qwen3_omni.config import THINKER_KV, THINKER_SHARD, Qwen3OmniModelConfig
    from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel

    model = Qwen3OmniModel.__new__(Qwen3OmniModel)
    model.config = Qwen3OmniModelConfig()
    specs = node_resources(model)
    apply_yaml_overrides(specs, {"resources": {
        THINKER_KV: {"context_parallel": True, "prefix_cache_tp": True}, THINKER_SHARD: {"exchange": exchange},
    }})
    resolve_spec_dependencies(specs)
    shard, = (spec for spec in specs if isinstance(spec, SeqShardSpec))
    assert shard.depends_on() == ({THINKER_KV} if exchange == "ring" else set())
    assert THINKER_KV in opening_prefix_caches(specs, {"Thinker": size}, checkpoint_named=True)


@pytest.mark.parametrize("opt_in", [True, None], ids=["set", "by_default"])
def test_an_open_pool_that_reads_from_another_instance_is_refused_at_load(opt_in):
    with pytest.raises(ValueError, match="needs a request's walks on one instance"):
        _manager(0, opt_in=opt_in, shared=True)


def _diverged() -> tuple[KVManager, KVManager]:
    ranks = leader, follower = _manager(0), _manager(1)
    x, y = _tokens(3 * PAGE_SIZE, seed=16), _tokens(2 * PAGE_SIZE, seed=17)
    for kv, order in ((leader, (("x", x), ("y", y))), (follower, (("y", y), ("x", x)))):
        for rid, tokens in order:
            _ingest(kv, rid, tokens)
            _run(kv, rid, tokens)
    for kv in ranks:
        _ingest(kv, "b", x[:2 * PAGE_SIZE] + _tokens(5, seed=5))
    return ranks


def test_a_follower_whose_adopt_raises_stops_the_worker(monkeypatch):
    leader, follower = _diverged()
    worker, _ = _rank(monkeypatch, tp_rank=1, inbox=[])
    worker.scheduler.next_batch = lambda **kwargs: _follow(follower, _send(leader, "b"))

    def _caught(error, *args):
        raise _Stop

    worker.pipeline._handle_error = _caught
    with pytest.raises(SystemExit, match="diverged"):
        worker.run()


def _lost_page() -> tuple[KVManager, ScheduleTPNode]:
    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(2 * PAGE_SIZE, seed=30)
    _cache(ranks, "a", shared)
    for kv in ranks:
        kv.remove_request("a")
        _ingest(kv, "b", shared + _tokens(7, seed=31))
    assert len(follower._index.evict(1)) == 1
    return follower, _send(leader, "b")


def test_the_async_path_stops_a_follower_that_lost_a_page_once_n_commits():
    follower, head = _lost_page()
    head.speculative, head.spec_from_seq = True, 4
    worker = _follower_worker(follower)
    worker.lockstep.enqueue_follow(head)
    commit = _Commit()
    step_n = SimpleNamespace(
        tp_seq=4, node_name=NODE, graph_walk=WALK, node_batch=SimpleNamespace(commit_done=commit, request_ids=[]),
    )

    with pytest.raises(SystemExit, match=r"here \(1\)"):
        worker.speculator.follow(step_n)
    assert commit.waited, "a page N could still index was called lost"


@pytest.mark.parametrize("cache_open", [True, False])
def test_a_tp_leader_admits_a_yield_away_step_unplanned_as_its_followers_do(cache_open):
    engine = SimpleNamespace(prefix_cache_open=lambda node: cache_open)
    leader = make_worker(
        parallel_nodes={NODE}, parallel_leader_nodes={NODE},
        engine_manager=SimpleNamespace(get_engine=lambda node: engine),
    ).speculator

    def spec(node, yield_away):
        return SimpleNamespace(
            is_yield_away=yield_away, node_batch=SimpleNamespace(node_name=node, read_check_rids=None),
        )

    assert leader.plans_ahead(spec(NODE, True)) is not cache_open, "only the cache reads page ids"
    assert leader.plans_ahead(spec(NODE, False)), "the head is pre-planned on every rank"
    assert leader.plans_ahead(spec("other", True)), "a node with no followers keeps its pre-plan"


# Each rank's own order of c's lease (L), a's commit that rolls the shared pages out of a's window (R), c's admit
# that converts the lease (C) and c's next step once converted (G): rank 0's, then the follower's.
@pytest.mark.parametrize("order", ["LR/RL", "RL/LR", "CR/RC", "RC/CR", "GR/RG", "RG/GR"])
def test_ranks_count_a_shared_window_page_alike_whichever_of_its_holders_events_lands_first(order):
    """c leases a hit whose window pages a holds, and a's commit that rolls those pages out of a's window lands
    before or after c's lease, c's admit, or c's next step, in one order on rank 0 and in the other on a follower.
    Every rank ends up counting the same pages lent, the same allotments and the same room."""
    there, here = order.split("/")
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    shared, rest = _tokens(6 * PAGE_SIZE, seed=3), _tokens(52, seed=4)
    prompt = shared + _tokens(20, seed=5)
    runner = StepRunner({"kv": leader}, node_resources={NODE: ["kv"]})
    for kv in ranks:
        _ingest(kv, "a", shared, rest)
        kv.ingest_request("c", _config([prompt], decode=4 * PAGE_SIZE))
    assert runner.admit_retrieve("a", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "a", leader.pool.allotments["a"].pages, [])
    rolls = {}
    for kv in ranks:
        kv.commit(_step(kv, "a", len(shared)), _ctx("a"))
        window = set(kv._streams["a"]["main"].later[0].page_indices)
        # a's next step rolls the window pages c leases out of a's window
        rolls[kv] = _step(kv, "a", len(rest))
    assert runner.admit_retrieve("c", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "c", leader.pool.allotments["c"].pages, [])

    def land(kv: KVManager, event: str) -> None:
        if event == "L":
            if kv is leader:
                heads.append(_send(leader, "c"))
                assert set(heads[0].prefix_hits["wire-c"]["kv"].groups[1]) & window, "c leases none of a's window pages"
            else:
                assert _follow(follower, heads[0])
        elif event == "R":
            kv.commit(rolls[kv], _ctx("a"))
        elif event == "C":
            _step(kv, "c", len(prompt))
        else:
            assert kv.admit(KVStep(segments=(Segment("c", "main", PAGE_SIZE),)), _ctx("c", "decode")).ok

    heads = []
    if "L" not in there:
        for kv in ranks:
            land(kv, "L")
        # c's allotment has room for nothing past what it holds, or once converted for just as many pages as it
        # holds of a's window
        for kv in ranks:
            if "G" in there:
                kv.commit(_step(kv, "c", len(prompt)), _ctx("c"))
            held = len(set(kv._streams["c"]["main"].pages()) & window) if "G" in there else 0
            kv.pool.allotments["c"].pages = kv.pool.held("c") + held
            kv.pool.recount("c")
        assert leader.pool.allotments["c"] == follower.pool.allotments["c"]
        assert leader.admission._admitted["c"] == follower.admission._admitted["c"]
    for event in there:
        land(leader, event)
    for event in here:
        land(follower, event)
    if "L" in there:
        for kv in ranks:
            land(kv, "C")

    assert not window & set(leader._streams["a"]["main"].later[0].page_indices), "a still holds c's window"
    for rid in "ac":
        assert follower._streams[rid]["main"].lent == leader._streams[rid]["main"].lent, f"{rid} lends other pages"
        assert follower.pool.allotments[rid] == leader.pool.allotments[rid], (
            f"{rid}'s allotment differs between the ranks"
        )
        assert follower.admission._admitted[rid] == leader.admission._admitted[rid], (
            f"{rid} asks again for other pages on the follower"
        )
    assert (follower.pool.unused, follower.pool.room()) == (leader.pool.unused, leader.pool.room()), (
        "the follower's room differs from rank 0's"
    )
    for kv in ranks:
        kv.assert_pages_conserved()


@pytest.mark.parametrize("guaranteed", [False, True])
def test_a_hit_counts_alike_on_rank_0_and_on_the_follower_that_adopts_it(guaranteed):
    """The follower lends the pages it adopts as rank 0 lent the pages it leased, a guaranteed request's
    included."""
    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(5 * PAGE_SIZE + 3, seed=0)
    prompt = shared[:5 * PAGE_SIZE] + _tokens(20, seed=1)
    _cache(ranks, "a", shared)
    for kv in ranks:
        kv.ingest_request("b", replace(_config([prompt]), unpausable=guaranteed))
    assert StepRunner({"kv": leader}, node_resources={NODE: ["kv"]}).admit_retrieve("b", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "b", leader.pool.allotments["b"].pages, [])

    assert _follow(follower, _send(leader, "b"))

    assert leader._streams["b"]["main"].lent, "rank 0 lent nothing, so the test checks nothing"
    assert follower._streams["b"]["main"].lent == leader._streams["b"]["main"].lent
    assert follower.pool.unused == leader.pool.unused, "the follower's room differs from rank 0's after the hit"


def test_a_follower_lends_the_pages_rank_0_lent_whatever_its_own_owner_counts(monkeypatch):
    """Owner counts can differ between ranks, since above one rank a page is filed under a parent only its
    stream holds. A follower that worked out the lent pages from its own evictable set would then count other room
    than rank 0 and could refuse a grant rank 0 makes. Here a cached page has one more owner on the follower."""
    # the extra owner belongs to no stream, which the debug checks would stop on first
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", False)
    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(5 * PAGE_SIZE + 3, seed=0)
    prompt = shared[:5 * PAGE_SIZE] + _tokens(20, seed=1)
    _cache(ranks, "a", shared)
    first = _pages(follower, "a")[0]
    for kv in ranks:
        kv.remove_request("a")
        kv.ingest_request("b", _config([prompt]))
    follower._arena.retain([first])
    assert StepRunner({"kv": leader}, node_resources={NODE: ["kv"]}).admit_retrieve("b", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "b", leader.pool.allotments["b"].pages, [])

    assert _follow(follower, _send(leader, "b"))

    assert follower._streams["b"]["main"].lent == leader._streams["b"]["main"].lent == set(), (
        "the follower lent a page rank 0 charged to b's allotment"
    )
    assert follower.pool.unused == leader.pool.unused, "the follower's room differs from rank 0's after the hit"


@pytest.mark.parametrize("rank", [0, 1])
def test_a_commit_above_one_rank_keeps_the_room_when_it_files_under_a_page_only_the_index_holds(rank):
    """z prefills beside x, so it finds nothing cached and loses x's keys at commit. Its next page goes in with no
    parent, so the cached pages x left stay evictable and the room the allotments count doesn't drop."""
    kv = _manager(rank, max_num_pages=12)
    x = _tokens(2 * PAGE_SIZE + 1, seed=50)
    z = x[:2 * PAGE_SIZE] + _tokens(PAGE_SIZE + 3, seed=51)
    _ingest(kv, "x", x)
    _ingest(kv, "z", z)
    steps = _step(kv, "x", len(x)), _step(kv, "z", len(z))
    kv.commit(steps[0], _ctx("x"))
    kv.remove_request("x")
    room = kv.pool.room()

    kv.commit(steps[1], _ctx("z"))

    assert kv.pool.room() == room, "the commit pinned cached pages the room counted"


def test_a_chunked_row_starts_past_the_prefix_rank_0_measured_on_every_rank():
    """Rank 0 leases the cached prefix a chunked row's chunks start past as it
    sends the step. The lease goes out with the step, so a
    follower's first chunk finds the same prefix; its own probe would find
    none, and its chunk would not start where rank 0's does."""
    from mstar.engine.chunking import ChunkRange

    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(5 * PAGE_SIZE + 3, seed=0)
    prompt = shared[:5 * PAGE_SIZE] + _tokens(40, seed=1)
    _cache(ranks, "b0", shared)
    for kv in ranks:
        _ingest(kv, "b", prompt)

    head = _send(leader, "b")  # rank 0 leases the prefix as it sends the step
    start = leader.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=len(prompt))).tokens
    assert start == 5 * PAGE_SIZE
    assert _follow(follower, head)

    class _Prompt(_Submodule):
        def prepare_inputs(self, **kwargs):
            return ARNodeInputs(input_ids=torch.tensor(prompt), input_seq_len=len(prompt))

    engine = _engine(follower)
    engine._submodules[NODE] = make_mgmt(_Prompt())
    batch = SimpleNamespace(
        node_name=NODE, per_request_info_wrapped={"b": None}, per_request_input_tensors={},
        final_stream_rids=set(), per_request_input_metadata={}, first_chunk_rids=set(),
    )
    end = start + PAGE_SIZE
    first = engine._prepare_chunk(batch, "b", WALK, ChunkRange(start, end, len(prompt), end))

    assert (first.chunk_start, first.input_seq_len) == (start, PAGE_SIZE)


def test_a_follower_keys_a_dropped_request_as_rank_0_did_before_it_takes_rank_0s_hit():
    """Rank 0 starts a dropped request's rebuild before it sends the rebuild's first row, and the rebuild keys the
    request as a prompt of its prompt and its reply. The hit rank 0 sends with the row is what the cache holds under
    those keys. A follower that took the hit before it started the rebuild looked it up under the request's old keys,
    found only the prompt's pages, and stopped."""
    ranks = leader, follower = _manager(0), _manager(1)
    prompt, reply = _tokens(2 * PAGE_SIZE + 3, seed=0), _tokens(2 * PAGE_SIZE, seed=1)
    # an earlier request with the same prompt and reply, whose rebuild cached its pages under the rebuild's keys
    _cache(ranks, "a", prompt + reply[:-1])
    for kv in ranks:
        kv.ingest_request("v", replace(_config([prompt], decode=len(reply)), rebuildable=True))
        _run(kv, "v", prompt)
        _write(kv, "v", len(reply) - 1, "decode")
        kv.drop("v", len(prompt) + len(reply) - 1)
    assert StepRunner({"kv": leader}, node_resources={NODE: ["kv"]}).admit_retrieve("v", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "v", leader.pool.allotments["v"].pages, [])
    # as rank 0's readiness check starts the rebuild
    leader.prepare_rebuild("v", Rebuild(array("i", reply)))
    lead = _engine(leader)
    head = ScheduleTPNode(
        NODE, WALK, ["v"], prefix_hits=lead.decide_cached_prefix(_batch("v")), page_trails=lead.page_trails(NODE),
    )
    assert len(leader._streams["v"]["main"].lease.groups[0]) > len(prompt) // PAGE_SIZE, (
        "rank 0's hit is the prompt's alone"
    )
    one = _Rank(follower, _engine(follower))
    one.rebuilds._kept[NODE]["v"] = _kept(*reply, prompt=prompt)
    one.lockstep.enqueue_follow(head)

    batch = one.scheduler._try_schedule_tp_follow()

    assert batch.rebuild_rids == {"v"}, "the follower took v's row as one of its own"
    assert follower._streams["v"]["main"].lease == leader._streams["v"]["main"].lease, (
        "the follower holds other cached pages for v than rank 0"
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_no_rank_above_one_marks_a_request_undroppable_after_admission_on_its_own(rank):
    """No move tells the other ranks that a request lost its log after admission, so a rank that marked it alone
    would reserve host room or guarantee it where the others don't, and their counts would part."""
    kv = _manager(rank)
    _ingest(kv, "r", _tokens(PAGE_SIZE, 1))

    with pytest.raises(AssertionError, match="above one rank"):
        kv.refuse_drops("r")


def test_window_page_on_colliding_full_page_keeps_tp_ranks_in_lockstep_and_reusable():
    """When b refills an evicted middle window page whose full page a already filed, rank 0 may lease c before
    committing b while the follower commits b first. Filing at the root keeps both ranks' trees and eviction
    orders identical, prevents follower divergence, and recovers the full 48-token hit on repeat."""
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    shared = _tokens(6 * PAGE_SIZE + 4, seed=0)  # 100 tokens: full pages 0-5, window pages (8 tokens) 0-11
    for kv in ranks:
        _ingest(kv, "a", shared)
        if kv is leader:
            assert _follow(follower, _send(leader, "a"))
        _run(kv, "a", shared)
    rooted = [fingerprint(ROOT, key) for key in leader._streams["a"]["main"].chain.keys]
    for kv in ranks:
        kv.remove_request("a")
    # Drop middle window page 5 (tokens 40-48, ends on full page 2) on both ranks, as LRU eviction does.
    w5 = leader.prefix_cache._window_key(rooted[leader.prefix_cache._ends_on(1, 5)], 1, 5)
    for kv in ranks:
        kv._index._remove(kv._index.page_for(w5))

    # b shares tokens 0-48: its hit walks back to 32, so it rewrites full page 2 (collision) and window page 5.
    b = shared[:48] + _tokens(52, seed=9)
    for kv in ranks:
        _ingest(kv, "b", b)
    assert _follow(follower, _send(leader, "b"))
    steps = {kv: _step(kv, "b", len(b)) for kv in ranks}
    assert leader._streams["b"]["main"].stored_len == 32

    # LR/RL race: rank 0 leases c (retaining full page 2) before committing b; follower commits b before adopting c.
    for kv in ranks:
        _ingest(kv, "c", shared)
    head = _send(leader, "c")
    leader.commit(steps[leader], _ctx("b"))
    follower.commit(steps[follower], _ctx("b"))
    assert _follow(follower, head)

    # w5 is refilled at the root on both ranks, recovering the full 48-token hit on a repeat of b's prefix.
    assert [kv._index.parent_key(kv._index.page_for(w5)) for kv in ranks] == [None, None]
    for kv in ranks:
        kv.remove_request("b")
        kv.remove_request("c")
    rep = shared[:48] + _tokens(20, seed=11)
    for kv in ranks:
        _ingest(kv, "rep", rep)
    assert _send(leader, "rep").prefix_hits["wire-rep"]["kv"].end == 48
    for kv in ranks:
        kv.remove_request("rep")

    # Both ranks evict 12 pages in lockstep; later requests refilling and hitting stay identical.
    evicted = [kv._evict(12) for kv in ranks]
    assert evicted == [12, 12]
    d = shared[:32] + _tokens(20, seed=13)
    for kv in ranks:
        _ingest(kv, "d", d)
    assert _follow(follower, _send(leader, "d"))
    for kv in ranks:
        _run(kv, "d", d)
        kv.remove_request("d")
    e = shared[:32] + _tokens(20, seed=17)
    for kv in ranks:
        _ingest(kv, "e", e)
    assert _follow(follower, _send(leader, "e"))
    for kv in ranks:
        kv.remove_request("e")
        kv.assert_pages_conserved()


def test_follower_exits_when_window_group_or_walk_start_pages_diverge():
    """adopt_cached_prefix raises (and lockstep exits) when a follower's window-group pages differ from rank 0's
    or when it lacks a walk-start window page rank 0 sent, even if full-layer pages match."""
    # Case 1: group 0 matches, group 1 holds a different page under window page 11.
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    tokens = _tokens(6 * PAGE_SIZE + 4, seed=41)
    _cache(ranks, "a", tokens)
    rooted = [fingerprint(ROOT, key) for key in leader._streams["a"]["main"].chain.keys]
    for kv in ranks:
        kv.remove_request("a")
    w11 = follower.prefix_cache._window_key(rooted[5], 1, 11)
    follower._index._remove(follower._index.page_for(w11))
    other = follower._arena.acquire(1)[0]
    follower._index.insert(w11, other, None)
    follower._arena.release([other])
    for kv in ranks:
        _ingest(kv, "b", tokens)
    with pytest.raises(SystemExit, match="group 1's pages"):
        _follow(follower, replace(_send(leader, "b"), page_trails={}))

    # Case 2: group 0 and group 1 at end (96) match, but follower lacks a walk-start window page at 48.
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    parts = (_tokens(3 * PAGE_SIZE, seed=42), _tokens(3 * PAGE_SIZE, seed=43), _tokens(PAGE_SIZE, seed=44))
    for kv in ranks:
        _ingest(kv, "a", *parts)
        _run(kv, "a", *parts)
    rooted = [fingerprint(ROOT, key) for key in leader._streams["a"]["main"].chain.keys]
    for kv in ranks:
        kv.remove_request("a")
    w5 = follower.prefix_cache._window_key(rooted[follower.prefix_cache._ends_on(1, 5)], 1, 5)
    follower._index._remove(follower._index.page_for(w5))
    for kv in ranks:
        _ingest(kv, "b", *parts)
    with pytest.raises(SystemExit, match="lacks the window"):
        _follow(follower, replace(_send(leader, "b"), page_trails={}))


def test_dropped_window_rebuild_under_tp_preserves_hit_when_dropped_held_is_below_cached_prefix():
    """When a request is dropped partway through its prompt (dropped.held < cached prefix) on a window pool,
    rank 0 caps its lease at dropped.held - 1 so followers receive the window at that boundary instead of
    leasing past it and recutting to 0."""
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    prompt = _tokens(6 * PAGE_SIZE + 4, seed=21)  # 100 tokens (_takeable = 6 pages = 96)
    held_before_drop = 4 * PAGE_SIZE  # 64 tokens, below the 96-token cached prefix
    for kv in ranks:
        kv.ingest_request("v", replace(_config([prompt], decode=4), rebuildable=True))
        step = KVStep(segments=(Segment("v", "main", held_before_drop),))
        assert kv.admit(step, _ctx("v")).ok
        kv.plan(step, _ctx("v"))
        kv.commit(step, _ctx("v"))
        kv.drop("v", held_before_drop)
    _cache(ranks, "a", prompt)
    for kv in ranks:
        kv.remove_request("a")
    assert StepRunner({"kv": leader}, node_resources={NODE: ["kv"]}).admit_retrieve("v", NODE, WALK).ready
    follower.replay(MoveKind.RESERVE, "v", leader.pool.allotments["v"].pages, [])

    head = _send(leader, "v")
    assert _follow(follower, head)
    answers = [
        StepRunner({"kv": kv}, node_resources={NODE: ["kv"]})
        .resolve_cached_prefix("v", NODE, WALK, ARNodeInputs(input_seq_len=len(prompt)))
        for kv in ranks
    ]

    # Capped below dropped.held (64) to 48 (3 full pages, window 24-48), never leased at 96 and recut to 0.
    assert answers[0].tokens == 3 * PAGE_SIZE and answers[0] == answers[1]
    assert leader._streams["v"]["main"].lease.end == 3 * PAGE_SIZE
    assert leader._streams["v"]["main"].lease == follower._streams["v"]["main"].lease
    assert leader.prefix_cache.rebuild_pages[NODE] == 3
    assert follower.prefix_cache.rebuild_pages.get(NODE, 0) == 0
    for kv in ranks:
        kv.assert_pages_conserved()


def test_tp_prefix_cache_metrics_reported_only_by_leader():
    """Both leader and follower run `apply_cached_prefix`, but `WorkerMetrics` exports
    `mstar_prefix_cache_*` counters only on the rank leading the node."""
    from types import SimpleNamespace

    from mstar.observability import catalog
    from mstar.observability.recorders import EdgeTransfers
    from mstar.worker.worker_metrics import WorkerMetrics

    ranks = leader, follower = _manager(0), _manager(1)
    shared = _tokens(4 * PAGE_SIZE, seed=71)
    _cache(ranks, "a", shared)
    prompt = shared[:3 * PAGE_SIZE] + _tokens(8, seed=72)
    for kv in ranks:
        _ingest(kv, "b", prompt)
    assert _follow(follower, _send(leader, "b"))

    runners = [StepRunner({"kv": kv}, node_resources={NODE: ["kv"]}) for kv in ranks]
    inputs = ARNodeInputs(input_seq_len=len(prompt))

    def _metrics(runner: StepRunner, components: frozenset[str]) -> WorkerMetrics:
        engine = SimpleNamespace(
            prefix_tokens=lambda: runner.prefix_tokens,
            paged_kv_caches=lambda: [],
            spec_counts=lambda: {},
        )
        m = WorkerMetrics(
            worker_id="w", interval_s=1.0, components=components, engine=engine,
            scheduler=SimpleNamespace(pending_rows=lambda: {}),
            rebuilds=SimpleNamespace(pool=None, nodes=frozenset()),
            send=lambda _: None, enable_transfers=lambda: EdgeTransfers(""), preemptions={},
        )
        m.start_counting()
        return m

    leader_m = _metrics(runners[0], frozenset({NODE}))
    follower_m = _metrics(runners[1], frozenset())

    for runner in runners:
        prefix = runner.resolve_cached_prefix("b", NODE, WALK, inputs)
        assert prefix is not None and prefix.tokens == 3 * PAGE_SIZE
        runner.apply_cached_prefix("b", NODE, WALK, inputs, prefix)

    # Both ranks record tokens on their StepRunner; only the leader's WorkerMetrics exports them.
    assert runners[0].prefix_tokens == {NODE: (len(prompt), 3 * PAGE_SIZE)}
    assert runners[1].prefix_tokens == {NODE: (len(prompt), 3 * PAGE_SIZE)}

    def _values(snaps, name):
        snap = {s.name: s for s in snaps}[name]
        return {tuple(row): v for row, v in zip(snap.label_values, snap.values, strict=True)}

    l_snaps, f_snaps = leader_m.snapshot(), follower_m.snapshot()
    assert _values(l_snaps, catalog.PREFIX_CACHE_QUERY_TOKENS.name) == {(NODE,): len(prompt)}
    assert _values(l_snaps, catalog.PREFIX_CACHE_HIT_TOKENS.name) == {(NODE,): 3 * PAGE_SIZE}
    assert _values(f_snaps, catalog.PREFIX_CACHE_QUERY_TOKENS.name) == {}
    assert _values(f_snaps, catalog.PREFIX_CACHE_HIT_TOKENS.name) == {}


def test_tp_measure_time_window_lease_give_back_and_re_lease_conserves_pages():
    """Above one rank, rank 0 may lease a window prompt at measure time and give it back when the row is left
    out of the step; giving it back clears the lease and _shared, and a later lease adopts cleanly."""
    ranks = leader, follower = _manager(0, window=24, max_num_pages=64), _manager(1, window=24, max_num_pages=64)
    shared = _tokens(6 * PAGE_SIZE + 4, seed=51)
    _cache(ranks, "a", shared)
    prompt = shared[:6 * PAGE_SIZE] + _tokens(20, seed=52)
    for kv in ranks:
        _ingest(kv, "b", prompt)

    lease = leader.lease_cached_prefix("b", NODE, WALK)
    assert lease is not None and lease.end == 6 * PAGE_SIZE and leader.pool.shared > 0
    leader.release_cached_prefix("b", NODE, WALK)
    assert leader._streams["b"]["main"].lease is None and leader.pool.shared == 0
    leader.assert_pages_conserved()

    assert _follow(follower, _send(leader, "b"))
    for kv in ranks:
        _run(kv, "b", prompt)
        kv.remove_request("a")
        kv.remove_request("b")
        kv.assert_pages_conserved()


@pytest.mark.parametrize("mode", ["tp", "sp"])
def test_context_parallel_window_pool_prefix_caches_end_to_end(mode):
    """A window pool placed over 2 TP or SP partners (`context_parallel=True`) stripes full layers and keeps
    window layers whole in half-sized pages (`placed_groups`); both ranks prefix-cache and reuse both groups."""
    from mstar.distributed.communication import CommGroup, JointGroups
    from mstar.engine.resources.kv.plan import SINK_PAGE

    cfg = PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=8, max_seq_len=256, num_qo_heads=2,
        max_num_pages=48, page_size=PAGE_SIZE, prefix_cache_tp=True, context_parallel=True,
    )
    cfg.keep_window(32, (1,))
    ranks = []
    for rank in range(2):
        cfg.shard(2 if mode == "tp" else 1)
        group = CommGroup(my_global_rank=rank, my_group_rank=rank, group_members=[0, 1])
        joint = (
            JointGroups(tp_group=group, sp_group=CommGroup.trivial(), instance=group)
            if mode == "tp" else JointGroups(tp_group=CommGroup.trivial(), sp_group=group, instance=group)
        )
        kv = KVManager(
            cfg=cfg, name="kv", joint_comm_group=joint, transfer_engine_info=None,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        kv.enable_prefix_cache(ROOT, WALKS)
        ranks.append(kv)
    leader, follower = ranks
    assert leader._groups[0].page_size == PAGE_SIZE and leader._groups[1].page_size == PAGE_SIZE // 2

    shared = _tokens(6 * PAGE_SIZE + 4, seed=31)
    _cache(ranks, "a", shared)
    prompt = shared[:6 * PAGE_SIZE] + _tokens(20, seed=32)
    for kv in ranks:
        _ingest(kv, "b", prompt)
    assert _follow(follower, _send(leader, "b"))
    steps = [_step(kv, "b", len(prompt)) for kv in ranks]
    assert steps[0].segments[0].span == 20, "context-parallel window repeat missed the 96-token cached prefix"
    # Full layer writes stripe 1-of-2 across partners; window layer writes land whole on every partner.
    written = [[(kv._current_plan_states["main", g].token_to_page != SINK_PAGE).tolist() for kv in ranks]
               for g in (0, 1)]
    assert all(sum(owners) == 1 for owners in zip(*written[0], strict=True))
    assert all(all(rank) for rank in written[1])
    for kv, step in zip(ranks, steps, strict=True):
        kv.commit(step, _ctx("b"))
        kv.assert_pages_conserved()
    assert leader._streams["b"]["main"].pages() == follower._streams["b"]["main"].pages()
    assert leader._streams["b"]["main"].page_indices[:6] == leader._streams["a"]["main"].page_indices[:6]
    # a holds window pages covering 64-100 (pages 8-12); b at 116 tokens holds 80-116, sharing pages 10-11 (80-96).
    a_win, b_win = (leader._streams[rid]["main"].later[0].page_indices for rid in "ab")
    assert b_win[:2] == a_win[2:4]

def _write(kv: KVManager, rid: str, length: int, walk: str) -> None:
    step, ctx = KVStep(segments=(Segment(rid, "main", length),)), _ctx(rid, walk)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)
