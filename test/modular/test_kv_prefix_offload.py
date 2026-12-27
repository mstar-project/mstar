"""Moving a request's pages once some of them are shared with the index.

A read-in pulls a prefill rank's pages across the wire, and the ones it is
pulling are often pages this cache wrote itself for an earlier request. Probing
the index first leaves the transfer with whatever is genuinely new, which for a
second turn of the same conversation can be nothing at all.

An offload meets the same sharing from the other side. A page the suspended
request shares with the index can be evicted while it is away, so reload takes
back what the index still holds and copies the rest from the host into fresh
pages.
"""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources import StepAllowance
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv import page_copier
from mstar.engine.resources.kv import prefix_cache as prefix_cache_mod
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.cpu_page_pool import PageCopies
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import (
    KVManager,
    KVSequenceInfo,
    PublishedKVInfo,
)
from mstar.engine.resources.step import Segment, StepContext
from mstar.model.submodule_base import ARNodeInputs

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the host pool pins its memory"
)

PAGE_SIZE = 16
ROOT = b"a root"
NODE = "LLM"
WALK = "prefill"
PEER = "peer-ipc-handle"


class _StubTransfer:
    """Records retrieves instead of moving bytes."""

    started: list[dict] = []

    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs
        return "own-ipc-handle"

    def owns_transfer_info(self, transfer_info, **kwargs):
        del kwargs
        return transfer_info == self.get_kv_transfer_info()

    def remove_request(self, request_id):
        del request_id

    def start_async_retrieve(self, **kwargs):
        type(self).started.append(kwargs)

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    _StubTransfer.started = []
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(
    max_num_pages: int = 64, cpu_offload_pages: int = 0, layout: KVLayout = KVLayout.NHD,
) -> KVManager:
    mla = (dict(kv_lora_rank=3, qk_rope_head_dim=1, num_qo_heads=2)
           if layout == KVLayout.MLA else {})
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096,
            max_num_pages=max_num_pages, page_size=PAGE_SIZE,
            cpu_offload_pages=cpu_offload_pages, layout=layout, **mla,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cuda" if cpu_offload_pages else "cpu"),
        dtype=torch.float32,
        host_allowance=StepAllowance(),
    )
    kv.enable_prefix_cache(ROOT)
    return kv


def _keys(tokens: list[int]) -> list[bytes]:
    return chain([
        tokens[at:at + PAGE_SIZE] for at in range(0, len(tokens), PAGE_SIZE)
    ])


def _ingest(kv: KVManager, rid: str, tokens: list[int]) -> None:
    whole = len(tokens) // PAGE_SIZE
    kv.ingest_request(rid, KVReqConfig(
        prefix_keys={"main": _keys(tokens)},
        prefix_tail={"main": tokens[whole * PAGE_SIZE:]},
        kv_layout={"main": StreamLayout(spans=(PrefixSpan(len(tokens), len(tokens), WALK),), keyed_spans=1)},
    ))


def _run(kv: KVManager, rid: str, tokens: list[int]) -> None:
    step = KVStep(segments=(Segment(rid, "main", len(tokens)),))
    ctx = StepContext(
        request_ids=(rid,), graph_walk=WALK, slot=0, capture=False,
    )
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def _serve(kv: KVManager, rid: str, tokens: list[int]) -> None:
    _ingest(kv, rid, tokens)
    inputs = ARNodeInputs(input_seq_len=len(tokens))
    prefix = kv.resolve_cached_prefix(rid, NODE, WALK, inputs)
    kv.apply_cached_prefix(rid, NODE, WALK, inputs, prefix)
    held = prefix.tokens if prefix is not None else 0
    step = KVStep(segments=(Segment(rid, "main", len(tokens) - held),))
    ctx = StepContext(request_ids=(rid,), graph_walk=WALK, slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def _paint(kv: KVManager, pages: list[int], base: float) -> torch.Tensor:
    for i, page in enumerate(pages):
        kv.kv_cache.tensor[:, page] = base + i
    return kv.kv_cache.tensor[:, pages].clone()


def _scribble_free(kv: KVManager) -> None:
    kv.kv_cache.tensor[:, kv._arena.free_pages()] = -99.0


def _published(kv: KVManager, rid: str, seq_len: int, pages: list[int]):
    """What a prefill rank would publish for ``rid``."""
    del kv, rid
    return PublishedKVInfo.build_for_rank(0, 1, {"main": KVSequenceInfo(
        seq_len=seq_len, latest_kv_transfer_info=PEER, page_indices=pages,
    )})


# ── read-in ─────────────────────────────────────────────────────────────


def test_a_read_in_only_moves_what_this_cache_does_not_already_hold():
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", tokens)
    kv.remove_request("a")

    _ingest(kv, "b", tokens + list(range(1000, 1032)))
    out = kv.admit_retrieve("b", NODE, WALK, _published(kv, "b", 96, list(range(6))))

    assert out.ok, "the read-in was refused"
    assert len(_StubTransfer.started) == 1, (
        "the read this request needed was never started"
    )
    assert _StubTransfer.started[0]["start_len"] == 64, (
        "the read moved pages this cache already held"
    )
    assert _StubTransfer.started[0]["end_len"] == 96, (
        "the read stopped short of what the other side published"
    )
    kv.assert_pages_conserved()


def test_a_read_in_hashes_the_prompt_with_the_lock_down(monkeypatch):
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", tokens)
    kv.remove_request("a")
    _ingest(kv, "b", tokens)
    real = manager_mod.fingerprint

    def _fingerprint(*fields):
        free = []

        def _try():
            if kv._lock.acquire(blocking=False):
                kv._lock.release()
                free.append(True)

        attempt = threading.Thread(target=_try)
        attempt.start()
        attempt.join()
        assert free, "a key was hashed with the manager's lock held"
        return real(*fields)

    for module in (manager_mod, prefix_cache_mod):
        monkeypatch.setattr(module, "fingerprint", _fingerprint)

    assert kv.admit_retrieve(
        "b", NODE, WALK, _published(kv, "b", 64, list(range(4))),
    ).ok, "the read-in was refused"
    assert kv._streams["b"]["main"].stored_len == 64, "the read-in matched nothing"
    kv.assert_pages_conserved()


def test_a_read_in_that_matches_everything_published_moves_nothing():
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", tokens)
    kv.remove_request("a")

    _ingest(kv, "b", tokens)
    out = kv.admit_retrieve("b", NODE, WALK, _published(kv, "b", 64, list(range(4))))

    assert out.ok, "the read-in was refused"
    assert _StubTransfer.started == [], (
        "a transfer was started for bytes that were already here"
    )
    assert kv._streams["b"]["main"].stored_len == 64, (
        "the local match was not counted as tokens the stream holds"
    )
    kv.assert_pages_conserved()


def test_a_read_in_with_nothing_local_moves_all_of_it():
    kv = _manager()
    _ingest(kv, "b", list(range(2000, 2064)))

    out = kv.admit_retrieve("b", NODE, WALK, _published(kv, "b", 64, list(range(4))))

    assert out.ok, "the read-in was refused"
    assert _StubTransfer.started[0]["start_len"] == 0, (
        "a cache holding none of this prompt still skipped part of the read"
    )
    kv.assert_pages_conserved()


# ── offload ─────────────────────────────────────────────────────────────


@requires_cuda
def test_a_shared_page_can_be_evicted_while_its_request_is_away():
    kv = _manager(cpu_offload_pages=32)
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", tokens)
    shared = list(kv._streams["a"]["main"].page_indices)
    assert kv._index.pages(), "nothing was indexed, so nothing is shared"

    assert kv.offload("a") > 0, "the request did not move to the host"
    freed = len(kv._index.evict(len(shared)))

    assert freed > 0, (
        "the pages the request left behind could not be given back while it "
        "was away, which is the whole reason its host copy is the good one"
    )
    assert kv.reload("a"), "the request could not come back"
    stream = kv._streams["a"]["main"]
    assert stream.stored_len == len(tokens), (
        "the reload brought back fewer tokens than the request had written"
    )
    assert not set(stream.page_indices) & set(shared), (
        "reload took back pages that had been handed to someone else"
    )
    kv.assert_pages_conserved()


@requires_cuda
def test_a_reload_takes_back_pages_only_the_index_was_holding():
    kv = _manager(max_num_pages=9, cpu_offload_pages=32)
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", tokens)
    assert kv.offload("a") > 0, "the request did not move to the host"
    # a second request fills what is left and ends, so every page in the pool
    # is one only the index holds
    other = list(range(1000, 1064))
    _ingest(kv, "b", other)
    _run(kv, "b", other)
    kv.remove_request("b")
    cached = set(kv._index.pages())
    assert kv._arena.num_free == 0, "the pool had room, so nothing had to be given back"

    assert kv.reload("a"), (
        "a request offloaded to make room could not come back to a pool of "
        "pages nobody was using"
    )
    assert set(kv._streams["a"]["main"].page_indices) <= cached, (
        "the pages the reload took did not come out of the index"
    )
    kv.assert_pages_conserved()


@requires_cuda
def test_a_pool_of_running_requests_still_refuses_a_reload():
    kv = _manager(max_num_pages=9, cpu_offload_pages=32)
    tokens = list(range(64))
    kv.ingest_request("a", KVReqConfig())
    _run(kv, "a", tokens)
    assert kv.offload("a") > 0, "the request did not move to the host"
    for rid, base in (("b", 1000), ("c", 2000)):
        others = list(range(base, base + 64))
        _ingest(kv, rid, others)
        _run(kv, rid, others)
    assert kv._arena.num_free == 0, "the pool had room, so a refusal proves nothing"

    assert not kv.reload("a"), (
        "the reload took pages two running requests are still reading"
    )
    assert kv.is_offloaded("a"), "a refused reload moved the request anyway"
    kv.assert_pages_conserved()


SHARED = list(range(4 * PAGE_SIZE))


@requires_cuda
@pytest.mark.parametrize("layout", [KVLayout.NHD, KVLayout.MLA])
def test_every_page_comes_back_byte_for_byte(layout):
    kv = _manager(cpu_offload_pages=32, layout=layout)
    _serve(kv, "seed", SHARED + [1])
    _serve(kv, "a", SHARED + list(range(100, 100 + 2 * PAGE_SIZE + 3)))
    expected = _paint(kv, kv._streams["a"]["main"].page_indices, base=1.0)

    assert kv.offload("a") > 0, "a did not move to the host"
    # a's own keyed pages leave the device index, so they come back from the host
    kv._index.evict(2)
    _scribble_free(kv)
    assert kv.reload("a"), "a did not come back"

    assert torch.equal(kv.kv_cache.tensor[:, kv._streams["a"]["main"].page_indices], expected), (
        "a page came back from the round trip with other bytes"
    )
    kv.assert_pages_conserved()




@requires_cuda
def test_copies_by_key_do_not_block_the_host():
    kv = _manager(cpu_offload_pages=32)
    assert not isinstance(kv._cpu_pool._copier, page_copier.TorchCopier), (
        "no 2D async memcpy binding loaded on a CUDA or ROCm build of torch"
    )
    prompt = list(range(6 * PAGE_SIZE + 3))
    _serve(kv, "a", prompt)
    torch.cuda.synchronize()

    torch.cuda._sleep(500_000_000)  # a few hundred ms of compute ahead of the copies
    start = time.perf_counter()
    assert kv.offload("a") > 0
    kv._index.evict(6)
    assert kv.reload("a")
    elapsed = time.perf_counter() - start
    assert elapsed < 0.05, f"the host waited {elapsed * 1e3:.0f} ms on an offload and reload by key"


def _commit(kv: KVManager) -> KVStep:
    """A step's commit, as the engine runs it."""
    step = KVStep(segments=())
    kv.commit(step, StepContext(request_ids=(), graph_walk=WALK, slot=0, capture=False))
    return step


def _step(kv: KVManager) -> None:
    """A step's commit, then its outputs on the host once the worker has seen the step finish."""
    kv.after_output_copy(_commit(kv))


def _land(kv: KVManager) -> None:
    torch.cuda.synchronize()
    with kv._lock:
        kv._land_host_copies()
        kv._host_writes.land()


@requires_cuda
@pytest.mark.parametrize("layout", [KVLayout.NHD, KVLayout.MLA])
def test_every_page_written_ahead_comes_back_byte_for_byte(layout):
    kv = _manager(cpu_offload_pages=32, layout=layout)
    prompt = SHARED + list(range(100, 100 + 2 * PAGE_SIZE))
    _serve(kv, "a", prompt + [1, 2])
    pages = kv._streams["a"]["main"].page_indices[:6]
    expected = _paint(kv, pages, base=1.0)
    kv.kv_cache.tensor[:, pages] = 0.0
    torch.cuda.synchronize()
    # The paint queues behind compute, one page at a time, since a list index would copy to the device and make
    # the host wait. A write that doesn't wait for the commit after the paint copies stale bytes.
    torch.cuda._sleep(100_000_000)
    for i, page in enumerate(pages):
        kv.kv_cache.tensor[:, page] = 1.0 + i
    kv.remove_request("a")
    step = _commit(kv)
    # the worker waits on the step's completion event before the hook runs
    torch.cuda.synchronize()
    kv.after_output_copy(step)
    _land(kv)
    assert kv._evict(6) == 6
    _scribble_free(kv)

    _ingest(kv, "b", prompt + [7, 8])
    assert not kv.admit_retrieve("b", NODE, WALK, None).ready
    _land(kv)
    inputs = ARNodeInputs(input_seq_len=len(prompt) + 2)
    assert kv.resolve_cached_prefix("b", NODE, WALK, inputs).tokens == len(prompt)

    assert torch.equal(kv.kv_cache.tensor[:, kv._streams["b"]["main"].lease.pages()], expected), (
        "a page written to the host and copied back came back with other bytes"
    )


@requires_cuda
@pytest.mark.parametrize("queued", ["copy_in", "copy_out"])
def test_a_write_waits_for_a_queued_copy_of_its_host_page(queued):
    kv = _manager(cpu_offload_pages=32)
    pool, device = kv._cpu_pool, kv.kv_cache.tensor
    device[:, 1], device[:, 2] = 1.0, 2.0
    pool.copy_out(device, PageCopies(gpu=[1], cpu=[0]))
    # so the next copy is the only one queued since a write last waited on the copy stream
    pool.write(device, PageCopies(gpu=[1], cpu=[1]))
    torch.cuda.synchronize()

    with torch.cuda.stream(pool._stream):
        torch.cuda._sleep(100_000_000)
    getattr(pool, queued)(device, PageCopies(gpu=[3] if queued == "copy_in" else [1], cpu=[0]))
    # host page 0 taken by a write, as if `reload` or `_abandon_claims` had released it with its copy queued
    pool.write(device, PageCopies(gpu=[2], cpu=[0]))
    torch.cuda.synchronize()

    if queued == "copy_in":
        assert torch.equal(device[:, 3], device[:, 1]), "a write replaced a host page before a queued copy read it"
    else:
        assert torch.equal(pool.cpu_kv_cache[:, 0], device[:, 2].cpu()), "a queued copy replaced a page just written"


@requires_cuda
def test_only_a_moves_copies_hold_up_a_write():
    """Pages fetched for a prefix hit stay held until they land, so a write behind them has nothing to wait for."""
    kv = _manager(cpu_offload_pages=32)
    pool, device = kv._cpu_pool, kv.kv_cache.tensor
    pool.write(device, PageCopies(gpu=[1], cpu=[1]))
    torch.cuda.synchronize()
    with torch.cuda.stream(pool._get_stream()):
        torch.cuda._sleep(500_000_000)
    fetched = pool.fetch(device, PageCopies(gpu=[3], cpu=[1]))
    assert not pool.moving
    pool.write(device, PageCopies(gpu=[2], cpu=[2]))
    pool.record_write().synchronize()
    assert not fetched.query(), "a write waited for the pages of a hit"

    pool.copy_in(device, PageCopies(gpu=[4], cpu=[1]))
    assert pool.moving
    torch.cuda.synchronize()
    assert not pool.moving


@requires_cuda
@pytest.mark.parametrize("move", ["copy_in", "copy_out"])
def test_a_move_that_raises_midway_still_holds_up_a_write(monkeypatch, move):
    """The move's host pages are released, and what it queued before the error still reads or writes them."""
    kv = _manager(cpu_offload_pages=32)
    pool, device = kv._cpu_pool, kv.kv_cache.tensor

    def copy(dst, dst_pages, src, src_pages, stream):
        with torch.cuda.stream(stream):
            torch.cuda._sleep(500_000_000)
        raise RuntimeError("cudaMemcpy2DAsync failed")

    monkeypatch.setattr(pool, "_copier", SimpleNamespace(copy=copy))
    with pytest.raises(RuntimeError):
        getattr(pool, move)(device, PageCopies(gpu=[1], cpu=[1]))
    assert pool.moving
    torch.cuda.synchronize()


@requires_cuda
def test_a_write_ahead_does_not_block_the_host():
    kv = _manager(cpu_offload_pages=32)
    _serve(kv, "a", list(range(6 * PAGE_SIZE + 3)))
    torch.cuda.synchronize()

    torch.cuda._sleep(500_000_000)  # a few hundred ms of compute ahead of the commit
    start = time.perf_counter()
    kv.remove_request("a")
    _step(kv)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.05, f"the host waited {elapsed * 1e3:.0f} ms on a write ahead of eviction"
    assert len(kv._host_writes._writing) == 6, "the step queued no write"
