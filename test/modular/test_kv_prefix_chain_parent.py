"""A page is filed under the one before it only where its stream holds the page the index named.

Two things separate a stream from the pages the index holds for it. Two requests
filling the same page in one batch both write a copy, but only the first to
commit gets the entry, so the loser goes on holding a page nobody else can
reach. And when a request is reloaded, the pages the index dropped are copied
from the host into fresh pages, and another request can index those keys before
the reload does.

In both cases the stream's next page can't go under its own copy, which the
index has never heard of: the insert refuses that, because a parent has to
outlive its children. Nor does it go under the page the index named. The
stream doesn't hold that one, and a held page keeps every page above it from
being evicted, so the pool lost them for as long as the stream ran. A later
request that holds both puts the page back under it.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources import StepAllowance
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.keys import chain, fingerprint
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import Segment, StepContext
from mstar.model.submodule_base import ARNodeInputs

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the host pool pins its memory"
)

PAGE_SIZE = 16
ROOT = b"a root"
WALK = "prefill"


class _StubTransfer:
    """No engine, no bytes moved."""

    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del kwargs
        return transfer_info == self.get_kv_transfer_info()

    def remove_request(self, request_id):
        del request_id

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(max_num_pages: int = 64, cpu_offload_pages: int = 0) -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096,
            max_num_pages=max_num_pages, page_size=PAGE_SIZE,
            cpu_offload_pages=cpu_offload_pages,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cuda" if cpu_offload_pages else "cpu"),
        dtype=torch.float32,
        host_allowance=StepAllowance(),
    )
    kv.enable_prefix_cache(ROOT)
    return kv


def _ingest(kv: KVManager, rid: str, tokens: list[int]) -> None:
    whole = len(tokens) // PAGE_SIZE
    kv.ingest_request(rid, KVReqConfig(
        prefix_keys={"main": chain([
            tokens[at:at + PAGE_SIZE] for at in range(0, len(tokens), PAGE_SIZE)
        ])},
        prefix_tail={"main": tokens[whole * PAGE_SIZE:]},
        kv_layout={"main": StreamLayout(spans=(PrefixSpan(len(tokens), len(tokens), WALK),), keyed_spans=1)},
    ))


def _batch(kv: KVManager, rids: tuple[str, ...], span: int) -> None:
    """One step carrying a segment for every rid, as a real batch does."""
    step = KVStep(segments=tuple(Segment(rid, "main", span) for rid in rids))
    ctx = StepContext(
        request_ids=rids, graph_walk=WALK, slot=0, capture=False,
    )
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def _indexed_page(kv: KVManager, rid: str, page: int) -> int | None:
    keys = kv._streams[rid]["main"].chain.keys
    return kv._index.page_for(fingerprint(ROOT, keys[page]))


# ── two requests filling the same page at once ──────────────────────────


def test_the_loser_keeps_its_own_page_and_the_index_keeps_one_entry():
    kv = _manager()
    tokens = list(range(64))
    for rid in ("r0", "r1"):
        _ingest(kv, rid, tokens)

    _batch(kv, ("r0", "r1"), PAGE_SIZE)

    assert len(kv._index.pages()) == 1, "two copies of one page were both indexed"
    pages = {rid: kv._streams[rid]["main"].page_indices[0] for rid in ("r0", "r1")}
    assert pages["r0"] != pages["r1"], "the two requests shared a page they filled"
    kv.assert_pages_conserved()


def _race(kv: KVManager, prompt: list[int]) -> tuple[str, str, set[int]]:
    """r0 and r1 compute one new ``prompt`` in the same batch, then a page each of their own. Returns the one whose
    copy the index named, the other, and the named pages."""
    for rid, tail in (("r0", 100), ("r1", 200)):
        _ingest(kv, rid, prompt + [tail] * 4 * PAGE_SIZE)
    _batch(kv, ("r0", "r1"), len(prompt))
    named = {_indexed_page(kv, "r0", page) for page in range(len(prompt) // PAGE_SIZE)}
    winner = "r0" if named <= set(kv._streams["r0"]["main"].page_indices) else "r1"
    _batch(kv, ("r0", "r1"), 4 * PAGE_SIZE)
    return winner, "r1" if winner == "r0" else "r0", named


def test_the_winners_pages_can_be_evicted_once_it_ends_while_the_loser_runs():
    """The loser's next page went under the winner's pages, which then couldn't be evicted until the loser ended
    too. A loser that needed most of the pool waited for pages nothing held."""
    kv = _manager()
    winner, loser, named = _race(kv, list(range(64)))

    kv.remove_request(winner)

    assert named <= set(kv._index.evictable()), f"{loser} keeps pages it holds its own copies of from being evicted"
    kv.assert_pages_conserved()


def test_the_losers_next_turn_puts_its_pages_back_under_the_prompt():
    """With nothing under it, the prompt's last page is dropped before the loser's newer pages, which no lookup can
    then reach."""
    kv = _manager()
    prompt = list(range(64))
    winner, loser, _ = _race(kv, prompt)
    for rid in (winner, loser):
        kv.remove_request(rid)
    turn = prompt + [200 if loser == "r1" else 100] * 4 * PAGE_SIZE + [300] * 4 * PAGE_SIZE

    _ingest(kv, "second", turn)
    assert kv.resolve_cached_prefix("second", "LLM", WALK, ARNodeInputs(input_seq_len=len(turn))).tokens == 128
    _batch(kv, ("second",), len(turn) - 128)
    kv.remove_request("second")
    kv._index.evict(4 + 2)    # the winner's own four pages, then two of this chat's

    _ingest(kv, "third", turn + [400] * PAGE_SIZE)
    hit = kv.resolve_cached_prefix("third", "LLM", WALK, ARNodeInputs(input_seq_len=len(turn) + PAGE_SIZE))
    assert hit.tokens == 160, "the cache dropped the chat's first pages before its last ones"
    kv.assert_pages_conserved()


# ── a request that came back onto different pages ───────────────────────


@requires_cuda
def test_a_reloaded_request_files_its_next_page_with_no_parent():
    kv = _manager(cpu_offload_pages=64)
    tokens = list(range(160))
    for rid in ("a", "b"):
        _ingest(kv, rid, tokens)
    _batch(kv, ("a",), 80)
    indexed = len(kv._index.pages())

    assert kv.offload("a") > 0, "the request did not move to the host"
    # a's pages leave the index, so its reload copies them back from the host,
    # and b fills the same pages while that copy is queued
    kv._index.evict(5)
    copy_in = kv._cpu_pool.copy_in

    def copy_in_then_b(*args):
        copy_in(*args)
        _batch(kv, ("b",), 80)

    kv._cpu_pool.copy_in = copy_in_then_b
    assert kv.reload("a"), "the request could not come back"
    original = _indexed_page(kv, "b", 4)
    _batch(kv, ("a",), 80)

    assert len(kv._index.pages()) == indexed + 5, (
        "the pages filled after the reload never reached the index"
    )
    assert original not in kv._streams["a"]["main"].page_indices, (
        "reload handed back the very pages the index named, so this proves "
        "nothing about chaining onto a copy"
    )
    assert kv._index._parent[_indexed_page(kv, "a", 5)] is None, (
        "the reloaded stream chained onto a page it holds only a copy of"
    )
    kv.assert_pages_conserved()
