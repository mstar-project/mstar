"""A matched prefix is held from the probe until admit takes it over.

The probe runs on the CPU while the step is still being prepared, so between
matching and owning there is a window in which nothing but the lease stops the
pages being evicted or handed out. The window is not short: an allocation
failure sends the whole batch back through ``prepare_inputs``, so the same
stream is probed again, and the second answer has to be the first one without a
second reference being taken.
"""

from __future__ import annotations

import sys
import threading

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources import StepAllowance, StepRunner
from mstar.engine.resources.base import CachedPrefix
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.keys import chain, fingerprint
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import Segment, StepContext
from mstar.model.submodule_base import ARNodeInputs
from mstar.testing_utils.resource import StubResource

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the host pool pins its memory"
)

PAGE_SIZE = 16
ROOT = b"a root"
NODE = "LLM"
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


def _manager(max_num_pages: int = 32, cpu_offload_pages: int = 0) -> KVManager:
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


def _ctx(*rids: str) -> StepContext:
    return StepContext(
        request_ids=tuple(rids), graph_walk=WALK, slot=0, capture=False,
    )


def _keys(tokens: list[int]) -> list[bytes]:
    """The chain the preprocess worker would send for ``tokens``."""
    return chain([
        tokens[at:at + PAGE_SIZE] for at in range(0, len(tokens), PAGE_SIZE)
    ])


def _layout(n_tokens: int) -> dict[str, StreamLayout]:
    return {"main": StreamLayout(spans=(PrefixSpan(n_tokens, n_tokens, WALK),), keyed_spans=1)}


def _grow(kv: KVManager, rid: str, span: int, label: str = "main", **step) -> None:
    """One step's whole lifecycle: admit reserves, plan copies pre-forks,
    commit advances the lengths."""
    kvstep = KVStep(segments=(Segment(rid, label, span),), **step)
    ctx = _ctx(rid)
    assert kv.admit(kvstep, ctx).ok
    kv.plan(kvstep, ctx)
    kv.commit(kvstep, ctx)


def _seed(kv: KVManager, tokens: list[int]) -> list[bytes]:
    """Run one request to completion and index every full page it wrote.

    Stands in for the indexing that happens at commit; here the point is what
    a later request can then match.
    """
    keys = _keys(tokens)
    kv.ingest_request("seed", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(len(tokens))))
    _grow(kv, "seed", len(tokens))
    pages = kv._streams["seed"]["main"].page_indices
    parent = None
    for index, key in enumerate(keys[:len(tokens) // PAGE_SIZE]):
        kv._index.insert(fingerprint(ROOT, key), pages[index], parent)
        parent = pages[index]
    return keys


# ── matching ────────────────────────────────────────────────────────────


def test_a_second_request_with_the_same_prompt_matches_what_the_first_wrote():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))

    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens

    assert matched == 96, f"6 full pages were indexed but {matched} tokens matched"
    kv.assert_pages_conserved()


def test_a_prompt_that_diverges_matches_only_what_they_share():
    kv = _manager()
    _seed(kv, list(range(100)))
    diverged = list(range(48)) + [999] * 52

    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": _keys(diverged)}, kv_layout=_layout(100)))

    assert kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens == 48, (
        "the match ran past the page where the two prompts stop agreeing"
    )
    kv.assert_pages_conserved()


def test_a_page_aligned_prompt_loses_its_last_page():
    kv = _manager()
    keys = _seed(kv, list(range(96)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(96)))

    assert kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=96)).tokens == 80, (
        "a full match would leave the request with no token to sample"
    )
    kv.assert_pages_conserved()


def test_a_request_that_matches_nothing_gets_no_lease():
    kv = _manager()
    _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": _keys([7] * 100)}, kv_layout=_layout(100)))

    assert kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens == 0, (
        "a prompt sharing no page with anything indexed wasn't answered 0 tokens"
    )
    assert kv._streams["r1"]["main"].lease is None, (
        "a request that matched nothing is holding pages"
    )
    kv.assert_pages_conserved()


# ── the window ──────────────────────────────────────────────────────────


def test_a_refused_admit_answers_the_same_and_holds_one_lease():
    kv = _manager(max_num_pages=16)
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    first = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens
    held = kv._streams["r1"]["main"].lease.pages()
    owners = [kv._arena.owners(page) for page in held]

    # nothing left for the unmatched tail
    kv.ingest_request("hog", KVReqConfig())
    while kv._arena.num_free:
        kv._arena.acquire(1)
    step = KVStep(segments=(Segment("r1", "main", 100),))
    refused = kv.admit(step, _ctx("r1"))

    assert not refused.ok, "the pool was empty but admit succeeded"
    assert kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens == first, (
        "the second probe answered a different length"
    )
    assert kv._streams["r1"]["main"].page_indices[:len(held)] == held, (
        "the refused admit gave up the pages it had converted"
    )
    assert [kv._arena.owners(page) for page in held] == owners, (
        "the second probe took a second reference"
    )


def test_remove_gives_back_a_lease_admit_never_took():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100))
    leased = kv._streams["r1"]["main"].lease.pages()
    owners = [kv._arena.owners(page) for page in leased]

    kv.remove_request("r1")

    assert [kv._arena.owners(page) for page in leased] == [
        count - 1 for count in owners
    ], "an unconsumed lease was not given back"
    kv.assert_pages_conserved()


def test_a_reset_gives_back_a_lease_admit_never_took():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100))

    kv.reset_request("r1")

    assert kv._streams["r1"]["main"].lease is None, (
        "a reset request is still holding a lease nobody will convert"
    )
    kv.assert_pages_conserved()


# ── conversion ──────────────────────────────────────────────────────────


def test_admit_takes_the_lease_over_and_commit_clears_it():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens
    leased = kv._streams["r1"]["main"].lease.pages()

    _grow(kv, "r1", 100 - matched)

    stream = kv._streams["r1"]["main"]
    assert stream.page_indices[:len(leased)] == leased, (
        "admit allocated fresh pages instead of taking the matched ones"
    )
    assert stream.stored_len == 100, (
        "the matched pages were not counted as tokens this stream holds"
    )
    assert stream.lease is None, "commit left the lease on the stream"
    kv.assert_pages_conserved()


def _converted_by_a_refused_admit(kv: KVManager) -> list[int]:
    """Probe ``r1``, fill the pool, and let an admit convert the lease and refuse.

    The refusal leaves no step in flight, so the stream can be picked as an
    offload victim while it still holds the converted pages.
    """
    keys = _seed(kv, list(range(100)))
    kv.remove_request("seed")
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens
    leased = kv._streams["r1"]["main"].lease.pages()
    kv.ingest_request("hog", KVReqConfig())
    _grow(kv, "hog", kv._arena.num_free * PAGE_SIZE)

    step = KVStep(segments=(Segment("r1", "main", 100 - matched),))
    assert not kv.admit(step, _ctx("r1")).ok, "the pool was full but admit succeeded"
    assert kv._streams["r1"]["main"].page_indices == leased, "admit did not convert"
    return leased


@requires_cuda
def test_a_converted_stream_offloaded_before_its_commit_gives_its_pages_back_once():
    kv = _manager(max_num_pages=16, cpu_offload_pages=32)
    leased = _converted_by_a_refused_admit(kv)

    assert kv.offload("r1") > 0, "the refused request did not move to the host"
    kv.remove_request("r1")

    assert [kv._arena.owners(page) for page in leased] == [1] * len(leased), (
        "the converted pages were given back once with the stream and again as a "
        "lease, out from under the index"
    )
    kv.assert_pages_conserved()


@requires_cuda
def test_a_converted_stream_answers_the_same_after_an_offload_and_a_reload():
    kv = _manager(max_num_pages=16, cpu_offload_pages=32)
    leased = _converted_by_a_refused_admit(kv)

    assert kv.offload("r1") > 0, "the refused request did not move to the host"
    assert kv.reload("r1"), "the request could not come back"

    assert kv.resolve_cached_prefix(
        "r1", NODE, WALK, ARNodeInputs(input_seq_len=100),
    ).tokens == len(leased) * PAGE_SIZE, (
        "after the reload the probe forgot what admit converted, so the retried "
        "step would declare the whole prompt over the tokens already held"
    )
    kv.assert_pages_conserved()


def test_a_refused_admit_retried_trims_the_same_and_commits_once():
    kv = _manager(max_num_pages=16)
    leased = _converted_by_a_refused_admit(kv)
    kv.remove_request("hog")

    retried = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens
    _grow(kv, "r1", 100 - retried)

    stream = kv._streams["r1"]["main"]
    assert retried == len(leased) * PAGE_SIZE, "the retry cut a different length"
    assert stream.stored_len == 100 and stream.page_indices[:len(leased)] == leased, (
        "the retried step did not carry on from the converted pages"
    )
    kv.assert_pages_conserved()


def _refused_then_cached(kv: KVManager, prompt: list[int]) -> list[int]:
    """Leave ``r1`` holding reserved pages at ``stored_len`` 0, then index its prompt.

    The first try at a batch of ``r1`` and a much longer ``r2`` reserves r1's pages
    and refuses r2's; before the batch comes round again, another request fills
    and indexes the prompt r1 is waiting on.
    """
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": _keys(prompt)}, kv_layout=_layout(len(prompt))))
    kv.ingest_request("r2", KVReqConfig())
    step = KVStep(segments=(
        Segment("r1", "main", len(prompt)), Segment("r2", "main", 2 * len(prompt)),
    ))
    assert not kv.admit(step, _ctx("r1", "r2")).ok, "the pool fit both, so nothing was refused"
    reserved = list(kv._streams["r1"]["main"].page_indices)
    assert reserved and not kv._streams["r1"]["main"].stored_len, (
        "the refused admit left r1 nothing to trip over"
    )
    _seed(kv, prompt)
    kv.remove_request("seed")
    return reserved


def test_a_lease_taken_after_a_refused_batch_admit_is_still_converted():
    kv = _manager(max_num_pages=16)
    prompt = list(range(100))
    reserved = _refused_then_cached(kv, prompt)

    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=len(prompt))).tokens
    leased = kv._streams["r1"]["main"].lease.pages()
    _grow(kv, "r1", len(prompt) - matched)

    stream = kv._streams["r1"]["main"]
    assert stream.stored_len == len(prompt), (
        f"the retry wrote the tail of the prompt from position 0 over pages it "
        f"had reserved, not after the {matched} tokens it was cut by"
    )
    assert stream.page_indices[:len(leased)] == leased, (
        "the retry is not reading the pages it matched"
    )
    tail = set(stream.page_indices[len(leased):])
    assert all(
        page in tail or kv._arena.owners(page) == 0 for page in reserved
    ), "a page the refused admit reserved is held by a stream that no longer names it"
    kv.assert_pages_conserved()


def test_a_leased_stream_an_offload_has_claimed_keeps_its_pages():
    kv = _manager(max_num_pages=16)
    prompt = list(range(100))
    reserved = _refused_then_cached(kv, prompt)
    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=len(prompt))).tokens
    leased = kv._streams["r1"]["main"].lease.pages()
    # what a claim leaves on a stream while its copy runs with the lock down
    kv._streams["r1"]["main"].offloaded = True

    kv.admit(KVStep(segments=(Segment("r1", "main", len(prompt) - matched),)), _ctx("r1"))

    stream = kv._streams["r1"]["main"]
    assert stream.page_indices == reserved, (
        "the conversion let go of pages an offload was still copying"
    )
    assert stream.lease.pages() == leased, "the lease was converted under the offload"


def test_a_pre_fork_off_a_leased_stream_covers_the_whole_prefix():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.ingest_request("r1", KVReqConfig(
        prefix_keys={"main": keys},
        kv_layout={**_layout(100), "cfg_text": StreamLayout(spans=(PrefixSpan(100, 100, WALK),))},
    ))
    matched = kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens

    _grow(kv, "r1", 100 - matched, pre_forks=(("main", "cfg_text"),))

    forked = kv._streams["r1"]["cfg_text"]
    assert forked.stored_len == matched, (
        "the fork target was sized off a stream whose lease had not converted"
    )
    assert len(forked.page_indices) >= matched // PAGE_SIZE, (
        "the fork target has fewer pages than the prefix it must cover"
    )
    assert not set(forked.page_indices) & set(kv._streams["r1"]["main"].page_indices), (
        "the fork target aliased the pages it was supposed to be a copy of"
    )
    kv.assert_pages_conserved()


# ── the length every resource agreed to ─────────────────────────────────


class _Holding(StubResource):
    """A resource that holds a prefix of its own, shorter than the cache's."""

    def __init__(self, matched: int):
        self._matched = matched

    def resolve_cached_prefix(self, rid, node_name, graph_walk, inputs):
        return CachedPrefix("main", self._matched, self._matched)


def test_a_lease_is_cut_to_the_smallest_answer_and_the_rest_given_back():
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.remove_request("seed")
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    runner = StepRunner(
        {"kv": kv, "other": _Holding(PAGE_SIZE)},
        node_resources={NODE: ["kv", "other"]},
    )

    matched = runner.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100))
    leased = kv._streams["r1"]["main"].lease.pages()
    runner.apply_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100), matched)

    assert matched.tokens == PAGE_SIZE, "the runner did not take the smallest answer"
    assert kv._streams["r1"]["main"].lease.pages() == leased[:1], (
        "the lease still covers pages the step will now recompute"
    )
    assert all(kv._arena.owners(page) == 1 for page in leased[1:]), (
        "the pages past the agreed length are held by a lease nobody will convert"
    )
    kv.assert_pages_conserved()


@pytest.mark.parametrize("evicted", ["target", "draft"])
def test_a_pool_that_lost_the_prompt_answers_0_so_no_pool_skips_it(evicted):
    """Two pools one walk writes, a drafter's beside its target's, and a resource that serves only the first 32
    tokens (a recurrent pool's snapshot). When one pool has evicted the prompt and the other still holds it, the miss
    answers 0 tokens: the resend runs whole in both and files each page under its own key, so a third request, with no
    cap, matches the whole prompt in both. Were the miss no answer, the holder would decide, the evicted pool would
    write the suffix from its first slot and file it under the prompt's first keys, and the third request would
    restore those pages for the prompt's start."""
    pools = {"target": _manager(), "draft": _manager()}
    tokens = list(range(100))
    for pool in pools.values():
        _write(pool, "a", tokens)
        pool.remove_request("a")
    pools[evicted]._evict(pools[evicted].config.num_units)
    inputs = ARNodeInputs(input_seq_len=100)

    def resend(rid: str, runner: StepRunner) -> int:
        for pool in pools.values():
            pool.ingest_request(rid, KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))
        matched = runner.resolve_cached_prefix(rid, NODE, WALK, inputs)
        runner.apply_cached_prefix(rid, NODE, WALK, inputs, matched)
        skipped = matched.tokens if matched is not None else 0
        for pool in pools.values():
            _grow(pool, rid, 100 - skipped)
        return skipped

    capped = StepRunner({**pools, "snapshots": _Holding(32)}, node_resources={NODE: [*pools, "snapshots"]})
    assert resend("b", capped) == 0, f"the resend skipped tokens the {evicted} pool no longer holds"
    for name, pool in pools.items():
        assert pool._streams["b"]["main"].stored_len == 100, f"the resend's {name} stream doesn't hold its prompt"
        pool.remove_request("b")
    assert resend("c", StepRunner(pools, node_resources={NODE: list(pools)})) == 96, (
        "the third request doesn't match the whole prompt the resend filed in both pools"
    )
    for pool in pools.values():
        pool.assert_pages_conserved()


def test_a_pool_whose_layout_no_longer_describes_the_walk_answers_0_so_no_pool_skips_it():
    """A drafter whose layout says the walk writes a slot more than it does drops the layout (`_drop_layout`) and
    lets its lease go, so it holds nothing of the prompt. It answers 0 tokens, as a miss does: were it no answer, its
    target would decide a skip of 96 and the drafter would write the last 4 tokens from its first slot (a 1,601-token
    draft layout under a 1,280-token hit left the drafter 320 of a 1,600-token prompt)."""
    pools = {"target": _manager(), "draft": _manager()}
    tokens = list(range(100))
    for pool in pools.values():
        _write(pool, "a", tokens)
        pool.remove_request("a")
    for name, pool in pools.items():
        layout = _layout(101 if name == "draft" else 100)
        pool.ingest_request("b", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=layout))
    runner = StepRunner(pools, node_resources={NODE: list(pools)})
    inputs = ARNodeInputs(input_seq_len=100)

    matched = runner.resolve_cached_prefix("b", NODE, WALK, inputs)
    runner.apply_cached_prefix("b", NODE, WALK, inputs, matched)
    skipped = matched.tokens if matched is not None else 0
    for pool in pools.values():
        _grow(pool, "b", 100 - skipped)

    assert skipped == 0, "the node skipped tokens the drafter let go of"
    assert [pool._streams["b"]["main"].stored_len for pool in pools.values()] == [100, 100]
    for pool in pools.values():
        pool.assert_pages_conserved()


def test_a_skip_past_what_a_pool_holds_is_refused():
    """Every keyed pool answers what it holds and the runner skips the smallest answer, so a skip past a pool's lease
    means a resource answered for a walk this pool never agreed to: the step is refused rather than read pages the
    pool never restored. A miss's 0 tokens and a skip within the lease still run."""
    kv = _manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    kv.remove_request("a")
    inputs = ARNodeInputs(input_seq_len=100)
    kv.ingest_request("miss", KVReqConfig(prefix_keys={"main": _keys(list(range(500, 600)))}, kv_layout=_layout(100)))
    kv.ingest_request("hit", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))
    miss = kv.resolve_cached_prefix("miss", NODE, WALK, inputs)
    hit = kv.resolve_cached_prefix("hit", NODE, WALK, inputs)
    assert (miss.tokens, hit.tokens) == (0, 96)

    kv.apply_cached_prefix("miss", NODE, WALK, inputs, miss)
    with pytest.raises(RuntimeError, match="would skip 32 tokens, to 32, where this cache holds 0"):
        kv.apply_cached_prefix("miss", NODE, WALK, inputs, miss._replace(tokens=32))
    with pytest.raises(RuntimeError, match="would skip 100 tokens, to 100, where this cache holds 96"):
        kv.apply_cached_prefix("hit", NODE, WALK, inputs, hit._replace(tokens=100))
    kv.apply_cached_prefix("hit", NODE, WALK, inputs, hit._replace(tokens=64))
    _grow(kv, "hit", 100 - 64)
    assert kv._streams["hit"]["main"].stored_len == 100
    _grow(kv, "miss", 100)
    kv.assert_pages_conserved()


# ── a pool that keeps a window ──────────────────────────────────────────

# Layer 0 keeps every token in pages of 16; layers 1 and 2 keep the last 24, three pages of 8.
WINDOW = 24


def _window_manager(max_num_pages: int = 64) -> KVManager:
    cfg = PagedKVConfig(
        num_layers=3, num_kv_heads=1, head_dim=8, max_seq_len=4096, max_num_pages=max_num_pages, page_size=PAGE_SIZE,
    )
    cfg.keep_window(WINDOW, (1, 2))
    kv = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv.enable_prefix_cache(ROOT)
    return kv


def _write(kv: KVManager, rid: str, tokens: list[int]) -> None:
    """Probe, then write what the cache didn't serve in one step, whose commit files what it filled."""
    kv.ingest_request(rid, KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(len(tokens))))
    inputs = ARNodeInputs(input_seq_len=len(tokens))
    prefix = kv.resolve_cached_prefix(rid, NODE, WALK, inputs)
    kv.apply_cached_prefix(rid, NODE, WALK, inputs, prefix)
    _grow(kv, rid, len(tokens) - (prefix.tokens if prefix is not None else 0))


def test_repeats_of_one_cached_prompt_on_a_window_pool_fit_the_capture_bound():
    """Repeats of one cached prompt each name its full-group pages, so together they name more pages than the
    pool holds; a captured wrapper's index buffer holds them all (it was once sized by the pool)."""
    from mstar.engine.resources.attn.base import captured_page_capacity

    # room for the window pages they share too, which each repeat rolls out into pages of its own (`_shared`)
    kv = _window_manager(max_num_pages=20)
    shared = list(range(8 * PAGE_SIZE))
    rids = [f"r{i}" for i in range(10)]
    for i, rid in enumerate(rids):
        _write(kv, rid, shared + [10_000 + i])
    named = sum(len(kv._streams[rid]["main"].page_indices) for rid in rids)
    # more than the pool, a step's pages and a page a row, which bounded them before repeats shared the cached prefix
    first = kv.config.groups[0]
    assert named > kv.config.num_units + -(-len(rids) // first.page_size) + len(rids)
    assert named <= captured_page_capacity(len(rids), len(rids), kv.config, first)


def test_a_repeat_on_a_window_pool_takes_the_window_pages_the_first_request_left_in_the_cache():
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    a = kv._streams["a"]["main"]
    # at 100 tokens the window holds pages 9-12 (tokens 72-100); 9-11 end on the last whole full page
    full, window = a.page_indices[:6], a.later[0].page_indices[:3]
    lengths = (a.later[0].stored_len, a.later[0].released)
    kv.remove_request("a")

    _write(kv, "b", tokens)
    b = kv._streams["b"]["main"]

    assert b.page_indices[:6] == full, "the repeat recomputed the full layers' pages"
    assert b.later[0].page_indices[:3] == window, (
        "the repeat's sliding layers attend pages other than the ones that hold tokens 72-96"
    )
    assert (b.later[0].stored_len, b.later[0].released) == lengths, (
        "the repeat's window doesn't stand where writing the prompt would have left it"
    )
    kv.assert_pages_conserved()


@pytest.mark.parametrize("removed", ["b", "a"])
def test_a_removed_holder_gives_back_the_room_kept_for_the_window_pages_two_streams_hold(removed):
    """b leases the window pages a still holds, so the pool keeps room for the second holder (`_shared`). Removing
    either, b before admit converts its lease, gives that room back."""
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    room = kv._room()
    kv.ingest_request("b", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))
    assert kv.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens == 96
    assert kv._room() < room, "b leases none of the window pages a holds"

    kv.remove_request(removed)

    kv.assert_pages_conserved()
    if removed == "b":
        assert kv._room() == room, "the pool still keeps room for window pages only a holds"


def test_a_window_page_missing_from_the_cache_moves_the_hit_back_below_it():
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    kv.remove_request("a")
    rooted = [fingerprint(ROOT, key) for key in _keys(tokens)]
    kv._index._remove(kv._index.page_for(kv._window_key(rooted[kv._ends_on(1, 10)], 1, 10)))
    kv.ingest_request("b", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))

    # tokens 80-88 are gone from the window, so the hit ends at 80, whose window (56-80) is whole
    assert kv.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=100)).tokens == 80
    kv.assert_pages_conserved()


def test_eviction_takes_window_pages_before_the_full_page_they_end_on():
    kv = _window_manager()
    _write(kv, "a", list(range(100)))
    full = kv._streams["a"]["main"].page_indices[:6]
    kv.remove_request("a")
    window = kv._index.num_pages() - len(full)

    kv._evict(window)

    assert all(kv._index.holds(page) for page in full), (
        "eviction dropped a full layers' page while window pages that only it reaches stayed cached"
    )


class _Capping(StubResource):
    """A resource that answers no prefix and caps the agreed one, as the recurrent pool does."""

    def __init__(self, cap: int):
        self._cap = cap

    def cap_cached_prefix(self, rid, node_name, graph_walk, prefix):
        tokens = min(prefix.tokens, self._cap)
        return prefix._replace(tokens=tokens, position=prefix.position - prefix.tokens + tokens)


@pytest.mark.parametrize(("other", "gone", "served", "holder", "shared"), [
    (_Holding(0), None, 0, None, 0),
    # the lease ends at 96 and holds the window of tokens 72-96, but the index still holds 56-80's
    (_Holding(80), None, 80, None, 0),
    # and a still holds 72-96's, so the cut gives back the room kept for b's holding them, but the page of 72-80,
    # which it takes again, keeps room for b's second hold (`_shared`)
    (_Holding(80), None, 80, "a", 1),
    # c holds 56-80's, which the cut takes again, so the pool keeps room for each of b's holds on them
    (_Holding(80), None, 80, "c", 3),
    # the window page of tokens 64-72 is gone, so the cache serves 64, and the cap is asked again at 64
    (_Capping(80), 8, 64, None, 0),
], ids=["declined", "shorter", "shorter_while_held", "shorter_beside_a_holder", "capped"])
def test_a_window_lease_cut_below_its_end_serves_what_the_index_holds_there(other, gone, served, holder, shared):
    """``shared`` is `_shared` once the cut has taken the pages the index holds there."""
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    if holder != "a":
        kv.remove_request("a")
    if holder == "c":
        _write(kv, "c", tokens[:80] + [9999])
    if gone is not None:
        rooted = [fingerprint(ROOT, key) for key in _keys(tokens)]
        kv._index._remove(kv._index.page_for(kv._window_key(rooted[kv._ends_on(1, gone)], 1, gone)))
    kv.ingest_request("b", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))
    runner = StepRunner({"kv": kv, "other": other}, node_resources={NODE: ["kv", "other"]})
    inputs = ARNodeInputs(input_seq_len=100)

    matched = runner.resolve_cached_prefix("b", NODE, WALK, inputs)
    runner.apply_cached_prefix("b", NODE, WALK, inputs, matched)
    assert kv._shared == shared
    _grow(kv, "b", 100 - matched.tokens)

    assert matched.tokens == served
    b = kv._streams["b"]["main"].later[0]
    assert b.stored_len + b.released == 100, "the repeat's window doesn't stand where its prompt ends"
    kv.assert_pages_conserved()


def test_a_window_page_whose_full_page_collided_is_filed_at_the_root_and_reused():
    """If another request already filed full page p_A and its window page was evicted, a later request writing
    the same prefix files its window page at the root (parent=None) so repeats keep the full hit without
    depending on p_A's owner count."""
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    kv.remove_request("a")
    rooted = [fingerprint(ROOT, key) for key in _keys(tokens)]
    # Drop window page 11 (tokens 88-96, ending on full page 5), leaving full page 5 indexed alone.
    wkey = kv._window_key(rooted[5], 1, 11)
    kv._index._remove(kv._index.page_for(wkey))
    full_5 = kv._index.page_for(rooted[5])
    assert full_5 is not None and kv._arena.owners(full_5) == 1

    # b hits up to 80 (below the missing window page) and recomputes tokens 80-100, colliding on full page 5.
    _write(kv, "b", tokens)
    kv.remove_request("b")

    wpage = kv._index.page_for(wkey)
    assert wpage is not None and kv._index.parent_key(wpage) is None
    # A repeat recovers the full 96-token hit rather than walking back below the refilled window page.
    kv.ingest_request("c", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(len(tokens))))
    assert kv.resolve_cached_prefix("c", NODE, WALK, ARNodeInputs(input_seq_len=len(tokens))).tokens == 96
    kv.remove_request("c")
    kv.assert_pages_conserved()


def test_a_window_pool_with_non_divisible_group_pages_hits_on_their_lcm():
    """8 full and 23 sliding layers at page_size=184 give 64-token window pages and _hit_unit=1472 (8 full = 23 window
    pages): hits align to 1472, not to 184."""
    page_size = 184
    cfg = PagedKVConfig(
        num_layers=31, num_kv_heads=1, head_dim=2, max_seq_len=4096, max_num_pages=64, page_size=page_size,
    )
    cfg.keep_window(256, tuple(range(8, 31)))
    kv = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv.enable_prefix_cache(ROOT)
    assert kv._groups[1].page_size == 64 and kv._hit_unit == 1472

    def keys(tokens: list[int]) -> list[bytes]:
        return chain([tokens[at:at + page_size] for at in range(0, len(tokens), page_size)])

    tokens = list(range(1800))
    for rid in ("a", "b"):
        kv.ingest_request(rid, KVReqConfig(prefix_keys={"main": keys(tokens)}, kv_layout=_layout(len(tokens))))
        inputs = ARNodeInputs(input_seq_len=len(tokens))
        prefix = kv.resolve_cached_prefix(rid, NODE, WALK, inputs)
        kv.apply_cached_prefix(rid, NODE, WALK, inputs, prefix)
        hit = prefix.tokens if prefix is not None else 0
        if rid == "b":
            assert hit == 1472, f"expected LCM boundary 1472, got {hit}"
        _grow(kv, rid, len(tokens) - hit)
        if rid == "a":
            a_full = list(kv._streams["a"]["main"].page_indices[:8])
            kv.remove_request("a")

    b = kv._streams["b"]["main"]
    assert b.page_indices[:8] == a_full
    assert b.later[0].stored_len + b.later[0].released == len(tokens)
    kv.assert_pages_conserved()


def test_match_scans_window_pages_backward_so_missing_windows_probe_once_per_step():
    """When all window pages have evicted while many full pages remain, _match breaks on the latest missing page
    instead of checking all W pages at every full-page step."""
    kv = _window_manager(max_num_pages=128)
    tokens = list(range(20 * PAGE_SIZE + 4))
    _write(kv, "a", tokens)
    kv.remove_request("a")
    # Evict every window leaf while keeping all 20 full pages.
    kv._evict(kv._index.num_pages() - 20)
    rooted = [fingerprint(ROOT, key) for key in _keys(tokens)]

    probes = 0
    real_page_for = kv._index.page_for

    def counting(key: bytes):
        nonlocal probes
        probes += 1
        return real_page_for(key)

    kv._index.page_for = counting
    end, _ = kv._match(rooted, 19)

    assert end == 0
    # 19 boundaries, 1 probe at the last kept window page each (NOT 19 * 3 = 57).
    assert probes <= 19, f"_match probed {probes} window keys across 19 boundaries"


def test_hit_realigns_and_rechecks_windows_after_snapshot_truncation():
    """When a bound snapshot pool truncates a match, _hit re-aligns to _hit_unit and verifies the window pages at
    the shorter boundary."""
    from types import SimpleNamespace

    # Case 1: snapshot truncates from 96 (6 pages) to 80 (5 pages), where a window page is missing -> falls to 64.
    kv = _window_manager()
    tokens = list(range(100))
    _write(kv, "a", tokens)
    kv.remove_request("a")
    rooted = [fingerprint(ROOT, key) for key in _keys(tokens)]
    # Drop window page 8 (tokens 64-72), needed at 80 tokens but NOT at 96 tokens (window 72-96).
    kv._index._remove(kv._index.page_for(kv._window_key(rooted[kv._ends_on(1, 8)], 1, 8)))
    kv.bind_snapshots(SimpleNamespace(restorable=lambda keys: min(len(keys), 5), filed=0))
    kv.ingest_request("b", KVReqConfig(prefix_keys={"main": _keys(tokens)}, kv_layout=_layout(100)))
    kv._root_chain(kv._streams["b"]["main"].chain)
    assert kv._hit("b", NODE, WALK, None)[0] == 4, "snapshot truncation skipped checking window pages at 80"

    # Case 2: non-divisible _hit_unit=24 (page_size=12, window_page=8); snapshot cap of 3 pages (36) realigns to 24.
    cfg = PagedKVConfig(
        num_layers=5, num_kv_heads=1, head_dim=4, max_seq_len=512, max_num_pages=64, page_size=12,
    )
    cfg.keep_window(16, (2, 3, 4))  # 2 full, 3 sliding -> 12 * 2 / 3 = 8, lcm(12, 8) = 24
    kv2 = KVManager(
        cfg=cfg, name="kv2", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv2.enable_prefix_cache(ROOT)
    assert kv2._hit_unit == 24
    t2 = list(range(52))
    k2 = chain([t2[at:at + 12] for at in range(0, len(t2), 12)])
    kv2.ingest_request("a", KVReqConfig(prefix_keys={"main": k2}, kv_layout=_layout(len(t2))))
    _grow(kv2, "a", len(t2))
    kv2.remove_request("a")
    kv2.bind_snapshots(SimpleNamespace(restorable=lambda keys: min(len(keys), 3), filed=0))
    kv2.ingest_request("b", KVReqConfig(prefix_keys={"main": k2}, kv_layout=_layout(len(t2))))
    kv2._root_chain(kv2._streams["b"]["main"].chain)
    assert kv2._hit("b", NODE, WALK, None)[0] == 2, "snapshot truncation did not realign to _hit_unit"


# ── what is done with the lock down ─────────────────────────────────────


def _assert_hashed_with_the_lock_down(kv: KVManager, monkeypatch) -> None:
    """Fail any key hashed while this manager's lock is held."""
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
        assert free, (
            "a key was hashed with the manager's lock held, so every admit, "
            "commit and remove waited on the chain"
        )
        return real(*fields)

    monkeypatch.setattr(manager_mod, "fingerprint", _fingerprint)


def test_a_probe_hashes_the_prompt_with_the_lock_down(monkeypatch):
    kv = _manager()
    keys = _seed(kv, list(range(100)))
    kv.remove_request("seed")
    kv.ingest_request("r1", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(100)))
    _assert_hashed_with_the_lock_down(kv, monkeypatch)

    assert kv.resolve_cached_prefix("r1", NODE, WALK, ARNodeInputs(input_seq_len=100)), "the probe matched nothing"
    kv.assert_pages_conserved()


# ── a remove on another thread ──────────────────────────────────────────


def _removed_in_the_window(kv: KVManager, monkeypatch, rid: str) -> None:
    """Remove ``rid`` from another thread once its label has been looked up,
    whenever that thread can take the manager's lock at that moment."""
    real = kv._keyed_label

    def _keyed_label(*args):
        label = real(*args)

        def _remove():
            if kv._lock.acquire(blocking=False):
                try:
                    kv.remove_request(rid)
                finally:
                    kv._lock.release()

        remover = threading.Thread(target=_remove)
        remover.start()
        remover.join()
        return label

    monkeypatch.setattr(kv, "_keyed_label", _keyed_label)


def test_a_probe_raced_by_a_remove_raises_nothing(monkeypatch):
    kv = _manager()
    keys = _seed(kv, list(range(64)))
    kv.remove_request("seed")
    kv.ingest_request("r0", KVReqConfig(prefix_keys={"main": keys}, kv_layout=_layout(64)))
    _removed_in_the_window(kv, monkeypatch, "r0")

    try:
        kv.resolve_cached_prefix("r0", NODE, WALK, ARNodeInputs(input_seq_len=64))
    except KeyError as error:
        pytest.fail(
            f"a remove between the label lookup and the lock failed the batch: {error!r}"
        )
    kv.remove_request("r0")

    assert kv.resolve_cached_prefix("r0", NODE, WALK, ARNodeInputs(input_seq_len=64)) is None, (
        "a removed request was still probed"
    )
    kv.assert_pages_conserved()


def test_a_chain_extension_raced_by_a_remove_raises_nothing(monkeypatch):
    kv = _manager()
    tokens = list(range(40))
    kv.ingest_request("r0", KVReqConfig(
        prefix_keys={"main": _keys(tokens)},
        prefix_tail={"main": tokens[32:]},
        prefix_decode={"main": "text_inputs"},
        kv_layout=_layout(len(tokens)),
    ))
    _grow(kv, "r0", len(tokens))
    _removed_in_the_window(kv, monkeypatch, "r0")

    try:
        kv.extend_prefix_chain(
            "r0", NODE, WALK, {"text_inputs": [torch.tensor([9000])]},
        )
    except KeyError as error:
        pytest.fail(
            f"a remove between the label lookup and the lock failed the "
            f"postprocess path: {error!r}"
        )
    kv.assert_pages_conserved()
