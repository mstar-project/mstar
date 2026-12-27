"""A pool whose entries read tokens past their own position (`PagedKVConfig.lookahead`, from `Array.lookahead`) names
each cached page by the key through the last token its entries read (`keys.page_names`).

An EAGLE-3 or MTP layer's entry at position p embeds the token at p + 1. A page's own key names the tokens through the
page, but its last entry read the token after it, which only the next page's key names. So the pool files page i
under the key of the page holding the last token its entries read, and a hit, a copy from the host, a reload, a
read-in's local match, the admission estimate and the conductor's routing mirror take a page only from a request whose
tokens agree that far. The pages whose entries read past the prompt (the first sampled token) are named by none, so
never shared, and no image end is cached.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_kv_prefix_offload import PEER, _commit, _land, _paint, _scribble_free, _StubTransfer

from mstar.engine.resources import StepAllowance
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVSpec, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.keys import chain, fingerprint, page_names
from mstar.engine.resources.kv.manager import KVManager, KVSequenceInfo, PublishedKVInfo
from mstar.engine.resources.spec import RoutingContext
from mstar.engine.resources.step import Segment, StepContext
from mstar.model.submodule_base import ARNodeInputs

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the host pool pins its memory")

PAGE = 16
ROOT = b"a root"
NODE = "LLM"
WALK = "prefill"


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    _StubTransfer.started = []
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(lookahead: int, max_num_pages: int = 64, cpu_offload_pages: int = 0) -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096, max_num_pages=max_num_pages,
            page_size=PAGE, cpu_offload_pages=cpu_offload_pages, lookahead=lookahead,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cuda" if cpu_offload_pages else "cpu"), dtype=torch.float32,
        host_allowance=StepAllowance(),
    )
    kv.enable_prefix_cache(ROOT)
    return kv


def _keys(tokens: list[int]) -> list[bytes]:
    return chain([tokens[at:at + PAGE] for at in range(0, len(tokens), PAGE)])


def _config(tokens: list[int]) -> KVReqConfig:
    whole = len(tokens) // PAGE
    return KVReqConfig(
        prefix_keys={"main": _keys(tokens)}, prefix_tail={"main": tokens[whole * PAGE:]},
        kv_layout={"main": StreamLayout(spans=(PrefixSpan(len(tokens), len(tokens), WALK),), keyed_spans=1)},
    )


def _serve(kv: KVManager, rid: str, tokens: list[int]) -> int:
    """``rid``'s prompt step: its hit, then the rest of its prompt. Returns the hit's tokens."""
    return _serve_config(kv, rid, _config(tokens), len(tokens))


def _serve_config(kv: KVManager, rid: str, config: KVReqConfig, length: int) -> int:
    kv.ingest_request(rid, config)
    inputs = ARNodeInputs(input_seq_len=length)
    prefix = kv.resolve_cached_prefix(rid, NODE, WALK, inputs)
    kv.apply_cached_prefix(rid, NODE, WALK, inputs, prefix)
    held = prefix.tokens if prefix is not None else 0
    step = KVStep(segments=(Segment(rid, "main", length - held),))
    ctx = StepContext(request_ids=(rid,), graph_walk=WALK, slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    return held


def _pages(kv: KVManager, rid: str) -> list[int]:
    return list(kv._streams[rid]["main"].page_indices)


@pytest.mark.parametrize("lookahead, total, named", [
    (0, 40, [0, 1, 2]), (1, 40, [1, 2]), (1, 33, [1, 2]), (1, 32, [1]), (1, PAGE, []), (8, 40, [1, 2]),
    (8, 36, [1]), (PAGE, 40, [1]), (PAGE, 48, [1, 2]), (PAGE + 1, 40, [2]),
])
def test_a_page_is_named_by_the_key_of_the_page_holding_the_last_token_its_entries_read(lookahead, total, named):
    """Page i's last entry, at (i + 1) * page - 1, reads up to ``lookahead`` tokens on; a page whose entries read past
    the prompt is named by none."""
    keys = [bytes([i]) for i in range(-(-total // PAGE))]
    assert page_names(keys, total, PAGE, lookahead) == [keys[i] for i in named]


# a writer's 100-token prompt fills 6 pages; a reader shares its first 48 tokens (3 pages), then goes its own way
WRITER = list(range(100))
READER = list(range(48)) + list(range(5000, 5052))


@pytest.mark.parametrize("lookahead, hit", [(0, 3 * PAGE), (1, 2 * PAGE), (PAGE, 2 * PAGE), (PAGE + 1, PAGE)])
def test_a_hit_takes_the_shared_pages_whose_entries_read_no_further_than_the_shared_tokens(lookahead, hit):
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER)
    assert _serve(kv, "reader", READER) == hit, (
        "the writer's last shared page read token 48, its own, which the reader's prompt doesn't share"
    )
    kv.assert_pages_conserved()


@pytest.mark.parametrize("lookahead", [0, 1])
def test_a_hit_takes_a_page_from_the_request_whose_tokens_its_entries_read(lookahead):
    """x and y share a first page, then differ; z repeats y. The first page's last entry read each request's own next
    token, so where entries read past their position z takes y's first page, never x's, which the index holds under the
    page's own key."""
    kv = _manager(lookahead)
    first = list(range(PAGE))
    x, y = first + list(range(100, 100 + PAGE)) + [1, 2, 3], first + list(range(200, 200 + PAGE)) + [1, 2, 3]
    _serve(kv, "x", x)
    _serve(kv, "y", y)
    assert _serve(kv, "z", y) == 2 * PAGE
    assert _pages(kv, "z")[0] == _pages(kv, "y" if lookahead else "x")[0]
    assert _pages(kv, "z")[1] == _pages(kv, "y")[1]
    kv.assert_pages_conserved()


@pytest.mark.parametrize("lookahead", [0, 1])
def test_a_repeated_prompt_takes_every_whole_page(lookahead):
    """The last whole page is named by the partial page after it, whose tokens a repeat shares."""
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER)
    assert _serve(kv, "again", WRITER) == 6 * PAGE
    kv.assert_pages_conserved()


@pytest.mark.parametrize("lookahead", [0, 1])
def test_a_page_aligned_repeat_leaves_the_walk_its_last_page(lookahead):
    """Either way the last page stays the walk's: matched whole it would leave the walk no input, and its last entry
    reads the token the walk samples, so with lookahead nothing names it."""
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER[:96])
    assert _serve(kv, "again", WRITER[:96]) == 5 * PAGE
    kv.assert_pages_conserved()


@pytest.mark.parametrize("read_in", [False, True], ids=["prefilled", "read-in"])
@pytest.mark.parametrize("lookahead, prompt, whole", [
    (0, READER, 3), (1, READER, 2), (0, WRITER, 6), (1, WRITER, 6),
], ids=["reader-0", "reader-1", "again-0", "again-1"])
def test_the_admission_estimate_counts_the_pages_the_hit_takes(lookahead, prompt, whole, read_in):
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER)
    kv.ingest_request("reader", _config(prompt))
    # the keys are hashed under the root outside the lock, before admission estimates
    kv.prefix_cache.root_chain(kv._streams["reader"]["main"].chain)
    published = PublishedKVInfo.build_for_rank(0, 1, {"main": KVSequenceInfo(
        seq_len=96, latest_kv_transfer_info=PEER, page_indices=list(range(6)),
    )}) if read_in else None
    kv.ask("reader", NODE, WALK)
    assert kv.prefix_cache.hits("reader", kv.admission.asks["reader"], NODE, WALK, published)[0] == whole


@pytest.mark.parametrize("lookahead, lent", [(0, 3), (1, 2)])
def test_a_dropped_request_is_spared_only_the_pages_its_rebuild_leases(lookahead, lent):
    """The writer holds the pages, so the reader's rebuild takes them for nothing: as many as its lease would."""
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER)
    kv.ingest_request("reader", _config(READER))
    kv.prefix_cache.root_chain(kv._streams["reader"]["main"].chain)
    assert kv.prefix_cache.lent_hits("reader", manager_mod.Dropped(returns=7, held=len(READER))) == lent


def _mirror(kv: KVManager):
    """The conductor's mirror of ``kv``'s pool, as the pool's spec builds it."""
    spec = KVSpec(resource_key="kv", nodes={NODE}, config=kv.config)
    return spec.routing_mirror(RoutingContext(1, frozenset({WALK}), {"main": (WALK,)}, True))


def _mirrored(kv: KVManager, requests: list[tuple[str, KVReqConfig, int]]) -> int:
    """Each request's prompt step on the pool and on its mirror: the hit the mirror predicted is the one the pool
    served, and after each the two hold as many pages. Returns the last request's hit."""
    mirror = _mirror(kv)
    spare = mirror._arenas[0].num_free - kv._arena.num_free
    for rid, config, length in requests:
        (facts,) = mirror.facts(config)
        mirror.add_request(config, 0)
        served = _serve_config(kv, rid, config, length)
        assert facts.kv_hit == served, f"the mirror mispredicted {rid}'s hit"
        assert mirror._arenas[0].num_free - kv._arena.num_free == spare, f"the mirror holds other pages after {rid}"
    return served


def _text_then_image(after: bytes) -> KVReqConfig:
    """A page of text, an image that ends half a page on, keyed apart up to its end, then text keyed by ``after``,
    written in one row as text around an attachment is."""
    spans = (
        PrefixSpan(PAGE, PAGE, WALK),
        PrefixSpan(PAGE // 2, PAGE // 2, WALK, 0, b"image", b"image end", opens_step=False),
        PrefixSpan(3 * PAGE // 2, 3 * PAGE // 2, WALK, opens_step=False),
    )
    return KVReqConfig(
        prefix_keys={"main": [b"text", after + b"1", after + b"2"]},
        kv_layout={"main": StreamLayout(spans=spans, keyed_spans=3)},
    )


def _image_first(after: bytes) -> KVReqConfig:
    """An image that ends half a page in, keyed apart up to its end, then text keyed by ``after``."""
    spans = (
        PrefixSpan(PAGE // 2, PAGE // 2, WALK, 0, b"image", b"image end"),
        PrefixSpan(5 * PAGE // 2, 5 * PAGE // 2, WALK, opens_step=False),
    )
    return KVReqConfig(
        prefix_keys={"main": [after + b"0", after + b"1", after + b"2"]},
        kv_layout={"main": StreamLayout(spans=spans, keyed_spans=2)},
    )


@pytest.mark.parametrize("layout, lookahead, hit", [
    (_text_then_image, 0, PAGE + PAGE // 2), (_text_then_image, 1, 0), (_image_first, 0, PAGE // 2),
    (_image_first, 1, 0),
], ids=["text-image-0", "text-image-1", "image-0", "image-1"])
def test_no_image_end_is_cached_where_entries_read_past_it(layout, lookahead, hit):
    """The image end's key names no token after it, which its last entry read; nor does the text page before it keep,
    since the page after differs."""
    kv = _manager(lookahead)
    assert _mirrored(kv, [(rid, layout(after), 3 * PAGE) for rid, after in [("a", b"A"), ("b", b"B")]]) == hit
    cached = kv._index.page_for(fingerprint(kv.prefix_cache.root, b"image end"))
    assert (cached is None) == bool(lookahead), "a pool whose entries read past their position cached an image end"
    kv.assert_pages_conserved()


@pytest.mark.parametrize("lookahead, start", [(0, 3 * PAGE), (1, 2 * PAGE)])
def test_a_read_in_takes_only_the_local_pages_a_hit_would(lookahead, start):
    """The pages another node published are this request's own, and the local match stands in for their front."""
    kv = _manager(lookahead)
    _serve(kv, "writer", WRITER)
    kv.remove_request("writer")
    kv.ingest_request("reader", _config(READER))
    published = PublishedKVInfo.build_for_rank(0, 1, {"main": KVSequenceInfo(
        seq_len=96, latest_kv_transfer_info=PEER, page_indices=list(range(6)),
    )})
    assert kv.admit_retrieve("reader", NODE, WALK, published).ok
    assert _StubTransfer.started[0]["start_len"] == start, "the read-in kept a local page whose entries read past it"
    kv.assert_pages_conserved()


@pytest.mark.parametrize("lookahead", [0, 1])
def test_the_routing_mirror_predicts_the_hit_the_pool_serves(lookahead):
    kv = _manager(lookahead)
    first = list(range(PAGE))
    x, y = first + list(range(100, 100 + PAGE)) + [1, 2, 3], first + list(range(200, 200 + PAGE)) + [1, 2, 3]
    _mirrored(kv, [(rid, _config(tokens), len(tokens)) for rid, tokens in [
        ("writer", WRITER), ("reader", READER), ("again", WRITER), ("x", x), ("y", y), ("z", y),
    ]])


def test_a_pool_refuses_a_negative_lookahead():
    with pytest.raises(ValueError, match="lookahead"):
        PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=4, lookahead=-1)


def _write_ahead(kv: KVManager, rid: str) -> None:
    """``rid`` ends, its filed pages go to the host as the worker writes them ahead, and leave the device."""
    kv.remove_request(rid)
    step = _commit(kv)
    torch.cuda.synchronize()
    kv.after_output_copy(step)
    _land(kv)
    kv._evict(kv.config.max_num_pages)


@requires_cuda
@pytest.mark.parametrize("lookahead, shared", [(0, 5), (1, 4)])
def test_a_reload_takes_the_shared_pages_from_the_index_and_its_own_from_the_host(lookahead, shared):
    """a shares a longer prompt's first 80 tokens, then its own token 7. Its first ``shared`` pages are the longer
    prompt's, whose entries read no token a's don't; with lookahead the fifth read a's 7, so it is a's own. A reload
    takes the shared ones from the index and brings a's own back byte for byte."""
    kv = _manager(lookahead, max_num_pages=24, cpu_offload_pages=32)
    _serve(kv, "longer", list(range(96)) + [1])
    longer = _pages(kv, "longer")
    _paint(kv, longer, base=1.0)
    assert _serve(kv, "a", list(range(80)) + [7]) == shared * PAGE
    assert _pages(kv, "a")[:shared] == longer[:shared]
    _paint(kv, _pages(kv, "a")[shared:], base=10.0)
    expected = kv.kv_cache.tensor[:, _pages(kv, "a")].clone()
    assert kv.offload("a") > 0, "the request did not move to the host"
    _scribble_free(kv)
    assert kv.reload("a")
    assert _pages(kv, "a")[:shared] == longer[:shared], "the reload copied a page the index holds"
    assert torch.equal(kv.kv_cache.tensor[:, _pages(kv, "a")], expected), "a page came back with other bytes"
    kv.assert_pages_conserved()


@requires_cuda
@pytest.mark.parametrize("lookahead", [0, 1])
def test_a_page_aligned_prompt_on_the_host_is_a_hit_of_as_many_pages_as_on_the_device(lookahead):
    """Two pages written ahead to the host and dropped from the device: a repeat copies back the first and takes it,
    as a hit on the device would, and runs the last."""
    kv = _manager(lookahead, cpu_offload_pages=32)
    prompt = list(range(2 * PAGE))
    _serve(kv, "writer", prompt)
    _write_ahead(kv, "writer")
    kv.ingest_request("again", _config(prompt))
    assert not kv.admit_retrieve("again", NODE, WALK, None).ready, "nothing came back from the host"
    _land(kv)
    assert kv.resolve_cached_prefix("again", NODE, WALK, ARNodeInputs(input_seq_len=2 * PAGE)).tokens == PAGE
    kv.assert_pages_conserved()


@requires_cuda
def test_a_page_whose_entries_read_the_sampled_token_comes_back_from_the_host_as_its_own():
    """a and b send one page-long prompt and sample their own first tokens, which the page's last entries read. With
    a's written ahead and dropped from the device, b's offload copies b's page, and its reload brings b's bytes back."""
    kv = _manager(1, cpu_offload_pages=32)
    prompt = list(range(PAGE))
    _serve(kv, "a", prompt)
    _paint(kv, _pages(kv, "a"), base=1.0)
    _write_ahead(kv, "a")
    _serve(kv, "b", prompt)
    expected = _paint(kv, _pages(kv, "b"), base=10.0)
    assert kv.offload("b") > 0
    _scribble_free(kv)
    assert kv.reload("b")
    assert torch.equal(kv.kv_cache.tensor[:, _pages(kv, "b")], expected), "b's page came back with a's bytes"
    kv.assert_pages_conserved()
