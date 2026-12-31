"""A pool whose attention reads past a row's end never shows a request what an earlier owner of its pages left there.

trtllm-gen's fmha kernel masks the scores past a row's end and still multiplies the values there by zero, and
0 * NaN is NaN. So one request that went NaN used to spoil whoever got its pages next.
"""

import random
from types import SimpleNamespace

import pytest
import torch
from test_kv_host_index import _HostPool
from test_kv_prefix_layout_lease import ASK, IMAGE, OTHER_ASK, RID, TEXT, _Node, _walks

from mstar import platforms
from mstar.engine.accelerator_graph_runner import DummyRowPool
from mstar.engine.resources import StepAllowance
from mstar.engine.resources.attn import flashinfer as fi_mod
from mstar.engine.resources.attn import kernels as kernels_mod
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import FlashInferMixedWrapper, FmhaDecodeWrapper, fmha_decode_applies
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.cache import KVCache
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import ALL_SET, BucketKey, Segment, SlotLease, StepContext
from mstar.model.submodule_base import ARNodeInputs
from mstar.platforms import CudaPlatform

PAGE = 16
NAN = float("nan")
_CUDA = torch.device("cuda")
_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _Transfer:
    def __init__(self, *args, **kwargs):
        pass

    def get_kv_transfer_info(self, **kwargs):
        return "own"

    def owns_transfer_info(self, transfer_info, **kwargs):
        return transfer_info == "own"

    def start_async_retrieve(self, **kwargs):
        pass

    def remove_request(self, request_id):
        pass

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _Transfer)


def _pool(pages=8, clears=True, device="cpu", **config) -> KVManager:
    """A pool whose free pages all hold the NaN of requests that went NaN."""
    shape = dict(num_layers=2, num_kv_heads=1, head_dim=8, page_size=PAGE) | config
    kv = KVManager(
        cfg=PagedKVConfig(max_seq_len=4096, max_num_pages=pages, **shape),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device(device), dtype=torch.bfloat16,
    )
    if clears:
        kv.clear_grants()
    kv.kv_cache.tensor.fill_(NAN)
    return kv


def _admit(kv: KVManager, rid: str, span: int, after: int = 0) -> None:
    """One step of ``rid``, a chunk with ``after`` tokens of its prompt still to come."""
    step, ctx = KVStep(segments=(Segment(rid, "main", span),)), _ctx(rid, after={rid: after} if after else {})
    assert kv.admit(step, ctx).ok
    kv.commit(step, ctx)


def _ctx(*rids, after=None) -> StepContext:
    ctx = StepContext(request_ids=tuple(rids), graph_walk="w", slot=0, capture=False)
    ctx.chunk_tokens_after = after or {}
    ctx.reserve_whole_prefill = ALL_SET
    return ctx


def _pages(kv: KVManager, rid: str) -> list[int]:
    return list(kv._streams[rid]["main"].page_indices)


def test_the_page_a_prompt_does_not_fill_is_zeroed():
    kv = _pool()
    kv.ingest_request("r")
    _admit(kv, "r", 2 * PAGE + 3)

    first, second, last = _pages(kv, "r")
    assert (kv.kv_cache.tensor[:, last] == 0).all()
    assert kv.kv_cache.tensor[:, [first, second]].isnan().all(), "the prompt overwrites these whole"


def test_each_page_a_reply_grows_into_is_zeroed():
    kv = _pool()
    kv.ingest_request("r")
    _admit(kv, "r", PAGE)
    kv.kv_cache.tensor.fill_(NAN)
    for _ in range(PAGE + 1):
        _admit(kv, "r", 1)

    first, *grown = _pages(kv, "r")
    assert len(grown) == 2 and (kv.kv_cache.tensor[:, grown] == 0).all()
    assert kv.kv_cache.tensor[:, first].isnan().all(), "a page the request holds already was cleared"


def _past(kv: KVManager, rid: str, label: str = "main") -> torch.Tensor:
    """What the page ``rid``'s stream ends inside holds past that end."""
    stream = kv._streams[rid][label]
    page, end = divmod(stream.stored_len, PAGE)
    return kv.kv_cache.tensor[:, stream.page_indices[page], :, end:] if end else torch.zeros(1)


@pytest.mark.parametrize("chunks", [
    (1, 2 * PAGE + 4),  # one token of a prompt that has the next two pages too
    (1, 1, 1, 2 * PAGE),
    (PAGE, 1, PAGE + 5),  # the chunk before stops at a page's end
    (PAGE + 3, 1, PAGE, 1),  # the chunk before stops inside the page this one does
    (PAGE - 1, 2, 3 * PAGE),
])
def test_the_page_a_chunk_stops_inside_is_zeroed_though_the_prompt_has_the_next_ones(chunks):
    """A mixed step decodes a one-token chunk on the fmha kernel, over the page it stops inside and not the last page
    the prompt took."""
    kv = _pool()
    kv.ingest_request("r")
    left = sum(chunks)
    for span in chunks:
        left -= span
        start = kv._streams["r"]["main"].stored_len if kv._streams["r"] else 0
        _admit(kv, "r", span, after=left)
        assert (_past(kv, "r") == 0).all(), f"the {span} tokens after {start}"
        pages, held = _pages(kv, "r"), kv.kv_cache.tensor
        assert len(pages) == -(-sum(chunks) // PAGE), "the first chunk takes the whole prompt's pages"
        for at in range(start, start + span):
            held[:, pages[at // PAGE], :, at % PAGE] = 1
        written = held[:, pages].transpose(1, 2).flatten(2, 3)[:, :, :start + span]
        assert (written == 1).all(), "a later chunk's clear wrote over an earlier chunk"


def test_a_chunk_that_fills_its_page_launches_nothing(monkeypatch):
    kv = _pool()
    kv.ingest_request("r")
    _admit(kv, "r", PAGE, after=2 * PAGE)
    cleared = []
    monkeypatch.setattr(kv.kv_cache, "clear_slots", lambda *args: cleared.append(args))
    _admit(kv, "r", PAGE, after=PAGE)
    assert not cleared


def test_a_replays_padding_rows_launch_nothing(monkeypatch):
    """A batched region's padding rows carry a token each and run on SINK_PAGE, so neither their admit nor the reset
    after each replay has a page to clear."""
    kv = _pool()
    pads = DummyRowPool(prefix="node", step_runner=SimpleNamespace(ingest_capture_row=kv.ingest_request),
                        resources={"kv": kv})
    padding = pads.ensure("region", 3)
    kv.ingest_request("r")
    _admit(kv, "r", PAGE - 1)
    cleared = []
    monkeypatch.setattr(kv.kv_cache, "clear_slots", lambda *args: cleared.append(args))
    for _ in range(3):
        rows = ("r", *padding)
        step, ctx = KVStep(segments=tuple(Segment(rid, "main", 1) for rid in rows)), _ctx("r")
        ctx.set_padded_rids(rows)
        assert kv.admit(step, ctx).ok
        kv.commit(step, ctx)
        pads.reset(padding)

    assert cleared == [(_pages(kv, "r")[1], 0)], "only the page r's reply grew into"
    assert not any(stream.pages() for rid in padding for stream in kv._streams[rid].values())


def test_a_fork_onto_a_longer_stream_shows_nothing_of_another_request():
    kv = _pool()
    kv.ingest_request("r")
    for label, span in (("main", 3), ("branch", 2 * PAGE)):
        step = KVStep(segments=(Segment("r", label, span),))
        assert kv.admit(step, _ctx("r")).ok
        kv.commit(step, _ctx("r"))
    main, branch = (list(kv._streams["r"][label].page_indices) for label in ("main", "branch"))
    kv.kv_cache.tensor[:, main, :, :3] = 1
    kv.kv_cache.tensor[:, branch] = 2

    step = KVStep(segments=(), pre_forks=(("main", "branch"),))
    assert kv.admit(step, _ctx("r")).ok
    kv._maybe_apply_forks(step, _ctx("r"))

    held = kv.kv_cache.tensor[:, branch]
    assert (held[:, 0, :, :3] == 1).all() and (held[:, 0, :, 3:] == 0).all() and (held[:, 1] == 2).all()


@pytest.mark.parametrize("seed", range(20))
def test_no_order_of_steps_shows_a_request_what_another_left(monkeypatch, seed):
    """Chunked prompts, decode, verify steps taken back, requests dropped and run over, refused steps and requests that
    leave, in a random order over a few pages. Whatever the pool hands out is NaN, and what a verify step rejects is
    the request's own. The pool's own check (`MSTAR_KV_POISON_FREE_PAGES`) is on, and stops no step."""
    monkeypatch.setattr(manager_mod, "_POISON_PAGES", True)
    rng = random.Random(seed)
    kv = _pool(24)
    held = kv.kv_cache.tensor
    left: dict[str, int] = {}  # what remains of each request's prompt

    def write(rid, start, stop, value=1.0):
        pages = _pages(kv, rid)
        for at in range(start, stop):
            held[:, pages[at // PAGE], :, at % PAGE] = value

    def step(rid, span, after=0, keep=None):
        start = kv._streams[rid]["main"].stored_len if kv._streams[rid] else 0
        work, ctx = KVStep(segments=(Segment(rid, "main", span),)), _ctx(rid, after={rid: after} if after else {})
        if rng.random() < 0.2:  # a pre-plan thrown away
            assert kv.admit(work, ctx).ok
            kv.rollback_admit(work, ctx)
            held[:, kv._arena.free_pages()] = NAN
        assert kv.admit(work, ctx).ok
        kv.commit(work, ctx)
        assert _past(kv, rid).isfinite().all(), f"{span} tokens after {start}"
        write(rid, start, start + span)
        if keep is not None:
            write(rid, start + keep, start + span, 2.0)
            kv.correct_len(rid, "main", keep - span)
            assert _past(kv, rid).isfinite().all(), f"kept {keep} of {span} tokens after {start}"

    for i in range(120):
        held[:, kv._arena.free_pages()] = NAN
        rid = rng.choice([*left, None]) if len(left) < 3 else rng.choice(list(left))
        if rid is None:
            rid = str(i)
            kv.ingest_request(rid)
            left[rid] = rng.randint(1, 3 * PAGE + 4)
        if left[rid]:
            span = min(left[rid], rng.choice([1, 2, PAGE - 1, PAGE, PAGE + 1, left[rid]]))
            left[rid] -= span
            step(rid, span, after=left[rid])
        elif kv._streams[rid]["main"].stored_len > 5 * PAGE or rng.random() < 0.1:
            kv.remove_request(rid)
            del left[rid]
        elif rng.random() < 0.1:
            kv.reset_request(rid, free=True)
            left[rid] = rng.randint(1, 2 * PAGE)
        elif rng.random() < 0.4:
            step(rid, 4, keep=rng.randint(1, 4))
        else:
            step(rid, 1)
        for other in left:
            if kv._streams[other]:
                stream = kv._streams[other]["main"]
                pages = held[:, list(stream.page_indices)].transpose(1, 2).flatten(2, 3)
                assert (pages[:, :, :stream.stored_len] == 1).all(), "a clear wrote over a stream's tokens"
    kv.assert_pages_conserved()


def test_a_poisoned_grant_is_nan_but_for_what_the_pool_clears(monkeypatch):
    monkeypatch.setattr(manager_mod, "_POISON_PAGES", True)
    kv = _pool()
    kv.kv_cache.tensor.zero_()
    kv.ingest_request("r")
    _admit(kv, "r", 2 * PAGE + 3)

    first, second, last = _pages(kv, "r")
    assert kv.kv_cache.tensor[:, [first, second]].isnan().all() and (kv.kv_cache.tensor[:, last] == 0).all()


def test_a_poisoned_page_the_pool_forgets_to_clear_stops_the_step(monkeypatch):
    """`MSTAR_KV_POISON_FREE_PAGES` finds a missed clear with no fmha kernel around, so the CPU tests can."""
    monkeypatch.setattr(manager_mod, "_POISON_PAGES", True)
    kv = _pool()
    kv.ingest_request("r")
    _admit(kv, "r", PAGE)
    monkeypatch.setattr(kv, "_record_grant", kv._admit_reserved_pages.append)

    with pytest.raises(AssertionError, match="r/main ends at token 3"):
        _admit(kv, "r", 3)


def _give_back_a_state(kv: KVManager) -> None:
    """Save a NaN recurrent state over every free page, and evict it."""
    kv.enable_prefix_cache(b"root")
    rows = [torch.full((kv._arena.num_free, kv.kv_cache.tensor[:, 0].nbytes // 4), NAN, device=kv.kv_cache.device)]
    states = kv.prefix_cache.keep_states("state", rows)
    name = states.unfiled(b"writer")
    pages = states.reserve(name)
    states.save(name, pages, rows)
    states.drop(name, pages)
    assert len(pages) == kv._arena.num_free and kv.kv_cache.tensor[:, pages].isnan().any(-1).all()


def test_a_page_a_recurrent_state_held_is_zeroed_past_what_its_next_request_writes():
    kv = _pool()
    kv.kv_cache.tensor.zero_()
    _give_back_a_state(kv)
    kv.ingest_request("r")
    _admit(kv, "r", PAGE + 3)

    assert (_past(kv, "r") == 0).all()


def test_a_pool_nothing_asked_of_leaves_its_pages():
    kv = _pool(clears=False)
    kv.ingest_request("r")
    _admit(kv, "r", 3)
    assert kv.kv_cache.tensor.isnan().all()


@pytest.mark.parametrize("arriving, kept", [(PAGE + 5, 5), (2 * PAGE, PAGE)])
def test_a_page_another_instance_writes_is_zeroed_past_what_arrives(arriving, kept):
    """The clear leaves the slots the copy fills alone: it needn't write them, nor rely on the copy coming after it."""
    kv = _pool()
    kv.ingest_request("r")
    published = kv.publish("r")
    known = published.get(0)["main"]
    published.info[0]["main"] = type(known)(
        seq_len=arriving, latest_kv_transfer_info="peer", page_indices=[1, 2],
    )
    assert kv.admit_retrieve("r", "node", "w", published).ok

    last = kv.kv_cache.tensor[:, _pages(kv, "r")[-1]]
    assert last[:, :, :kept].isnan().all() and (last[:, :, kept:] == 0).all()


def test_the_page_a_cached_image_end_is_copied_onto_is_zeroed_past_it(monkeypatch):
    node = _Node([TEXT, IMAGE, ASK], [TEXT, IMAGE, OTHER_ASK])
    pool = node.kv.kv_cache.tensor
    node.kv.clear_grants()
    pool[:, node.kv._arena.free_pages()] = NAN

    text, image, ask = _walks([TEXT, IMAGE, OTHER_ASK])
    # The prefix probe only leases pages. It must not write the cache from the probe thread.
    with monkeypatch.context() as patch:
        patch.setattr(node.kv.kv_cache, "clear_slots", lambda *args: pytest.fail("clear during probe"))
        assert node.walk(*text) == len(TEXT)
        assert node.walk(*image) == IMAGE, "the repeat recomputed its image"

    # The first uncached walk consumes the image lease and copies the prefix onto a private page.
    assert node.walk(*ask) == 0
    page, end = divmod(len(TEXT) + IMAGE + len(OTHER_ASK), PAGE)
    own = _pages(node.kv, RID)[page]
    assert end and (pool[:, own, :, end:] == 0).all()
    assert node.stream.lease is None
    node.kv.assert_pages_conserved()


class _CpuCopies(_HostPool):
    """The host pool with its copies made on the CPU, where it can't pin memory."""

    def __init__(self, pages: int, pool: torch.Tensor):
        super().__init__(pages)
        self.cpu_kv_cache = torch.full((pool.shape[0], pages, *pool.shape[2:]), NAN, dtype=pool.dtype)

    def copy_out(self, gpu_kv_cache, copies):
        self.cpu_kv_cache[:, copies.cpu] = gpu_kv_cache[:, copies.gpu]

    write = copy_out

    def copy_in(self, gpu_kv_cache, copies):
        super().copy_in(gpu_kv_cache, copies)
        gpu_kv_cache[:, copies.gpu] = self.cpu_kv_cache[:, copies.cpu]


def _hosted_pool(device: str, prefix_cache: bool = False, **config) -> KVManager:
    """`_pool` with 16 host pages: the real ones and their copy engine on a GPU."""
    cuda = device == "cuda"
    kv = _pool(16, device=device, cpu_offload_pages=16 if cuda else 0, **config)
    kv._host_allowance = StepAllowance()
    if cuda:
        kv._cpu_pool.cpu_kv_cache.fill_(NAN)
    else:
        kv._cpu_pool = _CpuCopies(16, kv.kv_cache.tensor)
    if prefix_cache:
        kv.enable_prefix_cache(b"root")
    return kv


def _to_the_host_and_back(kv: KVManager, rid: str) -> None:
    """Every page the pool can hand out for the reload holds another request's NaN."""
    before = _pages(kv, rid)
    assert kv.offload(rid) == len(before)
    if kv.kv_cache.tensor.is_cuda:
        torch.cuda.synchronize()
    kv.kv_cache.tensor[:, kv._arena.free_pages()] = NAN
    assert kv.reload(rid) and len(_pages(kv, rid)) == len(before)


_DEVICES = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_needs_gpu)])


@_DEVICES
def test_a_reload_brings_a_partial_page_back_with_the_tail_it_left_with(device):
    kv = _hosted_pool(device)
    kv.ingest_request("r")
    _admit(kv, "r", PAGE + 3)
    first, last = _pages(kv, "r")
    kv.kv_cache.tensor[:, first] = 1
    kv.kv_cache.tensor[:, last, :, :3] = 1

    for _ in range(2):  # the second trip leaves from pages a copy filled
        _to_the_host_and_back(kv, "r")
        first, last = _pages(kv, "r")
        held = kv.kv_cache.tensor
        assert (held[:, first] == 1).all() and (held[:, last, :, :3] == 1).all()
        assert (held[:, last, :, 3:] == 0).all()

    for _ in range(PAGE):  # and the reply it goes on with, into a page the reload didn't fill
        _admit(kv, "r", 1)
        assert (_past(kv, "r") == 0).all()
    kv.assert_pages_conserved()


@_DEVICES
def test_a_prompt_moved_between_its_chunks_still_clears_the_pages_it_stops_inside(device):
    """The pages it reserved and hasn't reached go to the host and back with another request's NaN in them."""
    kv = _hosted_pool(device)
    kv.ingest_request("r")
    _admit(kv, "r", 1, after=3 * PAGE)
    assert len(_pages(kv, "r")) == 4 and kv.kv_cache.tensor[:, _pages(kv, "r")[1:3]].isnan().all()

    for span, after in ((PAGE + 1, 2 * PAGE - 1), (1, 2 * PAGE - 2), (PAGE, PAGE - 2), (PAGE - 2, 0)):
        _to_the_host_and_back(kv, "r")
        _admit(kv, "r", span, after=after)
        assert (_past(kv, "r") == 0).all(), f"{span} tokens, {after} to come"
    kv.assert_pages_conserved()


@_DEVICES
def test_a_cached_prefix_fetched_from_the_host_overwrites_its_pages_whole(device):
    kv = _hosted_pool(device, prefix_cache=True)
    prompt = list(range(2 * PAGE + 3))

    def ask(rid):
        kv.ingest_request(rid, KVReqConfig(
            prefix_keys={"main": chain([prompt[:PAGE], prompt[PAGE:2 * PAGE], prompt[2 * PAGE:]])},
            prefix_tail={"main": prompt[2 * PAGE:]},
            kv_layout={"main": StreamLayout(spans=(PrefixSpan(len(prompt), len(prompt), "w"),), keyed_spans=1)},
        ))

    ask("a")
    _admit(kv, "a", len(prompt))
    kv.kv_cache.tensor[:, _pages(kv, "a")[:2]] = 1
    # a's move files its two full pages on the host, and then the device forgets them
    assert kv.offload("a")
    if device == "cuda":
        torch.cuda.synchronize()
    kv.evict(kv._index.num_pages())
    kv.remove_request("a")
    kv.kv_cache.tensor[:, kv._arena.free_pages()] = NAN

    ask("b")
    assert not kv.admit_retrieve("b", "LLM", "w", None).ready, "nothing was fetched"
    if device == "cuda":
        torch.cuda.synchronize()
    else:
        kv._cpu_pool.land()
    assert kv.admit_retrieve("b", "LLM", "w", None).ready
    inputs = ARNodeInputs(input_seq_len=len(prompt))
    prefix = kv.resolve_cached_prefix("b", "LLM", "w", inputs)
    kv.apply_cached_prefix("b", "LLM", "w", inputs, prefix)
    assert prefix.tokens == 2 * PAGE
    _admit(kv, "b", 3)

    held = kv.kv_cache.tensor[:, _pages(kv, "b")]
    assert (held[:, :2] == 1).all() and (_past(kv, "b") == 0).all()
    kv.assert_pages_conserved()


def test_a_window_pool_zeroes_the_layers_that_keep_every_token():
    cfg = PagedKVConfig(
        num_layers=3, num_kv_heads=1, head_dim=8, max_seq_len=4096, max_num_pages=6, page_size=PAGE,
    )
    cfg.keep_window(PAGE, (1, 2))
    cache = KVCache(cfg, torch.device("cpu"))
    cache.tensor.fill_(NAN)

    cache.clear_slots(3, 4)

    page = cache.layer_view(0)[3]
    assert page[:, :4].isnan().all() and (page[:, 4:] == 0).all()
    assert cache.layer_view(0)[[0, 1, 2, 4, 5]].isnan().all()


def _attention(monkeypatch, kv: KVManager, has_kernel, applies=True, **kwargs) -> FlashInferManager:
    """An attention over ``kv``, bound as the engine binds it, whose captures find an fmha kernel or don't."""
    # an NVIDIA process: on ROCm no attention decodes on fmha, whatever the guard says
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    monkeypatch.setattr(kernels_mod, "fmha_decode_applies", lambda device: applies)
    monkeypatch.setattr(fi_mod, "FlashInferDecodeWrapper", lambda **kw: "paged")
    monkeypatch.setattr(fi_mod, "FmhaDecodeWrapper", lambda **kw: SimpleNamespace(has_kernel=lambda *args: has_kernel))
    manager = FlashInferManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.bfloat16, kv_config=kv.config,
        decode_fmha=True, **kwargs,
    )
    manager.bind_dependencies({"kv": kv})
    return manager


def _capture_decode(manager: FlashInferManager, bs=4):
    lease = SlotLease(bucket=BucketKey(graph_walk="decode", bs=bs, num_tokens=bs), slot=0)
    return manager._cg_wrapper(lease, "main", bs, False)


@pytest.mark.parametrize("has_kernel, applies, kwargs, clears", [
    (True, True, {}, True),
    (False, True, {}, False),  # no kernel for the geometry: every capture stays on the paged one
    (True, False, {}, False),  # not a Blackwell
    (True, True, dict(sliding_window=8), False),
])
def test_a_pool_clears_from_the_first_capture_that_takes_the_kernel(monkeypatch, has_kernel, applies, kwargs, clears):
    kv = _pool(clears=False, num_qo_heads=1)
    manager = _attention(monkeypatch, kv, has_kernel, applies, **kwargs)
    assert not kv.kv_cache.clears_ends, "asked before a capture found the kernel"
    assert (_capture_decode(manager) == "paged") is not clears

    kv.ingest_request("r")
    _admit(kv, "r", 3)
    assert kv.kv_cache.clears_ends is clears
    assert (_past(kv, "r") == 0).all() == clears


def test_an_attention_over_a_later_group_cant_take_the_kernel(monkeypatch):
    kv = _pool(clears=False, num_qo_heads=1)
    manager = _attention(monkeypatch, kv, True)
    manager._group_idx = 1
    with pytest.raises(AssertionError, match="first group"):
        _capture_decode(manager)
    assert not kv.kv_cache.clears_ends


def test_a_placed_pool_is_never_asked(monkeypatch):
    kv = _pool(clears=False, num_qo_heads=1)
    manager = _attention(monkeypatch, kv, True)
    manager._placement = object()
    monkeypatch.setattr(manager, "_context_parallel_wrapper", lambda *args: "placed")
    assert _capture_decode(manager) == "placed" and not kv.kv_cache.clears_ends


def test_a_pool_keeps_clearing_when_another_attention_over_it_has_no_kernel(monkeypatch):
    kv = _pool(clears=False, num_qo_heads=1)
    _capture_decode(_attention(monkeypatch, kv, True))
    _capture_decode(_attention(monkeypatch, kv, False))
    kv.ingest_request("r")
    _admit(kv, "r", 3)
    assert (_past(kv, "r") == 0).all()


@pytest.mark.parametrize("page, start", [(-1, 0), (4, 0), (1, -1), (1, PAGE + 1)])
def test_a_clear_outside_the_pool_is_refused(page, start):
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=4, page_size=PAGE)
    cache = KVCache(cfg, torch.device("cpu"))
    cache.tensor.fill_(1)
    with pytest.raises(ValueError, match="outside 4 pages of 16 slots"):
        cache.clear_slots(page, start)
    assert (cache.tensor == 1).all()


@_needs_gpu
@pytest.mark.parametrize("start", [0, 1, 100, 128])
@pytest.mark.parametrize("window", [(), (1, 2, 4)])
def test_the_launch_zeroes_what_the_cpu_path_does(start, window):
    def cleared(device):
        cfg = PagedKVConfig(
            num_layers=6, num_kv_heads=3, head_dim=64, max_seq_len=4096, max_num_pages=5, page_size=128,
        )
        if window:
            cfg.keep_window(128, window)
        cache = KVCache(cfg, torch.device(device))
        cache.tensor.fill_(1)
        cache.clear_slots(2, start)
        return cache.tensor.cpu()

    got = cleared("cuda")
    assert torch.equal(got, cleared("cpu"))
    assert (got == 0).any() == (start < 128)


@_needs_gpu
@pytest.mark.parametrize("heads, dim, dtype", [
    (2, 6, torch.bfloat16),  # 24 bytes a slot, of 12-byte heads
    (3, 6, torch.bfloat16),  # 36 bytes a slot, which no 8-byte word divides
    (1, 1, torch.float32),
    (1, 3, torch.uint8),
])
def test_the_launch_takes_a_slot_of_any_size(heads, dim, dtype):
    def cleared(device):
        cfg = PagedKVConfig(
            num_layers=3, num_kv_heads=heads, head_dim=dim, max_seq_len=4096, max_num_pages=5, page_size=PAGE,
        )
        cache = KVCache(cfg, torch.device(device))
        cache.tensor = torch.ones_like(cache.tensor, dtype=dtype)
        cache._layers = list(cache.tensor.unbind(0))
        cache.clear_slots(2, 5)
        return cache.tensor.cpu()

    got = cleared("cuda")
    assert torch.equal(got, cleared("cpu")) and (got[:, 2, :, 5:] == 0).all()


def _scratch():
    return Workspace(torch.zeros(128 << 20, dtype=torch.uint8, device=_CUDA), "test")


def _fmha(heads, kv_heads, dim, rows, space):
    return FmhaDecodeWrapper(
        workspace_buffer=space,
        num_qo_heads=heads, num_kv_heads=kv_heads, head_dim=dim, page_size=128, batch_size=rows,
        max_seq_len=4096, device=_CUDA,
    )


_SHAPES = pytest.mark.parametrize("heads, kv_heads, dim", [(32, 8, 128), (16, 4, 256), (20, 20, 64)])


def _write(kv: KVManager, rid: str, start: int, stop: int) -> None:
    """What a step's forward does to the slots it owns."""
    view, pages = kv.kv_cache.layer_view(0), _pages(kv, rid)
    for at in range(start, stop):
        view[pages[at // 128], :, at % 128] = torch.randn(2, *view.shape[3:], device=_CUDA) * 0.1


def _fmha_pool(clears, stale, kv_heads, dim) -> KVManager:
    torch.manual_seed(0)
    kv = _pool(32, clears, "cuda", num_layers=1, num_kv_heads=kv_heads, head_dim=dim, page_size=128)
    kv.kv_cache.tensor.fill_(stale)
    return kv


def _decode_recycled(clears, stale, heads, kv_heads, dim, lengths, state=False) -> torch.Tensor:
    """A row of each length over the pool's own grants, written as steps write them, then read by the kernel itself.
    With ``state``, a recurrent state held those pages last."""
    kv = _fmha_pool(clears, stale, kv_heads, dim)
    if state:
        _give_back_a_state(kv)
    pages, indptr = [], [0]
    for i, n in enumerate(lengths):
        kv.ingest_request(str(i))
        _admit(kv, str(i), n)
        _write(kv, str(i), 0, n)
        pages += _pages(kv, str(i))
        indptr.append(len(pages))
    wrapper = _fmha(heads, kv_heads, dim, len(lengths), _scratch())
    assert wrapper.has_kernel(dim, heads)
    wrapper.plan(
        torch.tensor(indptr, dtype=torch.int32), torch.tensor(pages, dtype=torch.int32),
        torch.tensor([(n - 1) % 128 + 1 for n in lengths], dtype=torch.int32),
        kv_lens=torch.tensor(lengths, dtype=torch.int32),
    )
    q = torch.randn(len(lengths), heads, dim, dtype=torch.bfloat16, device=_CUDA)
    return wrapper.run(q, kv.kv_cache.layer_view(0))


@_needs_gpu
@_SHAPES
def test_fmha_on_recycled_pages_answers_as_on_fresh_ones(heads, kv_heads, dim):
    if not fmha_decode_applies(_CUDA):
        pytest.skip("needs Blackwell")
    lengths = [1, 5, 127, 128, 129, 300]
    fresh = _decode_recycled(False, 0.0, heads, kv_heads, dim, lengths)
    assert fresh.isfinite().all()
    assert torch.equal(_decode_recycled(True, NAN, heads, kv_heads, dim, lengths), fresh)
    assert torch.equal(_decode_recycled(True, 0.0, heads, kv_heads, dim, lengths, state=True), fresh)


@_needs_gpu
@_SHAPES
def test_fmha_answers_the_same_after_a_move_to_the_host_and_back(heads, kv_heads, dim):
    if not fmha_decode_applies(_CUDA):
        pytest.skip("needs Blackwell")
    torch.manual_seed(0)
    kv = _hosted_pool("cuda", num_layers=1, num_kv_heads=kv_heads, head_dim=dim, page_size=128)
    kv.ingest_request("r")
    _admit(kv, "r", 133)
    _write(kv, "r", 0, 133)
    wrapper = _fmha(heads, kv_heads, dim, 1, _scratch())
    assert wrapper.has_kernel(dim, heads)
    q = torch.randn(1, heads, dim, dtype=torch.bfloat16, device=_CUDA)

    def answer():
        wrapper.plan(
            torch.tensor([0, 2], dtype=torch.int32), torch.tensor(_pages(kv, "r"), dtype=torch.int32),
            torch.tensor([5], dtype=torch.int32), kv_lens=torch.tensor([133], dtype=torch.int32),
        )
        return wrapper.run(q, kv.kv_cache.layer_view(0)).clone()

    stayed = answer()
    _to_the_host_and_back(kv, "r")
    assert stayed.isfinite().all() and torch.equal(answer(), stayed)


def _mixed_step(clears, stale, rejected, heads, kv_heads, dim) -> torch.Tensor:
    """A mixed step's one-token rows: a decode row, two one-token chunks of prompts that hold their later pages too (one
    a prompt's first token, one past a page's end), and a row whose verify step was taken back, which left ``rejected``
    in the tile its next token is read from."""
    kv = _fmha_pool(clears, stale, kv_heads, dim)
    for rid in ("decode", "first", "later", "back", "prompt"):
        kv.ingest_request(rid)
    _admit(kv, "decode", 200)
    _write(kv, "decode", 0, 200)
    _admit(kv, "later", 128, after=250)
    _write(kv, "later", 0, 128)
    _admit(kv, "back", 130)
    _write(kv, "back", 0, 126)
    kv.kv_cache.layer_view(0)[_pages(kv, "back")[0], :, 126:] = rejected
    kv.kv_cache.layer_view(0)[_pages(kv, "back")[1], :, :2] = rejected
    kv.correct_len("back", "main", -10)

    spans = {"decode": 1, "first": 1, "later": 1, "back": 1, "prompt": 60}
    step = KVStep(segments=tuple(Segment(rid, "main", span) for rid, span in spans.items()))
    ctx = _ctx(*spans, after={"first": 200, "later": 249})
    assert kv.admit(step, ctx).ok
    plan = kv.plan(step, ctx)["main"].cpu_indptrs.to_kwargs_dict()
    for rid, span in spans.items():
        start = kv._streams[rid]["main"].stored_len
        _write(kv, rid, start, start + span)

    space = _scratch()
    fmha = _fmha(heads, kv_heads, dim, len(spans), space)
    assert fmha.has_kernel(dim, heads)
    mixed = FlashInferMixedWrapper(
        workspace_buffer=space, num_qo_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
        page_size=128, batch_size=len(spans), max_total_tokens=64, max_num_pages=64, max_prefill_rows=2, device=_CUDA,
        decode_wrapper=fmha,
    )
    mixed.plan(causal=True, dtype=torch.bfloat16, **plan)
    q = torch.randn(64, heads, dim, dtype=torch.bfloat16, device=_CUDA)
    return mixed.run(q, kv.kv_cache.layer_view(0))[:4]


@_needs_gpu
@_SHAPES
def test_a_mixed_step_on_recycled_pages_decodes_as_on_fresh_ones(heads, kv_heads, dim):
    if not fmha_decode_applies(_CUDA):
        pytest.skip("needs Blackwell")
    fresh = _mixed_step(False, 0.0, 0.0, heads, kv_heads, dim)
    assert fresh.isfinite().all()
    assert torch.equal(_mixed_step(True, NAN, 3e38, heads, kv_heads, dim), fresh)


@_needs_gpu
@_SHAPES
def test_whether_this_flashinfer_still_needs_the_clear(heads, kv_heads, dim):
    """A probe of the kernel and not of our code, so it never fails: it skips once the kernel masks the values too. If
    it skips for every shape we serve, `KVManager.clear_grants` can go."""
    if not fmha_decode_applies(_CUDA):
        pytest.skip("needs Blackwell")
    lengths = [1, 5, 127, 128, 129, 300]
    spoiled = _decode_recycled(False, NAN, heads, kv_heads, dim, lengths).isnan().flatten(1).any(1).tolist()
    if spoiled != [n % 128 != 0 for n in lengths]:
        import flashinfer

        pytest.skip(f"FlashInfer {flashinfer.__version__} spoils rows {spoiled} of lengths {lengths}")


def test_only_nhd_pages_are_cleared():
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=2, page_size=PAGE,
        layout=KVLayout.INTERLEAVED,
    )
    with pytest.raises(AssertionError, match="NHD"):
        KVCache(cfg, torch.device("cpu")).clear_slots(1)


@pytest.mark.parametrize("failure_mode", ["constructor", "has_kernel", "clear"])
def test_decode_propagates_capture_failures(monkeypatch, failure_mode):
    kv = _pool(clears=False, num_qo_heads=1)
    manager = _attention(monkeypatch, kv, True)

    def fail(*args, **kwargs):
        raise RuntimeError("capture failed")

    if failure_mode == "constructor":
        monkeypatch.setattr(fi_mod, "FmhaDecodeWrapper", fail)
    elif failure_mode == "has_kernel":
        monkeypatch.setattr(fi_mod, "FmhaDecodeWrapper", lambda **kw: SimpleNamespace(has_kernel=fail))
    else:
        monkeypatch.setattr(kv, "clear_grants", fail)

    with pytest.raises(RuntimeError, match="capture failed"):
        _capture_decode(manager)
    assert manager._decode_fmha and not kv.kv_cache.clears_ends


@pytest.mark.parametrize("order", [(True, False), (False, True)])
def test_resident_planner_keeps_bucket_host_planned_when_any_slot_needs_it(order):
    from mstar.engine.resources.resident import ResidentPlanner

    planner = ResidentPlanner(node="LLM", walks=("decode",), resources={}, device=torch.device("cpu"), max_bs=16)
    bucket = BucketKey(graph_walk="decode", bs=16, num_tokens=16)
    for host_planned in order:
        step = SimpleNamespace(
            bucket=bucket, reads_tables=not host_planned, host_planned=host_planned, lengths_only=(),
        )
        planner.gather(step)
    assert bucket not in planner.host_plan_free
