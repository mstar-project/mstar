"""The DSA resource on CPU: its build over an MLA cache with index planes, the rows its declared
step plans from the KV plan (``plan``), the plan the layers read (``current``), and a TP group's
split of a prefill's selection."""
import sys
from types import SimpleNamespace

import pytest
import torch

from mstar import platforms
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSASpec, DSAStep
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.kv.config import AuxPlanes, KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.plan import PagedIndptrs, SequenceView
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext

KV = "kv"
PAGE, TOPK, HEADS, MAX_SEQ_LEN = 4, 4, 16, 64


D = 16  # index_head_dim
INDEX_HEADS = 16


def _spec(topk=TOPK, **config) -> DSASpec:
    config.setdefault("index_head_dim", D)
    config.setdefault("index_heads", INDEX_HEADS)
    return DSASpec(resource_key="dsa", nodes={"LLM"},
                   config=DSAConfig(kv_cache=KV, topk=topk, **config))


def _kv_spec(index_planes: bool = True, width: int = D, page_size: int = PAGE) -> KVSpec:
    return KVSpec(resource_key=KV, nodes={"LLM"}, config=PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=48, max_seq_len=MAX_SEQ_LEN,
        max_num_pages=32, page_size=page_size, num_qo_heads=HEADS, layout=KVLayout.MLA,
        kv_lora_rank=32, qk_rope_head_dim=16,
        aux_planes={INDEX_PLANES: AuxPlanes(num_layers=2, width=width)} if index_planes else {}))


def _manager(world_size: int = 1, kpool: int = 1, topk: int = TOPK, page_size: int = PAGE,
             device: str = "cpu", kv_dtype: torch.dtype = torch.bfloat16, **config) -> DSAManager:
    """The resource as the engine builds it, from its spec and its cache's spec."""
    # the cache declares no dtype, so it takes its nodes'
    d = config.get("index_head_dim", D)
    info = EngineResourceInfo(
        device=torch.device(device), compute_dtype=kv_dtype,
        joint_comm_group=SimpleNamespace(tp_group=SimpleNamespace(world_size=world_size),
                                         sp_group=SimpleNamespace(world_size=1), world_size=world_size),
        dependencies={KV: _kv_spec(width=d if kpool == 1 else 3 * d, page_size=page_size)})
    return build_resource(_spec(topk=topk, kpool=kpool, sm_scale=0.1, **config), info)


def _step(walk: str, pages, lengths, to_compute, lease=None, is_preplan=False) -> StepContext:
    """A step whose KV plan holds one view per request: request i has ``lengths[i]`` tokens
    after the step, its last ``to_compute[i]`` new."""
    views = [SequenceView(f"r{i}", "main", p, length=n, to_compute=c)
             for i, (p, n, c) in enumerate(zip(pages, lengths, to_compute, strict=True))]
    indptr = torch.tensor([0, *torch.tensor([len(p) for p in pages]).cumsum(0).tolist()])
    flat = torch.tensor([page for p in pages for page in p], dtype=torch.int32)
    plan = SimpleNamespace(views=views, cpu_indptrs=PagedIndptrs(
        qo_indptr=None, paged_kv_indptr=indptr, paged_kv_indices=flat,
        paged_kv_last_page_len=None))
    return StepContext(
        request_ids=tuple(f"r{i}" for i in range(len(lengths))), graph_walk=walk,
        slot=0 if lease is None else lease.slot, capture=False,
        plan_results={KV: {"main": plan}}, slot_lease=lease, is_preplan=is_preplan)


def _stage(dsa: DSAManager, walk: str, pages, lengths, to_compute, lease=None):
    """The step's plan for its one label, as the engine runs it (``DSAStep()``)."""
    return dsa.plan(DSAStep(), _step(walk, pages, lengths, to_compute, lease))["main"]


def _prefill(dsa: DSAManager, pages=([0], [5, 6, 7])):
    """A fresh 3-token prompt and a 4-token one past 5 cached tokens: 9 keys, past topk."""
    return _stage(dsa, "prefill", pages, lengths=[3, 9], to_compute=[3, 4])


# ---------------------------------------------------------------------------
# spec and build
# ---------------------------------------------------------------------------


def test_the_resource_plans_this_ranks_query_heads():
    assert _manager(world_size=2).num_heads == HEADS // 2


def test_dsa_build_refused_on_rocm_and_allowed_on_cuda(monkeypatch):
    """DSA's FlashInfer sparse MLA kernels are NVIDIA-only: ROCm GPU builds are refused cleanly."""
    from mstar.engine.resources.attn import flashinfer_mla

    monkeypatch.setattr(flashinfer_mla, "_flashinfer_at_least", lambda version: True)
    monkeypatch.setattr(platforms, "resolve_platform", platforms.RocmPlatform)
    with pytest.raises(RuntimeError, match="not supported on ROCm.*FlashInfer sparse MLA"):
        _manager(device="cuda")
    # CPU stand-ins still build on a ROCm host
    assert isinstance(_manager(device="cpu"), DSAManager)

    monkeypatch.setattr(platforms, "resolve_platform", platforms.CudaPlatform)
    mgr = _manager(device="cuda")
    assert isinstance(mgr, DSAManager) and mgr._device == torch.device("cuda")


@pytest.mark.parametrize("kpool, width, head_dim", [
    (1, 3 * D, D),      # kpool 1: a row is one key
    (4, D, D),          # kpool 4: [key | gate | pool key]
    (4, 3 * D, None),   # the key width undeclared
])
def test_index_planes_of_another_width_are_refused_at_build(kpool, width, head_dim):
    """A mis-sized INDEX_PLANES row booted, then failed on the first prefill."""
    info = EngineResourceInfo(device=torch.device("cpu"), joint_comm_group=None,
                              dependencies={KV: _kv_spec(width=width)})
    with pytest.raises(ValueError, match="wide"):
        build_resource(_spec(kpool=kpool, index_head_dim=head_dim), info)


def test_a_cache_without_index_planes_is_refused():
    info = EngineResourceInfo(device=torch.device("cpu"), joint_comm_group=None,
                              dependencies={KV: _kv_spec(index_planes=False)})
    with pytest.raises(ValueError, match=INDEX_PLANES):
        build_resource(_spec(), info)


@pytest.mark.parametrize("kpool, page_size, match", [
    (4, 18, "multiple of index_kpool"),  # pools would straddle pages
    (4, 12, "power of two"),  # 3 pools a page, which flashinfer's page-table transform cannot take
    (1, 96, "kv page_size=96 must be a power of two"),
])
def test_a_page_size_the_pools_cannot_take_is_refused_at_build(kpool, page_size, match):
    with pytest.raises(ValueError, match=match):
        _manager(kpool=kpool, page_size=page_size)


@pytest.fixture
def nvidia_build(monkeypatch):
    """Both CUDA and ROCm use torch.device("cuda"). Test the NVIDIA kernel checks on either host."""
    monkeypatch.setattr(platforms, "resolve_platform", platforms.CudaPlatform)


def test_a_non_bf16_cache_on_cuda_is_refused_at_build(nvidia_build):
    """The DSA kernels take a bf16 cache; on another the torch paths sync with the host and
    nothing captures, so the resource refuses it at load rather than serving slow."""
    with pytest.raises(ValueError, match="bf16"):
        _manager(device="cuda", kv_dtype=torch.float16)
    _manager(kv_dtype=torch.float16)  # CPU runs the torch paths on any dtype


@pytest.mark.parametrize("config, refused", [
    (dict(index_heads=8), "index_heads"),  # tl.dot takes 16 or more
    (dict(index_heads=24), "index_heads"),  # tl.arange takes a power of two
    (dict(index_heads=None), "index_heads"),  # undeclared
    (dict(index_head_dim=8), "index_head_dim"),
    (dict(index_head_dim=24), "index_head_dim"),
])
def test_a_shape_the_score_kernels_cannot_take_is_refused_at_build_on_cuda(nvidia_build, config, refused):
    """On CUDA every step runs the kernels, so a reduced model's 4 index heads are refused at load rather than
    scored by the torch math. CPU runs the torch math at any shape."""
    _manager(**config)
    with pytest.raises(ValueError, match=f"an {refused} of 16 or more"):
        _manager(device="cuda", **config)


@pytest.mark.parametrize("version, refused", [("0.6.17", True), ("0.6.18", False)])
def test_a_flashinfer_without_page_size_is_refused_at_build_on_cuda(nvidia_build, monkeypatch, version, refused):
    """FlashInfer's top-k transform takes ``page_size`` from 0.6.18. Only the CUDA paths call
    it, so a CPU build never asks."""
    from mstar.engine.resources.attn import flashinfer_mla

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__=version))
    flashinfer_mla._flashinfer_at_least.cache_clear()  # it remembers the installed version
    try:
        _manager()
        if refused:
            with pytest.raises(ValueError, match="FlashInfer >= 0.6.18"):
                _manager(device="cuda")
        else:
            _manager(device="cuda")
    finally:
        flashinfer_mla._flashinfer_at_least.cache_clear()


# ---------------------------------------------------------------------------
# plan: the declared step's rows, from the KV plan
# ---------------------------------------------------------------------------


def test_a_capture_past_one_sparse_plan_is_refused_before_it_runs():
    """A captured step plans its whole bucket as one sparse plan, which FlashInfer faults on
    past ``MAX_ROWS`` rows: the resource refuses such a bucket when the captures are sized."""
    from mstar.engine.resources.base import CGSlotSpec
    from mstar.engine.resources.dsa.sparse_mla import MAX_ROWS
    from mstar.engine.resources.step import BucketKey

    def specs(*tokens):
        return [CGSlotSpec(bucket=BucketKey("prefill", 1, n), slot=0, config=None) for n in tokens]

    dsa = _manager()
    dsa.build_accelerator_graph_buffers(specs(64, MAX_ROWS), max_bs=1, max_seq_len=MAX_ROWS)
    with pytest.raises(ValueError, match="sparse plan"):
        dsa.build_accelerator_graph_buffers(specs(64, 2 * MAX_ROWS), max_bs=1,
                                            max_seq_len=2 * MAX_ROWS)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pins host memory")
def test_the_pinned_slots_graph_plans_share_are_sized_when_the_buffers_are_built():
    """Capture goes by batch size first, so a decode bucket's plan takes its view of the pinned
    slots before the longest prefill's: they are sized for the largest bucket that plans at
    build, so no later plan replaces the allocation an earlier one holds. A prefill bucket of no
    more rows than topk attends densely under ``dense_below_topk`` and plans nothing."""
    from mstar.engine.resources.base import CGSlotSpec

    def pinned(length: int, **config) -> int:
        dsa = _manager(device="cuda", **config)
        buckets = (BucketKey("decode", bs=2, num_tokens=2), BucketKey("prefill", bs=1, num_tokens=length))
        dsa.build_accelerator_graph_buffers([CGSlotSpec(bucket=b, slot=0, config=None) for b in buckets],
                                            2, length)
        assert dsa._planned_slots.is_pinned()
        return dsa._planned_slots.numel()

    assert pinned(64) == 64 * TOPK
    assert pinned(TOPK) == TOPK * TOPK
    assert pinned(TOPK, dense_below_topk=True) == 2 * TOPK


def test_an_eager_prefill_plans_its_rows_and_pages():
    """Each request's new rows and its pages, flat, from the KV plan, as the layers read them:
    the plan of the step's ``DSAStep``, with nothing from preprocess."""
    dsa = _manager()
    ctx = _prefill(dsa)
    assert dsa.current() is ctx
    assert ctx.row_req.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert ctx.pos.tolist() == ctx.host.pos == [0, 1, 2, 5, 6, 7, 8]
    assert ctx.pages.dtype == torch.int32 and ctx.pages.tolist() == [0, 5, 6, 7]
    assert ctx.page_start.tolist() == ctx.host.page_start == [0, 1]
    assert ctx.host.spans == [(0, 3, 0), (3, 4, 1)]  # (first row, rows, request)
    assert ctx.max_pools == 9  # the step's longest context
    # a row sees 9 keys, past topk; prefill rows score in chunks of one request
    assert ctx.needs_selection and not ctx.decode_rows and ctx.sparse_plan is None
    assert ctx.attn_lens() == [1, 2, 3, 4, 4, 4, 4]
    # pooled keys score in pools: 9 keys are 4 complete pools of 2
    assert _prefill(_manager(kpool=2)).max_pools == 4
    # a step that declared no DSAStep has no plan to read
    with pytest.raises(KeyError, match="DSAStep"):
        _manager().current()


def test_an_eager_decode_scores_every_row_on_its_own():
    dsa = _manager()
    # r0 at position 6 (past topk), r1 at position 2
    ctx = _stage(dsa, "decode", pages=[[1, 2], [4]], lengths=[7, 3], to_compute=[1, 1])
    assert ctx.decode_rows and ctx.needs_selection and ctx.max_pools == 7
    # below topk every row attends all it sees: dense MLA is the same computation
    short = _stage(dsa, "decode", pages=[[1], [4]], lengths=[4, 3], to_compute=[1, 1])
    assert short.needs_selection is False


def test_a_pre_plan_is_promoted_not_redone():
    """A plan made a step ahead (the plan thread's) stays pending until the step runs, which
    takes it rather than planning again."""
    dsa = _manager()
    assert dsa.supports_preplan
    _stage(dsa, "decode", [[1, 2]], [7], [1])
    ahead = dsa.plan(DSAStep(), _step("decode", [[1, 2]], [8], [1], is_preplan=True))["main"]
    assert dsa.current().host.pos == [6]  # the live plan stays until the step runs
    assert _stage(dsa, "decode", [[3]], [2], [1]) is ahead and dsa.current().host.pos == [7]


def test_plans_under_one_capture_lease_fill_the_same_buffers():
    """A captured graph reads a slot's rows where the capture saw them: each later plan under
    that lease refills them in place, from the buffers its captures were sized with."""
    from mstar.engine.resources.base import CGSlotSpec

    dsa = _manager()
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    dsa.build_accelerator_graph_buffers([CGSlotSpec(bucket=bucket, slot=1, config=None)], 2, 2)
    lease = SlotLease(slot=1, bucket=bucket)
    first = _stage(dsa, "decode", [[1, 2], [4]], [7, 3], [1, 1], lease)
    second = _stage(dsa, "decode", [[3, 5], [6]], [8, 2], [1, 1], lease)
    assert second.pos.data_ptr() == first.pos.data_ptr()
    assert second.pages.data_ptr() == first.pages.data_ptr()
    assert second.pos.tolist() == [7, 1] and second.pages[:3].tolist() == [3, 5, 6]
    # every row scores on its own over the serving window's keys
    assert second.host is None and second.decode_rows and second.max_pools == MAX_SEQ_LEN


def test_needs_selection_is_the_plan_s_answer_below_topk_and_always_without_dense_below_topk():
    dsa = _manager()
    dsa.config.dense_below_topk = True
    _stage(dsa, "decode", [[0]], lengths=[TOPK], to_compute=[1])
    assert not dsa.needs_selection()
    _stage(dsa, "decode", [[0, 1]], lengths=[TOPK + 1], to_compute=[1])
    assert dsa.needs_selection()
    dsa.config.dense_below_topk = False
    _stage(dsa, "decode", [[0]], lengths=[TOPK], to_compute=[1])
    assert dsa.needs_selection(), "a step that always picks takes one path, captured or eager"


def test_a_node_with_dsa_double_buffers_its_captures_without_pre_plan(monkeypatch):
    """A replay reads its slot's sparse plan, which ``plan`` re-plans through FlashInfer's
    pinned staging: the node keeps two capture slots and fences their reuse even when no
    pre-plan asks for them."""
    from mstar.engine import engine as engine_mod

    monkeypatch.setattr(engine_mod.knobs, "pre_plan_enabled", lambda: False)
    mgmt = engine_mod.SubmoduleManagement(
        submodule=None, forward=None, forward_batched=None, joint_comm_group=None,
        resources={"dsa": _manager()}, head_shards=1)
    assert mgmt.num_slots == 2 and mgmt.needs_slot_fence


class _FakeGroup:
    """A TP group of ``world`` ranks run one after another: each select call is one rank's, and
    all_gather returns every rank's block so far (a rank not yet run gives -7s)."""

    def __init__(self, world):
        self.world_size, self.rank, self.blocks = world, 0, {}

    def all_gather(self, t, dim=0):
        self.blocks[self.rank] = t
        filler = torch.full_like(t, -7)
        return torch.cat([self.blocks.get(r, filler) for r in range(self.world_size)], dim=dim)


def test_sharded_prefill_selection_equals_unsharded():
    """A key per token (kpool 1): each rank's block of a long span, gathered rank-major, is the unsharded selection;
    a span below the shard threshold and a decode row are selected whole on every rank."""
    from mstar.engine.resources.dsa import paged

    torch.manual_seed(9)
    nh, d, page, topk = 4, 8, 4, 16
    spans_n = [61, 9, 1]  # rows per request: sharded, too short to shard, decode
    ctx_lens = [61, 30, 40]  # each request's context after this step
    pages = [-(-n // page) for n in ctx_lens]
    index_layer = torch.randn(sum(pages), page, d)
    starts = torch.tensor([0, *pages]).cumsum(0)[:-1].tolist()
    row_req, positions, spans = [], [], []
    for i, (n, c) in enumerate(zip(spans_n, ctx_lens, strict=True)):
        spans.append((len(row_req), n, i))
        row_req += [i] * n
        positions += list(range(c - n, c))
    ctx = paged.DSAContext(
        pos=torch.tensor(positions, dtype=torch.int32),
        row_req=torch.tensor(row_req, dtype=torch.int32),
        pages=torch.arange(sum(pages), dtype=torch.int32),
        page_start=torch.tensor(starts, dtype=torch.int32), host=paged.DSAHost(positions, spans, starts),
        max_pools=max(ctx_lens), page_size=page, topk=topk, kpool=1)
    q, w = torch.randn(len(positions), nh, d), torch.randn(len(positions), nh)
    want = paged.select(q, w, index_layer, ctx)
    group = _FakeGroup(4)
    for rank in range(4):  # the last rank's call sees every block
        group.rank = rank
        got = paged.select(q, w, index_layer, ctx, group, shard_min_rows=4)
    assert torch.equal(got, want)
