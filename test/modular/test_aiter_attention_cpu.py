"""CPU checks of what the AITER attention managers stage for their kernels.

The kernels only run on ROCm (``test/rocm/test_attention_aiter.py``), but the
plans are host work and are what a replay reads. These cover the block table
rows and tail padding, per-row KV lengths, the row counts and host ints a
captured bucket must keep, and preplan.
"""

import sys
import types

import numpy as np
import pytest
import torch

from mstar.engine.resources.attn import aiter as rocm_attn
from mstar.engine.resources.attn.aiter import (
    AiterCrossManager,
    AiterPagedAttentionManager,
    kernel_rows,
    per_query_rows,
    stage_plan,
)
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
)
from mstar.engine.resources.attn.ragged import aiter as rocm_ragged
from mstar.engine.resources.attn.ragged.aiter import AiterRaggedCrossManager, AiterRaggedManager
from mstar.engine.resources.attn.ragged.config import (
    RaggedAttentionConfig,
    RaggedCrossAttentionStep,
    cross_label,
)
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    PagedIndptrs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

CPU = torch.device("cpu")
PAGE = 16
POOL = 32


@pytest.fixture(autouse=True)
def kernels_importable(monkeypatch):
    monkeypatch.setattr(rocm_attn, "aiter_paged_unavailable_reason", lambda: None)
    monkeypatch.setattr(rocm_ragged, "aiter_varlen_unavailable_reason", lambda: None)


def kv_config(**kw) -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=64, num_qo_heads=8,
        max_seq_len=512, max_num_pages=POOL, page_size=PAGE, **kw,
    )


def manager() -> AiterPagedAttentionManager:
    return AiterPagedAttentionManager("kv", CPU, torch.bfloat16, kv_config())


def view(rid, pages, length, to_compute) -> SequenceView:
    return SequenceView(request_id=rid, label="main", page_idxs=pages, length=length, to_compute=to_compute)


def context(views, lease=None, preplan=False, slot=0) -> StepContext:
    ctx = StepContext(
        request_ids=[v.request_id for v in views], graph_walk="w", slot=slot, capture=False,
        is_preplan=preplan, slot_lease=lease,
    )
    ctx.plan_results = {"kv": KVPlanOutputs(
        {"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, PAGE), views=views)},
    )}
    return ctx


def lease(bs, tokens, slot=0) -> SlotLease:
    return SlotLease(slot=slot, bucket=BucketKey(graph_walk="w", bs=bs, num_tokens=tokens))


PAD_COLS = -(-128 // PAGE)  # the tail tile the kernel may read past a row's pages


def test_an_eager_step_stages_its_own_layout():
    m = manager()
    views = [view("a", [3, 5], 20, 20), view("b", [7, 9, 11], 40, 1), view("c", [2], 1, 1)]
    m.plan(AttentionStep(), context(views))
    plan = m._current_plans["main"]
    assert plan.cu_seqlens_q.tolist() == [0, 20, 21, 22]
    assert plan.seqused_k.tolist() == [20, 40, 1]
    # an eager step uses the batch's maxima and a table only as wide as it needs
    assert (plan.max_seqlen_q, plan.max_seqlen_k, plan.num_tokens) == (20, 40, 22)
    assert plan.block_table.shape == (3, 3 + PAD_COLS)
    table = plan.block_table.tolist()
    assert table[0][:2 + PAD_COLS] == [3, 5] + [SINK_PAGE] * PAD_COLS
    assert table[1][:3 + PAD_COLS] == [7, 9, 11] + [SINK_PAGE] * PAD_COLS
    assert table[2][:1 + PAD_COLS] == [2] + [SINK_PAGE] * PAD_COLS


def test_a_captured_decode_step_pins_the_kernel_variant_and_keeps_its_buffers():
    m = manager()
    first = [view("a", [3], 5, 1), view("pad", [SINK_PAGE], 1, 1)]
    m.plan(AttentionStep(), context(first, lease(2, 2)))
    plan = m._current_plans["main"]
    # one query per row, and the full decode context by default
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 512)
    # a row can hold every page of a max_seq_len stream, here the whole pool
    assert 512 // PAGE == POOL
    assert plan.block_table.shape == (2, POOL + PAD_COLS)
    assert plan.seqused_k.tolist() == [5, 1]
    address = plan.block_table.data_ptr()

    second = [view("a", [3, 4], 17, 1), view("b", [6], 9, 1)]
    m.plan(AttentionStep(), context(second, lease(2, 2)))
    plan = m._current_plans["main"]
    assert plan.block_table.data_ptr() == address, "a replay reads the captured address"
    assert plan.seqused_k.tolist() == [17, 9]
    assert plan.block_table[0, :2].tolist() == [3, 4]


@pytest.mark.parametrize("cross", [False, True])
def test_a_captured_table_is_as_wide_as_a_row_can_be(cross):
    """A pool far larger than one stream (Qwen3.5-0.8B: 2048 pages, 256 a row) would
    make every captured row as wide as the pool, which ``stage_plan`` copies nearly
    whole each step. A row holds at most ``max_seq_len`` tokens' pages; a longer one
    is refused rather than written past its row."""
    pool = PagedKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=64, num_qo_heads=8,
        max_seq_len=512, max_num_pages=8 * POOL, page_size=PAGE,
    )
    if cross:
        m = AiterCrossManager("ctx", "q", "context", CPU, torch.bfloat16, pool)
        width = m._cg_width
    else:
        m = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, pool)
        m.plan(AttentionStep(), context([view("a", [3], 5, 1)], lease(1, 1)))
        width = m._current_plans["main"].block_table.shape[1]
    assert width == 512 // PAGE + PAD_COLS
    rows = kernel_rows(PagedIndptrs(
        qo_indptr=torch.tensor([0, 1]), paged_kv_indptr=torch.tensor([0, POOL + 1]),
        paged_kv_indices=torch.arange(POOL + 1, dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([1]), kv_lens=torch.tensor([POOL * PAGE + 1]),
    ), PAGE)
    image = m._cg_image(lease(1, 1), "main", rocm_attn._image_numel(1, width))
    with pytest.raises(RuntimeError, match=f"{POOL + 1} pages does not fit"):
        stage_plan(image, rows, width, PAD_COLS, 1, 512)


@pytest.mark.parametrize(("max_seq_len", "pool", "page", "tokens"), [
    # a 2,048-token bucket over 512-token streams
    (512, 8 * POOL, PAGE, 2048),
    # #728's shape: 64 sink pages a row over a 48-page pool
    (8192, 48, 128, 8192),
])
def test_a_captured_packed_bucket_holds_its_capture_row(monkeypatch, max_seq_len, pool, page, tokens):
    """A one-row packed bucket captures all of its tokens as one sink row
    (`distribute_tokens`), a ``SINK_PAGE`` entry a page of span and none from the pool.
    The ladder is trimmed by the step's token budget, not by ``max_seq_len`` or the pool,
    so the captured table holds that row, as main's block-causal manager sizes its
    wrappers for ``max(max_seq_len, bucket.num_tokens)``. A table a stream wide refused
    the capture."""
    from mstar.engine.resources.kv import manager as kv_manager
    from mstar.engine.resources.kv.config import KVStep

    monkeypatch.setattr(kv_manager, "KVTransferManager", lambda *a, **kw: types.SimpleNamespace(
        get_kv_transfer_info=lambda **kw: None, cleanup=lambda: None))
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=64, num_qo_heads=8,
        max_seq_len=max_seq_len, max_num_pages=pool, page_size=page,
    )
    kv = kv_manager.KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=CPU, dtype=torch.bfloat16,
    )
    bucket = BucketKey(graph_walk="prefill", bs=1, num_tokens=tokens)
    kv.build_accelerator_graph_buffers([], max_bs=1, max_seq_len=tokens)
    kv.ingest_capture_row(-1)
    step = KVStep(segments=(Segment(-1, "main", tokens),))
    ctx = StepContext(
        request_ids=(-1,), graph_walk=bucket.graph_walk, slot=0, capture=True,
        slot_lease=SlotLease(slot=0, bucket=bucket), force_prefill=True,
    )
    assert kv.admit(step, ctx).ok
    ctx.plan_results = {"kv": kv.plan(step, ctx)}

    m = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    m.plan(AttentionStep(), ctx)
    plan = m._current_plans["main"]
    assert plan.block_table.shape == (1, tokens // page + -(-128 // page))
    assert set(plan.block_table[0].tolist()) == {SINK_PAGE}
    assert plan.cu_seqlens_q.tolist() == [0, tokens]


def test_a_plan_goes_to_the_device_in_one_stager_copy_a_label(monkeypatch):
    """The paged, cross and ragged managers send each label's image through their
    ``PinnedStager``, which fences the pinned memory a copy in flight reads, as
    ``XPUPagedAttentionManager``'s plans do; a captured image keeps its address."""
    sent = []
    copy = PinnedStager.copy_
    monkeypatch.setattr(PinnedStager, "copy_", lambda self, dst, values, **kw: (
        sent.append((dst.data_ptr(), len(values))), copy(self, dst, values, **kw)))
    m = manager()
    for length in (5, 6):
        m.plan(AttentionStep(), context([view("a", [3], length, 1), view("b", [4], 3, 1)], lease(2, 2)))
    image = m._cg_images[CGSlotKey(bucket=lease(2, 2).bucket, slot=0, label="main")]
    assert [ptr for ptr, _ in sent] == [image.dev.data_ptr()] * 2
    assert m._current_plans["main"].seqused_k.tolist() == [6, 3]

    sent.clear()
    cross = AiterCrossManager("ctx", "kv", "context", CPU, torch.bfloat16, kv_config())
    ctx = context([view("a", [3], 4, 1)])
    ctx_views = [SequenceView(request_id="a", label="context", page_idxs=[10], length=9, to_compute=0)]
    ctx.plan_results["ctx"] = KVPlanOutputs({
        "context": KVPlanOutput(cpu_indptrs=build_paged_indptrs(ctx_views, PAGE), views=ctx_views),
    })
    cross.plan(AttentionStep(causal=False), ctx)
    ragged = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    ragged.plan(AttentionStep(segments=(Segment("a", "img", 3), Segment("a", "txt", 2)), causal=False),
                StepContext(request_ids=["a"], graph_walk="w", slot=0, capture=False))
    assert len(sent) == 3
    assert cross._current_plans["main"].seqused_k.tolist() == [9]
    assert ragged._current_plans["txt"].cu_seqlens_q.tolist() == [0, 2]


def test_a_decode_bucket_refuses_a_row_with_several_queries():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1), view("b", [4], 3, 1)], lease(2, 2)))
    with pytest.raises(RuntimeError, match="more than one query token"):
        m.plan(AttentionStep(), context([view("a", [3], 6, 2), view("b", [4], 3, 0)], lease(2, 2)))


def test_a_packed_bucket_pins_its_token_count():
    m = manager()
    views = [view("a", [3, 4], 30, 30), view("b", [5], 10, 2)]
    m.plan(AttentionStep(), context(views, lease(2, 64)))
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k, plan.num_tokens) == (64, 512, 32)


def test_a_packed_bucket_with_a_token_per_row_replays_a_mixed_step():
    """A packed capture can have as many rows as tokens and then replay a
    combined walk's step, decode rows beside a prompt. The engine marks a
    packed lease (`force_prefill`), so the capture pins the packed variant."""
    m = manager()
    captured = [view(rid, [i + 3], 5, 1) for i, rid in enumerate("abcd")]
    ctx = context(captured, lease(4, 4))
    ctx.force_prefill = True
    m.plan(AttentionStep(), ctx)
    assert m._current_plans["main"].max_seqlen_q == 4

    mixed = [view("a", [3], 6, 1), view("p", [7], 3, 3), view("pad0", [], 0, 0), view("pad1", [], 0, 0)]
    ctx = context(mixed, lease(4, 4))
    ctx.force_prefill = True
    m.plan(AttentionStep(), ctx)
    plan = m._current_plans["main"]
    assert plan.cu_seqlens_q.tolist() == [0, 1, 4, 4, 4]
    assert (plan.max_seqlen_q, plan.num_tokens) == (4, 4)
    assert m.select_last_hidden(torch.arange(4.0)[:, None])[:2, 0].tolist() == [0.0, 3.0]


def test_a_split_walk_plans_as_one_launch():
    """AITER runs a combined walk's step in one launch, so the decode/prompt
    split FlashInfer takes for a split walk (`AttentionConfig.splits`) is not
    needed: the mixed bucket stages one plan, like any packed bucket."""
    m = manager()
    views = [view("a", [3], 6, 1), view("b", [4], 9, 1), view("p", [5, 6], 20, 12)]
    mixed = SlotLease(slot=0, bucket=BucketKey(graph_walk="mixed", bs=4, num_tokens=16))
    ctx = context(views + [view("pad", [], 0, 0)], mixed)
    ctx.force_prefill = True
    m.plan(AttentionStep(), ctx)
    plan = m._current_plans["main"]
    assert plan.cu_seqlens_q.tolist() == [0, 1, 2, 14, 14]
    assert (plan.max_seqlen_q, plan.num_tokens) == (16, 14)


def test_a_row_with_nothing_to_attend_points_at_the_sink():
    m = manager()
    # a packed bucket's padding row, with no tokens and no pages
    views = [view("a", [3], 7, 7), view("pad", [], 0, 0)]
    m.plan(AttentionStep(), context(views, lease(2, 16)))
    plan = m._current_plans["main"]
    assert plan.seqused_k.tolist() == [7, 1]
    assert plan.block_table[1, :PAD_COLS].tolist() == [SINK_PAGE] * PAD_COLS


def test_non_causal_single_query_rows_stay_on_unified_attention():
    m = manager()
    m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 1)]))
    assert m._current_plans["main"].cu_seqlens_q.tolist() == [0, 1]


def test_non_causal_rows_of_several_queries_need_flashinfer(monkeypatch):
    monkeypatch.setattr(
        rocm_attn, "flashinfer_rocm_unavailable_reason", lambda: "ImportError: no flashinfer.rocm",
    )
    m = manager()
    with pytest.raises(RuntimeError, match="AMD's FlashInfer build"):
        m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 5)]))


def test_preplan_is_staged_on_its_own_slot_and_promoted():
    m = manager()
    live = [view("a", [3], 5, 1)]
    m.plan(AttentionStep(), context(live, lease(1, 1, slot=0)))
    current = m._current_plans["main"]
    ahead = [view("a", [3], 6, 1)]
    m.plan(AttentionStep(), context(ahead, lease(1, 1, slot=1), preplan=True))
    assert m._current_plans["main"] is current, "a pre-plan leaves the live plan alone"
    assert current.seqused_k.tolist() == [5]
    m.plan(AttentionStep(), context(ahead, lease(1, 1, slot=1)))
    promoted = m._current_plans["main"]
    assert promoted.seqused_k.tolist() == [6]
    assert promoted.block_table.data_ptr() != current.block_table.data_ptr()

    m.plan(AttentionStep(), context(live, lease(1, 1, slot=0), preplan=True))
    m.clear_preplan()
    assert not m._preplanned and m._preplan_plans == {}


def test_per_query_rows_give_every_query_its_requests_pages():
    views = [view("a", [3, 4], 20, 2), view("b", [5], 3, 0), view("c", [6], 9, 1)]
    rows = kernel_rows(build_paged_indptrs(views, PAGE), PAGE)
    expanded = per_query_rows(rows, num_rows=5)
    assert expanded.qo_indptr.tolist() == [0, 1, 2, 3, 4, 5]
    # a's two queries, c's one, two padding rows
    assert expanded.kv_lens.tolist() == [20, 20, 9, 1, 1]
    assert np.diff(expanded.kv_indptr).tolist() == [2, 2, 1, 0, 0]
    assert expanded.kv_indices.tolist() == [3, 4, 3, 4, 6]
    with pytest.raises(RuntimeError, match="do not fit"):
        per_query_rows(rows, num_rows=2)


def test_cross_attention_runs_one_kernel_row_per_query():
    m = AiterCrossManager(
        kv_cache="ctx", query_kv_cache="kv", context_label="context",
        device=CPU, dtype=torch.bfloat16, kv_config=kv_config(),
    )
    query = [view("a", [3], 4, 2), view("b", [4], 1, 1)]
    ctx = context(query)
    ctx_views = [
        SequenceView(request_id="a", label="context", page_idxs=[10, 11], length=20, to_compute=0),
        SequenceView(request_id="b", label="context", page_idxs=[12], length=5, to_compute=0),
    ]
    ctx.plan_results["ctx"] = KVPlanOutputs({
        "context": KVPlanOutput(cpu_indptrs=build_paged_indptrs(ctx_views, PAGE), views=ctx_views),
    })
    m.plan(AttentionStep(causal=False), ctx)
    plan = m._current_plans["main"]
    assert plan.cu_seqlens_q.tolist() == [0, 1, 2, 3]
    assert plan.seqused_k.tolist() == [20, 20, 5]
    assert plan.max_seqlen_q == 1
    assert [row[:n] for row, n in zip(plan.block_table.tolist(), (2, 2, 1), strict=True)] == [[10, 11], [10, 11], [12]]


@pytest.mark.parametrize("takes_backend", [True, False])
def test_unified_attention_runs_the_triton_kernel_on_every_gpu(monkeypatch, takes_backend):
    """AITER 0.1.25 defaults to its Gluon kernel on gfx950, which loads K/V tiles
    unmasked at any page size, so the call pins the Triton kernel the page-tail
    rule describes. An AITER without the ``backend`` argument (no Gluon path) is
    called as before."""
    seen = {}

    if takes_backend:
        def unified_attention(*, q, k, v, out, backend=None, **kwargs):
            seen.update(kwargs, backend=backend)
    else:
        def unified_attention(*, q, k, v, out, **kwargs):
            seen.update(kwargs)

    names = ["aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.attention"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    leaf = types.ModuleType("aiter.ops.triton.attention.unified_attention")
    leaf.unified_attention = unified_attention
    monkeypatch.setitem(sys.modules, leaf.__name__, leaf)
    rocm_attn._unified_attention.cache_clear()
    try:
        t = torch.zeros(1)
        rocm_attn._aiter_unified_attention(t, t, t, t, t, t, t, 1, 1, 0.5)
    finally:
        rocm_attn._unified_attention.cache_clear()
    assert seen["causal"] is True and seen["softmax_scale"] == 0.5
    if takes_backend:
        assert seen["backend"] == "triton"
    else:
        assert "backend" not in seen


def test_a_run_calls_the_kernel_with_its_plan(monkeypatch):
    """``_attend`` is compiler-disabled, so the kernel is a plain call with no op
    registered for a tracer, and it reads the staged plan and the layer's K and V."""
    seen = {}
    monkeypatch.setattr(rocm_attn, "_unified_attention", lambda: lambda **kwargs: seen.update(kwargs))
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1), view("b", [4], 3, 1)], lease(2, 2)))
    layer = torch.randn(POOL, 2, PAGE, 2, 64, dtype=torch.bfloat16)
    q = torch.randn(2, 8, 64)
    out = m.run(q, kv_cache_layer=layer)
    plan = m._current_plans["main"]
    assert seen["cu_seqlens_q"] is plan.cu_seqlens_q and seen["block_table"] is plan.block_table
    assert seen["seqused_k"] is plan.seqused_k and (seen["max_seqlen_q"], seen["max_seqlen_k"]) == (1, 512)
    assert seen["k"].data_ptr() == layer[:, 0].data_ptr() and seen["v"].data_ptr() == layer[:, 1].data_ptr()
    # the kernel runs in the cache's dtype, and the output comes back in q's
    assert seen["q"].dtype == torch.bfloat16 and (out.dtype, out.shape) == (q.dtype, q.shape)


def ragged_config() -> RaggedAttentionConfig:
    return RaggedAttentionConfig(num_qo_heads=4, num_kv_heads=4, head_dim=72, max_segments_per_request=2)


def test_a_captured_ragged_step_pads_to_the_buckets_segments():
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    step = AttentionStep(segments=(Segment("a", "img", 30), Segment("b", "img", 10)), causal=False)
    ctx = StepContext(request_ids=["a", "b"], graph_walk="w", slot=0, capture=False, slot_lease=lease(2, 64))
    m.plan(step, ctx)
    plan = m._current_plans["img"]
    # bs 2 x 2 segments per request, the last two empty
    assert plan.cu_seqlens_q.tolist() == [0, 30, 40, 40, 40]
    assert plan.cu_seqlens_k.tolist() == plan.cu_seqlens_q.tolist()
    assert (plan.max_seqlen_q, plan.num_segments, plan.num_tokens) == (64, 2, 40)
    assert m.num_segments("img") == 2


def test_an_eager_ragged_step_is_exact():
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    step = AttentionStep(segments=(Segment("a", "img", 30), Segment("b", "img", 10)), causal=False)
    m.plan(step, StepContext(request_ids=["a", "b"], graph_walk="w", slot=0, capture=False))
    plan = m._current_plans["img"]
    assert plan.cu_seqlens_q.tolist() == [0, 30, 40]
    assert plan.max_seqlen_q == 30


def test_one_request_brings_several_segments_to_a_captured_step():
    """A segment per image or frame group, one request a step, like Qwen3.5's
    captured vision block loop. A leased plan holds the ``max_segments_per_request``
    the model's lease check reads, so one request with more never gets a lease
    and plans eagerly instead."""
    config = RaggedAttentionConfig(num_qo_heads=4, num_kv_heads=4, head_dim=72, max_segments_per_request=4)
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=config, key="ragged")
    assert m.max_segments_per_request == 4

    def plan(spans, leased=True):
        step = AttentionStep(segments=tuple(Segment("a", "main", n) for n in spans), causal=False)
        m.plan(step, StepContext(
            request_ids=["a"], graph_walk="w", slot=0, capture=False,
            slot_lease=lease(1, 1024) if leased else None,
        ))
        return m._current_plans["main"]

    three = plan([256, 64, 16])
    assert three.cu_seqlens_q.tolist() == [0, 256, 320, 336, 336]
    assert (three.num_segments, three.num_tokens, three.max_seqlen_q) == (3, 336, 1024)
    four = plan([256] * 4)
    assert four.cu_seqlens_q.tolist() == [0, 256, 512, 768, 1024]
    assert four.cu_seqlens_q.data_ptr() == three.cu_seqlens_q.data_ptr(), "a replay reads the captured address"
    with pytest.raises(ValueError, match="5 segments"):
        plan([16] * 5)
    assert plan([16] * 5, leased=False).cu_seqlens_q.tolist() == [0, 16, 32, 48, 64, 80]


def test_ragged_output_stays_in_the_resources_dtype(monkeypatch):
    """Like FlashInfer's: whatever dtype q comes in, the output is the resource's."""
    monkeypatch.setattr(rocm_ragged, "_varlen", lambda: lambda q, *args, **kwargs: q.clone())
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    m.plan(AttentionStep(segments=(Segment("a", "img", 3),), causal=False),
           StepContext(request_ids=["a"], graph_walk="w", slot=0, capture=False))
    q = torch.randn(3, 4, 72)
    out = m.run(q, q, q, "img")
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, q.to(torch.bfloat16))


def test_a_captured_ragged_run_keeps_every_layers_output(monkeypatch):
    """The kernel allocates each call's output (no shared buffer, no copy out of
    it), so a layer's result survives the next layer's call under one plan."""
    calls = []

    def fake_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        calls.append(kwargs)
        return q * 2

    monkeypatch.setattr(rocm_ragged, "_varlen", lambda: fake_varlen)
    monkeypatch.setattr(rocm_ragged, "zero_unplanned_rows", _zero_rows_from_total)
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    step = AttentionStep(segments=(Segment("a", "img", 30),), causal=False)
    m.plan(step, StepContext(request_ids=["a"], graph_walk="w", slot=0, capture=False, slot_lease=lease(1, 64)))
    q1, q2 = torch.randn(64, 4, 72, dtype=torch.bfloat16), torch.randn(64, 4, 72, dtype=torch.bfloat16)
    first = m.run(q1, q1, q1, "img")
    second = m.run(q2, q2, q2, "img")
    assert torch.equal(first[:30], q1[:30] * 2) and torch.equal(second[:30], q2[:30] * 2)
    assert first.data_ptr() != second.data_ptr()
    assert all("out" not in kw for kw in calls), "the manager hands the kernel no output buffer"
    assert calls[0]["causal"] is False and calls[0]["softmax_scale"] == 72 ** -0.5


def _zero_rows_from_total(out, qo_indptr):
    """`zero_unplanned_rows` in torch: the Triton one needs a GPU. It zeroes by flat
    offset, so it takes a contiguous output only, as this one does."""
    assert out.is_contiguous(), "the tail is zeroed by flat offset"
    out[int(qo_indptr[-1]):] = 0
    return out


@pytest.mark.parametrize("leased", [True, False])
def test_a_captured_ragged_runs_rows_past_its_plan_read_back_zero(monkeypatch, leased):
    """Under capture the kernel writes only the planned rows, so the rest would hold
    what the graph pool had (an earlier replay's, maybe NaN), which a token-bucketed
    model reads as the next layer's K/V. The manager zeroes them from the plan's
    total on the device, as main's dense wrapper does; an eager step has no tail."""
    monkeypatch.setattr(rocm_ragged, "_varlen", lambda: lambda q, *args, **kwargs: torch.full_like(q, float("nan")))
    zeroed = []

    def record(out, qo_indptr):
        zeroed.append(qo_indptr.tolist())
        return _zero_rows_from_total(out, qo_indptr)

    monkeypatch.setattr(rocm_ragged, "zero_unplanned_rows", record)
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    step = AttentionStep(segments=(Segment("a", "img", 30), Segment("b", "img", 10)), causal=False)
    m.plan(step, StepContext(
        request_ids=["a", "b"], graph_walk="w", slot=0, capture=False,
        slot_lease=lease(2, 64) if leased else None,
    ))
    rows = 64 if leased else 40
    q = torch.randn(rows, 4, 72, dtype=torch.bfloat16)
    out = m.run(q, q, q, "img")
    if leased:
        # the padding segments carry the planned total, which the zeroing reads
        assert zeroed == [[0, 30, 40, 40, 40]]
        assert not out[40:].any() and out[:40].isnan().all()
    else:
        assert zeroed == []


def test_a_captured_ragged_run_at_a_head_dim_aiter_pads_zeroes_a_contiguous_output(monkeypatch):
    """AITER's varlen pads a head dim that isn't a multiple of 8 and returns a slice of
    its padded output, which the flat zeroing can't take; a captured step copies it whole
    first, and keeps the kernel's values."""

    def padding_varlen(q, k, v, *args, **kwargs):
        # as `aiter.flash_attn_varlen_func`: up to a multiple of 8, then sliced back
        d = q.shape[-1]
        padded = torch.nn.functional.pad(q * 2, [0, -d % 8])
        return padded[..., :d]

    monkeypatch.setattr(rocm_ragged, "_varlen", lambda: padding_varlen)
    monkeypatch.setattr(rocm_ragged, "zero_unplanned_rows", _zero_rows_from_total)
    config = RaggedAttentionConfig(num_qo_heads=4, num_kv_heads=4, head_dim=36, max_segments_per_request=2)
    m = AiterRaggedManager(device=CPU, dtype=torch.bfloat16, config=config, key="ragged")
    step = AttentionStep(segments=(Segment("a", "img", 30),), causal=False)
    m.plan(step, StepContext(request_ids=["a"], graph_walk="w", slot=0, capture=False, slot_lease=lease(1, 64)))
    q = torch.randn(64, 4, 36, dtype=torch.bfloat16)
    out = m.run(q, q, q, "img")
    assert out.shape == q.shape and out.is_contiguous()
    assert torch.equal(out[:30], q[:30] * 2) and not out[30:].any()


def test_ragged_cross_pairs_plan_their_own_key_layout():
    m = AiterRaggedCrossManager(device=CPU, dtype=torch.bfloat16, config=ragged_config(), key="ragged")
    step = RaggedCrossAttentionStep(
        segments=(Segment("a", "vid", 8), Segment("a", "txt", 3), Segment("b", "vid", 4), Segment("b", "txt", 5)),
        pairs=(("vid", "txt"),),
    )
    m.plan(step, StepContext(request_ids=["a", "b"], graph_walk="w", slot=0, capture=False))
    plan = m._current_plans[cross_label("vid", "txt")]
    assert plan.cu_seqlens_q.tolist() == [0, 8, 12]
    assert plan.cu_seqlens_k.tolist() == [0, 3, 8]
    assert (plan.max_seqlen_q, plan.max_seqlen_k, plan.causal) == (8, 5, False)


def _long_context(views, page_size=128, lease=None, force_prefill=False) -> StepContext:
    ctx = StepContext(
        request_ids=[v.request_id for v in views],
        graph_walk="w",
        slot=0,
        capture=False,
        slot_lease=lease,
        force_prefill=force_prefill,
    )
    ctx.plan_results = {"kv": KVPlanOutputs(
        {"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page_size), views=views)},
    )}
    return ctx


def test_captured_decode_pin_defaults_off_and_explicit_pin_scopes_to_decode_only():
    page = 128
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=4, head_dim=128, num_qo_heads=8,
        max_seq_len=32768, max_num_pages=512, page_size=page,
    )
    decode_views = [view("a", [3, 4], 200, 1), view("b", [5], 40, 1)]

    # Default is None (opt-in off): captured decode stages full max_seq_len (32768), preserving main bits.
    default_mgr = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    default_mgr.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    plan = default_mgr._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 32768)

    # Explicit opt-in pin=4096 caps captured decode buckets only.
    m = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, decode_max_seqlen_k_pin=4096)
    m.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 4096)

    # Captured packed bucket (multi-query) stages the full max_seq_len (32768).
    packed_views = [view("a", [3, 4], 200, 30), view("b", [5], 40, 2)]
    m.plan(AttentionStep(), _long_context(packed_views, page_size=page, lease=lease(2, 64)))
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (64, 32768)

    # Captured packed bucket with one token per row (force_prefill) also stages 32768.
    m.plan(
        AttentionStep(),
        _long_context(decode_views, page_size=page, lease=lease(2, 2, slot=1), force_prefill=True),
    )
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (2, 32768)

    # Captured verify bucket (multi-token span > 1) stages static max_q=6 and 32768.
    verify_views = [view("a", [3, 4], 200, 3), view("b", [5], 40, 3)]
    m.plan(AttentionStep(verify=True), _long_context(verify_views, page_size=page, lease=lease(2, 6)))
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (6, 32768)

    # Eager step stages the batch maximum (7000), ignoring both the pin and max_seq_len.
    pages_7000 = list(range(10, 10 + -(-7000 // page)))
    eager_views = [view("a", [3, 4], 200, 1), view("b", pages_7000, 7000, 1)]
    m.plan(AttentionStep(), _long_context(eager_views, page_size=page, lease=None))
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 7000)


def test_singleton_packed_prefill_bucket_is_never_pinned():
    """A packed (1 row, 1 token) prefill bucket has max_q == 1 because num_tokens == 1,
    but force_prefill=True marks it as packed prefill so decode_max_seqlen_k_pin must not apply."""
    page = 128
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=4, head_dim=128, num_qo_heads=8,
        max_seq_len=32768, max_num_pages=512, page_size=page,
    )
    m = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, decode_max_seqlen_k_pin=4096)
    singleton = [view("a", [3, 4], 200, 1)]
    m.plan(
        AttentionStep(),
        _long_context(singleton, page_size=page, lease=lease(1, 1), force_prefill=True),
    )
    plan = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 32768)
    # max_q cannot distinguish singleton packed prefill from pinned decode.
    with pytest.raises(RuntimeError, match="captured as"):
        m.plan(AttentionStep(), _long_context(singleton, page_size=page, lease=lease(1, 1)))


def test_decode_max_seqlen_k_pin_is_configurable_and_validated(monkeypatch):
    from mstar import platforms
    from mstar.engine.resources.base import EngineResourceInfo, build_resource
    from mstar.engine.resources.kv.config import KVSpec
    from mstar.platforms import RocmPlatform

    page = 128
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=4, head_dim=128, num_qo_heads=8,
        max_seq_len=32768, max_num_pages=512, page_size=page,
    )
    decode_views = [view("a", [3, 4], 200, 1), view("b", [5], 40, 1)]

    custom = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, decode_max_seqlen_k_pin=4096)
    custom.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    assert custom._current_plans["main"].max_seqlen_k == 4096

    disabled = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, decode_max_seqlen_k_pin=None)
    disabled.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    assert disabled._current_plans["main"].max_seqlen_k == 32768

    spec = AttentionSpec("attn", {"LLM"}, AttentionConfig(kv_cache="kv"))
    assert spec.config.decode_max_seqlen_k_pin is None
    spec.apply_yaml_overrides(backend="aiter")
    assert spec.config.decode_max_seqlen_k_pin is None

    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    info = EngineResourceInfo(
        device=CPU, compute_dtype=torch.bfloat16,
        dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)},
    )
    built_default = build_resource(spec, info)
    assert isinstance(built_default, AiterPagedAttentionManager)
    built_default.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    assert built_default._current_plans["main"].max_seqlen_k == 32768

    spec.apply_yaml_overrides(decode_max_seqlen_k_pin=4096)
    assert spec.config.decode_max_seqlen_k_pin == 4096
    built_pinned = build_resource(spec, info)
    built_pinned.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    assert built_pinned._current_plans["main"].max_seqlen_k == 4096

    spec.apply_yaml_overrides(decode_max_seqlen_k_pin=None)
    assert spec.config.decode_max_seqlen_k_pin is None
    built_disabled = build_resource(spec, info)
    built_disabled.plan(AttentionStep(), _long_context(decode_views, page_size=page, lease=lease(2, 2)))
    assert built_disabled._current_plans["main"].max_seqlen_k == 32768

    for bad in (512, 256, 0, -1, True, "4096"):
        with pytest.raises(ValueError, match="decode_max_seqlen_k_pin"):
            AttentionConfig(kv_cache="kv", decode_max_seqlen_k_pin=bad)
        with pytest.raises(ValueError, match="decode_max_seqlen_k_pin"):
            spec.apply_yaml_overrides(decode_max_seqlen_k_pin=bad)
        with pytest.raises(ValueError, match="decode_max_seqlen_k_pin"):
            AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, decode_max_seqlen_k_pin=bad)
