"""The AITER MLA manager against a torch reference on an AMD GPU.

Drives ``AiterMLAManager`` as the engine does (KV plan, ``plan``, then ``run``), eager and
captured, over a ``KVLayout.MLA`` cache of 128-token pages: GLM-5.x's shapes (latent 512,
a 64-wide rope part, 8 query heads a rank at TP8) and a smaller one. The reference is fp32
softmax attention per request over its own latents, causal from the row's end.

    pytest test/rocm/test_aiter_mla.py
"""

import random

import pytest
import torch

from mstar.engine.resources.attn.aiter_mla import AiterMLAManager, aiter_mla_unavailable_reason
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or aiter_mla_unavailable_reason() is not None,
    reason="AITER's MLA kernels run on AMD GPUs",
)

DEV = torch.device("cuda")
PAGE = 128
NUM_PAGES = 96
ATOL, RTOL = 2e-2, 2e-2
# (rank, rope, heads): GLM-5.x at TP8, and a narrow one
SHAPES = [(512, 64, 8), (128, 16, 16)]
MIXES = {
    "prefill": [(0, 37), (0, 300), (0, 129)],
    "extend": [(250, 17), (128, 128), (1000, 5)],
    "decode": [(c, 1) for c in (0, 31, 32, 127, 128, 129, 500, 2047)],
    "mtp": [(c, 4) for c in (0, 100, 128, 1500)],
}


def cdiv(a, b):
    return -(-a // b)


def make_layer(rank, rope, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(NUM_PAGES, PAGE, rank + rope, generator=g, device=DEV, dtype=torch.bfloat16)


def views_for(mix):
    """Each request's pages (never the sink), length and queries."""
    free = list(range(1, NUM_PAGES))
    random.Random(1).shuffle(free)
    views = []
    for i, (ctx, new) in enumerate(mix):
        n = ctx + new
        pages = [free.pop() for _ in range(cdiv(n, PAGE))]
        views.append(SequenceView(request_id=str(i), label="main", page_idxs=pages, length=n, to_compute=new))
    return views


def context(views, lease=None, *, force_prefill=False):
    ctx = StepContext(request_ids=[v.request_id for v in views], graph_walk="w", slot=0, capture=False,
                      is_preplan=False, slot_lease=lease, force_prefill=force_prefill)
    ctx.plan_results = {"kv": KVPlanOutputs(
        {"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, PAGE), views=views)})}
    return ctx


def reference(q_nope, q_pe, layer, views, rank, scale):
    out, start = [], 0
    for v in views:
        keys = layer[torch.tensor(v.page_idxs, device=DEV)].reshape(-1, layer.shape[-1])[: v.length].float()
        n = v.to_compute
        q = torch.cat((q_nope[start:start + n], q_pe[start:start + n]), dim=-1).float()
        s = torch.einsum("qhd,kd->hqk", q, keys) * scale
        allowed = torch.arange(v.length, device=DEV)[None, :] <= (
            torch.arange(n, device=DEV)[:, None] + (v.length - n))
        p = torch.softmax(s.masked_fill(~allowed[None], float("-inf")), dim=-1)
        out.append(torch.einsum("hqk,kd->qhd", p, keys[:, :rank]))
        start += n
    return torch.cat(out)


def manager(rank, rope, heads):
    config = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=rank + rope, num_qo_heads=heads, max_seq_len=4096,
        max_num_pages=NUM_PAGES, page_size=PAGE, layout=KVLayout.MLA, kv_lora_rank=rank,
        qk_rope_head_dim=rope,
    )
    return AiterMLAManager("kv", DEV, torch.bfloat16, config, sm_scale=(rank // 2) ** -0.5)


@pytest.mark.parametrize("rank, rope, heads", SHAPES)
@pytest.mark.parametrize("mix", list(MIXES))
def test_eager_steps_match_the_reference(rank, rope, heads, mix):
    m = manager(rank, rope, heads)
    layer = make_layer(rank, rope)
    views = views_for(MIXES[mix])
    m.plan(AttentionStep(), context(views))
    tokens = sum(v.to_compute for v in views)
    q_nope = torch.randn(tokens, heads, rank, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.randn(tokens, heads, rope, device=DEV, dtype=torch.bfloat16)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    torch.testing.assert_close(out.float(), reference(q_nope, q_pe, layer, views, rank, m._scale),
                               atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("rank, rope, heads", SHAPES)
@pytest.mark.parametrize("packed", [False, True], ids=["decode", "packed_prefill"])
def test_a_captured_bucket_replays_new_rows(rank, rope, heads, packed):
    """A packed capture looks like an eight-query verify step but replays uneven, shorter spans."""
    m = manager(rank, rope, heads)
    layer = make_layer(rank, rope)
    if packed:
        span = 8
        # Same physical pages across replays, different visible lengths and query offsets.
        mixes = ([(2, 13), (123, 3), (160, 5), (501, 1)], [(3, 1), (100, 15), (188, 3), (400, 6)])
    else:
        span = 1
        mixes = ([(5, 1), (300, 1), (2000, 1), (127, 1)], [(0, 1), (128, 1), (129, 1), (4000, 1)])
    bs = 4
    tokens = span * bs
    bucket = SlotLease(slot=0, bucket=BucketKey(graph_walk="w", bs=bs, num_tokens=tokens))
    pad = [SequenceView(request_id=f"p{i}", label="main", page_idxs=[SINK_PAGE], length=span, to_compute=span)
           for i in range(bs)]
    m.plan(AttentionStep(), context(pad, bucket, force_prefill=packed))
    assert m._current_plans["main"].decode is not packed
    q_nope = torch.zeros(tokens, heads, rank, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.zeros(tokens, heads, rope, device=DEV, dtype=torch.bfloat16)
    m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)  # warm the kernels outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    for mix in mixes:
        views = views_for(mix)
        m.plan(AttentionStep(), context(views, bucket, force_prefill=packed))
        q_nope.copy_(torch.randn_like(q_nope))
        q_pe.copy_(torch.randn_like(q_pe))
        graph.replay()
        expected = reference(q_nope, q_pe, layer, views, rank, m._scale)
        torch.testing.assert_close(out[:len(expected)].float(), expected, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("mix", ["decode", "extend"])
def test_a_non_finite_sink_page_never_reaches_a_real_row(mix):
    """Capture's dummy rows write the sink page, which may hold non-finite latents; a real
    row's tiles stay on its own pages, its pad column included."""
    rank, rope, heads = 512, 64, 8
    m = manager(rank, rope, heads)
    layer = make_layer(rank, rope)
    layer[SINK_PAGE] = float("nan")
    views = views_for(MIXES[mix])
    m.plan(AttentionStep(), context(views))
    tokens = sum(v.to_compute for v in views)
    q_nope = torch.randn(tokens, heads, rank, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.randn(tokens, heads, rope, device=DEV, dtype=torch.bfloat16)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), reference(q_nope, q_pe, layer, views, rank, m._scale),
                               atol=ATOL, rtol=RTOL)


def test_a_zero_rope_slot_leaves_nope_attention_as_is():
    """A NoPE model (GLM-5.3-Flash) on ROCm keeps a zero 16-wide rope slot and a zero rope
    query: the scores are the latent's alone."""
    rank, rope, heads = 512, 16, 8
    m = manager(rank, rope, heads)
    layer = make_layer(rank, rope)
    layer[..., rank:] = 0
    views = views_for(MIXES["extend"])
    m.plan(AttentionStep(), context(views))
    tokens = sum(v.to_compute for v in views)
    q_nope = torch.randn(tokens, heads, rank, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.zeros(tokens, heads, rope, device=DEV, dtype=torch.bfloat16)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    nope = reference(q_nope, q_pe[..., :0], layer[..., :rank].contiguous(), views, rank, m._scale)
    torch.testing.assert_close(out.float(), nope, atol=ATOL, rtol=RTOL)
