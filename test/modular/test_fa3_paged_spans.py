"""FA3's paged verify kernel reads only each row's own keys, at every verify span it may run
(`FA3_VERIFY_MAX_SPAN`), up to the widest GQA group it may run at that span (`FA3_VERIFY_MAX_ROWS`),
at every head dim it builds (`FA3_HEAD_DIMS`) and at the pool's page sizes.

Every slot a row doesn't own holds NaN: the sink page (a padding row's, and the page table past a
row's pages) and the slots past each row's length in its last page. So a kernel that loads one key
too many, even one it then masks to zero probability, returns NaN (0 x NaN), and a padding row that
leaks into a real one fails too. Real rows must be finite and match a dense fp32 reference: eager,
and replayed twice from one capture, first at the captured layout (every row the whole span, a
padding row on the sink), then at another one (other pages and lengths, rows of 1 to span queries,
an empty padding row), so a graph that kept its first plan's tables fails. Over 128-token pages the
causal kernel did read past at span x group above 128 (head dim 128) and above 192 (head dim 64),
which is what the row cap keeps it from.

The cases are parametrized from the caps, so raising one runs its new cases here. They need CUDA
and FA3's paged kernel (Hopper), which no CI job has: run this file on an H100 or H200
(``pytest test/modular/test_fa3_paged_spans.py``) whenever a cap, the wrapper or the
``flash_attn_3`` pin changes. The CPU case pins the caps CI sees, so a raise can't land without
someone rereading this.
"""
from __future__ import annotations

import pytest
import torch

from mstar.engine.resources.attn.config import FA3_VERIFY_MAX_ROWS, FA3_VERIFY_MAX_SPAN
from mstar.engine.resources.attn.fa3_paged import FA3_HEAD_DIMS, FA3PagedWrapper, fa3_paged_unavailable_reason
from mstar.engine.resources.kv.plan import SequenceView, build_paged_indptrs

KV_HEADS = 2
SINK = 0
# the default page and the smaller ones a deployment may pick
PAGES = [16, 32, 128]
# stored lengths no multiple of 16, 32 or 128, short and past several pages: the captured layout's, then the next's
LENGTHS = [37, 300, 5, 1021, 127, 129]
LATER = [700, 3, 130, 64, 1000, 45]


def test_the_caps_are_the_ones_checked_on_hopper():
    """Raising a cap is safe only once this file's kernel cases pass at the new value on a Hopper GPU, which CI can't
    run. Rerun them there, then update these."""
    assert (FA3_VERIFY_MAX_SPAN, FA3_VERIFY_MAX_ROWS) == (8, 128)


def _groups(span):
    """GQA group sizes at ``span``: Qwen3-8B's 4, and the widest the row cap allows."""
    return sorted({min(4, FA3_VERIFY_MAX_ROWS // span), FA3_VERIFY_MAX_ROWS // span})


CASES = [(span, group) for span in range(1, FA3_VERIFY_MAX_SPAN + 1) for group in _groups(span)]


def _layout(cache, lengths, spans, page, seed):
    """Random keys and values in ``cache`` and each row's pages at random (none the sink), with NaN in the sink page
    and past each row's length in its last page; the rows' views."""
    gen = torch.Generator().manual_seed(seed)
    cache.copy_(torch.randn(cache.shape, generator=gen))
    cache[SINK] = float("nan")
    perm = (torch.randperm(cache.shape[0] - 1, generator=gen) + 1).tolist()
    views, at = [], 0
    for i, (n, s) in enumerate(zip(lengths, spans, strict=True)):
        count = -(-(n + s) // page)
        views.append(SequenceView(request_id=i, label="main", page_idxs=perm[at: at + count], length=n + s,
                                  to_compute=s))
        at += count
        if (n + s) % page:
            cache[views[-1].page_idxs[-1], :, (n + s) % page:] = float("nan")
    return views


def _dense(q, views, cache):
    """Each row's block of queries over its own keys, bottom-right causal, in fp32."""
    out, at = [], 0
    dim = q.shape[-1]
    for view in views:
        n_k, span = view.length, view.to_compute
        k = cache[view.page_idxs, 0].reshape(-1, KV_HEADS, dim)[:n_k].float()
        v = cache[view.page_idxs, 1].reshape(-1, KV_HEADS, dim)[:n_k].float()
        qi = q[at: at + span].float()
        group = qi.shape[1] // KV_HEADS
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        scores = torch.einsum("qhd,khd->hqk", qi, k) / dim ** 0.5
        allowed = torch.arange(n_k)[None, :] <= (n_k - span + torch.arange(span))[:, None]
        scores = scores.masked_fill(~allowed.to(scores.device), float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        at += span
    return torch.cat(out)


def _check(got, want, what):
    assert torch.isfinite(got).all(), f"{what}: a real row read a slot it doesn't own"
    torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=2e-2, msg=lambda m: f"{what}: {m}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dim", sorted(FA3_HEAD_DIMS))
@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("span, group", CASES, ids=[f"span{s}-gqa{g}" for s, g in CASES])
def test_a_verify_row_reads_only_its_own_keys(page, span, group, dim):
    reason = fa3_paged_unavailable_reason(torch.device("cuda"), dim, torch.bfloat16)
    if reason is not None:
        pytest.skip(reason)
    torch.manual_seed(0)
    pages = 1 + max(sum(-(-(n + span) // page) for n in lengths) for lengths in (LENGTHS, LATER))
    cache = torch.empty(pages, 2, page, KV_HEADS, dim, device="cuda", dtype=torch.bfloat16)
    heads = KV_HEADS * group
    common = dict(page_size=page, table_width=4096 // page, device=torch.device("cuda"), span=span)

    views = _layout(cache, LENGTHS, [span] * len(LENGTHS), page, seed=1)
    q = torch.randn(len(views) * span, heads, dim, device="cuda", dtype=torch.bfloat16)
    want = _dense(q, views, cache)
    eager = FA3PagedWrapper(**common)
    eager.plan(dtype=torch.bfloat16, **build_paged_indptrs(views, page).to_kwargs_dict())
    _check(eager.run(q, cache), want, f"eager, page {page}")

    # captured with a padding row on the sink (as a batched replay pads), replayed at the step's rows
    pad = SequenceView(request_id=-1, label="main", page_idxs=[SINK] * -(-span // page), length=span, to_compute=span)
    bs = len(views) + 1
    captured = FA3PagedWrapper(**common, batch_size=bs, accelerator_graph=True)
    q_static = torch.zeros(bs * span, heads, dim, device="cuda", dtype=torch.bfloat16)
    captured.plan(dtype=torch.bfloat16, **build_paged_indptrs(views + [pad], page).to_kwargs_dict())
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        captured.run(q_static, cache)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = captured.run(q_static, cache)
    q_static[: q.shape[0]] = q
    graph.replay()
    torch.cuda.synchronize()
    _check(out[: q.shape[0]], want, f"replayed, page {page}")

    # the same graph at another layout: other pages and lengths, rows of 1 to span queries, an empty padding row
    spans = [1 + i % span for i in range(len(LATER))]
    views = _layout(cache, LATER, spans, page, seed=2)
    empty = SequenceView(request_id=-1, label="main", page_idxs=[], length=0, to_compute=0)
    q = torch.randn(sum(spans), heads, dim, device="cuda", dtype=torch.bfloat16)
    want = _dense(q, views, cache)
    eager.plan(dtype=torch.bfloat16, **build_paged_indptrs(views, page).to_kwargs_dict())
    _check(eager.run(q, cache), want, f"eager, rows of 1 to {span}, page {page}")
    captured.plan(dtype=torch.bfloat16, **build_paged_indptrs(views + [empty], page).to_kwargs_dict())
    q_static[: q.shape[0]] = q
    graph.replay()
    torch.cuda.synchronize()
    _check(out[: q.shape[0]], want, f"replayed at another layout, page {page}")
