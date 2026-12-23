"""glm5_next DSA's CUDA paths against its torch ones (dsa/paged.py) at the real indexer and latent dims:
the pool-key and score kernels, flashinfer's top-k + slot transform, and a captured decode
against the same rows eager."""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.attn.workspace import WorkspacePool
from mstar.engine.resources.dsa import paged as dsa
from mstar.engine.resources.dsa import sparse_mla
from mstar.engine.resources.dsa.config import IndexRow

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NH, D, KP, TOPK, PAGE, W, HEADS = 32, 128, 4, 2048, 128, 512, 8
ROW = IndexRow(D, KP)
DEV = "cuda"


def _store(lens, seed=0, pages_total=None):
    """A bf16 index plane with random k/gate rows for requests of ``lens`` tokens on shuffled
    pages, pool keys written by the torch path. Returns (plane, page lists)."""
    g = torch.Generator().manual_seed(seed)
    need = [-(-n // PAGE) for n in lens]
    total = pages_total or sum(need) + 3
    perm = torch.randperm(total, generator=g).tolist()
    tables, at = [], 0
    for n in need:
        tables.append(perm[at:at + n])
        at += n
    plane = torch.zeros(total, PAGE, ROW.width, dtype=torch.bfloat16)
    ape = torch.randn(KP, D, generator=g)
    for table, n in zip(tables, lens, strict=True):
        for t in range(n):  # the key and its gate
            plane[table[t // PAGE], t % PAGE, :ROW.pool_key] = torch.randn(ROW.pool_key, generator=g).bfloat16()
    return plane, tables, ape


def _ctx(tables, row_req, positions, device, max_pools=None, graph=False, spans=None):
    """Rows of ``row_req`` at ``positions``, each its own span unless ``spans`` says otherwise."""
    flat, starts = [], []
    for t in tables:
        starts.append(len(flat))
        flat.extend(t)
    spans = spans or [(r, 1, q) for r, q in enumerate(row_req)]
    return dsa.DSAContext(
        pos=torch.tensor(positions, dtype=torch.int32, device=device),
        row_req=torch.tensor(row_req, dtype=torch.int32, device=device),
        pages=torch.tensor(flat, dtype=torch.int32, device=device),
        page_start=torch.tensor(starts, dtype=torch.int32, device=device),
        host=None if graph else dsa.DSAHost(list(positions), spans, starts),
        max_pools=max_pools or (max(positions) + 1) // KP, page_size=PAGE, topk=TOPK, kpool=KP)


def _write_pools(plane, tables, lens, ape, device):
    rows_req = [i for i, n in enumerate(lens) for _ in range(n)]
    rows_pos = [p for n in lens for p in range(n)]
    ctx = _ctx(tables, rows_req, rows_pos, device)
    view = plane.to(device)
    if device == "cpu":
        dsa._pool_keys_torch(view, ctx, ape, ROW)
    else:
        from mstar.engine.resources.dsa.kernels import pool_keys

        pool_keys(view, ctx.pages, ctx.page_start, ctx.row_req, ctx.pos, ape.to(device), ROW)
    return view


def test_pool_keys_kernel_matches_torch():
    lens = [1000, 4096 + 3, 517]
    plane, tables, ape = _store(lens)
    ref = _write_pools(plane.clone(), tables, lens, ape, "cpu")
    got = _write_pools(plane.clone(), tables, lens, ape, DEV).cpu()
    keys = slice(ROW.pool_key, ROW.pool_key + D)
    a, b = ref[..., keys].float(), got[..., keys].float()
    # exp/divide rounding and the 4-term sum's order may move a bf16 value by an ulp or two
    assert ((a - b).abs() <= a.abs() * 2 ** -6 + 2 ** -10).all()
    assert (a == b).float().mean() > 0.999


@pytest.mark.parametrize("lens", [[9000, 2049, 100, 40000], [131072]])
def test_decode_selection_matches_torch(lens):
    plane, tables, ape = _store(lens, seed=1)
    view = _write_pools(plane, tables, lens, ape, DEV)
    torch.manual_seed(2)
    positions = [n - 1 for n in lens]
    q = torch.randn(len(lens), NH, D, device=DEV).bfloat16()
    w = torch.randn(len(lens), NH, device=DEV)
    ctx = _ctx(tables, list(range(len(lens))), positions, DEV)
    scores = dsa._decode_scores(q, w, view, ctx, ctx.pos, ctx.row_req, ctx.max_pools)
    ref = dsa._scores_torch(q, w, view, ctx, ctx.row_req.long(), ctx.pos, ctx.max_pools)
    for r, p in enumerate(positions):
        n = (p + 1) // KP
        assert torch.allclose(scores[r, :n], ref[r, :n], rtol=1e-4, atol=1e-3)
    got = dsa.select(q, w, view, ctx)
    cpu_ctx = _ctx(tables, list(range(len(lens))), positions, "cpu")
    want = dsa.select(q.cpu(), w.cpu(), view.cpu(), cpu_ctx)
    for r, n in enumerate(dsa.attn_lens(positions, TOPK, KP)):
        g, h = set(got[r, :n].tolist()), set(want[r, :n].tolist())
        assert len(g) == n and len(g & h) >= n - 2 * KP  # a near-tie may swap one pool


def test_prefill_selection_matches_torch():
    lens = [20000]
    plane, tables, ape = _store(lens, seed=3)
    view = _write_pools(plane, tables, lens, ape, DEV)
    torch.manual_seed(4)
    positions = list(range(19000, 20000))
    q = torch.randn(len(positions), NH, D, device=DEV).bfloat16()
    w = torch.randn(len(positions), NH, device=DEV)
    one_span = [(0, len(positions), 0)]
    ctx = _ctx(tables, [0] * len(positions), positions, DEV, spans=one_span)
    got = dsa.select(q, w, view, ctx)
    cpu_ctx = _ctx(tables, [0] * len(positions), positions, "cpu", spans=one_span)
    want = dsa.select(q.cpu(), w.cpu(), view.cpu(), cpu_ctx)
    same = 0
    for r, n in enumerate(dsa.attn_lens(positions, TOPK, KP)):
        g, h = set(got[r, :n].tolist()), set(want[r, :n].tolist())
        assert len(g) == n and len(g & h) >= n - 2 * KP
        same += g == h
    assert same >= 0.95 * len(positions)


def _variants(fn, launches) -> list[int]:
    """How many kernels ``fn`` holds after each of ``launches``, run from an empty in-memory
    kernel cache (Triton's disk cache still spares the compiles), so that a variant an earlier
    test compiled can't hide a second one. The cache it had is put back afterwards."""
    caches = getattr(fn, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton keeps no per-device kernel cache")
    saved = dict(caches)
    caches.clear()
    try:
        held = []
        for launch in launches:
            launch()
            held.append(sum(len(c[0]) for c in caches.values()))
        return held
    finally:
        caches.clear()
        caches.update(saved)


def _staged(ctx) -> tuple[torch.Tensor, ...]:
    """``ctx``'s positions, rows' requests, requests' first page entries and page list as views of
    one int32 buffer, laid out as DSAManager stages a step's, so that each view's 16-byte alignment
    follows the step's row and request counts."""
    parts = (ctx.pos, ctx.row_req, ctx.page_start, ctx.pages)
    return torch.cat(parts).split([p.numel() for p in parts])


def test_prefill_scores_compile_once_whatever_the_counts():
    """One long prompt's chunks take many row and pool counts, their split count follows them, the
    request's pages start anywhere in the step's page list, the page list anywhere in the staged
    buffer, and a chunk's positions are a slice of the step's at any row. Triton would key a
    compile on each integer being 1, a multiple of 16 or neither, and on each pointer's alignment;
    none may compile the kernel again mid-request."""
    from mstar.engine.resources.dsa.kernels import _prefill_scores_kernel, prefill_scores

    lens = [64000]
    plane, tables, ape = _store(lens, seed=9)
    view = _write_pools(plane, tables, lens, ape, DEV)
    table = torch.tensor(tables[0], dtype=torch.int32, device=DEV)

    def launch(rows, pools, start, c0, at):
        pages = torch.cat([table.new_zeros(at + start), table])[at:]
        pos = torch.arange(pools * KP - rows - c0, pools * KP, dtype=torch.int32, device=DEV)[c0:]
        q = torch.randn(rows, NH, D, device=DEV).bfloat16()
        w = torch.randn(rows, NH, device=DEV)
        return lambda: prefill_scores(q, w, view, pages, start, pos, pools, KP)

    # (rows, pools, the request's first page entry, the chunk's first row in the step's positions,
    # the page list's first entry in the staged buffer): rows, pools, splits and the page entry each
    # 1, a multiple of 16 and neither somewhere (splits 25, 26, 51, 17, 5 on an H200, then 1 and 16
    # on any GPU); the positions and the page list on and off 16-byte alignment
    cases = [(16, 1600, 0, 0, 0), (17, 1601, 1, 3, 1), (1, 3203, 17, 5, 2), (256, 6400, 16, 1, 3),
             (1023, 16000, 3, 0, 5), (1, 1, 0, 2, 0), (4, 1024, 5, 1, 4)]
    assert _variants(_prefill_scores_kernel, [launch(*c) for c in cases]) == [1] * len(cases)


def test_decode_scores_compile_once_whatever_the_counts():
    """An eager step's decode rows score at the step's most pools, in a split count that follows
    them, from slices of the staged buffer whose alignment follows the step's row count. None may
    compile the kernel again mid-request."""
    from mstar.engine.resources.dsa.kernels import _decode_scores_kernel, decode_scores

    lens = [9000, 2049, 100, 517]
    plane, tables, ape = _store(lens, seed=10)
    view = _write_pools(plane, tables, lens, ape, DEV)

    def launch(positions):
        rows = len(positions)
        ctx = _ctx(tables, list(range(rows)), positions, DEV)
        pos, row_req, page_start, pages = _staged(ctx)
        q = torch.randn(rows, NH, D, device=DEV).bfloat16()
        w = torch.randn(rows, NH, device=DEV)
        return lambda: decode_scores(q, w, view, pages, page_start, row_req, pos, ctx.max_pools, KP)

    # three rows put the rows' requests, the page entries and the page list off 16-byte alignment,
    # four on it; most pools 1, 17, 1000, 2048 and 2250 in 1, 1, 16, 32 and 36 splits
    cases = [[3, 6, 2], [67, 30, 10, 5], [3999, 2047, 99], [8191, 2048, 99, 516], [8999, 2048, 99]]
    assert _variants(_decode_scores_kernel, [launch(p) for p in cases]) == [1] * len(cases)


def test_pool_keys_and_slot_expansion_compile_once_whatever_the_offsets():
    """A step's pool-key writes and its rows' slot expansion read slices of the staged buffer (a
    prompt chunk's rows a slice of those) whose alignment follows the row and request counts. None
    may compile either kernel again mid-request."""
    from mstar.engine.resources.dsa.kernels import _expand_slots_kernel, _pool_keys_kernel, expand_slots, pool_keys

    lens = [1000, 517, 300, 4096]
    plane, tables, ape = _store(lens, seed=11)
    view, ape = plane.to(DEV), ape.to(DEV)

    def launches(positions, r0):
        ctx = _ctx(tables, list(range(len(positions))), positions, DEV)
        pos, row_req, page_start, pages = _staged(ctx)
        pos, row_req = pos[r0:], row_req[r0:]
        first = torch.full((len(positions) - r0, TOPK // KP), -1, dtype=torch.int32, device=DEV)
        return (lambda: pool_keys(view, pages, page_start, row_req, pos, ape, ROW),
                lambda: expand_slots(first, pos, row_req, pages, page_start, KP, PAGE, ctx.width))

    # three rows put the rows' requests, the page entries and the page list off 16-byte alignment,
    # four on it; rows from the second put the positions off it
    cases = [launches([3, 7, 11], 0), launches([999, 516, 299, 4095], 0), launches([999, 516, 299, 4095], 1)]
    assert _variants(_pool_keys_kernel, [keys for keys, _ in cases]) == [1] * len(cases)
    assert _variants(_expand_slots_kernel, [slots for _, slots in cases]) == [1] * len(cases)


def test_expand_slots_kernel_matches_torch():
    torch.manual_seed(8)
    tables = [list(range(i * 80, i * 80 + 80)) for i in range(5)]
    positions = [0, 2, 3, 2050, 9000]
    ctx = _ctx(tables, list(range(5)), positions, DEV)
    k = TOPK // KP
    first = torch.full((5, k), -1, dtype=torch.int32, device=DEV)
    for r, p in enumerate(positions):
        n = min((p + 1) // KP, k)
        pools = torch.randperm((p + 1) // KP)[:n] if n else torch.empty(0, dtype=torch.long)
        first[r, :n] = torch.tensor([tables[r][int(j) * KP // PAGE] * PAGE + int(j) * KP % PAGE
                                     for j in pools], dtype=torch.int32)
    got = dsa.expand_slots(first, ctx)
    want = dsa.expand_slots(first.cpu(), _ctx(tables, list(range(5)), positions, "cpu"))
    assert torch.equal(got.cpu(), want)


def test_captured_decode_matches_eager():
    lens = [3000, 9001, 65536, 800]
    plane, tables, ape = _store(lens, seed=6)
    view = _write_pools(plane, tables, lens, ape, DEV)
    latent = torch.randn(view.shape[0], PAGE, W, device=DEV).bfloat16()
    rows = len(lens)
    window = 1 << 20
    ctx = _ctx(tables, list(range(rows)), [0] * rows, DEV, max_pools=window // KP, graph=True)
    ctx.pages = torch.cat([ctx.pages, ctx.pages.new_zeros(rows * window // PAGE)])
    workspaces = WorkspacePool(torch.device(DEV), size_mb=128, owner="dsa")
    plan = sparse_mla.SparseGraphPlan(rows, ctx.width, workspaces.get("decode", 0))
    eager = sparse_mla.EagerSparsePlans(workspaces)
    ctx.sparse_plan = plan
    q = torch.zeros(rows, NH, D, device=DEV).bfloat16()
    w = torch.zeros(rows, NH, device=DEV)
    q_nope = torch.zeros(rows, HEADS, W, device=DEV).bfloat16()
    q_pe = q_nope.new_zeros(rows, HEADS, 0)

    def step():
        slots = dsa.select(q, w, view, ctx)
        return dsa.sparse_attend(q_nope, q_pe, latent, slots, ctx, 0.0625)

    plan.plan([1] * rows, HEADS, W, 0, 0.0625)
    step()  # warm up the kernels before capture
    torch.cuda.synchronize()
    workspaces.seal()  # as the engine does: the graph holds the workspace's address
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    torch.manual_seed(7)
    for trial in range(2):
        positions = [n - 1 - trial for n in lens]
        ctx.pos.copy_(torch.tensor(positions, dtype=torch.int32))
        q.copy_(torch.randn(rows, NH, D).bfloat16())
        w.copy_(torch.randn(rows, NH))
        q_nope.copy_(torch.randn(rows, HEADS, W).bfloat16())
        plan.plan(dsa.attn_lens(positions, TOPK, KP), HEADS, W, 0, 0.0625)
        graph.replay()
        eager_ctx = _ctx(tables, list(range(rows)), positions, DEV)
        slots = dsa.select(q, w, view, eager_ctx)
        eager_ctx.eager = eager
        want = dsa.sparse_attend(q_nope, q_pe, latent, slots, eager_ctx, 0.0625)
        assert torch.allclose(out.float(), want.float(), atol=1e-2, rtol=1e-2), trial
