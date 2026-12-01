"""The paged DSA resource's Triton decode path against its torch path on the GPU, one resource of each over the same
pages: a decode of requests on scattered pages, some starting mid-page, at positions inside a run, on a run's last
slot and short of the first complete run. The key kernels must store the same keys and pooled keys, bit for bit;
the selection kernel must pick the same positions per row (scores are continuous, so no ties); the attention over
the picks and over each row's window must match the fp32 gather."""

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.dsa.config import DSAStep, PagedDSAConfig
from mstar.engine.resources.dsa.paged import PagedDSAManager
from mstar.engine.resources.kv.plan import SequenceView

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")

PAGE, PAGES, GROUP, TOPK, DIM, HEADS, RANK, ROPE = 64, 96, 4, 128, 128, 16, 512, 64
# (first slot in the first page, position of the decode row): mid-run, a run's last slot, before the first complete
# run, and long rows
ROWS = [(0, 37), (8, 139), (16, 2), (4, 1023), (0, 700), (60, 255)]


def _managers():
    dev = torch.device("cuda")
    config = PagedDSAConfig(kv_cache="kv", topk=TOPK, group=GROUP, num_layers=2, key_dim=DIM, key_dtype="bfloat16")
    made = [PagedDSAManager(config, page_size=PAGE, num_pages=PAGES, max_len=16 * PAGE, device=dev,
                            dtype=torch.bfloat16) for _ in range(2)]
    torch.manual_seed(0)
    keys, pooled = torch.randn_like(made[0].keys), torch.randn_like(made[0].pooled)
    perm = torch.randperm(PAGES).tolist()
    views, at = [], 0
    for i, (first, pos) in enumerate(ROWS):
        n = -(-(first + pos + 1) // PAGE)
        views.append(SequenceView(f"r{i}", "main", perm[at:at + n], length=pos + 1, to_compute=1, start=first))
        at += n
    for dsa in made:
        dsa.keys.copy_(keys)
        dsa.pooled.copy_(pooled)
        dsa.plan(DSAStep(), SimpleNamespace(plan_results={"kv": {"main": SimpleNamespace(views=views)}},
                                            slot_lease=None, is_preplan=False))
    triton_dsa, torch_dsa = made
    torch_dsa._kernels = lambda x: False
    torch_dsa._triton = lambda *args: False
    assert triton_dsa._plans["main"].per_row
    return triton_dsa, torch_dsa


def _pool(run, first):
    """A stand-in for the model's pooling, of the run's keys and its first position."""
    return (run.float().mean(1) + run.float()[:, -1] * 0.5) * (1 + (first[:, None] % 7) / 7)


def test_the_key_kernels_store_what_the_torch_path_stores():
    triton_dsa, torch_dsa = _managers()
    new = torch.randn(len(ROWS), DIM, device="cuda", dtype=torch.bfloat16)
    for dsa in (triton_dsa, torch_dsa):
        dsa.store_keys(1, new, pool=_pool)
    assert torch.equal(triton_dsa.keys, torch_dsa.keys)
    assert torch.equal(triton_dsa.pooled, torch_dsa.pooled)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("one_block", [True, False])
def test_the_selection_kernel_picks_what_the_sort_picks(tied, one_block, monkeypatch):
    from mstar.engine.resources.dsa import paged_triton

    if not one_block:
        # rows longer than a block: the search reads the scores per pass
        monkeypatch.setattr(paged_triton, "_ONE_BLOCK", 64)
    triton_dsa, torch_dsa = _managers()
    if tied:
        # every pooled key one of three, so most runs tie, and the earlier runs must win the ties
        for dsa in (triton_dsa, torch_dsa):
            pooled = dsa.pooled[1].view(-1, DIM)
            pooled.copy_(pooled[torch.arange(pooled.shape[0], device="cuda") % 3])
    q = torch.randn(len(ROWS), HEADS, DIM, device="cuda")
    weights = torch.randn(len(ROWS), HEADS, device="cuda")
    got = triton_dsa.select(1, q, weights)
    # the sort's scores in full fp32, as the kernel's (the process default is TF32)
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        want = torch_dsa.select(1, q, weights)
    finally:
        torch.set_float32_matmul_precision(was)
    assert got.shape == want.shape == (len(ROWS), TOPK) and got.dtype == torch.int32
    for row in range(len(ROWS)):
        assert sorted(got[row].tolist()) == sorted(want[row].tolist()), row
        # the TopK read's layout: the picks first, then -1s
        live = int((got[row] >= 0).sum())
        assert (got[row, :live] >= 0).all() and (got[row, live:] == -1).all(), row


@pytest.mark.parametrize("captured", [False, True])
def test_a_decode_planned_from_the_pool_s_columns_addresses_its_views_pages(captured):
    """A decode planned from the pool plan's columns (`_plan_decode`; under a lease, tables packed at the columns'
    offsets in the bucket's buffer) and from its views: every row's every position up to its own on the same page
    and slot, a bucket's padding row on the sink page included."""
    from mstar.engine.resources.kv.arena import PythonPageArena, plan_columns
    from mstar.engine.resources.kv.plan import SINK_PAGE

    dev = torch.device("cuda")
    config = PagedDSAConfig(kv_cache="kv", topk=TOPK, group=GROUP, num_layers=2, key_dim=DIM, key_dtype="bfloat16")
    by_views, by_columns = (PagedDSAManager(config, page_size=PAGE, num_pages=PAGES, max_len=16 * PAGE, device=dev,
                                            dtype=torch.bfloat16) for _ in range(2))
    arena = PythonPageArena(PAGES)
    # page 0 is the sink's; a column plan's requests start at their first page's slot 0
    perm = (torch.randperm(PAGES - 1, generator=torch.Generator().manual_seed(2)) + 1).tolist()
    positions = [pos for _, pos in ROWS] + [0]
    streams, views, at = [], [], 0
    for i, pos in enumerate(positions[:-1]):
        n = -(-(pos + 1) // PAGE)
        stream = arena.new_stream()
        stream.assign(perm[at:at + n])
        streams.append(stream)
        views.append(SequenceView(f"r{i}", "main", perm[at:at + n], length=pos + 1, to_compute=1, start=0))
        at += n
    sink = arena.new_stream()
    sink.assign([SINK_PAGE])
    streams.append(sink)
    views.append(SequenceView("pad", "main", [SINK_PAGE], length=1, to_compute=1, start=0))
    cols = plan_columns(arena, [s.sid for s in streams], [p + 1 for p in positions], [1] * len(positions), PAGE)
    assert cols.all_have_pages
    lease = SimpleNamespace(bucket=len(positions), slot=0) if captured else None
    for dsa, out in ((by_views, SimpleNamespace(views=views)), (by_columns, SimpleNamespace(views=None, columns=cols))):
        dsa.plan(DSAStep(), SimpleNamespace(plan_results={"kv": {"main": out}}, slot_lease=lease, is_preplan=False))
    want, got = by_views._plans["main"], by_columns._plans["main"]
    assert got.per_row and got.captured == want.captured == captured
    assert (got.needs_selection, got.max_runs) == (want.needs_selection, want.max_runs)
    assert torch.equal(got.row_position, want.row_position)
    if not captured:
        # the logits' rows when the MLA resource skipped the step: a row per request either way
        assert by_columns.last_rows().tolist() == by_views.last_rows().tolist() == list(range(len(positions)))
    rows = torch.arange(len(positions), device=dev)[:, None]
    reach = torch.arange(16 * PAGE, device=dev)[None, :]
    live = (reach <= want.row_position[:, None]).expand(len(positions), -1)
    for a, b in zip(by_columns._page(got, rows, reach), by_views._page(want, rows, reach), strict=True):
        assert torch.equal(a.expand_as(live)[live], b.expand_as(live)[live])


@pytest.mark.parametrize("window", [0, 256])
def test_the_paged_attention_matches_the_gather(window):
    triton_dsa, torch_dsa = _managers()
    torch.manual_seed(1)
    latent = torch.randn(PAGES, PAGE, RANK + ROPE, device="cuda", dtype=torch.bfloat16)
    q_nope = torch.randn(len(ROWS), 32, RANK, device="cuda", dtype=torch.bfloat16)
    q_pe = torch.randn(len(ROWS), 32, ROPE, device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn(32, device="cuda")
    if window:
        got = triton_dsa.attend_window(window, q_nope, q_pe, latent, 0.06, sinks=sinks)
        want = torch_dsa.attend_window(window, q_nope, q_pe, latent, 0.06, sinks=sinks)
    else:
        selection = torch_dsa.select(1, torch.randn(len(ROWS), HEADS, DIM, device="cuda"),
                                     torch.randn(len(ROWS), HEADS, device="cuda"))
        got = triton_dsa.attend(selection, q_nope, q_pe, latent, 0.06, sinks=sinks)
        want = torch_dsa.attend(selection, q_nope, q_pe, latent, 0.06, sinks=sinks)
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


def test_a_prefill_s_window_by_tiles_matches_the_gather():
    """A prefill's window read through the resource (`attend_window` on a plan of spans, whose tiles and last rows
    `_stage` copies with the tables) against the torch gather: a request continuing after 700 cached tokens from 8
    slots into its first page, and one prefilling from position 0, neither a multiple of the tile."""
    dev, window = torch.device("cuda"), 256
    config = PagedDSAConfig(kv_cache="kv", topk=window)
    made = [PagedDSAManager(config, page_size=PAGE, num_pages=PAGES, max_len=32 * PAGE, device=dev,
                            dtype=torch.bfloat16) for _ in range(2)]
    perm = torch.randperm(PAGES, generator=torch.Generator().manual_seed(3)).tolist()
    views = [SequenceView("a", "main", perm[:15], length=903, to_compute=203, start=8),
             SequenceView("b", "main", perm[15:27], length=701, to_compute=701, start=0)]
    for dsa in made:
        dsa.plan(DSAStep(), SimpleNamespace(plan_results={"kv": {"main": SimpleNamespace(views=views)}},
                                            slot_lease=None, is_preplan=False))
    triton_dsa, torch_dsa = made
    torch_dsa._triton = lambda *args: False
    plan = triton_dsa._plans["main"]
    assert not plan.per_row and plan.window_tiles is not None
    assert triton_dsa.last_rows().tolist() == [202, 903]
    torch.manual_seed(4)
    latent = torch.randn(PAGES, PAGE, RANK + ROPE, device=dev, dtype=torch.bfloat16)
    q_nope = torch.randn(904, 32, RANK, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(904, 32, ROPE, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(32, device=dev)
    got = triton_dsa.attend_window(window, q_nope, q_pe, latent, 0.06, sinks=sinks)
    want = torch_dsa.attend_window(window, q_nope, q_pe, latent, 0.06, sinks=sinks)
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
