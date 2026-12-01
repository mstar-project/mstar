"""The Triton sparse MLA against the fp32 torch path it replaces on the GPU: each row's absorbed attention over its
picked latents of a flat pool layer, dead picks skipped, with and without a sink per head, at Hy4-flash's latent
shape (rank 512, rope 64) and its heads per rank (TP8: 4 and 8; TP1: 32 and 64). The paged form, which addresses
positions through each row's page table itself, must give what the slots form gives for the slots the tables name:
picks past the row's position and before 0 dead, and a window of the row's last positions."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="a Triton kernel")


@pytest.mark.parametrize("heads", [4, 8, 32, 64])
@pytest.mark.parametrize("rows, picks", [(1, 512), (5, 2048), (64, 512), (3, 40)])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_sparse_mla_matches_the_fp32_gather(heads, rows, picks, with_sinks):
    from mstar.engine.resources.dsa.paged import sparse_latent_attention
    from mstar.engine.resources.dsa.sparse_mla import sparse_mla

    torch.manual_seed(0)
    dev, rank, rope, slots_total, scale = torch.device("cuda"), 512, 64, 5000, 256 ** -0.5
    kv = torch.randn(slots_total, rank + rope, device=dev, dtype=torch.bfloat16)
    q_nope = torch.randn(rows, heads, rank, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(rows, heads, rope, device=dev, dtype=torch.bfloat16)
    slots = torch.randint(0, slots_total, (rows, picks), device=dev)
    # a tail of dead picks per row, and one row with none live
    live = torch.arange(picks, device=dev)[None] < torch.randint(1, picks + 1, (rows, 1), device=dev)
    if rows > 2:
        live[2] = False
    slots = torch.where(live, slots, -1)
    sinks = torch.randn(heads, device=dev) * 3 if with_sinks else None
    query = torch.cat([q_nope, q_pe], -1)
    want = sparse_latent_attention(query, kv[slots.clamp_min(0)], live, rank, scale, sinks)
    want = torch.where(live.any(1)[:, None, None], want, 0.0)
    got = sparse_mla(q_nope, q_pe, kv, slots, scale, sinks).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("window", [0, 512])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_the_paged_form_addresses_positions_as_the_tables_say(heads, window, with_sinks):
    from mstar.engine.resources.dsa.sparse_mla import sparse_mla, sparse_mla_paged

    torch.manual_seed(0)
    dev, rank, rope, page, pages_total, scale = torch.device("cuda"), 512, 64, 64, 300, 256 ** -0.5
    kv = torch.randn(pages_total * page, rank + rope, device=dev, dtype=torch.bfloat16)
    # rows of requests at positions short of and past the window, each with its own scattered pages and a first
    # token some slots into its first page; one row at position 0
    positions = torch.tensor([0, 37, 700, 2047, 3000], device=dev)
    rows, width = positions.numel(), 3100 // page + 2
    firsts = torch.tensor([0, 8, 16, 60, 4], device=dev)
    tables = torch.stack([torch.randperm(pages_total, device=dev)[:width] for _ in range(rows)])
    pages, row_table = tables.flatten(), torch.arange(rows, device=dev) * width
    q_nope = torch.randn(rows, heads, rank, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(rows, heads, rope, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(heads, device=dev) * 3 if with_sinks else None
    if window:
        picks = positions[:, None] - window + 1 + torch.arange(window, device=dev)
    else:
        # positions up to past each row's own, -1s among them
        picks = torch.randint(-1, 3100, (rows, 2048), device=dev)
    live = (picks >= 0) & (picks <= positions[:, None])
    at = torch.where(live, picks, 0) + firsts[:, None]
    slots = torch.where(live, tables.gather(1, at // page) * page + at % page, -1)
    want = sparse_mla(q_nope, q_pe, kv, slots, scale, sinks)
    got = sparse_mla_paged(q_nope, q_pe, kv, pages, row_table, firsts, positions, page, scale,
                           picks=None if window else picks.int(), window=window, sinks=sinks)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("with_sinks", [False, True])
@pytest.mark.parametrize("tile_rows", [1, None])
def test_the_tiled_prefill_window_matches_the_split_kernel(heads, with_sinks, tile_rows):
    """A prefill's window reads by tiles of rows (`window_mla_tiles`, at one row a tile and at the GPU's own tile)
    against the per-row split kernel: two requests' rows, one starting mid-request (a cached prefix before it) and one
    from position 0, spans not multiples of the tile, the window crossing pages and a request's first token some
    slots into its first page."""
    from mstar.engine.resources.dsa.sparse_mla import sparse_mla_paged, window_mla_tiles, window_tiles

    torch.manual_seed(1)
    dev, rank, rope, page, pages_total, scale, window = torch.device("cuda"), 512, 64, 64, 300, 256 ** -0.5, 512
    kv = torch.randn(pages_total * page, rank + rope, device=dev, dtype=torch.bfloat16)
    # (first position of the step's rows, rows, first slot): a request continuing at 900, one from 0
    spans = [(900, 203, 8), (0, 701, 0)]
    width = 1200 // page + 2
    pages = torch.cat([torch.randperm(pages_total, device=dev)[:width] for _ in spans])
    row_table, row_first, positions, q_starts, q_lens = [], [], [], [], []
    for r, (p0, n, first) in enumerate(spans):
        q_starts.append(len(positions))
        q_lens.append(n)
        positions.extend(range(p0, p0 + n))
        row_table.extend([r * width] * n)
        row_first.extend([first] * n)
    positions, row_table, row_first = (torch.tensor(x, device=dev) for x in (positions, row_table, row_first))
    rows = positions.numel()
    q_nope = torch.randn(rows, heads, rank, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(rows, heads, rope, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(heads, device=dev) * 3 if with_sinks else None
    want = sparse_mla_paged(q_nope, q_pe, kv, pages, row_table, row_first, positions, page, scale, window=window,
                            sinks=sinks)
    tiles = window_tiles(q_starts, q_lens, dev, rows=tile_rows)
    got = window_mla_tiles(q_nope, q_pe, kv, pages, row_table, row_first, positions, page, scale, window, tiles,
                           sinks=sinks)
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
