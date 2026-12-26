"""Each layout of a paged pool of keys and values (`KVLayout`) through every op that addresses its pages: the token
write, the key and value views a kernel reads (`kv_planes`), whole-page and slot copies, and the chunks a transfer
moves. Keys and values are written apart (keys positive, values negative, every element its own value), and an
oracle lays each page out from the layout's definition alone, so a swap or a wrong stride shows. Under NHD the views
are byte for byte the ``[:, 0]`` and ``[:, 1]`` every kernel took before `kv_planes`. The offload round trip is
`test_kv_offload.test_offload_reload_round_trip`'s."""

import pytest
import torch

from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, derive_kv_groups
from mstar.engine.resources.kv.cache import KVCache, kv_planes
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.format import PlainKV

LAYOUTS = (KVLayout.NHD, KVLayout.INTERLEAVED)
DEVICES = ("cpu", *(("cuda",) if torch.cuda.is_available() else ()))
SLOTS, HEADS, DIM = 4, 2, 8


def _page(layout: KVLayout, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A page as ``layout`` defines it, from its keys and values, each [slots, heads, dim]."""
    return torch.stack([k, v]) if layout is KVLayout.NHD else torch.stack([k, v], dim=-2)


def _filled(layout: KVLayout, grouped: bool, device: str):
    """A pool of three layers (under ``grouped`` layer 0 keeping every token in 4-slot pages, layers 1 and 2 a window
    in 2-slot ones) whose layers' keys and values `write_tokens` wrote to three pages of their group, and per layer
    those pages and the keys and values each holds, [pages, slots, heads, dim]."""
    cfg = PagedKVConfig(num_layers=3, num_kv_heads=HEADS, head_dim=DIM, max_seq_len=64, max_num_pages=8,
                        page_size=SLOTS, layout=layout)
    if grouped:
        cfg.keep_window(4, (1, 2))
    cache = KVCache(cfg, torch.device(device), format=PlainKV(torch.float32))
    written = {}
    for pages, group in zip(([1, 3, 5], [2, 4, 6])[:len(cfg.groups)], cfg.groups, strict=True):
        page = group.page_size
        tokens = len(pages) * page
        page_idx = torch.tensor(pages, device=device).repeat_interleave(page)
        slot_idx = torch.arange(page, device=device).repeat(len(pages))
        for layer in group.layers:
            k = torch.arange(tokens * HEADS * DIM, dtype=torch.float32, device=device).view(tokens, HEADS, DIM)
            k += 1 + 1000 * layer
            cache.write_tokens(layer, k, -k, page_idx, slot_idx)
            written[layer] = pages, k.view(len(pages), page, HEADS, DIM), -k.view(len(pages), page, HEADS, DIM)
    return cfg, cache, written


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_token_write_lands_where_the_layout_puts_it_and_the_views_read_it(layout, grouped, device):
    cfg, cache, written = _filled(layout, grouped, device)
    for group in cfg.groups:
        for i, p in enumerate(written[group.layers[0]][0]):
            want = [_page(layout, written[layer][1][i], written[layer][2][i]) for layer in group.layers]
            if grouped:  # a page holds one page of each of the group's layers in turn
                assert torch.equal(cache.tensor[0, p].flatten(), torch.cat([page.flatten() for page in want]))
            else:
                assert all(torch.equal(cache.tensor[layer, p], page) for layer, page in zip(group.layers, want,
                                                                                           strict=True))
    for layer, (pages, k, v) in written.items():
        view = cache.layer_view(layer)
        k_pages, v_pages = kv_planes(view, layout)
        assert torch.equal(k_pages[pages], k) and torch.equal(v_pages[pages], v)
        if layout is KVLayout.NHD:
            for plane, old in zip((k_pages, v_pages), (view[:, 0], view[:, 1]), strict=True):
                assert (plane.data_ptr(), plane.shape, plane.stride()) == (old.data_ptr(), old.shape, old.stride())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_page_and_slot_copies_move_keys_and_values_alike(layout, grouped, device):
    _, cache, written = _filled(layout, grouped, device)
    # page 1 holds the first group's first written page, page 2 the second group's, if any
    moved = {1: 7, 2: 0}
    cache.copy_pages(list(moved), list(moved.values()))
    for layer, (pages, k, v) in written.items():
        k_pages, v_pages = kv_planes(cache.layer_view(layer), layout)
        assert torch.equal(k_pages[moved[pages[0]]], k[0]) and torch.equal(v_pages[moved[pages[0]]], v[0])
    if grouped:
        return  # a slot copy addresses a layer's page by token, which a page of two groups doesn't have
    cache.copy_slots(3, 7, 3)
    for layer, (_, k, v) in written.items():
        k_pages, v_pages = kv_planes(cache.layer_view(layer), layout)
        # tokens [0, 3) of page 3 (the second written), the rest page 1's still
        assert torch.equal(k_pages[7], torch.cat([k[1, :3], k[0, 3:]]))
        assert torch.equal(v_pages[7], torch.cat([v[1, :3], v[0, 3:]]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_transfers_chunks_hold_a_token_ranges_keys_and_values(layout, device):
    """`chunk_ptrs` (a transfer's byte ranges), `chunk_view` and `layer_rows` of tokens [1, 3) and of a whole page."""
    _, cache, written = _filled(layout, False, device)
    flat = cache.tensor.view(-1)
    for start, end in ((1, 3), (0, SLOTS)):
        rows = cache.layer_rows(0, 3, 3, start, end)
        for layer, (_, k, v) in written.items():
            # page 3 is the second written
            ks, vs = k[1, start:end], v[1, start:end]
            chunks = [ks, vs] if layout is KVLayout.NHD else [_page(layout, ks, vs)]
            ptrs, nbytes = cache.chunk_ptrs(layer, 3, start, end)
            got = [flat[(ptr - cache.data_ptr()) // 4:][: nbytes // 4] for ptr in ptrs]
            assert [t.tolist() for t in got] == [t.flatten().tolist() for t in chunks]
            assert torch.equal(cache.chunk_view(layer, 3, start, end).flatten(), torch.cat(got))
            if layout is KVLayout.NHD and (start, end) == (0, SLOTS):
                chunks = [_page(layout, ks, vs)]  # a whole page is one row
            assert len(rows) == len(chunks)
            assert all(torch.equal(row[layer], chunk) for row, chunk in zip(rows, chunks, strict=True))


def _derive(
    full_bias: bool, window_bias: bool, page_size: int | None = None, layout: KVLayout = KVLayout.NHD,
) -> tuple[PagedKVConfig, list[str]]:
    """Inkling 2's pool (8 full and 40 window layers of 8 KV heads of 128), its full and its window attention each
    with a distance bias and sinks (the rel_bias backend) or without (FlashInfer)."""
    cfg = PagedKVConfig(num_layers=48, num_kv_heads=8, head_dim=128, max_seq_len=1 << 20, page_size=page_size,
                        layout=layout)
    window = tuple(i for i in range(48) if i % 6 != 5)

    def attn(key: str, bias: bool, **config) -> AttentionSpec:
        heads = dict(position_bias=1024, sinks=True) if bias else {}
        return AttentionSpec(resource_key=key, nodes={"LLM"}, config=AttentionConfig("kv", **config, **heads))

    specs = {"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg), "full": attn("full", full_bias),
             "window": attn("window", window_bias, sliding_window=1024, layers=window)}
    return cfg, derive_kv_groups("kv", cfg, specs)


def test_a_pool_the_rel_bias_backend_reads_interleaves_its_keys_and_values():
    """A pool the rel_bias backend reads takes `KVLayout.INTERLEAVED`, in pages vLLM's decode kernel loads whole:
    Inkling 2's 640/128-token pages where another pool's are 320/64. A declared page_size whose pages straddle the
    kernel's 128-key block is refused, as is a pool another backend reads too, or one declared interleaved that only
    other backends read. A block-causal attention, which runs on FlashInfer alone, takes no bias or sinks."""
    from mstar.engine.resources.attn.config import BlockCausalAttentionSpec

    cfg, problems = _derive(True, True)
    assert not problems and cfg.layout is KVLayout.INTERLEAVED
    assert [group.page_size for group in cfg.groups] == [640, 128]
    cfg, problems = _derive(False, False)
    assert not problems and cfg.layout is KVLayout.NHD
    assert [group.page_size for group in cfg.groups] == [320, 64]
    _, problems = _derive(True, True, page_size=320)
    assert any("320/64-token pages" in p and "128 keys at a time" in p for p in problems), problems
    for bias, layout in ((False, KVLayout.INTERLEAVED), (True, KVLayout.NHD)):
        _, problems = _derive(bias, False, layout=layout)
        assert any("interleave keys and values" in p and "'window'" in p for p in problems), problems
    with pytest.raises(ValueError, match="takes no position_bias or sinks"):
        BlockCausalAttentionSpec(resource_key="block", nodes={"LLM"}, config=AttentionConfig("kv", sinks=True),
                                 block_size=4)
