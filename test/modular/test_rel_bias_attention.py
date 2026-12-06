"""The relative-bias paged attention kernel against its fp32 torch reference."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")


def _paged_case(
    q_lens, kv_lens, *, page, q_heads=24, kv_heads=8, head_dim=128, extent=None, sinks=True, seed=0,
):
    """A pool layer viewed as a window group's is: keys and values interleaved per page, so each
    is a strided view; each row's pages shuffled across the pool."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention_reference  # noqa: F401

    g = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    rows = len(q_lens)
    pages_per_row = [-(-n // page) for n in kv_lens]
    total = sum(pages_per_row) + 3
    pool = torch.randn(total, 2, page, kv_heads, head_dim, device=dev, dtype=dt, generator=g)
    perm = torch.randperm(total - 1, device=dev, generator=g) + 1  # page 0 stays the sink page
    width = max(pages_per_row) + 2
    table = torch.zeros(rows, width, dtype=torch.int32, device=dev)
    at = 0
    for r, n in enumerate(pages_per_row):
        table[r, :n] = perm[at:at + n].int()
        at += n
    cu = torch.zeros(rows + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.tensor(q_lens, device=dev).cumsum(0)
    tokens = int(cu[-1])
    q = torch.randn(tokens, q_heads, head_dim, device=dev, dtype=dt, generator=g)
    bias = None
    if extent is not None:
        bias = torch.randn(tokens, q_heads, extent, device=dev, dtype=dt, generator=g)
    sink = torch.randn(tokens, q_heads, device=dev, dtype=dt, generator=g) if sinks else None
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    return dict(q=q, k_cache=pool[:, 0], v_cache=pool[:, 1], block_table=table, cu_seqlens_q=cu,
                seqused_k=seqused, bias=bias, sinks=sink)


@pytest.mark.parametrize("page", [16, 80])
@pytest.mark.parametrize("window,extent", [(0, 64), (0, None), (37, 37), (100, 100)])
@pytest.mark.parametrize("sinks", [True, False])
def test_mixed_rows_match_reference(page, window, extent, sinks):
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    # a prefill, a chunk after a stored context, two decode rows, and a row longer than the window
    case = _paged_case([33, 70, 1, 1, 150], [33, 201, 1, 300, 150], page=page, extent=extent, sinks=sinks)
    scale = 128 ** -0.5
    got = rel_paged_attention(**case, scale=scale, window=window)
    want = rel_paged_attention_reference(**case, scale=scale, window=window)
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("page", [16, 80])
def test_decode_tiling_matches_reference(page):
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    case = _paged_case([1] * 6, [1, 17, 80, 81, 500, 1200], page=page, extent=128)
    scale = 128 ** -0.5
    want = rel_paged_attention_reference(**case, scale=scale, window=0)
    for single in (True, False):
        got = rel_paged_attention(**case, scale=scale, window=0, single_query_rows=single)
        torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


def test_padding_tokens_are_not_written():
    """A captured bucket's q is longer than the rows name; the kernel leaves the rest alone."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention

    case = _paged_case([5, 3], [40, 3], page=16, extent=32)
    pad = 8
    q = torch.cat([case["q"], torch.randn(pad, *case["q"].shape[1:], device="cuda", dtype=case["q"].dtype)])
    case.update(q=q, bias=torch.cat([case["bias"], case["bias"][:pad]]), sinks=torch.cat([case["sinks"],
                case["sinks"][:pad]]))
    out = torch.full_like(q, 7.0)
    rel_paged_attention(**case, scale=0.1, window=0, out=out)
    assert torch.all(out[-pad:] == 7.0)
    assert not torch.any(out[:-pad] == 7.0)


def test_bias_reaches_only_its_extent():
    """A bias of extent E changes nothing at distances E and beyond: with a huge bias at the last
    entry, a query sees what an unbiased run past E plus that one key's weight gives."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    case = _paged_case([1], [50], page=16, extent=10, sinks=False)
    case["bias"].zero_()
    base = rel_paged_attention(**case, scale=0.1)
    torch.testing.assert_close(base, rel_paged_attention(**{**case, "bias": None}, scale=0.1))
    case["bias"][..., 9] = 500.0  # times the 0.1 scale: the key at distance 9 takes all the weight
    got = rel_paged_attention(**case, scale=0.1)
    want = rel_paged_attention_reference(**case, scale=0.1)
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)
    k9 = case["v_cache"][case["block_table"][0, 40 // 16].long(), 40 % 16].float()
    torch.testing.assert_close(got[0].float(), k9.repeat_interleave(3, dim=0), atol=2e-2, rtol=2e-2)


def _manager_case(*, window: int | None, page: int = 16, extent: int = 24):
    """A two-layer pool, layer 0 keeping every token and layer 1 a window, as `keep_window` groups
    it, and the attention of the group a read's layers are in."""
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
    from mstar.engine.resources.kv.config import PagedKVConfig

    cfg = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 6
    cfg.keep_window(window or 32, (1,))
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cuda"), dtype=torch.bfloat16, kv_config=cfg,
        distance_bias=extent, sinks=True, sliding_window=window, layers=(1,) if window else None,
    )
    return cfg, manager


def _plan_outputs(rows, page, group):
    """``rows``: (pages, stored, span) per request; the plan of group ``group`` holds them, the
    other group's an empty stand-in."""
    from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs

    views = [SequenceView(f"r{i}", "main", pages, stored + span, span) for i, (pages, stored, span) in enumerate(rows)]
    out = KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page), views=views)
    other = KVPlanOutput(cpu_indptrs=build_paged_indptrs([], page), views=[])
    return KVPlanOutputs({"main": out if group == 0 else other}, later_groups=({"main": out if group else other},))


@pytest.mark.parametrize("window", [None, 32])
@pytest.mark.parametrize("captured", [False, True])
def test_manager_plans_a_group_and_attends_its_pages(window, captured):
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention_reference
    from mstar.engine.resources.step import BucketKey

    page = 16
    cfg, manager = _manager_case(window=window, page=page)
    group_page = cfg.groups[1 if window else 0].page_size
    g = torch.Generator(device="cuda").manual_seed(1)
    layer = torch.randn(64, 2, group_page, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    # a prefill, a chunk after stored context, and a decode row, each on scattered pages
    rows = [([5, 9, 2], 0, 40), ([7, 3, 11, 4, 12], 50, 20), ([20, 21, 22, 23, 24, 25], 90, 1)]
    rows = [(pages[:-(-(stored + span) // group_page)], stored, span) for pages, stored, span in rows]
    tokens = sum(span for _, _, span in rows)
    lease = None
    if captured:
        lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="prefill", bs=3, num_tokens=64))
    ctx = StepContext(request_ids=(0, 1, 2), graph_walk="prefill", slot=0, capture=False,
                      plan_results={"kv": _plan_outputs(rows, group_page, 1 if window else 0)}, slot_lease=lease)
    manager.plan(AttentionStep(causal=True), ctx)
    q_tokens = 64 if captured else tokens
    q = torch.randn(q_tokens, 6, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    bias = torch.randn(q_tokens, 6, 24, device="cuda", dtype=torch.bfloat16, generator=g)
    sinks = torch.randn(q_tokens, 6, device="cuda", dtype=torch.bfloat16, generator=g)
    got = manager.run(q, kv_cache_layer=layer, distance_bias=bias, sinks=sinks)

    width = max(len(p) for p, _, _ in rows)
    table = torch.zeros(len(rows), width, dtype=torch.int32, device="cuda")
    for r, (pages, _, _) in enumerate(rows):
        table[r, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
    cu = torch.tensor([0, 40, 60, 61], dtype=torch.int32, device="cuda")
    lens = torch.tensor([s + n for _, s, n in rows], dtype=torch.int32, device="cuda")
    want = rel_paged_attention_reference(
        q[:tokens], layer[:, 0], layer[:, 1], table, cu, lens, scale=64 ** -0.5, window=window or 0,
        bias=bias[:tokens], sinks=sinks[:tokens],
    )
    torch.testing.assert_close(got[:tokens].float(), want.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(manager.qo_indptr_buf("main")[:4], cu)


def test_manager_refuses_a_read_that_passes_what_it_did_not_declare():
    from mstar.engine.resources import AttentionStep, StepContext

    cfg, manager = _manager_case(window=None)
    rows = [([5, 9], 0, 20)]
    ctx = StepContext(request_ids=(0,), graph_walk="prefill", slot=0, capture=False,
                      plan_results={"kv": _plan_outputs(rows, 16, 0)})
    manager.plan(AttentionStep(causal=True), ctx)
    q = torch.zeros(20, 6, 64, device="cuda", dtype=torch.bfloat16)
    layer = torch.zeros(64, 2, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="passes none"):
        manager.run(q, kv_cache_layer=layer, sinks=torch.zeros(20, 6, device="cuda"))
    with pytest.raises(ValueError, match="sinks=True"):
        manager.run(q, kv_cache_layer=layer, distance_bias=torch.zeros(20, 6, 24, device="cuda"))
    with pytest.raises(ValueError, match="of 8 distances"):
        manager.run(q, kv_cache_layer=layer, distance_bias=torch.zeros(20, 6, 8, device="cuda"),
                    sinks=torch.zeros(20, 6, device="cuda"))
