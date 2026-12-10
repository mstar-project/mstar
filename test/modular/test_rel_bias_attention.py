"""The relative-bias paged attention kernel against its fp32 torch reference."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")


def _paged_case(
    q_lens, kv_lens, *, page, q_heads=24, kv_heads=8, head_dim=128, bias=None, sinks=True, seed=0,
):
    """A pool layer viewed as a window group's is: keys and values interleaved per page, so each
    is a strided view; each row's pages shuffled across the pool. ``bias``: (rank, distances)."""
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
    bias_query = bias_table = None
    if bias is not None:
        rank, extent = bias
        bias_query = torch.randn(tokens, q_heads, rank, device=dev, dtype=dt, generator=g)
        bias_table = torch.randn(rank, extent, device=dev, dtype=dt, generator=g) / rank ** 0.5
    sink = torch.randn(tokens, q_heads, device=dev, dtype=dt, generator=g) if sinks else None
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    return dict(q=q, k_cache=pool[:, 0], v_cache=pool[:, 1], block_table=table, cu_seqlens_q=cu,
                seqused_k=seqused, bias_query=bias_query, bias_table=bias_table, sinks=sink)


def _windowed(case, window):
    """The case's block table as the kernel takes it under ``window``: each row from the page of its
    first visible key (`window_first_page`)."""
    from mstar.engine.resources.attn.rel_bias_kernels import window_first_page

    if not window:
        return case
    page = case["k_cache"].shape[1]
    full = case["block_table"]
    table = torch.zeros_like(full)
    cu, lens = case["cu_seqlens_q"].tolist(), case["seqused_k"].tolist()
    for r in range(full.shape[0]):
        first = window_first_page(lens[r], cu[r + 1] - cu[r], window, page)
        table[r, :full.shape[1] - first] = full[r, first:]
    return {**case, "block_table": table}


def _check(got, want):
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("page", [16, 80])
@pytest.mark.parametrize("window,bias", [(0, (16, 64)), (0, None), (37, (16, 37)), (100, (8, 100))])
@pytest.mark.parametrize("sinks", [True, False])
def test_mixed_rows_match_reference(page, window, bias, sinks):
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    # a prefill, a chunk after a stored context, two decode rows, and a row longer than the window
    case = _paged_case([33, 70, 1, 1, 150], [33, 201, 1, 300, 150], page=page, bias=bias, sinks=sinks)
    scale = 128 ** -0.5
    got = rel_paged_attention(**_windowed(case, window), scale=scale, window=window)
    _check(got, rel_paged_attention_reference(**case, scale=scale, window=window))


@pytest.mark.parametrize("page", [16, 80])
@pytest.mark.parametrize("window", [0, 300])
@pytest.mark.parametrize("sinks", [True, False])
def test_decode_splits_match_reference(page, window, sinks):
    """A decode step's keys split over 1 to 16 programs a head (and the default split) give the reference's output,
    also for rows shorter than the parts and a row of one key."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    case = _paged_case([1] * 6, [1, 17, 80, 81, 500, 1200], page=page, bias=(16, 128), sinks=sinks)
    scale = 128 ** -0.5
    want = rel_paged_attention_reference(**case, scale=scale, window=window)
    for splits in (None, 1, 2, 4, 16):
        got = rel_paged_attention(**_windowed(case, window), scale=scale, window=window, single_query_rows=True,
                                  splits=splits)
        _check(got, want)
    _check(rel_paged_attention(**_windowed(case, window), scale=scale, window=window), want)


@pytest.mark.parametrize("sms,one_row,eight_rows", [(132, 16, 2), (114, 8, 1), (108, 8, 1)])
def test_decode_splits_fill_one_wave(monkeypatch, sms, one_row, eight_rows):
    """Parts double while a step's programs fit one wave of the GPU's SMs: an H100 SXM (132 SMs) splits one row of
    8 KV heads 16 ways, an H100 PCIe (114) or an A100 (108) 8 ways."""
    from mstar.engine.resources.attn import rel_bias_kernels

    monkeypatch.setattr(rel_bias_kernels, "_sm_count", lambda device: sms)
    device = torch.device("cuda")
    assert rel_bias_kernels.decode_splits(1, 8, device) == one_row
    assert rel_bias_kernels.decode_splits(8, 8, device) == eight_rows
    assert rel_bias_kernels.decode_splits(64, 8, device) == 1
    assert rel_bias_kernels.decode_splits(1, 8, torch.device("cpu")) == 1


@pytest.mark.parametrize("splits", [1, 4])
def test_padding_tokens(splits):
    """A captured bucket's q is longer than the rows name: unsplit, the kernel leaves the rest alone; split, the
    merge writes them as zeros."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention

    case = _paged_case([1, 1], [40, 3], page=16, bias=(16, 32))
    pad = 8
    q = torch.cat([case["q"], torch.randn(pad, *case["q"].shape[1:], device="cuda", dtype=case["q"].dtype)])
    case.update(q=q, bias_query=torch.cat([case["bias_query"], case["bias_query"][:1].expand(pad, -1, -1)]),
                sinks=torch.cat([case["sinks"], case["sinks"][:1].expand(pad, -1)]))
    out = torch.full_like(q, 7.0)
    rel_paged_attention(**case, scale=0.1, single_query_rows=True, splits=splits, out=out)
    assert torch.all(out[-pad:] == (7.0 if splits == 1 else 0.0))
    assert not torch.any(out[:-pad] == 7.0)


def test_bias_adds_after_the_scale_and_reaches_only_its_extent():
    """A bias of E distances changes nothing at distances E and beyond, and adds after the scale: with a bias of 50
    at the last distance, the key there takes all the weight whatever the scale."""
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention, rel_paged_attention_reference

    case = _paged_case([1], [50], page=16, bias=(16, 10), sinks=False)
    case["bias_table"].zero_()
    base = rel_paged_attention(**case, scale=0.1)
    _check(base, rel_paged_attention(**{**case, "bias_query": None, "bias_table": None}, scale=0.1))
    case["bias_query"].zero_()
    case["bias_query"][..., 0] = 1.0
    case["bias_table"][0, 9] = 50.0
    for scale in (0.1, 1e-4):
        got = rel_paged_attention(**case, scale=scale)
        _check(got, rel_paged_attention_reference(**case, scale=scale))
        v9 = case["v_cache"][case["block_table"][0, 40 // 16].long(), 40 % 16].float()
        _check(got[0], v9.repeat_interleave(3, dim=0))


def _manager_case(*, window: int | None, page: int = 16, bias=(4, 24)):
    """A two-layer pool, layer 0 keeping every token and layer 1 a window, as `keep_window` groups
    it, and the attention of the group a read's layers are in."""
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
    from mstar.engine.resources.kv.config import PagedKVConfig

    cfg = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 6
    cfg.keep_window(window or 32, (1,))
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cuda"), dtype=torch.bfloat16, kv_config=cfg,
        position_bias=bias, sinks=True, sliding_window=window, layers=(1,) if window else None,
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
@pytest.mark.parametrize("decode", [False, True])
def test_manager_plans_a_group_and_attends_its_pages(window, captured, decode):
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.attn.rel_bias_kernels import rel_paged_attention_reference
    from mstar.engine.resources.step import BucketKey

    page = 16
    cfg, manager = _manager_case(window=window, page=page)
    group_page = cfg.groups[1 if window else 0].page_size
    g = torch.Generator(device="cuda").manual_seed(1)
    layer = torch.randn(64, 2, group_page, 2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    if decode:
        # three decode rows, past the window and short of it, each on scattered pages, and the padding row a
        # captured bucket's plan holds (one key on the sink page), so the step plans one query a row and splits
        rows = [([5, 9, 2, 30, 31, 33], 80, 1), ([7, 3], 20, 1), ([20, 21, 22, 23, 24, 25, 26, 27], 120, 1),
                ([0], 0, 1)]
    else:
        # a prefill, a chunk after stored context, and a decode row
        rows = [([5, 9, 2], 0, 40), ([7, 3, 11, 4, 12], 50, 20), ([20, 21, 22, 23, 24, 25], 90, 1)]
    rows = [(pages[:-(-(stored + span) // group_page)], stored, span) for pages, stored, span in rows]
    tokens = sum(span for _, _, span in rows)
    lease = None
    if captured:
        bucket = BucketKey(graph_walk="decode", bs=4, num_tokens=4) if decode else \
            BucketKey(graph_walk="prefill", bs=3, num_tokens=64)
        lease = SlotLease(slot=0, bucket=bucket)
    ctx = StepContext(request_ids=tuple(range(len(rows))), graph_walk="decode" if decode else "prefill", slot=0,
                      capture=False,
                      plan_results={"kv": _plan_outputs(rows, group_page, 1 if window else 0)}, slot_lease=lease)
    manager.plan(AttentionStep(causal=True), ctx)
    q_tokens = lease.bucket.num_tokens if captured else tokens
    q = torch.randn(q_tokens, 6, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    bias_query = torch.randn(q_tokens, 6, 4, device="cuda", dtype=torch.bfloat16, generator=g)
    bias_table = torch.randn(4, 24, device="cuda", dtype=torch.bfloat16, generator=g)
    sinks = torch.randn(q_tokens, 6, device="cuda", dtype=torch.bfloat16, generator=g)
    got = manager.run(q, kv_cache_layer=layer, bias_query=bias_query, bias_table=bias_table, sinks=sinks)

    width = max(len(p) for p, _, _ in rows)
    table = torch.zeros(len(rows), width, dtype=torch.int32, device="cuda")
    for r, (pages, _, _) in enumerate(rows):
        table[r, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
    spans = [0] + [span for _, _, span in rows]
    cu = torch.tensor(spans, dtype=torch.int32, device="cuda").cumsum(0).int()
    lens = torch.tensor([s + n for _, s, n in rows], dtype=torch.int32, device="cuda")
    want = rel_paged_attention_reference(
        q[:tokens], layer[:, 0], layer[:, 1], table, cu, lens, scale=64 ** -0.5, window=window or 0,
        bias_query=bias_query[:tokens], bias_table=bias_table, sinks=sinks[:tokens],
    )
    _check(got[:tokens], want)
    torch.testing.assert_close(manager.qo_indptr_buf("main")[:len(rows) + 1], cu)
    if decode and captured:
        assert manager._current_plans["main"][1], "a captured decode bucket plans one query a row"


def test_a_window_layer_stages_window_wide_tables():
    """Under a window of 32 tokens in 16-token pages, a captured decode row's table holds 3 pages, not the
    32 a 512-token row would."""
    _, full = _manager_case(window=None)
    _, windowed = _manager_case(window=32)
    assert full._row_width(4) == 512 // 16
    assert windowed._row_width(4) == -(-(32 - 1 + 4) // windowed._page_size) + 1


def test_manager_refuses_a_read_that_passes_what_it_did_not_declare():
    from mstar.engine.resources import AttentionStep, StepContext

    cfg, manager = _manager_case(window=None)
    rows = [([5, 9], 0, 20)]
    ctx = StepContext(request_ids=(0,), graph_walk="prefill", slot=0, capture=False,
                      plan_results={"kv": _plan_outputs(rows, 16, 0)})
    manager.plan(AttentionStep(causal=True), ctx)
    q = torch.zeros(20, 6, 64, device="cuda", dtype=torch.bfloat16)
    layer = torch.zeros(64, 2, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    query, table = torch.zeros(20, 6, 4, device="cuda"), torch.zeros(4, 24, device="cuda")
    with pytest.raises(ValueError, match="bias_query none"):
        manager.run(q, kv_cache_layer=layer, sinks=torch.zeros(20, 6, device="cuda"))
    with pytest.raises(ValueError, match="sinks=True"):
        manager.run(q, kv_cache_layer=layer, bias_query=query, bias_table=table)
    with pytest.raises(ValueError, match=r"position_bias=\(4, 24\) \(rank, distances\)"):
        manager.run(q, kv_cache_layer=layer, bias_query=query, bias_table=torch.zeros(4, 8, device="cuda"),
                    sinks=torch.zeros(20, 6, device="cuda"))
