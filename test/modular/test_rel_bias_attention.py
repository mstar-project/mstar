"""The rel_bias backend on vLLM's kernels (`rel_bias`) against the fp32 torch reference (`rel_bias_reference`)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")


def _check(got, want):
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)


def _manager_case(*, window: int | None, page: int = 16, bias=24, gate=False, **kwargs):
    """A two-layer pool, layer 0 keeping every token and layer 1 a window, as `keep_window` groups
    it, and the attention of the group a read's layers are in."""
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
    from mstar.engine.resources.kv.config import PagedKVConfig

    cfg = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 6
    cfg.keep_window(window or 32, (1,))
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cuda"), dtype=torch.bfloat16, kv_config=cfg,
        position_bias=bias, sinks=True, output_gate=gate, sliding_window=window, layers=(1,) if window else None,
        **kwargs,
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


# Inkling 2's layers in a pool of two full layers and ten window layers
INKLING_FULL, INKLING_WINDOW = (0, 1), tuple(range(2, 12))


def _inkling_pool(units: int, seed: int):
    """Inkling 2's attention pool as `derive_kv_groups` lays it out for the rel_bias backend, at two full layers and
    ten window layers: 8 KV heads of 128 under 24 query heads, each slot and head's key and value side by side
    (`KVLayout.INTERLEAVED`), 640-token pages of the full layers and 128-token pages of the window ones, ``units``
    pages of one arena, so each layer is a page-strided view of it. Its pages hold random keys and values."""
    from mstar.engine.resources.attn.config import REL_BIAS_KEY_BLOCK
    from mstar.engine.resources.kv.cache import KVCache
    from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
    from mstar.engine.resources.kv.format import PlainKV

    cfg = PagedKVConfig(num_layers=12, num_kv_heads=8, head_dim=128, max_seq_len=1 << 16, max_num_pages=1,
                        layout=KVLayout.INTERLEAVED)
    cfg.num_qo_heads = 24
    cfg.keep_window(1024, INKLING_WINDOW, verify_span=8, key_block=REL_BIAS_KEY_BLOCK)
    assert [group.page_size for group in cfg.groups] == [640, 128]
    cfg.max_num_pages = cfg.pages_of(units, round_up=True)
    cache = KVCache(cfg, torch.device("cuda"), format=PlainKV(torch.bfloat16))
    cache.tensor.normal_(0.0, 0.5, generator=torch.Generator(device="cuda").manual_seed(seed))
    return cfg, cache


def _scattered_rows(spans, pages: int, page: int, g) -> list[tuple[list[int], int, int]]:
    """(pages, stored, span) per row of ``spans`` (stored, span): each row's pages distinct and scattered over the
    group's (page 0 is the sink page)."""
    return [((torch.randperm(pages - 1, generator=g, device="cuda")[:-(-(stored + span) // page)] + 1).tolist(),
             stored, span) for stored, span in spans]


def _reference(q, layer, rows, rel, sinks, gate, window):
    """The fp32 reference over ``rows`` (pages, stored, span) of the interleaved ``layer``: each row's whole table
    and key count, the bias sheared for them."""
    from mstar.engine.resources.attn.rel_bias_reference import rel_paged_attention_reference, shear_bias
    from mstar.engine.resources.kv.cache import kv_planes
    from mstar.engine.resources.kv.config import KVLayout

    tokens = sum(span for _, _, span in rows)
    table = torch.zeros(len(rows), max(len(p) for p, _, _ in rows), dtype=torch.int32, device="cuda")
    for r, (row_pages, _, _) in enumerate(rows):
        table[r, :len(row_pages)] = torch.tensor(row_pages, dtype=torch.int32)
    cu = torch.tensor([0] + [span for _, _, span in rows], dtype=torch.int32, device="cuda").cumsum(0).int()
    lens = torch.tensor([stored + span for _, stored, span in rows], dtype=torch.int32, device="cuda")
    return rel_paged_attention_reference(
        q[:tokens], *kv_planes(layer, KVLayout.INTERLEAVED), table, cu, lens, scale=128 ** -0.5, window=window or 0,
        bias_logits=shear_bias(rel[:tokens], cu, lens), sinks=sinks[:tokens],
        gate=None if gate is None else gate[:tokens],
    ), tokens


@pytest.mark.parametrize("backend", ["triton", "fa4"])
@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("mode", ["eager", "replayed", "sinks only"])
@pytest.mark.parametrize("small", [False, True])
def test_prompt_steps_match_the_reference_on_each_prefill_backend(backend, window, mode, small):
    """A prompt step at Inkling 2's geometry (`_inkling_pool`, a bias over 1024 distances, sinks and an output gate) on
    each prefill kernel, which takes the layer's keys and values as strided views, against the fp32 reference. Three
    chunks follow stored context that ends 1022, 1023 and 1024 tokens past a page, so the first key their first query
    sees is one before, at and one past a page boundary, which is where a window row's keys start; with a whole prompt
    of 1025 tokens and a decode row in the same step. ``small``: a mixed step of 13 tokens, which vLLM's plan splits on
    tml-fa4's scheduler (`plan_attention`). ``replayed``: a CUDA graph captured over those rows in a bucket's slot,
    replayed over rows of other query offsets and key counts planned into the same slot; ``sinks only``: the read
    without a gate."""
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.attn.config import PrefillBackend
    from mstar.engine.resources.attn.rel_bias import (
        RelBiasAttentionManager,
        fa4_forward,
        fa4_refusal,
        resolve_prefill_backend,
        triton_refusal,
    )
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.step import BucketKey

    dev, dt, bias = torch.device("cuda"), torch.bfloat16, 1024
    # each kernel where it runs: tml-fa4 on SM100 and SM103, vLLM's Triton kernel on NVIDIA GPUs
    if backend == "fa4":
        refusal = fa4_refusal(dev, 128, dt, bias, window) or fa4_forward()[1]
    else:
        refusal = triton_refusal(dev, 128, dt, bias, 3)
    if refusal:
        pytest.skip(refusal)
    cfg, cache = _inkling_pool(64, seed=2)
    group = 1 if window else 0
    page = cfg.groups[group].page_size
    layer = cache.layer_view(INKLING_WINDOW[0] if window else INKLING_FULL[0])
    fa4 = resolve_prefill_backend(PrefillBackend(backend), "attn", dev, 128, dt, bias, window, 3)
    gated, captured = mode != "sinks only", mode == "replayed"
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=bias, sinks=True, output_gate=gated,
        sliding_window=window, layers=INKLING_WINDOW if window else None, fa4=fa4,
    )
    assert (manager._fa4 is not None) == (backend == "fa4")

    # (stored, span) per row, and the replay's other rows in as many: other query offsets and key counts
    spans = [(128 + 1022, 100), (128 + 1023, 100), (128 + 1024, 100), (0, 1025), (1500, 1)]
    replay_spans = [(128 + 1024, 300), (0, 900), (2000, 64), (100, 50), (128 + 1022, 1)]
    if small:
        spans, replay_spans = [(128 + 1022, 3), (3000, 1), (128, 9)], [(500, 9), (128 + 1023, 2), (2000, 4)]
    g = torch.Generator(device="cuda").manual_seed(2)
    bucket = BucketKey(graph_walk="prefill", bs=len(spans), num_tokens=16 if small else 2048)
    lease = SlotLease(slot=0, bucket=bucket) if captured else None
    q_tokens = bucket.num_tokens if captured else sum(span for _, span in spans)

    def plan(spans):
        """Each row's pages scattered over the layer's, planned into the slot."""
        rows = _scattered_rows(spans, layer.shape[0], page, g)
        ctx = StepContext(request_ids=tuple(range(len(rows))), graph_walk="prefill", slot=0, capture=False,
                          plan_results={"kv": _plan_outputs(rows, page, group)}, slot_lease=lease)
        manager.plan(AttentionStep(causal=True), ctx)
        return rows

    def inputs():
        """The step's q, its bias by distance, sinks and (gated) gate."""
        shapes = [(q_tokens, 24, 128), (q_tokens, 24, 1024), (q_tokens, 24), (q_tokens, 24 * 128)]
        q, rel, sinks, gate = (torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in shapes)
        return q, rel, sinks, gate if gated else None

    def sheared(rel):
        # for the rows the kernel attends: under a window from each row's first page
        return shear_bias(rel, *manager.read_rows("main"), window or 0)

    rows = plan(spans)
    if backend == "fa4" and (window or small or captured):
        # vLLM's plan: no split on a window layer, its scheduler's 128 on a small launch, and on a larger captured one
        # a single split, which every replay can keep
        assert manager._current_plans["main"].splits == (
            (1, True) if window else (128, True) if small else (1, False))
    q, rel, sinks, gate = inputs()
    bias_logits = sheared(rel)
    got = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
    if captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
        rows = plan(replay_spans)
        for static, new in zip((q, rel, sinks, gate), inputs(), strict=True):
            if static is not None:
                static.copy_(new)
        bias_logits.copy_(sheared(rel))
        graph.replay()

    want, tokens = _reference(q, layer, rows, rel, sinks, gate, window)
    _check(got[:tokens], want)


@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("span", [1, 8])
@pytest.mark.parametrize("num_rows", [2, 64])
@pytest.mark.parametrize("captured", [False, True])
def test_decode_and_verify_steps_match_the_reference_on_vllms_kernel(window, span, num_rows, captured):
    """Decode (``span`` 1) and DSpark verify (8) steps at Inkling 2's geometry (`_inkling_pool`) on vLLM's decode and
    verify kernel, which TMA-loads each slot's key and value of a head as one row of the layer's strided pages (on
    SM100 and SM103; its Triton kernel elsewhere), against the fp32 reference. Rows hold contexts short of a key block,
    across page and window boundaries and of many pages, in as many splits as vLLM's plan gives the device
    (`plan_decode_attention`): several, whose parts vLLM's combine merges, or one, which applies the gate and the sink
    itself; a device whose plan gives none runs them as a prompt step. The query is a strided view, its heads 256
    apart.
    ``captured``: a CUDA graph captured over the rows in a bucket's slot, replayed over rows of other key counts
    planned into the same slot."""
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager, _Kernel, decode_refusal
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.attn.rel_bias_vllm import plan_decode_attention
    from mstar.engine.resources.step import BucketKey

    dev, dt = torch.device("cuda"), torch.bfloat16
    if reason := decode_refusal(dev, 128, dt, 1024, window, True, True):
        pytest.skip(reason)
    cfg, cache = _inkling_pool(160, seed=3)
    group = 1 if window else 0
    page = cfg.groups[group].page_size
    layer = cache.layer_view(INKLING_WINDOW[-1] if window else INKLING_FULL[-1])
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=1024, sinks=True, output_gate=True,
        sliding_window=window, layers=INKLING_WINDOW if window else None, verify_span=8, decode=True,
    )
    g = torch.Generator(device="cuda").manual_seed(3)
    # stored contexts: many pages, at a window's end, empty, and short of, at or past a key block, a page or a window
    edges = [19000, 1024, 0, 5, 127, 639, 640, 1023, 1500, 9000]

    def spans(seed):
        lengths = torch.randint(0, 20000, (num_rows,), generator=torch.Generator().manual_seed(seed)).tolist()
        if not seed:
            lengths[:len(edges)] = edges[:num_rows]
        return [(n, span) for n in lengths]

    bucket = BucketKey(graph_walk="decode", bs=num_rows, num_tokens=num_rows * span)
    lease = SlotLease(slot=0, bucket=bucket) if captured else None
    q_tokens = num_rows * span

    def plan(spans):
        rows = _scattered_rows(spans, layer.shape[0], page, g)
        ctx = StepContext(request_ids=tuple(range(num_rows)), graph_walk="decode", slot=0, capture=False,
                          plan_results={"kv": _plan_outputs(rows, page, group)}, slot_lease=lease)
        manager.plan(AttentionStep(causal=True, verify=span > 1), ctx)
        return rows

    def inputs():
        shapes = [(q_tokens, 24, 256), (q_tokens, 24, 1024), (q_tokens, 24), (q_tokens, 24 * 128)]
        q, *rest = (torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in shapes)
        return q[..., :128], *rest

    def sheared(rel):
        return shear_bias(rel, *manager.read_rows("main"), window or 0)

    rows = plan(spans(0))
    planned = manager._current_plans["main"]
    splits = plan_decode_attention(bool(window), num_rows, span, 24, 8, 1024, dev)
    assert (planned.kernel, planned.splits) == ((_Kernel.DECODE, splits) if splits else (_Kernel.TRITON, 1))
    q, rel, sinks, gate = inputs()
    bias_logits = sheared(rel)
    got = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
    if captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
        rows = plan(spans(1))
        for static, new in zip((q, rel, sinks, gate), inputs(), strict=True):
            static.copy_(new)
        bias_logits.copy_(sheared(rel))
        graph.replay()

    want, tokens = _reference(q, layer, rows, rel, sinks, gate, window)
    _check(got[:tokens], want)


@pytest.mark.parametrize("verify", [False, True])
def test_a_decode_step_reads_no_value_past_a_rows_keys(verify):
    """The slots of a row's last key block past its keys keep what their page held before: NaN here, as a page another
    request wrote NaN to would. vLLM's decode kernel zeroes their values before P @ V, where vLLM's own leaves
    0 x NaN in the output (`rel_bias_vllm`). A verify step's rows of two queries run on the same launch, with a
    bucket's padding between them: no queries, no pages, no keys."""
    from mstar.engine.resources import AttentionStep, StepContext
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager, _Kernel, decode_refusal
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.kv.cache import kv_planes
    from mstar.engine.resources.kv.config import KVLayout

    dev, dt = torch.device("cuda"), torch.bfloat16
    if reason := decode_refusal(dev, 128, dt, 1024, None, True, True):
        pytest.skip(reason)
    cfg, cache = _inkling_pool(64, seed=4)
    page = cfg.groups[0].page_size
    layer = cache.layer_view(INKLING_FULL[0])
    # two rows on pages of their own, of 5 and 700 keys, each ending inside a key block
    span = 2 if verify else 1
    rows = [([1], 5 - span, span), ([2, 3], 700 - span, span)]
    if verify:
        rows.insert(1, ([], 0, 0))
    for pages, stored, n in rows:
        if pages:
            kv_planes(layer, KVLayout.INTERLEAVED)[1][pages[-1], (stored + n) % page:] = float("nan")
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=1024, sinks=True, output_gate=True,
        verify_span=span, decode=True,
    )
    manager.plan(AttentionStep(causal=True, verify=verify), StepContext(
        request_ids=tuple(range(len(rows))), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _plan_outputs(rows, page, 0)},
    ))
    assert manager._current_plans["main"].kernel is _Kernel.DECODE
    g = torch.Generator(device="cuda").manual_seed(4)
    tokens = 2 * span
    shapes = [(tokens, 24, 128), (tokens, 24, 1024), (tokens, 24), (tokens, 24 * 128)]
    q, rel, sinks, gate = (torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in shapes)
    got = manager.run(q, kv_cache_layer=layer, bias_logits=shear_bias(rel, *manager.read_rows("main"), 0), sinks=sinks,
                      gate=gate)
    assert got.isfinite().all()
    _check(got, _reference(q, layer, rows, rel, sinks, gate, None)[0])


@pytest.mark.parametrize("span", [1, 8])
def test_two_ctas_per_sm_write_the_same_bits_as_one(span, monkeypatch):
    """A decode (``span`` 1) and a verify (8) launch of 64 rows on a window layer, with one CTA per SM and with two.
    The rows hold up to four windows of keys, the first none before this step, and the slots past the last row's keys
    hold NaN."""
    from mstar.engine.resources import AttentionStep, StepContext
    from mstar.engine.resources.attn import rel_bias_vllm
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.kv.cache import kv_planes
    from mstar.engine.resources.kv.config import KVLayout

    dev, dt = torch.device("cuda"), torch.bfloat16
    if not rel_bias_vllm.use_sm100_kernels(dev):
        pytest.skip("only the SM100 and SM103 kernel runs two CTAs per SM")
    cfg, cache = _inkling_pool(160, seed=5)
    page = cfg.groups[1].page_size
    layer = cache.layer_view(INKLING_WINDOW[0])
    g = torch.Generator(device="cuda").manual_seed(5)
    lengths = [0, *torch.randint(1, 4096, (62,), generator=torch.Generator().manual_seed(5)).tolist(), 1500]
    rows = _scattered_rows([(n, span) for n in lengths], layer.shape[0] - 1, page, g)
    rows[-1][0][-1] = layer.shape[0] - 1  # a page no other row reads
    kv_planes(layer, KVLayout.INTERLEAVED)[1][-1, (1500 + span) % page:] = float("nan")
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=1024, sinks=True, output_gate=True,
        sliding_window=1024, layers=INKLING_WINDOW, verify_span=8, decode=True,
    )
    manager.plan(AttentionStep(causal=True, verify=span > 1), StepContext(
        request_ids=tuple(range(64)), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _plan_outputs(rows, page, 1)},
    ))
    shapes = [(64 * span, 24, 128), (64 * span, 24, 1024), (64 * span, 24), (64 * span, 24 * 128)]
    q, rel, sinks, gate = (torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in shapes)
    bias_logits = shear_bias(rel, *manager.read_rows("main"), 1024)
    out = {}
    for ctas in (1, 2):
        monkeypatch.setattr(rel_bias_vllm, "_ctas_per_sm", lambda *_, ctas=ctas: ctas)
        out[ctas] = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
    assert out[1].isfinite().all()
    assert torch.equal(out[1], out[2]), "two CTAs per SM changed the output"


def test_a_rows_table_runs_on_in_sink_pages_to_its_last_key_block():
    """In 16-token pages a row's table runs on in 7 sink pages past its last, to the end of the 128-key block vLLM's
    decode kernel reads, eager and captured. Under a window of 32 tokens a captured decode row's table holds the 3
    pages the window spans, not the 32 of a 512-token row."""
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.kv.plan import SINK_PAGE
    from mstar.engine.resources.step import BucketKey

    _, full = _manager_case(window=None)
    _, windowed = _manager_case(window=32)
    assert full._row_width(4) == 512 // 16 + 7
    assert windowed._row_width(4) == -(-(32 - 1 + 4) // 16) + 1 + 7
    for lease in (None, SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=1, num_tokens=1))):
        full.plan(AttentionStep(causal=True), StepContext(
            request_ids=(0,), graph_walk="decode", slot=0, capture=False, slot_lease=lease,
            plan_results={"kv": _plan_outputs([([5, 9], 19, 1)], 16, 0)}))
        assert full._current_plans["main"].staged.block_table[0, :9].tolist() == [5, 9] + [SINK_PAGE] * 7


def test_a_decode_step_takes_a_one_head_query_view():
    """A query of one head keeps the head stride of the wider tensor it is a view of, which torch still calls
    contiguous (a dimension of one has no stride to keep): vLLM's decode launch reads no second head of it, so it
    takes the view as it is."""
    from mstar.engine.resources import AttentionStep, StepContext
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager, decode_refusal
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.kv.cache import KVCache
    from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
    from mstar.engine.resources.kv.format import PlainKV

    dev, dt = torch.device("cuda"), torch.bfloat16
    if reason := decode_refusal(dev, 128, dt, 1024, None, True, True):
        pytest.skip(reason)
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=128, max_seq_len=1024, max_num_pages=4, page_size=128,
                        layout=KVLayout.INTERLEAVED)
    cfg.num_qo_heads = 1
    cache = KVCache(cfg, dev, format=PlainKV(dt))
    g = torch.Generator(device="cuda").manual_seed(5)
    cache.tensor.normal_(0.0, 0.5, generator=g)
    layer = cache.layer_view(0)
    rows = [([1, 2], 199, 1)]
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=1024, sinks=True, output_gate=True,
        decode=True,
    )
    manager.plan(AttentionStep(causal=True), StepContext(request_ids=(0,), graph_walk="decode", slot=0, capture=False,
                                                         plan_results={"kv": _plan_outputs(rows, 128, 0)}))
    q = torch.randn(1, 1, 256, device="cuda", dtype=dt, generator=g)[..., :128]
    assert q.contiguous().stride(1) == 256
    rel, sinks, gate = (torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in [(1, 1, 1024), (1, 1), (1, 128)])
    got = manager.run(q, kv_cache_layer=layer, bias_logits=shear_bias(rel, *manager.read_rows("main"), 0), sinks=sinks,
                      gate=gate)
    _check(got, _reference(q, layer, rows, rel, sinks, gate, None)[0])


def test_the_backend_resolves_its_kernels_by_the_pools_dtype():
    """The kernels read the pages in the pool's dtype, not the attention's: an fp32 pool under a bf16 attention runs on
    none of them and is refused at build, where it planned vLLM's bf16 decode kernel over fp32 pages before."""
    from mstar.engine.resources.attn.base import AttentionManager
    from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig

    dev = torch.device("cuda")
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=8, head_dim=128, max_seq_len=4096, max_num_pages=8, page_size=128,
                        layout=KVLayout.INTERLEAVED, dtype=torch.float32)
    cfg.num_qo_heads = 24
    attn = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        "kv", position_bias=1024, sinks=True, output_gate=True, dtype=torch.bfloat16))
    info = EngineResourceInfo(device=dev, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    with pytest.raises(ValueError, match="no kernel of the rel_bias backend runs its prompt steps"):
        AttentionManager.build(attn, info)


def test_a_label_of_empty_rows_plans_no_fa4_launch():
    """A label whose row spans no tokens, which the KV pool plans, plans no tml-fa4 split, where vLLM's plan would
    divide by its zero tokens."""
    from mstar.engine.resources import AttentionStep, StepContext

    _, manager = _manager_case(window=None)
    manager._fa4 = object()  # tml-fa4's forward, which planning never calls
    ctx = StepContext(request_ids=(0,), graph_walk="prefill", slot=0, capture=False,
                      plan_results={"kv": _plan_outputs([([5, 9], 20, 0)], 16, 0)})
    manager.plan(AttentionStep(causal=True), ctx)
    assert manager._current_plans["main"].splits == (1, False)


def test_manager_refuses_a_read_that_passes_what_it_did_not_declare():
    from mstar.engine.resources import AttentionStep, StepContext

    cfg, manager = _manager_case(window=None)
    rows = [([5, 9], 0, 20)]
    ctx = StepContext(request_ids=(0,), graph_walk="prefill", slot=0, capture=False,
                      plan_results={"kv": _plan_outputs(rows, 16, 0)})
    manager.plan(AttentionStep(causal=True), ctx)
    q = torch.zeros(20, 6, 64, device="cuda", dtype=torch.bfloat16)
    layer = torch.zeros(64, 2, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    bias, sinks = torch.zeros(20 + 128, 6, 24 + 256, device="cuda"), torch.zeros(20, 6, device="cuda")
    with pytest.raises(ValueError, match="position_bias=24, and the read passes none"):
        manager.run(q, kv_cache_layer=layer, sinks=sinks)
    with pytest.raises(ValueError, match="sinks=True"):
        manager.run(q, kv_cache_layer=layer, bias_logits=bias)
    with pytest.raises(ValueError, match=r"position_bias=24 distances, and the read passes bias_logits \(148, 6, 24\)"):
        manager.run(q, kv_cache_layer=layer, bias_logits=bias[..., :24], sinks=sinks)
    # rows short of the tokens', which the kernels would read past
    with pytest.raises(ValueError, match=r"passes bias_logits \(1, 6, 280\), not \[20 \+ 128"):
        manager.run(q, kv_cache_layer=layer, bias_logits=bias[:1], sinks=sinks)
    with pytest.raises(ValueError, match="output_gate=False"):
        manager.run(q, kv_cache_layer=layer, bias_logits=bias, sinks=sinks, gate=torch.zeros(20, 384, device="cuda"))
    with pytest.raises(ValueError, match=r"passes sinks \(10, 6\)"):
        manager.run(q, kv_cache_layer=layer, bias_logits=bias, sinks=sinks[:10])
    # a query of more channels than the pages' (the kernels would read past a page), of heads the pool's KV heads don't
    # group (one would go unwritten), or of the pool's shape whose channels aren't contiguous, as the kernels read
    # them, with a bias and sinks of its heads
    wide = torch.zeros(20, 6, 128, device="cuda", dtype=torch.bfloat16)
    for bad in (wide, torch.zeros(20, 7, 64, device="cuda", dtype=torch.bfloat16), wide[..., ::2]):
        heads, channels = bad.shape[1:]
        with pytest.raises(ValueError, match=rf"passes q \(20, {heads}, {channels}\), not \[20, 6, 64\]"):
            manager.run(bad, kv_cache_layer=layer, bias_logits=torch.zeros(20 + 128, heads, 24 + 256, device="cuda"),
                        sinks=torch.zeros(20, heads, device="cuda"))
    # a gate of the right size in the wrong shape, which a view of the output would take
    _, gated = _manager_case(window=None, gate=True)
    gated.plan(AttentionStep(causal=True), ctx)
    with pytest.raises(ValueError, match=r"passes a gate \(10, 768\)"):
        gated.run(q, kv_cache_layer=layer, bias_logits=bias, sinks=sinks, gate=torch.zeros(10, 768, device="cuda"))


def test_full_layer_verify_at_256_rows_stays_on_decode_kernel():
    """At 256 rows on a full layer (work=2048 > 6 * num_sms), verify stays on the single-split decode kernel and
    matches the fp32 reference inside a captured CUDA graph."""
    from mstar.engine.resources import AttentionStep, SlotLease, StepContext
    from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager, _Kernel, decode_refusal
    from mstar.engine.resources.attn.rel_bias_reference import shear_bias
    from mstar.engine.resources.step import BucketKey

    dev, dt = torch.device("cuda"), torch.bfloat16
    if reason := decode_refusal(dev, 128, dt, 1024, None, True, True):
        pytest.skip(reason)
    num_rows, span = 256, 8
    cfg, cache = _inkling_pool(32, seed=7)
    page = cfg.groups[0].page_size
    layer = cache.layer_view(INKLING_FULL[-1])
    manager = RelBiasAttentionManager(
        kv_cache="kv", device=dev, dtype=dt, kv_config=cfg, position_bias=1024, sinks=True, output_gate=True,
        sliding_window=None, layers=None, verify_span=8, decode=True,
    )
    g = torch.Generator(device="cuda").manual_seed(7)
    q_tokens = num_rows * span
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=num_rows, num_tokens=q_tokens))

    def plan(seed):
        lengths = torch.randint(0, 1200, (num_rows,), generator=torch.Generator().manual_seed(seed)).tolist()
        rows = _scattered_rows([(n, span) for n in lengths], layer.shape[0], page, g)
        ctx = StepContext(request_ids=tuple(range(num_rows)), graph_walk="decode", slot=0, capture=False,
                          plan_results={"kv": _plan_outputs(rows, page, 0)}, slot_lease=lease)
        manager.plan(AttentionStep(causal=True, verify=True), ctx)
        return rows

    def inputs():
        shapes = [(q_tokens, 24, 128), (q_tokens, 24, 1024), (q_tokens, 24), (q_tokens, 24 * 128)]
        return tuple(torch.randn(*s, device="cuda", dtype=dt, generator=g) for s in shapes)

    rows = plan(0)
    planned = manager._current_plans["main"]
    assert (planned.kernel, planned.splits) == (_Kernel.DECODE, 1)
    q, rel, sinks, gate = inputs()
    bias_logits = shear_bias(rel, *manager.read_rows("main"), 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = manager.run(q, kv_cache_layer=layer, bias_logits=bias_logits, sinks=sinks, gate=gate)
    rows = plan(1)
    for static, new in zip((q, rel, sinks, gate), inputs(), strict=True):
        static.copy_(new)
    bias_logits.copy_(shear_bias(rel, *manager.read_rows("main"), 0))
    graph.replay()

    want, tokens = _reference(q, layer, rows, rel, sinks, gate, None)
    _check(got[:tokens], want)
