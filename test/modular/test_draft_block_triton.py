"""A draft pool's verify blocks on vLLM's Triton kernel, and the page layout that kernel reads."""

from __future__ import annotations

import math
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from flashinfer_reference import reference_flashinfer
from test_grouped_kv_verify import (  # noqa: F401  the fixture swaps the platform for the CPU's
    _REAL_PLATFORM,
    _CapturedPrefill,
    _cpu_and_stub_transfer,
    _dense_windowed_draft,
)

from mstar import platforms
from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep
from mstar.engine.resources.attn.rel_bias import TritonBlockWrapper
from mstar.engine.resources.attn.wrappers import FmhaBlockWrapper
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.platforms import CpuPlatform


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vLLM's Triton kernel")
@pytest.mark.parametrize("splits", [1, 5])
def test_vllms_draft_block_matches_dense_attention(monkeypatch, splits):
    """Every query sees the same last 1032 keys, or all of a shorter row's. One split writes the output itself,
    several write partials whose merge must apply neither a gate nor a sink."""
    from mstar.engine.resources.attn.rel_bias_vllm import block_decode_attention, use_sm100_kernels
    from mstar.engine.resources.kv.cache import kv_planes

    monkeypatch.setattr(platforms, "resolve_platform", _REAL_PLATFORM)
    dev, page, span, window = torch.device("cuda"), 64, 8, 1032
    if platforms.current_platform.cuda_capability(dev) is None:
        pytest.skip("vLLM's draft launch runs on NVIDIA GPUs")
    g = torch.Generator().manual_seed(0)
    lengths = [1247, 83]
    table = torch.randperm(40, generator=g, dtype=torch.int32).view(2, 20)
    layer = torch.randn(40, 2, page, 8, 128, generator=g).bfloat16()
    q = torch.randn(2 * span, 24, 128, generator=g).bfloat16()
    out = torch.empty(q.shape, device=dev, dtype=q.dtype)
    layout = KVLayout.INTERLEAVED if use_sm100_kernels(dev) else KVLayout.NHD
    cache = layer.movedim(1, 3).contiguous() if layout is KVLayout.INTERLEAVED else layer
    block_decode_attention(
        q.to(dev), *kv_planes(cache.to(dev), layout), out, block_table=table.to(dev),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=dev),
        cu_seqlens_q=torch.arange(3, dtype=torch.int32, device=dev) * span, block=span, window=window,
        num_splits=splits,
    )
    for i, n in enumerate(lengths):
        k, v = (layer[table[i], plane].flatten(0, 1)[:n] for plane in (0, 1))
        block = slice(i * span, (i + 1) * span)
        want = _dense_windowed_draft(q[block], k, v, window=window, hide_last=0)
        torch.testing.assert_close(out[block].float().cpu(), want, atol=2e-2, rtol=2e-2)


def _draft_pool(backend="auto"):
    """Inkling 2 Mini's three draft layers, one full and two sliding, in pages of 128 and 64 tokens."""
    cfg = PagedKVConfig(num_layers=3, num_kv_heads=8, head_dim=128, num_qo_heads=24, max_seq_len=4096,
                        max_num_pages=64)
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)
    reads = [
        AttentionSpec(resource_key=key, nodes={"LLM"}, config=AttentionConfig(
            kv_cache="kv", sliding_window=window, layers=(0, 2) if window else None, verify_span=8,
            block_queries=True, dtype=torch.bfloat16, verify_backend=backend,
        )) for key, window in (("full", None), ("window", 1032))
    ]
    resolve_spec_dependencies([kv, *reads])
    assert [group.page_size for group in cfg.groups] == [128, 64]
    return kv, reads


@pytest.mark.parametrize("capability,pages,backend,kernel", [
    ((9, 0), torch.bfloat16, "auto", TritonBlockWrapper),
    ((10, 0), torch.bfloat16, "auto", TritonBlockWrapper),
    ((10, 3), torch.bfloat16, "auto", TritonBlockWrapper),
    ((10, 3), torch.float16, "auto", FmhaBlockWrapper),
    ((9, 0), torch.float16, "auto", None),
    ((9, 0), torch.bfloat16, "flashinfer", None),
    ((10, 3), torch.bfloat16, "flashinfer", FmhaBlockWrapper),
], ids=["sm90", "sm100", "sm103", "sm103-fp16", "sm90-fp16", "sm90-flashinfer", "sm103-flashinfer"])
def test_both_draft_groups_plan_verify_blocks_in_the_graph(monkeypatch, capability, pages, backend, kernel):
    """Both reads take their pages off the tables where the block kernel runs. Only auto takes vLLM's bf16
    launch. A deployment naming FlashInfer can still run FlashInfer's trtllm-gen."""
    monkeypatch.setattr(CpuPlatform, "cuda_capability", lambda self, device=None: capability)
    kv, reads = _draft_pool(backend)
    info = EngineResourceInfo(device=torch.device("cuda"), compute_dtype=pages, dependencies={"kv": kv})
    for spec in reads:
        manager = AttentionManager.build(spec, info)
        assert manager._block_fmha is kernel
        interleaved = capability[0] == 10 and kernel is TritonBlockWrapper
        assert kv.config.layout is (KVLayout.INTERLEAVED if interleaved else KVLayout.NHD)
        if kernel is None:
            assert "FlashInfer's host plan" in manager.resident_refusal()
        else:
            assert manager.resident_refusal() is None


def test_a_draft_pool_only_interleaves_if_every_group_can_run_the_block_kernel(monkeypatch):
    monkeypatch.setattr(CpuPlatform, "cuda_capability", lambda self, device=None: (10, 3))
    kv, reads = _draft_pool()
    info = EngineResourceInfo(device=torch.device("cuda"), compute_dtype=torch.bfloat16, dependencies={"kv": kv})
    # A window reader requesting FlashInfer pins both groups to NHD.
    reads[1].apply_yaml_overrides(verify_backend="flashinfer")
    resolve_spec_dependencies([kv, *reads])
    assert AttentionManager.build(reads[0], info)._block_fmha is FmhaBlockWrapper
    # At three queries per KV head a 22-token block no longer fits the kernel's 64 rows.
    reads[1].apply_yaml_overrides(verify_backend="auto")
    reads[1].config.verify_span = 22
    resolve_spec_dependencies([kv, *reads])
    assert AttentionManager.build(reads[0], info)._block_fmha is FmhaBlockWrapper
    reads[1].config.verify_span = 8
    # The page groups would hold 96 / 48 keys. Neither fits a 128-key tile.
    kv.config.page_size = 96
    resolve_spec_dependencies([kv, *reads])
    assert kv.config.layout is KVLayout.NHD and not kv.config.draft_span
    kv.config.layout = KVLayout.INTERLEAVED
    with pytest.raises(ValueError, match="interleave keys and values"):
        resolve_spec_dependencies([kv, *reads])


def test_an_fp8_draft_pool_keeps_nhd_pages_on_blackwell(monkeypatch):
    """The fp8 scatter kernel writes NHD pages alone, so interleaving would leave a pool that can't store its format."""
    monkeypatch.setattr(CpuPlatform, "cuda_capability", lambda self, device=None: (10, 3))
    plain, quantized = _draft_pool()[0].config, _draft_pool()[0].config
    quantized.apply_yaml_overrides(quant={"format": "fp8_e4m3fn"})
    for cfg in (plain, quantized):
        cfg.select_draft_layout(torch.device("cuda"), torch.bfloat16)
    assert plain.layout is KVLayout.INTERLEAVED
    assert quantized.layout is KVLayout.NHD and quantized.unstorable(1) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the draft block kernels run on NVIDIA GPUs")
@pytest.mark.parametrize("window,page", [(None, 64), (200, 64), (None, 128), (1032, 64)])
def test_a_captured_draft_block_replays_off_the_resident_tables_as_dense_attention(monkeypatch, window, page):
    """FlashInferManager's draft block on trtllm-gen or vLLM's Triton kernel. The host plan and two replays off
    the group's table, a window group's a ring, against dense attention. Different accepted counts move the long
    row's window from mid-page across a page boundary. The padding row adds a block on the sink page."""
    from mstar.engine.resources.base import CGSlotKey
    from mstar.engine.resources.kv.resident import GroupTable
    from mstar.engine.resources.resident import CapturedResidentStep, ResidentBuffers, ResidentStream, ResidentTable

    monkeypatch.setattr(platforms, "resolve_platform", _REAL_PLATFORM)
    dev, head_dim, q_heads, kv_heads, span = torch.device("cuda"), 128, 24, 8, 8
    capability = platforms.current_platform.cuda_capability(dev)
    if capability is None:
        pytest.skip("the draft block kernels run on NVIDIA GPUs")
    if window == 1032 or page == 128:
        kv, _ = _draft_pool()
        kv_cfg = kv.config
        expected = TritonBlockWrapper
    else:
        expected = FmhaBlockWrapper if capability[0] == 10 else TritonBlockWrapper
        kv_cfg = PagedKVConfig(num_layers=2 if window else 1, num_kv_heads=kv_heads, head_dim=head_dim,
                               num_qo_heads=q_heads, max_seq_len=4096, max_num_pages=64, page_size=page)
        if window:
            kv_cfg.keep_window(window, (1,), verify_span=span)
    group = kv_cfg.groups[1 if window else 0]
    layers = group.layers if window else None
    spec = AttentionSpec(resource_key="draft", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", sliding_window=window, layers=layers, verify_span=span, block_queries=True,
    ))
    info = EngineResourceInfo(device=dev, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=kv_cfg)})
    manager = AttentionManager.build(spec, info)

    # Logical page p at column p or p % ring. The 1032-key window wraps. Its first key moves from offset 62 to 2.
    g = torch.Generator().manual_seed(0)
    pages = {2: (torch.randperm(24, generator=g) + 1).tolist(), 1: [27, 25, 26]}
    ring, stride = (math.ceil(window / page) + 2 if window else 0), 32
    first = 1406
    store = torch.zeros(3 * stride, dtype=torch.long, device=dev)
    for slot, row in pages.items():
        for p, physical in enumerate(row):
            store[slot * stride + (p % ring if ring else p)] = physical
    table = ResidentTable(ring or stride)
    table.stride = stride
    slots, kv_len = torch.tensor([2, 1, 0], device=dev), torch.tensor([first, 70, 0], device=dev)

    # the capture's host plan, at the first step's lengths
    bucket = BucketKey(graph_walk="decode", bs=3, num_tokens=3 * span)
    views = [SequenceView(f"r{i}", "main", pages[s][: -(-(n + span) // page)], n + span, span)
             for i, (s, n) in enumerate(((2, first), (1, 70)))]
    views.append(SequenceView("pad", "main", [SINK_PAGE], span, span))
    out = KVPlanOutput(build_paged_indptrs(views, page), views)
    results = KVPlanOutputs({"main": out}) if window is None else KVPlanOutputs(
        {"main": KVPlanOutput(build_paged_indptrs([], page), [])}, later_groups=({"main": out},))
    ctx = StepContext(request_ids=("r0", "r1", "pad"), graph_walk="decode", slot=0, capture=True,
                      slot_lease=SlotLease(slot=0, bucket=bucket), plan_results={"kv": results})
    manager.plan(AttentionStep(causal=False, verify=True, fixed_layout=True), ctx)
    wrapper = manager._cg_plan_states[CGSlotKey(bucket=bucket, slot=0, label="main")]
    assert isinstance(wrapper, expected)
    manager.set_default_layer_idx(group.layers[0])

    # A sliding layer shares its page with the other sliding layers. The query is a view into a QKV projection.
    pool = (torch.randn(32, len(group.layers), 2, page, kv_heads, head_dim, generator=g) * 0.5).bfloat16()
    layer = pool[:, 0]
    layer[SINK_PAGE].zero_()
    if window:
        # Make even a one-key error at the left edge visible above the rounding tolerance.
        p, offset = divmod(first + span - window, page)
        layer[pages[2][p], 1, offset - 1:offset + 1] = 64
    if kv_cfg.layout is KVLayout.INTERLEAVED:
        pool = pool.movedim(2, 4).contiguous()
    layer_dev = pool.to(dev)[:, 0]
    q = torch.zeros(3 * span, q_heads + 2 * kv_heads, head_dim, dtype=torch.bfloat16, device=dev)[:, :q_heads]

    def check(got, stored):
        for i, (slot, n) in enumerate(zip((2, 1), stored, strict=True)):
            row = pages[slot][: -(-(n + span) // page)]
            k, v = (layer[row, kv].flatten(0, 1)[: n + span] for kv in (0, 1))
            want = _dense_windowed_draft(q[i * span: (i + 1) * span].cpu(), k, v, window=window or n + span,
                                         hide_last=0)
            torch.testing.assert_close(got[i * span: (i + 1) * span].float().cpu(), want, atol=2e-2, rtol=2e-2)

    q.copy_((torch.randn(q.shape, generator=g) * 0.5).bfloat16())
    check(manager.run(q, kv_cache_layer=layer_dev), (first, 70))
    tables = (GroupTable(table, page, ring),)
    if window:
        tables = (GroupTable(ResidentTable(1), kv_cfg.groups[0].page_size), *tables)
    step = CapturedResidentStep(
        bucket, 0, slots, ResidentBuffers(slots, torch.empty(0, device=dev), {"kv": kv_len}), store,
        {"kv": ResidentStream("main", False, span)}, group_tables={"kv": tables},
    )
    # Gather over the host plan at the same lengths. Clear what the graph writes so a missed row shows up.
    offsets = manager.qo_indptr_buf()
    assert torch.equal(offsets.cpu(), out.cpu_indptrs.qo_indptr)
    if isinstance(wrapper, TritonBlockWrapper):
        blocks, lengths = wrapper._plan.block_table, wrapper._plan.seqused_k
        offsets.fill_(-1)
    else:
        # trtllm-gen takes one row per query. Its query offsets by request are fixed at capture.
        blocks, lengths = wrapper._table, wrapper._lens
    live = torch.arange(blocks.shape[1], device=dev) * page < lengths[:, None]
    host_pages, host_lengths = blocks[live], lengths.clone()
    blocks[live] = -1
    if kv_cfg.layout is KVLayout.INTERLEAVED and page == 64:
        blocks[-1, 1] = -1
    lengths.fill_(-1)
    manager.resident_gather(step)
    assert step.reads_tables and not step.host_planned
    assert torch.equal(lengths, host_lengths)
    assert torch.equal(blocks[live], host_pages)
    if kv_cfg.layout is KVLayout.INTERLEAVED and page == 64:
        # Blackwell still loads both pages of the last 128-key block on an odd page count.
        assert blocks[-1, 1] == SINK_PAGE
    assert torch.equal(offsets.cpu(), out.cpu_indptrs.qo_indptr)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        manager.resident_gather(step)
        got = manager.run(q, kv_cache_layer=layer_dev)
    for stored in ((first, 70), (first + 4, 78)):
        kv_len[:2] = torch.tensor(stored)
        q.copy_((torch.randn(q.shape, generator=g) * 0.5).bfloat16())
        graph.replay()
        check(got, stored)
        assert not got[2 * span:].count_nonzero()

    if kv_cfg.layout is KVLayout.INTERLEAVED:
        # Eager steps still use FlashInfer on exactly these pages and strides.
        eager = StepContext(request_ids=ctx.request_ids, graph_walk="decode", slot=0, capture=False,
                            plan_results={"kv": results})
        manager.plan(AttentionStep(causal=False, verify=True), eager)
        manager.set_default_layer_idx(group.layers[0])
        check(manager.run(q, kv_cache_layer=layer_dev), (first, 70))


def test_each_slot_plans_as_its_own_capture_decided_on_vllms_kernel(monkeypatch):
    """Two captures of one verify bucket: slot 0's first plan a block of 4 a row, so its draft window runs the
    block kernel off the tables, and slot 1's rows of 4 and 3, so it keeps FlashInfer's paged kernel, planned on the
    host off the pool's pages. A replay of slot 1 plans them, whatever slot 0's graph fills, and the walk's steps
    can't all be planned ahead."""
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod
    from mstar.engine.resources.resident import build_planner
    from mstar.engine.resources.step import SubmoduleStep

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    from mstar.engine.resources.attn import rel_bias_vllm

    monkeypatch.setattr(CpuPlatform, "cuda_capability", lambda self, device=None: (9, 0))
    monkeypatch.setattr(rel_bias_vllm, "_num_sms", lambda device: 132)
    paged = []

    class _RecordingPrefill(_CapturedPrefill):
        def plan(self, *args, **kwargs):
            paged.append(len(kwargs.get("paged_kv_indices", args[2] if len(args) > 2 else ())))
            super().plan(*args, **kwargs)

    monkeypatch.setattr(flashinfer_mod, "FlashInferPrefillWrapper", _RecordingPrefill)
    cpu, page, window, span = torch.device("cpu"), 16, 64, 4
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=128, num_qo_heads=24, max_seq_len=512,
                        max_num_pages=64, page_size=page)
    cfg.keep_window(window, (1,), verify_span=span)
    info = EngineResourceInfo(device=cpu, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    attn = AttentionManager.build(AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", sliding_window=window, layers=(1,), verify_span=span, block_queries=True,
    )), info)
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None, device=cpu,
                   dtype=torch.bfloat16)
    kv._cg_max_seq_len = 64
    planner, why = build_planner("n", {"decode"}, {"kv": kv, "attn": attn}, {}, cpu, max_bs=2)
    assert planner is not None, why
    for rid, n in ((1, 40), (2, 20)):
        kv.ingest_request(rid, KVReqConfig())
        prompt = KVStep(segments=(Segment(rid, "main", n),))
        ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
        assert kv.admit(prompt, ctx).ok
        kv.plan(prompt, ctx)
        kv.commit(prompt, ctx)

    bucket = BucketKey("decode", bs=2, num_tokens=2 * span)
    segments = (Segment(1, "main", span), Segment(2, "main", span))
    steps = {"kv": KVStep(segments=segments), "attn": AttentionStep(causal=False, verify=True, fixed_layout=True)}
    step = SubmoduleStep(steps=steps, segments=list(segments))
    assert kv.admit(steps["kv"], StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=False)).ok
    for slot, adds in ((0, (span, span)), (1, (span, span - 1))):
        lease = SlotLease(slot=slot, bucket=bucket)
        first = StepContext(request_ids=(1, 2), graph_walk="decode", slot=slot, capture=True, slot_lease=lease)
        first.plan_results["kv"] = kv.plan(steps["kv"], first)
        if adds != (span, span):
            # the slot's first plan: rows that aren't all blocks of the bucket's span
            views = [SequenceView(f"r{i}", "main", [3 + i], 8, n) for i, n in enumerate(adds)]
            out = KVPlanOutput(build_paged_indptrs(views, page), views)
            empty = KVPlanOutput(build_paged_indptrs([], page), [])
            first.plan_results["kv"] = KVPlanOutputs({"main": empty}, later_groups=({"main": out},))
        attn.plan(steps["attn"], first)
        # each row's last token, by its request
        assert attn.select_last_hidden(torch.arange(8.0)[:, None]).flatten().tolist() == [3.0, 3.0 + adds[1]]
        with planner.recording(planner.capture_step(bucket, slot, step)):
            kv.resident_settle(torch.full((2,), span))
    assert planner.host_planned("decode") == [(bucket, 1)]

    # a replay of slot 1
    paged.clear()
    lease = SlotLease(slot=1, bucket=bucket)
    ctx = StepContext(request_ids=(1, 2), graph_walk="decode", slot=1, capture=False, slot_lease=lease)
    ctx.set_padded_rids((1, 2))
    ctx.resident = planner
    planner.plan(step, ctx)
    ctx.plan_results["kv"] = kv.plan(steps["kv"], ctx)
    attn.plan(steps["attn"], ctx)
    assert paged and paged[0] > 2 * span, "slot 1's paged kernel planned off the pool's pages"
