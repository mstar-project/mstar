"""Grouped KV rewind, verify retention margin, windowed DraftBlock, and rel_bias verify split-K."""

from __future__ import annotations

import math
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from flashinfer_reference import reference_flashinfer

from mstar import platforms
from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    derive_kv_groups,
)
from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
from mstar.engine.resources.attn.rel_bias_kernels import (
    decode_splits,
    rel_paged_attention,
    rel_paged_attention_reference,
    window_first_page,
)
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.engine.state import Array, Attend, Causal, DraftBlock, KVEntry, Positions, Read, Window
from mstar.engine.state.adapters import build_specs
from mstar.platforms import CpuPlatform


class _StubTransferManager:
    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del transfer_info, kwargs
        return False

    def remove_request(self, request_id):
        del request_id


@pytest.fixture(autouse=True)
def _cpu_and_stub_transfer(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransferManager)


def _ctx(rid: str = "r") -> StepContext:
    return StepContext(request_ids=(rid,), graph_walk="decode", slot=0, capture=False)


def _step(mgr: KVManager, span: int, rid: str = "r") -> KVPlanOutputs:
    step = KVStep(segments=(Segment(rid, "main", span),))
    ctx = _ctx(rid)
    assert mgr.admit(step, ctx).ok
    out = mgr.plan(step, ctx)
    mgr.commit(step, ctx)
    return out


def _grouped_manager(*, window: int, page_size: int, verify_span: int, max_num_pages: int = 80) -> KVManager:
    # 2 layers (1 full, 1 sliding) so both groups share `page_size` tokens per arena page
    cfg = PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=4,
        max_seq_len=max_num_pages * page_size, max_num_pages=max_num_pages,
        page_size=page_size,
    )
    cfg.keep_window(window, (1,), verify_span=verify_span)
    mgr = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    mgr.ingest_request("r")
    return mgr


# ---------------------------------------------------------------------------
# 1. Grouped KV rewind + verify retention margin
# ---------------------------------------------------------------------------


def test_grouped_correct_len_rewinds_every_group_and_keeps_pages():
    mgr = _grouped_manager(window=32, page_size=8, verify_span=4, max_num_pages=32)
    _step(mgr, 20)
    stream = mgr._streams["r"]["main"]
    full_pages = list(stream.group(0).page_indices)
    swa_pages = list(stream.group(1).page_indices)
    gens = [part.generation for part in stream.groups]

    mgr.correct_len("r", "main", -3)

    assert [part.stored_len for part in stream.groups] == [17, 17]
    assert [part.generation for part in stream.groups] == [g + 1 for g in gens]
    assert list(stream.group(0).page_indices) == full_pages
    assert list(stream.group(1).page_indices) == swa_pages
    mgr.assert_pages_conserved()

    out = _step(mgr, 2)
    assert out.groups[0]["main"].views[0].length == 19
    assert out.groups[1]["main"].views[0].length == 19
    assert [part.stored_len for part in stream.groups] == [19, 19]


def test_sliding_window_verify_margin_prevents_premature_eviction_at_boundary():
    """Reproduces the 1082 + 8 -> 1090 -> rewind -7 boundary case (window=1024, page=64, verify_span=8).

    Without the verify margin, context_budget=1024 evicts page 0 at commit (1090 - 1024 = 66 >= 64),
    leaving 1026 tokens, which after a -7 rewind drops to 1019 < 1024 (losing visible window keys).
    With verify_span=8, context_budget=ceil((1024 + 7) / 64) * 64 = 1088 keeps page 0 at 1090,
    and even when eviction later triggers at 1144 + 8 = 1152, rewinding -7 leaves 1081 >= 1024.
    """
    window, page, verify_span = 1024, 64, 8
    mgr = _grouped_manager(window=window, page_size=page, verify_span=verify_span, max_num_pages=80)
    assert mgr.config.groups[1].retention.context_budget == 1088

    _step(mgr, 1082)
    stream = mgr._streams["r"]["main"]
    swa = stream.group(1)
    assert swa.stored_len == 1082 and swa.released == 0

    # Verify step adds 8 -> 1090, then only 1 token is accepted (rewind -7)
    _step(mgr, verify_span)
    assert swa.stored_len == 1090 and swa.released == 0, "must not evict page 0 before rewind settles"
    mgr.correct_len("r", "main", -(verify_span - 1))
    assert stream.stored_len == 1083 and swa.stored_len == 1083 and swa.released == 0
    assert swa.stored_len >= window

    # Advance to 1144 (just below 1088 + 64 = 1152), then verify +8 -> 1152 triggers one-page eviction
    _step(mgr, 1144 - 1083)
    assert swa.stored_len == 1144 and swa.released == 0
    _step(mgr, verify_span)
    assert swa.released == page and swa.stored_len == 1088
    mgr.correct_len("r", "main", -(verify_span - 1))
    assert swa.stored_len == 1081 >= window
    assert stream.stored_len == 1145
    mgr.assert_pages_conserved()


def test_keep_window_without_verify_margin_reproduces_underflow_and_validates_span():
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=1, head_dim=4, max_seq_len=4096, max_num_pages=80, page_size=64)
    cfg.keep_window(1024, (1,), verify_span=1)
    assert cfg.groups[1].retention.context_budget == 1024
    cfg.keep_window(1024, (1,), verify_span=8)
    assert cfg.groups[1].retention.context_budget == 1088
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="verify_span must be a positive int"):
            cfg.keep_window(1024, (1,), verify_span=bad)


# ---------------------------------------------------------------------------
# 2. Windowed DraftBlock + AttentionConfig / derive_kv_groups / FlashInfer
# ---------------------------------------------------------------------------


def test_draft_block_window_validation():
    assert DraftBlock(hide_last=0, window=1032) == DraftBlock(hide_last=0, window=1032)
    assert DraftBlock(hide_last=0, window=1024).window == 1024
    assert DraftBlock(hide_last=1, window=1024).hide_last == 1
    assert DraftBlock(hide_last=1).window is None

    for bad_window in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="DraftBlock.window must be None or a positive int"):
            DraftBlock(hide_last=0, window=bad_window)
    with pytest.raises(ValueError, match="DraftBlock.hide_last must be a positive int"):
        DraftBlock(hide_last=0)
    for bad_hide in (-1, True, 1.0):
        with pytest.raises(ValueError, match="DraftBlock.hide_last must be an int >= 0"):
            DraftBlock(hide_last=bad_hide, window=1032)
    with pytest.raises(ValueError, match="DraftBlock.window .* must be greater than hide_last"):
        DraftBlock(hide_last=8, window=8)


def test_windowed_draft_block_specs_and_derive_kv_groups():
    attend = Attend(q_heads=4)
    array = Array(
        "kv", nodes={"LLM"}, layers={0, 1}, entry=KVEntry(heads=2, head_dim=64),
        max_len=4096, positions=Positions(), verify_span=8,
        reads={
            "full": Read(mask=Causal(), op=attend, layers={0}),
            "draft": Read(mask=DraftBlock(hide_last=0, window=1032), op=attend, layers={1},
                          walks={"decode"}, scratch_only=True),
        },
    )
    specs = build_specs([array])
    by_key = {s.resource_key: s for s in specs}
    draft_spec = by_key["draft"]
    assert isinstance(draft_spec, AttentionSpec)
    assert draft_spec.config.sliding_window == 1032
    assert draft_spec.config.hide_last == 0
    assert draft_spec.config.layers == (1,)
    assert draft_spec.config.verify_span == 8

    kv_spec = by_key["kv"]
    assert isinstance(kv_spec, KVSpec)
    kv_spec.config.page_size = 64
    resolve_spec_dependencies(specs)
    assert len(kv_spec.config.groups) == 2
    assert kv_spec.config.groups[0].layers == (0,)
    assert kv_spec.config.groups[1].layers == (1,)
    # 1032 + (8 - 1) = 1039 -> ceil(1039 / 64) * 64 = 1088
    assert kv_spec.config.groups[1].retention.context_budget == 1088


def test_windowed_draft_block_shares_swa_group_with_window_read():
    attend = Attend(q_heads=4)
    array = Array(
        "kv", nodes={"LLM"}, layers={0, 1, 2}, entry=KVEntry(heads=2, head_dim=64),
        max_len=4096, positions=Positions(), verify_span=8,
        reads={
            "full": Read(mask=Causal(), op=attend, layers={0}),
            "swa": Read(mask=Window(1024), op=attend, layers={1}),
            "draft": Read(mask=DraftBlock(hide_last=0, window=1024), op=attend, layers={2},
                          walks={"decode"}, scratch_only=True),
        },
    )
    specs = build_specs([array])
    by_key = {s.resource_key: s for s in specs}
    kv_cfg = by_key["kv"].config
    kv_cfg.page_size = 64
    assert derive_kv_groups("kv", kv_cfg, by_key) == []
    assert kv_cfg.groups[0].layers == (0,)
    assert kv_cfg.groups[1].layers == (1, 2)
    # 1 full layer, 2 sliding layers -> sliding page_size = 64 * 1 // 2 = 32
    # 1024 + (8 - 1) = 1031 -> ceil(1031 / 32) * 32 = 1056
    assert kv_cfg.groups[1].page_size == 32
    assert kv_cfg.groups[1].retention.context_budget == 1056


def _dense_windowed_draft(q, k, v, *, window: int, hide_last: int) -> torch.Tensor:
    """Reference attention for DraftBlock(hide_last, window): q_pos sees {k : q_pos - window < k < n - hide_last}."""
    group = q.shape[1] // k.shape[1]
    kf, vf = k.float().repeat_interleave(group, dim=1), v.float().repeat_interleave(group, dim=1)
    q_len, total_kv = q.shape[0], k.shape[0]
    visible_end = total_kv - hide_last
    kf, vf = kf[:visible_end], vf[:visible_end]
    q_pos = torch.arange(q_len)[:, None] + (total_kv - q_len)
    k_pos = torch.arange(visible_end)[None, :]
    seen = k_pos > q_pos - window
    scores = torch.einsum("qhd,khd->hqk", q.float(), kf) * (q.shape[-1] ** -0.5)
    scores = scores.masked_fill(~seen, -math.inf)
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vf)


@pytest.mark.parametrize("hide_last,window", [(0, 16), (1, 16), (0, 20)])
def test_flashinfer_windowed_draft_block_matches_dense_reference(monkeypatch, hide_last, window):
    """FlashInferManager plans non-causal windowed DraftBlock with exact token-level left boundary."""
    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    page, head_dim, q_heads, kv_heads = 8, 64, 4, 2
    kv_cfg = PagedKVConfig(
        num_layers=2, num_kv_heads=kv_heads, head_dim=head_dim, num_qo_heads=q_heads,
        max_seq_len=256, max_num_pages=64, page_size=page,
    )
    kv_cfg.keep_window(window, (1,), verify_span=8)
    spec = AttentionSpec(
        resource_key="draft", nodes={"LLM"},
        config=AttentionConfig(kv_cache="kv", sliding_window=window, layers=(1,), hide_last=hide_last, verify_span=8),
    )
    kv_spec = KVSpec(resource_key="kv", nodes={"LLM"}, config=kv_cfg)
    info = EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.float32,
        dependencies={"kv": kv_spec},
    )
    manager = AttentionManager.build(spec, info)

    g = torch.Generator().manual_seed(42)
    stored, span = [25, 10], 8
    pages_0, pages_1 = [2, 5, 7, 11, 13], [3, 6, 9]
    views = [
        SequenceView("r0", "main", pages_0[: -(-(stored[0] + span) // page)], stored[0] + span, span),
        SequenceView("r1", "main", pages_1[: -(-(stored[1] + span) // page)], stored[1] + span, span),
    ]
    out = KVPlanOutput(build_paged_indptrs(views, page), views)
    empty = KVPlanOutput(build_paged_indptrs([], page), [])
    ctx = StepContext(
        request_ids=("r0", "r1"), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": KVPlanOutputs({"main": empty}, later_groups=({"main": out},))},
    )
    manager.plan(AttentionStep(causal=False, verify=True), ctx)
    manager.set_default_layer_idx(1)

    layer = torch.randn(16, 2, page, kv_heads, head_dim, generator=g)
    q = torch.randn(2 * span, q_heads, head_dim, generator=g)
    got = manager.run(q, kv_cache_layer=layer)

    wants = []
    for i, view in enumerate(views):
        k = layer[view.page_idxs, 0].flatten(0, 1)[: view.length]
        v = layer[view.page_idxs, 1].flatten(0, 1)[: view.length]
        wants.append(_dense_windowed_draft(q[i * span : (i + 1) * span], k, v, window=window, hide_last=hide_last))
    torch.testing.assert_close(got, torch.cat(wants), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. RelBiasAttentionManager split-K on verify steps
# ---------------------------------------------------------------------------


def _rel_bias_manager(*, window: int | None = None, page: int = 16) -> RelBiasAttentionManager:
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 24
    if window is not None:
        cfg.keep_window(window, (1,), verify_span=8)
    return RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.float32, kv_config=cfg,
        position_bias=(4, 24), sinks=True, sliding_window=window, layers=(1,) if window else None,
    )


def _rel_plan_outputs(rows, page: int, group: int) -> KVPlanOutputs:
    views = [SequenceView(f"r{i}", "main", pages, stored + span, span) for i, (pages, stored, span) in enumerate(rows)]
    out = KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page), views=views)
    empty = KVPlanOutput(cpu_indptrs=build_paged_indptrs([], page), views=[])
    if group == 0:
        return KVPlanOutputs({"main": out})
    return KVPlanOutputs({"main": empty}, later_groups=({"main": out},))


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("verify", [False, True])
def test_rel_bias_manager_enables_split_k_on_verify_steps(monkeypatch, captured, verify):
    from mstar.engine.resources.attn import rel_bias

    page = 16
    manager = _rel_bias_manager(window=None, page=page)
    rows = [([1, 2, 3, 4], 40, 8), ([5, 6, 7, 8], 50, 8)]
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=2, num_tokens=16)) if captured else None
    ctx = StepContext(
        request_ids=("r0", "r1"), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _rel_plan_outputs(rows, page, 0)}, slot_lease=lease,
    )
    manager.plan(AttentionStep(causal=True, verify=verify), ctx)

    _, single, split_k = manager._current_plans["main"]
    assert single is False
    assert split_k is verify

    recorded = {}

    def fake_rel_paged(q, *args, **kwargs):
        recorded.update(kwargs)
        return torch.zeros_like(q)

    monkeypatch.setattr(rel_bias, "decode_splits", lambda num_rows, kv_heads, device: 8)
    monkeypatch.setattr(rel_bias, "rel_paged_attention", fake_rel_paged)

    layer = torch.zeros(16, 2, page, 8, 64)
    q = torch.zeros(16, 24, 64)
    manager.run(
        q, kv_cache_layer=layer,
        bias_query=torch.zeros(16, 24, 4), bias_table=torch.zeros(4, 24), sinks=torch.zeros(16, 24),
    )
    assert recorded["single_query_rows"] is False
    assert recorded["splits"] == (8 if verify else 1)

    if captured:
        # Replaying a captured verify bucket with a non-verify step (or vice versa) is refused
        with pytest.raises(RuntimeError, match="single_query_rows, split_k"):
            manager.plan(AttentionStep(causal=True, verify=not verify), ctx)


def test_rel_bias_split_k_math_reference_on_q_len_8():
    """Verify split-K log-sum-exp partitioning over multi-query rows (q_len=8) matches full reference on CPU."""
    page, q_heads, kv_heads, head_dim = 16, 6, 2, 64
    q_lens, kv_lens = [8, 8], [73, 19]
    g = torch.Generator().manual_seed(7)
    pool = torch.randn(16, 2, page, kv_heads, head_dim, generator=g)
    table = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 0, 0, 0]], dtype=torch.int32)
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    seqused = torch.tensor(kv_lens, dtype=torch.int32)
    q = torch.randn(16, q_heads, head_dim, generator=g)
    bias_query = torch.randn(16, q_heads, 4, generator=g)
    bias_table = torch.randn(4, 32, generator=g)
    sinks = torch.randn(16, q_heads, generator=g)
    scale = head_dim ** -0.5

    for window in (0, 32):
        want = rel_paged_attention_reference(
            q, pool[:, 0], pool[:, 1], table, cu, seqused,
            scale=scale, window=window, bias_query=bias_query, bias_table=bias_table, sinks=sinks,
        )
        # Simulate the kernel's BLOCK_N=64 split-K partitioning + _merge_parts_kernel
        block_n, splits = 16, 4
        bias = torch.matmul(bias_query, bias_table)
        group = q_heads // kv_heads
        out = torch.zeros_like(q)
        for r in range(len(q_lens)):
            qs, ql, kl = int(cu[r]), q_lens[r], kv_lens[r]
            keys = pool[table[r, : -(-kl // page)].long(), 0].flatten(0, 1)[:kl].repeat_interleave(group, 1)
            vals = pool[table[r, : -(-kl // page)].long(), 1].flatten(0, 1)[:kl].repeat_interleave(group, 1)
            first_pos = kl - ql
            k_begin = max(first_pos - window + 1, 0) if window else 0
            k_begin = (k_begin // block_n) * block_n
            k_end = kl
            num_blocks = -(-(k_end - k_begin) // block_n)
            per = -(-num_blocks // splits)
            parts = torch.zeros(splits, ql, q_heads, head_dim)
            lse = torch.full((splits, ql, q_heads), float("-inf"))
            q_pos = torch.arange(ql) + (kl - ql)
            for s in range(splits):
                sb = k_begin + s * per * block_n
                se = min(k_end, sb + per * block_n)
                if sb >= se:
                    continue
                offs_n = torch.arange(sb, se)
                dist = q_pos[:, None] - offs_n[None, :]
                valid = dist >= 0
                if window:
                    valid = valid & (dist < window)
                scores = torch.einsum("qhd,khd->qhk", q[qs : qs + ql], keys[sb:se]) * scale
                d_clamped = dist.clamp(0, bias.shape[2] - 1)
                scores = scores + bias[qs : qs + ql].gather(2, d_clamped[:, None, :].expand(-1, q_heads, -1)) * (
                    valid & (dist < bias.shape[2])
                )[:, None, :]
                scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
                m_s = scores.max(-1).values
                base_s = torch.where(torch.isinf(m_s), 0.0, m_s)
                p_s = torch.exp(scores - base_s[..., None])
                l_s = p_s.sum(-1)
                lse[s] = torch.where(l_s > 0, m_s + torch.log(torch.where(l_s > 0, l_s, 1.0)), float("-inf"))
                parts[s] = torch.einsum("qhk,khd->qhd", p_s, vals[sb:se]) / torch.where(l_s > 0, l_s, 1.0)[..., None]
            m = torch.maximum(lse.max(0).values, sinks[qs : qs + ql])
            base = torch.where(torch.isinf(m), 0.0, m)
            w = torch.exp(lse - base[None])
            denom = w.sum(0) + torch.exp(sinks[qs : qs + ql] - base)
            out[qs : qs + ql] = (w[..., None] * parts).sum(0) / denom[..., None]
        torch.testing.assert_close(out, want, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")
@pytest.mark.parametrize("window", [0, 300])
@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
def test_rel_paged_attention_cuda_verify_splits_match_reference(window, splits):
    """Verify steps (q_len=8, bs=1..4) with splits > 1 match the fp32 reference on CUDA."""
    page, q_heads, kv_heads, head_dim = 64, 24, 8, 128
    q_lens, kv_lens = [8, 8, 8], [17, 305, 1100]
    g = torch.Generator(device="cuda").manual_seed(3)
    dev, dt = "cuda", torch.bfloat16
    pages_per_row = [-(-n // page) for n in kv_lens]
    total = sum(pages_per_row) + 3
    pool = torch.randn(total, 2, page, kv_heads, head_dim, device=dev, dtype=dt, generator=g)
    perm = torch.randperm(total - 1, device=dev, generator=g) + 1
    table = torch.zeros(len(q_lens), max(pages_per_row) + 1, dtype=torch.int32, device=dev)
    at = 0
    for r, n in enumerate(pages_per_row):
        table[r, :n] = perm[at : at + n].int()
        at += n
    cu = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=dev)
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    q = torch.randn(24, q_heads, head_dim, device=dev, dtype=dt, generator=g)
    bias_query = torch.randn(24, q_heads, 16, device=dev, dtype=dt, generator=g)
    bias_table = torch.randn(16, 128, device=dev, dtype=dt, generator=g) / 4.0
    sinks = torch.randn(24, q_heads, device=dev, dtype=dt, generator=g)
    scale = head_dim ** -0.5

    want = rel_paged_attention_reference(
        q, pool[:, 0], pool[:, 1], table, cu, seqused,
        scale=scale, window=window, bias_query=bias_query, bias_table=bias_table, sinks=sinks,
    )
    wt = table
    if window:
        wt = torch.zeros_like(table)
        for r in range(len(q_lens)):
            first = window_first_page(kv_lens[r], q_lens[r], window, page)
            wt[r, : table.shape[1] - first] = table[r, first:]
    got = rel_paged_attention(
        q, pool[:, 0], pool[:, 1], wt, cu, seqused,
        scale=scale, window=window, bias_query=bias_query, bias_table=bias_table, sinks=sinks,
        single_query_rows=False, splits=splits,
    )
    torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)
    assert decode_splits(1, kv_heads, torch.device("cuda")) > 1
