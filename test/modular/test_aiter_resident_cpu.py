"""CPU CI tests for AITER resident planning and ROCm RewindRun verify events.

Drives real ``KVManager``, ``ResidentPlanner``, ``AiterPagedAttentionManager``,
``AiterCrossManager``, ``Engine._plan_verify_ahead``, and ``RewindRun`` on CPU
with AITER's kernel and CUDA events replaced by recorders so the entire
contract is exercised in CPU Core CI without ROCm hardware.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from test_state_verify import _handle, _StubKV  # noqa: E402

from mstar import platforms  # noqa: E402
from mstar.engine.engine import Engine  # noqa: E402
from mstar.engine.resources.attn import aiter as rocm_attn  # noqa: E402
from mstar.engine.resources.attn.aiter import (  # noqa: E402
    AiterCrossManager,
    AiterPagedAttentionManager,
)
from mstar.engine.resources.attn.config import AttentionStep  # noqa: E402
from mstar.engine.resources.kv import manager as kv_manager  # noqa: E402
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig  # noqa: E402
from mstar.engine.resources.kv.manager import KVManager  # noqa: E402
from mstar.engine.resources.kv.plan import (  # noqa: E402
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.resident import ResidentPlanner  # noqa: E402
from mstar.engine.resources.resident_hooks import ANY_REPEATS, ResidentHooks  # noqa: E402
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext, SubmoduleStep  # noqa: E402
from mstar.engine.state import ArrayStep  # noqa: E402
from mstar.engine.state.adapters import RewindRun, _CountTable  # noqa: E402
from mstar.platforms import CudaPlatform, RocmPlatform  # noqa: E402
from mstar.utils.h2d import PinnedStager  # noqa: E402

CPU = torch.device("cpu")
PAGE = 16


@pytest.fixture(autouse=True)
def stub_aiter_and_kv_transfer(monkeypatch):
    monkeypatch.setattr(rocm_attn, "aiter_paged_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        kv_manager,
        "KVTransferManager",
        lambda *a, **kw: SimpleNamespace(
            get_kv_transfer_info=lambda **kw: None,
            cleanup=lambda: None,
            remove_request=lambda *a, **kw: None,
        ),
    )


def _make_kv(name: str = "kv", *, max_seq_len: int = 128, max_num_pages: int = 64, page_size: int = PAGE):
    cfg = PagedKVConfig(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        num_qo_heads=8,
        max_seq_len=max_seq_len,
        max_num_pages=max_num_pages,
        page_size=page_size,
    )
    kv = KVManager(
        cfg=cfg, name=name, joint_comm_group=None, transfer_engine_info=None,
        device=CPU, dtype=torch.bfloat16, needs_remote_transfer=False,
    )
    kv._cg_max_seq_len = max_seq_len
    return cfg, kv


def _prefill_kv(kv: KVManager, rid: int, length: int, label: str = "main") -> None:
    kv.ingest_request(rid, KVReqConfig())
    segs = (Segment(rid, label, length),)
    step = KVStep(segments=segs)
    ctx = StepContext(request_ids=[rid], graph_walk="prefill", slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def _record_unified(monkeypatch) -> list[dict]:
    recorded: list[dict] = []

    def recorder(q, k_cache, v_cache, out, cu_seqlens_q, seqused_k, block_table, max_seqlen_q, max_seqlen_k, scale):
        recorded.append({
            "q_shape": tuple(q.shape),
            "cu_seqlens_q": cu_seqlens_q.clone().tolist(),
            "seqused_k": seqused_k.clone().tolist(),
            "block_table": block_table.clone().tolist(),
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
        })
        out.zero_()

    monkeypatch.setattr(rocm_attn, "_aiter_unified_attention", recorder)
    return recorded


def _capture_paged(kv: KVManager, attn: AiterPagedAttentionManager, bs: int, span: int, walk: str = "decode"):
    planner = ResidentPlanner(
        "LLM", walks=(walk,), resources={"kv": kv, "attn": attn}, device=CPU, max_bs=bs, max_span=span,
    )
    bucket = BucketKey(walk, bs, bs * span)
    lease = SlotLease(slot=0, bucket=bucket)
    cap_rids = [100 + i for i in range(bs)]
    cap_segs = tuple(Segment(rid, "main", span) for rid in cap_rids)
    cap_step = SubmoduleStep(
        segments=cap_segs,
        steps={"kv": KVStep(segments=cap_segs), "attn": AttentionStep(segments=cap_segs, causal=True, verify=span > 1)},
    )
    cap_ctx = StepContext(request_ids=cap_rids, graph_walk=walk, slot=0, capture=True, slot_lease=lease)
    cap_ctx.plan_results["kv"] = kv.plan(cap_step.steps["kv"], cap_ctx)
    attn.plan(cap_step.steps["attn"], cap_ctx)
    captured = planner.capture_step(bucket, 0, cap_step)
    planner.gather(captured)
    if span > 1:
        kv.resident_settle(torch.full((bs,), span, dtype=torch.long))
    planner.commit_in_graph(captured)
    return planner, bucket, lease, captured


# --- AiterPagedAttentionManager resident decode / verify / repeats ----------------


def test_paged_plans_are_per_reader_and_capture_slot():
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=1)
    # A sibling needs the pool's lengths. The graph still supplies AITER's pages.
    captured.host_planned = True
    captured.lengths_only.add("kv")
    planner.gather(captured)
    assert bucket not in planner.host_plan_free
    assert (bucket, "kv") in planner.lengths_only
    ctx = StepContext(request_ids=[1, 2], graph_walk="decode", slot=0, capture=False, slot_lease=lease,
                      resident=planner)
    attn.plan(AttentionStep(causal=True), ctx)
    # A second slot must choose its plan independently of slot zero.
    captured.slot = 1
    captured.host_pages.clear()
    planner.gather(captured)
    assert captured.host_pages == {"kv"}
    assert (bucket, "kv") not in planner.lengths_only
    assert (bucket, 1) not in attn._graph_planned
    captured.slot = 0
    captured.host_pages.clear()
    planner.gather(captured)
    assert (bucket, "kv") not in planner.lengths_only


@pytest.mark.parametrize("fallback", ["read-only", "row-mismatch"])
def test_paged_host_fallback_revokes_repeats_and_graph_planning(fallback):
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=1)
    ctx = StepContext(request_ids=[1, 2], graph_walk="decode", slot=0, capture=False, slot_lease=lease,
                      resident=planner)
    step = AttentionStep(causal=True)
    assert attn.max_repeats(step, ctx) == ANY_REPEATS
    assert (bucket, 0) in attn._graph_planned

    if fallback == "read-only":
        captured.streams["kv"].reads = True
    else:
        captured.slots = captured.slots[:1]
    attn.resident_gather(captured)
    assert captured.host_planned and "kv" in captured.host_pages
    assert (bucket, 0) not in attn._graph_planned
    assert "decode" not in attn._repeat_walks
    assert attn.max_repeats(step, ctx) == 1


def test_paged_resident_decode_gathers_lengths_and_pages_across_page_crossings(monkeypatch):
    recorded = _record_unified(monkeypatch)
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    assert attn.resident_refusal() is None
    assert attn.resident_span() == 1

    # Before any capture on the walk, max_repeats must be 1 (matching FlashInfer).
    probe_ctx = StepContext(request_ids=[1, 2], graph_walk="decode", slot=0, capture=False)
    assert attn.max_repeats(AttentionStep(causal=True), probe_ctx) == 1

    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=1)
    assert bucket in planner.host_plan_free
    assert attn.max_repeats(AttentionStep(causal=True), probe_ctx) == ANY_REPEATS
    assert attn._repeat_walks["decode"] is True
    assert attn.max_repeats(AttentionStep(causal=False), probe_ctx) == 1
    assert attn.max_repeats(AttentionStep(causal=True, verify=True), probe_ctx) == 1

    real_rids = [1, 2]
    init_lens = [15, 30]  # page_size=16 -> step 1 crosses for rid=1, step 2 crosses for rid=2
    for rid, n in zip(real_rids, init_lens, strict=True):
        _prefill_kv(kv, rid, n)

    stager_calls = 0
    orig_copy = PinnedStager.copy_

    def count_attn_copy(self, dst, values, **kw):
        nonlocal stager_calls
        if self is attn._stager:
            stager_calls += 1
        return orig_copy(self, dst, values, **kw)

    monkeypatch.setattr(PinnedStager, "copy_", count_attn_copy)
    q = torch.zeros(2, cfg.num_qo_heads, cfg.head_dim, dtype=torch.bfloat16)
    layer = kv.layer_view(0)

    for step_idx in range(1, 4):
        segs = tuple(Segment(rid, "main", 1) for rid in real_rids)
        step = SubmoduleStep(
            segments=segs,
            steps={"kv": KVStep(segments=segs), "attn": AttentionStep(segments=segs, causal=True)},
        )
        rctx = StepContext(
            request_ids=real_rids, graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
        )
        assert kv.admit(step.steps["kv"], rctx).ok
        planner.plan(step, rctx)
        kv.plan(step.steps["kv"], rctx)
        attn.plan(step.steps["attn"], rctx)
        planner.flush(rctx.resident_plan)

        planner.gather(captured)
        attn.run(q, "main", layer)
        planner.commit_in_graph(captured)
        kv.commit(step.steps["kv"], rctx)
        planner.commit(step, rctx)

        call = recorded[-1]
        assert call["cu_seqlens_q"] == [0, 1, 2]
        assert call["max_seqlen_q"] == 1
        assert call["seqused_k"] == [n + step_idx for n in init_lens]
        for row, rid in enumerate(real_rids):
            pages = kv._streams[rid]["main"].page_indices
            n_live = (call["seqused_k"][row] + PAGE - 1) // PAGE
            assert call["block_table"][row][:n_live] == list(pages[:n_live])
            assert all(p == SINK_PAGE for p in call["block_table"][row][n_live:n_live + attn._pad_cols])

    assert stager_calls == 0, "host-plan-free decode replays must not stage attention plans on host"


def test_paged_resident_verify_span_3_full_and_partial_acceptance(monkeypatch):
    recorded = _record_unified(monkeypatch)
    span = 3
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, verify_span=span)
    assert attn.resident_span() == span

    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=span)
    assert bucket in planner.host_plan_free
    probe_ctx = StepContext(request_ids=[1, 2], graph_walk="decode", slot=0, capture=False)
    assert attn.max_repeats(AttentionStep(causal=True, verify=True), probe_ctx) == 1
    assert attn.max_repeats(AttentionStep(causal=True, verify=False), probe_ctx) == 1  # max_q == 3 > 1

    real_rids = [1, 2]
    lens = [14, 29]  # crosses 16-token pages under span=3
    for rid, n in zip(real_rids, lens, strict=True):
        _prefill_kv(kv, rid, n)

    q = torch.zeros(2 * span, cfg.num_qo_heads, cfg.head_dim, dtype=torch.bfloat16)
    layer = kv.layer_view(0)

    # Full acceptance [3, 3], then partial acceptance [1, 2], then verify next step sees exact settled lengths.
    for kept_vals in ([3, 3], [1, 2], [2, 3]):
        segs = tuple(Segment(rid, "main", span) for rid in real_rids)
        step = SubmoduleStep(
            segments=segs,
            steps={"kv": KVStep(segments=segs), "attn": AttentionStep(segments=segs, causal=True, verify=True)},
        )
        rctx = StepContext(
            request_ids=real_rids, graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
        )
        assert kv.admit(step.steps["kv"], rctx).ok
        planner.plan(step, rctx)
        kv.plan(step.steps["kv"], rctx)
        attn.plan(step.steps["attn"], rctx)
        planner.flush(rctx.resident_plan)

        planner.gather(captured)
        attn.run(q, "main", layer)
        kv.resident_settle(torch.tensor(kept_vals, dtype=torch.long))
        planner.commit_in_graph(captured)
        kv.commit(step.steps["kv"], rctx)
        planner.commit(step, rctx)

        call = recorded[-1]
        assert call["cu_seqlens_q"] == [0, span, 2 * span]
        assert call["max_seqlen_q"] == 2 * span
        assert call["seqused_k"] == [n + span for n in lens]
        for row, rid in enumerate(real_rids):
            pages = kv._streams[rid]["main"].page_indices
            n_live = (call["seqused_k"][row] + PAGE - 1) // PAGE
            assert call["block_table"][row][:n_live] == list(pages[:n_live])
            assert all(p == SINK_PAGE for p in call["block_table"][row][n_live:n_live + attn._pad_cols])

        for idx, (rid, kept) in enumerate(zip(real_rids, kept_vals, strict=True)):
            kv.correct_len(rid, "main", kept - span)
            lens[idx] += kept


def test_paged_resident_decode_repeats_3_each_replay_sees_own_length(monkeypatch):
    recorded = _record_unified(monkeypatch)
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=1)
    assert bucket in planner.host_plan_free

    real_rids = [1, 2]
    init_lens = [15, 30]
    for rid, n in zip(real_rids, init_lens, strict=True):
        _prefill_kv(kv, rid, n)

    segs = tuple(Segment(rid, "main", 1) for rid in real_rids)
    step = SubmoduleStep(
        segments=segs,
        steps={"kv": KVStep(segments=segs), "attn": AttentionStep(segments=segs, causal=True)},
    )
    rctx = StepContext(
        request_ids=real_rids, graph_walk="decode", slot=0, capture=False, slot_lease=lease,
        resident=planner, repeats=3,
    )
    assert kv.admit(step.steps["kv"], rctx).ok
    planner.plan(step, rctx)
    kv.plan(step.steps["kv"], rctx)
    attn.plan(step.steps["attn"], rctx)
    planner.flush(rctx.resident_plan)

    q = torch.zeros(2, cfg.num_qo_heads, cfg.head_dim, dtype=torch.bfloat16)
    layer = kv.layer_view(0)

    # 3 replays with zero host work in between: each replay must observe its own incremented length and pages.
    for rep in range(1, 4):
        planner.gather(captured)
        attn.run(q, "main", layer)
        planner.commit_in_graph(captured)
        call = recorded[-1]
        assert call["seqused_k"] == [n + rep for n in init_lens]
        assert call["cu_seqlens_q"] == [0, 1, 2]
        for row, rid in enumerate(real_rids):
            pages = kv._streams[rid]["main"].page_indices
            n_live = (call["seqused_k"][row] + PAGE - 1) // PAGE
            assert call["block_table"][row][:n_live] == list(pages[:n_live])
            assert all(p == SINK_PAGE for p in call["block_table"][row][n_live:n_live + attn._pad_cols])

    kv.commit(step.steps["kv"], rctx)
    planner.commit(step, rctx)


def test_captured_non_decode_bucket_keeps_static_max_q_across_layouts():
    """A 2-row 6-token non-decode bucket must derive the same static max_seqlen_q (6)
    for both uniform [0, 3, 6] and non-uniform [0, 2, 6] query layouts without crashing _check_kind."""
    cfg, _ = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    bucket = BucketKey("decode", bs=2, num_tokens=6)
    lease = SlotLease(slot=0, bucket=bucket)

    def _plan(spans):
        views = [
            SequenceView(request_id=i, label="main", page_idxs=[i + 1], length=span, to_compute=span)
            for i, span in enumerate(spans)
        ]
        ctx = StepContext(request_ids=[0, 1], graph_walk="decode", slot=0, capture=False, slot_lease=lease)
        ctx.plan_results = {
            "kv": KVPlanOutputs({"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, PAGE), views=views)})
        }
        attn.plan(AttentionStep(causal=True), ctx)
        return attn._current_plans["main"]

    uniform = _plan([3, 3])
    assert uniform.cu_seqlens_q.tolist() == [0, 3, 6]
    assert uniform.max_seqlen_q == 6

    non_uniform = _plan([2, 4])
    assert non_uniform.cu_seqlens_q.tolist() == [0, 2, 6]
    assert non_uniform.max_seqlen_q == 6


def test_paged_resident_gather_masks_poisoned_tail_pages_on_recycled_short_row(monkeypatch):
    """Recycled long->short resident rows can leave stale page IDs past a short row's live
    page count; _gather_resident_staged must fill the tail tile with SINK_PAGE."""
    recorded = _record_unified(monkeypatch)
    cfg, kv = _make_kv(max_seq_len=128, max_num_pages=64, page_size=16)
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg)
    planner, bucket, lease, captured = _capture_paged(kv, attn, bs=2, span=1)
    assert bucket in planner.host_plan_free

    # Run a long request (50 tokens -> 4 pages) in slot row 0, then release it and recycle
    # the resident slot for a short request (5 tokens -> 1 page), poisoning stale tail columns.
    _prefill_kv(kv, 1, 50)
    _prefill_kv(kv, 2, 20)
    q = torch.zeros(2, cfg.num_qo_heads, cfg.head_dim, dtype=torch.bfloat16)
    layer = kv.layer_view(0)

    def _run_step(rids):
        segs = tuple(Segment(rid, "main", 1) for rid in rids)
        step = SubmoduleStep(
            segments=segs,
            steps={"kv": KVStep(segments=segs), "attn": AttentionStep(segments=segs, causal=True)},
        )
        rctx = StepContext(
            request_ids=rids, graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
        )
        assert kv.admit(step.steps["kv"], rctx).ok
        planner.plan(step, rctx)
        kv.plan(step.steps["kv"], rctx)
        attn.plan(step.steps["attn"], rctx)
        planner.flush(rctx.resident_plan)
        planner.gather(captured)
        attn.run(q, "main", layer)
        planner.commit_in_graph(captured)
        kv.commit(step.steps["kv"], rctx)
        planner.commit(step, rctx)
        return rctx.resident_plan

    long_plan = _run_step([1, 2])
    recycled_slot = int(long_plan.slots[0])

    # Release rid 1 and poison the resident block table tail for that slot.
    planner.release(1)
    kv.remove_request(1)
    table = captured.block_tables["kv"]
    assert table.view is not None
    table.view[recycled_slot, 1:].fill_(999)

    # Short request (5 tokens + 1 decode token = 6 -> 1 page) takes the recycled slot.
    _prefill_kv(kv, 3, 5)
    short_plan = _run_step([3, 2])
    assert int(short_plan.slots[0]) == recycled_slot
    # Confirm the resident table itself still held poisoned tail entries after the short prefix write.
    assert table.view[recycled_slot, 2].item() == 999

    call = recorded[-1]
    assert call["seqused_k"][0] == 6
    live_pages = kv._streams[3]["main"].page_indices
    assert len(live_pages) == 1
    assert call["block_table"][0][:1] == list(live_pages)
    assert all(p == SINK_PAGE for p in call["block_table"][0][1:1 + attn._pad_cols]), (
        f"stale page IDs leaked into staged tail: {call['block_table'][0]}"
    )


# --- AiterCrossManager resident planning ----------------------------


class _HostPlannedOwner(ResidentHooks):
    """An attention sharing the context pool that needs only lengths on the host."""

    def depends_on(self):
        return {"cross_kv"}

    def resident_refusal(self) -> str | None:
        return None

    def resident_gather(self, step) -> None:
        step.host_planned = True
        step.lengths_only.add("cross_kv")


def _setup_cross(
    *,
    ctx_span: int = 0,
    query_span: int = 1,
    extra_owner: ResidentHooks | None = None,
):
    q_cfg, q_kv = _make_kv("kv")
    ctx_cfg, ctx_kv = _make_kv("cross_kv")
    cross = AiterCrossManager("cross_kv", "kv", "context", CPU, torch.bfloat16, ctx_cfg)
    assert cross.resident_refusal() is None
    resources = {"kv": q_kv, "cross_kv": ctx_kv, "cross_attn": cross}
    if extra_owner is not None:
        resources["self_attn"] = extra_owner
    bs = 2
    planner = ResidentPlanner(
        "decoder", walks=("decode",), resources=resources, device=CPU, max_bs=bs, max_span=query_span,
    )
    bucket = BucketKey("decode", bs, bs * query_span)
    lease = SlotLease(slot=0, bucket=bucket)
    cap_rids = [100, 101]
    q_segs = tuple(Segment(rid, "main", query_span) for rid in cap_rids)
    c_segs = tuple(Segment(rid, "context", ctx_span) for rid in cap_rids)
    cap_step = SubmoduleStep(
        segments=q_segs,
        steps={
            "kv": KVStep(segments=q_segs),
            "cross_kv": KVStep(segments=c_segs),
            "cross_attn": AttentionStep(segments=q_segs, causal=False),
        },
    )
    if extra_owner is not None:
        cap_step.steps["self_attn"] = AttentionStep(segments=q_segs, causal=False)
    cap_ctx = StepContext(request_ids=cap_rids, graph_walk="decode", slot=0, capture=True, slot_lease=lease)
    cap_ctx.plan_results["kv"] = q_kv.plan(cap_step.steps["kv"], cap_ctx)
    cap_ctx.plan_results["cross_kv"] = ctx_kv.plan(cap_step.steps["cross_kv"], cap_ctx)
    cross.plan(cap_step.steps["cross_attn"], cap_ctx)
    captured = planner.capture_step(bucket, 0, cap_step)
    planner.gather(captured)
    if query_span > 1:
        q_kv.resident_settle(torch.full((bs,), query_span, dtype=torch.long))
    planner.commit_in_graph(captured)
    return q_kv, ctx_kv, cross, planner, bucket, lease, captured


@pytest.mark.parametrize(
    ("query_span", "force_host_planned"),
    [(1, True), (2, False)],
    ids=["other-owner-host-planned", "query-span-2"],
)
def test_cross_resident_plans_only_the_reads_requiring_host_pages(query_span, force_host_planned):
    q_kv, ctx_kv, cross, planner, bucket, lease, captured = _setup_cross(
        query_span=query_span,
        extra_owner=_HostPlannedOwner() if force_host_planned else None,
    )
    assert bucket not in planner.host_plan_free

    _prefill_kv(ctx_kv, 1, 25, label="context")
    q_kv.ingest_request(1, KVReqConfig())

    r_segs = (Segment(1, "main", query_span), Segment(101, "main", query_span))
    c_segs = (Segment(1, "context", 0), Segment(101, "context", 0))
    step = SubmoduleStep(
        segments=r_segs,
        steps={
            "kv": KVStep(segments=r_segs),
            "cross_kv": KVStep(segments=c_segs),
            "cross_attn": AttentionStep(segments=r_segs, causal=False),
        },
    )
    rctx = StepContext(
        request_ids=[1], graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
    )
    rctx.set_padded_rids([1, 101])
    assert q_kv.admit(step.steps["kv"], rctx).ok
    assert ctx_kv.admit(step.steps["cross_kv"], rctx).ok
    planner.plan(step, rctx)
    rctx.plan_results["kv"] = q_kv.plan(step.steps["kv"], rctx)
    rctx.plan_results["cross_kv"] = ctx_kv.plan(step.steps["cross_kv"], rctx)

    if force_host_planned:
        assert (bucket, "cross_kv") in planner.lengths_only
        assert rctx.plan_results["cross_kv"]["context"].cpu_indptrs.paged_kv_indices.numel() == 0
    else:
        assert "cross_kv" in captured.host_pages
    cross.plan(step.steps["cross_attn"], rctx)
    planner.flush(rctx.resident_plan)
    planner.gather(captured)
    staged = cross._current_plans["main"]
    expected_rows = 2 * query_span
    assert staged.cu_seqlens_q.tolist() == list(range(expected_rows + 1))
    assert staged.seqused_k.tolist() == [25] * query_span + [1] * query_span
    ctx_pages = ctx_kv._streams[1]["context"].page_indices
    for row in range(query_span):
        assert staged.block_table[row, : len(ctx_pages)].tolist() == list(ctx_pages)


def test_cross_resident_appending_context_stream_is_host_planned_and_refuses_repeats():
    """An appending context stream (span > 0) must mark the bucket
    host-planned and refuse repeats so replay 2+ cannot reuse stale context lengths/addresses."""
    _, _, cross, planner, bucket, lease, _ = _setup_cross(ctx_span=1, query_span=1)
    assert bucket not in planner.host_plan_free
    probe_ctx = StepContext(
        request_ids=[100, 101], graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
    )
    assert cross.max_repeats(AttentionStep(causal=False), probe_ctx) == 1
    walk_only_ctx = StepContext(request_ids=[100, 101], graph_walk="decode", slot=0, capture=False)
    assert cross.max_repeats(AttentionStep(causal=False), walk_only_ctx) == 1


def test_cross_recapture_with_incompatible_rows_revokes_graph_planning():
    _, _, cross, _, bucket, _, captured = _setup_cross()
    assert (bucket, 0) in cross._graph_planned
    captured.slots = captured.slots[:1]
    cross.resident_gather(captured)
    assert captured.host_planned and "cross_kv" in captured.host_pages
    assert (bucket, 0) not in cross._graph_planned
    assert cross.max_repeats(AttentionStep(causal=False), SimpleNamespace(graph_walk="decode")) == 1


def test_cross_resident_readonly_context_is_host_plan_free_and_clamps_padding(monkeypatch):
    recorded = _record_unified(monkeypatch)
    q_kv, ctx_kv, cross, planner, bucket, lease, captured = _setup_cross(ctx_span=0, query_span=1)
    assert bucket in planner.host_plan_free
    probe_ctx = StepContext(
        request_ids=[100, 101], graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
    )
    assert cross.max_repeats(AttentionStep(causal=False), probe_ctx) == ANY_REPEATS

    _prefill_kv(ctx_kv, 1, 25, label="context")
    q_kv.ingest_request(1, KVReqConfig())

    r_segs = (Segment(1, "main", 1),)
    c_segs = (Segment(1, "context", 0),)
    step = SubmoduleStep(
        segments=r_segs,
        steps={
            "kv": KVStep(segments=r_segs),
            "cross_kv": KVStep(segments=c_segs),
            "cross_attn": AttentionStep(segments=r_segs, causal=False),
        },
    )
    rctx = StepContext(
        request_ids=[1], graph_walk="decode", slot=0, capture=False, slot_lease=lease, resident=planner,
    )
    assert q_kv.admit(step.steps["kv"], rctx).ok
    planner.plan(step, rctx)
    q_kv.plan(step.steps["kv"], rctx)
    ctx_kv.plan(step.steps["cross_kv"], rctx)
    cross.plan(step.steps["cross_attn"], rctx)
    planner.flush(rctx.resident_plan)

    planner.gather(captured)
    q = torch.zeros(2, 8, 64, dtype=torch.bfloat16)
    cross.run(q, "main", ctx_kv.layer_view(0))
    planner.commit_in_graph(captured)

    call = recorded[-1]
    assert call["seqused_k"] == [25, 1]
    assert call["cu_seqlens_q"] == [0, 1, 2]
    ctx_pages = ctx_kv._streams[1]["context"].page_indices
    assert call["block_table"][0][: len(ctx_pages)] == list(ctx_pages)


# --- Engine._plan_verify_ahead refuses lag-2 on AITER -------------------------


@pytest.mark.parametrize("optional", [True, False], ids=["mode-auto", "mode-async"])
def test_aiter_verify_refuses_lag2_plan_ahead_while_keeping_lag1_resident_verify(optional, caplog):
    cfg, kv = _make_kv()
    attn = AiterPagedAttentionManager("kv", CPU, torch.bfloat16, cfg, verify_span=4)
    planner, bucket, _, _ = _capture_paged(kv, attn, bs=2, span=4)
    # Lag-1 resident verify still works and is host-plan-free.
    assert bucket in planner.host_plan_free
    assert planner.host_planned("decode") == []

    stub_kv = _StubKV()
    run = RewindRun(_handle(kv=stub_kv), stub_kv)
    held: list[str] = []
    mgmt = SimpleNamespace(
        submodule=SimpleNamespace(
            reads_loopback=lambda walk: walk == "decode",
            device_loopback=SimpleNamespace(signal="text_inputs"),
            verify_ahead_optional=optional,
        ),
        joint_comm_group=SimpleNamespace(agree=list),
        resident=planner,
        accelerator_graph_runner=SimpleNamespace(max_batch_size_for=lambda walk: 2, dropped_buckets=[]),
    )
    runtime = SimpleNamespace(
        get_consumed_edges=lambda src, dst, walk: {("text_inputs", dst)},
        hold_synchronous=held.append,
        schedules_tp_serially=lambda node: False,
    )
    engine = SimpleNamespace(
        _verify_cuts={"LLM": SimpleNamespace(walk="decode", runs=(run,), ahead=True)},
        _submodules={"LLM": mgmt},
        _graph_runtime=runtime,
    )

    if optional:
        with caplog.at_level("INFO", logger="mstar.engine.engine"):
            Engine._plan_verify_ahead(engine)
        assert run.lag == 1
        assert not engine._verify_cuts["LLM"].ahead
        assert held == ["LLM"]
        assert "AITER verify" in caplog.text
    else:
        with pytest.raises(RuntimeError, match="AITER verify"):
            Engine._plan_verify_ahead(engine)
        assert run.lag == 1


# --- RewindRun ROCm event lifecycle (lag 1, eager, lag 2) --------------


class _FakeEvent:
    def __init__(self, external: bool = False):
        self.external = external
        self.records = 0
        self.syncs = 0

    def record(self) -> None:
        self.records += 1

    def synchronize(self) -> None:
        self.syncs += 1


def _install_fake_events(monkeypatch, platform):
    events: list[_FakeEvent] = []
    monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)

    def make_event(external: bool = False):
        ev = _FakeEvent(external=external)
        events.append(ev)
        return ev

    monkeypatch.setattr(torch.cuda, "Event", make_event)

    orig_init = _CountTable.__init__

    def cpu_event_init(self, rows: int, ranks: int, device: torch.device):
        orig_init(self, rows, ranks, device)
        # On CPU CI device is cpu so orig_init leaves landed=None; attach our fake cuda Event
        # using the real external_event flag derived from current_platform.supports_external_capture_events().
        self.landed = torch.cuda.Event(external=self.external_event)

    monkeypatch.setattr(_CountTable, "__init__", cpu_event_init)
    return events


def _verify_ctx(rids, *, capture: bool = False, lease: SlotLease | None = None):
    return SimpleNamespace(
        request_ids=rids,
        capture=capture,
        replays=False,
        repeats=1,
        resident=None,
        slot_lease=lease,
        is_real_row=lambda rid: rid >= 0,
        walk_of=lambda rid: "decode",
    )


@pytest.mark.parametrize(
    ("platform", "expect_external"),
    [(RocmPlatform(), False), (CudaPlatform(), True)],
    ids=["rocm", "cuda"],
)
def test_rewind_run_event_recording_across_lag1_eager_and_lag2(monkeypatch, platform, expect_external):
    """Verify RewindRun records events at commit on platforms without external capture events
    (ROCm) and never during capture, across lag-1 leased replays, eager steps, and lag-2."""
    events = _install_fake_events(monkeypatch, platform)
    capturing = {"flag": False}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["flag"])

    kv = _StubKV()
    handle = _handle(kv=kv)
    run = RewindRun(handle, kv, lag=1)
    segs = (Segment(1, "main", 4), Segment(2, "main", 4))
    handle._segments = segs
    declared = ArrayStep(verify=True)
    bucket = BucketKey("decode", 2, 8)
    lease = SlotLease(slot=0, bucket=bucket)

    # 1. Capture (lag 1): ROCm must NEVER record during capture; CUDA records inside settle.
    capturing["flag"] = True
    cap_ctx = _verify_ctx([1, 2], capture=True, lease=lease)
    run.begin(declared, segs, cap_ctx)
    slot_table = run._table
    assert slot_table.external_event is expect_external
    assert slot_table.landed.external is expect_external
    run.settle(torch.tensor([2, 3], dtype=torch.long))
    assert slot_table.landed.records == (1 if expect_external else 0)
    run.end(cap_ctx)
    run.commit(cap_ctx)
    assert slot_table.landed.records == (1 if expect_external else 0)

    # 2. Lag-1 leased replays (both whole-graph and piecewise pass a bucketed SlotLease):
    # Graph replay performs the D2H in-graph without Python calling settle; commit records on ROCm only.
    capturing["flag"] = False
    for _ in range(2):  # two consecutive leased replays
        before = slot_table.landed.records
        rep_ctx = _verify_ctx([1, 2], capture=False, lease=lease)
        run.begin(declared, segs, rep_ctx)
        slot_table.host[1:3].copy_(torch.tensor([3, 2], dtype=torch.int64))
        run.commit(rep_ctx)
        assert slot_table.landed.records == before + (0 if expect_external else 1)
        corr = kv.corrections[-1]
        assert corr.delta(1) == -1
        assert corr.delta(2) == -2
        assert slot_table.landed.syncs >= 1

    # 3. Eager step (both slot_lease=None and SlotLease with bucket=None):
    # settle records once on both platforms, and commit must NOT double-record.
    for eager_lease in (None, SlotLease(slot=0, bucket=None)):
        eager_ctx = _verify_ctx([1, 2], capture=False, lease=eager_lease)
        run.begin(declared, segs, eager_ctx)
        eager_table = run._table
        before = eager_table.landed.records
        run.settle(torch.tensor([4, 1], dtype=torch.long))
        assert eager_table.landed.records == before + 1
        run.end(eager_ctx)
        run.commit(eager_ctx)
        assert eager_table.landed.records == before + 1, "eager commit must not double-record"

    # 4. Lag 2: capture records nothing on ROCm; replay commit copies into a fresh landed table
    # and records that landed table's event (not the slot table's).
    kv2 = _StubKV()
    handle2 = _handle(kv=kv2)
    handle2._segments = segs
    run2 = RewindRun(handle2, kv2, lag=2)
    capturing["flag"] = True
    run2.begin(declared, segs, cap_ctx)
    slot2 = run2._table
    run2.settle(torch.tensor([2, 2], dtype=torch.long))
    assert slot2.landed.records == (1 if expect_external else 0)
    run2.end(cap_ctx)
    run2.commit(cap_ctx)

    capturing["flag"] = False
    rep2_ctx = _verify_ctx([1, 2], capture=False, lease=lease)
    rep2_ctx.resident = object()
    slot2_before = slot2.landed.records
    events_before = len(events)
    run2.begin(declared, segs, rep2_ctx)
    slot2.staging[:2].copy_(torch.tensor([1, 4], dtype=torch.int64))
    run2.commit(rep2_ctx)
    assert slot2.landed.records == slot2_before, "lag-2 commit records on landed table, not slot table"
    assert len(events) == events_before + 1
    landed_ev = events[-1]
    assert landed_ev.records == 1
    corr2 = kv2.corrections[-1]
    assert corr2.delta(1) == -3 and corr2.delta(2) == 0
    assert landed_ev.syncs == 1
