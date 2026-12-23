"""rel_bias attention: verify steps on the decode launch, captured replays, and resident gathers."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from flashinfer_reference import reference_flashinfer
from test_grouped_kv_verify import (  # noqa: F401  the fixture swaps the platform for the CPU's
    _cpu_and_stub_transfer,
    _GatheringDecode,
)

from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep
from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVReqConfig, KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.step import BucketKey, SlotLease


def _rel_bias_manager(*, window: int | None = None, page: int = 16, **kwargs) -> RelBiasAttentionManager:
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 24
    if window is not None:
        cfg.keep_window(window, (1,), verify_span=8)
    return RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.float32, kv_config=cfg,
        position_bias=24, sinks=True, sliding_window=window, layers=(1,) if window else None, **kwargs,
    )


def test_a_resident_capture_gathers_no_attention_its_walk_does_not_declare():
    """A rel-bias read on prefill alone (`Read.walks`) has no step on a resident decode over its pool, whose capture
    warms no plan image of it: the decode's gather leaves it out, as the runner's plan does (`StepRunner._keys_for`)."""
    from mstar.engine.resources.resident import build_planner
    from mstar.engine.resources.step import SubmoduleStep

    cpu, attn = torch.device("cpu"), _rel_bias_manager()
    kv = KVManager(cfg=attn._kv_config, name="kv", joint_comm_group=None, transfer_engine_info=None, device=cpu,
                   dtype=torch.float32)
    kv._cg_max_seq_len = 64
    planner, why = build_planner("n", {"decode"}, {"kv": kv, "attn": attn}, {}, cpu, max_bs=2)
    assert planner is not None, why
    segments = (Segment(-1, "main", 1), Segment(-2, "main", 1))
    step = SubmoduleStep(steps={"kv": KVStep(segments=segments)}, segments=list(segments))
    with planner.recording(planner.capture_step(BucketKey("decode", bs=2, num_tokens=2), 0, step)):
        pass


def _rel_plan_outputs(rows, page: int, group: int) -> KVPlanOutputs:
    views = [SequenceView(f"r{i}", "main", pages, stored + span, span) for i, (pages, stored, span) in enumerate(rows)]
    out = KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page), views=views)
    empty = KVPlanOutput(cpu_indptrs=build_paged_indptrs([], page), views=[])
    if group == 0:
        return KVPlanOutputs({"main": out})
    return KVPlanOutputs({"main": empty}, later_groups=({"main": out},))


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("verify", [False, True])
def test_rel_bias_manager_runs_verify_steps_on_the_decode_launch(monkeypatch, captured, verify):
    """A verify step's rows of 8 queries run vLLM's decode launch in the split its plan gives for the rows and their
    most queries, as a decode step's do; the same rows in a step that isn't a verify run as a prompt step's (on vLLM's
    Triton kernel here, without tml-fa4)."""
    from mstar.engine.resources.attn import rel_bias

    page = 16
    manager = _rel_bias_manager(window=None, page=page, verify_span=8, decode=True)
    rows = [([1, 2, 3, 4], 40, 8), ([5, 6, 7, 8], 50, 8)]
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=2, num_tokens=16)) if captured else None
    ctx = StepContext(
        request_ids=("r0", "r1"), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _rel_plan_outputs(rows, page, 0)}, slot_lease=lease,
    )
    planned = []
    monkeypatch.setattr(rel_bias, "plan_decode_attention", lambda *args: planned.append(args[1:3]) or 4)
    manager.plan(AttentionStep(causal=True, verify=verify), ctx)

    plan = manager._current_plans["main"]
    assert plan.single is False
    if verify:
        assert (plan.kernel, plan.splits, plan.max_query_len, planned) == (rel_bias._Kernel.DECODE, 4, 8, [(2, 8)])
    else:
        assert (plan.kernel, plan.splits, planned) == (rel_bias._Kernel.TRITON, 1, [])

    recorded = {}
    monkeypatch.setattr(rel_bias, "rel_decode_attention", lambda *args, **kwargs: recorded.update(kwargs))
    monkeypatch.setattr(rel_bias, "triton_prefill", lambda q, *args: recorded.update(max_query_len=args[3]) or q)
    layer = torch.zeros(16, 2, page, 8, 64)
    q = torch.zeros(16, 24, 64)
    manager.run(q, kv_cache_layer=layer, bias_logits=torch.zeros(16 + 128, 24, 24 + 256), sinks=torch.zeros(16, 24))
    assert recorded["max_query_len"] == (8 if verify or not captured else 16)
    if verify:
        assert recorded["num_splits"] == 4

    if captured:
        # the bucket's verify steps run on the decode launch and its other steps on Triton, so a capture of one refuses
        # a replay of the other
        with pytest.raises(RuntimeError, match="single_query_rows, kernel, splits"):
            manager.plan(AttentionStep(causal=True, verify=not verify), ctx)


def _plan_rel(manager: RelBiasAttentionManager, rows, *, verify: bool = False, lease: SlotLease | None = None):
    """``manager``'s plan of ``rows`` (pages, stored, span) on its first group's label."""
    ctx = StepContext(
        request_ids=tuple(f"r{i}" for i in range(len(rows))), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _rel_plan_outputs(rows, manager._page_size, 0)}, slot_lease=lease,
    )
    manager.plan(AttentionStep(causal=True, verify=verify), ctx)
    return manager._current_plans["main"]


@pytest.mark.parametrize("fa4", [False, True])
def test_a_captured_rel_bias_step_replays_rows_its_launch_and_verify_span_cover(monkeypatch, fa4):
    """A verify bucket of two rows of 8 queries, its verify span, captures vLLM's Triton kernel over 8 queries a row, or
    tml-fa4's launch, which covers any of the bucket's tokens a row. A verify replay whose rows hold 15 and 1 is refused
    on either: its first block passes the span the KV pool keeps a window's pages for. Those rows in a step that isn't
    a verify are refused where the Triton launch would leave queries unwritten, and replay tml-fa4's."""
    from mstar.engine.resources.attn import rel_bias

    monkeypatch.setattr(rel_bias, "plan_attention", lambda *args: (1, False))
    manager = _rel_bias_manager(verify_span=8, fa4=object() if fa4 else None)
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=2, num_tokens=16))
    rows = [([1], 0, 15), ([2], 0, 1)]
    _plan_rel(manager, [([1], 0, 8), ([2], 0, 8)], verify=True, lease=lease)
    with pytest.raises(RuntimeError, match="a verify row of 15 queries, and a verify block holds 1 to verify_span 8"):
        _plan_rel(manager, rows, verify=True, lease=lease)
    if fa4:
        plan = _plan_rel(manager, rows, lease=lease)
        assert plan.kernel is rel_bias._Kernel.FA4 and plan.staged.max_seqlen_q == 16
    else:
        with pytest.raises(RuntimeError, match="a row of 15 queries, and its captured launch covers 8 a row"):
            _plan_rel(manager, rows, lease=lease)


@pytest.mark.parametrize(("sms", "q_len", "route"), [
    (148, 1, ("DECODE", 1)),
    (80, 1, ("DECODE", 1)),
    (148, 25, ("TRITON", 1)),
])
def test_rel_bias_decode_rows_take_the_route_of_the_devices_split_plan(monkeypatch, sms, q_len, route):
    """64 rows over 8 KV heads of a full layer: `plan_decode_attention` clamps full-layer splits to at least 1
    whenever `decode_tile_fits` holds (on both 148 and 80 SMs), and returns 0 — routing to vLLM's Triton kernel —
    when `q_len * group` exceeds the decode tile."""
    from mstar.engine.resources.attn import rel_bias_vllm

    monkeypatch.setattr(rel_bias_vllm, "_num_sms", lambda device: sms)
    plan = _plan_rel(_rel_bias_manager(decode=True), [([1 + i % 63] * q_len, 3, q_len) for i in range(64)])
    assert (plan.kernel.name, plan.splits) == route


def test_vllms_triton_kernel_refuses_a_query_group_its_tile_does_not_hold(monkeypatch):
    """vLLM's Triton kernel holds a token's query heads in a tile of 128 rows: on an NVIDIA GPU, 128 query heads over
    one KV head run on it and 256 are refused at load."""
    from types import SimpleNamespace

    from mstar.engine.resources.attn import rel_bias
    from mstar.engine.resources.attn.config import PrefillBackend

    monkeypatch.setattr(rel_bias, "current_platform", SimpleNamespace(cuda_capability=lambda device=None: (9, 0)))
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    assert rel_bias.triton_refusal(cpu, 128, bf16, 1024, 128) is None
    with pytest.raises(ValueError, match="in a tile of 128 rows, not 256 of them"):
        rel_bias.resolve_prefill_backend(PrefillBackend.TRITON, "attn", cpu, 128, bf16, 1024, None, 256)


@pytest.mark.parametrize("captured", [False, True])
def test_a_rel_bias_row_with_no_pages_holds_no_keys(captured):
    """A row with no pages (a bucket's padding) holds no keys, as vLLM pads its rows, so no kernel reads its table: in
    64-token pages vLLM's decode kernel reads a key block's two pages, where a key of the sink page would have it read
    a stale second entry past the one sink entry its table holds."""
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=2, num_tokens=16)) if captured else None
    plan = _plan_rel(_rel_bias_manager(page=64, verify_span=8), [([1, 2], 70, 8), ([], 0, 0)], verify=True,
                     lease=lease)
    assert plan.staged.seqused_k.tolist() == [78, 0]


def test_a_pool_drops_its_page_ids_where_a_rel_bias_attention_reads_them_in_the_graph(monkeypatch):
    """A resident one-token capture over a pool of two groups, whose first group's decode builds its page arrays in the
    graph. A rel-bias attention over the window group fills its plan in the graph (`resident_gather`), so the pool's
    plan holds the lengths alone, and the rel-bias plans nothing of it."""
    from mstar.engine.resources.base import CGSlotKey
    from mstar.engine.resources.resident import build_planner
    from mstar.engine.resources.step import SubmoduleStep

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    cpu, page, window, span = torch.device("cpu"), 16, 64, 4
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, num_qo_heads=24, max_seq_len=512,
                        max_num_pages=64, page_size=page)
    cfg.keep_window(window, (1,), verify_span=span)
    info = EngineResourceInfo(device=cpu, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    # over the first group, the layers no window is kept for
    full = AttentionManager.build(AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv")), info)
    attn = RelBiasAttentionManager(kv_cache="kv", device=cpu, dtype=torch.bfloat16, kv_config=cfg,
                                   position_bias=24, sinks=True, sliding_window=window, layers=(1,),
                                   verify_span=span)
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None, device=cpu,
                   dtype=torch.bfloat16)
    kv._cg_max_seq_len = 64
    planner, why = build_planner("n", {"decode"}, {"kv": kv, "full": full, "attn": attn}, {}, cpu, max_bs=2)
    assert planner is not None, why
    for rid, n in ((1, 40), (2, 20)):
        kv.ingest_request(rid, KVReqConfig())
        prompt = KVStep(segments=(Segment(rid, "main", n),))
        ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
        assert kv.admit(prompt, ctx).ok
        kv.plan(prompt, ctx)
        kv.commit(prompt, ctx)

    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)
    segments = (Segment(1, "main", 1), Segment(2, "main", 1))
    steps = {"kv": KVStep(segments=segments), "full": AttentionStep(causal=True),
             "attn": AttentionStep(causal=True)}
    step = SubmoduleStep(steps=steps, segments=list(segments))
    ctx = StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=False, slot_lease=lease)
    ctx.set_padded_rids((1, 2))
    assert kv.admit(steps["kv"], ctx).ok
    # the capture's first plan, on the host, then its recording
    first = StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=True, slot_lease=lease)
    first.plan_results["kv"] = kv.plan(steps["kv"], first)
    full.plan(steps["full"], first)
    attn.plan(steps["attn"], first)
    decode = full._cg_plan_states[CGSlotKey(bucket=bucket, slot=0, label="main")] = _GatheringDecode()
    with planner.recording(planner.capture_step(bucket, 0, step)):
        pass

    # a replay's plan
    ctx.resident = planner
    attn._current_plans.clear()
    planner.plan(step, ctx)
    ctx.plan_results["kv"] = kv.plan(steps["kv"], ctx)
    full.plan(steps["full"], ctx)
    attn.plan(steps["attn"], ctx)
    assert decode.planned == ["lengths"] and not attn._current_plans
