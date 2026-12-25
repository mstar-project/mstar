"""rel_bias attention: the kernel each step's rows run on, and the rows a captured step replays."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_grouped_kv_verify import (  # noqa: F401  the fixture swaps the platform for the CPU's
    _cpu_and_stub_transfer,
)

from mstar.engine.resources import StepContext
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.attn.rel_bias import RelBiasAttentionManager
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.platforms import CpuPlatform


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)


def _rel_bias_manager(*, window: int | None = None, page: int = 16, **kwargs) -> RelBiasAttentionManager:
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, max_seq_len=512, max_num_pages=64, page_size=page)
    cfg.num_qo_heads = 24
    if window is not None:
        cfg.keep_window(window, (1,))
    return RelBiasAttentionManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.float32, kv_config=cfg,
        position_bias=24, sinks=True, sliding_window=window, layers=(1,) if window else None, **kwargs,
    )


def _rel_plan_outputs(rows, page: int, group: int) -> KVPlanOutputs:
    views = [SequenceView(f"r{i}", "main", pages, stored + span, span) for i, (pages, stored, span) in enumerate(rows)]
    out = KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page), views=views)
    empty = KVPlanOutput(cpu_indptrs=build_paged_indptrs([], page), views=[])
    if group == 0:
        return KVPlanOutputs({"main": out})
    return KVPlanOutputs({"main": empty}, later_groups=({"main": out},))


def _plan_rel(manager: RelBiasAttentionManager, rows, *, lease: SlotLease | None = None):
    """``manager``'s plan of ``rows`` (pages, stored, span) on its first group's label."""
    ctx = StepContext(
        request_ids=tuple(f"r{i}" for i in range(len(rows))), graph_walk="decode", slot=0, capture=False,
        plan_results={"kv": _rel_plan_outputs(rows, manager._page_size, 0)}, slot_lease=lease,
    )
    manager.plan(AttentionStep(causal=True), ctx)
    return manager._current_plans["main"]


@pytest.mark.parametrize("fa4", [False, True])
def test_a_captured_rel_bias_step_replays_rows_its_launch_covers(monkeypatch, fa4):
    """A bucket of two rows and 16 tokens captured at 8 queries a row replays 15 and 1: its launch, vLLM's Triton
    kernel's or tml-fa4's, covers any of the bucket's tokens a row."""
    from mstar.engine.resources.attn import rel_bias

    monkeypatch.setattr(rel_bias, "plan_attention", lambda *args: (1, False))
    manager = _rel_bias_manager(fa4=object() if fa4 else None)
    lease = SlotLease(slot=0, bucket=BucketKey("prefill", bs=2, num_tokens=16))
    _plan_rel(manager, [([1], 0, 8), ([2], 0, 8)], lease=lease)
    plan = _plan_rel(manager, [([1], 0, 15), ([2], 0, 1)], lease=lease)
    assert plan.kernel is (rel_bias._Kernel.FA4 if fa4 else rel_bias._Kernel.TRITON)
    assert plan.staged.max_seqlen_q == 16


@pytest.mark.parametrize(("sms", "q_len", "route"), [
    (148, 1, ("DECODE", 1)),
    (80, 1, ("TRITON", 1)),
    (148, 25, ("TRITON", 1)),
])
def test_rel_bias_decode_rows_take_the_route_of_the_devices_split_plan(monkeypatch, sms, q_len, route):
    """64 rows over 8 KV heads of a full layer run vLLM's decode kernel in one split on 148 SMs. Its plan answers 0 on
    80, where they pass 6 CTAs an SM, and for rows its decode tile doesn't hold, which run its Triton kernel."""
    from mstar.engine.resources.attn import rel_bias_vllm

    monkeypatch.setattr(rel_bias_vllm, "_num_sms", lambda device: sms)
    plan = _plan_rel(_rel_bias_manager(decode=True), [([1 + i % 63] * q_len, 3, q_len) for i in range(64)])
    assert (plan.kernel.name, plan.splits) == route


def test_vllms_triton_kernel_refuses_a_query_group_its_tile_does_not_hold(monkeypatch):
    """vLLM's Triton kernel holds a token's query heads in a tile of 128 rows: on an NVIDIA GPU, 128 query heads over
    one KV head run on it and 256 are refused at load."""
    from types import SimpleNamespace

    from mstar.engine.resources.attn import rel_bias

    monkeypatch.setattr(rel_bias, "current_platform", SimpleNamespace(cuda_capability=lambda device=None: (9, 0)))
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    assert rel_bias.triton_refusal(cpu, 128, bf16, 1024, 128) is None
    with pytest.raises(ValueError, match="in a tile of 128 rows, not 256 of them"):
        rel_bias.resolve_prefill_backend("attn", cpu, 128, bf16, 1024, None, 256)


@pytest.mark.parametrize("captured", [False, True])
def test_a_rel_bias_row_with_no_pages_holds_no_keys(captured):
    """A row with no pages (a bucket's padding) holds no keys, as vLLM pads its rows, so no kernel reads its table: in
    64-token pages vLLM's decode kernel reads a key block's two pages, where a key of the sink page would have it read
    a stale second entry past the one sink entry its table holds."""
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=2, num_tokens=16)) if captured else None
    plan = _plan_rel(_rel_bias_manager(page=64), [([1, 2], 70, 8), ([], 0, 0)], lease=lease)
    assert plan.staged.seqused_k.tolist() == [78, 0]
