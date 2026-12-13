"""CPU tests for twin recurrent slots across host-planned and resident decode steps."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from mstar.engine.resources.linear_attn.config import LinearAttnConfig, LinearAttnStep, LinearAttnVariant
from mstar.engine.resources.linear_attn.gdn import GDNManager
from mstar.engine.resources.linear_attn.gdn_kernels import (
    FlashInferGDNKernels,
    GDNDecodeKernel,
    GDNDecodePlan,
    GDNKernels,
)
from mstar.engine.resources.linear_attn.gdn_kernels_aiter import AiterGDNKernels, FlyDSLDecode
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    Mamba2Geometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import SINK_SLOT, RecurrentStatePool
from mstar.engine.resources.resident import (
    TRASH_SLOT,
    ResidentPlanner,
    swap_columns,
)
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext, SubmoduleStep
from mstar.utils.causal_conv1d import causal_conv1d_update


def _gdn_twin_predicate(in_place_walks: frozenset[str] = frozenset()):
    def _writes(step: RecurrentStep, ctx: StepContext) -> bool:
        if ctx.force_prefill:
            return False
        walk = ctx.slot_lease.bucket.graph_walk if ctx.slot_lease is not None else ctx.graph_walk
        if walk in in_place_walks:
            return False
        segments = step.segments or ()
        return bool(segments) and all(seg.span == 1 for seg in segments)

    return _writes


def _pool(
    max_slots: int = 5,
    twin_slots: bool = True,
    *,
    enable_twins: bool = True,
    in_place_walks: frozenset[str] = frozenset(),
) -> RecurrentStatePool:
    geo = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    cfg = RecurrentStateConfig(num_layers=1, blocks=geo.to_blocks(), max_slots=max_slots, twin_slots=twin_slots)
    pool = RecurrentStatePool(device=torch.device("cpu"), config=cfg)
    if twin_slots and enable_twins:
        pool.enable_twins("test_consumer", writes_twins=_gdn_twin_predicate(in_place_walks))
    return pool


def _ctx(rids: list[str], walk: str = "decode", *, lease: SlotLease | None = None,
         capture: bool = False, repeats: int = 1, force_prefill: bool = False,
         resident: ResidentPlanner | None = None,
         padded_request_ids: list[str] | None = None) -> StepContext:
    ctx = StepContext(
        request_ids=list(rids),
        graph_walk=walk,
        slot=0,
        slot_lease=lease,
        capture=capture,
        repeats=repeats,
        force_prefill=force_prefill,
        resident=resident,
        _padded_request_ids=list(padded_request_ids) if padded_request_ids is not None else None,
    )
    return ctx


def test_twin_slot_allocation_reservation_rollback_and_free():
    pool = _pool(max_slots=3, twin_slots=True)
    # 2 usable request slots * 2 twins + 1 sink = 5 backing slots
    assert pool.config.usable_slots == 2
    assert pool.config.allocated_slots == 5
    assert pool.block("state", 0).shape[0] == 5
    assert pool.num_free_slots == 2
    assert len(pool._free) == 4

    assert pool.reserve("r0", "n", "decode", None) is None
    assert pool.reserve("r1", "n", "decode", None) is None
    assert pool.reserve("r2", "n", "decode", None) == 0  # full

    for rid in ("r0", "r1"):
        pool.ingest_request(rid)
    step = RecurrentStep(segments=[Segment("r0", "main", 1), Segment("r1", "main", 1)])
    ctx = _ctx(["r0", "r1"])
    assert pool.admit(step, ctx).ok
    assert pool.num_free_slots == 0

    # Rollback returns both twins and restores reservations
    pool.rollback_admit(step, ctx)
    assert pool.num_free_slots == 2
    assert len(pool._free) == 4
    assert pool.admit(step, ctx).ok
    pool.commit(step, ctx)

    # Removing requests frees and zeroes both twin slots
    pool.block("state", 0).fill_(1.0)
    pool.remove_request("r0")
    assert pool.num_free_slots == 1
    pool.remove_request("r1")
    assert pool.num_free_slots == 2
    assert len(pool._free) == 4
    assert torch.all(pool.block("state", 0)[1:] == 0)


def test_twin_slots_swap_on_decode_commit_and_stay_in_place_on_prefill_or_split():
    pool = _pool(max_slots=4, twin_slots=True, in_place_walks=frozenset({"mixed"}))
    pool.ingest_request("r0")

    # Prefill updates in place (no write_slot_indices)
    pstep = RecurrentStep(segments=[Segment("r0", "main", 5)])
    pctx = _ctx(["r0"], walk="prefill")
    assert pool.admit(pstep, pctx).ok
    paddr = pool.plan(pstep, pctx)["main"]
    assert paddr.write_slot_indices is None
    s_a, s_b = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin
    assert s_a != s_b and SINK_SLOT not in (s_a, s_b)
    pool.commit(pstep, pctx)
    assert pool._slots["r0"]["main"].index == s_a

    # Decode step 1 reads s_a, writes s_b, then swaps on commit
    dstep = RecurrentStep(segments=[Segment("r0", "main", 1)])
    dctx = _ctx(["r0"], walk="decode")
    assert pool.admit(dstep, dctx).ok
    daddr1 = pool.plan(dstep, dctx)["main"]
    assert int(daddr1.slot_indices[0]) == s_a
    assert int(daddr1.write_slot_indices[0]) == s_b
    pool.commit(dstep, dctx)
    assert pool._slots["r0"]["main"].index == s_b
    assert pool._slots["r0"]["main"].twin == s_a

    # Decode step 2 reads s_b, writes s_a, then swaps back
    daddr2 = pool.plan(dstep, dctx)["main"]
    assert int(daddr2.slot_indices[0]) == s_b
    assert int(daddr2.write_slot_indices[0]) == s_a
    pool.commit(dstep, dctx)
    assert pool._slots["r0"]["main"].index == s_a

    # In-place walk keeps write_slot_indices None and does not swap
    mctx = _ctx(["r0"], walk="mixed")
    maddr = pool.plan(dstep, mctx)["main"]
    assert maddr.write_slot_indices is None
    pool.commit(dstep, mctx)
    assert pool._slots["r0"]["main"].index == s_a

    # Even number of repeats leaves parity unchanged
    rctx = _ctx(["r0"], walk="decode", repeats=2)
    pool.commit(dstep, rctx)
    assert pool._slots["r0"]["main"].index == s_a


def test_resident_twin_slots_gather_and_commit_swap_in_lockstep():
    pool = _pool(max_slots=5, twin_slots=True)
    planner = ResidentPlanner("node", ("decode",), {"gdn_state": pool}, device=torch.device("cpu"), max_bs=4)
    assert pool._resident_twin_table is not None

    pool.ingest_request("r0")
    pool.ingest_request("r1")
    step = RecurrentStep(segments=[Segment("r0", "main", 1), Segment("r1", "main", 1)])
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)

    # Capture warmup allocates static addressing buffers
    cap_ctx = _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, capture=True)
    warmup = RecurrentStep(segments=[Segment("__cg_0", "main", 1), Segment("__cg_1", "main", 1)])
    pool.plan(warmup, cap_ctx)
    cap_step = planner.capture_step(bucket, 0, SubmoduleStep(steps={"gdn_state": warmup}))

    live_ctx = _ctx(["r0", "r1"], walk="decode", lease=lease, resident=planner)
    assert pool.admit(step, live_ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin
    a1, b1 = pool._slots["r1"]["main"].index, pool._slots["r1"]["main"].twin

    live_step = SubmoduleStep(steps={"gdn_state": step})
    planner.plan(live_step, live_ctx)
    planner.flush(live_ctx.resident_plan)
    key = next(iter(pool._cg_addressing))
    addr = pool._cg_addressing[key]

    # Step 1: gather reads (a0, a1) and writes (b0, b1), then resident_commit swaps store
    pool.resident_gather(cap_step)
    assert addr.slot_indices[:2].tolist() == [a0, a1]
    assert addr.write_slot_indices[:2].tolist() == [b0, b1]
    pool.resident_commit(cap_step)
    pool.commit(step, live_ctx)
    planner.commit(live_step, live_ctx)
    slots = live_ctx.resident_plan.slots
    assert pool._resident_table.view[slots, 0].tolist() == [b0, b1]
    assert pool._resident_twin_table.view[slots, 0].tolist() == [a0, a1]

    # Step 2: gather automatically sees swapped (b0, b1) -> (a0, a1), matching host
    pool.resident_gather(cap_step)
    assert addr.slot_indices[:2].tolist() == [b0, b1]
    assert addr.write_slot_indices[:2].tolist() == [a0, a1]
    assert [pool._slots["r0"]["main"].index, pool._slots["r1"]["main"].index] == [b0, b1]


def test_swap_columns_preserves_trash_slot():
    store = torch.tensor([10, 20, 1, 2, 3, 4], dtype=torch.int32)
    swap_columns(store, torch.tensor([0, 1, 2], dtype=torch.int32), stride=2, col_a=0, col_b=1)
    assert store.tolist() == [10, 20, 2, 1, 4, 3]


def test_causal_conv1d_update_write_indices_cpu():
    torch.manual_seed(0)
    x = torch.randn(2, 8)
    w = torch.randn(8, 4)
    state_in = torch.randn(6, 8, 3)
    state_tw = state_in.clone()
    read_idx = torch.tensor([1, 2], dtype=torch.int32)
    write_idx = torch.tensor([3, 4], dtype=torch.int32)

    out_in = causal_conv1d_update(x.clone(), state_in, w, conv_state_indices=read_idx, activation="silu")
    out_tw = causal_conv1d_update(
        x.clone(), state_tw, w, conv_state_indices=read_idx, write_indices=write_idx, activation="silu",
    )
    torch.testing.assert_close(out_tw, out_in, rtol=0, atol=0)
    # Read slots untouched in twin mode; write slots match in-place updated slots
    torch.testing.assert_close(state_tw[write_idx], state_in[read_idx], rtol=0, atol=0)
    assert not torch.equal(state_tw[read_idx], state_tw[write_idx])


def test_spec_yaml_override_sets_twin_slots():
    geo = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    spec = RecurrentStateSpec(
        "gdn_state", {"llm"}, RecurrentStateConfig(num_layers=1, blocks=geo.to_blocks(), max_slots=8),
    )
    assert not spec.config.twin_slots
    spec.apply_yaml_overrides(twin_slots=True)
    assert spec.config.twin_slots
    assert spec.config.allocated_slots == 1 + 7 * 2
    with pytest.raises(ValueError, match="max_slots"):
        spec.apply_yaml_overrides(max_slots=0)


@pytest.mark.parametrize("flag", ["false", "true", 1, 0])
def test_twin_slots_requires_a_boolean(flag):
    cfg = _pool().config
    with pytest.raises(ValueError, match="twin_slots must be a bool"):
        RecurrentStateConfig(num_layers=1, blocks=cfg.blocks, max_slots=8, twin_slots=flag)
    with pytest.raises(ValueError, match="twin_slots must be a bool"):
        RecurrentStateSpec("gdn_state", {"llm"}, cfg).apply_yaml_overrides(twin_slots=flag)


def test_host_decode_step_marks_resident_row_stale_so_tables_stay_in_sync():
    """Mixing resident decode with an eager (host-planned) decode step must keep
    the resident table and host SlotState in sync across the swap."""
    pool = _pool(max_slots=5, twin_slots=True)
    planner = ResidentPlanner("node", ("decode",), {"gdn_state": pool}, device=torch.device("cpu"), max_bs=4)
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)

    # Capture warmup registers streams on the planner and builds pool buffers
    cap_step_decl = SubmoduleStep(
        steps={"gdn_state": RecurrentStep(segments=[Segment("__cg_0", "main", 1), Segment("__cg_1", "main", 1)])},
    )
    cap_ctx = _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, capture=True)
    pool.plan(cap_step_decl.steps["gdn_state"], cap_ctx)
    cap_step = planner.capture_step(bucket, 0, cap_step_decl)

    pool.ingest_request("r0")
    rstep = RecurrentStep(segments=[Segment("r0", "main", 1)])
    sub_step = SubmoduleStep(steps={"gdn_state": rstep})
    res_ctx = _ctx(["r0"], walk="decode", lease=lease, resident=planner)
    assert pool.admit(rstep, res_ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin

    # Step 1: resident decode (a0 -> b0), swaps both device table and host
    planner.plan(sub_step, res_ctx)
    planner.flush(res_ctx.resident_plan)
    pool.resident_gather(cap_step)
    addr = pool._cg_addressing[next(iter(pool._cg_addressing))]
    assert addr.slot_indices[:2].tolist() == [a0, SINK_SLOT]
    assert addr.write_slot_indices[:2].tolist() == [b0, SINK_SLOT]
    pool.resident_commit(cap_step)
    pool.commit(rstep, res_ctx)
    planner.commit(sub_step, res_ctx)
    assert (pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin) == (b0, a0)

    # Step 2: eager (host-planned) decode (b0 -> a0), swaps host and must mark resident row stale
    eager_ctx = _ctx(["r0"], walk="decode")
    eaddr = pool.plan(rstep, eager_ctx)["main"]
    assert int(eaddr.slot_indices[0]) == b0
    assert int(eaddr.write_slot_indices[0]) == a0
    pool.commit(rstep, eager_ctx)
    planner.commit(sub_step, eager_ctx)
    assert (pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin) == (a0, b0)

    # Step 3: back to resident decode — must rewrite stale row and see (a0 -> b0), not stale (b0 -> a0)
    res_ctx3 = _ctx(["r0"], walk="decode", lease=lease, resident=planner)
    planner.plan(sub_step, res_ctx3)
    planner.flush(res_ctx3.resident_plan)
    pool.resident_gather(cap_step)
    assert addr.slot_indices[:2].tolist() == [a0, SINK_SLOT]
    assert addr.write_slot_indices[:2].tolist() == [b0, SINK_SLOT]


@pytest.mark.parametrize("repeats", [2, 3])
def test_resident_repeats_alternate_twins_and_match_host_parity(repeats):
    pool = _pool(max_slots=5, twin_slots=True)
    planner = ResidentPlanner("node", ("decode",), {"gdn_state": pool}, device=torch.device("cpu"), max_bs=2)
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)

    cap_decl = SubmoduleStep(
        steps={"gdn_state": RecurrentStep(segments=[Segment("__cg_0", "main", 1), Segment("__cg_1", "main", 1)])},
    )
    pool.plan(cap_decl.steps["gdn_state"], _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, capture=True))
    cap_step = planner.capture_step(bucket, 0, cap_decl)

    pool.ingest_request("r0")
    rstep = RecurrentStep(segments=[Segment("r0", "main", 1)])
    sub_step = SubmoduleStep(steps={"gdn_state": rstep})
    ctx = _ctx(["r0"], walk="decode", lease=lease, repeats=repeats, resident=planner)
    assert pool.max_repeats(rstep, ctx) == ANY_REPEATS
    assert pool.max_repeats(rstep, _ctx(["r0"], walk="decode")) == 1
    assert pool.admit(rstep, ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin

    planner.plan(sub_step, ctx)
    planner.flush(ctx.resident_plan)
    addr = pool._cg_addressing[next(iter(pool._cg_addressing))]

    # Replay the captured graph `repeats` times: every replay reads the slot the previous wrote
    for i in range(repeats):
        pool.resident_gather(cap_step)
        exp_r, exp_w = (a0, b0) if i % 2 == 0 else (b0, a0)
        assert addr.slot_indices[:2].tolist() == [exp_r, SINK_SLOT]
        assert addr.write_slot_indices[:2].tolist() == [exp_w, SINK_SLOT]
        pool.resident_commit(cap_step)

    pool.commit(rstep, ctx)
    planner.commit(sub_step, ctx)

    # Next step's gather matches host slot state after `repeats` swaps
    exp_idx, exp_twin = (b0, a0) if repeats % 2 == 1 else (a0, b0)
    assert (pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin) == (exp_idx, exp_twin)
    slots = ctx.resident_plan.slots
    assert pool._resident_table.view[slots, 0].tolist() == [exp_idx]
    assert pool._resident_twin_table.view[slots, 0].tolist() == [exp_twin]
    # A steady row whose device and host agree needs no writes.
    planner.plan(sub_step, ctx)
    assert not ctx.resident_plan.writes.rows and not ctx.resident_plan.writes.cells
    pool.resident_gather(cap_step)
    assert addr.slot_indices[:2].tolist() == [exp_idx, SINK_SLOT]
    assert addr.write_slot_indices[:2].tolist() == [exp_twin, SINK_SLOT]


@pytest.mark.parametrize("staged,actual", [(1, 2), (2, 1)])
def test_a_changed_repeat_count_replans_before_advancing_twins(staged, actual):
    from mstar.engine.resources.runner import StepRunner

    pool = _pool()
    resources = {"gdn_state": pool}
    runner = StepRunner(resources)
    planner = ResidentPlanner("node", ("decode",), resources, device=torch.device("cpu"), max_bs=1)
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=1, num_tokens=1))
    decl = RecurrentStep(segments=(Segment("r0", "main", 1),))
    step = SubmoduleStep(steps={"gdn_state": decl})
    pool.plan(decl, _ctx(["r0"], lease=lease, capture=True))
    captured = planner.capture_step(lease.bucket, 0, step)
    pool.ingest_request("r0")
    ctx = _ctx(["r0"], lease=lease, resident=planner, repeats=staged)
    step.set_ctx(ctx)
    ctx.is_preplan = True
    assert runner.pre_admit(step).ok
    planner.plan(step, ctx)
    runner.pre_plan(step)

    # The same rows and lease need different reservations and swap parity.
    ctx.is_preplan = False
    ctx.repeats = actual
    assert runner.admit(step).ok
    assert not runner.staged
    planner.plan(step, ctx)
    runner.plan(step)
    planner.flush(ctx.resident_plan)
    for _ in range(actual):
        planner.gather(captured)
        planner.commit_in_graph(captured)
    runner.commit(step)
    planner.commit(step, ctx)

    slot = pool._slots["r0"]["main"]
    row = planner.slot_of("r0")
    for table, expected in ((pool._resident_table, slot.index), (pool._resident_twin_table, slot.twin)):
        assert int(planner.store[row * table.stride + table.col]) == expected


def test_packed_resident_capture_does_not_swap_twins():
    """A packed capture (force_prefill=True) runs the in-place prefill kernel,
    so resident_gather/resident_commit must leave the twin columns unswapped."""
    pool = _pool(max_slots=5, twin_slots=True)
    planner = ResidentPlanner("node", ("decode",), {"gdn_state": pool}, device=torch.device("cpu"), max_bs=2)
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)

    cap_decl = SubmoduleStep(
        steps={"gdn_state": RecurrentStep(segments=[Segment("__cg_0", "main", 1), Segment("__cg_1", "main", 1)])},
    )
    pool.plan(
        cap_decl.steps["gdn_state"],
        _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, capture=True, force_prefill=True),
    )
    cap_step = planner.capture_step(bucket, 0, cap_decl)

    pool.ingest_request("r0")
    rstep = RecurrentStep(segments=[Segment("r0", "main", 1)])
    sub_step = SubmoduleStep(steps={"gdn_state": rstep})
    ctx = _ctx(["r0"], walk="decode", lease=lease, force_prefill=True, resident=planner)
    assert pool.admit(rstep, ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin

    planner.plan(sub_step, ctx)
    planner.flush(ctx.resident_plan)
    before = planner.store.clone()
    pool.resident_gather(cap_step)
    pool.resident_commit(cap_step)
    assert torch.equal(planner.store, before)
    pool.commit(rstep, ctx)
    assert (pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin) == (a0, b0)


def test_padding_rows_and_all_trash_swap_never_corrupt_live_slots():
    # All-trash batch (e.g., warmup) is a clean no-op
    store = torch.tensor([0, 0, 5, 6], dtype=torch.int32)
    swap_columns(store, torch.tensor([TRASH_SLOT, TRASH_SLOT], dtype=torch.int32), stride=2, col_a=0, col_b=1)
    assert store.tolist() == [0, 0, 5, 6]

    # Host-planned decode with padding row: padding gets SINK_SLOT for both read and write
    pool = _pool(max_slots=4, twin_slots=True)
    pool.ingest_request("r0")
    step = RecurrentStep(segments=[Segment("r0", "main", 1), Segment("__pad_1", "main", 1)])
    ctx = _ctx(["r0"], walk="decode", padded_request_ids=["r0", "__pad_1"])
    assert pool.admit(step, ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin
    addr = pool.plan(step, ctx)["main"]
    assert addr.slot_indices[:2].tolist() == [a0, SINK_SLOT]
    assert addr.write_slot_indices[:2].tolist() == [b0, SINK_SLOT]

    # Conv update skips the padding row (null_block_id=SINK_SLOT) and writes live row to b0
    torch.manual_seed(7)
    x = torch.randn(2, 8)
    w = torch.randn(8, 4)
    conv_state = torch.randn(pool.config.allocated_slots, 8, 3)
    sink_before = conv_state[SINK_SLOT].clone()
    read_before = conv_state[a0].clone()
    causal_conv1d_update(
        x, conv_state, w, conv_state_indices=addr.slot_indices[:2],
        write_indices=addr.write_slot_indices[:2], null_block_id=SINK_SLOT, activation="silu",
    )
    assert torch.equal(conv_state[SINK_SLOT], sink_before)
    assert torch.equal(conv_state[a0], read_before)


class _TwinDecodeKernel(GDNDecodeKernel):
    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        raise NotImplementedError


class _TwinStubKernels(GDNKernels):
    qk_l2norm = False
    writes_twin_slots = True

    def chunked_prefill(self):
        raise NotImplementedError

    def captured_prefill(self, bs, num_tokens):
        raise NotImplementedError

    def decode(self, bs):
        return _TwinDecodeKernel()


def test_gdn_and_linear_attn_twin_slot_bind_checks_and_conv_parity():
    geo = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    pool_tw = _pool(max_slots=5, twin_slots=True, enable_twins=False)
    pool_in = _pool(max_slots=5, twin_slots=False)

    # In-place GDN kernels (e.g. FlashInfer) refuse a twin_slots pool
    cfg = LinearAttnConfig(variant=LinearAttnVariant.GDN, recurrent_state="gdn_state", qk_l2norm=False)
    fi_mgr = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=FlashInferGDNKernels(has_sink=True),
    )
    with pytest.raises(ValueError, match="twin_slots"):
        fi_mgr.bind_dependencies({"gdn_state": pool_tw})

    # Mamba2 refuses twin_slots too (via LinearAttnManager.bind_dependencies)
    from mstar.engine.resources.linear_attn.mamba2 import Mamba2Manager

    m2_geo = Mamba2Geometry(num_heads=4, head_dim=8, state_size=8, n_groups=1, conv_kernel_size=4)
    m2_pool = RecurrentStatePool(
        device=torch.device("cpu"),
        config=RecurrentStateConfig(num_layers=1, blocks=m2_geo.to_blocks(), max_slots=4, twin_slots=True),
    )
    m2_mgr = Mamba2Manager(
        LinearAttnConfig(variant=LinearAttnVariant.MAMBA2, recurrent_state="m2_state"), m2_geo, num_layers=1,
        state_dtype=torch.float32, has_sink=True, device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="twin_slots"):
        m2_mgr.bind_dependencies({"m2_state": m2_pool})

    # Twin-capable GDN kernels bind, refuse verify, and match in-place conv1d over multiple decode steps
    mgr_tw = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=_TwinStubKernels(),
    )
    mgr_tw.bind_dependencies({"gdn_state": pool_tw})
    assert mgr_tw._verify_refusal() is not None and "twin_slots" in mgr_tw._verify_refusal()

    mgr_in = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=_TwinStubKernels(),
    )
    with pytest.raises(ValueError, match="already enabled"):
        mgr_in.bind_dependencies({"gdn_state": pool_tw})
    mgr_in.bind_dependencies({"gdn_state": pool_in})

    for p in (pool_in, pool_tw):
        p.ingest_request("r0")
        p.ingest_request("r1")
    w = torch.randn(pool_in.block("conv", 0).shape[1], geo.conv_kernel_size)
    rstep = RecurrentStep(segments=[Segment("r0", "main", 1), Segment("r1", "main", 1)])
    lstep = LinearAttnStep(segments=rstep.segments)

    for step_i in range(4):
        torch.manual_seed(100 + step_i)
        x = torch.randn(2, w.shape[0])
        c_in = _ctx(["r0", "r1"], walk="decode")
        c_tw = _ctx(["r0", "r1"], walk="decode")
        assert pool_in.admit(rstep, c_in).ok and pool_tw.admit(rstep, c_tw).ok
        c_in.plan_results["gdn_state"] = pool_in.plan(rstep, c_in)
        c_tw.plan_results["gdn_state"] = pool_tw.plan(rstep, c_tw)
        mgr_in.plan(lstep, c_in)
        mgr_tw.plan(lstep, c_tw)
        assert mgr_in.current_plan("main")._plan_state.write_slots is None
        assert mgr_tw.current_plan("main")._plan_state.write_slots is not None
        out_in = mgr_in.run_conv(x.clone(), pool_in.block("conv", 0), w)
        out_tw = mgr_tw.run_conv(x.clone(), pool_tw.block("conv", 0), w)
        torch.testing.assert_close(out_tw, out_in, rtol=0, atol=0)
        pool_in.commit(rstep, c_in)
        pool_tw.commit(rstep, c_tw)


def _install_fake_flydsl(monkeypatch, fn):
    """Install a stub aiter.ops.flydsl.linear_attention_kernels module exposing ``fn``."""
    aiter_mod = types.ModuleType("aiter")
    ops_mod = types.ModuleType("aiter.ops")
    fly_mod = types.ModuleType("aiter.ops.flydsl")
    la_mod = types.ModuleType("aiter.ops.flydsl.linear_attention_kernels")
    la_mod.flydsl_gdr_decode = fn
    monkeypatch.setitem(sys.modules, "aiter", aiter_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops", ops_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", fly_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.linear_attention_kernels", la_mod)


def test_flydsl_signature_probe_and_old_aiter_compatibility(monkeypatch):
    """Older AITER builds whose flydsl_gdr_decode lacks write_indices must keep working
    with twin_slots=False and cleanly refuse twin_slots=True at bind time."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    geo = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    cfg = LinearAttnConfig(variant=LinearAttnVariant.GDN, recurrent_state="gdn_state", qk_l2norm=False)

    old_calls: list[dict] = []

    def old_flydsl_decode(
        q, k, v, a, b, dt_bias, a_log, slots, state, out, *, use_qk_l2norm=False, need_shuffle_state=False,
    ):
        old_calls.append({"slots": slots, "use_qk_l2norm": use_qk_l2norm})

    _install_fake_flydsl(monkeypatch, old_flydsl_decode)
    old_kernels = AiterGDNKernels(
        geometry=geo, state_dtype=torch.float32, sm_scale=None, qk_l2norm=False,
        max_captured_prefill_tokens=512, flydsl_decode=True,
    )
    assert old_kernels.flydsl_decode is True
    assert old_kernels.writes_twin_slots is False

    # twin_slots=False binds and executes FlyDSLDecode without passing write_indices
    pool_in = _pool(max_slots=4, twin_slots=False)
    mgr_in = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=old_kernels,
    )
    mgr_in.bind_dependencies({"gdn_state": pool_in})
    decode = FlyDSLDecode(old_kernels)
    q = torch.zeros(2, 2, 8)
    k = torch.zeros(2, 2, 8)
    v = torch.zeros(2, 4, 8)
    a = torch.zeros(2, 4)
    b = torch.zeros(2, 4)
    state = torch.zeros(4, 4, 8, 8)
    a_log = torch.zeros(4)
    dt_bias = torch.zeros(4)
    plan_in = GDNDecodePlan(slots=torch.tensor([1, 2], dtype=torch.int32), num_rows=2, write_slots=None)
    decode.run(plan_in, q, k, v, a, b, state, a_log, dt_bias)
    assert len(old_calls) == 1

    # twin_slots=True is refused cleanly at bind time
    pool_tw = _pool(max_slots=4, twin_slots=True, enable_twins=False)
    with pytest.raises(ValueError, match="twin_slots"):
        mgr_in.bind_dependencies({"gdn_state": pool_tw})

    # New-signature FlyDSL stand-in enables writes_twin_slots and receives write_indices
    new_calls: list[dict] = []

    def new_flydsl_decode(
        q, k, v, a, b, dt_bias, a_log, slots, state, out,
        *, use_qk_l2norm=False, need_shuffle_state=False, write_indices=None,
    ):
        new_calls.append({"slots": slots, "write_indices": write_indices})

    _install_fake_flydsl(monkeypatch, new_flydsl_decode)
    new_kernels = AiterGDNKernels(
        geometry=geo, state_dtype=torch.float32, sm_scale=None, qk_l2norm=False,
        max_captured_prefill_tokens=512, flydsl_decode=True,
    )
    assert new_kernels.writes_twin_slots is True
    mgr_tw = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=new_kernels,
    )
    mgr_tw.bind_dependencies({"gdn_state": pool_tw})
    assert pool_tw.twins_enabled is True
    wslots = torch.tensor([3, 4], dtype=torch.int32)
    plan_tw = GDNDecodePlan(slots=torch.tensor([1, 2], dtype=torch.int32), num_rows=2, write_slots=wslots)
    FlyDSLDecode(new_kernels).run(plan_tw, q, k, v, a, b, state, a_log, dt_bias)
    assert len(new_calls) == 1 and new_calls[0]["write_indices"] is wslots


def test_twin_slots_refused_on_bare_pool_and_non_gdn_value_handle():
    """A bare pool or value handle must reject twins without a twin-capable consumer."""
    from mstar.engine.state import Entry, TensorType, Value
    from mstar.engine.state.adapters import ValueHandle

    # 1. Bare RecurrentStatePool with twin_slots=True and no opted-in twin consumer
    bare_pool = _pool(max_slots=4, twin_slots=True, enable_twins=False)
    with pytest.raises(ValueError, match="twin_slots"):
        bare_pool.post_bind_validate()
    bare_pool.ingest_request("r0")
    step = RecurrentStep(segments=[Segment("r0", "main", 1)])
    ctx = _ctx(["r0"], walk="decode")
    assert bare_pool.admit(step, ctx).ok
    with pytest.raises(ValueError, match="twin_slots"):
        bare_pool.plan(step, ctx)

    # 2. Plain ValueHandle (e.g. RAS_HISTORY / MTP_SEED) backed by a twin_slots pool
    val_array = Value(
        "val_state",
        nodes={"llm"},
        layers=(0,),
        entry=Entry(tensors={"x": TensorType((4,), dtype=torch.float32)}),
    )
    from mstar.engine.resources.recurrent.config import RecurrentBlockConfig

    val_pool = RecurrentStatePool(
        device=torch.device("cpu"),
        config=RecurrentStateConfig(
            num_layers=1,
            blocks={"x": RecurrentBlockConfig(shape=(4,), dtype=torch.float32)},
            max_slots=4,
            twin_slots=True,
        ),
        name="val_state",
    )
    resolved = types.SimpleNamespace(resource_of={})
    with pytest.raises(ValueError, match="twin_slots"):
        ValueHandle(val_array, {"val_state": val_pool}, (), resolved)

    # Even if a consumer opted in, a ValueHandle with directly written fields must still refuse
    val_pool.enable_twins("stub", writes_twins=_gdn_twin_predicate())
    with pytest.raises(ValueError, match="twin_slots"):
        ValueHandle(val_array, {"val_state": val_pool}, (), resolved)


def test_immutable_cg_twin_contract_drives_gather_commit_and_rejects_mismatch():
    """The per-(bucket, slot, label) twin-write decision recorded at capture is immutable:
    clearing/overwriting _current cannot change resident_gather/resident_commit/commit, and
    re-planning the same leased bucket with a contradictory twin decision raises."""
    pool = _pool(max_slots=5, twin_slots=True)
    planner = ResidentPlanner("node", ("decode",), {"gdn_state": pool}, device=torch.device("cpu"), max_bs=2)
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)

    cap_step_decl = SubmoduleStep(
        steps={"gdn_state": RecurrentStep(segments=[Segment("__cg_0", "main", 1), Segment("__cg_1", "main", 1)])},
    )
    pool.plan(cap_step_decl.steps["gdn_state"], _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, capture=True))
    cap_step = planner.capture_step(bucket, 0, cap_step_decl)

    # The other capture slot on the same bucket is independent.
    other = SlotLease(slot=1, bucket=bucket)
    pool.plan(
        cap_step_decl.steps["gdn_state"],
        _ctx(["__cg_0", "__cg_1"], walk="decode", lease=other, force_prefill=True, capture=True),
    )
    assert pool.addressing().write_slot_indices is None
    assert len(pool._cg_writes_twins) == 2

    # Re-planning the same captured bucket with force_prefill=True (twins=False vs recorded True) must raise
    with pytest.raises(RuntimeError, match="twin_writes=True"):
        pool.plan(
            cap_step_decl.steps["gdn_state"],
            _ctx(["__cg_0", "__cg_1"], walk="decode", lease=lease, force_prefill=True),
        )

    # Clearing/overwriting _current must NOT change resident_gather or resident_commit
    pool.ingest_request("r0")
    rstep = RecurrentStep(segments=[Segment("r0", "main", 1)])
    sub_step = SubmoduleStep(steps={"gdn_state": rstep})
    res_ctx = _ctx(["r0"], walk="decode", lease=lease, resident=planner)
    assert pool.admit(rstep, res_ctx).ok
    a0, b0 = pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin

    planner.plan(sub_step, res_ctx)
    planner.flush(res_ctx.resident_plan)
    # Overwrite _current with an eager in-place prefill plan (write_slot_indices=None)
    pool.ingest_request("r_other")
    pstep = RecurrentStep(segments=[Segment("r_other", "main", 3)])
    pctx = _ctx(["r_other"], walk="prefill")
    assert pool.admit(pstep, pctx).ok
    pool.plan(pstep, pctx)
    assert pool._current["main"].write_slot_indices is None

    # Resident gather and commit still follow the immutable recorded contract (twins=True)
    addr = pool._cg_addressing[next(iter(pool._cg_addressing))]
    pool.resident_gather(cap_step)
    assert addr.slot_indices[:2].tolist() == [a0, SINK_SLOT]
    assert addr.write_slot_indices[:2].tolist() == [b0, SINK_SLOT]
    pool.resident_commit(cap_step)
    pool.commit(rstep, res_ctx)
    assert (pool._slots["r0"]["main"].index, pool._slots["r0"]["main"].twin) == (b0, a0)
    planner.commit(sub_step, res_ctx)
    assert pool._resident_table.view[res_ctx.resident_plan.slots, 0].tolist() == [b0]

    # If a capture contract is lost, neither host nor device may silently switch to in-place updates.
    del pool._cg_writes_twins[next(iter(pool._cg_addressing))]
    with pytest.raises(KeyError):
        pool.resident_gather(cap_step)
    with pytest.raises(KeyError):
        pool.resident_commit(cap_step)
    with pytest.raises(KeyError):
        pool.commit(rstep, res_ctx)


def test_flydsl_twin_support_requires_explicit_write_indices(monkeypatch):
    from mstar.engine.resources.linear_attn import gdn_kernels_aiter as aiter

    _install_fake_flydsl(monkeypatch, lambda **kwargs: None)
    assert not aiter._flydsl_decode_supports_write_indices()

    def opaque(fn):
        raise ValueError("unavailable signature")

    monkeypatch.setattr(aiter.inspect, "signature", opaque)
    assert not aiter._flydsl_decode_supports_write_indices()


def test_flydsl_twin_support_probed_only_on_opt_in(monkeypatch):
    from mstar.engine.resources.linear_attn import gdn_kernels_aiter as aiter

    def unexpected_probe():
        pytest.fail("default in-place decode must not import FlyDSL during bind")

    monkeypatch.setattr(aiter, "_flydsl_decode_supports_write_indices", unexpected_probe)
    geo = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    kernels = AiterGDNKernels(
        geometry=geo, state_dtype=torch.float32, sm_scale=None, qk_l2norm=False,
        max_captured_prefill_tokens=512, flydsl_decode=True,
    )
    cfg = LinearAttnConfig(variant=LinearAttnVariant.GDN, recurrent_state="gdn_state", qk_l2norm=False)
    manager = GDNManager(
        cfg, geo, num_layers=1, state_dtype=torch.float32, has_sink=True,
        device=torch.device("cpu"), kernels=kernels,
    )
    manager.bind_dependencies({"gdn_state": _pool(twin_slots=False)})
