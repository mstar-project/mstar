"""Resident planning: a captured decode step reads its rows off device tables and
updates them itself, and what its graph computes matches what a host plan would
have staged.

The resources here are the real ones on the CPU. ``gather`` and ``commit_in_graph``
run the ops a capture records, so each step below is what a replay does; a second
set of resources plans the same requests on the host as the reference.
"""
from __future__ import annotations

import contextlib
import dataclasses
import itertools
import os
import random
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, ".")

from test_resident_verify import _Clock, _Counts  # noqa: E402
from test_sampler_resident import _cfg  # noqa: E402

from mstar.distributed.communication import CommGroup  # noqa: E402
from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner  # noqa: E402
from mstar.engine.resources import resident as resident_mod  # noqa: E402
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec  # noqa: E402
from mstar.engine.resources.base import CGSlotKey, MoveKind, Residency, Resource  # noqa: E402
from mstar.engine.resources.context_parallel import TPPlacement  # noqa: E402
from mstar.engine.resources.kv import manager as manager_mod  # noqa: E402
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVSpec, KVStep, PagedKVConfig  # noqa: E402
from mstar.engine.resources.kv.manager import KVManager  # noqa: E402
from mstar.engine.resources.kv.plan import SINK_PAGE  # noqa: E402
from mstar.engine.resources.position.config import (  # noqa: E402
    LongRoPE,
    PositionConfig,
    PositionReqConfig,
    PositionStep,
    PosScheme,
)
from mstar.engine.resources.position.manager import LongRopeManager, RopeManager  # noqa: E402
from mstar.engine.resources.recurrent.config import (  # noqa: E402
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import SINK_SLOT, RecurrentStatePool  # noqa: E402
from mstar.engine.resources.resident import TRASH_SLOT, ResidentPlanner, build_planner  # noqa: E402
from mstar.engine.resources.sampler.config import SamplerStep  # noqa: E402
from mstar.engine.resources.sampler.resource import SamplerResource  # noqa: E402
from mstar.engine.resources.sequence_shard import SequenceShard  # noqa: E402
from mstar.engine.resources.spec import resolve_spec_dependencies  # noqa: E402
from mstar.engine.resources.step import (  # noqa: E402
    AllocationFailed,
    BucketKey,
    ResourceStep,
    Segment,
    SlotLease,
    StepContext,
    SubmoduleStep,
)
from mstar.model.submodule_base import BatchedModelOutput
from mstar.testing_utils.resource import StubResource
from mstar.testing_utils.worker import make_worker
from mstar.utils import knobs  # noqa: E402
from mstar.utils.ipc_format import OffloadDelta  # noqa: E402
from mstar.worker.rebuild import Rebuilds  # noqa: E402
from mstar.worker.scheduled_batch import ScheduledBatch  # noqa: E402

PAGE = 4
WALK = "decode"
CPU = torch.device("cpu")
MAX_SEQ_LEN = 512
# a request whose prompt reaches past 16 positions rotates with the long half
LONGROPE = LongRoPE((1.0,) * 4, (2.0,) * 4, original_max_position_embeddings=16, max_position_embeddings=1024)

# Every test here also runs on LongRoPE (`_all_on_longrope`), where each ingest of a
# handle flips its table, so a recycled or displaced row changes halves.
_ON_LONGROPE = {"on": False}
_INGESTS: dict[tuple[int, int], int] = {}


@pytest.fixture(autouse=True, params=[False, True], ids=["rope", "longrope"])
def _all_on_longrope(request):
    _ON_LONGROPE["on"] = request.param
    _INGESTS.clear()
    yield
    _ON_LONGROPE["on"] = False


class _StubTransfer:
    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def remove_request(self, request_id):
        del request_id

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _resources(
    cpu_offload_pages: int = 0, max_num_pages: int = 64, pool_slots: int = 9, longrope: bool | None = None,
):
    if longrope is None:
        longrope = _ON_LONGROPE["on"]
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=MAX_SEQ_LEN,
            max_num_pages=max_num_pages, page_size=PAGE, cpu_offload_pages=cpu_offload_pages,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.float32,
    )
    kv._cg_max_seq_len = 64
    pool = RecurrentStatePool(device=CPU, config=RecurrentStateConfig(
        num_layers=1, max_slots=pool_slots, blocks={"state": RecurrentBlockConfig(shape=(2,), dtype=torch.float32)},
    ))
    if longrope:
        rope = LongRopeManager(
            PositionConfig(kv_cache="kv", longrope=LONGROPE), CPU, max_seq_len=MAX_SEQ_LEN, head_dim=8,
        )
    else:
        rope = RopeManager(PositionConfig(kv_cache="kv"), CPU, max_seq_len=MAX_SEQ_LEN, head_dim=8)
    # page-locked memory needs a GPU, and nothing here copies out of it asynchronously
    rope._pinned_pos_ids_buffer = lambda key, n: torch.empty(n, dtype=torch.long)
    return {"kv": kv, "pool": pool, "rope": rope}


def _ingest(res: dict[str, Resource], rid: int, max_position: int | None = None) -> None:
    if max_position is None and isinstance(res["rope"], LongRopeManager):
        # a handle's tables alternate from one ingest to the next, from its id on
        n = _INGESTS.get((id(res["rope"]), rid), 0)
        _INGESTS[(id(res["rope"]), rid)] = n + 1
        max_position = 20 if (rid + n) % 2 else 3
    res["kv"].ingest_request(rid, KVReqConfig())
    res["pool"].ingest_request(rid, None)
    res["rope"].ingest_request(rid, None if max_position is None else PositionReqConfig(max_position=max_position))


def _host_step(res, rids, spans, walk="prefill", advance=None):
    """A host-planned step, eager, as a prefill or mixed step runs."""
    segments = tuple(Segment(r, "main", n) for r, n in zip(rids, spans, strict=True))
    ctx = StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False)
    kv, pool = KVStep(segments=segments), RecurrentStep(segments=segments)
    rope = PositionStep(segments=segments, advance=advance)
    assert res["kv"].admit(kv, ctx).ok
    assert res["pool"].admit(pool, ctx).ok
    assert res["rope"].admit(rope, ctx).ok
    ctx.plan_results["kv"] = res["kv"].plan(kv, ctx)
    res["pool"].plan(pool, ctx)
    res["rope"].plan(rope, ctx)
    res["kv"].commit(kv, ctx)
    res["pool"].commit(pool, ctx)
    res["rope"].commit(rope, ctx)
    return SubmoduleStep(steps={"kv": kv, "pool": pool, "rope": rope}, segments=list(segments)), ctx


def _captured_step(res, planner: ResidentPlanner | None, rids, slot, bs, preplan=False, run=True, repeats=1):
    """One decode step on a bucket of ``bs`` rows. With a planner, the replay of a
    resident capture, ``repeats`` times; without one, the host plan of the same step."""
    padded = tuple(rids) + tuple(-(i + 1) for i in range(bs - len(rids)))
    bucket = BucketKey(graph_walk=WALK, bs=bs, num_tokens=bs)
    lease = SlotLease(slot=slot, bucket=bucket)
    ctx = StepContext(
        request_ids=tuple(rids), graph_walk=WALK, slot=slot, capture=False, slot_lease=lease, repeats=repeats,
    )
    ctx.set_padded_rids(padded)
    segments = tuple(Segment(r, "main", 1) for r in padded)
    kv, pool, rope = KVStep(segments=segments), RecurrentStep(segments=segments), PositionStep(segments=segments)
    step = SubmoduleStep(steps={"kv": kv, "pool": pool, "rope": rope}, segments=list(segments))
    assert res["kv"].admit(kv, ctx).ok
    assert res["pool"].admit(pool, ctx).ok
    # a capture's first plan builds the static buffers on the host
    first = StepContext(request_ids=tuple(padded), graph_walk=WALK, slot=slot, capture=True, slot_lease=lease)
    if (bucket, slot) not in res.setdefault("captured", set()):
        res["captured"].add((bucket, slot))
        first.plan_results["kv"] = res["kv"].plan(kv, first)
        res["pool"].plan(pool, first)
        res["rope"].plan(rope, first)
    captured = None
    if planner is not None:
        captured = planner.capture_step(bucket, slot, step)
        ctx.resident = planner
    if planner is None or preplan:
        ctx.is_preplan = preplan
        if planner is not None:
            planner.plan(step, ctx)
        ctx.plan_results["kv"] = res["kv"].plan(kv, ctx)
        res["pool"].plan(pool, ctx)
        res["rope"].plan(rope, ctx)
        ctx.is_preplan = False
    out = SimpleNamespace(step=step, ctx=ctx, kv=kv, pool=pool, rope=rope, captured=captured)
    if run:
        _replay(res, planner, out)
    return out


def _promote(res, planner, s):
    ctx = s.ctx
    planner.plan(s.step, ctx)
    ctx.plan_results["kv"] = res["kv"].plan(s.kv, ctx)
    res["pool"].plan(s.pool, ctx)
    res["rope"].plan(s.rope, ctx)


def _replay(res, planner, s, promote=True):
    """What the GPU thread does from the promote on."""
    ctx, bucket, lease = s.ctx, s.ctx.slot_lease.bucket, s.ctx.slot_lease
    if planner is not None:
        if promote:
            _promote(res, planner, s)
        planner.flush(ctx.resident_plan)
    state = res["kv"]._static_plan_state(lease.slot, ("main", 0), bucket.num_tokens)
    ck = CGSlotKey(bucket=bucket, slot=lease.slot, label="main")
    s.replays = []
    rope = res["rope"]
    for _ in range(ctx.repeats):
        if planner is not None:
            planner.gather(s.captured)
        s.pages = state.token_to_page[: bucket.bs].tolist()
        s.offsets = state.token_to_cache[: bucket.bs].tolist()
        if isinstance(rope, LongRopeManager):
            # its positions and table ids, the two rows of one buffer
            both = rope._static_pos_ids[CGSlotKey(bucket=bucket, slot=lease.slot, label="main#longrope")]
            s.positions, s.table_ids = both.view(2, bucket.num_tokens)[:, : bucket.bs].tolist()
        else:
            s.positions = rope._static_pos_ids[ck][: bucket.bs].tolist()
        s.pool_slots = res["pool"]._cg_addressing[ck].slot_indices[: bucket.bs].tolist()
        s.replays.append(SimpleNamespace(
            pages=s.pages, offsets=s.offsets, positions=s.positions, pool_slots=s.pool_slots,
            table_ids=getattr(s, "table_ids", None),
        ))
        if planner is not None:
            planner.commit_in_graph(s.captured)
    res["kv"].commit(s.kv, ctx)
    res["pool"].commit(s.pool, ctx)
    res["rope"].commit(s.rope, ctx)
    if planner is not None:
        planner.commit(s.step, ctx)
    return s


def _abandon(res, planner) -> None:
    """A pre-plan thrown away, as `StepRunner.clear_preplan` does it: each resource's stage, then the planner's."""
    for key in ("kv", "pool", "rope"):
        res[key].clear_preplan()
    if planner is not None:
        planner.drop_stage()


def _setup(
    prompts: dict[int, int], cpu_offload_pages: int = 0, max_num_pages: int = 64, pool_slots: int = 9,
    longrope: bool | None = None,
):
    """The same requests prefilled on resident resources and on a host-planned
    reference. With ``longrope``, each request's prompt length picks its table;
    left None, the module's LongRoPE pass alternates each handle's table."""
    live = _resources(cpu_offload_pages, max_num_pages, pool_slots, longrope)
    ref = _resources(cpu_offload_pages, max_num_pages, pool_slots, longrope)
    planner = ResidentPlanner("n", {WALK}, {k: live[k] for k in ("kv", "pool", "rope")}, CPU, max_bs=4)
    for res in (live, ref):
        for rid, n in prompts.items():
            _ingest(res, rid, n if longrope else None)
            _host_step(res, [rid], [n])
    return live, ref, planner


def _same(a, b, real: int):
    assert a.pages[:real] == b.pages[:real]
    assert a.offsets[:real] == b.offsets[:real]
    assert a.positions[:real] == b.positions[:real]
    assert a.pool_slots[:real] == b.pool_slots[:real]
    if hasattr(b, "table_ids"):
        assert a.table_ids[:real] == b.table_ids[:real]


def _row(planner: ResidentPlanner, live, rid: int):
    tables = live["kv"]._resident
    slot = planner.slot_of(rid)
    n = int(tables.kv_len.view[slot, 0])
    cols = n // PAGE + (1 if n % PAGE else 0)
    return n, tables.block_table.view[slot, :cols].tolist()


def _assert_row(planner, live, rid):
    stream = live["kv"]._streams[rid]["main"]
    n, pages = _row(planner, live, rid)
    assert n == stream.stored_len
    assert pages == stream.page_indices[: -(-n // PAGE)]


# ---- the rows ----

def test_a_new_row_is_written_whole_by_its_first_step():
    live, ref, planner = _setup({1: 9})
    assert planner.slot_of(1) is None
    a = _captured_step(live, planner, [1], slot=0, bs=1)
    b = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(a, b, 1)
    _assert_row(planner, live, 1)
    assert planner.slot_of(1) != TRASH_SLOT


def test_steps_with_crossings_match_the_host_plan_and_the_host_lengths():
    live, ref, planner = _setup({1: 3, 2: 5, 3: 8})
    rids = [1, 2, 3]
    for t in range(40):
        a = _captured_step(live, planner, rids, slot=t % 2, bs=4)
        b = _captured_step(ref, None, rids, slot=t % 2, bs=4)
        _same(a, b, 3)
    tables = live["kv"]._resident
    for rid in rids:
        _assert_row(planner, live, rid)
        slot = planner.slot_of(rid)
        assert tables.host_len[slot] == live["kv"]._streams[rid]["main"].stored_len
        assert tables.host_cols[slot] == live["kv"]._streams[rid]["main"].stored_len // PAGE + (
            1 if live["kv"]._streams[rid]["main"].stored_len % PAGE else 0
        )


@pytest.mark.parametrize("repeats", [2, 3, PAGE], ids=lambda n: f"{n}_replays")
def test_a_repeated_step_addresses_each_replay_as_host_plans_would(repeats):
    """Every replay of a step that repeats writes and attends where a host plan
    of that iteration would, page crossings included, with no host work between
    replays; the host's mirrors then stand where the stream does."""
    # 17 is past LongRoPE's original length, so request 2 starts on the long table
    live, ref, planner = _setup({1: 3, 2: 17, 3: 8}, longrope=True)
    rids = [1, 2, 3]
    for t in range(6):
        a = _captured_step(live, planner, rids, slot=t % 2, bs=4, repeats=repeats)
        for i, replay in enumerate(a.replays):
            b = _captured_step(ref, None, rids, slot=(t + i) % 2, bs=4)
            assert (replay.offsets[:3], replay.positions[:3]) == (b.offsets[:3], b.positions[:3])
            if replay.table_ids is not None:  # each replay's table row advances with its position
                assert replay.table_ids[:3] == b.table_ids[:3]
            # a run reserves ahead, so its page numbers aren't the host's: each is the row's own
            for row, rid in enumerate(rids):
                page = live["kv"]._streams[rid]["main"].page_indices[replay.positions[row] // PAGE]
                assert replay.pages[row] == page
    tables = live["kv"]._resident
    for rid in rids:
        _assert_row(planner, live, rid)
        assert tables.host_len[planner.slot_of(rid)] == live["kv"]._streams[rid]["main"].stored_len


def test_a_repeat_feeds_each_replay_the_last_one_s_token_and_keeps_a_column_per_replay():
    """A replay overwrites its stop buffers and reads its static input, so a step
    that repeats hands each replay the token before it and keeps every one."""
    tokens = torch.tensor([5, 7])
    ids = torch.zeros(2, 1, dtype=torch.long)

    class Graph:
        def replay(self):
            tokens.copy_(ids.reshape(-1) + 1)

    outputs = BatchedModelOutput(check_stop_buffers={"new_token": tokens, "text_inputs": tokens})
    slot = SimpleNamespace(run=None, graph=Graph(), static_inputs={"input_ids": ids}, static_outputs=outputs)
    runner = AcceleratorGraphRunner.__new__(AcceleratorGraphRunner)
    runner.slot_for = lambda lease: slot
    runner._repeat_carries = {WALK: {"new_token": "input_ids"}}
    lease = SimpleNamespace(bucket=SimpleNamespace(graph_walk=WALK))
    wide = runner.repeat(lease, outputs, 3).check_stop_buffers
    assert wide["new_token"].tolist() == [[5, 6, 7], [7, 8, 9]]
    assert wide["text_inputs"] is wide["new_token"]

    # a walk that never accepted repeats can't run several: every resource would commit them
    runner._repeat_carries = {}
    assert runner.repeat(lease, outputs, 1) is outputs
    with pytest.raises(ValueError, match="never accepted repeats"):
        runner.repeat(lease, outputs, 3)


@pytest.mark.parametrize("repeats", [1, 3], ids=lambda n: f"{n}_replays")
def test_a_row_a_host_step_moved_does_not_rewind_on_each_replay(repeats):
    """A one-token host step leaves a row's length to be refreshed. A run after
    it refreshes it once, not at the head of every replay; a one-iteration step
    writes it as a cell on the graph's scatter, with nothing to flush."""
    live, ref, planner = _setup({1: 5})
    _captured_step(live, planner, [1], slot=0, bs=1)
    _captured_step(ref, None, [1], slot=0, bs=1)
    step, ctx = _host_step(live, [1], [1], walk=WALK)
    planner.commit(step, ctx)
    _host_step(ref, [1], [1], walk=WALK)
    a = _captured_step(live, planner, [1], slot=1, bs=1, repeats=repeats)
    for i, replay in enumerate(a.replays):
        b = _captured_step(ref, None, [1], slot=(1 + i) % 2, bs=1)
        assert (replay.offsets[:1], replay.positions[:1]) == (b.offsets[:1], b.positions[:1])
    if repeats == 1:
        assert not a.ctx.resident_plan.writes.rows, "a one-iteration step flushed a run the scatter writes as a cell"


def test_a_steady_batch_keeps_its_row():
    live, ref, planner = _setup({1: 1, 2: 1})
    del ref
    _captured_step(live, planner, [1, 2], slot=0, bs=2)
    buffers = planner.buffers(BucketKey(WALK, 2, 2), 0)
    before = buffers.slots.clone()
    last = planner._last_slots
    _captured_step(live, planner, [1, 2], slot=0, bs=2)
    assert planner._last_slots is last
    assert torch.equal(buffers.slots, before)


def test_padding_rows_read_the_trash_row_and_leave_it_alone():
    live, ref, planner = _setup({1: 6})
    for t in range(9):
        a = _captured_step(live, planner, [1], slot=t % 2, bs=4)
        b = _captured_step(ref, None, [1], slot=t % 2, bs=4)
        _same(a, b, 1)
        assert a.pages[1:] == [SINK_PAGE] * 3
        assert a.offsets[1:] == [0] * 3
        assert a.pool_slots[1:] == [SINK_SLOT] * 3
        assert a.positions[1:] == [0] * 3
    tables = live["kv"]._resident
    assert int(tables.kv_len.view[TRASH_SLOT, 0]) == 0
    assert tables.block_table.view[TRASH_SLOT].eq(SINK_PAGE).all()
    assert int(live["pool"]._resident_table.view[TRASH_SLOT, 0]) == SINK_SLOT


def test_a_resident_step_reads_its_rows_state_not_their_start():
    """A replay leaves `has_state` as the capture marked it, every row without state, so `gather` would read starts."""
    live, ref, planner = _setup({1: 3})
    del ref
    pool = live["pool"]
    pool.block("state", 0)[pool._slots[1]["main"].index] = torch.tensor([7.0, 7.0])
    for t in range(3):
        _captured_step(live, planner, [1], slot=t % 2, bs=2)
        assert pool.gather("state", 0)[0].tolist() == [7.0, 7.0], "the row would read its start"


def test_a_mixed_step_leaves_the_next_decode_step_a_ready_row():
    live, ref, planner = _setup({1: 3})
    for t in range(3):
        _captured_step(live, planner, [1], slot=t % 2, bs=1)
        _captured_step(ref, None, [1], slot=t % 2, bs=1)
    # a request's prompt beside the decode row, on the host plan; the decode row crosses here
    for res in (live, ref):
        _ingest(res, 2)
        step, ctx = _host_step(res, [1, 2], [1, 7], walk="mixed")
        if res is live:
            planner.commit(step, ctx)
    # and again, so the decode row is two columns behind
    for _ in range(5):
        for res in (live, ref):
            step, ctx = _host_step(res, [1, 2], [1, 1], walk="mixed")
            if res is live:
                planner.commit(step, ctx)
    a = _captured_step(live, planner, [1, 2], slot=0, bs=2)
    b = _captured_step(ref, None, [1, 2], slot=0, bs=2)
    _same(a, b, 2)
    _assert_row(planner, live, 1)
    _assert_row(planner, live, 2)


def test_a_resident_step_leaves_the_addressing_memo_to_host_steps():
    live, ref, planner = _setup({1: 3, 2: 5})
    del ref
    pool = live["pool"]
    for slot in (0, 1):
        _captured_step(live, planner, [1, 2], slot=slot, bs=2)
    _host_step(live, [1, 2], [1, 1], walk="mixed")
    memo, version = pool._addressing_memo["main"], pool._version
    for t in range(6):
        s = _captured_step(live, planner, [1, 2], slot=t % 2, bs=2)
        assert s.pool_slots == [pool._slots[r]["main"].index for r in (1, 2)]
    assert pool._addressing_memo["main"] is memo
    assert pool._version == version
    _host_step(live, [1, 2], [1, 1], walk="mixed")
    addressing = pool._current["main"]
    assert addressing.host_slot_indices is memo[1]
    assert addressing.host_slot_indices == [pool._slots[r]["main"].index for r in (1, 2)]


def test_a_stage_is_timed_under_the_step_plan_phase(monkeypatch):
    live, ref, planner = _setup({1: 3})
    del ref
    seen = []
    laps = resident_mod.PhaseLaps
    monkeypatch.setattr(resident_mod, "PhaseLaps", lambda prefix: seen.append(prefix) or laps(prefix))
    s = _captured_step(live, planner, [1], slot=0, bs=1, run=False)
    s.ctx.plan_phase = "res.plan_fresh"
    _replay(live, planner, s)
    assert seen == ["res.plan_fresh.resident."]


def test_an_abandoned_plan_that_rewrote_a_row_behind_by_columns_writes_it_again():
    live, ref, planner = _setup({1: 3})
    a = _captured_step(live, planner, [1], slot=0, bs=1)
    b = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(a, b, 1)
    # two page boundaries go by on the host
    for res in (live, ref):
        for _ in range(6):
            step, ctx = _host_step(res, [1], [1], walk="mixed")
            if res is live:
                planner.commit(step, ctx)
    assert 1 in planner._touched
    staged = _captured_step(live, planner, [1], slot=1, bs=1, preplan=True, run=False)
    assert 1 in staged.ctx.resident_plan.synced
    _abandon(live, planner)
    c = _captured_step(live, planner, [1], slot=0, bs=1)
    d = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(c, d, 1)
    _assert_row(planner, live, 1)


def test_a_position_offset_carries_through_a_row():
    """A vision prompt advances positions by less than its tokens."""
    live, ref, planner = _setup({})
    for res in (live, ref):
        _ingest(res, 1)
        _host_step(res, [1], [10], walk="prefill_vision", advance=(6,))
    a = _captured_step(live, planner, [1], slot=0, bs=1)
    b = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(a, b, 1)
    assert a.positions[0] == 6


def test_longrope_rows_read_their_own_half_of_the_table():
    """Short and long requests side by side, each row's table id on its own half:
    through page crossings, a row joining, and rows trading places, so a slot's
    neighbour reads the other half."""
    prompts = {1: 3, 2: 17, 3: 8, 4: 20}
    long = {rid for rid, n in prompts.items() if LONGROPE.is_long(n)}
    assert long == {2, 4}
    live, ref, planner = _setup({rid: prompts[rid] for rid in (1, 2, 3)}, longrope=True)
    batches = [[1, 2, 3]] * 6 + [[2, 1, 4, 3]] * 6 + [[4, 3, 2, 1]] * 6
    for t, rids in enumerate(batches):
        if t == 6:
            for res in (live, ref):
                _ingest(res, 4, prompts[4])
                _host_step(res, [4], [prompts[4]])
        a = _captured_step(live, planner, rids, slot=t % 2, bs=4)
        b = _captured_step(ref, None, rids, slot=t % 2, bs=4)
        _same(a, b, len(rids))
        half = [MAX_SEQ_LEN if rid in long else 0 for rid in rids]
        assert a.table_ids[: len(rids)] == [p + h for p, h in zip(a.positions[: len(rids)], half, strict=True)]
        # a padding row reads the trash row, in range of the table
        assert all(0 <= i < 2 * MAX_SEQ_LEN for i in a.table_ids)


def test_a_chunked_prefill_row_is_whole_at_its_first_decode_step():
    live, ref, planner = _setup({})
    for res in (live, ref):
        _ingest(res, 1)
        for chunk in (8, 8, 3):
            step, ctx = _host_step(res, [1], [chunk], walk="prefill")
            if res is live:
                planner.commit(step, ctx)
    a = _captured_step(live, planner, [1], slot=0, bs=1)
    b = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(a, b, 1)
    _assert_row(planner, live, 1)


def test_more_chunks_after_decode_rewrite_the_row():
    live, ref, planner = _setup({1: 2})
    _captured_step(live, planner, [1], slot=0, bs=1)
    _captured_step(ref, None, [1], slot=0, bs=1)
    for res in (live, ref):
        step, ctx = _host_step(res, [1], [9], walk="prefill")
        if res is live:
            planner.commit(step, ctx)
    assert 1 in planner._touched
    a = _captured_step(live, planner, [1], slot=1, bs=1)
    b = _captured_step(ref, None, [1], slot=1, bs=1)
    _same(a, b, 1)
    _assert_row(planner, live, 1)
    assert not planner._touched


def test_a_fork_touches_the_row_and_forgets_its_columns():
    live, ref, planner = _setup({1: 9})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    kv = live["kv"]
    kv._touch_plan_cache(1)
    assert 1 in planner._touched
    assert kv._resident.host_cols[planner.slot_of(1)] == 0


def test_a_row_whose_pages_moved_is_rewritten():
    """A stream on other pages, as a fork or reset can leave it. Its hook is `_touch_plan_cache(rid)`."""
    live, ref, planner = _setup({1: 9})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    kv = live["kv"]
    stream = kv._streams[1]["main"]
    moved = kv._arena.acquire(len(stream.page_indices))
    kv._arena.release(stream.page_indices)
    stream.page_indices.assign(moved)
    kv._touch_plan_cache(1)
    assert 1 in planner._touched
    s = _captured_step(live, planner, [1], slot=1, bs=1)
    assert s.pages[0] == moved[-1]
    _assert_row(planner, live, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the host page pool is page-locked")
def test_a_real_offload_gives_the_slot_up_and_its_reload_is_written_whole():
    device = torch.device("cuda")
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=16, page_size=PAGE,
            cpu_offload_pages=16,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=device, dtype=torch.float32,
    )
    kv._cg_max_seq_len = 64
    planner = ResidentPlanner("n", {WALK}, {"kv": kv}, device, max_bs=2)
    engine = _offload_engine({"kv": kv}, planner)
    kv.ingest_request(1, KVReqConfig())
    segments = (Segment(1, "main", 9),)
    ctx = StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False)
    step = KVStep(segments=segments)
    assert kv.admit(step, ctx).ok
    ctx.plan_results["kv"] = kv.plan(step, ctx)
    kv.commit(step, ctx)
    with planner._lock:
        planner._slot_of[1] = planner._free.pop()
    assert engine.offload_request("n", 1) > 0
    assert planner.slot_of(1) is None
    assert not planner._touched
    torch.cuda.synchronize()
    assert engine.reload_request("n", 1)
    assert not planner._touched
    assert planner.slot_of(1) is None


def test_an_abandoned_preplan_writes_nothing_and_gives_its_rows_back():
    live, ref, planner = _setup({1: 3})
    a = _captured_step(live, planner, [1], slot=0, bs=1)
    b = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(a, b, 1)
    # a host step dirties the row, a pre-plan takes it, and the step never runs
    for res in (live, ref):
        step, ctx = _host_step(res, [1], [6], walk="prefill")
        if res is live:
            planner.commit(step, ctx)
    table_before = planner.store.clone()
    staged = _captured_step(live, planner, [1], slot=1, bs=1, preplan=True, run=False)
    assert staged.ctx.resident_plan.synced == {1}
    assert torch.equal(planner.store, table_before)
    _abandon(live, planner)
    # the next plan is another step: the row comes back, and is compared with the host then
    c = _captured_step(live, planner, [1], slot=0, bs=1)
    d = _captured_step(ref, None, [1], slot=0, bs=1)
    _same(c, d, 1)
    _assert_row(planner, live, 1)


def test_a_refused_admit_drops_the_stage_naming_its_pages():
    """The unwind gives back the page a pre-plan staged a crossing into. With no
    commit in between, a retry over the same rows reserves another page, and it
    must not promote the stage's cell naming the old one."""
    live, ref, planner = _setup({1: 3, 2: 4})
    for res, p in ((live, planner), (ref, None)):
        _captured_step(res, p, [1], slot=0, bs=1)
        # row 1 holds 4 tokens: the next one opens a page, which the pre-plan stages
        s = _captured_step(res, p, [1], slot=1, bs=1, preplan=True, run=False)
        # refused, as `StepRunner.admit` unwinds it
        res["pool"].rollback_admit(s.pool, s.ctx)
        res["kv"].rollback_admit(s.kv, s.ctx)
        _abandon(res, p)
        # a teardown frees pages before the retry, so its admit draws another
        for key in ("kv", "pool", "rope"):
            res[key].remove_request(2)
    a = _captured_step(live, planner, [1], slot=1, bs=1)
    b = _captured_step(ref, None, [1], slot=1, bs=1)
    _same(a, b, 1)
    _assert_row(planner, live, 1)


def test_a_new_row_abandoned_before_its_first_step_is_still_written():
    live, ref, planner = _setup({1: 6})
    staged = _captured_step(live, planner, [1], slot=0, bs=1, preplan=True, run=False)
    assert planner.slot_of(1) is not None
    _abandon(live, planner)
    del staged
    c = _captured_step(live, planner, [1], slot=1, bs=1)
    d = _captured_step(ref, None, [1], slot=1, bs=1)
    _same(c, d, 1)
    _assert_row(planner, live, 1)


def test_an_abandoned_stage_of_a_steady_batch_is_staged_again(monkeypatch):
    """Its slot row went out on the plan stream, and the step replacing it waits on no
    event for that, so an equal row is no reason to skip the copy on its own stream."""
    live, ref, planner = _setup({1: 3, 2: 5})
    del ref
    _captured_step(live, planner, [1, 2], slot=0, bs=2)
    _captured_step(live, planner, [1, 2], slot=0, bs=2, preplan=True, run=False)
    _abandon(live, planner)
    buffers = planner.buffers(BucketKey(WALK, 2, 2), 0)
    copies = []
    real = planner._stager.copy_
    monkeypatch.setattr(planner._stager, "copy_", lambda dst, *a, **k: (copies.append(dst), real(dst, *a, **k))[1])
    s = _captured_step(live, planner, [1, 2], slot=0, bs=2)
    assert any(dst is buffers.slots for dst in copies)
    _assert_step_read_its_streams(live, s, [1, 2])
    # and a steady step after it still copies nothing
    copies.clear()
    _captured_step(live, planner, [1, 2], slot=0, bs=2)
    assert not any(dst is buffers.slots for dst in copies)


def test_a_promoted_preplan_reuses_its_stage():
    live, ref, planner = _setup({1: 3})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    s = _captured_step(live, planner, [1], slot=1, bs=1, preplan=True, run=False)
    plan = s.ctx.resident_plan
    assert planner._staged is plan
    _replay(live, planner, s)
    assert planner._staged is None
    assert s.ctx.resident_plan is plan
    _assert_row(planner, live, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels run on CUDA")
def test_the_captured_kernels_match_the_torch_ops():
    from mstar.engine.resources.kv.resident import KVResidentTables
    from mstar.engine.resources.resident import advance_column, gather_column, scatter_cells

    def run(device):
        store = torch.arange(100, 100 + 7 * 20, device=device, dtype=torch.long)
        slots = torch.tensor([3, 1, 0, 0], device=device)
        cells = torch.tensor([[7, 0, 15, 0], [55, 0, 66, 0]], device=device)
        scatter_cells(store, cells)
        out = torch.zeros(4, dtype=torch.long, device=device)
        small = torch.zeros(4, dtype=torch.int32, device=device)
        gather_column(store, slots, 7, 1, out)
        gather_column(store, slots, 7, 2, small, plus=out)
        advance_column(store, slots, 7, 1)
        tables = SimpleNamespace(
            planner=SimpleNamespace(store=store), page_size=4, key="kv",
            block_table=SimpleNamespace(stride=7, col=3), kv_len=SimpleNamespace(stride=7, col=1), group_tables=tuple,
        )
        store[slots * 7 + 1] = torch.tensor([9, 5, 0, 0], device=device)
        pages = torch.zeros(4, dtype=torch.long, device=device)
        offsets = torch.zeros(4, dtype=torch.long, device=device)
        step = SimpleNamespace(
            slots=slots, bucket=SimpleNamespace(bs=4), buffers=SimpleNamespace(
                cells=torch.zeros((2, 8), dtype=torch.long, device=device), kv_len={"kv": out},
            ), streams={"kv": resident_mod.ResidentStream("main", reads=False)}, group_tables={},
        )
        KVResidentTables.gather(tables, step, pages, offsets)
        return [t.tolist() for t in (store, out, small, pages, offsets)]

    assert run(torch.device("cuda")) == run(CPU)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
@pytest.mark.parametrize("ring", [0, 3])
def test_the_write_slots_kernel_matches_the_torch_ops_on_a_ring(ring):
    """A verify block's write slots off a block table, and off a window group's ring, whose column of logical page
    ``p`` is ``p % ring``: the kernel a capture records gives what the CPU's ops do."""
    from mstar.engine.resources.kv.resident import _write_slots
    from mstar.engine.resources.resident import ResidentTable

    def run(device):
        store = torch.arange(1000, 1000 + 6 * 16, device=device, dtype=torch.long)
        slots = torch.tensor([4, 1, 2], device=device)
        kv_len = torch.tensor([3, 9, 0], device=device)
        pages = torch.full((12,), -1, dtype=torch.long, device=device)
        offsets = torch.full((12,), -1, dtype=torch.long, device=device)
        table = ResidentTable(8)
        table.col, table.stride = 5, 16
        _write_slots(store, slots, kv_len, table, 4, ring, 4, pages, offsets)
        return pages.tolist(), offsets.tolist()

    assert run(torch.device("cuda")) == run(CPU)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
@pytest.mark.parametrize("pad", [0, 2])
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize(("ring", "window"), [(0, 0), (0, 9), (5, 9)])
def test_the_row_gather_kernel_matches_the_torch_ops(ring, window, block, pad):
    """An attention's rows of a resident step (`kv.resident.gather_rows`), a step's rows or a block's queries, off a
    block table, a windowed one, and a window group's ring: the kernel a capture records gives what the CPU's ops
    do. ``pad`` columns past each row's pages hold the sink page, the rest what they held."""
    from mstar.engine.resources.kv.plan import SINK_PAGE
    from mstar.engine.resources.kv.resident import gather_rows
    from mstar.engine.resources.resident import ResidentTable

    def run(device, pad):
        store = torch.arange(1000, 1000 + 6 * 24, device=device, dtype=torch.long)
        store[:24] = 0  # the trash row
        slots = torch.tensor([4, 1, 2, 0], device=device)
        kv_len = torch.tensor([3, 30, 17, 0], device=device)
        table = ResidentTable(ring or 12)
        table.col, table.stride = 6, 24
        rows = 4 * (4 if block else 1)
        cu = None if block else torch.full((rows + 1,), -1, dtype=torch.int32, device=device)
        lens = torch.full((rows,), -1, dtype=torch.int32, device=device)
        out = torch.full((rows, 7), -1, dtype=torch.int32, device=device)
        gather_rows(store, slots, kv_len, table, ring, 4, 4, window, block, out, lens, cu, pad=pad)
        return [t.tolist() for t in (out, lens, cu) if t is not None]

    got = run(torch.device("cuda"), pad)
    assert got == run(CPU, pad)
    want = run(CPU, 0)[0]
    for row in want:
        held = sum(v != -1 for v in row)
        row[held:held + pad] = [SINK_PAGE] * len(row[held:held + pad])
    assert got[0] == want


@pytest.mark.parametrize(("block", "cu_rows"), [(False, None), (False, 4), (True, 5)])
def test_the_row_gather_refuses_offsets_that_dont_match_its_rows(block, cu_rows):
    """A step's rows take ``rows + 1`` query offsets and a block's queries none: on CUDA a missing buffer was the
    lengths', one past whose end the kernel wrote."""
    from mstar.engine.resources.kv.resident import gather_rows
    from mstar.engine.resources.resident import ResidentTable

    table = ResidentTable(12)
    table.col, table.stride = 0, 12
    cu = None if cu_rows is None else torch.zeros(cu_rows, dtype=torch.int32)
    with pytest.raises(ValueError, match="query offsets"):
        gather_rows(torch.zeros(24, dtype=torch.long), torch.tensor([1] * 4), torch.zeros(4, dtype=torch.long), table,
                    0, 4, 1, 0, block, torch.zeros(4, 3, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), cu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
@pytest.mark.parametrize(("ring", "window"), [(0, 0), (0, 9), (6, 9)])
def test_a_resident_block_step_gives_trtllm_the_rows_of_the_host_plan(ring, window):
    """A draft block's resident rows (`FmhaBlockWrapper.gather_block`), off a block table, a windowed one and a
    window group's ring: each query's pages and key count are those `PagedIndptrs.per_query` plans on the host over
    the same pages, the block's keys included."""
    from mstar.engine.resources.attn.wrappers import FmhaBlockWrapper
    from mstar.engine.resources.kv.plan import PagedIndptrs
    from mstar.engine.resources.kv.resident import GroupTable
    from mstar.engine.resources.resident import ResidentTable

    cuda, page, span, stride, col = torch.device("cuda"), 4, 3, 24, 2
    store = torch.zeros(6 * stride, dtype=torch.long, device=cuda)
    lens = {4: 1, 1: 30, 2: 17}
    slots = [4, 1, 2, 0]  # a padding row last, on the trash row
    width = ring or 16
    for slot in lens:
        store[slot * stride + col: slot * stride + col + width] = torch.arange(100 * slot, 100 * slot + width)
    kv_len = torch.tensor([lens.get(s, 0) for s in slots], device=cuda)
    rows = len(slots) * span
    wrapper = SimpleNamespace(
        batch_size=rows, span=span, _page_size=page, _window=window,
        _table=torch.full((rows, 12), -1, dtype=torch.int32, device=cuda),
        _lens=torch.full((rows,), -1, dtype=torch.int32, device=cuda),
    )
    table = ResidentTable(width)
    table.col, table.stride = col, stride
    group = GroupTable(table, page, ring)
    FmhaBlockWrapper.gather_block(wrapper, store, torch.tensor(slots, device=cuda), kv_len, group)

    totals = [n + span for n in kv_len.tolist()]
    pages = [-(-n // page) for n in totals]
    cells = store.view(6, stride)[:, col:].cpu()
    indices = [int(cells[s, p % ring if ring else p]) for s, n in zip(slots, pages, strict=True) for p in range(n)]
    plan = PagedIndptrs(
        qo_indptr=torch.arange(len(slots) + 1, dtype=torch.int32) * span,
        paged_kv_indptr=torch.tensor([0, *itertools.accumulate(pages)], dtype=torch.int32),
        paged_kv_indices=torch.tensor(indices, dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([n - (p - 1) * page for n, p in zip(totals, pages, strict=True)],
                                            dtype=torch.int32),
        kv_lens=torch.tensor(totals, dtype=torch.int32),
    ).per_query(page, window or 10**6, rows)
    kvp = plan.paged_kv_indptr.tolist()
    for r in range(rows):
        want = plan.paged_kv_indices[kvp[r]: kvp[r + 1]].tolist()
        assert wrapper._table[r, : len(want)].tolist() == want, f"query {r}'s pages"
        assert int(wrapper._lens[r]) == int(plan.kv_lens[r]), f"query {r}'s key count"


def test_the_host_lengths_of_a_graph_indexed_step_match_the_host_plan():
    """What the KV plan hands an attention that reads its pages off the tables:
    the same indptr, lengths and last page lengths as the full host plan of the
    step, padding rows included."""
    live, ref, planner = _setup({1: 3, 2: 5, 3: 8})
    rids = [1, 2, 3]
    for t in range(12):
        a = _captured_step(live, planner, rids, slot=t % 2, bs=4, run=False)
        _promote(live, planner, a)
        got = live["kv"]._resident.decode_indptrs(a.ctx.resident_plan, 4)
        b = _captured_step(ref, None, rids, slot=t % 2, bs=4, run=False)
        want = b.ctx.plan_results["kv"]["main"].cpu_indptrs
        for field in ("qo_indptr", "paged_kv_indptr", "paged_kv_last_page_len", "kv_lens"):
            assert getattr(got, field).tolist() == getattr(want, field).tolist(), (t, field)
        _replay(live, planner, a, promote=False)
        _replay(ref, None, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
@pytest.mark.parametrize("appends", [True, False])
def test_the_graph_built_page_arrays_match_the_host_lengths_and_the_block_table(appends):
    from mstar.engine.resources.attn.wrappers import FlashInferDecodeWrapper
    from mstar.engine.resources.kv.resident import KVResidentTables

    cuda = torch.device("cuda")
    stride, block_col, page = 40, 2, 4
    store = torch.zeros(6 * stride, dtype=torch.long, device=cuda)
    lens = {1: 9, 3: 0, 4: 4, 5: 130}
    for slot, n in lens.items():
        store[slot * stride + 1] = n
        cols = n // page + 1
        store[slot * stride + block_col: slot * stride + block_col + cols] = torch.arange(
            100 * slot, 100 * slot + cols,
        )
    order = [5, 1, 3, 4]
    bs = 6  # two padding rows, at the trash row
    slots = torch.tensor(order + [TRASH_SLOT] * (bs - len(order)), device=cuda)
    kv_len = store[slots * stride + 1].clone()
    capacity = 64
    attn = SimpleNamespace(
        _paged_kv_indptr_buf=torch.full((bs + 1,), -1, dtype=torch.int32, device=cuda),
        _paged_kv_indices_buf=torch.full((capacity,), -1, dtype=torch.int32, device=cuda),
        _paged_kv_last_page_len_buf=torch.full((bs,), -1, dtype=torch.int32, device=cuda),
    )
    FlashInferDecodeWrapper.gather_resident(
        SimpleNamespace(attn_wrapper=attn, page_size=page), store, slots, kv_len, stride, block_col, appends=appends,
    )

    host_len = torch.zeros(6, dtype=torch.long).numpy()
    for slot, n in lens.items():
        host_len[slot] = n
    tables = SimpleNamespace(host_len=host_len, page_size=page, key="kv", _qo_indptr={})
    streams = {"kv": SimpleNamespace(reads=not appends, span=1)}
    plan = SimpleNamespace(slots=torch.tensor(order).numpy(), writes=SimpleNamespace(streams=streams), repeats=1)
    want = KVResidentTables.decode_indptrs(tables, plan, bs)
    assert attn._paged_kv_indptr_buf.tolist() == want.paged_kv_indptr.tolist()
    assert attn._paged_kv_last_page_len_buf.tolist() == want.paged_kv_last_page_len.tolist()
    read = {s: max(lens[s] + appends, 1) for s in order}
    pages = [list(range(100 * s, 100 * s + (read[s] - 1) // page + 1)) for s in order]
    pages += [[SINK_PAGE]] * (bs - len(order))
    end = int(want.paged_kv_indptr[-1])
    assert attn._paged_kv_indices_buf[:end].tolist() == [p for row in pages for p in row]

@pytest.mark.parametrize("reads", [False, True], ids=["appends", "reads"])
def test_a_step_that_repeats_plans_its_schedule_for_its_last_replay(reads):
    """The graph builds each replay's page arrays, but the host plans the
    schedule once: for the longest rows, which a shorter replay's lengths fit."""
    from mstar.engine.resources.kv.resident import KVResidentTables

    tables = SimpleNamespace(host_len=torch.tensor([0, 15, 3]).numpy(), page_size=16, key="kv", _qo_indptr={})
    streams = {"kv": SimpleNamespace(reads=reads, span=1)}
    plan = SimpleNamespace(slots=torch.tensor([1, 2]).numpy(), writes=SimpleNamespace(streams=streams), repeats=4)

    got = KVResidentTables.decode_indptrs(tables, plan, 3)

    # the padding row reads its one sink token
    assert got.kv_lens.tolist() == ([15, 3, 1] if reads else [19, 7, 1])
    assert got.paged_kv_indptr.tolist() == ([0, 1, 2, 3] if reads else [0, 2, 3, 4])


# ---- slots ----

def test_a_freed_slot_waits_for_the_last_step_that_read_it():
    live, ref, planner = _setup({1: 3})
    del ref
    # step N reads the slot and is still running: planned, not committed
    s = _captured_step(live, planner, [1], slot=0, bs=1, preplan=True, run=False)
    _promote(live, planner, s)
    slot = int(s.ctx.resident_plan.slots[0])
    seq = s.ctx.resident_plan.seq
    planner.release(1)
    assert (slot, seq) in planner._cooling
    with planner._lock:
        assert slot not in planner._take_slots(7, seq + 1)
    # commit lets the slot go; its late advance landed on the old owner's row
    _replay(live, planner, s, promote=False)
    with planner._lock:
        assert planner._take_slots(1, seq + 2) == [slot]


def test_a_late_commit_cannot_touch_the_next_owner():
    live, ref, planner = _setup({1: 3, 2: 5})
    del ref
    s = _captured_step(live, planner, [1], slot=0, bs=1, preplan=True, run=False)
    old = int(s.ctx.resident_plan.slots[0])
    planner.release(1)
    _abandon(live, planner)
    a = _captured_step(live, planner, [2], slot=1, bs=1, preplan=True, run=False)
    assert int(a.ctx.resident_plan.slots[0]) != old


def test_release_purges_the_handle():
    live, ref, planner = _setup({1: 3})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    planner.touch(1)
    planner.release(1)
    assert planner.slot_of(1) is None
    assert not planner._touched and 1 not in planner._row_set
    assert planner._last_rids is None


def test_a_stage_over_a_released_row_does_not_promote():
    live, ref, planner = _setup({1: 3})
    del ref
    s = _captured_step(live, planner, [1], slot=0, bs=1, preplan=True, run=False)
    old = s.ctx.resident_plan
    planner.release(1)
    assert planner._staged is old
    for key in ("kv", "pool", "rope"):
        live[key].clear_preplan()
    _replay(live, planner, s)
    assert s.ctx.resident_plan is not old
    assert planner.slot_of(1) is not None


def test_a_recycled_handle_gets_a_fresh_row():
    live, ref, planner = _setup({1: 9})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    kv = live["kv"]
    kv.remove_request(1)
    live["pool"].remove_request(1)
    live["rope"].remove_request(1)
    planner.release(1)
    _ingest(live, 1)
    _host_step(live, [1], [2])
    _captured_step(live, planner, [1], slot=1, bs=1)
    _assert_row(planner, live, 1)


def _slot_ledger(planner: ResidentPlanner) -> None:
    """Every request slot is exactly one of free, cooling or held."""
    held = list(planner._slot_of.values())
    cooling = [slot for slot, _ in planner._cooling]
    assert sorted(held + cooling + planner._free) == list(range(1, planner.max_slots))


def _assert_step_read_its_streams(live, s, rids) -> None:
    """What the replay addressed against the host, which has committed the step since."""
    for i, rid in enumerate(rids):
        stream = live["kv"]._streams[rid]["main"]
        wrote = stream.stored_len - 1
        assert s.pages[i] == stream.page_indices[wrote // PAGE]
        assert s.offsets[i] == wrote % PAGE
        assert s.positions[i] == live["rope"].position(rid, "main") - 1
        assert s.pool_slots[i] == live["pool"]._slots[rid]["main"].index
        rope = live["rope"]
        if isinstance(rope, LongRopeManager):
            assert s.table_ids[i] == s.positions[i] + (MAX_SEQ_LEN if rid in rope._long_rids else 0)


def _assert_held_rows(planner, live) -> None:
    """A row nothing touched holds what its stream says."""
    for rid in planner._slot_of:
        if rid not in planner._touched:
            _assert_row(planner, live, rid)


def _recycle(live, planner, rid: int, tokens: int) -> None:
    """The request ends, and its handle comes back as another's."""
    for key in ("kv", "pool", "rope"):
        live[key].remove_request(rid)
    planner.release(rid)
    _ingest(live, rid)
    step, ctx = _host_step(live, [rid], [tokens])
    planner.commit(step, ctx)


@pytest.mark.parametrize("seed", range(4))
def test_more_live_requests_than_slots_run_off_the_cache(seed):
    """B=4, so 8 slots and the trash row, under 20 live requests taking turns, with
    pre-plans, abandoned ones, host steps and teardowns mixed in. Nothing raises,
    a displaced row is written whole when it next runs, the victims are the least
    recently run, and every row a step reads is its stream."""
    rng = random.Random(seed)
    prompts = {rid: 1 + rid % 7 for rid in range(1, 21)}
    live, ref, planner = _setup(prompts, max_num_pages=1024, pool_slots=32)
    del ref
    assert planner.max_slots == 9
    order, at, displaced, returned = list(prompts), 0, set(), 0
    for t in range(300):
        rows = [order[(at + i) % len(order)] for i in range(rng.randint(1, 4))]
        at += len(rows)
        roll = rng.random()
        if roll < 0.1:
            recycled = rng.choice(order)
            _recycle(live, planner, recycled, rng.randint(1, 9))
            displaced.discard(recycled)
        elif roll < 0.2:
            step, ctx = _host_step(live, rows, [1] * len(rows), walk="mixed")
            planner.commit(step, ctx)
        elif roll < 0.3:
            _captured_step(live, planner, rows, slot=t % 2, bs=4, preplan=True, run=False)
            _abandon(live, planner)
        before = {rid: int(planner._last_read[slot]) for rid, slot in planner._slot_of.items()}
        s = _captured_step(live, planner, rows, slot=t % 2, bs=4, preplan=rng.random() < 0.5)
        _assert_step_read_its_streams(live, s, rows)
        for rid in rows:
            _assert_row(planner, live, rid)
            assert planner.slot_of(rid) != TRASH_SLOT
            if rid in displaced:
                assert rid in s.ctx.resident_plan.synced
                returned += 1
                displaced.discard(rid)
        gone = before.keys() - planner._slot_of.keys()
        displaced |= gone
        kept = before.keys() - gone - set(rows)
        if gone and kept:
            assert max(before[rid] for rid in gone) <= min(before[rid] for rid in kept)
        _slot_ledger(planner)
        _assert_held_rows(planner, live)
        live["kv"].assert_pages_conserved()
    assert returned > 100


def test_a_displaced_row_is_written_whole_with_its_lengths():
    live, ref, planner = _setup({rid: 5 + rid for rid in range(1, 12)}, max_num_pages=256, pool_slots=16)
    del ref
    # eight rows fill the slots, the oldest step's first
    _captured_step(live, planner, [1, 2, 3, 4], slot=0, bs=4)
    _captured_step(live, planner, [5, 6, 7, 8], slot=1, bs=4)
    assert not planner._free
    victim_slot = planner.slot_of(1)
    s = _captured_step(live, planner, [9], slot=0, bs=4)
    assert planner.slot_of(1) is None
    assert planner.slot_of(9) == victim_slot
    assert s.ctx.resident_plan.synced == {9}
    tables = live["kv"]._resident
    assert tables.host_len[victim_slot] == live["kv"]._streams[9]["main"].stored_len
    _assert_row(planner, live, 9)
    # the next victims are the rest of the oldest step, in the order they took slots
    _captured_step(live, planner, [10], slot=1, bs=4)
    assert planner.slot_of(2) is None and planner.slot_of(3) is not None
    # and the first comes back through the new-request path
    s = _captured_step(live, planner, [1], slot=0, bs=4)
    assert s.ctx.resident_plan.synced == {1}
    _assert_step_read_its_streams(live, s, [1])
    _assert_row(planner, live, 1)
    assert tables.host_len[planner.slot_of(1)] == live["kv"]._streams[1]["main"].stored_len


def test_a_step_does_not_displace_its_own_rows_or_the_step_behind_it():
    live, ref, planner = _setup({rid: 3 for rid in range(1, 16)}, max_num_pages=256, pool_slots=20)
    del ref
    _captured_step(live, planner, [1, 2, 3, 4], slot=0, bs=4)
    _captured_step(live, planner, [5, 6, 7, 8], slot=1, bs=4)
    # planned behind a step that hasn't committed: its rows are out of reach
    behind = _captured_step(live, planner, [5, 6, 7, 8], slot=1, bs=4, preplan=True, run=False)
    _promote(live, planner, behind)
    s = _captured_step(live, planner, [9, 10, 11, 12], slot=0, bs=4, run=False)
    planner.plan(s.step, s.ctx)
    assert set(planner._slot_of) == {5, 6, 7, 8, 9, 10, 11, 12}
    # the late commit advances the rows it read, none of them taken
    _replay(live, planner, behind, promote=False)
    _assert_row(planner, live, 5)


def test_a_step_keeps_its_own_oldest_row_and_a_victim_leaves_no_marks():
    live, ref, planner = _setup({rid: 3 for rid in range(1, 12)}, max_num_pages=256, pool_slots=16)
    del ref
    _captured_step(live, planner, [1, 2, 3, 4], slot=0, bs=4)
    _captured_step(live, planner, [5, 6, 7, 8], slot=1, bs=4)
    planner.touch(2)
    planner.touch(3)
    # 1 is the oldest and in the step, so the victims come after it
    s = _captured_step(live, planner, [1, 9, 10], slot=0, bs=4)
    assert planner.slot_of(1) is not None
    assert planner.slot_of(2) is None and planner.slot_of(3) is None and planner.slot_of(4) is not None
    assert not planner._touched and not planner._row_set.keys() & {2, 3}
    _slot_ledger(planner)
    _assert_step_read_its_streams(live, s, [1, 9, 10])


def test_plans_that_never_ran_hold_no_slots():
    """Refused retries and abandoned pre-plans, one after another with no commit
    between: however many there are, only the newest can look uncommitted."""
    live, ref, planner = _setup({rid: 3 for rid in range(1, 26)}, max_num_pages=256, pool_slots=32)
    del ref
    rid = 1
    for t in range(6):
        rows = list(range(rid, rid + 4))
        rid += 4
        s = _captured_step(live, planner, rows, slot=t % 2, bs=4, preplan=True, run=False)
        assert set(s.ctx.resident_plan.rids) == set(rows)
        _abandon(live, planner)
        _slot_ledger(planner)


def test_no_slot_is_an_invariant_violation_not_a_knob():
    live, ref, planner = _setup({1: 3})
    del ref
    # All but one slot read by the step planned just now. A two-row failure leaves the last slot for a retry.
    with planner._lock:
        planner._slot_of.update({100 + i: planner._free.pop() for i in range(7)})
        planner._last_read[1:] = 5
        planner._plan_seq = 5
        with pytest.raises(RuntimeError, match="accounting is wrong"):
            planner._take_slots(2, 6)
        _slot_ledger(planner)
        assert len(planner._take_slots(1, 6)) == 1


def test_a_rank_whose_release_lands_on_the_other_side_of_a_commit_still_runs():
    """Ranks replay teardowns between the same steps, but a release can land
    before or after a commit on the GPU thread, so the same slot is cooling on one
    rank and free on the other. Neither may raise, and each rank's rows are its own."""
    ranks = []
    for release_before_commit in (False, True):
        live, ref, planner = _setup({rid: 2 + rid for rid in range(1, 21)}, max_num_pages=1024, pool_slots=32)
        del ref
        ranks.append((live, planner, release_before_commit))
    next_rid = 21
    for t in range(60):
        rows = [1 + (4 * t + i) % 20 for i in range(4)]
        gone = rows[0]
        for live, planner, early in ranks:
            s = _captured_step(live, planner, rows, slot=t % 2, bs=4, preplan=True, run=False)
            _promote(live, planner, s)
            if early:
                planner.release(gone)
            _replay(live, planner, s, promote=False)
            _assert_step_read_its_streams(live, s, rows)
            if not early:
                planner.release(gone)
            for key in ("kv", "pool", "rope"):
                live[key].remove_request(gone)
            _ingest(live, gone)
            step, ctx = _host_step(live, [gone], [next_rid % 5 + 1])
            planner.commit(step, ctx)
            _slot_ledger(planner)
        next_rid += 1


def test_ranks_with_the_same_history_displace_the_same_requests():
    runs = []
    for shuffle in (0, 1):
        live, ref, planner = _setup({rid: 3 for rid in range(1, 21)}, max_num_pages=1024, pool_slots=32)
        del ref
        # handles and slot numbers are per rank, so a tie must not depend on either
        if shuffle:
            planner._free.reverse()
        seen = []
        for t in range(40):
            rows = [1 + (3 * t + i) % 20 for i in range(4)]
            _captured_step(live, planner, rows, slot=t % 2, bs=4)
            seen.append(frozenset(planner._slot_of))
        runs.append(seen)
    assert runs[0] == runs[1]


def test_the_store_is_sized_by_the_widest_capture():
    res = _resources()
    planner = ResidentPlanner("n", {WALK}, {k: res[k] for k in ("kv", "pool", "rope")}, CPU, max_bs=8)
    assert planner.max_slots == 17
    assert len(planner._free) == 16
    assert TRASH_SLOT not in planner._free


def test_a_flush_of_the_largest_step_stages_without_growing(monkeypatch):
    res = _resources(max_num_pages=64)
    planner = ResidentPlanner("n", {WALK}, {k: res[k] for k in ("kv", "pool", "rope")}, CPU, max_bs=4)
    stride = planner._tables[0].stride
    assert planner._stager._seg_numel >= 4 * stride + 4 * 4
    monkeypatch.setattr(planner._stager, "_grow", lambda numel: pytest.fail(f"grew to {numel}"))
    rows = [(slot, 0, list(range(stride))) for slot in range(1, 5)]
    plan = SimpleNamespace(writes=SimpleNamespace(rows=rows))
    planner.flush(plan)
    assert planner.store.view(9, stride)[1:5].tolist() == [list(range(stride))] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the stager pins and copies on a GPU")
def test_a_flush_of_the_largest_step_stages_on_the_device_without_growing(monkeypatch):
    device = torch.device("cuda")
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=512, max_num_pages=64, page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=device, dtype=torch.float32,
    )
    planner = ResidentPlanner("n", {WALK}, {"kv": kv}, device, max_bs=4)
    stride = planner._tables[0].stride
    monkeypatch.setattr(planner._stager, "_grow", lambda numel: pytest.fail(f"grew to {numel}"))
    rows = [(slot, 0, list(range(100, 100 + stride))) for slot in range(1, 5)]
    planner.flush(SimpleNamespace(writes=SimpleNamespace(rows=rows)))
    planner._stager.copy_(planner.buffers(BucketKey(WALK, 4, 4), 0).cells, [0] * 16)
    torch.cuda.synchronize()
    assert planner.store.view(9, stride)[1:5].tolist() == [list(range(100, 100 + stride))] * 4


# ---- the block table's width ----

def _kv(max_seq_len: int, max_num_pages: int) -> KVManager:
    return KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=max_seq_len,
            max_num_pages=max_num_pages, page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.float32,
    )


def test_a_row_is_as_wide_as_the_pool_when_the_context_is_wider():
    kv = _kv(max_seq_len=1 << 20, max_num_pages=64)
    ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=1)
    assert kv._resident.block_table.width == kv.config.request_pages == 63


def test_a_row_is_as_wide_as_the_context_when_the_pool_is_wider():
    kv = _kv(max_seq_len=4 * 10 + 1, max_num_pages=64)
    ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=1)
    assert kv._resident.block_table.width == 11


def test_a_stream_wider_than_a_row_raises():
    kv = _kv(max_seq_len=8, max_num_pages=64)
    planner = ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=1)
    tables = kv._resident
    assert tables.block_table.width == 2
    writes = resident_mod.ResidentWrites({"kv": resident_mod.ResidentStream("main", reads=False)})
    plan = SimpleNamespace(repeats=1, slots=torch.tensor([1]).numpy(), rids=(7,), writes=writes, crossed={})
    # a row holding none of its columns, which takes them as a run, and one holding both, which takes a cell
    for held in (0, 2):
        tables.host_len[1], tables.host_cols[1], tables.cols_of[1] = 8, held, tables._label("main")
        with pytest.raises(ValueError, match="fit a block table row"):
            tables.stage_step(plan, lambda rid: [1, 2, 3], None)
    assert not plan.writes.cells and not plan.writes.rows


def test_a_row_moving_to_another_stream_of_its_request_takes_its_pages_at_an_equal_length():
    """Two walks appending to streams of different labels of one pool: a row that held one stream moves to the other
    at the length the first had reached, with room for its next token, and takes the other's pages, where its
    columns would pass for them; on that stream after, it takes no more than a step's."""
    kv = _kv(max_seq_len=64, max_num_pages=64)
    planner = ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=1)
    tables = kv._resident
    pages = {"a": [5, 6], "b": [9, 10]}
    for label, stored, want in (("a", 3, [5]), ("b", 4, [9, 10]), ("b", 5, [])):
        plan = _staged(tables, planner, label, stored, pages[label])
        assert _staged_pages(plan) == want, label
        tables.advance(plan)


def _staged(tables, planner, label, stored, pages):
    """A one-row step of a pool's tables alone on ``label`` at ``stored``, its row compared and its columns staged."""
    writes = resident_mod.ResidentWrites({"kv": resident_mod.ResidentStream(label, reads=False)})
    slots = torch.tensor([1]).numpy()
    tables.rows(torch.tensor([stored]).numpy(), slots, torch.zeros(1, planner.narrow_cols).long().numpy(), writes)
    # what the planner's comparison leaves in the length cell's copy
    tables.host_len[1] = stored
    plan = SimpleNamespace(repeats=1, slots=slots, rids=(7,), writes=writes, crossed={})
    tables.stage_step(plan, lambda rid: pages, None)
    return plan


def _staged_pages(plan) -> list[int]:
    return plan.writes.values + [page for _, _, run in plan.writes.rows for page in run]


@pytest.mark.parametrize("change", ["forgotten", "planned_ahead"])
def test_a_commit_adds_columns_only_to_a_row_still_on_its_stream(change):
    """A step that crosses a page holds its new column from its commit on, unless the row's columns changed between
    its plan and its commit: a post-fork in the pool's commit, which runs before the planner's, forgot them, or the
    next step, planned ahead of this commit and then dropped, put the row on another stream. The row's next plan
    stages all of its stream's pages again, which it would take to be held."""
    kv = _kv(max_seq_len=64, max_num_pages=64)
    planner = ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=1)
    tables = kv._resident
    pages = {"a": [5, 6], "b": [9, 10]}
    step = _staged(tables, planner, "a", 4, pages["a"])
    assert _staged_pages(step) == [5, 6]
    if change == "forgotten":
        tables._forget(1)
        label = "a"
    else:
        _staged(tables, planner, "b", 4, pages["b"])
        label = "b"
    tables.advance(step)
    assert _staged_pages(_staged(tables, planner, label, 5, pages[label])) == pages[label]


# each walk's streams, label by resource key: KV pools kv and kv2, positions over kv, a recurrent pool
_WALKS = {
    "k": {"kv": "main"},
    "kr": {"kv": "main", "rope": "main"},
    "d": {"kv": "decode"},
    "k1": {"kv": "main", "pool": "one"},
    "k2": {"kv2": "main", "pool": "two"},
    # a verify step's block of `_BLOCK` on kv, of which the row keeps one, its correction held past the next plan
    "v": {"kv": "main"},
    # the same block on kv and positions, captured on the second slot of v's bucket
    "vr": {"kv": "main", "rope": "main"},
    # reads kv's stream, appending nothing
    "r": {"kv": "main"},
    # appends to kv reading kv2's stream, as a decoder reads its context; reads kv2's alone
    "kc": {"kv": "main", "kv2": "main"},
    "c": {"kv2": "main"},
    # host-planned steps of one token on kv or kv2 alone, of none on kv, or of one on kv that positions don't take
    "+k": {"kv": "main"},
    "+k2": {"kv2": "main"},
    "+r": {"kv": "main"},
    "+kr0": {"kv": "main", "rope": "main"},
}
_BLOCK = 4
_SPAN_OF = {"v": _BLOCK, "vr": _BLOCK, "r": 0, "c": 0, "+r": 0}
# a walk's streams it reads beside others it appends to
_READS = {"kc": {"kv2"}}
# a walk captured on another bucket's slot
_BUCKET_OF = {"vr": ("v", 1)}
_STEP_OF = {"kv": KVStep, "kv2": KVStep, "pool": RecurrentStep, "rope": PositionStep}


class _CountedLookups(dict):
    """A planner's map of the stream set each row ran last, counting the rows it is asked about."""

    asked = 0

    def get(self, key, default=None):
        self.asked += 1
        return super().get(key, default)


class _HeldCorrection:
    """A verify step's correction of a request's ``main`` stream that isn't due by the next plan."""

    label = "main"

    def __init__(self, rid: int, delta: int):
        self.rids, self._delta = (rid,), delta

    def due(self) -> bool:
        return False

    def delta(self, rid: int) -> int:
        return self._delta


@pytest.mark.parametrize("walks", [
    # positions join a row the KV pool wrote, then go stale while it advances alone
    ("k", "kr", "k", "kr"),
    # the recurrent pool changes streams as a second KV pool joins
    ("k1", "k2", "k1"),
    # another stream of the first pool, the second pool, then positions
    ("d", "d", "k2", "kr"),
    # a host step moves kv without positions, kv and not positions on a step of both, or kv2 while kv's correction is
    # held, as a resident step of kv2's does
    ("kr", "+k", "kr"),
    ("kr", "+kr0", "kr"),
    ("v", "+k2", "v"), ("v", "k2", "v"),
    # a host step moves kv, a step reading kv2 alone runs, then the step appending to kv
    ("kc", "+k", "c", "kc"),
    # positions would join a row whose kv correction is held, on another bucket or another slot of the verify step's
    # ("!": refused, the plan or the capture). A node whose captures declare a verify step's streams beside others
    # plans no verify step ahead (`ahead_refusal`). Its correction applies at the next admit on that pool.
    # A walk on kv2 alone can run while kv still holds the correction.
    ("v", "!kr"),
    ("v", "!vr"),
    # a step that only reads leaves the row as it is, resident or host-planned ("=": the step's plan writes nothing the
    # row holds, only the pages its token crosses into)
    ("kr", "r=", "kr="),
    ("kr", "+r", "kr="),
    # the last batch again, on one of two sets, nothing touched since (".": its plan asks about no row)
    ("k", "kr", "kr."),
], ids="-".join)
def test_a_request_switching_walks_reads_each_streams_own_state(walks):
    """One request's resident steps on walks over different resources, and streams of them, and host steps between
    them: each resident step reads what the host holds for its own streams (KV lengths and pages, positions, recurrent
    slots) once every correction applies, whatever the steps before it wrote, and a resource it doesn't declare isn't
    advanced."""
    res = _resources()
    kv2 = res["kv2"] = _kv(64, 64)
    kv2._cg_max_seq_len = 64
    res["pool"] = RecurrentStatePool(device=CPU, config=RecurrentStateConfig(
        num_layers=1, max_slots=9, labels=("main", "one", "two"),
        blocks={"state": RecurrentBlockConfig(shape=(2,), dtype=torch.float32)},
    ))
    keys = ("kv", "kv2", "pool", "rope")
    planner = ResidentPlanner("n", set(_WALKS), {key: res[key] for key in keys}, CPU, max_bs=1, max_span=_BLOCK)
    _ingest(res, 1)
    kv2.ingest_request(1, KVReqConfig())
    _host_step(res, [1], [5])
    for kv, label in ((res["kv"], "decode"), (kv2, "main")):
        prompt = KVStep(segments=(Segment(1, label, 5),))
        ctx = StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False)
        assert kv.admit(prompt, ctx).ok
        kv.plan(prompt, ctx)
        kv.commit(prompt, ctx)
    # each KV stream's length once every correction applies, which the device's length cell holds
    truth = {("kv", "main"): 5, ("kv", "decode"): 5, ("kv2", "main"): 5}

    def plan(steps, ctx):
        for key, step in steps.items():
            if key.startswith("kv"):
                ctx.plan_results[key] = res[key].plan(step, ctx)
            else:
                res[key].plan(step, ctx)

    for code in walks:
        walk = code.strip("!=.")
        streams, span = _WALKS[walk], _SPAN_OF.get(walk, 1)
        steps = {}
        for key, label in streams.items():
            n = 0 if key in _READS.get(walk, ()) else span
            held = {"advance": (0,)} if key == "rope" and walk == "+kr0" else {}
            steps[key] = _STEP_OF[key](segments=(Segment(1, label, n),), **held)
            if key in ("kv", "kv2"):
                truth[key, label] += min(n, 1)
        step = SubmoduleStep(steps=steps)
        if walk.startswith("+"):
            ctx = StepContext(request_ids=(1,), graph_walk=walk, slot=0, capture=False)
            for key, resource_step in steps.items():
                assert res[key].admit(resource_step, ctx).ok
            plan(steps, ctx)
            for key, resource_step in steps.items():
                res[key].commit(resource_step, ctx)
            planner.commit(step, ctx)
            continue
        on, cg = _BUCKET_OF.get(walk, (walk, 0))
        bucket = BucketKey(on, 1, max(span, 1))
        lease = SlotLease(slot=cg, bucket=bucket)
        ctx = StepContext(request_ids=(1,), graph_walk=on, slot=cg, capture=False, slot_lease=lease)
        ctx.set_padded_rids((1,))
        for key, resource_step in steps.items():
            if key != "rope":
                assert res[key].admit(resource_step, ctx).ok
        plan(steps, StepContext(request_ids=(1,), graph_walk=on, slot=cg, capture=True, slot_lease=lease))
        if code.startswith("!"):
            with pytest.raises(ValueError, match="hold verify corrections|an earlier slot of it"):
                planner.capture_step(bucket, cg, step)
                ctx.resident = planner
                planner.plan(step, ctx)
            assert (planner.ahead_refusal() is None) == (on == "v"), walk
            return
        captured = planner.capture_step(bucket, cg, step)
        ctx.resident = planner
        planner._row_set = lookups = _CountedLookups(planner._row_set)
        planner.plan(step, ctx)
        writes = ctx.resident_plan.writes
        if code.endswith("="):
            stride = planner._stride
            assert not writes.rows and all(cell % stride >= planner.narrow_cols for cell in writes.cells), code
        if code.endswith("."):
            assert not lookups.asked, code
        plan(steps, ctx)
        planner.flush(ctx.resident_plan)
        with planner.recording(captured):
            if span > 1:
                res["kv"].resident_settle(torch.tensor([1]))
            if "rope" in streams:
                rope = res["rope"]
                if isinstance(rope, LongRopeManager):
                    both = rope._static_pos_ids[CGSlotKey(bucket=bucket, slot=cg, label="main#longrope")]
                    position = int(both.view(2, 1)[0, 0])
                else:
                    position = int(rope._static_pos_ids[CGSlotKey(bucket=bucket, slot=cg, label="main")][0])
                assert position == rope.position(1, "main"), walk
            if "pool" in streams:
                pool, label = res["pool"], streams["pool"]
                addressed = pool._cg_addressing[CGSlotKey(bucket=bucket, slot=cg, label=label)].slot_indices[0]
                assert int(addressed) == pool._slots[1][label].index, walk
        if span > 1:
            # the handles first, as the engine commits them: the correction is held before the pool's commit
            res["kv"].defer_correct_len(_HeldCorrection(1, 1 - span))
        for key, resource_step in steps.items():
            res[key].commit(resource_step, ctx)
        planner.commit(step, ctx)
        slot = planner.slot_of(1)
        for key in ("kv", "kv2"):
            if key in streams:
                tables, stream = res[key]._resident, res[key]._streams[1][streams[key]]
                n = stream.stored_len
                assert int(tables.kv_len.view[slot, 0]) == truth[key, streams[key]], walk
                assert int(tables.host_len[slot]) == n, walk
                assert tables.block_table.view[slot, : -(-n // PAGE)].tolist() == stream.page_indices, walk


# ---- what a raise in the plan leaves ----

def _preplan_worker(engine):
    return make_worker(worker_id="w", engine_manager=SimpleNamespace(get_engine=lambda node: engine))


def _preplan_engine(res, planner):
    from mstar.engine.resources.runner import StepRunner
    from mstar.testing_utils.engine import make_engine, make_mgmt

    resources = {k: res[k] for k in ("kv", "pool", "rope")}
    runner = SimpleNamespace(
        plan_stream=lambda: None, pad_inputs=lambda lease, inputs, uniform=None: inputs,
        step_ids=lambda lease, rids: list(rids), release=lambda lease, rows: None,
    )

    def declare(graph_walk, request_ids, inputs, **kwargs):
        del graph_walk, inputs, kwargs
        segments = [Segment(rid, "main", 1) for rid in request_ids]
        keys = {"kv": KVStep(), "pool": RecurrentStep(), "rope": PositionStep()}
        return SubmoduleStep(segments=segments, steps=keys)

    engine = make_engine(_runner=StepRunner(resources), _submodules={"n": make_mgmt(
        SimpleNamespace(declare_step=declare, step_is_input_free=lambda walk: False),
        accelerator_graph_runner=runner,
        resident=planner,
    )})
    engine.can_pre_plan = lambda node: True
    engine.reserve_replay_slot = lambda batch: batch.step_context.slot_lease
    return engine


class _RecordedEvent:
    def __init__(self, device=None):
        self.recorded = False

    def record(self, stream=None):
        self.recorded = True


def _preplan_batch(planner, rids, bs):
    bucket = BucketKey(graph_walk=WALK, bs=bs, num_tokens=bs)
    lease = SlotLease(slot=0, bucket=bucket)
    ctx = StepContext(request_ids=tuple(rids), graph_walk=WALK, slot=0, capture=False, slot_lease=lease)
    ctx.resident = planner
    return SimpleNamespace(
        node_name="n", inputs=[SimpleNamespace() for _ in rids], request_ids=list(rids), per_request_info={},
        step_context=ctx, preplan_event=None, preplanned_rids=None, step=None, uniform_inputs=None,
    )


@pytest.mark.parametrize("raiser", ["resident", "runner"])
def test_a_raise_in_the_preplan_gives_its_reservation_back(monkeypatch, raiser):
    """`pre_admit` reserved a crossing page and something raises before the stage
    is done. The plan thread's wrapper unwinds the pre-plan as it does one thrown
    away: the page goes back, so rank 0 holds no page a TP follower that never
    planned the step lacks, the in-flight mark goes, and exec's admit takes the page
    again. The same for a raise from the planner and from the runner's own pre-plan."""
    res = _resources()
    planner = ResidentPlanner("n", {WALK}, {k: res[k] for k in ("kv", "pool", "rope")}, CPU, max_bs=4)
    _ingest(res, 1)
    step, ctx = _host_step(res, [1], [3])
    planner.commit(step, ctx)
    s = _captured_step(res, planner, [1], slot=0, bs=1)
    _assert_step_read_its_streams(res, s, [1])
    kv, stream = res["kv"], res["kv"]._streams[1]["main"]
    assert stream.stored_len == 4 and len(stream.page_indices) == 1

    # a CPU torch.Event can't be made, and the pre-plan records one even when it raises
    monkeypatch.setattr(torch, "Event", _RecordedEvent)
    engine = _preplan_engine(res, planner)
    batch = _preplan_batch(planner, [1], 1)
    target = planner if raiser == "resident" else engine._runner
    name = "plan" if raiser == "resident" else "pre_plan"
    real = getattr(target, name)

    def boom(*args, **kwargs):
        raise RuntimeError("raised mid pre-plan")

    monkeypatch.setattr(target, name, boom)
    assert _preplan_worker(engine).executor._preplan_spec(None, SimpleNamespace(node_batch=batch)) is False
    monkeypatch.setattr(target, name, real)

    assert batch.preplan_event is None and batch.preplanned_rids is None and batch.step is None
    assert engine._pre_plan_done["n"].recorded
    assert engine._runner._pre_admitted is None and not engine._runner.staged
    assert not stream.step_in_flight
    assert len(stream.page_indices) == 1
    free = kv._arena.num_free
    kv.assert_pages_conserved()

    # exec re-drives it on the same capture and takes a crossing page itself, another than the one given back, which
    # a stage left behind would address
    given_back = kv._arena.acquire(1)
    s = _captured_step(res, planner, [1], slot=0, bs=1)
    assert len(stream.page_indices) == 2 and kv._arena.num_free == free - 2
    assert s.pages[0] == stream.page_indices[1] != given_back[0]
    _assert_step_read_its_streams(res, s, [1])
    _assert_row(planner, res, 1)
    kv._arena.release(given_back)
    kv.assert_pages_conserved()


def test_a_plan_that_raises_leaves_its_rows_to_the_next_step(monkeypatch):
    live, ref, planner = _setup({1: 3, 2: 5})
    del ref
    kv = live["kv"]
    real = kv.resident_rows

    def boom(rids, slots, rows, writes):
        if 2 in rids:
            raise ValueError("a row that can't be written")
        real(rids, slots, rows, writes)

    monkeypatch.setattr(kv, "resident_rows", boom)
    s = _captured_step(live, planner, [1, 2], slot=0, bs=2, run=False)
    with pytest.raises(ValueError, match="can't be written"):
        planner.plan(s.step, s.ctx)
    assert planner._touched == {1, 2}
    monkeypatch.setattr(kv, "resident_rows", real)
    _replay(live, planner, s)
    _assert_row(planner, live, 1)
    _assert_row(planner, live, 2)


# ---- what an offload does to a slot ----

class _HostPagesKV:
    """The offload hooks of a KV manager over a real one's streams and arena, for a
    host with no page-locked memory: a stream's pages go back to the pool and the
    reload takes others, which is all a row can see of the real move."""

    def __init__(self, kv: KVManager):
        self.kv = kv
        self.away: dict[int, int] = {}
        kv.__class__ = type("_Offloading", (KVManager,), {
            "offload": lambda _, rid: self.offload(rid),
            "reload": lambda _, rid: self.reload(rid),
            "is_offloaded": lambda _, rid: rid in self.away,
            "can_reload": lambda _, rid: True,
            "supports_eviction": property(lambda _: True),
            "reclaimable": lambda _, rid: len(kv._streams[rid]["main"].page_indices) if rid not in self.away else 0,
        })

    def offload(self, rid: int) -> int:
        stream = self.kv._streams[rid]["main"]
        if stream.step_in_flight:
            return 0
        pages = stream.page_indices.tolist()
        self.kv._touch_plan_cache(rid, row=False)
        stream.page_indices.clear()
        self.kv._arena.release(pages)
        self.away[rid] = len(pages)
        return len(pages)

    def reload(self, rid: int) -> bool:
        self.kv._touch_plan_cache(rid, row=False)
        stream = self.kv._streams[rid]["main"]
        stream.page_indices.assign(self.kv._arena.acquire(self.away.pop(rid)))
        return True


def _offload_engine(resources, planner):
    from mstar.testing_utils.engine import make_engine, make_mgmt

    engine = make_engine(
        _resources=resources,
        _resource_nodes={key: frozenset({"n"}) for key in resources},
        _submodules={"n": make_mgmt(resources=resources, resident=planner)},
        _graph_runtime=SimpleNamespace(get_rid_string=str, get_rid_handle=int),
        # these requests were taken in by their resources alone, so no admission queue holds them
        _runner=SimpleNamespace(readmit=lambda rid, node: None),
    )
    return engine


def _refused_worker(engine, line):
    """The real handler and the real victim search over a real engine, with
    ``line`` the requests in the order a step reaches them."""
    pushed = []
    worker = make_worker(
        graph_runtime=SimpleNamespace(
            push_back_node=lambda node, rids, graphs: pushed.append(rids), get_rid_string=str,
        ),
        engine_manager=SimpleNamespace(get_engine=lambda node: engine),
        scheduler=SimpleNamespace(
            could_refill=lambda *a: False,
            last_in_line=lambda node, walk, rids: max(rids, key=line.index),
        ),
    )
    for rid in line:
        worker.lifecycle.add(rid, str(rid))
    worker.pushed = pushed
    return worker


def _refused(batch, outcome_reason, failed_resource):
    return SimpleNamespace(
        node_name=batch.node_name, admit_error=outcome_reason, failed_resource=failed_resource,
        request_ids=list(batch.request_to_worker_graph), cached_rids=set(), no_forward_rids=set(),
    )


def test_a_refused_admit_offloads_a_victim_and_its_reload_is_written_whole():
    """Through the worker's refusal path: the KV pool refuses, `_handle_admit_failure`
    offloads the row furthest from a step, its slot goes with it, the retry runs, and the
    victim's reload is written whole at its own lengths."""
    from mstar.engine.resources.runner import StepRunner

    # seven pages to hand out, all held: each of 1 and 2 has room for one more token
    live = _resources(max_num_pages=8)
    owned = {k: live[k] for k in ("kv", "pool", "rope")}
    planner = ResidentPlanner("n", {WALK}, owned, CPU, max_bs=4)
    for rid, tokens in ((1, 7), (2, 7), (3, 11)):
        _ingest(live, rid)
        step, ctx = _host_step(live, [rid], [tokens])
        planner.commit(step, ctx)
    kv = live["kv"]
    _HostPagesKV(kv)
    _captured_step(live, planner, [1, 2, 3], slot=0, bs=3)
    assert planner.slot_of(3) is not None and kv._arena.num_free == 0
    engine = _offload_engine(owned, planner)

    # both cross a page now
    segments = tuple(Segment(rid, "main", 1) for rid in (1, 2))
    step = SubmoduleStep(
        segments=list(segments), steps={"kv": KVStep(), "pool": RecurrentStep(), "rope": PositionStep()},
    )
    step.set_ctx(StepContext(request_ids=(1, 2), graph_walk=WALK, slot=0, capture=False))
    outcome = StepRunner(owned).admit(step)
    assert not outcome.ok and isinstance(outcome.reason, AllocationFailed) and outcome.failed_resource == "kv"

    worker = _refused_worker(engine, line=[1, 2, 3])
    batch = ScheduledBatch(node_name="n", graph_walk=WALK, request_to_worker_graph={1: "g", 2: "g"})
    worker.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason, outcome.failed_resource))
    assert worker.pushed == [[1, 2]] and list(worker.admission.held_until) == [3]
    assert engine.residency("n", 3) is Residency.ON_HOST
    assert planner.slot_of(3) is None and 3 not in planner._touched

    # the retry runs on the victim's pages
    s = _captured_step(live, planner, [1, 2], slot=0, bs=2)
    _assert_step_read_its_streams(live, s, [1, 2])
    _assert_row(planner, live, 1)

    for key in ("kv", "pool", "rope"):
        live[key].remove_request(2)
    planner.release(2)
    assert engine.reload_request("n", 3)
    assert planner.slot_of(3) is None
    s = _captured_step(live, planner, [3], slot=0, bs=1)
    assert s.ctx.resident_plan.synced == {3}
    stream = kv._streams[3]["main"]
    assert stream.stored_len == 13
    assert kv._resident.host_len[planner.slot_of(3)] == stream.stored_len
    _assert_step_read_its_streams(live, s, [3])
    _assert_row(planner, live, 3)


def test_a_recurrent_pool_refusal_holds_the_request_since_the_pool_cannot_evict():
    """The pool refuses with `AllocationFailed`, which is backpressure: it has no
    eviction, so nothing is offloaded and the row it named is held for a smaller retry."""
    live = _resources(pool_slots=2)
    planner = ResidentPlanner("n", {WALK}, {k: live[k] for k in ("kv", "pool", "rope")}, CPU, max_bs=4)
    for rid in (1, 2):
        _ingest(live, rid)
    step, ctx = _host_step(live, [1], [3])
    planner.commit(step, ctx)
    _HostPagesKV(live["kv"])
    pool_step = RecurrentStep(segments=(Segment(2, "main", 1),))
    pool_ctx = StepContext(request_ids=(2,), graph_walk="prefill", slot=0, capture=False)
    live["kv"].admit(KVStep(segments=(Segment(2, "main", 1),)), pool_ctx)
    outcome = live["pool"].admit(pool_step, pool_ctx)
    assert not outcome.ok and isinstance(outcome.reason, AllocationFailed)
    assert outcome.reason.request_id == 2

    engine = _offload_engine({k: live[k] for k in ("kv", "pool", "rope")}, planner)
    worker = _refused_worker(engine, line=[1, 2])
    batch = ScheduledBatch(node_name="n", graph_walk="prefill", request_to_worker_graph={2: "g"})
    worker.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason, "pool"))
    assert worker.pushed == [[2]]
    assert list(worker.admission.held_until) == [2]
    assert engine.residency("n", 1) is Residency.RESIDENT


def test_an_offload_another_node_causes_gives_the_slot_up():
    """Node ``m`` shares ``n``'s KV pool and plans on the host. Its refused admit
    picks ``n``'s request as the victim (eviction searches every request the pool
    holds) and offloads it through ``m``: the slot must go on ``n``'s planner,
    or its row would name pages the pool has freed, and the reload is written
    whole."""
    from mstar.engine.resources.runner import StepRunner
    from mstar.testing_utils.engine import make_engine, make_mgmt

    live = _resources(max_num_pages=8)
    owned = {k: live[k] for k in ("kv", "pool", "rope")}
    planner = ResidentPlanner("n", {WALK}, owned, CPU, max_bs=4)
    for rid, tokens in ((1, 7), (2, 7), (3, 11)):
        _ingest(live, rid)
        step, ctx = _host_step(live, [rid], [tokens])
        planner.commit(step, ctx)
    kv = live["kv"]
    _HostPagesKV(kv)
    _captured_step(live, planner, [1, 2, 3], slot=0, bs=3)
    assert planner.slot_of(3) is not None and kv._arena.num_free == 0
    engine = make_engine(
        _resources=owned,
        _submodules={
            "n": make_mgmt(resources=owned, resident=planner),
            "m": make_mgmt(resources={"kv": kv}, resident=None),
        },
        _graph_runtime=SimpleNamespace(get_rid_string=str, get_rid_handle=int),
        _resource_planners=dict.fromkeys(owned, planner),
        # these requests were taken in by their resources alone, so no admission queue holds them
        _runner=SimpleNamespace(readmit=lambda rid, node: None),
    )

    # a step of m's over n's two short rows, crossing a page: the pool refuses
    step = SubmoduleStep(segments=[Segment(rid, "main", 1) for rid in (1, 2)], steps={"kv": KVStep()})
    step.set_ctx(StepContext(request_ids=(1, 2), graph_walk="other", slot=0, capture=False))
    outcome = StepRunner({"kv": kv}).admit(step)
    assert not outcome.ok and outcome.failed_resource == "kv"

    worker = _refused_worker(engine, line=[1, 2, 3])
    batch = ScheduledBatch(node_name="m", graph_walk="other", request_to_worker_graph={1: "g", 2: "g"})
    worker.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason, outcome.failed_resource))
    assert engine.residency("m", 3) is Residency.ON_HOST
    assert planner.slot_of(3) is None, "the offload left n's row naming freed pages"

    for key in ("kv", "pool", "rope"):
        live[key].remove_request(2)
    planner.release(2)
    assert engine.reload_request("n", 3)
    s = _captured_step(live, planner, [3], slot=0, bs=1)
    assert s.ctx.resident_plan.synced == {3}
    assert kv._resident.host_len[planner.slot_of(3)] == kv._streams[3]["main"].stored_len
    _assert_step_read_its_streams(live, s, [3])
    _assert_row(planner, live, 3)


def test_a_host_step_of_another_node_over_a_held_row_touches_it():
    """A node sharing the resident node's pool, without a planner, runs a host
    step: a row the planner holds it touches as the node's own host step would;
    other rows nothing."""
    live, ref, planner = _setup({1: 9, 2: 9})
    del ref
    _captured_step(live, planner, [1, 2], slot=0, bs=2)
    commits = planner._commits
    _ingest(live, 3)
    other, ctx = _host_step(live, [3], [5])
    planner.note_foreign_step(other, ctx)
    assert planner._commits == commits and not planner._touched
    step, ctx = _host_step(live, [1, 2], [1, 4])
    planner.note_foreign_step(step, ctx)
    assert planner._commits == commits
    assert planner._touched == {1, 2}


def test_a_follower_replaying_an_offload_gives_the_slot_up_too():
    live, ref, planner = _setup({1: 9})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    _HostPagesKV(live["kv"])
    engine = _offload_engine({k: live[k] for k in ("kv", "pool", "rope")}, planner)
    engine._tp_follower_nodes = {"n"}
    delta = OffloadDelta.new()
    delta.add(MoveKind.OFFLOAD, "1", node="n")
    assert engine.apply_resident_delta(delta, Rebuilds({}, {}))
    assert planner.slot_of(1) is None


# ---- histories against the host ----

# a history's walks: "a" on kv, positions, the recurrent pool and the sampler, "d" on kv's other stream, "r" reading kv
# alone, "v" a verify block on kv and positions, "p" the recurrent pool alone
_HISTORY = {"a": {**_WALKS["kr"], "pool": "main", "sampler": "main"}, "d": {**_WALKS["d"], "attn": "decode"},
            "r": _WALKS["r"], "v": _WALKS["vr"], "p": {"pool": "main"}}
# each node's walks, the first the one its pre-plans and failures run, and the commits a verify step's counts take to
# land: a node verifying beside other walks verifies synchronously (`ResidentPlanner.ahead_refusal`)
_NODES = {"decode": ("adrp", 1), "verify": ("v", 2), "sync": ("vp", 1), "pool": ("p", 1)}


@dataclasses.dataclass
class _Pending:
    due: int
    tails: dict[int, int]
    replay: bool


class _History:
    """One node's steps over requests 1, 2 and 3 as the engine drives them, each replay checked against the host's
    state of every cell its walk reads (`_NODES`). An op (`run`) is a walk or an action, then its rows' handles in
    batch order and an argument: ``v31:24`` verifies 3 and 1, keeping two entries of 3's block and four of 1's."""

    def __init__(self, mode: str, max_bs: int = 3):
        from mstar.engine.resources.runner import StepRunner

        res = _resources(max_num_pages=128)
        self.kv, self.rope, self.pool = res["kv"], res["rope"], res["pool"]
        if mode == "pool":
            res = {"pool": self.pool}
        elif mode == "decode":
            self.sampler = res["sampler"] = SamplerResource(vocab_size=64, enable_repetition_penalty=True, device=CPU)
            # d's attention reads the resident tables, so kv plans nothing for it on the host
            res["attn"] = _Attention(reads_tables=True)
        walks, self.lag = _NODES[mode]
        self.walk = walks[0]
        self.planner = ResidentPlanner("n", set(walks), res, CPU, max_bs=max_bs, max_span=_BLOCK if "v" in walks else 1)
        if mode == "decode":
            self.sampler.build_accelerator_graph_buffers([SimpleNamespace(slot=i) for i in range(2)], max_bs=3,
                                                         max_seq_len=1)
        self.res, self.mode, self.runner = res, mode, StepRunner(res)
        self.clock, self.replays, self.captures = _Clock(), 0, {}
        self.pending = {"kv": [], "rope": []} if mode != "pool" else {}
        for rid, n in ((1, 6), (2, 3), (3, 8)):
            self.ingest(rid, n)

    def ingest(self, rid: int, n: int) -> None:
        if self.mode == "pool":
            self.pool.ingest_request(rid, None)
            return
        _ingest(self.res, rid)
        step, ctx = _host_step(self.res, [rid], [n])
        self.planner.commit(step, ctx)
        self.admitted(step.steps)
        self.clock.commits += 1
        if self.mode == "decode":
            self.seed(rid, 41 + rid)
            if rid != 1:
                # request 1's first d step makes its stream
                self.host_kv(rid, 3, "decode")

    def host_kv(self, rid: int, span: int, label: str = "main", forks: tuple = ()) -> None:
        ctx = StepContext((rid,), "+k", 0, False)
        step = SubmoduleStep({"kv": KVStep(segments=(Segment(rid, label, span),), post_forks=forks)}, _ctx=ctx)
        assert self.runner.admit(step).ok
        self.runner.plan(step)
        self.runner.commit(step)
        self.planner.commit(step, ctx)
        self.admitted(step.steps)
        self.clock.commits += 1

    def replace(self, rid: int, n: int) -> None:
        """Tear the request down, as the worker does a failed one, and bring its handle back with a prompt of ``n``."""
        self.runner.remove_request(rid)
        self.planner.release(rid)
        for owner in self.pending:
            self.forget(owner, rid)
        self.ingest(rid, n)

    def seed(self, rid: int, seed: int) -> None:
        """The request's sampling config, from its ingest: one again replaces it (`Sampler.set_config`)."""
        self.sampler.ingest_request(rid, _cfg(seed))
        assert not self.sampler._cg_buffers.ingraph_scatter or self.sampler.reserve(rid, "n", "a", None) is None

    def hold(self, kept: dict[int, int], *, replay: bool) -> None:
        """A verify step's correction, held by the pool and positions as its commit holds it, then counted."""
        counts = _Counts(self.clock, self.lag, kept)
        self.kv.defer_correct_len(counts)
        self.rope.defer_correct_len(counts)
        for pending in self.pending.values():
            pending.append(_Pending(self.clock.commits + self.lag, {r: _BLOCK - k for r, k in kept.items()}, replay))

    def admitted(self, steps) -> None:
        """Only an admitting owner applies its due tails, including those of rows outside this batch."""
        for owner in self.pending.keys() & steps.keys():
            self.pending[owner] = [p for p in self.pending[owner] if p.due > self.clock.commits]

    def forget(self, owner, rid) -> None:
        for p in self.pending[owner]:
            p.tails.pop(rid, None)
        self.pending[owner] = [p for p in self.pending[owner] if p.tails]

    def rejected(self, owner, rid) -> int:
        return sum(p.tails.get(rid, 0) for p in self.pending[owner])

    def check(self, step, captured, committed: bool = False, store: torch.Tensor | None = None) -> None:
        """Each cell the walk reads against the host, less each verify block's entries whose counts haven't landed."""
        rows = (self.planner.store if store is None else store).view(self.planner.max_slots, -1).numpy()
        for i, rid in enumerate(step.ctx.request_ids):
            assert int(captured.slots[i]) == self.planner.slot_of(rid), rid
            row, read = rows[int(captured.slots[i])], {}
            if "kv" in step.steps:
                seg, tables = step.steps["kv"].segments[i], self.kv._resident
                stream = self.kv._streams[rid][seg.label]
                length = stream.stored_len - self.rejected("kv", rid)
                read["length"] = int(row[tables.kv_len.col]), length
                # admit reserved the whole block, its tail too
                cols, at = -(-(stream.stored_len + (0 if committed else seg.span)) // PAGE), tables.block_table.col
                read["pages"] = row[at:at + cols].tolist(), list(stream.page_indices[:cols])
                if "rope" in step.steps:
                    rope = self.rope
                    delta = rope._counters[rid].get(seg.label, 0) - self.rejected("rope", rid) - length
                    read["position delta"] = int(row[rope._resident_delta.col]), delta
                    if isinstance(rope, LongRopeManager):
                        delta += (rid in rope._long_rids) * rope._max_seq_len
                        read["table delta"] = int(row[rope._resident_table_delta.col]), delta
            if "pool" in step.steps:
                read["recurrent"] = int(row[self.pool._resident_table.col]), self.pool._slots[rid]["main"].index
            if "sampler" in step.steps:
                cfg, cells = self.sampler._sampler._sampling_config[rid], self.sampler._cells
                for field, table in zip(cells.fields, cells._tables, strict=True):
                    value = getattr(cfg, "repetition_penalty" if field.name == "rep_penalty" else field.name)
                    read[field.name] = int(row[table.col]), int(
                        np.float32(value).view(np.int32) if field.dtype == torch.float32 else value)
                index = cells.gather_view(captured.bucket, captured.slot)
                read["sampler index"] = int(index[i]), self.sampler._cg_buffers.slot_of(rid)
            for cell, (device, host) in read.items():
                assert device == host, f"row {rid} {cell}: the device reads {device}, the host holds {host}"

    def build(self, walk: str, rids: tuple[int, ...], pre: bool = False):
        span = _SPAN_OF.get(walk, 1)
        bucket = BucketKey(walk, len(rids), len(rids) * max(1, span))
        lease = SlotLease(slot=self.replays % 2, bucket=bucket)
        ctx = StepContext(rids, walk, lease.slot, False, is_preplan=pre, slot_lease=lease)
        ctx.set_padded_rids(rids)
        # set with the lease, ahead of the admit (`Engine.reserve_replay_slot`)
        ctx.resident = self.planner
        kinds = {**_STEP_OF, "sampler": SamplerStep, "attn": KVStep}
        steps = {key: kinds[key](segments=tuple(Segment(r, label, span) for r in rids))
                 for key, label in _HISTORY[walk].items()}
        step = SubmoduleStep(steps, _ctx=ctx)
        if (bucket, lease.slot) not in self.captures:
            # a capture's first plan, on the host, builds its static buffers
            first = StepContext(rids, walk, lease.slot, True, slot_lease=lease)
            for key, part in steps.items():
                first.plan_results[key] = self.res[key].plan(part, first)
            self.captures[bucket, lease.slot] = self.planner.capture_step(bucket, lease.slot, step)
        captured = self.captures[bucket, lease.slot]
        assert (self.runner.pre_admit(step) if pre else self.runner.admit(step)).ok
        self.admitted(steps)
        self.planner.plan(step, ctx)
        if pre:
            self.runner.pre_plan(step)
            self.check_unlaunched(step, captured)
        return step, captured

    def check_unlaunched(self, step, captured) -> None:
        """What a plan would read were it launched now, the store left as it is: so one never launched is checked
        before anything after it could repair it."""
        image = self.planner.store.clone()
        rows = image.view(self.planner.max_slots, -1)
        for slot, col, values in step.ctx.resident_plan.writes.rows:
            rows[slot, col:col + len(values)] = torch.tensor(values)
        resident_mod.scatter_cells(image, captured.buffers.cells)
        self.check(step, captured, store=image)

    def claim(self, rid: int) -> None:
        # Checking for a drop applies this row's due KV correction. Positions wait for their own admit.
        self.kv.check_drop(rid, 0)
        self.forget("kv", rid)

    def claim_during_advance(self, step) -> None:
        """Schedule the claim just after NumPy gathers the old length, or after the write if the lock excludes it."""
        planner, rid = self.planner, step.ctx.request_ids[0]
        claim = self.claim
        gathered = False

        class Mirror(np.ndarray):
            def __getitem__(self, key):
                nonlocal gathered
                old = super().__getitem__(key)
                if key is step.ctx.resident_plan.slots:
                    gathered = True
                    if not planner._lock.locked():
                        claim(rid)
                return old

        with mock.patch.object(planner, "_mirror", planner._mirror.view(Mirror)):
            planner.commit(step, step.ctx)
        assert gathered
        if rid in self.kv._deferred.rids():
            self.claim(rid)
        slot = planner.slot_of(rid)
        assert self.kv._resident.host_len[slot] == self.kv._streams[rid]["main"].stored_len

    def replay(self, walk: str, rids: tuple[int, ...], action: str = "", arg: str = ""):
        pre = action in ("drop", "promote", "change", "promoted_fail")
        streams = [(rid, label) for rid, labels in self.kv._streams.items() for label in labels]
        step, captured = self.build(walk, rids, pre)
        ctx = step.ctx
        if action == "drop":
            self.runner.clear_preplan()
            # the streams its pre-admit made go, and no other
            assert [(rid, label) for rid, labels in self.kv._streams.items() for label in labels] == streams
            return
        if pre:
            if action == "change":
                self.seed(rids[0], int(arg))
            ctx.is_preplan = False
            assert self.runner.admit(step).ok
            self.planner.plan(step, ctx)
        self.runner.plan(step)
        if action in ("fail", "promoted_fail"):
            # the step raises before its replay, and the engine fails its plan (`Engine._fail_resident`)
            self.check_unlaunched(step, captured)
            self.planner.fail(ctx.resident_plan)
            return step
        self.planner.flush(ctx.resident_plan)
        with self.planner.recording(captured):
            self.check(step, captured)
            if walk == "v":
                kept = dict(zip(rids, map(int, arg or str(_BLOCK) * len(rids)), strict=True))
                self.kv.resident_settle(torch.tensor(list(kept.values())))
        if action == "late":
            self.planner.fail(ctx.resident_plan)
            return step
        if walk == "v":
            self.hold(kept, replay=True)
        self.replays += 1
        if "kv" in step.steps:
            self.clock.commits += 1
        self.runner.commit(step)
        if action == "claim":
            if arg:
                self.claim_during_advance(step)
                self.check(step, captured, committed=True)
                return
            self.claim(rids[0])
        self.check(step, captured, committed=True)
        if action == "ahead":
            # the other stream's pre-plan before this crossing commits, thrown away
            self.build("d", rids, pre=True)
        self.planner.commit(step, ctx)
        if action == "ahead":
            self.runner.clear_preplan()

    def run(self, code: str) -> None:
        op, _, arg = code.partition(":")
        name = op.rstrip("0123456789")
        rids = tuple(map(int, op[len(name):]))
        rid = rids[0] if rids else None
        kv = self.kv
        if name == "counts":
            # every correction held applies, as a refused admit's way out does
            kv.apply_held_corrections()
            self.rope.apply_held_corrections()
            for pending in self.pending.values():
                pending.clear()
        elif name in _HISTORY:
            self.replay(name, rids, arg=arg)
        elif name in ("drop", "promote", "change", "claim"):
            # a pre-plan thrown away, promoted (of walk ``arg``, or the node's), or promoted after the request's seed
            # changed; or a verify step a drop's check runs into (`replay`)
            self.replay(arg if arg in _HISTORY else self.walk, rids, name, arg)
        elif name == "ahead":
            self.replay("r", rids, name)
        elif name in ("fail", "late", "promoted_fail", "new"):
            # a step that raises before its replay, after it, or after its promotion, then its teardown and a new
            # request of a prompt of ``arg``; without one the request stays, the step's admit given back
            step = self.replay(self.walk, rids, name) if name != "new" else None
            if arg:
                self.replace(rid, int(arg))
            else:
                self.runner.rollback_admit(step)
        elif name in ("raise", "clear"):
            # a pre-plan whose copy of the scatter's cells raises, which the engine drops, then its step inline
            real = self.planner._stager.copy_

            class ScatterCopyError(RuntimeError):
                pass

            def copy_(dst, values, **kwargs):
                if dst.dim() == 2:
                    if name == "clear":
                        assert not values.any(), "expected a clear of the previous scatter"
                    raise ScatterCopyError
                return real(dst, values, **kwargs)

            # Random plans can skip a clean buffer. The clear history must attempt its empty copy.
            failure = pytest.raises(ScatterCopyError) if name == "clear" else contextlib.suppress(ScatterCopyError)
            with mock.patch.object(self.planner._stager, "copy_", copy_), failure:
                self.build(self.walk, rids, pre=True)
            self.runner.clear_preplan()
            self.replay(self.walk, rids, arg=arg)
        elif name in ("host", "foreign", "zero", "eager"):
            # a host-planned step of a token, here or on another node, one that moves no position, or a verify block
            # keeping ``arg`` entries
            span = _BLOCK if name == "eager" else 1
            step, ctx = _host_step(self.res, rids, [span] * len(rids), advance=(0,) if name == "zero" else None)
            (self.planner.note_foreign_step if name == "foreign" else self.planner.commit)(step, ctx)
            self.admitted(step.steps)
            if name == "eager":
                self.hold(dict(zip(rids, map(int, arg), strict=True)), replay=False)
            self.clock.commits += 1
        elif name in ("+k", "fork"):
            # a host step of a token on kv, or one forking its stream onto the other, pages and length
            self.host_kv(rid, 1, forks=(("main", "decode"),) if name == "fork" else ())
        elif name == "seed":
            self.seed(rid, int(arg))
        elif name == "prefix":
            self.rope.apply_cached_prefix(rid, "n", "a", None, SimpleNamespace(label="main", position=int(arg)))
        elif name == "retrieve":
            assert self.rope.admit_retrieve(rid, "n", "a", SimpleNamespace(counters={"main": int(arg)})).ok
        else:
            # a cached prefix's pages adopted by a stream that has written nothing
            assert name == "adopt" and not kv._streams[rid]["main"].stored_len, code
            kv._adopt(rid, kv._streams[rid]["main"], [kv._arena.acquire(1)], PAGE)
        for owner, pending in self.pending.items():
            held = self.res[owner]._deferred._held
            assert list(held.values()) == [set(p.tails) for p in pending], (code, owner)
        if self.pending:
            for rid, slot in self.planner._slot_of.items():
                expected = sum(p.replay and rid in p.tails for p in self.pending["kv"])
                assert kv._resident.awaiting[slot] == expected, (code, rid)


def test_an_eager_verify_larger_than_the_slot_cache_leaves_room_for_recurrent_steps():
    run = _History("sync", max_bs=1)
    run.ingest(4, 5)
    for code in ("eager1234:1234", "p1", "p2", "p3", "p4", "v1:2"):
        run.run(code)
        _slot_ledger(run.planner)
    # Request 1's prompt plus the entries kept by the eager block and the replay.
    slot = run.planner.slot_of(1)
    assert int(run.kv._resident.kv_len.view[slot, 0]) == 6 + 1 + 2
    assert int(run.rope._resident_delta.view[slot, 0]) == 0


@pytest.mark.parametrize("history", [
    # an abandoned plan's cells are unknown, and an eager correction leaves them so
    ("drop1", "eager1:1", "a1"),
    # a request ends before its verify correction applies, a prompt of the length its copy holds taking the slot
    ("v1:1", "new1:10", "v1:1"),
    # a step raises before its replay, after it, or after its promotion, its request kept or torn down and the next
    # tenant taking the slot once a plan lets it cool
    ("fail1", "a1"), ("late1", "a1"), ("promoted_fail1:6", "a2", "a1"),
    # a host-planned verify block's correction, which the device never saw, then the next tenant or another stream
    ("a1", "eager1:1", "counts", "new1:4", "a1"), ("a2", "eager2:3", "d2"),
    # the seed changes between a pre-plan and its promotion
    ("change1:99",),
    # host writers on a row with a slot: a cached prefix's positions, a retrieve's, the pages an empty stream adopts
    ("a1", "prefix1:12", "a1"), ("a1", "retrieve1:12", "a1"), ("new1:0", "r1", "adopt1", "r1"),
    # a pool-only node's abandoned pre-plan, whose retry takes the recurrent slot request 1 gave back
    ("p1", "drop2", "new1:0", "p2"),
    # a stream a promoted pre-plan made on a capture kv plans nothing for, then another step's abandoned pre-plan that
    # admits nothing on kv
    ("drop1:d",), ("d2", "d2", "promote1:d", "drop2:p", "d1"),
    # a host write's cells scattered on a capture, then a copy clearing them raises and the step runs inline on it
    ("a1", "+k1", "a1", "clear1"),
    # a node verifying synchronously: a walk not on kv while a correction is due, of a row with a slot and of one that
    # never had one, and a drop's check between the pool's commit and the planner's applying one
    ("sync", "v1:2", "p1", "eager2:3", "p2", "v1:3"), ("sync", "claim1:1", "claim1", "eager1:1", "v1:1"),
], ids="-".join)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_history_reads_what_the_host_holds(history):
    first = history[0].partition(":")[0].rstrip("0123456789")
    run = _History(first if first in _NODES else {"p": "pool", "v": "verify"}.get(first, "decode"))
    for code in history[first in _NODES:]:
        run.run(code)


# each kind of node's ops, a decode node's with the lifecycle probes every other history: {r} is a handle, {b} a batch
# it leads, and {e} the length a prompt of {m}, a decode and a block keeping {k} leave
_OPS = {
    "decode": ("a{b}", "a{b}", "a{b}", "d{b}", "r{b}", "p{b}", "promote{b}", "promote{b}:d", "drop{b}", "drop{r}:p",
               "ahead{r}", "ahead{r} d{r}", "host{r}", "+k{r}", "zero{r}", "foreign{r}", "seed{r}:{s}",
               "a{b} seed{r}:{s} a{b}", "fork{r}", "new{r}:{t}", "raise{b}"),
    "probes": ("eager{r}:{k}", "new{r}:{m} a{r} eager{r}:{k} counts new{r}:{e} a{r}", "fail{r}", "fail{r}:{t}",
               "late{r}", "late{r}:{t}", "promoted_fail{r}:{t}", "change{r}:{s}", "prefix{r}:{p}", "retrieve{r}:{p}",
               "new{r}:0 r{r} adopt{r}"),
    "verify": ("v{b}:{kept}",) * 4 + ("counts", "counts fork{r}", "new{r}:{v}", "drop{b}", "promote{b}:{kept}",
                                       "raise{b}"),
    "sync": ("v{b}:{kept}",) * 3 + ("p{b}", "eager{r}:{k}", "claim{r}", "drop{b}", "promote{b}:{kept}", "fail{r}",
                                     "promoted_fail{r}", "new{r}:{v}"),
    "pool": ("p{r}", "p{r}", "drop{r}", "new{r}:0"),
}


def _histories(rng: random.Random, n: int):
    for trial in range(n):
        mode = ("decode", "verify", "decode", "pool", "sync")[trial % 5]
        ops = _OPS[mode] + (_OPS["probes"] if trial % 5 == 2 else ())
        history, rid = [], rng.choice("123")
        for _ in range(20):
            if rng.random() < 0.55:
                rid = rng.choice("123")
            batch = rid + "".join(rng.sample("123".replace(rid, ""), rng.choice((0, 0, 1, 2))))
            m, k = rng.randint(_BLOCK, 12), rng.randint(1, _BLOCK)
            history += rng.choice(ops).format(
                r=rid, b=batch, s=rng.randrange(100, 1000), t=rng.choice(((6, 3, 8)[int(rid) - 1], rng.randint(1, 12))),
                k=k, p=rng.randint(10, 30), m=m, e=m + 1 + k - _BLOCK, v=rng.randint(4, 16),
                kept="".join(str(rng.randint(1, _BLOCK)) for _ in batch),
            ).split()
        yield mode, history


@pytest.mark.parametrize("seed", [7, 42, 1210, 1212])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_random_histories_read_what_the_host_holds(seed):
    """32 histories a seed, or RESIDENT_SEQUENCES_PER_SEED."""
    n = int(os.environ.get("RESIDENT_SEQUENCES_PER_SEED", "32"))
    for trial, (mode, history) in enumerate(_histories(random.Random(seed), n)):
        run = _History(mode)
        for i, code in enumerate(history):
            try:
                run.run(code)
            except Exception as exc:
                raise AssertionError(f"seed {seed}, history {trial} ({mode}): {history[:i + 1]}: {exc!r}") from None


# ---- two KV pools on a node ----

def _pool(name: str, max_seq_len: int = 512, max_num_pages: int = 64) -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=max_seq_len,
            max_num_pages=max_num_pages, page_size=PAGE,
        ),
        name=name, joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.float32,
    )
    kv._cg_max_seq_len = 64
    return kv


def _decoder(positions: str = "kv"):
    """A decoder's resources: the self-attention pool ``kv``, a second pool
    ``ctx`` holding each request's context, and positions over ``positions``."""
    rope = RopeManager(PositionConfig(kv_cache=positions), CPU, max_seq_len=512, head_dim=8)
    rope._pinned_pos_ids_buffer = lambda key, n: torch.empty(n, dtype=torch.long)
    return {"kv": _pool("kv"), "ctx": _pool("ctx", max_seq_len=64), "rope": rope}


def _decoder_setup(prompts: dict[int, tuple[int, int]], positions: str = "kv"):
    """Each request's prompt and context prefilled on resident resources and a
    host-planned reference. ``prompts`` is rid -> (prompt tokens, context tokens)."""
    live, ref = _decoder(positions), _decoder(positions)
    planner = ResidentPlanner("n", {WALK}, {k: live[k] for k in ("kv", "ctx", "rope")}, CPU, max_bs=4)
    for res in (live, ref):
        for rid, (prompt, context) in prompts.items():
            res["kv"].ingest_request(rid, KVReqConfig())
            res["ctx"].ingest_request(rid, KVReqConfig())
            res["rope"].ingest_request(rid, None)
            _decoder_host_step(res, [rid], [prompt], [context])
    return live, ref, planner


def _decoder_host_step(res, rids, spans, context_spans, walk="prefill"):
    ctx = StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False)
    segments = tuple(Segment(r, "main", n) for r, n in zip(rids, spans, strict=True))
    context = tuple(Segment(r, "main", n) for r, n in zip(rids, context_spans, strict=True))
    kv, cx, rope = KVStep(segments=segments), KVStep(segments=context), PositionStep(segments=segments)
    assert res["kv"].admit(kv, ctx).ok
    assert res["ctx"].admit(cx, ctx).ok
    ctx.plan_results["kv"] = res["kv"].plan(kv, ctx)
    ctx.plan_results["ctx"] = res["ctx"].plan(cx, ctx)
    res["rope"].plan(rope, ctx)
    for key, resource_step in (("kv", kv), ("ctx", cx), ("rope", rope)):
        res[key].commit(resource_step, ctx)
    return SubmoduleStep(steps={"kv": kv, "ctx": cx, "rope": rope}, segments=list(segments)), ctx


def _decoder_step(res, planner, rids, slot, bs, context_span=0):
    """One captured decode step: ``kv`` appends a token a row, and ``ctx`` is read
    at span 0, or appended to as well at span 1. With a planner, the replay of a
    resident capture; without one, the host plan of the same step."""
    padded = tuple(rids) + tuple(-(i + 1) for i in range(bs - len(rids)))
    bucket = BucketKey(graph_walk=WALK, bs=bs, num_tokens=bs)
    lease = SlotLease(slot=slot, bucket=bucket)
    ctx = StepContext(request_ids=tuple(rids), graph_walk=WALK, slot=slot, capture=False, slot_lease=lease)
    ctx.set_padded_rids(padded)
    segments = tuple(Segment(r, "main", 1) for r in padded)
    context = tuple(Segment(r, "main", context_span) for r in padded)
    kv, cx, rope = KVStep(segments=segments), KVStep(segments=context), PositionStep(segments=segments)
    step = SubmoduleStep(steps={"kv": kv, "ctx": cx, "rope": rope}, segments=list(segments))
    assert res["kv"].admit(kv, ctx).ok
    assert res["ctx"].admit(cx, ctx).ok
    if (bucket, slot) not in res.setdefault("captured", set()):
        res["captured"].add((bucket, slot))
        first = StepContext(request_ids=padded, graph_walk=WALK, slot=slot, capture=True, slot_lease=lease)
        first.plan_results["kv"] = res["kv"].plan(kv, first)
        first.plan_results["ctx"] = res["ctx"].plan(cx, first)
        res["rope"].plan(rope, first)
    captured = None
    if planner is not None:
        captured = planner.capture_step(bucket, slot, step)
        ctx.resident = planner
        planner.plan(step, ctx)
    ctx.plan_results["kv"] = res["kv"].plan(kv, ctx)
    ctx.plan_results["ctx"] = res["ctx"].plan(cx, ctx)
    res["rope"].plan(rope, ctx)
    if planner is not None:
        planner.flush(ctx.resident_plan)
        planner.gather(captured)
    out = SimpleNamespace(plan=ctx.resident_plan, captured=captured, lens={})
    ck = CGSlotKey(bucket=bucket, slot=slot, label="main")
    out.positions = res["rope"]._static_pos_ids[ck][:bs].tolist()
    for key in ("kv", "ctx") if context_span else ("kv",):
        state = res[key]._static_plan_state(slot, ("main", 0), bucket.num_tokens)
        setattr(out, f"{key}_pages", state.token_to_page[:bs].tolist())
        setattr(out, f"{key}_offsets", state.token_to_cache[:bs].tolist())
    if planner is not None:
        out.lens = {key: lens[:bs].tolist() for key, lens in captured.buffers.kv_len.items()}
        planner.commit_in_graph(captured)
    for key, resource_step in (("kv", kv), ("ctx", cx), ("rope", rope)):
        res[key].commit(resource_step, ctx)
    if planner is not None:
        planner.commit(step, ctx)
    return out


def _assert_pool_row(planner, live, key: str, rid: int) -> None:
    """``key``'s cells of ``rid``'s row hold its stream: the stored length, and
    every page holding a token."""
    tables, stream = live[key]._resident, live[key]._streams[rid]["main"]
    slot = planner.slot_of(rid)
    n = int(tables.kv_len.view[slot, 0])
    assert n == stream.stored_len
    assert tables.block_table.view[slot, : -(-n // PAGE)].tolist() == stream.page_indices[: -(-n // PAGE)]


def _assert_trash_row(live) -> None:
    for key in ("kv", "ctx"):
        tables = live[key]._resident
        assert int(tables.kv_len.view[TRASH_SLOT, 0]) == 0
        assert tables.block_table.view[TRASH_SLOT].eq(SINK_PAGE).all()


def test_two_pools_lay_out_a_span_each_after_the_narrow_columns():
    live, _, planner = _decoder_setup({})
    kv, ctx = live["kv"]._resident, live["ctx"]._resident
    assert planner.narrow_cols == 3
    assert kv.block_table.col == 3 and kv.block_table.width == 63
    assert ctx.block_table.col == 3 + 63 and ctx.block_table.width == 16
    assert planner._stride == 3 + 63 + 16
    assert {kv.kv_len.col, ctx.kv_len.col, live["rope"]._resident_delta.col} == {0, 1, 2}
    for table in (kv.block_table, ctx.block_table, kv.kv_len, ctx.kv_len):
        assert table.view.data_ptr() == planner.store.data_ptr() + 8 * table.col


def test_a_self_attention_pool_and_a_context_pool_run_through_captured_steps():
    """``kv`` appends a token a step, ``ctx`` is read: every step addresses what
    the host plan does and gathers both pools' lengths, a padding row reads the
    trash row, and after every step both rows hold their streams."""
    prompts = {1: (3, 9), 2: (6, 13), 3: (8, 1)}
    live, ref, planner = _decoder_setup(prompts)
    rids, contexts = [1, 2, 3], [9, 13, 1]
    crossed = 0
    for t in range(14):
        before = [live["kv"]._streams[rid]["main"].stored_len for rid in rids]
        a = _decoder_step(live, planner, rids, slot=t % 2, bs=4)
        b = _decoder_step(ref, None, rids, slot=t % 2, bs=4)
        assert a.kv_pages[:3] == b.kv_pages[:3] and a.kv_offsets[:3] == b.kv_offsets[:3]
        assert a.positions[:3] == b.positions[:3]
        assert a.lens == {"kv": before + [0], "ctx": contexts + [0]}
        # the padding row
        assert (a.kv_pages[3], a.kv_offsets[3], a.positions[3]) == (SINK_PAGE, 0, 0)
        if t:
            # past the first step, which writes every column of its new rows
            assert set(a.plan.crossed) <= {"kv"}
            crossed += "kv" in a.plan.crossed
        for rid in rids:
            _assert_pool_row(planner, live, "kv", rid)
            _assert_pool_row(planner, live, "ctx", rid)
        _assert_trash_row(live)
    ctx = live["ctx"]._resident
    assert [int(ctx.host_len[planner.slot_of(rid)]) for rid in rids] == contexts
    assert crossed >= 3


def test_a_crossing_on_the_appending_pool_writes_its_table_alone():
    live, ref, planner = _decoder_setup({1: (2, 9)})
    del ref
    for t in range(2):
        _decoder_step(live, planner, [1], slot=t % 2, bs=1)
    kv, ctx = live["kv"]._resident, live["ctx"]._resident
    slot = planner.slot_of(1)
    held = planner.store.view(planner.max_slots, planner._stride)[slot].clone()
    # stored 4 of a page of 4: this step's token goes to the row's second page
    s = _decoder_step(live, planner, [1], slot=0, bs=1)
    assert list(s.plan.crossed) == ["kv"]
    assert s.plan.writes.cells == [kv.block_table.cell(slot, 1)]
    row = planner.store.view(planner.max_slots, planner._stride)[slot]
    changed = (row != held).nonzero().flatten().tolist()
    assert changed == [kv.kv_len.col, kv.block_table.col + 1]
    assert row[ctx.block_table.col: ctx.block_table.col + 3].tolist() == live["ctx"]._streams[1]["main"].page_indices
    _assert_pool_row(planner, live, "kv", 1)
    _assert_pool_row(planner, live, "ctx", 1)


def test_a_row_the_host_knows_nothing_of_comes_back_from_the_streams_with_both_spans():
    live, ref, planner = _decoder_setup({1: (3, 9), 2: (6, 13)})
    del ref
    for t in range(3):
        _decoder_step(live, planner, [1, 2], slot=t % 2, bs=2)
    slot = planner.slot_of(2)
    kv, ctx = live["kv"]._resident, live["ctx"]._resident
    # what a plan that never ran leaves: the device row holds anything, the host knows none of its narrow cells,
    # and each pool forgets its columns
    planner.store.view(planner.max_slots, planner._stride)[slot].fill_(77)
    planner._mirror[slot] = resident_mod._UNKNOWN
    kv.forget(2)
    ctx.forget(2)
    s = _decoder_step(live, planner, [1, 2], slot=1, bs=2)
    runs = [(col, len(cells)) for row_slot, col, cells in s.plan.writes.rows if row_slot == slot]
    assert runs == [(kv.block_table.col, 9 // PAGE + 1), (ctx.block_table.col, 4)]
    stride = planner._stride
    assert sorted(cell - slot * stride for cell in s.plan.writes.cells if cell // stride == slot) == [0, 1, 2]
    assert kv.block_table.col == 3
    _assert_pool_row(planner, live, "kv", 2)
    _assert_pool_row(planner, live, "ctx", 2)
    assert int(live["rope"]._resident_delta.view[slot, 0]) == 0
    _assert_pool_row(planner, live, "kv", 1)


def test_a_host_step_leaves_the_next_plan_the_cells_it_changed():
    """A host step that ran each row one token on the streams it appends to, reading the context, and grew one row's
    context: the next plan compares both rows, and writes each length that moved and the grown context's new page."""
    live, ref, planner = _decoder_setup({1: (3, 9), 2: (6, 13)})
    del ref
    for t in range(2):
        _decoder_step(live, planner, [1, 2], slot=t % 2, bs=2)
    # one token on each self stream; request 2's context grows by a page's worth, 1's doesn't
    step, ctx = _decoder_host_step(live, [1, 2], [1, 1], [0, 5], walk="mixed")
    planner.commit(step, ctx)
    assert planner._touched == {1, 2}
    s = _decoder_step(live, planner, [1, 2], slot=0, bs=2)
    assert s.plan.synced == {1, 2} and not s.plan.writes.rows
    kv, ctx = live["kv"]._resident, live["ctx"]._resident
    one, two = planner.slot_of(1), planner.slot_of(2)
    # and the step's own crossing: request 2's token, its tenth, goes to its third page
    assert sorted(s.plan.writes.cells) == sorted([
        kv.kv_len.cell(one), kv.kv_len.cell(two), ctx.kv_len.cell(two), ctx.block_table.cell(two, 4),
        kv.block_table.cell(two, 2),
    ])
    assert s.lens["ctx"] == [9, 18]
    for rid in (1, 2):
        _assert_pool_row(planner, live, "kv", rid)
        _assert_pool_row(planner, live, "ctx", rid)


def test_a_context_the_step_only_reads_never_advances():
    live, ref, planner = _decoder_setup({1: (3, 7)})
    del ref
    ctx = live["ctx"]._resident
    for t in range(6):
        s = _decoder_step(live, planner, [1], slot=t % 2, bs=2)
    slot = planner.slot_of(1)
    assert int(ctx.kv_len.view[slot, 0]) == int(ctx.host_len[slot]) == 7
    assert int(ctx.host_cols[slot]) == 2
    assert s.captured.streams["ctx"].reads and not s.captured.streams["kv"].reads
    assert "ctx" in s.captured.group_tables and "kv" in s.captured.group_tables


@pytest.mark.parametrize("positions", ["kv", "ctx"])
def test_positions_follow_the_pool_their_config_names(positions):
    """Two pools that both append, at different lengths: the position offset is
    taken against, and gathered with, the length of the pool positions name."""
    live, ref, planner = _decoder_setup({1: (3, 11), 2: (9, 2)}, positions=positions)
    for t in range(8):
        a = _decoder_step(live, planner, [1, 2], slot=t % 2, bs=4, context_span=1)
        b = _decoder_step(ref, None, [1, 2], slot=t % 2, bs=4, context_span=1)
        assert a.positions[:2] == b.positions[:2]
        for key in ("kv", "ctx"):
            assert getattr(a, f"{key}_pages")[:2] == getattr(b, f"{key}_pages")[:2]
            assert getattr(a, f"{key}_offsets")[:2] == getattr(b, f"{key}_offsets")[:2]
    # four rows, each with its three narrow cells and a new column of each pool
    assert planner.buffers(BucketKey(WALK, 4, 4), 0).cells.shape == (2, 4 * (3 + 2 * 1))


def test_positions_over_a_pool_the_step_only_reads_refuse_at_capture():
    live, ref, planner = _decoder_setup({1: (3, 7)}, positions="ctx")
    del ref
    with pytest.raises(ValueError, match="advance with the stream"):
        _decoder_step(live, planner, [1], slot=0, bs=1)


def test_capture_takes_a_label_for_each_resource():
    live, _, planner = _decoder_setup({})
    del live
    rows = [Segment(1, "self", 1)]
    step = SubmoduleStep(
        steps={"kv": KVStep(), "ctx": KVStep(segments=(Segment(1, "context", 0),)), "rope": PositionStep()},
        segments=rows,
    )
    captured = planner.capture_step(BucketKey(WALK, 1, 1), 0, step)
    streams = {key: (s.label, s.reads) for key, s in captured.streams.items()}
    assert streams == {"kv": ("self", False), "ctx": ("context", True), "rope": ("self", False)}
    assert planner._set_of[BucketKey(WALK, 1, 1)].streams is captured.streams


def test_capture_refuses_independently_verifying_kv_pools():
    # At width one, A1 B2 C3 or A1 B2 followed by an abandoned recurrent pre-plan for 3 would pin all
    # three slots before the recurrent step for 4. Both histories must be refused at their first split.
    res = {key: _pool(key) for key in "abc"}
    res["p"] = _resources()["pool"]
    planner = ResidentPlanner("n", set(res), res, CPU, max_bs=1, max_span=_BLOCK)

    def capture(walk, pools):
        step = SubmoduleStep({key: KVStep() for key in pools}, [Segment(1, "main", _BLOCK)])
        planner.capture_step(BucketKey(walk, 1, _BLOCK), 0, step)

    capture("a", "a")
    planner.capture_step(BucketKey("p", 1, 1), 0, SubmoduleStep({"p": RecurrentStep()}, [Segment(3, "main", 1)]))
    for walk, pools in (("b", "b"), ("c", "c"), ("b", "ab")):
        with pytest.raises(ValueError, match="same KV pools"):
            capture(walk, pools)


def test_capture_refuses_two_labels_on_one_resource():
    live, _, planner = _decoder_setup({})
    del live
    rows = [Segment(1, "main", 1)]
    two = (Segment(1, "main", 1), Segment(1, "aux", 1))
    step = SubmoduleStep(steps={"kv": KVStep(segments=two), "ctx": KVStep(), "rope": PositionStep()}, segments=rows)
    with pytest.raises(ValueError, match="resource 'kv' declares 2 segments over labels"):
        planner.capture_step(BucketKey(WALK, 1, 1), 0, step)
    mixed = (Segment(1, "main", 1), Segment(2, "main", 0))
    step = SubmoduleStep(steps={"kv": KVStep(), "ctx": KVStep(segments=mixed), "rope": PositionStep()}, segments=rows)
    with pytest.raises(ValueError, match="resource 'ctx'"):
        planner.capture_step(BucketKey(WALK, 2, 2), 0, step)


class _Fmha:
    """A captured fmha decode wrapper's gather, recorded."""

    plans_in_graph = True
    supports_gather_resident = False
    supports_repeats = True

    def __init__(self):
        self.calls = []

    def gather_resident(self, store, slots, kv_len, stride, block_col):
        self.calls.append((kv_len, block_col))


def _fmha_manager(pool: str, wrapper):
    from mstar.engine.resources.attn.flashinfer import FlashInferManager

    manager = FlashInferManager.__new__(FlashInferManager)
    manager._kv_cache_name, manager._hide_last, manager._block_fmha = pool, 0, False
    manager._cg_plan_states = {CGSlotKey(bucket=BucketKey(WALK, 2, 2), slot=0, label="main"): wrapper}
    return manager


@pytest.mark.parametrize("pool", ["kv", "ctx"])
def test_the_fmha_gather_reads_its_own_pools_table_and_lengths(monkeypatch, pool):
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod

    monkeypatch.setattr(flashinfer_mod, "FmhaDecodeWrapper", _Fmha)
    live, _, planner = _decoder_setup({})
    wrapper = _Fmha()
    manager = _fmha_manager(pool, wrapper)
    segments = [Segment(1, "main", 1), Segment(2, "main", 1)]
    # both pools append here, so either can be read off the tables
    step = SubmoduleStep(steps={"kv": KVStep(), "ctx": KVStep(), "rope": PositionStep()}, segments=segments)
    captured = planner.capture_step(BucketKey(WALK, 2, 2), 0, step)
    for key in ("kv", "ctx"):
        live[key].resident_gather(captured)
    manager.resident_gather(captured)
    assert wrapper.calls == [(captured.buffers.kv_len[pool], live[pool]._resident.block_table.col)]
    assert captured.reads_tables and not captured.host_planned


def test_an_fmha_wrapper_over_a_pool_the_step_only_reads_keeps_its_host_plan(monkeypatch):
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod

    monkeypatch.setattr(flashinfer_mod, "FmhaDecodeWrapper", _Fmha)
    _, _, planner = _decoder_setup({})
    wrapper = _Fmha()
    manager = _fmha_manager("ctx", wrapper)
    segments = [Segment(1, "main", 1), Segment(2, "main", 1)]
    context = (Segment(1, "main", 0), Segment(2, "main", 0))
    steps = {"kv": KVStep(), "ctx": KVStep(segments=context), "rope": PositionStep()}
    captured = planner.capture_step(BucketKey(WALK, 2, 2), 0, SubmoduleStep(steps=steps, segments=segments))
    manager.resident_gather(captured)
    assert not wrapper.calls and captured.host_planned


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
def test_the_fmha_gather_kernel_reads_the_second_pools_table():
    from mstar.engine.resources.attn.wrappers import FmhaDecodeWrapper

    device = torch.device("cuda")
    store = torch.zeros(5 * 20, dtype=torch.long, device=device)
    rows = store.view(5, 20)
    # the first pool's table at columns 4-9 and the second's at 10-19, one row of each per slot
    rows[:, 4:10] = torch.arange(5 * 6, device=device).view(5, 6) + 1000
    rows[:, 10:20] = torch.arange(5 * 10, device=device).view(5, 10) + 2000
    wrapper = FmhaDecodeWrapper.__new__(FmhaDecodeWrapper)
    wrapper.batch_size, wrapper._page_size = 3, 4
    wrapper._table = torch.zeros((3, 10), dtype=torch.int32, device=device)
    wrapper._lens = torch.zeros(3, dtype=torch.int32, device=device)
    slots = torch.tensor([2, 4, 0], device=device)
    kv_len = torch.tensor([5, 12, 0], device=device)
    wrapper.gather_resident(store, slots, kv_len, 20, 10)
    torch.cuda.synchronize()
    assert wrapper._lens.tolist() == [6, 13, 1]
    assert wrapper._table[0, :2].tolist() == rows[2, 10:12].tolist()
    assert wrapper._table[1, :4].tolist() == rows[4, 10:14].tolist()
    assert wrapper._table[2, :1].tolist() == rows[0, 10:11].tolist()


class _Attention(StubResource):
    def __init__(self, reads_tables: bool):
        self._reads = reads_tables

    def resident_refusal(self):
        return None

    def resident_gather(self, step):
        if self._reads:
            step.reads_tables = True
        else:
            step.host_planned = True


@pytest.mark.parametrize("attentions,free", [
    ((True,), True), ((True, True), True), ((True, False), False), ((False, True), False), ((), False),
])
def test_a_bucket_is_host_plan_free_only_when_every_attention_reads_the_tables(attentions, free):
    resources = {f"attn{i}": _Attention(reads) for i, reads in enumerate(attentions)}
    planner = ResidentPlanner("n", {WALK}, resources, CPU, max_bs=2)
    step = SubmoduleStep(steps=dict.fromkeys(resources, KVStep()), segments=[Segment(1, "main", 1)])
    planner.gather(planner.capture_step(BucketKey(WALK, 1, 1), 0, step))
    assert ((BucketKey(WALK, 1, 1), 0) in planner.host_plan_free) is free


def test_cross_attention_over_its_own_context_pool_runs_on_the_planner():
    from mstar.engine.resources.attn.cross import FlashInferCrossManager

    manager = FlashInferCrossManager.__new__(FlashInferCrossManager)
    manager._kv_cache_name, manager._query_kv_cache_name = "ctx", "kv"
    assert manager.resident_refusal() is None
    manager._query_kv_cache_name = "ctx"
    assert "second stream" in manager.resident_refusal()
    manager._query_kv_cache_name = "kv"
    manager._cg_plan_states = {}
    streams = {"kv": SimpleNamespace(label="main")}
    step = SimpleNamespace(
        reads_tables=False, host_planned=False, bucket="b", slot=0, streams=streams, lengths_only=set(),
        host_pages=set(),
    )
    FlashInferCrossManager.resident_gather(manager, step)
    assert step.host_planned and not step.reads_tables and not step.lengths_only and step.host_pages == {"ctx"}


# ---- refusals ----

class _Spare(StubResource):
    pass


def _build(resources, nodes=None, walks=(WALK,), max_bs=4):
    return build_planner("n", walks, resources, nodes or {}, CPU, max_bs)


def test_a_node_with_no_table_owner_still_builds():
    planner = ResidentPlanner("n", {WALK}, {}, CPU, max_bs=2)
    assert planner.max_slots == 5


def test_every_resident_resource_passes():
    res = _resources()
    planner, why = _build({k: res[k] for k in ("kv", "pool", "rope")})
    assert planner is not None and why == ""


def test_no_walks_no_planner():
    res = _resources()
    planner, why = _build({"kv": res["kv"]}, walks=())
    assert planner is None and "no resident walk" in why


def test_no_capture_of_the_walks_no_planner():
    res = _resources()
    planner, why = _build({"kv": res["kv"]}, max_bs=0)
    assert planner is None and "nothing captures" in why
    assert res["kv"]._resident is None


def test_a_resource_without_a_table_refuses():
    planner, why = _build({"other": _Spare()})
    assert planner is None and "_Spare keeps no resident table" in why


def test_a_sequence_shard_leaves_the_node_resident():
    """Qwen3.5 declares its shard at every SP size, and Cosmos3-Edge's reasoner shares the dit's
    (#1295): the shard holds no per-request state and never splits a one-token-a-row step, so it
    costs no node its resident decode, at one SP rank or more. Its steps replay on the tables and
    plan copied."""
    res = _resources()
    res["shard"] = SequenceShard(("main",), 0, None, 0, CommGroup.trivial())
    planner, why = _build({k: res[k] for k in ("kv", "pool", "rope", "shard")})
    assert planner is not None and why == ""
    _ingest(res, 1)
    _host_step(res, [1], [3])
    s = _captured_step(res, planner, [1], 0, 2)
    assert s.positions[0] == 3
    assert not res["shard"].plan(ResourceStep(segments=s.kv.segments), s.ctx).split
    planner, why = _build({"shard": SequenceShard(("main",), 0, None, 0, SimpleNamespace(world_size=2))})
    assert planner is not None and why == ""


def test_gdn_on_a_node_whose_steps_split_refuses():
    """Resident decode beside split prefills is untested, so a GDN node whose steps split plans on the host."""
    from mstar.engine.resources.linear_attn.gdn import GDNManager

    manager = GDNManager.__new__(GDNManager)
    manager._shard = None
    assert manager.resident_refusal() is None
    manager._shard = SimpleNamespace(group=SimpleNamespace(world_size=2))
    assert "split over 2 SP ranks" in manager.resident_refusal()


def test_a_pool_shared_with_a_host_planned_node_builds():
    res = _resources()
    planner, why = _build({"kv": res["kv"]}, nodes={"kv": ("n", "m")})
    assert planner is not None and why == ""


def test_a_pool_shared_with_another_resident_node_refuses():
    # a resource binds one planner's tables
    res = _resources()
    planner, why = build_planner("n", (WALK,), {"kv": res["kv"]}, {"kv": ("n", "m")}, CPU, 4, resident_nodes={"m"})
    assert planner is None and "shared with resident node(s) ['m']" in why


def test_a_pool_shared_with_a_lockstep_node_refuses():
    # offloads are journalled per node, so a follower's replay order across nodes is undefined
    res = _resources()
    planner, why = build_planner("n", (WALK,), {"kv": res["kv"]}, {"kv": ("n", "m")}, CPU, 4, sharded_nodes={"m"})
    assert planner is None and "in lockstep" in why
    # unshared, a lockstep node keeps its planner
    planner, why = build_planner("n", (WALK,), {"kv": res["kv"]}, {"kv": ("n",)}, CPU, 4, sharded_nodes={"n"})
    assert planner is not None


def test_a_pool_read_across_nodes_refuses():
    res = _resources()
    res["kv"]._needs_remote_transfer = True
    planner, why = _build({"kv": res["kv"]})
    assert planner is None and "across nodes" in why


def test_a_context_parallel_pool_refuses():
    """Its write addresses are this rank's slots of each page (`ContextParallel.write_slots`), which
    the resident gather, at the logical page size, would not give."""
    res = _resources()
    res["kv"].kv_cache.placement = TPPlacement(2, 0, None, (0, 1))
    planner, why = _build({"kv": res["kv"]})
    assert planner is None and "context-parallel" in why


def test_the_mla_layout_refuses():
    """GLM-5.2's latent pages have no K/V axis to write through."""
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=512, max_num_pages=64, page_size=PAGE,
            layout=KVLayout.MLA, kv_lora_rank=4, qk_rope_head_dim=4,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.float32,
    )
    planner, why = _build({"kv": kv})
    assert planner is None and "MLA" in why


def _sliding_window_pool() -> KVManager:
    cfg = PagedKVConfig(num_layers=3, num_kv_heads=1, head_dim=8, max_seq_len=512, max_num_pages=64, page_size=8)
    resolve_spec_dependencies([
        KVSpec(resource_key="kv", nodes={"n"}, config=cfg),
        AttentionSpec(resource_key="local", nodes={"n"}, config=AttentionConfig("kv", sliding_window=6, layers=(1, 2))),
        AttentionSpec(resource_key="full", nodes={"n"}, config=AttentionConfig("kv")),
    ])
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.float32,
    )


@pytest.mark.parametrize("behind", ["released", "too_far"])
def test_a_window_ring_a_host_planned_step_left_behind_takes_the_windows_pages_from_its_first(behind):
    """A row whose first group is current and whose window ring a host-planned step left behind (a larger first-group
    page holds what crossed several window pages): its ring ends before the window's first page, though no more new
    pages than a step stages, or short of more than that. Its ring takes the window's pages from the first, not from
    the page its ring ends at, the window's page before the first being none the stream holds."""
    kv = _sliding_window_pool()
    # a verify step's span: a step stages two new pages of a ring, so a ring one page behind the window's first is
    # no more than a step stages
    ResidentPlanner("n", {WALK}, {"kv": kv}, CPU, max_bs=4, max_span=4)
    tables, (group,) = kv._resident, kv._resident.windows
    slot, n, page, ring = 1, 40, group.page_size, group.ring
    last = -(-(n + 1) // page)
    first, start = (last - 1, last - 2) if behind == "released" else (last - 3, last - 3)
    assert (start < first) != (last - start > group.new_cols)
    held = list(range(100, 100 + ring))
    tables.host_len[slot], tables.host_cols[slot] = n, n // tables.page_size + 1
    tables.host_label[slot] = tables.cols_of[slot] = tables._label("main")
    group.host_end[slot] = start
    writes = resident_mod.ResidentWrites({"kv": resident_mod.ResidentStream("main", reads=False)})
    plan = SimpleNamespace(repeats=1, slots=torch.tensor([slot]).numpy(), rids=(7,), writes=writes, crossed={})
    tables.stage_step(plan, lambda rid: list(range(last)), lambda rid, g: (first * page, held))
    ring_cells = {}
    for row_slot, col, cells in writes.rows:
        for c, value in enumerate(cells, col - group.table.col):
            if row_slot == slot and 0 <= c < ring:
                ring_cells[c] = value
    for cell, value in zip(writes.cells, writes.values, strict=True):
        if 0 <= (c := cell - group.table.cell(slot)) < ring:
            ring_cells[c] = value
    assert ring_cells == {p % ring: held[p - first] for p in range(first, last)}


def test_a_window_group_keeping_a_prefix_refuses():
    kv = _sliding_window_pool()
    full, window = kv._groups
    prefixed = dataclasses.replace(window.retention, protected_prefix=4)
    kv._groups = (full, dataclasses.replace(window, retention=prefixed))
    planner, why = _build({"kv": kv})
    assert planner is None and "keeps a prefix" in why


def test_block_positions_refuse():
    rope = RopeManager(PositionConfig(kv_cache="kv", scheme=PosScheme.BLOCK), CPU, max_seq_len=512, head_dim=8)
    assert "doesn't advance" in rope.resident_refusal()


def test_a_pool_without_a_sink_refuses():
    pool = RecurrentStatePool(device=CPU, config=RecurrentStateConfig(
        num_layers=1, max_slots=4, blocks={"state": RecurrentBlockConfig(shape=(2,), dtype=torch.float32)},
        disable_sink_slot=True,
    ))
    assert "sink" in pool.resident_refusal()


@pytest.mark.parametrize("module,name", [
    ("mstar.engine.resources.attn.cross", "CrossAttentionManager"),
    ("mstar.engine.resources.kv.bounded.manager", "BoundedKVManager"),
    ("mstar.engine.resources.attn.dense", "DenseAttentionManager"),
    ("mstar.engine.resources.attn.flashinfer_mla", "FlashInferMLAManager"),
    ("mstar.engine.resources.linear_attn.mamba2", "Mamba2Manager"),
    ("mstar.engine.resources.kv.ring.manager", "RingKVManager"),
])
def test_resources_with_no_table_keep_the_base_refusal(module, name):
    """These stay on the host plan: none overrides the base's refusal."""
    import importlib

    cls = getattr(importlib.import_module(module), name)
    assert cls.resident_refusal is Resource.resident_refusal


def test_flashinfer_refuses_a_sliding_window():
    from mstar.engine.resources.attn.flashinfer import FlashInferManager

    manager = FlashInferManager.__new__(FlashInferManager)
    manager._window_left, manager._hide_last, manager._verify_span, manager._verify_fa3 = 5, 0, 1, False
    manager._block_fmha, manager._group_idx = False, 0
    assert "sliding window" in manager.resident_refusal()
    manager._window_left = -1
    assert manager.resident_refusal() is None
    # a group past the first, whose pages its host-planned paths don't gather
    manager._group_idx = 1
    assert "past the first" in manager.resident_refusal()
    # a draft block's window reads its group's ring on trtllm-gen (`FmhaBlockWrapper`)
    manager._window_left, manager._verify_span, manager._block_fmha = 5, 8, True
    assert manager.resident_refusal() is None


@pytest.mark.parametrize("field,value", [
    ("pre_forks", (("a", "b"),)), ("post_forks", (("a", "b"),)), ("sink", frozenset({(1, "main")})), ("commit", False),
])
def test_a_resident_walk_can_not_declare_forks_or_a_sink(field, value):
    _, _, planner = _setup({})
    segments = [Segment(1, "main", 1)]
    kv = KVStep(segments=tuple(segments), **{field: value})
    with pytest.raises(ValueError, match=field):
        planner.capture_step(BucketKey(WALK, 1, 1), 0, SubmoduleStep(steps={"kv": kv}, segments=segments))


def test_a_resident_walk_can_not_declare_an_eager_add():
    """Calls outside the graph address the pool by its last host plan, which on a resident walk is another step's."""
    _, _, planner = _setup({})
    segments = [Segment(1, "main", 1)]
    step = SubmoduleStep(steps={}, segments=segments, state={"caches": SimpleNamespace(eager_add=True)})
    with pytest.raises(ValueError, match="the step sets eager_add on caches, whose calls outside the graph"):
        planner.capture_step(BucketKey(WALK, 1, 1), 0, step)


def test_a_resident_walk_is_one_token_a_row_in_one_stream():
    _, _, planner = _setup({})
    two = [Segment(1, "main", 2)]
    with pytest.raises(ValueError, match="one token per row"):
        planner.capture_step(BucketKey(WALK, 1, 2), 0, SubmoduleStep(steps={"kv": KVStep()}, segments=two))
    labels = [Segment(1, "a", 1), Segment(1, "b", 1)]
    with pytest.raises(ValueError, match="one token per row"):
        planner.capture_step(BucketKey(WALK, 2, 2), 0, SubmoduleStep(steps={"kv": KVStep()}, segments=labels))


# ---- the engine ----

def _capture_runner(max_bs=4):
    bound = {}
    return SimpleNamespace(
        max_capture_bs=lambda walks: max_bs, bind_resident=lambda planner: bound.update(p=planner), bound=bound,
    )


def _engine(walks, resources, device=CPU):
    from mstar.engine.resources.runner import StepRunner
    from mstar.testing_utils.engine import make_engine, make_mgmt

    submodule = SimpleNamespace(resident_walks=lambda: frozenset(walks))
    engine = make_engine(
        _device=device,
        _runner=StepRunner(resources),
        _resource_nodes={key: frozenset({"n"}) for key in resources},
        _submodules={"n": make_mgmt(submodule, resources=resources)},
    )
    return engine, engine._submodules["n"]


def test_the_engine_builds_a_planner_for_a_capable_node():
    res = _resources()
    engine, mgmt = _engine({WALK}, {k: res[k] for k in ("kv", "pool", "rope")})
    runner = _capture_runner()
    engine._build_resident_planner("n", runner)
    assert isinstance(mgmt.resident, ResidentPlanner)
    assert runner.bound["p"] is mgmt.resident
    assert mgmt.resident.max_slots == 9
    assert mgmt.resident.covers(BucketKey(WALK, 2, 2))
    assert not mgmt.resident.covers(BucketKey("prefill_text", 2, 64))


def test_the_knob_turns_it_off(monkeypatch):
    monkeypatch.setenv("MSTAR_RESIDENT_PLANNING", "off")
    res = _resources()
    engine, mgmt = _engine({WALK}, {"kv": res["kv"]})
    engine._build_resident_planner("n", _capture_runner())
    assert mgmt.resident is None
    assert res["kv"]._resident is None


def test_a_refused_node_stays_on_the_host_and_says_why(caplog):
    res = _resources()
    engine, mgmt = _engine({WALK}, {"kv": res["kv"], "other": _Spare()})
    with caplog.at_level("WARNING"):
        engine._build_resident_planner("n", _capture_runner())
    assert mgmt.resident is None
    assert "_Spare keeps no resident table" in caplog.text
    assert res["kv"]._resident is None


def test_a_node_with_no_resident_walk_is_left_alone(caplog):
    res = _resources()
    engine, mgmt = _engine((), {"kv": res["kv"]})
    with caplog.at_level("WARNING"):
        engine._build_resident_planner("n", _capture_runner())
    assert mgmt.resident is None
    assert not caplog.text


def test_an_eager_step_touches_its_rows():
    live, ref, planner = _setup({1: 3})
    del ref
    _captured_step(live, planner, [1], slot=0, bs=1)
    step, ctx = _host_step(live, [1], [1], walk="decode")
    planner.commit(step, ctx)
    assert 1 in planner._touched
    assert _captured_step(live, planner, [1], slot=1, bs=1).ctx.resident_plan.synced == {1}
    _assert_row(planner, live, 1)


def _qwen35_llm():
    from mstar.model.qwen3_5 import submodules

    return submodules, next(
        cls for cls in vars(submodules).values()
        if isinstance(cls, type) and cls.__module__ == submodules.__name__ and "resident_walks" in vars(cls)
    )


@pytest.mark.parametrize("knob", [False, True])
def test_qwen35_decode_builds_its_rope_in_the_graph_on_every_config(monkeypatch, knob):
    submodules, llm = _qwen35_llm()
    monkeypatch.setattr(submodules, "ingraph_decode_rope", lambda: knob)
    assert llm.resident_walks(llm) == {"decode"}
    assert llm._rope_in_graph(SimpleNamespace(captured=True), "decode")
    assert not llm._rope_in_graph(SimpleNamespace(captured=False), "decode")


@pytest.mark.parametrize("rows", ["loopback", "own_ids"])
def test_qwen35_captured_decode_preprocess_reads_nothing_the_tables_fill(rows):
    """The graph fills positions and write locations, after `preprocess`."""
    _, llm = _qwen35_llm()
    token = torch.tensor([5, 6])
    inputs = [
        SimpleNamespace(input_embeds=None, input_ids=None if rows == "loopback" else token[:1], custom_pos_ids=None,
                        input_seq_len=0 if rows == "loopback" else 1)
        for _ in range(2)
    ]
    node = llm(None, SimpleNamespace(stop_token_ids=(1,)))
    node._position_ids_3d = lambda inputs: pytest.fail("read positions")
    node.sampler = SimpleNamespace(
        _open=True, resource=SimpleNamespace(loopback_tokens=lambda rids: token), rows=(1, 2),
    )
    engine_inputs = SimpleNamespace(captured=True, request_ids=[1, 2])
    out = node.preprocess("decode", engine_inputs, inputs)
    assert set(out) == {"input_ids"}


def test_a_capture_runner_answers_for_the_walks_it_captures():
    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner as Runner

    runner = Runner.__new__(Runner)
    runner._capture_configs = [
        SimpleNamespace(capture_graph_walk="decode", capture_batch_sizes=[1, 8, 128]),
        SimpleNamespace(capture_graph_walk="prefill", capture_batch_sizes=[1, 512]),
        SimpleNamespace(capture_graph_walk="other", capture_batch_sizes=None),
    ]
    assert runner.max_capture_bs({"decode"}) == 128
    assert runner.max_capture_bs({"other"}) == max(Runner.CAPTURE_BATCH_SIZES)
    assert runner.max_capture_bs({"absent"}) == 0


# ---- the knob ----

def test_the_knob_takes_auto_and_off():
    assert knobs.check({"resident_planning": "auto"}) == {"resident_planning": "auto"}
    assert knobs.check({"resident_planning": False}) == {"resident_planning": "off"}
    with pytest.raises(ValueError, match="auto or off"):
        knobs.check({"resident_planning": "maybe"})
    with pytest.raises(ValueError, match="auto or off"):
        knobs.check({"resident_planning": True})


def test_the_knob_defaults_to_auto(monkeypatch):
    monkeypatch.delenv("MSTAR_RESIDENT_PLANNING", raising=False)
    knobs.configure(None)
    assert knobs.resident_planning() == "auto"
    monkeypatch.setenv("MSTAR_RESIDENT_PLANNING", "off")
    assert knobs.resident_planning() == "off"


def test_the_slot_count_is_no_knob():
    with pytest.raises(ValueError):
        knobs.check({"resident_slots": 8})


def test_cross_attention_packs_a_resident_steps_queries_off_its_rows():
    """A resident step's query pool may hand back lengths only, with no views."""
    from mstar.engine.resources.attn.cross import FlashInferCrossManager

    cross = FlashInferCrossManager.__new__(FlashInferCrossManager)
    cross._kv_cache_name, cross._query_kv_cache_name = "ctx", "kv"
    cross._resident_qo_indptr = {}
    plan = SimpleNamespace(writes=SimpleNamespace(streams={"kv": SimpleNamespace(label="main")}))
    ctx = SimpleNamespace(resident=object(), resident_plan=plan, padded_request_ids=[3, 5, 9])
    packings = cross._query_packings(SimpleNamespace(), ctx)
    assert list(packings) == ["main"]
    assert packings["main"].request_ids == [3, 5, 9]
    assert packings["main"].qo_indptr.tolist() == [0, 1, 2, 3]


def test_cross_attention_schedules_a_context_once_per_lengths():
    """A context's schedule reads only its lengths, so a steady step plans nothing; a full
    plan on the wrapper in between starts over."""
    from mstar.engine.resources.attn.cross import FlashInferCrossManager

    cross = FlashInferCrossManager.__new__(FlashInferCrossManager)
    cross._kv_cache_name, cross._query_kv_cache_name, cross._context_label = "ctx", "kv", "context"
    cross._resident_qo_indptr, cross._scheduled_lens, cross._last_plans = {}, {}, {}
    cross._current_plan_states, cross._preplan_states, cross._preplanned = {}, {}, False
    cross.reset_default_cursors = lambda: None
    planned = []
    wrapper = SimpleNamespace(plan_schedule=lambda indptr, lens: planned.append(lens.tolist()))
    cross._wrapper_for = lambda *args, **kwargs: ("key", wrapper)
    lease = SimpleNamespace(bucket="bucket", slot=0)
    resident = SimpleNamespace(lengths_only={("bucket", 0, "ctx")})
    streams = {"kv": SimpleNamespace(label="main")}

    def plan(lens):
        out = SimpleNamespace(cpu_indptrs=SimpleNamespace(
            paged_kv_indptr=torch.arange(len(lens) + 1, dtype=torch.int32),
            kv_lens=torch.tensor(lens, dtype=torch.int32),
        ))
        cross.plan(SimpleNamespace(segments=None, context_only=False), SimpleNamespace(
            slot_lease=lease, is_preplan=False, plan_phase="res.plan", resident=resident,
            resident_plan=SimpleNamespace(writes=SimpleNamespace(streams=streams)),
            padded_request_ids=list(range(len(lens))), plan_results={"ctx": {"context": out}}, slot=0,
            force_prefill=False,
        ))

    plan([1500, 1500, 1])
    plan([1500, 1500, 1])
    assert planned == [[1500, 1500, 1]]
    plan([1500, 1, 1])
    assert planned == [[1500, 1500, 1], [1500, 1, 1]]


def test_a_cross_attention_without_a_query_pool_plans_on_the_host():
    """A cross attention whose query side keeps no KV cache has no stream on the
    resident step to read: it stays host planned rather than looking one up."""
    from mstar.engine.resources.attn.cross import FlashInferCrossManager

    manager = FlashInferCrossManager.__new__(FlashInferCrossManager)
    manager._query_kv_cache_name, manager._kv_cache_name, manager._cg_plan_states = None, "ctx", {}
    step = SimpleNamespace(streams={}, host_planned=False, bucket=None, slot=0, lengths_only=set(), host_pages=set())
    manager.resident_gather(step)
    assert step.host_planned and not step.lengths_only and step.host_pages == {"ctx"}


def test_a_walk_repeats_only_if_every_captured_wrapper_says_it_sees_each_replays_lengths():
    from mstar.engine.resources.attn.wrappers import FlashInferPrefillWrapper

    fmha = _fmha_manager("kv", _Fmha())
    fmha._repeat_walks = {}
    ctx = SimpleNamespace(graph_walk=WALK)
    assert fmha.max_repeats(None, ctx) > 1
    # a prefill wrapper's host plan fixes the lengths its replays see
    prefill = _fmha_manager("kv", FlashInferPrefillWrapper.__new__(FlashInferPrefillWrapper))
    prefill._repeat_walks = {}
    assert prefill.max_repeats(None, ctx) == 1
