"""Resident planning of verify steps: a captured step appends a block of ``SPAN`` entries a row and keeps the first
ones its settle names, and its graph advances each row's KV length by those, while the host's stream holds the whole
block until the step's correction falls due at a later admit.

The resources are the real KV pool and position counter on the CPU, and ``gather``, the settle and ``commit_in_graph``
run the ops a capture records, so each step is what a replay does. The truth is each request's length as a host plan
of the step would see it once every correction applied: every entry a step writes, and every position, is checked
against it, at lag 1 (the next admit applies a step's correction) and at lag 2 (the admit after that does).
"""
from __future__ import annotations

import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, ".")

from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper  # noqa: E402
from mstar.engine.resources.base import CGSlotKey  # noqa: E402
from mstar.engine.resources.kv import manager as manager_mod  # noqa: E402
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig  # noqa: E402
from mstar.engine.resources.kv.manager import KVManager  # noqa: E402
from mstar.engine.resources.position.config import PositionConfig, PositionStep  # noqa: E402
from mstar.engine.resources.position.manager import RopeManager  # noqa: E402
from mstar.engine.resources.resident import (  # noqa: E402
    TRASH_SLOT,
    ResidentPlanner,
    ResidentStream,
    ResidentWrites,
    advance_column,
    gather_column,
)
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext, SubmoduleStep  # noqa: E402

PAGE = 4
SPAN = 4
WALK = "decode"
CPU = torch.device("cpu")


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


class _Clock:
    """The array's commits, which `RewindRun.commits` counts."""

    def __init__(self):
        self.commits = 0


class _Counts:
    """A verify step's correction as `RewindRun` hands it over: due ``lag`` commits after its own, and each row moving
    back by what it didn't keep of its block."""

    label = "main"

    def __init__(self, clock: _Clock, lag: int, kept: dict[int, int]):
        self._clock, self._due_at, self._kept = clock, clock.commits + lag, kept
        self.rids = kept.keys()

    def due(self) -> bool:
        return self._clock.commits >= self._due_at

    def delta(self, rid: int) -> int:
        return self._kept[rid] - SPAN


class _Node:
    """One node's KV pools (``kv`` and any ``extra`` ones, each an array the step verifies), position counter and
    planner, verifying every decode step at ``lag``."""

    def __init__(self, lag: int, max_bs: int = 4, max_num_pages: int = 128, page: int = PAGE, extra: tuple = (),
                 window: int | None = None):
        self.page = page
        # with a window, ``kv`` is a pool of two groups: layer 0 keeps every entry, layer 1 the window
        self.window = window

        def config(name: str) -> PagedKVConfig:
            if window is None or name != "kv":
                return PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=256,
                                     max_num_pages=max_num_pages, page_size=page)
            cfg = PagedKVConfig(num_layers=2, num_kv_heads=1, head_dim=8, max_seq_len=256,
                                max_num_pages=max_num_pages, page_size=page)
            cfg.keep_window(window, (1,), verify_span=SPAN)
            return cfg

        self.pools = {
            name: KVManager(
                cfg=config(name), name=name, joint_comm_group=None, transfer_engine_info=None, device=CPU,
                dtype=torch.float32,
            )
            for name in ("kv", *extra)
        }
        for pool in self.pools.values():
            pool._cg_max_seq_len = 64
        self.kv = self.pools["kv"]
        self.rope = RopeManager(PositionConfig(kv_cache="kv"), CPU, max_seq_len=256, head_dim=8)
        # page-locked memory needs a GPU, and nothing here copies out of it asynchronously
        self.rope._pinned_pos_ids_buffer = lambda key, n: torch.empty(n, dtype=torch.long)
        self.planner = ResidentPlanner("n", {WALK}, {**self.pools, "rope": self.rope}, CPU, max_bs=max_bs,
                                       max_span=SPAN)
        self.clock, self.lag = _Clock(), lag
        # each request's length once every correction applied: what a host plan would address from
        self.truth: dict[int, int] = {}
        # the same for each extra pool, which keeps its own counts
        self.extra_truth: dict[str, dict[int, int]] = {name: {} for name in extra}
        self._captured: set = set()

    def prefill(self, rid: int, n: int) -> None:
        self.rope.ingest_request(rid, None)
        segments = (Segment(rid, "main", n),)
        ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
        steps, rope = {name: KVStep(segments=segments) for name in self.pools}, PositionStep(segments=segments)
        for name, pool in self.pools.items():
            pool.ingest_request(rid, KVReqConfig())
            assert pool.admit(steps[name], ctx).ok
        assert self.rope.admit(rope, ctx).ok
        for name, pool in self.pools.items():
            ctx.plan_results[name] = pool.plan(steps[name], ctx)
        self.rope.plan(rope, ctx)
        for name, pool in self.pools.items():
            pool.commit(steps[name], ctx)
        self.rope.commit(rope, ctx)
        self.planner.commit(SubmoduleStep(steps=steps, segments=list(segments)), ctx)
        self.clock.commits += 1
        self.truth[rid] = n
        for truth in self.extra_truth.values():
            truth[rid] = n

    def abandon(self, rids, bs: int | None = None, slot: int | None = None) -> None:
        """A verify step of ``rids`` pre-planned and thrown away: the next plan hands its rows back."""
        p = self.plan(rids, bs, slot, preplan=True)
        for name, pool in self.pools.items():
            p.ctx.plan_results[name] = pool.plan(p.steps[name], p.ctx)
        self.rope.plan(p.rope, p.ctx)
        p.ctx.is_preplan = False
        for pool in self.pools.values():
            pool.clear_preplan()
        self.rope.clear_preplan()
        self.planner.drop_stage()

    def plan(self, rids, bs: int | None = None, slot: int | None = None, preplan: bool = False):
        """Admit a verify step of ``rids`` on a bucket of ``bs`` rows and plan its resident rows, ahead of the step
        that runs them with ``preplan``."""
        bs = bs or len(rids)
        slot = self.clock.commits % 2 if slot is None else slot
        padded = tuple(rids) + tuple(-(i + 1) for i in range(bs - len(rids)))
        bucket = BucketKey(graph_walk=WALK, bs=bs, num_tokens=bs * SPAN)
        lease = SlotLease(slot=slot, bucket=bucket)
        ctx = StepContext(request_ids=tuple(rids), graph_walk=WALK, slot=slot, capture=False, slot_lease=lease)
        ctx.set_padded_rids(padded)
        segments = tuple(Segment(r, "main", SPAN) for r in padded)
        steps, rope = {name: KVStep(segments=segments) for name in self.pools}, PositionStep(segments=segments)
        step = SubmoduleStep(steps={**steps, "rope": rope}, segments=list(segments))
        for name, pool in self.pools.items():
            assert pool.admit(steps[name], ctx).ok
        assert self.rope.admit(rope, ctx).ok
        if (bucket, slot) not in self._captured:
            # a capture's first plan builds the static buffers on the host
            self._captured.add((bucket, slot))
            first = StepContext(request_ids=padded, graph_walk=WALK, slot=slot, capture=True, slot_lease=lease)
            for name, pool in self.pools.items():
                first.plan_results[name] = pool.plan(steps[name], first)
            self.rope.plan(rope, first)
        captured = self.planner.capture_step(bucket, slot, step)
        ctx.resident = self.planner
        ctx.is_preplan = preplan
        self.planner.plan(step, ctx)
        return SimpleNamespace(step=step, ctx=ctx, steps=steps, kv=steps["kv"], rope=rope, captured=captured,
                               padded=padded, bucket=bucket, slot=slot)

    def step(self, rids, kept: dict[int, int], bs: int | None = None, slot: int | None = None, settle: bool = True,
             extra_kept: dict[str, dict[int, int]] | None = None):
        """One verify step of ``rids`` on a bucket of ``bs`` rows, its graph's addressing checked against the truth,
        each row keeping ``kept[rid]`` of its block in ``kv`` and ``extra_kept[pool][rid]`` in an extra pool (``kept``
        by default)."""
        p = self.plan(rids, bs, slot)
        step, ctx, steps, rope, captured, padded, bucket, slot = (
            p.step, p.ctx, p.steps, p.rope, p.captured, p.padded, p.bucket, p.slot,
        )
        kept_in = {name: (extra_kept or {}).get(name, kept) for name in self.pools}
        for name, pool in self.pools.items():
            ctx.plan_results[name] = pool.plan(steps[name], ctx)
        self.rope.plan(rope, ctx)
        self.planner.flush(ctx.resident_plan)
        # as the graph runner records a resident step's forward
        with self.planner.recording(captured):
            self._check_addressing(rids, bucket, slot)
            if self.window is not None:
                self._check_attention_images(rids, captured)
            if settle:
                for name, pool in self.pools.items():
                    pool.resident_settle(torch.tensor([kept_in[name].get(r, 1) for r in padded]))
        # the handles first, as the engine commits them: the correction is held before the pool's commit
        for name, pool in self.pools.items():
            counts = _Counts(self.clock, self.lag, {r: kept_in[name][r] for r in rids})
            pool.defer_correct_len(counts)
            if name == "kv":
                self.rope.defer_correct_len(counts)
        for name, pool in self.pools.items():
            pool.commit(steps[name], ctx)
        self.rope.commit(rope, ctx)
        self.planner.commit(step, ctx)
        self.clock.commits += 1
        for r in rids:
            self.truth[r] += kept[r]
            for name, truth in self.extra_truth.items():
                truth[r] += kept_in[name][r]

    def _check_addressing(self, rids, bucket: BucketKey, slot: int) -> None:
        state = self.kv._static_plan_state(slot, ("main", 0), bucket.num_tokens)
        pages = state.token_to_page[: bucket.num_tokens].view(bucket.bs, SPAN)
        offsets = state.token_to_cache[: bucket.num_tokens].view(bucket.bs, SPAN)
        positions = self.rope._static_pos_ids[CGSlotKey(bucket=bucket, slot=slot, label="main")]
        positions = positions[: bucket.num_tokens].view(bucket.bs, SPAN)
        for i, rid in enumerate(rids):
            at = [self.truth[rid] + j for j in range(SPAN)]
            stream = self.kv._streams[rid]["main"].page_indices
            assert pages[i].tolist() == [stream[a // self.page] for a in at], f"row {rid}'s write pages"
            assert offsets[i].tolist() == [a % self.page for a in at], f"row {rid}'s write offsets"
            assert positions[i].tolist() == at, f"row {rid}'s positions"
        if self.window is not None:
            self._check_window(rids, bucket, slot)

    def _check_window(self, rids, bucket: BucketKey, slot: int) -> None:
        """The window group's writes off its ring, and every page of the window the block's first query sees (from
        its row's device length, the last ``window`` entries up to it) held by the host's stream and at its column
        of the ring."""
        state = self.kv._static_plan_state(slot, ("main", 1), bucket.num_tokens)
        pages = state.token_to_page[: bucket.num_tokens].view(bucket.bs, SPAN)
        offsets = state.token_to_cache[: bucket.num_tokens].view(bucket.bs, SPAN)
        group = self.kv._resident.windows[0]
        page = group.page_size
        for i, rid in enumerate(rids):
            part = self.kv._streams[rid]["main"].group(1)
            first = part.released // page
            at = [self.truth[rid] + j for j in range(SPAN)]
            seen = max(0, self.truth[rid] + 1 - self.window)
            assert seen // page >= first, f"row {rid}: its window starts at {seen}, released up to {part.released}"
            assert pages[i].tolist() == [part.page_indices[a // page - first] for a in at], f"row {rid}'s window pages"
            assert offsets[i].tolist() == [a % page for a in at], f"row {rid}'s window offsets"
            ring = group.table.view[self.planner.slot_of(rid)].tolist()
            for p in range(seen // page, (at[-1] // page) + 1):
                assert ring[p % group.ring] == part.page_indices[p - first], f"row {rid}'s ring at page {p}"

    def _check_attention_images(self, rids, captured) -> None:
        """What a rel-bias attention's graph fills its plan image with off each group's table
        (`kv.resident.gather_rows`): every row's block offsets, the pages from its first visible key's (the full
        group's from its first) to its last, and its key count with the block from that first page on, as a host plan
        of the settled lengths would give them (`rel_bias.window_rows`)."""
        from mstar.engine.resources.kv.resident import gather_rows

        bs = captured.bucket.bs
        for g, table in enumerate(captured.group_tables["kv"]):
            window = self.window if g else 0
            cu = torch.full((bs + 1,), -1, dtype=torch.int32)
            lens = torch.full((bs,), -1, dtype=torch.int32)
            rows = torch.full((bs, table.ring or table.table.width), -1, dtype=torch.int32)
            gather_rows(self.planner.store, captured.slots, captured.buffers.kv_len["kv"], table.table, table.ring,
                        table.page_size, SPAN, window, False, rows, lens, cu)
            assert cu.tolist() == [i * SPAN for i in range(bs + 1)]
            page = table.page_size
            for i, rid in enumerate(rids):
                n = self.truth[rid]
                part = self.kv._streams[rid]["main"].group(g)
                first = max(n - window + 1, 0) // page if window else 0
                assert int(lens[i]) == n + SPAN - first * page, f"group {g}: row {rid}'s key count"
                held = part.released // page if g else 0
                want = [part.page_indices[p - held] for p in range(first, -(-(n + SPAN) // page))]
                assert rows[i, : len(want)].tolist() == want, f"group {g}: row {rid}'s block table"
            for i in range(len(rids), bs):
                # a padding row: the sink's page, one block of keys
                assert int(lens[i]) == SPAN and int(rows[i, 0]) == 0

    def device_len(self, rid: int, pool: str = "kv") -> int:
        tables = self.pools[pool]._resident
        return int(tables.kv_len.view[self.planner.slot_of(rid), 0])

    def check_lengths(self) -> None:
        """Each row's device length in each pool is that pool's truth, and the host's runs ahead by the blocks not
        settled yet."""
        for name, truths in (("kv", self.truth), *self.extra_truth.items()):
            pool = self.pools[name]
            for rid, true in truths.items():
                slot = self.planner.slot_of(rid)
                stored = pool._streams[rid]["main"].stored_len
                assert stored >= true
                if slot is not None:
                    assert self.device_len(rid, name) == true, f"{name}: row {rid}'s device length"
                    assert int(pool._resident.host_len[slot]) == stored


@pytest.mark.parametrize("lag", [1, 2])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("page", [PAGE, SPAN // 2], ids=["page4", "page2"])
def test_random_acceptance_addresses_every_entry_from_the_device_length(lag, seed, page):
    """Rows keeping 1 to SPAN entries a step, across page crossings, a block over two pages at the smaller page:
    every write slot and position of the next step's block follows the device's length, which the host's catches up
    with at the admit each correction falls due at."""
    rng = random.Random(seed)
    node = _Node(lag, max_num_pages=512, page=page)
    for rid, n in ((1, 3), (2, 7), (3, 1)):
        node.prefill(rid, n)
    rids = [1, 2, 3]
    for i in range(30):
        node.step(rids, {r: rng.randint(1, SPAN) for r in rids}, bs=4)
        node.check_lengths()
        # the last `lag` steps' corrections are held, none older
        assert len(node.kv._deferred._held) == min(i + 1, lag)


@pytest.mark.parametrize("lag", [1, 2])
@pytest.mark.parametrize("seed", range(3))
def test_a_window_groups_ring_addresses_every_entry_and_its_window_from_the_device_length(lag, seed):
    """A pool of a full and a window group, its window releasing pages behind the host's commits, which run ahead of
    the device's lengths by the unsettled blocks: each step writes both groups' entries where a host plan of the
    settled lengths would, and the window its first query sees is still held and at its columns of the ring."""
    rng = random.Random(seed)
    node = _Node(lag, max_num_pages=512, window=12)
    for rid, n in ((1, 3), (2, 17), (3, 9)):
        node.prefill(rid, n)
    rids = [1, 2, 3]
    released = 0
    for _ in range(40):
        node.step(rids, {r: rng.randint(1, SPAN) for r in rids}, bs=4)
        node.check_lengths()
        released = max(released, min(node.kv._streams[r]["main"].group(1).released for r in rids))
    # the window released pages behind every row, which the ring reused
    assert released > node.kv._resident.windows[0].ring * PAGE


@pytest.mark.parametrize("lag", [1, 2])
def test_two_verifying_pools_each_advance_their_rows_by_what_they_kept(lag):
    """Two arrays a step verifies, each keeping its own counts: each pool's settle has its own advance buffer, so
    neither pool's rows move by the other's."""
    node = _Node(lag, max_num_pages=256, extra=("draft",))
    for rid, n in ((1, 3), (2, 6)):
        node.prefill(rid, n)
    steps = (({1: 1, 2: 4}, {1: 3, 2: 2}), ({1: 4, 2: 1}, {1: 1, 2: 4}), ({1: 2, 2: 2}, {1: 4, 2: 3}))
    for kv_kept, draft_kept in steps:
        node.step([1, 2], kv_kept, bs=2, extra_kept={"draft": draft_kept})
        node.check_lengths()
    assert (node.device_len(1), node.device_len(1, "draft")) == (3 + 7, 3 + 8)
    node.step([2], {2: 1}, bs=2, extra_kept={"draft": {2: 3}})
    node.check_lengths()


def test_a_resident_verify_replay_requires_both_pools_to_cover_the_same_rows():
    node = _Node(lag=2, max_bs=2, extra=("draft",))
    for rid in (1, 2):
        node.prefill(rid, 1)
    p = node.plan([1, 2], slot=0, preplan=True)
    rows = p.step.segments
    # Declaration order can differ between slots. The graph still advances both real rows on both pools.
    reversed_step = SubmoduleStep({"draft": KVStep(), "kv": KVStep(), "rope": PositionStep()}, rows)
    node.planner.capture_step(p.bucket, 1, reversed_step)
    p.ctx.is_preplan = False
    for override in (rows[:1], rows[::-1], [rows[0], Segment(2, "other", SPAN)], [rows[0], Segment(2, "main", 1)]):
        step = SubmoduleStep({**p.step.steps, "draft": KVStep(segments=tuple(override))}, rows)
        with pytest.raises(ValueError, match="resident verify.*draft"):
            node.planner.plan(step, p.ctx)


def test_a_rewrite_keeps_a_rows_device_length_only_in_the_pool_holding_its_correction():
    """At lag 2 a row's correction is held in one pool and applied in another, whose stream a host-planned step then
    grows: the rewrite that follows keeps the device's length in the first pool and writes the host's in the other."""
    node = _Node(lag=2, extra=("draft",))
    node.prefill(1, 5)
    node.step([1], {1: 2}, extra_kept={"draft": {1: 3}})
    draft = node.pools["draft"]
    draft.apply_held_corrections()
    assert node.planner.held() == {"kv": {1: {"main"}}}
    # a host-planned step of 3 entries on the draft pool alone
    segments = (Segment(1, "main", 3),)
    ctx = StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False)
    grown = KVStep(segments=segments)
    assert draft.admit(grown, ctx).ok
    ctx.plan_results["draft"] = draft.plan(grown, ctx)
    draft.commit(grown, ctx)
    node.planner.commit(SubmoduleStep(steps={"draft": grown}, segments=list(segments)), ctx)
    node.extra_truth["draft"][1] += 3
    node.step([1], {1: 1}, extra_kept={"draft": {1: 4}})
    node.check_lengths()
    assert (node.device_len(1), node.device_len(1, "draft")) == (5 + 2 + 1, 5 + 3 + 3 + 4)


def test_a_row_holding_a_correction_whose_pages_moved_keeps_its_device_length():
    """At lag 2 a row runs a step while the last one's correction is held: its pages moved then, its row takes them
    and keeps its length, which only the device holds."""
    node = _Node(lag=2)
    node.prefill(1, 5)
    node.step([1], {1: 1})
    node.step([1], {1: 2})
    assert node.kv.resident_held() == {1: {"main"}}
    node.kv._resident.forget(1)
    node.step([1], {1: 3})
    node.check_lengths()
    node.step([1], {1: 4})
    node.check_lengths()


def test_a_correction_moves_only_its_own_streams_row_and_a_held_row_keeps_its_stream():
    """A correction of a stream the row doesn't hold leaves the row's length alone, and a comparison keeps the
    device's length only for a stream holding one; a row moves to another stream only once neither holds a correction
    not applied yet, the held one's length being on the device alone."""
    node = _Node(lag=2)
    node.prefill(1, 5)
    node.step([1], {1: 1})
    node.step([1], {1: 2})
    tables, slot = node.kv._resident, node.planner.slot_of(1)
    before = int(tables.host_len[slot])
    tables.correct(1, "other", -2)
    assert int(tables.host_len[slot]) == before
    slots, narrow = np.array([slot]), np.zeros((1, node.planner.narrow_cols), dtype=np.int64)
    main = ResidentWrites({"kv": ResidentStream("main", reads=False)})
    tables.rows(np.array([before]), slots, narrow, main, held_labels=[{"other"}])
    assert narrow[0, tables.kv_len.col] == before
    writes = ResidentWrites({"kv": ResidentStream("other", reads=False)})
    for held in ({"main"}, {"other"}):
        with pytest.raises(ValueError, match="verify correction not applied yet"):
            tables.rows(np.array([3]), slots, narrow.copy(), writes, held_labels=[held])
    tables.rows(np.array([3]), slots, narrow.copy(), writes)
    assert tables.host_label[slot] == tables._labels["other"]


def test_a_row_holding_a_correction_keeps_its_slot():
    """A request whose length only its row holds is never displaced, however long ago its row was read."""
    node = _Node(lag=2, max_bs=1)
    for rid in (1, 2):
        node.prefill(rid, 2)
    node.step([1], {1: 2})
    node.abandon([2])
    one, two = node.planner.slot_of(1), node.planner.slot_of(2)
    with node.planner._lock:
        assert node.planner._displace(1, settled=10**9) == [two]
        with pytest.raises(RuntimeError, match="found no slot"):
            node.planner._displace(1, settled=10**9)
    assert node.planner.slot_of(1) == one


def test_a_row_holding_a_correction_with_no_slot_raises():
    """Its length is gone with its row, so planning it into a new one raises rather than write the host's."""
    node = _Node(lag=2)
    node.prefill(1, 2)
    node.step([1], {1: 2})
    assert node.kv.resident_held() == {1: {"main"}}
    node.planner.release(1)
    with pytest.raises(RuntimeError, match=r"requests \[1\] hold verify corrections"):
        node.step([1], {1: 1})


def test_a_step_finds_slots_beside_a_held_step_and_an_abandoned_plan():
    """At lag 2 the rows of the step before keep their slots until its correction applies, after this step's commit,
    and a plan between them that never ran keeps its rows' slots too, since it might still commit: three batches."""
    node = _Node(lag=2, max_bs=2)
    for rid in range(1, 7):
        node.prefill(rid, 2)
    node.step([1, 2], {1: 2, 2: 3})
    node.abandon([3, 4])
    node.step([5, 6], {5: 1, 6: 4})
    assert {1, 2, 3, 4, 5, 6} <= set(node.planner._slot_of)
    # the rows the abandoned plan took are written whole by the step that runs them
    node.step([3, 4], {3: 3, 4: 1})
    node.check_lengths()


def test_flashinfers_paged_kernels_run_a_resident_verify_step_only_on_fa3():
    """Its host plans of a causal verify block, or of a draft block's hidden keys, plan one query a row; FA3's verify
    kernel reads the whole block off the tables. (A draft block whose queries see the same keys runs on trtllm-gen,
    `test_a_resident_block_step_gives_trtllm_the_rows_of_the_host_plan`.)"""
    from mstar.engine.resources.attn.flashinfer import FlashInferManager

    manager = FlashInferManager.__new__(FlashInferManager)
    manager._window_left, manager._verify_span, manager._block_fmha, manager._group_idx = -1, SPAN, False, 0
    for hide_last, fa3, refused in ((0, False, "verify steps of 4"), (1, False, "verify steps of 4"),
                                    (0, True, None), (1, True, None)):
        manager._hide_last, manager._verify_fa3 = hide_last, fa3
        refusal = manager.resident_refusal()
        assert (refusal is None) if refused is None else refused in refusal
    assert manager.resident_span() == SPAN
    manager._verify_span = 1
    manager._hide_last, manager._verify_fa3 = 1, False
    assert "hide_last" in manager.resident_refusal()

    bucket = BucketKey(graph_walk=WALK, bs=2, num_tokens=2 * SPAN)
    step = SimpleNamespace(bucket=bucket, slot=0, streams={"kv": ResidentStream("main", reads=False, span=SPAN)})
    manager._kv_cache_name, manager._hide_last = "kv", 0
    for wrapper in (None, SimpleNamespace(plans_in_graph=True, span=SPAN, supports_gather_resident=False),
                    FA3PagedWrapper(page_size=PAGE, table_width=4, device=CPU, span=SPAN - 1, batch_size=2,
                                    accelerator_graph=True)):
        manager._cg_plan_states = {CGSlotKey(bucket=bucket, slot=0, label="main"): wrapper}
        with pytest.raises(ValueError, match="only FA3's verify kernel"):
            manager.resident_gather(step)


def test_a_correction_moves_the_rows_host_length_with_the_stream():
    node = _Node(lag=1)
    node.prefill(1, 6)
    node.step([1], {1: 1})
    slot = node.planner.slot_of(1)
    tables = node.kv._resident
    assert int(tables.host_len[slot]) == 6 + SPAN
    # the next admit applies it
    node.step([1], {1: 3})
    assert int(tables.host_len[slot]) == 6 + 1 + SPAN
    assert node.kv._streams[1]["main"].stored_len == 6 + 1 + SPAN


def test_a_resident_step_of_a_block_that_never_settles_is_refused():
    """Only a verify step appends a block a row, and its settle says what the lengths advance by."""
    node = _Node(lag=1)
    node.prefill(1, 6)
    with pytest.raises(ValueError, match="commits with no settle"):
        node.step([1], {1: 2}, settle=False)


@pytest.mark.parametrize("raises_in", ["forward", "gather"])
def test_a_capture_that_raises_leaves_no_step_for_an_eager_settle(monkeypatch, raises_in):
    """A capture whose forward raises, or whose last owner's gather does after the KV pool's has kept the step (a
    refusal such as the position manager's label check), is dropped, and the planner's recording lets the gathers
    go: an eager verify step's settle after it, of fewer rows than the dropped bucket, writes no capture's buffer and
    raises nothing."""
    node = _Node(lag=1)
    node.prefill(1, 6)
    p = node.plan([1], bs=4)
    for name, pool in node.pools.items():
        p.ctx.plan_results[name] = pool.plan(p.steps[name], p.ctx)
    node.rope.plan(p.rope, p.ctx)
    node.planner.flush(p.ctx.resident_plan)
    if raises_in == "gather":
        last = node.planner._owners[-1]
        gather = last.resident_gather

        def refusing(step):
            gather(step)
            raise RuntimeError("the gather refused the step")

        monkeypatch.setattr(last, "resident_gather", refusing)
    with pytest.raises(RuntimeError, match=f"the {raises_in}"), node.planner.recording(p.captured):
        raise RuntimeError("the forward raised")
    advance = p.captured.buffers.advance["kv"].clone()
    node.kv.resident_settle(torch.tensor([2]))
    assert torch.equal(p.captured.buffers.advance["kv"], advance)


def test_the_span_ops_match_the_one_token_ops_entry_by_entry():
    store = torch.arange(100, 130, dtype=torch.long)
    slots = torch.tensor([2, 0, 1])
    out = torch.zeros(3 * SPAN, dtype=torch.long)
    gather_column(store, slots, 10, 3, out, plus=torch.tensor([5, 6, 7]), span=SPAN)
    assert out.view(3, SPAN).tolist() == [[123 + 5 + j for j in range(SPAN)], [103 + 6 + j for j in range(SPAN)],
                                          [113 + 7 + j for j in range(SPAN)]]
    advance_column(store, torch.tensor([2, TRASH_SLOT, 1]), 10, 3, by=torch.tensor([3, 4, 2]))
    assert store[[23, 3, 13]].tolist() == [126, 103, 115]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels run on CUDA")
def test_the_span_kernels_match_the_torch_ops():
    from mstar.engine.resources.kv.resident import KVResidentTables

    def run(device):
        stride = 9
        store = torch.arange(1000, 1000 + 6 * stride, device=device, dtype=torch.long)
        slots = torch.tensor([3, 1, 4, TRASH_SLOT], device=device)
        # stored lengths straddling page boundaries (page 4): 3, 6, 11, and the trash row's
        store[slots * stride + 1] = torch.tensor([3, 6, 11, 0], device=device)
        positions = torch.zeros(4 * SPAN, dtype=torch.long, device=device)
        gather_column(store, slots, stride, 1, positions, plus=torch.tensor([10, 20, 30, 0], device=device), span=SPAN)
        tables = SimpleNamespace(
            planner=SimpleNamespace(store=store), page_size=4, key="kv",
            block_table=SimpleNamespace(stride=stride, col=3), kv_len=SimpleNamespace(stride=stride, col=1),
            group_tables=tuple,
        )
        kv_len = torch.zeros(4, dtype=torch.long, device=device)
        pages = torch.zeros(4 * SPAN, dtype=torch.long, device=device)
        offsets = torch.zeros(4 * SPAN, dtype=torch.long, device=device)
        step = SimpleNamespace(
            slots=slots, bucket=SimpleNamespace(bs=4), buffers=SimpleNamespace(kv_len={"kv": kv_len}),
            streams={"kv": SimpleNamespace(reads=False, span=SPAN)}, group_tables={},
        )
        KVResidentTables.gather(tables, step, pages, offsets)
        advance_column(store, slots, stride, 1, by=torch.tensor([2, SPAN, 1, 5], device=device))
        return [t.tolist() for t in (store, positions, kv_len, pages, offsets)]

    assert run(torch.device("cuda")) == run(CPU)


def test_fa3s_resident_gather_cuts_the_hidden_keys_of_each_rows_block():
    """A draft block read (`hide_last`) attends to its row's length plus its block less the hidden keys, as the host
    plan's cut does."""
    store = torch.zeros(3 * 6, dtype=torch.long)
    for hidden, want in ((0, [5 + SPAN, 9 + SPAN]), (1, [5 + SPAN - 1, 9 + SPAN - 1])):
        wrapper = FA3PagedWrapper(page_size=PAGE, table_width=4, device=CPU, span=SPAN, causal=not hidden,
                                  batch_size=2, accelerator_graph=True, hidden=hidden)
        wrapper.gather_resident(store, torch.tensor([1, 2]), torch.tensor([5, 9]), 6, 2)
        assert wrapper._seqused.tolist() == want
