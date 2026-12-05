"""A verify step's correction falls due a number of its array's commits after its own: at the next admit where the next
step is planned once the step's counts land, and at the admit after that where the next step is planned while it runs.
A request then holds one correction per verify step still to settle, applied in step order, on the KV pool and the
position counter alike. The commits are numbered alike on every TP rank, so every rank applies a count at the same
admit.

`RewindRun(lag=2)` stands in here for a node that verifies asynchronously, which no model runs yet: `_Node` runs each
step in the engine's order over the real pool and counter. It checks the lengths the host keeps; where a step planned
ahead places its entries on the device is the asynchronous mode's own. Lag 1 is every shipped model's rule, which
`test_state_verify.py` and the GLM-5.2 MTP tests cover.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import test_kv_host_index as host
import torch
from test_kv_preemption import _step as _pool_step
from test_kv_prefix_lease import NODE, PAGE_SIZE
from test_resident_delta import _admits, _ingest, _pool_rank, _rebuilds_none
from test_state_steps import _drive, _driven_step, _eager_ctx
from test_state_verify import (
    DIM,
    HEADS,
    LAYERS,
    SPAN,
    _Count,
    _ctx,
    _handle,
    _hosted,
    _step,
    _StubKV,
    _StubTransferManager,
    _verify,
)

from mstar.engine.resources import Residency, Segment, StepContext
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.position.config import PositionConfig, PositionStep
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.step import BucketKey, SlotLease, StepHandle, SubmoduleStep
from mstar.engine.state import ArrayStep, settle
from mstar.engine.state.adapters import RewindRun


class _Node:
    """One node verifying on one array over the real KV pool and position counter, its verify run settling ``lag``
    commits late. A step runs in the engine's order: the runner admits and plans it, the handle's calls run and settle,
    and the handle commits before the runner does."""

    def __init__(self, monkeypatch, lag: int):
        monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransferManager)
        cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=128, max_num_pages=64, page_size=4)
        self.kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
                            device=torch.device("cpu"), dtype=torch.float32)
        self.rope = RopeManager(PositionConfig(kv_cache="kv"), torch.device("cpu"))
        self.runner = StepRunner({"kv": self.kv, "rope": self.rope})
        for rid in "ab":
            self.ingest(rid)
        # the handle's adds land in a stub, and its verify run settles on the real pool and counter
        self.h = _handle(positions=self.rope)
        self.h.verify = RewindRun(self.h, self.kv, lag=lag)

    def ingest(self, rid: str) -> None:
        self.kv.ingest_request(rid)
        self.rope.ingest_request(rid)

    def remove(self, rid: str) -> None:
        self.kv.remove_request(rid)
        self.rope.remove_request(rid)

    def open(self, rows: str = "ab", kept=None) -> SubmoduleStep:
        """Admit and run a step of ``rows`` up to its commit: a verify step keeping ``kept[i]`` of row i's block of
        SPAN, or with no ``kept`` a plain step adding one entry a row."""
        verify = kept is not None
        span = SPAN if verify else 1
        segments = tuple(Segment(rid, "main", span) for rid in rows)
        step = SubmoduleStep(
            segments=list(segments), steps={"kv": KVStep(segments=segments), "rope": PositionStep(segments=segments)},
            state={"kv": ArrayStep(verify=verify)},
        )
        step.set_ctx(StepContext(request_ids=tuple(rows), graph_walk="decode", slot=0, capture=False))
        assert self.runner.admit(step).ok
        self.runner.plan(step)
        h = self.h
        h.begin_step(step)
        k = torch.randn(span * len(rows), HEADS, DIM)
        for layer in range(LAYERS):
            h.add(layer, k=k, v=k)
        if verify:
            settle(h, torch.tensor(kept))
        h.check_step(step)
        return step

    def close(self, step: SubmoduleStep, commit: bool = True) -> None:
        """Commit ``step``, handle first, or with no ``commit`` end it as a step that raised after its forward."""
        if commit:
            self.h.commit_step(step)
            self.runner.commit(step)
        self.h.end_step(step)

    def step(self, rows: str = "ab", kept=None) -> None:
        self.close(self.open(rows, kept))

    def length(self, rid: str) -> int:
        """The request's KV length, which its position matches."""
        stored, position = self.kv._streams[rid]["main"].stored_len, self.rope._counters[rid]["main"]
        assert stored == position, f"{rid}'s pages hold {stored} entries and its position is {position}"
        return stored

    def held(self) -> list[set]:
        """The requests of each correction the pool holds, oldest step first."""
        return list(self.kv._deferred._held.values())


class _Held(_Count):
    """A correction not due yet, as a lag-2 verify step's is while the step after it runs, until ``is_due`` stands for
    the commit that makes it due."""

    def __init__(self, delta, *rids):
        super().__init__(delta, *rids)
        self.is_due = False

    def due(self):
        return self.is_due


# The lag


def test_a_count_lagging_two_commits_applies_at_the_second_admit_on_exactly_once(monkeypatch):
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[4, 1])
    node.step(kept=[2, 3])
    assert (node.length("a"), node.length("b")) == (8, 8), (
        "step 2 runs on step 1's whole blocks, as a step planned before step 1's counts landed would"
    )
    assert node.held() == [{"a", "b"}, {"a", "b"}], "each request holds both steps' corrections"
    node.step()
    assert (node.length("a"), node.length("b")) == (8 + 1, 8 - 3 + 1), "step 3's admit applies step 1's counts"
    node.step()
    assert (node.length("a"), node.length("b")) == (9 - 2 + 1, 6 - 1 + 1), "step 4's admit applies step 2's"
    node.step()
    assert (node.length("a"), node.length("b")) == (9, 7) and node.held() == [], "a count applies once"


def test_lag_one_holds_one_correction_and_applies_it_at_the_next_admit(monkeypatch):
    """The rule every shipped verify step runs on, through the same code as a longer lag."""
    node = _Node(monkeypatch, lag=1)
    node.step(kept=[4, 1])
    assert node.held() == [{"a", "b"}]
    node.step(kept=[2, 3])
    assert (node.length("a"), node.length("b")) == (4 + 4, 1 + 4) and node.held() == [{"a", "b"}], (
        "the next admit applies the step's counts, so a request never holds two"
    )
    node.step()
    assert (node.length("a"), node.length("b")) == (8 - 2 + 1, 5 - 1 + 1)


def test_a_due_count_applies_to_a_request_the_admitting_step_leaves_out(monkeypatch):
    """Every admit applies every due count, so a request that sits a step out can't find its table reused."""
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 1])
    node.step(kept=[1, 1])
    node.step("a")
    assert node.length("b") == 8 - 3, "b's step 1 count is due at step 3's admit, which a alone runs"


def test_a_plain_step_of_the_array_counts_toward_the_lag(monkeypatch):
    """Steps are numbered by the array's commits, verify or not, as every TP rank commits them."""
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 2])
    node.step()
    node.step()
    assert (node.length("a"), node.length("b")) == (4 + 2 - 3, 4 + 2 - 2), "step 1's counts are due at step 3"


def test_a_step_that_never_commits_holds_no_correction_counts_no_commit_and_takes_no_table(monkeypatch):
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 1])
    node.close(node.open("a", kept=[2]), commit=False)
    # the engine tears a failed step's rows down
    node.remove("a")
    assert node.h.verify.commits == 1 and node.held() == [{"b"}]
    node.step("b", kept=[2])
    assert node.length("b") == 4 + 4, "step 1's count waits for the array's second commit, not the second step begun"
    node.step("b")
    assert node.length("b") == 8 - 3 + 1, "the third verify step took the table step 1's count is read from"
    node.step("b")
    assert node.length("b") == 6 - 2 + 1


def test_a_removed_request_takes_its_counts_with_it_and_a_recycled_handle_starts_clean(monkeypatch):
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 1])
    node.step(kept=[1, 1])
    node.remove("a")
    assert node.held() == [{"b"}, {"b"}] and not any("a" in held for held in node.rope._deferred._held.values())
    node.ingest("a")
    node.step()
    node.step()
    assert (node.length("a"), node.length("b")) == (2, 8 - 3 - 3 + 2), "a new request on handle a inherited a count"


def test_a_position_read_applies_the_counts_due_and_runs_ahead_of_the_rest(monkeypatch):
    """Between steps 2 and 3 the counts of step 1 are due and step 2's are not, so a host read of a position runs
    ahead by step 2's rejected entries."""
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 1])
    node.step(kept=[1, 1])
    assert node.rope.position("a", "main") == 8 - 3
    node.step()
    assert node.length("a") == 5 + 1


def test_two_counts_of_a_request_apply_in_step_order(monkeypatch):
    """A read that raises keeps its count held, and a later step's count waits behind it."""

    class _Unreadable(_Held):
        def delta(self, rid):
            raise RuntimeError("the count table was overwritten")

    node = _Node(monkeypatch, lag=1)
    node.step("a")
    older, newer = _Unreadable(0, "a"), _Held(-1, "a")
    for correction in (older, newer):
        node.kv.defer_correct_len(correction)
    older.is_due = newer.is_due = True
    with pytest.raises(RuntimeError, match="overwritten"):
        node.open("a")
    assert node.kv._streams["a"]["main"].stored_len == 1 and node.held() == [{"a"}, {"a"}]


def test_a_correction_its_step_s_admit_should_have_applied_is_refused_at_the_next_hold(monkeypatch):
    """Each step's admit applies every move due then, so a row of the step that still holds one was planned past the
    entries its earlier verify step rejected."""
    node = _Node(monkeypatch, lag=1)
    node.step(kept=[1, 1])
    with pytest.raises(AssertionError, match=r"correction of \['a'\] before an earlier one due"):
        node.kv.defer_correct_len(_Count(-1, "a"))


def test_a_handle_commit_that_raises_counts_no_commit():
    """A step whose commit raises never committed, so it brings no older step's correction due."""
    kv = _StubKV()
    h = _handle(kv=kv)
    h.verify = RewindRun(h, kv, lag=2)
    _verify(h, [3, 2])
    step = SubmoduleStep(segments=[Segment(1, "main", SPAN), Segment(1, "main", SPAN)],
                         state={"kv": ArrayStep(verify=True)})
    step.set_ctx(_ctx(rows=(1,)))
    with pytest.raises(AssertionError, match="two rows of request 1"):
        _verify(h, [2, 3], step)
    assert h.verify.commits == 1 and not kv.corrections[0].due()


def test_a_lag_below_one_is_refused():
    with pytest.raises(ValueError, match="lag is 0"):
        RewindRun(_handle(), _StubKV(), lag=0)


# The count tables


def test_the_eager_count_tables_outlive_the_lag(monkeypatch):
    node = _Node(monkeypatch, lag=3)
    for kept in ([1, 2], [3, 4], [2, 2]):
        node.step(kept=kept)
    node.step()
    assert (node.length("a"), node.length("b")) == (12 - 3 + 1, 12 - 2 + 1), (
        "step 3 reused the table step 1's counts are read from"
    )


def test_a_lag_past_its_capture_slot_s_reuse_raises_and_never_reads_a_later_step_s_counts():
    """A captured step's table is its slot's, which every step on that slot and bucket reuses. A node that lags two
    commits needs two slots a bucket, or the read refuses the table."""
    kv = _StubKV()
    h = _handle(kv=kv)
    h.verify = RewindRun(h, kv, lag=2)
    lease = SlotLease(slot=0, bucket=BucketKey("decode", 2, 2 * SPAN))
    _verify(h, [3, 2], _step(h, ctx=_ctx(lease=lease, capture=True)))
    for _ in range(2):
        _verify(h, [], _step(h, ctx=_ctx(lease=lease)))
    first, _ = kv.corrections
    assert first.due()
    with pytest.raises(RuntimeError, match="the count table of verify step 2 was overwritten by step 3"):
        first.delta(1)


# Offloads, drops and TP followers


def test_an_offload_waits_for_its_request_s_counts_to_fall_due_and_copies_the_length_they_settle_at(monkeypatch):
    """A count not due yet waits for a step still to commit, so the request stays, as with a step in flight: applied
    early on rank 0 alone, it would set the ranks' next plans apart. Once due, the claim applies the request's counts
    under its own lock, and the position follows at its next read or admit. Its batchmate keeps its own."""
    node = _Node(monkeypatch, lag=2)
    node.kv._cpu_pool = host._HostPool(64)
    node.step(kept=[1, 4])
    node.step(kept=[2, 4])
    assert node.kv.offload("a") == 0 and node.kv.residency("a") is Residency.RESIDENT and node.kv.in_step("a")
    assert node.held() == [{"a", "b"}, {"a", "b"}], "a refused offload moved a count"
    node.step("b")
    node.kv.offload("a")
    assert node.kv.residency("a") is Residency.ON_HOST
    assert _hosted(node.kv, "a") == 8 - 3 - 2, "the host copy keeps the entries the verify steps rejected"
    assert node.rope.position("a", "main") == 3, "the position lags the pages it came back to"
    assert node.held() == [{"b"}] and node.length("b") == 8 - 0 + 1


def test_a_drop_waits_for_its_request_s_counts_to_fall_due_and_is_checked_at_the_length_they_settle_at(monkeypatch):
    """Rank 0 checks drop candidates it never drops, and nothing of that check reaches its followers."""
    node = _Node(monkeypatch, lag=2)
    node.step(kept=[1, 4])
    node.step(kept=[2, 4])
    assert "a verify step's correction not due yet" in node.kv.check_drop("a", 0)
    assert node.kv._streams["a"]["main"].stored_len == 8 and node.held() == [{"a", "b"}, {"a", "b"}]
    node.step("b")
    assert "not due yet" not in (node.kv.check_drop("a", 0) or "")
    assert node.kv._streams["a"]["main"].stored_len == 8 - 3 - 2 and node.held() == [{"b"}]


def test_an_offload_of_a_request_with_a_step_in_flight_moves_nothing(monkeypatch):
    """Its claim is refused, and its counts wait: a stream's length can't move between its step's admit and commit."""
    node = _Node(monkeypatch, lag=2)
    node.kv._cpu_pool = host._HostPool(64)
    node.step(kept=[1, 1])
    step = node.open(kept=[1, 1])
    assert node.kv.offload("a") == 0 and node.kv.residency("a") is Residency.RESIDENT
    assert node.held() == [{"a", "b"}]
    node.close(step)
    node.step()
    assert node.length("a") == 8 - 3 + 1


def test_a_verify_step_s_count_is_held_before_the_pool_commit_frees_its_stream_to_move(monkeypatch):
    """The pool's commit clears the step's in-flight mark, and from then on an offload can claim the stream, or a TP
    follower replay one. Held only after that commit, the count would miss the offload, whose host copy keeps the
    rejected entries, and then move the stream the offload emptied."""
    node = _Node(monkeypatch, lag=1)
    node.kv._cpu_pool = host._HostPool(64)
    step = node.open(kept=[1, 4])
    node.h.commit_step(step)
    assert node.kv.offload("a") == 0, "an offload before the pool's commit is refused"
    node.runner.commit(step)
    node.h.end_step(step)
    node.kv.offload("a")
    assert node.kv.residency("a") is Residency.ON_HOST and _hosted(node.kv, "a") == 1


def test_an_offload_applies_its_request_s_counts_under_the_lock_it_claims_the_stream_under(monkeypatch):
    """The scheduler thread offloads while the GPU thread commits. Counts looked at before the claim, and skipped for
    the step in flight, would miss the commit that lands between, and the claim would copy the rejected entries."""
    node = _Node(monkeypatch, lag=1)
    node.kv._cpu_pool = host._HostPool(64)
    step = node.open(kept=[1, 4])
    node.h.commit_step(step)
    claim = node.kv._claim_for_offload

    def commit_then_claim(rid):
        node.runner.commit(step)
        return claim(rid)

    monkeypatch.setattr(node.kv, "_claim_for_offload", commit_then_claim)
    node.kv.offload("a")
    node.h.end_step(step)
    assert node.kv.residency("a") is Residency.ON_HOST and _hosted(node.kv, "a") == 1


def test_the_engine_commits_a_step_s_handles_before_its_resources():
    log = []

    class _Logs(StepHandle):
        name = "kv"

        def begin_step(self, step):
            pass

        def check_step(self, step):
            pass

        def commit_step(self, step):
            log.append("handles")

        def end_step(self, step):
            pass

    step = _driven_step(_Logs(), _eager_ctx())
    _drive(step, dict, log)
    assert log == ["handles", step], "a verify step's count would reach the pool after its stream is free to move"


def test_a_tp_follower_replays_rank_0_s_offload_once_its_own_counts_fall_due_and_settles_alike(monkeypatch):
    """Each rank holds its own correction objects and its own commit clock. Rank 0 offloads a request once its counts
    are due there, and a follower may reach that move in rank 0's journal before its own commit makes them due, so the
    replay waits for it, then copies the length rank 0 copied."""
    (leader, lead), (follower, follow) = _pool_rank(monkeypatch, 0), _pool_rank(monkeypatch, 1)
    leader._cpu_pool, follower._cpu_pool = host._HostPool(64), host._HostPool(64)
    _ingest((leader, follower), "a", 2, arrival=1)
    assert _admits(leader, "a")
    assert follow.apply_resident_delta(lead.take_resident_delta(), _rebuilds_none)
    ranks = []
    for kv in (leader, follower):
        assert _pool_step(kv, "a", 2 * PAGE_SIZE).ok and _pool_step(kv, "a", 2 * SPAN).ok
        rope = RopeManager(PositionConfig(kv_cache="kv"), torch.device("cpu"))
        rope.ingest_request("a")
        rope.correct_len("a", "main", 2 * PAGE_SIZE + 2 * SPAN)
        corrections = (_Held(-2, "a"), _Held(-1, "a"))
        for correction in corrections:
            kv.defer_correct_len(correction)
            rope.defer_correct_len(correction)
        ranks.append((rope, corrections))
    assert lead.offload_request(NODE, "a") == 0 and leader.residency("a") is Residency.RESIDENT
    for correction in ranks[0][1]:
        correction.is_due = True
    lead.offload_request(NODE, "a")
    delta = lead.take_resident_delta()
    assert not follow.apply_resident_delta(delta, _rebuilds_none), "the follower moved a request it hadn't settled"
    assert follower.residency("a") is Residency.RESIDENT
    for correction in ranks[1][1]:
        correction.is_due = True
    assert follow.apply_resident_delta(delta, _rebuilds_none)
    assert follower.residency("a") is Residency.ON_HOST
    settled = 2 * PAGE_SIZE + 2 * SPAN - 3
    assert _hosted(follower) == _hosted(leader) == settled, "the ranks' host copies would hold different lengths"
    assert [rope.position("a", "main") for rope, _ in ranks] == [settled, settled]
