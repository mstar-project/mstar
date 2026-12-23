"""Planning the recurrent pool and the delta-net backend a step ahead.

These two were the only resources of Qwen3.5's six that planned inline, so
their work — a host loop, two pinned allocations and two H2D copies per label —
landed on the critical path between the GPU thread taking a batch and reaching
the forward launch.

What has to hold for staging to be safe: a promoted plan must be the plan the
step would have made, and an *abandoned* one must leave no trace. Pre-forks are
the sharp edge on both counts. Their copy writes the state blocks, which the
in-flight step's kernels are still writing, so staging must not do it on the
plan stream — but the addressing it stages has to come out as though it had.

CPU-only: nothing calls a kernel, so no device is needed.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.linear_attn.config import (
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
)
from mstar.engine.resources.linear_attn.gdn import GDNManager
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.step import Segment, StepContext

POOL, BACKEND = "gdn_state", "linear_attn"
NUM_LAYERS, NUM_K_HEADS, NUM_V_HEADS, HEAD_DIM = 2, 2, 4, 16
# conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
CONV_DIM = 2 * NUM_K_HEADS * HEAD_DIM + NUM_V_HEADS * HEAD_DIM


def pool_spec() -> RecurrentStateSpec:
    return RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=NUM_LAYERS,
            blocks={
                "state": RecurrentBlockConfig(
                    shape=(NUM_V_HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32,
                ),
                "conv": RecurrentBlockConfig(
                    shape=(CONV_DIM, 3), dtype=torch.float32,
                ),
            },
            max_slots=16,
            labels=("main", "draft"),
        ),
    )


def build_pool() -> RecurrentStatePool:
    return RecurrentStatePool.build(
        pool_spec(), EngineResourceInfo(device=torch.device("cpu")),
    )


def build_backend() -> GDNManager:
    return GDNManager.build(
        LinearAttnSpec(
            BACKEND, {"llm"},
            LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN),
        ),
        EngineResourceInfo(
            device=torch.device("cpu"), dependencies={POOL: pool_spec()},
        ),
    )


def ctx(rids: list[str], *, is_preplan: bool = False) -> StepContext:
    return StepContext(
        request_ids=rids, graph_walk="decode", slot=0, capture=False,
        is_preplan=is_preplan,
    )


def decode_step(rids: list[str], **kwargs) -> RecurrentStep:
    return RecurrentStep(
        segments=tuple(Segment(rid, "main", 1) for rid in rids), **kwargs
    )


def test_promoted_plan_is_the_staged_one():
    pool = build_pool()
    rids = ["a", "b", "c"]
    step = decode_step(rids)
    pool.admit(step, ctx(rids))

    staged = pool.plan(step, ctx(rids, is_preplan=True))
    staged_indices = staged["main"].slot_indices.clone()

    promoted = pool.plan(step, ctx(rids))
    assert promoted is staged, "promotion should hand back the staged object"
    torch.testing.assert_close(promoted["main"].slot_indices, staged_indices)
    # and the stage is spent, so the next step plans for itself
    assert not pool._preplanned


def test_staging_matches_planning_inline():
    """Same step, staged vs not, must address identically."""
    rids = ["a", "b"]
    inline = build_pool()
    staged = build_pool()
    for pool in (inline, staged):
        pool.admit(decode_step(rids), ctx(rids))

    got_inline = inline.plan(decode_step(rids), ctx(rids))
    staged.plan(decode_step(rids), ctx(rids, is_preplan=True))
    got_staged = staged.plan(decode_step(rids), ctx(rids))

    torch.testing.assert_close(
        got_staged["main"].slot_indices, got_inline["main"].slot_indices,
    )
    torch.testing.assert_close(
        got_staged["main"].has_state, got_inline["main"].has_state,
    )


def forking_step(rids: list[str], *, address_target: bool = False) -> RecurrentStep:
    """A pre-fork of ``main`` onto ``draft``.

    With ``address_target``, the step also runs on ``draft`` — Bagel's shape
    for ``cfg_text``, and the case where the fork changes what the step's own
    addressing says.
    """
    labels = ("main", "draft") if address_target else ("main",)
    return RecurrentStep(
        segments=tuple(
            Segment(rid, label, 1) for rid in rids for label in labels
        ),
        pre_forks=(("main", "draft"),),
    )


def test_staging_leaves_the_fork_alone():
    """The copy writes blocks the in-flight step is still writing, so staging
    must not issue it on the plan stream — nor flip the flags that say it
    happened. An abandoned stage then has nothing to rewind."""
    pool = build_pool()
    rids = ["a"]
    step = forking_step(rids)
    pool.admit(step, ctx(rids))

    # give "main" state to fork from, so the fork would change the target
    pool._slots["a"]["main"].has_state = True
    pool._blocks["state"][:, pool._slots["a"]["main"].index].fill_(1.0)
    before = pool._slots["a"]["draft"]
    was = (before.has_state, before.generation)

    pool.plan(step, ctx(rids, is_preplan=True))
    after = pool._slots["a"]["draft"]
    assert (after.has_state, after.generation) == was, "staging applied the fork"
    assert not pool._blocks["state"][:, after.index].any(), "staging copied state"

    pool.clear_preplan()
    assert (after.has_state, after.generation) == was
    assert not pool._preplanned


def test_promotion_applies_the_fork_once():
    """Deferred, not dropped: the copy lands when the real step plans."""
    pool = build_pool()
    rids = ["a"]
    step = forking_step(rids)
    pool.admit(step, ctx(rids))
    pool._slots["a"]["main"].has_state = True
    pool._blocks["state"][:, pool._slots["a"]["main"].index].fill_(1.0)
    generation = pool._slots["a"]["draft"].generation

    pool.plan(step, ctx(rids, is_preplan=True))
    pool.plan(step, ctx(rids))

    draft = pool._slots["a"]["draft"]
    assert draft.has_state is True
    assert draft.generation == generation + 1, "the fork should apply exactly once"
    assert (pool._blocks["state"][:, draft.index] == 1.0).all()


def test_staged_addressing_accounts_for_the_pending_fork():
    """A fork target inherits its source's ``has_state``, and the step may run
    on that target in the same step. Staging defers the copy but must still
    address the row the way the inline plan does, or the backend zeroes a state
    the fork is about to fill."""
    rids = ["a"]
    inline, staged = build_pool(), build_pool()
    for pool in (inline, staged):
        step = forking_step(rids, address_target=True)
        pool.admit(step, ctx(rids))
        pool._slots["a"]["main"].has_state = True

    got_inline = inline.plan(forking_step(rids, address_target=True), ctx(rids))
    step = forking_step(rids, address_target=True)
    got_staged = staged.plan(step, ctx(rids, is_preplan=True))

    assert bool(got_inline["draft"].has_state[0]), (
        "the inline plan must see the fork it just applied"
    )
    torch.testing.assert_close(
        got_staged["draft"].has_state, got_inline["draft"].has_state,
    )
    torch.testing.assert_close(
        got_staged["draft"].slot_indices, got_inline["draft"].slot_indices,
    )
    # and promotion keeps it that way
    promoted = staged.plan(step, ctx(rids))
    torch.testing.assert_close(
        promoted["draft"].has_state, got_inline["draft"].has_state,
    )


def test_staging_twice_is_refused():
    pool = build_pool()
    rids = ["a"]
    pool.admit(decode_step(rids), ctx(rids))
    pool.plan(decode_step(rids), ctx(rids, is_preplan=True))
    with pytest.raises(AssertionError, match="already pending"):
        pool.plan(decode_step(rids), ctx(rids, is_preplan=True))


def test_runner_accepts_the_pair():
    """``StepRunner`` refuses a resource that pre-plans while a dependency
    does not — the backend reads the pool's output, so opting one in without
    the other would stage against a plan that had not been made."""
    from mstar.engine.resources.runner import StepRunner

    runner = StepRunner({POOL: build_pool(), BACKEND: build_backend()})
    assert set(runner._preplan_order) == {POOL, BACKEND}
    assert runner._preplan_order.index(POOL) < runner._preplan_order.index(BACKEND)


def test_backend_promotes_against_the_pools_addressing():
    """The backend reads the pool's output off ``ctx.plan_results``, so the
    two must stage and promote together — hence ``_check_preplan_deps``."""
    pool, backend = build_pool(), build_backend()
    rids = ["a", "b"]
    step = decode_step(rids)

    # the backend's own step, over the pool's segments
    lin = LinearAttnStep(segments=step.segments)

    pre = ctx(rids, is_preplan=True)
    pool.admit(step, pre)
    pre.plan_results[POOL] = pool.plan(step, pre)
    staged = backend.plan(lin, pre)

    live = ctx(rids)
    live.plan_results[POOL] = pool.plan(step, live)
    assert backend.plan(lin, live) is staged
    assert not backend._preplanned


def test_state_dtype_override():
    """Precision of the recurrent state is a deployment call.

    bf16 halves the bandwidth on a tensor read and written every step and is
    what reaches FlashInfer's fused decode kernel, but it accumulates over a
    whole generation — so the model's default has to be overridable per
    deployment without touching block *shapes*, which are not negotiable.
    """
    spec = pool_spec()
    before = spec.config.blocks["state"]

    spec.apply_yaml_overrides(max_slots=97)
    assert spec.config.blocks["state"] is before, "max_slots must not touch dtype"
    assert spec.config.max_slots == 97

    spec.apply_yaml_overrides(state_dtype="float32")
    after = spec.config.blocks["state"]
    assert after.dtype is torch.float32
    # shape and sharding survive the swap, and the conv block is untouched
    assert after.shape == before.shape and after.shard_dims == before.shard_dims
    assert spec.config.blocks["conv"].dtype is before.dtype

    for bad in ("float33", "nn", "Tensor"):
        with pytest.raises(ValueError, match="not a torch dtype"):
            pool_spec().apply_yaml_overrides(state_dtype=bad)


def test_a_step_forks_only_the_rows_it_names():
    """As ``KVStep.fork_rids``: a chunked prompt forks on its first chunk only,
    so a step holding it beside a prompt past its first chunk forks just it."""
    pool = build_pool()
    rids = ["a", "b"]
    step = replace(forking_step(rids), fork_rids=frozenset({"a"}))
    pool.admit(step, ctx(rids))
    for rid in rids:
        pool._slots[rid]["main"].has_state = True

    pool.plan(step, ctx(rids))

    assert pool._slots["a"]["draft"].has_state is True
    assert "draft" not in pool._slots["b"], "b reserved or got a fork it was not named for"


def test_reused_addressing_matches_a_fresh_build():
    """A step addressed like the last one reuses that addressing; every change
    to a slot or its state in between must make it rebuild."""
    pool = build_pool()

    def check(rids, step=None):
        step = step or decode_step(rids)
        got = pool.plan(step, ctx(rids))["main"]
        indices, has = list(got.host_slot_indices), list(got.host_has_state)
        pool._addressing_memo.clear()
        fresh = pool.plan(step, ctx(rids))["main"]
        assert (indices, has) == (fresh.host_slot_indices, fresh.host_has_state)
        return indices, has

    for rid in "abc":
        pool.ingest_request(rid)
    rids = ["a", "b", "c"]
    pool.admit(decode_step(rids), ctx(rids))
    check(rids)
    assert check(rids)[1] == [False, False, False]
    pool.commit(decode_step(rids), ctx(rids))  # state now held
    assert check(rids)[1] == [True, True, True]
    pool.reset_request("b")  # keeps the slot, drops the state
    assert check(rids)[1] == [True, False, True]
    first = check(rids)[0]
    pool.remove_request("a")  # slot freed
    pool.ingest_request("d")
    rids = ["d", "b", "c"]
    pool.admit(decode_step(rids), ctx(rids))  # d takes a slot
    indices, _ = check(rids)
    assert indices[1:] == first[1:]
    # a zero-span row addresses the sink
    zero = RecurrentStep(segments=(Segment("d", "main", 0), Segment("b", "main", 1), Segment("c", "main", 1)))
    assert check(rids, zero)[0][0] == pool.pad_index


def test_a_step_addressed_like_the_last_stages_nothing():
    """An eager decode step addressed like the last one finds the buffers as that step's staging left them, so it
    takes that addressing whole: no host arrays, no copies. A slot's state changing stages again."""
    pool = build_pool()
    pool.ingest_request("a")
    rids = ["a"]
    pool.admit(decode_step(rids), ctx(rids))
    first = pool.plan(decode_step(rids), ctx(rids))["main"]

    assert pool.plan(decode_step(rids), ctx(rids))["main"] is first, "a steady step staged its addressing again"

    pool.commit(decode_step(rids), ctx(rids))  # state now held
    after = pool.plan(decode_step(rids), ctx(rids))["main"]
    assert after is not first and after.host_has_state == [True], "the staged addressing outlived the slot's state"
    assert after.has_state[:1].tolist() == [True], "the buffer kept the earlier step's has_state"


def test_a_step_stages_again_after_another_steps_staging():
    """The buffers are one per label, so a step with other rows in between leaves them holding its own addressing."""
    pool = build_pool()
    for rid in "ab":
        pool.ingest_request(rid)
    pool.admit(decode_step(["a", "b"]), ctx(["a", "b"]))
    slots = {rid: pool._slots[rid]["main"].index for rid in "ab"}

    pool.plan(decode_step(["a"]), ctx(["a"]))
    pool.plan(decode_step(["b"]), ctx(["b"]))
    again = pool.plan(decode_step(["a"]), ctx(["a"]))["main"]

    assert again.slot_indices[:1].tolist() == [slots["a"]], "a's step read the buffer b's step staged"


def test_a_reused_addressing_keeps_no_captures_scatter_index():
    """`scatter_` keeps its int64 index on the addressing, and a capture has to record its own cast of it, which
    a replay then recomputes from that replay's plan."""
    pool = build_pool()
    pool.ingest_request("a")
    rids = ["a"]
    pool.admit(decode_step(rids), ctx(rids))
    first = pool.plan(decode_step(rids), ctx(rids))["main"]
    first.scatter_index[True] = first.slot_indices[:1].long()

    again = pool.plan(decode_step(rids), ctx(rids))["main"]

    assert again is first and True not in again.scatter_index, "a later capture would bake in this index"
