"""Every rank of an instance starts serving with the same free slots in its recurrent pool, and
keeps the same ones back for the requests rank 0 admits: each rank hands slots out from its own
pool, so a divergence here is one in every later verdict. The vote is a stub.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.runner import StepRunner


class _Joint:
    """A joint group whose agree reduces what each rank of the instance holds."""

    def __init__(self, free: list[int]):
        self.free = free
        self.world_size = len(free)
        self.tp_group, self.sp_group = SimpleNamespace(world_size=len(free)), SimpleNamespace(world_size=1)

    def agree(self, values: list[int]) -> list[int]:
        assert len(values) == 2
        return [min(self.free), -max(self.free)]


def build_pool(comm_group) -> RecurrentStatePool:
    spec = RecurrentStateSpec(
        "state", {"llm"},
        RecurrentStateConfig(
            num_layers=1,
            blocks={"state": RecurrentBlockConfig(shape=(4, 2), dtype=torch.float32, shard_dims=(0,))},
            max_slots=5,
        ),
    )
    info = EngineResourceInfo(device=torch.device("cpu"), joint_comm_group=comm_group)
    return RecurrentStatePool.build(spec, info)


@pytest.mark.parametrize("group, diverged", [
    (None, False),
    (_Joint([4]), False),
    (_Joint([4, 4, 4, 4]), False),
    (_Joint([4, 4, 4, 3]), True),
], ids=["no-group", "one-rank", "matching", "diverged"])
def test_post_warmup_validate(group, diverged):
    pool = build_pool(group)
    if not diverged:
        pool.post_warmup_validate()
        return
    with pytest.raises(RuntimeError, match="asymmetric free slots"):
        pool.post_warmup_validate()


def test_a_request_past_the_slots_waits_on_rank_0_and_every_rank_keeps_the_same_slots_back():
    """No rank asked above one rank, so a request past the slots ran, and its step failed on every rank."""
    leader, follower = build_pool(_Joint([4, 4])), build_pool(_Joint([4, 4]))
    leader.journal = lambda kind, rid, count: follower.replay(kind, rid, count, [])
    decides = StepRunner({"state": leader}, {"llm": ["state"]})
    follows = StepRunner({"state": follower}, {"llm": ["state"]}, follows=("llm",))
    slots = leader.num_free_slots

    waits = [decides.admit_request(f"r{i}", "llm", "decode") for i in range(slots + 1)]

    assert waits[:slots] == [None] * slots and waits[slots].queued, "rank 0 admitted a request with no slot for it"
    assert follows.admit_request(f"r{slots}", "llm", "decode") is None, "a follower held back a row rank 0 may run"
    assert follower._reserved == leader._reserved and follower._kept == leader._kept == slots


def test_a_follower_gives_an_admitted_request_its_slot_while_it_is_behind_on_teardowns():
    """Rank 0 removes two requests and admits two more in their slots. The follower has removed only one of them when
    the first new request takes its slot, and it refused the request, since it kept more slots than it had free."""
    leader, follower = build_pool(_Joint([4, 4])), build_pool(_Joint([4, 4]))
    leader.journal = lambda kind, rid, count: follower.replay(kind, rid, count, [])
    decides = StepRunner({"state": leader}, {"llm": ["state"]})
    old = [f"r{i}" for i in range(leader.num_free_slots)]
    for rid in old:
        assert decides.admit_request(rid, "llm", "decode") is None
        assert leader._alloc(rid, "main") and follower._alloc(rid, "main")

    for rid in old[:2]:
        leader.remove_request(rid)
    assert decides.admit_request("n0", "llm", "decode") is None and decides.admit_request("n1", "llm", "decode") is None
    follower.remove_request(old[0])

    assert follower._alloc("late", "main") is None, "a request took the slot kept for another"
    assert follower._alloc("n0", "main") is not None, "the follower refused a request rank 0 runs"
    follower.remove_request(old[1])
    assert follower._alloc("n1", "main") is not None
