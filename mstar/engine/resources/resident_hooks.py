"""What a resource overrides to take part in resident planning (`resident.py`)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    # `resident.py` imports `Resource`, which inherits from here
    from mstar.engine.resources.resident import (
        CapturedResidentStep,
        ResidentPlan,
        ResidentPlanner,
        ResidentWrites,
    )


# `max_repeats` for a resource that has no limit of its own
ANY_REPEATS = 1 << 30


class ResidentHooks:
    """A captured decode step reads per-request state off tables on the device;
    each owner of that state keeps its own table. A resource overrides these
    only once it has one."""

    def max_repeats(self, step, ctx) -> int:
        """How many times this step may replay with no host work between
        replays, for a resource the step declares. One means it needs the host
        each time, which is what a resource says until it knows better:
        whatever it stages per step would go stale. Asked per step, and once at
        load, on a walk's template step, to refuse a walk that could never repeat."""
        return 1

    def resident_refusal(self) -> str | None:
        """Why a node holding this resource can't run on resident tables, or None if it can."""
        return f"{type(self).__name__} keeps no resident table"

    def resident_span(self) -> int:
        """The most entries a row of a resident step may append to this resource's stream: a verify step's block,
        for one that reads it on a kernel taking whole blocks, else 1."""
        return 1

    def resident_held(self) -> Mapping[int, frozenset[str]]:
        """The requests and stream labels with unapplied verify corrections, for the planner's length checks
        (`ResidentWrites.held`). Only a resident replay needs its slot preserved until the correction applies
        (`ResidentPlanner._displace`)."""
        return MappingProxyType({})

    def bind_resident(self, planner: ResidentPlanner, key: str) -> None:
        """Declare this resource's tables on the node's planner, once, at load.
        ``key`` is its resource key, under which each step and capture name its
        stream (`ResidentWrites.streams`, `CapturedResidentStep.streams`)."""
        return

    def resident_rows(
        self, rids: Sequence[int], slots: np.ndarray, rows: np.ndarray, writes: ResidentWrites,
    ) -> None:
        """Set this resource's narrow cells of the rows of ``rids`` (at ``slots``) from the host's state: something
        may have changed them other than the rows' resident steps, or they are new to their slots. ``rows`` holds the
        planner's narrow cells of each as the device has them, a row of the array a request, and the planner writes
        the ones that differ (`ResidentPlanner._sync`). The owner of a wide table brings that table's columns up
        itself, from what it keeps of them."""
        return

    def resident_vacate(self, slot: int) -> None:
        """``slot`` now stands for another request: forget what this resource keeps of its old tenant's row beyond
        the planner's narrow cells, whose values the planner compares as they are."""
        return

    def resident_stage(self, plan: ResidentPlan) -> None:
        """Queue this step's per-row changes on ``plan.writes``. Host work only:
        this can run beside a live graph."""
        return

    def resident_gather(self, step: CapturedResidentStep) -> None:
        """Record, inside the capture, the reads that fill what the step's forward
        addresses. Runs at warmup and capture only; a replay repeats the kernels.
        An attention sets `CapturedResidentStep.reads_tables` or ``host_planned``,
        for whether its kernel reads its pages off the tables or a host plan."""
        return

    def resident_commit(self, step: CapturedResidentStep) -> None:
        """Record, inside the capture and after the forward, the step's table updates."""
        return

    def resident_abandon(self, step: CapturedResidentStep) -> None:
        """The forward after this step's `resident_gather` raised, so no `resident_commit` comes: let go of what the
        gather kept for it (`ResidentPlanner.recording`)."""
        return

    def resident_advance(self, plan: ResidentPlan) -> None:
        """Advance the host's copy of the table by the rule ``resident_commit`` recorded."""
        return
