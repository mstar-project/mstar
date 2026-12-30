"""Votes the ranks of a node take where they all arrive (``CommGroup.agree``), so that what one of them can't run none
runs, and what fails on one fails on all.

A rank answers from its own GPU, memory and packages, and what it then runs decides which votes, captures and
collectives it makes. One that fell back or raised alone would leave the others waiting for it."""
from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mstar.distributed.communication import CommGroup, JointGroups

logger = logging.getLogger(__name__)


class PeerRaisedError(RuntimeError):
    """Another rank of the group raised, as this one read in a vote (`agreed`)."""


class GpuFaultError(RuntimeError):
    """A launch broke this rank's GPU, where every later call fails too, so nothing it could fall back to runs there."""


def agreed(group: CommGroup | JointGroups | None, yes: bool) -> bool:
    """Whether every rank of ``group`` says ``yes``. A -1 is from a rank that raised (`raises_together`), which casts it
    in whichever vote its peers reach next, and they raise there too."""
    least = int(yes) if group is None else group.agree([int(yes)])[0]
    if least < 0:
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    return bool(least)


@contextmanager
def raises_together(group: CommGroup | JointGroups | None):
    """Around what every rank of ``group`` does at the same point: where it raises on one rank, it raises on all, in the
    next vote of the body (`agreed`) or in the one it ends on. So none goes on to a collective that rank won't reach,
    and all have entered as many votes. Not to be nested: a rank that raises casts one vote."""
    try:
        yield
    except PeerRaisedError:
        raise  # out of the same vote as every other rank
    except Exception:
        if group is not None:
            group.agree([-1])
        raise
    agreed(group, True)


def node_refusal(group: CommGroup | JointGroups | None, refusal: Callable[[], str | None]) -> str | None:
    """Why ``group`` can't run something, or None where every rank of it can: ``refusal``'s answer, or that another rank
    has one. A rank whose answer raises can't, but for a `GpuFaultError` or `torch.AcceleratorError`: that one leaves
    here before the vote. The `raises_together` around the caller then casts it, so it ends every rank."""
    try:
        reason = refusal()
    except GpuFaultError:
        raise
    except torch.AcceleratorError as exc:
        raise GpuFaultError(f"GPU failed during capability check: {exc}") from exc
    except Exception as exc:
        logger.warning("a check of what this rank runs raised, so its node does without", exc_info=True)
        reason = f"{type(exc).__name__}: {str(exc)[:200]}"
    return None if agreed(group, reason is None) else reason or "another rank of the node can't run it"
