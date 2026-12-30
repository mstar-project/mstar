"""Votes the ranks of a node take where they all arrive (``CommGroup.agree``), so that what one of them can't run none
runs, and what fails on one fails on all.

A rank answers from its own GPU, memory and packages, and what it then runs decides which votes, captures and
collectives it makes. One that fell back or raised alone would leave the others waiting for it."""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NoReturn

import torch

if TYPE_CHECKING:
    from mstar.distributed.communication import CommGroup, JointGroups

logger = logging.getLogger(__name__)


class PeerRaisedError(RuntimeError):
    """Another rank of the group raised, as this one read in a vote (`agreed`)."""


class GpuFaultError(RuntimeError):
    """A launch broke this rank's GPU, where every later call fails too, so nothing it could fall back to runs there."""


def _already_voted(exc: BaseException, group: CommGroup | JointGroups) -> bool:
    return any(g is group for g in getattr(exc, "_voted_groups", ()))


def _mark_voted(exc: BaseException, group: CommGroup | JointGroups) -> None:
    voted = getattr(exc, "_voted_groups", None)
    if voted is None:
        voted = []
        exc._voted_groups = voted  # type: ignore[attr-defined]
    if not any(g is group for g in voted):
        voted.append(group)


def vote_fault(group: CommGroup | JointGroups | None, exc: BaseException) -> NoReturn:
    """Broadcast a failure vote (-1) on ``group`` once for ``exc`` and raise ``exc``.

    Marks ``exc`` so an enclosing ``raises_together(group)`` does not cast a second failure vote, making
    collective entry points safe both standalone and inside ``raises_together(group)``."""
    if group is not None and not _already_voted(exc, group):
        group.agree([-1])
        _mark_voted(exc, group)
    raise exc


def agreed(group: CommGroup | JointGroups | None, yes: bool) -> bool:
    """Whether every rank of ``group`` says ``yes``. A -1 is from a rank that raised (`raises_together` or
    `vote_fault`), which casts it in whichever vote its peers reach next, and they raise there too."""
    least = int(yes) if group is None else group.agree([int(yes)])[0]
    if least < 0:
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    return bool(least)


def agreed_all(group: CommGroup | JointGroups | None, votes: Sequence[bool]) -> list[bool]:
    """Elementwise ``agreed`` over a sequence of booleans, safe inside ``raises_together(group)``.

    Starts with a single-element health vote so any peer that raised earlier (casting ``[-1]``) surfaces as
    `PeerRaisedError` before the multi-element collective runs, avoiding vector-length mismatches."""
    agreed(group, True)
    if not votes:
        return []
    if group is None:
        return [bool(v) for v in votes]
    least = group.agree([int(bool(v)) for v in votes])
    if min(least) < 0:
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    return [bool(v) for v in least]


@contextmanager
def raises_together(group: CommGroup | JointGroups | None):
    """Around what every rank of ``group`` does at the same point: where it raises on one rank, it raises on all, in the
    next vote of the body (`agreed`) or in the one it ends on. So none goes on to a collective that rank won't reach,
    and all have entered as many votes. Not to be nested: a rank that raises casts one vote."""
    try:
        yield
    except PeerRaisedError:
        raise  # out of the same vote as every other rank
    except Exception as exc:
        if group is not None and not _already_voted(exc, group):
            group.agree([-1])
            _mark_voted(exc, group)
        raise
    agreed(group, True)


def node_refusal(group: CommGroup | JointGroups | None, refusal: Callable[[], str | None]) -> str | None:
    """Why ``group`` can't run something, or None where every rank of it can: ``refusal``'s answer, or that another rank
    has one. A rank whose answer raises can't, except for `GpuFaultError`, `torch.AcceleratorError`, or
    `torch.OutOfMemoryError`: those cast a -1 vote on ``group`` immediately via `vote_fault` so healthy peers raise
    `PeerRaisedError` instead of blocking, both standalone and inside `raises_together(group)`."""
    fault: BaseException | None = None
    try:
        reason = refusal()
    except PeerRaisedError:
        raise
    except torch.OutOfMemoryError as exc:
        fault = exc
    except GpuFaultError as exc:
        fault = exc
    except torch.AcceleratorError as exc:
        fault = GpuFaultError(f"GPU failed during capability check: {exc}")
        fault.__cause__ = exc
    except Exception as exc:
        logger.warning("a check of what this rank runs raised, so its node does without", exc_info=True)
        reason = f"{type(exc).__name__}: {str(exc)[:200]}"
    if fault is not None:
        vote_fault(group, fault)
    return None if agreed(group, reason is None) else reason or "another rank of the node can't run it"
