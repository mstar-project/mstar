"""Votes the ranks of a node take where they all arrive (``CommGroup.agree``), so that what one of them can't run none
runs, and what fails on one fails on all.

A rank answers from its own GPU, memory and packages, and what it then runs decides which votes, captures and
collectives it makes. One that fell back or raised alone would leave the others waiting for it."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NoReturn

import torch

if TYPE_CHECKING:
    from mstar.distributed.communication import CommGroup, JointGroups

logger = logging.getLogger(__name__)
# Per-thread counter of -1 failure votes cast or received per rank-set key, so `raises_together` scopes
# deduplication to its own entry..exit region rather than an exception's `__context__` chain across retries.
_FAIL_COUNTS = threading.local()


class PeerRaisedError(RuntimeError):
    """Another rank of the group raised, as this one read in a vote (`agreed`)."""


class GpuFaultError(RuntimeError):
    """A launch broke this rank's GPU, where every later call fails too, so nothing it could fall back to runs there."""


def _group_key(group: CommGroup | JointGroups) -> object:
    """Identity of the underlying collective rank set, so wrapper aliases (``joint``, ``joint.instance``,
    single-axis ``joint.tp_group``) deduplicate together while distinct subgroups (e.g. TP inside TPxCFG) stay
    separate."""
    base = getattr(group, "instance", group)
    members = getattr(base, "group_members", None)
    return tuple(members) if members is not None else id(base)


def _fail_count(key: object) -> int:
    counts = getattr(_FAIL_COUNTS, "by_key", None)
    return 0 if counts is None else counts.get(key, 0)


def _bump_fail_count(key: object) -> None:
    counts = getattr(_FAIL_COUNTS, "by_key", None)
    if counts is None:
        counts = _FAIL_COUNTS.by_key = {}
    counts[key] = counts.get(key, 0) + 1


def vote_fault(group: CommGroup | JointGroups | None, exc: BaseException) -> NoReturn:
    """Broadcast a failure vote (-1) on ``group`` for ``exc`` and raise ``exc``.

    Bumps the per-thread rank-set failure counter so an enclosing ``raises_together`` over the same collective does
    not cast a second vote even if ``exc`` is wrapped. Does not mutate ``exc``, so retrying with the same exception
    instance still casts a fresh vote."""
    if group is not None:
        key = _group_key(group)
        logger.error("broadcasting failure vote on rank group %s", key, exc_info=exc)
        group.agree([-1])
        _bump_fail_count(key)
    raise exc


def agreed(group: CommGroup | JointGroups | None, yes: bool) -> bool:
    """Whether every rank of ``group`` says ``yes``. A -1 is from a rank that raised (`raises_together` or
    `vote_fault`), which casts it in whichever vote its peers reach next, and they raise there too."""
    least = int(yes) if group is None else group.agree([int(yes)])[0]
    if least < 0:
        if group is not None:
            _bump_fail_count(_group_key(group))
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    return bool(least)


def agreed_all(group: CommGroup | JointGroups | None, votes: Sequence[bool]) -> list[bool]:
    """Elementwise ``agreed`` over a sequence of booleans, safe inside ``raises_together(group)``.

    Converts ``votes`` first, runs a single-element health vote so any peer that raised earlier (casting ``[-1]``)
    surfaces as `PeerRaisedError`, then agrees on vector length via ``[n, -n]`` before the ``n``-element collective so
    unequal lengths (including empty vs non-empty) never mismatch all-reduce sizes."""
    ints = [int(bool(v)) for v in votes]
    agreed(group, True)
    n = len(ints)
    if group is None:
        return [bool(v) for v in ints]
    min_n, min_neg_n = group.agree([n, -n])
    if min_n < 0:
        _bump_fail_count(_group_key(group))
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    max_n = -min_neg_n
    if min_n != max_n:
        raise ValueError(f"agreed_all vector length mismatch across ranks: min={min_n}, max={max_n}")
    if n == 0:
        return []
    least = group.agree(ints)
    if min(least) < 0:
        _bump_fail_count(_group_key(group))
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    return [bool(v) for v in least]


@contextmanager
def raises_together(group: CommGroup | JointGroups | None):
    """Around what every rank of ``group`` does at the same point: where it raises on one rank, it raises on all, in the
    next vote of the body (`agreed`) or in the one it ends on. So none goes on to a collective that rank won't reach,
    and all have entered as many votes. Not to be nested over the same group: a rank that raises casts one vote per
    distinct rank set. A failed vote ends the region (put retries outside ``raises_together``, never continue past a
    caught peer failure inside it)."""
    key = None if group is None else _group_key(group)
    start = 0 if key is None else _fail_count(key)
    try:
        yield
    except Exception as exc:
        if group is not None and key is not None and _fail_count(key) == start:
            logger.error("broadcasting failure vote on rank group %s", key, exc_info=exc)
            group.agree([-1])
            _bump_fail_count(key)
        raise
    if group is not None and key is not None and _fail_count(key) != start:
        raise PeerRaisedError("another rank of the node raised, and its log says why")
    agreed(group, True)


def node_refusal(group: CommGroup | JointGroups | None, refusal: Callable[[], str | None]) -> str | None:
    """Why ``group`` can't run something, or None where every rank of it can: ``refusal``'s answer, or that another rank
    has one. A rank whose answer raises can't, except for `GpuFaultError`, `torch.AcceleratorError`, or
    `torch.OutOfMemoryError`: those cast a -1 vote on ``group`` immediately via `vote_fault` so healthy peers raise
    `PeerRaisedError` instead of blocking, both standalone and inside `raises_together(group)`."""
    key = None if group is None else _group_key(group)
    start = 0 if key is None else _fail_count(key)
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
        if group is not None and key is not None and _fail_count(key) == start:
            vote_fault(group, fault)
        raise fault
    return None if agreed(group, reason is None) else reason or "another rank of the node can't run it"
