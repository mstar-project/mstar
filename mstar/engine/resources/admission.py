"""Admission across the resources of one runner, see `Resource.ask`."""

from __future__ import annotations

import bisect
import itertools
import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

from mstar.engine.resources.base import MoveKind, PublishedInfo, Resource
from mstar.engine.resources.step import FULL_ADMIT_QUEUED, FullAdmitOutcome

logger = logging.getLogger(__name__)


class Held(NamedTuple):
    """The resource that refused a waiting request, the mark it returned, and whether the request was passing the first
    one in its queue there. The request isn't tried again until that mark has grown."""
    key: str
    mark: object
    passing: bool = False


@dataclass(slots=True)
class _Waiting:
    """A waiting request: the node and walk that asked each resource it waits for, and every node
    whose readiness check waits on it, with that check's walk and what the request had published for
    that node then. ``held`` is why it waits, or None until it has been tried."""
    asked: dict[str, tuple[str, str]] = field(default_factory=dict)
    nodes: dict[str, str] = field(default_factory=dict)
    published: dict[str, Mapping[str, PublishedInfo] | None] = field(default_factory=dict)
    held: Held | None = None


class Refusal(NamedTuple):
    """A waiting request that didn't fit, the resource that refused it, the node it asked that resource for, and the
    mark that resource returned."""
    rid: str
    key: str
    node_name: str
    mark: object


class Admission:
    """The queues of the resources that ask, and the nodes each request was admitted on.

    A waiting request is admitted once it is first in every queue it is in and each resource it asked reserves for
    it, all or nothing. It may also pass the first request of a queue whose resource overrides
    `Resource.reserve_past`, while that request can't start (`_pass`). A request that asks again (`readmit`) waits
    in no queue, and `admit_waiting` tries it, oldest first, whenever what it didn't fit has grown. It holds up no
    newer request unless it is the oldest request that has asked a resource it waits for, when that resource's queue
    admits no one, so newer prompts can't keep passing it.

    Rank 0 of a TP node admits for every rank of it. The other ranks ask nothing there, and their resources replay
    what rank 0 journaled once a request had everything it asked for.
    """

    def __init__(self, resources: Mapping[str, Resource], ask_order: Collection[str]) -> None:
        self._resources = resources
        # `_arrival` orders the requests: by the conductor's arrival number, then, for a request without
        # one, in the order it first asked. `_numbered` lists the requests with a number, in that order.
        # `_waiting` holds what each waiting request asked, and what refused it.
        # `_queues` holds, per resource, the requests waiting for it in arrival order.
        # `_askers` holds, per resource, every request that has asked it, waiting or admitted, in arrival order.
        # `_returns` holds the waiting requests that ask again, which are in no queue.
        # `_untried` is set when a queue has a new first request that `admit_waiting` hasn't tried.
        # `_admitted` holds the nodes each request was admitted on, with the walk each was admitted for.
        # `_started` holds, for a request admitted during one node's check, the other nodes waiting on
        # it, which `admit_waiting` reports so their parked checks resume.
        # `_passes` holds the resources that override `Resource.reserve_past`, whose queues a request may pass.
        # `_refused` maps each `Held` that is ``passing`` to the requests refused against it, which can share one. They
        # can't start until its mark grows, so the requests behind them may pass them.
        self._arrivals = itertools.count()
        self._arrival: dict[str, tuple[bool, int]] = {}
        self._numbered: list[str] = []
        self._waiting: dict[str, _Waiting] = {}
        self._queues: dict[str, list[str]] = {key: [] for key in ask_order}
        self._askers: dict[str, list[str]] = {key: [] for key in ask_order}
        self._returns: set[str] = set()
        self._untried = False
        self._admitted: dict[str, dict[str, str]] = {}
        self._started: dict[str, set[str]] = {}
        self._passes = {key for key in ask_order if type(resources[key]).reserve_past is not Resource.reserve_past}
        self._refused: dict[Held, set[str]] = {}

        # a request the conductor gave no number, and that hasn't asked yet, comes after every other
        arrivals, askers, waiting = self._arrival, self._askers, self._waiting

        def refused(rid: str, key: str) -> bool:
            held = waiting[rid].held if rid in waiting else None
            return held is not None and held.key == key and not held.passing

        for key in ask_order:
            resources[key].bind_queue(
                lambda rid: arrivals.get(rid, (True, float("inf"))), lambda rid, key=key: refused(rid, key),
                lambda rid, key=key: askers[key][:1] == [rid],
            )

    def set_arrival(self, rid: str, arrival: int) -> None:
        """Order ``rid`` by the conductor's arrival number. A worker serving two of the request's partitions
        ingests it once for each, with the same number."""
        if rid not in self._arrival:
            self._arrival[rid] = (False, arrival)
            bisect.insort(self._numbered, rid, key=self._arrival.__getitem__)

    def newer_than(self, rid: str) -> list[str] | None:
        """The requests numbered after ``rid``, newest first, or None when the conductor gave ``rid`` no number."""
        arrival = self._arrival.get(rid)
        if arrival is None or arrival[0]:
            return None
        return self._numbered[bisect.bisect_right(self._numbered, arrival, key=self._arrival.__getitem__):][::-1]

    def older_than(self, rid: str) -> list[str]:
        """The requests numbered before ``rid``, newest first, or none when the conductor gave ``rid`` no number."""
        arrival = self._arrival.get(rid)
        if arrival is None or arrival[0]:
            return []
        return self._numbered[:bisect.bisect_left(self._numbered, arrival, key=self._arrival.__getitem__)][::-1]

    def admitted(self, rid: str, node_name: str) -> bool:
        return node_name in self._admitted.get(rid, ())

    def admit(
        self, rid: str, node_name: str, graph_walk: str, published: Mapping[str, PublishedInfo] | None,
        keys: Collection[str],
    ) -> FullAdmitOutcome | None:
        """None once ``rid`` is admitted on ``node_name``, else why it waits or fails. ``keys`` are the
        resources of ``node_name`` that ask."""
        entry = self._waiting.get(rid)
        waits = False
        for key in keys:
            if entry is not None and key in entry.asked:
                waits = True
                continue
            asked = self._resources[key].ask(rid, node_name, graph_walk)
            if asked is None:
                continue
            if not asked.ok:
                logger.warning("Admission for resource %s failed with error: %s", key, asked.reason.message)
                if entry is not None:
                    # a request a resource can't serve waits in no queue
                    self._leave(rid)
                return FullAdmitOutcome(asked, key)
            entry = self._park_request(rid, key, node_name, graph_walk)
            waits = True
        if not waits:
            self._admitted.setdefault(rid, {})[node_name] = graph_walk
            return None
        entry.nodes[node_name] = graph_walk
        entry.published[node_name] = published
        if rid in self._returns:
            return FULL_ADMIT_QUEUED
        blocked = self._blocked(self._queues[key][0] for key in entry.asked if key in self._passes)
        if nodes := self._pass(rid, entry.published.get, blocked):
            if others := nodes.keys() - {node_name}:
                self._started.setdefault(rid, set()).update(others)
            return None
        return FULL_ADMIT_QUEUED

    def readmit(self, rid: str, node_name: str, keys: Collection[str]) -> None:
        """Ask ``node_name``'s resources again for ``rid``, since a drop or a move to the host may have given
        back what they admitted it with. A resource that did asks now, and ``rid`` waits as a return unless it
        already waits as a new request. ``keys`` are the resources of ``node_name`` that ask."""
        walk = self._admitted.get(rid, {}).pop(node_name, None)
        # a return moved again asks for something else, so `admit_waiting` tries it again
        if rid in self._returns or (walk is not None and rid not in self._waiting):
            self._returns.add(rid)
            if (entry := self._waiting.get(rid)) is not None:
                entry.held = None
        if walk is not None:
            self.admit(rid, node_name, walk, None, keys)
        if rid not in self._waiting:
            self._returns.discard(rid)

    def refusals(self) -> list[Refusal]:
        """The waiting requests that have been tried and didn't fit, oldest first, without those a return holds back,
        which wouldn't start even with room made for them."""
        firsts = [rid for rid in self._held_firsts() if not self._held_back(rid)]
        refusals = []
        for rid in sorted((*self._returns, *firsts), key=self._arrival.__getitem__):
            entry = self._waiting[rid]
            if entry.held is not None:
                refusals.append(Refusal(rid, entry.held.key, entry.asked[entry.held.key][0], entry.held.mark))
        return refusals

    def admit_waiting(
        self, published_of: Callable[[str, str], Mapping[str, PublishedInfo] | None],
    ) -> list[tuple[str, str]]:
        """Admit each return that now fits, oldest first, then each waiting request that is now first
        in every queue it is in, held back by no return, and fits, then each that passes a first request that can't
        start, in arrival order, and return the (node, rid) pairs that may start.
        ``published_of(rid, node)`` gives what the request published for that node's resources.

        Nothing is tried until a resource whose first waiting request didn't fit has grown, a mark that
        requests passing were refused against has grown, or a queue has a new first request, and a return
        is tried once it starts to return or what it didn't fit has grown. A pass that changed none of
        these costs one `Resource.grew_since` for each such resource, mark and return.
        """
        started = []
        if self._started:
            started = [(node, rid) for rid, nodes in self._started.items() for node in nodes]
            self._started.clear()
        if not self._waiting:
            return started
        grown = [rid for rid in self._held_firsts() if self._grew(self._waiting[rid].held)]
        returns = [rid for rid in self._returns if (held := self._waiting[rid].held) is None or self._grew(held)]
        unblocked = [held for held in self._refused if self._grew(held)]
        if not grown and not returns and not unblocked and not self._untried:
            return started
        for rid in sorted(returns, key=self._arrival.__getitem__):
            nodes = self._reserve(rid, lambda node, rid=rid: published_of(rid, node))
            if nodes:
                started.extend((node, rid) for node in nodes)
        # after the returns, which leave the room a resource keeps for an older request it refused
        for rid in (*grown, *(rid for held in unblocked for rid in self._refused.pop(held, ()))):
            self._waiting[rid].held = None
        admitted = True
        while admitted:
            admitted = False
            for queue in self._queues.values():
                if not queue:
                    continue
                rid = queue[0]
                entry = self._waiting[rid]
                back = self._held_back(rid)
                if entry.held is not None or any(self._queues[key][0] != rid or key in back for key in entry.asked):
                    continue
                nodes = self._reserve(rid, lambda node, rid=rid: published_of(rid, node))
                if nodes:
                    started.extend((node, rid) for node in nodes)
                    admitted = True
        # the last sweep admitted nothing, so it tried every queue's first request
        swept, self._untried = grown or unblocked or self._untried, False
        if not swept:
            return started
        blocked = self._blocked(queue[0] for key, queue in self._queues.items() if key in self._passes and queue)
        # a request a resource refused while it passed waits for its mark, so the sweep skips it
        waiting = [
            rid for rid, entry in self._waiting.items()
            if rid not in self._returns and not (entry.held is not None and entry.held.passing)
        ]
        for rid in sorted(waiting, key=self._arrival.__getitem__):
            if rid in self._waiting:
                nodes = self._pass(rid, lambda node, rid=rid: published_of(rid, node), blocked)
                started.extend((node, rid) for node in nodes or ())
        return started

    def remove_request(self, rid: str) -> None:
        if rid in self._waiting:
            self._leave(rid)
        self._admitted.pop(rid, None)
        self._started.pop(rid, None)
        for askers in self._askers.values():
            if rid in askers:
                askers.remove(rid)
        arrival = self._arrival.pop(rid, None)
        if arrival is not None and not arrival[0]:
            self._numbered.remove(rid)

    def _park_request(self, rid: str, key: str, node_name: str, graph_walk: str) -> _Waiting:
        """Put ``rid`` in ``key``'s queue at its arrival, unless it waits as a return, and return what it waits for."""
        entry = self._waiting.get(rid)
        if entry is None:
            entry = self._waiting[rid] = _Waiting()
            self._arrival.setdefault(rid, (True, next(self._arrivals)))
        entry.asked[key] = (node_name, graph_walk)
        askers = self._askers[key]
        at = bisect.bisect_left(askers, self._arrival[rid], key=self._arrival.__getitem__)
        if askers[at:at + 1] != [rid]:
            askers.insert(at, rid)
        if rid in self._returns:
            return entry
        queue = self._queues[key]
        bisect.insort(queue, rid, key=self._arrival.__getitem__)
        if queue[0] == rid and len(queue) > 1:
            # An earlier arrival goes ahead of the request the mark measured. That request may now pass it, and once
            # the mark is gone nothing else tries it again.
            behind = self._waiting[queue[1]]
            if behind.held is not None and behind.held.key == key:
                behind.held = None
            self._untried = True
        return entry

    def _reserve(
        self, rid: str, published_of: Callable[[str], Mapping[str, PublishedInfo] | None],
        passing: Collection[str] = (),
    ) -> dict[str, str] | None:
        """Take everything waiting ``rid`` asked for and return the nodes waiting on it, or take
        nothing and return None. ``published_of`` gives what ``rid`` published for a node's
        resources, and ``passing`` names the resources where ``rid`` passes the first request."""
        entry = self._waiting[rid]
        self._forget_refusal(rid, entry)
        taken: list[str] = []
        for key, (node_name, graph_walk) in entry.asked.items():
            published = published_of(node_name)
            resource = self._resources[key]
            reserve = resource.reserve_past if key in passing else resource.reserve
            mark = reserve(rid, node_name, graph_walk, None if published is None else published.get(key))
            if mark is not None:
                for done in taken:
                    self._resources[done].unreserve(rid)
                entry.held = Held(key, mark, key in passing)
                if entry.held.passing:
                    self._refused.setdefault(entry.held, set()).add(rid)
                return None
            taken.append(key)
        # Journal only once every resource has reserved, since the other ranks can't undo a reservation.
        for key in taken:
            resource = self._resources[key]
            count = resource.confirm_reserve(rid)
            if resource.journal is not None:
                resource.journal(MoveKind.RESERVE_PAST if key in passing else MoveKind.RESERVE, rid, count)
        self._leave(rid)
        self._admitted.setdefault(rid, {}).update(entry.nodes)
        return entry.nodes

    def _pass(
        self, rid: str, published_of: Callable[[str], Mapping[str, PublishedInfo] | None], blocked: dict[str, str],
    ) -> dict[str, str] | None:
        """Admit waiting ``rid`` where it stands in each queue: first, or behind a first request in ``blocked``
        whose resource lets requests pass, in a queue no return holds back. Return the nodes waiting on it, or None,
        and add ``rid`` to ``blocked`` when a resource refuses it."""
        entry = self._waiting[rid]
        if entry.held is not None or self._held_back(rid):
            return None
        passing = [key for key in entry.asked if self._queues[key][0] != rid]
        # `Resource.reserve_past` leaves a first request what it needs only at the resource ``blocked`` names for it,
        # so ``rid`` passes a first request only if it also passes there.
        if any(key not in self._passes or blocked.get(self._queues[key][0]) not in passing for key in passing):
            return None
        nodes = self._reserve(rid, published_of, passing)
        if nodes is None:
            blocked.update(self._blocked([rid]))
        return nodes

    def _blocked(self, rids: Iterable[str]) -> dict[str, str]:
        """Those of the waiting ``rids`` that can't start now and may be passed, each with the resource that keeps it
        waiting. That is a resource whose queue a return holds back for it, or one that refused it, as a first request
        or while it passed, and hasn't grown since."""
        blocked = {}
        for rid in rids:
            entry = self._waiting[rid]
            if back := self._held_back(rid):
                blocked[rid] = back[0]
            elif entry.held is not None and not self._grew(entry.held):
                blocked[rid] = entry.held.key
        return blocked

    def _grew(self, held: Held) -> bool:
        return self._resources[held.key].grew_since(held.mark)

    def _held_firsts(self) -> list[str]:
        """The first request of each queue whose resource refused it there."""
        firsts = [(key, queue[0]) for key, queue in self._queues.items() if queue]
        return [
            rid for key, rid in firsts
            if (held := self._waiting[rid].held) is not None and held.key == key and not held.passing
        ]

    def _held_back(self, rid: str) -> list[str]:
        """The resources waiting ``rid`` asked whose oldest asker waits for them as a return."""
        return [key for key in self._waiting[rid].asked if self._oldest_returns(key)]

    def _oldest_returns(self, key: str) -> bool:
        """Whether the oldest request to have asked ``key`` waits for it as a return."""
        oldest = next(iter(self._askers[key]), None)
        return oldest in self._returns and key in self._waiting[oldest].asked

    def _leave(self, rid: str) -> None:
        """Take ``rid`` out of the queues it waits in. The next request of a queue it was first in is left for
        `admit_waiting` to try as a first request, even if a resource refused it while it passed, as are the first
        requests ``rid`` held back."""
        entry = self._waiting.pop(rid)
        if rid in self._returns:
            self._returns.remove(rid)
            if any(self._askers[key][:1] == [rid] for key in entry.asked):
                self._untried = True
            return
        self._forget_refusal(rid, entry)
        for key in entry.asked:
            queue = self._queues[key]
            if queue[0] == rid and len(queue) > 1:
                self._untried = True
                behind = self._waiting[queue[1]]
                if behind.held is not None and behind.held.passing:
                    self._forget_refusal(queue[1], behind)
            queue.remove(rid)

    def _forget_refusal(self, rid: str, entry: _Waiting) -> None:
        held, entry.held = entry.held, None
        if held is not None and held.passing:
            rids = self._refused[held]
            rids.discard(rid)
            if not rids:
                del self._refused[held]
