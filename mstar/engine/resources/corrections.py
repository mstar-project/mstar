"""A verify step's corrections of the streams it added to, which every resource they move holds until they fall due.

A verify step adds each row's whole block, and only once its counts reach the host does the step say how much of it
each row kept. Its correction falls due at a later admit: the next one where that step's counts land before the next
step is planned, and further on where steps are planned ahead of their counts. Until then a request may hold one
correction per verify step, and they apply in step order. A request holding one not due yet isn't settled: its
length waits for a step still to commit, so nothing moves it off the device.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Protocol


class Correction(Protocol):
    """A verify step's moves of the ``label`` stream of each request in ``rids``, known once the step has run on the
    device. Every resource it moves holds this one object, and every TP rank's falls due at the same admit."""

    label: str
    rids: Collection[str]

    def due(self) -> bool:
        """Whether every request's move applies at the next admit. Once true it stays true, and of two corrections
        of one array the earlier step's is due first."""

    def delta(self, rid: str) -> int:
        """The tokens the request's stream moves by, which waits for the step's counts to reach the host."""


Move = Callable[[str, str, int], None]


class HeldCorrections:
    """The corrections one resource holds, oldest step first, each with the requests whose move it has yet to apply
    here. One set per step and no object per row: a 32-row step's per-row objects took CPython's youngest generation
    past its collection threshold on most steps. The owner calls these under its lock."""

    __slots__ = ("_held",)

    def __init__(self) -> None:
        self._held: dict[Correction, set[str]] = {}

    def __bool__(self) -> bool:
        return bool(self._held)

    def hold(self, correction: Correction) -> None:
        """Hold a step's correction, before the step's resources commit it. Its step's admit applied every move due
        then, so a row of it holding a due one means that admit planned it past rejected entries."""
        for older, left in self._held.items():
            if older.due() and not left.isdisjoint(correction.rids):
                raise AssertionError(f"a verify step's correction of {sorted(left & set(correction.rids))} before an "
                                     "earlier one due at their step's admit applied")
        self._held[correction] = set(correction.rids)

    def rids(self) -> frozenset[str]:
        """The requests holding a move not applied yet, due or not."""
        return frozenset().union(*self._held.values())

    def labels(self) -> dict[str, frozenset[str]]:
        """Each request holding a move not applied yet, due or not, with the labels of the streams its moves move."""
        labels: dict[str, set[str]] = {}
        for correction, left in self._held.items():
            for rid in left:
                labels.setdefault(rid, set()).add(correction.label)
        return {rid: frozenset(held) for rid, held in labels.items()}

    def settled(self, rid: str) -> bool:
        """Whether every move the request holds is due, so its length reads as it will once they apply."""
        return all(correction.due() for correction, left in self._held.items() if rid in left)

    def apply_due(self, move: Move) -> None:
        """Apply every due move, of every request and not only the admitting step's, so a request the next steps
        leave out can't find its verify step's count table reused."""
        for correction, left in list(self._held.items()):
            if not correction.due():
                # nor is any later step's
                return
            for rid in list(left):
                self._apply(correction, left, rid, move)

    def apply_all(self, move: Move) -> None:
        """Apply every move, due or not, in step order. A read of one not due waits for its step's counts. At a lag
        past 1 a refused admit's way out: a request holding a move not due can't be moved, and no step commits to
        make it due."""
        for correction, left in list(self._held.items()):
            for rid in list(left):
                self._apply(correction, left, rid, move)

    def apply_request(self, rid: str, move: Move) -> None:
        """Apply the request's due moves, in step order."""
        for correction, left in list(self._held.items()):
            if rid in left:
                if not correction.due():
                    return
                self._apply(correction, left, rid, move)

    def forget(self, rid: str) -> None:
        """Drop the request's moves, with its streams. A replay resets its padding rows through here, so a request
        holding none costs no allocation."""
        emptied = None
        for correction, left in self._held.items():
            if rid in left:
                left.discard(rid)
                if not left:
                    emptied = [*(emptied or ()), correction]
        for correction in emptied or ():
            del self._held[correction]

    def _apply(self, correction: Correction, left: set[str], rid: str, move: Move) -> None:
        # read before the request leaves the step: a read that raises keeps the move held, so the next admit raises too
        delta = correction.delta(rid)
        left.discard(rid)
        if not left:
            del self._held[correction]
        move(rid, correction.label, delta)
