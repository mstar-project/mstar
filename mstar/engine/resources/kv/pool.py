"""Counts a KV cache's pages: what each admitted request may still take, and the room that leaves."""

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mstar.engine.resources.kv.arena import PageArena
from mstar.engine.resources.kv.cache import held_pages
from mstar.engine.resources.kv.prefix_index import PrefixIndex

if TYPE_CHECKING:
    from mstar.engine.resources.kv.manager import CacheStream


@dataclass(slots=True)
class Allotment:
    """Pages an admitted request may take from free and evictable pages: the pages it asked for, less the
    cache hits another request holds, and less what a window doesn't hold once its prompt is written. A
    guaranteed request's hits come off when it adopts its lease. ``next_pages`` counts the pages the request takes next
    past it (`KVManager._takes_next`). ``remaining`` is its share of `Pool.unused`, and
    ``asks_again`` is the least the request asks for once it gives the allotment back, which `KVManager.unreserve`
    puts back in `_asks`: the pages it asked for, or what its grant needed once it has waited for a shortage. An
    allotment for a request on the host covers its reload, and ``returning`` is set while the request returns from the
    host: the pages it may take beyond its reload. ``passed`` is set for a request admitted past a head that doesn't
    fit, and its allotment then covers its growth too. ``kept`` is the count of `KVManager._kept` the last reservation
    took, and ``was_passer`` records membership in `KVManager._passers` before it for `KVManager.unreserve`.
    ``grown`` is the shortage `KVManager.reserve` last granted an allotment its request waited holding, 0 included, or
    None unless the last reservation grew it, ``grown_from`` the allotment's pages before and ``grown_took`` the pages
    of the shortage it took back from what it lent. `KVManager.unreserve` puts back ``kept``, ``grown_from`` and
    ``grown_took``.
    ``taken_back`` counts the pages of ``remaining`` a guaranteed request took back from borrowers, which it writes
    first and lends no more, and ``lends`` is its share of `Pool.borrowable`: the rest of ``remaining`` for a
    guaranteed request in a pool whose requests the worker moves (`Pool.lending`), and none otherwise. ``for_state``
    counts the pages of it that stand for a recurrent state the request holds until its prefill loads it
    (`StatePages.hold`)."""
    pages: int
    next_pages: int = 0
    remaining: int = 0
    asks_again: int = 0
    returning: int | None = None
    passed: bool = False
    kept: int = 0
    was_passer: bool = False
    grown: int | None = None
    grown_from: int = 0
    grown_took: int = 0
    taken_back: int = 0
    lends: int = 0
    for_state: int = 0


class Pool:
    """The counts of one KV cache's pages, which only this class changes.

    It reads the requests' streams and never changes them. A caller that changes what a stream holds calls `recount`
    after. Every caller holds the manager's lock, except to read `room` or a count.
    """

    def __init__(
        self, streams: "Mapping[str, Mapping[str, CacheStream]]", arena: PageArena, *, counts: bool,
        takes_next: Callable[[str, int], int], check: Callable[[], None] | None,
    ):
        """``counts`` is whether this rank keeps allotments. ``takes_next`` gives the pages a request takes next past
        what remains of its allotment, and ``check``, if given, runs after every recount."""
        self._streams = streams
        self._arena = arena
        self._index: PrefixIndex | None = None
        self._counts = counts
        self._takes_next = takes_next
        self._check = check
        self.allotments: dict[str, Allotment] = {}
        # The requests that reserve what they grow into and are never preempted once they start.
        self.guaranteed: set[str] = set()
        # Whether the worker moves requests off the device when one runs short. Only a move takes back what a
        # guaranteed request lent, so without it none lends.
        self.lending = True
        # `unused` counts the pages admitted requests were allotted and haven't used yet.
        # `borrowable` counts the pages of `unused` that guaranteed requests lend.
        # `next_pages` counts the pages admitted requests take next past their allotments.
        # `shared` counts the room kept for window pages more than one stream holds: a page for each holder past the
        #   first, since every holder but the last to roll the page out of its window takes another in its place. It
        #   follows from who holds what, so every rank counts it alike.
        self.unused = 0
        self.borrowable = 0
        self.next_pages = 0
        self.shared = 0
        # `_changes` moves whenever an allotment's counts or a request's class change. `_reclaim` holds the last
        # `reclaimable`, with the arena's, the pool's and the index's counts it was walked at.
        self._changes = 0
        self._reclaim: tuple[tuple, int] | None = None

    def reopen(self, arena: PageArena, index: PrefixIndex | None) -> None:
        self._arena, self._index = arena, index

    # Room

    def room(self) -> int:
        """The free and evictable pages that no allotment and no shared window page keeps. Below 0 once pages that
        guaranteed requests lent are taken."""
        evictable = 0 if self._index is None else len(self._index.evictable())
        return self._arena.num_free + evictable - self.unused - self.shared

    def spare(self) -> int:
        """The free and evictable pages no allotment holds back from borrowers."""
        return self.room() + self.borrowable

    def held_back(self, rid: str) -> int:
        """The pages ``rid``'s allotment holds back from borrowers."""
        allotment = self.allotments.get(rid)
        return 0 if allotment is None else allotment.remaining - allotment.lends

    def held(self, rid: str) -> int:
        """The pages of ``rid``'s allotment that it holds."""
        allotment = self.allotments.get(rid)
        return sum(
            len(stream.pages()) + len(stream.leased()) + len(stream.hold or ()) - len(stream.lent)
            for stream in self._streams.get(rid, {}).values()
        ) + (0 if allotment is None else allotment.for_state)

    def frees(self, rids: Collection[str]) -> int:
        """The room moving ``rids`` off the device would make: the pages of their streams that would reach the free
        list or the evictable set, what their unused allotments hold back from borrowers, and the room `shared` kept
        for the window pages they release that another stream still holds."""
        released: Counter = Counter()
        windows: Counter = Counter()
        for rid in rids:
            for stream in self._streams[rid].values():
                released.update(stream.pages())
                windows.update(held_pages(stream.later))
        held = list(released)
        pages = sum(owners == released[page] for page, owners in zip(held, self._arena.owners_of(held), strict=True))
        if self._index is not None:
            pages += self._index.evictable_after(released)
            if self._counts and windows:
                # each release takes one page off a page's holders past the first, until one holder is left
                pages += sum(
                    max(0, holders - 1) - max(0, holders - times - 1)
                    for holders, times in zip(self._holders(list(windows)), windows.values(), strict=True)
                )
        return pages + sum(self.held_back(rid) for rid in rids)

    def reclaimable(self) -> int:
        """What moving every preemptible request would free, walked again only once a page, an allotment or a
        request's class has changed since the last walk."""
        def walk() -> int:
            return self.frees([rid for rid in self._streams if rid not in self.guaranteed])

        counts = (self._arena.changes, self._changes, self.index_counts())
        if self._reclaim is None or self._reclaim[0] != counts:
            self._reclaim = (counts, walk())
        elif self._check is not None:
            fresh = walk()
            assert fresh == self._reclaim[1], (
                f"moving the preemptible requests frees {fresh} pages, but the pool kept {self._reclaim[1]} from "
                "counts nothing has moved since"
            )
        return self._reclaim[1]

    def index_counts(self) -> tuple[int, int]:
        """The pages the index has ever filed, and the pages requests have ever taken out of its evictable set plus
        the recurrent states it has evicted."""
        return (0, 0) if self._index is None else (self._index.filed, self._index.taken)

    # Allotments

    def open(self, rid: str, allotment: Allotment) -> None:
        self.allotments[rid] = allotment
        self.recount(rid)

    def close(self, rid: str) -> Allotment | None:
        """Take ``rid``'s allotment away, so that the pages it hasn't used are room again."""
        allotment = self.allotments.pop(rid, None)
        if allotment is not None:
            self._set(rid, allotment, 0, 0)
        return allotment

    def classify(self, rid: str, guaranteed: bool) -> None:
        if guaranteed:
            self.guaranteed.add(rid)
        else:
            self.guaranteed.discard(rid)
        self._changes += 1

    def grow(self, rid: str, pages: int) -> int:
        """Grow ``rid``'s allotment by ``pages`` and return how many of them it took back from what it lends."""
        # A request past its allotment holds more than ``allotment.pages``, so ``pages`` add to what it holds. A
        # guaranteed request takes back what it lends first.
        allotment = self.allotments[rid]
        taken = min(pages, allotment.lends)
        allotment.pages = max(allotment.pages, self.held(rid)) + pages - taken
        self.recount(rid, took_back=taken)
        return taken

    def undo_growth(self, rid: str) -> None:
        """Undo the last growth a reservation gave ``rid``'s allotment, so it lends again what that growth took
        back."""
        allotment = self.allotments[rid]
        allotment.pages = allotment.grown_from
        remaining = max(0, allotment.pages - self.held(rid))
        # not `recount`, which would read the pages given back as pages written
        self._set(rid, allotment, remaining, allotment.taken_back - allotment.grown_took)
        allotment.grown, allotment.grown_took = None, 0

    def cover(self, rid: str, pages: int) -> None:
        """Make ``rid``'s allotment what it holds and ``pages`` more."""
        self.allotments[rid].pages = self.held(rid) + pages
        self.recount(rid)

    def resize(self, rid: str, by: int) -> None:
        """Change ``rid``'s allotment by the pages its streams gain or lose. The caller recounts once they have."""
        allotment = self.allotments[rid]
        allotment.pages = max(0, allotment.pages + by)

    def take(self, rid: str, pages: int) -> int:
        """Count ``pages`` a stream of ``rid`` was just given out of its allotment, and return how many of them it had
        taken back. Counts what `recount` would, without its pass over the streams."""
        allotment = self.allotments[rid]
        took_back = min(pages, allotment.taken_back)
        self._set(rid, allotment, allotment.remaining - pages, allotment.taken_back - took_back)
        return took_back

    def release(
        self, rid: str, stream: "CacheStream", pages: list[int], refund: bool = True, *, windows: Collection[int],
    ) -> None:
        """Release ``pages`` of ``stream``. The caller takes them off the stream (or drops it) and recounts.

        A page not in ``stream.lent`` shrinks the allotment by one when its release leaves
        the page neither free nor evictable, and always when ``refund`` is False. Otherwise
        the allotment keeps the page for the walk that writes it again.

        ``windows`` are the window pages among ``pages``. They give back the room `shared` kept for the ones
        another stream still holds. With ``refund`` none shrinks the allotment, since a window's pages
        only cycle: the page is still held, or only the index holds it, as a leaf that can be evicted, and a page
        replaces it. Without ``refund`` (an offload) they leave the allotment like any other page.
        """
        windows = set(windows)
        self._unshare(windows)
        self._arena.release(pages)
        if rid in self.allotments:
            evictable = () if self._index is None else self._index.evictable()
            gone = sum(
                1 for page, owners in zip(pages, self._arena.owners_of(pages), strict=True)
                if page not in stream.lent and (
                    not refund or (page not in windows and owners and page not in evictable)
                )
            )
            self.resize(rid, -gone)
        if stream.lent:
            stream.lent.difference_update(pages)

    def hold_state(self, rid: str, pages: int) -> None:
        """Count ``pages`` of ``rid``'s allotment for a recurrent state it holds."""
        allotment = self.allotments.get(rid)
        if allotment is not None:
            allotment.for_state += pages
            self.recount(rid)

    def drop_state(self, rid: str, counted: int, gives_up: int) -> None:
        """End what `hold_state` ``counted``, with ``rid``'s allotment smaller by the pages it ``gives_up``."""
        allotment = self.allotments.get(rid)
        if allotment is not None:
            allotment.for_state -= counted
            allotment.pages -= gives_up
            self.recount(rid)

    def recount(self, rid: str, took_back: int = 0) -> None:
        """Bring ``rid``'s share of `unused` up to date after its pages or its allotment change, and after it took
        back ``took_back`` pages it lent.

        A stale count would let a waiting request be admitted into room an admitted request still needs.
        """
        allotment = self.allotments.get(rid)
        if allotment is None:
            return
        remaining = max(0, allotment.pages - self.held(rid))
        taken_back = allotment.taken_back + took_back
        # the pages written are those taken back first
        self._set(rid, allotment, remaining, max(0, taken_back - max(0, allotment.remaining - remaining)))
        if self._check is not None:
            self._check()

    def _set(self, rid: str, allotment: Allotment, remaining: int, taken_back: int) -> None:
        """Set ``allotment``'s ``remaining`` and ``taken_back``, and what it lends and takes next, `unused`,
        `borrowable` and `next_pages` with them."""
        lends = remaining - taken_back if rid in self.guaranteed and self.lending else 0
        next_pages = self._takes_next(rid, remaining) if rid in self.allotments else 0
        self._changes += 1
        self.unused += remaining - allotment.remaining
        self.borrowable += lends - allotment.lends
        self.next_pages += next_pages - allotment.next_pages
        allotment.remaining, allotment.taken_back, allotment.lends = remaining, taken_back, lends
        allotment.next_pages = next_pages

    # Window pages more than one stream holds

    def share(self, pages: list[int]) -> None:
        """Keep room (`shared`) for each of the window pages ``pages`` a stream is about to take that another stream
        holds already."""
        if self._counts and self._index is not None and pages:
            self.shared += sum(holders > 0 for holders in self._holders(pages))

    def _unshare(self, pages: Collection[int]) -> None:
        """Before a stream releases its window pages ``pages``, give back the room `shared` kept for each one another
        stream still holds. That room now covers the page that replaces it."""
        if not self._counts or self._index is None or not pages:
            return
        self.shared -= sum(holders > 1 for holders in self._holders(list(pages)))

    def _holders(self, pages: list[int]) -> list[int]:
        """How many streams hold each of the window pages ``pages``: its owners less the index's own hold."""
        index = self._index
        return [owners - index.holds(page) for page, owners in zip(pages, self._arena.owners_of(pages), strict=True)]

    def assert_counted(self, windows: Collection[int], decides: bool) -> None:
        """Check the counts against the streams. ``windows`` lists every window page a stream holds, once for each
        stream, and ``decides`` is whether this rank makes the moves."""
        unused = borrowable = 0
        for rid, allotment in self.allotments.items():
            unused += max(0, allotment.pages - self.held(rid))
            assert allotment.taken_back <= allotment.remaining, (
                f"{rid} took back {allotment.taken_back} pages but has {allotment.remaining} left to write"
            )
            if rid in self.guaranteed and self.lending:
                borrowable += allotment.remaining - allotment.taken_back
        assert unused == self.unused, (
            f"the streams leave {unused} allotted pages unused, but the pool counts {self.unused}"
        )
        next_pages = sum(self._takes_next(rid, allotment.remaining) for rid, allotment in self.allotments.items())
        assert next_pages == self.next_pages, (
            f"admitted requests take {next_pages} pages next, but the pool counts {self.next_pages}"
        )
        assert borrowable == self.borrowable, (
            f"guaranteed requests lend {borrowable} pages, but the pool counts {self.borrowable}"
        )
        shared = 0
        if self._counts and self._index is not None:
            shared = sum(holders - 1 for holders in Counter(windows).values())
        assert shared == self.shared, (
            f"streams hold window pages {shared} times past their first holder, but the pool keeps room for "
            f"{self.shared}"
        )
        free, evictable = self._arena.num_free, 0 if self._index is None else len(self._index.evictable())
        # A follower replays rank 0's moves as they arrive, and its own commit can give the room back later.
        assert not decides or self.unused - borrowable + self.shared <= free + evictable, (
            f"admitted requests were allotted {self.unused} pages they haven't used, {borrowable} of them "
            f"lent, and shared window pages keep {self.shared}, but only {free} are free and {evictable} evictable"
        )
