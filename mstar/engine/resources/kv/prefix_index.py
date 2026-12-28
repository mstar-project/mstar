"""The prefix index: which cached page holds which key, and which to drop first.

Inserting makes the index a page's second owner, so evicting releases that one
reference and the page reaches the free list only once no live request holds it
too. Leaves are ordered by a clock that ticks on every insert and every matching
lookup. A hit re-stamps a page without pushing it again, so a leaf keeps one heap
entry however often it is read, and an entry that surfaces under an older stamp
is pushed back under the page's own.

Every caller holds the manager's lock, or is the conductor's one thread, so none
of this takes one of its own.
"""

import copy
import heapq
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mstar.engine.resources.kv.arena import PageArena


class PrefixIndex:
    def __init__(self, arena: "PageArena") -> None:
        num_pages = arena.max_num_pages
        self._arena = arena
        self._by_key: dict[bytes, int] = {}
        self._key: list[bytes | None] = [None] * num_pages
        self._parent: list[int | None] = [None] * num_pages
        self._children: list[int] = [0] * num_pages
        # how many of a page's children are held, or have a held page below them
        self._held_below: list[int] = [0] * num_pages
        self._stamp: list[int] = [0] * num_pages
        self._leaves: list[tuple[int, int]] = []
        self._clock = 0
        self._evictable: set[int] = set()
        # The other pages of a recurrent state's entry, by the page that stands for it. The index is their one
        # owner, so they are held, and leave, with that page.
        self._rest: dict[int, list[int]] = {}
        self._num_rest = 0
        # Pages ever inserted, and pages ever taken out of the evictable set by a request that holds
        # them: both can lower what a request waiting for room needs, and a waiting request is measured
        # against them. ``taken`` counts evictions too while the index holds recurrent states. A request stops asking
        # for the pages of a state once the state, or a page of the prompt before it, is gone.
        self.filed = 0
        self.taken = 0

    def lookup(self, keys: Sequence[bytes]) -> list[int]:
        """Walk ``keys`` from the root and stop at the first one not indexed."""
        pages = self.pages_for(keys)
        self.touch(pages)
        return pages

    def touch(self, pages: Sequence[int]) -> None:
        pages = [page for page in pages if self._key[page] is not None]
        if pages:
            # one stamp for the whole run, so recency stays monotone along it
            self._clock += 1
            for page in pages:
                self._stamp[page] = self._clock

    def put_first(self, page: int) -> None:
        """Make the leaf ``page`` the first to evict."""
        self._stamp[page] = 0
        heapq.heappush(self._leaves, (0, page))

    def insert(self, key: bytes, page: int, parent: int | None = None, rest: list[int] | None = None) -> bool:
        """Name ``page`` by ``key`` under ``parent``; the first writer wins. ``rest`` are the entry's other pages, whose
        one owner the index becomes in the caller's place. When the arena reports to this
        index and the index alone holds ``parent``, ``page`` is filed with no parent. Filed under ``parent``,
        a held ``page`` would keep `evict` from freeing ``parent``, which the pool counts as evictable."""
        assert parent is None or self._key[parent] is not None, (
            f"page {page} indexed under parent page {parent}, which the index "
            "does not hold; a parent must outlive its children"
        )
        if key in self._by_key:
            return False
        assert self._key[page] is None, (
            f"page {page} indexed under {key.hex()[:16]} while it is still "
            f"indexed under {self._key[page].hex()[:16]}; evicting one entry "
            "would free a page the other still names"
        )
        if parent is not None and self._arena.index is self and self._arena.owners(parent) == 1:
            parent = None
        self._clock += 1
        self.filed += 1
        self._by_key[key] = page
        self._key[page] = key
        self._parent[page] = parent
        self._children[page] = 0
        self._held_below[page] = 0
        self._stamp[page] = self._clock
        if rest is not None:
            self._rest[page] = rest
            self._num_rest += len(rest)
        self._arena.seal([page, *(rest or ())])
        self._arena.retain([page])
        if self._arena.index is self and self._arena.owners(page) > 2:
            # `PageArena.retain` calls `set_shared` only when a page goes from one owner to two, so a page
            # that was already shared before the index named it is marked here
            self.set_shared(page, True)
        if parent is not None:
            self._children[parent] += 1
        heapq.heappush(self._leaves, (self._clock, page))
        return True

    def rename(self, key: bytes, to: bytes, parent: int) -> None:
        """Name the entry ``key`` by ``to``, under ``parent``. It keeps its place in the eviction order. No request
        holds the entry, so ``parent`` can be a page the index alone holds."""
        self.filed += 1
        page = self._by_key.pop(key)
        self._by_key[to] = page
        self._key[page] = to
        self._parent[page] = parent
        self._children[parent] += 1

    def insert_run(self, keys: Sequence[bytes], pages: Sequence[int], parent: int | None) -> int:
        """Name ``pages`` by ``keys``, each under the one before and the first
        under ``parent``. A key already indexed keeps its page. Where that isn't
        the caller's, the caller doesn't hold it, so the next page is filed with
        no parent. Returns how many pages were inserted."""
        inserted = 0
        for key, page in zip(keys, pages, strict=True):
            inserted += self.insert(key, page, parent)
            parent = page if self._by_key[key] == page else None
        return inserted

    def link(self, pages: Sequence[int]) -> None:
        """File each of ``pages``, a run one request holds, under the one before it where it has no parent, so
        `evict` drops the end of the run first. A page another request holds too is left as it is, since it would
        keep the one before it from being evicted once this request lets both go."""
        for parent, page in pairwise(pages):
            if self._parent[page] is None and self._arena.owners(page) == 2:
                self._parent[page] = parent
                self._children[parent] += 1
                self._held_below[parent] += 1

    def page_for(self, key: bytes) -> int | None:
        # not `lookup`: this is not a hit, and must not re-stamp the page
        return self._by_key.get(key)

    def pages_for(self, keys: Sequence[bytes]) -> list[int]:
        """`lookup` without the stamp, for a walk that is not a hit."""
        pages: list[int] = []
        for key in keys:
            page = self._by_key.get(key)
            if page is None:
                break
            pages.append(page)
        return pages

    def holds(self, page: int) -> bool:
        return self._key[page] is not None

    def key_of(self, page: int) -> bytes | None:
        return self._key[page]

    def children(self, page: int) -> int:
        """How many entries are filed under ``page``."""
        return self._children[page]

    def parent_key(self, page: int) -> bytes | None:
        parent = self._parent[page]
        return None if parent is None else self._key[parent]

    def evictable(self) -> set[int]:
        """Return the live set of pages `evict` could free.
        Callers read it and don't keep it.

        A page only the index holds is out of reach while a page below it is held,
        since eviction takes leaves only.
        """
        return self._evictable

    def set_shared(self, page: int, shared: bool) -> None:
        """Called when ``page`` gains or loses its one owner besides the index."""
        if self._key[page] is None or self._held_below[page]:
            # nothing changes for a page that isn't indexed or is pinned from below
            return
        rest = self._rest.get(page, ())
        if shared:
            self.taken += 1
            self._evictable.discard(page)
            self._evictable.difference_update(rest)
            self._pin_above(page)
        else:
            self._evictable.add(page)
            self._evictable.update(rest)
            self._unpin_above(page)

    def _pin_above(self, page: int) -> None:
        """Mark the pages above a newly held ``page`` as not evictable."""
        parent = self._parent[page]
        while parent is not None:
            self._held_below[parent] += 1
            if self._held_below[parent] > 1 or self._arena.owners(parent) > 1:
                return
            self._evictable.discard(parent)
            parent = self._parent[parent]

    def _unpin_above(self, page: int) -> None:
        """Mark the pages above ``page`` evictable again once nothing below them is held."""
        parent = self._parent[page]
        while parent is not None:
            self._held_below[parent] -= 1
            if self._held_below[parent] or self._arena.owners(parent) > 1:
                return
            self._evictable.add(parent)
            parent = self._parent[parent]

    def evictable_after(self, released: Mapping[int, int]) -> int:
        """How many pages would join the evictable set if each page in ``released`` lost the number of
        owners it maps to.
        Replays `set_shared` and `_unpin_above` without changing anything."""
        pages = list(released)
        left = {page: owners - released[page] for page, owners in zip(pages, self._arena.owners_of(pages), strict=True)}
        below: dict[int, int] = {}
        joined: set[int] = set()
        for page in released:
            if self._key[page] is None or left[page] != 1 or page in joined or below.get(page, self._held_below[page]):
                continue
            while True:
                joined.add(page)
                parent = self._parent[page]
                if parent is None:
                    break
                below[parent] = below.get(parent, self._held_below[parent]) - 1
                if below[parent] or (left[parent] if parent in left else self._arena.owners(parent)) > 1:
                    break
                page = parent
        return len(joined)

    def assert_evictable(self) -> None:
        """Check that `evict`, run on a copy of the index and the owner counts, frees every page
        in the evictable set."""
        index = copy.copy(self)
        for name in ("_by_key", "_key", "_parent", "_children", "_stamp", "_leaves", "_evictable"):
            setattr(index, name, copy.copy(getattr(self, name)))
        index._rest = dict(self._rest)
        held = self._arena.owners_of(range(len(self._key)))
        owners = index._arena = _Owners(held)
        index.evict(len(self._evictable))
        freed = sum(held[page] > 0 and owners.num_owners[page] == 0 for page in self._evictable)
        assert freed == len(self._evictable), (
            f"eviction reaches {freed} of the {len(self._evictable)} pages the evictable set counts"
        )

    def pages(self) -> list[int]:
        """Every page the index is holding a reference to."""
        return [*self._by_key.values(), *(page for rest in self._rest.values() for page in rest)]

    def entry(self, key: bytes) -> list[int] | None:
        """Every page of the entry under ``key``."""
        page = self._by_key.get(key)
        return None if page is None else [page, *self._rest.get(page, ())]

    def num_pages(self) -> int:
        """How many pages the index holds a reference to (``len(pages())``)."""
        return len(self._by_key) + self._num_rest

    def evict(self, n: int, spare: Callable[[bytes], bool] | None = None) -> list[bytes]:
        """Drop the oldest leaves the index alone holds, until ``n`` are free. When ``spare`` accepts a leaf's
        key, that leaf is dropped only once no other leaf is left.

        A leaf a request or a lease also holds is passed over and put back:
        dropping it would free nothing and lose an entry that is still good.
        Returns the keys of the pages that reached the free list.
        """
        dropped = []
        passed_over = []
        spared: list[tuple[int, int]] = []
        freed = 0
        while freed < n:
            entry = self._pop_leaf()
            last = entry is None and bool(spared)
            if last:
                entry = heapq.heappop(spared)
            if entry is None:
                break
            _, page = entry
            if self._key[page] is None:
                # a second heap entry (`put_first`) of a spared leaf, dropped under the first
                continue
            if self._arena.owners(page) > 1:
                passed_over.append(entry)
                continue
            if not last and spare is not None and spare(self._key[page]):
                heapq.heappush(spared, entry)
                continue
            dropped.append(self._key[page])
            freed += 1 + len(self._rest.get(page, ()))
            self._remove(page)
        for entry in passed_over + spared:
            heapq.heappush(self._leaves, entry)
        return dropped

    def drop(self, entries: Sequence[tuple[bytes, int]]) -> None:
        """Remove these ``(key, page)`` entries, last first, each only while the
        key still names the page and it is a leaf the index alone holds: what the
        routing mirror predicted a request would index, taken back once the
        request ended without running."""
        for key, page in reversed(entries):
            if self._by_key.get(key) == page and not self._children[page] and self._arena.owners(page) == 1:
                self._remove(page)

    def _pop_leaf(self) -> tuple[int, int] | None:
        while self._leaves:
            stamp, page = heapq.heappop(self._leaves)
            if self._key[page] is None or self._children[page]:
                continue
            if self._stamp[page] != stamp:
                heapq.heappush(self._leaves, (self._stamp[page], page))
                continue
            return stamp, page
        return None

    def _remove(self, page: int) -> None:
        self._evictable.discard(page)
        del self._by_key[self._key[page]]
        self._key[page] = None
        parent = self._parent[page]
        self._parent[page] = None
        self.taken += bool(self._rest)
        rest = self._rest.pop(page, [])
        self._num_rest -= len(rest)
        self._evictable.difference_update(rest)
        self._arena.release([page, *rest])
        if parent is not None:
            self._children[parent] -= 1
            if self._children[parent] == 0 and self._key[parent] is not None:
                heapq.heappush(self._leaves, (self._stamp[parent], parent))


class _Owners:
    """A copy of the arena's owner counts, which `evict` on a copied index releases."""

    def __init__(self, num_owners: list[int]) -> None:
        self.num_owners = list(num_owners)

    def owners(self, page: int) -> int:
        return self.num_owners[page]

    def release(self, pages: list[int]) -> None:
        for page in pages:
            self.num_owners[page] -= 1
