"""Recurrent state saved in a paged KV pool's pages, for prefix reuse.

A hit on a hybrid model's prompt needs the recurrent state at the hit's end beside the KV before it. No kernel reads a
saved state: it is copied out of a slot and back into one. So it can sit in as many of the KV pool's pages as its bytes
fill, as one entry of the pool's prefix index under the KV page it ends on. Eviction takes leaves first, so a state goes
before the KV it continues from, and the pool's memory moves between the two as traffic needs.

A state's pages are in the index, free to evict, from the moment they are taken, under a name nothing looks up until the
KV page it ends on is cached. So saving one never takes room from a request. A lease does, while it lasts.

With host pages, a state is copied to the host as the KV pages are, once its request has ended. Until then the request
may still save one further on.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch

from mstar.utils.h2d import PinnedStager

if TYPE_CHECKING:
    from mstar.engine.resources.kv.manager import KVManager


class StateHold(NamedTuple):
    """A request's lease on a saved state. ``charged`` is the pages the request's allotment has for the state. ``lent``
    means another request already held it, so it takes no more room."""
    charged: int
    lent: bool = False


class StatePages:
    """One recurrent pool's saved states. ``rows`` are one slot's tensors, which fix a state's size, and `save` and
    `load` take a slot's in the same order. Entries go by the names `filed` and `unfiled` give."""

    def __init__(self, kv: KVManager, name: str, rows: Sequence[torch.Tensor]):
        self._kv = kv
        self._suffix = f"/{name}".encode()
        pool = kv.kv_cache.tensor
        num_layers, page_bytes = pool.shape[0], pool[:, 0].nbytes
        self.pages_each = -(-sum(row.nbytes for row in rows) // page_bytes)
        # A state between a slot and its pages, laid out as the pool lays out pages: the pool keeps a page's bytes
        # apart by layer. It holds int64, so an indexed copy moves eight bytes per element.
        # ``_parts`` are its views as each of ``rows``.
        self._staged = torch.empty(
            (num_layers, self.pages_each, page_bytes // num_layers // 8), dtype=torch.int64, device=pool.device,
        )
        as_bytes = self._staged.view(-1).view(torch.uint8)
        self._parts: list[torch.Tensor] = [None] * len(rows)
        at = 0
        # the widest dtype first, so each view starts aligned
        for i in sorted(range(len(rows)), key=lambda i: -rows[i].element_size()):
            self._parts[i] = as_bytes[at:at + rows[i].nbytes].view(rows[i].dtype).view(rows[i].shape)
            at += rows[i].nbytes
        self._pages = torch.empty(self.pages_each, dtype=torch.long, device=pool.device)
        self._stager = PinnedStager(torch.long)
        # the leases, by request and the page that stands for the state
        self.held: dict[tuple[str, int], StateHold] = {}

    def filed(self, key: bytes) -> bytes:
        """The name of the state at the KV page ``key`` names."""
        return key + self._suffix

    def unfiled(self, writer: bytes) -> bytes:
        """The name of a state ``writer`` is still saving."""
        return writer + self._suffix + b"*"

    def find(self, key: bytes) -> list[int] | None:
        """The pages of the state filed at the KV page ``key`` names."""
        with self._kv._lock:
            return self._kv._index.entry(self.filed(key))

    def longest(self, keys: Sequence[bytes]) -> int:
        """How many of ``keys``, a prompt's page keys, a hit can cover: up to the last one a state is filed at."""
        page_for = self._kv._index.page_for
        return next((n for n in range(len(keys), 0, -1) if page_for(keys[n - 1] + self._suffix) is not None), 0)

    # Leases, which keep a state from eviction until it is loaded

    def lease(self, rid: str, keys: Sequence[bytes]) -> tuple[int, list[int] | None]:
        """`longest`, and the pages of the state there, held for ``rid``. 0 and None when there is no state, or when
        holding it would take pages that other requests are owed."""
        kv = self._kv
        with kv._lock:
            length = self.longest(keys)
            pages = self.find(keys[length - 1]) if length else None
            if pages is None:
                return 0, None
            charged = min(len(pages), kv.spare_allotment(rid, length))
            lent = pages[0] not in kv._index.evictable()
            if not lent and len(pages) - charged > max(0, kv.unowed_pages()):
                return 0, None
            self.hold(rid, pages, charged, lent)
            return length, pages

    def hold(self, rid: str, pages: list[int], charged: int, lent: bool = False) -> None:
        """Lease the state, as `StateHold` says."""
        with self._kv._lock:
            self.held[rid, pages[0]] = StateHold(charged, lent)
            self._kv._arena.retain(pages[:1])
            allotment = self._kv._allotments.get(rid)
            if allotment is not None and not lent:
                allotment.for_state += charged
                self._kv._recount(rid)

    def release(self, rid: str, pages: list[int], again: bool = False) -> None:
        """End the lease. The request's allotment gives up the state's pages. It keeps them when the request will lease
        a state ``again``, unless another request still holds pages this one paid for."""
        with self._kv._lock:
            charged, lent = self.held.pop((rid, pages[0]))
            self._kv._arena.release(pages[:1])
            allotment = self._kv._allotments.get(rid)
            if allotment is not None:
                if not lent:
                    allotment.for_state -= charged
                if not again or (not lent and pages[0] not in self._kv._index.evictable()):
                    allotment.pages -= charged
                self._kv._recount(rid)

    def holds(self, rid: str) -> bool:
        return any(holder == rid for holder, _ in self.held)

    # Saving: `reserve` the pages, `save` into them, then `file` them

    def reserve(self, name: bytes) -> list[int] | None:
        """Take pages for the state ``name``, evicting older entries, or None when requests hold too much of the pool.
        Pages an earlier writer left under ``name`` are taken over."""
        kv, index, arena, n = self._kv, self._kv._index, self._kv._arena, self.pages_each
        with kv._lock:
            pages = index.entry(name)
            if pages is None:
                if arena.num_free + len(index.evictable()) < n:
                    return None
                if arena.num_free < n:
                    kv._evict(n - arena.num_free)
                pages = arena.acquire(n)
                if kv._host_writes is not None:
                    kv._host_writes.keep_off_host(name)
                index.insert(name, pages[0], rest=pages[1:])
                arena.release(pages[:1])
            return pages

    def save(self, name: bytes, pages: list[int], rows: Sequence[torch.Tensor]) -> None:
        """Copy a slot's ``rows`` to the pages, unless eviction has taken them."""
        with self._kv._lock:
            if self._kv._index.entry(name) != pages:
                return
            for part, row in zip(self._parts, rows, strict=True):
                part.copy_(row)
            self._pool_words().index_copy_(1, self._index_of(pages), self._staged)

    def can_file(self, key: bytes) -> bool:
        """Whether the KV page ``key`` names is cached."""
        with self._kv._lock:
            return self._kv._index.page_for(key) is not None

    def file(self, name: bytes, pages: list[int], key: bytes) -> bool:
        """Move the state ``name`` to the KV page ``key`` names. False when eviction took it, or when that page isn't
        cached or has a state already, which leaves ``name`` to eviction."""
        kv, index = self._kv, self._kv._index
        with kv._lock:
            parent = index.page_for(key)
            if index.entry(name) != pages or parent is None or self.find(key) is not None:
                return False
            index.rename(name, self.filed(key), parent)
            if kv._host_writes is not None:
                kv._host_writes.evicted([name])
            return True

    def copy_to_host(self, name: bytes) -> None:
        """Queue the filed state ``name`` for its copy to the host, if it's still cached."""
        writes = self._kv._host_writes
        with self._kv._lock:
            if writes is not None and self._kv._index.page_for(name) is not None:
                writes.queue(name)

    def touch(self, pages: list[int]) -> None:
        with self._kv._lock:
            self._kv._index.touch(pages[:1])

    def leave_behind(self, key: bytes, pages: list[int]) -> None:
        """Evict the state at the KV page ``key`` names before any other, now that the prompt it served has saved one
        further on. It keeps its place where something else cached continues from that page too: another prompt, or
        the reply that the next turn of a chat changed."""
        kv, index = self._kv, self._kv._index
        with kv._lock:
            page = index.page_for(key)
            if page is None or self.find(key) != pages:
                return
            states = [entry for states in kv._states.values() if (entry := states.find(key)) is not None]
            if index.children(page) - len(states) <= 1:
                index.put_first(pages[0])
                if kv._host_writes is not None:
                    kv._host_writes.put_first(self.filed(key))

    def drop(self, name: bytes, pages: list[int]) -> None:
        """Evict the state, if ``pages`` still hold it and nothing has leased it."""
        kv = self._kv
        with kv._lock:
            kv._index.drop([(name, pages[0])])
            if kv._host_writes is not None and kv._index.entry(name) is None:
                kv._host_writes.evicted([name])

    # Copies are queued on the caller's stream

    def load(self, rows: Sequence[torch.Tensor], pages: list[int]) -> None:
        torch.index_select(self._pool_words(), 1, self._index_of(pages), out=self._staged)
        for part, row in zip(self._parts, rows, strict=True):
            row.copy_(part)

    def _pool_words(self) -> torch.Tensor:
        # read each time, since a pool sized at boot moves its storage once
        pool = self._kv.kv_cache.tensor
        return pool.view(*pool.shape[:2], -1).view(torch.int64)

    def _index_of(self, pages: list[int]) -> torch.Tensor:
        self._stager.copy_(self._pages, pages)
        return self._pages
