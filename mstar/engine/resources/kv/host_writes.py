"""Copying cached device pages to the host before the device evicts them.

A page is queued once a release leaves it to the device's prefix index alone. The queued pages are copied in
pieces: one after a step's outputs are sent, then one after another while the worker waits for the device. Each
page's missing ancestors go first, so every page lands on the host under its parent. Eviction takes queued pages
last, and cancels the copy of a page it reuses mid-copy.

Above one rank, rank 0 decides when pages are taken off the queue and when their copies are filed, and the other ranks
do the same at the same point between two steps (`KVManager.order_host_copies`). Each rank then runs the copies at its
own time.

Every method but `launch` runs under the manager's lock.
"""

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import islice, takewhile

import torch

from mstar.engine.resources.base import StepAllowance
from mstar.engine.resources.kv.cpu_page_pool import CPUPagePool, PageCopies
from mstar.engine.resources.kv.prefix_index import PrefixIndex

logger = logging.getLogger(__name__)

# `_WRITE_PAGES` bounds the copies launched from the host at once for cached pages, one per page at most (about
# 0.1 ms of host time at 16).
_WRITE_PAGES = 16


@dataclass
class HostWrite:
    """Device ``pages`` being copied to the host's ``host_pages``, not yet seen to land. Both hold one list per key:
    a KV page alone, or every page of a recurrent state.

    Once ``event`` completes, ``host_pages[i]`` is filed under ``keys[i]``, below the host page of
    ``parents[i]``. A key in ``cancelled`` is not filed: eviction reused its device page during the copy,
    or the copy failed to launch. The write holds ``anchors``, the host pages its root-most pages are filed
    under, so the host can't evict them first. Its pages are final once the step committed at count ``commits`` has run.
    """
    keys: list[bytes]
    pages: list[list[int]]
    host_pages: list[list[int]]
    parents: list[bytes | None]
    anchors: list[int]
    commits: int
    event: torch.cuda.Event | None = None
    cancelled: set[bytes] = field(default_factory=set)


class HostWrites:
    def __init__(
        self, pool: CPUPagePool, index: PrefixIndex, page_bytes: int, allowance: StepAllowance, ordered: bool = False,
    ):
        self._pool = pool
        self._index = index
        self._page_bytes = page_bytes
        self._allowance = allowance
        # above one rank, where every rank takes and files the same pages
        self.ordered = ordered
        # Keys waiting for their copy, in release order, each with the commit count when it was queued. A
        # key queued again keeps its place and its count, since its page is sealed and never written again.
        self.queued: OrderedDict[bytes, int] = OrderedDict()
        # Counts the manager's commits. A page queued at count c is final once the step committed at c has
        # run on the device.
        self.commits = 0
        # cached image ends, which no lookup on the host reads, and recurrent states still being saved. They are
        # never queued.
        self._device_only: set[bytes] = set()
        self._writing: dict[bytes, HostWrite] = {}
        self._in_flight: list[HostWrite] = []
        # `commits` at the newest step the worker has seen finish
        self.done = 0

    def queue(self, key: bytes | None) -> None:
        if key is not None and key not in self._device_only:
            self.queued.setdefault(key, self.commits)

    def keep_off_host(self, key: bytes) -> None:
        self._device_only.add(key)

    def put_first(self, key: bytes) -> None:
        """Evict the copy under ``key`` before any other on the host, and don't start one."""
        self.queued.pop(key, None)
        page = self._pool.index.page_for(key)
        if page is not None:
            self._pool.index.put_first(page)

    def awaits(self, key: bytes) -> bool:
        """Whether the page under ``key`` is queued or being copied and has no copy on the host yet. A key
        the host already holds can stay queued until `take` skips it, so the host is checked too."""
        return (key in self.queued or key in self._writing) and self._pool.index.page_for(key) is None

    def evicted(self, keys: list[bytes]) -> None:
        """Forget ``keys``, which eviction dropped from the device, and cancel any copy still running."""
        for key in keys:
            self.queued.pop(key, None)
            self._device_only.discard(key)
            write = self._writing.get(key)
            # above one rank a copy counts as landed once it is filed, since the ranks see it land at different times
            if write is not None and (self.ordered or write.event is None or not write.event.query()):
                write.cancelled.add(key)

    def room(self) -> int:
        """The pages the allowance has room to copy now, at least one while any of it is left."""
        return self._pages_in(self._allowance.left)

    def _pages_in(self, nbytes: int) -> int:
        return min(_WRITE_PAGES, max(1, nbytes // self._page_bytes)) if nbytes else 0

    def take_all(self) -> int:
        """Take every page off the queue, in pieces a full allowance has room for, but those that wait for the copies
        under way (`take`), and return how many were taken."""
        room, taken = self._pages_in(self._allowance.per_step), 0
        while self.queued and (write := self.take(room, self.commits)) is not None:
            taken += len(write.keys)
        return taken

    def take(self, room: int, done: int) -> HostWrite | None:
        """Up to ``room`` queued pages to copy, among those queued by commit ``done`` or earlier. Each page comes after
        its ancestors that have no copy on the host and none on the way. A recurrent state goes whole, so one larger
        than the room goes alone.

        A key the host has no room for waits for the copies under way, whose pages can be evicted once they land. With
        none under way it is dropped, and so is every key below it."""
        newest = 0
        keys: list[bytes] = []
        pages: list[list[int]] = []
        taken: set[bytes] = set()
        anchors: list[int] = []
        refused: set[bytes] = set()
        while self.queued and room > 0:
            key, commits = next(iter(self.queued.items()))
            if commits > done:
                break
            if key in refused or self._index.parent_key(self._index.page_for(key)) in refused:
                # without a walk up its chain, which for each page of a long prompt would hold the lock for long
                refused.add(key)
                del self.queued[key]
                continue
            newest = max(newest, commits)
            chain, anchor = self._unwritten_chain(key, taken)
            anchored = [anchor] if chain and anchor is not None and anchor not in anchors else []
            # held while the host's room is counted, so making that room never evicts it
            self._pool.arena.retain(anchored)
            entries = [self._index.entry(name) for name in chain]
            host_room = self._pool.room() - sum(map(len, pages))
            fits = 0
            while fits < len(chain) and len(entries[fits]) <= host_room and (
                len(entries[fits]) <= room or not pages and not fits
            ):
                room -= len(entries[fits])
                host_room -= len(entries[fits])
                fits += 1
            if fits:
                anchors += anchored
            else:
                self._pool.arena.release(anchored)
            keys += chain[:fits]
            pages += entries[:fits]
            taken.update(chain[:fits])
            if fits == len(chain):
                del self.queued[key]
            elif len(entries[fits]) > host_room and not pages and not self._in_flight:
                refused.update(chain)
            else:
                # the ancestors that fit go now, and the key waits for a later piece
                break
        if not keys:
            return None
        needed = sum(map(len, pages))
        host = self._pool.take(needed)
        assert len(host) == needed, f"the host gave {len(host)} pages of the {needed} it counted room for"
        free = iter(host)
        write = HostWrite(
            keys=keys, pages=pages, host_pages=[list(islice(free, len(entry))) for entry in pages],
            parents=[self._index.parent_key(entry[0]) for entry in pages], anchors=anchors,
            commits=newest,
        )
        # Listed before the copies launch, so `evicted` cancels the copy of a page another thread evicts and
        # reuses while they launch.
        for key in keys:
            self._writing[key] = write
        self._in_flight.append(write)
        return write

    def _unwritten_chain(self, key: bytes, taken: set[bytes]) -> tuple[list[bytes], int | None]:
        """``key`` and its ancestors, root first, up to the first that is on the host, on its way there, or
        in ``taken``, and the host page of the ancestor the walk stopped at on the host. An ancestor is
        sealed, and was indexed by the commit that indexed ``key`` or an earlier one, so it is final
        whenever ``key`` is."""
        chain = []
        while key is not None and key not in taken:
            host_page = self._pool.index.page_for(key)
            if host_page is not None:
                return chain[::-1], host_page
            write = self._writing.get(key)
            if write is not None and key not in write.cancelled:
                break
            chain.append(key)
            key = self._index.parent_key(self._index.page_for(key))
        return chain[::-1], None

    def to_launch(self) -> HostWrite | None:
        """The oldest write whose copies haven't started, once its pages are final."""
        write = self._unlaunched()
        return write if write is not None and write.commits <= self.done else None

    def _unlaunched(self) -> HostWrite | None:
        return next((write for write in self._in_flight if write.event is None), None)

    @property
    def backlog(self) -> bool:
        """Whether a write taken off the queue hasn't started its copies."""
        return self._unlaunched() is not None

    def launch(self, write: HostWrite, gpu_kv_cache: torch.Tensor, lock) -> None:
        """Queue ``write``'s copies, without the lock. A copy that fails to launch cancels the write, since
        the pages stay cached on the device. Above one rank it stops the worker."""
        with lock:
            kept = [i for i, key in enumerate(write.keys) if key not in write.cancelled]
        copies = PageCopies(
            gpu=_flat([write.pages[i] for i in kept]), cpu=_flat([write.host_pages[i] for i in kept]),
        )
        self._allowance.spend(len(copies.gpu) * self._page_bytes)
        try:
            self._pool.write(gpu_kv_cache, copies)
            failed = False
        except Exception as exc:
            if self.ordered:
                raise SystemExit(
                    f"Copying {len(write.keys)} cached pages to the host failed, and the other ranks keep theirs there"
                ) from exc
            logger.exception(
                "Copying %d cached pages to the host failed, so they stay on the device only", len(write.keys),
            )
            failed = True
        # recorded even after a failure, since the copies that did launch still read and write these pages
        event = self._pool.record_write()
        with lock:
            write.event = event
            if failed:
                write.cancelled.update(write.keys)

    def land(self, count: int | None = None) -> int:
        """File the oldest ``count`` writes, or every one that has landed on the host, and return how many. They land
        in the order they were taken."""
        if count is None:
            count = sum(1 for _ in takewhile(
                lambda write: write.event is not None and write.event.query(), self._in_flight,
            ))
        landed, self._in_flight = self._in_flight[:count], self._in_flight[count:]
        for write in landed:
            for key in write.keys:
                if self._writing.get(key) is write:
                    del self._writing[key]
            self._pool.file_writes(write.keys, write.host_pages, write.parents, write.cancelled)
            self._pool.arena.release(write.anchors)
        return len(landed)

    def oldest(self, count: int) -> list[HostWrite]:
        return self._in_flight[:count]

    @property
    def landing(self) -> bool:
        return bool(self._in_flight)

    @property
    def running(self) -> torch.cuda.Event | None:
        """The event of the newest write whose copies have started, unless they have landed."""
        event = next((write.event for write in reversed(self._in_flight) if write.event is not None), None)
        return None if event is None or event.query() else event

    def host_pages_held(self) -> list[int]:
        """The host pages the writes in flight hold, once per reference."""
        return [page for write in self._in_flight for page in _flat(write.host_pages) + write.anchors]


def _flat(entries: list[list[int]]) -> list[int]:
    return [page for entry in entries for page in entry]
