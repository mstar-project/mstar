"""Decides which requests get a paged KV cache's pages: what each asks for, who has to wait, and who is moved off the
device for whom."""

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, NamedTuple

from mstar.engine.resources.base import MoveKind
from mstar.engine.resources.step import ASKS, AdmitOutcome, AdmitRuntimeError

if TYPE_CHECKING:
    from mstar.engine.resources.kv.config import KVReqConfig
    from mstar.engine.resources.kv.cpu_page_pool import CPUPagePool
    from mstar.engine.resources.kv.manager import KVManager, PublishedKVInfo


class RoomMark(NamedTuple):
    """A request `reserve` couldn't fit, and what it was measured against: the room, and the pages the index had filed
    and requests had taken out of the evictable set (`Pool.index_counts`). Both counts are None when no page the index
    files can lower what the request needs."""
    rid: str
    node_name: str
    graph_walk: str
    published: "PublishedKVInfo | None"
    room: int
    filed: int | None
    taken: int | None


class PassMark(NamedTuple):
    """What `reserve_past` refused a request against: the room of its class less every kept page, and the index counts
    when a page the index files could still make it fit. A class is whether the request is guaranteed and, if not,
    whether it may borrow (`KVAdmission._borrows`). Requests of one class refused against the same room share a
    mark."""
    guaranteed: bool
    borrows: bool
    room: int
    filed: int | None
    taken: int | None


class Leave(Enum):
    """How a request leaves the device: with its pages copied to the host, dropped and rebuilt later, or, holding no
    page of its own, by giving back its allotment."""
    HOST = auto()
    DROP = auto()
    ASK = auto()


class Victims(NamedTuple):
    """The requests `KVAdmission.preempt` chose to move off the device, or what the request that ran short does when no
    move covers its shortage."""
    # `to_host` move to the host and `to_drop` are dropped. `to_ask` held no page of their own, and have already given
    #   back their allotment to ask again.
    # `takes_back` is set when the request lent pages, which the moves take back, or its wait when it is `queued`
    #   (`KVAdmission._takes_back`).
    # When no move covers the shortage, `to_host` holds the request itself if the host takes it whole. Otherwise
    #   `queued` is set, and `waits` is what it asks the pool for: 0 when it waits only for room borrowers took.
    to_host: list[str]
    to_drop: list[str]
    to_ask: list[str]
    waits: int = 0
    takes_back: bool = False
    queued: bool = False


class StalledMoves(NamedTuple):
    """What `KVAdmission.make_room` can move now: the requests that wait holding pages, the host's room, which decides
    how many of them fit there, and the room moving them all would make, which also grows when another request lets go
    of a page they share."""
    rids: frozenset[str]
    host_room: int
    frees: int


class ShortGrant(NamedTuple):
    """A grant that ran short: the room then, the pages it needed past what its request's allotment had left, and
    whether it ran short turning its request guaranteed (`KVAdmission.cover_move`)."""
    room: int
    pages: int
    flip: bool = False


@dataclass(slots=True)
class Admitted:
    """How a request that holds an allotment was admitted."""
    # `asks_again` is the least it asks for once it gives the allotment back (`KVAdmission.vacate`): what it asked for,
    #   or what its grant needed once it has waited for a shortage.
    # `returning` is set while it returns from the host, when its allotment covers its reload too: the pages it may
    #   take beyond that.
    # `passed` is set when it was admitted past the first request in the queue, with its growth in the allotment.
    # The rest is for `KVAdmission.unreserve` to undo the last reservation.
    # `kept` is what `KVAdmission._kept` held for the request before it.
    # `grown` is the shortage it granted, 0 included, to a request that waited holding its allotment, else None.
    # `flipped_from` is what the request asked for when the reservation turned it guaranteed, else None.
    asks_again: int
    returning: int | None
    passed: bool
    kept: int
    grown: int | None = None
    flipped_from: int | None = None


@dataclass(slots=True)
class Earmark:
    """The pages that moving ``victims`` adds to ``rid``'s allotment. The room its grant counted isn't among them,
    since the allotment got that when the grant ran short. ``granted`` counts the pages added so far. What moves free
    for a request that waits is kept for it instead (`KVAdmission._kept`)."""
    rid: str
    pages: int
    victims: set[str]
    granted: int = 0


class KVAdmission:
    """Who gets the pages of one paged KV cache.

    `Pool` holds the counts, and this class decides what changes them. What depends on the prefix index, a copy on the
    host or a step in flight is asked of the manager.

    Rank 0 alone makes the decisions that read state the other ranks lack: it asks, takes allotments and chooses
    victims, and the other ranks `replay` its moves. Every rank works out the rest itself, so each rank admits a step
    from the same counts.
    """

    def __init__(
        self, kv: "KVManager", nodes: Collection[str] | None, *, leads: bool, decides: bool,
        check: Callable[[], None] | None,
    ):
        """``leads`` is whether this instance keeps allotments, and ``decides`` whether this rank makes its moves."""
        self._kv = kv
        self._name = kv.name
        self._config = kv.config
        self._pool = kv.pool
        self._lock = kv._lock
        self._streams = kv._streams
        self._overrides = kv._overrides
        self._nodes = nodes
        self._leads = leads
        self.decides = decides
        self._check = check
        # the loops that grow KV on ``nodes`` in a walk this worker runs, set by the worker
        self.local_loops: Collection[str] = frozenset()
        # An allotment covers the labels ``nodes`` open.
        # `asks` holds the pages each waiting request asks for: what `ask` counted for one with no allotment yet,
        #   which its allotment is sized from, or the shortage one that holds its allotment waits on (`_wait`).
        # `_admitted` holds how each request that holds an allotment was admitted.
        # `_prompts` and `_footprints` hold the pages of each request's prompt and its `footprint` as they were at
        #   intake, since a rebuild lays the request out again.
        # `_kept` holds the room kept for each waiting request, up to what it asks for: the pages moves freed for it,
        #   those that newer requests freed as they left, and what it needs while another resource refuses it.
        #   `room_for` says who leaves it alone.
        # `_ended` holds the requests whose reply ended, which take no more pages.
        self.asks: dict[str, int] = {}
        self._admitted: dict[str, Admitted] = {}
        self._prompts: dict[str, int] = {}
        self._footprints: dict[str, int] = {}
        self._kept: dict[str, int] = {}
        self._ended: set[str] = set()
        self._pool.takes_next = self._takes_next
        self._arrival: Callable[[str], tuple] = lambda _rid: ()
        self._waits_here: Callable[[str], bool] = lambda _rid: False
        self._oldest: Callable[[str], bool] = lambda _rid: False
        # Preemption state.
        # `_earmarks`: request -> the earmark it holds until its victims have moved.
        # `_victims`: a victim not yet moved -> its earmark.
        # `_hosted`: the victims that move to the host, decided when they are chosen.
        # `_ran_short`: request -> its last grant that ran short.
        # `_stalled`: the requests that wait holding their allotment, which `make_room` can move.
        self._earmarks: dict[str, Earmark] = {}
        self._victims: dict[str, Earmark] = {}
        self._hosted: set[str] = set()
        self._ran_short: dict[str, ShortGrant] = {}
        self._stalled: set[str] = set()

    @property
    def _cpu_pool(self) -> "CPUPagePool | None":
        return self._kv._cpu_pool

    def _tell(self, *move) -> None:
        """Journal a ``move``, as `replay` takes it, for the other ranks."""
        if self._kv.journal is not None:
            self._kv.journal(*move)

    def bind_queue(
        self, arrival: Callable[[str], tuple], waits_here: Callable[[str], bool], is_oldest: Callable[[str], bool],
    ) -> None:
        self._arrival, self._waits_here, self._oldest = arrival, waits_here, is_oldest

    # Asking

    def ask(self, rid: str, node_name: str, graph_walk: str) -> AdmitOutcome | None:
        """`ASKS` until ``rid`` has an allotment, or while it waits on a shortage `preempt` asked for, or why
        it can never be admitted.

        A request that can't fit even in an empty pool fails here, and not after
        waiting behind every request ahead of it.
        """
        if not self.decides or (rid in self._pool.allotments and rid not in self.asks):
            return None
        with self._lock:
            failed = self._ask(rid)
        return ASKS if failed is None else failed

    def _ask(self, rid: str) -> AdmitOutcome | None:
        """Count the pages ``rid`` asks for into `asks`, deciding at its first ask whether it is guaranteed, or
        return why it can never be admitted. Caller holds the lock."""
        if rid in self.asks:
            return None
        overrides = self._overrides[rid]
        prompt = self._prompts[rid] = overrides.pages(
            self._nodes, dict.fromkeys(overrides.loop_caps or (), 0), self._config,
        )
        if overrides.reserves_footprint(host_moves=self._cpu_pool is not None and self._pool.lending):
            self._pool.classify(rid, guaranteed=True)
        pages = self.footprint(rid) if rid in self._pool.guaranteed else prompt
        capacity = self._config.request_pages
        if pages > capacity:
            return AdmitOutcome(ok=False, ready=False, reason=AdmitRuntimeError(
                f"KV {self._name}: request {rid} needs {self._config.pages_of(pages, round_up=True)} pages "
                f"to be admitted, and the pool has {self._config.pages_of(capacity)} for requests"
            ))
        self.asks[rid] = pages
        return None

    def footprint(self, rid: str) -> int:
        """The pages ``rid`` would hold once the loops this worker runs reach their caps."""
        if rid not in self._footprints:
            overrides = self._overrides[rid]
            self._footprints[rid] = overrides.pages(self._nodes, self._caps(overrides), self._config)
        return self._footprints[rid]

    def _caps(self, overrides: "KVReqConfig") -> dict[str, int]:
        """Each of the request's loops at its cap where this worker runs it, else at 0."""
        return {loop: cap if loop in self.local_loops else 0 for loop, cap in (overrides.loop_caps or {}).items()}

    def rebuild_fits(self, overrides: "KVReqConfig") -> bool:
        """Whether this pool can hold the rebuild of a request opened with ``overrides`` and dropped at its caps. A
        rebuild takes the pages of the whole history at once, a window's too, so it can need more than the request's
        footprint."""
        if len(self._config.groups) == 1:
            return True
        return overrides.rebuilt_pages(self._nodes, self._caps(overrides), self._config) <= self._config.request_pages

    # Reserving

    def _need(
        self, rid: str, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> int:
        """The pages ``rid``'s allotment would take now. Caller holds the lock. No hit covers the
        shortage a request that holds an allotment asks for."""
        fixed = self._fixed_need(rid)
        if fixed is not None:
            return fixed
        return self._kv.pages_needed(rid, self.asks[rid], node_name, graph_walk, published)

    def _fixed_need(self, rid: str) -> int | None:
        """What `_need` gives for a request no newly filed page can help, or None for any other."""
        if rid in self._pool.allotments:
            return self.asks[rid]
        if rid in self._pool.guaranteed and not self._kv.on_host(rid):
            # A guaranteed request takes no cache hit off its allotment, since the request holding a hit page can
            # release it and the index evict it before the lease.
            return self.asks[rid]
        return None

    def reserve(
        self, rid: str, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> RoomMark | None:
        """Allot ``rid`` its prompt, less the cache hits another request holds, or what it returns with
        from a drop or the host, or grow its allotment by the shortage it waits on."""
        with self._lock:
            # read before `_need`, so that a snapshot filed between the two moves the counts past the mark
            counts = self._pool.index_counts()
            pages = self._need(rid, node_name, graph_walk, published)
            if not self._admit(rid, pages):
                if self._fixed_need(rid) is not None:
                    counts = None, None
                # `_admit` may have turned ``rid`` guaranteed, so its room is measured again
                return RoomMark(rid, node_name, graph_walk, published, self.room_for(rid), *counts)
            return None

    def refuse_past(self, rid: str) -> PassMark | None:
        """The mark that refuses ``rid`` whatever its cache hits, or None when `reserve_past` has to measure them. A
        request that holds an allotment waits for its shortage in order."""
        with self._lock:
            if rid in self._pool.allotments:
                # no room is larger than the pool, so this mark never grows
                return PassMark(rid in self._pool.guaranteed, True, self._config.request_pages, None, None)
            mark = self._pass_mark(rid)
            # When even the fewest pages ``rid`` can take don't fit, no page the index files helps, so only the room
            # moves the mark.
            least = (self._fixed_need(rid) or 0) + self.footprint(rid) - self.asks[rid]
            return mark if least > mark.room else None

    def reserve_past(
        self, rid: str, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> PassMark | None:
        """Allot ``rid`` what `reserve` would and the rest of its footprint, past the first request in the queue, if
        that fits in the room less every kept page."""
        with self._lock:
            # before `_need`, as in `reserve`
            counts = self._pool.index_counts()
            pages = self._need(rid, node_name, graph_walk, published) + self.footprint(rid) - self.asks[rid]
            mark = self._pass_mark(rid, *counts)
            if pages > mark.room:
                return mark
            # The room kept for the head is never lent. A passer that runs short past this allotment is the newest
            # request holding pages, so preemption takes it first.
            if not self._admit(rid, pages, passing=True):
                # it fit as it asked, but not turned guaranteed
                return PassMark(True, True, self._pass_room(True, True), None, None)
            return None

    def _pass_mark(self, rid: str, filed: int | None = None, taken: int | None = None) -> PassMark:
        """The mark of passing ``rid``, which holds no allotment, so its own room is the room of its class."""
        # as in `room_for`: a guaranteed room counts no lent pages, so every guaranteed passer is of one class
        guaranteed = rid in self._pool.guaranteed
        borrows = guaranteed or self._borrows(rid)
        return PassMark(guaranteed, borrows, self._pass_room(guaranteed, borrows), filed, taken)

    def _pass_room(self, guaranteed: bool, borrows: bool) -> int:
        """The room a passer of this class may take. Pages kept for a waiting request are no room for it. What moves
        could free isn't either while pages are kept, since the passer would take the kept ones first."""
        kept = self._kept_pages()
        return self._class_room(guaranteed, reclaim=not kept, borrows=borrows) - kept

    def _sets_aside(self, rid: str, reserve: bool = True) -> bool:
        """Whether the host has the room ``rid`` needs to be admitted. Sets room for its prompt aside there when it can
        move only to the host and has neither an allotment nor room set aside yet, unless ``reserve`` is False."""
        if rid in self._pool.allotments or self._overrides[rid].rebuildable or rid in self._pool.guaranteed:
            return True
        pool = self._cpu_pool
        if pool is None or rid in pool.reserved:
            return pool is not None
        return (pool.reserve if reserve else pool.can_reserve)(rid, self.asks[rid])

    def _admit(self, rid: str, pages: int, *, passing: bool = False) -> bool:
        """Allot ``rid`` the pages it asks for if they fit. ``passing`` is True from `reserve_past`.
        The queue journals the reservation. Caller holds the lock."""
        def room() -> int:
            return self._pass_mark(rid).room if passing else self.room_for(rid)

        if pages > room():
            return False
        # The host sets room aside for the prompt of a request that can move only there, and `cover_move`
        # grows it page by page. With no room for even that, the request reserves what it grows into.
        flipped_from = None
        if not self._sets_aside(rid):
            flipped_from, pages = self.asks[rid], self.footprint(rid)
            self._flip(rid, pages)
            if pages > room():
                if passing:
                    # it may still fit on the host once it is its turn
                    self._unflip(rid, flipped_from)
                else:
                    # it waits as a guaranteed request from here on, so the other ranks have to know now
                    self._announce_flip(rid, pages)
                return False
        self._reserve(rid, pages, passing)
        self._admitted[rid].flipped_from = flipped_from
        return True

    def _unflip(self, rid: str, asked: int) -> None:
        self._pool.classify(rid, guaranteed=False)
        self.asks[rid] = asked

    def _announce_flip(self, rid: str, pages: int) -> None:
        self._count_guaranteed(rid)
        self._tell(MoveKind.GUARANTEE, rid, pages)

    def _reserve(self, rid: str, pages: int, passed: bool = False) -> None:
        """Allot ``rid`` ``pages``, or grow the allotment it holds by them. The moves still to land for its earmark then
        add nothing. A request on the host has its reload in the allotment, with `KVManager.return_pages` on top."""
        kept = self._kept.pop(rid, 0)
        if rid in self._pool.allotments:
            del self.asks[rid]
            self._stalled.discard(rid)
            admitted = self._admitted[rid]
            admitted.kept, admitted.grown = kept, pages
            self._pool.grow(rid, pages, undoable=True)
        else:
            asked = self.asks.pop(rid)
            returning = self._kv.return_pages(rid, asked) if self._kv.on_host(rid) else None
            self._admitted[rid] = Admitted(asked, returning, passed, kept)
            self._pool.open(rid, pages)
        earmark = self._earmarks.get(rid)
        if earmark is not None:
            earmark.granted = earmark.pages

    def confirm_reserve(self, rid: str) -> int:
        """`Resource.confirm_reserve`. Returns the pages the reservation took: ``rid``'s allotment, or what it grew
        by."""
        with self._lock:
            admitted = self._admitted[rid]
            if admitted.flipped_from is not None:
                admitted.flipped_from = None
                self._announce_flip(rid, self.footprint(rid))
            if self._cpu_pool is not None:
                self._cpu_pool.free_reserved()
            return self._pool.allotments[rid].pages if admitted.grown is None else admitted.grown

    def allotted_for(self, rid: str) -> int:
        """The pages ``rid``'s allotment was made for, or 0 when it holds none."""
        admitted = self._admitted.get(rid)
        if admitted is None:
            return 0
        return self.footprint(rid) if admitted.passed else admitted.asks_again

    def unreserve(self, rid: str) -> None:
        """`Resource.unreserve`"""
        with self._lock:
            admitted = self._admitted[rid]
            kept = admitted.kept
            if admitted.grown is not None:
                # it waits holding its allotment again, for the same shortage
                self.asks[rid] = admitted.grown
                admitted.kept, admitted.grown = 0, None
                self._stalled.add(rid)
                self._pool.undo_growth(rid)
            else:
                self._unreserve(rid)
                if admitted.flipped_from is not None:
                    self._unflip(rid, admitted.flipped_from)
            if kept:
                self._kept[rid] = kept
            if self._check is not None:
                self._check()

    def keep_for(
        self, rid: str, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> None:
        """Keep the pages ``rid`` needs, as far as its room has them now."""
        with self._lock:
            # with no room on the host, it reserves its footprint
            fits = self._sets_aside(rid, reserve=False)
            needs = self._need(rid, node_name, graph_walk, published) if fits else self.footprint(rid)
            self._keep(rid, self.room_for(rid) - self._kept.get(rid, 0), needs)

    def _unreserve(self, rid: str) -> Admitted | None:
        """Take ``rid``'s allotment away, so that it asks again, and return how it was admitted."""
        self._pool.close(rid)
        admitted = self._admitted.pop(rid, None)
        if admitted is not None:
            self.asks[rid] = admitted.asks_again
        self._stalled.discard(rid)
        # a request that holds nothing waits with no room set aside on the host
        if self._cpu_pool is not None and self.unwritten(rid) and not self._kv.on_host(rid):
            self._cpu_pool.unreserve(rid)
        return admitted

    def grew_since(self, mark: RoomMark | PassMark) -> bool:
        """Whether the request ``mark`` refused may fit now: its room has grown, or the index counts have moved.

        A newly filed page can raise its hit. An evictable page of its hit no longer counts against it once another
        request takes that page. A recurrent state the index evicts is no longer asked for. None of these moves the
        room. The counts only rise, so two changes between passes can't cancel out."""
        if self._check is None:
            return self._grew_since(mark)
        # under the lock, so a page freed on the GPU thread between the two reads can't trip it
        with self._lock:
            grew = self._grew_since(mark)
            if not grew and isinstance(mark, RoomMark):
                pages = self._need(mark.rid, mark.node_name, mark.graph_walk, mark.published)
                assert pages > self.room_for(mark.rid), (
                    f"KV {self._name}: {mark.rid} fits now, but nothing `grew_since` reads has moved "
                    "since it didn't, so nothing would admit it"
                )
            return grew

    def _grew_since(self, mark: RoomMark | PassMark) -> bool:
        if isinstance(mark, PassMark):
            # a mark at the pool's size is a holder's, which no room ever reaches
            if mark.room >= self._config.request_pages:
                return False
            room = self._pass_room(mark.guaranteed, mark.borrows)
        else:
            room = self.room_for(mark.rid)
        return room > mark.room or (mark.filed is not None and (mark.filed, mark.taken) != self._pool.index_counts())

    # Room

    def _kept_pages(self) -> int:
        return sum(self._kept.values())

    def room_for(self, rid: str, reclaim: bool = True) -> int:
        """The room ``rid`` may take past what its allotment holds back from borrowers. A guaranteed request that holds
        an allotment takes back what it lends, and past that only the room. Any other takes the room of its class
        (`_class_room`), with what moves could free only when ``reclaim`` and, as in `_pass_room`, while no page is kept
        from it.

        A waiting ``rid`` leaves out the pages kept for older requests that wait here. An older one that waits in
        another resource may be waiting for what ``rid`` holds there, so its pages don't hold ``rid`` back."""
        kept = 0
        if self._kept and rid in self.asks:
            arrival = self._arrival(rid)
            kept = sum(
                pages for other, pages in self._kept.items()
                if self._waits_here(other) and self._arrival(other) < arrival
            )
        allotment = self._pool.allotments.get(rid)
        if rid not in self._pool.guaranteed or allotment is None:
            guaranteed = rid in self._pool.guaranteed
            return self._class_room(
                guaranteed, reclaim and not kept, borrows=guaranteed or self._borrows(rid),
                leaves_growth=allotment is None and not self._oldest(rid),
            ) - kept
        room = self._pool.room()
        # what it lent is its own, so nothing kept for an older request holds it back
        return min(room + self._pool.borrowable, allotment.lends + max(0, room - kept))

    def _class_room(
        self, guaranteed: bool, reclaim: bool = True, *, borrows: bool, leaves_growth: bool = True,
    ) -> int:
        """The room of one class of request that holds no guaranteed allotment. A preemptible one that ``borrows`` also
        takes what guaranteed requests lend, unless one of them waits to take pages back, and one that
        ``leaves_growth`` leaves `_growth_room`. Where moves happen, a guaranteed one counts what moving every
        preemptible request would free, since it can take that back."""
        if not guaranteed:
            lent = self._pool.borrowable if borrows and self._pool.borrowable and not self._taking_back() else 0
            room = self._pool.room() + lent - (self._growth_room() if leaves_growth else 0)
        elif self._pool.lending and reclaim:
            # Under the lock even from `grew_since`, since the GPU thread opens a label in `_streams` during an admit.
            # The room is read under it too, so a page freed between the two reads isn't counted in both.
            with self._lock:
                room = self._pool.room() + self._pool.reclaimable()
        else:
            room = self._pool.room()
        return room

    def _growth_room(self) -> int:
        """The pages running requests take next, left free so that the first one to need its page doesn't preempt the
        request just admitted. One of `_idle_holders` isn't counted, since it may be moved itself. The oldest request
        leaves none, since no preemptible request preempts it."""
        return self._pool.next_pages - sum(self._pool.allotments[rid].next_pages for rid in self._idle_holders())

    def _takes_next(self, rid: str, remaining: int) -> int:
        """The pages ``rid`` takes next past the ``remaining`` ones of its allotment: what one iteration of the loops
        that grow its labels writes, up to its footprint, and none once its reply ended."""
        admitted = self._admitted[rid]
        # Until its first write, `_grows` also counts the cache hits of a request that reserved its whole reply.
        reserved = admitted.asks_again >= self.footprint(rid) or admitted.passed
        if rid in self._ended or (reserved and self.unwritten(rid)):
            return 0
        iteration = sum(
            -(-slots // group.page_size)
            for layout in (self._overrides[rid].kv_layout or {}).values() for _, slots in layout.growth
            for group in self._config.groups
        )
        return min(iteration, max(0, self._grows(rid) - remaining))

    def stop_growing(self, rid: str) -> None:
        with self._lock:
            if rid in self._overrides:
                self._ended.add(rid)
                self._pool.recount(rid)

    def _borrows(self, rid: str) -> bool:
        """Whether preemptible ``rid`` may borrow what guaranteed requests lend: only when a drop can always give the
        pages back. Any other may have to turn guaranteed (`cover_move`), which takes room no one lends, so it is
        measured against that room alone. That holds even when the host has set aside its whole footprint, so the
        host's room never decides whose grant fits."""
        return self._overrides[rid].rebuildable

    def _taking_back(self) -> bool:
        """Whether a guaranteed request waits holding its allotment. Nothing more is lent until it has what it waits
        for, so a borrower that needs another page runs short instead."""
        return any(rid in self._pool.guaranteed and rid in self.asks for rid in self._stalled)

    def allowance(self, rid: str) -> int:
        """The free and evictable pages ``rid`` can take: what its allotment holds back from borrowers, then
        `room_for`. A page it took counts against one or the other, so the sum is right before `Pool.recount` too."""
        return self._pool.held_back(rid) + self.room_for(rid)

    def window_allowance(self, rid: str) -> int:
        """`allowance` for ``rid``'s window cache hits, without what moves could free, which isn't room yet."""
        return self._pool.held_back(rid) + self.room_for(rid, reclaim=False)

    def hit_allowance(self, rid: str) -> int:
        """`allowance` for ``rid``'s cache hits on evictable pages. For a guaranteed request it is `room_for` alone,
        with what it lends and without what moves could free. Its allotment keeps every page its walks write until the
        lease becomes the stream's pages, since a cut leaves the walk to write the cut pages again."""
        return self.allowance(rid) if rid not in self._pool.guaranteed else self.room_for(rid, reclaim=False)

    def unowed_pages(self) -> int:
        """The free and evictable pages that no request is owed or kept."""
        return self._pool.room() - self._kept_pages()

    # Requests that turn guaranteed

    def _guarantee(self, rid: str) -> None:
        """Make ``rid`` guaranteed, since no host has room to set aside for its move."""
        self._pool.classify(rid, guaranteed=True)
        if self._cpu_pool is not None:
            self._cpu_pool.unreserve(rid)

    def _count_guaranteed(self, rid: str) -> None:
        if self._cpu_pool is not None and self.decides:
            self._cpu_pool.count_guaranteed(rid)

    def _flip(self, rid: str, pages: int) -> None:
        """Guarantee ``rid``, which waits for room, so that it asks for its footprint of ``pages``."""
        self._guarantee(rid)
        self.asks[rid] = pages

    def cover_move(self, rid: str, n: int, undoable: bool) -> int:
        """Cover the ``n`` pages ``rid`` is about to take, when no drop here can free it: grow the room the host sets
        aside for it, or guarantee it when the host has no more. Returns how many pages the guarantee is short, in
        which case ``rid`` takes nothing.

        With ``undoable`` it changes nothing, and returns ``n`` when a change was due."""
        if not self._leads or self._overrides[rid].rebuildable or rid in self._pool.guaranteed:
            return 0
        # a lease, and the pages held for a copy from the host, become a stream's pages without a grant
        held = sum(stream.num_held() for stream in self._streams[rid].values())
        reserved = None if self._cpu_pool is None else self._cpu_pool.reserved.get(rid)
        if reserved is not None and held + n <= reserved:
            return 0
        if undoable:
            return n
        if self._cpu_pool is not None and self._cpu_pool.reserve(rid, held + n):
            self._cpu_pool.free_reserved()
            return 0
        grows = self._grows(rid)
        short = grows - self._pool.allotments[rid].remaining - self._pool.room()
        if short > 0:
            return short
        self._guarantee_allotted(rid, grows)
        return 0

    def _grows(self, rid: str) -> int:
        """The pages ``rid`` grows into, which turning it guaranteed puts in its allotment."""
        streams = self._streams[rid].values()
        held = sum(stream.num_held() for stream in streams)
        # a lease's lent pages stay in a guaranteed allotment until the lease becomes the stream's pages
        return max(0, self.footprint(rid) - held) + sum(
            len(stream.lent.intersection(stream.leased())) for stream in streams
        )

    def _guarantee_allotted(self, rid: str, grows: int) -> None:
        """Guarantee ``rid``, which holds an allotment, with every page it ``grows`` into in the allotment."""
        self._guarantee(rid)
        self._count_guaranteed(rid)
        self._pool.cover(rid, grows)

    # Requests that come back

    def asks_again(self, rid: str) -> int:
        """The least ``rid`` asks for once it gives its allotment back, or 0 when it holds none."""
        admitted = self._admitted.get(rid)
        return 0 if admitted is None else admitted.asks_again

    def returning(self, rid: str) -> int | None:
        """The pages ``rid`` may take beyond its reload, or None when its allotment doesn't cover one."""
        admitted = self._admitted.get(rid)
        return None if admitted is None else admitted.returning

    def reload_room(self, rid: str) -> int:
        """The room ``rid``'s reload may take. An allotment made for the reload counts too, less what it keeps past the
        reload. Any other doesn't, since the offload took the pages off it and the reload puts them back."""
        returning = self.returning(rid)
        return self.room_for(rid) if returning is None else self.allowance(rid) - returning

    def land_reload(self, rid: str) -> None:
        """Make ``rid``'s allotment the pages its reload has just brought back and what it may take beyond them."""
        admitted = self._admitted[rid]
        self._pool.cover(rid, admitted.returning)
        admitted.returning = None

    def land_rebuild(self, rid: str) -> None:
        """Forget what ``rid`` returned from its drop with. A window's rebuild takes more pages than the request holds
        after it, which a later move to the host would ask for again."""
        if (admitted := self._admitted.get(rid)) is not None:
            admitted.asks_again = self.footprint(rid) if rid in self._pool.guaranteed else self._prompts[rid]

    # Moving requests off the device

    def ran_short(self, rid: str, pages_short: int, flip: bool) -> None:
        """Record for `preempt` that a grant for ``rid`` was short of ``pages_short`` pages, or, with ``flip``, of the
        pages that turning ``rid`` guaranteed takes."""
        if self.decides:
            room = self.room_for(rid)
            self._ran_short[rid] = ShortGrant(room, room + pages_short, flip)

    def measure_again(self) -> None:
        """Record the room again after a rollback. Otherwise `preempt` would count the pages the rollback gave back as
        released since the grant ran short."""
        for rid, short in self._ran_short.items():
            self._ran_short[rid] = short._replace(room=self.room_for(rid))

    def preempt(
        self, rid: str, pages_short: int, newer: Collection[str] | None, older: Collection[str],
        droppable: Callable[[str], bool],
    ) -> Victims | None:
        """Choose requests to move off the device for ``rid``, whose grant ran short of ``pages_short`` pages, and
        earmark what they free for it.

        ``newer`` are the requests that arrived after ``rid`` and ``older`` those before it, both newest first. Only a
        guaranteed ``rid`` chooses from ``older`` too, and its earmark also takes back what it lent. A victim moves to
        the host if that takes it whole, and is dropped otherwise, once ``droppable`` says its launched steps allow it.
        The room the grant counted goes into ``rid``'s allotment at once, and what the moves free as they land, so its
        next grant after that can't fail.

        No victims when the room covers the grant by now. When no move covers it, ``rid`` waits for what the grant
        needed past its allotment, on the host if that takes it whole and otherwise holding its allotment.

        None when this rank doesn't decide, or when ``newer`` is None, for a request the conductor gave no number.
        """
        if not self.decides or newer is None:
            return None
        with self._lock:
            room = self.room_for(rid)
            short = self._ran_short.pop(rid, ShortGrant(room, pages_short))
            # the room the grant counted when it ran short, as the room has grown or shrunk since
            counted = short.pages - pages_short + room - short.room
            claim = max(0, min(short.pages, counted, room))
            pages_short = short.pages - claim
            victims, asks = None, short.pages
            if pages_short <= 0:
                if not (short.flip and self._pool.borrowable and rid not in self._pool.guaranteed):
                    self._claim(rid, claim)
                    return Victims([], [], [])
                # The grant ran short turning ``rid`` guaranteed (`cover_move`), which a claim can't cover. Turn it
                # guaranteed here if the room allows, which allots every page it grows into. Otherwise it waits for 0
                # pages, only for the room borrowers took.
                grows = self._grows(rid)
                if grows - self._pool.allotments[rid].remaining <= self._pool.room():
                    self._guarantee_allotted(rid, grows)
                    self._tell(MoveKind.GUARANTEE, rid, grows)
                    return Victims([], [], [])
                self._claim(rid, claim)
                asks = 0
            else:
                victims = self._choose(pages_short, self._movers(rid, newer, older, running=True), droppable)
            if victims is None:
                self._wait(rid, asks)
                self._tell(MoveKind.WAIT, rid, asks)
                if self._way_out(rid, self._host_room(), lambda _: False) is Leave.HOST and self._pool.frees([rid]):
                    self._host(rid, [rid])
                    return Victims([rid], [], [], takes_back=self._takes_back(rid))
                return Victims([], [], [], waits=asks, takes_back=self._takes_back(rid), queued=True)
            self._claim(rid, claim)
            return self._earmark(Earmark(rid, max(pages_short, self._pool.allotments[rid].lends), set()), victims)

    def _wait(self, rid: str, pages: int) -> None:
        """Make ``rid``, which holds its allotment, ask for the ``pages`` its grant needed past what the allotment holds
        back. If it is moved while it waits, it returns with those pages as well, since with only one more it would run
        short again at once. A return counts every page its streams hold, lent ones included."""
        allotment = self._pool.allotments[rid]
        lent = sum(len(stream.lent) for stream in self._streams[rid].values())
        # what a guaranteed request lends is in its allotment already
        past = max(0, pages - allotment.lends)
        admitted = self._admitted[rid]
        admitted.asks_again = max(admitted.asks_again, max(allotment.pages, self._pool.held(rid)) + lent + past)
        self.asks[rid] = pages
        self._stalled.add(rid)

    def _claim(self, rid: str, pages: int) -> None:
        """Add the ``pages`` of room a short grant counted to ``rid``'s allotment."""
        # Growing by none would still raise the allotment to what ``rid`` holds, with no move for followers to replay
        if not pages:
            return
        self._pool.grow(rid, pages)
        self._tell(MoveKind.ALLOT, rid, pages)

    def any_stalled(self) -> bool:
        """Whether `make_room` may have a request to move. Read without the lock."""
        return self.decides and self._kv.moves and bool(self._idle_holders())

    def stalled_moves(self, droppable: Callable[[str], bool]) -> StalledMoves:
        """What `make_room` can move. Until this changes, `make_room` gives the same answer for a refusal whose mark
        hasn't changed and whose room hasn't grown."""
        with self._lock:
            host = self._host_room()
            rids = frozenset(rid for rid in self._idle_holders() if self._way_out(rid, host, droppable) is not None)
            return StalledMoves(rids, host, self._pool.frees(rids))

    def make_room(
        self, mark: RoomMark, newer: Collection[str], older: Collection[str], droppable: Callable[[str], bool],
    ) -> Victims | None:
        """Choose requests that wait holding pages, newest first, from those `_movers` lets ``mark.rid`` move, to move
        off the device for ``mark.rid``, a waiting request the room doesn't fit. What they free is kept for it until
        the queue admits it. No victims once the room fits ``mark.rid``, and None when the pool doesn't decide or no
        such moves cover it."""
        if not self.decides:
            return None
        with self._lock:
            stalled = self._movers(mark.rid, newer, older, running=False)
            if not stalled:
                return None
            pages = self._need(mark.rid, mark.node_name, mark.graph_walk, mark.published)
            room = self.room_for(mark.rid)
            if pages <= room:
                return Victims([], [], [])
            victims = self._choose(pages - room, stalled, droppable)
            return None if victims is None else self._earmark(Earmark(mark.rid, pages, set()), victims)

    def _idle_holders(self) -> set[str]:
        """The requests that hold an allotment and don't run: those that wait for a shortage, and those on the host."""
        # `any_stalled` reads both without the lock, so each is copied in one step
        on_host = () if self._cpu_pool is None else tuple(self._cpu_pool.offloaded)
        return self._stalled.union(rid for rid in on_host if rid in self._pool.allotments)

    def _movers(self, rid: str, newer: Collection[str], older: Collection[str], running: bool) -> list[str]:
        """The requests whose moves can make room for ``rid``, newest first, and only those `_idle_holders` names unless
        ``running``. A preemptible request moves newer ones. A guaranteed one moves older ones too, which may hold what
        it lent, but none while it asks to be admitted, since its room already counts what they would free."""
        if rid not in self._pool.guaranteed:
            movers = list(newer)
        elif rid not in self._pool.allotments:
            return []
        else:
            movers = [*newer, *older]
        if running:
            return movers
        idle = self._idle_holders()
        return [other for other in movers if other in idle]

    def _choose(
        self, pages_short: int, candidates: Collection[str], droppable: Callable[[str], bool],
    ) -> Victims | None:
        """The fewest leading requests of ``candidates`` whose moves free ``pages_short`` pages, or None when moving
        all of them that can move frees too little. Caller holds the lock."""
        left = self._host_room()
        ways: dict[str, Leave] = {}
        for other in candidates:
            way = self._way_out(other, left, droppable)
            if way is None:
                continue
            if way is Leave.HOST:
                left -= self._kv.host_pages(other)
            ways[other] = way
            if self._pool.frees(ways) >= pages_short:
                break
        else:
            return None
        victims = list(ways)
        freed = self._pool.frees(victims)
        for victim in list(victims):
            rest = [other for other in victims if other != victim]
            if self._pool.frees(rest) == freed:
                victims = rest
        chosen = {way: [victim for victim in victims if ways[victim] is way] for way in Leave}
        return Victims(chosen[Leave.HOST], chosen[Leave.DROP], chosen[Leave.ASK])

    def _holds(self, rid: str) -> bool:
        allotment = self._pool.allotments.get(rid)
        return (allotment is not None and allotment.remaining > 0) or any(
            stream.pages() or stream.lease for stream in self._streams[rid].values()
        )

    def _host_room(self) -> int:
        return 0 if self._cpu_pool is None else self._cpu_pool.room()

    def _way_out(self, rid: str, host_room: int, droppable: Callable[[str], bool]) -> Leave | None:
        """How a move can take ``rid`` off the device now, with ``host_room`` pages free on the host, or None when none
        can: it holds nothing, its pages can't leave (`KVManager.can_leave`), neither the host nor a drop can take it,
        or it is guaranteed. A guaranteed request that waits holding its allotment with no page written can still give
        that back, which only undoes its admission."""
        unwritten = self.unwritten(rid)
        if not self._holds(rid) or (rid in self._pool.guaranteed and not (unwritten and rid in self._stalled)):
            return None
        if not self._kv.can_leave(rid):
            return None
        if unwritten:
            return Leave.ASK
        pages = self._kv.host_pages(rid)
        if pages is not None and pages <= host_room:
            return Leave.HOST
        return Leave.DROP if droppable(rid) else None

    def unwritten(self, rid: str) -> bool:
        return not any(stream.pages() for stream in self._streams[rid].values())

    def _earmark(self, earmark: Earmark, victims: Victims) -> Victims:
        """Set aside what ``victims`` free for ``earmark.rid``. Caller holds the lock."""
        moving = [*victims.to_host, *victims.to_drop, *victims.to_ask]
        # before `_mark_victims`, which settles what unwritten victims free into what the request lent
        takes_back = self._takes_back(earmark.rid)
        self._tell(MoveKind.EARMARK, earmark.rid, earmark.pages, moving)
        self._mark_victims(earmark, moving)
        self._host(earmark.rid, victims.to_host)
        return victims._replace(takes_back=takes_back)

    def _takes_back(self, rid: str) -> bool:
        """Whether moves made for ``rid`` now take back pages it lent, which come first (`Pool.grow`)."""
        allotment = self._pool.allotments.get(rid)
        return allotment is not None and allotment.lends > 0

    def _mark_victims(self, earmark: Earmark, victims: list[str]) -> None:
        """Earmark what ``victims`` free for ``earmark.rid``. A victim that holds no page of its own gives back its
        allotment at once and asks again."""
        earmark.victims = set(victims)
        for victim in victims:
            self._victims[victim] = earmark
        self._earmarks[earmark.rid] = earmark
        for victim in victims:
            if self.unwritten(victim):
                returns = self._kv.returns_from_host(victim) if self._kv.on_host(victim) else 0
                self.vacate(victim, self._pool.spare(), returns)

    def _host(self, rid: str, victims: list[str]) -> None:
        self._hosted.update(victims)
        if victims:
            self._tell(MoveKind.OFFLOAD, rid, 0, victims)

    def moves_to_host(self, rid: str) -> bool:
        return rid in self._hosted

    def earmarked(self) -> int:
        return sum(earmark.pages for earmark in self._earmarks.values())

    def _forget_earmark(self, rid: str) -> None:
        """Take down ``rid``'s earmark and the room kept for it, once ``rid`` is removed or gives back its allotment,
        since it then asks for more than the earmark was made for. Caller holds the lock."""
        self._kept.pop(rid, None)
        earmark = self._earmarks.pop(rid, None)
        if earmark is not None:
            # its victims run on without being dropped
            for victim in earmark.victims:
                del self._victims[victim]
                self._hosted.discard(victim)

    # When a move lands or a request leaves

    def settle(self, rid: str, freed: int) -> None:
        """Take ``rid`` off the earmark it is a victim of, now that its move or removal made ``freed`` room. The
        request that ran short grows its allotment by that room, up to what its shortage still lacks, and for one that
        waits the room is kept until the queue admits it.

        What the earmark doesn't take is kept for the oldest waiting request, if that arrived before ``rid``."""
        self._hosted.discard(rid)
        earmark = self._victims.pop(rid, None)
        if earmark is not None:
            earmark.victims.discard(rid)
            if not earmark.victims:
                del self._earmarks[earmark.rid]
            if earmark.rid in self.asks or earmark.rid not in self._pool.allotments:
                freed -= self._keep(earmark.rid, freed, earmark.pages)
            else:
                granted = min(earmark.pages - earmark.granted, freed)
                if granted:
                    earmark.granted += granted
                    self._pool.grow(earmark.rid, granted)
                freed -= granted
        if freed > 0 and self.decides and self.asks:
            oldest = min(self.asks, key=self._arrival)
            if self._arrival(oldest) < self._arrival(rid):
                self._keep(oldest, freed, self.asks[oldest])

    def _keep(self, rid: str, pages: int, needs: int) -> int:
        """Keep up to ``pages`` more of the room for ``rid``, which waits for ``needs`` in all, and return how many.
        Only rank 0 keeps room, since it alone admits from it."""
        if not self.decides:
            return 0
        kept = self._kept.get(rid, 0)
        more = max(0, min(pages, needs - kept))
        if more:
            self._kept[rid] = kept + more
        return more

    def vacate(self, rid: str, room: int, returns: int = 0) -> None:
        """Give up ``rid``'s allotment, so that ``rid`` asks again, once a drop or a move to the host has freed its
        pages. ``room`` is `Pool.spare` as it was before the drop or the move, and ``returns`` what ``rid``'s history
        and a page more take, which it asks for if that is more than its `Admitted.asks_again`."""
        admitted = self._unreserve(rid)
        if admitted is not None:
            self.asks[rid] = max(self.asks[rid], returns)
        self._ran_short.pop(rid, None)
        self.settle(rid, self._pool.spare() - room)
        self._forget_earmark(rid)

    @contextmanager
    def removing(self, rid: str) -> Iterator[None]:
        """Take ``rid``'s allotment away, let the caller release its pages, and give the room that makes to the
        request ``rid`` was a victim of. Caller holds the lock."""
        room = self._pool.spare()
        self._pool.close(rid)
        self._admitted.pop(rid, None)
        self.asks.pop(rid, None)
        self._stalled.discard(rid)
        # before the caller's part, so that these are gone even if it raises
        self._pool.classify(rid, guaranteed=False)
        self._prompts.pop(rid, None)
        self._footprints.pop(rid, None)
        try:
            yield
        finally:
            self.settle(rid, self._pool.spare() - room)
            self._forget_earmark(rid)
            self._ran_short.pop(rid, None)
            self._ended.discard(rid)

    # On the other ranks

    def replay(self, kind: MoveKind, rid: str, count: int, victims: list[str]) -> None:
        """Make rank 0's ``kind`` move on ``rid`` in this rank's counts, or raise if the move doesn't fit them."""
        with self._lock:
            if kind == MoveKind.EARMARK:
                # The same filter as rank 0's `_choose`, which can choose a dropped request again once it is
                # allotted pages.
                stale = [victim for victim in victims if victim not in self._streams or not self._holds(victim)]
                if stale:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 earmarked {count} pages for {rid} on victims {victims}, but here "
                        f"{stale} aren't live or hold nothing"
                    )
                self._mark_victims(Earmark(rid, count, set()), victims)
            elif kind in (MoveKind.RESERVE, MoveKind.RESERVE_PAST):
                # a request that holds an allotment asks only for the shortage its WAIT set
                if rid not in self._pool.allotments and (failed := self._ask(rid)) is not None:
                    raise RuntimeError(failed.reason.message)
                if self._sets_aside(rid):
                    self._reserve(rid, count, passed=kind == MoveKind.RESERVE_PAST)
                    if self._cpu_pool is not None:
                        self._cpu_pool.free_reserved()
                else:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 reserved {rid} with host room set aside, and this rank's host has "
                        "no room for it"
                    )
            elif kind == MoveKind.OFFLOAD:
                stale = [victim for victim in victims if victim not in self._streams]
                if stale:
                    raise RuntimeError(f"KV {self._name}: rank 0 moves {victims} to the host, and {stale} left here")
                self._host(rid, victims)
            elif kind == MoveKind.GUARANTEE:
                # Rank 0 journals it only for a request it doesn't guarantee yet: one that asks with no allotment
                # (`_admit`), or one that holds its allotment (`preempt`).
                if rid in self._pool.guaranteed:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 turned {rid} guaranteed, which this rank already guarantees"
                    )
                if rid in self._pool.allotments:
                    self._guarantee_allotted(rid, count)
                else:
                    self._flip(rid, count)
            elif kind == MoveKind.ALLOT:
                if count > 0:
                    self._claim(rid, count)
                else:
                    self._pool.resize(rid, count)
                    self._pool.recount(rid)
            elif kind == MoveKind.WAIT:
                if rid not in self._pool.allotments:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 made {rid} wait holding an allotment, which this rank doesn't hold"
                    )
                self._wait(rid, count)

    # Checks

    def assert_consistent(self) -> None:
        """Check who waits and what is kept for whom against the pool's allotments."""
        assert self._admitted.keys() == self._pool.allotments.keys(), (
            f"{sorted(self._admitted)} were admitted, but {sorted(self._pool.allotments)} hold an allotment"
        )
        for rid in self._victims:
            assert rid not in self._pool.guaranteed, f"{rid} is guaranteed and was chosen as a victim"
        stalled = {rid for rid in self.asks if rid in self._pool.allotments}
        assert stalled == self._stalled, (
            f"`_stalled` lists {sorted(self._stalled)}, but {sorted(stalled)} wait holding an allotment"
        )
        assert self._kept.keys() <= self.asks.keys() and all(self._kept.values()), (
            f"pages are kept as {self._kept}, and only {sorted(self.asks)} wait"
        )
