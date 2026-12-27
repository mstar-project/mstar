"""Decides which requests get a paged KV cache's pages: what each asks for, who has to wait, and who is moved off the
device for whom."""

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from mstar.engine.resources.base import MoveKind
from mstar.engine.resources.step import ASKS, AdmitOutcome, AdmitRuntimeError

if TYPE_CHECKING:
    from mstar.engine.resources.kv.config import KVReqConfig
    from mstar.engine.resources.kv.cpu_page_pool import CPUPagePool
    from mstar.engine.resources.kv.manager import KVManager, PublishedKVInfo


class RoomMark(NamedTuple):
    """A request `reserve` couldn't fit, and what it was measured against: the room, and the pages the
    index had filed and requests had taken out of the evictable set, or None for both when no page the index
    files can lower what the request needs."""
    rid: str
    node_name: str
    graph_walk: str
    published: "PublishedKVInfo | None"
    room: int
    filed: int | None
    taken: int | None


class PassMark(NamedTuple):
    """What `reserve_past` refused a request against: the room of its class less `KVAdmission._kept`, and the index
    counts when a page the index files could still make the request fit. A class is whether the request is guaranteed
    and, for one that isn't, whether it may borrow (`KVAdmission._borrows`). Passers of one class refused against the
    same room share a mark."""
    guaranteed: bool
    borrows: bool
    room: int
    filed: int | None
    taken: int | None


class Victims(NamedTuple):
    """The requests `KVAdmission.preempt` chose to move off the device: to the host, dropped, or, holding no page of
    their own, already given back their allotment to ask again. When no move covers the shortage, ``to_host``
    holds the request that ran short if the host takes it whole, and otherwise ``queued`` is set and ``waits`` is
    the pages it asks the pool for instead: 0 when it waits only for room borrowers took. ``takes_back`` is set
    when the request lends pages, so the moves take back what it lent (`KVAdmission._takes_back`)."""
    to_host: list[str]
    to_drop: list[str]
    to_ask: list[str]
    waits: int = 0
    takes_back: bool = False
    queued: bool = False


class StalledMoves(NamedTuple):
    """The requests that wait holding pages which a move can take now, the host's room, which decides how many
    of them fit there, and the room moving them all would make, which grows when another request lets go of a page
    they share."""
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
    """How a request that holds an allotment was admitted, for when it gives the allotment back.

    ``asks_again`` is the least it asks for then: the pages it asked for, or what its grant needed once it has waited
    for a shortage. An allotment for a request on the host covers its reload, and ``returning`` is set while the
    request returns from the host: the pages it may take beyond its reload. ``passed`` is set for a request admitted
    past a head that doesn't fit, and its allotment then covers its growth too. The rest is for `unreserve` to undo the
    last reservation: ``kept`` is what it took of `KVAdmission._kept`, ``was_passer`` whether the request was in
    `KVAdmission._passers` before it, and ``grown`` the shortage it granted, 0 included, to a request that waited
    holding its allotment, or None when it granted none."""
    asks_again: int
    returning: int | None
    passed: bool
    kept: int
    was_passer: bool
    grown: int | None = None


@dataclass(slots=True)
class Earmark:
    """The pages the moves of ``victims`` add to ``rid``'s allotment, past the room its grant counted, which went in
    when it ran short. ``granted`` counts the pages added so far. For a request that waits, ``pages`` is all it asks
    for, which it takes whole, ``granted`` counts the pages kept for it until then, and ``mark`` is the refusal
    `make_room` chose the victims for."""
    rid: str
    pages: int
    victims: set[str]
    granted: int = 0
    mark: RoomMark | None = None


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
        self._kv, self._name, self._config = kv, kv.name, kv.config
        self._pool, self._lock = kv.pool, kv._lock
        self._streams, self._overrides = kv._streams, kv._overrides
        self._nodes = nodes
        self._leads, self.decides, self._check = leads, decides, check
        # the loops that grow KV on ``nodes`` in a walk this worker runs, set by the worker
        self.local_loops: Collection[str] = frozenset()
        # An allotment covers the labels ``nodes`` open.
        # `asks` holds the pages each waiting request asks for: what `ask` counted for one with no allotment yet,
        #   which its allotment is sized from, or the shortage one that holds its allotment waits on (`_wait`).
        # `_admitted` holds how each request that holds an allotment was admitted.
        # `_footprints` holds each request's `footprint` as it was at intake.
        # `_kept` counts the room kept for `_keeper`, a waiting request that isn't a passer, up to what it asks for:
        #   the pages passers freed while it waited, and the pages moves made for it freed before they covered it.
        #   Requests admitted in order take them first. A returning passer takes only what it needs from them,
        #   and only if it is the oldest asker waiting to return.
        #   They go back to the room when `_keeper` leaves.
        # `_made` names the request whose allotment the last reservation made rather than grew.
        # `_passers` holds the requests admitted past the first one that a drop or a move to the host sent back to
        #   ask again.
        # `_ended` holds the requests whose reply ended, which take no more pages.
        self.asks: dict[str, int] = {}
        self._admitted: dict[str, Admitted] = {}
        self._footprints: dict[str, int] = {}
        self._kept = 0
        self._keeper: str | None = None
        self._made: str | None = None
        self._passers: set[str] = set()
        self._ended: set[str] = set()
        self._pool.takes_next = self._takes_next
        self._oldest: Callable[[str], bool] = lambda _rid: False
        self._oldest_return: Callable[[str], bool] = lambda _rid: False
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
        prompt = overrides.pages(self._nodes, dict.fromkeys(overrides.loop_caps or (), 0), self._config)
        if overrides.reserves_footprint(host_pages=self._cpu_pool is not None):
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

    def _sets_aside(self, rid: str) -> bool:
        """Whether the host has the room ``rid`` needs to be admitted. A request that can move only there, and has
        neither an allotment nor room set aside, gets room for its prompt set aside now."""
        pool = self._cpu_pool
        return (
            rid in self._pool.allotments or self._overrides[rid].rebuildable or rid in self._pool.guaranteed
            or (pool is not None and (rid in pool.reserved or pool.reserve(rid, self.asks[rid])))
        )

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

    def bind_oldest(self, is_oldest: Callable[[str], bool], is_oldest_return: Callable[[str], bool]) -> None:
        self._oldest, self._oldest_return = is_oldest, is_oldest_return

    def reserve(
        self, rid: str, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> RoomMark | None:
        """Allot ``rid`` its prompt, less the cache hits another request holds, or what it returns with
        from a drop or the host, or grow its allotment by the shortage it waits on."""
        with self._lock:
            if rid not in self.asks:
                # the moves `make_room` chose for ``rid`` admitted it (`settle`)
                self._stalled.discard(rid)
                return None
            # read before `_need`, so that a snapshot filed between the two moves the counts past the mark
            counts = self._pool.index_counts()
            pages = self._need(rid, node_name, graph_walk, published)
            if not self._admit(rid, pages):
                if self._fixed_need(rid) is not None:
                    counts = None, None
                if self._keeper not in self.asks and rid not in self._passers:
                    self._keeper = rid
                # read again, since `_admit` may have turned ``rid`` guaranteed, whose room is another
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
        """Allot ``rid`` past the first request in the queue, when what its own admission would take and the
        growth that admission leaves to the room fit in the room less `_kept`."""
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
                return self._pass_mark(rid)
            return None

    def _pass_mark(self, rid: str, filed: int | None = None, taken: int | None = None) -> PassMark:
        """The mark of passing ``rid``, which holds no allotment, so its own room is the room of its class."""
        # as in `room_for`: a guaranteed room counts no lent pages, so every guaranteed passer is of one class
        guaranteed = rid in self._pool.guaranteed
        borrows = guaranteed or self._borrows(rid)
        return PassMark(guaranteed, borrows, self._class_room(guaranteed, passing=True, borrows=borrows), filed, taken)

    def _admit(self, rid: str, pages: int, *, passing: bool = False) -> bool:
        """Allot ``rid`` the pages it asks for if they fit. ``passing`` is True from `reserve_past`.
        Rank 0 journals the reservation and any flip to guaranteed. Caller holds the lock."""
        passed = passing or rid in self._passers
        room = self.room_for(rid, passing=passing)
        if pages > room:
            return False
        # The host sets room aside for the prompt of a request that can move only there, and `cover_move`
        # grows it page by page. With no room for even that, the request reserves what it grows into.
        if not self._sets_aside(rid):
            pages = self.footprint(rid)
            self._flip(rid, pages)
            # the other ranks replay the flip, since it can come passes before the reservation they replay
            self._tell(MoveKind.GUARANTEE, rid, pages)
            room = self.room_for(rid, passing=passing)
            if pages > room:
                return False
        use_kept = not passing and self._return_uses_kept(rid)
        kept = min(self._kept, pages, max(0, pages - (room - self._kept))) if use_kept else None
        self._reserve(rid, pages, passed, kept=kept)
        self._tell(MoveKind.RESERVE, rid, pages)
        return True

    def _reserve(self, rid: str, pages: int, passed: bool = False, *, kept: int | None = None) -> None:
        """Allot ``rid`` ``pages``, or grow the allotment it holds by them, so the moves still to land for an
        earmark ``rid`` holds add nothing. A request on the host is allotted its reload as well, which then leaves
        `KVManager.return_pages` on top of what it holds. Unless given a debit for a returning passer, a request
        admitted in order takes `_kept` first, and `_keeper` takes all of it."""
        if kept is None:
            kept = self._kept if rid == self._keeper else 0 if passed else min(self._kept, pages)
        self._kept -= kept
        was_passer = rid in self._passers
        if rid in self._pool.allotments:
            del self.asks[rid]
            self._stalled.discard(rid)
            admitted = self._admitted[rid]
            admitted.kept, admitted.was_passer, admitted.grown = kept, was_passer, pages
            self._pool.grow(rid, pages, undoable=True)
            self._made = None
        else:
            asked = self.asks.pop(rid)
            returning = self._kv.return_pages(rid, asked) if self._kv.on_host(rid) else None
            self._admitted[rid] = Admitted(asked, returning, passed, kept, was_passer)
            self._pool.open(rid, pages)
            self._made = rid
        self._passers.discard(rid)
        earmark = self._earmarks.get(rid)
        if earmark is not None:
            earmark.granted, earmark.mark = earmark.pages, None

    def unreserve(self, rid: str) -> None:
        """`Resource.unreserve`. When moves that `make_room` chose for ``rid`` admitted it (`settle`), `reserve`
        took nothing, but this still gives back the allotment those moves made. ``rid`` then asks for that room again,
        as any other request does."""
        with self._lock:
            made = self._made == rid
            admitted = self._admitted[rid]
            kept = admitted.kept
            if admitted.was_passer:
                self._passers.add(rid)
            if admitted.grown is not None:
                # it waits holding its allotment again, for the same shortage
                self.asks[rid] = admitted.grown
                admitted.kept, admitted.was_passer, admitted.grown = 0, False, None
                self._stalled.add(rid)
                self._pool.undo_growth(rid)
            else:
                self._unreserve(rid)
            # Give the debit back to the keeper, or keep it for ``rid`` if it waits in order and the keeper left.
            self._keep(self._keeper if self._keeper in self.asks else rid, kept)
            if self._check is not None:
                self._check()
            # 1 when the last reservation made the allotment, which `Engine._journal` then cancels
            self._tell(MoveKind.UNRESERVE, rid, int(made))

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

    def _guarantee(self, rid: str) -> None:
        """Make ``rid`` guaranteed, since no host has room to set aside for its move."""
        self._pool.classify(rid, guaranteed=True)
        if self._cpu_pool is not None:
            self._cpu_pool.unreserve(rid)
            if self.decides:
                self._cpu_pool.count_guaranteed(rid)

    def _flip(self, rid: str, pages: int) -> None:
        """Guarantee ``rid``, which waits for room, so that it asks for its footprint of ``pages``."""
        self._guarantee(rid)
        self.asks[rid] = pages

    def cover_move(self, rid: str, n: int, undoable: bool) -> int:
        """Grow the room the host sets aside for ``rid``, a request no drop here can free, by the ``n`` pages it is
        about to take, or guarantee ``rid`` when the host has no room for them. Returns the pages its guarantee is
        short of, before which ``rid`` takes nothing.

        ``undoable`` changes neither, as `KVManager.grant` with it evicts nothing, and returns ``n`` when one was
        due."""
        if not self._leads or self._overrides[rid].rebuildable or rid in self._pool.guaranteed:
            return 0
        # a lease, and the pages held for a copy from the host, become a stream's pages without a grant
        held = sum(
            len(stream.pages()) + len(stream.leased()) + len(stream.hold or ())
            for stream in self._streams[rid].values()
        )
        reserved = None if self._cpu_pool is None else self._cpu_pool.reserved.get(rid)
        if reserved is not None and held + n <= reserved:
            return 0
        if undoable:
            return n
        if self._cpu_pool is not None and self._cpu_pool.reserve(rid, held + n):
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
        held = sum(len(stream.pages()) + len(stream.leased()) + len(stream.hold or ()) for stream in streams)
        # a lease's lent pages stay in a guaranteed allotment until `PrefixCache.convert` takes them off
        return max(0, self.footprint(rid) - held) + sum(
            len(stream.lent.intersection(stream.leased())) for stream in streams
        )

    def _guarantee_allotted(self, rid: str, grows: int) -> None:
        """Guarantee ``rid``, which holds an allotment, with every page it ``grows`` into in the allotment."""
        self._guarantee(rid)
        self._pool.cover(rid, grows)

    def grew_since(self, mark: RoomMark | PassMark) -> bool:
        """A newly filed page can raise a waiting request's hit, a hit page another request
        takes from the evictable set comes out of that request's allotment, not this one's, and a
        recurrent state that is evicted is no longer asked for. None of these moves the room, so the
        index counts them. The counts only rise, so two changes between passes can't cancel out. A
        request that moves admitted (`settle`) asks for nothing more."""
        if self._check is None:
            return self._grew_since(mark)
        # under the lock, so a page freed on the GPU thread between the two reads can't trip it
        with self._lock:
            grew = self._grew_since(mark)
            if not grew and isinstance(mark, RoomMark) and mark.rid in self.asks:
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
            # pages kept for a waiting request are no room for a passer
            room = self._class_room(mark.guaranteed, passing=True, borrows=mark.borrows)
        elif mark.rid not in self.asks:
            return True
        else:
            room = self.room_for(mark.rid)
        return room > mark.room or (mark.filed is not None and (mark.filed, mark.taken) != self._pool.index_counts())

    def _return_uses_kept(self, rid: str) -> bool:
        return self.decides and rid in self._passers and rid in self.asks and self._oldest_return(rid)

    def room_for(self, rid: str, passing: bool = False, reclaim: bool = True) -> int:
        """The room ``rid`` may take past what its allotment holds back from borrowers. A guaranteed request that holds
        an allotment takes back what it lends, and past it only the room. Any other request takes the room of its
        class, with what moves could free only when ``reclaim``. ``passing``, or ``rid`` returning past the first
        request unless it is the oldest asker holding back the queue, leaves out `_kept`."""
        passing = passing or (rid in self._passers and not self._return_uses_kept(rid))
        allotment = self._pool.allotments.get(rid)
        if rid not in self._pool.guaranteed or allotment is None:
            guaranteed = rid in self._pool.guaranteed
            return self._class_room(
                guaranteed, passing, reclaim, borrows=guaranteed or self._borrows(rid),
                leaves_growth=allotment is None and not self._oldest(rid),
            )
        room = self._pool.room()
        return min(room + self._pool.borrowable, allotment.lends + max(0, room)) - (self._kept if passing else 0)

    def _class_room(
        self, guaranteed: bool, passing: bool, reclaim: bool = True, *, borrows: bool, leaves_growth: bool = True,
    ) -> int:
        """`room_for` a request that holds no guaranteed allotment. A preemptible request that ``borrows`` (`_borrows`)
        also borrows what guaranteed requests lend, unless one of them waits to take pages back. One that
        ``leaves_growth`` leaves `_growth_room`. Where moves happen, a guaranteed request that asks to be admitted
        counts what moving every preemptible request would free, since it can take that back."""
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
        return room - (self._kept if passing else 0)

    def _growth_room(self) -> int:
        """The pages running requests take next. With them taken, the first one to need its page would preempt the
        newest request, usually the one just admitted. The oldest request leaves none, since it isn't preempted for
        another preemptible one. A request that waits holding pages isn't counted, since it may be moved for the one
        that asks."""
        return self._pool.next_pages - sum(self._pool.allotments[rid].next_pages for rid in self._stalled)

    def _takes_next(self, rid: str, remaining: int) -> int:
        """The pages ``rid`` takes next past the ``remaining`` ones of its allotment: what one iteration of the loops
        that grow its labels writes, up to its footprint, and none once its reply ended."""
        admitted = self._admitted[rid]
        # Until its first write, `_grows` also counts the cache hits of a request that reserved its whole reply.
        reserved = admitted.asks_again >= self.footprint(rid) or (admitted.passed and not admitted.was_passer)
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
        measured against that room alone, and what it asks for never counts lent pages. A host reservation that covers
        its footprint doesn't make it borrow, so the host's room never decides whose grant fits."""
        return self._overrides[rid].rebuildable

    def _taking_back(self) -> bool:
        """Whether a guaranteed request waits holding its allotment. Nothing more is lent until it has what it waits
        for, so a borrower that needs another page runs short instead, and moves newer requests or waits where
        `make_room` can move it."""
        return any(rid in self._pool.guaranteed and rid in self.asks for rid in self._stalled)

    def allowance(self, rid: str) -> int:
        """Pages ``rid`` can take from free and evictable pages: what its allotment holds back from borrowers,
        then `room_for`. Until `Pool.recount` runs, a page taken lowers the room instead of
        ``remaining``, so the allowance is the same before and after `Pool.recount`."""
        return self._pool.held_back(rid) + self.room_for(rid)

    def window_allowance(self, rid: str) -> int:
        """Pages ``rid``'s window cache hits may take: what its allotment holds back from borrowers, then
        `room_for` without what moves could free (which isn't room yet). Equal to `allowance` for a preemptible
        request, and to ``taken_back + hit_allowance`` for a guaranteed one."""
        return self._pool.held_back(rid) + self.room_for(rid, reclaim=False)

    def hit_allowance(self, rid: str) -> int:
        """The pages ``rid``'s cache hits on evictable pages may take: `allowance`, or for a guaranteed request
        `room_for` alone, without what moves could free, which isn't room yet. Its allotment keeps every page the
        request's walks write until its lease is converted, since a cut leaves the walk to write the cut pages
        again."""
        return self.allowance(rid) if rid not in self._pool.guaranteed else self.room_for(rid, reclaim=False)

    def unowed_pages(self) -> int:
        """The free and evictable pages that no request is owed or kept."""
        return self._pool.room() - self._kept

    # What the manager reads of a request it admitted

    def allotted_for(self, rid: str) -> int:
        """The pages ``rid``'s allotment was made for, or 0 when it holds none."""
        admitted = self._admitted.get(rid)
        if admitted is None:
            return 0
        return self.footprint(rid) if admitted.passed else admitted.asks_again

    def asks_again(self, rid: str) -> int:
        """The least ``rid`` asks for once it gives its allotment back, or 0 when it holds none."""
        admitted = self._admitted.get(rid)
        return 0 if admitted is None else admitted.asks_again

    def returning(self, rid: str) -> int | None:
        """The pages ``rid`` may take beyond its reload, or None when its allotment doesn't cover one."""
        admitted = self._admitted.get(rid)
        return None if admitted is None else admitted.returning

    def reload_room(self, rid: str) -> int:
        """The room ``rid``'s reload may take: its allotment as well when it was allotted for the reload, less what
        it keeps past the reload, and otherwise the room alone, since the offload took the pages off the allotment
        and the reload puts them back."""
        returning = self.returning(rid)
        return self.room_for(rid) if returning is None else self.allowance(rid) - returning

    def land_reload(self, rid: str) -> None:
        """Count the pages ``rid``'s reload has just brought back. The allotment then covers them and what the request
        may take beyond them."""
        admitted = self._admitted[rid]
        self._pool.cover(rid, admitted.returning)
        admitted.returning = None

    def earmarked(self) -> int:
        return sum(earmark.pages for earmark in self._earmarks.values())

    def ran_short(self, rid: str, pages_short: int, flip: bool) -> None:
        """Record for `preempt` that a grant for ``rid`` was short of ``pages_short`` pages, or, with ``flip``, of the
        pages that turning ``rid`` guaranteed takes."""
        if self.decides:
            room = self.room_for(rid)
            self._ran_short[rid] = ShortGrant(room, room + pages_short, flip)

    def measure_again(self) -> None:
        """Record the room again after a rollback. Otherwise `preempt` would count the pages the rollback gave back as
        released since a grant ran short. Run row by row, that grant's row has already rolled back on its own."""
        for rid, short in self._ran_short.items():
            self._ran_short[rid] = short._replace(room=self.room_for(rid))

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
        """`_need` for a request whose need no page the index files can lower, or None."""
        if rid in self._pool.allotments:
            return self.asks[rid]
        if rid in self._pool.guaranteed and not self._kv.on_host(rid):
            # A guaranteed request takes no cache hit off its allotment, since the request holding a hit page can
            # release it and the index evict it before the lease.
            return self.asks[rid]
        return None

    def preempt(
        self, rid: str, pages_short: int, newer: Collection[str] | None, older: Collection[str],
        droppable: Callable[[str], bool],
    ) -> Victims | None:
        """Choose requests that arrived after ``rid``, ``newer``, newest first, to move off the device for ``rid``'s
        shortage of ``pages_short`` pages, and earmark what they free for ``rid``. A guaranteed ``rid`` also chooses
        from ``older``, the requests that arrived before it, newest first (`_movers`), and its earmark takes back
        everything it lent that the moves free. The room its grant counted goes into its allotment with them, so its
        next grant can't fail. A victim the host can take whole moves there, and any other is dropped, once
        ``droppable`` says its launched steps allow it.

        Returns the victims, or none once the room covers its grant. In a pool that lends, a grant that ran short
        turning ``rid`` guaranteed (`cover_move`) is covered only once ``rid`` is guaranteed, which happens here when
        the room covers it. When no move covers the shortage, ``rid`` asks for every page its grant needed past its
        allotment. It moves itself to the host when the host takes it whole, as main's offload-and-hold does, and
        returns once its history and those pages fit. Otherwise it keeps its allotment and waits for them once the
        runner asks again.
        None when the pool doesn't decide or ``newer`` is None, as it is for a request the conductor gave no number.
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
                # A claim can't cover a flip. Turn guaranteed here if the room covers it, which allots every page
                # ``rid`` grows into, so nothing is claimed first. Otherwise wait for 0 pages, only for the room
                # borrowers took.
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
                pages = self._kv.host_pages(rid)
                fits = pages is not None and pages <= self._cpu_pool.room()
                if fits and self._movable(rid) and self._pool.frees([rid]):
                    self._host(rid, [rid])
                    return Victims([rid], [], [], takes_back=self._takes_back(rid))
                return Victims([], [], [], waits=asks, takes_back=self._takes_back(rid), queued=True)
            self._claim(rid, claim)
            return self._earmark(Earmark(rid, max(pages_short, self._pool.allotments[rid].lends), set()), victims)

    def _wait(self, rid: str, pages: int) -> None:
        """Make ``rid``, which holds its allotment, ask for the ``pages`` its grant needed past what the allotment holds
        back. Any move of ``rid`` from here on returns it with those of them past the allotment, since back with a page
        alone it would run short again at once. A return counts every page its streams hold, lent ones included. The
        pages a guaranteed request lends are inside its allotment, so it still returns with its footprint."""
        allotment = self._pool.allotments[rid]
        lent = sum(len(stream.lent) for stream in self._streams[rid].values())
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
        """Whether a request waits holding its allotment in a pool that decides, as `make_room` needs. Read without
        the lock."""
        return self.decides and bool(self._stalled)

    def stalled_moves(self, droppable: Callable[[str], bool]) -> StalledMoves:
        """What `make_room` can move. It chooses no differently for a refusal whose mark is the same until this
        changes."""
        with self._lock:
            host = 0 if self._cpu_pool is None else self._cpu_pool.room()
            rids = set()
            for rid in self._stalled:
                if not (self._holds(rid) and self._movable(rid)):
                    continue
                pages = self._kv.host_pages(rid)
                if self.unwritten(rid) or (pages is not None and pages <= host) or droppable(rid):
                    rids.add(rid)
            return StalledMoves(frozenset(rids), host, self._pool.frees(rids))

    def make_room(
        self, mark: RoomMark, newer: Collection[str], older: Collection[str], droppable: Callable[[str], bool],
    ) -> Victims | None:
        """Choose requests that wait holding pages, newest first, from those `_movers` lets ``mark.rid`` move, to move
        off the device for ``mark.rid``, a waiting request the room doesn't fit, and earmark what they free for it. It
        takes that room as their moves land, once the room covers all it asks for. No victims once the room fits
        ``mark.rid``, and None when the pool doesn't decide, ``mark.rid`` no longer asks, or no such moves cover it."""
        if not self.decides:
            return None
        with self._lock:
            stalled = self._movers(mark.rid, newer, older, running=False)
            if not stalled or mark.rid not in self.asks:
                return None
            pages = self._need(mark.rid, mark.node_name, mark.graph_walk, mark.published)
            room = self.room_for(mark.rid)
            if pages <= room:
                return Victims([], [], [])
            victims = self._choose(pages - room, stalled, droppable)
            return None if victims is None else self._earmark(Earmark(mark.rid, pages, set(), mark=mark), victims)

    def _movers(self, rid: str, newer: Collection[str], older: Collection[str], running: bool) -> list[str]:
        """The requests whose moves can make room for ``rid``, newest first, only those that wait holding pages unless
        ``running``. A preemptible request moves newer ones. A guaranteed request takes back from older ones too,
        since any of them may hold what it lent, and one that asks to be admitted moves none, since its room already
        counts what they would free."""
        if rid not in self._pool.guaranteed:
            movers = list(newer)
        elif rid not in self._pool.allotments:
            return []
        else:
            movers = [*newer, *older]
        return movers if running else [other for other in movers if other in self._stalled]

    def _choose(
        self, pages_short: int, candidates: Collection[str], droppable: Callable[[str], bool],
    ) -> Victims | None:
        """The fewest leading requests of ``candidates`` whose moves free ``pages_short`` pages, or None when moving
        every one a move can take frees less. Caller holds the lock."""
        left = 0 if self._cpu_pool is None else self._cpu_pool.room()
        hosted, asking = set(), set()
        victims: list[str] = []
        for other in candidates:
            if not self._holds(other):
                continue
            if not self._movable(other):
                continue
            if self.unwritten(other):
                asking.add(other)
            elif (pages := self._kv.host_pages(other)) is not None and pages <= left:
                left -= pages
                hosted.add(other)
            elif not droppable(other):
                continue
            victims.append(other)
            if self._pool.frees(victims) >= pages_short:
                break
        else:
            return None
        freed = self._pool.frees(victims)
        for victim in list(victims):
            rest = [other for other in victims if other != victim]
            if self._pool.frees(rest) == freed:
                victims = rest
        return Victims(
            [victim for victim in victims if victim in hosted],
            [victim for victim in victims if victim not in hosted and victim not in asking],
            [victim for victim in victims if victim in asking],
        )

    def _earmark(self, earmark: Earmark, victims: Victims) -> Victims:
        """Set aside what ``victims`` free for ``earmark.rid``. Caller holds the lock."""
        moving = [*victims.to_host, *victims.to_drop, *victims.to_ask]
        # before `_mark_victims`, which settles what unwritten victims free into what the request lent
        takes_back = self._takes_back(earmark.rid)
        # A waiting request takes the room whole once it covers all it asks for (`settle`), so the other ranks replay
        # its earmark with what it asks for, and then rank 0's reservation.
        kind = MoveKind.RESERVE if earmark.rid in self.asks else MoveKind.EARMARK
        self._tell(kind, earmark.rid, earmark.pages, moving)
        self._mark_victims(earmark, moving)
        self._host(earmark.rid, victims.to_host)
        return victims._replace(takes_back=takes_back)

    def _takes_back(self, rid: str) -> bool:
        """Whether moves made for ``rid`` now take back pages it lent. A guaranteed request that lends nothing runs
        short only past its footprint, and the pages the moves free go first to what it lent (`Pool.grow`)."""
        allotment = self._pool.allotments.get(rid)
        return allotment is not None and allotment.lends > 0

    def _mark_victims(self, earmark: Earmark, victims: list[str]) -> None:
        """Earmark what ``victims`` free for ``earmark.rid``. A victim that holds no page of its own gives back its
        allotment at once and asks again."""
        earmark.victims = set(victims)
        for victim in victims:
            self._victims[victim] = earmark
        previous = self._earmarks.get(earmark.rid)
        if previous is not None and earmark.mark is not None:
            # what `_kept` already keeps for the request counts toward the new earmark too
            earmark.granted = previous.granted
        self._earmarks[earmark.rid] = earmark
        for victim in victims:
            if self.unwritten(victim):
                self.vacate(victim, self._pool.spare())

    def _host(self, rid: str, victims: list[str]) -> None:
        self._hosted.update(victims)
        if victims:
            self._tell(MoveKind.OFFLOAD, rid, 0, victims)

    def moves_to_host(self, rid: str) -> bool:
        return rid in self._hosted

    def _forget_earmark(self, rid: str) -> None:
        """Take down ``rid``'s earmark, and the room `_kept` keeps for it, once ``rid`` is removed or gives back its
        allotment. A request that asks again then asks for what its move recorded, not the shortage the earmark
        holds. Caller holds the lock."""
        if rid == self._keeper:
            self._keeper, self._kept = None, 0
        earmark = self._earmarks.pop(rid, None)
        if earmark is not None:
            # its victims run on without being dropped
            for victim in earmark.victims:
                del self._victims[victim]
                self._hosted.discard(victim)

    def _holds(self, rid: str) -> bool:
        allotment = self._pool.allotments.get(rid)
        return (allotment is not None and allotment.remaining > 0) or any(
            stream.pages() or stream.lease for stream in self._streams[rid].values()
        )

    def _movable(self, rid: str) -> bool:
        """Whether a move can take ``rid`` as soon as it is chosen: its pages can leave the device
        (`KVManager.can_leave`), and it isn't guaranteed, unless it waits holding its allotment with no page written,
        when moving it only undoes its admission."""
        if rid in self._pool.guaranteed and not (rid in self._stalled and self.unwritten(rid)):
            return False
        return self._kv.can_leave(rid)

    def unwritten(self, rid: str) -> bool:
        return not any(stream.pages() for stream in self._streams[rid].values())

    def settle(self, rid: str, freed: int, admitted: Admitted | None = None) -> None:
        """Take ``rid`` off the earmark it is a victim of, now that its move or removal made ``freed`` room, and
        grow the allotment of the request that ran short by that room, up to what its shortage still lacks. A
        victim that asks again at once is then measured against the room without it. A waiting request the moves
        were for takes the room as soon as it covers all it asks for, before a victim can take it back, and the moves
        that land after that add nothing. Until then, `_kept` keeps the room for it, up to what it asks for. It waits
        holding that room until it starts, so an older request can move it.

        When ``rid`` passed the first request in the queue, `_kept` also keeps what the earmark doesn't take for
        `_keeper`. ``admitted`` is ``rid``'s record if it was taken away already."""
        self._hosted.discard(rid)
        earmark = self._victims.pop(rid, None)
        if earmark is not None:
            earmark.victims.discard(rid)
            if not earmark.victims:
                del self._earmarks[earmark.rid]
            if earmark.rid in self.asks:
                # measured again, as a victim's move can make the pages a hit took for nothing evictable
                mark = earmark.mark
                pages = earmark.pages if mark is None else self._need(
                    mark.rid, mark.node_name, mark.graph_walk, mark.published,
                )
                kept = self._keep(earmark.rid, min(pages - earmark.granted, freed))
                earmark.granted += kept
                freed -= kept
                # Rank 0 alone admits it, since another rank can hold other room as the move lands there, as when a
                # window's commit frees pages at another point of the step. The engine journals the move ahead of the
                # admit.
                if self.decides and self._admit(earmark.rid, pages):
                    self._stalled.add(earmark.rid)
            else:
                granted = min(earmark.pages - earmark.granted, freed)
                if granted:
                    earmark.granted += granted
                    self._pool.grow(earmark.rid, granted)
                freed -= granted
        admitted = admitted or self._admitted.get(rid)
        if admitted is not None and admitted.passed:
            self._keep(self._keeper, freed)

    def _keep(self, rid: str | None, pages: int) -> int:
        """Keep up to ``pages`` more of the room for waiting ``rid``, up to what it asks for, and return how many.
        ``rid`` takes over the room kept for another request. Only a request waiting in order can be the keeper."""
        if pages <= 0 or rid not in self.asks or rid in self._passers:
            return 0
        if rid != self._keeper:
            self._keeper, self._kept = rid, min(self._kept, self.asks[rid])
        kept = max(0, min(pages, self.asks[rid] - self._kept))
        self._kept += kept
        return kept

    def vacate(self, rid: str, room: int) -> None:
        """Give up ``rid``'s allotment, so that ``rid`` asks again, once a drop or a move to the host has freed its
        pages. ``room`` is `Pool.spare` as it was before the drop or the move."""
        admitted = self._unreserve(rid)
        if admitted is not None and admitted.passed:
            self._passers.add(rid)
        self._ran_short.pop(rid, None)
        self.settle(rid, self._pool.spare() - room, admitted)
        self._forget_earmark(rid)

    @contextmanager
    def removing(self, rid: str) -> Iterator[None]:
        """Take ``rid``'s allotment away, let the caller release its pages, and give the room that makes to the
        request ``rid`` was a victim of. Caller holds the lock."""
        room = self._pool.spare()
        self._pool.close(rid)
        admitted = self._admitted.pop(rid, None)
        self.asks.pop(rid, None)
        self._stalled.discard(rid)
        # before the caller's part, since the handle is used again even if that raises
        self._pool.classify(rid, guaranteed=False)
        self._footprints.pop(rid, None)
        yield
        self.settle(rid, self._pool.spare() - room, admitted)
        self._forget_earmark(rid)
        self._ran_short.pop(rid, None)
        self._passers.discard(rid)
        self._ended.discard(rid)

    def replay(self, kind: MoveKind, rid: str, count: int, victims: list[str]) -> None:
        """Make rank 0's ``kind`` move on ``rid`` in this rank's counts, or raise if the move doesn't fit them."""
        with self._lock:
            if kind in (MoveKind.EARMARK, MoveKind.RESERVE):
                # The same filter as rank 0's `_choose`, which can choose a dropped request again once it is
                # allotted pages.
                stale = [victim for victim in victims if victim not in self._streams or not self._holds(victim)]
                if stale or (kind == MoveKind.EARMARK and rid not in self._pool.allotments):
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 earmarked {count} pages for {rid} on victims {victims}, but here "
                        f"{stale} aren't live or hold nothing, or {rid} holds no allotment"
                    )
            if kind == MoveKind.EARMARK:
                self._mark_victims(Earmark(rid, count, set()), victims)
            elif kind == MoveKind.RESERVE:
                # a request that holds an allotment asks only for the shortage its WAIT set
                if rid not in self._pool.allotments and (failed := self._ask(rid)) is not None:
                    raise RuntimeError(failed.reason.message)
                if victims:
                    # rank 0's `make_room`, whose reservation rank 0 journals once the moves of ``victims`` cover it
                    self._mark_victims(Earmark(rid, count, set()), victims)
                elif self._sets_aside(rid):
                    self._reserve(rid, count)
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
            elif kind == MoveKind.UNRESERVE:
                if rid not in self._pool.allotments:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 gave back {rid}'s allotment, which this rank doesn't hold"
                    )
                self.unreserve(rid)
            elif kind == MoveKind.GUARANTEE:
                # Rank 0 journals it only for a request it doesn't guarantee yet: one that asks with no allotment
                # (`_admit`), or one that holds its allotment (`preempt`).
                if rid in self._pool.guaranteed:
                    raise RuntimeError(
                        f"KV {self._name}: rank 0 turned {rid} guaranteed, which this rank already guarantees"
                    )
                if rid in self._pool.allotments:
                    # `preempt` turned a request that holds an allotment guaranteed, with ``count`` pages to grow into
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

    def assert_consistent(self) -> None:
        """Check who waits and what is kept for whom against the pool's allotments."""
        assert self._admitted.keys() == self._pool.allotments.keys(), (
            f"{sorted(self._admitted)} were admitted, but {sorted(self._pool.allotments)} hold an allotment"
        )
        for rid in self._victims:
            assert rid not in self._pool.guaranteed, f"{rid} is guaranteed and was chosen as a victim"
        stalled = {rid for rid in self.asks if rid in self._pool.allotments}
        assert stalled <= self._stalled <= self._pool.allotments.keys(), (
            f"`_stalled` lists {sorted(self._stalled)}, but {sorted(stalled)} wait holding "
            f"and {sorted(self._pool.allotments)} hold an allotment"
        )
        assert self._kept >= 0
        assert not self._kept or (
            self._keeper in self.asks and self._keeper not in self._passers
            and self._kept <= self.asks[self._keeper]
        ), (
            f"`_kept` keeps {self._kept} pages for {self._keeper}, which asks for "
            f"{self.asks.get(self._keeper)} and {'passed' if self._keeper in self._passers else 'waits in order'}"
        )
