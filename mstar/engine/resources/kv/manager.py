import logging
import os
import threading
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass, field, replace
from itertools import islice, takewhile
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.resources.base import (
    AttentionResource,
    CachedPrefix,
    CGSlotSpec,
    EngineResourceInfo,
    KeyedWalks,
    MoveKind,
    PublishedInfo,
    Rebuild,
    Residency,
    StepAllowance,
)
from mstar.engine.resources.corrections import Correction, HeldCorrections
from mstar.engine.resources.kv.addressing import KVPlanState, WriteAddressing
from mstar.engine.resources.kv.admission import KVAdmission, PassMark, RoomMark
from mstar.engine.resources.kv.arena import PageArena, new_page_arena
from mstar.engine.resources.kv.cache import GroupPages, KVCache, held_pages, on_pages
from mstar.engine.resources.kv.config import (
    KVGroup,
    KVLayout,
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    RetentionPolicy,
    StreamLayout,
)
from mstar.engine.resources.kv.cpu_page_pool import CPUPagePool, PageCopies
from mstar.engine.resources.kv.format import KV_FORMATS, PlainKV
from mstar.engine.resources.kv.host_writes import HostWrite, HostWrites
from mstar.engine.resources.kv.keys import fingerprint, page_key
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    row_on_sink,
    segment_on_sink,
)
from mstar.engine.resources.kv.planner import KVPlanner
from mstar.engine.resources.kv.pool import Pool
from mstar.engine.resources.kv.prefix_cache import PrefixCache
from mstar.engine.resources.kv.prefix_index import PrefixIndex
from mstar.engine.resources.kv.stream import CacheStream, HostCopy, LabelToStream, Lease, PrefixChain, SpanCursor
from mstar.engine.resources.kv.transfer import KVTransferInfo, KVTransferManager, TransferEngineInfo
from mstar.engine.resources.step import (
    ADMIT_OK,
    AdmitFailedReason,
    AdmitOutcome,
    AdmitRuntimeError,
    AllocationFailed,
    RequestOffloading,
    Segment,
    SettingValue,
    StepContext,
)
from mstar.utils.client_errors import client_error_text
from mstar.utils.logging_config import REQUEST_LOGGER
from mstar.utils.profiler import PhaseLaps

if TYPE_CHECKING:
    from mstar.engine.resources.context_parallel import ContextParallel
    from mstar.engine.resources.kv.resident import KVResidentTables
    from mstar.engine.resources.resident import (
        CapturedResidentStep,
        ResidentPlan,
        ResidentPlanner,
        ResidentWrites,
    )
    from mstar.engine.resources.spec import NodeResourceSpec

logger = logging.getLogger(__name__)
# each request's admission line, off unless `MSTAR_LOG_REQUESTS=1` or DEBUG turns it on
request_log = logging.getLogger(REQUEST_LOGGER)

# Off by default: `assert_pages_conserved` walks every stream of every live
# request after each admit, commit, reset and remove, and after each change to
# an admitted request's pages.
_DEBUG_ASSERTS = os.environ.get("MSTAR_KV_DEBUG_ASSERTS", "0") == "1"

# Off by default: fills the pages of every grant with NaN and waits for it, to
# find a place that `clear_grants` misses.
_POISON_PAGES = os.environ.get("MSTAR_KV_POISON_FREE_PAGES", "0") == "1"


class KVPageCounts(NamedTuple):
    used: int
    total: int
    # pages the prefix index names; some may also be in ``used`` by a request
    cached: int
    # pages guaranteed requests lent that aren't free
    lent: int


class Reservation(NamedTuple):
    """The pages an admit acquired for one stream's group in one grant, the arena's trail before that admit, and
    how many of the pages the request had taken back, all of which `KVManager.rollback_admit` puts back."""
    rid: int
    label: str
    group: int
    pages: list[int]
    trail: tuple[int, int] | None
    took_back: int = 0


class HostCover(NamedTuple):
    """The host reservation ``rid`` held before an admit's `KVAdmission.cover_move` grew it, None for no reservation,
    which `KVManager.rollback_admit` puts back."""
    rid: int
    before: int | None


class Dropped(NamedTuple):
    """A dropped request until its rebuild lands: the pages it asks to return with, and the tokens its
    laid-out label held, which its rebuild must write again."""
    returns: int
    held: int


@dataclass
class ClaimedStream:
    """A stream an in-progress offload has taken ownership of, and the state
    its host copy was made from."""
    label: str
    # a copy of the stream's pages and lengths in each group (`CacheStream.groups`)
    groups: tuple[GroupPages, ...]
    position: int
    protected_prefix: int
    # the chain's keys for the pages below its cursor, not yet rooted
    keys: list[bytes]


@dataclass
class KVSequenceInfo:
    seq_len: int
    # for tracking KV cache
    latest_kv_transfer_info: KVTransferInfo | None
    page_indices: list[int] = field(default_factory=list)
    reset_generation: int | None = None


@dataclass
class PublishedKVInfo(PublishedInfo):
    # {rank -> {label: SequenceInfo}}
    info: dict[int, dict[str, KVSequenceInfo]] = field(default_factory=dict)
    world_size: int = 1

    @classmethod
    def build_for_rank(
        cls, rank: int, world_size: int,
        seq_info: dict[str, KVSequenceInfo]
    ):
        return cls(
            info={rank: seq_info},
            world_size=world_size
        )

    def update(self, other: "PublishedKVInfo"):
        for key, val in other.info.items():
            if key not in self.info:
                self.info[key] = val
                continue
            self.info[key] = {
                **self.info[key],
                **val
            }

    def clone(self) -> "PublishedKVInfo":
        return PublishedKVInfo(
            info={
                rank: {
                    label: KVSequenceInfo(
                        seq_len=seq.seq_len,
                        latest_kv_transfer_info=seq.latest_kv_transfer_info,
                        page_indices=list(seq.page_indices),
                        reset_generation=seq.reset_generation,
                    )
                    for label, seq in labels.items()
                }
                for rank, labels in self.info.items()
            },
            world_size=self.world_size,
        )

    def get(self, rank: int) -> dict[str, KVSequenceInfo]:
        return self.info.get(rank, {})


@dataclass
class AllocResult:
    success: bool = True
    error: AdmitFailedReason | None = None
    new_pages: list[int] | None = None
    # how many of ``new_pages`` the request had taken back
    took_back: int = 0


class KVManager(AttentionResource):
    prefix_skip_safe = True
    # written through an exchange (`sequence_shard`): the step's every token, or a ring's own ones
    # (`write_kv(tokens=)`)
    supports_split_steps = True
    # the node's sequence shard, which refuses a write outside an exchange (`check_bypass`)
    _sequence_shard = None
    # this pool's resident tables, once a node's planner bound them
    _resident: "KVResidentTables | None" = None
    def __init__(
        self,
        cfg: PagedKVConfig,
        name: str,
        joint_comm_group: JointGroups | None,
        transfer_engine_info: TransferEngineInfo,
        device: torch.device,
        dtype=torch.bfloat16,
        needs_remote_transfer: bool = False,
        leads: bool = True,
        nodes: Collection[str] | None = None,
        host_allowance: StepAllowance | None = None,
    ):
        self.config = cfg
        if cfg.aux_planes and cfg.cpu_offload_pages > 0:
            # offload moves the KV tensor's pages alone (a KV retrieve refuses them too)
            raise ValueError(f"KV {name}: aux_planes need cpu_offload_pages: 0")
        if cfg.aux_planes and needs_remote_transfer:
            # a retrieve from another instance moves the KV tensor's pages alone, so refuse here
            # rather than on the first request's retrieve
            raise ValueError(
                f"KV {name}: a request's walks can read this pool from another instance (its nodes "
                f"are placed apart, as prefill and decode), and a retrieve can't move its aux_planes "
                f"{sorted(cfg.aux_planes)}; serve its walks from the same ranks (replicas are fine)"
            )
        self._host_allowance = host_allowance
        if len(cfg.groups) > 1 and needs_remote_transfer:
            raise ValueError(
                f"KV {name}: a request's walks can read this pool from another instance (its nodes "
                "are placed apart, as prefill and decode), and this pool keeps only a window of some "
                "layers; serve its walks from the same ranks (replicas are fine)"
            )
        tp_cache = False
        # the cache is sized off the placement, and off the head counts `build` sharded
        placement = cfg.place(joint_comm_group, name)
        if joint_comm_group is not None:
            tp_cache = joint_comm_group.world_size > 1 and cfg.prefix_cache and cfg.shut_over_ranks is None
            if tp_cache and needs_remote_transfer:
                raise ValueError(
                    f"KV {name}: prefix_cache_tp needs a request's walks on one instance. With this "
                    "pool's nodes placed apart (as prefill and decode) a read from another instance "
                    "would take pages outside rank 0's order. Serve its walks from the same ranks "
                    "(replicas are fine) or set prefix_cache_tp to false."
                )
        # before the format is checked, since the layout decides what the pages store
        cfg.select_draft_layout(device, dtype)
        if cfg.quant is None:
            fmt = PlainKV(dtype)
        else:
            if refusal := cfg.unstorable(1 if joint_comm_group is None else joint_comm_group.sp_group.world_size):
                raise ValueError(f"KV {name}: {refusal}")
            tp_size, rank = (1, 0) if joint_comm_group is None else (
                joint_comm_group.tp_group.world_size, joint_comm_group.tp_group.rank,
            )
            try:
                fmt = KV_FORMATS[cfg.quant.format](cfg.quant, tp_size, rank, device)
            except ValueError as e:
                raise ValueError(f"KV {name}: {e}") from None
        self.kv_cache = KVCache(cfg, device, format=fmt, placement=placement)
        self.name = name
        cp = placement
        logger.info(
            "KV %s: %.2f GiB on this rank, %d pages of %d slots%s", name, self.kv_cache.nbytes / 2**30,
            cfg.max_num_pages, self.kv_cache.page_slots,
            "" if cp is None else f" (context parallel, {cp.size} ranks, {type(cp).__name__})",
        )
        self._needs_remote_transfer = needs_remote_transfer

        self._open_arena()
        self._transfer = KVTransferManager(
            transfer_engine_info,
            self.kv_cache,
            resource_key=name,
            needs_remote_transfer=needs_remote_transfer,
        )
        self._cpu_pool: CPUPagePool | None = None
        # requests whose every stream has been looked up for a copy from the host, with none arriving, so
        # `_fetch_from_host` returns before reading their streams. Giving one of a request's streams a new chain
        # takes the request out of the set.
        self._looked_up: set[str] = set()
        # A copy is listed with `event` None until it is queued, since an event
        # that was never recorded reads as done.
        self._host_copies: list[HostCopy] = []
        self._arriving: dict[bytes, HostCopy] = {}
        # set once both the prefix cache and the host pool are on
        self._host_writes: HostWrites | None = None
        if cfg.cpu_offload_pages > 0:
            self._cpu_pool = CPUPagePool(
                config=cfg, kv_cache=self.kv_cache,
                arena=new_page_arena(cfg.units(cfg.cpu_offload_pages)),
            )
        self._streams: dict[str, LabelToStream] = {}
        self._overrides: dict[str, KVReqConfig] = {}
        # Each request whose layout holds a retention that can release, with each such label's policy, which its commit
        # applies. One that can't release at the pool's length keeps every entry, as no retention does.
        self._retentions: dict[str, dict[str, RetentionPolicy]] = {}
        # each verify step's correction of its streams, which waits for the admit it falls due at, or its request's
        # offload or drop
        self._deferred = HeldCorrections()
        # dropped request -> what it returns with, until its rebuild lands
        self._dropped: dict[str, Dropped] = {}
        # rebuilt request -> the tokens it had written when its rebuild landed
        self._rebuilt: dict[str, int] = {}
        # A stream holds its pages in group g at `CacheStream.groups[g]`, and a plan's at
        # `KVPlanOutputs.groups[g]`; write addressing is keyed (label, g).
        self._groups: tuple[KVGroup, ...] = cfg.groups
        # (index, group) of each group past the first, each a window applied at commit
        self._windows = tuple((g, group) for g, group in enumerate(self._groups) if g)
        # layer -> the index of its group
        self._layer_group = [0] * cfg.num_layers
        for g, group in enumerate(self._groups):
            for layer in group.layers:
                self._layer_group[layer] = g
        # its entity id is the worker id, and one worker is one copy of a node
        self._replica = (
            transfer_engine_info.my_entity_id
            if transfer_engine_info is not None else None
        )
        self._index: PrefixIndex | None = None
        self._overran: set[tuple[str, bool]] = set()
        self._rank = joint_comm_group.rank if joint_comm_group is not None else 0
        self._world_size = joint_comm_group.world_size if joint_comm_group is not None else 1
        self._comm_group = joint_comm_group
        # Whether this instance keeps allotments (`KVAdmission`). Every rank of a leading instance refuses a grant past
        # the room.
        self._counts = leads
        self._trails_counts = _DEBUG_ASSERTS and leads and self._world_size > 1
        # set by the engine on rank 0 of a TP node
        self.journal: Callable[..., None] | None = None
        # set by the engine on every rank so request-log lines print the wire id, not the worker's handle.
        # Main thread only: the graph runtime releases the GIL inside a call and raises on a second caller meanwhile.
        self.rid_str: Callable[[Any], str] = str
        # handle -> wire id, resolved at ingest for the admission line, which the GPU thread writes
        self._wire_rids: dict[Any, str] = {}
        self._nodes = nodes
        if _DEBUG_ASSERTS and tp_cache:
            self._arena.trail = (0, 0)
            if self._cpu_pool is not None:
                self._cpu_pool.arena.trail = (0, 0)
        self._device = device
        self._lock = threading.RLock()

        check = self.assert_pages_conserved if _DEBUG_ASSERTS else None
        self.pool = Pool(self._streams, self._arena, leads=leads, check=check)
        self.admission = KVAdmission(self, nodes, leads=leads, decides=leads and self._rank == 0, check=check)
        self._planner = KVPlanner(self._streams, self._groups, self._arena, self._lock)
        self.prefix_cache = PrefixCache(self)
        self._addressing = WriteAddressing([group.page_size for group in self._groups], device, placement)
        # (label, group) -> its write addressing
        self._current_plan_states: dict[tuple[str, int], KVPlanState] = {}
        self.reset_default_cursors()

        self._preplan_states: dict[tuple[str, int], KVPlanState] = {}
        self._preplanned = False
        self._preplan_key = None
        self._cached_plan_output: dict[str, KVPlanOutput] | None = None
        # (resident plan, KV plan) of the last lengths-only step, for its promotion
        self._lengths_plan: tuple[object, KVPlanOutputs] | None = None

        # (rid, label) of each stream a staged step's admit created, which
        # clear_preplan removes once `rollback_admit` has given back its pages.
        # recorded in admit, not plan: forks are not staged.
        self._preplan_new_labels: list[tuple[str, str]] = []

        # The pages the live reservation freshly acquired, in the order it took them, for
        # ``rollback_admit``. One record, not one per pass: only the plan thread
        # or the GPU thread holds a reservation at a time, and the unwind has to
        # find it whichever it was. Admit, commit and unwind each touch only
        # their own step's rows: the unbatched fallback admits every request
        # before any runs, and a refusal unwinds the ones already admitted.
        #
        # Handle-keyed, so it MUST be purged when the handle is released: handles
        # are recycled, and a stale entry would resolve against whichever request
        # gets that handle next. ``admit`` clears its rows' entries, but a
        # pre-planned step's admit returns first -- see ``remove_request`` /
        # ``reset_request``.
        self._admit_reserved_pages: list[Reservation] = []
        # The host reservations the live reservation grew, in the order it grew them. Kept, forgotten and purged
        # with `_admit_reserved_pages`.
        self._admit_covers: list[HostCover] = []

    def _open_arena(self) -> None:
        self._arena = new_page_arena(self.config.num_units)
        # take SINK_PAGE out of circulation; the allocator is FIFO from 0
        sink = self._arena.acquire(1)
        assert sink == [SINK_PAGE], f"expected page {SINK_PAGE} first, got {sink}"

    @property
    def sequence_bytes(self) -> int:
        if not self.config.grows_at_boot:
            return 0
        held = self.kv_cache.nbytes + sum(planes.nbytes for planes in self.kv_cache.aux.values())
        return held // self.config.num_units * self.config.running_units

    def grow(self, sequences: float) -> None:
        """Reopen the pool with new storage, at the fewest pages any rank of the instance has room for."""
        cfg = self.config
        if not cfg.grows_at_boot:
            return
        # `pages_of` rounds down, and the pool opened with a page count rounded up
        num_pages = max(cfg.max_num_pages, cfg.pages_of(cfg.num_units + int(sequences * cfg.running_units)))
        if self._comm_group is not None:
            [num_pages] = self._comm_group.agree([num_pages])
        with self._lock:
            assert self._arena.num_free == cfg.request_pages, f"KV {self.name}: grown with pages in use"
            trail = self._arena.trail
            cfg.max_num_pages = num_pages
            self.kv_cache.allocate(self._device)
            self._open_arena()
            self._arena.trail = trail
            self._planner.reopen(self._arena)
            # capture rows keep an empty stream per label, which belongs to the old arena
            for streams in self._streams.values():
                streams.update({label: self._new_stream() for label in streams})
            if self._index is not None:
                self._open_index()
            else:
                self._share_index()
        logger.info(
            "KV %s: %d pages, %.2f GiB, or %d sequences of %d tokens", self.name, num_pages,
            self.kv_cache.nbytes / 2**30, cfg.request_pages // cfg.running_units, cfg.max_seq_len,
        )

    @classmethod
    def build(cls, spec: KVSpec, info: EngineResourceInfo):
        # before the cache is allocated: it is sized off the head counts
        spec.config.shard(info.head_shards)
        return cls(
            cfg=spec.config,
            name=spec.resource_key,
            device=info.device,
            joint_comm_group=info.joint_comm_group,
            transfer_engine_info=info.transfer_engine_info,
            dtype=info.resolve_dtype(spec.config.dtype, spec.resource_key),
            needs_remote_transfer=info.needs_remote_transfer,
            leads=spec.leader is None or spec.leader in info.nodes,
            nodes=info.nodes,
            host_allowance=info.host_allowance,
        )

    def clear_grants(self) -> None:
        """From now on, never show a request what an earlier owner of its pages left past its end. An attention asks for
        this when its kernel multiplies the values there by zero, since a NaN or inf among them would make the row NaN.
        It asks at capture, before any request holds a page, and it then holds for every attention over the pool.

        A step writes in order, so an earlier owner can only show in the page a stream ends inside:

        - `admit` zeroes the last page of a grant, the one its request may not fill;
        - `admit` zeroes the page a prompt's chunk stops inside, when the rest of the prompt has the pages past it;
        - a remote transfer and a cached image copy clear only the slots the copy does not fill.

        A copy from the host overwrites its pages whole, tails included. What a rewind, a reset or a fork uncovers is
        the request's own, and a finite value there changes nothing."""
        with self._lock:
            if not self.kv_cache.clears_ends:
                # compiles the kernel, and one that can't launch fails the capture and not a request
                self.kv_cache.clear_slots(SINK_PAGE)
                self.kv_cache.clears_ends = True

    def read_refusal(self, spec: "NodeResourceSpec") -> str | None:
        """Why ``spec``, a resource that depends on this pool, can't read the format the pool is stored in, or None.
        Validation asks the spec the same before anything is built (`kv_format_problems`)."""
        stored = self.kv_cache.format.name
        if (formats := spec.kv_formats(self.name, self.config)) is None or stored in formats:
            return None
        return (f"KV {self.name}: the pool is stored in {stored}, and resource {spec.resource_key!r} "
                f"({type(spec).__name__}) reads it in {', '.join(sorted(map(str, formats)))} only")

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ):
        del slots, max_bs
        # every runner capturing against this node calls in, and a slot's buffers are built on their first plan
        self._addressing.reserve(max_seq_len)
        # sink rows' pages for any captured length, so a plan rarely grows them
        self._planner.extend_sink(-(-max_seq_len // min(group.page_size for group in self._groups)))

    # The prefix cache, as `PrefixCache` keeps it

    def enable_prefix_cache(self, root: bytes, walks: dict[str, KeyedWalks] | None = None) -> None:
        self.prefix_cache.set_root(root, walks)
        self._open_index()

    def close_prefix_cache(self) -> None:
        self._index = None
        self._share_index()
        self.prefix_cache.states.clear()

    @property
    def keys_prefix_chains(self) -> bool:
        return self._index is not None

    def extend_prefix_chain(self, rid: str, node_name: str, graph_walk: str, outputs) -> None:
        self.prefix_cache.extend(rid, node_name, graph_walk, outputs)

    def extend_prefix_chains_batch(
        self, request_ids: list[str], node_name: str, walk_of: Callable[[str], str] | str, host_rows,
    ) -> None:
        self.prefix_cache.extend_batch(request_ids, node_name, walk_of, host_rows)

    def resolve_cached_prefix(self, rid: str, node_name: str, graph_walk: str, inputs) -> CachedPrefix | None:
        return self.prefix_cache.resolve(rid, node_name, graph_walk, inputs)

    def cap_cached_prefix(self, rid: str, node_name: str, graph_walk: str, prefix: CachedPrefix) -> CachedPrefix:
        return self.prefix_cache.cap(rid, node_name, graph_walk, prefix)

    def lease_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> Lease | None:
        return self.prefix_cache.lease(rid, node_name, graph_walk)

    def adopt_cached_prefix(self, rid: str, node_name: str, graph_walk: str, lease: Lease, caught_up: bool) -> bool:
        return self.prefix_cache.adopt(rid, node_name, graph_walk, lease, caught_up)

    def release_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> None:
        self.prefix_cache.release(rid, node_name, graph_walk)

    def apply_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, inputs, prefix: CachedPrefix | None,
    ) -> None:
        self.prefix_cache.apply(rid, node_name, graph_walk, inputs, prefix)

    def complete_cached_walk(self, rid: str, node_name: str, graph_walk: str) -> None:
        self.prefix_cache.complete_walk(rid, node_name, graph_walk)

    def look_up_again(self, rid: str) -> None:
        """Let `_fetch_from_host` look ``rid`` up again, since one of its streams has a new chain."""
        self._looked_up.discard(rid)

    def _open_index(self) -> None:
        self._index = PrefixIndex(self._arena)
        # every rank counts the evictable set, since the ranks admit each step from the same room
        self._arena.index = self._index
        if self._cpu_pool is not None:
            assert self._host_allowance is not None, (
                f"KV {self.name}: copies to the host spend the engine's StepAllowance"
            )
            self._arena.writes = self._host_writes = HostWrites(
                self._cpu_pool, self._index, self.kv_cache.tensor[:, 0].nbytes, self._host_allowance,
                ordered=self._world_size > 1,
            )
        self._share_index()

    def _share_index(self) -> None:
        """Hand the arena and the index, None with the cache closed, to the parts that read them."""
        self.pool.reopen(self._arena, self._index)
        self.prefix_cache.reopen(self._arena, self._index, self._host_writes)

    def page_counts(self) -> KVPageCounts:
        """The pool's pages right now, without the manager lock: each count is
        read whole, though the three may straddle an allocation. In pages of every
        layer, as ``max_num_pages`` counts them, whatever the arena's page holds."""
        total = self.config.request_pages
        index = self._index
        return KVPageCounts(
            used=self.config.pages_of(total - self._arena.num_free), total=self.config.pages_of(total),
            cached=0 if index is None else self.config.pages_of(index.num_pages()),
            # the room falls below zero only once pages guaranteed requests lent are taken
            lent=self.config.pages_of(min(self.pool.borrowable, max(0, -self.pool.room()))),
        )

    def page_trail(self) -> tuple[int, ...] | None:
        """The arena's trail when it keeps one, with the host's, then, when it carries the counts, the requests holding
        an allotment, the pages earmarked and the requests dropped, which every rank admits a step from. A step's admit
        and commit move none of the counts, so a follower that reads them at another point of a step in flight than
        rank 0 reads the same."""
        with self._lock:
            trail = self._arena.trail
            if trail is not None and self._cpu_pool is not None:
                trail += self._cpu_pool.arena.trail
            if not self._trails_counts:
                return trail
            return (*(trail or ()), len(self.pool.allotments), self.admission.earmarked(), len(self._dropped))

    def _evict(self, n: int) -> int:
        """`PrefixIndex.evict`, counting the pages it drops that have no copy on the host. Pages still waiting
        for their copy to the host go last."""
        writes = self._host_writes
        dropped = self._index.evict(n, None if writes is None else writes.awaits)
        if writes is not None:
            writes.evicted(dropped)
        if self._cpu_pool is not None:
            self._cpu_pool.count_dropped(dropped)
        return len(dropped)

    def after_output_copy(self, step: KVStep) -> None:
        """Copy up to a step's share of the queued pages to the host. The worker has seen ``step`` finish on the
        device, so every page queued by its commit or an earlier one is final."""
        writes = self._host_writes
        if writes is None:
            return
        writes.done = step.commits
        self._write_to_host(writes)

    def start_host_copy(self) -> torch.Event | None:
        writes = self._host_writes
        if writes is None or not (writes.queued or writes.landing) or self._cpu_pool.moving:
            return None
        with self._lock:
            if not self._orders_host:
                writes.land()
            running = writes.running
        if running is not None:
            return running
        write = self._write_to_host(writes)
        return None if write is None else write.event

    def _write_to_host(self, writes: HostWrites) -> HostWrite | None:
        room = writes.room()
        if not room or not (writes.queued or writes.backlog):
            return None
        with self._lock:
            if not self._orders_host:
                writes.take(room, writes.done)
            write = writes.to_launch()
        if write is not None:
            writes.launch(write, self.kv_cache.tensor, self._lock)
        return write

    @property
    def _orders_host(self) -> bool:
        """Whether rank 0 orders the copies between this pool and the host for every rank. A cache hit names its
        pages, so the ranks have to evict the same ones, on the device and on the host."""
        return self._host_writes is not None and self._host_writes.ordered

    def order_host_copies(self) -> None:
        """On rank 0 above one rank, between two steps: index the copies from the host that have landed, file those to
        the host that have, and take the pages queued for the host. Each is journaled, so the other ranks evict from
        the same pages as rank 0. The pages taken are copied as the device allows (`start_host_copy`), and no more are
        taken until every one is on its way."""
        with self._lock:
            if not self._orders_host:
                return
            # the last step carried every lease that wasn't given back
            self.prefix_cache.unsent.clear()
            writes = self._host_writes
            if arrived := self._land_host_copies():
                self.journal(MoveKind.ARRIVE, None, arrived)
            if filed := writes.land():
                self.journal(MoveKind.FILE, None, filed)
            if writes.queued and not writes.backlog:
                queued, taken = len(writes.queued), writes.take_all()
                if taken or len(writes.queued) < queued:
                    self.journal(MoveKind.TAKE, None, taken)

    def _replay_host_copies(self, kind: MoveKind, rid: str | None, label: str, count: int) -> None:
        """`order_host_copies` and `_fetch_from_host` as rank 0 ran them. This rank's own copies can be behind rank
        0's, so it waits for those rank 0 has seen land."""
        if kind == MoveKind.FETCH:
            with self._lock:
                stream = self.ensure_label(rid, label)
            self.prefix_cache.root_chain(stream.chain)
            with self._lock:
                copy = self._hold_fetch(rid, label, stream, count)
            self._start_fetch(copy)
            return
        writes = self._host_writes
        if kind == MoveKind.ARRIVE:
            for copy in self._host_copies[:count]:
                copy.event.synchronize()
            with self._lock:
                mine = self._land_host_copies(count)
        elif kind == MoveKind.FILE:
            for write in writes.oldest(count):
                if write.event is None:
                    if write.commits > writes.done:
                        self._cpu_pool.hold_writes()
                    writes.launch(write, self.kv_cache.tensor, self._lock)
                write.event.synchronize()
            with self._lock:
                mine = writes.land(count)
        else:
            with self._lock:
                mine = writes.take_all()
        if mine != count:
            raise RuntimeError(
                f"KV {self.name}: rank 0's {kind.name} counts {count} copies between the device and the host, and "
                f"this rank's {mine}"
            )

    def _report_admission(self, segment: Segment, stream: CacheStream) -> None:
        """One line per request that a declared stream admitted, with what the admit matched, at DEBUG on
        `REQUEST_LOGGER`: it runs under the lock before the step launches, on every rank, where a disabled logger
        costs nothing. `mstar_prefix_cache_hit_tokens_total` counts the hits for operators."""
        # silent where the cache is closed: the keys are still on the stream,
        # and a line saying nothing matched would read as a miss
        chain = stream.chain
        if self._index is None or chain is None or chain.reported:
            return
        chain.reported = True
        if not request_log.isEnabledFor(logging.DEBUG):
            return
        matched = chain.cursor
        request_log.debug(
            "KV %s: %s/%s matched %d of its %d pages, %d from the host, whole "
            "prompt already cached %s, replica %s",
            self.name, self._wire_rids.get(segment.request_id, segment.request_id), segment.label,
            matched, chain.keyed_pages, chain.from_host,
            bool(matched) and matched == chain.keyed_pages,
            self._replica,
        )

    def _release_hold(self, rid: str, stream: CacheStream) -> None:
        hold, stream.hold = stream.hold, None
        if hold is not None:
            self.pool.release(rid, stream, hold, windows=())

    @property
    def placement(self) -> "ContextParallel | None":
        """This rank's placement of the pool's positions (``PagedKVConfig.context_parallel``), which
        the resources over it read here; None when it is off."""
        return self.kv_cache.placement

    def fingerprint(self) -> bytes:
        cp = self.placement
        return fingerprint(
            self.config.layout.value, self.config.tokens_per_page,
            self.kv_cache.format.digest, self._world_size,
            self.config.prefix_cache_salt,
            # the aux planes a page holds beside its KV (DSA's index keys)
            *([sorted((name, aux.num_layers, aux.width) for name, aux in self.config.aux_planes.items())]
              if self.config.aux_planes else []),
            *(() if cp is None else ("context_parallel", cp.size, type(cp).__name__)),
        )

    def ingest_request(self, rid, overrides: KVReqConfig | None=None):
        self._touch_plan_cache(rid)
        if overrides is None:
            overrides = KVReqConfig()
        # only a request with keys gets an admission line
        if overrides.prefix_keys and request_log.isEnabledFor(logging.DEBUG):
            self._wire_rids[rid] = self.rid_str(rid)
        # guards `_streams`/`_overrides` against a concurrent admit/plan/commit
        # or reset/remove on another thread (see `_lock`)
        with self._lock:
            # Idempotent: the conductor sends one NewRequest per partition, all
            # carrying the same rid, so a worker serving two partitions ingests
            # twice. Replacing the streams here reset `stored_len` under a node
            # that had already filled them, and the request's publish info then
            # named more tokens than the stream held.
            if rid not in self._streams:
                self._streams[rid] = {"main": self._new_stream()}
            self._overrides.setdefault(rid, overrides)
            kept = {
                label: layout.retention for label, layout in (self._overrides[rid].kv_layout or {}).items()
                if layout.retention is not None and layout.retention.can_release(self.config.max_seq_len)
            }
            if kept:
                self._retentions[rid] = kept
            for label, stream in self._streams[rid].items():
                if stream.span_cursor is None:
                    self._lay_out(rid, label, stream)
                if stream.chain is None:
                    self.prefix_cache.seed(rid, label, stream)

    def _lay_out(self, rid: str, label: str, stream: CacheStream) -> None:
        """A label the request doesn't open gets a footprint of 0, so the pages a batch writes
        there for it count as an overrun."""
        layout = self._held_layout(rid, label)
        if layout is not None:
            stream.footprint = layout.pages(self._overrides[rid].loop_caps, self.config.tokens_per_page)
            stream.span_cursor = SpanCursor(layout.spans)
        elif self._overrides.get(rid) is not None and self._overrides[rid].kv_layout:
            stream.footprint = 0

    def _held_layout(self, rid: str, label: str) -> StreamLayout | None:
        overrides = self._overrides.get(rid)
        return None if overrides is None else overrides.layout_of(label)

    def next_step_len(self, rid: str, node_name: str, graph_walk: str) -> int | None:
        with self._lock:
            overrides = self._overrides.get(rid)
            if overrides is None or rid in self._dropped:
                return None
            lens = set()
            for label in overrides.get_labels(node_name, graph_walk):
                layout, stream = self._held_layout(rid, label), self._streams[rid].get(label)
                if layout is None:
                    continue
                written = 0
                if stream is not None:
                    if stream.offloaded or stream.read_pending:
                        return None  # its lengths are reset, or not read in yet
                    # Commits move the cursor only while the stream is keyed, and a walk the cache served
                    # whole moves nothing else.
                    written = max(stream.stored_len + stream.released, stream.span_cursor.consumed)
                step = layout.step_at(written)
                if step and step[0].walk == graph_walk:
                    lens.add(sum(span.length for span in step))
            return lens.pop() if len(lens) == 1 else None

    def admit_retrieve(
        self, rid: str,
        node_name: str,
        graph_walk: str,
        published: PublishedKVInfo | None
    ) -> AdmitOutcome:
        # asked of a waiting row every readiness pass: a pool that retrieves
        # from another node refuses resident planning, so its row stands
        self._touch_plan_cache(rid, row=False)
        self._index_arrived()
        waits = self._fetch_from_host(rid, node_name, graph_walk, published)
        if published is None:
            return AdmitOutcome(ok=True, ready=False) if waits else ADMIT_OK

        if published.world_size != self._world_size:
            # terminal for this request, not for the worker serving it
            return AdmitOutcome(
                ok=False, ready=False,
                reason=AdmitRuntimeError(
                    "KV cache transfer across TP world size is currently "
                    f"disallowed (published {published.world_size}, "
                    f"local {self._world_size})"
                ),
            )
        overrides = self._overrides[rid]
        needed_labels = overrides.get_labels(node_name, graph_walk)
        rooted: dict[str, list[bytes]] = {}
        # Above one rank each rank runs this check at a different step, so it must not stamp or take
        # cached pages.
        if self._index is not None and overrides.prefix_cache and self._world_size == 1:
            # hashed outside the lock, as `PrefixCache.root_chain` does
            for label, keys in (overrides.prefix_keys or {}).items():
                if label in needed_labels and keys:
                    names = self.prefix_cache.page_names(rid, label, keys)
                    rooted[label] = [fingerprint(self.prefix_cache.root, name) for name in names]
        # one critical section: reading stored_len, comparing to published, and
        # firing the retrieve must be atomic against a concurrent commit/reset
        # (both non-blocking inside, so holding the lock is safe)
        with self._lock:
            for label, seq_info in published.get(self._rank).items():
                if label not in needed_labels:
                    continue
                label_ready, failed = self._check_ready(rid, label)
                if failed is not None:
                    return AdmitOutcome(ok=False, ready=False, reason=failed)
                if not label_ready:
                    # read already in progress: admitted, just not ready yet
                    return AdmitOutcome(ok=True, ready=False)

                stream = self.ensure_label(rid, label)
                own = self._transfer.owns_transfer_info(
                    transfer_info=seq_info.latest_kv_transfer_info,
                    request_id=rid,
                    label=label,
                )
                remote_reset_generation = seq_info.reset_generation
                if (
                    not own
                    and remote_reset_generation is not None
                    and stream.remote_reset_generation is not None
                    and remote_reset_generation
                    != stream.remote_reset_generation
                ):
                    # The producer rewound/replaced this logical stream. Its
                    # seq_len may be unchanged, so length alone cannot prove
                    # the receiver still holds the published contents.
                    self.prefix_cache.drop_lease(rid, stream)
                    pages = stream.pages()
                    drop = self._arena.any_sealed(pages)
                    if drop:
                        # before the reset, which clears the lists ``pages`` may alias
                        self.pool.release(rid, stream, pages, windows=held_pages(stream.later))
                    stream.reset(freed=drop)
                    stream.forget_chain()
                    self.pool.recount(rid)
                if not own and remote_reset_generation is not None:
                    stream.remote_reset_generation = remote_reset_generation
                if not own and stream.chain is not None:
                    # another rank sampled the token after this record, so the pending tail is one behind
                    stream.chain.unkeyed = None
                new_len = seq_info.seq_len
                self._touch_plan_cache()
                self.prefix_cache.take_published(rid, stream, new_len, rooted.get(label))
                old_len = stream.stored_len
                if new_len <= old_len:
                    continue
                if own:
                    # This shouldn't happen: the pages already ARE in this cache;
                    # opening our own IPC handle raises `invalid device context`
                    logger.warning(
                        "KV %s: skipping self-retrieve for %s label %s — "
                        "published %d tokens but the stream holds %d",
                        self.name, rid, label, new_len, old_len,
                    )
                    continue

                # _alloc takes a total length, not a delta
                alloc_res = self._alloc(rid, label, new_len)
                if not alloc_res.success:
                    return AdmitOutcome(ok=False, reason=alloc_res.error)

                if alloc_res.new_pages:
                    # Leave the arriving slots to the transport, whichever stream it writes on.
                    self.kv_cache.clear_end(alloc_res.new_pages[-1], (new_len - 1) % self.config.tokens_per_page + 1)
                fut = self._transfer.start_async_retrieve(
                    start_len=old_len, end_len=new_len,
                    local_page_indices=stream.page_indices,
                    remote_page_indices=seq_info.page_indices,
                    kv_transfer_info=seq_info.latest_kv_transfer_info
                )
                stream.read_future = fut
                stream.read_pending = fut is not None
                stream.stored_len = new_len

            ready = not waits
            for label in needed_labels:
                label_ready, failed = self._check_ready(rid, label)
                if failed is not None:
                    return AdmitOutcome(ok=False, ready=False, reason=failed)
                ready = ready and label_ready
        return AdmitOutcome(
            ok=True, ready=ready
        )

    def _fetch_from_host(
        self, rid: str, node_name: str, graph_walk: str, published: PublishedKVInfo | None,
    ) -> bool:
        """If ``rid``'s prompt continues on the host past what the index holds,
        copy those pages back so its probe finds them. Returns whether the
        request waits for that.

        On a pool that decides admission the copy can take more pages than are free, and `grant`
        evicts for the rest, since the walk would take as many pages to compute them. Any other pool
        has no allotment to bound the copy, so the copy takes free pages only. The walk computes
        whatever isn't copied.
        """
        if self._cpu_pool is None or self._index is None or not self._cpu_pool.index.num_pages():
            return False
        if rid in self._looked_up:
            return False
        # Readiness is checked for every row on every pass, so return before
        # taking the lock when no stream still needs a lookup or waits on a copy.
        streams = self._streams.get(rid, {})
        read_in = published.get(self._rank) if published is not None else {}
        if not any(
            label not in read_in
            and ((stream.chain is not None and not stream.chain.looked_up) or stream.host_copy is not None)
            for label, stream in list(streams.items())
        ):
            return False
        with self._lock:
            label = self.prefix_cache.keyed_label(rid, node_name, graph_walk)
            if label is None or label in read_in:
                return False
            stream = self.ensure_label(rid, label)
            if stream.host_copy is not None and stream.read_pending:
                return not self._check_ready(rid, label)[0]
            if self._orders_host and self.journal is None:
                return False  # rank 0 decides, and this rank replays (`_replay_host_copies`)
            chain = stream.chain
            if (
                chain is None or chain.looked_up or stream.span_cursor is not None and stream.span_cursor.done
                or chain.spans[0].walk != graph_walk
                or stream.stored_len or stream.lease is not None or stream.converted
                or stream.offloaded or stream.read_pending
            ):
                return False
            if self._overrides[rid].get_labels(node_name, graph_walk) != [label]:
                # The engine doesn't probe a walk that writes two labels, so no probe would read a copy.
                # The chain is marked looked up, so later readiness checks return before taking the lock.
                chain.looked_up = True
                self.note_looked_up(rid)
                return False
        self.prefix_cache.root_chain(chain)
        with self._lock:
            # a probe on the GPU thread may have looked the prompt up or taken a lease while the lock was dropped
            if (
                self._streams.get(rid, {}).get(label) is not stream
                or chain.looked_up or stream.lease is not None
            ):
                return False
            rooted = chain.rooted
            chain.looked_up = True
            # as far as the probe would match
            cap = self.prefix_cache.takeable(rooted)
            run = self._index.pages_for(rooted[:cap])
            at = len(run)
            if at < cap and rooted[at] in self._arriving:
                stream.host_copy = self._arriving[rooted[at]]
                stream.read_pending = True
                return True
            budget = self._arena.num_free
            if self.admission.decides:
                # the copy and the run's evictable pages come out of the allowance, and the run is held whole
                evictable = self._index.evictable()
                taken = sum(page in evictable for page in run)
                budget = self.admission.allowance(rid) - taken if taken <= self.admission.hit_allowance(rid) else 0
            end = min(cap, at + budget, at + len(self._cpu_pool.index.pages_for(rooted[at:cap])))
            states: dict[bytes, list[int]] = {}
            if self.prefix_cache.states:
                end, states = self._state_boundary(rooted[:end])
                arriving = next((self._arriving[name] for name in states if name in self._arriving), None)
                if arriving is not None:
                    stream.host_copy = arriving
                    stream.read_pending = True
                    return True
                needed = sum(map(len, states.values()))
                # the lease the hit takes on the states comes out of the pages no request is owed (`StatePages.lease`)
                if needed > max(0, self.admission.unowed_pages()) or max(0, end - at) + needed > budget:
                    end, states = 0, {}
            if end <= at and not states:
                self.note_looked_up(rid)
                return False
            if self._orders_host:
                if self.prefix_cache.unsent:
                    chain.looked_up = False  # looked up again once a step has carried the leases
                    return True
                self.journal(MoveKind.FETCH, rid, end, label=label)
            copy = self._hold_fetch(rid, label, stream, end)
        self._start_fetch(copy)
        return True

    def _hold_fetch(self, rid: str, label: str, stream: CacheStream, end: int) -> HostCopy:
        """List the copy that brings ``stream``'s first ``end`` pages back from the host, past those the index holds,
        with the saved states only the host has there, and hold all of its pages. Callers hold the lock."""
        stream.chain.looked_up = True
        rooted = stream.chain.rooted[:end]
        run = self._index.pages_for(rooted)
        at = len(run)
        states = self._host_states(rooted[-1])
        host = self._cpu_pool.retain_run(rooted[at:])
        if at + len(host) < end or None in states.values():
            raise RuntimeError(
                f"KV {self.name}: rank 0 copies {rid}/{label} back from the host up to page {end}, and this rank holds "
                f"{at} of its pages on the device and the next {len(host)} on the host"
            )
        source = [*host, *(page for pages in states.values() for page in pages)]
        host += self._cpu_pool.retain_run([*states])
        if self._counts:
            evictable, guaranteed = self._index.evictable(), rid in self.pool.guaranteed
            stream.lent.update(page for page in run if guaranteed or page not in evictable)
        # retained before the grant, whose eviction could drop the run's index-only pages
        self._arena.retain(run)
        fresh = self.grant(rid, label, len(source), 0)
        stream.hold = run + fresh
        stream.read_pending = True
        # listed before the lock drops, so `assert_pages_conserved` on another thread finds a record
        # for every page the copy holds
        for_states = iter(fresh[end - at:])
        copy = HostCopy(
            event=None, pages=fresh, keys=rooted[at:], parent=rooted[at - 1] if at else None, host_pages=host,
            source=source, rid=rid, stream=stream,
            states={name: list(islice(for_states, len(pages))) for name, pages in states.items()},
            state_at=rooted[-1],
        )
        self._add_host_copy(copy)
        stream.host_copy = copy
        self.pool.recount(rid)
        return copy

    def _start_fetch(self, copy: HostCopy) -> None:
        """Queue ``copy``'s copies, without the lock. A copy that fails to launch lands with nothing to file, and its
        request computes those tokens. Above one rank it stops the worker, since the other ranks' copies land."""
        try:
            event = self._cpu_pool.fetch(self.kv_cache.tensor, PageCopies(gpu=copy.pages, cpu=copy.source))
        except Exception as exc:
            if self._orders_host:
                raise SystemExit(
                    f"KV {self.name}: copying {len(copy.pages)} cached pages back from the host failed, and the other "
                    "ranks have theirs"
                ) from exc
            logger.exception(
                "KV %s: copying %d cached pages back from the host failed, so %s computes them",
                self.name, len(copy.pages), copy.rid,
            )
            with self._lock:
                self._forget_arriving(copy)
                copy.keys, copy.states = [], {}
            # the copies that did launch still write these pages
            try:
                event = self._cpu_pool.record()
            except Exception as exc:
                raise SystemExit(
                    f"KV {self.name}: no event could be recorded after the failed copy, so nothing can tell when its "
                    "pages are safe to use"
                ) from exc
        copy.event = event

    def _state_boundary(self, rooted: list[bytes]) -> tuple[int, dict[bytes, list[int]]]:
        """The furthest of ``rooted``'s pages where every recurrent pool has a saved state, on the device or on the
        host, and the host pages of the states only the host has, by name. A hit can end nowhere past it."""
        for end in range(len(rooted), 0, -1):
            on_host = self._host_states(rooted[end - 1])
            if None not in on_host.values():
                return end, on_host
        return 0, {}

    def _host_states(self, key: bytes) -> dict[bytes, list[int] | None]:
        """By name, the host pages of each saved state at the KV page ``key`` names that the device lacks."""
        names = [states.filed(key) for states in self.prefix_cache.states.values()]
        return {name: self._cpu_pool.index.entry(name) for name in names if self._index.page_for(name) is None}

    def note_looked_up(self, rid: str) -> None:
        """Add ``rid`` to `_looked_up` once each of its streams has been looked up for a copy from the
        host and none waits on one. Callers hold the lock."""
        streams = self._streams.get(rid)
        if streams and all(
            (stream.chain is None or stream.chain.looked_up) and stream.host_copy is None
            for stream in streams.values()
        ):
            self._looked_up.add(rid)

    def _record_grant(self, grant: Reservation) -> None:
        self._admit_reserved_pages.append(grant)
        if not grant.group:
            self.kv_cache.clear_end(grant.pages[-1])

    def admit(self, step: KVStep, ctx: StepContext) -> AdmitOutcome:
        if self._deferred:
            with self._lock:
                self._deferred.apply_due(self.correct_len)
        if self._preplanned and not ctx.is_preplan:
            if self._preplan_key == self._plan_key(step, ctx):
                # pages were already reserved by the preplan pass — and the record
                # of them has to survive this call, because it is what a refusal
                # further down the resource order unwinds. Falling through to the
                # clear below would leak them.
                return ADMIT_OK
            # a different step arrived first (see `plan`): drop the staged
            # plan and reserve for this step normally. A caller that throws a
            # stage away unwinds its reservation first, as `StepRunner.clear_preplan` does.
            self.clear_preplan()
        if (step.pre_forks or step.post_forks) and len(self._groups) > 1:
            # A step declares its forks, so this is the first place to see them. Refused before
            # this resource reserves anything, and terminal, so the runner unwinds the step.
            return AdmitOutcome(ok=False, reason=AdmitRuntimeError(
                f"KV {self.name}: a pool that keeps a window doesn't fork streams yet"
            ))
        with self._lock:
            if self._admit_reserved_pages or self._admit_covers:
                self._forget_step_reservations(ctx)
            self._index_arrived()
            # once a step, never in a readiness check
            if self._host_writes is not None and self._host_writes.landing and not self._orders_host:
                self._host_writes.land()
        if _DEBUG_ASSERTS and not step.commit:
            self._assert_scratch(step, ctx)
        # forks reserve here and copy later (plan for pre-, commit for post-),
        # so a step that never runs leaves pages resident but no page contents
        # moved — re-admitting it allocates nothing and re-copies nothing.
        # A post-fork copies the source *after* this step's spans land, so its
        # reservation covers them.
        # only a post-fork reads the growth, so a decode step does not build it
        growth = (
            self._label_growth(step) if step.commit and step.post_forks else {}
        )
        forks = [(pre, 0) for pre in step.pre_forks] + [
            (post, growth) for post in step.post_forks
        ]
        # one critical section so the read-of-stored_len then alloc is atomic
        # against a concurrent reset/remove/commit on another thread
        with self._lock:
            # before the fork loop and the segment loop, both of which size
            # off `stored_len`: a pre-fork target has to cover the whole prefix
            streams = self._streams
            report = self._index is not None
            trail = self._arena.trail
            undoable = ctx.is_preplan and self._world_size > 1
            # leases come only from the index, so without one this pass does nothing
            for segment in step.segments if report else ():
                labels = streams.get(segment.request_id)
                stream = labels.get(segment.label) if labels else None
                if stream is None:
                    continue
                if (
                    stream.lease is not None
                    and not stream.stored_len
                    and not stream.offloaded
                    and not stream.read_pending
                ):
                    self.prefix_cache.admit_lease(segment.request_id, segment.label, stream)
                if report:
                    self._report_admission(segment, stream)
            if ctx.is_preplan:
                # a preplan that was promoted or abandoned already cleared
                # these; reset anyway so a refused admit can't leave stale
                # entries for the next clear_preplan to act on
                self._preplan_new_labels = []
            for (from_label, to_label), extra in forks:
                for rid in self._forking_rids(step, ctx):
                    # checked before the reservation, which is what creates it
                    if (
                        ctx.is_preplan
                        and to_label not in self._streams.get(rid, {})
                    ):
                        self._preplan_new_labels.append((rid, to_label))
                    before = self._host_reserved(rid)
                    alloc_res = self._reserve_fork(
                        rid, from_label, to_label,
                        extra=0 if not extra else extra.get((rid, from_label), 0), undoable=undoable,
                    )
                    self._note_cover(rid, before, undoable)
                    if not alloc_res.success:
                        return AdmitOutcome(ok=False, reason=alloc_res.error)
                    if alloc_res.new_pages:
                        self._record_grant(Reservation(
                            rid, to_label, 0, alloc_res.new_pages, trail, alloc_res.took_back,
                        ))

            page_size = self.config.tokens_per_page
            sink = step.sink
            # the counts are in tokens; the setting names the rows whose KV
            # grows by them, so they are a span this label can reserve
            reserve_ahead = ctx.reserve_whole_prefill
            ahead = ctx.chunk_tokens_after \
                if reserve_ahead.value is not SettingValue.UNSET else None
            # One pass for the reservations and the streams the in-flight mark
            # below covers. A segment against the sink (`segment_on_sink`) reserves
            # nothing (`_reserves`) and is not marked.
            marked: list[tuple[Segment, CacheStream]] = []
            # In a pool of one group, the rows whose pages already cover their
            # span are found in one call and marked after; the rest reserve
            # below. A pool with a window covers its later groups too, and a
            # chunked row reserves ahead, so those steps take every row here.
            ready: list[CacheStream] = []
            rows = step.segments
            repeats = ctx.repeats
            if not ctx.capture and not ahead and repeats == 1 and len(self._groups) == 1:
                ready, slow = self._arena.admit_rows(streams, rows, ctx.real_rows(), sink or None, page_size)
                rows = [rows[i] for i in slow]
            for segment in rows:
                if segment_on_sink(ctx, sink, segment):
                    continue
                rid, label = segment.request_id, segment.label
                if segment.span == 0:
                    # reserves nothing, and creates no stream for a label nothing created
                    stream = streams.get(rid, {}).get(label)
                    if stream is not None:
                        marked.append((segment, stream))
                    continue
                labels = streams.get(rid)
                stream = labels.get(label) if labels else None
                if stream is None:
                    if ctx.is_preplan:
                        # as the fork loop above: an abandoned stage removes it
                        self._preplan_new_labels.append((rid, label))
                    stream = self.ensure_label(rid, label)
                marked.append((segment, stream))
                # a chunked row reserves the rest of its walk up front, but in a window group only where
                # its allotment counts that (`_window_span`)
                span = segment.span * repeats
                walk_ahead = ahead.get(rid, 0) if ahead and reserve_ahead.holds_for(rid) else 0
                window_span = self._window_span(span, walk_ahead)
                span += walk_ahead
                seq_len = span + stream.stored_len
                # the common decode row: its pages already cover the token it
                # appends, so there is nothing to acquire and nothing to record
                if (
                    not stream.offloaded
                    and stream.page_indices.n * page_size >= seq_len
                    and (not stream.later or self._covers(stream, window_span))
                ):
                    continue
                for g in range(len(self._groups)):
                    before = self._host_reserved(rid)
                    tokens = (window_span if g else span) + stream.group(g).stored_len
                    alloc_res = self._alloc(rid, label, tokens, group=g, undoable=undoable)
                    # before the refusal below, which a growth of the host reservation can come with
                    self._note_cover(rid, before, undoable)
                    if not alloc_res.success:
                        return AdmitOutcome(
                            ok=False, reason=self._sized_refusal(step, ctx, alloc_res.error),
                        )
                    if alloc_res.new_pages:
                        self._record_grant(Reservation(
                            rid, label, g, alloc_res.new_pages, trail, alloc_res.took_back,
                        ))

            if ahead and self.kv_cache.clears_ends:
                for segment, stream in marked:
                    # a grant zeroed the last page a chunked row reserved, and this chunk can stop inside one before it
                    page, filled = divmod(stream.stored_len + segment.span, page_size)
                    if filled and stream.stored_len <= page * page_size and page < stream.page_indices.n - 1:
                        self.kv_cache.clear_end(stream.page_indices[page])

            # marked here rather than in plan so the mark also covers
            # admit -> plan, where an offload would otherwise release pages
            # this step has already been given. last, and only once every
            # reservation above succeeded, so a refusal here sets none.
            # (`_alloc` adds pages to a stream, never replaces it, and the
            # lock is held throughout, so the streams found above are current)
            self._arena.set_in_flight(ready, True)
            for _, stream in marked:
                stream.step_in_flight = True
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()
        # retention is applied at commit (see `_apply_retention`)

        return ADMIT_OK

    def _sized_refusal(
        self, step: KVStep, ctx: StepContext, error: AdmitFailedReason,
    ) -> AdmitFailedReason:
        """``error`` with the step's ``rows_fit`` and ``rows_fit_alone`` filled
        in, or a terminal refusal naming a request of the step that needs more
        pages than the whole pool has, the one ``error`` names first: no
        eviction can make that fit, so retrying it only spins until the client
        gives up. Caller holds ``_lock``.

        A request's footprint is every distinct page it would hold after the
        step: the ones its streams hold already, counted once where labels or
        requests share them, plus the ones `admit` would still reserve for each
        stream, a chunked row's whole walk included. A segment that runs against the sink holds and needs nothing,
        and a span-0 one needs nothing beyond what it holds, as in `admit`. The
        pool is every page but the sink, cached prefixes included, since those
        can be evicted. ``rows_sized`` is how many real rows were counted.
        """
        if not isinstance(error, AllocationFailed):
            return error
        sink = step.sink
        reserve_ahead = ctx.reserve_whole_prefill
        ahead = ctx.chunk_tokens_after \
            if reserve_ahead.value is not SettingValue.UNSET else None
        held: dict[str, set[int]] = {}
        needed: dict[tuple[str, str, int], int] = {}
        for segment in step.segments:
            rid = segment.request_id
            if row_on_sink(ctx, rid):
                continue
            # a row with every label on the sink still counts as a row that fits
            rows_pages = held.setdefault(rid, set())
            if segment_on_sink(ctx, sink, segment):
                continue
            stream = self._streams.get(rid, {}).get(segment.label)
            # a label `admit` hasn't reached yet holds nothing
            if stream is not None:
                rows_pages.update(stream.pages())
            if not self._reserves(ctx, sink, segment):
                continue
            walk_ahead = ahead.get(rid, 0) if ahead and reserve_ahead.holds_for(rid) else 0
            for g, group in enumerate(self._groups):
                part = None if stream is None else stream.group(g)
                pages = () if part is None else part.page_indices
                stored = 0 if part is None else part.stored_len
                # as `admit` reserves it: a chunked row's whole walk, or a window's step (`_window_span`)
                tokens = self._window_span(segment.span, walk_ahead) if g else segment.span + walk_ahead
                more = -(-(stored + tokens) // group.page_size) - len(pages)
                key = (rid, segment.label, g)
                needed[key] = max(needed.get(key, 0), more)
        extra: dict[str, int] = {}
        for (rid, _, _), more in needed.items():
            extra[rid] = extra.get(rid, 0) + max(more, 0)
        # in arena pages, as the pages above count; the message counts pages of every layer
        capacity = self._arena.max_num_pages - 1
        rows = list(held)
        # every row, not only the named one: a row refused ahead of one that
        # fills the pool names itself, and the eviction then takes the filler,
        # the only row holding pages
        for rid in sorted(rows, key=lambda rid: rid != error.request_id):
            own = len(held[rid]) + extra.get(rid, 0)
            if own > capacity:
                # the client reads this text, and the rid is the worker's
                # handle, not an id it sent
                return AdmitRuntimeError(
                    message=(
                        f"The request needs {self.config.pages_of(own, round_up=True)} pages of {self.name} for "
                        f"this step, more than the {self.config.pages_of(capacity)} the pool "
                        "holds; raise max_num_pages or shorten the request."
                    ),
                    request_ids=frozenset({rid}),
                )
        if error.request_id in rows:
            error.rows_fit = rows.index(error.request_id)
        resident: set[int] = set()
        new = alone = 0
        for rid in rows:
            resident |= held[rid]
            new += extra.get(rid, 0)
            if len(resident) + new > capacity:
                break
            alone += 1
        error.rows_fit_alone = alone
        error.rows_sized = len(rows)
        return error

    def rollback_admit(self, step: KVStep, ctx: StepContext) -> None:
        """Give back the pages this admit freshly acquired, and clear the
        ``step_in_flight`` marks over the step's segments as ``commit`` does.
        Does not touch pages retained by a shared prefix or a lease converted
        onto the stream.

        The arena ends as the admit found it, its free list in the same order
        and its trail the same, so the next admit takes the pages it takes on a
        TP rank that never ran this one.

        ``page_indices`` maps token position to page, so the reserved pages can
        only be dropped off the tail. If something else has extended the stream
        since, the tail can no longer be safely removed.

        Each host reservation that the admit's `KVAdmission.cover_move` grew goes back to its size before the admit.
        The rollback leaves three changes:

        - the cached pages the admit evicted, on the device (`grant`) and on the host (`CPUPagePool.reserve`)
        - a request that `KVAdmission.cover_move` turned guaranteed, with its allotment grown to its footprint. Only
          `remove_request` makes a request preemptible again, and the lock is free between the admit and this
          rollback, so a decision on another thread can already count what the request lends.
        - the ``generation`` of each stream that gave back pages

        Lockstep: no journal entry tells the followers about these changes or about their undo. Thus every exec admit
        that rank 0 runs must also run on each follower, with the same result, and a refused one must roll back there
        too. A lockstep pre-admit is undoable and changes no host reservation and no class.
        """
        self._touch_plan_cache()
        self._drop_resident_stage()
        with self._lock:
            # No owner check: a refused admit unwinds before `commit_done` is
            # released, and the only pre-admit (`StepExecutor._preplan_spec`) waits on
            # it and is unwound before another step admits, so no other
            # uncommitted step can hold marks on these streams.
            # `.get` as in `admit`: a refusal can come before a stream exists
            for segment in step.segments:
                stream = self._streams.get(
                    segment.request_id, {}
                ).get(segment.label)
                if stream is not None:
                    stream.step_in_flight = False
            mine = [held for held in self._admit_reserved_pages if ctx.is_real_row(held.rid)]
            covers = [cover for cover in self._admit_covers if ctx.is_real_row(cover.rid)]
            self._forget_step_reservations(ctx)
            # newest first, since each goes back to the front of the free list
            for rid, label, g, pages, trail, took_back in reversed(mine):
                stream = self._streams.get(rid, {}).get(label)
                if stream is None:
                    continue  # reset or removed under us; its pages went with it
                part = stream.group(g)
                if part.page_indices[-len(pages):] != pages:
                    logger.error(
                        "KV %s: cannot unwind %s/%s's admit — its pages are no "
                        "longer the tail of the stream (%d reserved, stream has "
                        "%d). Leaving them; the free pool is short by that much.",
                        self.name, rid, label, len(pages),
                        len(part.page_indices),
                    )
                    continue
                del part.page_indices[-len(pages):]
                self._arena.give_back(pages)
                self._arena.trail = trail
                # A guaranteed request takes back again what the grant took out of its taken-back pages, or it would
                # lend them. A rank that throws away a pre-admit its followers never made would then lend more.
                self.pool.recount(rid, took_back=took_back)
                # so an offload that claimed this stream mid-admit notices its
                # host copy no longer describes it and aborts
                part.generation += 1
            # newest first, since a later growth can use host room an earlier `KVAdmission._guarantee` gave up
            for rid, before in reversed(covers):
                self._uncover(rid, before)
            self.admission.measure_again()
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()

    def _forget_reservations(self, rid: int) -> None:
        """Drop ``rid``'s unwind record. Caller holds the lock."""
        self._admit_reserved_pages = [held for held in self._admit_reserved_pages if held.rid != rid]
        self._admit_covers = [cover for cover in self._admit_covers if cover.rid != rid]

    def _forget_step_reservations(self, ctx: StepContext) -> None:
        """Drop the unwind record of this step's rows only. Caller holds the lock."""
        self._admit_reserved_pages = [held for held in self._admit_reserved_pages if not ctx.is_real_row(held.rid)]
        self._admit_covers = [cover for cover in self._admit_covers if not ctx.is_real_row(cover.rid)]

    def _host_reserved(self, rid: int) -> int | None:
        return None if self._cpu_pool is None else self._cpu_pool.reserved.get(rid)

    def _note_cover(self, rid: int, before: int | None, undoable: bool) -> None:
        """Record for `rollback_admit` that an admit grew ``rid``'s host reservation from ``before``. Caller holds
        the lock."""
        after = self._host_reserved(rid)
        if after is None or (before is not None and after <= before):
            # unchanged, or `KVAdmission._guarantee` dropped it, which the rollback keeps
            return
        assert not undoable, (
            f"KV {self.name}: an undoable pre-admit grew {rid}'s host reservation, which no follower would make"
        )
        self._admit_covers.append(HostCover(rid, before))

    def _uncover(self, rid: int, before: int | None) -> None:
        """Put ``rid``'s host reservation back to ``before``. Caller holds the lock."""
        after = self._host_reserved(rid)
        # A request that turned guaranteed since holds no host reservation. One that is gone holds none either.
        if after is None or rid in self.pool.guaranteed or rid not in self._streams:
            return
        if before is None:
            self._cpu_pool.unreserve(rid)
        elif before < after:
            self._cpu_pool.shrink(rid, before)

    def _touch_plan_cache(self, rid: str | None = None, row: bool = True) -> None:
        """A stream of ``rid`` (any stream, when None) changed other than by a
        commit: the read-only plans no longer describe the streams if they
        hold that request. A padding row's reset after a replay holds nothing.

        ``row`` also marks its resident row stale. A touch of every stream
        doesn't: those are refused admits and abandoned pre-plans, which leave
        only pages past the row's committed columns."""
        self._planner.forget(rid)
        if row and rid is not None and self._resident is not None:
            self._resident.planner.mark_stale(rid)

    def _drop_resident_stage(self) -> None:
        """Pages a staged step reserved go back: the resident stage that names
        them goes too, as the runner's own does."""
        if self._resident is not None:
            self._resident.planner.drop_stage()

    def _maybe_apply_forks(self, step: KVStep, ctx: StepContext):
        for (from_label, to_label) in step.pre_forks:
            for rid in self._forking_rids(step, ctx):
                self._apply_fork(rid, from_label, to_label)

    def _pending_fork_state(
        self, step: KVStep, ctx: StepContext
    ) -> dict[tuple[str, str], tuple[int, int]]:
        """``(stored_len, generation)`` each pre-fork will hand its target.

        Staging cannot run the fork (`copy_pages` would race the default
        stream), so the target's length and bumped generation are read ahead
        and the copy happens at promotion.
        """
        pending: dict[tuple[str, str], tuple[int, int]] = {}
        if not step.pre_forks:
            return pending
        with self._lock:
            for (from_label, to_label) in step.pre_forks:
                for rid in self._forking_rids(step, ctx):
                    labels = self._streams.get(rid, {})
                    src = labels.get(from_label)
                    dst = labels.get(to_label)
                    if src is None or dst is None:
                        continue
                    pending[(rid, to_label)] = (
                        src.stored_len, dst.generation + 1,
                    )
        return pending

    def plan(self, step: KVStep, ctx: StepContext) -> dict[str, KVPlanOutput]:
        """
        Returns list of sequence views per plan label
        """
        assert not (self._preplanned and ctx.is_preplan), (
            "KV preplan is already pending; clear_preplan before planning a "
            "different step ahead"
        )
        laps = PhaseLaps(f"{ctx.plan_phase}.{self.name}.")
        self.reset_default_cursors()
        if ctx.resident is not None:
            # the replay fills the slot's addressing, so no later step may skip staging it
            self._addressing.forget(ctx.slot_lease.slot)
            bucket = ctx.slot_lease.bucket
            if bucket in ctx.resident.host_plan_free:
                # nothing reads a plan of this step, and its graph fills the addressing
                return KVPlanOutputs({})
            if (bucket, self._resident.key) in ctx.resident.lengths_only:
                # its graph fills the addressing and the attention's page arrays;
                # a promoted step keeps the resident plan its pre-plan staged
                plan = ctx.resident_plan
                held = self._lengths_plan
                if held is not None and held[0] is plan:
                    return held[1]
                out = KVPlanOutputs({
                    plan.writes.streams[self._resident.key].label: KVPlanOutput(
                        self._resident.decode_indptrs(plan, bucket.bs),
                    ),
                })
                self._lengths_plan = (plan, out)
                return out
        if self._preplanned:
            if self._preplan_key == self._plan_key(step, ctx):
                self._current_plan_states = self._preplan_states
                res = self._cached_plan_output

                # Promotion: apply the fork copies staging left undone; see
                # `_pending_fork_state`.
                self._maybe_apply_forks(step, ctx)
                self.prefix_cache.copy_image_ends()

                self._preplan_new_labels = []
                # the promoted step runs, so no stream changed under the plans
                self.clear_preplan(promoted=True)
                laps.lap("promote")
                return res
            # A different step reached the GPU thread before the one planned
            # ahead (e.g. a new request's prefill while a decode step sits
            # pre-planned): it must not be served the staged plan's pages.
            # Undo the staged plan's side effects and plan inline.
            self.clear_preplan()

        # Forks run ahead of the views, which record length and generation;
        # staging only reads what the fork will land.
        if ctx.is_preplan:
            pending = self._pending_fork_state(step, ctx)
        else:
            pending = {}
            self._maybe_apply_forks(step, ctx)
            self.prefix_cache.copy_image_ends()

        laps.lap("forks")
        res = self._planner.plan(step, ctx, pending)
        laps.lap("full")
        if ctx.resident is None:
            self._build_addressing(res, step, ctx)
        laps.lap("setup_states")
        self._mark_preplanned(step, ctx, res)
        return res

    def _build_addressing(self, res: "KVPlanOutputs", step: KVStep, ctx: StepContext) -> None:
        """Build where the step writes, into the pre-plan's states when it is pre-planned."""
        states = self._preplan_states if ctx.is_preplan else self._current_plan_states
        # an eager write runs outside the graph, so it is never staged
        lease = None if step.eager_write else ctx.slot_lease
        for g, outputs in enumerate(res.groups):
            states.update(self._addressing.build(outputs, g, lease, fence=step.eager_write and ctx.is_preplan))

    def _mark_preplanned(self, step: KVStep, ctx: StepContext, res: "KVPlanOutputs") -> None:
        if ctx.is_preplan:
            self._preplan_key = self._plan_key(step, ctx)
            self._preplanned = True
            self._cached_plan_output = res

    @property
    def supports_preplan(self):
        return True

    @staticmethod
    def _plan_key(step: KVStep, ctx: StepContext):
        """What identifies the step a pre-plan was staged for: its segments
        and the replay slot it was leased on."""
        lease = ctx.slot_lease
        return tuple(step.segments), (lease.slot if lease is not None else None), step.fork_rids, step.sink

    @staticmethod
    def _forking_rids(step: KVStep, ctx: StepContext):
        """The step's real rows its forks apply to: all of them unless it names some."""
        return [
            rid for rid in ctx.padded_request_ids
            if not row_on_sink(ctx, rid)
            and (step.fork_rids is None or rid in step.fork_rids)
        ]

    @staticmethod
    def _reserves(ctx: StepContext, sink: frozenset, segment: Segment) -> bool:
        """Whether `admit` reserves pages for ``segment``: it writes tokens,
        and not against the sink. `_sized_refusal` counts the same ones."""
        return bool(segment.span) and not segment_on_sink(ctx, sink, segment)

    def clear_preplan(self, promoted: bool = False):
        if not promoted:
            self._touch_plan_cache()
            self._drop_resident_stage()
        # The staged step is not going to run. Staging only read the
        # pre-forks, and the caller's `rollback_admit` gave back admit's pages,
        # so what is left to undo is the streams admit created.
        with self._lock:
            # labels the staged step invented are removed, not rewound to 0:
            # a stream at 0 that nothing asked for is still a stream
            for rid, label in reversed(self._preplan_new_labels):
                stream = self._streams.get(rid, {}).pop(label, None)
                if stream is not None:
                    self.pool.release(rid, stream, stream.pages(), windows=held_pages(stream.later))
                    stream.free_lists()
                    self.pool.recount(rid)
            self._preplan_new_labels = []
        # rebind rather than clear: a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_key = None
        self._preplan_states = {}
        self._cached_plan_output = None

    @property
    def tp_group(self) -> CommGroup | None:
        """The TP group of the ranks this pool spans, which hold the same requests; None on one worker."""
        return None if self._comm_group is None else self._comm_group.tp_group

    def defer_correct_len(self, correction: Correction) -> None:
        """Move each of the correction's streams through `correct_len` once it falls due: at an `admit`, or at its
        request's offload or drop, which take the stream at the length it settles at. Until then the request isn't
        settled (`in_step`), and neither moves it. A move whose count read raises stays held, and the next admit raises
        again."""
        with self._lock:
            self._deferred.hold(correction)

    def apply_held_corrections(self) -> frozenset[str]:
        """Move every stream by every correction held, due or not (`HeldCorrections.apply_all`), and return the
        requests that held one."""
        if not self._deferred:
            return frozenset()
        with self._lock:
            held = self._deferred.rids()
            self._deferred.apply_all(self.correct_len)
        return held

    def correct_len(self, rid: str, label: str, delta: int) -> None:
        """Move a stream's stored length by ``delta`` tokens, pages kept: a
        speculative verify step commits its whole block and its rejected tail
        is taken back here once the acceptance is known. The generation moves
        so an offload claimed against the old length fails its guard."""
        with self._lock:
            stream = self._streams.get(rid, {}).get(label)
            if stream is None:
                raise KeyError(f"KV {self.name}: no stream {label!r} for request {rid}")
            # an admitted step's addressing was planned from the old length
            assert not stream.step_in_flight, (
                f"KV {self.name}: correct_len on {rid}/{label} between admit and commit"
            )
            if delta == 0:
                return
            before = stream.stored_len
            for part in stream.groups:
                part.stored_len = max(0, part.stored_len + delta)
                part.generation += 1
            # The read-only plans no longer describe the stream. Its resident row does, but for the host's copy of its
            # length: a resident verify step advanced the row's length on the device by what it kept, and a
            # host-planned one left the row to be written whole (`ResidentPlanner._note_host_step`).
            self._touch_plan_cache(rid, row=False)
            if self._resident is not None:
                self._resident.correct(rid, stream.stored_len - before)
            if delta < 0 and len(self._groups) == 1:
                self._drop_sealed_tail(rid, label, stream)
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()

    def _drop_sealed_tail(self, rid: str, label: str, stream: CacheStream) -> None:
        """After a rewind the next write must not land on a sealed page other owners
        still read: the pages from the write position on leave through `Pool.release`, and
        the one the length ends inside is replaced by a copy."""
        page_size = self.config.tokens_per_page
        first = stream.stored_len // page_size
        tail = stream.page_indices[first:]
        if not self._arena.any_sealed(tail):
            return
        keep: list[int] = []
        if stream.stored_len % page_size:
            keep = self._arena.acquire(1)
            if keep is None:
                raise RuntimeError(
                    f"KV {self.name}: no free page to copy the sealed page "
                    f"{rid}/{label} rewound into"
                )
            self.kv_cache.copy_pages(tail[:1], keep)
        del stream.page_indices[first:]
        stream.page_indices.extend(keep)
        self.pool.release(rid, stream, tail, windows=())
        # its keys and cursor name pages this stream no longer holds
        stream.chain = None
        self.pool.recount(rid)
        if self._resident is not None:
            # its block table row names the pages it gave back
            self._resident.planner.mark_stale(rid)

    def commit(self, step: KVStep, ctx: StepContext):
        streams = self._streams
        kept = self._retentions
        if not step.commit:
            self._planner.forget()
        self._planner.note_writes(step.segments)
        # the index only sees real rows of a non-capture step; checked once
        index_on = self._index is not None and not ctx.capture
        windows = self._windows
        # atomic against admit_retrieve reading stored_len on another thread
        with self._lock:
            writes = self._host_writes
            if writes is not None:
                writes.commits += 1
                # read by `after_output_copy` once the worker has seen this step finish
                object.__setattr__(step, "commits", writes.commits)
            # committed, so there is nothing left to unwind
            if self._admit_reserved_pages or self._admit_covers:
                self._forget_step_reservations(ctx)
            is_pad = ctx.is_padding_row
            sink = step.sink
            rows = () if ctx.capture else step.segments
            repeats = ctx.repeats
            if repeats != 1:
                self.prefix_cache.allow_repeats(repeats)
            if (
                rows and repeats == 1 and self._index is None and not windows and not _DEBUG_ASSERTS
                and not (kept and any(segment.request_id in kept for segment in rows))
            ):
                # nothing to index, adopt, retain or check: the arena moves
                # every row's counts in one call, and hands back the ones it can't
                slow = self._arena.commit_rows(streams, rows, ctx.real_rows(), sink or None, step.commit)
                rows = [rows[i] for i in slow]
            for segment in rows:
                if is_pad(segment.request_id) or (sink and (segment.request_id, segment.label) in sink):
                    continue  # ran against SINK_PAGE, holds nothing
                stream = streams[segment.request_id][segment.label]
                # cleared before the `step.commit` test: a step that keeps no
                # tokens (image_gen, action_gen) still read these pages, and
                # leaving the mark set would make the request unevictable
                stream.step_in_flight = False
                span = segment.span * repeats
                if step.commit and span > 0:
                    # a host copy taken mid-step would predate the span, and the reload would lose it; but an offload
                    # claims no stream a step is admitted on, and admit takes no offloaded one (`_claim_for_offload`)
                    assert not stream.offloaded, (
                        f"KV {self.name}: a step commits {span} tokens to {segment.request_id}/{segment.label}, which "
                        "was offloaded mid-step"
                    )
                    stream.stored_len += span
                    if stream.converted and self._world_size > 1 and stream.chain is not None:
                        # Above one rank a hit is stamped at commit, which every rank runs in step order,
                        # so every rank evicts the same pages.
                        self._index.touch(stream.page_indices[:stream.chain.cursor] + held_pages(stream.later))
                    # committed, so there is no refused admit left for a re-probe to answer
                    stream.converted = False
                    policy = None
                    if kept and segment.request_id in kept:
                        policy = kept[segment.request_id].get(segment.label)
                        # adopted at the first commit that reaches the prefix, before which nothing past it exists
                        if policy is not None and stream.stored_len < policy.protected_prefix:
                            policy = None
                    if policy is not None:
                        self._adopt_retention(stream, policy, segment)
                    touched = []
                    if stream.span_cursor is not None and (stream.chain is not None or _DEBUG_ASSERTS):
                        written = stream.stored_len + stream.released
                        touched = stream.span_cursor.advance(written - span, written)
                        if _DEBUG_ASSERTS:
                            self._assert_layout(segment, stream, touched, ctx)
                    if index_on and stream.chain is not None:
                        self.prefix_cache.file_pages(segment, stream, ctx, touched, span)
                    # so a claim taken in a window the mark misses still fails
                    # `_commit_offload`'s generation guard
                    stream.generation += 1
                    for g, group in windows:
                        part = stream.group(g)
                        part.stored_len += span
                        part.generation += 1
                        # What the window's layers can no longer read goes back to the pool, as
                        # below. No touch: this commit already dropped the read-only plans of
                        # the rows it writes, and a resident row's ring of the group needs no write
                        # for a release (`kv.resident._WindowGroup`).
                        self._apply_retention(segment.request_id, stream, group.retention, g, touch=False)
                    if windows and segment.request_id in self.pool.allotments:
                        self._settle_window_allotment(segment, stream)
                    # The layout's retention, if it keeps one: drop what aged
                    # past the context budget now that this step's tokens
                    # count. Here, under the lock and before `commit_done`
                    # lets the next step pre-plan, so no admitted plan
                    # addresses the pages this frees (this step's own kernels
                    # may still be reading them, but every later user of the
                    # pages queues behind them on the node's stream, the host
                    # pool's copies included)
                    if policy is not None:
                        self._apply_retention(segment.request_id, stream, policy)
            # post-forks copy what this step just wrote, so they land after the
            # spans above are counted
            for (from_label, to_label) in step.post_forks:
                for rid in self._forking_rids(step, ctx):
                    self._apply_fork(rid, from_label, to_label)
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()
            if _POISON_PAGES and self.kv_cache.clears_ends and not ctx.capture:
                self._assert_ends_clear(step, ctx)

    def _assert_ends_clear(self, step: KVStep, ctx: StepContext) -> None:
        """The step showed no row what an earlier owner left past its end (`clear_grants`)."""
        for segment in step.segments:
            stream = self._streams.get(segment.request_id, {}).get(segment.label)
            if stream is None or segment_on_sink(ctx, step.sink, segment):
                continue
            page, end = divmod(stream.stored_len, self.config.tokens_per_page)
            if end and self.kv_cache.holds_poison(stream.page_indices[page], end):
                raise AssertionError(
                    f"KV {self.name}: {segment.request_id}/{segment.label} ends at token {end} of page "
                    f"{stream.page_indices[page]}, and the pool never cleared what follows"
                )

    def _assert_layout(
        self, segment: Segment, stream: CacheStream, touched: list[tuple[int, int]], ctx: StepContext,
    ) -> None:
        """Debug only, since it looks the layout up per segment."""
        overrides = self._overrides[segment.request_id]
        layout = overrides.kv_layout[segment.label]
        walk = ctx.walk_of(segment.request_id) if ctx.request_walks else ctx.graph_walk
        where = f"KV {self.name}: {segment.request_id}/{segment.label}"
        for index, _ in touched:
            assert stream.span_cursor.spans[index].walk == walk, (
                f"{where}: {walk} wrote into span {index}, which its layout gives to "
                f"{stream.span_cursor.spans[index].walk}"
            )
        # a verify step commits its whole block, into the layout's scratch, and the next admit takes the rejected
        # entries back
        written, bound = stream.stored_len + stream.released, layout.slots(overrides.loop_caps) + layout.scratch
        assert written <= bound, (
            f"{where}: committed {written} slots, past its layout's spans, growth and scratch ({bound})"
        )

    # Partial release behind a protected prefix (windowed generation): a
    # request that generates in windows commits each window's K/V and, once
    # its context horizon fills, drops the oldest generated pages while the
    # prompt prefix stays. Two routes to the same page-floored front release:
    # a request layout's `RetentionPolicy`, applied inside the commit
    # that reaches its prefix — the served route, safe under pre-planning —
    # and the explicit `protect_prefix` / `release_oldest` pair for a driver
    # that runs between steps. Ported from #198's PagedAllocationManager
    # (merceod) onto the pool's streams.

    @torch.compiler.disable
    def protect_prefix(
        self, request_id: str, num_tokens: int, label: str | None = None,
    ) -> None:
        """Mark the first ``num_tokens`` committed tokens of the stream as never
        releasable. Set once, after the prefix commits and before any release;
        idempotent at the same value."""
        if label is None:
            label = self._default_label
        with self._lock:
            stream = self._streams[request_id][label]
            if num_tokens < 0 or num_tokens > stream.stored_len:
                raise ValueError(
                    f"protect_prefix({num_tokens}) outside the committed {stream.stored_len} "
                    f"tokens of request {request_id!r} label {label!r}"
                )
            if stream.released:
                raise ValueError(
                    f"protect_prefix must precede any release_oldest for request "
                    f"{request_id!r} label {label!r}"
                )
            if stream.protected_prefix not in (0, num_tokens):
                raise ValueError(
                    f"protected prefix already {stream.protected_prefix} tokens for "
                    f"request {request_id!r} label {label!r}, got {num_tokens}"
                )
            stream.protected_prefix = num_tokens

    def _adopt_retention(
        self, stream: CacheStream, policy: RetentionPolicy, segment: Segment,
    ) -> None:
        """Take the policy the stream's layout keeps: the protected prefix
        must be committed and agree with any earlier one (`protect_prefix`).
        Under the lock."""
        if policy.protected_prefix > stream.stored_len:
            raise ValueError(
                f"retention for request {segment.request_id!r} label {segment.label!r} "
                f"protects {policy.protected_prefix} tokens but only "
                f"{stream.stored_len} are committed"
            )
        if stream.protected_prefix not in (0, policy.protected_prefix):
            raise ValueError(
                f"protected prefix already {stream.protected_prefix} tokens for "
                f"request {segment.request_id!r} label {segment.label!r}, got "
                f"{policy.protected_prefix}"
            )
        stream.protected_prefix = policy.protected_prefix
        stream.retention = policy

    def _apply_retention(
        self, rid: str, stream: CacheStream, policy: RetentionPolicy, group: int = 0, touch: bool = True,
    ) -> int:
        """Release what ``policy`` no longer keeps of the stream's pages in group ``group``: the
        layout's policy, or a group's. ``touch`` runs `_touch_plan_cache`. Under the lock."""
        part, page_size = stream.group(group), self._groups[group].page_size
        excess = (len(policy.released_pages(part.stored_len + part.released, page_size)) * page_size
                  - part.released)
        if excess <= 0:
            return 0
        if touch:
            self._touch_plan_cache()
            self._touch_plan_cache(rid)
        return self._release_oldest_locked(rid, stream, excess, policy.protected_prefix, group)

    def _settle_window_allotment(self, segment: Segment, stream: CacheStream) -> None:
        """On the commit that writes the last of a stream's prompt, drop its window groups' share of
        the allotment to the pages they hold. The allotment covers the prompt, and the pages a window
        released while the prompt filled stayed in it for the prompt's later steps; past the prompt a
        window's pages only cycle, so what it doesn't hold (or need for the layout's scratch) is room
        again. A guaranteed request also keeps the pages its largest later step may open before that step's
        commit releases the window's oldest (`StreamLayout.tail_pages`). A growth loop that runs before the
        last span ends the prompt early here, as it does for the first group's allotment. Under the lock."""
        rid = segment.request_id
        layout = self._held_layout(rid, segment.label)
        if layout is None:
            return
        prompt = sum(span.length for span in layout.spans)
        written = stream.stored_len + stream.released
        overrides = self._overrides[rid]
        if not written - segment.span < prompt <= written or segment.label not in overrides.opened_labels(self._nodes):
            return
        caps = dict.fromkeys(overrides.loop_caps or (), 0)
        excess = 0
        for g, group in self._windows:
            part = stream.group(g)
            kept = max(len(part.page_indices), -(-(part.stored_len + layout.scratch) // group.page_size))
            if rid in self.pool.guaranteed and layout.growth:
                # a verify step's scratch can open a page more from another place in a page than it would from here
                kept = max(kept, layout.tail_pages(group.page_size, group.retention))
            excess += max(0, layout.pages(caps, group.page_size, group.retention, self.config.max_chunk_tokens) - kept)
        self.pool.resize(rid, -excess)
        self.pool.recount(rid)

    def _release_oldest_locked(
        self, rid: str, stream: CacheStream, num_tokens: int, protected_prefix: int, group: int = 0,
    ) -> int:
        """The page-floored front release shared by ``release_oldest`` and the
        commit-time retention, of the stream's pages in group ``group``, behind
        ``protected_prefix`` tokens. Under the lock."""
        page_size = self._groups[group].page_size
        part = stream.group(group)
        first = (protected_prefix + page_size - 1) // page_size
        releasable = part.stored_len // page_size - first
        k = min(num_tokens // page_size, releasable)
        if k <= 0:
            return 0
        freed = part.page_indices[first:first + k]
        del part.page_indices[first:first + k]
        part.stored_len -= k * page_size
        part.released += k * page_size
        part.generation += 1
        # A window's pages only cycle: its allotment keeps room for the pages that replace these, which for a page
        # another stream still holds is the room `Pool.shared` kept for it (`Pool.release`).
        self.pool.release(rid, stream, freed, windows=freed if group else ())
        self.pool.recount(rid)
        return k * page_size

    @torch.compiler.disable
    def release_oldest(
        self, request_id: str, num_tokens: int, label: str | None = None,
    ) -> int:
        """Free the oldest unprotected committed tokens of a live stream, whole
        pages only, compacting the page list so the remaining stream stays
        contiguous in page-list order. Returns the tokens actually freed.

        The freed span starts at the first page fully past the protected
        prefix; a page straddling the protection boundary and a partially
        filled tail page are never freed, so the realized release can fall
        short of ``num_tokens`` by up to a page — callers re-offer the
        shortfall next time (see ``WindowedKVSession``). ``stored_len`` drops
        by exactly the freed count and ``generation`` moves, so a prefix a
        backend gathered out of these pages is re-read (the dense backend keys
        its gathered prefix on it). Positions are not touched: the tokens that
        remain keep the absolute positions their K/V was written with.

        Refused under an admitted step (its plan addresses these pages) and
        while the stream is offloaded or being retrieved.
        """
        if label is None:
            label = self._default_label
        with self._lock:
            stream = self._streams[request_id][label]
            if stream.step_in_flight:
                raise RuntimeError(
                    f"release_oldest on request {request_id!r} label {label!r} under an "
                    "admitted step; release between steps"
                )
            if stream.offloaded or stream.read_pending:
                raise RuntimeError(
                    f"release_oldest on request {request_id!r} label {label!r} while its "
                    "pages are offloaded or in transfer"
                )
            self._touch_plan_cache()
            self._touch_plan_cache(request_id)
            return self._release_oldest_locked(request_id, stream, num_tokens, stream.protected_prefix)

    # Eviction

    @property
    def moves(self) -> bool:
        return self.pool.lending

    @moves.setter
    def moves(self, moves: bool) -> None:
        self.pool.lending = moves

    @property
    def supports_eviction(self):
        return self._cpu_pool is not None

    @property
    def frees_at_commit(self) -> bool:
        # Pages that left a window or a layout's retention (`_apply_retention`). A cache hit names its pages, so
        # with the prefix cache open every rank has to hand out the same ones. With host pages, the moves between two
        # steps evict and index pages too, so on every rank they come after what the last commit indexed.
        return self._orders_host or (
            self._world_size > 1 and self._index is not None and bool(self._windows or self._retentions)
        )

    supports_drop = True

    def is_offloaded(self, rid: str) -> bool:
        """True from the moment an offload claims the request, not just once
        its pages are on the host.

        ``check_ready`` gates admission on this, so the window where the copy
        is still in flight must not look schedulable — and the worker's victim
        filter must not pick a request that is already on its way out.
        """
        if self._cpu_pool is None:
            return False
        if self._cpu_pool.is_offloaded(rid):
            return True
        # every writer of `_streams` holds the lock, and the worker calls this
        # from its victim filter while steps are running. reentrant, so callers
        # already under the lock are unaffected
        with self._lock:
            return any(
                stream.offloaded for stream in self._streams.get(rid, {}).values()
            )

    def residency(self, rid: str) -> Residency:
        if rid in self._dropped:
            return Residency.DROPPED
        return Residency.ON_HOST if self.is_offloaded(rid) else Residency.RESIDENT

    def settled(self, rid: str) -> bool:
        """Whether every verify correction ``rid`` holds is due (`HeldCorrections.settled`), so its host length reads
        as it will once they apply."""
        with self._lock:
            return self._deferred.settled(rid)

    def in_step(self, rid: str) -> bool:
        """Whether a step or a read is in flight on ``rid``'s pages, or a verify step's correction of it waits for a
        step still to commit. A TP follower replays rank 0's move of it only after: rank 0 moved it settled, and its
        corrections fall due at the same commit here."""
        with self._lock:
            return not self._deferred.settled(rid) or any(
                stream.step_in_flight or stream.read_pending for stream in self._streams[rid].values()
            )

    def check_drop(self, rid: str, tokens: int) -> str | None:
        if self._world_size > 1 and not self._counts:
            return (
                f"KV {self.name}: dropping {rid} on one of {self._world_size} ranks "
                "would leave them holding different pages"
            )
        residency = self.residency(rid)
        if residency is Residency.ON_HOST:
            return f"KV {self.name}: {rid} has a host copy, which a drop would leave behind"
        if residency is Residency.DROPPED:
            return f"KV {self.name}: {rid} is dropped already, and its rebuild hasn't landed"
        with self._lock:
            if rid in self.pool.guaranteed or not self.can_leave(rid):
                return (
                    f"KV {self.name}: {rid} is guaranteed, has a step or a read in flight on its pages, holds a verify "
                    "step's correction not due yet, or holds a lease no walk's admit has taken over"
                )
            # due, since it is movable: the drop is checked against the length they settle at
            self._deferred.apply_request(rid, self.correct_len)
            if self._rebuilt.get(rid, -1) >= self._written(rid):
                return f"KV {self.name}: {rid} has written nothing since its rebuild landed, which a drop would waste"
            if not self._overrides[rid].rebuildable:
                return f"KV {self.name}: {rid} can't be rebuilt on this worker"
            held = self._laid_out_tokens(rid)
            if any(layout.spans for layout in (self._overrides[rid].kv_layout or {}).values()) and held != tokens:
                return f"KV {self.name}: {rid}'s rebuild would write {tokens} tokens, but its label holds {held}"
        return None

    def _rebuild_pages(self, rid: str) -> int:
        """The most pages ``rid``'s rebuild holds at once, at most what a request may take. It writes the prompt and the
        ids sampled since in one step, and a window lets none of them go before that commits."""
        pages = 0
        for label, layout in (self._overrides[rid].kv_layout or {}).items():
            if layout.spans:
                slots = max(self._streams[rid][label].stored_len, sum(span.length for span in layout.spans))
                ungrown = dict.fromkeys((loop for loop, _ in layout.growth), 0)
                pages += self.config.stream_pages(layout.rebuilt(slots), ungrown)
        return min(pages, self.config.request_pages)

    def _laid_out_tokens(self, rid: str) -> int:
        # `check_drop` allows at most one laid-out label
        laid_out = [label for label, layout in (self._overrides[rid].kv_layout or {}).items() if layout.spans]
        return sum(self._streams[rid][label].stored_len for label in laid_out)

    def drop(self, rid: str, tokens: int) -> int:
        """Take ``rid``'s KV off the device without a host copy, and return the
        number of pages freed. Pages the index also holds stay cached, where they
        can be evicted, and the rest go back to the free list."""
        with self._lock:
            refusal = self.check_drop(rid, tokens)
            if refusal is not None:
                raise RuntimeError(refusal)
            # under the lock, so no other step allocates between the two counts
            free, room = self._arena.num_free, self.pool.spare()
            # It returns with the larger of its prompt and its history (the tokens its KV held, released
            # ones included, and the sample its next step writes) and one page more, at most its footprint.
            # A request dropped partway through its prompt still writes the rest.
            streams = self._streams[rid].values()
            written = self._written(rid)
            history = -(-(written + 1) // self.config.tokens_per_page)
            returns = max(
                self.admission.asks_again(rid),
                sum(self._one_more(stream.groups, history, stream.footprint) for stream in streams),
                self._rebuild_pages(rid),
            )
            held = self._laid_out_tokens(rid)
            self.reset_request(rid, free=True)
            self._dropped[rid] = Dropped(returns, held)
            self.admission.vacate(rid, room)
            return self._arena.num_free - free

    def prepare_rebuild(self, rid: str, rebuild: Rebuild) -> None:
        """Lay ``rid``'s label out again to hold the slots its drop checked, which its rebuild writes: the label's
        spans, the last grown by the ids sampled since but the newest (`StreamLayout.rebuilt`). A keyed label
        extends its keys by those ids, as the decode steps that sampled them did.

        The growth loop's cap and the layout's ``max_growth`` drop by what the last span grew, so the
        footprint stays the one at intake. The decode step that samples an id keys it, so a label that keys
        generation also extends its chain by the newest id.
        """
        overrides = self._overrides[rid]
        laid_out = [label for label, layout in (overrides.kv_layout or {}).items() if layout.spans]
        if not laid_out:
            return
        (label,) = laid_out
        layout, held = overrides.kv_layout[label], self._dropped[rid].held
        rebuilt, grown = layout.rebuilt(held), held - sum(span.length for span in layout.spans)
        assert len(rebuild.sampled) - 1 == grown, (
            f"KV {self.name}: {rid}'s rebuild writes {len(rebuild.sampled) - 1} ids past its layout, but its drop "
            f"checked {grown} slots past it"
        )
        # hashed outside the lock, as `PrefixCache.root_chain` does
        keys = self._rebuilt_keys(overrides, label, layout, rebuild.sampled[:-1])
        with self._lock:
            ((loop, slots),) = layout.growth
            self._overrides[rid] = replace(
                overrides,
                kv_layout={
                    **overrides.kv_layout,
                    label: replace(
                        rebuilt, max_growth=None if layout.max_growth is None else layout.max_growth - grown,
                    ),
                },
                loop_caps={**overrides.loop_caps, loop: overrides.loop_caps[loop] - grown // slots},
                **keys,
            )
            stream = self._streams[rid][label]
            stream.forget_chain()
            self._lay_out(rid, label, stream)
            self.prefix_cache.seed(rid, label, stream)
            if stream.chain is not None and (overrides.prefix_decode or {}).get(label):
                stream.chain.extend([rebuild.sampled[-1]], self.config.tokens_per_page)
            prefix_chain = stream.chain
        # `KVAdmission.make_room` can measure this request's refusal again before its next `reserve` roots the chain
        if prefix_chain is not None and self._index is not None:
            self.prefix_cache.root_chain(prefix_chain)

    def _rebuilt_keys(
        self, overrides: KVReqConfig, label: str, layout: StreamLayout, grown: Sequence[int],
    ) -> dict[str, dict]:
        """``label``'s keys and tail once its last span has grown by the ``grown`` ids, or nothing when the request
        keys nothing there. The page those ids leave partly filled is keyed as a prompt's last page."""
        keys = overrides.keys_of(label)
        if not keys:
            return {}
        page_size, root = self.config.tokens_per_page, overrides.prefix_root
        extended = PrefixChain.seed(
            keys, list((overrides.prefix_tail or {}).get(label) or ()), layout.spans, page_size, root=root,
        )
        extended.extend(list(grown), page_size)
        keys, tail = extended.keys[:extended.keyed_pages], extended.unkeyed
        if tail:
            keys.append(page_key(keys[-1] if keys else root, tail, extended.unkeyed_items))
        return {
            "prefix_keys": {**overrides.prefix_keys, label: keys},
            "prefix_tail": {**(overrides.prefix_tail or {}), label: tail},
        }

    def land_rebuild(self, rid: str) -> None:
        with self._lock:
            if self._dropped.pop(rid, None) is not None:
                self._rebuilt[rid] = self._written(rid)

    def _written(self, rid: str) -> int:
        """The tokens ``rid``'s longest stream has written, released ones included."""
        return max((stream.stored_len + stream.released for stream in self._streams[rid].values()), default=0)

    def offload(self, rid: str) -> int:
        """Move every stream of ``rid`` to host memory. Returns the device pages
        it made reusable: pages that reach the free list, and pages then held
        only by the index.

        A stream whose pages don't fit on the host keeps them, so a partial
        offload still frees whatever did fit.

        Device pages go back to the arena only once every stream has been
        copied: a step admitted before the claim can still run its fork copy,
        and that copy reads one of these streams.

        A victim `KVAdmission.preempt` chose that doesn't move comes off its earmark with
        nothing freed.
        """
        if self._cpu_pool is None or rid not in self._streams:
            return 0
        claimed, read_futures = self._claim_for_offload(rid)
        if not claimed:
            with self._lock:
                self.admission.settle(rid, 0)
            return 0
        released: set[str] = set()
        try:
            # blocking work OUTSIDE the lock: drain the in-flight reads, then
            # copy each claimed stream to host
            if read_futures:
                wait(read_futures)
            moved = [
                claim for claim in claimed
                if self._offload_stream(
                    rid, claim, [fingerprint(self.prefix_cache.root, key) for key in claim.keys],
                )
            ]
            if not moved:
                return 0
            # sync so the release can't precede the copy
            self._cpu_pool.sync()
            freed, released = self._commit_offload(rid, moved)
            return freed
        finally:
            self._abandon_claims(
                rid, [c.label for c in claimed if c.label not in released]
            )
            with self._lock:
                self.admission.settle(rid, 0)

    def _offload_stream(
        self, rid: str, claim: ClaimedStream, rooted: list[bytes],
    ) -> bool:
        """False when the host can't hold ``claim``."""
        with self._lock:
            keyed = self._filed(rooted, claim.groups[0].page_indices)
            copies = self._cpu_pool.place(
                rid=rid, label=claim.label, groups=claim.groups, keys=rooted[:keyed],
                position=claim.position, protected_prefix=claim.protected_prefix,
            )
        if copies is None:
            return False
        self._cpu_pool.copy_out(self.kv_cache.tensor, copies)
        return True

    def _filed(self, rooted: list[bytes], pages: list[int]) -> int:
        """How many of ``pages``, counted from the first, are filed in the index under ``rooted``. A page that
        lost the insert race is a private copy, so the count stops at it."""
        filed = 0
        for key, page in zip(rooted, pages, strict=False):
            if self._index.page_for(key) != page:
                break
            filed += 1
        return filed

    def _claim_for_offload(
        self, rid: str
    ) -> tuple[list[ClaimedStream], list[Future]]:
        """Take ownership of every offloadable stream of ``rid``.

        Claiming all of them under one lock is what makes each ``pages``
        complete: `_alloc` refuses a claimed stream, so nothing can extend one
        behind us while the copies run.
        """
        claimed: list[ClaimedStream] = []
        read_futures: list[Future] = []
        with self._lock:
            streams = self._streams.get(rid, {})
            # refuse the whole request, not the marked streams: a step is
            # already admitted against these pages and the caller has other
            # victims. the eviction retries once the step commits
            if any(stream.step_in_flight for stream in streams.values()):
                return [], []
            # A stream offloaded before `plan` copies its cached image end would reload without it.
            if self.prefix_cache.awaits_image_end(streams.values()):
                return [], []
            # Its verify steps' corrections, under the lock of the claim: the host copy keeps the length they settle
            # at. One not due yet waits for a step still to commit (`can_leave`), as a step in flight does.
            if not self._deferred.settled(rid):
                return [], []
            self._deferred.apply_request(rid, self.correct_len)
            for label, stream in streams.items():
                if stream.offloaded or not stream.page_indices:
                    continue
                stream.offloaded = True
                chain = stream.chain
                claimed.append(ClaimedStream(
                    label=label,
                    groups=on_pages(stream.groups, stream.pages()),
                    position=stream.position,
                    protected_prefix=stream.protected_prefix,
                    # past a front release `page_indices[k]` is no longer page k of the chain
                    keys=(
                        chain.keys[:chain.cursor]
                        if self._index is not None and chain is not None and not stream.released
                        else []
                    ),
                ))
                if stream.read_future is not None:
                    read_futures.append(stream.read_future)
        return claimed, read_futures

    def _commit_offload(
        self, rid: str, moved: list[ClaimedStream]
    ) -> tuple[int, set[str]]:
        """Free the device pages of streams whose host copy is good.

        All-or-nothing over the request: a stream mutated while the lock was
        down (a fork copy is the one writer the `_alloc` guard can't catch) may
        have a torn host copy, and that fork's source is one of these streams,
        so the whole request stays on device rather than half of it.
        """
        # its resident slot goes with the offload (`Engine.offload_request`)
        self._touch_plan_cache(rid, row=False)
        with self._lock:
            streams = self._streams.get(rid, {})
            for claim in moved:
                stream = streams.get(claim.label)
                if stream is None or any(
                    part.generation != held.generation for part, held in zip(stream.groups, claim.groups, strict=True)
                ):
                    # removed, or written to behind us. Releasing nothing here
                    # leaves every claim for `_abandon_claims` to undo.
                    return 0, set()
            # counted under the lock, since a probe on another thread can retain
            # index pages
            freed = sum(self._reusable(page) for claim in moved for page in held_pages(claim.groups))
            # a victim still moves when it shares its pages with another victim, or frees only its allotment
            if not freed and not self.admission.moves_to_host(rid):
                return 0, set()
            room = self.pool.spare()
            for claim in moved:
                stream = streams[claim.label]
                # the offload takes its pages off the allotment too, so every page it frees is room
                self.pool.release(
                    rid, stream, held_pages(claim.groups), refund=False, windows=held_pages(claim.groups[1:]),
                )
                # Offload changes residency, not logical stream contents.
                stream.reset(freed=True, content_reset=False)
                if claim.keys:
                    self._cpu_pool.insert_keys(rid, claim.label)
            # a stream the host couldn't take keeps its pages, and so its allotment
            if self.admission.moves_to_host(rid) and self.admission.unwritten(rid):
                self.admission.vacate(rid, room)
            else:
                self.pool.recount(rid)
                self.admission.settle(rid, self.pool.spare() - room)
            return freed, {claim.label for claim in moved}

    def _reusable(self, page: int) -> bool:
        """Whether ``page`` reaches the free list, or is left to the index alone,
        once the request releases it."""
        owners = self._arena.owners(page)
        return owners == 1 or (owners == 2 and self._index is not None and self._index.holds(page))

    def _abandon_claims(self, rid: str, labels: list[str]) -> None:
        """Undo claims that never became an offload.

        Drops any host copy already made for them — a raise mid-copy would
        otherwise leave one behind, and `reload` would then hand the stream
        fresh pages while it still holds its own.
        """
        with self._lock:
            streams = self._streams.get(rid, {})
            for label in labels:
                self._cpu_pool.discard(rid, label)
                stream = streams.get(label)
                if stream is not None:
                    stream.offloaded = False

    @staticmethod
    def _offloading_message(rid: str, label: str) -> RequestOffloading:
        return RequestOffloading(
            message=(
                f"request {rid!r} stream {label!r} is being offloaded to host "
                "memory; retry once it has been reloaded"
            ),
            label=label,
            request_id=rid,
        )

    def can_offload(self, rid: str) -> bool:
        """False for a guaranteed request, which reserves what it grows into so that nothing preempts it."""
        return rid not in self.pool.guaranteed

    def can_reload(self, rid: str) -> bool:
        """Whether `KVAdmission.reload_room` covers the pages ``rid``'s reload takes. A request that asks again after
        its move to the host reloads only once admitted."""
        if self._cpu_pool is None or not self._cpu_pool.is_offloaded(rid):
            return False
        with self._lock:
            if self.prefix_cache.unsent or (self.admission.decides and rid in self.admission.asks):
                return False
            return self._reload_pages(rid) <= self.admission.reload_room(rid)

    def _reload_pages(self, rid: str) -> int:
        """The pages ``rid``'s reload takes: those the index no longer holds, and those it holds evictable."""
        needed = 0
        evictable = () if self._index is None else self._index.evictable()
        for state in self._cpu_pool.offloaded[rid].values():
            run = self._index.pages_for(state.keys) if self._index is not None else []
            # the reload retains these, so an evictable one takes room as a copied page does
            needed += len(state.host_pages) - len(run) + sum(page in evictable for page in run)
        return needed

    def return_pages(self, rid: str, asked: int) -> int:
        """Pages a request asking for ``asked`` to return from the host may take beyond its reload: the larger of
        ``asked`` and its reload plus a page per stream (`_one_more`, as a drop counts a history), less the reload."""
        reloaded = grown = 0
        for label, state in self._cpu_pool.offloaded[rid].items():
            reloaded += len(state.host_pages)
            first = len(state.groups[0].page_indices)
            grown += self._one_more(state.groups, first, self._streams[rid][label].footprint)
        return max(asked, grown, reloaded) - reloaded

    @staticmethod
    def _one_more(groups: Sequence[GroupPages], first: int, footprint: int | None) -> int:
        """``first`` pages in the first of ``groups`` and one page more, at most ``footprint``, and the pages the later
        groups hold, which have no footprint of their own."""
        later = sum(len(part.page_indices) for part in groups[1:])
        return later + (first + 1 if footprint is None else min(first + 1, footprint))

    def reload(self, rid: str) -> bool:
        """Bring every offloaded stream of ``rid`` back on device.

        Keyed pages the index still holds are taken from it, and the rest come
        from the host. False when the device can't fit them right now; nothing
        moves in that case, so the caller can evict further and try again.
        A request that asks again after its move to the host reloads only once admitted.
        """
        # an offload gave its resident slot up, so its next step writes the row whole
        self._touch_plan_cache(rid, row=False)
        if self._cpu_pool is None or not self._cpu_pool.is_offloaded(rid):
            return False
        with self._lock:
            if self.admission.decides and rid in self.admission.asks:
                return False
            states = dict(self._cpu_pool.offloaded[rid])
            # a reload is a hit, so `lookup` marks the pages recently used
            runs = {
                label: self._index.lookup(state.keys) if self._index is not None else []
                for label, state in states.items()
            }
            for run in runs.values():
                self._arena.retain(run)
            needed = sum(len(state.host_pages) - len(runs[label]) for label, state in states.items())
            # retaining the runs already took their evictable pages out of the room, so the check runs
            # even when the index holds every page
            fits = not self.admission.decides or needed <= self.admission.reload_room(rid)
            pages = self.grant(rid, ", ".join(states), needed, 0) if fits else None
            if pages is None:
                for run in runs.values():
                    self._arena.release(run)
                return False
            returning = self.admission.returning(rid)
            copies = PageCopies(gpu=pages, cpu=[])
            for label, state in states.items():
                run = runs[label]
                stream = self.ensure_label(rid, label)
                at = len(copies.cpu)
                host = state.host_pages
                # the run the index holds stands in for the first group's leading pages
                stream.restore(on_pages(state.groups, run + pages[at:at + len(host) - len(run)]))
                if rid in self.pool.allotments and returning is None:
                    # the offload took them off the allotment
                    self.pool.resize(rid, len(host))
                stream.position = state.position
                stream.protected_prefix = state.protected_prefix
                copies.cpu.extend(host[len(run):])
            if returning is not None:
                self.admission.land_reload(rid)
            else:
                self.pool.recount(rid)
        # The streams stay marked offloaded while the copies are queued outside
        # the lock, so nothing extends or claims their pages.
        self._cpu_pool.copy_in(self.kv_cache.tensor, copies)
        # sync outside the lock: orders the reload H2D copies before attention
        # reads them, but the pages are already assigned so it touches no
        # shared state
        self._cpu_pool.sync()
        with self._lock:
            for label, state in states.items():
                # released with the copy still queued, since the next write to a host page queues behind it
                self._cpu_pool.discard(rid, label)
                self._streams[rid][label].offloaded = False
                run = runs[label]
                if len(run) < len(state.keys):
                    copied = self._streams[rid][label].page_indices[len(run):len(state.keys)]
                    self._index.insert_run(state.keys[len(run):], copied, run[-1] if run else None)
        return True

    def _add_host_copy(self, copy: HostCopy) -> None:
        self._arena.retain(copy.pages)
        self._host_copies.append(copy)
        for key in (*copy.keys, *copy.states):
            self._arriving.setdefault(key, copy)

    def _forget_arriving(self, copy: HostCopy) -> None:
        for key in (*copy.keys, *copy.states):
            if self._arriving.get(key) is copy:
                del self._arriving[key]

    def _index_arrived(self) -> None:
        """Index the pages of every copy from the host that has landed, unless rank 0 orders it."""
        if self._host_copies and not self._orders_host:
            with self._lock:
                self._land_host_copies()

    def _land_host_copies(self, count: int | None = None) -> int:
        """Under the lock: index the pages of the oldest ``count`` copies from the host, or of every one that has
        landed, drop those copies' references, and return how many there were. They land in the order they started."""
        if count is None:
            count = sum(1 for _ in takewhile(
                lambda copy: copy.event is not None and copy.event.query(), self._host_copies,
            ))
        landing, self._host_copies = self._host_copies[:count], self._host_copies[count:]
        landed = []
        for copy in landing:
            # the parent may have left the index while the copy was in flight
            parent = None if copy.parent is None else self._index.page_for(copy.parent)
            linked = 0
            if copy.parent is None or parent is not None:
                linked = self._index.insert_run(copy.keys, copy.pages[:len(copy.keys)], parent)
            # the index takes the copy's reference on all but the first page of each state
            taken: set[int] = set()
            for name, (page, *rest) in copy.states.items():
                parent = self._index.page_for(copy.state_at)
                if parent is not None and self._index.insert(name, page, parent, rest=rest):
                    taken.update(rest)
            self._forget_arriving(copy)
            self._cpu_pool.arena.release(copy.host_pages)
            self._arena.release([page for page in copy.pages if page not in taken])
            if copy.stream.host_copy is copy:
                if copy.stream.chain is not None:
                    copy.stream.chain.from_host += linked
                copy.stream.host_copy = None
                copy.stream.read_pending = copy.stream.read_future is not None
                self.note_looked_up(copy.rid)
                landed.append(copy)
            copy.landed = True
        for copy in landed:
            self._release_hold(copy.rid, copy.stream)
            self.pool.recount(copy.rid)
        return len(landing)

    def reclaimable(self, rid: str) -> int:
        """The device pages ``rid`` holds, or 0 when offloading it would free none
        of them, when it is offloaded already, or when it is admitted but hasn't run."""
        with self._lock:
            streams = self._streams.get(rid, {})
            for stream in streams.values():
                if any(self._reusable(page) for page in reversed(stream.page_indices)):
                    return sum(len(stream.pages()) for stream in streams.values())
            return 0

    def get_offload_priority(self, rid: str) -> float:
        """What `reclaimable` counts, the most reclaimable first."""
        return float(self.reclaimable(rid))

    def publish(
        self,
        request_id: str,
        node_name: str | None = None,
        graph_walk: str | None = None,
        *,
        final: bool = False,
    ):
        # Hold the lock across both, so a remove_request on another thread can't run between them.
        with self._lock:
            [snapshot] = self._publish_snapshots([request_id], node_name, graph_walk, final=final)
            return self.publish_from_snapshot(request_id, snapshot, node_name, graph_walk)

    def publish_for_step(
        self,
        request_id: str,
        node_name: str | None,
        graph_walk: str | None,
    ):
        return self.publish(
            request_id, node_name=node_name, graph_walk=graph_walk,
        )

    def publish_snapshot_batch(
        self,
        request_ids: list[str],
        node_name: str | None,
        graph_walk: str | None,
    ) -> list:
        return self._publish_snapshots(request_ids, node_name, graph_walk, final=False)

    def publish_snapshot_for_step(
        self,
        request_id: str,
        node_name: str | None,
        graph_walk: str | None,
    ):
        return self._publish_snapshots([request_id], node_name, graph_walk, final=False)[0]

    def _publish_snapshots(
        self, request_ids: list[str], node_name: str | None, graph_walk: str | None, *, final: bool,
    ) -> list:
        """For each request, the length, page count and generation of each label it would publish now, or None. The
        page lists are copied only when a publication is finished, which in a steady decode loop is never.

        One lock and a plain loop, since this runs for every request on every step."""
        out = []
        append = out.append
        streams_of = self._streams.get
        overrides_of = self._overrides.get
        with self._lock:
            for request_id in request_ids:
                streams = streams_of(request_id)
                overrides = overrides_of(request_id)
                if streams is None or overrides is None:
                    append(None)
                    continue
                labels = overrides.get_publish_labels(
                    node_name, graph_walk, list(streams), final=final,
                )
                if not labels:
                    append(None)
                    continue
                snap = []
                for label in labels:
                    stream = streams.get(label)
                    if stream is not None:
                        snap.append((
                            label, stream.stored_len, len(stream.page_indices),
                            stream.reset_generation,
                        ))
                append(tuple(snap) if snap else None)
        return out

    def publish_from_snapshot(
        self,
        request_id: str,
        snapshot,
        node_name: str | None,
        graph_walk: str | None,
    ):
        """``publish`` as of the snapshot: the lengths are the snapshot's, so a
        step that committed in between (the next one is already running when
        the worker finishes a publication) does not leak into it. A commit
        only appends pages, so the snapshot's page count still names the
        pages it saw. A reset or a fork in between replaces the list (the
        stream's ``reset_generation`` moves); the snapshot describes pages
        that no longer exist then, and the stream is published as it stands."""
        del node_name, graph_walk
        if not snapshot:
            return None
        with self._lock:
            streams = self._streams.get(request_id)
            if streams is None:
                return None
            seq_info = {}
            for label, seq_len, num_pages, reset_generation in snapshot:
                stream = streams.get(label)
                if stream is None:
                    continue
                if stream.reset_generation != reset_generation:
                    seq_len = stream.stored_len
                    num_pages = len(stream.page_indices)
                    reset_generation = stream.reset_generation
                pages = list(stream.page_indices[:num_pages])
                seq_info[label] = KVSequenceInfo(
                    seq_len=seq_len,
                    latest_kv_transfer_info=self._transfer.get_kv_transfer_info(
                        request_id=request_id,
                        label=label,
                        page_indices=pages,
                        seq_len=seq_len,
                        reset_generation=reset_generation,
                    ),
                    page_indices=pages,
                    reset_generation=reset_generation,
                )
        if not seq_info:
            return None
        return PublishedKVInfo.build_for_rank(
            rank=self._rank, world_size=self._world_size, seq_info=seq_info,
        )

    def publish_after_stop(
        self,
        request_id: str,
        node_name: str | None,
        graph_walk: str | None,
    ):
        return self.publish(
            request_id,
            node_name=node_name,
            graph_walk=graph_walk,
            final=True,
        )

    def reset_request(self, rid: str, free: bool=False):
        self._touch_plan_cache(rid)
        streams = self._streams.get(rid)
        if streams is None:
            return
        # drain in-flight reads OUTSIDE the lock (their pages must not be reused
        # until they finish writing); the transfer thread doesn't touch _streams
        for stream in streams.values():
            if stream.read_future is not None:
                wait([stream.read_future])
        with self._lock:
            self._deferred.forget(rid)
            for stream in self._streams.get(rid, {}).values():
                assert not stream.offloaded and stream.host_copy is None, (
                    f"KV {self.name}: reset {rid}, whose pages are on their way to or from the host"
                )
                # a rewind would put the next write on the stream's first page,
                # over a sealed one its other owners still read. drop the pages
                # and let the next write allocate; `free` asks for the same
                self.prefix_cache.drop_lease(rid, stream)
                # here, not in `CacheStream.reset`: an offload resets the stream
                # too, and the probe after its reload still owes the same length
                stream.converted = False
                pages = stream.pages()
                drop = free or self._arena.any_sealed(pages)
                if drop:
                    # before the reset, which clears the lists ``pages`` may alias
                    self.pool.release(rid, stream, pages, windows=held_pages(stream.later))
                stream.reset(freed=drop)
                # a stale cursor or generated key would misfile what the rerun writes
                stream.forget_chain()
            self.pool.recount(rid)
            # the pages above were released, so any record of them is stale
            self._forget_reservations(rid)
            for label, stream in self._streams.get(rid, {}).items():
                self.prefix_cache.seed(rid, label, stream)
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()

    def remove_request(self, rid: str):
        self._touch_plan_cache(rid)
        streams = self._streams.get(rid)
        if streams is not None:
            # drain in-flight reads outside the lock; see reset_request
            for stream in streams.values():
                if stream.read_future is not None:
                    wait([stream.read_future])
        with self._lock:
            if _DEBUG_ASSERTS and rid in self._streams:
                self._report_underuse(rid)
            with self.admission.removing(rid):
                if rid in self._streams:
                    for stream in self._streams[rid].values():
                        self.prefix_cache.drop_lease(rid, stream)
                        self._release_hold(rid, stream)
                        self.pool.release(rid, stream, stream.pages(), windows=held_pages(stream.later))
                        stream.free_lists()
                if self._cpu_pool is not None:
                    self._cpu_pool.remove_request(rid)
                # handle-keyed, and this releases the handle: a survivor would be
                # unwound against whichever request is given this handle next
                self._forget_reservations(rid)
                self._streams.pop(rid, None)
                self._looked_up.discard(rid)
                self._overrides.pop(rid, None)
                self._retentions.pop(rid, None)
                self._deferred.forget(rid)
                self._dropped.pop(rid, None)
                self._rebuilt.pop(rid, None)
                self._wire_rids.pop(rid, None)
                self.prefix_cache.forget(rid)
                self._transfer.remove_request(rid)
            if _DEBUG_ASSERTS:
                self.assert_pages_conserved()

    def _report_underuse(self, rid: str) -> None:
        overrides = self._overrides[rid]
        for label, layout in (overrides.kv_layout or {}).items():
            stream = self._streams[rid].get(label)
            footprint = layout.pages(overrides.loop_caps, self.config.tokens_per_page)
            peak = 0 if stream is None else stream.peak
            if footprint > peak:
                logger.warning(
                    "KV %s: request %s held at most %d pages on label %s against a footprint of %d",
                    self.name, rid, peak, label, footprint,
                )

    def assert_pages_conserved(self) -> None:
        """Check the owner counts against the streams holding the pages, on the
        device and on the host. Each assertion names the rule it checks."""
        with self._lock:
            arena = self._arena
            owned = self._owned_pages(arena, "device")

            # the sink belongs to no request, so count it by hand. `frontier`
            # is the page each stream is still writing into, plus any it holds
            # past that
            refs: dict[int, int] = {SINK_PAGE: 1}
            frontier: set[int] = set()
            if self._index is not None:
                for page in self._index.pages():
                    refs[page] = refs.get(page, 0) + 1
            for streams in self._streams.values():
                for stream in streams.values():
                    for part, group in zip(stream.groups, self._groups, strict=True):
                        for page in part.page_indices:
                            refs[page] = refs.get(page, 0) + 1
                        full = part.stored_len // group.page_size
                        frontier.update(part.page_indices[full:])
                    if stream.lease is not None:
                        # held for a stream `admit` has not converted yet
                        for page in stream.lease.pages():
                            refs[page] = refs.get(page, 0) + 1
                    for page in stream.hold or []:
                        refs[page] = refs.get(page, 0) + 1
            copying = Counter(page for copy in self._host_copies for page in copy.pages)
            for page, n in copying.items():
                refs[page] = refs.get(page, 0) + n
            for states in self.prefix_cache.states.values():
                for _, page in states.held:
                    refs[page] = refs.get(page, 0) + 1

            counts = dict(zip(owned, arena.owners_of(owned), strict=True))
            assert counts == refs, (
                "owner counts disagree with the streams naming the pages: "
                + ", ".join(
                    f"page {page} owned {counts.get(page, 0)}, "
                    f"named {refs.get(page, 0)}"
                    for page in sorted(set(counts) | set(refs))
                    if counts.get(page, 0) != refs.get(page, 0)
                )
            )

            # a copy from the host holds its pages without reading them, so its references don't make a page shared
            unsealed = [
                page for page in owned
                if counts[page] - copying[page] > 1 and not arena.is_sealed(page)
            ]
            assert not unsealed, f"pages shared before they were sealed: {unsealed}"

            crowded = sorted(
                page for page in frontier if arena.owners(page) != 1
            )
            assert not crowded, (
                f"pages still being written into, but not owned alone: {crowded}"
            )

            for rid, allotment in self.pool.allotments.items():
                charged = sum(
                    hold.charged for states in self.prefix_cache.states.values()
                    for (holder, _), hold in states.held.items() if holder == rid and not hold.lent
                )
                assert allotment.for_state == charged, (
                    f"{rid}'s leases charged it {charged} pages for the states it holds, but its allotment counts "
                    f"{allotment.for_state}"
                )
                for label, stream in self._streams[rid].items():
                    stale = stream.lent - {*stream.pages(), *stream.leased(), *(stream.hold or ())}
                    assert not stale, f"{rid}/{label} counts pages it no longer holds as lent: {sorted(stale)}"
            windows = [
                page for streams in self._streams.values() for stream in streams.values()
                for page in (*held_pages(stream.later), *(stream.lease.pages()[len(stream.lease.groups[0]):]
                                                           if stream.lease is not None else ()))
            ] if self._windows else []
            self.pool.assert_counted(windows, self.admission.decides)
            if self._index is not None:
                self._index.assert_evictable()
            for rid in self.admission.asks:
                on_host = self.on_host(rid)
                if rid in self._dropped or on_host:
                    held = [
                        page for stream in self._streams[rid].values()
                        for page in (*stream.pages(), *stream.leased())
                    ]
                    assert not held, f"{rid} waits {'on the host' if on_host else 'dropped'}, holding pages {held}"
            self.admission.assert_consistent()
            if self._cpu_pool is not None:
                self._assert_host_pages_conserved()

    @staticmethod
    def _owned_pages(arena: PageArena, pool: str) -> list[int]:
        """The pages ``arena`` holds, checked against its free list."""
        total = arena.max_num_pages
        free = arena.free_pages()
        owned = [page for page, owners in enumerate(arena.owners_of(range(total))) if owners > 0]
        both = sorted(set(free) & set(owned))
        assert not both, f"pages both free and owned in the {pool} pool: {both}"
        assert len(free) + len(owned) == total, (
            f"{total} pages in the {pool} pool, but {len(free)} free and {len(owned)} owned"
        )
        return owned

    def _assert_host_pages_conserved(self) -> None:
        pool = self._cpu_pool
        host = pool.arena
        owned = self._owned_pages(host, "host")
        pool.index.assert_evictable()
        refs = Counter(pool.index.pages())
        for streams in pool.offloaded.values():
            for state in streams.values():
                refs.update(state.host_pages)
        for copy in self._host_copies:
            refs.update(copy.host_pages)
        if self._host_writes is not None:
            refs.update(self._host_writes.host_pages_held())
        counts = dict(zip(owned, host.owners_of(owned), strict=True))
        assert counts == dict(refs), (
            "host owner counts disagree with the index and requests naming the pages: "
            + ", ".join(
                f"page {page} owned {counts.get(page, 0)}, named {refs.get(page, 0)}"
                for page in sorted(set(counts) | set(refs))
                if counts.get(page, 0) != refs.get(page, 0)
            )
        )
        unmoved = sum(pool._unmoved_by(rid) for rid in pool.reserved)
        assert pool._unmoved == unmoved, f"the host counts {pool._unmoved} pages set aside, but requests hold {unmoved}"

    def post_warmup_validate(self):
        """Assert ``num_free_pages``, and whether the worker moves requests, are identical across every rank of the
        instance

        Catches YAML drift (e.g. ``cpu_offload_pages`` set on one rank
        but not another), allocator-init bugs, and any future code path
        that adds requests asymmetrically before ``warmup`` returns. The
        vote itself is synchronizing, so no extra barrier is needed on the
        success path.
        """
        if self._comm_group.world_size == 1:
            return
        free, moves = self._arena.num_free, int(self.pool.lending)
        lo, neg_hi, moves_lo, neg_moves_hi = self._comm_group.agree([free, -free, moves, -moves])
        if moves_lo != -neg_moves_hi:
            raise RuntimeError(
                f"KV cache {self.name!r} lends what guaranteed requests haven't written on some ranks of its instance "
                "and not on others, so the ranks count different room. Whether the worker moves requests follows the "
                "node's rebuild policy and the pool's host pages, which every rank must share."
            )
        if lo != -neg_hi:
            raise RuntimeError(
                f"KV cache {self.name!r} has asymmetric num_free_pages "
                f"across the ranks of its instance: min {lo}, max {-neg_hi}. v1 requires symmetric "
                "allocator state; check the YAML for per-rank-divergent "
                "max_num_pages / cpu_offload_pages, and any model code "
                "that calls add_request before warmup completes."
            )

    def cleanup(self):
        self._transfer.cleanup()

    def ensure_label(self, rid: str, label: str) -> CacheStream:
            if label not in self._streams[rid]:
                stream = self._streams[rid][label] = self._new_stream()
                self._lay_out(rid, label, stream)
                self.prefix_cache.seed(rid, label, stream)
            return self._streams[rid][label]

    def _new_stream(self) -> CacheStream:
        new = self._arena.new_stream
        return CacheStream(page_indices=new(), later=tuple(GroupPages(new()) for _ in self._windows))

    def _window_span(self, span: int, ahead: int) -> int:
        """The tokens a row reserves in a window group for a step that writes ``span`` with ``ahead`` more left of its
        chunked walk. Where the allotments count a window and a chunk (`PagedKVConfig.max_chunk_tokens`) that is the
        step alone: the next chunk takes the pages the window releases, which stay in the allotment (`Pool.release`)."""
        return span if self.config.max_chunk_tokens else span + ahead

    def _covers(self, stream: CacheStream, span: int) -> bool:
        """Whether the stream's pages in every group past the first already hold ``span`` more
        tokens: `admit` checks the first group's itself, as every pool has one."""
        for g in range(1, len(self._groups)):
            part = stream.later[g - 1]
            if len(part.page_indices) * self._groups[g].page_size < span + part.stored_len:
                return False
        return True

    # Admission, as `KVAdmission` decides it

    def ask(self, rid: str, node_name: str, graph_walk: str) -> AdmitOutcome | None:
        return self.admission.ask(rid, node_name, graph_walk)

    def reserve(
        self, rid: str, node_name: str, graph_walk: str, published: PublishedKVInfo | None,
    ) -> RoomMark | None:
        self._index_arrived()
        self.prefix_cache.root_chains(rid)
        return self.admission.reserve(rid, node_name, graph_walk, published)

    def reserve_past(
        self, rid: str, node_name: str, graph_walk: str, published: PublishedKVInfo | None,
    ) -> PassMark | None:
        refused = self.admission.refuse_past(rid)
        if refused is not None:
            return refused
        self.prefix_cache.root_chains(rid)
        return self.admission.reserve_past(rid, node_name, graph_walk, published)

    def unreserve(self, rid: str) -> None:
        self.admission.unreserve(rid)

    def grew_since(self, mark: RoomMark | PassMark) -> bool:
        return self.admission.grew_since(mark)

    def bind_oldest(self, is_oldest: Callable[[str], bool], is_oldest_return: Callable[[str], bool]) -> None:
        self.admission.bind_oldest(is_oldest, is_oldest_return)

    def stop_growing(self, rid: str) -> None:
        self.admission.stop_growing(rid)

    def replay(self, kind: MoveKind, rid: str | None, count: int, victims: list[str], label: str = "") -> None:
        """Make rank 0's ``kind`` move on this rank, or raise if the move doesn't fit it."""
        if kind in (MoveKind.TAKE, MoveKind.FILE, MoveKind.FETCH, MoveKind.ARRIVE):
            self._replay_host_copies(kind, rid, label, count)
        else:
            self.admission.replay(kind, rid, count, victims)

    def refuse_rebuild(self, rid: str) -> None:
        """Mark ``rid`` as a request no drop here can free, as rank 0 found when it took ``rid`` in."""
        with self._lock:
            assert rid not in self.admission.asks and rid not in self.pool.allotments, (
                f"KV {self.name}: rank 0 refused {rid} a rebuild after this rank counted its pages as rebuildable"
            )
            self._overrides[rid] = replace(self._overrides[rid], rebuildable=False)

    def refuse_drops(self, rid: str) -> None:
        """Mark ``rid``, admitted as a request a drop here can free, as one no drop can free from now on. As for a
        request marked so at its arrival, the host sets aside room for the pages it holds, or it turns guaranteed
        when the host has none (`KVAdmission.cover_move`). Open liveness gap: a borrower marked so while it holds lent
        pages it can't turn guaranteed past may wait on its lenders forever (see the xfail in
        test_kv_lending_liveness.py)."""
        assert self._world_size == 1, (
            f"KV {self.name}: {rid} lost its log above one rank, where no move tells the other ranks and no node keeps "
            "a log of a step that read more than its ids"
        )
        with self._lock:
            overrides = self._overrides[rid]
            if not overrides.rebuildable:
                return
            self._overrides[rid] = replace(overrides, rebuildable=False)
            if rid in self.pool.allotments:
                self.admission.cover_move(rid, 0, undoable=False)

    # What the cache holds of a request, which decides what it needs to be admitted

    def pages_needed(
        self, rid: str, asked: int, node_name: str, graph_walk: str, published: PublishedKVInfo | None,
    ) -> int:
        """The pages ``rid``, which holds no allotment and asked for ``asked``, would take now: less the cached pages
        another request holds, or what it returns with from a drop or the host. Caller holds the lock."""
        dropped = self._dropped.get(rid)
        if dropped is not None:
            return dropped.returns - self.prefix_cache.lent_hits(rid, dropped)
        if self.on_host(rid):
            return self._reload_pages(rid) + self.return_pages(rid, asked)
        whole, charged = self.prefix_cache.hits(rid, asked, node_name, graph_walk, published)
        return asked - whole + charged

    def on_host(self, rid: str) -> bool:
        return self._cpu_pool is not None and self._cpu_pool.is_offloaded(rid)

    def can_leave(self, rid: str) -> bool:
        """Whether ``rid``'s pages can leave the device now: no step or read is in flight on them, and it isn't
        dropped with a rebuild still to land, since the rebuild runs on its allotment. ``rid`` also stays while it
        holds a lease, until a walk's admit takes the lease over, and while it holds a recurrent
        state it hasn't loaded, which would keep the KV under it from eviction. The probe that took the lease
        moved the position counter, which a smaller hit after a move couldn't move back, and a walk the cache served
        keeps its KV only in the lease. Nor does it leave while it holds a verify step's correction not due
        yet: its length waits for a step still to commit, and applying the correction early on rank 0 alone would
        set its TP followers' plans apart."""
        if any(states.holds(rid) for states in self.prefix_cache.states.values()):
            return False
        return rid not in self._dropped and self._deferred.settled(rid) and not any(
            stream.step_in_flight or stream.read_pending or stream.lease is not None
            for stream in self._streams[rid].values()
        )

    def spare_allotment(self, rid: str, hit: int) -> int:
        """The pages of ``rid``'s allotment past the ones it has yet to write after a hit of ``hit`` pages, which
        `PrefixCache._hit_discount` left in it for the recurrent state at the hit's end. Caller holds the lock."""
        allotment = self.pool.allotments.get(rid)
        if allotment is None or rid in self.pool.guaranteed:
            return 0
        writes = self._dropped[rid].returns if rid in self._dropped else self.admission.allotted_for(rid)
        remaining, written = allotment.remaining, 0
        for stream in self._streams[rid].values():
            written += len(stream.pages())
            if stream.lease is not None:
                # the runner cuts the lease to the hit
                past = stream.lease.groups[0][hit:]
                remaining += sum(page not in stream.lent for page in past)
                written += sum(map(len, stream.lease.groups)) - len(past)
        return max(0, remaining - max(0, writes - written))

    def host_pages(self, rid: str) -> int | None:
        """The host pages that moving every stream of ``rid`` takes out of the host's room, past the pages the host
        set aside for it, or None when ``rid`` can't move there: the pool has no host memory, ``rid`` isn't resident
        or holds no page, or a stream holds a cached image end `plan` hasn't copied."""
        if self._cpu_pool is None or self.residency(rid) is not Residency.RESIDENT or self.admission.unwritten(rid):
            return None
        streams = self._streams[rid].values()
        if self.prefix_cache.awaits_image_end(streams):
            return None
        pages = 0
        for stream in streams:
            chain = stream.chain
            rooted = [] if self._index is None or chain is None or chain.rooted is None or stream.released else (
                chain.rooted[:chain.cursor]
            )
            pages += self._cpu_pool.takes(len(stream.pages()), rooted[:self._filed(rooted, stream.page_indices)])
        return max(0, pages - self._cpu_pool.reserved.get(rid, 0))

    def _check_ready(
        self, rid: str, label: str
    ) -> tuple[bool, AdmitRuntimeError | None]:
        """(ready, terminal failure). A failed retrieve is latched on the
        stream: the future can only be read once, but every later check has to
        keep reporting the stream as unusable."""
        if label not in self._streams[rid]:
            return True, None
        stream = self._streams[rid][label]
        if stream.read_future is not None and stream.read_future.done():
            future, stream.read_future = stream.read_future, None
            try:
                future.result()
            except Exception as e:
                stream.read_error = e
                stream.read_error_text, _ = client_error_text(
                    e, f"KV retrieve for request {rid} label {label!r} failed", log=logger,
                )
            else:
                stream.read_pending = False
        if stream.host_copy is not None and stream.host_copy.landed:
            stream.host_copy = None
            stream.read_pending = stream.read_future is not None
            self.note_looked_up(rid)
        if stream.read_error is not None:
            return False, AdmitRuntimeError(
                f"KV retrieve for request {rid} label {label!r} failed: {stream.read_error_text}"
            )
        return not stream.read_pending, None

    @staticmethod
    def _label_growth(step: KVStep) -> dict[tuple[str, str], int]:
        """(rid, label) -> what this step's commit adds to that stream."""
        growth: dict[tuple[str, str], int] = {}
        for segment in step.segments:
            key = (segment.request_id, segment.label)
            growth[key] = growth.get(key, 0) + segment.span
        return growth

    def _reserve_fork(
        self, rid: str, from_label: str,
        to_label: str, extra: int = 0, realloc: bool = False, undoable: bool = False,
    ) -> AllocResult:
        """Pages for a fork target, without moving anything into them.

        ``extra`` is how much the source still grows before the copy runs.
        """
        # TODO: handle realloc
        if from_label not in self._streams[rid]:
            if extra <= 0:
                # nothing to fork from and nothing this step adds; also the
                # shape a padded request produces during capture
                return AllocResult()
            # the source does not exist *yet*: this step's own segments create
            # it, and `extra` is what they will put in it. reserving nothing
            # here left `_apply_fork` copying onto an unbacked target
            self.ensure_label(rid, to_label)
            return self._alloc(rid, to_label, extra, undoable=undoable)
        from_stream = self._streams[rid][from_label]
        if from_stream.offloaded:
            # the target is a fresh stream an offload never claimed, so refuse
            # here: `_apply_fork` would copy from a source whose pages are gone
            return AllocResult(success=False, error=self._offloading_message(rid, from_label))
        self.ensure_label(rid, to_label)
        return self._alloc(
            rid, to_label, from_stream.stored_len + extra, undoable=undoable,
        )

    def _apply_fork(
        self, rid: str, from_label: str, to_label: str,
    ) -> None:
        """Copy a stream onto its fork target, over pages `_reserve_fork` took.

        Locked (reentrant): called from plan (pre-forks, else unguarded) and
        from the already-locked commit (post-forks).
        """
        self._touch_plan_cache(rid)
        with self._lock:
            if from_label not in self._streams[rid]:
                return
            from_stream = self._streams[rid][from_label]
            to_stream = self.ensure_label(rid, to_label)
            # sized off the source's length, not either side's page count:
            # both can hold more pages than the fork needs, and a target left
            # over-reserved by a refused admit used to make the copy lopsided
            n = -(-from_stream.stored_len // self.config.tokens_per_page)
            assert len(to_stream.page_indices) >= n, (
                f"fork target {rid}/{to_label} holds "
                f"{len(to_stream.page_indices)} pages but its source "
                f"{from_label} needs {n}; _reserve_fork under-reserved"
            )
            fork = to_stream.page_indices[:n]
            shared = [page for page, owners in zip(fork, self._arena.owners_of(fork), strict=True) if owners > 1]
            assert not shared, (
                f"fork target {rid}/{to_label} would be written over pages "
                f"{shared}, which another owner still reads; a fork target "
                "cannot be a stream the index holds"
            )
            self.kv_cache.copy_pages(
                from_stream.page_indices[:n], to_stream.page_indices[:n],
            )
            to_stream.stored_len = from_stream.stored_len
            to_stream.generation += 1
            to_stream.reset_generation += 1

    def _alloc(
        self, request_id: str, label: str, seq_len: int, group: int = 0, undoable: bool = False,
    ) -> AllocResult:
        """Pages for ``seq_len`` tokens of the stream's pages in group ``group``."""
        with self._lock:
            self.ensure_label(request_id, label)
            stream = self._streams[request_id][label]
            if stream.offloaded:
                # an offload claimed this stream: its pages are on their way to
                # the host, and `reload` is the only path that may re-take them
                return AllocResult(
                    success=False, error=self._offloading_message(request_id, label)
                )
            page_size = self._groups[group].page_size
            stream = stream.group(group)
            num_pages_needed = (seq_len + page_size - 1) // page_size
            num_new_pages = num_pages_needed - stream.page_indices.n
            # a stream that already holds enough pages acquires none, and has
            # nothing for ``rollback_admit`` to give back
            new_pages: list[int] = []
            took_back = 0
            if num_new_pages > 0:
                short = self.admission.cover_move(request_id, num_new_pages, undoable)
                allotment = self.pool.allotments.get(request_id)
                within = held_back = 0
                if allotment is not None:
                    within = min(num_new_pages, allotment.remaining)
                    held_back = min(num_new_pages, allotment.remaining - allotment.lends)
                new_pages = None if short else self.grant(
                    request_id, label, num_new_pages, num_new_pages - held_back, undoable,
                )
                if new_pages is None:
                    available = self.admission.allowance(request_id)
                    pages_short = short or num_new_pages - available
                    if not undoable:
                        # The grant needed the room and `pages_short` past the allotment, which for a guarantee
                        # `cover_move` found short is every page the request grows into. A refused pre-admit ran
                        # short of nothing, since exec admits the step again and may evict.
                        self.admission.ran_short(request_id, pages_short, flip=bool(short))
                    # A guarantee is short of room for every page its request grows into, not of the pages asked for.
                    # A pre-admit moves no host reservation, so `KVAdmission.cover_move` refuses it whenever one is due.
                    why = "" if not short else (
                        "; its host reservation has to grow, which a pre-admit leaves to the step's admit" if undoable
                        else f"; the host has no room for its move, so it turns guaranteed, which needs {short} pages "
                        "more than the room"
                    )
                    return AllocResult(
                        success=False,
                        error=AllocationFailed(
                            pages_short=pages_short,
                            request_id=request_id,
                            label=label,
                            message=(
                                f"Not enough free pages: requested {num_new_pages}, "
                                f"available {available} for request {request_id}, "
                                f"label {label}{why}."
                            ),
                        )
                    )
                stream.page_indices.extend(new_pages)
                if allotment is not None:
                    took_back = self.pool.take(request_id, within)
                stream.generation += 1
                # a later group's pages have no footprint of their own
                if not group and stream.footprint is not None and len(stream.page_indices) > stream.footprint:
                    self._report_overrun(request_id, label, stream)
                if _DEBUG_ASSERTS:
                    if not group:
                        stream.peak = max(stream.peak, len(stream.page_indices))
                    self.assert_pages_conserved()
        return AllocResult(new_pages=new_pages, took_back=took_back)

    def grant(self, rid: str, label: str, n: int, past: int, undoable: bool = False) -> list[int] | None:
        """Take ``n`` free pages for ``rid``, of which ``past`` go beyond what its allotment holds
        back from borrowers, evicting cached pages if too few are free. None when the pool is short, which on a
        leading pool means ``past`` is more than `KVAdmission.room_for`. The pages held back need no check, since the
        allotments never hold back more than the pool has.

        ``undoable`` evicts nothing, for a lockstep pool's pre-admit. Rank 0 can't put back a page it evicted for a
        stage it throws away, which a follower may never have planned."""
        if past and self._counts and past > self.admission.room_for(rid):
            return None
        pages = self._acquire(n)
        if undoable:
            return pages
        if pages is None and self._index is not None:
            # cached pages are the only ones that can be given back
            # without failing a request that is already running
            self._evict(n - self._arena.num_free)
            pages = self._acquire(n)
        if pages is None and self._counts:
            raise RuntimeError(
                f"KV {self.name}: {rid}/{label} could not take {n} pages that its allotment and the room "
                f"covered, so the allotments count pages the pool can't reach: {self._arena.num_free} free, "
                f"{len(self._index.evictable()) if self._index else 0} evictable, {self.pool.unused} allotted but "
                "unused"
            )
        return pages

    def _acquire(self, n: int) -> list[int] | None:
        pages = self._arena.acquire(n)
        if _POISON_PAGES and pages:
            self.kv_cache.poison(pages)
        return pages

    def _assert_scratch(self, step: KVStep, ctx: StepContext) -> None:
        for segment in step.segments:
            layout = self._held_layout(segment.request_id, segment.label)
            if layout is None or row_on_sink(ctx, segment.request_id) or (
                (segment.request_id, segment.label) in step.sink
            ):
                continue
            scratch = max([layout.scratch, *(span.scratch for span in layout.spans)])
            assert segment.span <= scratch, (
                f"KV {self.name}: {segment.request_id}/{segment.label}: a step that commits nothing "
                f"writes {segment.span} slots, past its layout's scratch of {scratch}"
            )

    def _report_overrun(self, rid: str, label: str, stream: CacheStream) -> None:
        """Log once per label that a request took more pages than its layout allows.

        The pool would then promise room it doesn't have, and the request's
        layout is the likely cause, so the line prints it. A label the request
        doesn't open is reported on its own, so the pages a batch writes there
        for every row don't hide a real overrun.
        """
        overrides = self._overrides[rid]
        reported = (label, label in overrides.kv_layout)
        if reported in self._overran:
            return
        self._overran.add(reported)
        logger.error(
            "KV %s: request %s took %d pages on label %s against a footprint of %d: layout %s, loop caps %s",
            self.name, rid, len(stream.page_indices), label, stream.footprint,
            overrides.kv_layout.get(label), overrides.loop_caps,
        )

    ### Submodule-level functionality
    # Label / layer cursors come from `AttentionResource`; the readers resolve
    # them. TODO: rename the `set_layer_idx` call sites and drop this alias.
    set_layer_idx = AttentionResource.set_default_layer_idx

    # Resident planning

    def max_repeats(self, step: KVStep, ctx: StepContext) -> int:
        """What the pool can hand over covers, one page a row at most: a refused
        admit would break the chain for pages a shorter run doesn't need. Past
        a row's reach (its pages, or ``max_seq_len``) there is no table row."""
        if ctx.resident is None or len(self._groups) > 1:
            # a window group's ring holds one step past its window (`_window_rings`)
            return 1
        step_rows = {(s.request_id, s.label) for s in step.segments if s.span and ctx.is_real_row(s.request_id)}
        with self._lock:
            # the room a refused admit would count: pages other requests' allotments hold aren't ours
            if self.pool.room() < max(len(step_rows), 1):
                return 1
            longest = max((
                self._streams[rid][label].stored_len for rid, label in step_rows
                if label in self._streams.get(rid, ())
            ), default=0)
        page_size = self._groups[0].page_size
        reach = min(self.config.max_seq_len, self.config.request_pages * page_size)
        return max(1, min(page_size, reach - longest))

    def _window_rings(self, max_span: int) -> list[tuple[int, int]]:
        """Each window group's (page size, ring columns) for its resident table (`kv.resident._WindowGroup`): the
        most pages its stream holds once the step's span of entries are on it, which its retention bounds."""
        return [
            (group.page_size, group.retention.max_pages(group.page_size, step=max_span))
            for group in self._groups[1:]
        ]

    def resident_refusal(self) -> str | None:
        if any(group.retention is None or group.retention.protected_prefix for group in self._groups[1:]):
            # a window group's ring addresses a page by its position less the window's releases
            return "a group past the first keeps a prefix or every entry, which only the first group's row holds"
        if self.kv_cache.layout is KVLayout.MLA:
            return f"the {self.kv_cache.layout.value} layout has no resident write path"
        if self._needs_remote_transfer:
            return "a pool read across nodes takes pages a resident row doesn't track"
        if self.placement is not None:
            return (
                "a context-parallel pool writes each token on one rank, at that rank's slot of the page "
                "(ContextParallel.write_slots), which the resident write path doesn't address"
            )
        return None

    def bind_resident(self, planner: "ResidentPlanner", key: str) -> None:
        from mstar.engine.resources.kv.resident import KVResidentTables

        page_size = self._groups[0].page_size
        self._resident = KVResidentTables(
            planner, key, page_size, self.config.block_table_width(page_size), self._window_rings(planner.max_span),
        )

    def resident_row(self, rid: int, slot: int, row: list[int], writes: "ResidentWrites") -> None:
        tables = self._resident
        label = writes.streams[tables.key].label
        stream = self._streams[rid][label]
        if stream.released:
            raise ValueError(
                f"KV {self.name}: {rid}/{label} released {stream.released} tokens, "
                "which a block table row can't address"
            )
        tables.row(stream.stored_len, stream.page_indices, slot, row, writes,
                   keep_len=rid in writes.held.get(tables.key, ()),
                   windows=[(part.released, part.page_indices) for part in stream.later])

    def resident_held(self) -> frozenset[int]:
        if not self._deferred:
            return frozenset()
        with self._lock:
            return self._deferred.rids()

    def resident_settle(self, kept: torch.Tensor) -> None:
        """A verify step's entries each row keeps, from its settle in the graph: a resident capture's commit
        advances each row's device length by them (`KVResidentTables.settle`)."""
        if self._resident is not None:
            self._resident.settle(kept)

    def resident_stage(self, plan: "ResidentPlan") -> None:
        tables, streams = self._resident, self._streams
        stream = plan.writes.streams[tables.key]
        label, planner = stream.label, tables.planner

        def window_pages(rid: int, g: int) -> tuple[int, list[int]]:
            part = streams[rid][label].later[g]
            return part.released, part.page_indices

        if not stream.reads:
            for rid in plan.moved:
                tables.refresh_len(streams[rid][label].stored_len, planner.slot_of(rid), plan.writes)
        tables.stage_step(
            plan, lambda rid: streams[rid][label].stored_len, lambda rid: streams[rid][label].page_indices,
            planner.rewrite, window_pages,
        )
        if _DEBUG_ASSERTS:
            for rid, slot in zip(plan.rids, plan.slots.tolist(), strict=True):
                held, stored = int(tables.host_len[slot]), streams[rid][label].stored_len
                assert held == stored, f"KV {self.name}: resident row of {rid} at {held}, its stream at {stored}"

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        tables = self._resident
        stream = step.streams[tables.key]
        if stream.reads:
            tables.gather(step, None, None)
            return
        state, *later = (
            self._addressing.captured_state(step.slot, (stream.label, g), step.bucket.num_tokens)
            for g in range(len(self._groups))
        )
        tables.gather(step, state.token_to_page, state.token_to_cache,
                      [(s.token_to_page, s.token_to_cache) for s in later])

    def resident_commit(self, step: "CapturedResidentStep") -> None:
        self._resident.commit(step)

    def resident_abandon(self, step: "CapturedResidentStep") -> None:
        self._resident.abandon(step)

    def resident_advance(self, plan: "ResidentPlan") -> None:
        self._resident.advance(plan)

    def reset_default_cursors(self) -> None:
        super().reset_default_cursors()
        # unlike attention, every read here needs a usable index
        self._default_layer_idx = 0

    def bind_sequence_shard(self, shard) -> None:
        """The sequence shard an attention over this pool exchanges split steps through
        (`AttentionManager.bind_dependencies`): a write outside an exchange raises (`check_bypass`).
        One per pool, since the writes check this one shard whichever node's step is running."""
        if self._sequence_shard is not None and self._sequence_shard is not shard:
            raise ValueError(
                f"KV {self.name!r} serves nodes under two sequence shards: declare one SeqShardSpec "
                "over every node of the pool"
            )
        self._sequence_shard = shard

    def opens_label(self, rid: int, label: str) -> bool:
        """Whether request ``rid`` opened ``label``. A padding row has no config, and opens any."""
        overrides = self._overrides.get(rid)
        return overrides is None or label in overrides.opened_labels(self._nodes)

    @torch.compiler.disable
    def write_target(self, layer_idx: int = None, label: str = None):
        """Where this step's K/V go, for a layer that writes them itself in a
        fused kernel instead of calling ``write_kv``: ``(layer cache, page of
        each token, slot in page of each token, tokens to write)``. NHD only."""
        if layer_idx is None:
            layer_idx = self._default_layer_idx
        if label is None:
            label = self._default_label
        if self._sequence_shard is not None:
            self._sequence_shard.check_bypass(label, "KV write_target", by_head=self.placement is None)
        if self.kv_cache.layout != KVLayout.NHD:
            raise NotImplementedError(f"write_target is not implemented for layout {self.kv_cache.layout}")
        state = self._current_plan_states[label, self._layer_group[layer_idx]]
        if state.ready is not None:
            torch.cuda.current_stream().wait_event(state.ready)
        return (
            self.kv_cache.layer_view(layer_idx), state.token_to_page, state.token_to_cache,
            int(state.total_tokens),
        )

    @torch.compiler.disable
    def layer_view(self, layer_idx: int=None) -> torch.Tensor:
        """layer pages as needed by attention kernel

        handed to `AttentionManager::run`. in `kv_manager` so storage mechanics
        are opaque to layers"""
        if layer_idx is None:
            layer_idx = self._default_layer_idx
        return self.kv_cache.layer_view(layer_idx)

    @torch.compiler.disable
    def aux_view(self, name: str, layer_idx: int) -> torch.Tensor:
        """One layer of the aux planes ``name`` (``PagedKVConfig.aux_planes``):
        [max_num_pages, page_size, width], addressed by the same pages as ``layer_view``."""
        return self.kv_cache.aux_view(name, layer_idx)

    @torch.compiler.disable
    def write_aux(
        self, name: str, rows: torch.Tensor, layer_idx: int, label: str=None,
    ) -> None:
        """Write per-token ``rows`` ([num_tokens, width]) into the aux planes ``name`` at
        this step's planned slots, the ones ``write_kv`` writes."""
        if label is None:
            label = self._default_label
        # a cache with aux planes has one group (KVCache refuses them beside sliding layers)
        plan_state = self._current_plan_states[label, 0]
        n = plan_state.total_tokens
        self.kv_cache.write_aux(
            name, layer_idx, rows[:n],
            page_idx=plan_state.token_to_page[:n],
            cache_idx=plan_state.token_to_cache[:n],
        )

    @torch.compiler.disable
    def write_slots(self, label: str=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The (page, offset-in-page) slots ``write_kv`` scatters this step's tokens to, as
        device tensors, for a kernel that writes the cache itself. Under a capture lease they
        are the slot's static buffers, so a graph replays with the next step's slots."""
        if len(self._groups) > 1:
            raise ValueError(f"KV {self.name}: a pool with full and sliding layers writes through write_kv only")
        if label is None:
            label = self._default_label
        if self._sequence_shard is not None:
            self._sequence_shard.check_bypass(label, "KV write_slots", by_head=self.placement is None)
        plan_state = self._current_plan_states[label, 0]
        n = plan_state.total_tokens
        return plan_state.token_to_page[:n], plan_state.token_to_cache[:n]

    @torch.compiler.disable
    def write_kv(
        self, k: torch.Tensor, v: torch.Tensor | None = None,
        layer_idx: int=None, label: str=None, tokens: torch.Tensor | None = None,
    ) -> None:
        """Write K, V into this step's planned slots (under MLA: the per-token
        latent as ``k`` and ``v=None``). ``tokens``: which of the step's tokens
        ``k`` and ``v`` hold, by index (a ring's own share); by default its first."""
        if layer_idx is None:
            layer_idx = self._default_layer_idx
        if label is None:
            label = self._default_label
        if self._sequence_shard is not None:
            self._sequence_shard.check_bypass(label, "KV write_kv", by_head=self.placement is None)
        plan_state = self._current_plan_states[label, self._layer_group[layer_idx]]
        if plan_state.ready is not None:
            torch.cuda.current_stream(k.device).wait_event(plan_state.ready)
        if tokens is not None:
            self.kv_cache.write_tokens(
                layer_idx=layer_idx, k=k, v=v,
                page_idx=plan_state.token_to_page[tokens], cache_idx=plan_state.token_to_cache[tokens],
            )
            return
        # an eager write may carry only the real rows; the padding rows' tokens
        # come last in the plan (on SINK_PAGE) and are skipped
        n = min(plan_state.total_tokens, k.shape[0])
        self.kv_cache.write_tokens(
            layer_idx=layer_idx,
            k=k[:n], v=None if v is None else v[:n],
            page_idx=plan_state.token_to_page[:n],
            cache_idx=plan_state.token_to_cache[:n],
        )
