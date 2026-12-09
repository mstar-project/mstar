"""A pool of fixed-size recurrent state slots.

Storage only: the pool hands out slots, keeps the per-layer tensors they index,
and says which slot each row of a step addresses. As ``kv/`` is to ``attn/``,
a linear-attention resource is the wrapper planned against it.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import torch

from mstar.distributed.communication import JointGroups
from mstar.engine.resources.base import (
    CachedPrefix,
    CachedSnapshot,
    CGSlotKey,
    CGSlotSpec,
    EngineResourceInfo,
    Resource,
)
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.manager import _DEBUG_ASSERTS
from mstar.engine.resources.recurrent.config import (
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.resident import gather_column, swap_columns
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.spec import ResourceReqConfig
from mstar.engine.resources.step import (
    ADMIT_OK,
    ASKS,
    AdmitOutcome,
    AdmitRuntimeError,
    AllocationFailed,
    Segment,
    StepContext,
)
from mstar.utils.h2d import H2DMirror, PinnedStager

if TYPE_CHECKING:
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.resident import (
        CapturedResidentStep,
        ResidentPlanner,
        ResidentTable,
        ResidentWrites,
    )

logger = logging.getLogger(__name__)

# Where a padding tail or zero-span row points. SINK_SLOT is held out of
# circulation like SINK_PAGE and absorbs writes nothing reads (the one place
# slot ids are not unique). NO_SLOT asks the backend to skip the row, which
# only some kernels honour.
SINK_SLOT = 0
NO_SLOT = -1


def checkpoint_rows(max_tokens: int, max_bs: int, every: int) -> int:
    """The checkpoints a captured step of up to ``max_tokens`` tokens over
    ``max_bs`` rows can write, one each ``every`` tokens of a row."""
    return (max_tokens + max_bs) // every + 1


@dataclass
class SlotState:
    index: int
    # whether a later step resumes from the slot; a fresh slot reads as zeros
    has_state: bool = False
    # Counts forks into this slot, like `CacheStream.generation`; nothing in
    # the engine reads it yet (the pre-plan tests use it to see a fork land).
    generation: int = 0
    # tokens the state has taken in, which places its page boundaries
    tokens: int = 0
    # with twin_slots, the slot a decode step writes (swaps with `index` on commit)
    twin: int | None = None


class SnapshotLease(NamedTuple):
    """A probe's hold on the snapshot it restores, from the probe to its walk's admit.

    ``slot`` is None when no snapshot fits, and ``hit`` is how much the KV
    cache held before the pool capped it to the snapshot.
    """
    label: str
    slot: int | None
    tokens: int
    hit: int


class SnapshotWrite(NamedTuple):
    """A snapshot slot that admit reserved for a prefill row's state at
    ``offset`` tokens into the row. Commit files it under ``key``. ``row_end``
    marks the row's last boundary, which a later chunk's supersedes."""
    slot: int
    offset: int
    key: bytes
    row_end: bool = False


class SnapshotTarget(NamedTuple):
    row: int
    offset: int
    slot: int


class DecodeSnapshot(NamedTuple):
    slot: int
    tokens: int
    # None until the KV chain keys its page
    key: bytes | None = None
    # the filed snapshot this one replaces once the chain keys it
    replaces: DecodeSnapshot | None = None


@dataclass(frozen=True)
class RecurrentAddressing:
    """Where one label's rows live this step: the pool's whole plan output.

    Token layout (cu_seqlens, chunk metadata) is the backend's to build.
    """

    slot_indices: torch.Tensor  # [rows] int32, `pad_index` where nothing is addressed
    has_state: torch.Tensor     # [rows] bool, False for a slot with no saved state (fresh, or the sink)
    num_rows: int               # the rows the step declared, a replay's padding rows included
    # The same two on the host, as built: a backend that splits rows between
    # kernels by them must not read the device copies back
    host_slot_indices: Sequence[int] | None = None
    host_has_state: Sequence[bool] | None = None
    # whether every row has saved state, so `gather` has no start to select
    every_row_has_state: bool = False
    # The prefill states to save into snapshot slots, and the checkpoint
    # interval they sit on: a page or a multiple of one, or 0 while the pool
    # keeps no snapshots.
    snapshots: Sequence[SnapshotTarget] = ()
    snapshot_every: int = 0
    # scatter_'s int64 copy of slot_indices, keyed by whether a graph capture made it
    scatter_index: dict[bool, torch.Tensor] = field(default_factory=dict, compare=False, repr=False)
    # Under a decode step with twin slots, where each row writes (`slot_indices`
    # is what it reads). None where rows update their slot in place.
    write_slot_indices: torch.Tensor | None = None


class RecurrentStatePool(Resource):
    # it reads the KV pool only to key prefix snapshots, which a node whose steps split refuses
    # (`LinearAttnSpec.split_step_refusals`). Its heads shard over TP alone, so every SP replica of a
    # slot holds the same state, which a split step leaves alike on every one (`linear_attn.base`)
    supports_context_parallel = True
    supports_split_steps = True
    # the node's planner and this pool's table of slots, once bound
    _resident: "ResidentPlanner | None" = None
    _resident_table: "ResidentTable | None" = None
    _resident_twin_table: "ResidentTable | None" = None

    @classmethod
    def build(
        cls, spec: RecurrentStateSpec, info: EngineResourceInfo,
    ) -> "RecurrentStatePool":
        config = spec.config
        config.shard(info.head_shards)
        world_size = 1 if info.joint_comm_group is None else info.joint_comm_group.world_size
        # no snapshot slots where the engine keeps them from serving a hit
        if spec.resource_key not in info.prefix_caches:
            config = replace(config, prefix_slots=0)
        # resolved here, not written back: the config is the model's, shared by its specs
        return cls(
            device=info.device, config=config, comm_group=info.joint_comm_group,
            name=spec.resource_key, info=info, world_size=world_size,
        )

    def __init__(
        self, device: torch.device, config: RecurrentStateConfig,
        comm_group: JointGroups | None = None, name: str = "recurrent_state",
        info: EngineResourceInfo | None = None, world_size: int = 1,
    ):
        """``info`` resolves a block's ``dtype=None`` (`RecurrentBlock.resolved_dtype`);
        without one every block must declare its dtype."""
        if config.prefix_slots and config.disable_sink_slot:
            raise ValueError(
                "prefix_slots needs the sink slot: a captured step's padding "
                "rows write their snapshots there"
            )
        self._device = device
        self.config = config
        self._comm_group = comm_group
        # the resource key, for errors
        self._name = name
        self._world_size = world_size
        # twin-capable consumer opt-in and immutable per-(bucket, slot, label) contract
        self._twin_consumer: str | None = None
        self._twin_writes_predicate: Callable[[RecurrentStep, StepContext], bool] | None = None
        self._cg_writes_twins: dict[CGSlotKey, bool] = {}
        # the start `set_start` gave, by block and layer, or None before it is called
        self._start: dict[tuple[str, int | None], torch.Tensor] | None = None

        # One [num_layers, allocated_slots + prefix_slots, *shape] tensor per block. Layer-major so
        # `blocks[name][layer]` is contiguous: FlashInfer's pool paths assert
        # the slot-major view is K-contiguous (stride(-1) == 1). A block that
        # is not per layer is [allocated_slots + prefix_slots, *shape].
        self._blocks: dict[str, torch.Tensor] = {
            name: torch.zeros(
                (*((config.num_layers,) if block.per_layer else ()),
                 config.allocated_slots + config.prefix_slots, *block.shape),
                dtype=block.resolved_dtype(info or EngineResourceInfo(device=device), name),
                device=device,
            )
            for name, block in config.blocks.items()
        }
        # slot -> its views of every block, a list per dtype (`_zero_slot`)
        self._slot_views: dict[int, list[list[torch.Tensor]]] = {}

        # rid -> label -> slot. Mirrors `KVManager._streams`.
        self._slots: dict[str, dict[str, SlotState]] = {}
        # reversed so `pop` hands out ascending ids, as the page allocator does
        self._free: list[int] = list(reversed(range(config.allocated_slots)))
        if not config.disable_sink_slot:
            sink = self._free.pop()
            assert sink == SINK_SLOT, f"expected slot {SINK_SLOT} first, got {sink}"
        # guards `_slots`/`_free` across threads; see `KVManager._lock`
        self._lock = threading.RLock()
        # (rid, label) -> slot the live admit took fresh, and whether it took the
        # request's reservation, for `rollback_admit`. Per row like
        # `KVManager._admit_reserved_pages`, and handle-keyed the same way, so a
        # released request's entries are purged with it.
        self._admit_taken: dict[tuple[str, str], tuple[int, bool]] = {}
        # the part of it the pre-plan pass took: all `clear_preplan` gives back
        self._preplan_taken: set[tuple[str, str]] = set()
        # Admission, as `KVManager` decides it: only at one rank, since a
        # reservation held on rank 0 alone would make the ranks refuse different
        # allocations. `_reserved` holds, per admitted request, the slots kept
        # for labels it hasn't taken yet, and `_kept` their sum.
        self._decides = world_size == 1
        self._reserved: dict[str, int] = {}
        self._kept = 0
        # Bumped by every change to which slot a (rid, label) holds or to its
        # `has_state`: a step's addressing depends on nothing else, so the
        # last one built is reused while this and the step's rows are unchanged
        # (a steady decode batch), and an eager step then stages nothing. See
        # `_build_addressing`.
        self._version = 0
        self._addressing_memo: dict[str, tuple] = {}

        self._cg_max_bs = 0
        self._cg_max_tokens = 0
        self._cg_addressing: dict[CGSlotKey, RecurrentAddressing] = {}
        # (slot_indices, has_state, write_slot_indices) mirrors per captured buffer: a steady batch
        # addresses the same slots every step, so its copies are skipped
        self._cg_mirrors: dict[CGSlotKey, tuple[H2DMirror, H2DMirror, H2DMirror | None]] = {}
        # copy-only H2D for the addressing, see `_build_addressing`
        self._index_stager = PinnedStager(torch.int32)
        self._state_stager = PinnedStager(torch.bool)
        self._eager_addressing: dict[str, RecurrentAddressing] = {}
        # label -> this step's addressing, for the backend to read
        self._current: dict[str, RecurrentAddressing] = {}

        # Pre-planning stages the addressing (host bookkeeping plus two H2D
        # copies). Forks are not staged; see `_pending_fork_state`.
        self._preplanned = False
        self._cached_plan_output: dict[str, RecurrentAddressing] | None = None

        # Snapshots:
        # `_kv` is the KV cache whose page keys name them, None while they are off.
        # `_snap_meta` maps a filed slot to its key and whether it is a decode snapshot (a reply's),
        # least recently filed or restored first. Eviction takes a reply's first.
        # `_snap_refs` counts the leases and restores holding a slot, which eviction skips.
        # `filed` counts the snapshots ever filed, which can lower what a request waiting for KV pages needs.
        self._kv: KVManager | None = None
        self.filed = 0
        first = config.allocated_slots
        self._snap_free = list(reversed(range(first, first + config.prefix_slots)))
        self._snap_by_key: dict[bytes, int] = {}
        self._snap_meta: OrderedDict[int, tuple[bytes, bool]] = OrderedDict()
        self._snap_refs: dict[int, int] = {}
        # Handle-keyed, purged by `remove_request`.
        # `_keyed` holds the (rid, label) streams the KV cache keys.
        # `_leases` holds a probe's snapshot until admit, and `_restores` from
        # admit to plan.
        # `_snap_writes` holds the slots admit reserved for a prefill's states,
        # by (rid, label, boundary), until commit files them.
        # `_decode` holds each stream's newest decode snapshot, and `_unkeyed`
        # those whose page the KV chain doesn't key yet.
        # `_chunk_ends` holds each stream's last filed row-end snapshot (slot, key),
        # which the stream's next chunk supersedes; purged by `reset_request`.
        self._keyed: set[tuple[str, str]] = set()
        self._leases: dict[str, SnapshotLease] = {}
        self._restores: dict[tuple[str, str], SnapshotLease] = {}
        self._snap_writes: dict[tuple[str, str, int], SnapshotWrite] = {}
        self._decode: dict[tuple[str, str], DecodeSnapshot] = {}
        self._unkeyed: set[tuple[str, str]] = set()
        self._chunk_ends: dict[tuple[str, str], tuple[int, bytes]] = {}
        # what admits took for prefix reuse, for `rollback_admit`
        self._admit_restores: list[tuple[str, str]] = []
        self._admit_snaps: list[tuple[str, str, int]] = []
        # What the backend that fills the snapshot slots declares (`bind_snapshot_writer`):
        # whether it checkpoints into one buffer sized by the largest captured bucket, which
        # bounds the checkpoints a step can write; the blocks it fills, the only ones a
        # snapshot holds; and the chunk its snapshots end on, which a KV page must be a
        # multiple of.
        self._buffered_checkpoints = True
        self._snapshot_blocks = tuple(self._blocks)
        self._snapshot_chunk = 1
        # (count, hash) of the snapshot slots taken, for a TP follower to check against rank 0's
        self._trail = (0, 0) if _DEBUG_ASSERTS and world_size > 1 and config.prefix_slots else None

        # from the blocks, not the config: a dtype=None block is sized as resolved
        total_bytes = sum(t.nbytes for t in self._blocks.values())
        logger.info(
            "recurrent state pool: %d usable slots%s (+%d sink, +%d snapshot) x "
            "%d layers, %.2f MiB (%.2f KiB/slot), blocks=%s",
            config.usable_slots, " (twin)" if config.twin_slots else "",
            config.max_slots - config.usable_slots,
            config.prefix_slots, config.num_layers,
            total_bytes / 2**20, total_bytes / (config.allocated_slots + config.prefix_slots) / 2**10,
            {n: tuple(b.shape) for n, b in config.blocks.items()},
        )

    # Storage access

    def block(self, name: str, layer_idx: int | None = None) -> torch.Tensor:
        """One layer's contiguous slot-major view of a block: ``[allocated_slots + prefix_slots, *shape]``.
        A block that is not per layer takes no ``layer_idx``."""
        per_layer = self.config.blocks[name].per_layer
        if per_layer == (layer_idx is None):
            raise ValueError(
                f"recurrent block {name!r} is "
                f"{'per layer' if per_layer else 'per slot'}; got layer_idx={layer_idx}"
            )
        tensor = self._blocks[name]
        return tensor[layer_idx] if per_layer else tensor

    def _slot_rows(self, index: int, names: Sequence[str] | None = None):
        """Every block's rows of slot ``index`` (only those of ``names``, if given), all layers."""
        for name in self._blocks if names is None else names:
            tensor = self._blocks[name]
            yield tensor[:, index] if self.config.blocks[name].per_layer else tensor[index]

    def set_start(self, start: Mapping[tuple[str, int | None], torch.Tensor]) -> None:
        """What `gather` reads for a row with no saved state, by block and layer, each in the block's layout and
        dtype. A block or layer it doesn't name reads zeros."""
        if self._start is None:
            self._start = dict(start)
        elif start.keys() != self._start.keys() or not all(torch.equal(self._start[k], v) for k, v in start.items()):
            raise ValueError(f"recurrent pool {self._name!r}: a start that differs from the one it holds, which every "
                             "row of the pool reads")

    def gather(
        self, name: str, layer_idx: int | None = 0, *, label: str = "main",
    ) -> torch.Tensor:
        """Block ``name`` of this step's rows under ``label``, ``[rows, *shape]``
        (a copy), in the order the step declared them.

        It addresses rows through the step's plan, so a captured and an eager
        forward read the same slots. A row with no saved state (a request's
        first step, or a padding row on the sink) reads the start, zeros when
        none is set. A row must declare span >= 1 to reach its own slot; a
        zero-span row addresses the sink, so it reads the start. A resident
        step's graph reads every row's slot instead (`resident_gather`). A pool
        without a sink refuses (``_need_sink``). A block that is not per layer
        takes ``layer_idx=None``."""
        if self.config.disable_sink_slot:
            self._need_sink("gather")
        rows = self.addressing(label)
        out = self.block(name, layer_idx).index_select(0, rows.slot_indices[: rows.num_rows])
        # Every row reads its own slot, so the select would change nothing. A
        # capture addresses every row to the sink, so its graph keeps the
        # select a replay's fresh rows need.
        if rows.every_row_has_state:
            return out
        fresh = ~rows.has_state[: rows.num_rows].view(-1, *(1,) * (out.dim() - 1))
        start = None if self._start is None else self._start.get((name, layer_idx))
        return torch.where(fresh, 0 if start is None else start, out)

    def scatter_(
        self, name: str, value: torch.Tensor, layer_idx: int | None = 0, *, label: str = "main",
    ) -> None:
        """Write ``value [rows, *shape]`` into block ``name`` of this step's rows
        under ``label``, in the order ``gather`` reads them; padding rows write
        the sink, which a pool without one refuses."""
        if self.config.disable_sink_slot:
            self._need_sink("scatter_")
        rows = self.addressing(label)
        if value.shape[0] != rows.num_rows:
            raise ValueError(
                f"recurrent state pool {self._name!r} label {label!r}: {value.shape[0]} rows "
                f"for a step that declared {rows.num_rows}"
            )
        # index_copy_ needs int64: cast once per step, not per block and layer. A capture
        # records its own cast, so a replay recomputes it from that replay's plan.
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        index = rows.scatter_index.get(capturing)
        if index is None:
            target = rows.slot_indices if rows.write_slot_indices is None else rows.write_slot_indices
            index = rows.scatter_index[capturing] = target[: rows.num_rows].long()
        self.block(name, layer_idx).index_copy_(0, index, value)

    def _need_sink(self, op: str) -> None:
        # Without a sink, rows with no slot address NO_SLOT, which index_select
        # and index_copy_ refuse: an IndexError on the CPU, a device-side
        # assert that kills the worker on CUDA.
        raise ValueError(
            f"recurrent state pool {self._name!r} has no sink slot "
            f"(disable_sink_slot), so {op} has no slot for a padding row; "
            "unset RecurrentStateConfig.disable_sink_slot to use gather / scatter_"
        )

    @property
    def num_free_slots(self) -> int:
        return len(self._free) // self.config.slots_per_request

    @property
    def pad_index(self) -> int:
        """What an unaddressed row points at."""
        return NO_SLOT if self.config.disable_sink_slot else SINK_SLOT

    # Request lifecycle

    def ingest_request(self, rid: str, overrides: ResourceReqConfig | None = None):
        del overrides
        with self._lock:
            self._slots[rid] = {}
            self._version += 1

    def remove_request(self, rid: str):
        self.reset_request(rid, free=True)
        with self._lock:
            self._slots.pop(rid, None)
            self._kept -= self._reserved.pop(rid, 0)
            self._drop_lease(rid)
            for key in [k for k in self._restores if k[0] == rid]:
                self._unref(self._restores.pop(key).slot)
            # reserved by an admit whose step never committed (its forward raised)
            for key in [k for k in self._snap_writes if k[0] == rid]:
                self._snap_free.append(self._snap_writes.pop(key).slot)
            # a filed decode snapshot stays, for the next turn of the chat
            for key in [k for k in self._decode if k[0] == rid]:
                decode = self._decode.pop(key)
                if key in self._unkeyed:
                    self._unkeyed.discard(key)
                    self._snap_free.append(decode.slot)
            self._keyed -= {k for k in self._keyed if k[0] == rid}
            self._forget_prefix_admit(lambda key: key[0] == rid)
            self._version += 1

    supports_drop = True

    def drop(self, rid: str, tokens: int) -> int:
        # zeroed in place, so recomputing the state never waits for a free slot
        self.reset_request(rid)
        return 0

    def reset_request(self, rid: str, free: bool = False):
        """Drop a request's slots. ``free`` hands them back to the pool.

        Both paths zero what they release, or a backend could resume on another
        request's state.
        """
        with self._lock:
            self._forget_taken(lambda r: r == rid)
            for key in [k for k in self._chunk_ends if k[0] == rid]:
                del self._chunk_ends[key]
            labels = self._slots.get(rid)
            if not labels:
                return
            for slot in labels.values():
                self._zero_slot(slot.index)
                if free:
                    self._free.append(slot.index)
                if slot.twin is not None:
                    self._zero_slot(slot.twin)
                    if free:
                        self._free.append(slot.twin)
            if free:
                labels.clear()
            else:
                for slot in labels.values():
                    slot.has_state = False
                    slot.tokens = 0
            # after the change: an unlocked build reading this version must see it
            self._version += 1

    def _zero_slot(self, index: int) -> None:
        # One _foreach_zero_ call per dtype rather than a Python zero_ per
        # block, over views built once per slot: a Qwen3-TTS codec stream's
        # state is 38 blocks, and zeroing them one by one cost ~0.25 ms of the
        # main thread per teardown. The fused kernel takes only dense views of
        # one dtype; a block of more than one layer (GDN's conv and ssm) gives
        # a strided ``[:, index]`` view, which still launches once per block,
        # just from C++.
        groups = self._slot_views.get(index)
        if groups is None:
            by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
            for rows in self._slot_rows(index):
                by_dtype.setdefault(rows.dtype, []).append(rows)
            groups = self._slot_views[index] = list(by_dtype.values())
        for views in groups:
            torch._foreach_zero_(views)

    def _alloc(self, rid: str, label: str) -> SlotState | None:
        with self._lock:
            labels = self._slots.setdefault(rid, {})
            slot = labels.get(label)
            if slot is not None:
                return slot
            per = self.config.slots_per_request
            kept = self._reserved.get(rid, 0)
            use_kept = min(kept, per)
            if label not in self.config.labels or len(self._free) - self._kept + use_kept < per:
                # an undeclared label, or every free slot is kept for an admitted request
                return None
            if use_kept:
                self._kept -= use_kept
                if kept <= use_kept:
                    del self._reserved[rid]
                else:
                    self._reserved[rid] = kept - use_kept
            # Slot ids must be unique across the batch: kernels assume it rather
            # than check, and a scatter with two rows on one slot is
            # nondeterministic. The free list guarantees it.
            index = self._free.pop()
            twin = self._free.pop() if self.config.twin_slots else None
            slot = labels[label] = SlotState(index=index, twin=twin)
            self._admit_taken[(rid, label)] = (slot.index, use_kept > 0)
            self._version += 1
            return slot

    def _forget_taken(self, is_mine) -> None:
        """Drop the rollback record of the rows ``is_mine`` accepts. Caller
        holds the lock."""
        taken = self._admit_taken
        for key in [k for k in taken if is_mine(k[0])]:
            del taken[key]
            self._preplan_taken.discard(key)

    # Admission: a slot for each declared label, for a request that holds none

    def ask(self, rid: str, node_name: str, graph_walk: str) -> AdmitOutcome | None:
        if not self._decides:
            return None
        with self._lock:
            if self._slots.get(rid) or rid in self._reserved:
                return None
        return ASKS

    def reserve(self, rid: str, node_name: str, graph_walk: str, published: None) -> int | None:
        return self._reserve(rid, 1)

    def reserve_past(self, rid: str, node_name: str, graph_walk: str, published: None) -> int | None:
        """`reserve`, leaving the first waiting request its slots."""
        return self._reserve(rid, 2)

    def _reserve(self, rid: str, requests: int) -> int | None:
        """Reserve ``rid``'s slots when there is room for ``requests`` requests' slots."""
        with self._lock:
            need = len(self.config.labels) * self.config.slots_per_request
            room = len(self._free) - self._kept
            if need * requests > room:
                return room
            self._reserved[rid] = need
            self._kept += need
            return None

    def unreserve(self, rid: str) -> None:
        with self._lock:
            self._kept -= self._reserved.pop(rid, 0)

    def grew_since(self, mark: int) -> bool:
        return len(self._free) - self._kept > mark

    # Step lifecycle

    def admit(self, step: RecurrentStep, ctx: StepContext) -> AdmitOutcome:
        """Reserve a slot per addressed (rid, label), plus fork targets.

        Capture rows and a replay's padding rows reserve nothing and address the
        sink instead; otherwise the runner's dummy names would drain a pool
        sized for the real concurrency.
        """
        if ctx.capture:
            return ADMIT_OK
        slots = self._slots
        page = self._kv.config.tokens_per_page if self._kv is not None else 0
        every: dict[str, int] = {}
        # one critical section for the batch, not one per row
        with self._lock:
            # A pre-planned step was reserved on its pre-plan pass, and a refusal
            # after this no-op must still find that reservation.
            if (self._admit_taken or self._admit_restores or self._admit_snaps) and not (
                self._preplanned and not ctx.is_preplan
            ):
                self._forget_taken(ctx.is_real_row)
                self._forget_prefix_admit(lambda key: ctx.is_real_row(key[0]))
            for segment in step.segments or ():
                if segment.span <= 0 or ctx.is_padding_row(segment.request_id):
                    # a zero-span row is addressed at the sink, like a padding row:
                    # it neither reads nor writes its own slot
                    continue
                labels = slots.get(segment.request_id)
                # a resident row's slot is already held
                if (labels is None or segment.label not in labels) and self._alloc(
                    segment.request_id, segment.label,
                ) is None:
                    return self._refused(segment.request_id, segment.label)
                if page and (segment.request_id in self._leases or segment.span >= page):
                    label = segment.label
                    if label not in every:
                        every[label] = self._checkpoint_every(
                            [seg for seg in step.segments if seg.label == label], ctx,
                        )
                    self._admit_prefix(
                        segment.request_id, label, segment.span, every[label], ctx.is_preplan,
                        segment.request_id in ctx.chunk_tokens_after,
                    )

        for rid in self._fork_rids(step):
            if ctx.is_padding_row(rid):
                continue
            for _, to_label in (*step.pre_forks, *step.post_forks):
                if self._alloc(rid, to_label) is None:
                    return self._refused(rid, to_label)
        if ctx.is_preplan:
            with self._lock:
                self._preplan_taken = {k for k in self._admit_taken if ctx.is_real_row(k[0])}
        return ADMIT_OK

    def rollback_admit(self, step: RecurrentStep, ctx: StepContext) -> None:
        """Free the slots this step's admit took fresh; slots a request already
        held stay with it. Without this, two forking requests can each keep
        the slot the other's fork needs, and the pool has no eviction to break
        that."""
        del step
        if ctx.capture or not (self._admit_taken or self._admit_restores or self._admit_snaps):
            return
        with self._lock:
            self._undo_prefix_admit(lambda key: ctx.is_real_row(key[0]))
            self._release([k for k in self._admit_taken if ctx.is_real_row(k[0])])

    def _release(self, keys: list[tuple[str, str]]) -> None:
        """Free the slots ``keys`` took, zeroed like every free slot, and give back the
        reservation a slot took. Newest first, so the free list is back in its old order
        and every rank of a TP group hands out the same slots next. Caller holds the
        lock."""
        for rid, label in reversed(keys):
            index, reserved = self._admit_taken.pop((rid, label))
            self._preplan_taken.discard((rid, label))
            labels = self._slots.get(rid)
            slot = labels.get(label) if labels else None
            if slot is None or slot.index != index:
                continue  # reset or removed under us; the slot went with it
            del labels[label]
            if slot.twin is not None:
                self._zero_slot(slot.twin)
                self._free.append(slot.twin)
            self._zero_slot(slot.index)
            self._free.append(slot.index)
            if reserved:
                per = self.config.slots_per_request
                self._reserved[rid] = self._reserved.get(rid, 0) + per
                self._kept += per
            self._version += 1

    def _refused(self, rid: str, label: str) -> AdmitOutcome:
        """Why `_alloc` gave ``rid`` no slot for ``label``."""
        if label not in self.config.labels:
            return AdmitOutcome(ok=False, reason=AdmitRuntimeError(
                message=(
                    f"recurrent state pool {self._name!r}: {rid} opens label {label!r}, which isn't one of "
                    f"the pool's labels {self.config.labels}, so admission kept no slot for it"
                ),
                request_ids=frozenset((rid,)),
            ))
        return AdmitOutcome(
            ok=False,
            reason=AllocationFailed(
                message=(
                    f"recurrent state pool is full: {self.config.usable_slots} "
                    f"usable slots, none free for {rid}/{label}"
                ),
                # named for the KV cache's unit; one slot is what is short here
                pages_short=1,
                label=label,
                request_id=rid,
            ),
        )

    @staticmethod
    def _fork_rids(step: RecurrentStep) -> set[str]:
        if not (step.pre_forks or step.post_forks):
            return set()
        rids = {seg.request_id for seg in step.segments or ()}
        return rids if step.fork_rids is None else rids & step.fork_rids

    @property
    def supports_preplan(self):
        return True

    def _maybe_apply_forks(self, step: RecurrentStep, ctx: StepContext):
        for rid in self._fork_rids(step):
            if ctx.capture or ctx.is_padding_row(rid):
                continue
            for from_label, to_label in step.pre_forks:
                self._apply_fork(rid, from_label, to_label)

    def _pending_fork_state(self, step: RecurrentStep) -> dict[tuple[str, str], bool]:
        """``has_state`` each pre-fork will hand its target, without applying it.

        Staging cannot apply the fork (the copy would race the default stream),
        but a fork target inherits its source's ``has_state``, so the flag is
        read ahead and the copy happens at promotion.
        """
        pending: dict[tuple[str, str], bool] = {}
        for rid in self._fork_rids(step):
            for from_label, to_label in step.pre_forks:
                src = self._slots.get(rid, {}).get(from_label)
                if src is not None:
                    pending[(rid, to_label)] = src.has_state
        return pending

    def plan(self, step: RecurrentStep, ctx: StepContext):
        assert not (self._preplanned and ctx.is_preplan), (
            "recurrent preplan is already pending; clear_preplan before "
            "planning a different step ahead"
        )
        if self.config.twin_slots:
            self.check_twin_consumer()
        if ctx.resident is not None:
            # the replay's kernels read the buffers its graph fills from the
            # table; the addressing memo is left to host-planned steps
            return self._current
        if self._preplanned:
            # Promotion: apply the fork copies staging left undone; see
            # `_pending_fork_state`.
            self._current = self._cached_plan_output
            self._maybe_apply_forks(step, ctx)
            self._drop_stage()
            self._preplan_taken = set()  # the live step's now: commit or roll back
            return self._current

        # Forks run ahead of the addressing, which records `has_state`; staging
        # only reads the flag the fork will land.
        if ctx.is_preplan:
            pending = self._pending_fork_state(step)
        else:
            pending = {}
            self._maybe_apply_forks(step, ctx)
            self._apply_restores(step)

        self._current = {}
        lease = ctx.slot_lease
        cg_bucket = lease.bucket if lease is not None else None
        twins = self._writes_twins(step, ctx) if self.config.twin_slots else False
        for label, segments in self._group_by_label(step.segments or ()).items():
            if self.config.twin_slots and cg_bucket is not None:
                key = CGSlotKey(bucket=cg_bucket, slot=lease.slot, label=label)
                recorded = self._cg_writes_twins.get(key)
                if recorded is None:
                    self._cg_writes_twins[key] = twins
                elif recorded != twins:
                    raise RuntimeError(
                        f"recurrent pool {self._name!r}: bucket {cg_bucket} label {label!r} "
                        f"was captured with twin_writes={recorded} and is now planned with {twins}; "
                        "host and device would advance out of sync"
                    )
            self._current[label] = self._build_addressing(
                label, segments, ctx, pending, twins=twins,
            )
        if ctx.is_preplan:
            self._preplanned = True
            self._cached_plan_output = self._current
        return self._current

    @property
    def twins_enabled(self) -> bool:
        """Whether a twin-capable consumer has opted into out-of-place twin writes on this pool."""
        return self._twin_consumer is not None

    def enable_twins(
        self,
        consumer: str,
        *,
        writes_twins: Callable[[RecurrentStep, StepContext], bool],
    ) -> None:
        """Register the twin-capable consumer and its twin-write predicate for this pool."""
        if not self.config.twin_slots:
            raise ValueError(f"{self._name!r}: enable_twins called on a pool without twin_slots")
        if self._twin_consumer is not None and self._twin_consumer != consumer:
            raise ValueError(
                f"{self._name!r}: twin_slots already enabled by {self._twin_consumer!r}, "
                f"cannot rebind to {consumer!r}"
            )
        self._twin_consumer = consumer
        self._twin_writes_predicate = writes_twins

    def check_twin_consumer(self) -> None:
        """Refuse a twin_slots pool with no bound twin-capable consumer."""
        if self.config.twin_slots and self._twin_consumer is None:
            raise ValueError(
                f"{self._name!r} declares twin_slots, but no twin-capable consumer bound to it"
            )

    def post_bind_validate(self) -> None:
        self.check_twin_consumer()

    def _writes_twins(self, step: RecurrentStep, ctx: StepContext) -> bool:
        """Ask the registered twin consumer whether this step writes out-of-place twins."""
        if not self.config.twin_slots:
            return False
        self.check_twin_consumer()
        assert self._twin_writes_predicate is not None
        return bool(self._twin_writes_predicate(step, ctx))

    def _commit_writes_twins(self, step: RecurrentStep, ctx: StepContext, label: str) -> bool:
        """Single source of truth for whether ``commit`` swaps twins on ``label``.

        Leased steps follow the immutable per-(bucket, slot, label) decision
        recorded at capture/first plan (matching resident_gather and
        resident_commit); eager steps query the registered consumer predicate.
        """
        lease = ctx.slot_lease
        if lease is not None and lease.bucket is not None:
            recorded = self._cg_writes_twins.get(CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label))
            if recorded is not None:
                return recorded
        return self._writes_twins(step, ctx)

    def clear_preplan(self):
        """Drop the staged plan and give back the slots its pre-plan pass took.

        Staging builds addressing only (forks apply at promotion); a live step's
        reservation is the runner's to commit or roll back.
        """
        self._drop_stage()
        with self._lock:
            # in the order the pre-plan pass took them, so `_release` goes newest first
            self._release([k for k in self._admit_taken if k in self._preplan_taken])

    def _drop_stage(self) -> None:
        self._preplanned = False
        self._cached_plan_output = None

    def commit(self, step: RecurrentStep, ctx: StepContext) -> None:
        if ctx.capture:
            return
        with self._lock:
            # committed, so there is nothing left to unwind
            if self._admit_taken:
                self._forget_taken(ctx.is_real_row)
            if self._admit_restores or self._admit_snaps:
                self._forget_prefix_admit(lambda key: ctx.is_real_row(key[0]))
            # A row too short to checkpoint that ends on a page (a decode step) is saved here, after its
            # forward, where the KV cache keys its walk: elsewhere no key would ever file it, and it would
            # take a slot from a prefill's snapshot. At one rank only: above one, rank 0 leases the next
            # step's snapshots while this commit runs (`Engine.unserved_len`) and a follower adopts them
            # before or after its own, so a slot evicted for here could differ between the ranks. There
            # only admit takes snapshot slots, with every rank holding the same leases, and no growth
            # walk is keyed (`KVManager.enable_prefix_cache`).
            page = self._kv.config.tokens_per_page if self._kv is not None and self._world_size == 1 else 0
            slots, is_pad, repeats = self._slots, ctx.is_padding_row, ctx.repeats
            twin_slots = self.config.twin_slots
            odd_repeats = twin_slots and repeats % 2 == 1
            # A host-planned twin swap moved the request's slots without updating
            # its resident table row (`ResidentPlanner._note_host_step` treats
            # span-1 rows as moved, not stale); mark them stale once unlocked.
            mark_stale: list[str] | None = None
            need_stale = odd_repeats and ctx.resident is None and self._resident is not None
            label_swaps: dict[str, bool] | None = {} if odd_repeats else None
            for segment in step.segments or ():
                if segment.span <= 0 or is_pad(segment.request_id):
                    continue
                labels = slots.get(segment.request_id)
                slot = labels.get(segment.label) if labels else None
                if slot is not None:
                    if odd_repeats:
                        swap = label_swaps.get(segment.label)
                        if swap is None:
                            swap = label_swaps[segment.label] = self._commit_writes_twins(step, ctx, segment.label)
                        if swap:
                            # before anything below reads the slot; the next plan
                            # reads what this step wrote
                            slot.index, slot.twin = slot.twin, slot.index
                            self._version += 1
                            if need_stale:
                                if mark_stale is None:
                                    mark_stale = []
                                mark_stale.append(segment.request_id)
                    if not slot.has_state:
                        # the backend already wrote the pool; a later step resumes
                        slot.has_state = True
                        self._version += 1
                    # a step that repeats ran its span once a replay
                    slot.tokens += segment.span * repeats
                    if (page and segment.span < page and not slot.tokens % page
                            and ctx.walk_of(segment.request_id) in self.keyed_walks(segment.label)):
                        self._save_decode(segment.request_id, segment.label, slot)
            if self._snap_writes:
                self._file_writes(step)
            if self._unkeyed:
                self._file_decodes()

        if mark_stale:
            for rid in mark_stale:
                self._resident.mark_stale(rid)

        for rid in self._fork_rids(step):
            if ctx.is_padding_row(rid):
                continue
            for from_label, to_label in step.post_forks:
                self._apply_fork(rid, from_label, to_label)

    def _apply_fork(
        self, rid: str, from_label: str, to_label: str,
    ) -> None:
        """Copy one slot onto its fork target.

        A real copy, not page aliasing: the state is mutated in place, so two
        labels cannot share it.
        """
        with self._lock:
            labels = self._slots.get(rid)
            if not labels or from_label not in labels:
                return
            src = labels[from_label]
            dst = labels.get(to_label)
            assert dst is not None, (
                f"fork target {rid}/{to_label} was never reserved; admit "
                "should have allocated it"
            )
            for to, from_ in zip(
                self._slot_rows(dst.index), self._slot_rows(src.index), strict=True,
            ):
                to.copy_(from_)
            dst.has_state = src.has_state
            dst.tokens = src.tokens
            dst.generation += 1
            self._version += 1

    # Prefix reuse: a hit restores the state a snapshot holds at the agreed length

    def bind_dependencies(self, resources: Mapping[str, Resource]) -> None:
        if self.config.kv_cache in resources:
            self.bind_kv(resources[self.config.kv_cache])

    def keyed_walks(self, label: str) -> frozenset[str]:
        """The walks the KV cache keys under ``label``, none while snapshots are off."""
        return self._kv.keyed_walks(label) if self._kv is not None else frozenset()

    def bind_kv(self, kv: "KVManager") -> None:
        """Key snapshots by the page chains of ``kv``, the cache `config.kv_cache` names.
        A pool with no snapshot slots keys none."""
        self._kv = kv if self.config.prefix_slots else None
        if self._kv is not None:
            kv.bind_snapshots(self)
        self._check_snapshot_chunk()

    def bind_snapshot_writer(
        self, *, buffered: bool, blocks: Sequence[str] | None = None, chunk: int = 1,
    ) -> None:
        """Called by the backend that fills the snapshot slots. ``buffered``: it checkpoints
        into one buffer sized by the largest captured bucket (GDN), so a long eager step keeps
        its snapshots on a coarser interval; a backend that stores each one itself (KDA) keeps
        them on every page. ``blocks``: the blocks it fills, which are all a restore copies
        (every block if None); the slot restored into is a fresh one, zeroed when it was freed.
        ``chunk``: its snapshots sit on chunk ends, so the KV cache's page must be a multiple."""
        if blocks is not None:
            if unknown := sorted(set(blocks) - self._blocks.keys()):
                raise ValueError(f"recurrent state pool {self._name!r} has no block {unknown[0]!r}")
            self._snapshot_blocks = tuple(blocks)
        self._buffered_checkpoints = buffered
        self._snapshot_chunk = chunk
        self._check_snapshot_chunk()

    def _check_snapshot_chunk(self) -> None:
        """At load, whichever of the KV cache and the writer binds second."""
        if self._kv is None or self._snapshot_chunk == 1:
            return
        page = self._kv.config.tokens_per_page
        if page % self._snapshot_chunk:
            raise ValueError(
                f"recurrent state pool {self._name!r}: its backend keeps snapshots at "
                f"{self._snapshot_chunk}-token chunk ends, but KV cache {self.config.kv_cache!r} "
                f"holds {page} tokens a page; set its page_size to a multiple of "
                f"{self._snapshot_chunk}, or prefix_slots to 0"
            )

    def close_prefix_cache(self) -> None:
        self._kv = None

    @property
    def chunk_alignment(self) -> int:
        """A page while snapshots are kept: checkpoints fall every page from a segment's
        start, so only a chunk that starts on a page can keep its boundaries."""
        return self._kv.config.tokens_per_page if self._kv is not None else 1

    def fingerprint(self) -> bytes:
        """The blocks' shapes and dtypes. The state's dtype changes what the
        recurrent layers output, and so every KV page written after them."""
        return fingerprint(sorted(
            (name, block.shape, str(self._blocks[name].dtype)) for name, block in self.config.blocks.items()
        ))

    def resolve_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, inputs,
    ) -> CachedPrefix | None:
        """Note which streams the KV cache keys, and return None.
        `cap_cached_prefix` then fits the KV cache's answer to a snapshot."""
        del inputs
        kv = self._kv
        if kv is None:
            return None
        label = kv.keyed_label(rid, node_name, graph_walk)
        if label is not None:
            with self._lock:
                if rid in self._slots:
                    self._keyed.add((rid, label))
        return None

    def cap_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, prefix: CachedPrefix,
    ) -> CachedPrefix:
        """Cut ``prefix`` to the longest snapshot at or under it, and lease that
        snapshot until admit. A stream that already holds state restores nothing."""
        del node_name, graph_walk
        if self._kv is None:
            return prefix
        label, page = prefix.label, self._kv.config.tokens_per_page
        keys = self._kv.chain_keys(rid, label, prefix.tokens // page) if self._world_size == 1 else []
        with self._lock:
            if not self._can_restore(rid, label):
                return self._cut(prefix, 0)
            lease = self._leases.get(rid)
            if lease is not None and lease.tokens <= prefix.tokens:
                return self._cut(prefix, lease.tokens)
            if self._world_size > 1:
                # only the lease rank 0 took as it sent the step: a lookup here would read
                # this rank's own filings, which run ahead of or behind rank 0's
                return self._cut(prefix, 0)
            self._drop_lease(rid)
            lease = self._take_snapshot(rid, label, keys, prefix.tokens)
        return self._cut(prefix, lease.tokens)

    def _can_restore(self, rid: str, label: str) -> bool:
        """Whether ``rid``'s ``label`` stream is fresh, so a snapshot can be its start. Caller holds
        the lock."""
        if rid not in self._slots:
            return False
        slot = self._slots[rid].get(label)
        return not ((slot is not None and slot.has_state) or (rid, label) in self._restores)

    def _take_snapshot(self, rid: str, label: str, keys: list[bytes], hit: int) -> SnapshotLease:
        """Lease the longest snapshot filed under ``keys`` (the chain's page keys up to the KV
        cache's ``hit``). Caller holds the lock."""
        pages = self.restorable(keys)
        snap = self._snap_by_key[keys[pages - 1]] if pages else None
        if snap is not None:
            self._snap_refs[snap] = self._snap_refs.get(snap, 0) + 1
        lease = self._leases[rid] = SnapshotLease(label, snap, pages * self._kv.config.tokens_per_page, hit)
        return lease

    def lease_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> CachedSnapshot | None:
        """On rank 0 of a TP node, the snapshot the request restores, leased off the KV cache's lease when the
        micro scheduler measures a chunkable row (`Engine.unserved_len`), or else when its step is sent; the send
        then gets back the lease taken first. The followers reserve the same snapshot writes off its hit."""
        kv = self._kv
        if kv is None or self._world_size == 1:
            return None
        label = kv.keyed_label(rid, node_name, graph_walk)
        # the KV cache leases once however often it's asked, so whichever the runner sweeps first
        if label is None or not kv.lease_cached_prefix(rid, node_name, graph_walk):
            return None
        hit = kv.lease_tokens(rid, label)
        keys = kv.chain_keys(rid, label, hit // kv.config.tokens_per_page)
        with self._lock:
            lease = self._leases.get(rid)
            if lease is None:
                if not self._can_restore(rid, label):
                    return None
                lease = self._take_snapshot(rid, label, keys, hit)
        return CachedSnapshot(lease.slot, lease.tokens, lease.hit)

    def adopt_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, lease: CachedSnapshot, caught_up: bool,
    ) -> bool:
        """On a TP follower, lease the snapshot rank 0 did (``lease_cached_prefix``'s). False
        until this rank's own commit has filed it, which can lag rank 0's; once ``caught_up`` a
        missing snapshot, or one filed in another slot, means the pools diverged, and it raises."""
        kv = self._kv
        slot, tokens, hit = lease.slot, lease.tokens, lease.hit
        label = kv.keyed_label(rid, node_name, graph_walk) if kv is not None else None
        if label is None:
            raise RuntimeError(
                f"recurrent state pool {self._name!r}: rank 0 leased a snapshot for {rid}, whose "
                "walk this rank's pool keeps none for"
            )
        key = kv.chain_key(rid, label, tokens // kv.config.tokens_per_page) if slot is not None else None
        with self._lock:
            if rid in self._leases or (rid, label) in self._restores:
                return True
            found = self._snap_by_key.get(key) if key is not None else None
            ready = rid in self._slots and (slot is None or found is not None)
            if not ready and not caught_up:
                return False
            if not self._can_restore(rid, label) or (slot is not None and found != slot):
                raise RuntimeError(
                    f"recurrent state pool {self._name!r}: rank 0 leased snapshot slot {slot} "
                    f"({tokens} tokens) for {rid}/{label}; this rank holds {found} under its key"
                )
            if slot is not None:
                self._snap_refs[slot] = self._snap_refs.get(slot, 0) + 1
            self._leases[rid] = SnapshotLease(label, slot, tokens, hit)
        return True

    def release_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> None:
        """Above one rank, give back the lease a step that will not run took for its walk. At one
        rank preparing the step again reuses it, as the KV cache's does. A lease stays where a
        refused admit left the hit's pages on the KV stream: the retry starts past them on every
        rank, from this snapshot."""
        if self._world_size == 1 or self._kv is None:
            return
        label = self._kv.keyed_label(rid, node_name, graph_walk)
        if label is None or self._kv.prefix_converted(rid, label):
            return
        with self._lock:
            lease = self._leases.get(rid)
            if lease is not None and lease.label == label:
                self._drop_lease(rid)

    def page_trail(self) -> tuple[int, int] | None:
        with self._lock:
            return self._trail

    def restorable(self, keys: Sequence[bytes]) -> int:
        """How many of ``keys``' leading pages a hit can skip: up to the longest prefix this pool holds a
        snapshot for, or all of them while snapshots are off.

        Takes no lock, since this pool calls into the KV cache with its lock held, and the KV cache asks
        with its own held.
        """
        if self._kv is None:
            return len(keys)
        return next((n for n in range(len(keys), 0, -1) if keys[n - 1] in self._snap_by_key), 0)

    @staticmethod
    def _cut(prefix: CachedPrefix, tokens: int) -> CachedPrefix:
        if tokens == prefix.tokens:
            return prefix
        return prefix._replace(tokens=tokens, position=prefix.position - prefix.tokens + tokens)

    def apply_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, inputs,
        prefix: CachedPrefix | None,
    ) -> None:
        del node_name, graph_walk, inputs
        with self._lock:
            lease = self._leases.get(rid)
            if lease is None:
                return
            if prefix is None:
                self._drop_lease(rid)
                return
            if prefix.tokens == 0 and lease.slot is not None:
                # a declined hit runs from token 0: give the snapshot back, and
                # keep the hit, which admit still snapshots the boundary of
                self._unref(lease.slot)
                self._leases[rid] = lease._replace(slot=None, tokens=0)
                return
            if prefix.tokens != lease.tokens:
                raise RuntimeError(
                    f"recurrent state: {rid} holds a snapshot of {lease.tokens} tokens, "
                    f"but the agreed prefix is {prefix.tokens}"
                )

    def _drop_lease(self, rid: str) -> None:
        lease = self._leases.pop(rid, None)
        if lease is not None and lease.slot is not None:
            self._unref(lease.slot)

    def _unref(self, snap: int) -> None:
        self._snap_refs[snap] -= 1
        if not self._snap_refs[snap]:
            del self._snap_refs[snap]

    def _checkpoint_every(self, segments: list[Segment], ctx: StepContext) -> int:
        """The checkpoint interval of a step over ``segments``: a page, or for a
        step past the largest captured bucket the smallest page multiple whose
        checkpoints fit that bucket's buffer, which an eager step writes too."""
        page = self._kv.config.tokens_per_page
        if not self._cg_max_tokens or not self._buffered_checkpoints:
            return page
        spans = [seg.span for seg in segments if seg.span > 0 and not ctx.is_padding_row(seg.request_id)]
        rows = checkpoint_rows(self._cg_max_tokens, self._cg_max_bs, page)
        every = page
        while sum(span // every for span in spans) > rows:
            every += page
        return every

    def _admit_prefix(
        self, rid: str, label: str, span: int, every: int, preplan: bool, mid_prefill: bool = False,
    ) -> None:
        """Turn a hit's lease into a restore for plan to copy in, and reserve
        snapshot slots for the boundaries a prefill row keeps: the row's last
        boundary, and the KV hit's last boundary when the hit runs past the
        restored length, both on the step's checkpoint interval ``every``. A
        later chunk of a prompt keeps its last boundary too, when it starts on a
        page (`chunk_alignment`); a decode row keeps none here. A prompt's last
        boundary is before its last token, which a resend of it runs again; a
        chunk with more of its prompt to come (``mid_prefill``) keeps its own end.
        A pre-plan stages only an unprepared speculative step, which takes
        neither, and `clear_preplan` gives nothing back."""
        page = self._kv.config.tokens_per_page
        with self._lock:
            start = hit = 0
            lease = self._leases.get(rid)
            if lease is not None and lease.label == label:
                assert not preplan, "a pre-plan took a prefix lease"
                del self._leases[rid]
                hit = lease.hit
                if lease.slot is not None:
                    self._restores[(rid, label)] = lease
                    self._admit_restores.append((rid, label))
                    start = lease.tokens
            elif self._slots[rid][label].has_state:
                # a later chunk: its checkpoints sit on pages only from a page
                start = self._slots[rid][label].tokens
                if preplan or start % page:
                    return
            if span < page or (rid, label) not in self._keyed:
                return
            end = start + (span if mid_prefill else span - 1) // every * every
            for boundary in sorted({end, start + (hit - start) // every * every}):
                if start < boundary <= start + span:
                    assert not preplan, "a pre-plan reserved a snapshot write"
                    self._reserve_write(rid, label, boundary, boundary - start, boundary == end)

    def _reserve_write(self, rid: str, label: str, boundary: int, offset: int, row_end: bool = False) -> None:
        """Caller holds the lock."""
        key = self._kv.chain_key(rid, label, boundary // self._kv.config.tokens_per_page)
        if key is None or key in self._snap_by_key or (rid, label, boundary) in self._snap_writes:
            return
        snap = self._reserve_snapshot()
        if snap is not None:
            self._snap_writes[(rid, label, boundary)] = SnapshotWrite(snap, offset, key, row_end)
            self._admit_snaps.append((rid, label, boundary))

    def _file_writes(self, step: RecurrentStep) -> None:
        """Index the states this step's forward saved. Caller holds the lock."""
        rids = {seg.request_id for seg in step.segments or ()}
        for key in [k for k in self._snap_writes if k[0] in rids]:
            write = self._snap_writes.pop(key)
            if _DEBUG_ASSERTS:
                chained = self._kv.chain_key(key[0], key[1], key[2] // self._kv.config.tokens_per_page)
                assert write.key == chained, (
                    f"recurrent state: the snapshot of {key[0]}/{key[1]} at {key[2]} tokens is keyed "
                    "apart from the KV chain's key there"
                )
            if self._index(write.slot, write.key) and write.row_end:
                self._supersede(key[:2], write)

    def _supersede(self, stream: tuple[str, str], write: SnapshotWrite) -> None:
        """Make ``stream``'s previous row-end snapshot, an earlier chunk's, the
        first to evict, as a reply's is: a resend restores the later one. Caller
        holds the lock."""
        previous = self._chunk_ends.get(stream)
        if previous is not None and self._snap_by_key.get(previous[1]) == previous[0]:
            self._snap_meta[previous[0]] = (previous[1], True)
        self._chunk_ends[stream] = (write.slot, write.key)

    def _apply_restores(self, step: RecurrentStep) -> None:
        """Copy each restore's snapshot into its slot before the step reads it,
        and mark the snapshot most recently used. The copy is queued ahead of
        any write that could reuse the snapshot slot, so the reference can be
        dropped here."""
        if not self._restores:
            return
        rids = {seg.request_id for seg in step.segments or ()}
        with self._lock:
            for key in [k for k in self._restores if k[0] in rids]:
                restore = self._restores.pop(key)
                slot = self._slots.get(key[0], {}).get(key[1])
                if slot is not None:
                    names = self._snapshot_blocks
                    for to, from_ in zip(
                        self._slot_rows(slot.index, names), self._slot_rows(restore.slot, names), strict=True,
                    ):
                        to.copy_(from_)
                    slot.has_state = True
                    slot.tokens = restore.tokens
                    self._version += 1
                    # last to evict now, and a reply's snapshot that served a hit is kept like a prompt's
                    key, _ = self._snap_meta.pop(restore.slot)
                    self._snap_meta[restore.slot] = (key, False)
                self._unref(restore.slot)

    def _reserve_snapshot(self) -> int | None:
        """A free snapshot slot, else the least recently used one nothing
        holds, a decode snapshot before a prompt's.

        A prompt's snapshot serves every resend and later turn of its chat; a
        decode snapshot only a prompt that repeats the reply token for token.
        Every request files one of each, so one LRU over both would hold half
        as many prompts as slots. Caller holds the lock."""
        if self._snap_free:
            snap = self._snap_free.pop()
        else:
            refs = self._snap_refs
            snap = next((snap for snap, (_, reply) in self._snap_meta.items() if reply and snap not in refs), None)
            if snap is None:
                snap = next((snap for snap in self._snap_meta if snap not in refs), None)
            if snap is not None:
                del self._snap_by_key[self._snap_meta.pop(snap)[0]]
        if self._trail is not None and snap is not None:
            self._trail = (self._trail[0] + 1, hash((self._trail, snap)))
        return snap

    def _index(self, snap: int, key: bytes, reply: bool = False) -> bool:
        """File ``snap`` under ``key`` and return True, or free it and return
        False if an earlier copy stands. Caller holds the lock."""
        if key in self._snap_by_key:
            self._snap_free.append(snap)
            return False
        self._snap_by_key[key] = snap
        self._snap_meta[snap] = (key, reply)
        self.filed += 1
        return True

    def _save_decode(self, rid: str, label: str, slot: SlotState) -> None:
        """Copy ``slot`` into a snapshot that replaces the stream's previous
        decode snapshot. Caller holds the lock."""
        if (rid, label) not in self._keyed:
            return
        previous = self._decode.pop((rid, label), None)
        if previous is not None and (rid, label) in self._unkeyed:
            self._drop_decode((rid, label), previous)
            previous = previous.replaces
        snap = self._reserve_snapshot()
        if snap is None:
            if previous is not None:
                self._decode[(rid, label)] = previous
            return
        names = self._snapshot_blocks
        for to, from_ in zip(self._slot_rows(snap, names), self._slot_rows(slot.index, names), strict=True):
            to.copy_(from_)
        # a filed `previous` stays until this one is filed: a step whose token never
        # reaches the chain (the one speculated past the reply's end) never is
        self._decode[(rid, label)] = DecodeSnapshot(snap, slot.tokens, replaces=previous)
        self._unkeyed.add((rid, label))

    def _drop_decode(self, key: tuple[str, str], decode: DecodeSnapshot) -> None:
        """Put a decode snapshot's slot back on the free list. One that eviction
        already took is left alone, and one a lease or restore holds is left for
        eviction. Caller holds the lock."""
        if key in self._unkeyed:
            self._unkeyed.discard(key)
        elif self._snap_by_key.get(decode.key) != decode.slot or decode.slot in self._snap_refs:
            return
        else:
            del self._snap_by_key[decode.key]
            del self._snap_meta[decode.slot]
        self._snap_free.append(decode.slot)

    def _file_decodes(self) -> None:
        """File each decode snapshot whose page the KV chain keys by now: its
        ids reach the chain after the step that wrote them. Caller holds the lock."""
        page = self._kv.config.tokens_per_page
        for key in list(self._unkeyed):
            decode = self._decode[key]
            name = self._kv.chain_key(*key, decode.tokens // page)
            if name is None:
                continue
            self._unkeyed.discard(key)
            if decode.replaces is not None:
                self._drop_decode(key, decode.replaces)
            if self._index(decode.slot, name, reply=True):
                self._decode[key] = DecodeSnapshot(decode.slot, decode.tokens, name)
            else:
                del self._decode[key]

    def _undo_prefix_admit(self, is_mine) -> None:
        """For each record ``is_mine`` accepts, turn its restore back into a
        lease and free its reserved snapshot slot. Caller holds the lock."""
        for rid, label in [k for k in self._admit_restores if is_mine(k)]:
            restore = self._restores.pop((rid, label), None)
            if restore is not None:
                self._leases[rid] = restore
        for key in [k for k in self._admit_snaps if is_mine(k)]:
            write = self._snap_writes.pop(key, None)
            if write is not None:
                self._snap_free.append(write.slot)
        self._forget_prefix_admit(is_mine)

    def _forget_prefix_admit(self, is_mine) -> None:
        """Drop the rollback record of the restores and snapshot slots
        ``is_mine`` accepts, as `_forget_taken` does slots. Caller holds the lock."""
        gone = {k for k in (*self._admit_restores, *self._admit_snaps) if is_mine(k)}
        if gone:
            self._admit_restores = [k for k in self._admit_restores if k not in gone]
            self._admit_snaps = [k for k in self._admit_snaps if k not in gone]

    # Addressing

    @staticmethod
    def _group_by_label(segments) -> dict[str, list[Segment]]:
        out: dict[str, list[Segment]] = {}
        for seg in segments:
            out.setdefault(seg.label, []).append(seg)
        return out

    def _build_addressing(
        self, label: str, segments: list[Segment], ctx: StepContext,
        pending_forks: dict[tuple[str, str], bool] | None = None,
        twins: bool = False,
    ) -> RecurrentAddressing:
        pad = self.pad_index
        memo_key = None
        if not pending_forks:
            memo_key = (
                self._version, ctx.capture, twins, tuple(ctx.request_ids),
                tuple([seg.request_id for seg in segments]), tuple([seg.span > 0 for seg in segments]),
            )
            memo = self._addressing_memo.get(label)
            if memo is not None and memo[0] == memo_key:
                if self._holds_staged(label, memo[4], ctx):
                    # a capture records its own cast of the index (`scatter_`)
                    memo[4].scatter_index.pop(True, None)
                    return memo[4]
                return self._stage_memoized(label, segments, ctx, *memo[:4])
        else:
            # staged over the memo's buffers with the forks pending, which is no later step's addressing
            self._addressing_memo.pop(label, None)
        pending_forks = pending_forks or {}
        indices = []
        has_state = []
        writes: list[int] | None = [] if twins else None
        for seg in segments:
            slot = (
                None if ctx.capture or ctx.is_padding_row(seg.request_id)
                else self._slots.get(seg.request_id, {}).get(label)
            )
            if slot is None or seg.span <= 0:
                # no slot, a zero-span row, a capture row or a padding row: the
                # sink (or the sentinel), which nothing reads back
                indices.append(pad)
                has_state.append(False)
                if writes is not None:
                    writes.append(pad)
            else:
                indices.append(slot.index)
                has_state.append(
                    pending_forks.get((seg.request_id, label), slot.has_state)
                )
                if writes is not None:
                    writes.append(slot.twin)
        if memo_key is None:
            return self._stage_addressing(label, segments, ctx, indices, has_state, writes)
        return self._stage_memoized(label, segments, ctx, memo_key, indices, has_state, writes)

    def _stage_memoized(
        self, label: str, segments: list[Segment], ctx: StepContext, memo_key: tuple,
        indices: list[int], has_state: list[bool], writes: list[int] | None,
    ) -> RecurrentAddressing:
        """Stage the addressing and keep it with its memo, for the next step addressed the same way."""
        staged = self._stage_addressing(label, segments, ctx, indices, has_state, writes)
        # Only an eager buffer holds what its last staging wrote: a resident replay fills a captured one itself.
        kept = staged if ctx.slot_lease is None and not ctx.capture and not staged.snapshots else None
        self._addressing_memo[label] = (memo_key, indices, has_state, writes, kept)
        return staged

    def _holds_staged(self, label: str, staged: RecurrentAddressing | None, ctx: StepContext) -> bool:
        """Whether this step's buffers are ``staged``'s, as the memo's staging left them, with no snapshot to add."""
        if staged is None or ctx.slot_lease is not None or self._snap_writes:
            return False
        held = self._eager_addressing.get(label)
        return held is not None and held.slot_indices is staged.slot_indices

    def _stage_addressing(
        self, label: str, segments: list[Segment], ctx: StepContext,
        indices: list[int], has_state: list[bool], writes: list[int] | None,
    ) -> RecurrentAddressing:
        pad = self.pad_index
        snapshots = ()
        if self._snap_writes and not ctx.capture:
            with self._lock:
                by_rid: dict[str, list[SnapshotWrite]] = {}
                for (rid, written, _), write in self._snap_writes.items():
                    if written == label:
                        by_rid.setdefault(rid, []).append(write)
            snapshots = tuple(
                SnapshotTarget(row, write.offset, write.slot)
                for row, seg in enumerate(segments) for write in by_rid.get(seg.request_id, ())
            )

        num_rows = len(indices)
        target, mirrors = self._addressing_buffers(label, ctx, num_rows)
        # Built on the host and copied in. The tail is cleared too: a recurrent
        # kernel reads every row, so a stale index would write a slot whose
        # request is not in this step. The clear rides the same H2D copy since
        # this runs in the pre-plan beside a live graph: no device-side fill.
        self._index_stager.copy_(
            target.slot_indices, indices, pad_value=pad, mirror=mirrors[0],
        )
        self._state_stager.copy_(
            target.has_state, has_state, pad_value=False, mirror=mirrors[1],
        )
        if writes is not None:
            self._index_stager.copy_(
                target.write_slot_indices, writes, pad_value=pad, mirror=mirrors[2],
            )
        return RecurrentAddressing(
            slot_indices=target.slot_indices,
            has_state=target.has_state,
            num_rows=num_rows,
            # the lists as built, not copies: nothing changes them after, and
            # a later step with the same addressing hands out the same ones
            host_slot_indices=indices,
            host_has_state=has_state,
            every_row_has_state=all(has_state),
            snapshots=snapshots,
            snapshot_every=(
                self._checkpoint_every(segments, ctx) if snapshots
                else self._kv.config.tokens_per_page if self._kv is not None else 0
            ),
            write_slot_indices=target.write_slot_indices if writes is not None else None,
        )

    def _addressing_buffers(
        self, label: str, ctx: StepContext, num_rows: int,
    ) -> tuple[RecurrentAddressing, tuple[H2DMirror | None, H2DMirror | None, H2DMirror | None]]:
        """The buffers this step fills, and their mirrors (captured buffers only).

        Under capture they are static per (bucket, slot, label) and sized to the
        largest batch any runner asked for, not the first plan's row count.
        """
        lease = ctx.slot_lease
        if lease is None:
            buf = self._eager_addressing.get(label)
            if buf is None or buf.slot_indices.numel() < num_rows:
                buf = self._eager_addressing[label] = self._new_buffers(num_rows)
            return buf, (None, None, None)

        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        buf = self._cg_addressing.get(key)
        if buf is None:
            size = max(self._cg_max_bs, lease.bucket.bs, num_rows)
            buf = self._cg_addressing[key] = self._new_buffers(size)
            self._cg_mirrors[key] = (H2DMirror(), H2DMirror(), H2DMirror() if self.config.twin_slots else None)
        assert buf.slot_indices.numel() >= num_rows, (
            f"recurrent addressing for {key} holds "
            f"{buf.slot_indices.numel()} rows but this step planned {num_rows}"
        )
        return buf, self._cg_mirrors[key]

    def _new_buffers(self, size: int) -> RecurrentAddressing:
        return RecurrentAddressing(
            slot_indices=torch.full(
                (size,), self.pad_index, dtype=torch.int32, device=self._device
            ),
            has_state=torch.zeros(size, dtype=torch.bool, device=self._device),
            num_rows=0,
            write_slot_indices=(
                torch.full((size,), self.pad_index, dtype=torch.int32, device=self._device)
                if self.config.twin_slots else None
            ),
        )

    def addressing(self, label: str = "main") -> RecurrentAddressing:
        """This step's addressing under ``label``, for a backend to run against."""
        found = self._current.get(label)
        if found is None:
            raise KeyError(
                f"recurrent state has no plan for label {label!r}; this step "
                f"planned {sorted(self._current)}. Every label a forward runs "
                "must carry a segment in the step declaration."
            )
        return found

    # Resident planning

    def max_repeats(self, step, ctx) -> int:
        """A row's state is updated in place, or swaps twins in-graph on a
        resident step. Without resident planning, a repeating graph cannot swap
        twins between replays. While prefix snapshots are on, a run ends on each
        keyed row's next page boundary, where commit snapshots it: a replay
        can't stop to copy the state mid-run."""
        if self.config.twin_slots and ctx.resident is None:
            return 1
        if self._kv is None:
            return ANY_REPEATS
        page = self._kv.config.tokens_per_page
        room = ANY_REPEATS
        with self._lock:
            for segment in step.segments or ():
                labels = self._slots.get(segment.request_id)
                slot = labels.get(segment.label) if labels else None
                if slot is not None and (segment.request_id, segment.label) in self._keyed:
                    room = min(room, page - slot.tokens % page)
        return room

    def resident_refusal(self) -> str | None:
        if self.config.disable_sink_slot:
            return "a pool with no sink slot has nowhere for a padding row"
        if self._start:
            return "a row with nothing written reads the pool's start, and a resident step reads each row's slot"
        return None

    def bind_resident(self, planner: "ResidentPlanner", key: str) -> None:
        self._resident = planner
        self._resident_key = key
        self._resident_table = planner.table()
        self._resident_twin_table = planner.table() if self.config.twin_slots else None

    def resident_row(self, rid: int, slot: int, row: list[int], writes: "ResidentWrites") -> None:
        st = self._slots[rid][writes.streams[self._resident_key].label]
        row[self._resident_table.col] = st.index
        if self._resident_twin_table is not None:
            row[self._resident_twin_table.col] = st.twin

    def _resident_writes_twins(self, step: "CapturedResidentStep") -> bool:
        if self._resident_twin_table is None:
            return False
        stream = step.streams.get(self._resident_key)
        if stream is None:
            return False
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        return self._cg_writes_twins.get(key, False)

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        stream = step.streams[self._resident_key]
        if stream.reads:
            raise ValueError(f"recurrent pool {self._resident_key!r}: a resident step advances its state, not reads it")
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        table = self._resident_table
        addr = self._cg_addressing[key]
        # a padding row reads the trash row's zero, which is SINK_SLOT
        gather_column(self._resident.store, step.slots, table.stride, table.col, addr.slot_indices)
        if self._resident_writes_twins(step) and addr.write_slot_indices is not None:
            wtable = self._resident_twin_table
            gather_column(self._resident.store, step.slots, wtable.stride, wtable.col, addr.write_slot_indices)
        # A replay never writes `has_state`, which the capture left False on every row. A resident row reads its own
        # slot, which holds zeros until its first write, as the default start does, so the capture's `gather` selects
        # no start.
        self._current[stream.label] = replace(self._current[stream.label], every_row_has_state=True)

    def resident_commit(self, step: "CapturedResidentStep") -> None:
        if not self._resident_writes_twins(step):
            return
        table, wtable = self._resident_table, self._resident_twin_table
        swap_columns(self._resident.store, step.slots, table.stride, table.col, wtable.col)

    # Engine lifecycle

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ) -> None:
        del slots
        # per-key buffers are built on first plan; every runner calls in, so
        # keep the largest
        self._cg_max_bs = max(self._cg_max_bs, max_bs)
        self._cg_max_tokens = max(self._cg_max_tokens, max_seq_len)

    def post_warmup_validate(self):
        """Every rank of the instance must hold the same free slots after warmup:
        each rank admits from its own pool. See ``KVManager.post_warmup_validate``."""
        if self._comm_group is None or self._comm_group.world_size == 1:
            return
        free = self.num_free_slots
        lo, neg_hi = self._comm_group.agree([free, -free])
        if lo != -neg_hi:
            raise RuntimeError(
                f"recurrent state pool has asymmetric free slots across the "
                f"ranks of its instance: min {lo}, max {-neg_hi}. Check the YAML "
                "for a per-rank max_slots, and any code that admits before "
                "warmup completes."
            )

    def cleanup(self):
        self._blocks.clear()
        self._slot_views.clear()
        self._cg_addressing.clear()
        self._cg_mirrors.clear()
        self._cg_writes_twins.clear()
        self._eager_addressing.clear()
        self._current.clear()
