"""A pool of fixed-size recurrent state slots.

Storage only: the pool hands out slots, keeps the per-layer tensors they index,
and says which slot each row of a step addresses. As ``kv/`` is to ``attn/``,
a linear-attention resource is the wrapper planned against it.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, zip_longest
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
from mstar.engine.resources.kv.state_pages import StateHold
from mstar.engine.resources.recurrent.config import (
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.resident import gather_column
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
    from mstar.engine.resources.kv.state_pages import StatePages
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


class SnapshotLease(NamedTuple):
    """A probe's hold on the state it restores, from the probe to its walk's admit.

    ``pages`` are the KV pages that hold the state, None when no saved state fits,
    and ``hit`` is how much the KV cache held before the pool capped it to the state.
    """
    label: str
    pages: list[int] | None
    tokens: int
    hit: int


class SnapshotWrite(NamedTuple):
    """A slot that admit reserved for a prefill row's state at ``offset`` tokens
    into the row, and the KV ``pages`` commit copies it to and files under ``key``."""
    slot: int
    pages: list[int]
    offset: int
    key: bytes


class SnapshotTarget(NamedTuple):
    row: int
    offset: int
    slot: int


class DecodeSnapshot(NamedTuple):
    # what the KV pool's index holds it under (`StatePages`)
    name: bytes
    pages: list[int]
    tokens: int
    # the filed state this one replaces once the chain keys its page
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
    # Where the model's kernels write the snapshots themselves (`RecurrentStateConfig.caller_snapshots`): `snapshots`
    # on the device, (2 * rows, 3) int32, each a row, the tokens into the row a snapshot ends after and its slot, the
    # rest (0, 0, the sink), at most two a row (`_admit_prefix`). A captured step's buffer, which each replay's plan
    # refills. None on any other pool.
    snapshot_rows: torch.Tensor | None = None
    # scatter_'s int64 copy of slot_indices, keyed by whether a graph capture made it
    scatter_index: dict[bool, torch.Tensor] = field(default_factory=dict, compare=False, repr=False)


class RecurrentStatePool(Resource):
    # it reads the KV pool only to key prefix snapshots, which a node whose steps split refuses
    # (`LinearAttnSpec.split_step_refusals`). Its heads shard over TP alone, so every SP replica of a
    # slot holds the same state, which a split step leaves alike on every one (`linear_attn.base`)
    supports_context_parallel = True
    supports_split_steps = True
    # the node's planner and this pool's table of slots, once bound
    _resident: "ResidentPlanner | None" = None
    _resident_table: "ResidentTable | None" = None

    @classmethod
    def build(
        cls, spec: RecurrentStateSpec, info: EngineResourceInfo,
    ) -> "RecurrentStatePool":
        config = spec.config
        config.shard(info.head_shards)
        world_size = 1 if info.joint_comm_group is None else info.joint_comm_group.world_size
        # no states saved where the engine keeps them from serving a hit
        if spec.resource_key not in info.prefix_caches:
            config = replace(config, kv_cache=None)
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
        self._device = device
        self.config = config
        self._comm_group = comm_group
        # the resource key, for errors
        self._name = name
        self._world_size = world_size
        # the start `set_start` gave, by block and layer, or None before it is called
        self._start: dict[tuple[str, int | None], torch.Tensor] | None = None

        # two extra slots, so one prompt's states can be saved while requests hold every other slot (`_lend`)
        self._spare = 0 if config.kv_cache is None else 2
        slots = config.max_slots + self._spare
        # One [num_layers, slots, *shape] tensor per block. Layer-major so
        # `blocks[name][layer]` is contiguous: FlashInfer's pool paths assert
        # the slot-major view is K-contiguous (stride(-1) == 1). A block that
        # is not per layer is [slots, *shape].
        self._blocks: dict[str, torch.Tensor] = {
            name: torch.zeros(
                (*((config.num_layers,) if block.per_layer else ()), slots, *block.shape),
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
        self._free: list[int] = list(reversed(range(slots)))
        if not config.disable_sink_slot:
            sink = self._free.pop()
            assert sink == SINK_SLOT, f"expected slot {SINK_SLOT} first, got {sink}"
        # how many free slots `_lend` has out
        self._lent = 0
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
        # (slot_indices, has_state, snapshot_rows) mirrors per captured buffer: a
        # steady batch addresses the same slots every step, so its copies are skipped
        self._cg_mirrors: dict[CGSlotKey, tuple[H2DMirror, H2DMirror, H2DMirror]] = {}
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

        # Saved states, for prefix reuse:
        # `_kv` is the KV cache whose page keys name them, None while they are off, and `_states` keeps them in its
        # pages.
        # `_grid` is the tokens between them: the least common multiple of `_kv`'s pages and every peer's
        #   (`RecurrentStateConfig.kv_peers`), where the length a hit agrees on ends a page of each.
        self._kv: KVManager | None = None
        self._states: StatePages | None = None
        self._grid = 0
        # Handle-keyed, purged by `remove_request`.
        # `_keyed` holds the (rid, label) streams the KV cache keys.
        # `_leases` holds a probe's state until admit, and `_restores` from
        # admit to plan.
        # `_snap_writes` holds the slots lent to a prefill's states and the pages
        # reserved for them, by (rid, label, boundary), from admit to commit.
        # `_reached` holds the state each prompt was restored from, or saved
        # last as it ran in chunks, which the next one it saves leaves behind.
        # `_decode` holds each stream's newest decode state, and `_unkeyed`
        # those whose page the KV cache hasn't indexed yet.
        self._keyed: set[tuple[str, str]] = set()
        self._leases: dict[str, SnapshotLease] = {}
        self._restores: dict[tuple[str, str], SnapshotLease] = {}
        self._snap_writes: dict[tuple[str, str, int], SnapshotWrite] = {}
        self._reached: dict[tuple[str, str], tuple[bytes, list[int]]] = {}
        self._decode: dict[tuple[str, str], DecodeSnapshot] = {}
        self._unkeyed: set[tuple[str, str]] = set()
        # what admits took for prefix reuse, for `rollback_admit`
        self._admit_restores: list[tuple[str, str]] = []
        self._admit_snaps: list[tuple[str, str, int]] = []
        # What the backend that writes a prefill's states declares (`bind_snapshot_writer`):
        # whether it checkpoints into one buffer sized by the largest captured bucket, which
        # bounds the checkpoints a step can write; the blocks it fills, the only ones a
        # saved state holds; and the chunk its states end on, which a KV page must be a
        # multiple of. Kernels the model runs on the blocks (`caller_snapshots`) write each
        # state themselves, every page, at the targets each step's addressing stages.
        self._buffered_checkpoints = not config.caller_snapshots
        self._snapshot_blocks = tuple(self._blocks)
        self._snapshot_chunk = 1

        # from the blocks, not the config: a dtype=None block is sized as resolved
        total_bytes = sum(t.nbytes for t in self._blocks.values())
        logger.info(
            "recurrent state pool: %d usable slots (+%d sink, +%d spare) x "
            "%d layers, %.2f MiB (%.2f KiB/slot), blocks=%s",
            config.usable_slots, config.max_slots - config.usable_slots,
            self._spare, config.num_layers,
            total_bytes / 2**20, total_bytes / slots / 2**10,
            {n: tuple(b.shape) for n, b in config.blocks.items()},
        )

    # Storage access

    def block(self, name: str, layer_idx: int | None = None) -> torch.Tensor:
        """One layer's contiguous slot-major view of a block: ``[slots, *shape]``.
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
            index = rows.scatter_index[capturing] = rows.slot_indices[: rows.num_rows].long()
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
    def max_requests(self) -> int:
        return self.config.max_requests

    @property
    def num_free_slots(self) -> int:
        """The slots requests can take. A lent slot counts, since it is back before the next step admits."""
        return len(self._free) + self._lent - self._spare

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
        with self._lock:
            # the states a next turn can start from: at the end of the prompt, and at the last page of the reply
            for stream, (key, _) in self._reached.items():
                if stream[0] == rid:
                    self._states.copy_to_host(self._states.filed(key))
            for stream, decode in self._decode.items():
                filed = decode.replaces if stream in self._unkeyed else decode
                if stream[0] == rid and filed is not None:
                    self._states.copy_to_host(filed.name)
        self.reset_request(rid, free=True)
        with self._lock:
            self._slots.pop(rid, None)
            self._kept -= self._reserved.pop(rid, 0)
            self._drop_lease(rid)
            for key in [k for k in self._restores if k[0] == rid]:
                self._states.release(rid, self._restores.pop(key).pages)
            # reserved by an admit whose step never committed (its forward raised)
            for key in [k for k in self._snap_writes if k[0] == rid]:
                self._take_back(self._snap_writes.pop(key).slot)
            # a filed decode state stays, for the next turn of the chat
            for key in [k for k in self._decode if k[0] == rid]:
                decode = self._decode.pop(key)
                if key in self._unkeyed:
                    self._unkeyed.discard(key)
                    self._states.drop(decode.name, decode.pages)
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
            for key in [k for k in self._reached if k[0] == rid]:
                del self._reached[key]
            labels = self._slots.get(rid)
            if not labels:
                return
            for slot in labels.values():
                self._zero_slot(slot.index)
                if free:
                    self._free.append(slot.index)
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
            kept = self._reserved.get(rid, 0)
            if (
                label not in self.config.labels or not self._free
                or self.num_free_slots - self._kept + bool(kept) <= 0
            ):
                # an undeclared label, or every free slot is lent or kept for an admitted request
                return None
            if kept:
                self._kept -= 1
                if kept == 1:
                    del self._reserved[rid]
                else:
                    self._reserved[rid] = kept - 1
            # Slot ids must be unique across the batch: kernels assume it rather
            # than check, and a scatter with two rows on one slot is
            # nondeterministic. The free list guarantees it.
            slot = labels[label] = SlotState(index=self._free.pop())
            self._admit_taken[(rid, label)] = (slot.index, bool(kept))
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
            need, room = len(self.config.labels), self.num_free_slots - self._kept
            if need * requests > room:
                return room
            self._reserved[rid] = need
            self._kept += need
            return None

    def unreserve(self, rid: str) -> None:
        with self._lock:
            self._kept -= self._reserved.pop(rid, 0)

    def grew_since(self, mark: int) -> bool:
        return self.num_free_slots - self._kept > mark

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
        page = self._grid if self._kv is not None else 0
        every: dict[str, int] = {}
        # the states to save, by row, given their slots once every row has its own
        saves: list[list[tuple[str, str, int, int]]] = []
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
                    saves.append(self._admit_prefix(
                        segment.request_id, label, segment.span, every[label], ctx.is_preplan,
                        segment.request_id in ctx.chunk_tokens_after,
                    ))

        for rid in self._fork_rids(step):
            if ctx.is_padding_row(rid):
                continue
            for _, to_label in (*step.pre_forks, *step.post_forks):
                if self._alloc(rid, to_label) is None:
                    return self._refused(rid, to_label)
        if any(saves):
            with self._lock:
                # every row's end before any row's second state, in case the slots run out
                for save in filter(None, chain.from_iterable(zip_longest(*saves))):
                    self._reserve_write(*save)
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
            self._zero_slot(index)
            self._free.append(index)
            if reserved:
                self._reserved[rid] = self._reserved.get(rid, 0) + 1
                self._kept += 1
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
        for label, segments in self._group_by_label(step.segments or ()).items():
            self._current[label] = self._build_addressing(
                label, segments, ctx, pending,
            )
        if ctx.is_preplan:
            self._preplanned = True
            self._cached_plan_output = self._current
        return self._current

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
            # A row too short to checkpoint that ends on the grid (a decode step) is saved here, after its
            # forward, where the KV cache keys its walk: elsewhere no key would ever file it. At one rank
            # only: above one, rank 0 leases the next step's states while this commit runs
            # (`Engine.unserved_len`) and a follower adopts them before or after its own, so a page evicted
            # for here could differ between the ranks. There only admit takes pages for states, with every
            # rank holding the same leases, and no growth walk is keyed (`PrefixCache.set_root`).
            page = self._grid if self._kv is not None and self._world_size == 1 else 0
            slots, is_pad, repeats = self._slots, ctx.is_padding_row, ctx.repeats
            for segment in step.segments or ():
                if segment.span <= 0 or is_pad(segment.request_id):
                    continue
                labels = slots.get(segment.request_id)
                slot = labels.get(segment.label) if labels else None
                if slot is not None:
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

    # Prefix reuse: a hit restores the state saved at the agreed length

    def depends_on(self) -> set[str]:
        # The KV cache admits a step first, so a state takes only pages the step doesn't need, and commits it first,
        # so the page a state is filed under is cached by then.
        return set() if self.config.kv_cache is None else {self.config.kv_cache}

    def bind_dependencies(self, resources: Mapping[str, Resource]) -> None:
        if self.config.kv_cache in resources:
            self.bind_kv(resources[self.config.kv_cache], [resources[key] for key in self.config.kv_peers])

    def keyed_walks(self, label: str) -> frozenset[str]:
        """The walks the KV cache keys under ``label``, none while snapshots are off."""
        return self._kv.prefix_cache.keyed_walks(label) if self._kv is not None else frozenset()

    def bind_kv(self, kv: "KVManager", peers: Sequence["KVManager"] = ()) -> None:
        """Save states in the pages of ``kv``, the cache `config.kv_cache` names, keyed by its page chains, and place
        them where a hit on it and on each of ``peers`` (`config.kv_peers`) can end: a boundary of every group's pages
        in each (`PrefixCache.hit_unit`), which is its page unless it keeps windows in pages of other sizes."""
        self._kv = kv
        self._grid = math.lcm(kv.prefix_cache.hit_unit, *(peer.prefix_cache.hit_unit for peer in peers))
        self._open_states()
        self._check_snapshot_chunk()

    def _open_states(self) -> None:
        if self._kv is not None:
            rows = list(self._slot_rows(0, self._snapshot_blocks))
            self._states = self._kv.prefix_cache.keep_states(self._name, rows)

    def bind_snapshot_writer(
        self, *, buffered: bool, blocks: Sequence[str] | None = None, chunk: int = 1,
    ) -> None:
        """Called by the backend that writes a prefill's states. ``buffered``: it checkpoints
        into one buffer sized by the largest captured bucket (GDN), so a long eager step saves
        its states on a coarser interval; a backend that stores each one itself (KDA) saves
        them on every page. ``blocks``: the blocks it fills, which are all a saved state holds
        (every block if None); the slot restored into is a fresh one, zeroed when it was freed.
        ``chunk``: its states sit on chunk ends, so the KV cache's page must be a multiple."""
        if blocks is not None:
            if unknown := sorted(set(blocks) - self._blocks.keys()):
                raise ValueError(f"recurrent state pool {self._name!r} has no block {unknown[0]!r}")
            self._snapshot_blocks = tuple(blocks)
        self._buffered_checkpoints = buffered
        self._snapshot_chunk = chunk
        self._open_states()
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
                f"{self._snapshot_chunk}, or its prefix_cache to false"
            )

    def close_prefix_cache(self) -> None:
        self._kv = self._states = None

    @property
    def chunk_alignment(self) -> int:
        """The snapshot grid while snapshots are kept: checkpoints fall every grid step from a
        segment's start, so only a chunk that starts on the grid can keep its boundaries."""
        return self._grid if self._kv is not None else 1

    def unaligned_rows(self, rids: Collection[str]) -> list[str]:
        """Those the KV cache doesn't key, once their probe has run (`resolve_cached_prefix`):
        only a keyed request keeps a snapshot at a chunk end."""
        with self._lock:
            return [rid for rid in rids if not any((rid, label) in self._keyed for label in self.config.labels)]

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
        label = kv.prefix_cache.keyed_label(rid, node_name, graph_walk)
        if label is not None:
            with self._lock:
                if rid in self._slots:
                    self._keyed.add((rid, label))
        return None

    def cap_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, prefix: CachedPrefix,
    ) -> CachedPrefix:
        """Cut ``prefix`` to the longest saved state at or under it, and lease that
        state until admit. A stream that already holds state restores nothing.
        A miss leases nothing, since an empty lease would cut a later probe's hit to 0."""
        del node_name, graph_walk
        if self._kv is None or not prefix.tokens:
            return prefix
        label, page = prefix.label, self._kv.config.tokens_per_page
        keys = self._kv.prefix_cache.chain_keys(rid, label, prefix.tokens // page) if self._world_size == 1 else []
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
        """Lease the longest state filed under ``keys`` (the chain's page keys up to the KV
        cache's ``hit``). Caller holds the lock."""
        length, pages = self._states.lease(rid, keys)
        lease = self._leases[rid] = SnapshotLease(label, pages, length * self._kv.config.tokens_per_page, hit)
        return lease

    def lease_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> CachedSnapshot | None:
        """On rank 0 of a TP node, the snapshot the request restores, leased off the KV cache's lease when the
        micro scheduler measures a chunkable row (`Engine.unserved_len`), or else when its step is sent; the send
        then gets back the lease taken first. The followers reserve the same snapshot writes off its hit."""
        kv = self._kv
        if kv is None or self._world_size == 1:
            return None
        label = kv.prefix_cache.keyed_label(rid, node_name, graph_walk)
        # the KV cache leases once however often it's asked, so whichever the runner sweeps first
        if label is None or not kv.lease_cached_prefix(rid, node_name, graph_walk):
            return None
        hit = kv.prefix_cache.lease_tokens(rid, label)
        keys = kv.prefix_cache.chain_keys(rid, label, hit // kv.config.tokens_per_page)
        with self._lock:
            lease = self._leases.get(rid)
            if lease is None:
                if not self._can_restore(rid, label):
                    return None
                lease = self._take_snapshot(rid, label, keys, hit)
            held = StateHold(0) if lease.pages is None else self._states.held[rid, lease.pages[0]]
        return CachedSnapshot(lease.pages, lease.tokens, lease.hit, *held)

    def adopt_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, lease: CachedSnapshot, caught_up: bool,
    ) -> bool:
        """On a TP follower, lease the snapshot rank 0 did (``lease_cached_prefix``'s). False
        until this rank's own commit has filed it, which can lag rank 0's; once ``caught_up`` a
        missing state, or one filed in other pages, means the pools diverged, and it raises."""
        kv = self._kv
        pages, tokens, hit = lease.pages, lease.tokens, lease.hit
        label = kv.prefix_cache.keyed_label(rid, node_name, graph_walk) if kv is not None else None
        if label is None:
            raise RuntimeError(
                f"recurrent state pool {self._name!r}: rank 0 leased a snapshot for {rid}, whose "
                "walk this rank's pool keeps none for"
            )
        key = kv.prefix_cache.chain_key(rid, label, tokens // kv.config.tokens_per_page) if pages is not None else None
        with self._lock:
            if rid in self._leases or (rid, label) in self._restores:
                return True
            found = self._states.find(key) if key is not None else None
            ready = rid in self._slots and (pages is None or found is not None)
            if not ready and not caught_up:
                return False
            if not self._can_restore(rid, label) or (pages is not None and found != pages):
                raise RuntimeError(
                    f"recurrent state pool {self._name!r}: rank 0 leased the state in KV pages {pages} "
                    f"({tokens} tokens) for {rid}/{label}; this rank holds {found} under its key"
                )
            if pages is not None:
                self._states.hold(rid, pages, lease.charged, lease.lent)
            self._leases[rid] = SnapshotLease(label, pages, tokens, hit)
        return True

    def release_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> None:
        """Above one rank, give back the lease a step that will not run took for its walk. At one
        rank preparing the step again reuses it, as the KV cache's does. A lease stays where a
        refused admit left the hit's pages on the KV stream: the retry starts past them on every
        rank, from this snapshot."""
        if self._world_size == 1 or self._kv is None:
            return
        label = self._kv.prefix_cache.keyed_label(rid, node_name, graph_walk)
        if label is None or self._kv.prefix_cache.converted(rid, label):
            return
        with self._lock:
            lease = self._leases.get(rid)
            if lease is not None and lease.label == label:
                with self._kv.prefix_cache.giving_back(rid):
                    self._drop_lease(rid, again=True)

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
            if prefix.tokens == 0 and lease.pages is not None:
                # a declined hit runs from token 0: give the state back, and
                # keep the hit, whose boundary admit still saves
                self._states.release(rid, lease.pages)
                self._leases[rid] = lease._replace(pages=None, tokens=0)
                return
            if prefix.tokens != lease.tokens:
                raise RuntimeError(
                    f"recurrent state: {rid} holds a snapshot of {lease.tokens} tokens, "
                    f"but the agreed prefix is {prefix.tokens}"
                )

    def _drop_lease(self, rid: str, again: bool = False) -> None:
        lease = self._leases.pop(rid, None)
        if lease is not None and lease.pages is not None:
            self._states.release(rid, lease.pages, again)

    def _checkpoint_every(self, segments: list[Segment], ctx: StepContext) -> int:
        """The checkpoint interval of a step over ``segments``: the snapshot grid, or for
        a step past the largest captured bucket the smallest grid multiple whose
        checkpoints fit that bucket's buffer, which an eager step writes too."""
        grid = self._grid
        if not self._cg_max_tokens or not self._buffered_checkpoints:
            return grid
        spans = [seg.span for seg in segments if seg.span > 0 and not ctx.is_padding_row(seg.request_id)]
        rows = checkpoint_rows(self._cg_max_tokens, self._cg_max_bs, grid)
        every = grid
        while sum(span // every for span in spans) > rows:
            every += grid
        return every

    def _admit_prefix(
        self, rid: str, label: str, span: int, every: int, preplan: bool, mid_prefill: bool = False,
    ) -> list[tuple[str, str, int, int]]:
        """Turn a hit's lease into a restore for plan to copy in, and return
        the states a prefill row saves, as `_reserve_write` takes them: at the row's last
        boundary first, then the KV hit's last boundary when the hit runs past the
        restored length, both on the step's checkpoint interval ``every``. A
        later chunk of a prompt keeps its last boundary too, when it starts on the
        snapshot grid (`chunk_alignment`); a decode row keeps none here. A prompt's last
        boundary is before its last token, which a resend of it runs again; a
        chunk with more of its prompt to come (``mid_prefill``) keeps its own end.
        A pre-plan stages only an unprepared speculative step, which takes
        neither, and `clear_preplan` gives nothing back."""
        page = self._grid
        with self._lock:
            start = hit = 0
            lease = self._leases.get(rid)
            if lease is not None and lease.label == label:
                assert not preplan, "a pre-plan took a prefix lease"
                del self._leases[rid]
                hit = lease.hit
                if lease.pages is not None:
                    self._restores[(rid, label)] = lease
                    self._admit_restores.append((rid, label))
                    start = lease.tokens
            elif self._slots[rid][label].has_state:
                # a later chunk: its checkpoints sit on the grid only from a grid point
                start = self._slots[rid][label].tokens
                if preplan or start % page:
                    return []
            if span < page or (rid, label) not in self._keyed:
                return []
            end = start + (span if mid_prefill else span - 1) // every * every
            hit_end = start + (hit - start) // every * every
            boundaries = [b for b in dict.fromkeys((end, hit_end)) if start < b <= start + span]
            assert not (preplan and boundaries), "a pre-plan reserved a snapshot write"
            return [(rid, label, b, b - start) for b in boundaries]

    def _reserve_write(self, rid: str, label: str, boundary: int, offset: int) -> None:
        """Give a state a slot for the kernels to write and the pages it goes to. Caller holds the lock."""
        key = self._kv.prefix_cache.chain_key(rid, label, boundary // self._kv.config.tokens_per_page)
        if key is None or self._states.find(key) is not None or any(
            write.key == key for write in self._snap_writes.values()
        ):
            # saved already, or being saved by a row that shares the prefix
            return
        if not self._free:
            logger.debug("recurrent state pool %r: no free slot to save %s/%s's state in", self._name, rid, label)
            return
        pages = self._states.reserve(self._states.unfiled(key))
        if pages is not None:
            self._snap_writes[(rid, label, boundary)] = SnapshotWrite(self._lend(), pages, offset, key)
            self._admit_snaps.append((rid, label, boundary))

    def _lend(self) -> int:
        """A free slot, from the end that requests take last, for a kernel to write a state in until commit. Only
        admits take slots, and the next one waits for this step's commit, so no request misses it."""
        self._lent += 1
        return self._free.pop(0)

    def _take_back(self, slot: int) -> None:
        """Zeroed, like every free slot. It goes back to its own end, so the ranks' free lists stay alike however
        a commit falls against the teardowns, which free slots at the other."""
        self._zero_slot(slot)
        self._free.insert(0, slot)
        self._lent -= 1

    def _file_writes(self, step: RecurrentStep) -> None:
        """Copy the states this step's forward saved to their pages, and file them. Caller holds the lock."""
        rids = {seg.request_id for seg in step.segments or ()}
        furthest: dict[tuple[str, str], tuple[int, bytes]] = {}
        for stream in [k for k in self._snap_writes if k[0] in rids]:
            write, (rid, label, boundary) = self._snap_writes.pop(stream), stream
            page = boundary // self._kv.config.tokens_per_page
            if _DEBUG_ASSERTS:
                assert write.key == self._kv.prefix_cache.chain_key(rid, label, page), (
                    f"recurrent state: the state of {rid}/{label} at {boundary} tokens is keyed "
                    "apart from the KV chain's key there"
                )
            name = self._states.unfiled(write.key)
            self._states.save(name, write.pages, list(self._slot_rows(write.slot, self._snapshot_blocks)))
            self._take_back(write.slot)
            self._states.file(name, write.pages, write.key)
            furthest[rid, label] = max(furthest.get((rid, label), (0, b"")), (boundary, write.key))
        for stream, (_, key) in furthest.items():
            pages = self._states.find(key)
            if pages is not None:
                if stream in self._reached:
                    self._states.leave_behind(*self._reached[stream])
                self._reached[stream] = key, pages

    def _apply_restores(self, step: RecurrentStep) -> None:
        """Copy each restore's state into its slot before the step reads it, and
        mark the state most recently used. The copy is queued ahead of any write
        that could reuse the pages, so the hold can be dropped here."""
        if not self._restores:
            return
        rids = {seg.request_id for seg in step.segments or ()}
        with self._lock:
            for key in [k for k in self._restores if k[0] in rids]:
                restore = self._restores[key]
                slot = self._slots.get(key[0], {}).get(key[1])
                if slot is not None:
                    self._states.load(list(self._slot_rows(slot.index, self._snapshot_blocks)), restore.pages)
                    slot.has_state = True
                    slot.tokens = restore.tokens
                    self._version += 1
                    self._states.touch(restore.pages)
                    page = restore.tokens // self._kv.config.tokens_per_page
                    self._reached[key] = self._kv.prefix_cache.chain_key(*key, page), restore.pages
                # listed until here, so the request's removal releases a state whose copy failed
                del self._restores[key]
                self._states.release(key[0], restore.pages)

    def _save_decode(self, rid: str, label: str, slot: SlotState) -> None:
        """Save ``slot`` in place of the stream's previous decode state, for a
        prompt that repeats the reply. Caller holds the lock."""
        if (rid, label) not in self._keyed:
            return
        previous = self._decode.pop((rid, label), None)
        if previous is not None and (rid, label) in self._unkeyed:
            # the pages `reserve` hands out again, if eviction hasn't taken them
            self._unkeyed.discard((rid, label))
            previous = previous.replaces
        name = self._states.unfiled(f"{rid}/{label}".encode())
        pages = self._states.reserve(name)
        if pages is None:
            if previous is not None:
                self._decode[(rid, label)] = previous
            return
        self._states.save(name, pages, list(self._slot_rows(slot.index, self._snapshot_blocks)))
        # a filed `previous` stays until this one is filed: a step whose token never
        # reaches the chain (the one speculated past the reply's end) never is
        self._decode[(rid, label)] = DecodeSnapshot(name, pages, slot.tokens, previous)
        self._unkeyed.add((rid, label))

    def _file_decodes(self) -> None:
        """File each decode state whose page the KV cache holds by now: its ids
        reach the chain after the step that wrote them. Caller holds the lock."""
        page = self._kv.config.tokens_per_page
        for stream in list(self._unkeyed):
            decode = self._decode[stream]
            key = self._kv.prefix_cache.chain_key(*stream, decode.tokens // page)
            if key is None or not self._states.can_file(key):
                continue
            self._unkeyed.discard(stream)
            if decode.replaces is not None:
                self._states.drop(decode.replaces.name, decode.replaces.pages)
            if self._states.file(decode.name, decode.pages, key):
                self._decode[stream] = DecodeSnapshot(self._states.filed(key), decode.pages, decode.tokens)
            else:
                self._states.drop(decode.name, decode.pages)
                del self._decode[stream]

    def _undo_prefix_admit(self, is_mine) -> None:
        """For each record ``is_mine`` accepts, turn its restore back into a
        lease and take its write's slot back. Caller holds the lock."""
        for rid, label in [k for k in self._admit_restores if is_mine(k)]:
            restore = self._restores.pop((rid, label), None)
            if restore is not None:
                self._leases[rid] = restore
        for key in [k for k in reversed(self._admit_snaps) if is_mine(k)]:
            write = self._snap_writes.pop(key, None)
            if write is not None:
                # its pages stay, for the retry to take over
                self._take_back(write.slot)
        self._forget_prefix_admit(is_mine)

    def _forget_prefix_admit(self, is_mine) -> None:
        """Drop the rollback record of the restores and writes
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
    ) -> RecurrentAddressing:
        pad = self.pad_index
        memo_key = None
        if not pending_forks:
            memo_key = (
                self._version, ctx.capture, tuple(ctx.request_ids),
                tuple([seg.request_id for seg in segments]), tuple([seg.span > 0 for seg in segments]),
            )
            memo = self._addressing_memo.get(label)
            if memo is not None and memo[0] == memo_key:
                if self._holds_staged(label, memo[3], ctx):
                    # a capture records its own cast of the index (`scatter_`)
                    memo[3].scatter_index.pop(True, None)
                    return memo[3]
                return self._stage_memoized(label, segments, ctx, *memo[:3])
        else:
            # staged over the memo's buffers with the forks pending, which is no later step's addressing
            self._addressing_memo.pop(label, None)
        pending_forks = pending_forks or {}
        indices = []
        has_state = []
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
            else:
                indices.append(slot.index)
                has_state.append(
                    pending_forks.get((seg.request_id, label), slot.has_state)
                )
        if memo_key is None:
            return self._stage_addressing(label, segments, ctx, indices, has_state)
        return self._stage_memoized(label, segments, ctx, memo_key, indices, has_state)

    def _stage_memoized(
        self, label: str, segments: list[Segment], ctx: StepContext, memo_key: tuple,
        indices: list[int], has_state: list[bool],
    ) -> RecurrentAddressing:
        """Stage the addressing and keep it with its memo, for the next step addressed the same way."""
        staged = self._stage_addressing(label, segments, ctx, indices, has_state)
        # Only an eager buffer holds what its last staging wrote: a resident replay fills a captured one itself.
        kept = staged if ctx.slot_lease is None and not ctx.capture and not staged.snapshots else None
        self._addressing_memo[label] = (memo_key, indices, has_state, kept)
        return staged

    def _holds_staged(self, label: str, staged: RecurrentAddressing | None, ctx: StepContext) -> bool:
        """Whether this step's buffers are ``staged``'s, as the memo's staging left them, with no snapshot to add."""
        if staged is None or ctx.slot_lease is not None or self._snap_writes:
            return False
        held = self._eager_addressing.get(label)
        return held is not None and held.slot_indices is staged.slot_indices

    def _stage_addressing(
        self, label: str, segments: list[Segment], ctx: StepContext,
        indices: list[int], has_state: list[bool],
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
        if target.snapshot_rows is not None:
            # padded with zeros, row 0 and offset 0 into the sink (SINK_SLOT), which no real row reads
            self._index_stager.copy_(
                target.snapshot_rows, [v for snap in snapshots for v in snap], pad_value=SINK_SLOT,
                mirror=mirrors[2],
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
                else self._grid if self._kv is not None else 0
            ),
            snapshot_rows=target.snapshot_rows,
        )

    def _addressing_buffers(
        self, label: str, ctx: StepContext, num_rows: int,
    ) -> tuple[RecurrentAddressing, tuple[H2DMirror | None, ...]]:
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
            self._cg_mirrors[key] = (H2DMirror(), H2DMirror(), H2DMirror())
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
            snapshot_rows=(
                torch.zeros((2 * size, 3), dtype=torch.int32, device=self._device)
                if self.config.caller_snapshots and self._kv is not None else None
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
        """A row's state is updated in place, at its slot. While prefix snapshots
        are on, a run ends on the next snapshot grid point of each keyed row whose walk
        the KV cache keys, where commit snapshots it: a replay can't stop to copy
        the state mid-run. Keys that stop at the prompt (a verify step's) cut none."""
        if self._kv is None:
            return ANY_REPEATS
        page = self._grid
        room = ANY_REPEATS
        with self._lock:
            for segment in step.segments or ():
                labels = self._slots.get(segment.request_id)
                slot = labels.get(segment.label) if labels else None
                if (slot is not None and (segment.request_id, segment.label) in self._keyed
                        and ctx.walk_of(segment.request_id) in self.keyed_walks(segment.label)):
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

    def resident_row(self, rid: int, slot: int, row: list[int], writes: "ResidentWrites") -> None:
        row[self._resident_table.col] = self._slots[rid][writes.streams[self._resident_key].label].index

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        stream = step.streams[self._resident_key]
        if stream.reads:
            raise ValueError(f"recurrent pool {self._resident_key!r}: a resident step advances its state, not reads it")
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        table = self._resident_table
        # a padding row reads the trash row's zero, which is SINK_SLOT
        gather_column(self._resident.store, step.slots, table.stride, table.col, self._cg_addressing[key].slot_indices)
        # A replay never writes `has_state`, which the capture left False on every row. A resident row reads its own
        # slot, which holds zeros until its first write, as the default start does, so the capture's `gather` selects
        # no start.
        self._current[stream.label] = replace(self._current[stream.label], every_row_has_state=True)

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
        self._eager_addressing.clear()
        self._current.clear()
