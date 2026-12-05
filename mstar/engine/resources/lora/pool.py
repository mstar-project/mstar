"""Per-request LoRA adapters resident in a fixed set of device slots.

The pool owns the slot weights, decides which adapter sits in which slot, and says per step
which slot each token addresses; a ``LoraBackend`` runs the kernels against that.

Slot 0 is the zero adapter (rank 0, scaling 0) and is never handed out: base-model rows and a
capture bucket's padding rows address it, and kernels skip it. A request takes the slot of
its adapter on its first admit and holds it until it is removed, so a slot whose refcount is
zero is addressed by no live request. That is what makes it safe to overwrite: the worker
defers ``remove_request`` until no in-flight step references the request, so a refcount-0
slot is read by no step still on the GPU, and a slot taken by an admit that was rolled back
was never read at all.

Under tensor parallelism every rank of a lockstep instance keeps its own pool and makes
the same slot decisions with no journal: they depend only on the order of admits, which
the leader's broadcast fixes, and on which teardowns landed between two admits, which the
worker fixes by landing each between the same two admits on every rank (``after_tp_seq``).
The one decision that can differ per rank, whether an adapter loaded, is agreed across the
instance before anything is installed.

A full pool is backpressure, not a refused step: a request on an adapter waits at the
runner's admission (``ask`` / ``reserve``) until a slot can take its adapter, in one queue
with every other resource that asks, so it holds no KV pages meanwhile and the rows already
running never lose a step to it. A reservation counts slots and pins none: the slot an
admit picks follows from the slot table alone, and the reservations never promise more
slots than exist, so every reserved row finds one at its admit. A row whose adapter
failed to read and is in no slot is the exception: it is let through at once, and its
admit fails it before handing out any slot, so it takes none that a counted row needs.
Only the rank that chooses batches decides (a lockstep instance's leader), so no other
rank keeps reservations; the admit refusal stays as a backstop.

A spec over several nodes (an LLM and its vision encoder) builds a pool per node
(``LoraSpec.for_node``), and each admits only its own node's rows. A request holds a slot in each until it
is removed (none in a pool whose targets its adapter has nothing for), but where the
graph runs the encoder once, before the LLM (Qwen3.5), it takes them in that order and a
row holding an LLM slot never waits on the encoder's pool, so the two pools' waits
cannot form a cycle.

Files are read on the pool's reader thread, never on the GPU thread or under the lock: a
request names an adapter, and every rank holds it in the host tier and starts reading it
as it ingests the request; the leader reserves a slot for a request only once its own copy
is in. A follower whose copy is still in flight when the leader's step admits waits for
it outside the lock, once the instance has agreed that no rank's read failed. Its read
usually started with the leader's, at the same ingest, but not always: a tier keeps what
the ingests and removes on its rank leave it, and nothing orders the two against each
other across ranks (a follower takes removes from the leader, ingests from the
conductor). A remove that races an ingest can leave a follower without a copy the leader
kept, and the next request on that adapter then waits there for a whole read.

Adapters are also loaded and unloaded at runtime (``load_adapter`` / ``unload_adapter``),
which each rank applies whenever its control message arrives, not at a seq every rank
agrees on. That is safe because neither touches what an admit decides from (slot
refcounts, which slot holds an adapter, the LRU clock): a load only makes the adapter
servable (the host tier holds it from its first request), and an unload only forgets the
adapter's name, its host copy and its name -> slot entry, once no live request names it.
An admit consults that entry only for a request naming the adapter, and the next such
request is ingested after a reload, which reaches every rank after the unload did. The
slot keeps the old weights, unheld, until LRU eviction reuses it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from mstar.engine.resources.base import CGSlotKey, EngineResourceInfo, Resource
from mstar.engine.resources.lora.backend import LoraBackend, make_backend
from mstar.engine.resources.lora.config import (
    LoraReqConfig,
    LoraSpec,
    check_expert_ids,
    describe_load_error,
)
from mstar.engine.resources.lora.store import LoadedAdapter, LoraAdapterStore, adapter_targets
from mstar.engine.resources.spec import ResourceReqConfig
from mstar.engine.resources.step import (
    ADMIT_OK,
    ASKS,
    PIECEWISE_WALK,
    AdmitOutcome,
    AdmitRuntimeError,
    AllocationFailed,
    ResourceStep,
    StepContext,
)
from mstar.utils.h2d import H2DMirror, PinnedStager
from mstar.utils.threads import ThreadPool

if TYPE_CHECKING:
    from mstar.utils.fused_moe import MoeAlignment

logger = logging.getLogger(__name__)

ZERO_SLOT = 0
_LABEL = "lora"
# where a rank's copy of an adapter stands at an admit, ordered so that the lowest across
# a lockstep instance is the instance's answer
_FAILED, _READING, _IN = 0, 1, 2


@dataclass(slots=True)
class SlotState:
    index: int
    adapter: str | None = None
    # live requests holding the slot; only a slot at 0 may be given another adapter
    refcount: int = 0
    # the pool's admit count when the refcount last reached 0: eviction picks the oldest.
    # Admits, not wall clock or commits: every rank of a lockstep instance releases a
    # request between the same two admits, while a commit may land on either side of it.
    last_used_step: int = -1


class _Copy(NamedTuple):
    """Where a rank's host copy of an adapter stands at an admit: in, still being read, or
    failed to read."""

    loaded: LoadedAdapter | None = None
    pending: Future | None = None
    error: str | None = None

    @property
    def state(self) -> int:
        return _FAILED if self.error is not None else _READING if self.pending is not None else _IN

    def landed(self, name: str) -> "_Copy":
        """This copy once its read is done, waiting for it outside the pool's lock."""
        if self.pending is None:
            return self
        try:
            return _Copy(loaded=self.pending.result())
        except Exception as exc:  # a bad checkpoint fails the request, not the worker
            logger.error("LoRA adapter %s failed to load: %s", name, exc)
            return _Copy(error=describe_load_error(exc))


class _Served(NamedTuple):
    """Where an adapter is read from, and what its weights must digest to."""

    path: str
    digest: bytes


@dataclass(frozen=True)
class LoraAddressing:
    """Which slot each token of this step addresses, grouped by slot: the pool's plan
    output, and all a backend reads.

    Views of one fixed device buffer per capture slot (or of a reused eager buffer), sized
    to this step's tokens, which are packed in segment order. A token past every slot's
    range (a capture bucket's tail) addresses none.

    A target that sees other rows than the step's tokens (one per segment, or one per
    ``token_fold`` tokens; ``LoraTarget.row_grouping``) reads an addressing of its own,
    whose "tokens" are those rows.
    """

    token_order: torch.Tensor   # [tokens] int32, token indices grouped by slot (stable)
    slot_indptr: torch.Tensor   # [num_slots + 1] int32, each slot's range of token_order
    token_slot: torch.Tensor    # [tokens] int32, each token's slot (0 past every range)


class ExpertRows(NamedTuple):
    """How one MoE layer's (token, top-k) rows address its experts targets this step
    (``LoraLayerDelta.expert_rows``)."""

    ids: torch.Tensor     # [tokens, top_k] int32 combined ids; past every factor for none
    scale: torch.Tensor   # [tokens], each token's slot's scaling
    alignment: MoeAlignment | None  # LoraBackend.align_experts of ids, shared by every GEMM over them


class LoraLayerDelta:
    """``y += delta(x)`` for one target linear at one stack layer, over the current step.

    A layer computes its base output, then calls this before anything consumes ``y`` —
    for a row-parallel linear, before its all-reduce. Rows on the base model address the
    zero adapter, which the kernels skip; a step that runs the pool lean
    (``StepContext.lean``: no row names an adapter) returns ``y`` untouched
    (``LoraAdapterPool.active``). The layer's slot
    weights are views resolved once, here; a call reads only the step's addressing.
    """

    def __init__(self, pool: "LoraAdapterPool", target: str, layer_idx: int):
        self._pool = pool
        self._backend = pool.backend
        self.a, self.b = pool.weights(target, layer_idx)
        self.ranks, self.scalings = pool.layer_ranks(target, layer_idx), pool.scalings
        declared = pool.targets[target]
        self.out_slices = declared.out_slices
        self._grouping = declared.row_grouping
        # an embedding's input is token ids, and its shrink a gather
        self._embedding = declared.kind == "embedding"
        # an experts target's factors, one per (slot, expert) past the zero adapter, as
        # the combined ids of `expert_rows` address them
        self.experts = declared.experts
        if self.experts > 1:
            self.a, self.b = self.a.flatten(0, 1), self.b.flatten(0, 1)
        # set unconditionally on every call (no branch, so compiled regions add no guard
        # or graph break) to verify after warmup captures that no bound target was bypassed
        self._ran = False

    @property
    def ran(self) -> bool:
        """Whether this delta has been entered on at least one forward (active or lean)."""
        return self._ran

    def _active(self) -> bool:
        """Whether this step adds deltas; raises with no planned step addressing them."""
        # compile check first, so a traced forward installs no guard on the pool
        if not torch.compiler.is_compiling() and (
            self._pool._current is None or self._pool._plan_thread != threading.get_ident()
        ):
            raise RuntimeError(
                "a LoRA delta was called with no planned step addressing its rows: the "
                "step running it (the node's, or a piecewise region's) is None or declares "
                "no segments to lay its LoRA rows out from; or the call is "
                "outside the planned step (prepare_inputs, which the async worker runs "
                "while the GPU thread's step is planned, or an output cached from an "
                "earlier step), where the module's base computation runs and the delta "
                "belongs in preprocess or the forward"
            )
        return self._pool.active

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.experts > 1:
            raise ValueError("an experts target's delta is per (token, top-k) row: add it with `grouped_`")
        self._ran = True
        if not self._active():
            # a lean step: no row names an adapter, so nothing is launched
            return y
        if self._embedding:
            x = x.reshape(-1)
        else:
            # in the weights' dtype, as autocast hands the base linear its input (a tower
            # that keeps its residual stream in fp32, e.g. Qwen3.5's vision blocks)
            x = x.reshape(-1, x.shape[-1]).to(self.a.dtype)
        self._backend.apply_(
            x, y.view(-1, y.shape[-1]), self.a, self.b,
            self._pool.addressing(self._grouping), self.ranks, self.scalings,
            self.out_slices, self._embedding,
        )
        return y

    def grouped_(
        self, x: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, row_weight: torch.Tensor,
        top_k: int, alignment: MoeAlignment | None = None,
    ) -> None:
        """An experts target's delta, ``LoraBackend.apply_experts_`` over this layer's
        factors: ``y [rows, out]`` += ``row_weight`` times each row's delta of ``x [rows
        // top_k, in]``, for the combined ids ``ids`` of ``expert_rows`` (``alignment``
        theirs, or None)."""
        if self.experts == 1:
            raise ValueError("`grouped_` adds an experts target's delta; call a linear's delta directly")
        self._ran = True
        self._backend.apply_experts_(
            x.to(self.a.dtype), y, self.a, self.b, ids, row_weight, top_k, self.out_slices, alignment,
        )

    def expert_rows(self, topk_ids: torch.Tensor, others: Sequence[LoraLayerDelta] = ()) -> ExpertRows | None:
        """The rows of ``topk_ids`` (``[tokens, top_k]``, this rank's expert ids) for this
        experts delta and ``others``, the same MoE layer's other experts deltas; None on
        a lean step.

        Each row addresses its token's slot's A and B for its expert through one combined
        id ``(slot - 1) * experts + expert``. A row on the zero adapter, on a slot whose
        adapter adapts none of these at this layer, or on a skipped (sentinel) expert gets
        the id past every factor, which no GEMM reads.
        """
        if not self._active():
            # lean step skips `grouped_`; mark here so lean-only warmups still record reachability,
            # while active steps require each bound delta's `grouped_` to actually run
            self._ran = True
            for other in others:
                other._ran = True
            return None
        token_slot = self._pool.addressing(1).token_slot
        if token_slot.shape[0] != topk_ids.shape[0]:
            raise ValueError(
                f"LoRA experts see {topk_ids.shape[0]} tokens but the step declared "
                f"{token_slot.shape[0]}; the segments' spans must add up to the tokens routed"
            )
        slot = token_slot.long()
        adapted = self.ranks[slot] > 0
        for other in others:
            adapted = adapted | (other.ranks[slot] > 0)
        own = adapted[:, None] & (topk_ids >= 0) & (topk_ids < self.experts)
        none = self.a.shape[0]
        ids = torch.where(own, (slot - 1)[:, None] * self.experts + topk_ids, none).to(torch.int32)
        return ExpertRows(ids, self.scalings[slot], self._backend.align_experts(ids, none))


# int32 entries per alignment unit: each array starts on a 16-byte boundary, which
# compiled kernels reading them as inputs expect
_ALIGN = 4


def _aligned(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


class _Section(NamedTuple):
    """Offsets of one row grouping's arrays: ``count`` rows, their order grouped by slot
    (``token_order``), each slot's range of it (``slot_indptr``), and each row's slot
    (``token_slot``)."""

    count: int
    order: int
    slot: int
    token_slot: int


class _Layout(NamedTuple):
    """Offsets of the addressing arrays in one packed int32 buffer, for capacities of
    ``rows`` rows and ``tokens`` tokens: a section per row grouping."""

    rows: int
    tokens: int
    sections: tuple[_Section, ...]
    size: int

    @classmethod
    def of(cls, rows: int, tokens: int, num_slots: int, groupings: tuple[int, ...]) -> "_Layout":
        at = 0
        sections = []
        for grouping in groupings:
            count = rows if grouping == 0 else tokens // grouping
            order = at
            slot = order + _aligned(count)
            token_slot = slot + _aligned(num_slots + 1)
            at = token_slot + _aligned(count)
            sections.append(_Section(count, order, slot, token_slot))
        return cls(rows, tokens, tuple(sections), at)


class _Buffers:
    """The device buffer a plan stages its addressing into, in one H2D copy.

    A capture slot's buffer has one layout for life, sized to its bucket, so the views a
    graph recorded stay valid. The eager buffer is laid out per step, packed to that
    step's rows and tokens, and copies only what it uses.
    """

    __slots__ = ("data", "layout", "mirror", "planned")

    def __init__(self, size: int, device: torch.device, layout: _Layout | None = None):
        self.data = torch.zeros(size, dtype=torch.int32, device=device)
        self.layout = layout
        self.mirror = H2DMirror()
        # (rows' slots and spans, the addressing staged for them) of the last plan here
        self.planned: tuple[tuple[bytes, bytes], dict[int, LoraAddressing]] | None = None


class LoraAdapterPool(Resource):
    # holds no per-token state, so a request whose prompt prefix was served from the cache
    # runs here exactly as one that computed it
    prefix_skip_safe = True
    # a step none of whose rows names an adapter runs no delta (`lean_for`), so each
    # bucket, piecewise regions' included, has a twin with no LoRA kernel
    lean_capture = True
    # a node's rows are its segments' tokens, so it declares nothing for the pool
    steps_from_segments = True
    # a dropped request keeps its adapter and slot, and its rebuild runs under that adapter
    supports_drop = True

    @classmethod
    def build(cls, spec: LoraSpec, info: EngineResourceInfo) -> "LoraAdapterPool":
        rank, world_size, agree, decides = 0, 1, None, True
        joint = info.joint_comm_group
        if joint is not None:
            # its rows are laid out per request over the whole batch, which each CFG rank runs only
            # part of; every SP rank runs every row, as a node splitting its steps over them is
            # refused (`LoraSpec.split_step_refusals`)
            if (size := joint.cfg_group.world_size) > 1:
                raise ValueError(
                    f"LoRA resource {spec.resource_key!r} serves a node at cfg_size {size}, "
                    "which LoRA does not support: its rows are laid out per request over the "
                    "whole batch, while each CFG rank runs only part of it. Serve "
                    "this node at cfg_size 1, or drop the 'lora:' block"
                )
            # the base linears split over the TP group
            rank, world_size = joint.tp_group.rank, joint.tp_group.world_size
            if joint.world_size > 1:
                agree = joint.agree  # MIN
                # the instance's leader picks every batch; the others run what it picked
                decides = joint.rank == 0
        return cls(
            spec, info.device, rank=rank, world_size=world_size,
            dtype=info.resolve_dtype(spec.dtype, spec.resource_key),
            agree=agree, decides=decides,
        )

    def __init__(
        self,
        spec: LoraSpec,
        device: torch.device | str,
        rank: int = 0,
        world_size: int = 1,
        backend: LoraBackend | None = None,
        dtype: torch.dtype | None = None,
        agree: Callable[[list[int]], list[int]] | None = None,
        decides: bool = True,
    ):
        """``dtype`` is the slot weights' dtype, as ``build`` resolves it: the spec's,
        else the nodes' compute dtype. ``agree`` takes the lowest of each value across the pool's lockstep
        instance (a collective); None on a single rank. ``decides`` says whether this rank
        chooses batches, and so admits requests (``ask``): False on a lockstep instance's
        followers."""
        self.spec = spec
        self.resource_key = spec.resource_key
        self._device = torch.device(device)
        self.dtype = spec.dtype or dtype
        if self.dtype is None:
            raise ValueError(
                f"LoRA resource {spec.resource_key!r} has no dtype: name it on the spec, or "
                "pass the nodes' compute dtype"
            )
        self.backend = backend if backend is not None else make_backend(spec.backend, self._device)
        self._agree = agree
        self._decides = decides
        self.targets = {name: t.shard(world_size) for name, t in spec.targets.items()}
        num_slots, max_rank = spec.num_slots, spec.max_rank
        # the row groupings the targets read; per token always, first
        self._groupings = (1, *sorted({t.row_grouping for t in self.targets.values()} - {1}))

        check_expert_ids(spec.resource_key, spec.max_slots, self.targets)  # as the spec checked it
        self._layer_rows: dict[str, dict[int, int]] = {}
        self._a: dict[str, torch.Tensor] = {}
        self._b: dict[str, torch.Tensor] = {}
        # [target layers, slots]: a slot's rank, or 0 where its adapter's delta is zero
        # (a module it does not adapt), so the kernels skip that layer for its rows
        self._ranks: dict[str, torch.Tensor] = {}
        for name, target in self.targets.items():
            layers = target.layers if target.layers is not None else range(spec.num_layers)
            self._layer_rows[name] = {layer: row for row, layer in enumerate(layers)}
            rows = len(self._layer_rows[name])
            # an experts target holds no zero adapter (its ids skip it) and a pair per expert
            lead = (rows, num_slots) if target.experts == 1 else (rows, spec.max_slots, target.experts)
            self._a[name] = torch.zeros(
                *lead, target.num_slices * max_rank, target.in_features,
                dtype=self.dtype, device=self._device,
            )
            self._b[name] = torch.zeros(
                *lead, target.out_features, max_rank,
                dtype=self.dtype, device=self._device,
            )
            self._ranks[name] = torch.zeros(rows, num_slots, dtype=torch.int32, device=self._device)
        self.scalings = torch.zeros(num_slots, dtype=torch.float32, device=self._device)

        self._slots = [SlotState(index=i) for i in range(num_slots)]
        self._resident: dict[str, int] = {}  # adapter -> slot
        unpinned = sorted(set(spec.adapters) - set(spec.adapter_digests))
        if unpinned:
            # each rank would serve whatever its own read finds
            raise ValueError(
                f"LoRA adapters {unpinned} have no pinned digest: the API server resolves "
                "the serving config's adapters (resolve_lora_adapters)"
            )
        # adapter -> where it is read from: those a new request may name, and those
        # unloaded while live requests still named them, kept until the last of those
        # requests is removed
        self._serving: dict[str, _Served] = {
            name: _Served(path, spec.adapter_digests[name])
            for name, path in spec.adapters.items()
        }
        # adapters with nothing for this spec's targets (rank 0 here, e.g. a text-only
        # adapter on a vision tower's pool): their rows address the zero adapter, take
        # no slot and run no delta. Known before any request names one, from its file's
        # header (or a runtime load's read), so the same on every rank.
        self._empty: set[str] = {
            name for name, served in self._serving.items() if not adapter_targets(spec, served.path)
        }
        self._retiring: dict[str, _Served] = {}
        self._store = LoraAdapterStore(spec, rank=rank, world_size=world_size, dtype=self.dtype)
        # (target, layer) -> its bound delta, one per binding so compiled code guards on it
        self._layer_deltas: dict[tuple[str, int], LoraLayerDelta] = {}
        # (target, layer) -> module path bound by `bind_module_lora`, for startup diagnostics
        self._bound_paths: dict[tuple[str, int], str] = {}

        # Handle-keyed request state, all purged by `remove_request`.
        self._adapter_of: dict = {}   # rid -> adapter name, None for the base model
        self._live: dict[str, int] = {}  # adapter -> live rids naming it
        self._row_slot: dict = {}     # rid -> slot held, read by `plan`
        self._awaiting: set = set()   # rids with an adapter but no slot yet
        # rid -> (slot the live admit took, the adapter it reserved), for rollback
        self._admit_taken: dict = {}
        # rid -> adapter: awaiting rows admission reserved for, counted against the free
        # slots until their admit takes one (the deciding rank only)
        self._reserved: dict = {}
        self._reserved_count: dict[str, int] = {}  # adapter -> rows reserved on it
        # bumped whenever a request that didn't fit may fit now (`grew_since`): a slot
        # released, a reservation given back, a read landed or failed
        self._changes = 0
        # Reads into the host tier run on one background thread: a host-tier miss and
        # a runtime load never read a file on the GPU thread or under the lock.
        self._reader: ThreadPool | None = None
        self._reads: dict[str, tuple[Future, _Served]] = {}  # adapter -> read in flight
        # adapter -> why its last background read failed; a new request on it retries
        self._read_errors: dict[str, str] = {}
        # admit runs on the GPU thread, remove on the main thread, a read's completion on
        # the reader (or inline, if it completed before its callback was added: reentrant)
        self._lock = threading.RLock()
        self._admits = 0  # written by admit only; the clock of `last_used_step`

        self._stager = PinnedStager(torch.int32)
        self._eager: _Buffers | None = None
        self._cg: dict[CGSlotKey, _Buffers] = {}
        # row grouping -> this step's addressing, from its plan until its commit, and the
        # thread that planned it, where its forward runs
        self._current: dict[int, LoraAddressing] | None = None
        self._plan_thread: int | None = None
        # whether this step adds deltas (`plan`); a plain bool, which compiled forwards
        # guard on
        self.active = True
        # a piecewise region's step plans inside its enclosing step's forward; the
        # enclosing step's addressing and `active`, for the eager code after the region
        self._enclosing: tuple[dict[int, LoraAddressing], bool] | None = None

        # read adapters ahead, so a first request finds its adapter in the host tier
        for name in [n for n in self._serving if n not in self._empty][:spec.cpu_capacity]:
            served = self._serving[name]
            self._store.load(name, served.path, served.digest)

        device_bytes = sum(t.numel() * t.element_size() for t in (*self._a.values(), *self._b.values()))
        # a host copy is one slot's worth, pinned, for each of up to cpu_capacity adapters
        slot_bytes = sum(
            t[:, 0].numel() * t.element_size() for t in (*self._a.values(), *self._b.values())
        )
        logger.info(
            "LoRA pool: %d slots (+ zero adapter), max rank %d, targets %s, %.2f MiB; "
            "host tier up to %d x %.2f MiB pinned",
            spec.max_slots, max_rank, sorted(self.targets), device_bytes / 2**20,
            spec.cpu_capacity, slot_bytes / 2**20,
        )

    # Storage access

    def weights(self, target: str, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(a [slots, slices * R, in], b [slots, out, R])`` of one target at one stack
        layer; an experts target's are ``[max_slots, experts, ...]``, no zero adapter's."""
        row = self._layer_rows[target][layer_idx]
        return self._a[target][row], self._b[target][row]

    def layer_ranks(self, target: str, layer_idx: int) -> torch.Tensor:
        """``[slots]``: each slot's rank at one target and stack layer, 0 where its
        adapter adds nothing there."""
        return self._ranks[target][self._layer_rows[target][layer_idx]]

    def layer_delta(
        self, target: str, layer_idx: int, *, module_path: str | None = None,
    ) -> "LoraLayerDelta":
        """What a layer calls to add ``target``'s delta at stack layer ``layer_idx``."""
        found = self._layer_deltas.get((target, layer_idx))
        if found is None:
            if layer_idx not in self._layer_rows.get(target, ()):
                raise KeyError(
                    f"the LoRA resource {self.spec.resource_key!r} has no target {target!r} "
                    f"on layer {layer_idx}; it declares {sorted(self.targets)}"
                )
            found = self._layer_deltas[(target, layer_idx)] = LoraLayerDelta(self, target, layer_idx)
        if module_path is not None:
            self._bound_paths[(target, layer_idx)] = module_path
        return found

    def addressing(self, grouping: int = 1) -> LoraAddressing:
        """This step's addressing for rows of ``grouping`` (``LoraTarget.row_grouping``),
        for a backend to run against."""
        if self._current is None:
            raise RuntimeError(
                "the LoRA pool has no plan for this step: the step running the adapted "
                "module (the node's, or a piecewise region's) is None or declares no "
                "segments to lay its rows out from"
            )
        return self._current[grouping]

    @contextmanager
    def outside_step(self) -> Iterator[None]:
        """A forward outside any step (a compile's warm-up) on this thread, as a lean
        step: its deltas add nothing. A compile traced here takes the lean branch, so the
        first step with an adapter row compiles its own."""
        saved = self._current, self._plan_thread, self.active
        self._current, self._plan_thread, self.active = {}, threading.get_ident(), False
        try:
            yield
        finally:
            self._current, self._plan_thread, self.active = saved

    def slot_state(self, index: int) -> SlotState:
        return self._slots[index]

    def resident_slot(self, adapter: str) -> int | None:
        return self._resident.get(adapter)

    def slot_of(self, rid) -> int | None:
        """The slot ``rid`` holds; None before its first admit."""
        return self._row_slot.get(rid)

    @property
    def store(self) -> LoraAdapterStore:
        return self._store

    # Request lifecycle

    def ingest_request(self, rid, overrides: ResourceReqConfig | None = None):
        config = overrides if isinstance(overrides, LoraReqConfig) else None
        adapter = None if config is None else config.adapter
        with self._lock:
            if adapter is not None:
                served = self._serving.get(adapter)
                if served is None:
                    raise ValueError(
                        f"unknown LoRA adapter {adapter!r}; this deployment serves {sorted(self._serving)}"
                    )
                if config.digest is not None and served.digest != config.digest:
                    # its prompt was keyed under the weights it was selected on
                    raise ValueError(
                        f"LoRA adapter {adapter!r} was loaded again with other weights after "
                        "this request selected it; send the request again"
                    )
            self._adapter_of[rid] = adapter
            if adapter is None:
                self._row_slot[rid] = ZERO_SLOT
            else:
                self._live[adapter] = self._live.get(adapter, 0) + 1
                self._awaiting.add(rid)
                if adapter not in self._empty:
                    self._hold(adapter)

    def remove_request(self, rid):
        with self._lock:
            adapter = self._adapter_of.pop(rid, None)
            if adapter is not None:
                if self._live[adapter] == 1:
                    del self._live[adapter]
                else:
                    self._live[adapter] -= 1
            self._awaiting.discard(rid)
            self._admit_taken.pop(rid, None)
            self._unreserve(rid)
            slot = self._row_slot.pop(rid, None)
            if slot:
                self._release(slot)
            if self._retiring and adapter in self._retiring and adapter not in self._adapter_of.values():
                self._forget(adapter)

    # Runtime load and unload (see the module docstring for why any moment will do)

    def serves(self, adapter: str) -> bool:
        """Whether a new request may name ``adapter`` here."""
        return adapter in self._serving

    def load_adapter(self, name: str, path: str, digest: bytes) -> None:
        """``load_adapter_async``, waited on."""
        self.load_adapter_async(name, path, digest).result()

    def load_adapter_async(self, name: str, path: str, digest: bytes) -> Future:
        """Serve ``name`` from ``path``: read it on the reader thread, hold it to ``digest``
        (of the weights the API server checked against the spec), and only then make it
        servable. The read stages no copy, since the host tier holds only what requests
        name: the first request on it reads it in as it is ingested. The future fails if it
        is served already, is still retiring from an unload, or cannot be read; a refusal
        visible now raises here. A request that names it takes a slot on its first admit,
        as for an adapter configured at startup."""
        with self._lock:
            self._refuse_reload(name)
            return self._executor().submit(self._load, name, path, digest)

    def _load(self, name: str, path: str, digest: bytes) -> None:
        rank = self._store.checked_rank(name, path, digest)
        with self._lock:
            self._refuse_reload(name)
            if rank == 0:
                # no request can name it before it is served, below
                self._empty.add(name)
            self._serving[name] = _Served(path, digest)
        logger.info("LoRA pool: loaded %s from %s", name, path)

    def _refuse_reload(self, name: str) -> None:
        if name in self._serving:
            raise ValueError(f"LoRA adapter {name!r} is already loaded")
        if name in self._retiring:
            raise ValueError(
                f"LoRA adapter {name!r} was unloaded but requests on it are still running; "
                "load it again once they finish"
            )

    def unload_adapter(self, name: str) -> bool:
        """Stop serving ``name`` to new requests. Its host copy and its name -> slot entry
        are forgotten now if no live request names it, else when the last one is removed;
        those requests run to the end on its weights. Returns whether it was forgotten
        now. An adapter this pool does not serve is a no-op (a rolled-back load that
        failed here)."""
        with self._lock:
            served = self._serving.pop(name, None)
            if served is None:
                return False
            if name in self._adapter_of.values():
                self._retiring[name] = served
                logger.info("LoRA pool: unloaded %s; its running requests keep it until they end", name)
                return False
            self._forget(name)
            return True

    def _forget(self, name: str) -> None:
        """Caller holds the lock. The slot keeps its weights, unheld, so the slot table an
        admit decides from is unchanged; ``_install`` reuses the slot like any other."""
        self._retiring.pop(name, None)
        self._store.drop(name)
        self._empty.discard(name)
        slot = self._resident.pop(name, None)
        logger.info(
            "LoRA pool: dropped %s%s", name, "" if slot is None else f" (its slot {slot} is free to reuse)",
        )

    # Admission: a slot for a request's adapter, all or nothing with the other resources

    def ask(self, rid, node_name, graph_walk) -> AdmitOutcome | None:
        """`ASKS` for a row that will need a slot, or the outcome that fails a row whose
        adapter failed to read. None on a rank that doesn't decide, and for a base row, a
        row that holds its slot or a reservation (asked again by another node the pool
        serves), and an adapter with nothing for this pool."""
        del node_name, graph_walk
        # the steady state: a set check
        if not self._decides or rid not in self._awaiting or rid in self._reserved:
            return None
        with self._lock:
            name = self._adapter_of.get(rid)
            if name is None or name in self._empty:
                return None
            error = self._read_errors.get(name)
            if error is not None and name not in self._resident and name not in self._store:
                return _load_failed({name: error}, [rid])
        return ASKS

    def reserve(self, rid, node_name, graph_walk, published) -> int | None:
        """Count ``rid``'s adapter against the free slots once its host copy is in, so its
        admit does not wait for a read on this rank. A row whose adapter failed to read and
        is in no slot is let through at once, slots or not: its admit fails it, on every
        rank alike. One whose adapter is still resident may yet run on that slot, so it
        counts like any other."""
        del node_name, graph_walk, published
        with self._lock:
            name = self._adapter_of[rid]
            if name not in self._store:
                if name not in self._read_errors:
                    # its read, started at ingest, lands. An adapter resident in a slot waits
                    # for it too: a reservation pins no slot, so a miss admitted first may evict it
                    return self._changes
                if name not in self._resident:
                    self._reserve(rid, name)
                    return None
            if self._spare_slots(name) < 0:
                return self._changes
            self._reserve(rid, name)
            return None

    def unreserve(self, rid) -> None:
        with self._lock:
            self._unreserve(rid)

    def grew_since(self, mark: int) -> bool:
        return self._changes != mark

    def _reserve(self, rid, name: str) -> None:
        """Caller holds the lock."""
        self._reserved[rid] = name
        self._reserved_count[name] = self._reserved_count.get(name, 0) + 1

    def _unreserve(self, rid, frees: bool = True) -> str | None:
        """Caller holds the lock. ``frees``: whether what the reservation counted is free
        again, so a request that didn't fit may now."""
        name = self._reserved.pop(rid, None)
        if name is not None:
            count = self._reserved_count[name] - 1
            if count:
                self._reserved_count[name] = count
            else:
                del self._reserved_count[name]
            if frees:
                self._changes += 1
        return name

    def _spare_slots(self, name: str) -> int:
        """Slots left once every held slot, every reserved adapter and ``name`` have one:
        negative when that promises more slots than exist."""
        pinned = {state.index for state in self._slots[1:] if state.refcount}
        misses = 0
        for adapter in self._reserved_count.keys() | {name}:
            slot = self._resident.get(adapter)
            if slot is None:
                misses += 1
            else:
                pinned.add(slot)
        return self.spec.max_slots - len(pinned) - misses

    # Step lifecycle

    def admit(self, step: ResourceStep, ctx: StepContext) -> AdmitOutcome:
        """Give each row whose adapter is not resident yet a slot, loading it there.

        Nothing to do once every row holds its slot, which is every step after a request's
        first, so the steady state costs one set check.

        Rows whose adapter is resident take its slot before any miss picks a victim, so a
        miss cannot evict an unheld adapter that a later row of the same step names.

        Every miss's slot is picked in that same locked section, before any wait: what
        is picked follows only from the slot table at the admit's start, which is the
        same on every rank of a lockstep instance, whatever lands while a rank waits for
        its copy or for the load agreement. The ranks then agree, in one collective,
        where each miss's copy stands, before any rank waits for one. Rows whose adapter
        failed to read on any rank fail before any slot is handed out, so a row let
        through on a failed read never takes the slot a counted row was promised.
        """
        if ctx.capture:
            return ADMIT_OK
        if ctx.graph_walk != PIECEWISE_WALK:
            # the LRU clock counts steps; a piecewise region's admit is inside its
            # enclosing step's forward, whose rows already hold their slots
            self._admits += 1
        if not self._awaiting:
            return ADMIT_OK
        misses: dict[str, list] = {}
        with self._lock:
            for seg in step.segments or ():
                rid = seg.request_id
                if rid not in self._awaiting or seg.span <= 0 or ctx.is_padding_row(rid):
                    continue
                name = self._adapter_of[rid]
                slot = ZERO_SLOT if name in self._empty else self._resident.get(name)
                if slot is None:
                    misses.setdefault(name, []).append(rid)
                else:
                    self._take(rid, slot)
            if not misses:
                return ADMIT_OK
            slots: list[int] = []
            while len(slots) < len(misses) and (slot := self._pick_slot(exclude=slots)) is not None:
                slots.append(slot)
            copies = [self._copy_of(name) for name in misses]
        # all ranks install an adapter or none does: a rank refusing alone would leave the
        # rest of its instance waiting in the forward's collectives
        states = self._agreed([copy.state for copy in copies])
        if _READING in states and _FAILED not in states and len(slots) == len(misses):
            # a rank waits for its read only for a step that installs, and agrees again
            copies = [copy.landed(name) for copy, name in zip(copies, misses, strict=True)]
            states = self._agreed([copy.state for copy in copies])
        rows = list(misses.items())
        failed = [i for i, state in enumerate(states) if state == _FAILED]
        if failed:
            return _load_failed({rows[i][0]: copies[i].error for i in failed},
                                [rid for i in failed for rid in rows[i][1]])
        if len(slots) < len(rows):
            name, rids = rows[len(slots)]
            return AdmitOutcome(
                ok=False,
                reason=AllocationFailed(
                    message=(
                        f"LoRA pool is full: all {self.spec.max_slots} slots hold "
                        f"adapters of running requests, none free for {name!r}"
                    ),
                    pages_short=1,
                    label=_LABEL,
                    request_id=rids[0],
                ),
            )
        with self._lock:
            for (name, rids), slot, copy in zip(rows, slots, copies, strict=True):
                if copy.loaded.rank == 0:
                    # nothing for this spec: the same file, digest-pinned, on every rank, so
                    # every rank leaves the slot it picked as it was
                    self._empty.add(name)
                    slot = ZERO_SLOT
                else:
                    self._install(slot, copy.loaded)
                for rid in rids:
                    if rid in self._awaiting:
                        self._take(rid, slot)
        return ADMIT_OK

    def rollback_admit(self, step: ResourceStep, ctx: StepContext) -> None:
        """Give back the slots this step's admit took. An adapter it loaded stays resident
        in its now-unheld slot, as a cache."""
        del step
        if ctx.graph_walk != PIECEWISE_WALK:
            self._unplanned()
        if ctx.capture or not self._admit_taken:
            return
        with self._lock:
            for rid in [r for r in self._admit_taken if ctx.is_real_row(r)]:
                slot, reserved = self._admit_taken.pop(rid)
                if self._row_slot.get(rid) != slot:
                    continue  # removed under us; the slot went with it
                del self._row_slot[rid]
                self._awaiting.add(rid)
                if reserved is not None:
                    # admitted already, so the next admit finds its slot still counted
                    self._reserve(rid, reserved)
                if slot:
                    self._release(slot)

    def commit(self, step: ResourceStep, ctx: StepContext) -> None:
        del step
        if ctx.graph_walk == PIECEWISE_WALK and self._enclosing is not None:
            # the region is done; the eager code after it reads the enclosing plan
            (self._current, self.active), self._enclosing = self._enclosing, None
        else:
            # nothing reads the addressing past the step's (or a region capture's)
            # forward: a delta called before the next plan refuses rather than add
            # these rows' adapters
            self._unplanned()
        if ctx.capture or not self._admit_taken:
            return
        with self._lock:
            for rid in [r for r in self._admit_taken if ctx.is_real_row(r)]:
                del self._admit_taken[rid]

    def _unplanned(self) -> None:
        """No step's addressing: a delta refuses until the next plan, eagerly in its own
        check, compiled in ``addressing`` (which it reaches with ``active`` set)."""
        self._current, self.active = None, True

    def _take(self, rid, slot: int) -> None:
        """Caller holds the lock."""
        if slot:
            self._slots[slot].refcount += 1
        self._row_slot[rid] = slot
        self._awaiting.discard(rid)
        # held now, which counts it as the reservation did: only a row on the zero slot
        # frees the slot its reservation counted
        self._admit_taken[rid] = (slot, self._unreserve(rid, frees=slot == ZERO_SLOT))

    def _copy_of(self, name: str) -> _Copy:
        """Caller holds the lock. Where this rank's host copy of ``name`` stands."""
        served = self._serving.get(name) or self._retiring.get(name)
        if served is None:
            return _Copy(error=f"{name!r} is not served")
        loaded = self._store.get(name)
        if loaded is not None:
            return _Copy(loaded=loaded)
        # the leader reserved once its copy was in (or its read failed); a follower may still
        # be reading its own, or (rarely) start the read here
        error = None if name in self._reads else self._read_errors.get(name)
        return _Copy(error=error) if error is not None else _Copy(pending=self._read_in(name))

    def _agreed(self, states: list[int]) -> list[int]:
        """The lowest of each of ``states`` across the lockstep instance (a collective every
        rank makes at the same point), or this rank's own on a single rank."""
        return states if self._agree is None else self._agree(states)

    # Host tier

    def _executor(self) -> ThreadPool:
        if self._reader is None:
            # on the process mask: with core pinning, reads stay off the step threads' cores
            self._reader = ThreadPool(max_workers=1, thread_name_prefix="lora-read")
        return self._reader

    def _hold(self, name: str) -> None:
        """Caller holds the lock. Hold ``name`` in the host tier as a request on it is
        ingested, and read it in if its copy isn't (or its last read failed).

        What the tier holds follows from the order of the ingests and removes on this
        rank (an adapter a live request names is never dropped), never from when a read
        lands. Ranks that saw them in the same order hold the same adapters, so a
        follower's read usually starts at the ingest the leader's does; a remove that
        raced an ingest can leave them different for a while (see the module docstring).

        A failed read is retried, except while a row is reserved on the adapter: a row let
        through on the failure would otherwise have its admit wait for the retry."""
        retry = name not in self._reserved_count and self._read_errors.pop(name, None) is not None
        if self._store.hold(name, keep=self._live) or retry:
            self._read_in(name)

    def _read_in(self, name: str) -> Future:
        """Caller holds the lock. Read ``name`` on the reader thread, unless that read is
        already running; returns the read in flight."""
        found = self._reads.get(name)
        if found is not None:
            return found[0]
        served = self._serving.get(name) or self._retiring.get(name)
        future = self._executor().submit(self._store.read, name, served.path, served.digest)
        self._reads[name] = (future, served)
        future.add_done_callback(lambda f: self._read_done(name, f))
        return future

    def _read_done(self, name: str, future: Future) -> None:
        with self._lock:
            entry = self._reads.get(name)
            if entry is None or entry[0] is not future:
                return
            del self._reads[name]
            if future.cancelled():  # the pool is shutting down
                return
            served = entry[1]
            exc = future.exception()
            # a request waiting at admission for this copy may go ahead now
            self._changes += 1
            if exc is not None:
                logger.error("LoRA adapter %s failed to load: %s", name, exc)
                self._read_errors[name] = describe_load_error(exc)
                return
            adapter = future.result()
            current = self._serving.get(name) or self._retiring.get(name)
            if current is None or current != served:
                return  # unloaded, or reloaded with other weights, while it was read
            self._store.put(adapter)

    def _pick_slot(self, exclude=()) -> int | None:
        """An empty slot, else the unheld one released longest ago (ties to the lowest
        index, so the choice is the same on every rank); none of ``exclude``."""
        victim = None
        for state in self._slots[1:]:
            if state.refcount or state.index in exclude:
                continue
            if state.adapter is None:
                return state.index
            if victim is None or state.last_used_step < victim.last_used_step:
                victim = state
        return None if victim is None else victim.index

    def _install(self, slot: int, adapter: LoadedAdapter) -> None:
        """Copy ``adapter`` into ``slot`` on the current stream, so it lands ahead of this
        step's forward. Dropping the host copy from the store meanwhile is safe: torch's
        pinned-memory allocator holds a block until the copies recorded on it complete."""
        state = self._slots[slot]
        evicted = state.adapter
        if evicted is not None:
            logger.info("LoRA pool: evicting %s from slot %d for %s", evicted, slot, adapter.name)
        # an unloaded adapter's slot keeps its name with no entry in `_resident`, which a
        # reload of that name may have pointed at another slot since: then this slot was
        # not where it lived, and its reservations and reads stand
        if evicted is not None and self._resident.get(evicted) == slot:
            # a row reserved on it while it was resident (which the pick cannot see: only
            # the deciding rank reserves) now misses, still counting one slot, and loads the
            # host copy it was reserved on, or fails if that copy's read failed
            del self._resident[evicted]
            # a request waiting on it whose read failed is let through now, to fail
            self._changes += 1
        for name in self._a:
            a, b = adapter.a.get(name), adapter.b.get(name)
            # an experts target stores no zero adapter
            index = slot if self.targets[name].experts == 1 else slot - 1
            slot_a, slot_b = self._a[name][:, index], self._b[name][:, index]
            if a is None:
                slot_a.zero_()
                slot_b.zero_()
                self._ranks[name][:, slot] = 0
            elif self.targets[name].experts > 1:
                # layer by layer: the slot's view is strided across layers, and copying it
                # whole would stage a contiguous temporary the size of the slot (GBs)
                for row in range(slot_a.shape[0]):
                    slot_a[row].copy_(a[row], non_blocking=True)
                    slot_b[row].copy_(b[row], non_blocking=True)
            else:
                slot_a.copy_(a, non_blocking=True)
                slot_b.copy_(b, non_blocking=True)
            if a is not None:
                # 0 at a layer whose A or B is all zero, which adds nothing (the store's read)
                self._ranks[name][:, slot].copy_(adapter.layer_ranks[name], non_blocking=True)
        self.scalings[slot] = adapter.scaling
        state.adapter = adapter.name
        self._resident[adapter.name] = slot

    def _release(self, slot: int) -> None:
        state = self._slots[slot]
        state.refcount -= 1
        assert state.refcount >= 0, f"LoRA slot {slot} released more often than taken"
        if state.refcount == 0:
            state.last_used_step = self._admits
            self._changes += 1

    # Addressing

    def runs_adapters(self, rids) -> bool:
        """Whether any of ``rids`` names an adapter with something for this pool: set at
        ingest and from the adapters' files, so the same on every rank of a lockstep
        instance."""
        if not self._live:
            return False
        get, empty = self._adapter_of.get, self._empty
        return any((name := get(rid)) is not None and name not in empty for rid in rids)

    def lean_for(self, rids) -> bool:
        """A step runs base-only when none of its rows names an adapter with something
        for this pool (``runs_adapters``)."""
        return not self.runs_adapters(rids)

    def _adds_deltas(self, segments, ctx: StepContext) -> bool:
        """Whether this step's deltas run: unless the step runs this pool lean
        (``StepContext.lean``), a capture recording none and an eager step skipping them."""
        if self.resource_key not in ctx.lean:
            return True
        if not ctx.capture and self.runs_adapters(seg.request_id for seg in segments):
            # its rows would lose their deltas silently
            raise RuntimeError(
                f"LoRA resource {self.spec.resource_key!r}: a base-only step "
                f"({ctx.slot_lease.bucket if ctx.slot_lease is not None else 'eager'}) has rows that name an adapter"
            )
        return False

    def plan(self, step: ResourceStep, ctx: StepContext) -> LoraAddressing | None:
        self._plan_thread = threading.get_ident()
        if ctx.graph_walk == PIECEWISE_WALK and not ctx.capture and self._current is not None:
            # before the memoized return below, which a region's repeat plan takes too
            self._enclosing = (self._current, self.active)
        segments = step.segments or ()
        self.active = self._adds_deltas(segments, ctx)
        if not self.active:
            # no delta reads an addressing, so none is staged
            self._current = {}
            return None
        rows = len(segments)
        if ctx.capture:
            slots = np.zeros(rows, dtype=np.int32)
        else:
            get = self._row_slot.get
            slots = np.fromiter(
                (get(seg.request_id, ZERO_SLOT) for seg in segments), dtype=np.int32, count=rows,
            )
            if ctx.padded_request_ids is not ctx.request_ids:
                padding = np.fromiter(
                    (ctx.is_padding_row(seg.request_id) for seg in segments), dtype=bool, count=rows,
                )
                slots[padding] = ZERO_SLOT
        spans = np.fromiter((seg.span for seg in segments), dtype=np.int32, count=rows)
        np.maximum(spans, 0, out=spans)
        tokens = int(spans.sum())
        num_slots = self.spec.num_slots

        buf = self._buffers(ctx, rows, tokens)
        planned = (slots.tobytes(), spans.tobytes())
        if buf.planned is not None and buf.planned[0] == planned:
            # the buffer already holds this addressing (a steady decode batch): only this
            # pool writes it, as `H2DMirror` assumes, so nothing is rebuilt or copied
            self._current = buf.planned[1]
            return self._current[1]
        layout = buf.layout or _Layout.of(rows, tokens, num_slots, self._groupings)
        host = np.zeros(layout.size, dtype=np.int32)
        data = buf.data[:layout.size]
        current = {}
        for grouping, sec in zip(self._groupings, layout.sections, strict=True):
            counts = self._grouped_spans(spans, grouping)
            count = int(counts.sum())
            token_slots = np.repeat(slots, counts)
            host[sec.token_slot:sec.token_slot + count] = token_slots
            host[sec.order:sec.order + count] = np.argsort(token_slots, kind="stable")
            np.cumsum(
                np.bincount(token_slots, minlength=num_slots),
                out=host[sec.slot + 1:sec.slot + num_slots + 1],
            )
            current[grouping] = LoraAddressing(
                token_order=data[sec.order:sec.order + count],
                slot_indptr=data[sec.slot:sec.slot + num_slots + 1],
                token_slot=data[sec.token_slot:sec.token_slot + count],
            )
        self._stager.copy_(data, host, mirror=buf.mirror)
        buf.planned = (planned, current)
        self._current = current
        return current[1]

    @staticmethod
    def _grouped_spans(spans: np.ndarray, grouping: int) -> np.ndarray:
        """Each segment's rows under ``grouping``: its tokens, one, or its folds."""
        if grouping == 1:
            return spans
        if grouping == 0:
            return np.ones_like(spans)
        if (spans % grouping).any():
            raise ValueError(
                f"LoRA segments of {spans.tolist()} tokens do not fold into rows of {grouping}"
            )
        return spans // grouping

    def _buffers(self, ctx: StepContext, rows: int, tokens: int) -> _Buffers:
        """The buffer this step fills: under a capture lease, its slot key's, laid out once
        for the bucket, so a replay reads the addresses its capture recorded; otherwise the
        one eager buffer, grown as needed."""
        lease = ctx.slot_lease
        if lease is None or lease.bucket is None:
            need = _Layout.of(rows, tokens, self.spec.num_slots, self._groupings).size
            buf = self._eager
            if buf is None or buf.data.numel() < need:
                buf = self._eager = _Buffers(_next_pow2(need), self._device)
            return buf
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=_LABEL)
        buf = self._cg.get(key)
        if buf is None:
            # built by the bucket's capture, whose step is exactly the bucket's shape
            layout = _Layout.of(
                max(lease.bucket.bs, rows), max(lease.bucket.num_tokens, tokens),
                self.spec.num_slots, self._groupings,
            )
            buf = self._cg[key] = _Buffers(layout.size, self._device, layout)
        assert buf.layout.rows >= rows and buf.layout.tokens >= tokens, (
            f"LoRA addressing for {key} holds {buf.layout.rows} rows / {buf.layout.tokens} "
            f"tokens but this step planned {rows} / {tokens}"
        )
        return buf

    @property
    def force_double_buffer(self):
        # each plan stages its addressing into a buffer a replay reads
        return True

    def resident_refusal(self) -> str | None:
        # never holds a node back: its addressing comes from the step's segments and
        # this pool's own slots, not from a plan a resident step skips, so a resident
        # step plans it on the host as any other (memoized for a steady batch)
        return None

    # Engine lifecycle

    def check_deltas_ran(self, node: str | None = None) -> None:
        """Raise ``RuntimeError`` if any bound delta never ran during warmup captures.

        Catches parents that read a bound child's ``.weight`` directly (e.g.
        ``F.linear(x, self.proj.weight)`` or a fused GEMM) instead of calling its
        forward, which would otherwise drop its adapter silently.
        """
        missed: dict[str, list[int]] = {}
        totals: dict[str, int] = {}
        for (target, layer_idx), delta in self._layer_deltas.items():
            totals[target] = totals.get(target, 0) + 1
            if not delta.ran:
                missed.setdefault(target, []).append(layer_idx)
        if not missed:
            return
        details: list[str] = []
        for target in sorted(missed):
            layers = sorted(missed[target])
            total = totals[target]
            first_path = self._bound_paths.get((target, layers[0]))
            if total == 1:
                if first_path is not None and first_path != target:
                    details.append(f"{target!r} ({first_path})")
                elif first_path is not None:
                    details.append(repr(target))
                else:
                    details.append(f"{target!r} (layer {layers[0]})")
            elif first_path is not None:
                details.append(f"{target!r} ({first_path}, {len(layers)} of {total} layers)")
            else:
                details.append(f"{target!r} ({len(layers)} of {total} layers: {layers})")
        where = f" on {node!r}" if node else ""
        raise RuntimeError(
            f"LoRA resource {self.spec.resource_key!r}{where}: bound targets never ran during "
            f"warmup captures: {', '.join(details)}. A parent module that reads a child's "
            "`.weight` directly (e.g. `F.linear(x, child.weight)` or a fused GEMM) bypasses "
            "the bound delta silently; declare bypassed children in `lora_unservable` on their "
            "parent class, or exclude modules called outside the step in `LoraRoot.exclude`"
        )

    def post_capture_validate(self, node: str, fully_captured: bool) -> None:
        if not fully_captured or self.spec.nodes != frozenset({node}):
            return
        self.check_deltas_ran(node)

    def cleanup(self):
        if self._reader is not None:
            self._reader.shutdown(wait=False, cancel_futures=True)
        self._a.clear()
        self._b.clear()
        self._ranks.clear()
        self._cg.clear()
        self._layer_deltas.clear()
        self._bound_paths.clear()
        self._eager = None
        self._current = self._enclosing = None


def _load_failed(errors: dict[str, str | None], rids) -> AdmitOutcome:
    """Fails ``rids``: each adapter in ``errors`` failed to load, here with that error or on
    another rank."""
    return AdmitOutcome(
        ok=False,
        reason=AdmitRuntimeError(
            message="; ".join(
                f"LoRA adapter {name!r} failed to load: "
                f"{error or 'it failed to load on another rank of its instance'}"
                for name, error in errors.items()
            ),
            request_ids=frozenset(rids),
        ),
    )


def _next_pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()
