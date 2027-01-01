

import functools
import logging
import math
import os
import threading
import time
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from itertools import repeat
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, Mapping, NamedTuple, Protocol, Sequence

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo, merge_publish_info
from mstar.distributed.communication import JointGroups, WorkerParallelGroups
from mstar.engine import with_recompile_limit
from mstar.engine.accelerator_graph_config import apply_region_ladders
from mstar.engine.accelerator_graph_runner import (
    AcceleratorGraphRunner,
    CapturePlan,
    PiecewiseAcceleratorGraphRunner,
    autocast_scope,
    fail_if_graphs_required,
    fail_if_required_regions_dropped,
    plan_captures,
)
from mstar.engine.chunking import ChunkingManagement, ChunkRange
from mstar.engine.fp32_precision import Fp32Precision, cudnn_benchmark, fp32_precision_scope, node_fp32_precision
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import (
    AdmitFailedReason,
    AllocationFailed,
    BucketKey,
    FullAdmitOutcome,
    NodeResourceSpec,
    PublishedInfo,
    Rebuild,
    Residency,
    Resource,
    ResourceReqConfig,
    SlotLease,
    StepContext,
    StepRunner,
    SubmoduleStep,
)
from mstar.engine.resources.base import (
    CachedLease,
    EngineResourceInfo,
    KeyedWalks,
    StepAllowance,
    build_resource,
    head_shards,
)
from mstar.engine.resources.context_parallel import position_pools
from mstar.engine.resources.kv.config import instance_size, opening_prefix_caches, unrestorable
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.resident import ResidentPlanner, build_planner
from mstar.engine.resources.sequence_shard import SeqShardSpec, sequence_parallel_refusals
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import (
    ADMIT_OK,
    FULL_ADMIT_NOT_READY,
    FULL_ADMIT_REBUILD,
    AdmitOutcome,
    PerReqSetting,
    StepHandle,
    lean_subsets,
)
from mstar.engine.state.adapters import StateSetup, node_handles
from mstar.engine.state.analysis import host_field_holders, split_read_problems
from mstar.engine.state.calls import SamplerHandle
from mstar.engine.state.contract import Array, SampleStep
from mstar.engine.state.state_op import bind_state_ops
from mstar.engine.verify_cut import SpecCounts, VerifyCut
from mstar.graph.runtime.base import GraphRuntime
from mstar.model.base import keyed_labels
from mstar.model.submodule_base import (
    EMPTY_INPUT_METADATA,
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    BatchedStopCheck,
    HostRows,
    InputMetadata,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    NodeInputs,
    NodeSubmodule,
    StepOrder,
    StopCheck,
    StopPolicy,
    engine_step,
)
from mstar.platforms.compile import keep_split_scans_in_their_workspace, with_inductor_overrides
from mstar.profile.worker import ExecTimings
from mstar.utils import knobs
from mstar.utils.client_errors import client_error_text
from mstar.utils.device import DeviceCapability
from mstar.utils.ipc_format import BootMemory, MoveKind, OffloadDelta, ScheduleTPNode
from mstar.utils.profiler import (
    PhaseLaps,
    mark,
    nvtx_enabled,
    phase_end,
    phase_start,
    range_pop,
    range_push,
)

if TYPE_CHECKING:
    from mstar.engine.resources.admission import Refusal
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.model.base import Model
    from mstar.model.components.moe_parallel import MoeParallelConfig

logger = logging.getLogger(__name__)

# the lean set of a step that runs every resource plain
_NOT_LEAN: frozenset[str] = frozenset()

# Block the GPU thread on its step's outputs before returning (1-step launch
# bound vs the worker's default 2-step). Off by default: it kills the
# GPU(N+1)/postprocess(N) overlap. Enable only where 2 steps overflow the CUDA
# launch queue and block a launch (machine/driver dependent).
_ENGINE_STEP_SYNC = os.environ.get("MSTAR_ENGINE_STEP_SYNC", "0") == "1"

# Publish resource state lazily: finalize_batch records a cheap snapshot per
# request and the worker finishes it only for the requests whose frame or
# completion carries it. Eager (0) builds the full publication for every
# request on every step; in a decode loop nothing reads it until the loop
# stops, and it was a quarter of the gpu thread's host time at batch 32.
_LAZY_PUBLISH = os.environ.get("MSTAR_LAZY_PUBLISH", "1") == "1"


class RankRebuilds(Protocol):
    """What a follower's resident delta asks of this rank's rebuilds (`mstar.worker.rebuild.Rebuilds`)."""

    def kept(self, rid: int, node: str) -> object | None: ...

    def rebuilding(self, rid: int, node: str) -> bool: ...

    def refuse(self, rid: int, node: str) -> Collection[str]: ...


@contextmanager
def _search_cap(submodule_mgmt, fraction: float | None, device) -> Iterator[None]:
    """Hold the caching allocator to ``gpu_memory_fraction`` while a node that
    asks for cuDNN's algorithm search (``capture_cudnn_benchmark``) is sized.
    The search tries workspaces as large as the device has free, and the
    allocator keeps them until sizing's ``empty_cache``, past the share a
    co-located worker plans around. A try past the cap fails and cuDNN
    skips that algorithm. Any other allocation past it fails too, so the
    boot fails when the node's eager step does not fit in the share."""
    if fraction is None or not submodule_mgmt.submodule.capture_cudnn_benchmark:
        yield
        return
    previous = torch.cuda.get_per_process_memory_fraction(device)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, device)


@contextmanager
def _outside_steps(submodule_mgmt) -> Iterator[None]:
    """A node's forwards run outside any step (compile warm-ups), with its lean-capable
    resources as in a step that runs them lean (``Resource.outside_step``)."""
    with ExitStack() as stack:
        for key in submodule_mgmt.lean_keys:
            stack.enter_context(submodule_mgmt.resources[key].outside_step())
        yield


def _common_dtype(dtypes: Iterable[torch.dtype | None]) -> torch.dtype | None:
    """The one dtype a resource's nodes compute in (``NodePrecision.compute_dtype``),
    or None if they differ or one has none."""
    distinct = set(dtypes)
    return distinct.pop() if len(distinct) == 1 else None


def checkpoint_identity(path: str | Path) -> bytes:
    """Name the weights a cached page was produced under, without reading them.

    A checkpoint with no safetensors index falls back to its shard names and
    sizes, which catches a replaced shard but not one edited in place at the
    same length.
    """
    root = Path(path)
    index = root / "model.safetensors.index.json"
    parts: list[object] = []
    if index.is_file():
        parts.append(index.read_bytes())
    else:
        for shard in sorted(root.glob("*.safetensors")):
            parts += [shard.name, shard.stat().st_size]
    config = root / "config.json"
    if config.is_file():
        parts.append(config.read_bytes())
    return fingerprint(*parts)


class PagedKVCache(NamedTuple):
    key: str
    # the nodes on this engine that use it
    nodes: frozenset[str]
    cache: "KVManager"


class _MeasuredRow(NamedTuple):
    """What a prefix probe reads of a row before its inputs are prepared."""
    input_seq_len: int
    custom_pos_ids: None = None


class SlotRotation:
    """Which double-buffer slot the next step takes. Leased from the plan thread
    and the GPU thread both, hence the lock."""

    __slots__ = ("next_slot", "num_slots", "_lock")

    def __init__(self) -> None:
        self.next_slot = 0
        self.num_slots = 1
        self._lock = threading.Lock()

    def lease(self) -> int:
        with self._lock:
            slot = self.next_slot
            self.next_slot = (self.next_slot + 1) % self.num_slots
            return slot


def after_forward_of(submodule: NodeSubmodule) -> Callable | None:
    """``submodule``'s `NodeSubmodule.after_forward`, None where it keeps the base's, which does nothing."""
    return None if type(submodule).after_forward is NodeSubmodule.after_forward else submodule.after_forward


@dataclass
class SubmoduleManagement:
    submodule: NodeSubmodule
    forward: Callable
    forward_batched: Callable
    joint_comm_group: JointGroups
    resources: dict[str, Resource]
    # param dtype, fp32 modules and autocast; resolved once at load
    precision: NodePrecision = field(default_factory=lambda: NodePrecision(None))
    accelerator_graph_runner: AcceleratorGraphRunner | None = None
    # the runner capture ran with, graphs or none: a bucket it didn't capture
    # runs eager, and the floor covers eager steps only up to its largest
    capture_runner: AcceleratorGraphRunner | None = None
    # the submodule's declared float32 settings; None keeps the process default
    fp32_precision: Fp32Precision | None = None
    # the submodule's `after_forward`, None where it keeps the base's, which does nothing
    after_forward: Callable | None = None
    # see `EngineResourceInfo.head_shards`
    head_shards: int = field(kw_only=True)
    # the node's request slots and device tables, where it runs on them
    resident: ResidentPlanner | None = None
    # a deployment asks a walk of this node to repeat (`Engine.enable_repeats`):
    # only then does a step take the repeat path; every other node replays its
    # captured graph and nothing more
    may_repeat: bool = False
    # the serving config's prefill_token_buckets for the node: capture walk -> ladder,
    # and piecewise region label -> ladder
    token_ladders: Mapping[str, Any] = field(default_factory=dict)
    region_ladders: Mapping[str, list[int]] = field(default_factory=dict)

    # Rotated globally, not per runner: slot-keyed buffers are shared across
    # buckets and regions, so per-runner counters let consecutive steps collide
    # on a slot. Nodes that share a resource share this too (see
    # `share_slot_rotations`), for the same reason.
    _slots: SlotRotation = field(init=False, repr=False)
    _forced_double_buffer: bool = field(init=False, default=False)

    # label -> PiecewiseCudaGraphRunner for inner-loop capture; spread into
    # ModelInputsFromEngine so the submodule's forward can look them up
    piecewise_runners: dict[str, PiecewiseAcceleratorGraphRunner] = field(
        default_factory=dict
    )
    # the keys of the node's resources that can run lean (`Resource.lean_capture`),
    # in declaration order
    lean_keys: tuple[str, ...] = field(init=False, default=())
    # Only resources with a per-step replay restriction need a call on the lease path.
    replay_checks: tuple[Resource, ...] = field(init=False, repr=False)
    # a lean set -> the twins a step of it tries (`lean_candidates`)
    _lean_candidates: dict[frozenset[str], tuple[frozenset[str], ...]] = field(
        init=False, default_factory=dict, repr=False,
    )

    def __post_init__(self):
        self.lean_keys = tuple(key for key, res in self.resources.items() if res.lean_capture)
        self.replay_checks = tuple(
            res for res in self.resources.values()
            if getattr(type(res), "can_replay_step", Resource.can_replay_step) is not Resource.can_replay_step
        )
        self._slots = SlotRotation()
        # Two hazards want a second slot, both of them the host running ahead of
        # the GPU: pre-plan needs plan(N+1) to write buffers replay(N) isn't
        # reading, and ``force_double_buffer`` is the same for a resource
        # staging into a reused host buffer. The latter is not pre-plan
        # specific — the main runner has it too (see `Resource`).
        # TODO: submodule-wide, so a capture touching neither kind still pays
        # double the buffers. Each runner could size its own count from the
        # resources its captures touch, as PiecewiseCudaGraphRunner does.
        preplan_enabled = knobs.pre_plan_enabled()
        self._forced_double_buffer = any(
            res.force_double_buffer for res in self.resources.values()
        )
        double_buffered = self._forced_double_buffer or (
            preplan_enabled
            and any(res.supports_preplan for res in self.resources.values())
        )
        if not double_buffered:
            return
        self._slots.num_slots = int(os.environ.get("MSTAR_NUM_SLOTS", "2"))
        if self._slots.num_slots < 2:
            # MSTAR_NUM_SLOTS=1 is the knob for turning double-buffering off,
            # but neither hazard has a single-buffered form: one slot puts the
            # next step's staging on top of a DMA that may not have retired.
            # Turn pre-planning off (`knobs: {pre_plan: false}`, or
            # MSTAR_PRE_PLAN_SPEC=0) to drop to a single slot.
            logger.warning(
                "MSTAR_NUM_SLOTS=%d, but a resource on this node needs "
                "double-buffering; using 2 slots.", self._slots.num_slots,
            )
            self._slots.num_slots = 2

    @property
    def num_slots(self) -> int:
        return self._slots.num_slots

    @property
    def needs_slot_fence(self) -> bool:
        """Whether reusing a slot has to wait out the GPU work that last held
        it — true exactly when a resource stages into a reused host buffer."""
        return self._forced_double_buffer

    @property
    def next_slot(self) -> int:
        """The slot the next lease hands out. Read unlocked: an int read is
        atomic under the GIL, and the only other leaser is the plan thread,
        which is gated on the previous batch's ``commit_done``."""
        return self._slots.next_slot

    def lease_slot(self) -> int:
        return self._slots.lease()

    def lean_of(self, rids) -> frozenset[str]:
        """The keys of the node's resources that every one of ``rids`` lets run lean
        (``Resource.lean_for``); empty at once for a node with none."""
        keys = self.lean_keys
        if not keys:
            return _NOT_LEAN
        resources = self.resources
        return frozenset(key for key in keys if resources[key].lean_for(rids))

    def lean_candidates(self, lean: frozenset[str]) -> tuple[frozenset[str], ...]:
        """The lean twins a step that leaves ``lean`` lean may replay, in the order
        it tries them: ``lean`` itself, then its subsets by decreasing size, ties in
        declaration order. The plain bucket comes after all of them."""
        candidates = self._lean_candidates.get(lean)
        if candidates is None:
            candidates = self._lean_candidates[lean] = lean_subsets(
                [key for key in self.lean_keys if key in lean]
            )
        return candidates

    def set_piecewise_slot(self, slot: int) -> None:
        """Point the region runners at this batch's slot, on the GPU thread just
        before its forward. Set here rather than at lease time: leasing runs
        ahead of the forward (pre-plan reserves N+1's slot while N is in flight),
        so a lease-time write would race the replay reading ``_current_slot``."""
        for runner in self.piecewise_runners.values():
            runner.set_slot(slot)


def share_slot_rotations(submodules: Iterable[SubmoduleManagement]) -> None:
    """Give nodes that share a resource one slot rotation.

    Resources key buffers by slot (`WriteAddressing.captured_state`, FlashInfer's
    wrappers), and pre-plan writes the next step's slot while the current
    step's graph reads its own. Two nodes rotating apart can land on one slot,
    and the pre-plan then overwrites what the running graph is reading.
    """
    nodes = list(submodules)
    by_resource: dict[int, SlotRotation] = {}
    for mgmt in nodes:
        for resource in mgmt.resources.values():
            kept = by_resource.setdefault(id(resource), mgmt._slots)
            if kept is mgmt._slots:
                continue
            kept.num_slots = max(kept.num_slots, mgmt._slots.num_slots)
            merged = mgmt._slots
            for node in nodes:
                if node._slots is merged:
                    node._slots = kept
            for key, rotation in by_resource.items():
                if rotation is merged:
                    by_resource[key] = kept


@dataclass
class ForwardPassInfoWrapper:
    """
    Stop-gap solution: the dynamic loop iters in CurrentForwardPassInfo may
    be used in two places at once: in ``StepExecutor.postprocess`` (for batch N), and
    in the forward pass for batch N+1, which require different iterations.
    The InputMetadata is built per executing batch, so its value is guaranteed
    to be up-to-date.

    TODO: the long-term solution is to maybe move the dynamic loop iters off
    of CurrentForwardPassInfo entirely.
    """
    info: CurrentForwardPassInfo
    metadata: InputMetadata

    # The attributes every per-row step reads (prepare_inputs, the stop
    # check) resolve without the ``__getattr__`` fallback, which costs a
    # failed lookup plus a Python call per read.
    @property
    def dynamic_loop_iter_counts(self):
        return self.metadata.dynamic_loop_iter_counts

    @property
    def resource_configs(self):
        return self.info.resource_configs

    @property
    def max_tokens(self):
        return self.info.max_tokens

    @property
    def graph_walk(self):
        return self.info.graph_walk

    @property
    def step_metadata(self):
        return self.info.step_metadata

    def __getattr__(self, name):
        if name == "dynamic_loop_iter_counts":
            return self.metadata.dynamic_loop_iter_counts
        return getattr(self.info, name)


@dataclass
class ExecutingBatch:
    node_name: str

    # Keyed by the worker's integer rid handle. CUDA-graph capture pads with
    # its own rows, which carry negative handles from the same space (see
    # cuda_graph_runner.dummy_rid_handle), so a padded batch is still int-keyed
    # throughout.
    per_request_info: Mapping[int, CurrentForwardPassInfo]
    step_context: StepContext

    running_batched: bool = False

    # Enables double-buffering for resources with non-blocking H2D
    slot: int | None = None

    # Selects among a walk's capture buckets; matches SubmoduleStep.cg_key_info
    cg_key_info: Any | None = None

    # Populated on preplan
    preplan_event: Any | None = None
    # The rids the staged plan was built over. The plan is theirs exactly —
    # order included — so it is stale the moment this stops matching
    # ``request_ids`` (a request dropped while threading outputs or preparing).
    preplanned_rids: tuple[int, ...] | None = None

    # Declared once for the batch (pre-plan declares it first when it runs)
    # and driven from here on
    step: SubmoduleStep | None = None
    # the step the batch committed last: a batch run row by row commits once per row
    committed: SubmoduleStep | None = None

    # {request_id: {input_name: [tensor]}}, what prepare_inputs reads
    per_request_input_tensors: Mapping[str, NameToTensorList] = field(
        default_factory=dict
    )
    # rids for which this step ends every finite stream into the node; the
    # consumer flushes what it held back
    final_stream_rids: set[int] = field(default_factory=set)
    # rid -> this step's InputMetadata; rids without any are absent
    per_request_input_metadata: Mapping[str, InputMetadata] = field(default_factory=dict)

    # rids for which this step ends every finite stream into the partition, or
    # whose stop check returned END_PARTITION; this step reports the partition done
    partition_done_rids: set[int] = field(default_factory=set)

    # rid -> the part of a chunked row's input this step runs
    chunk_ranges: Mapping[int, ChunkRange] = field(default_factory=dict)
    # rows whose whole input this step prepared (`_prepare_chunk`), on their
    # first chunk: a refused admit drops it, so the retry checks it again
    first_chunk_rids: set[int] = field(default_factory=set)

    # Populated on batch preparation
    inputs: list[NodeInputs] | None = None
    # the rows ``inputs`` holds, in order, as prepared; ``seq_len_of`` maps
    # them to their tokens on first use
    prepared_rids: tuple[int, ...] = ()
    _seq_lens: dict[int, int] | None = field(default=None, repr=False)
    # the one object every row shares, when the step was prepared with the
    # submodule's ``uniform_row_inputs``
    uniform_inputs: NodeInputs | None = None
    # rids the submodule declined this step — e.g. a speculatively scheduled
    # flow step for a request already past its own max iters. One that takes
    # its stream's final chunk still completes its node (see ``drop_rids``).
    skipped_rids: set[int] = field(default_factory=set)
    # rids whose whole walk this node's resources already hold. They run no
    # forward, but their node still completes so the request reaches its next walk.
    cached_rids: set[str] = field(default_factory=set)
    # rids whose sampled token the model throws away (`SampleStep.kept_rows`):
    # each part of a prompt samples one, and only the last part's counts
    discarded_rids: set[int] = field(default_factory=set)
    # rid -> error, for per-rid stages that raised. The rid leaves the batch;
    # the rest of it runs.
    failed_requests: dict[int, str] = field(default_factory=dict)
    # rid -> outputs the stop check found are not data this step
    # (``StopCheck.withheld``); the worker does not route them
    withheld_outputs: dict[int, tuple[str, ...]] = field(default_factory=dict)
    # A lockstep step whose rows' input reads every rank checks before
    # preparing it: the leader's rows in its order (see
    # ``Lockstep.drop_rows_whose_read_failed``); None for no check
    read_check_rids: tuple[int, ...] | None = None

    admit_error: AdmitFailedReason | None = None
    # events the step waits on, recorded once its inputs copied to the device have landed
    input_ready: tuple[torch.Event, ...] = ()
    # the resource that ran out, so an eviction can be scoped to it
    failed_resource: str | None = None

    # Every output signal of this step stays on the device (the node's
    # ``device_loopback_signals``) or rides the step's inline column
    # (``GpuStepBody.all_on_device``): collect builds no per-request output
    # dicts and the per-request ``postprocess`` is skipped; the stop check,
    # the inline emit and the speculation splice read the rows instead.
    rows_only: bool = False

    # A mixed step's rows whose own walk keeps every output signal on the
    # device: such a row loops back as it would in a step of its walk alone,
    # while the step's other rows route tensors.
    loopback_rids: frozenset = frozenset()

    # This step's outputs, published as soon as the forward has been
    # submitted — the tensors exist then, even though their values land later.
    outputs: BatchedModelOutput = field(default_factory=BatchedModelOutput)

    # Durable resource state produced by this worker in this batch. This is
    # deliberately narrower than per_request_info's inherited aggregate.
    resource_publish_info: dict[str, dict[str, PublishedInfo]] = field(
        default_factory=dict
    )
    # What finalize_batch snapshotted instead of publishing (MSTAR_LAZY_PUBLISH);
    # ``Engine.materialize_publish`` turns entries into resource_publish_info.
    publish_snapshots: dict[str, dict[str, Any]] | None = None

    # The next step reads N's outputs, and plans against N's committed state.
    # Two separate dependencies, so two events: whoever prepares N+1 can start
    # threading N's outputs while N is still committing.
    outputs_ready: threading.Event = field(default_factory=threading.Event)
    commit_done: threading.Event = field(default_factory=threading.Event)

    # Recorded on the default stream once this step's GPU work is submitted;
    # what a reader of the output values has to wait on.
    completion_event: Any | None = None

    # Set by exec right before the forward's CUDA launch (where torch drops the
    # GIL). A worker that submitted this batch to the GPU thread and then wants
    # to do its own Python work waits on this first, so its GIL grab doesn't
    # stall the GPU thread's path to graph.replay(). None => nobody is waiting.
    launch_started_event: threading.Event | None = None

    # Per-step wall-clock, for the worker's profiler
    exec_timings: ExecTimings = field(default_factory=ExecTimings)

    def __post_init__(self):
        if self.chunk_ranges:
            # a chunked row's metadata says where its chunk starts and whether it ends the input, which the
            # submodule's `cg_key_info` reads before the step cuts the chunk
            metadata = dict(self.per_request_input_metadata)
            for rid, chunk in self.chunk_ranges.items():
                metadata[rid] = metadata.get(rid, EMPTY_INPUT_METADATA)._replace(
                    chunk_start=chunk.start, is_final_chunk=chunk.is_final,
                )
            self.per_request_input_metadata = metadata
        # Sparse metadata: only rids with stream chunks, loop counters or chunks
        # get an entry, so default like the .get() at prepare_inputs does. Built
        # with C-level maps: this runs for every step, on every row.
        rids = self.per_request_info.keys()
        self.per_request_info_wrapped = dict(zip(rids, map(
            ForwardPassInfoWrapper, self.per_request_info.values(),
            map(self.per_request_input_metadata.get, rids, repeat(EMPTY_INPUT_METADATA)),
        ), strict=True))

    @property
    def request_ids(self):
        return self.step_context.request_ids

    @request_ids.setter
    def request_ids(self, rids):
        if tuple(rids) != tuple(self.step_context.request_ids):
            # any padded list was built over the old set, so it now names rids
            # this step no longer runs; exec rebuilds it under a lease, and
            # until then `padded_request_ids` falls back to these
            self.step_context.set_padded_rids(None)
        self.step_context.request_ids = rids

    @property
    def graph_walk(self) -> str:
        return self.step_context.graph_walk

    @property
    def no_forward_rids(self) -> set:
        """Rows that ran no forward but still complete their node: the ones
        the cache served, and the ones that declined their stream's final chunk."""
        return self.cached_rids | (self.final_stream_rids - set(self.request_ids))

    def register_prepare_batch(self, inputs: list[NodeInputs], uniform: NodeInputs | None = None):
        self.inputs = inputs
        self._seq_lens = None
        self.uniform_inputs = uniform

    def seq_len_of(self, rid: int) -> int:
        """The tokens ``rid`` runs this step; -1 before it is prepared."""
        if self._seq_lens is None:
            if self.inputs is None:
                return -1
            self._seq_lens = {
                r: inp.input_seq_len
                for r, inp in zip(self.prepared_rids, self.inputs, strict=True)
            }
        return self._seq_lens.get(rid, -1)

    def release_waiters(self):
        """Let anything waiting on this step proceed.

        Called on every exit from ``exec``, so a step that raised before
        publishing outputs or committing doesn't strand the thread preparing
        the next one.
        """
        self.outputs_ready.set()
        self.commit_done.set()

    def register_failure(self, rid: int, error: Exception, walk: str | None = None):
        self.failed_requests[rid], _ = client_error_text(
            error,
            f"request {rid} failed (node={self.node_name}, walk={walk or self.graph_walk})",
            log=logger,
        )

    def drop_rids(self, rids: set[int]):
        """Take rids out of the step, leaving the rest of the batch intact."""
        if not rids:
            return
        self.request_ids = [rid for rid in self.request_ids if rid not in rids]
        # A row that failed must not end its streams on this step: the worker
        # would stop its loop and finalize a row it no longer has. A declined
        # row still does: it completes its node without a forward, so a
        # consumer needs no dummy step to end on an empty final chunk. A row
        # the cache served does not: its walk completes without one (its chunk
        # Loop's stride, ``complete_cached_walk``).
        ended = rids - (self.skipped_rids - self.cached_rids)
        self.final_stream_rids.difference_update(ended)
        self.partition_done_rids.difference_update(ended)
        self.per_request_info = {
            rid: info for rid, info in self.per_request_info.items()
            if rid not in rids
        }
        self.per_request_info_wrapped = {
            rid: info for rid, info in self.per_request_info_wrapped.items()
            if rid not in rids
        }

    def register_admit_error(
        self, reason: AdmitFailedReason, failed_resource: str | None = None,
    ):
        self.admit_error = reason
        self.failed_resource = failed_resource

    def set_slot(self, slot: int):
        self.slot = slot
        if self.step_context is not None:
            self.step_context.slot = slot

    def lease_slot(self, slot_lease: SlotLease):
        self.step_context.slot_lease = slot_lease
        if self.slot is None:
            self.set_slot(slot_lease.slot)


class Engine:
    # node -> its precision policy, every placed node; set by load_model, read
    # into each prefix-cache root
    _node_precisions: Mapping[str, NodePrecision] = MappingProxyType({})
    # an engine a test builds by hand cuts no verify step and counts no acceptance
    _verify_cuts: Mapping[str, VerifyCut] = MappingProxyType({})
    _spec_counts: Mapping[str, SpecCounts] = MappingProxyType({})

    @property
    def device_capability(self) -> DeviceCapability:
        capability = getattr(self, "_device_capability", None)
        if capability is None:
            capability = self._device_capability = DeviceCapability.of(self._device or "cpu")
        return capability

    def __init__(
        self, graph_runtime: GraphRuntime,
        enable_nvtx: bool = False,
        enable_profile: bool=False,
        gpu_memory_fraction: float | None = None,
        device_capability: DeviceCapability | None = None,
        side_stream_nodes: Collection[str] = (),
        state_setup: StateSetup | None = None,
        max_concurrent_requests: int | None = None,
    ):
        assert gpu_memory_fraction is None or 0 < gpu_memory_fraction <= 1, (
            f"gpu_memory_fraction is a fraction of the device, got {gpu_memory_fraction}"
        )
        # before the first forward, which is when every engine- and model-owned torch.compile compiles and tunes
        keep_split_scans_in_their_workspace()
        self._device = None
        self._device_capability = device_capability
        # nodes whose steps run beside the worker's chain (``EngineManager.build``)
        self._side_stream_nodes = frozenset(side_stream_nodes)
        # the deployment's bindings and its host fields, which the handles of every node share
        self._state_setup = state_setup or StateSetup()
        # the share of the device this worker's allocations may hold once
        # capture is done, None for whatever is free
        self._gpu_memory_fraction = gpu_memory_fraction
        # the most requests the conductor runs at once, None for no limit
        self._max_concurrent_requests = max_concurrent_requests
        # bytes the largest step takes, None until boot has measured it, and for good without ``gpu_memory_fraction``
        self._largest_step: int | None = None
        # node -> `chunk_alignment`, filled on first ask
        self._chunk_alignment: dict[str, int] = {}
        self._resources: dict[str, Resource] = {}
        # resource key -> the nodes on this engine that use it
        self._resource_nodes: dict[str, frozenset[str]] = {}
        # (node, combined walk) -> the walks whose rows a step of it runs last
        self._split_prompt_walks: dict[tuple[str, str], frozenset[str]] = {}
        self._submodules: dict[str, SubmoduleManagement] = {}
        self._runner: StepRunner = None
        # node -> the event after its plan stream's latest pre-plan; see
        # ``_order_after_pre_plans``
        self._pre_plan_done: dict[str, Any] = {}
        self._graph_runtime = graph_runtime
        # chunked prefill: per-walk policies and budgets, and rows mid-prefill
        self._chunking = ChunkingManagement(self._submodules)

        # The moves on the nodes this rank leads since the last ``take_resident_delta``,
        # or None when it leads none. One for the lockstep instance, which a worker's
        # lockstep nodes share, so any of its steps carries every move. Only a TP leader
        # drains this, to replicate its resident set onto the rest of the instance; see
        # ``ScheduleTPNode``.
        self._resident_delta: OffloadDelta | None = None
        # resource key -> the resident planner its tables are bound to, which a
        # node sharing the resource without a planner of its own must reach
        self._resource_planners: dict[str, ResidentPlanner] = {}
        # node without a planner -> the planners of the resources it shares,
        # fixed once every planner is built (`_bind_foreign_planners`)
        self._foreign_planners: dict[str, tuple[ResidentPlanner, ...]] = {}
        # Nodes this rank leads (journals its moves for the others) and nodes it
        # follows (may not move pages at all — see ``offload_request``). A node
        # that is not sharded is in neither: it owns its own eviction.
        self._tp_leader_nodes: set[str] = set()
        self._tp_follower_nodes: set[str] = set()

        self._enable_nvtx = enable_nvtx
        self._enable_profile = enable_profile
        self.host_allowance = StepAllowance()

    def load_model(
        self,
        submodules: dict[str, NodeSubmodule],
        specs: list[NodeResourceSpec],
        parallel_groups: WorkerParallelGroups,
        device: torch.device,
        transfer_engine_info: TransferEngineInfo,
        model: "Model | None" = None,
        token_ladders: Mapping[str, Any] | None = None,
        region_ladders: Mapping[str, Any] | None = None,
        moe_parallel: "Mapping[str, MoeParallelConfig] | None" = None,
        node_precisions: Mapping[str, NodePrecision] | None = None,
    ):
        """``token_ladders`` and ``region_ladders``: the serving config's
        ``prefill_token_buckets``, node -> capture walk -> ladder and node ->
        piecewise region label -> ladder, which the node's captures take at warmup.
        ``moe_parallel``: each node's ``ep_config``, which a node splitting its steps over SP
        ranks can't take.

        ``node_precisions`` is each node's resolved policy, as the engine
        manager cast it, for every node the deployment places (a prefix-cache
        root names the policies of all of a cache's nodes, local or not); a
        local node missing from it keeps its dtypes and runs without autocast.
        A resource's dtype is its spec's, else the common dtype of every placed
        node it serves, on this worker or another."""
        self._device = device
        if self._device_capability is None or self._device_capability.device != device:
            self._device_capability = DeviceCapability.of(device)
        self._enable_nvtx = nvtx_enabled(self._enable_nvtx, device)

        node_names = set(submodules.keys())
        precisions = {
            name: (
                node_precisions[name] if node_precisions is not None and name in node_precisions
                else NodePrecision(None)
            )
            for name in submodules
        }
        self._node_precisions = {**(node_precisions or {}), **precisions}
        node_to_resources = {}
        # resource -> every node declaring it, on this worker or another
        declared_by: dict[str, frozenset[str]] = {}
        specs_by_key = resolve_spec_dependencies(specs)
        instance = {node: parallel_groups.get_joint_group_for_node(node).world_size for node in node_names}
        checkpoint = model.checkpoint_path() if model is not None else None
        # a cache only another engine holds counts here at one rank: its own engine sizes it
        prefix_caches = opening_prefix_caches(specs, instance, checkpoint_named=checkpoint is not None)

        self._classify_tp_roles(node_names, parallel_groups)
        # node -> whether it runs replicated over its SP ranks, its pools placing positions over them,
        # and how many ways its heads split then: TP alone where it does
        over_sp, shards = {}, {}
        # the nodes whose steps may split over their SP ranks
        splitting = set()
        for node in sorted(node_names):
            group = parallel_groups.get_joint_group_for_node(node)
            sp = group.sp_group.world_size
            refusals = sequence_parallel_refusals(
                specs, node, group.tp_group.world_size, sp, (moe_parallel or {}).get(node),
            )
            if refusals:
                raise ValueError("; ".join(refusals))
            over_sp[node] = sp > 1 and any(position_pools(specs, node).values())
            shards[node] = head_shards(group, over_sp[node])
            if sp > 1 and any(isinstance(spec, SeqShardSpec) and spec.splits and node in spec.nodes for spec in specs):
                splitting.add(node)
        if model is not None and splitting:
            split = {
                node: spec.labels for spec in specs if isinstance(spec, SeqShardSpec) and spec.splits
                for node in spec.nodes & splitting
            }
            sdpa_reads = [read for read, binding in self._state_setup.by_read.items() if not binding.plans]
            refusals = split_read_problems(model.declare_state(), sdpa_reads, split)
            if refusals:
                raise ValueError("; ".join(refusals))

        for spec in specs:
            relevant_nodes = spec.nodes & node_names
            if len(relevant_nodes) == 0:
                continue # resource not needed

            # A spec is a logical resource identity and may span replicas on
            # different workers (for example BAGEL's three CFG branches).
            # This Engine constructs only the local instance, whose consumers
            # validate_deployment checked share one parallel group.
            first_node = min(relevant_nodes)
            # one resource is sized by one head-shard count over one parallel group, so its nodes
            # all run replicated over SP or none do (validate_deployment checks this first);
            # conservative for a resource that never reads it
            if len({over_sp[node] for node in relevant_nodes}) > 1:
                raise ValueError(
                    f"resource {spec.resource_key!r} serves nodes that split heads different ways "
                    f"({ {node: shards[node] for node in sorted(relevant_nodes)} }): one places its KV "
                    "positions over its SP ranks and another keeps KV by head over them"
                )
            joint_comm_group = parallel_groups.get_joint_group_for_node(first_node)
            # Every placed node of the spec, not only this worker's, so its replicas on other
            # workers resolve the same dtype.
            node_dtypes = {
                node: self._node_precisions[node].compute_dtype for node in spec.nodes if node in self._node_precisions
            }
            # heads over TP alone on a node whose pools place positions, and for a pool every SP rank
            # stores whole or a resource over such pools alone (`NodeResourceSpec.storage`)
            storages = (
                {spec.storage} if spec.storage is not None
                else {specs_by_key[key].storage for key in spec.depends_on()} - {None}
            )
            replicated = over_sp[first_node] or storages == {"copied"}
            self._resources[spec.resource_key] = build_resource(
                spec,
                EngineResourceInfo(
                    device=device,
                    joint_comm_group=joint_comm_group,
                    transfer_engine_info=transfer_engine_info,
                    compute_dtype=_common_dtype(node_dtypes.values()),
                    node_dtypes=node_dtypes,
                    needs_remote_transfer=(
                        parallel_groups.resource_needs_remote_transfer(
                            spec.nodes, relevant_nodes
                        )
                    ),
                    nodes=frozenset(relevant_nodes),
                    dependencies={
                        key: specs_by_key[key] for key in spec.depends_on()
                    },
                    max_rows_in_combined=self._max_rows_in_combined(
                        spec.resource_key, relevant_nodes, submodules, model,
                    ),
                    host_allowance=self.host_allowance,
                    prefix_caches=prefix_caches,
                    replicated_over_sp=replicated,
                ),
            )
            for node in relevant_nodes:
                node_to_resources.setdefault(node, []).append(spec.resource_key)
            self._resource_nodes[spec.resource_key] = frozenset(relevant_nodes)
            self._add_split_row_order(spec, relevant_nodes)
            declared_by[spec.resource_key] = frozenset(spec.nodes)
        for key, resource in self._resources.items():
            for dep in sorted(specs_by_key[key].depends_on() & self._resources.keys()):
                if self._resources[dep].placement is not None and not resource.supports_context_parallel:
                    raise ValueError(
                        f"resource {key!r} ({type(resource).__name__}) does not support context "
                        f"parallelism, and the pool {dep!r} it depends on sets context_parallel"
                    )
            split_nodes = sorted(self._resource_nodes[key] & splitting)
            if split_nodes and not resource.supports_split_steps:
                raise ValueError(
                    f"resource {key!r} ({type(resource).__name__}) does not support steps split over SP "
                    f"ranks, and node {split_nodes[0]!r} splits them (SeqShardSpec)"
                )

        # rid -> (node, walk) of its last step here when that step was rows-only,
        # i.e. the sampler's slot master holds the token its next step reads
        self._loopback_steps: dict[int, tuple[str, str]] = {}
        # node -> the token cut (plus correction-holding verify runs and async-verify flag) of its verify walk
        self._verify_cuts: dict[str, VerifyCut] = {}
        # node -> its verifying sampler's acceptance counts, whoever cuts its verify rows
        self._spec_counts: dict[str, SpecCounts] = {}
        self._runner = StepRunner(
            self._resources,
            # every node, including one that owns nothing (Code2Wav) — an
            # absent node would fall back to the full sweep
            node_resources={n: node_to_resources.get(n, []) for n in node_names},
            enable_nvtx=self._enable_nvtx,
            declared_by=declared_by,
        )

        for kv in self.paged_kv_caches():
            if self._graph_runtime is not None:
                kv.cache.rid_str = self._graph_runtime.get_rid_string
            if kv.nodes & self._tp_leader_nodes:
                kv.cache.journal = partial(self._journal, pool=kv.key)

        self._open_prefix_caches(specs_by_key, model, instance, prefix_caches, checkpoint)

        shared: dict[str, StepHandle] = {}
        for node_name, submodule in submodules.items():
            # Inference only. `exec` is under no_grad, but `prepare_inputs` and
            # `postprocess_batch` are not, so anything they derive from a
            # parameter would build a graph and pin its intermediates.
            submodule.requires_grad_(False)
            resources = {
                label: self._resources[label] for label in node_to_resources.get(node_name, [])
            }
            self._submodules[node_name] = SubmoduleManagement(
                submodule=submodule,
                forward=submodule.forward,
                forward_batched=submodule.forward_batched,
                after_forward=after_forward_of(submodule),
                joint_comm_group=parallel_groups.get_joint_group_for_node(node_name),
                resources=resources,
                precision=precisions[node_name],
                fp32_precision=node_fp32_precision(node_name, submodule),
                # the count its resources shard heads by
                head_shards=shards[node_name],
                token_ladders=(token_ladders or {}).get(node_name) or {},
                region_ladders=(region_ladders or {}).get(node_name) or {},
            )
            submodule.bind_node_resources(resources)
            handles = {} if model is None else node_handles(
                # the engine's: a node shares the handle another built, and can hold a resource that one doesn't
                model, node_name, self._resources, setup=self._state_setup, built=shared,
            )
            if handles:
                bind_state_ops(handles)
                submodule.bind_node_state(handles)
            for handle in handles.values():
                if isinstance(handle, SamplerHandle) and handle.spec is not None:
                    self._spec_counts[node_name] = handle.spec
            stop = submodule.token_stop if isinstance(submodule, ARNodeSubmodule) else None
            loopback = submodule.device_loopback if isinstance(submodule, ARNodeSubmodule) else None
            if stop is not None and stop.verify_walk is not None:
                self._verify_cuts[node_name] = self._verify_cut(model, node_name, stop, handles, submodule)
            if loopback is not None:
                # the sampler keeps its slot masters only for a node that
                # reads them back on the device (see DeviceLoopback)
                resources[loopback.sampler].enable_device_loopback_reader()
        share_slot_rotations(self._submodules.values())
        if model is not None:
            self._check_rebuild_policies(model)
            self._check_host_fields(model)

    @staticmethod
    def _verify_cut(
        model: "Model | None", node: str, stop, handles: Mapping[str, Any], submodule: Any = None,
    ) -> VerifyCut:
        """The token cut of ``node``'s ``stop.verify_walk``, refused where its rows could emit anything but a run per
        row: a sampler off the state contract, a row of a combined walk, an output kept on the device. A row may read
        its input off the device (``device_loopback``) as long as its outputs are routed."""
        sampler = handles.get(stop.sampler)
        if sampler is None:
            raise RuntimeError(f"{node}: TokenStop.verify_walk {stop.verify_walk!r} needs the sampler "
                               f"{stop.sampler!r} declared on the state contract (Sampler(verify=k))")
        if sampler.spec is None:
            raise RuntimeError(f"{node}: TokenStop.verify_walk {stop.verify_walk!r} with the sampler {stop.sampler!r}, "
                               "which verifies no drafts; declare Sampler(verify=k)")
        kept = () if submodule is None else (
            *submodule.device_loopback_signals(stop.verify_walk), *submodule.inline_signals(stop.verify_walk),
        )
        if kept:
            # a rows-only step routes one token a row and emits no output for the cut to cut
            raise RuntimeError(f"{node}: its verify walk {stop.verify_walk!r} keeps {sorted(kept)} on the device; a "
                               "verify row emits a run, which the cut reads routed")
        combined = (model.get_combined_graph_walks() if model is not None else {}).get(node, {})
        mixed = sorted(name for name, walks in combined.items() if stop.verify_walk in walks)
        if mixed:
            raise RuntimeError(f"{node}: its verify walk {stop.verify_walk!r} is in combined walks {mixed}, whose "
                               "steps the token cut doesn't read")
        runs = tuple(
            run for handle in handles.values()
            if getattr(run := getattr(handle, "verify", None), "holds_corrections", False)
        )
        get_walks = getattr(model, "get_graph_walk_graphs", None)
        section = None if get_walks is None else get_walks().get(stop.verify_walk)
        graph_node = None if section is None else section.get_nodes().get(node)
        ahead = graph_node is not None and graph_node.enable_async_scheduling
        return VerifyCut(node, stop, sampler.spec, runs=runs, ahead=ahead)

    def verify_cuts(self) -> Mapping[str, VerifyCut]:
        """Node -> the token cut of its verify walk (`TokenStop.verify_walk`)."""
        return MappingProxyType(self._verify_cuts)

    def prefix_tokens(self) -> Mapping[str, tuple[int, int]]:
        """Node -> (prompt tokens looked up in its prefix cache, tokens of them skipped), cumulative
        (`StepRunner.apply_cached_prefix`)."""
        return MappingProxyType(self._runner.prefix_tokens)

    def spec_counts(self) -> Mapping[str, SpecCounts]:
        """Node -> its verifying sampler's acceptance counts (`SamplerHandle.spec`), whether the engine's token cut or
        the node itself cuts its verify rows."""
        return MappingProxyType(self._spec_counts)

    def _verify_loops_back(self, batch: ExecutingBatch) -> bool:
        """Whether ``batch`` is a step of its node's verify walk whose rows read their next anchor off the device."""
        cut = self._verify_cuts.get(batch.node_name)
        if cut is None or batch.step_context.graph_walk != cut.walk:
            return False
        return self._submodules[batch.node_name].submodule.reads_loopback(cut.walk)

    def _plan_verify_ahead(self) -> None:
        """After capture: a node whose verify walk is scheduled asynchronously plans each verify step while the one
        before it runs, before that step's counts reach the host. So its arrays' corrections fall due a commit later
        (`RewindRun.set_lag`), and each verify step must place its block off the lengths on the device: refused
        unless every one replays on resident tables with no host plan, its rows reading their anchor off the device,
        and refused where tensor parallel runs without TP async scheduling, whose leader never plans a step early.
        A node whose verify ahead is optional (`ARNodeSubmodule.verify_ahead_optional`) is scheduled synchronously
        where it would be refused, each step planned once the last one is cut, and the startup log says why."""
        for node_name, cut in sorted(self._verify_cuts.items()):
            if not cut.ahead or not cut.runs:
                continue
            runs = cut.runs
            mgmt = self._submodules[node_name]
            walk = cut.walk
            planner, runner = mgmt.resident, mgmt.accelerator_graph_runner
            problems, wired = [], True
            if not mgmt.submodule.reads_loopback(walk):
                problems.append("its rows don't read their anchor off the device (device_loopback, "
                                "MSTAR_DEVICE_LOOPBACK, a captured sampler)")
            elif self._graph_runtime is not None:
                # the worker gives a row that loops back none of the last step's routed outputs (`_verify_loops_back`),
                # planned ahead or not: refused even where verify ahead is optional
                read = mgmt.submodule.device_loopback.signal
                edges = self._graph_runtime.get_consumed_edges(node_name, node_name, walk)
                routed = sorted({name for name, _ in edges} - {read})
                if routed:
                    wired = False
                    problems.append(f"its rows read {routed} routed off the last step beside their anchor {read!r}, "
                                    "and a row that reads its anchor off the device is handed none of them")
            if planner is None or walk not in planner.walks:
                problems.append("it doesn't run on resident tables (resident_walks, MSTAR_RESIDENT_PLANNING; the "
                                "startup log says why)")
            elif hosted := planner.host_planned(walk):
                problems.append(f"its captures {hosted} still plan a resource on the host")
            cap = None if runner is None else runner.max_batch_size_for(walk)
            if cap is None:
                problems.append("a batch past its captures runs eager, on the host's lengths")
            elif not runner.captures_batch(walk, cap):
                dropped = [key for key in runner.dropped_buckets if key.graph_walk == walk]
                problems.append(f"its captures {dropped} failed, so a batch of {cap} runs eager, on the host's lengths")
            if self._graph_runtime is not None and self._graph_runtime.schedules_tp_serially(node_name):
                # a parallel node's next step is planned during this one only by a leader under TP async scheduling
                # (`Speculator.can_speculate`); at lag 2 each correction would wait a commit for nothing
                problems.append("tp_async_sched is off for it, so its TP leader never plans a step while the last "
                                "one runs (turn tp_async_sched on, or use synchronous verify)")
            # every rank of the lockstep instance sets the lag, or every one refuses or falls back, so none waits in a
            # collective for a peer that raised or plans ahead alone
            ahead, wired = mgmt.joint_comm_group.agree([int(not problems), int(wired)])
            if not ahead and not problems:
                problems.append("another rank of its lockstep instance can't (that rank says why)")
            if problems and wired and mgmt.submodule.verify_ahead_optional:
                # the rows still read their anchors on the device, which holds the token the last step's run ends with
                # once that step is cut
                cut.ahead = False
                if self._graph_runtime is not None:
                    self._graph_runtime.hold_synchronous(node_name)
                logger.info("%s: verify steps on walk %r planned once the last one is cut, each correction due at its "
                            "own commit: planned ahead, each would be planned before the last one's counts are on "
                            "the host, and %s", node_name, walk, "; ".join(problems))
                continue
            if problems:
                raise RuntimeError(f"{node_name}: asynchronous verify on walk {walk!r} plans each step before the last "
                                   f"one's counts are on the host, and " + "; ".join(problems))
            for run in runs:
                run.set_lag(2)
            logger.info("%s: verify steps on walk %r planned ahead, each correction due 2 commits after its step",
                        node_name, walk)

    def apply_held_corrections(self, node_name: str) -> frozenset:
        """Apply every verify correction ``node_name``'s arrays hold, due or not (`VerifyRun.apply_held`), and return
        the requests that held one. After an admit refused for room, on every rank alike: planned ahead, every request
        holds its last step's correction not due yet, so none can be moved to make room, and no step commits to make
        it due."""
        cut = self._verify_cuts.get(node_name)
        return frozenset().union(*[run.apply_held() for run in cut.runs]) if cut is not None else frozenset()

    def cut_verify_step(
        self, batch: ExecutingBatch, outputs: BatchedModelOutput, host_rows: HostRows | None,
    ) -> None:
        """The token cut (`VerifyCut.cut_step`) of a step that handed over `VERIFY_TOKENS`, on the worker's main thread
        once its stop-check rows are on the host."""
        cut = self._verify_cuts.get(batch.node_name)
        walk = batch.step_context.graph_walk
        if cut is None or walk != cut.walk:
            # its whole blocks would reach the client uncut
            raise RuntimeError(f"{batch.node_name}: a {walk!r} step handed over verify tokens, and the node's "
                               "TokenStop names no such verify_walk")
        cut.cut_step(outputs, host_rows, batch.per_request_info)

    def _check_rebuild_policies(self, model: "Model") -> None:
        """Raise for a node here whose rebuild policy a rebuild row couldn't run under."""
        combined = model.combined_walk_of()
        verifies = {
            node for array in model.declare_state() if isinstance(array, Array) and array.verify_span > 1
            for node in array.nodes
        }
        for node, policy in model.rebuild_policies().items():
            mgmt = self._submodules.get(node)
            if mgmt is None:
                continue
            if node in verifies and node not in self._verify_cuts:
                raise ValueError(
                    f"{type(model).__name__}: {node!r} declares a rebuild policy, but cuts the runs of its verify "
                    "steps itself. Only the engine's cut (TokenStop.verify_walk) records how many ids each emitted, "
                    "which the rebuild log needs"
                )
            refusing = sorted(key for key, resource in mgmt.resources.items() if not resource.supports_drop)
            if refusing:
                raise ValueError(
                    f"{type(model).__name__}: {node!r} declares a rebuild policy, but {refusing} can't drop a "
                    "request's state"
                )
            walks = {*policy.walks, *(combined.get((node, walk), walk) for walk in policy.walks)}
            split = sorted(walk for walk in walks if mgmt.submodule.split_batches_by_capture_key(walk))
            if split:
                raise ValueError(
                    f"{type(model).__name__}: {node!r} declares a rebuild policy, but splits steps of {split} by "
                    "capture key, which the scheduler reads from a request's forward-pass info, and that names "
                    "the decode walk while the request is rebuilt"
                )

    def _check_host_fields(self, model: "Model") -> None:
        """Raise for a node here that holds host fields and reports `step_is_input_free` for one of its walks."""
        held: dict[str, list[str]] = {}
        for array in host_field_holders(declared for declared in model.declare_state() if isinstance(declared, Array)):
            for node in array.nodes & self._submodules.keys():
                held.setdefault(node, []).append(array.name)
        if not held:
            return
        walks = {walk: graph.get_nodes() for walk, graph in model.get_graph_walk_graphs().items()}
        combined = model.get_combined_graph_walks()
        for node, names in held.items():
            own = [walk for walk, nodes in walks.items() if node in nodes] + list(combined.get(node, ()))
            free = sorted(walk for walk in own if self._submodules[node].submodule.step_is_input_free(walk))
            if free:
                raise ValueError(
                    f"{type(model).__name__}: {node!r} holds the host fields of {sorted(names)} and reports "
                    f"step_is_input_free for {free}. `_pre_plan_for_batch` hands exec the step it declared in two "
                    "cases: over the prepared rows, when the batch has its inputs, and over the bucket's template "
                    "rows, for an input-free walk. A step over the template rows would take its host writes from the "
                    "template, not from the requests."
                )

    def node_dtype(self, node_name: str) -> torch.dtype | None:
        """The dtype ``node_name`` computes in (``NodePrecision.compute_dtype``), or None."""
        return self._submodules[node_name].precision.compute_dtype

    def _build_resident_planner(self, node_name: str, runner: AcceleratorGraphRunner) -> None:
        """Put ``node_name`` on resident tables if it can and the deployment
        lets it; the startup log says why a node that named walks stays on the
        host. In `order`, so an owner runs after what it depends on. Built here
        because the tables are sized by the node's captures, and ahead of them
        because a capture holds the tables' addresses."""
        if knobs.resident_planning() == "off":
            return
        submodule_mgmt = self._submodules[node_name]
        walks = submodule_mgmt.submodule.resident_walks()
        if not walks:
            return
        resources = submodule_mgmt.resources
        # from the config, so every rank decides alike whatever the build order
        resident_nodes = {
            node for node, mgmt in self._submodules.items()
            if node != node_name and mgmt.submodule is not None and mgmt.submodule.resident_walks()
        }
        submodule_mgmt.resident, refused = build_planner(
            node_name, walks,
            {key: resources[key] for key in self._runner.order if key in resources},
            self._resource_nodes, self._device, runner.max_capture_bs(walks),
            resident_nodes=resident_nodes,
            sharded_nodes=self._tp_leader_nodes | self._tp_follower_nodes,
        )
        if submodule_mgmt.resident is None:
            logger.warning("resident planning stays off on %s: %s", node_name, refused)
        else:
            self._resource_planners.update(dict.fromkeys(resources, submodule_mgmt.resident))
        runner.bind_resident(submodule_mgmt.resident)

    def _bind_foreign_planners(self) -> None:
        """For each node without a planner, the planners of the resources it
        shares, once: a host-planned step of every model looks them up."""
        self._foreign_planners = {
            node: planners
            for node, mgmt in self._submodules.items() if mgmt.resident is None
            if (planners := tuple({self._resource_planners[key] for key in mgmt.resources
                                   if key in self._resource_planners}))
        }

    def paged_kv_caches(self) -> list[PagedKVCache]:
        """Every paged KV cache this engine built, with the nodes that use it."""
        from mstar.engine.resources.kv.manager import KVManager

        return [
            PagedKVCache(key, self._resource_nodes[key], resource)
            for key, resource in self._resources.items()
            if isinstance(resource, KVManager)
        ]

    @property
    def resources(self) -> Mapping[str, Resource]:
        """Every resource this engine built, by key."""
        return self._resources

    def _compile_submodules(self, recompile_limits: Mapping[str, int | None] | None = None) -> None:
        """Apply torch.compile to submodule forward paths, each under its node's
        ``recompile_limits`` entry (the capture runner's, whose code objects it shares).

        Compiles each submodule's ``forward`` and ``forward_batched`` with the
        default mode (fullgraph=False, dynamic=None), which in general provides
        performance gains without frequent slow recompiles.

        A node in ``_item_encoders`` is compiled with dynamic=True instead. Under
        the default it recompiles on its second input shape and the new graph
        rounds differently, so the KV cached from its earlier outputs would no
        longer match what it computes. A node in ``_item_encoders`` whose submodule
        sets ``marks_dynamic_dims`` keeps the default, since the submodule's
        `prepare_inputs` marks the dimensions that vary.
        """
        if not self.device_capability.is_available:
            return

        for node_name, submodule_mgmt in self._submodules.items():
            submodule = submodule_mgmt.submodule
            item_encoder = node_name in self._item_encoders

            if getattr(submodule, "disable_torch_compile", False):
                logger.info("Engine: torch.compile disabled for %s (submodule opt-out)", node_name)
                continue

            dynamic = True if item_encoder and not getattr(submodule, "marks_dynamic_dims", False) else None
            try:
                # no token count, these serve eager batches of any size
                limit = (recompile_limits or {}).get(node_name)
                submodule_mgmt.forward = with_recompile_limit(with_inductor_overrides(torch.compile(
                    submodule.forward,
                    fullgraph=False,
                    dynamic=dynamic,
                )), limit)
                submodule_mgmt.forward_batched = with_recompile_limit(with_inductor_overrides(torch.compile(
                    submodule.forward_batched,
                    fullgraph=False,
                    dynamic=dynamic,
                )), limit)
                logger.info("Engine: torch.compile applied to %s", node_name)
            except Exception:
                logger.warning(
                    "Engine: torch.compile failed for %s, using eager mode",
                    node_name, exc_info=True
                )

    def _compile_regions(self) -> None:
        """Compile and warm each node's ``compile_regions`` with dynamic=True
        (a whole-forward compile uses dynamic=None) in torch.compile's default
        mode: the compile level (``MSTAR_COMPILE_LEVEL``) tunes captured
        forwards, whose shapes are fixed per bucket."""
        if not self.device_capability.is_available:
            return
        for node_name, submodule_mgmt in self._submodules.items():
            submodule = submodule_mgmt.submodule
            regions = submodule.compile_regions()
            if regions and not submodule.disable_torch_compile:
                raise ValueError(
                    f"{node_name} declares compile_regions but its forward is compiled whole; "
                    "set disable_torch_compile"
                )
            for path, examples in regions.items():
                owner_path, _, name = path.rpartition(".")
                owner = submodule
                for part in filter(None, owner_path.split(".")):
                    owner = getattr(owner, part)
                target = getattr(owner, name)
                if isinstance(target, torch.nn.Module):
                    owner, name, target = target, "forward", target.forward
                # an instance attribute shadows the method for every caller
                setattr(owner, name, with_inductor_overrides(torch.compile(target, dynamic=True)))
                with torch.no_grad(), fp32_precision_scope(submodule_mgmt.fp32_precision), autocast_scope(
                    self._autocast_dtype_for(node_name), self._device.type,
                ), _outside_steps(submodule_mgmt):
                    for args in examples:
                        getattr(owner, name)(*args)
                logger.info("Engine: torch.compile applied to %s.%s", node_name, path)

    def _autocast_dtype_for(self, node_name: str) -> torch.dtype | None:
        """The dtype this node's forward autocasts in, None for none."""
        return self._submodules[node_name].precision.autocast_dtype

    def warmup(self) -> None:
        # before capture: a region inside a captured graph compiles in its warm-up
        self._compile_regions()
        ag_runners: dict[str, AcceleratorGraphRunner] = {}
        piecewise: dict[str, dict[str, PiecewiseAcceleratorGraphRunner]] = {}
        for node_name, submodule_mgmt in self._submodules.items():
            submodule = submodule_mgmt.submodule
            capture_stream = self._capture_stream_for(node_name)
            runner = ag_runners[node_name] = AcceleratorGraphRunner(
                submodule_name=node_name,
                submodule=submodule,
                resources=submodule_mgmt.resources,
                step_runner=self._runner,
                device=self._device,
                autocast_dtype=self._autocast_dtype_for(node_name),
                joint_comm_group=submodule_mgmt.joint_comm_group,
                num_slots=submodule_mgmt.num_slots,
                enable_nvtx=self._enable_nvtx,
                device_capability=self.device_capability,
                head_shards=submodule_mgmt.head_shards,
                capture_stream=capture_stream,
                token_ladders=submodule_mgmt.token_ladders,
                step_tokens=functools.partial(
                    self._chunking.max_step_tokens, node_name, align=self.chunk_alignment(node_name),
                ),
                max_requests=self._max_requests(submodule_mgmt.resources),
            )
            self._build_resident_planner(node_name, runner)
            piecewise[node_name] = self._build_piecewise_runners(
                node_name, submodule_mgmt, capture_stream,
            )
        self._bind_foreign_planners()

        for node_name, submodule_mgmt in self._submodules.items():
            for resource in submodule_mgmt.resources.values():
                resource.check_captures(node_name, ag_runners[node_name].capture_configs, piecewise[node_name])

        # Every runner claims its static buffers before any of them captures:
        # nodes share resources, so a build driven by a later node would move
        # buffers an earlier node's graphs already recorded the address of.
        for node_name in self._submodules:
            ag_runners[node_name].prepare_for_capture()
            for runner in piecewise[node_name].values():
                runner.prepare_for_capture()

        # every bucket sized before any is captured, so one plan weighs them all
        # against the largest eager step on the device
        plan = self._plan_captures(ag_runners, piecewise)
        if plan is not None and plan.sized and self._gpu_memory_fraction is not None:
            self._largest_step = plan.floor
        self._grow_pools(plan)
        for resource in self._resources.values():
            resource.seal_capture_buffers()

        for node_name, submodule_mgmt in self._submodules.items():
            runner = ag_runners[node_name]
            # the kernels a capture (and the compile inside it) picks are what
            # every replay runs, so it happens under the node's precision
            with self._capture_into(plan, node_name) as planned, \
                    fp32_precision_scope(submodule_mgmt.fp32_precision):
                runner.warmup_and_capture(planned)
            if plan is not None or runner.any_graphs:
                submodule_mgmt.capture_runner = runner
            if runner.any_graphs:
                submodule_mgmt.accelerator_graph_runner = runner

            captured: dict[str, PiecewiseAcceleratorGraphRunner] = {}
            with self._capture_into(plan, f"{node_name} piecewise") as planned:
                for label, pw_runner in piecewise[node_name].items():
                    with fp32_precision_scope(submodule_mgmt.fp32_precision):
                        pw_runner.warmup_and_capture(
                            None if planned is None else {bucket for region, bucket in planned if region == label}
                        )
                    # an eager-fallback region serves calls without graphs, so it is kept
                    if pw_runner.any_graphs or pw_runner.eager_fallback:
                        captured[label] = pw_runner
            submodule_mgmt.piecewise_runners = captured
        if plan is not None:
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info(self._device)[0]
            logger.log(
                logging.WARNING if free < plan.floor else logging.INFO,
                "CapturePlan[%s]: %.0f MiB free after capture, %.0f for the largest eager step",
                self._device, free / 2**20, plan.floor / 2**20,
            )

        fail_if_required_regions_dropped([
            f"{node_name} {label} bs={bs} total_tokens={tokens}"
            for node_name, runners in piecewise.items()
            for label, runner in runners.items() if runner.required
            for bs, tokens in runner.dropped_shapes
        ])
        fail_if_graphs_required([
            f"{node_name} {key}"
            for node_name, runner in ag_runners.items()
            for key in runner.dropped_buckets
        ] + [
            f"{node_name} {label} bs={bs} total_tokens={tokens}"
            for node_name, runners in piecewise.items()
            for label, runner in runners.items()
            for bs, tokens in runner.dropped_shapes
        ])

        self._plan_verify_ahead()

        # torch.compile applied after CUDA graph capture because the cuda
        # graph runner compiles internally
        self._compile_submodules({node: runner.recompile_limit for node, runner in ag_runners.items()})
        for submodule_mgmt in self._submodules.values():
            with fp32_precision_scope(submodule_mgmt.fp32_precision), _outside_steps(submodule_mgmt):
                submodule_mgmt.submodule.warmup_compiles()

        for resource in self._resources.values():
            resource.post_warmup_validate()
        self._check_deferred_room()

    def _check_deferred_room(self) -> None:
        """Raise when the resources defer more of the device's memory together than load left free.

        Each can fit by its own budget while their sum doesn't, and a forward would then run out of memory.
        """
        deferred = {key: resource.deferred_bytes for key, resource in self._resources.items()}
        deferred = {key: nbytes for key, nbytes in deferred.items() if nbytes}
        if not deferred or self._device is None or self._device.type != "cuda":
            return
        # the tensors come from the caching allocator, so what it holds free counts as room
        free = torch.cuda.mem_get_info(self._device)[0]
        room = free + torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device)
        if sum(deferred.values()) > room:
            kept = ", ".join(f"{key} {nbytes / 2**20:.0f} MiB" for key, nbytes in deferred.items())
            raise RuntimeError(
                f"resources keep {sum(deferred.values()) / 2**20:.0f} MiB of {self._device} for tensors they hold "
                f"none of at load ({kept}), and it has {room / 2**20:.0f} MiB left after load; lower one of them "
                "under the deployment's resources:, as a sized Value's max_bytes")

    def _max_requests(self, resources: Mapping[str, Resource]) -> int | None:
        """The most requests a node on ``resources`` can run at once, None for no limit."""
        limits = [self._max_concurrent_requests, *(resource.max_requests for resource in resources.values())]
        return min((limit for limit in limits if limit is not None), default=None)

    def _plan_captures(
        self, ag_runners: dict[str, AcceleratorGraphRunner],
        piecewise: dict[str, dict[str, PiecewiseAcceleratorGraphRunner]],
    ) -> CapturePlan | None:
        """Size every bucket on the device, then plan which to capture.

        None off CUDA: sizing reads CUDA's allocator, and asking the driver for
        memory would fail a CPU worker at start. With no plan, an XPU worker
        captures every bucket.
        """
        if self._device is None or self._device.type != "cuda":
            return None
        largest_pass = self._largest_pass(piecewise)

        def planned(size: Callable[[Any], dict]) -> tuple[dict[str, dict], int, CapturePlan]:
            """A plan over what ``size`` says each runner's buckets cost."""
            pools: dict[str, dict] = {}
            for node_name, submodule_mgmt in self._submodules.items():
                # sizing runs the forwards and captures, so under the node's precision too,
                # and it runs a node's only warm-up forwards, where cuDNN can time its convs
                with fp32_precision_scope(submodule_mgmt.fp32_precision), \
                        _search_cap(submodule_mgmt, self._gpu_memory_fraction, self._device), \
                        cudnn_benchmark(submodule_mgmt.submodule.capture_cudnn_benchmark):
                    pools[node_name] = size(ag_runners[node_name])
                    # one pool for all of a node's regions (see `_build_piecewise_runners`)
                    pools[f"{node_name} piecewise"] = {
                        (label, bucket): cost
                        for label, runner in piecewise[node_name].items()
                        for bucket, cost in size(runner).items()
                    }
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self._device)
            reusable = None
            if self._gpu_memory_fraction is not None:
                # shortcut: counts this worker's PyTorch allocations, not its CUDA
                # context or NCCL buffers; add those if a capped worker still crowds another
                capped = int(self._gpu_memory_fraction * total) - torch.cuda.memory_reserved(self._device)
                # Free memory already excludes what sizing holds outside the allocator, and `capped`
                # doesn't, so the plan counts graphs as reusing that memory only up to the gap between them.
                reusable = max(capped - free, 0)
                free = min(free, capped)
            free = max(free - sum(resource.deferred_bytes for resource in self._resources.values()), 0)
            return pools, free, plan_captures(pools, free, reusable, floor=largest_pass)

        pools, free, plan = planned(lambda runner: runner.size_captures())
        # a walk's smaller buckets were sized by its largest, which is enough
        # while every graph fits. If one doesn't, here or on another rank of a
        # runner's group, each is sized by its own capture, and the plan made again
        short = any(
            cost.graph is not None and bucket not in plan.buckets[pool]
            for pool, costs in pools.items() for bucket, cost in costs.items()
        )
        pools, free, plan = planned(lambda runner: runner.size_lent_captures(short))
        logger.info(
            "CapturePlan[%s]: %.0f MiB free, %.0f for the largest eager step",
            self._device, free / 2**20, plan.floor / 2**20,
        )
        if free < plan.floor:
            logger.warning(
                "CapturePlan[%s]: no room for graphs beside the largest eager step (gpu_memory_fraction %s), so every "
                "step runs eagerly; a lower max_concurrent_requests or max_num_pages makes room",
                self._device, self._gpu_memory_fraction,
            )
        for pool, costs in pools.items():
            if costs:
                # a piecewise pool keys its regions' buckets (label, bucket), and has no twins
                twins = [bucket for bucket in costs if isinstance(bucket, BucketKey) and bucket.lean]
                logger.info(
                    "CapturePlan[%s] %s: %d of %d buckets%s, %.0f MiB predicted, %.0f outside the allocator",
                    self._device, pool, len(plan.buckets[pool]), len(costs),
                    f" ({len(plan.buckets[pool].intersection(twins))} of {len(twins)} lean twins)" if twins else "",
                    plan.predicted[pool] / 2**20, plan.outside[pool] / 2**20,
                )
        return plan

    def _largest_pass(self, piecewise: dict[str, dict[str, PiecewiseAcceleratorGraphRunner]]) -> int:
        """Bytes the largest step takes of those a region runs with no graph, as an encoder does on a large image.
        0 without ``gpu_memory_fraction``, where the graphs may take everything that is free."""
        if self._gpu_memory_fraction is None:
            return 0
        largest = 0
        for node_name, runners in piecewise.items():
            with fp32_precision_scope(self._submodules[node_name].fp32_precision):
                largest = max([largest, *(runner.eager_peak() for runner in runners.values())])
        return largest

    def _grow_pools(self, plan: CapturePlan | None) -> None:
        """Give the resources sized at boot what ``plan`` leaves beside the graphs and the largest eager step. Each
        takes the same number of full-length sequences, since a request holds one in every pool it uses."""
        need = {key: size for key, resource in self._resources.items() if (size := resource.sequence_bytes)}
        if not need:
            return
        sized = plan.sized if plan is not None else ()
        for key in need:
            nodes = sorted(self._resource_nodes[key])
            if not any(node in sized or f"{node} piecewise" in sized for node in nodes):
                raise RuntimeError(
                    f"resources.{key}: max_num_pages: auto leaves room for the largest step, and boot measured no step "
                    f"of {nodes}. It measures only steps it can capture, on CUDA or ROCm. Give the pool a page count"
                )
        for resource in self._resources.values():
            resource.grow(plan.room / sum(need.values()))
        torch.cuda.empty_cache()

    def boot_memory(self) -> BootMemory | None:
        """What boot left on the GPU. None where it didn't measure the largest step."""
        if self._largest_step is None:
            return None
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(self._device)
        runners = (submodule_mgmt.capture_runner for submodule_mgmt in self._submodules.values())
        return BootMemory(
            free=free,
            held=self._largest_step + sum(resource.deferred_bytes for resource in self._resources.values()),
            token=max((runner.token_bytes() for runner in runners if runner is not None), default=0),
        )

    def grown_pools(self) -> dict[str, int]:
        """The page count of each pool that sized itself at boot, by resource key."""
        return {
            kv.key: kv.cache.config.max_num_pages for kv in self.paged_kv_caches() if kv.cache.config.grows_at_boot
        }

    @contextmanager
    def _capture_into(self, plan: CapturePlan | None, pool: str) -> Iterator[set | None]:
        """Yield what ``plan`` captures into ``pool``, then log what capturing it took."""
        if plan is None:
            yield None
            return
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(self._device)
        yield plan.buckets[pool]
        torch.cuda.empty_cache()
        took = torch.cuda.memory_reserved(self._device) - before
        logger.log(
            logging.WARNING if took > plan.predicted[pool] else logging.INFO,
            "CapturePlan[%s] %s: capture took %.0f MiB, %.0f predicted", self._device, pool,
            took / 2**20, plan.predicted[pool] / 2**20,
        )

    def _capture_stream_for(self, node_name: str) -> Any:
        """The stream a node captures on; None for the backend's shared one.

        Graphs captured on one stream share what the capture ties to it, so two
        of them must never run at once. On the chain they can't, but a node
        whose steps run beside it can overlap any graph of any other node, and
        with a shared capture stream that silently changes the other graph's
        result.
        """
        backend = self.device_capability.graph_backend
        if node_name not in self._side_stream_nodes or backend is None or not backend.is_available():
            return None
        return backend.new_stream()

    def _build_piecewise_runners(
        self, node_name: str, submodule_mgmt: SubmoduleManagement, capture_stream: Any = None,
    ) -> dict[str, PiecewiseAcceleratorGraphRunner]:
        """One runner per region the submodule declares, on the ladder the
        serving config names by its label, not yet captured.

        The caller captures them, and drops a region whose capture failed so
        its forward takes the eager path for that label.
        """
        compute_dtype = submodule_mgmt.precision.compute_dtype
        configs = submodule_mgmt.submodule.get_piecewise_accelerator_graph_configs(
            self._device,
            # the dtype the region's activations run in; a node that keeps its
            # build dtypes without autocast declares none, and gets float32
            compute_dtype or torch.float32,
            submodule_mgmt.head_shards,
        )
        apply_region_ladders(
            node_name, configs, submodule_mgmt.region_ladders, submodule_mgmt.token_ladders,
            type(submodule_mgmt.submodule),
        )
        runners: dict[str, PiecewiseAcceleratorGraphRunner] = {}
        # One graph memory pool for all of the node's regions (see
        # ``PiecewiseCudaGraphRunner``): its captured-memory footprint becomes
        # the largest region's rather than the sum over regions.
        memory_pool = None
        if configs and self.device_capability.graph_backend is not None:
            backend = self.device_capability.graph_backend
            if backend.is_available():
                memory_pool = backend.graph_pool_handle()
        for label, config in configs.items():
            runner = PiecewiseAcceleratorGraphRunner(
                label=f"{node_name}_{label}",
                config=config,
                resources=submodule_mgmt.resources,
                step_runner=self._runner,
                device=self._device,
                autocast_dtype=submodule_mgmt.precision.autocast_dtype,
                joint_comm_group=submodule_mgmt.joint_comm_group,
                num_slots=submodule_mgmt.num_slots,
                node_name=node_name,
                memory_pool=memory_pool,
                device_capability=self.device_capability,
                capture_stream=capture_stream,
                segment_keys=getattr(submodule_mgmt.submodule, "segment_keys", ()),
                state_handles=getattr(submodule_mgmt.submodule, "state_handles", {}),
            )
            runners[label] = runner
        return runners

    def _open_prefix_caches(
        self, specs_by_key, model, instance: Mapping[str, int], opened: frozenset[str], checkpoint: str | None,
    ) -> None:
        """Open the caches built here that ``opened`` names, and close the rest.
        ``opened`` is `opening_prefix_caches` over ``instance``, the lockstep
        instance of each node here, for ``model``'s ``checkpoint``. Each cache is
        rooted in the weights, the preprocessing, and the config of every
        resource its pages were planned against."""
        extra = model.extra_checkpoints() if model is not None else ()
        missing = [path for path in extra if not Path(path).is_dir()]
        if missing:
            # an identity of nothing would root every such deployment alike
            raise ValueError(f"{type(model).__name__}.extra_checkpoints() names {missing}, which are no directories")
        shared = [
            checkpoint_identity(checkpoint) if checkpoint is not None else b"",
            # only where there are any, so a model with none keeps the root it had
            *(checkpoint_identity(path) for path in extra),
            model.preprocess_fingerprint() if model is not None else "",
        ]
        declared = keyed_labels(model) if model is not None else {}
        self._prefix_model = type(model).__name__
        opened_keys = opened & declared.keys()
        self._log_shut_caches(specs_by_key, declared.keys() - opened, opened, instance, checkpoint is not None)
        # node -> the walks a probe may run on, from the keys of every label on an open cache the node uses
        self._keyed_walks: dict[str, set[str]] = {}
        for key in opened_keys:
            for node in specs_by_key[key].nodes:
                self._keyed_walks.setdefault(node, set()).update(
                    walk for label in declared[key].values() for walk in label.keys.walks
                )
        from mstar.engine.resources.kv.manager import KVManager

        for key, spec in specs_by_key.items():
            if key in self._resources and spec.depends_on() <= self._resources.keys():
                dependencies = {dep: self._resources[dep] for dep in spec.depends_on()}
                # an engine built without `validate_deployment` checks each reader of a pool here
                for pool in dependencies.values():
                    if isinstance(pool, KVManager) and (refusal := pool.read_refusal(spec)):
                        raise ValueError(refusal)
                self._resources[key].bind_dependencies(dependencies)
        for key, resource in self._resources.items():
            if key not in opened:
                resource.close_prefix_cache()
                continue
            # its own, then its dependents' in key order, so the root does not
            # move with the order the engine happened to build them in; then the
            # precision of every node writing it, since a cast or quantized
            # weight changes what lands in the pages
            writers = specs_by_key[key].nodes if key in specs_by_key else ()
            parts = [resource.fingerprint(), fingerprint(*(
                f"{node}={self._node_precisions.get(node)!r}" for node in sorted(writers)
            ))]
            for other in sorted(specs_by_key):
                if key in specs_by_key[other].depends_on():
                    built = self._resources.get(other)
                    mark = built.fingerprint() if built is not None else None
                    if mark is not None:
                        parts.append(mark)
            resource.enable_prefix_cache(fingerprint(*shared, *parts), {
                label: KeyedWalks(
                    kv_label.keys.walks, tuple(walk for walk, _ in kv_label.growth if kv_label.keys.growth),
                )
                for label, kv_label in declared.get(key, {}).items()
            })
        for key in sorted(opened_keys & self._resources.keys()):
            resource = self._resources[key]
            nodes = ", ".join(sorted(specs_by_key[key].nodes))
            for label in declared[key]:
                logger.info("KV %s: prefix cache open for %s on %s", key, label, nodes)
            if not resource.supports_eviction:
                # a hit allocates only the prompt's tail, so admission no longer
                # bounds how many requests decode at once
                logger.warning(
                    "KV %s: prefix cache on with cpu_offload_pages 0: a decode "
                    "step that finds nothing to evict holds its requests until "
                    "they time out. Set max_concurrent_requests to the pool's "
                    "pages over the pages one request needs%s",
                    key,
                    # above one rank it would shut the cache
                    ". cpu_offload_pages gives the worker a victim, but one that shares most of its prompt frees little"
                    if instance_size(specs_by_key[key], instance) == 1 else "",
                )
        # the nodes of a keyed walk that don't use the label's cache, such as an image
        # encoder. The KV computed from their output is cached under their input's digest.
        self._item_encoders: set[str] = set()
        for key in opened_keys:
            for label in declared[key].values():
                for walk in label.keys.walks:
                    nodes = model.get_graph_walk_graphs()[walk].get_nodes()
                    self._item_encoders.update(set(nodes) - specs_by_key[key].nodes)

    def _log_shut_caches(
        self, specs_by_key: dict[str, NodeResourceSpec], shut: set[str], opened: frozenset[str],
        instance: Mapping[str, int], checkpoint_named: bool,
    ) -> None:
        """Say why each keyed cache here that asks for a prefix cache stays shut,
        from the pieces of `opening_prefix_caches` that shut it."""
        for key in sorted(shut & self._resources.keys()):
            spec = specs_by_key[key]
            # the cache is on at all: it opens at one rank for a model that names its checkpoint
            if not spec.keeps_prefix_cache(1, checkpoint_named=True):
                continue
            size = instance_size(spec, instance)
            nodes = ", ".join(sorted(spec.nodes))
            if not spec.keeps_prefix_cache(size, checkpoint_named=True):
                logger.info("KV %s: prefix cache off at world size %d: %s", key, size, spec.config.shut_over_ranks)
            elif not spec.keeps_prefix_cache(size, checkpoint_named):
                logger.info(
                    "KV %s: prefix cache off: %s names no checkpoint, so "
                    "builds that differ only in their weights cannot be "
                    "told apart; set prefix_cache_salt to enable it",
                    key, self._prefix_model,
                )
            else:
                over = [over for over in unrestorable(specs_by_key, opened) if not over.nodes.isdisjoint(spec.nodes)]
                restoring = sorted(spec.resource_key for spec in over)
                reasons = sorted(filter(None, (spec.restore_refusal() for spec in over)))
                logger.info(
                    "KV %s: prefix cache off: %s on %s can't restore a cached prefix%s",
                    key, ", ".join(restoring) or "a resource", nodes,
                    f" ({'; '.join(reasons)})" if reasons else "",
                )

    def prepare_inputs(self, batch: ExecutingBatch) -> None:
        """Per-rid ``submodule.prepare_inputs``, onto ``batch.inputs``.

        Per-rid, so a raise is attributable to one request: record it and take
        that rid out rather than losing the batch. A rid the submodule declines
        (returns None) leaves the same way, without being an error.
        """
        if self._enable_nvtx:
            range_push(f"engine.prepare_inputs.bs{len(batch.request_ids)}")
        for ready in batch.input_ready:
            torch.accelerator.current_stream(self._device).wait_event(ready)
        try:
            self._prepare_inputs(batch)
        finally:
            if self._enable_nvtx:
                range_pop()

    def _prepare_inputs(self, batch: ExecutingBatch) -> None:
        mgmt = self._submodules[batch.node_name]
        submodule = mgmt.submodule
        node_inputs: list[NodeInputs] = []
        # hoisted out of the per-request loop: the same for every row
        prepare = submodule.prepare_inputs
        resources = mgmt.resources
        wrapped = batch.per_request_info_wrapped
        tensors = batch.per_request_input_tensors
        metadata = batch.per_request_input_metadata
        final_rids = batch.final_stream_rids
        # only a keyed walk probes the prefix cache (see _skip_cached_prefix);
        # read leniently, as the probe itself was only reached per prepared row.
        # Under a combined walk each row has its own walk, so a mixed step
        # probes, prepares and stamps per row, and takes no uniform path.
        walk = batch.step_context.graph_walk
        mixed = bool(batch.step_context.request_walks)
        walk_of = batch.step_context.walk_of
        keyed_walks = (getattr(self, "_keyed_walks", None) or {}).get(
            batch.node_name, (),
        )
        loopback = self._loopback_rows(batch)
        # a chunked row is cut from its whole input, so no uniform path
        if not mixed and walk not in keyed_walks and not batch.chunk_ranges:
            uniform = submodule.uniform_row_inputs(
                walk, has_loopback=loopback is not None and all(loopback),
            )
            if uniform is not None:
                # one object for all the step's rows: the per-row call would
                # return an equal one each time (128 calls at a full decode
                # batch, on the gpu thread before the launch)
                node_inputs = [uniform] * len(batch.request_ids)
                batch.register_prepare_batch(node_inputs, uniform=uniform)
                batch.prepared_rids = tuple(batch.request_ids)
                batch.running_batched = submodule.can_batch(
                    batch=batch, model_inputs=node_inputs
                )
                return
        # a step of one walk probes (or not) for every row alike
        step_probes = not mixed and walk in keyed_walks
        for i, rid in enumerate(batch.request_ids):
            row_walk = walk_of(rid) if mixed else walk
            probe_prefix = (row_walk in keyed_walks) if mixed else step_probes
            chunk = batch.chunk_ranges.get(rid)
            try:
                if chunk is not None:
                    req_inputs = self._prepare_chunk(batch, rid, row_walk, chunk)
                    if req_inputs is None:
                        batch.skipped_rids.add(rid)
                    else:
                        node_inputs.append(req_inputs)
                    continue
                req_inputs = prepare(
                    graph_walk=row_walk,
                    fwd_info=wrapped[rid],
                    inputs=tensors.get(rid, {}),
                    resources=resources,
                    # the step that ends the last of the node's streams: it must
                    # flush whatever it held back (a vocoder's crossfade tail, the
                    # look-ahead frames a token encoder withholds)
                    is_final_stream_chunk=rid in final_rids,
                    input_metadata=metadata.get(rid, EMPTY_INPUT_METADATA),
                    has_loopback=loopback is not None and loopback[i],
                )
                if req_inputs is not None and probe_prefix:
                    req_inputs = self._skip_cached_prefix(batch, rid, req_inputs)
                if req_inputs is not None and (probe_prefix or mixed):
                    # the submodule reads a mixed step's rows by their own walk
                    req_inputs.graph_walk = row_walk
            except Exception as error:
                batch.register_failure(rid, error, walk=row_walk)
                continue
            if req_inputs is None:
                batch.skipped_rids.add(rid)
            else:
                node_inputs.append(req_inputs)

        batch.register_prepare_batch(node_inputs)
        self._chunking.check_budget(batch, node_inputs)
        batch.drop_rids(batch.skipped_rids | batch.failed_requests.keys())
        batch.prepared_rids = tuple(batch.request_ids)
        batch.running_batched = submodule.can_batch(
            batch=batch, model_inputs=node_inputs
        )

    def _loopback_rows(self, batch: ExecutingBatch) -> list[bool] | None:
        """Per row, whether its input token is on the device (see
        ``_loopback_steps``); None when no row's is."""
        steps = self._loopback_steps
        if not steps:
            return None
        get = steps.get
        ctx = batch.step_context
        if ctx.request_walks:
            # a mixed step: a row's token is on the device if its own walk's
            # last step kept it there, whatever this step is labelled
            node, walk_of = batch.node_name, ctx.walk_of
            return [get(rid) == (node, walk_of(rid)) for rid in batch.request_ids]
        key = (batch.node_name, ctx.graph_walk)
        return [get(rid) == key for rid in batch.request_ids]

    def _record_loopback(self, batch: ExecutingBatch) -> None:
        steps = self._loopback_steps
        # a rebuild row leaves its request's entry for the decode step it resumes
        rebuild = batch.step_context.rebuild_rids
        rids = [rid for rid in batch.request_ids if rid not in rebuild] if rebuild else batch.request_ids
        if batch.rows_only:
            steps.update(dict.fromkeys(
                rids, (batch.node_name, batch.step_context.graph_walk),
            ))
        elif batch.loopback_rids:
            # a mixed step: a row looped back under its own walk, so the next
            # step of that walk finds its token on the device
            keep, node, walk_of = (
                batch.loopback_rids, batch.node_name, batch.step_context.walk_of,
            )
            for rid in rids:
                if rid in keep:
                    steps[rid] = (node, walk_of(rid))
                else:
                    steps.pop(rid, None)
        elif steps:
            for rid in rids:
                steps.pop(rid, None)

    def inline_signals(
        self, node_name: str, graph_walk: str,
    ) -> dict[str, str]:
        """The node's signals that can ride inline this walk
        (``NodeSubmodule.inline_signals``)."""
        mgmt = self._submodules.get(node_name)
        if mgmt is None:
            return {}
        return mgmt.submodule.inline_signals(graph_walk)

    def _prepare_chunk(
        self, batch: ExecutingBatch, rid: int, walk: str, chunk: ChunkRange,
    ) -> NodeInputs | None:
        """One chunk of a row's input, cut from the whole input prepared once
        on its first chunk and kept until the last one lands
        (``release_chunk_inputs``). A chunked row's first chunk starts past its cached prefix, if any.
        A rebuild of a prompt mid-prefill is cut from the prompt's input, which its first chunk finds prepared.

        Raises when the prepared input is not the length the scheduler cut it
        by (``get_input_sequence_len`` disagreeing with ``prepare_inputs``):
        its chunks would miss tokens or run past the end, so the row fails."""
        submodule = self._submodules[batch.node_name].submodule
        key = (rid, batch.node_name)
        full = self._chunking.prepared.get(key)
        start, end, total = chunk.start, chunk.end, chunk.total
        if chunk.is_first and full is None:
            full = submodule.prepare_inputs(
                graph_walk=walk,
                fwd_info=batch.per_request_info_wrapped[rid],
                inputs=batch.per_request_input_tensors.get(rid, {}),
                resources=self._submodules[batch.node_name].resources,
                is_final_stream_chunk=rid in batch.final_stream_rids,
                input_metadata=batch.per_request_input_metadata.get(rid, EMPTY_INPUT_METADATA),
            )
            if full is None:
                return None
            if full.input_seq_len != total:
                raise RuntimeError(
                    f"{batch.node_name}/{walk}: the row was measured at {total} tokens "
                    f"and chunked by that, but its prepared inputs hold {full.input_seq_len}"
                )
            self._chunking.prepared[key] = full
            batch.first_chunk_rids.add(rid)
        if chunk.is_first:
            if walk in self._keyed_walks.get(batch.node_name, ()):
                # a first chunk starts past what `input_sequence_len` matched;
                # the probe answers the same again, now checked against the prepared inputs
                prefix = None
                policy = self._chunking.policy(batch.node_name, walk)
                declines = (
                    policy.reuses_cached_prefix is not None
                    and not policy.reuses_cached_prefix(batch.per_request_info_wrapped[rid])
                )
                if not declines and self._prefix_cuttable(full, batch.node_name, walk):
                    prefix = self._runner.resolve_cached_prefix(rid, batch.node_name, walk, full)
                matched = prefix.tokens if prefix is not None else 0
                if matched != start:
                    if start:
                        raise RuntimeError(
                            f"{batch.node_name}/{walk}: the row's chunks start past a "
                            f"{start}-token cached prefix, but its prepared inputs match {matched}"
                        )
                    # Measured with no hit, and another request's pages landed
                    # while it waited. Its chunks are cut from 0, so decline the
                    # hit, keeping the chain so the row still keys its own pages.
                    prefix = prefix._replace(tokens=0, position=prefix.position - prefix.tokens)
                # a declined or uncuttable walk writes over the lease (prefix None)
                self._runner.apply_cached_prefix(rid, batch.node_name, walk, full, prefix)
        part = submodule.split_inputs(
            walk, batch.per_request_info_wrapped[rid], full, start, end,
        )
        part.graph_walk = walk
        part.chunk_start = start
        part.chunk_total = full.input_seq_len
        return part

    def release_chunk_inputs(self, rid: int, node_name: str) -> None:
        self._chunking.release(rid, node_name)

    def set_aside_chunk_inputs(self, rid: int, node_name: str) -> None:
        self._chunking.set_aside(rid, node_name)

    def restore_chunk_inputs(self, rid: int, node_name: str) -> None:
        self._chunking.restore(rid, node_name)

    def device_loopback_signals(
        self, node_name: str, graph_walk: str,
    ) -> frozenset[str]:
        """The node's loop-back signals it keeps on the device this walk, so
        the worker routes them without a tensor (see the submodule hook)."""
        mgmt = self._submodules.get(node_name)
        if mgmt is None:
            return frozenset()
        return mgmt.submodule.device_loopback_signals(graph_walk)

    def after_output_copy(self, batch: ExecutingBatch) -> None:
        if batch.committed is not None:
            self._runner.after_output_copy(batch.committed)
        self.host_allowance.refill()

    def start_host_copy(self) -> torch.Event | None:
        copy = self._runner.start_host_copy()
        self.host_allowance.refill()
        return copy

    def step_finished(
        self, batch: ExecutingBatch, outputs: dict[str, NameToTensorList],
        host_rows: HostRows | None = None, skip_rids: Collection[int] = (),
    ) -> None:
        """A step's outputs are on the host (the stop check's copy) and its
        stops not yet decided: so a request ending here has its state up to
        date, e.g. its pages indexed for prefix reuse. ``skip_rids`` as for
        ``extend_prefix_chains``."""
        self.extend_prefix_chains(batch, outputs, host_rows=host_rows, skip_rids=skip_rids)

    def extend_prefix_chains(
        self, batch: ExecutingBatch, outputs: Mapping[str, Mapping[str, list[torch.Tensor]]],
        host_rows: HostRows | None = None,
        skip_rids: Collection[int] = (),
    ) -> None:
        """Key what this step generated, from the stop check's host copy.

        ``skip_rids`` names rows whose sampled token is not a real sample -- a
        prompt's non-final chunk -- so keying the chain on it would key a
        token the request never generated. ``batch.discarded_rids`` are skipped too.
        """
        keys = self._runner.prefix_chain_keys(batch.node_name)
        if not keys:
            return
        rids = batch.request_ids
        if skip_rids or batch.discarded_rids:
            rids = [rid for rid in rids if rid not in skip_rids and rid not in batch.discarded_rids]
            if not rids:
                return
        # The batch call keys each row under its own walk, so a combined-walk
        # step takes it too; only the absence of host rows, or a buffer a span
        # cuts (`HostRows.spanned`), falls through to the per-request rows.
        if host_rows is not None and not host_rows.spanned:
            ctx = batch.step_context
            self._runner.extend_prefix_chains_batch(
                rids, batch.node_name,
                # a step of one walk passes the walk: no call per row
                ctx.walk_of if ctx.request_walks else ctx.graph_walk,
                host_rows, outputs, keys=keys,
            )
            return
        for rid in rids:
            per_rid = outputs.get(rid)
            if isinstance(per_rid, Mapping):
                self._runner.extend_prefix_chains(
                    rid, batch.node_name, batch.step_context.walk_of(rid), per_rid,
                    keys=keys,
                )

    def decide_cached_prefix(self, batch: ExecutingBatch) -> dict[str, dict[str, CachedLease]]:
        """Rank 0's cached-prefix leases for the step it is sending, by wire id, taken now so the
        followers can take the same pages before they build it."""
        keyed = self._keyed_walks.get(batch.node_name)
        ctx = batch.step_context
        if (
            not keyed or (not ctx.request_walks and ctx.graph_walk not in keyed)
            or not self._runner.prefix_chain_keys(batch.node_name)
        ):
            return {}
        hits = {}
        chunks = batch.chunk_ranges
        for rid in batch.request_ids:
            walk = ctx.walk_of(rid)
            if walk not in keyed:
                continue
            chunk = chunks.get(rid) if chunks else None
            if chunk is not None and not chunk.is_first:
                # the first chunk applied or declined the row's lease, and one taken again before
                # that chunk commits would restore over what it wrote
                continue
            leases = self._runner.lease_cached_prefix(rid, batch.node_name, walk)
            if leases:
                hits[self._graph_runtime.get_rid_string(rid)] = leases
        return hits

    def prefix_cache_open(self, node_name: str) -> bool:
        return bool(self._runner.prefix_chain_keys(node_name))

    def frees_at_commit(self, node_name: str) -> bool:
        """Whether a resource of the node frees pages at a commit (`Resource.frees_at_commit`)."""
        return any(resource.frees_at_commit for resource in self._submodules[node_name].resources.values())

    def adopt_cached_prefix(self, head: ScheduleTPNode, caught_up: bool) -> bool:
        """On a TP follower, take rank 0's leases before building the step. False until this rank holds them all."""
        for rid, walk, leases in self._resolve_hits(head):
            # stop at the first lease this rank doesn't hold yet, so it takes the leases in rank 0's order and
            # counts their pages as rank 0 did
            if not self._runner.adopt_cached_prefix(rid, head.node_name, walk, leases, caught_up):
                return False
        return True

    def release_cached_prefix(self, batch: ExecutingBatch) -> None:
        """Give back the leases of a step this rank built and won't run."""
        ctx = batch.step_context
        for rid in (*batch.request_ids, *batch.cached_rids):
            self._runner.release_cached_prefix(rid, batch.node_name, ctx.walk_of(rid))

    def drop_cached_prefix(self, head: ScheduleTPNode) -> None:
        """On a TP follower, give back the leases of a head it drops without building."""
        for rid, walk, _ in self._resolve_hits(head):
            self._runner.release_cached_prefix(rid, head.node_name, walk)

    def _resolve_hits(self, head: ScheduleTPNode):
        """Yield (handle, walk, leases) per request in ``head``'s hits, skipping a request this rank
        hasn't ingested or has removed."""
        walk_idx = dict(zip(head.request_ids, head.walk_idx, strict=True)) if head.walks else None
        for wire_rid, leases in head.prefix_hits.items():
            rid = self._graph_runtime.get_rid_handle(wire_rid)
            if rid is not None:
                walk = head.walks[walk_idx[wire_rid]] if walk_idx else head.graph_walk
                yield rid, walk, leases

    def page_trails(self, node_name: str) -> dict[str, tuple[int, ...]]:
        return self._runner.page_trails(node_name)

    def check_page_trails(
        self, node_name: str, graph_walk: str, tp_seq: int, trails: dict[str, tuple[int, ...]],
    ) -> None:
        """On a TP follower, raise if a resource's page trail differs from rank 0's when it
        sent this step."""
        for pool, mine in self._runner.page_trails(node_name).items():
            if trails.get(pool, mine) != mine:
                raise RuntimeError(
                    f"resource {pool!r}: this rank's page trail {mine} differs from "
                    f"rank 0's {trails[pool]} before {node_name}/{graph_walk}, tp seq {tp_seq}"
                )

    def _skip_cached_prefix(
        self, batch: ExecutingBatch, rid: str, inputs: NodeInputs,
    ) -> NodeInputs | None:
        """Cut the leading tokens this node's resources already hold, or return
        None when they hold the whole walk.

        Only the walks a keyed stream names are probed, and only when
        `split_inputs` can cut their inputs; a guided walk writes two labels
        from one input, so it is skipped. A skipped walk is still passed to
        `apply_cached_prefix` with no prefix, because it writes over whatever
        the resources hold for it.
        """
        walk = batch.step_context.walk_of(rid)
        if walk not in self._keyed_walks.get(batch.node_name, ()):
            return inputs
        if not self._prefix_cuttable(inputs, batch.node_name, walk):
            self._runner.apply_cached_prefix(rid, batch.node_name, walk, inputs, None)
            return inputs
        prefix = self._runner.resolve_cached_prefix(rid, batch.node_name, walk, inputs)
        self._runner.apply_cached_prefix(
            rid, batch.node_name, walk, inputs, prefix,
        )
        matched = prefix.tokens if prefix is not None else 0
        if matched <= 0:
            return inputs
        if matched >= inputs.input_seq_len:
            batch.cached_rids.add(rid)
            return None
        part = self._submodules[batch.node_name].submodule.split_inputs(
            walk, batch.per_request_info_wrapped[rid], inputs,
            matched, inputs.input_seq_len,
        )
        # The row starts past 0, as a chunk past a cached prefix does: the input says so to `declare_step`, and the
        # metadata to `cg_key_info`, which the lease reads after this. The dict is copied, since the scheduled batch
        # may share it.
        part.chunk_start, part.chunk_total = matched, inputs.input_seq_len
        metadata = batch.per_request_input_metadata
        batch.per_request_input_metadata = {
            **metadata, rid: metadata.get(rid, EMPTY_INPUT_METADATA)._replace(chunk_start=matched),
        }
        return part

    def _prefix_cuttable(self, inputs: NodeInputs, node_name: str, walk: str) -> bool:
        assert isinstance(inputs, ARNodeInputs), (
            f"{self._prefix_model} keys the {walk!r} walk of {node_name} "
            "for prefix reuse, but that walk's inputs are not a sequence to cut"
        )
        submodule = self._submodules[node_name].submodule
        return not (
            inputs.kwargs or inputs.resource_step_info or (
                inputs.tensor_inputs
                and not getattr(submodule, "cuts_tensor_inputs", False)
            )
        )

    def exec(
        self, batch: ExecutingBatch
    ) -> BatchedModelOutput:
        """Run one step: declare → admit → plan → forward → commit.

        Captured replay and the eager forward are the same path. Under a lease
        the batch is padded to the slot's shape, preprocess output is staged
        into the static buffers, and the launch is a replay; everything above
        the launch is identical.
        """
        nvtx = self._enable_nvtx
        if self._enable_profile and batch.exec_timings.start is None:
            batch.exec_timings.start = time.perf_counter()
        # Every request vetoed this step (`prepare_inputs` returned None) or
        # failed preparing, so there is no forward to run. Reaching one anyway
        # dies on an empty `inputs`; the walk's next step is scheduled as usual.
        if not batch.request_ids:
            batch.outputs = BatchedModelOutput(
                per_rid_outputs={rid: {} for rid in batch.request_ids}
            )
            batch.outputs_ready.set()
            batch.release_waiters()
            return batch.outputs
        if nvtx:
            range_push(
                f"engine.{batch.node_name}.{batch.step_context.graph_walk}"
                f".bs{len(batch.request_ids)}"
            )
        try:
            # inference-only, under the same scope the capture path used
            with torch.no_grad(), autocast_scope(
                self._autocast_dtype_for(batch.node_name),
                device_type=self._device.type,
            ):
                laps = PhaseLaps("engine.exec.")
                # a caller that pre-planned already reserved one; otherwise take it here
                lease = batch.step_context.slot_lease or self.reserve_replay_slot(batch)
                laps.lap("reserve_slot")
                # admit/plan/commit assume the whole batch reaches the forward
                # in order; an unbatchable walk with >1 request can't, so each
                # request runs its own full cycle and merges.
                if not batch.running_batched and lease is None:
                    # the unbatched forward has per-request outputs: no rows to stay on
                    batch.rows_only = False
                    batch.loopback_rids = frozenset()
                if not batch.running_batched and len(batch.request_ids) > 1 and lease is None:
                    batch.outputs = self._exec_per_request(batch)
                else:
                    batch.outputs = self._exec_single(batch)
            laps = PhaseLaps("engine.exec.")
            if batch.admit_error is None:
                if self._verify_loops_back(batch):
                    # a verify step routes its runs for the cut and leaves each row's next anchor on the sampler's
                    # slot master, where the row's next step reads it, planned ahead or not
                    batch.loopback_rids = frozenset(batch.request_ids)
                self._record_loopback(batch)
                batch.outputs.loopback_rids = batch.loopback_rids
            batch.outputs_ready.set()
            laps.lap("record_loopback")
            return batch.outputs
        except Exception:
            # A raise before the plan was promoted (declare, admit) would leave
            # the stage for the next step's admit to find. Drop it here. The
            # lease is released by _exec_single's own finally.
            if batch.preplanned_rids is not None and self._runner.staged:
                self._runner.clear_preplan()
                batch.preplanned_rids = None
            raise
        finally:
            batch.preplan_event = None
            batch.release_waiters()
            if nvtx:
                range_pop()

    def _exec_single(
        self, batch: ExecutingBatch
    ) -> BatchedModelOutput:
        """The one-forward path: batched (a lease replay or ``forward_batched``)
        or a single eager request."""
        laps = PhaseLaps("engine.exec.")
        submodule_mgmt = self._submodules[batch.node_name]
        # On the GPU thread, right before the forward: point the region runners
        # at this batch's slot so the piecewise lease and replay agree with it.
        submodule_mgmt.set_piecewise_slot(batch.slot or 0)
        cg_runner = submodule_mgmt.accelerator_graph_runner
        lease = batch.step_context.slot_lease
        real_bs = len(batch.request_ids)

        inputs = batch.inputs
        req_info = batch.per_request_info_wrapped
        if lease is not None:
            inputs = cg_runner.pad_inputs(lease, inputs, uniform=batch.uniform_inputs)
            req_info = cg_runner.step_metadata(
                lease, batch.request_ids, req_info
            )
            batch.step_context.set_padded_rids(
                cg_runner.step_ids(lease, batch.request_ids)
            )
        laps.lap("pad")

        try:
            admit, batch.step = self._declare_and_admit(
                # padded: `inputs` was padded to the bucket above, and the
                # model declares one segment per row it will run
                batch, rids=batch.step_context.padded_request_ids, inputs=inputs,
                submodule=submodule_mgmt.submodule,
                ctx=batch.step_context,
                nvtx=self._enable_nvtx, step=batch.step
            )
            if not admit.ok:
                return BatchedModelOutput(
                    per_rid_outputs={rid: {} for rid in batch.request_ids}
                )

            raw, batch.step = self._drive_step(
                batch, submodule_mgmt, batch.request_ids, inputs, req_info,
                batch.step_context, lease, batch.running_batched,
                step=batch.step, set_launch=True,
            )
            if raw is None:
                return BatchedModelOutput(
                    per_rid_outputs={rid: {} for rid in batch.request_ids}
                )
            # Commit first: releasing `commit_done` here is what lets a pre-plan
            # of N+1 overlap this step's per-request tail.
            batch.commit_done.set()
            if self._enable_nvtx:
                range_push("engine.collect_outputs")
            t0 = phase_start()
            try:
                out = self._collect_outputs(
                    submodule_mgmt, lease, raw, inputs, req_info,
                    request_ids=batch.request_ids,
                    step_request_ids=batch.step_context.padded_request_ids,
                    graph_walk=batch.step_context.graph_walk,
                    rows_only=batch.rows_only,
                )
            finally:
                phase_end("engine.collect_outputs", t0)
                if self._enable_nvtx:
                    range_pop()
            self._add_resource_host_rows(submodule_mgmt, out)
            # Optional 1-step launch throttle (see MSTAR_ENGINE_STEP_SYNC).
            # Not for correctness — downstream reads already gate on the
            # completion event, so the token exists before it is read. This just
            # holds the GPU thread until the step drains, tightening the 2-step
            # launch bound to 1. Must stay after `commit_done`, which the plan
            # thread gates on. Skipped during capture: you can't sync mid-capture.
            if (
                _ENGINE_STEP_SYNC
                and self.device_capability.is_accelerator
                and not self.device_capability.is_capturing()
            ):
                if self._enable_nvtx:
                    range_push("engine.await_outputs")
                try:
                    torch.accelerator.current_stream(self._device).synchronize()
                finally:
                    if self._enable_nvtx:
                        range_pop()
            return out
        finally:
            laps.skip()
            if lease is not None:
                cg_runner.release(lease, real_bs)
            laps.lap("release")

    @staticmethod
    def _add_resource_host_rows(
        submodule_mgmt: SubmoduleManagement, out: BatchedModelOutput,
    ) -> None:
        """Adds ``Resource.step_host_rows`` to the step's stop buffers."""
        for key, resource in submodule_mgmt.resources.items():
            if not (rows := resource.step_host_rows()):
                continue
            if out.check_stop_buffers is None:
                raise RuntimeError(
                    f"resource {key!r} has rows for the host (e.g. log-probs), but this node's "
                    "forward hands over no row-addressed stop buffers",
                )
            if clash := rows.keys() & out.check_stop_buffers.keys():
                raise RuntimeError(f"resource {key!r} adds host rows {sorted(clash)} the step already has")
            out.check_stop_buffers = {**out.check_stop_buffers, **rows}

    def _exec_per_request(
        self, batch: ExecutingBatch
    ) -> dict[str, NameToTensorList]:
        """Full step cycle per request, without a whole-forward lease, outputs merged.

        The unbatchable fallback: no whole-forward capture applies (a lease
        would have set ``running_batched``), so each request declares/admits/
        plans/commits on its own, keeping the plan matched to its
        single-request forward. Each request still takes its own
        piecewise-region leases in ``_declare_and_admit``, so a captured inner
        loop can replay per request.
        """
        nvtx = self._enable_nvtx
        submodule_mgmt = self._submodules[batch.node_name]
        merged = BatchedModelOutput(
            per_rid_outputs={rid: {} for rid in batch.request_ids}
        )
        launched = False

        # Step 1: loop through all of the requests for admit errors.
        # Each request is its own cycle, so each takes its own slot off the
        # shared counter — to the rotation these sub-steps ARE steps. The last
        # one doesn't advance it, so the batch leaves the counter one past the
        # slot it last used, exactly as a single-forward step would.
        slot = batch.slot or 0
        steps: dict[str, SubmoduleStep] = {}
        ctxs: dict[str, StepContext] = {}
        # a combined step's rows keep their own walks
        walks = batch.step_context.request_walks
        for i, (rid, inp) in enumerate(
            zip(batch.request_ids, batch.inputs, strict=True)
        ):
            ctxs[rid] = StepContext(
                request_ids=(rid,),
                graph_walk=batch.step_context.graph_walk,
                slot=slot, capture=False,
                rebuild_rids=batch.step_context.rebuild_rids,
                request_walks={rid: walks[rid]} if rid in walks else {},
                lean=submodule_mgmt.lean_of((rid,)),
            )
            if i != len(batch.request_ids) - 1:
                slot = submodule_mgmt.lease_slot()
            # declare (here) and drive (below) are separate loops, so the
            # region runners are pointed at the slot in both
            submodule_mgmt.set_piecewise_slot(ctxs[rid].slot)
            admit_outcome, steps[rid] = self._declare_and_admit(
                batch, rids=[rid], inputs=[inp],
                submodule=submodule_mgmt.submodule,
                ctx=ctxs[rid], nvtx=nvtx
            )
            if not admit_outcome.ok:
                # all or nothing, as a batched step's admit is: the requests
                # admitted ahead of this one will not run either
                for earlier in reversed(batch.request_ids[:i]):
                    if steps[earlier] is not None:
                        self._runner.rollback_admit(steps[earlier])
                return merged

        # Step 2: drive step, plan -> forward -> commit loop.
        # Nothing stages before here, so only this loop fences, in two places:
        # on reuse inside the loop (the rotation wraps after `num_slots`
        # requests), and on the way out — see below.
        fence = (
            submodule_mgmt.needs_slot_fence
            and self.device_capability.is_accelerator
        )
        slot_events: dict[int, Any] = {}

        # a raise outside the per-rid try fails the batch; the drain and
        # `commit_done` still run
        try:
            for rid, inp in zip(batch.request_ids, batch.inputs, strict=True):
                req_info = {rid: batch.per_request_info_wrapped[rid]}
                slot = ctxs[rid].slot
                submodule_mgmt.set_piecewise_slot(slot)
                in_flight = slot_events.get(slot)
                if in_flight is not None:
                    in_flight.synchronize()

                if nvtx:
                    range_push(f"engine.per_request.{rid}")
                try:
                    raw, _ = self._drive_step(
                        batch, submodule_mgmt, [rid], [inp], req_info, ctxs[rid],
                        lease=None, running_batched=False,
                        step=steps[rid], set_launch=not launched,
                    )
                    if raw is None:
                        continue
                    launched = True

                    merged.update(self._collect_outputs(
                        submodule_mgmt, None, raw, [inp], req_info,
                        request_ids=[rid], step_request_ids=(rid,),
                        graph_walk=batch.step_context.graph_walk,
                    ))
                except Exception as error:
                    # this rid fails alone, as in prepare_inputs, and keeps its
                    # admitted state (which queued kernels may still write) until
                    # its REMOVE. Under TP/SP/CFG the ranks stay in step only if every
                    # rank raises here.
                    batch.register_failure(rid, error)
                finally:
                    # on every exit: a raise after plan can leave this slot's
                    # staging copy queued
                    if fence:
                        slot_events[slot] = torch.Event(device=self._device)
                        slot_events[slot].record()
                    if nvtx:
                        range_pop()
        finally:
            # Releasing `commit_done` lets the plan thread pre-plan the next
            # batch, which stages `next_slot` while this batch's work may still
            # be queued. Only that slot needs draining: every other one the loop
            # touched is re-consumed a batch or more later, by which point the
            # worker has synced on this step.
            event = slot_events.get(submodule_mgmt.next_slot)
            if event is not None:
                event.synchronize()
            batch.commit_done.set()
        # Same optional 1-step launch throttle as _exec_single. This path is
        # always eager (never capturing), but the guard is kept for parity.
        if (
            _ENGINE_STEP_SYNC
            and self.device_capability.is_accelerator
            and not self.device_capability.is_capturing()
        ):
            if nvtx:
                range_push("engine.await_outputs")
            try:
                torch.accelerator.current_stream(self._device).synchronize()
            finally:
                if nvtx:
                    range_pop()
        return merged

    def _declare_and_admit(
        self,
        batch: ExecutingBatch,
        rids: list[str],
        inputs: list[NodeInputs],
        submodule: NodeSubmodule,
        nvtx: bool,
        ctx: StepContext,
        step: SubmoduleStep | None=None,
    ) -> tuple[AdmitOutcome, SubmoduleStep]:
        if step is None:
            self._maybe_lease_piecewise_regions(batch.node_name, ctx, inputs)
            if nvtx:
                range_push("engine.declare_step")
            t0 = phase_start()
            try:
                step = engine_step(
                    submodule,
                    graph_walk=batch.graph_walk, request_ids=rids, inputs=inputs,
                    slot_lease=ctx.slot_lease,
                    piecewise_leases=ctx.piecewise_leases,
                    per_request_info=batch.per_request_info,
                )
            finally:
                phase_end("engine.declare_step", t0)
                if nvtx:
                    range_pop()
        if step is None:
            # the submodule declared no step (a node owning no resources);
            # there is nothing to admit, and the forward still runs
            return ADMIT_OK, None
        if batch.chunk_ranges:
            walk_of = batch.step_context.walk_of
            ctx.chunk_tokens_after = {
                rid: inp.chunk_total - inp.chunk_start - inp.input_seq_len
                for rid, inp in zip(rids, inputs, strict=True)
                if not inp.is_final_chunk
            }
            ctx.reserve_whole_prefill = PerReqSetting.over(
                ctx.chunk_tokens_after,
                lambda rid: self._chunking.policy(
                    batch.node_name, walk_of(rid),
                ).reserve_whole_prefill,
            )
        # admit reads the step's ctx, so bind it before the sweep rather than
        # in `_drive_step`
        step.set_ctx(ctx)

        if nvtx:
            range_push("engine.admit")
        t0 = phase_start()
        try:
            admit_outcome = self._runner.admit(step)
        finally:
            phase_end("engine.admit", t0)
            if nvtx:
                range_pop()

        if not admit_outcome.ok:
            self._check_follower_refusal(batch, admit_outcome)
            batch.register_admit_error(
                admit_outcome.reason, admit_outcome.failed_resource,
            )
            # A retry prepares the row again, so its length and cached prefix
            # are checked against the pages it then finds, not the ones before.
            for rid in batch.first_chunk_rids:
                self._chunking.release(rid, batch.node_name)
        return admit_outcome, step

    def _check_follower_refusal(
        self, batch: ExecutingBatch, outcome: FullAdmitOutcome,
    ) -> None:
        """Exit when a TP follower refuses, for capacity, a batch past its own
        ``get_max_batch_size``. Rank 0 scheduled it within its cap, so the caps
        differ, and where a cap follows free state, so does the ranks' state.
        Re-queueing or failing the requests would leave rank 0 in the step's
        collectives until the watchdog; the micro-scheduler exits the same way
        on a diverged page trail.
        """
        node = batch.node_name
        if node not in self._tp_follower_nodes or not isinstance(outcome.reason, AllocationFailed):
            return
        walk = batch.step_context.graph_walk
        cap = self.get_max_batch_size(node, walk)
        rows = len(batch.request_ids)
        if cap is not None and rows > cap:
            raise SystemExit(
                f"TP ranks diverged: a follower refused {rows} requests on {node}/{walk} "
                f"that rank 0 scheduled, past this rank's cap of {cap}; their "
                f"{outcome.failed_resource} state differs. {outcome.reason.message}"
            )

    def _maybe_lease_piecewise_regions(
        self, node_name: str, ctx: StepContext, inputs: list[NodeInputs],
    ) -> None:
        """Take each opted-in region's slot, and report it on the context.

        A region still declares, plans and commits its own step — its shape is
        its own, and several regions can share a resource — but the outer
        ``declare_step`` has to know which resources are already spoken for so
        it doesn't declare them a second time. The lease is settled from the
        same batch size and token count the region will resolve at replay, so
        the two agree by construction. A forward that cuts the step and calls
        the region once per part has each call resolve its own bucket.

        Nothing to take when the whole forward replays: the region is baked
        inside that graph and runs no Python, so the outer step owns its work.
        """
        runners = self._submodules[node_name].piecewise_runners
        if not runners or ctx.slot_lease is not None:
            return
        bs = len(inputs)
        total_tokens = sum(inp.input_seq_len for inp in inputs)
        leases = {}
        for label, runner in runners.items():
            # a batch the region refuses runs it eagerly, with no slot
            if not runner.lease_before_step or not runner.can_lease(inputs, ctx.request_ids):
                continue
            lease = runner.lease_slot(bs, total_tokens)
            if lease is not None:
                leases[label] = lease
        if leases:
            ctx.set_piecewise_leases(leases)

    def _drive_step(
        self,
        batch: ExecutingBatch,
        submodule_mgmt: SubmoduleManagement,
        request_ids: list[str],
        inputs: list[NodeInputs],
        req_info: Mapping[str, CurrentForwardPassInfo],
        ctx: StepContext,
        lease: SlotLease | None,
        running_batched: bool,
        step: SubmoduleStep | None,
        set_launch: bool,
    ) -> tuple[dict | None, SubmoduleStep | None]:
        """declare → admit → plan → preprocess → forward → commit for one forward.

        ``request_ids`` are the real rids (for admit-fail / collect); the model
        runs over ``ctx.request_ids`` (padded under a lease). Returns
        ``(raw_outputs, step)``; ``raw_outputs`` is None when admit failed.
        """
        nvtx = self._enable_nvtx

        if step is not None:
            if lease is not None and step.cg_key_info != lease.bucket.cg_key_info:
                # The slot was leased from `cg_key_info` before the step was
                # declared. If the two disagree the replay runs a graph that
                # was planned for a different declaration — silently wrong
                # output, so fail here instead. Derive both from one place.
                raise RuntimeError(
                    f"{batch.node_name}: leased {lease.bucket} but the step "
                    f"declares cg_key_info={step.cg_key_info!r}; "
                    "cg_key_info() and declare_step disagree"
                )
            step.set_ctx(ctx)
            # before any copy this plan issues, the resident stage's included
            self._order_after_pre_plans()
            # promoted and inline plans per resource, apart
            plan_phase = "res.plan" if batch.preplan_event is not None else "res.plan_fresh"
            if ctx.resident is not None:
                ctx.plan_phase = plan_phase
                t0 = phase_start()
                ctx.resident.plan(step, ctx)
                phase_end(f"{plan_phase}.resident", t0)

            # Admit was already done, can move on straight to plan
            if nvtx:
                # promoted = a pre-plan was consumed; fresh = planned inline
                range_push(
                    "engine.plan.promoted" if batch.preplan_event is not None
                    else "engine.plan.fresh"
                )
            t0 = phase_start()
            try:
                self._runner.plan(step, plan_phase)
            finally:
                phase_end(
                    "engine.plan.promoted" if batch.preplan_event is not None
                    else "engine.plan.fresh",
                    t0,
                )
                if nvtx:
                    range_pop()

        try:
            if step is not None:
                step.begin_calls()
            return self._forward_and_commit(
                batch, submodule_mgmt, request_ids, inputs, req_info, ctx, lease, running_batched, step, set_launch,
            )
        finally:
            if step is not None:
                step.end_calls()

    def _forward_and_commit(
        self,
        batch: ExecutingBatch,
        submodule_mgmt: SubmoduleManagement,
        request_ids: list[str],
        inputs: list[NodeInputs],
        req_info: Mapping[str, CurrentForwardPassInfo],
        ctx: StepContext,
        lease: SlotLease | None,
        running_batched: bool,
        step: SubmoduleStep | None,
        set_launch: bool,
    ) -> tuple[dict | None, SubmoduleStep | None]:
        """preprocess → forward → after_forward → commit, with the step's handles open."""
        nvtx = self._enable_nvtx
        cg_runner = submodule_mgmt.accelerator_graph_runner
        submodule = submodule_mgmt.submodule
        rids = list(ctx.padded_request_ids)

        laps = PhaseLaps("engine.")
        engine_inputs = ModelInputsFromEngine(
            request_ids=rids,
            per_request_info=req_info,
            resources=submodule_mgmt.resources,
            piecewise_runners=submodule_mgmt.piecewise_runners,
            piecewise_leases=ctx.piecewise_leases,
            captured=lease is not None,
            # `inputs` is padded after the real rows under a lease
            real_seq_len=sum(inp.input_seq_len for inp in inputs[:len(request_ids)]),
            step=step,
            per_request_input_metadata=batch.per_request_input_metadata,
        )
        laps.lap("engine_inputs")
        if nvtx:
            range_push("engine.preprocess")
        t0 = phase_start()
        try:
            preprocessed = submodule.preprocess(
                ctx.graph_walk, engine_inputs=engine_inputs, inputs=inputs,
            )
        finally:
            phase_end("engine.preprocess", t0)
            if nvtx:
                range_pop()

        if self._enable_profile and batch.exec_timings.fwd_start is None:
            batch.exec_timings.fwd_start = time.perf_counter()
        # The waiter is released inside the forward, immediately before the
        # launch that drops the GIL — not here, which is still several GIL-held
        # staging copies away from it.
        release_event = batch.launch_started_event if set_launch else None
        if nvtx:
            # the launch/enqueue span, not the GPU work: `synchronize=True`
            # here would drain the stream and destroy the overlap
            range_push("engine.forward")
        t0 = phase_start()
        try:
            # eager, compiled (its first call traces under it too) or replayed
            with fp32_precision_scope(submodule_mgmt.fp32_precision):
                raw = self._forward(
                    batch, submodule_mgmt, cg_runner, engine_inputs, preprocessed,
                    lease, running_batched, request_ids, release_event,
                )
        finally:
            phase_end("engine.forward", t0)
            if nvtx:
                range_pop()

        if submodule_mgmt.after_forward is not None:
            # Before the step's checks and commit, with its handles open, and before `commit_done`, which lets the
            # plan thread pre-plan the next step and replace the addressing these state calls read.
            if nvtx:
                range_push("engine.after_forward")
            t0 = phase_start()
            try:
                submodule_mgmt.after_forward(
                    raw,
                    {rid: req_info[rid] for rid in request_ids},
                    list(inputs[:len(request_ids)]),
                    piecewise_runners=submodule_mgmt.piecewise_runners,
                )
            finally:
                phase_end("engine.after_forward", t0)
                if nvtx:
                    range_pop()

        if step is not None:
            step.check_calls()
            if nvtx:
                range_push("engine.commit")
            t0 = phase_start()
            try:
                # The handles first: a verify step's correction must be held before the pool's commit clears the
                # step's in-flight mark, which lets an offload claim the stream (or a TP follower replay one) at the
                # length the correction moves.
                step.commit_calls()
                self._runner.commit(step)
                batch.committed = step
                for declared in step.state.values():
                    if isinstance(declared, SampleStep) and declared.kept_rows is not None:
                        batch.discarded_rids.update(set(ctx.request_ids) - declared.kept_rows)
                if submodule_mgmt.resident is not None:
                    submodule_mgmt.resident.commit(step, ctx)
                else:
                    # a node sharing a resident node's resources moves its rows on the host
                    for planner in self._foreign_planners.get(batch.node_name, ()):
                        planner.note_foreign_step(step, ctx)
            finally:
                phase_end("engine.commit", t0)
                if nvtx:
                    range_pop()
        return raw, step

    def _forward(
        self,
        batch: ExecutingBatch,
        submodule_mgmt: SubmoduleManagement,
        cg_runner,
        engine_inputs: ModelInputsFromEngine,
        preprocessed: dict[str, Any],
        lease: SlotLease | None,
        running_batched: bool,
        request_ids: list[str],
        release_event: "threading.Event | None" = None,
    ) -> BatchedModelOutput:
        """Replay the leased slot, or run the eager forward.

        ``release_event`` is set as late as possible before the call that drops
        the GIL — the replay, or the submodule forward on the eager path."""
        graph_walk = batch.step_context.graph_walk
        if lease is not None:
            ctx = batch.step_context
            if ctx.resident is not None:
                ctx.resident.flush(ctx.resident_plan)
            out = cg_runner.run_forward(
                lease, preprocessed,
                plan_done_event=batch.preplan_event,
                launch_started_event=release_event,
            )
            return cg_runner.repeat(lease, out, ctx.repeats) if submodule_mgmt.may_repeat or ctx.repeats != 1 else out
        if release_event is not None:
            release_event.set()
        if running_batched:
            return BatchedModelOutput.coerce(
                submodule_mgmt.forward_batched(
                    graph_walk, engine_inputs=engine_inputs, **preprocessed
                )
            )
        assert len(request_ids) == 1, (
            "the unbatched forward takes one request; batch of "
            f"{len(request_ids)} needs running_batched"
        )
        out = submodule_mgmt.forward(
            graph_walk, engine_inputs=engine_inputs, **preprocessed
        )
        if isinstance(out, BatchedModelOutput):
            return out
        return BatchedModelOutput.coerce({request_ids[0]: out})

    def postprocess_batch(
        self, batch: ExecutingBatch, outputs: BatchedModelOutput,
    ) -> None:
        """Per-rid ``submodule.postprocess``, e.g. the non-capturable tail of a
        walk whose graph covered only the forward.

        Per-rid like ``prepare_inputs``: a raise fails that request and leaves
        the rest of the batch to route normally.
        """
        if self._enable_nvtx:
            range_push("engine.postprocess")
        t0 = phase_start()
        try:
            self._postprocess_batch(batch, outputs)
        finally:
            phase_end("engine.postprocess", t0)
            if self._enable_nvtx:
                range_pop()

    def _postprocess_batch(
        self, batch: ExecutingBatch, outputs: BatchedModelOutput,
    ) -> None:
        submodule = self._submodules[batch.node_name].submodule
        failed = batch.failed_requests
        for rid, node_inputs in zip(batch.request_ids, batch.inputs, strict=True):
            if failed and rid in failed:
                # its per-request forward raised: nothing to finish, and a
                # second raise here would replace the error the client gets
                continue
            try:
                submodule.postprocess(
                    request_id=rid,
                    request_info=batch.per_request_info_wrapped[rid],
                    outputs=outputs.get(rid, {}),
                    inputs=node_inputs,
                )
            except Exception as error:
                batch.register_failure(rid, error)

    def exec_and_postprocess(
        self, batch: ExecutingBatch
    ) -> BatchedModelOutput:
        """The forward and its per-rid tail, which belong to the same step: a
        walk that captured only its forward finishes in ``postprocess``.

        ``prepare_inputs`` and the stop check stay outside — the worker has to
        place those itself.
        """
        outputs = self.exec(batch)
        laps = PhaseLaps("engine.")
        # A failed admit means no forward ran and every rid's outputs are empty,
        # so the tail has nothing to consume; the worker re-drives the step.
        # A rows-only step has no per-request outputs to finish.
        if batch.admit_error is None:
            if not batch.rows_only:
                self.postprocess_batch(batch, outputs)
            for rid in batch.cached_rids:
                self._runner.complete_cached_walk(rid, batch.node_name, batch.step_context.walk_of(rid))
        laps.lap("tail")
        return outputs

    def get_stop_policies(self, node_name: str, graph_walk: str) -> dict[str, StopPolicy] | None:
        """The node's declared stop policies on ``graph_walk``
        (``NodeSubmodule.get_stop_policies``); None when ``check_stop``
        decides, or the node has no submodule here."""
        mgmt = self._submodules.get(node_name)
        return None if mgmt is None else mgmt.submodule.get_stop_policies(graph_walk)

    def check_stop_for_batch(
        self, batch: ExecutingBatch, outputs: Mapping[str, Mapping[str, list[torch.Tensor]]],
        host_rows: HostRows | None = None,
    ) -> dict[str, set[str]]:
        """Each rid's ``submodule.check_stop``, as rid -> its stops (loop names,
        or ``END_PARTITION``).

        Reads tensor values, so it belongs on the caller's slow-postprocess
        path rather than in ``exec``, where the ``.item()`` / ``.cpu()`` would
        block the GPU thread. Per-rid like the other stages: a raise fails that
        request onto the batch, because letting it escape would abandon the
        check for the rest of the batch and leave their loops running past
        their stop condition.

        With ``host_rows``, ``check_stop_batched`` checks the batch in one call;
        if it raises, the per-request path runs so a failure lands on its own
        request.

        Outputs the check withholds (``StopCheck`` / ``BatchedStopCheck``) go
        on ``batch.withheld_outputs``, for the caller to leave unrouted.
        """
        submodule = self._submodules[batch.node_name].submodule
        if host_rows is not None:
            try:
                batched = submodule.check_stop_batched(
                    batch.request_ids, batch.per_request_info_wrapped, host_rows,
                )
            except Exception:
                logger.debug(
                    "batched check_stop failed (node=%s); checking per request",
                    batch.node_name, exc_info=True,
                )
                batched = None
            if isinstance(batched, BatchedStopCheck):
                if batched.withheld:
                    batch.withheld_outputs = batched.withheld
                return batched.stops
            if batched is not None:
                return batched
        stops: dict[str, set[str]] = {}
        withheld: dict[str, tuple[str, ...]] = {}
        for rid in batch.request_ids:
            rid_outputs = outputs.get(rid)
            if not rid_outputs:
                continue
            try:
                rid_stops = submodule.check_stop(
                    rid, batch.per_request_info_wrapped[rid], rid_outputs
                )
            except Exception as error:
                batch.register_failure(rid, error)
                continue
            if isinstance(rid_stops, StopCheck):
                if rid_stops.withheld:
                    withheld[rid] = rid_stops.withheld
                rid_stops = rid_stops.stops
            if rid_stops:
                stops[rid] = rid_stops
        if withheld:
            batch.withheld_outputs = withheld
        return stops

    def finalize_batch(
        self, batch: ExecutingBatch,
        publish_request_ids: list[int] | None = None,
    ) -> dict[str, dict[str, PublishedInfo]]:
        if self._enable_nvtx:
            range_push("engine.finalize_batch")
        try:
            rids = (
                batch.request_ids if publish_request_ids is None
                else publish_request_ids
            )
            if _LAZY_PUBLISH:
                # Snapshot now, on the gpu thread, so the lengths are this
                # step's; finish in ``materialize_publish`` for the rids whose
                # frame or completion carries the publication.
                batch.publish_snapshots = self._runner.publish_snapshot(
                    rids,
                    node_name=batch.node_name,
                    graph_walk=batch.step_context.graph_walk,
                    request_walks=batch.step_context.request_walks,
                )
                return batch.resource_publish_info
            # Returns rid -> {resource label -> published info}
            published = self._runner.publish(
                rids,
                node_name=batch.node_name,
                graph_walk=batch.step_context.graph_walk,
                request_walks=batch.step_context.request_walks,
            )
            for rid, info in batch.per_request_info.items():
                if rid not in published:
                    continue
                info.update_publish_info(published[rid])
            return published
        finally:
            if self._enable_nvtx:
                range_pop()

    def materialize_publish(
        self, batch: ExecutingBatch, request_ids: list[int],
    ) -> None:
        """Finish the publication ``finalize_batch`` snapshotted, for the rids
        whose frame or completion carries it. Idempotent per rid."""
        snaps = batch.publish_snapshots
        if not snaps:
            return
        todo = [
            rid for rid in request_ids
            if rid in snaps and rid not in batch.resource_publish_info
        ]
        if not todo:
            return
        published = self._runner.publish_from_snapshots(
            snaps, todo,
            node_name=batch.node_name,
            graph_walk=batch.step_context.graph_walk,
            request_walks=batch.step_context.request_walks,
        )
        for rid in todo:
            per_key = published.get(rid) or {}
            batch.resource_publish_info[rid] = per_key
            info = batch.per_request_info.get(rid)
            if info is not None and per_key:
                info.update_publish_info(per_key)

    def stop_growing(self, node_name: str, request_ids: Collection[int]) -> None:
        """`Resource.stop_growing` for requests whose reply on ``node_name`` ended."""
        self._runner.stop_growing(request_ids, node_name)

    def finalize_stopped_requests(
        self,
        batch: ExecutingBatch,
        request_ids: list[int],
    ) -> None:
        """Publish state that must include the last iteration of a stopped loop."""
        # A row that ran nothing this step -- one the prefix cache served whole,
        # or one that declined its final chunk -- has no iteration here to
        # publish, though its loop still stops.
        request_ids = [rid for rid in request_ids if rid in batch.per_request_info]
        if not request_ids:
            return
        published = self._runner.publish_after_stop(
            request_ids,
            node_name=batch.node_name,
            graph_walk=batch.step_context.graph_walk,
            request_walks=batch.step_context.request_walks,
        )
        for rid in request_ids:
            rid_published = published.get(rid, {})
            batch.per_request_info[rid].update_publish_info(rid_published)
            merge_publish_info(
                batch.resource_publish_info.setdefault(rid, {}),
                rid_published,
            )

    def _collect_outputs(
        self,
        submodule_mgmt: SubmoduleManagement,
        lease: SlotLease | None,
        raw_outputs: BatchedModelOutput,
        inputs: list[NodeInputs],
        req_info: Mapping[str, CurrentForwardPassInfo],
        request_ids: list[str],
        step_request_ids: tuple[str, ...],
        graph_walk: str,
        rows_only: bool = False,
    ) -> BatchedModelOutput:
        """Per-rid outputs for the real requests: drop the padding rows and map
        a captured graph's keys back to real ids.

        ``rows_only`` (see ``ExecutingBatch.rows_only``) keeps the row views
        and the stop buffers but builds no per-rid dicts: nothing downstream
        reads them on such a step, and at 128 rows they were a few hundred
        allocations on the gpu thread.

        A captured forward emits its per-rid entries under the slot's padding
        ids (those were the batch at capture time), so entry ``i`` belongs to
        ``request_ids[i]`` on either path.
        """
        submodule = submodule_mgmt.submodule
        if (
            rows_only
            and raw_outputs.check_stop_buffers is not None
            and not raw_outputs.per_rid_outputs
            and not raw_outputs.packed_outputs
            and type(submodule).filter_batched_output
            is NodeSubmodule.filter_batched_output
        ):
            # No clone either: the worker takes the host copy on this thread,
            # on this stream, right behind the step (``HostCopies.stage_host_rows``), so
            # a later replay cannot overwrite the rows first, and nothing else
            # reads them on the device. Padded rows past the real ones ride
            # along and are never read.
            return BatchedModelOutput(
                check_stop_buffers=raw_outputs.check_stop_buffers,
                row_request_ids=tuple(request_ids),
                rows_only=True,
            )
        out_ids = (
            step_request_ids if lease is None
            else submodule_mgmt.accelerator_graph_runner.slot_for(lease).dummy_rids
        )
        outputs: dict[str, NameToTensorList] = {}

        row_clones, row_views = self._merge_per_rid(
            outputs, raw_outputs, request_ids, out_ids, submodule, req_info,
            rows_only=rows_only,
        )
        self._merge_unpacked(
            outputs, raw_outputs, request_ids, submodule,
            inputs[:len(request_ids)], req_info,
        )
        spans = raw_outputs.output_spans
        if spans:
            spans = self._real_spans(submodule, graph_walk, spans, len(request_ids))
        return BatchedModelOutput(
            per_rid_outputs=outputs,
            rows_only=rows_only and not outputs,
            # the stop buffer that is a row output shares its clone: one copy
            # of the sampled tokens per step, not two
            check_stop_buffers=raw_outputs.clone_check_stop_buffers(
                reuse=row_clones,
            ),
            # row i is request_ids[i] as the forward ran them, not the
            # worker's later-rewritten request list
            row_request_ids=tuple(request_ids),
            row_views=row_views,
            output_spans=spans or None,
            span_request_ids=tuple(request_ids) if spans else None,
        )

    @staticmethod
    def _real_spans(
        submodule: NodeSubmodule, graph_walk: str,
        spans: dict[str, torch.Tensor], num_rows: int,
    ) -> dict[str, torch.Tensor]:
        """The step's spans narrowed to its real rows (a replay pads past
        them), refusing a span on an output the walk does not declare and a
        step that spans some declared outputs but not all: the per-request
        path merges one forward's spans into another's by name, so every
        forward on a walk has to return the same names."""
        declared = submodule.spanned_outputs(graph_walk)
        undeclared = spans.keys() - declared
        if undeclared:
            raise ValueError(
                f"{type(submodule).__name__} returned spans for {sorted(undeclared)} "
                f"on walk {graph_walk!r}, which spanned_outputs does not declare"
            )
        missing = declared - spans.keys()
        if missing:
            raise ValueError(
                f"{type(submodule).__name__} returned spans for {sorted(spans)} on walk "
                f"{graph_walk!r} but none for {sorted(missing)}: a step that returns spans "
                f"returns one for every output spanned_outputs declares"
            )
        for name, span in spans.items():
            if span.dim() != 2 or span.shape[1] != 2 or span.shape[0] < num_rows:
                raise ValueError(
                    f"{type(submodule).__name__}: the span of {name!r} is "
                    f"{tuple(span.shape)}, not [{num_rows}, 2]"
                )
        # A view, not a clone: the gpu thread copies the spans to the host on
        # this stream right behind the step, before a later replay can write them.
        return {name: span[:num_rows] for name, span in spans.items()}

    def _merge_per_rid(
        self,
        outputs: dict[str, NameToTensorList],
        raw_outputs: BatchedModelOutput,
        request_ids: list[str],
        out_ids: list[str],
        submodule: NodeSubmodule,
        req_info: Mapping[str, CurrentForwardPassInfo],
        rows_only: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, ...]] | None]:
        """Fold the forward's per-rid entries into ``outputs``.

        ``row_outputs`` are cloned once for the batch and handed out as row
        views; per-rid entries are cloned individually after
        ``filter_batched_output``. A name in both resolves to the per-rid one.
        Returns the row clones so the caller can share them, and on the
        rows-only path the views themselves (name -> views, row i for
        ``request_ids[i]``), which the store describes without reading each.
        """
        row_clones = raw_outputs.clone_row_outputs(len(request_ids))
        # The common decode case: only row outputs, and a submodule that does
        # not filter per request. One ``split`` per output makes every row
        # view in a single call, the same ``tensor[i:i+1]`` views the loop
        # below would slice one at a time, and the per-rid dicts are built
        # without the candidate/from_rows bookkeeping.
        if (
            not raw_outputs.per_rid_outputs
            and type(submodule).filter_batched_output
            is NodeSubmodule.filter_batched_output
        ):
            row_views = {
                name: tensor.split(1)
                for name, tensor in row_clones.items()
                if isinstance(tensor, torch.Tensor) and tensor.dim()
            }
            if row_views and not rows_only:
                for i, rid in enumerate(request_ids):
                    merged = outputs.setdefault(rid, {})
                    for name, views in row_views.items():
                        if i < len(views):
                            merged[name] = [views[i]]
            return row_clones, (row_views or None)
        for i, (rid, out_id) in enumerate(
            zip(request_ids, out_ids, strict=False)
        ):
            rid_out = raw_outputs.get(out_id)
            # names served by a view of the batch clone: don't clone again
            from_rows: set[str] = set()
            candidates: dict[str, Any] = {}
            for name, tensor in row_clones.items():
                if isinstance(tensor, torch.Tensor) and tensor.dim() and (
                    i < tensor.shape[0]
                ):
                    candidates[name] = [tensor[i : i + 1]]
                    from_rows.add(name)
            if isinstance(rid_out, dict):
                for name, value in rid_out.items():
                    candidates[name] = value
                    from_rows.discard(name)
            if not candidates:
                continue
            # captured output keys are fixed for graph compat; the submodule
            # decides which of them this real request should receive
            rid_out = submodule.filter_batched_output(req_info.get(rid), candidates)
            merged = outputs.setdefault(rid, {})
            for key, value in rid_out.items():
                if key in from_rows:
                    merged[key] = value
                elif isinstance(value, list):
                    merged[key] = [t.clone() for t in value]
                elif isinstance(value, torch.Tensor):
                    merged[key] = [value.clone()]
                else:
                    merged[key] = value
        return row_clones, None

    def _merge_unpacked(
        self,
        outputs: dict[str, NameToTensorList],
        raw_outputs: BatchedModelOutput,
        request_ids: list[str],
        submodule: NodeSubmodule,
        real_inputs: list[NodeInputs],
        req_info: Mapping[str, CurrentForwardPassInfo],
    ) -> None:
        """Let the submodule slice any batch-wide packed sentinels.

        A captured region can't do this itself: the per-request slice ends
        depend on the real seq_lens, which only reach it through the plan.
        """
        if (
            not raw_outputs.packed_outputs
            and type(submodule).unpack_packed_outputs
            is NodeSubmodule.unpack_packed_outputs
        ):
            # nothing packed and the base no-op: skip the per-rid lengths
            return
        unpacked = submodule.unpack_packed_outputs(
            static_output=raw_outputs.packed_outputs,
            request_ids=request_ids,
            real_seq_lens=[inp.input_seq_len for inp in real_inputs],
            inputs=real_inputs,
            per_request_info=req_info,
        )
        for rid, rid_out in unpacked.items():
            outputs.setdefault(rid, {}).update(rid_out)


    def splits_by_capture_key(self, node_name: str, graph_walk: str) -> bool:
        """Whether ``capture_group`` can tell this walk's requests apart: the
        submodule opts in and the node captures, the walk's whole forward or
        any piecewise region (a region is not tied to a walk)."""
        submodule_mgmt = self._submodules[node_name]
        if not submodule_mgmt.submodule.split_batches_by_capture_key(graph_walk):
            return False
        if submodule_mgmt.piecewise_runners:
            return True
        cg_runner = submodule_mgmt.accelerator_graph_runner
        return cg_runner is not None and cg_runner.captures_walk(graph_walk)

    def step_capacity(self, node_name: str, graph_walk: str) -> tuple[int, ...] | None:
        return self._submodules[node_name].submodule.step_capacity(graph_walk)

    def step_load(self, node_name: str, graph_walk: str, request_info: CurrentForwardPassInfo) -> tuple[int, ...]:
        return self._submodules[node_name].submodule.step_load(graph_walk, request_info)

    def capture_group(
        self, node_name: str, graph_walk: str, request_id: int,
        request_info: CurrentForwardPassInfo,
        input_metadata: InputMetadata | None = None,
    ) -> Any | None:
        """The capture bucket this one request would replay, by
        ``cg_key_info``; None when the walk has no capture or the submodule
        does not split by it. On a node whose only capture is a piecewise
        region it is a scheduler group, not a bucket.

        A batch spanning two groups matches no capture and runs eager, so the
        scheduler batches each group on its own when the submodule opts in
        (``split_batches_by_capture_key``). ``input_metadata`` is the step's
        input facts the lease will see, e.g. the stream chunk it consumes.
        """
        if not self.splits_by_capture_key(node_name, graph_walk):
            return None
        submodule_mgmt = self._submodules[node_name]
        if input_metadata is None:
            return submodule_mgmt.submodule.cg_key_info(graph_walk, {request_id: request_info})
        return submodule_mgmt.submodule.cg_key_info(
            graph_walk, {request_id: request_info},
            per_request_input_metadata={request_id: input_metadata},
        )

    def _add_split_row_order(self, spec: NodeResourceSpec, nodes: set[str]) -> None:
        """Record the row order ``spec``'s split kernels read (``CombinedSplit``)."""
        for split in spec.combined_splits():
            last = frozenset(split.prefill_walks)
            for node in nodes:
                key = (node, split.combined_walk)
                if self._split_prompt_walks.setdefault(key, last) != last:
                    raise ValueError(
                        f"resource {spec.resource_key!r}: {node!r} splits combined walk "
                        f"{split.combined_walk!r} with prefill walks {sorted(last)}, "
                        f"another resource with {sorted(self._split_prompt_walks[key])}"
                    )

    def order_split_rows(
        self, node_name: str, graph_walk: str, request_ids: list[int],
        request_walks: Mapping[int, str],
    ) -> list[int]:
        """``request_ids`` as a step of ``graph_walk`` runs them: a walk run on
        split kernels takes its prefill walks' rows last, in their order."""
        last = self._split_prompt_walks.get((node_name, graph_walk))
        if last is None:
            return request_ids
        first = [rid for rid in request_ids if request_walks.get(rid) not in last]
        if len(first) == len(request_ids):
            return request_ids
        return first + [rid for rid in request_ids if request_walks.get(rid) in last]

    @staticmethod
    def _max_rows_in_combined(
        resource_key: str,
        nodes: set[str],
        submodules: dict[str, NodeSubmodule],
        model: "Model | None",
    ) -> dict[str, int | None]:
        """Each walk of ``nodes`` to its ``max_rows_in_combined``, one value a
        walk across the nodes a resource serves."""
        if model is None:
            return {}
        caps: dict[str, int | None] = {}
        for walk, graph in model.get_graph_walk_graphs().items():
            for node in sorted(nodes & set(graph.get_nodes())):
                cap = submodules[node].max_rows_in_combined(walk)
                if walk in caps and caps[walk] != cap:
                    raise ValueError(
                        f"resource {resource_key!r}: the nodes it serves cap "
                        f"walk {walk!r} differently in a combined step "
                        f"({caps[walk]} and {cap})"
                    )
                caps[walk] = cap
        return caps

    def get_max_rows_in_combined(self, node_name: str, graph_walk: str) -> int | None:
        """Rows of ``graph_walk`` a step mixing it with another walk may hold."""
        return self._submodules[node_name].submodule.max_rows_in_combined(graph_walk)

    def get_step_order(self, node_name: str, graph_walk: str) -> StepOrder:
        """The submodule's ``step_order`` for ``graph_walk``."""
        return self._submodules[node_name].submodule.step_order(graph_walk)

    def get_max_batch_size(self, node_name: str, graph_walk: str) -> int | None:
        """Most requests this node will take in one step, or None for no cap.

        Two sources: what the submodule says it can batch, and the largest
        batch its captures should take (``max_batch_size_for``) — past it a
        step runs eager, so the scheduler splits instead. Splitting is the scheduler's job, not the
        engine's: the pieces then pipeline like any other batch instead of
        running back to back.
        """
        submodule_mgmt = self._submodules[node_name]
        caps = [submodule_mgmt.submodule.max_batch_size(graph_walk)]
        if submodule_mgmt.capture_runner is not None:
            caps.append(
                submodule_mgmt.capture_runner.max_batch_size_for(graph_walk)
            )
        capped = [cap for cap in caps if cap is not None]
        return min(capped) if capped else None

    def enable_repeats(self, node_name: str, walks: Collection[str]) -> None:
        """Before capture: the deployment asks these walks of the node to repeat,
        which turns on what the node says they need (``enable_repeats``)."""
        mgmt = self._submodules[node_name]
        mgmt.may_repeat = True
        mgmt.submodule.enable_repeats(walks)
        if (loopback := getattr(mgmt.submodule, "device_loopback", None)) is not None:
            mgmt.resources[loopback.sampler].enable_device_loopback_reader()

    def record_tokens(self, batch: ExecutingBatch, host_rows: HostRows, info_of) -> None:
        self._submodules[batch.node_name].submodule.record_tokens(batch.step_context.graph_walk, host_rows, info_of)

    def repeat_refusal(self, node_name: str, graph_walk: str, loop_back: Collection[str]) -> str | None:
        """Why no step of this walk can replay with no host work between, or
        None. After capture: its node must have no ``after_forward``, run the
        walk on resident tables, carry every loop-back signal, and every
        resource must allow it."""
        mgmt = self._submodules[node_name]
        if mgmt.after_forward is not None:
            return "node: its after_forward runs on the host after every forward"
        if mgmt.resident is None or graph_walk not in mgmt.resident.walks:
            return "it doesn't run on resident tables (resident_walks, resident_planning)"
        carries = mgmt.submodule.repeat_carry(graph_walk, loop_back)
        if carries is None:
            return "node: it keeps no device loop-back to carry between replays"
        refusal = mgmt.accelerator_graph_runner.carry_refusal(graph_walk, carries)
        if refusal is None:
            step = mgmt.resident.captured_steps[graph_walk]
            step.ctx.resident = mgmt.resident  # the capture's context; its step is over
            refusal = self._runner.repeat_refusal(step)
        if refusal is None:
            mgmt.accelerator_graph_runner.accept_repeats(graph_walk, carries)
        return refusal

    def batch_cap_varies(self, node_name: str, graph_walk: str) -> bool:
        """Whether this walk's ``get_max_batch_size`` can move between passes."""
        return self._submodules[node_name].submodule.batch_cap_varies(graph_walk)

    def get_max_batch_tokens(self, node_name: str, graph_walk: str) -> int | None:
        return self._chunking.max_batch_tokens(node_name, graph_walk)

    def configure_chunking(self, model: "Model", model_config: Mapping[str, Any]) -> frozenset[str]:
        """`ChunkingManagement.configure` on this engine's nodes, once the caches are open
        (`_check_chunk_alignment`). Returns the nodes it runs whole under SP."""
        off = self._chunking.configure(model, model_config)
        self._check_chunk_alignment()
        return off

    def _check_chunk_alignment(self) -> None:
        """Refuse a budget under its node's `chunk_alignment`, and warn under three of
        them: a cut chunk is a whole number of alignments, so every cut would run past
        a smaller budget, and up to an alignment less one of each step goes unused."""
        for (node, walk), budget in sorted(self._chunking.cut_budgets().items()):
            if node not in self._submodules:
                continue
            align = self.chunk_alignment(node)
            if budget < align:
                raise ValueError(
                    f"max_batch_tokens for {node}/{walk}: {budget} is under the {align}-token chunk "
                    f"alignment {node}'s resources declare (`Resource.chunk_alignment`), so every cut "
                    f"chunk would run over it; set at least {align}"
                )
            if budget < 3 * align:
                logger.warning(
                    "max_batch_tokens for %s/%s: %d is under three %d-token chunk alignments; a cut "
                    "chunk is a multiple of %d tokens, so up to %d of a step's budget can go unused",
                    node, walk, budget, align, align, align - 1,
                )

    def min_chunk_tokens(self, budget: int, align: int = 1) -> int:
        return self._chunking.min_chunk_tokens(budget, align)

    def chunk_alignment(self, node_name: str) -> int:
        """What a cut chunk of a ``node_name`` row is a multiple of: the alignments its
        resources declare (`Resource.chunk_alignment`). Set once the caches are open."""
        align = self._chunk_alignment.get(node_name)
        if align is None:
            mgmt = self._submodules.get(node_name)
            align = math.lcm(1, *(r.chunk_alignment for r in mgmt.resources.values())) if mgmt else 1
            self._chunk_alignment[node_name] = align
        return align

    def unaligned_rows(self, node_name: str, rids: Collection[int]) -> frozenset[int]:
        """Those of ``rids`` whose cut chunks on ``node_name`` `chunk_alignment` doesn't bind:
        no resource that declares one keeps their state at a chunk end
        (`Resource.unaligned_rows`). Asked after the rows' prefix probe."""
        rows = frozenset(rids)
        for resource in self._submodules[node_name].resources.values():
            if resource.chunk_alignment > 1:
                rows &= frozenset(resource.unaligned_rows(rows))
        return rows

    def walk_token_caps(self, node_name: str, graph_walk: str) -> dict[str, int] | None:
        return self._chunking.walk_caps(node_name, graph_walk)

    def supports_chunked_prefill(self, node_name: str, graph_walk: str) -> bool:
        return self._chunking.chunkable(node_name, graph_walk)

    def declares_input_sequence_len(self, node_name: str) -> bool:
        """Whether the node's submodule reports row lengths before prepare."""
        impl = type(self._submodules[node_name].submodule).get_input_sequence_len
        return impl is not NodeSubmodule.get_input_sequence_len

    def input_sequence_len(
        self, node_name: str, graph_walk: str,
        request_info: CurrentForwardPassInfo, inputs: NameToTensorList,
        rid: int | None = None,
    ) -> InputSeqLenInfo | None:
        """A row's length; a chunkable keyed row's leaves out the prefix the
        cache holds, which ``rid``'s lease keeps until its first chunk applies it.
        A row the cache holds whole measures 0, so the budget never cuts it and
        prepare serves it (`_skip_cached_prefix`): a chunk cut from 0 would
        write over the lease the walks before it were served from.

        Above one rank the probe answers only from rank 0's lease, so rank 0
        takes it here, for the step that runs the row to send. A row the step
        leaves out gives it back (`give_back_cached_prefix`)."""
        submodule = self._submodules[node_name].submodule
        info = submodule.get_input_sequence_len(graph_walk, request_info, inputs)
        if info is None or rid is None:
            return info
        return self.unserved_len(node_name, graph_walk, request_info, rid, info.seq_len, info.seq_len, lease=True)

    def next_step_len(
        self, node_name: str, graph_walk: str, request_info: CurrentForwardPassInfo, rid: int,
    ) -> int | None:
        """What `input_sequence_len` will measure ``rid``'s next step of ``graph_walk`` at, known before the
        step's inputs exist from the layout the request came with. None where no resource of the node has it.
        Only at one rank does it leave out the cached prefix: above one, the probe answers only from a lease,
        which this doesn't take, so the row measures whole."""
        lens = {r.next_step_len(rid, node_name, graph_walk) for r in self._submodules[node_name].resources.values()}
        lens.discard(None)
        if len(lens) != 1:
            return None
        length = lens.pop()
        return self.unserved_len(node_name, graph_walk, request_info, rid, length, length).seq_len

    def unserved_len(
        self, node_name: str, graph_walk: str, request_info: CurrentForwardPassInfo, rid: int,
        length: int, end: int, lease: bool = False,
    ) -> InputSeqLenInfo:
        """The tokens up to ``end`` of ``rid``'s ``length``-token row, as `input_sequence_len` measures them. A
        rebuild of a prompt mid-prefill writes only the tokens before ``end``. ``lease``: rank 0 of a TP instance
        takes the row's lease first (`input_sequence_len`); a rebuild's step takes its own as it is sent."""
        policy = self._chunking.policy(node_name, graph_walk)
        if (
            graph_walk not in self._keyed_walks.get(node_name, ())
            # the manager's, not the policy's: a walk the deployment does not
            # chunk is never cut, so it starts at its first token
            or not self._chunking.chunkable(node_name, graph_walk)
            or (policy.reuses_cached_prefix is not None
                and not policy.reuses_cached_prefix(request_info))
        ):
            return InputSeqLenInfo(end)
        leads = lease and node_name in self._tp_leader_nodes
        if leads:
            self._runner.lease_cached_prefix(rid, node_name, graph_walk)
        prefix = self._runner.resolve_cached_prefix(
            rid, node_name, graph_walk, _MeasuredRow(length),
        )
        matched = min(prefix.tokens if prefix is not None else 0, end)
        if matched <= 0 and leads:
            # cut from 0, the row holds nothing while it waits; its first chunk declines
            # whatever its send leases
            self._runner.release_cached_prefix(rid, node_name, graph_walk)
        return InputSeqLenInfo(end - matched, cached_prefix=matched)

    def give_back_cached_prefix(self, node_name: str, rid: int, graph_walk: str) -> bool:
        """For a row measured past a cached prefix that its step left out. On rank 0 of a TP
        instance, give back the lease `input_sequence_len` took and return True: the step that
        takes the row measures it again. Held while the row waits, the lease would pin pages on
        rank 0 alone, and the ranks would evict apart. Elsewhere the lease waits with the row."""
        if node_name not in self._tp_leader_nodes:
            return False
        self._runner.release_cached_prefix(rid, node_name, graph_walk)
        return True

    def check_ready(
        self, node_name: str, request_id: str,
        request_info: CurrentForwardPassInfo,
        allow_reload: bool = True,
    ) -> FullAdmitOutcome:
        """Whether this node can run the request now.

        The node's resources admit the request first, a returning one
        included, and it is ``queued`` until they do. An offloaded request is
        then brought back; it stays not-ready until that fits, which is the
        scheduler's cue to run something else (and, on OOM, to evict). Then each
        resource takes in whatever the request published elsewhere — a KV
        transfer from a prefill worker, say — and reports whether that has
        landed.

        A dropped request is not ready: the caller rebuilds it from its token
        ids.

        The outcome, not a bool: a resource can report the request
        unservable (``AdmitRuntimeError``), and the caller has to fail it
        rather than scan it again forever.
        """
        waits = self.admit_request(node_name, request_id, request_info)
        if waits is not None:
            return waits
        residency = self.residency(node_name, request_id)
        if residency is Residency.DROPPED:
            return FULL_ADMIT_REBUILD if allow_reload else FULL_ADMIT_NOT_READY
        if residency is Residency.ON_HOST:
            if not allow_reload:
                return FULL_ADMIT_NOT_READY
            if not self.reload_request(node_name, request_id):
                return FULL_ADMIT_NOT_READY
        return self._runner.admit_retrieve(
            rid=request_id, node_name=node_name,
            graph_walk=request_info.graph_walk,
            published=request_info.resource_publish_info,
        )

    def admit_request(
        self, node_name: str, request_id: str, request_info: CurrentForwardPassInfo,
    ) -> FullAdmitOutcome | None:
        """None once the node's resources have admitted the request, else why it waits or fails; see
        `StepRunner.admit_request`."""
        return self._runner.admit_request(
            request_id, node_name, request_info.graph_walk, request_info.resource_publish_info,
        )

    def admit_waiting(
        self, published_of: Callable[[str, str], Mapping[str, PublishedInfo] | None],
    ) -> list[tuple[str, str]]:
        """The (node, rid) pairs admitted since `check_ready` answered them ``queued``; see
        `Admission.admit_waiting`."""
        return self._runner.admit_waiting(published_of)

    def reserve_replay_slot(self, batch: ExecutingBatch) -> SlotLease | None:
        """Lease the slot this batch will replay on, before it is dispatched.

        Reserving up front is what puts pre-plan(N+1) and replay(N) on
        different slots. No captured graph for the batch's shape leaves the
        lease unset, i.e. the step runs eager.

        A batch that hasn't been through ``prepare_inputs`` has no token count
        yet, so only a batched capture can serve it — see
        ``CudaGraphRunner.select_batched_bucket``.
        """
        submodule_mgmt = self._submodules[batch.node_name]

        if batch.slot is None:
            batch.set_slot(submodule_mgmt.lease_slot())

        # The resources this batch's rows let run lean. An eager step runs them lean
        # as they are; a lease runs whatever its bucket was captured with.
        lean = submodule_mgmt.lean_of(batch.request_ids)
        ctx = batch.step_context
        ctx.lean = lean
        cg_runner = submodule_mgmt.accelerator_graph_runner
        if cg_runner is None:
            return None
        for resource in submodule_mgmt.replay_checks:
            if not resource.can_replay_step(ctx.graph_walk, batch.inputs):
                return None
        # Which of the walk's captures this batch belongs to. The engine can't
        # derive it — what separates two captures of one walk is the model's
        # business (bagel: guidance on/off) — and the lease is taken before the
        # step is declared, so the submodule is asked directly. It answers from
        # the same per-request facts its `declare_step` stamps on the step.
        key = submodule_mgmt.submodule.cg_key_info(
            batch.step_context.graph_walk, batch.per_request_info_wrapped,
            per_request_input_metadata=batch.per_request_input_metadata,
        )
        num_tokens = (
            None if batch.inputs is None
            else sum(inp.input_seq_len for inp in batch.inputs)
        )
        # the tightest plain bucket, or its leanest captured twin this batch allows;
        # every resource checks its rows again at plan
        lease = cg_runner.lease_slot(
            graph_walk=ctx.graph_walk, bs=len(batch.request_ids),
            slot=batch.slot, num_tokens=num_tokens, cg_key_info=key,
            lean=submodule_mgmt.lean_candidates(lean) if lean else (),
        )
        batch.cg_key_info = key
        planner = submodule_mgmt.resident
        ctx.resident = planner if lease is not None and planner is not None and planner.covers(lease.bucket) else None
        ctx.resident_plan = None
        if lease is not None:
            batch.lease_slot(lease)
            ctx.force_prefill = cg_runner.is_packed(lease)
            ctx.lean = lease.bucket.lean
        return lease

    def can_pre_plan(self, node_name: str) -> bool:
        """Whether pre-planning this node could stage anything at all.

        A node with no pre-planning resource has nothing to stage: its step
        declaration is empty, so `pre_plan_for_batch` is guaranteed to bail.
        Asked BEFORE the plan thread waits on the previous batch's commit, so
        a stateless node does not pay that wait to reach a foregone conclusion.
        """
        mgmt = self._submodules.get(node_name)
        if mgmt is None or mgmt.accelerator_graph_runner is None:
            return False
        return any(r.supports_preplan for r in mgmt.resources.values())

    def speculative_input_seq_len(
        self, node_name: str, graph_walk: str,
        fwd_info: CurrentForwardPassInfo | None, prev_seq_len: int,
    ) -> int | None:
        return self._submodules[node_name].submodule.speculative_input_seq_len(
            graph_walk, fwd_info, prev_seq_len,
        )

    def pre_plan_for_batch(self, batch: ExecutingBatch) -> bool:
        """Admit and plan the pre-planning resources a step ahead.

        Worth doing only under a lease: the reserved slot is not the one the
        in-flight replay reads, so this can write its plan buffers on the plan
        stream while that replay runs. ``exec`` then re-drives the full sweep,
        where each pre-planned resource promotes what was staged here, and the
        replay waits on the event recorded here.

        An unprepared batch declares its step over the capture config's inputs
        for the leased bucket, which is why the lease had to come from a
        batched capture. That step is not cached: ``exec`` re-declares it over
        the real inputs.

        TODO: pre-planning a packed capture (and chunked prefill) needs the
        real token counts here, i.e. ``prepare_inputs`` run ahead of the
        forward. That needs every submodule's ``prepare_inputs`` to be
        async-safe — no ``.item()`` on a tensor the in-flight step is still
        producing — which some are not (e.g. qwen3_tts).
        ``ExecutingBatch.outputs_ready`` is the hook for it.

        Returns False when nothing was planned ahead, in which case ``exec``
        plans inline.
        """
        submodule_mgmt = self._submodules[batch.node_name]
        cg_runner = submodule_mgmt.accelerator_graph_runner
        lease = batch.step_context.slot_lease
        if cg_runner is None or lease is None:
            return False
        if self._enable_nvtx:
            range_push(f"engine.pre_plan.bs{len(batch.request_ids)}")
        try:
            return self._pre_plan_for_batch(batch, submodule_mgmt, cg_runner, lease)
        finally:
            if self._enable_nvtx:
                range_pop()

    def _pre_plan_for_batch(
        self, batch: ExecutingBatch, submodule_mgmt: SubmoduleManagement,
        cg_runner, lease: SlotLease,
    ) -> bool:

        laps = PhaseLaps("engine.pre_plan.")
        # Declare-only, so the unprepared case takes the bucket's shared
        # template rows rather than cloning a fresh set per pre-plan.
        inputs = (
            cg_runner.declare_inputs_for(lease)
            if batch.inputs is None
            else cg_runner.pad_inputs(lease, batch.inputs, uniform=batch.uniform_inputs)
        )
        batch.step_context.set_padded_rids(
            cg_runner.step_ids(lease, batch.request_ids)
        )
        laps.lap("pad")
        t0 = phase_start()
        step = engine_step(
            submodule_mgmt.submodule,
            graph_walk=batch.step_context.graph_walk,
            request_ids=batch.step_context.padded_request_ids,
            inputs=inputs,
            slot_lease=lease,
            per_request_info=batch.per_request_info,
        )
        phase_end("engine.pre_declare", t0)
        if step is None:
            return False
        if batch.inputs is not None or (
            not submodule_mgmt.piecewise_runners
            and submodule_mgmt.submodule.step_is_input_free(
                batch.step_context.graph_walk,
            )
        ):
            # exec drives this step as declared here, and its admit skips
            # the resources pre_admit covered
            batch.step = step

        batch.step_context.is_preplan = True
        step.set_ctx(batch.step_context)
        try:
            t0 = phase_start()
            admit_outcome = self._runner.pre_admit(step)
            phase_end("engine.pre_admit", t0)
            if not admit_outcome.ok:
                # exec re-drives the step and reports the failure from there
                self.reset_pre_plan_for_batch(batch)
                return False
            stream = cg_runner.plan_stream()
            ctx = batch.step_context
            event = torch.Event(device=self._device)
            try:
                with stream if stream is not None else nullcontext():
                    self._order_after_pre_plans()
                    # A raise here takes what a raise from `pre_plan` below takes:
                    # `StepExecutor._preplan_spec` resets the pre-plan, whose reservation
                    # stays with its streams for exec's admit to find.
                    if ctx.resident is not None:
                        ctx.plan_phase = "res.pre_plan"
                        t0 = phase_start()
                        ctx.resident.plan(step, ctx)
                        phase_end("res.pre_plan.resident", t0)
                    self._runner.pre_plan(step)
            finally:
                # recorded even when the plan raised: its copies are in flight
                event.record(stream)
                self._pre_plan_done[batch.node_name] = event
            laps.skip()
            batch.preplan_event = event
            batch.preplanned_rids = tuple(batch.request_ids)
            laps.lap("event")
        finally:
            batch.step_context.is_preplan = False
        return True

    def _order_after_pre_plans(self) -> None:
        """Order the current stream after every copy a pre-plan has issued.

        Resources skip a copy into a slot's buffer that already holds the
        bytes (``H2DMirror``, ``_SlotBuffer.zero_prefix``), recorded when the
        copy is issued. A pre-plan's copy runs on its node's plan stream, and
        the pre-plan may be dropped before its batch runs, so nothing else
        orders a later step that skips its own copy, or overwrites the buffer,
        after it. Every plan stream is waited on, not just this node's: nodes
        can share a resource and its slot buffers."""
        events = tuple(self._pre_plan_done.values())
        if events:
            stream = torch.accelerator.current_stream(self._device)
            for event in events:
                stream.wait_event(event)

    def preplan_is_stale(self, batch: ExecutingBatch) -> bool:
        """Whether the staged plan no longer describes this batch."""
        return (
            batch.preplanned_rids is not None
            and batch.preplanned_rids != tuple(batch.request_ids)
        )

    def reset_pre_plan_for_batch(self, batch: ExecutingBatch | None = None) -> None:
        """Drop planned-ahead state, e.g. when its batch never dispatched.

        The resources hold the plan itself. The batch keeps whatever
        ``prepare_inputs`` produced — only the plan is redone — but the leased
        slot's padding rows are returned so their pages aren't left attributed
        to a step that never ran.
        """
        if batch is not None:
            if batch.preplanned_rids is not None and self._enable_nvtx:
                # a discarded pre-plan falls back to inline plan; mark it so the
                # cost is visible next to the nvtx ranges
                mark(f"engine.preplan_discarded.{batch.node_name}")
            batch.preplan_event = None
            batch.preplanned_rids = None
            # The step was declared over the rows the pre-plan saw: template
            # rows for an unprepared batch, or a request set that has since
            # lost rows to prepare_inputs (preplan_is_stale). Either way exec
            # declares and admits again over the batch as it stands now; a
            # kept step would go to admit unchecked.
            batch.step = None
            lease = batch.step_context.slot_lease
            cg_runner = self._submodules[batch.node_name].accelerator_graph_runner
            if lease is not None and cg_runner is not None:
                cg_runner.release(lease, len(batch.request_ids))
        # through the runner, so its record of the staged step goes too
        self._runner.clear_preplan()

    # ── Eviction ────────────────────────────────────────────────────────
    #
    # Which requests exist, how recently each ran, and when to reclaim are the
    # worker's; the resources only move their own state. A node's resources
    # are reclaimed together, so a request is either resident or not.

    def evictable(self, node_name: str, resources: "Collection[str] | None" = None) -> bool:
        """Whether offloading a request can free anything on ``node_name``, or, given
        ``resources``, anything of those (a LoRA pool, say, never evicts)."""
        owned = self._submodules[node_name].resources
        return any(
            resource.supports_eviction
            for key, resource in owned.items()
            if resources is None or key in resources
        )

    def residency(self, node_name: str, request_id: str) -> Residency:
        """The furthest from the device that any of the node's resources holds the request."""
        return max(
            (resource.residency(request_id) for resource in self._submodules[node_name].resources.values()),
            default=Residency.RESIDENT,
        )

    def in_step(self, node_name: str, request_id: int) -> bool:
        """Whether a step or a read in flight holds the request's pages in a paged KV cache of the node."""
        return any(kv.cache.in_step(request_id) for kv in self.paged_kv_caches() if node_name in kv.nodes)

    def newer_than(self, request_id: int) -> list[str] | None:
        """The requests the conductor numbered after the request, newest first; see `Admission.newer_than`."""
        return self._runner.newer_than(request_id)

    def older_than(self, request_id: int) -> list[str]:
        """The requests the conductor numbered before the request, newest first (`Admission.older_than`)."""
        return self._runner.older_than(request_id)

    def refusals(self) -> "list[Refusal]":
        """The waiting requests that didn't fit, oldest first, as `Admission.refusals` gives them."""
        return self._runner.refusals()

    def readmit_request(self, node_name: str, request_id: int) -> None:
        """Ask the node's resources again for the request, which then waits until they fit it, as
        `Admission.readmit` says."""
        self._runner.readmit(request_id, node_name)

    def drop_request(self, node_name: str, request_id: int, tokens: int) -> int:
        """Discard the request's state on this node that can be recomputed from
        the ``tokens`` token ids its rebuild writes, and return the pages freed. Rank 0
        journals ``tokens`` for its followers to drop with."""
        # check every resource before dropping any, so a refusal changes nothing,
        # as `reload_request` checks `can_reload`
        refusal = self.drop_refusal(node_name, request_id, tokens)
        if refusal is not None:
            raise RuntimeError(refusal)
        # before the drop, so the moves the pools journal as it frees room come after it
        if node_name in self._tp_leader_nodes:
            self._journal(MoveKind.DROP, request_id, tokens, node=node_name)
        freed = sum(resource.drop(request_id, tokens) for resource in self._submodules[node_name].resources.values())
        self._runner.readmit(request_id, node_name)
        return freed

    def drop_refusal(self, node_name: str, request_id: int, tokens: int) -> str | None:
        """Why `drop_request` would refuse the request on this node, or None."""
        for resource in self._submodules[node_name].resources.values():
            refusal = resource.check_drop(request_id, tokens)
            if refusal is not None:
                return refusal
        return None

    def prepare_rebuild(self, node_name: str, request_id: int, rebuild: Rebuild) -> None:
        """Tell each of the node's resources what the dropped request's rebuild row writes."""
        for resource in self._submodules[node_name].resources.values():
            resource.prepare_rebuild(request_id, rebuild)

    def land_rebuild(self, node_name: str, request_id: int) -> None:
        """Make the dropped request resident again, once its rebuild row has run. On a TP follower the rebuild lands
        when the follower replays rank 0's LAND move, so every rank lands it between the same two of rank 0's steps."""
        if node_name in self._tp_follower_nodes:
            return
        self._land_rebuild(node_name, request_id)
        if node_name in self._tp_leader_nodes:
            self._journal(MoveKind.LAND, request_id, node=node_name)

    def keeps_no_ids(self, node_name: str, request_id: int) -> None:
        """Rank 0 journals that its pool couldn't hold the request's log on the node, ahead of any move of the request,
        so each follower gives back the room it took and admits the request as rank 0 does."""
        if node_name in self._tp_leader_nodes:
            self._journal(MoveKind.FORGET, request_id, node=node_name)

    def _land_rebuild(self, node_name: str, request_id: int) -> None:
        for resource in self._submodules[node_name].resources.values():
            resource.land_rebuild(request_id)

    def offload_request(self, node_name: str, request_id: int) -> int:
        """Move the request off-device across this node's resources.

        Returns what was reclaimed, in whatever each resource counts (pages,
        today); 0 means nothing moved and the caller should pick another
        victim. A victim `KVAdmission.preempt` chose is the exception: it can
        move with 0 reclaimed.
        """
        if node_name in self._tp_follower_nodes:
            # Rank 0 decides what this instance evicts, and its decision arrives
            # as a resident-set delta. TP followers can deadlock if they are not
            # given a single source of truth for eviction.
            return 0
        at = len(self._resident_delta) if node_name in self._tp_leader_nodes else None
        freed = sum(
            resource.offload(request_id)
            for resource in self._submodules[node_name].resources.values()
            if resource.supports_eviction
        )
        # a victim can be offloaded without freeing a page
        moved = freed > 0 or self.residency(node_name, request_id) is Residency.ON_HOST
        if moved:
            self._release_resident_slot(node_name, request_id)
            if node_name in self._tp_leader_nodes:
                self._journal(MoveKind.OFFLOAD, request_id, node=node_name, at=at)
        self._runner.readmit(request_id, node_name)
        return freed

    def _release_resident_slot(self, node_name: str, request_id: int) -> None:
        """An offloaded request needs no slot: a reload is written whole anyway.
        On every planner holding tables of the node's resources, not only the
        node's own: a node sharing a resident node's pool, without a planner of
        its own, can offload that node's requests (eviction picks victims
        worker-wide), and the row would still name the freed pages."""
        planners = {self._submodules[node_name].resident}
        planners.update(self._resource_planners.get(key) for key in self._submodules[node_name].resources)
        for planner in planners - {None}:
            planner.release(request_id)

    def reload_request(self, node_name: str, request_id: int) -> bool:
        """Bring it back. False when any resource can't fit it yet, in which
        case the request stays offloaded and the caller retries later."""
        if node_name in self._tp_follower_nodes:
            # Same rule the other way round: a reload spends the pages an
            # eviction freed, so it is just as much rank 0's call. Not ready here
            # until the delta says so.
            return False
        offloaded = [
            resource
            for resource in self._submodules[node_name].resources.values()
            if resource.supports_eviction and resource.residency(request_id) is Residency.ON_HOST
        ]
        # check every resource fits first, so a refusal doesn't reload and re-offload whatever did
        if not all(resource.can_reload(request_id) for resource in offloaded):
            return False
        reloaded: list[Resource] = []
        for resource in offloaded:
            if not resource.reload(request_id):
                # undone, not kept: every page move rank 0 makes is journalled or undone, and a partial one can't be
                for done in reloaded:
                    done.offload(request_id)
                return False
            reloaded.append(resource)
        # Logged at the same level as the eviction in
        # ``Admission._evict`` and as a follower's replay, so
        # the two ranks' resident-set moves can be lined up side by side.
        # A reload only happens after an eviction, so this is not chatty.
        logger.info(
            "Reloaded request %s on %s",
            self._graph_runtime.get_rid_string(request_id), node_name,
        )
        if node_name in self._tp_leader_nodes:
            self._journal(MoveKind.RELOAD, request_id, node=node_name)
        return True

    def _classify_tp_roles(
        self, node_names: set[str], parallel_groups: WorkerParallelGroups,
    ) -> None:
        """Sort this rank's nodes into the ones it leads, follows, or owns alone.

        ``world_size > 1``, not ``> 0``: every node has a world size of at least
        one, so ``> 0`` makes an un-sharded node a "leader" and leaves it
        journalling resident-set moves that nothing ever drains —
        ``take_resident_delta`` is only reached through the TP broadcast, which
        skips un-sharded nodes, so the journal grows for the life of the process.
        """
        sharded = {
            node for node in node_names
            if parallel_groups.get_instance_world_size_for_node(node) > 1
        }
        self._tp_leader_nodes = {
            node for node in sharded
            if parallel_groups.get_instance_rank_for_node(node) == 0
        }
        self._tp_follower_nodes = sharded - self._tp_leader_nodes
        if self._tp_leader_nodes:
            self._resident_delta = OffloadDelta.new()

    def order_host_copies(self) -> None:
        """Between two steps, on each KV pool of a node this rank leads (`KVManager.order_host_copies`)."""
        for kv in self.paged_kv_caches():
            if kv.nodes & self._tp_leader_nodes:
                kv.cache.order_host_copies()

    def _journal(
        self, kind: MoveKind, request_id: int | None, count: int = 0, victims: Sequence[int] = (), *, node: str = "",
        pool: str = "", at: int | None = None, label: str = "",
    ) -> None:
        """``at``, the journal's length before a node's move, puts the move ahead of what its pools journaled as it
        freed room, which a follower can replay only after the move. A move of a whole pool names no request."""
        wire_rid = "" if request_id is None else self._graph_runtime.get_rid_string(request_id)
        journal = self._resident_delta
        # An UNRESERVE right after the RESERVE that made the allotment cancels it, so the followers don't replay both
        # moves at every `check_ready` where a second KV cache on the node keeps the request not ready. Both moves
        # stay when the RESERVE grew an allotment, since the followers have to take that growth back too.
        if kind == MoveKind.UNRESERVE and count and journal.cancel(wire_rid, MoveKind.RESERVE, pool):
            return
        wire_victims = [self._graph_runtime.get_rid_string(victim) for victim in victims]
        journal.add(kind, wire_rid, pool, count, wire_victims, node, at, label)
        if kind in (MoveKind.EARMARK, MoveKind.DROP):
            # matched against the followers' replay lines to compare the ranks' victims
            logger.debug("Journaled %s of request %s on %s (%d, victims %s)", kind.name, wire_rid, node or pool, count,
                        wire_victims)

    def take_resident_delta(self) -> OffloadDelta:
        """The moves on the nodes this rank leads since the last call, ready for the wire.

        Verbatim. Every move in it is one this rank executed, so a rank in the
        same state can always apply it — which is what makes a refused replay
        mean the states differ, and nothing else.
        """
        if self._resident_delta is None:
            return OffloadDelta.new()
        return self._resident_delta.take()

    def owes_moves(self) -> bool:
        return bool(self._resident_delta)

    def apply_resident_delta(self, delta: OffloadDelta, rebuilds: RankRebuilds, caught_up: bool = True) -> bool:
        """Match the leader's resident set on each node a move names. Mutates OffloadDelta
        by popping off the steps that have already landed. False means not all
        has landed and the caller must retry before trying the next step.
        ``rebuilds`` holds this rank's kept ids and the rebuilds it is running.
        ``caught_up`` means every step this rank took before the delta's step has committed.
        """
        for _ in range(len(delta)):
            move = delta.peek_left()
            wire_rid, kind, node_name = move.rid, move.kind, move.node
            # Wire strings, not handles: a handle is minted per worker, so rank
            # 0's is meaningless here. Rank 0 removes a request only once its
            # journal has gone out, so None means this rank hasn't ingested the
            # request yet, and the move waits for it.
            rid = self._graph_runtime.get_rid_handle(wire_rid) if wire_rid else None
            if rid is None and wire_rid:
                logger.debug(
                    "Replay: %s not ingested yet; %d moves still owed",
                    wire_rid, len(delta),
                )
                return False
            if move.pool:
                victims = [self._graph_runtime.get_rid_handle(victim) for victim in move.victims]
                self._resources[move.pool].replay(kind, rid, move.count, victims, move.label)
                if kind == MoveKind.EARMARK:
                    logger.debug("Replayed rank 0's EARMARK of request %s on %s (%d, victims %s)", wire_rid,
                                move.pool, move.count, move.victims)
            elif kind in (MoveKind.DROP, MoveKind.OFFLOAD) and self.in_step(node_name, rid):
                logger.debug("Replay: %s's %s on %s waits for its step; %d moves still owed",
                             wire_rid, kind.name, node_name, len(delta))
                return False
            elif kind == MoveKind.DROP:
                if rebuilds.kept(rid, node_name) is None and (rid, node_name) not in self._chunking.prepared:
                    raise RuntimeError(
                        f"rank 0 dropped {wire_rid} on {node_name}, and this rank keeps neither its ids nor the input "
                        "of its prompt mid-prefill to rebuild it from"
                    )
                # with the tokens rank 0's rebuild writes, which this rank's KV refuses unless it holds as many
                freed = self.drop_request(node_name, rid, move.count)
                logger.debug("Replayed rank 0's DROP of request %s on %s (%d, %d pages freed)", wire_rid, node_name,
                            move.count, freed)
            elif kind == MoveKind.LAND:
                if rebuilds.rebuilding(rid, node_name):
                    raise RuntimeError(
                        f"rank 0 landed {wire_rid}'s rebuild on {node_name}, and this rank's is still running"
                    )
                self._land_rebuild(node_name, rid)
                logger.debug("Replayed rank 0's LAND of request %s on %s", wire_rid, node_name)
            elif kind == MoveKind.FORGET:
                refused = rebuilds.refuse(rid, node_name)
                for kv in self.paged_kv_caches():
                    if kv.key in refused:
                        kv.cache.refuse_rebuild(rid)
            elif kind == MoveKind.OFFLOAD:
                hosted = any(
                    kv.cache.admission.moves_to_host(rid) for kv in self.paged_kv_caches() if node_name in kv.nodes
                )
                if self.residency(node_name, rid) is Residency.ON_HOST:
                    logger.debug(
                        "Replay: %s already off %s", wire_rid, node_name,
                    )
                elif self.reclaimable(node_name, rid) <= 0 and not hosted:
                    # Nothing resident to move, so this rank already matches the
                    # leader. Distinct from the refusal below, and the difference
                    # matters: ``offload`` answers 0 for both, and treating
                    # "nothing to free" as retryable wedges the caller forever.
                    logger.debug(
                        "Replay: %s holds nothing on %s to offload",
                        wire_rid, node_name,
                    )
                else:
                    freed = sum(
                        resource.offload(rid)
                        for resource in self._submodules[node_name].resources.values()
                        if resource.supports_eviction
                    )
                    if self.residency(node_name, rid) is not Residency.ON_HOST:
                        # Refused for now: a step still holds these pages and
                        # will release them when it commits.
                        logger.warning(
                            "Replay of rank 0's offload of %s on %s refused "
                            "(a step still holds its pages); %d moves still "
                            "owed. This rank cannot run rank 0's next step "
                            "until it catches up.",
                            wire_rid, node_name, len(delta),
                        )
                        return False
                    self._release_resident_slot(node_name, rid)
                    logger.info(
                        "Replayed rank 0's offload of request %s from %s "
                        "(%d reclaimed)", wire_rid, node_name, freed,
                    )
            elif self.residency(node_name, rid) is not Residency.ON_HOST:
                logger.debug(
                    "Replay: %s already resident on %s", wire_rid, node_name,
                )
            elif not caught_up:
                # Rank 0 can reload before or after its commit of the step before. A commit only gives pages back,
                # to the end of the free list, so with nothing evicted the reload takes rank 0's pages once this
                # rank has committed too.
                logger.debug("Replay: %s's reload on %s waits for this rank's last commit", wire_rid, node_name)
                return False
            elif not all(
                resource.reload(rid)
                for resource in self._submodules[node_name].resources.values()
                if resource.supports_eviction and resource.residency(rid) is Residency.ON_HOST
            ):
                    # No room yet. Silent until now, and this is the shape of a
                    # follower that stops mid-delta and never finishes: rank 0
                    # then waits on a collective this rank will never join.
                logger.warning(
                    "Replay of rank 0's reload of %s on %s does not fit; "
                    "%d moves still owed. This rank cannot run rank 0's "
                    "next step until it catches up.",
                    wire_rid, node_name, len(delta),
                )
                return False
            else:
                logger.info(
                    "Replayed rank 0's reload of request %s on %s",
                    wire_rid, node_name,
                )
            delta.pop_left()
        return True

    def can_offload(self, node_name: str, request_id: str) -> bool:
        return all(
            resource.can_offload(request_id)
            for resource in self._submodules[node_name].resources.values() if resource.supports_eviction
        )

    def reclaimable(self, node_name: str, request_id: str, affected_resources: set[str] | None=None) -> int:
        """What this node's resources could reclaim from the request. 0 means
        offloading it would free nothing, so it is not a candidate."""
        submod_mgmt = self._submodules[node_name]
        if affected_resources is None:
            affected_resources = submod_mgmt.resources.keys()
        return sum(
            self._resources[res].reclaimable(request_id)
            for res in affected_resources if res in submod_mgmt.resources \
                and self._resources[res].supports_eviction
        )

    def offload_priority(
        self, node_name: str, request_id: str, resource_label: str,
    ) -> float:
        """How much one named resource wants this request gone.

        Only the PRIORITY eviction policy asks; it names the resource to
        consult, since "most worth reclaiming" means something different per
        resource.
        """
        resource = self._submodules[node_name].resources.get(resource_label)
        return 0.0 if resource is None else resource.get_offload_priority(request_id)

    def add_request(
        self, request_id: str,
        overrides: Mapping[str, ResourceReqConfig] | None = None,
        request_info: CurrentForwardPassInfo | None = None,
    ) -> None:
        """Open the request on every resource, then tell each submodule. All or
        nothing: a raise leaves the request on none of them."""
        self._runner.ingest_request(request_id, overrides, None if request_info is None else request_info.arrival)
        self._state_setup.host_fields.open(request_id)
        if request_info is None:
            return
        try:
            for submodule_mgmt in self._submodules.values():
                submodule_mgmt.submodule.on_request_added(request_id, request_info)
        except Exception:
            self.remove_request(request_id)
            raise

    @property
    def publisher_nodes(self) -> Mapping[str, frozenset[str]]:
        """Each publishing resource's declaring nodes, across the deployment."""
        return self._runner.publisher_nodes

    def skip_publish(self, request_id, keys) -> None:
        """Never publish ``keys`` for this request (see ``StepRunner.skip_publish``)."""
        self._runner.skip_publish(request_id, keys)

    def never_publish(self, keys) -> None:
        """Never publish ``keys`` for any request (see ``StepRunner.never_publish``)."""
        self._runner.never_publish(keys)

    def remove_request(self, request_id: str) -> set[str]:
        """Tear the request down on every resource. Returns the resources it
        held pages of that the teardown hands back, which `reclaimable` counts:
        a KV cache whose pages reach the free list or are left to the prefix
        index alone. An offloaded request, or one that never ran, frees none."""
        self._loopback_steps.pop(request_id, None)
        for cut in self._verify_cuts.values():
            cut.remove_request(request_id)
        freed = {
            key for key, resource in self._resources.items()
            if resource.reclaimable(request_id)
        }
        self._runner.remove_request(request_id)
        self._state_setup.host_fields.remove_request(request_id)
        self._chunking.forget_request(request_id)
        for submodule_mgmt in self._submodules.values():
            submodule_mgmt.submodule.cleanup_request(request_id)
            if submodule_mgmt.resident is not None:
                submodule_mgmt.resident.release(request_id)
        return freed

    def shutdown(self):
        for resource in self._resources.values():
            resource.cleanup()
