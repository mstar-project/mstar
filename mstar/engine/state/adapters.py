"""The glue between declarations and today's resources, as one layer: a storage per kind of array, a binding per
storage and op type, and a handle per storage. It builds the specs, steps and layouts everything downstream reads."""

import dataclasses
import functools
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, astuple, dataclass, replace
from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol

import torch

from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    BlockCausalAttentionSpec,
    CrossAttentionConfig,
    CrossAttentionSpec,
)
from mstar.engine.resources.attn.ragged.config import (
    RaggedAttentionConfig,
    RaggedAttentionSpec,
    RaggedBlockCausalAttentionSpec,
    RaggedCrossAttentionSpec,
    RaggedCrossAttentionStep,
    cross_label,
)
from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSASpec, DSAStep, IndexRow
from mstar.engine.resources.kv.bounded.config import (
    BoundedKVConfig,
    BoundedKVSpec,
    BoundedKVStep,
    SinkWindow,
    StreamPosition,
)
from mstar.engine.resources.kv.bounded.layout import tiles_head_dim
from mstar.engine.resources.kv.config import (
    AuxPlanes,
    KVLayout,
    KVSpec,
    KVStep,
    PagedKVConfig,
    RetentionPolicy,
    RingKVConfig,
    RingKVLayerConfig,
    RingKVStep,
)
from mstar.engine.resources.kv.manager import _DEBUG_ASSERTS
from mstar.engine.resources.kv.ring.cache import fits_block_mask
from mstar.engine.resources.kv.rolling import RollingKVConfig, RollingKVSpec, RollingKVStep, RollingPosition
from mstar.engine.resources.kv.rolling.manager import row_layout
from mstar.engine.resources.linear_attn.config import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
    bf16_gdn_state_fits,
)
from mstar.engine.resources.position.config import PositionConfig, PositionSpec, PositionStep
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    Mamba2Geometry,
    RecurrentBlockConfig,
    RecurrentGeometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.short_conv import ShortConvAddress
from mstar.engine.resources.recurrent.short_conv import address as short_conv_ring_address
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep, SamplingReqConfig
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.engine.resources.sized import SizedField, SizedValueConfig, SizedValueSpec, SizedValueStep
from mstar.engine.resources.spec import NodeResourceSpec, ResourceReqConfig
from mstar.engine.resources.step import Segment, SubmoduleStep
from mstar.engine.state.analysis import (
    combined_walks,
    keeps_one_window,
    position_key,
    query_array,
    reads_differ_by_walk,
    runs_on_walk,
    shard_axis,
    written_by_step,
)
from mstar.engine.state.calls import (
    STEP_CALLS,
    ArrayHandle,
    SamplerHandle,
    ShardHandle,
    VerifyRun,
    pool_layers,
    segments_of,
)
from mstar.engine.state.contract import (
    EMPTY,
    Array,
    ArrayStep,
    Attend,
    Bidirectional,
    Block,
    BlockCausal,
    Causal,
    CausalConv,
    DraftBlock,
    Entry,
    FrameWindow,
    GatedDeltaNet,
    KeptWindow,
    KimiDelta,
    KimiDeltaWeights,
    KPoolTopK,
    LatentAttend,
    LatentEntry,
    Layout,
    Mamba2,
    Mask,
    Op,
    PagedFormat,
    PagedLatent,
    PagedLatentTarget,
    PagedNHD,
    PagedNHDTarget,
    Positions,
    Reached,
    Read,
    RowTensors,
    Sampler,
    SampleSettings,
    SampleStep,
    Selected,
    SeqShard,
    ShortConv,
    Size,
    TensorType,
    TopK,
    Window,
    is_value,
    read_layers,
)
from mstar.engine.state.host_fields import HostFields, is_host_value
from mstar.model.components.diffusion.attention import FrameSDPA, joint_attention, sdpa_attention

if TYPE_CHECKING:
    from mstar.engine.state.state_op import StateOp
    from mstar.model.base import LabelLayout, Model


# A holed array writes HOLE into a rejected entry's 64-wide rope slot, the slot FlashInfer's MLA kernel takes beside
# rank 512. Its reads pass a rope query of ones, so the entry scores 64 * HOLE and softmax takes it to zero.
HOLE, HOLE_SLOT = -1.0e4, 64


def node_resources(model: "Model", *, setup: "StateSetup | None" = None) -> list[NodeResourceSpec]:
    """The specs ``model`` declares through `declare_state`."""
    declarations = model.declare_state()
    setup = _with_walks(model, declarations, setup or StateSetup())
    return build_specs(
        declarations, kernel_settings=model.kernel_settings(), setup=setup,
        combined_walks=model.get_combined_graph_walks(),
    )


def _with_walks(model: "Model", declarations: Sequence[Array | Sampler], setup: "StateSetup") -> "StateSetup":
    """``setup`` with ``model``'s `Walks`. Building the walk graphs can read checkpoints, so they are built only when a
    pool on several nodes takes its leader from them."""
    held = [(storage_of(declared), declared) for declared in declarations if isinstance(declared, Array)]
    nodes = EMPTY
    if any(storage.takes_leader(array) for storage, array in held):
        nodes = {walk: frozenset(graph.get_nodes()) for walk, graph in model.get_graph_walk_graphs().items()}
    return replace(setup, walks=Walks(nodes))


def build_specs(
    declarations: Sequence[Array | Sampler | SeqShard], *, kernel_settings: Mapping[str, Mapping[str, Any]] = EMPTY,
    setup: "StateSetup | None" = None, combined_walks: Mapping[str, Mapping[str, Collection[str]]] = EMPTY,
) -> list[NodeResourceSpec]:
    """Each array's specs, from its storage and its ops' bindings, under the names the declarations give, then a
    `SamplerSpec` per sampler and a `SeqShardSpec` per sequence shard, which also lists the combined walks
    (``combined_walks``, the model's) that combine a listed walk. A read that ``setup`` binds takes that binding, and a
    pool on several nodes takes its leader from the walks ``setup`` gives.

    Raises ``ValueError`` on an array today's specs can't hold, naming what they lack. That includes a second update of
    one type on an array, a temporary limit: an update call finds its op by type, which today's resources need and the
    contract doesn't.
    """
    arrays = [declared for declared in declarations if isinstance(declared, Array)]
    resolved = _resolve(arrays, setup or StateSetup())
    specs: list[NodeResourceSpec] = []
    for array in arrays:
        specs += resolved.specs[array.name]
    specs += [_sampler_spec(declared) for declared in declarations if isinstance(declared, Sampler)]
    specs += [
        _shard_spec(declared, combined_walks, arrays) for declared in declarations if isinstance(declared, SeqShard)
    ]
    _apply_kernel_settings(specs, declarations, resolved, kernel_settings)
    return specs


def _resolve(arrays: Sequence[Array], setup: "StateSetup") -> "Resolved":
    """``arrays`` resolved by their storages, all of one storage's arrays in one call."""
    by_storage: dict[Storage, list[Array]] = {}
    for array in arrays:
        storage = storage_of(array)
        by_storage.setdefault(storage, []).append(array)
    specs: dict[str, list[NodeResourceSpec]] = {}
    bound: dict[str, tuple[BoundOp, ...]] = {}
    resource_of: dict[str, str] = {}
    queries: dict[str, QuerySide] = {}
    for storage, held in by_storage.items():
        each = storage.resolve(held, arrays, setup)
        specs |= each.specs
        bound |= each.bound
        resource_of |= each.resource_of
        queries |= each.queries
    return Resolved(specs, bound, resource_of, queries)


def state_setup(
    config: Mapping[str, Any], declarations: Sequence[Array | Sampler],
    kernel_settings: Mapping[str, Mapping[str, Any]] = EMPTY,
) -> tuple["StateSetup", list[str]]:
    """The setup ``config`` and the model's ``kernel_settings`` ask for ``declarations``, and the problems with what
    they ask, each left out of the setup. A ``backend: sdpa`` block binds every read on its resource to SDPA, and
    ``eager_backend: dense`` binds its read to the default's pair in `EAGER_DENSE`."""
    # a config that still asks for SDPA on a node group would otherwise run the ragged kernel
    problems = [
        f"node_groups[{i}].attention_backend: the backend is a resource's setting, as "
        "`resources: {<the read's resource key>: {backend: sdpa}}`"
        for i, group in enumerate(config.get("node_groups") or ()) if "attention_backend" in group
    ]
    arrays = [declared for declared in declarations if isinstance(declared, Array)]
    replaced = {
        read: _default_binding(storage_of(array), array.reads[read]) for array in arrays for read in array.reads
    }
    by_read: dict[str, OpBinding] = {}
    for array in arrays:
        for read in array.reads:
            binding = EAGER_DENSE.get(type(replaced[read]))
            if binding is None or kernel_settings.get(read, EMPTY).get("eager_backend") != "dense":
                continue
            swapped = _swap_problem(array, read, binding, replaced[read])
            if swapped is not None:
                problems.append(f"kernel_settings[{read!r}]: eager_backend dense {swapped}")
                continue
            try:
                binding.check(array, read, array.reads[read])
                by_read[read] = binding
            except ValueError as e:
                problems.append(f"kernel_settings[{read!r}]: eager_backend dense: {e}")
    # resolved with the eager choices, since a default they replace may not resolve beside its neighbours
    resolved = _resolve(arrays, StateSetup(dict(by_read)))
    resource_of = {read: resolved.resource_of[read] for array in arrays for read in array.reads}
    for key, block in _sdpa_blocks(config).items():
        reads = [(array, read) for array in arrays for read in array.reads if resource_of[read] == key]
        if block.keys() != {"backend"}:
            problems.append(f"resources.{key}: backend sdpa builds no resource, so it takes no other setting, and it "
                            f"sets {sorted(block.keys() - {'backend'})}")
            continue
        if not reads:
            runs_on = f"the read {key!r} runs on {resource_of[key]!r}" if key in resource_of else "no read runs on it"
            problems.append(f"resources.{key}: backend sdpa, and {runs_on}, of the resources "
                            f"{sorted(set(resource_of.values()))}")
            continue
        refused = []
        for array, read in reads:
            binding = SDPA.get((storage_of(array), type(array.reads[read].op)))
            if binding is None:
                refused.append(f"resources.{key}: backend sdpa runs only an Attend read within a step, and Array "
                               f"{array.name!r}.reads[{read!r}] isn't one")
                continue
            swapped = _swap_problem(array, read, binding, replaced[read])
            if swapped is not None:
                refused.append(f"resources.{key}: backend sdpa {swapped}; set no backend on this read")
                continue
            try:
                binding.check(array, read, array.reads[read])
                by_read[read] = binding
            except ValueError as e:
                refused.append(f"resources.{key}: backend sdpa: {e}")
        if refused:
            problems += refused
            for _, read in reads:
                by_read.pop(read, None)
    return StateSetup(by_read), problems


def _swap_problem(array: Array, read: str, binding: "OpBinding", default: "OpBinding") -> str | None:
    """Why ``binding`` can't take the place of ``default`` on ``array``'s read ``read``, or None."""
    if binding.keeps_window == default.keeps_window:
        return None
    return (f"binds Array {array.name!r}.reads[{read!r}] through {type(binding).__name__} in place of "
            f"{type(default).__name__}, and only one of them keeps a window, which a request's layout sizes the read's "
            "pages by")


def _sdpa_blocks(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The ``resources:`` blocks of ``config`` that set ``backend: sdpa``."""
    return {
        key: block for key, block in (config.get("resources") or {}).items()
        if isinstance(block, Mapping) and block.get("backend") == "sdpa"
    }


def spec_overrides(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """``config`` without its ``backend: sdpa`` blocks, which no spec takes: SDPA builds none, and `state_setup`
    reports a block it refuses."""
    sdpa = _sdpa_blocks(config)
    if not sdpa:
        return config
    return {**config, "resources": {key: block for key, block in config["resources"].items() if key not in sdpa}}


def _no_layout(array: Array, missing: str) -> ValueError:
    return ValueError(f"Array {array.name!r}: no layout yet: {missing}")


def _kv_entry(array: Array, config: str) -> tuple[int, int, torch.dtype | None]:
    """``array``'s heads, head dim and dtype, None for the compute dtype. Its entry must be a `KVEntry` with one dtype,
    all that the resource config named ``config`` holds."""
    k = array.entry.tensors.get("k")
    if k is None or len(k.shape) != 2 or k.shard != 0 or array.entry != Entry({"k": k, "v": k}):
        raise _no_layout(array, f"entry must be a KVEntry, all {config} holds: k and v of one shape and dtype, "
                                "sharded on their heads")
    return k.shape[0], k.shape[1], k.dtype


def _within_step_read(array: Array, setup: "StateSetup") -> tuple["BoundOp", int, int, torch.dtype | None]:
    """``array``'s one read, bound as ``setup`` binds it, its heads and head dim, and its dtype, None for the compute
    dtype."""
    heads, head_dim, dtype = _kv_entry(array, "RaggedAttentionConfig")
    if len(array.reads) != 1:
        raise _no_layout(array, f"max_len 0 needs one read, the one RaggedAttentionConfig runs, and it has "
                                f"{sorted(array.reads)}")
    (bound,) = _bindings(WITHIN_STEP, array, setup.by_read)
    return bound, heads, head_dim, dtype


def _block(tensor: TensorType) -> RecurrentBlockConfig:
    return RecurrentBlockConfig(
        shape=tensor.shape, dtype=tensor.dtype,
        shard_dims=() if tensor.shard is None else (tensor.shard,),
    )


def _position_spec(array: Array) -> PositionSpec:
    rope = array.positions.rope
    # `rope()` rotates by the declared `Rope`; with none, the model reads only the positions
    config = PositionConfig(kv_cache=array.name, rotates=rope is not None)
    if rope is not None:
        config = replace(
            config, rotary_dim=rope.rotary_dim, interleave=rope.interleave, rope_scale=rope.scale,
            rope_theta=rope.theta, rope_dtype=rope.dtype, rope_table_dtype=rope.table_dtype,
            low_freq_factor=rope.low_freq_factor, high_freq_factor=rope.high_freq_factor,
            old_context_len=rope.old_context_len, longrope=rope.longrope,
        )
    return PositionSpec(resource_key=position_key(array), nodes=array.nodes, config=config)


def _sampler_spec(sampler: Sampler) -> SamplerSpec:
    return SamplerSpec(
        resource_key=sampler.name, nodes=sampler.nodes, vocab_size=sampler.vocab_size,
        enable_repetition_penalty=sampler.penalty, enable_min_p=sampler.min_p, min_tokens_stop_ids=sampler.eos_ids,
        max_repetition_window=sampler.repetition_window, enable_top_p_first=sampler.top_p_first,
        verify_draft_tokens=sampler.verify,
    )


def _shard_spec(
    shard: SeqShard, combined_walks: Mapping[str, Mapping[str, Collection[str]]], arrays: Sequence[Array],
) -> SeqShardSpec:
    walks = shard.walks
    if walks is not None:
        walks = walks | {
            combined for node in shard.nodes for combined, rows in combined_walks.get(node, {}).items()
            if walks & set(rows)
        }
    return SeqShardSpec(
        shard.name, shard.nodes, labels=tuple(sorted(shard.labels)), axis=shard_axis(shard, arrays), walks=walks,
        exchange=shard.exchange, exchanges=not shard.independent,
    )


class _SamplerSettings:
    """`Model.kernel_settings` on a `Sampler`: ``unfiltered_lean`` (`SamplerSpec.unfiltered_lean`)."""

    kernel_settings = frozenset({"unfiltered_lean"})

    @staticmethod
    def apply(spec: SamplerSpec, settings: Mapping[str, Any]) -> None:
        if not spec.verify_draft_tokens:
            raise ValueError("unfiltered_lean is a verifying sampler's, and this one verifies no drafts")
        spec.unfiltered_lean = settings["unfiltered_lean"]


def _apply_kernel_settings(
    specs: Sequence[NodeResourceSpec], declarations: Sequence[Any], resolved: "Resolved",
    kernel_settings: Mapping[str, Mapping[str, Any]],
) -> None:
    """Set the kernel choices, capture sizes and default pool sizes the contract leaves to the engine, and refuse any
    other, so this hook can't carry other physical choices until the engine picks kernels and sizes its pools itself."""
    arrays = [declared for declared in declarations if isinstance(declared, Array)]
    # each key's owner and the resource its settings go on: an array's pool or a sampler is under its name
    owners = {array.name: (array, storage_of(array), array.name) for array in arrays} | {
        s.name: (s, _SamplerSettings, s.name) for s in declarations if isinstance(s, Sampler)
    } | {
        bound.key: (array, bound.binding, resolved.resource_of[bound.key])
        for array in arrays for bound in resolved.bound[array.name] if bound.binding.kernel_settings
    }
    by_key = {spec.resource_key: spec for spec in specs}
    # a resource that several reads share holds one value per field
    set_by: dict[tuple[str, str], tuple[str, Any]] = {}
    for key, settings in kernel_settings.items():
        if key not in owners:
            raise ValueError(f"kernel_settings[{key!r}] names no read or update of the declarations that takes kernel "
                             f"settings, and no array or sampler, of {sorted(owners)}")
        declared, owner, resource = owners[key]
        name = f"{type(declared).__name__} {declared.name!r}"
        refused = settings.keys() - owner.kernel_settings
        if refused:
            raise ValueError(f"{name}: kernel_settings[{key!r}] sets {sorted(refused)}; "
                             f"it may set only {sorted(owner.kernel_settings)}")
        for field, value in settings.items():
            other, was = set_by.setdefault((resource, field), (key, value))
            if was != value:
                raise ValueError(f"kernel_settings[{other!r}] and kernel_settings[{key!r}] set {field} to {was!r} and "
                                 f"{value!r}, and both reads run on the resource {resource!r}, which holds one value")
        try:
            owner.apply(by_key.get(resource), settings)
        except ValueError as e:
            raise ValueError(f"{name}: kernel_settings[{key!r}]: {e}") from e


def node_handles(
    model: "Model", node: str, resources: Mapping[str, Any], *, setup: "StateSetup | None" = None,
    built: dict[str, ArrayHandle | SamplerHandle | ShardHandle] | None = None,
) -> dict[str, ArrayHandle | SamplerHandle | ShardHandle]:
    """``node``'s handles, by declared name, over the engine's built ``resources``, each read bound as ``setup`` binds
    it.

    ``built`` maps declared names to the handles this process's other nodes built, and this call adds the ones it
    builds. A node shares the handle another node built for a declaration: nodes can share layers, as BAGEL's LLM
    nodes share one language model, and a handle per node would leave the shared layers on the handle of the node
    bound last, which the other nodes' steps never open.
    """
    setup = setup or StateSetup()
    built = {} if built is None else built
    declarations = model.declare_state()
    setup = _with_walks(model, declarations, setup)
    arrays = [declared for declared in declarations if isinstance(declared, Array)]
    resolved = _resolve(arrays, setup)
    by_walk = [array for array in arrays if storage_of(array) is PAGED_BY_WALK]
    if by_walk:
        combined = model.get_combined_graph_walks()
        resolved = resolved._replace(walk_reads={
            array.name: _walk_reads(array, resolved.resource_of, combined_walks(array, combined)) for array in by_walk
        })
    for declared in declarations:
        if node in declared.nodes and declared.name not in built:
            built[declared.name] = build_handle(declared, resources, resolved, setup)
    return {declared.name: built[declared.name] for declared in declarations if node in declared.nodes}


def build_handle(
    declared: Array | Sampler | SeqShard, resources: Mapping[str, Any], resolved: "Resolved",
    setup: "StateSetup | None" = None,
) -> ArrayHandle | SamplerHandle | ShardHandle:
    """``declared``'s handle over the built ``resources``, with each of its ops bound to the resource ``resolved``
    gives it."""
    if isinstance(declared, Sampler):
        return SamplerHandle(declared, resources[declared.name])
    if isinstance(declared, SeqShard):
        return ShardHandle(declared, resources[declared.name])
    return storage_of(declared).handle(declared, resources, setup or StateSetup(), resolved)


def state_steps(
    step: SubmoduleStep | None, handles: Mapping[str, ArrayHandle | SamplerHandle | ShardHandle], *,
    graph_walk: str | None = None, leased: bool = False,
) -> SubmoduleStep | None:
    """``step`` on ``graph_walk`` as a new step, with what its ``state`` declares expanded into today's step objects by
    each storage's builder, afresh for each step, since each carries the step's segments. ``leased``: whether the step
    holds a slot lease, an input to the kernel of a read with two (`OpBinding.leg`). The handles it opens are
    those of what ``state`` lists, then the node's sequence shard's, whose step is the node's segments. None when no
    array or sampler it lists needs it, nor a shard that can split, and it holds no other resource's step, so the step
    skips its resources' admit, plan and commit."""
    shards = tuple(handle for handle in handles.values() if isinstance(handle, ShardHandle))
    if step is None or not (step.state or shards):
        return step
    if not step.steps and not any(
        getattr(handles.get(name), "needs_step", True) for name in step.state
    ) and not any(shard.needs_step for shard in shards):
        return None
    steps = dict(step.steps)
    builders: dict[Storage, StepBuilder] = {}
    for name, declared in step.state.items():
        handle = handles.get(name)
        # the step's type first: a check against a handle's class goes through `ABCMeta` and costs more
        if isinstance(declared, ArrayStep) and isinstance(handle, ArrayHandle):
            if segments_of(declared, step) is None:
                raise ValueError(f"Array {name!r}: a step lists it with no segments, its own or the step's")
            builder = builders.get(handle.storage)
            if builder is None:
                builder = builders[handle.storage] = handle.storage.step_builder()
            builder.add(handle, declared, step, graph_walk, leased)
        elif isinstance(declared, SampleStep) and isinstance(handle, SamplerHandle):
            steps[name] = SamplerStep(
                apply_penalty=declared.apply_penalty, apply_filters=declared.apply_filters,
                prefill_tracked_tokens=declared.prompt_tokens, kept_rids=declared.kept_rows,
            )
        else:
            raise ValueError(
                f"a step's state[{name!r}] is a {type(declared).__name__}, and on this node {name!r} is "
                f"{'not declared' if handle is None else type(handle).__name__}, which take an ArrayStep for an array "
                "and a SampleStep for a sampler, and a sequence shard takes none"
            )
    for builder in builders.values():
        steps.update(builder.steps())
    expanded = replace(step, steps=steps, combined_labels=_combined_labels(step, steps, handles))
    expanded.set_state_handles((*(handles[name] for name in step.state), *shards))
    return expanded


def _combined_labels(
    step: SubmoduleStep, steps: Mapping[str, Any], handles: Mapping[str, Any],
) -> dict[tuple[str, ...], str]:
    """The labels ``step``'s forward packs together, which `SubmoduleStep` holds once for all of its resources.

    Every array on KV pages plans them, so an array the step lists on other labels is refused.
    """
    if not step.combined_labels and not any(
        isinstance(steps.get(name), KVStep) and steps[name].combined_labels for name in step.state
    ):
        return {}
    paged = {name: steps[name] for name in step.state if isinstance(steps.get(name), KVStep)}
    combined = dict(step.combined_labels)
    for built in paged.values():
        combined.update(built.combined_labels)
    for name, built in paged.items():
        packed = next((labels for labels in combined if labels not in built.combined_labels), None)
        if packed is not None:
            other = next((f"Array {o!r} on" for o, b in paged.items() if packed in b.combined_labels), "combines")
            raise _no_layout(
                handles[name].array,
                f"a step lists it on labels {list(step_labels(built.segments))} and {other} {list(packed)}, which it "
                "packs into one plan for every array on KV pages",
            )
    return combined


def check_capture(handles: Mapping[str, ArrayHandle | SamplerHandle], walks: Collection[str]) -> None:
    """Raise if a capture replayed on ``walks`` would plan an array's reads differently on some of them."""
    for handle in handles.values():
        if isinstance(handle, ArrayHandle):
            handle._check_capture(walks)


def step_labels(segments: Sequence[Segment]) -> tuple[str, ...]:
    """The labels ``segments`` name, in the order they first appear."""
    return tuple(dict.fromkeys(segment.label for segment in segments))


def _forks(array: Array, declared: ArrayStep) -> tuple[tuple, tuple, frozenset | None]:
    if not declared.forks:
        return (), (), None
    rows = {fork.rows for fork in declared.forks}
    if len(rows) > 1:
        raise _no_layout(array, "a step's forks name different rows, and a step's forks have one set of rows")
    return (
        tuple((fork.src, fork.dst) for fork in declared.forks if fork.at == "start"),
        tuple((fork.src, fork.dst) for fork in declared.forks if fork.at == "end"),
        rows.pop(),
    )


class StepBuilder(ABC):
    """Today's steps of one storage's arrays in one step."""

    @abstractmethod
    def add(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, walk: str | None = None,
        leased: bool = False,
    ) -> None:
        """``declared`` is what ``step``, on ``walk``, lists for ``handle``'s array. ``leased``: whether the step holds
        a slot lease."""

    @abstractmethod
    def steps(self) -> dict[str, Any]:
        """The steps of the arrays added, by resource key."""


class ArraySteps(StepBuilder):
    """Each array's steps on its own: its storage's, its ops' and its positions'."""

    def __init__(self, storage: "Storage"):
        self._storage = storage
        self._steps: dict[str, Any] = {}

    def add(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, walk: str | None = None,
        leased: bool = False,
    ) -> None:
        segments = segments_of(declared, step)
        self._storage.steps(handle, declared, step, segments, self._steps)
        for key, bound in handle._step_ops(walk):
            key = bound.binding.leg(bound, leased, declared.keep) or key
            bound.binding.steps(handle.array, key, bound.declared, declared, segments, self._steps)

    def steps(self) -> dict[str, Any]:
        return self._steps


class WithinStepSteps(StepBuilder):
    """The step of each ragged resource, from the reads that share it: each label's segments, and the cross reads'
    pairs. A label is one layout on the resource, so two arrays with one label have to mean the same tokens."""

    def __init__(self):
        self._labels: dict[str, dict[str, Sequence[Segment]]] = {}
        self._pairs: dict[str, list[tuple[str, str]]] = {}
        # how the reads on each resource lay out their queries, which is one way per resource
        self._queries: dict[str, Queries] = {}
        # a resource's layout is fixed only if every read on it declares it so
        self._fixed: dict[str, bool] = {}

    def add(
        self, handle: "WithinStepHandle", declared: ArrayStep, step: SubmoduleStep, walk: str | None = None,
        leased: bool = False,
    ) -> None:
        """Plan ``handle``'s read over the step's whole segments: on a step the node's sequence shard splits, the
        resource narrows a split side to this rank's share itself."""
        if not handle._plans:
            return
        key = handle.resource_key
        self._fixed[key] = self._fixed.get(key, True) and declared.fixed_layout
        self._queries[key] = handle.queries
        handle.queries.plan(self, handle, segments_of(declared, step), step)

    def _label(self, key: str, array: Array, segments: Sequence[Segment]) -> str:
        """Hold ``segments``, ``array``'s in this step, under its label on the resource ``key``, and give the label."""
        if not segments:
            raise ValueError(f"Array {array.name!r}: a step lays it out over an empty list of segments")
        label = _plan_label(array, array)
        # on a replay too, whose step `_check_step` doesn't see
        for segment in segments:
            if segment.label != label:
                raise ValueError(f"Array {array.name!r}: a step lays it out under labels "
                                 f"{sorted({segment.label for segment in segments} - {label})}, and its plans run "
                                 f"under its label {label!r}")
        if tuple(self._labels.setdefault(key, {}).setdefault(label, segments)) != tuple(segments):
            raise ValueError(f"Array {array.name!r}: label {label!r} on its resource already holds other segments")
        return label

    def steps(self) -> dict[str, Any]:
        steps: dict[str, Any] = {}
        for key, by_label in self._labels.items():
            segments = tuple(s for each in by_label.values() for s in each) if len(by_label) > 1 else (
                next(iter(by_label.values()))
            )
            steps[key] = self._queries[key].step(segments, self._pairs.get(key, ()), self._fixed[key])
        return steps


def kv_layouts(
    declarations: Sequence[Array | Sampler | SeqShard],
    state_layout: Mapping[str, Mapping[str, Layout]],
    keyed_spans: Mapping[str, Mapping[str, int]],
) -> "dict[str, dict[str, LabelLayout]]":
    """Today's `LabelLayout` per paged or rolling array and label, from what a model's `process_prompt` returned. Any
    other array's layout is dropped: a Value's pool reserves a slot per label, an unbounded array's bounded KV a slot
    per request, and an array with ``max_len`` 0 keeps nothing.

    The model is at fault for a name it doesn't declare, so this raises ``RuntimeError``, which fails the request with a
    500, as `refuse_undeclared_labels` does.
    """
    arrays = {declared.name: declared for declared in declarations if isinstance(declared, Array)}
    for where, named in (("state_layout", state_layout), ("keyed_spans", keyed_spans)):
        for name, by_label in named.items():
            if name not in arrays:
                raise RuntimeError(f"{where}[{name!r}]: it names no declared array, of {sorted(arrays)}")
            undeclared = by_label.keys() - arrays[name].labels
            if undeclared:
                raise RuntimeError(f"{where}[{name!r}]: labels {sorted(undeclared)} aren't in Array {name!r}.labels")
    converted = {}
    for name, by_label in state_layout.items():
        layouts = storage_of(arrays[name]).layouts(arrays[name], by_label, keyed_spans.get(name, EMPTY))
        if layouts is not None:
            converted[name] = layouts
    for name, by_label in keyed_spans.items():
        unlaid = by_label.keys() - converted.get(name, {}).keys()
        if unlaid:
            raise RuntimeError(f"keyed_spans[{name!r}]: labels {sorted(unlaid)} have no paged layout in state_layout")
    return converted


def sampling_configs(
    configs: Mapping[str, ResourceReqConfig | SampleSettings], declarations: Sequence[Array | Sampler | SeqShard],
) -> dict[str, ResourceReqConfig]:
    """``configs`` with each `SampleSettings` as today's `SamplingReqConfig`. A name no sampler declares fails the
    request, and so do log-probs on a sampler with ``draws`` above 1, which take one token per step."""
    samplers = {declared.name: declared for declared in declarations if isinstance(declared, Sampler)}
    converted = dict(configs)
    for name, settings in configs.items():
        if not isinstance(settings, SampleSettings):
            continue
        sampler = samplers.get(name)
        if sampler is None:
            raise ValueError(f"SampleSettings for {name!r}, which names no declared sampler, of {sorted(samplers)}")
        if settings.return_logprobs and sampler.draws > 1:
            raise ValueError(f"Sampler {name!r}: return_logprobs, and draws is {sampler.draws}; log-probs take one "
                             "token per step")
        converted[name] = SamplingReqConfig(**asdict(settings))
    return converted


# Bindings


@dataclass(frozen=True)
class Verify:
    """The key of an array's verify steps in `BINDINGS`, bound after its positions where its ``verify_span``,
    ``span``, is above 1."""

    span: int


class BoundOp(NamedTuple):
    """One of an array's reads or updates, its positions or its verify steps, under its key, with the binding that
    runs it."""

    key: str
    declared: Read | Op | Positions | Verify
    binding: "OpBinding"


def _sized_config(array: Array) -> SizedValueConfig:
    return SizedValueConfig(
        num_layers=len(array.layers),
        fields={
            name: SizedField(tuple((a.name, a.scale) if isinstance(a, Size) else a for a in tensor.shape), tensor.dtype)
            for name, tensor in array.entry.tensors.items()
        },
        largest=dict(array.largest),
    )


def sized_values(declarations: Sequence[Array | Sampler | SeqShard]) -> dict[str, Array]:
    return {declared.name: declared for declared in declarations if isinstance(declared, Array) and declared.largest}


def state_sizes(
    declarations: Sequence[Array | Sampler | SeqShard], state_layout: Mapping[str, Mapping[str, Layout]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Each sized Value's sizes per label, from what a model's `process_prompt` returned, as plain values for the
    wire. The model computed them, so a miss raises ``RuntimeError``, which fails the request with a 500, as
    `kv_layouts` does. A request that lays out no label of a sized Value holds none of it, and a step of it there is
    refused."""
    sized = sized_values(declarations)
    sizes: dict[str, dict[str, dict[str, int]]] = {}
    for name, by_label in state_layout.items():
        given = {label: dict(layout.sizes) for label, layout in by_label.items() if layout.sizes}
        if name not in sized:
            if given:
                raise RuntimeError(f"state_layout[{name!r}]: labels {sorted(given)} give sizes, and {name!r} is no "
                                   "sized Value")
            continue
        array, config = sized[name], _sized_config(sized[name])
        most = config.bytes_at(array.largest)
        for label, layout in by_label.items():
            where = f"state_layout[{name!r}][{label!r}].sizes"
            if layout.sizes.keys() != array.largest.keys() or not all(
                type(size) is int and size >= 1 for size in layout.sizes.values()
            ):
                raise RuntimeError(f"{where} must give a positive int for each of {sorted(array.largest)}, got "
                                   f"{dict(layout.sizes)}")
            need = config.bytes_at(layout.sizes)
            if need > most:
                raise RuntimeError(f"{where}: the request's fields take {need} bytes at {dict(layout.sizes)}, and "
                                   f"{most} at Array {name!r}.largest")
        if given:
            sizes[name] = given
    return sizes


class OpBinding:
    """How today's resources run one type of op on one storage."""

    # the fields `kernel_settings` may set on the op's spec, until the engine picks kernels itself
    kernel_settings: ClassVar[frozenset[str]] = frozenset()
    # those of them whose value in effect the bound runner reports, which `kernel_setting` reads back
    read_back: ClassVar[frozenset[str]] = frozenset()
    # whether a read bound here takes queries; one that doesn't returns the entries it reaches
    takes_queries: ClassVar[bool] = True
    # whether `retention` gives a policy, so a request's layout sizes the pages under the read
    keeps_window: ClassVar[bool] = False
    # whether the read runs a plan its step builds, so its resource has a spec and its calls need the step open
    plans: ClassVar[bool] = True
    # whether it runs an `Attend` that declares a position bias or sinks; `_bindings` refuses one anywhere else
    takes_read_args: ClassVar[bool] = False
    def writes_snapshots(self, op: Op) -> bool:
        """Whether the model's kernels that run ``op`` on the pool's blocks write its prefix snapshots too
        (`snapshot_rows`), where no resource of the update's own does."""
        del op
        return False

    @property
    def kept_window_binding(self) -> "OpBinding | None":
        """The binding that runs the op through a kept window, None where none does."""
        return None

    def check(self, array: Array, key: str, declared: Read | Op | Positions) -> None:
        """Raise ``ValueError`` on what today's resources can't run, naming ``array``."""
        return

    def for_mask(self, mask: Mask) -> "OpBinding":
        """The binding that runs the op through ``mask``: `kept_window_binding` through a kept window, and this one
        through any other mask. The one place a mask picks a binding, by its type or a field."""
        kept = self.kept_window_binding if _keeps_window(mask) and not mask.whole_pages else None
        return self if kept is None else kept

    def retention(self, key: str, layout: Layout) -> RetentionPolicy | None:
        """What the pages under the read ``key`` keep of a request laid out as ``layout``, None for every entry."""
        return None

    def specs(self, array: Array, key: str, declared: Read | Op | Positions) -> list[NodeResourceSpec]:
        return []

    def steps(
        self, array: Array, key: str, op: Read | Op | Positions, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        """Add the step of ``op``'s resource under ``key``, for ``array``'s ``declared`` step over ``segments``."""
        return

    def block(self, tensor: TensorType) -> RecurrentBlockConfig:
        """The pool's block for a field the op writes, declared as ``tensor``."""
        return _block(tensor)

    def stored(self, value: torch.Tensor) -> torch.Tensor:
        """``value`` in the layout `block` gives its field in the pool."""
        return value

    def from_stored(self, stored: torch.Tensor) -> torch.Tensor:
        """``stored``, read from the pool, in the layout the op declares its field in."""
        return stored

    def resource(self, array: Array, key: str) -> str:
        """The key of the resource the op under ``key`` runs on."""
        return key

    def leg(self, bound: BoundOp, leased: bool, keeps: bool) -> str | None:
        """The key ``bound`` runs under on a step with or without a slot lease (``leased``) that keeps its adds or not
        (``keeps``), where the binding builds a second kernel under the read's own key; None where it runs on the
        paged spec its read is grouped into."""
        return None

    def layout(self, field: str) -> "OpBinding":
        """The binding whose `block`, `stored` and `from_stored` lay out ``field``, one the op writes."""
        return self

    def verify_blocks(self, array: Array) -> Mapping[str, RecurrentBlockConfig]:
        """The pool blocks beyond ``array``'s fields that the op, a Value's update, keeps between verify steps."""
        return EMPTY

    def settles(self, array: Array) -> bool:
        """Whether the op, a Value's update, settles ``array``'s verify steps: by default, one that keeps verify
        blocks between them.

        A recurrent update settles one of two ways. KDA keeps each slot's last block (`verify_blocks`) and its own
        Triton kernels replay the kept prefix at the next step, so its settle writes counts alone, but part of the
        entry lives in those blocks between steps and the Value is never read whole. GDN keeps nothing: its settle
        reruns the kept tokens inside the step through the forward's kernel, since FlashInfer has no kernel that
        replays a kept GDN block outside SM100 and SM103 (`GDNManager.settle`). A new op reruns in the step as GDN
        does, which costs one more pass over the block and leaves the Value whole for every reader, unless its own
        kernels replay a kept block, as KDA's do."""
        return bool(self.verify_blocks(array))

    def settle(self, run: Any, kept: torch.Tensor, label: str) -> None:
        """Settle this verify step on ``run``, the update's: row r keeps what its first ``kept[r]`` tokens ran."""
        raise ValueError(f"{type(self).__name__} settles no verify step")

    def apply(self, spec: NodeResourceSpec | None, settings: Mapping[str, Any]) -> None:
        """Set ``settings``, the op's `kernel_settings`, on ``spec``, its resource's."""
        for field, value in settings.items():
            setattr(spec.config, field, value)

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> Any:
        """What a handle calls to run the op, on the resource under ``key``."""
        return resources[key]

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        """Give ``handle`` ``run``, what it calls for the op under ``key``."""
        raise _no_layout(handle.array, f"{key!r} binds through {type(self).__name__}, which no paged array holds")


class PagedAttend(OpBinding):
    """`Attend` on a paged array: an `AttentionSpec` over the array's pool. An `Attend` that declares a position bias or
    sinks runs on the attention that takes them (`AttnBackend.REL_BIAS`), causally or through a window."""

    kernel_settings = frozenset({"splits", "decode_fmha", "decode_tensor_cores"})
    takes_read_args = True

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Causal | Window | Bidirectional | DraftBlock):
            raise _no_layout(array, f"reads[{key!r}].mask must be Causal, Window, Bidirectional or DraftBlock, the "
                                    "masks AttentionConfig has")
        if not read.packed:
            raise _no_layout(array, f"reads[{key!r}].packed is False, and the paged kernels take packed queries")
        if read.op.read_args and not isinstance(read.mask, Causal | Window):
            raise _no_layout(array, f"reads[{key!r}] declares {sorted(read.op.read_args)} through "
                                    f"{type(read.mask).__name__}, and the kernel that takes them reads through Causal "
                                    "or Window only")

    @property
    def kept_window_binding(self) -> OpBinding:
        return PAGED_KEPT_WINDOW

    def for_mask(self, mask: Mask) -> OpBinding:
        if isinstance(mask, BlockCausal):
            return BLOCK_CAUSAL_ATTEND
        if _keeps_window(mask) and mask.whole_pages:
            return PAGE_WINDOW_ATTEND
        return super().for_mask(mask)

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        if isinstance(read.mask, Window):
            window = read.mask.size
        elif isinstance(read.mask, DraftBlock):
            window = read.mask.window
        else:
            window = None
        # AttentionConfig.layers counts among the pool's layers
        kv_layer = pool_layers(array)
        return [AttentionSpec(
            resource_key=key, nodes=array.nodes,
            config=AttentionConfig(
                kv_cache=array.name,
                sliding_window=window,
                layers=tuple(kv_layer[layer] for layer in sorted(read_layers(array, read)))
                if window is not None else None,
                sm_scale=read.op.scale,
                # a spec field, so a backend that can't hide keys refuses it at startup (`_refuse_unread`)
                hide_last=read.mask.hide_last if isinstance(read.mask, DraftBlock) else 0,
                verify_span=array.verify_span,
                # where it changes the plan alone, a window counted back from the row's end or a verify block, so a
                # plain bidirectional read still shares its layers' resource with a causal one
                block_queries=not read.mask.uses_query_position and (window is not None or array.verify_span > 1),
                position_bias=read.op.position_bias,
                sinks=read.op.sinks,
                output_gate=read.op.gate,
            ),
        )]

    def steps(self, array: Array, key: str, read: Read, declared: ArrayStep, segments, steps: dict[str, Any]) -> None:
        steps[key] = AttentionStep(segments=segments, causal=read.mask.uses_query_position, verify=declared.verify,
                                   fixed_layout=declared.fixed_layout)

    def apply(self, spec: NodeResourceSpec | None, settings: Mapping[str, Any]) -> None:
        """The decode keys go through the spec's own YAML path and its checks, as they do under `resources:`."""
        decode = {field: settings[field] for field in settings.keys() & {"decode_tensor_cores", "decode_fmha"}}
        super().apply(spec, {field: settings[field] for field in settings.keys() - decode.keys()})
        if decode:
            spec.apply_yaml_overrides(**decode)

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.reads[key] = run


class EagerDenseAttend(PagedAttend):
    """`Attend` on a paged array that runs the dense kernel on a step with no slot lease that keeps nothing, and the
    paged one on a leased step, whose graph replays, and on a step that keeps its adds, so every entry the pages keep
    comes from one kernel. The dense kernel is a spec under the read's own key, beside the paged spec of its group."""

    takes_read_args = False

    kernel_settings = PagedAttend.kernel_settings | {"eager_backend"}

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Bidirectional):
            raise _no_layout(array, f"reads[{key!r}].mask must be Bidirectional to take eager_backend dense, since the "
                                    "dense kernel has no causal plan and no window")
        if read.op.scale is not None:
            raise _no_layout(array, f"reads[{key!r}].op.scale must be None to take eager_backend dense, since the "
                                    "dense kernel attends at head_dim ** -0.5 and the paged one at the scale")

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        dense = AttentionSpec(
            resource_key=key, nodes=array.nodes, config=AttentionConfig(kv_cache=array.name, backend=AttnBackend.DENSE),
        )
        return [*super().specs(array, key, read), dense]

    def leg(self, bound: BoundOp, leased: bool, keeps: bool) -> str | None:
        return None if leased or keeps else bound.key

    def apply(self, spec: NodeResourceSpec | None, settings: Mapping[str, Any]) -> None:
        super().apply(spec, {field: value for field, value in settings.items() if field != "eager_backend"})


class PagedBlockCausal(PagedAttend):
    """`Attend` through `BlockCausal` on a paged array: a `BlockCausalAttentionSpec` over the array's pool."""

    takes_read_args = False

    kernel_settings = frozenset()

    def check(self, array: Array, key: str, read: Read) -> None:
        if not read.packed:
            raise _no_layout(array, f"reads[{key!r}] declares packed=False, and the block-causal kernel takes packed "
                                    "rows")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None: a block-causal read is its array's read on "
                                    "every walk")

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        return [BlockCausalAttentionSpec(
            resource_key=key, nodes=array.nodes, config=AttentionConfig(kv_cache=array.name, sm_scale=read.op.scale),
            block_size=read.mask.size,
        )]

    def steps(
        self, array: Array, key: str, read: Read, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        steps[key] = AttentionStep(segments=segments, causal=False)


BLOCK_CAUSAL_ATTEND = PagedBlockCausal()


class PagedCrossAttend(PagedAttend):
    """`Attend` with ``queries`` on a paged array: a `CrossAttentionSpec` over the array's pool, planned by the queried
    array's segments."""

    takes_read_args = False

    kernel_settings = frozenset({"decode_tensor_cores"})

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Bidirectional):
            raise _no_layout(array, f"reads[{key!r}].mask must be Bidirectional, the mask CrossAttentionConfig has")
        if read.op.scale is not None:
            raise _no_layout(array, f"reads[{key!r}].op.scale must be None, since CrossAttentionConfig has no scale")
        super().check(array, key, read)
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since CrossAttentionConfig has no walk")

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        return [CrossAttentionSpec(
            resource_key=key, nodes=array.nodes,
            config=CrossAttentionConfig(
                kv_cache=array.name, query_kv_cache=read.queries, context_label=_plan_label(array, array),
            ),
        )]

    def steps(self, array: Array, key: str, read: Read, declared: ArrayStep, segments, steps: dict[str, Any]) -> None:
        steps[key] = AttentionStep(segments=segments, causal=False)


class FlexAttend(OpBinding):
    """`Attend` on a ring: the flex attention resource every read of the array shares, which its storage builds and
    steps."""

    def check(self, array: Array, key: str, read: Read) -> None:
        if read.mask.tokens == 1 and read.mask.stride == 1:
            raise _no_layout(array, f"reads[{key!r}].mask is a FrameWindow of 1-entry frames, which sees what "
                                    f"Window({read.mask.frames}) sees; declare that")
        if not fits_block_mask(read.mask.tokens):
            raise _no_layout(array, f"reads[{key!r}].mask.tokens is {read.mask.tokens}, which doesn't fill whole "
                                    "blocks of a flex block mask")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since a ring's reads share one plan a step")
        if read.packed:
            raise _no_layout(array, f"reads[{key!r}] takes packed queries, and flex attends rows of one frame; declare "
                                    "packed=False")
        if read.op.scale is not None:
            raise _no_layout(array, f"reads[{key!r}].op.scale must be None, since the ring's flex attention attends at "
                                    "head_dim ** -0.5")

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.reads[key] = run


def _check_window(array: Array, key: str, read: Read) -> None:
    """Raise ``ValueError`` where the kept-window read ``key`` shares a walk with another read, or takes queries."""
    shared = sorted(other for other, each in array.reads.items() if other != key and _share_a_walk(read, each))
    if shared:
        raise _no_layout(array, f"reads[{key!r}] keeps a window beside reads {shared}, which share one of its "
                                "walks or name none, so they would reach entries the window releases")
    if read.queries is not None:
        raise _no_layout(array, f"reads[{key!r}].queries must be None, since the window is cut per row of its "
                                "own array")


def _window_sizes(key: str, layout: Layout) -> KeptWindow:
    kept = layout.kept_windows.get(key)
    if kept is None:
        raise RuntimeError(f"state_layout: kept_windows gives no sizes for the kept-window read {key!r}")
    if not kept.window:
        raise RuntimeError(f"state_layout: kept_windows[{key!r}] keeps no window, and a pool keeps one of at least 1 "
                           "entry")
    if kept.grows is not None:
        raise RuntimeError(f"state_layout: kept_windows[{key!r}].grows is {kept.grows!r}, and a request's layout "
                           "gives its sizes whole")
    return kept


class KeptWindowBinding(OpBinding):
    """A read through a kept window. Its storage releases what the window no longer reaches, so the array's other reads
    run on other walks, and each request's layout sizes it."""

    keeps_window = True

    def check(self, array: Array, key: str, read: Read) -> None:
        _check_window(array, key, read)
        if read.mask.last_first:
            raise _no_layout(array, f"reads[{key!r}].mask.last_first, and the rolling store keeps a step's adds in "
                                    "order")

    def retention(self, key: str, layout: Layout) -> RetentionPolicy:
        kept = _window_sizes(key, layout)
        return RetentionPolicy(context_budget=kept.window, protected_prefix=kept.sink)

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.reads[key] = run


class PagedKeptWindow(OpBinding):
    """A kept window on a paged array, which `for_mask` binds for a read with an op and for one without, and which
    nothing runs: the rolling store holds a kept window (`storage_of`)."""

    def check(self, array: Array, key: str, read: Read) -> None:
        raise _no_layout(array, f"reads[{key!r}] keeps a window, which only the rolling store holds: an array of one "
                                "label and no positions, whose one read names no walks and no queries")


PAGED_KEPT_WINDOW = PagedKeptWindow()


class PagedNoOp(OpBinding):
    """A read with no op on a paged array, which nothing runs; one through a kept window is refused as a kept window
    (`PagedKeptWindow`)."""

    @property
    def kept_window_binding(self) -> OpBinding:
        return PAGED_KEPT_WINDOW

    def check(self, array: Array, key: str, read: Read) -> None:
        raise _no_binding(PAGED, array, f"reads[{key!r}].op", update=False)


# the labels of a rolling read's ragged plan: the step's queries, and the one range of the store they attend
_QUERIES, _REACH = "queries", "reach"


class RollingAttend(KeptWindowBinding):
    """`Attend` through a kept window on the rolling store: the ragged cross kernel over the one range the store keeps
    each row's sink, window and step in, which its storage plans with the store's step."""

    def check(self, array: Array, key: str, read: Read) -> None:
        super().check(array, key, read)
        if not read.packed:
            raise _no_layout(array, f"reads[{key!r}] declares packed=False, and the kept-window kernel takes packed "
                                    "queries")

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        heads, head_dim, dtype = _kv_entry(array, "RaggedAttentionConfig")
        return [RaggedCrossAttentionSpec(resource_key=key, nodes=array.nodes, config=RaggedAttentionConfig(
            num_qo_heads=read.op.q_heads, num_kv_heads=heads, head_dim=head_dim, dtype=dtype, sm_scale=read.op.scale,
        ))]

    def steps(
        self, array: Array, key: str, read: Read, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        """Nothing: `RollingStorage.steps` plans the read from the store's positions."""


class PageWindowAttend(PagedAttend):
    """`Attend` through a kept window cut on the pool's pages. The pool releases whole pages and the read attends
    every entry the row still holds, so it runs on the kernels of a read with no window."""

    takes_read_args = False

    keeps_window = True

    def check(self, array: Array, key: str, read: Read) -> None:
        super().check(array, key, read)
        _check_window(array, key, read)
        if read.mask.last_first:
            raise _no_layout(array, f"reads[{key!r}].mask.last_first, and a window of whole pages keeps a step's adds "
                                    "in order")

    def retention(self, key: str, layout: Layout) -> RetentionPolicy:
        kept = _window_sizes(key, layout)
        return RetentionPolicy(context_budget=kept.window, protected_prefix=kept.sink)


PAGE_WINDOW_ATTEND = PageWindowAttend()


class PageWindowEagerDense(PageWindowAttend, EagerDenseAttend):
    """`PageWindowAttend` with the dense kernel on its eager steps, whose prefix is every entry the row holds."""


class RollingReach(KeptWindowBinding):
    """A read with no op through a kept window on the rolling store, which runs on the store itself."""

    takes_queries = False

    def resource(self, array: Array, key: str) -> str:
        return array.name


class PagedRead(Protocol):
    """What a paged handle asks of whatever runs a layer's read: an attention resource, or what a binding puts in
    its place."""

    @property
    @abstractmethod
    def requires_kv_write(self) -> bool: ...

    @abstractmethod
    def reads_step_kv(self, label: str | None = None) -> bool: ...

    @abstractmethod
    def run(
        self, q: torch.Tensor | None, label: str, kv_cache_layer: torch.Tensor, k=None, v=None, layer_idx: int = 0,
        **read_args: torch.Tensor,
    ) -> torch.Tensor | Reached:
        """``read_args``: what the read's `Attend` declares each read passes, ``bias_logits``, ``sinks`` and
        ``gate``, for the one backend that takes them (`AttnBackend.REL_BIAS`)."""

    @abstractmethod
    def select_last_hidden(self, x: torch.Tensor, label: str = "main") -> torch.Tensor: ...

    def read_rows(self, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The rows the step's read attends, as its kernel sees them (`calls.read_rows`)."""
        ...


class PagedLatentAttend(OpBinding):
    """`LatentAttend` on a latent array: FlashInfer's MLA attention over the array's pool."""

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Causal | Selected):
            raise _no_layout(array, f"reads[{key!r}].mask must be Causal or Selected, the masks a latent read plans")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since FlashInfer's MLA plan has no walk")
        if not read.packed:
            raise _no_layout(array, f"reads[{key!r}] declares packed=False, and FlashInfer's MLA kernel takes packed "
                                    "queries")

    def specs(self, array: Array, key: str, read: Read) -> list[NodeResourceSpec]:
        return [AttentionSpec(
            resource_key=key, nodes=array.nodes,
            config=AttentionConfig(kv_cache=array.name, backend=AttnBackend.FLASHINFER_MLA, sm_scale=read.op.scale),
        )]

    def steps(
        self, array: Array, key: str, read: Read, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        steps[key] = AttentionStep(segments=segments, causal=read.mask.uses_query_position)

    def for_mask(self, mask: Mask) -> OpBinding:
        return SELECTED_LATENT_ATTEND if isinstance(mask, Selected) else self

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> "_LatentRead":
        return _LatentRead(array, resources[key])

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.reads[key] = run


class _LatentRead:
    """What a latent array's read runs: the MLA resource's absorbed attention, which reads the pages alone and takes
    the rope query in place of k and v."""

    def __init__(self, array: Array, attn: Any):
        self._array = array
        self._attn = attn

    @property
    def requires_kv_write(self) -> bool:
        return self._attn.requires_kv_write

    def run(
        self, q: torch.Tensor, *, label: str, kv_cache_layer: torch.Tensor, q_pe: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if selected is not None:
            raise ValueError(f"Array {self._array.name!r}: selected, on a read whose mask picks no positions")
        return self._attn.run(q, label=label, kv_cache_layer=kv_cache_layer, q_pe=q_pe)

    def select_last_hidden(self, x: torch.Tensor, label: str = "main") -> torch.Tensor:
        return self._attn.select_last_hidden(x, label=label)


class HoledLatentAttend(PagedLatentAttend):
    """`LatentAttend` on a holed array."""

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Causal):
            raise _no_layout(array, f"reads[{key!r}].mask must be Causal, the one mask a holed array's marks are "
                                    "written for")
        super().check(array, key, read)

    def for_mask(self, mask: Mask) -> OpBinding:
        return self


class SelectedLatentAttend(PagedLatentAttend):
    """`LatentAttend` through a `Selected` mask: DSA's attention over each row's picks, on the DSA resource of the array
    ``of`` names, and FlashInfer's MLA plan for a step whose rows reach no more than they pick."""

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> "_SelectedRead":
        # ``key`` is the first read on this resource, and the reads sharing it share its mask and scale
        read = array.reads[key]
        return _SelectedRead(array, resources[key], resources[read.mask.of], read.op.scale)


SELECTED_LATENT_ATTEND = SelectedLatentAttend()


class _SelectedRead(_LatentRead):
    """A latent read through a `Selected` mask, which runs the dense plan where the model passes no picks."""

    def __init__(self, array: Array, attn: Any, dsa: Any, scale: float):
        super().__init__(array, attn)
        self._dsa, self._scale = dsa, scale

    def run(
        self, q: torch.Tensor, *, label: str, kv_cache_layer: torch.Tensor, q_pe: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if selected is None:
            return self._attn.run(q, label=label, kv_cache_layer=kv_cache_layer, q_pe=q_pe)
        # the check reads the picks on the host, which a capture can't
        if _DEBUG_ASSERTS and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            self._check_distinct(selected)
        return self._dsa.attend(selected, q, q_pe, kv_cache_layer, self._scale, label=label)

    def _check_distinct(self, selected: torch.Tensor) -> None:
        picks = selected.sort(dim=1).values
        twice = ((picks[:, 1:] == picks[:, :-1]) & (picks[:, 1:] >= 0)).any(dim=1)
        if twice.any():
            raise ValueError(f"Array {self._array.name!r}: selected names a position twice in row "
                             f"{int(twice.nonzero()[0])}")


class DsaTopK(OpBinding):
    """`TopK` on a key array on its latent array's pages: the paged DSA resource, whose spec and step the paged key
    storage builds. A row of the aux planes is the token's ``k``, and a step whose rows reach no more than the count
    attends densely."""

    # what the read's `add` takes beside the entry's fields
    add_inputs: ClassVar[frozenset[str]] = frozenset()
    # whether a step whose rows reach no more than the count attends densely, which `selects` reports
    dense_below_topk: ClassVar[bool] = True

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, Causal):
            raise _no_layout(array, f"reads[{key!r}].mask must be Causal, the reach DSA's selection scores")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since DSA's plan has no walk")
        if not read.packed:
            raise _no_layout(array, f"reads[{key!r}] declares packed=False, and DSA's selection takes packed queries")

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def row(self, array: Array, read: Read) -> IndexRow:
        """The layout of a row of the aux planes, which holds a token's entry."""
        return IndexRow(array.entry.tensors["k"].shape[0])

    def config(self, array: Array, read: Read, latent: str, scale: float) -> DSAConfig:
        """The DSA resource's config for ``array``'s pick ``read``, whose picks ``latent`` attends at ``scale``."""
        row = self.row(array, read)
        return DSAConfig(
            kv_cache=latent, topk=read.op.count, kpool=row.kpool, sm_scale=scale,
            dense_below_topk=self.dense_below_topk, index_head_dim=row.head_dim, index_heads=read.op.heads,
        )

    def add(
        self, handle: "PagedKeyHandle", layer: int, keep: bool | None, fields: dict[str, torch.Tensor],
    ) -> None:
        """Record ``handle``'s add on ``layer`` and write its ``fields``, whose names it has checked, into the layer's
        aux plane."""
        handle._record_add(layer, keep)
        handle._dsa.write_index(handle._pool_layer[layer], fields["k"], label=handle.label)


class DsaKPoolTopK(DsaTopK):
    """`KPoolTopK` on the same storage. A row of the aux planes is ``[k | gate | key of the pool ending there]``, an
    add pools each pool it completes with the layer's ``prior``, and every step picks."""

    add_inputs = frozenset({"prior"})
    dense_below_topk = False

    def row(self, array: Array, read: Read) -> IndexRow:
        return IndexRow(array.entry.tensors["k"].shape[0], read.op.pool)

    def add(
        self, handle: "PagedKeyHandle", layer: int, keep: bool | None, fields: dict[str, torch.Tensor],
        prior: torch.Tensor,
    ) -> None:
        op, width = handle._op, fields["k"].shape[-1]
        if tuple(prior.shape) != (op.pool, width):
            raise handle._refusal(f"a prior of shape {tuple(prior.shape)}, and its KPoolTopK read pools {op.pool} "
                                  f"entries of {width} channels")
        handle._record_add(layer, keep)
        handle._dsa.write_index(handle._pool_layer[layer], fields["k"], fields["gate"], prior, label=handle.label)


class PositionsBinding(OpBinding):
    """An array's `Positions`, which a position resource keeps per request under `position_key`, with the `Rope` its
    calls rotate by."""

    def specs(self, array: Array, key: str, declared: Positions) -> list[NodeResourceSpec]:
        return [_position_spec(array)]

    def steps(
        self, array: Array, key: str, positions: Positions, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        # a step that keeps nothing doesn't advance the counter
        advance = declared.advance if declared.keep else (0,) * len(segments)
        steps[key] = PositionStep(segments=segments, advance=advance, pos_ids=declared.position_ids)

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        """Set the handle's position resource, and the dtype the declared `Rope` rotates in, None for the query's."""
        rope = handle.array.positions.rope
        handle.positions, handle.rope_dtype = run, None if rope is None else rope.dtype


class CounterPositions(OpBinding):
    """`Positions` with no `Rope`, on an array whose own resource counts each row's entries and answers `position`."""

    def check(self, array: Array, key: str, positions: Positions) -> None:
        if positions.rope is not None:
            raise _no_layout(array, "positions.rope, and its storage keeps no position ids to rotate at")

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def steps(
        self, array: Array, key: str, positions: Positions, declared: ArrayStep, segments, steps: dict[str, Any],
    ) -> None:
        if declared.advance is not None or declared.position_ids is not None:
            raise _no_layout(array, "a step sets advance or position_ids, and its storage counts each row's entries")

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.positions = _Counter(handle.array, run)


class _Counter:
    """The positions of a resource that counts each row's entries: `position` and nothing else."""

    def __init__(self, array: Array, run: Any):
        self._array = array
        self.position = run.position

    def pos_ids(self, label: str) -> torch.Tensor:
        raise _no_layout(self._array, "positions(), and its positions are a count with no ids")

    def apply_qk(
        self, q: torch.Tensor, k: torch.Tensor | None, *, label: str, rope_dtype: torch.dtype,
        pos_ids: torch.Tensor | None = None,
    ) -> tuple:
        raise _no_layout(self._array, "rope(), and its positions declare no Rope")


def _refuse_keyed_rows(handle: ArrayHandle, kv: Any, segments: Sequence[Segment], ctx) -> None:
    """Refuse a verify step with a real row on a walk whose adds under its label the prefix cache keys, replays
    included: the analysis lets a verifying array take keys that stop at the prompt, and a settle drops entries such
    keys would name, after its commit has published their full pages."""
    for segment in segments:
        walk = ctx.walk_of(segment.request_id)
        if ctx.is_real_row(segment.request_id) and walk in kv.prefix_cache.keyed_walks(segment.label):
            raise handle._refusal(f"a verify step on walk {walk!r}, whose adds under label {segment.label!r} the "
                                  "prefix cache keys, and a settle drops some of them; keys stop at the prompt")


class Rewind(OpBinding):
    """Verify steps on a paged pool. The pool keeps each verify block whole, and the KV and position resources each
    move their stream back by what its row didn't keep, before anything reads its length again."""

    def check(self, array: Array, key: str, verify: Verify) -> None:
        if len(array.nodes) > 1:
            raise _no_layout(array, f"verify_span {verify.span} on nodes {sorted(array.nodes)}: a step publishes its "
                                    "lengths before the next admit takes its rejected entries back, so another node "
                                    "would read them")

    def resource(self, array: Array, key: str) -> str:
        return array.name

    @staticmethod
    def scratch(span: int) -> int:
        """From one entry short of the cap, the final block can write ``span`` entries, and the next block
        already in flight can write another ``span`` before the stop lands."""
        return 2 * span - 1

    def rows(self, layout: Layout, span: int) -> Layout:
        return replace(layout, scratch=max(layout.scratch, self.scratch(span)))

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        """Give ``handle`` the run of its verify steps over ``run``, the array's pool."""
        handle.verify = RewindRun(handle, run)


class _CountTable:
    """A verify step's counts on the host, row 0 the step's number and row r the count of its row r, copied there
    from ``staging`` on the device by a copy a capture records. Past its rows it holds every one of ``ranks`` TP
    ranks' counts, where the debug compare gathers them, gathered on the device into ``gathered`` too. ``landed`` is
    recorded right after the copies inside the captured graph when the platform supports external capture events (so a
    read waits for the counts rather than the rest of the forward), and on the replay stream at commit otherwise."""

    def __init__(self, rows: int, ranks: int, device: torch.device):
        from mstar.platforms import current_platform

        self.rows, self.ranks = rows, ranks
        self.host = torch.zeros(1 + rows * (1 + ranks), dtype=torch.int64, pin_memory=device.type == "cuda")
        self.staging = torch.zeros(rows, dtype=torch.int64, device=device)
        self.gathered = torch.zeros(rows * ranks, dtype=torch.int64, device=device) if ranks else None
        self._external_event = current_platform.supports_external_capture_events()
        self.landed = (
            torch.cuda.Event(external=self._external_event) if device.type == "cuda" else None
        )

    @property
    def external_event(self) -> bool:
        """Whether ``landed`` is an external capture event recorded inside captured graphs."""
        return self._external_event

    def land(self, source: "_CountTable", number: int, rows: int) -> None:
        """Copy ``source``'s counts of a step of ``rows`` rows, numbered ``number``, from the device, on the current
        stream: behind the step that settled them."""
        self.host[0] = number
        self.host[1:rows + 1].copy_(source.staging[:rows], non_blocking=True)
        if self.ranks:
            start = 1 + self.rows
            self.host[start:start + rows * self.ranks].copy_(source.gathered[:rows * self.ranks], non_blocking=True)
        if self.landed is not None:
            self.landed.record()


class _Counts:
    """A verify step's `Correction`: each request of ``rows`` moves back by the entries of its row's verify block it
    didn't keep, once ``run`` has committed ``due_after`` steps of its array. The counts are read from the step's table
    when the first request is applied. A read that raises on the table keeps nothing, so every later read of the
    step's rows raises too, and one that raises on a count outside its row's block raises on every read of that row:
    its request never runs again at a length its step didn't write (`HeldCorrections` keeps a move whose read
    raises)."""

    def __init__(
        self, table: _CountTable, number: int, label: str, spans: tuple[int, ...], rows: dict[Any, int],
        run: "RewindRun", due_after: int,
    ):
        self._table, self._number, self._spans, self._done = table, number, spans, table.landed
        self.label, self.rids, self._rows = label, rows.keys(), rows
        self._run, self._due_after = run, due_after
        self._kept: list[int] | None = None

    def due(self) -> bool:
        return self._run.commits >= self._due_after

    def delta(self, rid: Any) -> int:
        if self._kept is None:
            if self._done is not None:
                self._done.synchronize()
            number = int(self._table.host[0])
            if number != self._number:
                raise RuntimeError(f"the count table of verify step {self._number} was overwritten by step {number} "
                                   "before its counts were applied")
            kept = self._table.host[1:len(self._spans) + 1].tolist()
            self._compare_ranks(kept)
            self._kept = kept
        row = self._rows[rid]
        kept, span = self._kept[row], self._spans[row]
        # checked here, on counts the host has read anyway: one past the block moves the stream past what was written
        if not 1 <= kept <= span:
            raise RuntimeError(f"verify step {self._number} settles {kept} kept entries of row {rid}, whose verify "
                               f"block holds {span}")
        return kept - span

    def _compare_ranks(self, kept: list[int]) -> None:
        table = self._table
        if not table.ranks:
            return
        start = 1 + table.rows
        ranks = table.host[start:start + table.ranks * len(self._spans)].view(table.ranks, -1).tolist()
        if any(counts != kept for counts in ranks):
            raise RuntimeError(f"the TP ranks settled verify step {self._number} differently, {ranks}, and each "
                               "would move its own pages by its own counts")


class RewindRun(VerifyRun):
    """The verify steps of a paged array. Each settles into a count table on the host: one per capture slot, made at
    capture, and for eager steps one per commit a correction waits through, two at least.

    A step's correction falls due ``lag`` of the array's commits after its own: 1 where the next step is planned once
    this one's counts are on the host, so they apply at the next admit, and 2 where it is planned while this one runs,
    so a request holds this step's correction and the next one's. The commits are numbered the same on every TP rank,
    so every rank applies a count at the same admit. Lag 2 only moves the host's lengths: it is right where the step
    planned ahead places its entries after the ones this step kept, on the device, which the engine checks before it
    sets it (`Engine._plan_verify_ahead`, a node verifying on resident tables).

    At lag 2 a step's counts also go, at its commit, to a host table of that commit's own (`_CountTable.land`), which
    its correction reads. A step planned ahead on a capture slot and thrown away lets the step after it take this
    step's slot, and its replay writes that slot's table before this correction applies."""

    def __init__(self, handle: ArrayHandle, kv: Any, lag: int = 1):
        super().__init__(handle)
        self.lag = 1
        self.set_lag(lag)
        # the array's steps committed outside capture
        self.commits = 0
        self._kv = kv
        self._device = kv.layer_view(0).device
        # under MSTAR_KV_DEBUG_ASSERTS, the pool's TP group, whose ranks must settle the same counts
        self._group = kv.tp_group if _DEBUG_ASSERTS else None
        self._ranks = 0 if self._group is None or self._group.world_size == 1 else self._group.world_size
        self._tables: dict[tuple, _CountTable] = {}
        self._number = 0
        # this step's table while it verifies, and its segments
        self._table: _CountTable | None = None
        self._segments: Sequence[Segment] = ()
        self._settled = False

    holds_corrections: bool = True
    # whether a step has handed the resources a correction, after which the lag stays as it is
    _corrected = False

    def set_lag(self, lag: int) -> None:
        """Let each step's correction fall due ``lag`` commits after its own: set before the first one's (the engine
        sets it after capture), since a correction held under one lag reads a landed table another lag's ring could
        give a later step."""
        assert lag >= 1, f"a verify step's correction falls due at an admit after its commit, and lag is {lag}"
        assert lag == self.lag or not self._corrected, (
            f"a verify run's lag moves from {self.lag} to {lag} after its steps' corrections began"
        )
        self.lag = lag

    def apply_held(self) -> frozenset:
        """Apply every correction the array's resources hold, due or not, on every TP rank alike: after a refused
        admit, where at a lag past 1 the requests holding one not due can't be moved to make room, and no step commits
        to make it due. Returns the requests whose pool held one, which every rank's does alike."""
        held = self._kv.apply_held_corrections()
        if self.handle.positions is not None:
            self.handle.positions.apply_held_corrections()
        return held

    def begin(self, declared: ArrayStep, segments: Sequence[Segment], ctx) -> None:
        self._table = None
        refusal = self.handle._refusal
        # Past lag 1 a row's host length still counts the entries the verify steps before it may not keep; only a
        # resident replay places a block off the device's.
        on_host = self.lag > 1 and not ctx.capture and ctx.resident is None
        if not declared.verify:
            held = on_host and sorted({s.request_id for s in segments if not self._kv.settled(s.request_id)}, key=str)
            if held:
                raise refusal(f"a step planned on the host at lag {self.lag} of {held}, whose host lengths still "
                              "count entries a verify step before it may not keep")
            return
        if ctx.repeats > 1:
            raise refusal(f"a verify step whose capture replays {ctx.repeats} times, and its count table holds one "
                          "step's counts")
        if on_host:
            raise refusal(f"a verify step planned on the host at lag {self.lag}: its rows' host lengths still count "
                          "the entries the steps before it may not keep, and only a resident replay places its block "
                          "off the device's")
        if not ctx.replays:
            self._check(declared, segments)
        _refuse_keyed_rows(self.handle, self._kv, segments, ctx)
        lease = ctx.slot_lease
        captured = lease is not None and lease.bucket is not None
        # By the commit it will be, as its correction falls due: commit c's applies by the admit of commit c + lag's
        # step, ahead of that step's begin taking its table, and a step that never commits counts toward neither.
        key = (lease.slot, lease.bucket) if captured else ("eager", (self.commits + 1) % max(2, self.lag))
        table = self._tables.get(key)
        if table is None or (not captured and table.rows < len(segments)):
            table = self._tables[key] = _CountTable(len(segments), self._ranks, self._device)
        elif table.rows < len(segments):
            raise refusal(f"a verify step of {len(segments)} rows on capture slot {lease.slot}, and its slot's count "
                          f"table holds {table.rows}")
        self._number += 1
        # a capture leaves the number to its replays, each of which writes its own before its launch
        if not ctx.capture:
            table.host[0] = self._number
        self._table, self._segments, self._settled = table, segments, False

    def _check(self, declared: ArrayStep, segments: Sequence[Segment]) -> None:
        refusal = self.handle._refusal
        if not declared.keep or declared.forks or declared.placeholders:
            raise refusal("a verify step with keep=False, forks or placeholders, and a settle cuts only the blocks a "
                          "step keeps on the streams it adds to")
        if declared.advance is not None or declared.position_ids is not None:
            raise refusal("a verify step with advance or position_ids, and a settle moves each row's position back by "
                          "what its block didn't keep, as if it advanced by its span")
        span = self.handle.array.verify_span
        for segment in segments:
            if not 1 <= segment.span <= span:
                raise refusal(f"a verify step adds {segment.span} entries for row {segment.request_id}, and a verify "
                              f"block holds 1 to verify_span {span}")
        if len({segment.label for segment in segments}) > 1:
            raise refusal("a verify step over several labels, and its count table holds one row per request")

    def settle(self, kept: torch.Tensor) -> None:
        refusal = self.handle._refusal
        if self._table is None:
            raise refusal("settle on a step that doesn't verify")
        if self._settled:
            raise refusal("a second settle in one verify step")
        self._check_counts(kept)
        rows = len(self._segments)
        # checked at the host's read (`_Counts.delta`), after a resident replay moved the device length: detection only
        self._settled = True
        # in a resident capture, the graph's commit advances each row's device length by what it kept
        self._kv.resident_settle(kept)
        self._table.staging[:rows].copy_(kept[:rows])
        # Redundant at lag 2, where the correction reads the landed copy the commit makes, but a capture records it
        # before the engine sets the lag, which capture's results decide (`Engine._plan_verify_ahead`).
        self._table.host[1:rows + 1].copy_(self._table.staging[:rows], non_blocking=True)
        if self._ranks:
            # on the forward's stream, where every rank reaches it between the model's own collectives
            gathered = self._group.all_gather(self._table.staging[:rows], dim=0)
            self._table.gathered[:gathered.numel()].copy_(gathered)
            start = 1 + self._table.rows
            self._table.host[start:start + gathered.numel()].copy_(gathered, non_blocking=True)
        if self._table.landed is not None and (
            self._table.external_event
            or not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            self._table.landed.record()

    def end(self, ctx) -> None:
        if self._table is not None and not self._settled:
            raise self.handle._refusal("a verify step ends with no settle, and its pages keep every entry it added")

    def commit(self, ctx) -> None:
        if ctx.capture:
            return
        rows: dict[Any, int] = {}
        for row, segment in enumerate(self._segments if self._table is not None else ()):
            if ctx.is_real_row(segment.request_id):
                assert segment.request_id not in rows, (
                    f"a verify step with two rows of request {segment.request_id}, and its count table holds one row "
                    "per request"
                )
                rows[segment.request_id] = row
        if rows:
            spans = tuple(segment.span for segment in self._segments)
            table = self._table
            lease = ctx.slot_lease
            captured = lease is not None and lease.bucket is not None
            if self.lag > 1:
                # Commit c's correction applies at the admit of commit c + lag's step, before that step's commit takes
                # this table again.
                key = ("landed", self.commits % self.lag, table.rows)
                landed = self._tables.get(key)
                if landed is None:
                    landed = self._tables[key] = _CountTable(table.rows, self._ranks, self._device)
                landed.land(table, self._number, len(spans))
                table = landed
            elif table.landed is not None and not table.external_event and captured:
                # Where external events cannot be recorded inside capture, record on the replay stream at commit.
                table.landed.record()
            # One object for the step, which both resources hold until they apply it, held before this commit counts:
            # the resources' check that a row holds no correction its step's admit should have applied reads the
            # clock that admit read.
            counts = _Counts(table, self._number, self._segments[0].label, spans, rows, self, self.commits + self.lag)
            self._corrected = True
            self._kv.defer_correct_len(counts)
            if self.handle.positions is not None:
                self.handle.positions.defer_correct_len(counts)
        self.commits += 1


class Holes(OpBinding):
    """Verify steps on a holed array, whose pages keep each verify block whole."""

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def rows(self, layout: Layout, span: int) -> Layout:
        """The rows a request's ``layout`` takes in the pool. Its growth counts the entries a row keeps, one a verify
        step, and the pages keep each step's whole block of ``span``, its rejected entries as holes."""
        return replace(
            layout, growth=tuple((loop, slots * span) for loop, slots in layout.growth),
            max_growth=None if layout.max_growth is None else layout.max_growth * span,
        )

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.verify = HolesRun(handle, run)


class HolesRun(VerifyRun):
    """The verify steps of a holed array. Settle marks the entries each row didn't keep as holes, on every layer added
    so far, and an add after it marks its own layer, all in device ops a capture records, so no count reaches the
    host and nothing is rewound."""

    def __init__(self, handle: "HoledHandle", kv: Any):
        super().__init__(handle)
        self._kv = kv
        # this step's verify block and, once it has settled, each entry's mark, (rows * block, 1)
        self._block: int | None = None
        self._marks: torch.Tensor | None = None

    def begin(self, declared: ArrayStep, segments: Sequence[Segment], ctx) -> None:
        self._block = self._marks = None
        if not declared.verify:
            return
        _refuse_keyed_rows(self.handle, self._kv, segments, ctx)
        if ctx.replays:
            return
        spans, span = sorted({segment.span for segment in segments}), self.handle.array.verify_span
        if len(spans) != 1 or not 1 <= spans[0] <= span:
            raise self.handle._refusal(f"a verify step whose rows add {spans} entries, and a holed array marks one "
                                       f"block of 1 to verify_span {span} on every row")
        self._block = spans[0]

    def settle(self, kept: torch.Tensor) -> None:
        h = self.handle
        if self._block is None:
            raise h._refusal("settle on a step that doesn't verify")
        if self._marks is not None:
            raise h._refusal("a second settle in one verify step")
        self._check_counts(kept)
        keep = torch.arange(self._block, device=kept.device) < kept[:, None]
        self._marks = torch.where(keep.reshape(-1, 1), 0.0, HOLE)
        for layer in sorted(h._kept):
            self.mark(layer)

    def mark(self, layer: int) -> None:
        """Write this step's marks into the rope slot of ``layer``'s entries, once the step has settled."""
        if self._marks is None:
            return
        pages, offsets = self._kv.write_slots(self.handle.label)
        cache = self._kv.layer_view(self.handle._pool_layer[layer])
        cache[pages, offsets, self.handle._rank:] = self._marks.to(cache.dtype).expand(-1, HOLE_SLOT)

    def end(self, ctx) -> None:
        if self._block is not None and self._marks is None:
            raise self.handle._refusal("a verify step ends with no settle, and its rejected entries stay unmarked")


class RideRewind(OpBinding):
    """Verify steps on a key array, whose entries sit on its latent array's rows: the latent's settle takes a block's
    rejected rows back, and the next step writes its keys over them with its latents, so the keys settle with it."""

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.verify = RideRewindRun(handle)


class RideRewindRun(VerifyRun):
    """The verify steps of a key array on a rewound latent array. It takes a verify step of 1 to ``verify_span`` entries
    a row and no settle of its own."""

    def begin(self, declared: ArrayStep, segments: Sequence[Segment], ctx) -> None:
        if not declared.verify or ctx.replays:
            return
        span = self.handle.array.verify_span
        for segment in segments:
            if not 1 <= segment.span <= span:
                raise self.handle._refusal(f"a verify step adds {segment.span} entries for row "
                                           f"{segment.request_id}, and a verify block holds 1 to verify_span {span}")

    def settle(self, kept: torch.Tensor) -> None:
        raise self.handle._refusal("settle, and its entries sit on its latent array's rows, which that array's settle "
                                   "takes back")


class UpdateSettle(OpBinding):
    """Verify steps on a Value, which its settling update (`OpBinding.settles`) settles in the graph: one that keeps
    verify blocks the next step replays from (KDA's), or one that reruns the kept tokens in the step (GDN's)."""

    def check(self, array: Array, key: str, verify: Verify) -> None:
        _settling_update(array)

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.verify = UpdateSettleRun(handle)


class UpdateSettleRun(VerifyRun):
    """The verify steps of a Value. Where the settling update keeps verify blocks, part of the entry lives in them
    between steps, so the Value is never read whole. Where it reruns the step, the entry is whole between steps, and
    a read inside one comes before the layer's update, as in any step."""

    def __init__(self, handle: "ValueHandle"):
        super().__init__(handle)
        settling = _settling_update(handle.array)
        self._binding, self._run = settling.binding, handle._runners[type(settling.declared)]
        self._verifying = self._settled = False

    def begin(self, declared: ArrayStep, segments: Sequence[Segment], ctx) -> None:
        self._verifying, self._settled = declared.verify, False

    def check_read(self) -> None:
        if self._binding.verify_blocks(self.handle.array):
            raise self.handle._no_layout("a read of a Value that verifies, part of whose entry lives in its update's "
                                         "verify blocks between verify steps")

    def check_update(self) -> None:
        if self._settled:
            raise self.handle._refusal("an update after this verify step's settle")

    def settle(self, kept: torch.Tensor) -> None:
        h = self.handle
        if not self._verifying:
            raise h._refusal("settle on a step that doesn't verify")
        if self._settled:
            raise h._refusal("a second settle in one verify step")
        self._check_counts(kept)
        updated = set(h.array.entry.tensors) - h._step_written
        unrun = sorted({(field, layer) for field in updated for layer in h.array.layers} - h._updated)
        if unrun:
            raise h._refusal(f"settle before the updates of {unrun}, and it comes after the step's last update")
        # marked once the binding settled, so one that raises leaves the step unsettled for `end` to refuse
        self._binding.settle(self._run, kept, h.label)
        self._settled = True

    def end(self, ctx) -> None:
        if self._verifying and not self._settled:
            raise self.handle._refusal("a verify step ends with no settle, and its update keeps every token it ran")


class BoundedAttend(OpBinding):
    """`Attend` on an unbounded array: the bounded KV's attention, which stores the step's keys as it attends. No spec
    and no step, and its one kernel setting is the bounded KV's fp32 precision."""

    kernel_settings = frozenset({"ieee"})

    def check(self, array: Array, key: str, read: Read) -> None:
        heads, head_dim, _ = _kv_entry(array, "BoundedKVConfig")
        if read.packed:
            raise _no_layout(array, f"reads[{key!r}] takes packed queries, and the bounded kernels take rows padded to "
                                    "the step's longest span; declare packed=False")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since BoundedKVConfig has no walk")
        if read.op.scale is not None:
            raise _no_layout(array, f"reads[{key!r}].op.scale must be None, since the bounded kernels attend at "
                                    "head_dim ** -0.5")
        if read.layers is not None and read.layers != array.layers:
            raise _no_layout(array, f"reads[{key!r}].layers must be the array's, since the bounded kernel stores a "
                                    "layer's add at its read")
        if read.op.q_heads != heads:
            raise _no_layout(array, f"reads[{key!r}].op.q_heads is {read.op.q_heads}, and the bounded kernels run "
                                    f"one query head per head of the entry's {heads}")
        if not tiles_head_dim(head_dim):
            raise _no_layout(array, f"entry head_dim {head_dim}, and the bounded kernels tile a power of two of at "
                                    "least 16")
        if read.queries is not None:
            raise _no_layout(array, f"reads[{key!r}].queries must be None, since the bounded KV keeps each row's own "
                                    "entries")
        kept = isinstance(read.mask, Bidirectional)
        if kept and array.start_lengths is None:
            raise _no_layout(array, f"reads[{key!r}] keeps a window whose sizes grow from each row's start, and "
                                    "start_lengths is None")
        if kept and key not in array.kept_windows:
            raise _no_layout(array, f"kept_windows gives no base for the kept-window read {key!r}")
        if not kept and (array.start_lengths is not None or array.kept_windows):
            raise _no_layout(array, f"start_lengths or kept_windows beside the Window read {key!r}, whose size is "
                                    "its own")
        unread = sorted(array.kept_windows.keys() - {key})
        if unread:
            raise _no_layout(array, f"kept_windows names {unread}, which aren't kept-window reads of the array")

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> Any:
        return functools.partial(_bounded_attend, resources[key])

    def attach(self, handle: ArrayHandle, key: str, run: Any) -> None:
        handle.reads[key] = run


def _bounded_attend(
    kv: Any, layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, distance_bias: torch.Tensor | None,
    source: torch.Tensor | None,
) -> torch.Tensor:
    """The bounded KV's attention over ``q``, ``k`` and ``v``, (rows, T, heads, head_dim), in that layout too, and
    ``source``, the layer's starts. The kernel takes the head axis second and one dtype, so q takes k's, and returns
    rows by time by heads."""
    return kv.attend(
        layer_idx, q.to(k.dtype).transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), source,
        rel_bias=distance_bias,
    )


class WithinStepAttend(OpBinding, ABC):
    """`Attend` within a step, over the step's own adds."""

    # the model's settings are for the ragged kernel, whichever binding the deployment picks
    kernel_settings = frozenset({
        "max_segments_per_request", "max_segments_per_step", "compile_op", "backend",
    })
    # the one mask the binding runs
    mask: ClassVar[type[Mask]] = Block

    def check(self, array: Array, key: str, read: Read) -> None:
        if not isinstance(read.mask, self.mask):
            raise _no_layout(array, f"reads[{key!r}].mask must be {self.mask.__name__}, the mask "
                                    f"{type(self).__name__} runs within a step")
        if read.walks is not None:
            raise _no_layout(array, f"reads[{key!r}].walks must be None, since a read within a step has no walk")

    def ragged_spec(
        self, queries: "Queries", read: Read, key: str, nodes: frozenset[str], config: RaggedAttentionConfig,
    ) -> NodeResourceSpec:
        """The spec of the ragged resource ``read`` plans on under ``key``, of the kind its queries take."""
        return queries.spec_class(resource_key=key, nodes=nodes, config=config)

    @abstractmethod
    def attend(self, run: Any, label: str, rows: "RowLayout") -> Callable[..., torch.Tensor]:
        """The attention over rows of one length that the read's exchange runs, where ``run`` is what `bind` gave."""


class RaggedAttend(WithinStepAttend):
    """`Attend` within a step, on a ragged resource that the reads of one kind, nodes and config share."""

    read_back = frozenset({"max_segments_per_request", "max_segments_per_step"})

    def for_mask(self, mask: Mask) -> OpBinding:
        return RAGGED_BLOCK_CAUSAL_ATTEND if isinstance(mask, BlockCausal) else super().for_mask(mask)

    def apply(self, spec: NodeResourceSpec | None, settings: Mapping[str, Any]) -> None:
        """``backend`` goes through the spec's own YAML path, so it takes the names `resources:` takes."""
        super().apply(spec, {field: value for field, value in settings.items() if field != "backend"})
        if "backend" in settings:
            spec.apply_yaml_overrides(backend=settings["backend"])

    def attend(self, run: Any, label: str, rows: "RowLayout") -> Callable[..., torch.Tensor]:
        return functools.partial(joint_attention, ragged=functools.partial(run.run, label=label))


class RaggedBlockCausalAttend(RaggedAttend):
    """`Attend` within a step through `BlockCausal`, on a `RaggedBlockCausalAttentionSpec` of the mask's size."""

    mask = BlockCausal

    def ragged_spec(
        self, queries: "Queries", read: Read, key: str, nodes: frozenset[str], config: RaggedAttentionConfig,
    ) -> NodeResourceSpec:
        return RaggedBlockCausalAttentionSpec(resource_key=key, nodes=nodes, config=config, block_size=read.mask.size)


RAGGED_BLOCK_CAUSAL_ATTEND = RaggedBlockCausalAttend()


class SdpaAttend(WithinStepAttend):
    """`Attend` within a step through SDPA, the reference pipelines' kernel: no spec, no step and no kernel setting."""

    plans = False

    def check(self, array: Array, key: str, read: Read) -> None:
        super().check(array, key, read)
        if read.packed:
            raise _no_layout(array, f"reads[{key!r}] runs SDPA, which can't tell one segment of packed queries from "
                                    "the next, and a read of rows of one length declares packed=False")
        if read.op.scale is not None:
            raise _no_layout(array, f"reads[{key!r}].op.scale must be None, since sdpa_attention attends at "
                                    "head_dim ** -0.5")

    def apply(self, spec: NodeResourceSpec | None, settings: Mapping[str, Any]) -> None:
        """Nothing: SDPA builds no resource to set."""

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> Any:
        return sdpa_attention

    def attend(self, run: Any, label: str, rows: "RowLayout") -> Callable[..., torch.Tensor]:
        return rows.sdpa(run)


class LinearAttnBinding(OpBinding):
    """A recurrence a `LinearAttnSpec` runs under the op's key. Today's resources run the array's `CausalConv` inside
    it too."""

    # what the resource reads the pool's blocks as
    geometry: ClassVar[type[RecurrentGeometry]]

    def check(self, array: Array, key: str, op: Op) -> None:
        fields = [*op.writes, *CausalConv.writes]
        if set(array.entry.tensors) != set(fields):
            raise _no_layout(array, f"entry must be exactly {' and '.join(fields)}, the blocks "
                                    f"{self.geometry.__name__} reads")
        for field in op.writes:
            if array.entry.tensors[field].dtype is None:
                raise ValueError(f"Array {array.name!r}.entry.tensors[{field!r}].dtype must be declared, since the "
                                 f"rule that picks its stored dtype reads it")

    def steps(self, array: Array, key: str, op: Op, declared: ArrayStep, segments, steps: dict[str, Any]) -> None:
        # the resource learns a step verifies from the step's own flag (a Value at span 1 refuses verify steps)
        steps[key] = LinearAttnStep(segments=segments, speculative=declared.verify)

    @staticmethod
    def kinds() -> str:
        """The op types bound as a linear attention update, for a refusal to name."""
        return ", ".join(sorted(kind.__name__ for (_, kind), binding in BINDINGS.items()
                                if isinstance(binding, LinearAttnBinding)))


class GDN(LinearAttnBinding):
    """`GatedDeltaNet` on a Value. It stores ``state`` K-last, (h_v, d_v, d_k) where the reference declares
    (h_v, d_k, d_v), since FlashInfer's kernels read it that way."""

    kernel_settings = frozenset({"splits"})
    geometry = DeltaNetGeometry

    def check(self, array: Array, key: str, op: GatedDeltaNet) -> None:
        super().check(array, key, op)
        stored = self.block(array.entry.tensors["state"]).dtype
        if array.verify_span > 1 and stored is not torch.float32:
            raise _no_layout(array, f"verify_span {array.verify_span} beside a state stored in {stored}, and the "
                                    "kernel a verify step runs (FlashInfer's gated_delta_rule_mtp) reads a float32 "
                                    "state")

    def specs(self, array: Array, key: str, op: GatedDeltaNet) -> list[NodeResourceSpec]:
        return [LinearAttnSpec(
            resource_key=key, nodes=array.nodes,
            config=LinearAttnConfig(
                recurrent_state=array.name, variant=LinearAttnVariant.GDN, qk_l2norm=op.qk_l2norm, sm_scale=op.scale,
            ),
        )]

    def settles(self, array: Array) -> bool:
        """A verify step's rerun settles it inside the step, so the update keeps no blocks between steps."""
        return array.verify_span > 1

    def settle(self, run: Any, kept: torch.Tensor, label: str) -> None:
        """Rerun each layer the step ran over its rows' first ``kept[r]`` tokens, from the slots the forward left as
        they were (`GDNManager.settle`): device ops a capture records, padding rows on the sink."""
        run.settle(kept)

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> Any:
        if array.verify_span > 1:
            # the resource refuses what its kernels can't verify on, and compiles them before the node serves
            resources[key].bind_verify(array.verify_span)
        return resources[key]

    def block(self, tensor: TensorType) -> RecurrentBlockConfig:
        """Stored in fp32 unless the decode kernel takes the declared dtype (`bf16_gdn_state_fits`)."""
        h_v, d_k, d_v = tensor.shape
        dtype = torch.bfloat16 if tensor.dtype is torch.bfloat16 and bf16_gdn_state_fits(d_k, d_v) else torch.float32
        # the head axis stays first, and the last two swap
        shard = None if tensor.shard is None else (0, 2, 1)[tensor.shard]
        return _block(TensorType((h_v, d_v, d_k), dtype=dtype, shard=shard))

    def stored(self, value: torch.Tensor) -> torch.Tensor:
        """The swap of the last two axes, which `from_stored` swaps back."""
        return value.transpose(-1, -2)

    def from_stored(self, stored: torch.Tensor) -> torch.Tensor:
        return stored.transpose(-1, -2)


class KDA(LinearAttnBinding):
    """`KimiDelta` on a Value: one `LinearAttnSpec` whose kernels read and write ``conv`` and ``state`` together."""

    kernel_settings = frozenset()

    def check(self, array: Array, key: str, op: KimiDelta) -> None:
        if set(array.entry.tensors) != set(op.writes):
            raise _no_layout(array, "entry must be exactly conv and state, the blocks the KDA kernels read")
        dtype = array.entry.tensors["state"].dtype
        if dtype is not torch.float32:
            raise _no_layout(array, f"state of dtype {dtype}, and the KDA kernels keep the recurrence in float32")
        unsplit = sorted(field for field in op.writes if array.entry.tensors[field].shard != 0)
        if array.verify_span > 1 and unsplit:
            raise _no_layout(array, f"verify_span {array.verify_span} beside {unsplit} not sharded on axis 0, and the "
                                    "verify blocks split the heads across TP ranks")

    def specs(self, array: Array, key: str, op: KimiDelta) -> list[NodeResourceSpec]:
        return [LinearAttnSpec(
            resource_key=key, nodes=array.nodes,
            config=LinearAttnConfig(
                recurrent_state=array.name, variant=LinearAttnVariant.KDA, backend=LinearAttnBackend.TRITON,
            ),
        )]

    def layout(self, field: str) -> OpBinding:
        return K_LAST_STATE if field == "state" else OpBinding()

    def verify_blocks(self, array: Array) -> Mapping[str, RecurrentBlockConfig]:
        """The last verify block's inputs and the conv window before it, on two sides, and each slot's count and side,
        which the next step replays from."""
        if array.verify_span == 1:
            return EMPTY
        conv, state = array.entry.tensors["conv"], array.entry.tensors["state"]
        heads, head_dim = state.shape[0], state.shape[1]
        blocks = DeltaNetGeometry(
            num_k_heads=heads, num_v_heads=heads, head_k_dim=head_dim, head_v_dim=head_dim,
            conv_kernel_size=conv.shape[1] + 1,
        ).to_blocks(conv_dtype=conv.dtype, speculative_tokens=array.verify_span - 1)
        return {name: block for name, block in blocks.items() if name.startswith("spec_")}

    def settle(self, run: "_KimiDeltaRun", kept: torch.Tensor, label: str) -> None:
        """Write each row's kept count and flip the side it replays from, at the plan's slots. Device ops, so a capture
        records them, and padding rows write the sink."""
        plan = run.kda.settle_verify(label)
        slots = plan.slot_ids[:plan.num_rows].long()
        spec_len, spec_side = run.pool.block("spec_len"), run.pool.block("spec_side")
        spec_len.index_copy_(0, slots, kept[:plan.num_rows].to(torch.int32).unsqueeze(1))
        spec_side.index_copy_(0, slots, 1 - spec_side.index_select(0, slots))

    def bind(self, array: Array, key: str, resources: Mapping[str, Any]) -> "_KimiDeltaRun":
        op = array.updates[key]
        resources[key].bind_layer(lower_bound=op.lower_bound, full_rank_output_gate=op.full_rank_gate)
        return _KimiDeltaRun(array, op, resources[key], resources[array.name])


class KLastState(OpBinding):
    """A delta rule's ``state``, stored K-last, (h, d_v, d_k), where the op declares (h, d_k, d_v), since the KDA
    kernels read it that way."""

    def block(self, tensor: TensorType) -> RecurrentBlockConfig:
        h, d_k, d_v = tensor.shape
        shard = None if tensor.shard is None else (0, 2, 1)[tensor.shard]
        return _block(TensorType((h, d_v, d_k), dtype=tensor.dtype, shard=shard))

    def stored(self, value: torch.Tensor) -> torch.Tensor:
        return value.transpose(-1, -2)

    def from_stored(self, stored: torch.Tensor) -> torch.Tensor:
        return stored.transpose(-1, -2)


K_LAST_STATE = KLastState()


class _KimiDeltaRun:
    """`KDAManager.run` for `kimi_delta`, with each layer's kernel parameters built once per `KimiDeltaWeights`
    object, so weights rebuilt after a move rebuild them, and its verify blocks looked up once."""

    def __init__(self, array: Array, op: KimiDelta, kda: Any, pool: Any):
        self._name = array.name
        self._op = op
        self.kda, self.pool = kda, pool
        # pool layer -> the weights its parameters were built from, and the parameters
        self._params: dict[int, tuple[KimiDeltaWeights, Any]] = {}
        self._spec: dict[int, Any] = {}

    def run(
        self, i: int, qkv: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, conv: torch.Tensor, state: torch.Tensor,
        weights: KimiDeltaWeights, *, gate: torch.Tensor | None, label: str,
    ) -> torch.Tensor:
        built = self._params.get(i)
        if built is None or built[0] is not weights:
            self._check_gate(weights, gate)
            built = self._params[i] = (weights, self._kernel_params(weights, state))
        spec = None
        if self.kda.speculative_tokens:
            spec = self._spec.get(i)
            if spec is None:
                from mstar.engine.resources.linear_attn.kda import SpecBlocks

                spec = self._spec[i] = SpecBlocks.of(self.pool, i)
        return self.kda.run(qkv, g, beta, conv, state, built[1], gate=gate, label=label, spec=spec)

    def _check_gate(self, weights: KimiDeltaWeights, gate: torch.Tensor | None) -> None:
        full = self._op.full_rank_gate
        given = {"gate": gate, "g_b": weights.g_b, "norm_weight": weights.norm_weight}
        wrong = sorted(name for name, value in given.items() if (value is not None) == full)
        if wrong:
            raise ValueError(f"Array {self._name!r}: kimi_delta under full_rank_gate={full} takes "
                             f"{'no' if full else 'a'} gate, g_b and norm_weight, and got {wrong} "
                             f"{'set' if full else 'None'}")

    def _kernel_params(self, weights: KimiDeltaWeights, state: torch.Tensor) -> Any:
        from mstar.engine.resources.linear_attn.kda import KDAParams

        heads, head_dim = state.shape[1], state.shape[-1]
        return KDAParams(
            conv_weight=weights.conv, A_log=weights.a_log, dt_bias=weights.dt_bias, lower_bound=self._op.lower_bound,
            # the torch kernels scale by this too, from the query's width
            num_heads=heads, head_dim=head_dim, scale=head_dim ** -0.5,
            f_b=weights.f_b, g_b=weights.g_b, norm_weight=weights.norm_weight, norm_eps=weights.norm_eps,
        )


class SSD(LinearAttnBinding):
    """`Mamba2` on a Value: a `LinearAttnSpec` of the Mamba-2 variant over the Value's pool, which stores ``ssm`` as
    declared."""

    geometry = Mamba2Geometry

    def check(self, array: Array, key: str, op: Mamba2) -> None:
        super().check(array, key, op)
        try:
            self.geometry.from_blocks({field: _block(tensor) for field, tensor in array.entry.tensors.items()})
        except ValueError as e:
            raise _no_layout(array, str(e)) from e

    def specs(self, array: Array, key: str, op: Mamba2) -> list[NodeResourceSpec]:
        return [LinearAttnSpec(
            resource_key=key, nodes=array.nodes,
            config=LinearAttnConfig(
                recurrent_state=array.name, variant=LinearAttnVariant.MAMBA2, time_step_limit=op.time_step_limit,
            ),
        )]


class ConvOnLinearAttn(OpBinding):
    """`CausalConv` on a Value. Today's resources run it inside the array's one linear attention update, so its key
    maps to that update's resource and has no spec or step of its own."""

    def check(self, array: Array, key: str, op: CausalConv) -> None:
        self._linear_key(array, key)
        if op.activation != "silu":
            raise _no_layout(array, f"updates[{key!r}].activation is {op.activation!r}, and LinearAttnConfig has no "
                                    "activation but silu")

    def resource(self, array: Array, key: str) -> str:
        return self._linear_key(array, key)

    def _linear_key(self, array: Array, key: str) -> str:
        storage = storage_of(array)
        linear = [
            other for other, op in array.updates.items()
            if isinstance(BINDINGS.get((storage, type(op))), LinearAttnBinding)
        ]
        if len(linear) != 1:
            raise _no_layout(array, f"updates[{key!r}] is a CausalConv, which today's resources run inside one linear "
                                    f"attention update ({LinearAttnBinding.kinds()}), and the array has {linear}")
        return linear[0]


class ShortConvOnValue(OpBinding):
    """`ShortConv` on a Value. The caller's kernels run it on the pool's blocks in place, using the ring addressing
    `short_conv_address` computes from the pool's slots, ring size, kernel width and (where `ShortConv.writes_snapshots`
    is set) prefix snapshot targets. It settles a verify step by doing nothing: each row's entries are kept by position,
    and a rejected token's lies past the row's length."""

    def writes_snapshots(self, op: ShortConv) -> bool:
        return op.writes_snapshots

    def check(self, array: Array, key: str, op: ShortConv) -> None:
        ring = array.entry.tensors["conv"].shape[1]
        need = array.verify_span + op.kernel - 1
        if ring < need:
            raise _no_layout(array, f"updates[{key!r}] keeps {ring} entries a row, and a verify block of "
                                    f"{array.verify_span} tokens and the {op.kernel - 1} taps before it take {need}, "
                                    "so the block's writes would land on the taps it reads")

    def resource(self, array: Array, key: str) -> str:
        return array.name

    def settles(self, array: Array) -> bool:
        return array.verify_span > 1

    def settle(self, run: Any, kept: torch.Tensor, label: str) -> None:
        return


# Handles


def _exchanges(attn: Any, label: str) -> bool:
    """Whether a call on ``attn`` for ``label`` goes through its exchange (`AttentionManager.step_exchanges`); a
    stand-in attention, which is no `AttentionManager`, keeps the direct call."""
    return isinstance(attn, AttentionManager) and attn.step_exchanges(label)


class PagedArrayHandle(ArrayHandle):
    """Adds and reads through the KV pages of an array that keeps entries. Each read runs on the resource its
    `Resolved` gives it."""

    _write_refused = "write on an append-only array"
    takes_eager_add = True
    # the one class of formats a state op's kernel addresses these pages in, and the pool layout it takes
    page_format: ClassVar[type[PagedFormat]] = PagedNHD
    page_layout: ClassVar[KVLayout] = KVLayout.NHD

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        self.reads = {}
        for bound in bindings:
            run = bound.binding.bind(array, resolved.resource_of[bound.key], resources)
            bound.binding.attach(self, bound.key, run)
        # each read with a second kernel: its layers, its paged run and the other, which `begin_step` points it at
        self._legs = [
            (bound.key, read_layers(array, bound.declared), self.reads[bound.key],
             bound.binding.bind(array, leg, resources))
            for bound in bindings if (leg := bound.binding.leg(bound, False, False)) is not None
        ]
        self.first_read = next(iter(self.reads.values()))
        self._attn: dict[int, PagedRead] = {
            layer: self.reads[key]
            for key, read in array.reads.items() for layer in read_layers(array, read)
        }
        # the arguments a layer's read passes on to its kernel: its `Attend`'s position bias, sinks and gate
        self._read_args: dict[int, frozenset[str]] = {
            layer: read.op.read_args
            for read in array.reads.values() if isinstance(read.op, Attend) and read.op.read_args
            for layer in read_layers(array, read)
        }
        self._kv = resources[array.name]
        self._views = {layer: self._kv.layer_view(i) for layer, i in self._pool_layer.items()}
        # each op with its resource, built once since `state_steps` runs on every step, replays too
        self._ops = [(resolved.resource_of[bound.key], bound) for bound in bindings]
        # whether the add in `_held` is kept
        self._held_kept = False

    def _uncovered(self, rows: list[int]) -> ValueError:
        if self._region_rows:
            return super()._uncovered(rows)
        return self._refusal("a step that keeps lists rows at span above 0 and adds nothing, so the pages would keep "
                             "entries no add wrote; list those rows at span 0")

    def _check_labels(self, labels: set[str], segments) -> None:
        runs = [label for label, _ in groupby(segment.label for segment in segments)]
        if len(runs) > len(labels):
            raise self._no_layout(f"segments name {', '.join(map(repr, runs))}; a combined plan packs each label's "
                                  "rows together, in the step's order")
        twice = [stream for stream, n in Counter((s.request_id, s.label) for s in segments).items() if n > 1]
        if twice:
            raise self._refusal(f"row {twice[0][0]} has two segments on label {twice[0][1]!r} in one step, and a "
                                "combined plan holds one segment per row and label")

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        # A capture's dummy rows open only the default label.
        if ctx.capture:
            return
        opens_label = self._kv.opens_label
        for segment in segments:
            if (segment.request_id, segment.label) not in declared.placeholders and not opens_label(
                segment.request_id, segment.label,
            ):
                raise self._refusal(f"a step touches label {segment.label!r} of request {segment.request_id}, "
                                    "which it didn't open")

    def begin_step(self, step) -> None:
        super().begin_step(step)
        # a step plans a read's second kernel under the read's own key, which only `OpBinding.leg` gives a step
        for key, layers, paged, leg in self._legs:
            self.reads[key] = run = leg if key in step.steps else paged
            for layer in layers:
                self._attn[layer] = run
        # adds that run before the reads, outside the captured graph, which the reads find in the pages
        self._eager = step.state[self.name].eager_add
        # the one plan `PagedStorage.steps` names for a step over several labels
        combined = step.combined_labels
        self._combined = bool(combined)
        if combined:
            self.label = next(iter(combined.values()))

    def check_step(self, step) -> None:
        # in the step's forward, before its commit: the last add, if its layer went unread
        self._write_unread()
        super().check_step(step)

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        self._record_add(layer, keep)
        self._check_nothing_held(layer)
        self._write_unread()
        k, v = fields["k"], fields["v"]
        kept = layer in self._kept
        attn = self._attn.get(layer)
        if self._eager and attn is not None and self._needs_step_kv(attn):
            raise self._refusal(
                f"an eager_add step adds layer {layer} outside the graph and keeps nothing for its read, and that read "
                "needs the step's own k and v (an exchange, a context-parallel pool on a multi-token step, or the "
                "dense backend)")
        if attn is None or self._eager:
            self._write(layer, k, v, kept)
            return
        # held for the read, which passes them on as a layer calls attention (`requires_kv_write`): a kernel may
        # attend the step's own k and v rather than the pages (`reads_step_kv`), and an exchange writes them
        self._held, self._held_layer, self._held_kept = (k, v), layer, kept
        if not _exchanges(attn, self.label):
            self._write(layer, k, v, kept)

    @staticmethod
    def _reaches_pages(attn: PagedRead, kept: bool) -> bool:
        """Whether an add read through ``attn`` is written to the pages: a kept add always is, since later steps read
        it there whatever kernel this step runs, and a scratch add where ``attn``'s kernel reads the pages."""
        return kept or attn.requires_kv_write

    def _write(self, layer: int, k: torch.Tensor, v: torch.Tensor, kept: bool) -> None:
        """``layer``'s write alone, where the add reaches the pages: through the exchange where the attention
        exchanges, as `AttentionCallable.write` makes it."""
        attn = self._attn.get(layer)
        if attn is not None and _exchanges(attn, self.label):
            attn.exchange(partial(self._attend, layer, kept), None, k, v, label=self.label)
        elif attn is None or self._reaches_pages(attn, kept):
            self._kv.write_kv(k, v, layer_idx=self._pool_layer[layer], label=self.label)

    def _write_unread(self) -> None:
        """Write the held add of a layer the step didn't read where its write waits for the read's exchange, so
        each add is written once: when the next add or the step's check finds it still held. A scratch add on a
        kernel that takes k and v at the read has no write to make, so it stays held."""
        layer, kept = self._held_layer, self._held_kept
        if layer is not None and _exchanges(self._attn[layer], self.label) and self._reaches_pages(
            self._attn[layer], kept,
        ):
            self._write(layer, *self._take_hold(layer), kept)

    def _unwritten(self) -> bool:
        """Whether no page holds the held add: a scratch add whose kernel takes k and v at the read."""
        attn = self._attn.get(self._held_layer)
        return attn is not None and not self._reaches_pages(attn, self._held_kept)

    def _needs_step_kv(self, attn: Any) -> bool:
        """Whether a read through ``attn`` attends the step's own k and v rather than only the pages, or goes through
        its exchange."""
        return _exchanges(attn, self.label) or attn.reads_step_kv(self.label)

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        if q is None:
            raise self._no_layout("a read with no op")
        layer = self._layer_id(layer)
        takes = self._read_args.get(layer, frozenset())
        args = {name: mask_args.pop(name) for name in takes if name in mask_args}
        if "distance_bias" in mask_args:
            raise self._no_layout("distance_bias on a paged read")
        if mask_args:
            raise self._no_layout(f"mask arguments {sorted(mask_args)}, which no mask defines")
        if args.keys() != takes:
            raise self._refusal(f"layer {layer}'s Attend declares {sorted(takes)}, and the call passes {sorted(args)}")
        self._record_read(layer)
        return self._run(layer, q, **args)

    def _check_add_read(self, call: str) -> None:
        """Nothing: a paged add and read run outside the graph already."""

    def _run(self, layer: int, q: torch.Tensor, **args: torch.Tensor) -> torch.Tensor:
        attn = self._attn[layer]
        if _exchanges(attn, self.label):
            if args:
                raise self._no_layout(f"read arguments {sorted(args)} on a step that exchanges its tokens")
            # the add's write and the attention as one call, on the tokens and heads this rank stores
            return attn.exchange(
                partial(self._attend, layer, self._held_kept), q, *self._take_hold(layer), label=self.label,
            )
        # a read with no add before it attends the pages alone, which a kernel that takes no writes can't
        k, v = self._take_hold(layer) if self._held is not None or not attn.requires_kv_write else (None, None)
        return attn.run(
            q, label=self.label, kv_cache_layer=self._views[layer], k=k, v=v, layer_idx=self._pool_layer[layer],
            **args,
        )

    def _attend(
        self, layer: int, kept: bool, q: torch.Tensor | None, k: torch.Tensor, v: torch.Tensor,
        tokens: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """An exchange's ``run``: this layer's write where the add reaches the pages, then its attention (``q``
        None: the write alone), as `AttentionCallable` makes the call. ``tokens``: which of the step's tokens k and v
        are, named by the ring's exchange alone (`sequence_shard.ring`)."""
        attn, i = self._attn[layer], self._pool_layer[layer]
        if self._reaches_pages(attn, kept):
            self._kv.write_kv(k, v, layer_idx=i, label=self.label, tokens=tokens)
        if q is None:
            return None
        return attn.run(q, label=self.label, kv_cache_layer=self._views[layer], k=k, v=v, layer_idx=i)

    def at_last_token(self, x: torch.Tensor, *, label: str | None = None) -> torch.Tensor:
        self._check_open("at_last_token")
        segments = self._segments
        first, end = 0, len(segments)
        if label is not None:
            at = [i for i, segment in enumerate(segments) if segment.label == label]
            if not at:
                raise self._refusal(f"at_last_token on label {label!r}, and the step's segments name "
                                    f"{list(step_labels(segments))}")
            first, end = at[0], at[-1] + 1
        # A span-0 segment adds no token to the plan, so its row gets the previous segment's last token. A call over
        # every row of a one-label step takes that for the rows that pad it.
        if label is not None or self._combined:
            empty = next((segment for segment in segments[first:end] if not segment.span), None)
            if empty is not None:
                raise self._refusal(f"at_last_token on row {empty.request_id}, label {empty.label!r}, whose segment "
                                    "has span 0 and so no token in this step")
        last = self._last_token_read().select_last_hidden(x, label=self.label)
        return last if label is None else last[first:end]

    def _last_token_read(self) -> Any:
        """The resource whose plan selects each segment's last token."""
        return self.first_read

    def _read_rows(self, read: str) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_open("read_rows")
        if read not in self.reads:
            raise self._refusal(f"read_rows of {read!r}, and the array declares reads {sorted(self.reads)}")
        return self.reads[read].read_rows(self.label)

    def _step_ops(self, walk: str | None) -> Sequence[tuple[str, BoundOp]]:
        return self._ops

    def takes_fused(self, op: "StateOp") -> bool:
        """An op that adds to the array, in a format of the handle's one class that takes the pool's pages, while no
        layer's read takes k and v at its kernel, which would never see the pages the op writes. A step whose reads
        attend its own k and v also runs the reference (``fused_ops``)."""
        cache = self._kv.kv_cache
        dense = any(not attn.requires_kv_write for attn in self._attn.values())
        return bool(op.adds) and cache.layout is self.page_layout and not dense and any(
            type(fmt) is self.page_format and fmt.matches(cache.format.name, cache.device.type)
            and self._takes_format(fmt)
            for fmt in op.formats
        )

    def _takes_format(self, fmt: PagedFormat) -> bool:
        """Whether the handle has what ``fmt`` asks for past its pages' format and device."""
        return True

    @property
    def fused_ops(self) -> frozenset[str]:
        # A fused op writes the pages itself and never passes k and v through `add`, so on a step whose reads attend
        # the step's own k and v (a context-parallel pool's multi-token step: `reads_step_kv`) every op runs its
        # reference. Fixed once the step is planned, so a captured bucket replays the same choice.
        if any(map(self._needs_step_kv, self.reads.values())):
            return frozenset()
        return self._fused_ops

    @fused_ops.setter
    def fused_ops(self, ops: frozenset[str]) -> None:
        self._fused_ops = ops

    def fused_target(self, layer: int, keep: bool | None) -> PagedNHDTarget:
        """Record ``layer``'s add, which a fused op makes, and give where it writes the step's entries, a scratch add's
        as a kept one's: `takes_fused` leaves out every read that takes k and v at its kernel, so `add` writes a
        scratch add to these pages too."""
        self._record_add(layer, keep)
        return PagedNHDTarget(*self._kv.write_target(layer_idx=self._pool_layer[layer], label=self.label))

    def _pages(self) -> torch.Tensor:
        return self._kv.kv_cache.tensor

    def _slots(self, layer: int) -> tuple:
        target = PagedNHDTarget(*self._kv.write_target(layer_idx=self._pool_layer[layer], label=self.label))
        pages, slots = target.page_of_token[:target.count], target.slot_of_token[:target.count]
        return self._pool_layer[layer], pages, slice(None), slots


class PagedByWalkHandle(PagedArrayHandle):
    """A paged array whose reads differ by walk: a step plans, reads through and selects by the reads of its walk,
    which ``walk_reads`` gives."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources, bindings, resolved)
        self.walk_reads = walk_reads = resolved.walk_reads[array.name]
        by_key = {bound.key: bound for bound in bindings}
        every = [(resolved.resource_of[bound.key], bound) for bound in bindings if bound.key not in array.reads]
        # each walk's ops with their resources, under None for a walk no read names: its reads, then the other ops
        self._walk_ops = {
            walk: [*((resource, by_key[key]) for resource, key in reads.items()), *every]
            for walk, reads in walk_reads.reads.items()
        }
        # the layers some read covers on the step's walk `_walk`
        self._walk: str | None = None
        self._covered = walk_reads.covers[None]

    def begin_step(self, step) -> None:
        super().begin_step(step)
        if not step.ctx.replays:
            self._walk = step.ctx.graph_walk
            self._covered = self.walk_reads.covers[self.walk_reads.key(self._walk)]

    def _run(self, layer: int, q: torch.Tensor, **args: torch.Tensor) -> torch.Tensor:
        if layer not in self._covered:
            raise self._refusal(f"a read on layer {layer}, which no read covers on walk {self._walk!r}")
        return super()._run(layer, q, **args)

    def _last_token_read(self) -> Any:
        # a walk plans only the resources of its own reads
        reads = self.walk_reads.reads[self.walk_reads.key(self._walk)]
        if not reads:
            raise self._refusal(f"at_last_token on walk {self._walk!r}, which runs no read of this array")
        return self.reads[next(iter(reads.values()))]

    def _check_capture(self, walks: Collection[str]) -> None:
        """FlashInfer fixes the mask when it plans, so every replay would run the capture walk's."""
        reads = self.walk_reads.reads
        for resource in {resource for by_resource in reads.values() for resource in by_resource}:
            keys = {reads[self.walk_reads.key(walk)].get(resource) for walk in walks} - {None}
            if len({self.array.reads[key].mask for key in keys}) > 1:
                raise self._no_layout(f"a capture replayed on walks {sorted(walks)} runs reads {sorted(keys)} on "
                                      f"{resource!r} with different masks, and a capture plans one")

    def _step_ops(self, walk: str | None) -> Sequence[tuple[str, BoundOp]]:
        if walk is None:
            raise self._no_layout("a step with no walk, on an array whose reads differ by walk")
        return self._walk_ops[self.walk_reads.key(walk)]


class PagedCrossHandle(PagedArrayHandle):
    """A paged array read with the queries of another array, whose segments lay them out. Its adds go to the pages, and
    its read runs under the query side's label, which the cross resource keys its plans by."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources, bindings, resolved)
        ((key, _),) = array.reads.items()
        self.queries = resolved.queries[key]
        self._query_label = "main"
        # The cross read attends the pages and takes no k and v, so no layer has an attention its add is held for:
        # `add` writes the pages. The cross resource has no ``requires_kv_write`` to ask either.
        self._cross, self._attn = self._attn, {}

    def begin_step(self, step) -> None:
        super().begin_step(step)
        if step.ctx.replays:
            return
        queries = self.queries.segments(self, step)
        labels = step_labels(queries)
        if len(labels) > 1:
            raise self._no_layout(f"a step over labels {sorted(labels)} on {self.queries.array.name!r}, whose segments "
                                  "lay out this read's queries")
        self.queries.check(self, self._segments, step)
        if queries:
            self._query_label = queries[0].label

    def _needs_step_kv(self, attn: Any) -> bool:
        """Never: a cross read attends the pages alone, and its resource has no ``reads_step_kv``."""
        return False

    def _run(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        return self._cross[layer].run(q, label=self._query_label, kv_cache_layer=self._views[layer])

    def at_last_token(self, x: torch.Tensor, *, label: str | None = None) -> torch.Tensor:
        self._check_open("at_last_token")
        raise self._refusal(f"at_last_token lays x out by this array's segments, and its read's queries are laid out "
                            f"by {self.queries.array.name!r}; call it on that array")


class LatentHandle(PagedArrayHandle):
    """Adds and reads through the MLA pages of a latent array. An add joins ``ckv`` and ``kpe`` into one row and
    writes it, and a read attends the pages with ``q`` and ``q_pe``, so the handle holds nothing between them."""

    page_format = PagedLatent
    page_layout = KVLayout.MLA

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources, bindings, resolved)
        self._rank, self._rope_dim = self.storage._latent(array)
        self._fields = {"ckv", "kpe"} if self._rope_dim else {"ckv"}

    def _check_labels(self, labels: set[str], segments) -> None:
        raise self._no_layout(f"a step touches labels {sorted(labels)}, and an MLA plan holds one label")

    def _needs_step_kv(self, attn: Any) -> bool:
        """Never: the absorbed read attends the pages alone."""
        return False

    def _takes_format(self, fmt: PagedLatent) -> bool:
        # the fused prep turns interleaved pairs from the position resource's own table
        positions = self.positions
        return not fmt.rope_table or (
            positions is not None and positions.cos_sin_table is not None and positions.interleave
        )

    def fused_target(self, layer: int, keep: bool | None) -> PagedLatentTarget:
        self._record_add(layer, keep)
        pages, slots = self._kv.write_slots(label=self.label)
        table = None if self.positions is None else self.positions.cos_sin_table
        return PagedLatentTarget(self._views[layer], pages, slots, pages.shape[0], table)

    def _slots(self, layer: int) -> tuple:
        pages, slots = self._kv.write_slots(label=self.label)
        return self._pool_layer[layer], pages, slots

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        if fields.keys() != self._fields:
            raise self._refusal(f"an add of fields {sorted(fields)}, and the latent entry holds {sorted(self._fields)}")
        self._record_add(layer, keep)
        row = torch.cat([fields["ckv"], fields["kpe"]], -1) if self._rope_dim else fields["ckv"]
        self._kv.write_kv(row, None, layer_idx=self._pool_layer[layer], label=self.label)

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        """Attend ``q``, (tokens, q_heads, rank), with ``q_pe``, (tokens, q_heads, rope_dim), which a latent with no
        ``kpe`` takes none of. ``selected`` goes to the layer's read, whose mask says whether it takes one."""
        layer = self._layer_id(layer)
        if q is None:
            raise self._no_layout("a read with no op")
        unknown = sorted(mask_args.keys() - {"q_pe", "selected"})
        if unknown:
            raise self._no_layout(f"read arguments {unknown}, which neither LatentAttend nor a mask defines")
        q_pe = mask_args.pop("q_pe", None)
        if (q_pe is None) == bool(self._rope_dim):
            raise self._refusal(f"a read with{'out' if q_pe is None else ''} q_pe, on a latent of rope_dim "
                                f"{self._rope_dim}, which takes q_pe exactly when it holds kpe")
        self._record_read(layer)
        if q_pe is None:
            q_pe = q.new_empty(*q.shape[:2], 0)
        return self._attn[layer].run(q, label=self.label, kv_cache_layer=self._views[layer], q_pe=q_pe, **mask_args)


class HoledHandle(LatentHandle):
    """Adds and reads through the MLA pages of a holed array. An add copies ``ckv`` into staging rows whose rope slot
    stays zero, a kept entry's mark, and a read passes a rope query of ones. A captured step and an eager step each
    have their own buffers, so an eager step that outgrows the captured ones never moves what a graph recorded."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources, bindings, resolved)
        # each keyed by whether the step is a capture
        self._staging: dict[bool, torch.Tensor] = {}
        self._ones: dict[bool, torch.Tensor] = {}
        # captured buffers a later capture's warm-up outgrew: a graph recorded before it may still address them
        self._outgrown: list[torch.Tensor] = []

    def takes_fused(self, op: "StateOp") -> bool:
        """Never: no format names the rope slot, which a kept entry keeps at zero."""
        return False

    def _rows(self, buffers: dict[bool, torch.Tensor], rows: int, make: Callable[[int], torch.Tensor]) -> torch.Tensor:
        held = buffers.get(self._capturing)
        if held is None or held.shape[0] < rows:
            if self._capturing and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise self._refusal(f"a recording of {rows} rows past the captured buffers' "
                                    f"{0 if held is None else held.shape[0]}, and every kept graph records them at "
                                    "one address")
            if self._capturing and held is not None:
                self._outgrown.append(held)
            held = buffers[self._capturing] = make(rows)
        return held[:rows]

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        if fields.keys() != {"ckv"}:
            raise self._refusal(f"an add of fields {sorted(fields)}, and the latent entry holds ['ckv']")
        self._record_add(layer, keep)
        ckv = fields["ckv"]
        staging = self._rows(self._staging, ckv.shape[0], lambda rows: ckv.new_zeros(rows, self._rank + HOLE_SLOT))
        staging[:, :self._rank].copy_(ckv)
        self._kv.write_kv(staging, None, layer_idx=self._pool_layer[layer], label=self.label)
        if layer in self._kept:
            self.verify.mark(layer)

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        """Attend ``q``, (tokens, q_heads, rank), with the rope query of ones."""
        layer = self._layer_id(layer)
        if q is None:
            raise self._no_layout("a read with no op")
        if mask_args:
            raise self._no_layout(f"read arguments {sorted(mask_args)}, which a holed array's read takes none of")
        self._record_read(layer)
        ones = self._rows(self._ones, q.shape[0], lambda rows: q.new_ones(rows, q.shape[1], HOLE_SLOT))
        return self._attn[layer].run(q, label=self.label, kv_cache_layer=self._views[layer], q_pe=ones)


class PagedKeyHandle(ArrayHandle):
    """Adds and reads index keys through the paged DSA resource, which writes them into the aux planes of its latent
    array's pages, at each token's latent slot, and picks over them. Its pick read's binding (`DsaTopK`) writes an add
    and names what it takes beside the entry's fields."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        # its pick read; under a verifying latent its verify steps too (`RideRewind`)
        (bound,) = [each for each in bindings if isinstance(each.declared, Read)]
        for verify in (each for each in bindings if isinstance(each.declared, Verify)):
            verify.binding.attach(self, verify.key, None)
        self._dsa = bound.binding.bind(array, resolved.resource_of[bound.key], resources)
        self._pick: DsaTopK = bound.binding
        self._op = bound.declared.op

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        if not declared.keep or declared.forks:
            raise self._refusal("a step sets keep=False or forks, and the keys follow the latents their pages hold")
        super()._check_storage(declared, segments, ctx)

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        """Append each row's span of keys. A `KPoolTopK` read's add also takes the layer's ``prior``, the learned
        (pool, head_dim) tensor its pools' gates add."""
        layer = self._layer_id(layer)
        takes = self._pick.add_inputs
        inputs = {name: fields.pop(name) for name in takes if name in fields}
        if fields.keys() != self.array.entry.tensors.keys() or inputs.keys() != takes:
            besides = f", and its {type(self._op).__name__} read takes {sorted(takes)}" if takes else ""
            raise self._refusal(f"an add of {sorted([*fields, *inputs])}, and the key entry holds "
                                f"{sorted(self.array.entry.tensors)}{besides}")
        self._pick.add(self, layer, keep, fields, **inputs)

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        """Each row's picks for ``q``, with the head ``weights``: slots in the latent array's pages."""
        layer = self._layer_id(layer)
        if q is None or mask_args.keys() != {"weights"}:
            raise self._refusal(f"a read with q {'None' if q is None else 'given'} and arguments {sorted(mask_args)}, "
                                f"and {type(self._op).__name__} takes q and weights")
        self._record_read(layer)
        return self._dsa.select(self._pool_layer[layer], q, mask_args["weights"], label=self.label)

    def _selects(self) -> bool:
        if not self._pick.dense_below_topk:
            raise self._unsupported(f"selects, since every step of its {type(self._op).__name__} read picks, captured "
                                    "steps too, whose plan can't skip it")
        return self._dsa.needs_selection(self.label)


class RingHandle(ArrayHandle):
    """Adds and reads one frame per row through a ring of frame slots per layer. A compiled region traces its calls, so
    they carry no graph break, and their checks run only while not compiling: a traced check would guard on the
    handle's records, and the region would compile again for each kind of step. ``k``, ``v`` and ``q`` come as rows,
    (rows, tokens, heads, head_dim)."""

    _write_refused = "write on an append-only array"

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        self.reads = {}
        for bound in bindings:
            run = bound.binding.bind(array, resolved.resource_of[bound.key], resources)
            bound.binding.attach(self, bound.key, run)
        self._ring = resources[array.name]
        # the flex resource every read shares, and its key
        self.flex_key = resolved.resource_of[next(iter(array.reads))]
        self._flex = self.reads[next(iter(array.reads))]
        # each layer's k and v over every session, which the ring's writes fill in place
        self._views = {layer: self._ring.layers[i].kv.unbind(0) for layer, i in self._pool_layer.items()}

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        tokens = self._ring.tokens_per_frame
        other = next((segment for segment in segments if segment.span != tokens), None)
        if other is not None:
            raise self._no_layout(f"row {other.request_id} adds {other.span} entries, and a ring step adds one frame "
                                  f"of {tokens} per row")
        rows = [segment.request_id for segment in segments]
        if rows != list(ctx.request_ids):
            raise self._no_layout(f"a step lists rows {rows} on a ring, whose plan and commit take the step's rows "
                                  f"{list(ctx.request_ids)}, in their order")
        if declared.forks:
            raise self._no_layout("a step forks a ring, whose sessions hold one request each")
        if not declared.keep:
            raise self._no_layout("keep=False on a ring, whose commit counts a frame for every row the step lists")
        super()._check_storage(declared, segments, ctx)

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        # a compiled region traces the adds, which record nothing, and `_check_storage` holds each row to one frame
        return True

    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        if not torch.compiler.is_compiling():
            self._record_add(layer, keep)
        k, v = fields["k"].transpose(1, 2), fields["v"].transpose(1, 2)
        self._ring.write(k, v, self._pool_layer[layer], keep=keep is not False)

    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        if q is None:
            raise self._no_layout("a read with no op")
        if mask_args:
            raise self._no_layout(f"mask arguments {sorted(mask_args)}, which no mask defines")
        layer = self._layer_id(layer)
        if not torch.compiler.is_compiling():
            self._record_read(layer)
        k, v = self._views[layer]
        q = q.transpose(1, 2)
        out = self._flex.attend(q, k, v, enable_gqa=q.size(1) != k.size(1), layer_idx=self._pool_layer[layer])
        return out.transpose(1, 2)


class RollingHandle(ArrayHandle):
    """Adds and reads through the rolling store, which keeps each row's sink and window in one range of its region, in
    stream order: an add writes the row's span there, at the range's end, and the read attends the range or returns
    it. Each add rewrites the step's span, so the step keeps its last add of each layer.

    A step's position is what the store committed when the step is declared. The engine declares a step only after the
    last one commits, on the thread that commits it, and a step declared before would be refused at admit."""

    _write_refused = "write on an append-only array"

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        self.reads = {}
        for bound in bindings:
            run = bound.binding.bind(array, resolved.resource_of[bound.key], resources)
            bound.binding.attach(self, bound.key, run)
        self._kv = resources[array.name]
        (read,) = (bound for bound in bindings if bound.key in array.reads)
        self._reader = self.reads[read.key]
        # the ragged resource the read attends through, None for a read with no op
        self.attend_key = resolved.resource_of[read.key] if read.binding.takes_queries else None

    def rolling_position(self, rid: int) -> RollingPosition:
        """Where ``rid``'s next step starts in the store, and what the store keeps of it."""
        declared = self._kv.declared(rid)
        if declared is None:
            ((key, _),) = self.array.reads.items()
            (label,) = self.array.labels
            raise self._refusal(f"request {rid} opened with no window, so reads[{key!r}] has no sizes; "
                                f"state_layout[{self.name!r}][{label!r}] must be a Layout that gives "
                                f"kept_windows[{key!r}]")
        return RollingPosition(self._kv.written(rid), declared.sink, declared.tokens - declared.sink)

    def check_step(self, step) -> None:
        super().check_step(step)
        if not self._kept:
            raise self._refusal("a step adds nothing, and the store's commit keeps each row's span")

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        # `check_step` refuses a step that adds nothing, with the store's own reason
        return True

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        if not declared.keep:
            raise self._no_layout("keep=False on the rolling store, whose commit keeps each row's span")
        if declared.forks:
            raise self._no_layout("a step forks the rolling store, which holds one region a request")
        if len(segments) > 1:
            raise self._no_layout(f"a step of {len(segments)} rows, and the read's kernel takes one range of the "
                                  "store, which holds each row's apart")
        for segment in segments:
            # the store keeps the window beside one step of the layout's growth, so a step of another size would read
            # more or fewer entries than the window
            wants = self._kv.declared(segment.request_id)
            if wants is not None and wants.step is not None and segment.span != wants.step:
                raise self._refusal(f"row {segment.request_id} adds {segment.span} entries, and its layout grows "
                                    f"{wants.step} a step, the one step the store holds beside the window")
        super()._check_storage(declared, segments, ctx)

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        self._record_add(layer, keep)
        self._kv.write(self._pool_layer[layer], fields["k"][None], fields["v"][None])

    @torch.compiler.disable
    def read(
        self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any,
    ) -> torch.Tensor | Reached:
        if mask_args:
            raise self._no_layout(f"mask arguments {sorted(mask_args)}, which no mask defines")
        layer = self._layer_id(layer)
        if q is None and self.attend_key is not None:
            raise self._no_layout(f"a read with no op, on layer {layer}, whose read declares one")
        if q is not None and self.attend_key is None:
            raise self._refusal(f"a read of layer {layer} with q, whose read declares no op and returns Reached")
        self._record_read(layer)
        k, v = self._kv.window(self._pool_layer[layer])
        if q is not None:
            return self._reader.run(q, k[0], v[0], label=cross_label(_QUERIES, _REACH))
        # copies, which the caller owns
        ends = torch.tensor([0, k.shape[1]], dtype=torch.int32).to(k.device)
        return Reached({"k": k[0].clone(), "v": v[0].clone()}, row_offsets=ends)

    def _check_add_read(self, call: str) -> None:
        """Nothing: a rolling add and read run outside the graph already."""


class ValueHandle(ArrayHandle):
    """The calls on a Value: its updates, which run in place on one layer's block, and reads and writes of whole
    fields."""

    takes_eager_add = True
    _step_calls = (*STEP_CALLS, "_written")

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        self._pool = resources[array.name]
        self._blocks = {
            field: {layer: self._pool.block(field, i) for layer, i in self._pool_layer.items()}
            for field in array.entry.tensors
        }
        # the updates' runs; the verify entry, under the array's own name, attaches the run of its verify steps
        runs = {bound.key: bound.binding.bind(array, resolved.resource_of[bound.key], resources) for bound in bindings}
        self._runners = {type(bound.declared): runs[bound.key] for bound in bindings if bound.key != array.name}
        self._short_conv: ShortConv | None = next(
            (bound.declared for bound in bindings if isinstance(bound.declared, ShortConv)), None,
        )
        self._layouts = _field_layouts(array, bindings)
        # `_step_written` holds the fields a kept step writes itself, and `_written` those each layer's write set.
        self._step_written = written_by_step(array)
        for bound in bindings:
            if bound.key == array.name:
                bound.binding.attach(self, bound.key, runs[bound.key])
        self._written: dict[int, set[str]] = {}
        self._stepped = False

    def begin_step(self, step) -> None:
        self._stepped = True
        self._written.clear()
        super().begin_step(step)

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        return all(self._step_written <= self._written.get(layer, set()) for layer in self.array.layers)

    def _uncovered(self, rows: list[int]) -> ValueError:
        layer = min(layer for layer in self.array.layers if not self._step_written <= self._written.get(layer, set()))
        unwritten = sorted(self._step_written - self._written.get(layer, set()))
        return self._refusal(f"layer {layer}'s fields {unwritten} are unwritten in a kept step for rows {rows}, and no "
                             "update op writes them")

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        if not declared.keep:
            raise self._refusal("keep=False on a Value with tensor fields, whose entry has no saved copy to return to, "
                                "until saved copies exist")
        if declared.eager_add and not self._step_written:
            raise self._refusal("a step sets eager_add on a Value whose update ops write every field, and those run in "
                                "the forward")
        super()._check_storage(declared, segments, ctx)

    def block(self, field: str, layer: int) -> torch.Tensor:
        blocks = self._blocks.get(field)
        if blocks is None or layer not in blocks:
            raise self._refusal(f"no field {field!r} on layer {layer}, of layers {sorted(self._pool_layer)}")
        return blocks[layer]

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> Reached:
        """The step's rows' entries, as `Reached`. A Value takes no ``q``. A row with nothing written yet, with span 0
        or that pads the step reads the start `set_start` describes."""
        layer = self._layer_id(layer)
        if q is not None or mask_args:
            given = sorted({*mask_args, *(("q",) if q is not None else ())})
            raise self._refusal(f"a Value's read takes no q and no keyword, and got {given}")
        if self.array.prefill_rewrites and self._step is not None and self._step.ctx is not None:
            mid = self._step.ctx.chunk_tokens_after
            if mid and (bad := [s.request_id for s in self._segments if s.request_id in mid]):
                raise self._refusal(
                    f"a read of prefill_rewrites Value {self.array.name!r} on mid-prefill row(s) {bad}; "
                    "a prefill_rewrites Value is written by a prompt's last step and cannot be read before then"
                )
        self.verify.check_read()
        self._record_read(layer)
        if layer in self._written or any(updated == layer for _, updated in self._updated):
            raise self._refusal(f"a read of layer {layer} after its write or update in this step")
        fields = {}
        for field in self.array.entry.tensors:
            read = self._pool.gather(field, self._pool_layer[layer], label=self.label)
            fields[field] = self._declared(field, read)
        return _OneEntryPerRow(fields)

    def set_start(self, start: Mapping[str, torch.Tensor]) -> None:
        if self._stepped:
            raise self._refusal("set_start after the handle's first step, whose captured reads keep the start "
                                "they read")
        undeclared = start.keys() - self.array.entry.tensors.keys()
        if undeclared:
            raise self._refusal(f"start names fields {sorted(undeclared)}, of {sorted(self.array.entry.tensors)}")
        self._pool.set_start({
            (field, self._pool_layer[layer]): self._stored(field, layer, value, value.shape, "start")
            for layer in self.array.layers for field, value in start.items()
        })

    def _stored(self, field: str, layer: int, value: torch.Tensor, shape: torch.Size, what: str) -> torch.Tensor:
        """``value``, whose entries are of ``shape``, in the layout and dtype the pool stores ``field`` in."""
        block = self.block(field, layer)
        layout = self._layouts[field]
        expected = layout.from_stored(block).shape[1:]
        dtype = self.array.entry.tensors[field].dtype or block.dtype
        if tuple(shape) != tuple(expected) or value.dtype != dtype:
            raise self._refusal(f"{what} of field {field!r} on layer {layer} is {tuple(shape)} of {value.dtype}, and "
                                f"the field is {tuple(expected)} of {dtype} on this rank")
        return layout.stored(value).to(block.dtype)

    def _declared(self, field: str, stored: torch.Tensor) -> torch.Tensor:
        """``stored``, read from the pool, in ``field``'s declared layout and dtype."""
        value = self._layouts[field].from_stored(stored)
        return value.to(self.array.entry.tensors[field].dtype or value.dtype)

    @torch.compiler.disable
    def write(self, layer: int | torch.Tensor, *, at: torch.Tensor | None = None, **fields: torch.Tensor) -> None:
        """Write each row's ``fields`` into its slot in place. The scatter changes the slots where the forward runs
        it, in an eager step or a replay, so a step refused after a field's write keeps it in the slots its rows
        already held."""
        if at is not None:
            raise self._no_layout("write at positions, on anything but a Value")
        layer = self._layer_id(layer)
        self._check_open("write")
        written = self._written.setdefault(layer, set())
        for field, value in fields.items():
            if field in written:
                raise self._refusal(f"a second write of field {field!r} on layer {layer} in one step")
            if value.ndim == 0:
                raise self._refusal(f"field {field!r} written with no row axis")
            written.add(field)
            stored = self._stored(field, layer, value, value.shape[1:], "write")
            self._pool.scatter_(field, stored, self._pool_layer[layer], label=self.label)

    def _update(self, kind: type[Op], layer: int) -> tuple[Any, tuple[torch.Tensor, ...]]:
        runner = self._runners.get(kind)
        if runner is None:
            raise self._refusal(f"an update of type {kind.__name__}, which the array doesn't declare")
        self.verify.check_update()
        views = tuple(self.block(field, layer) for field in kind.writes)
        for field in kind.writes:
            self._record_update(field, layer)
        return runner, views

    def _short_conv_address(
        self, pos: torch.Tensor, *, span: int | None = None, last: torch.Tensor | None = None,
    ) -> ShortConvAddress:
        self._check_open("short_conv_address")
        if self._short_conv is None:
            raise self._refusal("short_conv_address, which addresses the blocks a ShortConv's caller runs on, and the "
                                "array declares no ShortConv")
        if (span is None) == (last is None):
            raise self._refusal("short_conv_address requires exactly one of span or last")
        ring = self.array.entry.tensors["conv"].shape[1]
        rows = self._pool.addressing(self.label)
        slots = rows.slot_indices[: rows.num_rows]
        snapshots = rows.snapshot_rows if self._short_conv.writes_snapshots else None
        return short_conv_ring_address(
            pos, slots, self._pool.pad_index, ring, self._short_conv.kernel,
            span=span, last=last, snapshots=snapshots,
        )

    def _openable(self) -> int:
        return self._pool.num_free_slots


class SizedValueHandle(ArrayHandle):
    """The calls on a sized Value: a read that hands the row's tensors over, a write that keeps the tensors it is
    given as they are, and a clear. The store holds no tensor between a row's read and its write, so one the step
    replaces is freed when the model drops it, and a step writes or clears every field its read handed over."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._store = resources[array.name]
        self._fields = self._store.config.fields
        # per layer, the fields this step's read handed over and those it wrote or cleared
        self._handed: dict[int, set[str]] = {}
        self._settled: dict[int, set[str]] = {}

    def begin_step(self, step) -> None:
        self._handed.clear()
        self._settled.clear()
        super().begin_step(step)

    def check_step(self, step) -> None:
        super().check_step(step)
        if step.ctx.replays:
            return
        for layer, handed in self._handed.items():
            lost = sorted(handed - self._settled.get(layer, set()))
            if lost:
                raise self._refusal(f"the step read layer {layer} and neither wrote nor cleared {lost}, whose tensors "
                                    "its read took from the store")

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        # a step may leave a field unset, and `check_step` holds it to what its read handed over
        return True

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        if not declared.keep:
            raise self._refusal("keep=False on a sized Value, whose read hands its tensors over, so the step has no "
                                "copy to return to")
        if declared.forks:
            raise self._no_layout("a step forks a sized Value, whose tensors one request holds")
        if len(segments) > 1:
            raise self._no_layout(f"a step of {len(segments)} rows on a sized Value, whose read and write take one "
                                  "row's tensors")
        super()._check_storage(declared, segments, ctx)
        for segment in segments:
            if self._store.sizes(segment.request_id, segment.label) is None:
                raise self._refusal(f"request {segment.request_id} gave no sizes for label {segment.label!r}; "
                                    f"state_layout[{self.name!r}][{segment.label!r}] must be a Layout that gives "
                                    "sizes")

    def _row(self, call: str):
        self._check_open(call)
        if not self._segments:
            raise self._refusal(f"{call} in a step that lists no row")
        return self._segments[0].request_id

    def _named(self, call: str, names) -> None:
        undeclared = sorted(set(names) - self._fields.keys())
        if undeclared:
            raise self._refusal(f"{call} names fields {undeclared}, of {sorted(self._fields)}")

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> RowTensors:
        """The row's tensors, handed over: the store keeps none of them until the step writes them back."""
        layer = self._layer_id(layer)
        if q is not None or mask_args:
            given = sorted({*mask_args, *(("q",) if q is not None else ())})
            raise self._refusal(f"a Value's read takes no q and no keyword, and got {given}")
        rid = self._row("read")
        self._record_read(layer)
        if layer in self._handed or layer in self._settled:
            raise self._refusal(f"a read of layer {layer} after its read, write or clear in this step")
        fields = self._store.take(rid, self.label, self._pool_layer[layer])
        self._handed[layer] = {name for name, tensor in fields.items() if tensor is not None}
        return RowTensors(fields)

    @torch.compiler.disable
    def write(self, layer: int | torch.Tensor, *, at: torch.Tensor | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        rid = self._row("write")
        if at is not None:
            raise self._refusal("a Value's write takes no at")
        self._named("write", fields)
        sizes = self._store.sizes(rid, self.label)
        settled = self._settled.setdefault(layer, set())
        for name, tensor in fields.items():
            declared = self._fields[name]
            if name in settled:
                raise self._refusal(f"a second write or a write after the clear of {name!r} on layer {layer} in one "
                                    "step")
            if tensor.dtype != declared.dtype:
                raise self._refusal(f"{name!r} is written as {tensor.dtype}, and it declares {declared.dtype}")
            most = declared.shape_at(sizes)
            if tensor.dim() != len(most) or any(n > m for n, m in zip(tensor.shape, most, strict=True)):
                raise self._refusal(f"{name!r} is written at shape {tuple(tensor.shape)}, which doesn't fit within "
                                    f"{most}, its shape at the request's sizes {sizes}")
            if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
                raise self._refusal(f"{name!r} is written as a view of a larger buffer, which the store would keep "
                                    "alive uncounted; write a copy")
        self._store.put(rid, self.label, self._pool_layer[layer], fields)
        settled.update(fields)

    @torch.compiler.disable
    def clear(self, layer: int | torch.Tensor, *fields: str) -> None:
        layer = self._layer_id(layer)
        rid = self._row("clear")
        self._named("clear", fields)
        self._store.clear(rid, self.label, self._pool_layer[layer], fields)
        self._settled.setdefault(layer, set()).update(fields)


class _OneEntryPerRow(Reached):
    """A Value read's `Reached`. Its ``row_offsets`` is built only when asked for, so a read that doesn't ask launches
    no kernel for it, and a captured read records none."""

    def __init__(self, fields: Mapping[str, torch.Tensor]):
        object.__setattr__(self, "fields", fields)

    @functools.cached_property
    def row_offsets(self) -> torch.Tensor:
        rows = next(iter(self.fields.values()))
        return torch.arange(rows.shape[0] + 1, dtype=torch.int32, device=rows.device)


class _HostCalls:
    """The calls on a Value's host fields, which ``host_fields`` holds rather than a resource."""

    host_fields: HostFields

    def _check_host_writes(self, declared: ArrayStep, ctx) -> None:
        if not declared.keep:
            raise self._refusal("a host write on a step that keeps nothing, which has no commit to apply it at")
        for (row, label, layer), written in declared.host.items():
            if not ctx.is_real_row(row):
                raise self._write_refusal(row, label, layer, ", and that row isn't one of the step's requests")
            if label not in self.array.labels or layer not in self.array.layers:
                raise self._write_refusal(row, label, layer, f", and the array declares labels "
                                          f"{sorted(self.array.labels)} and layers {sorted(self.array.layers)}")
            if not self.host_fields.is_open(row):
                raise self._write_refusal(row, label, layer, ", and that request has no open fields")
            for field, value in written.items():
                kind = self.array.entry.host.get(field)
                if kind is None:
                    raise self._write_refusal(row, label, layer, f": field {field!r} isn't declared, of "
                                              f"{sorted(self.array.entry.host)}")
                if not is_host_value(value, kind):
                    raise self._write_refusal(row, label, layer, f": field {field!r} takes {kind}, and got {value!r}")

    def _write_refusal(self, row: int, label: str, layer: int, cause: str) -> ValueError:
        # built only on a refusal: every row of every step passes the checks above
        return self._refusal(f"a host write on row {row}, label {label!r}, layer {layer}{cause}")

    def commit_step(self, step) -> None:
        super().commit_step(step)
        self.host_fields.commit(self.array, step.state[self.name], step.ctx.request_ids)

    def _host(self, request: int, label: str, layer: int) -> Mapping[str, object]:
        fields = self.host_fields.fields(request, self.name, label, layer)
        if fields is None:
            raise self._refusal(f"no host fields for request {request}, label {label!r}, layer {layer}")
        return fields


class HostValueHandle(_HostCalls, ArrayHandle):
    """The calls on a Value of host fields only."""

    def __init__(self, array: Array, host_fields: HostFields):
        super().__init__(array, EMPTY)
        self.host_fields = host_fields
        host_fields.declare(array)

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        super()._check_storage(declared, segments, ctx)

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        """True: a Value of host fields only takes its rows' values from the step's host writes, not from calls."""
        return True


class ValueWithHostHandle(_HostCalls, ValueHandle):
    """The calls on a Value with host fields beside its tensor fields."""

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
        host_fields: HostFields,
    ):
        super().__init__(array, resources, bindings, resolved)
        self.host_fields = host_fields
        host_fields.declare(array)


class RowLayout:
    """How a within-step read's rows hold a step's segments: here a row a segment, all of one span, which keeps
    nothing of its step. Its handle picks one at bind, from the read."""

    # whether a step that lists the array opens, whatever the read's binding
    must_open: ClassVar[bool] = False

    def __init__(self, handle: "WithinStepHandle"):
        self._handle = handle

    def begin(self, segments: Sequence[Segment]) -> None:
        """Take a step's ``segments``."""

    def end(self) -> None:
        """Drop what the step's segments gave."""

    def sdpa(self, run: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """The SDPA a read on these rows runs, given ``run`` over whole rows."""
        return run


class SegmentedRows(RowLayout):
    """A request's segments end to end in one row (`Read.segmented`), which SDPA attends within each segment of."""

    must_open = True

    def __init__(self, handle: "WithinStepHandle"):
        super().__init__(handle)
        self._frames = FrameSDPA()
        self._frames.lengths = None
        # One callable per array, as the handle's attend is. The disable keeps the spans out of a compiled caller's
        # guards, so its blocks don't retrace per layout.
        self._split = functools.partial(joint_attention, ragged=torch.compiler.disable(self._run))

    def begin(self, segments: Sequence[Segment]) -> None:
        if len({s.request_id for s in segments}) > 1:
            raise self._handle._no_layout("a segmented read in a step of several requests, whose rows need a split "
                                          "each")
        self._frames.lengths = [s.span for s in segments]

    def end(self) -> None:
        self._frames.lengths = None

    def sdpa(self, run: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        return self._split

    def _run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self._frames.lengths is None:
            raise self._handle._refusal("read in a step that doesn't list the array")
        return self._frames.run(q, k, v)


def _plan_label(array: Array, reader: Array) -> str:
    """The label a plan of ``reader``'s read runs under on ``array``'s side: ``array``'s one declared label. A plan
    holds one label per call, so another count is refused, naming ``reader``."""
    try:
        (label,) = array.labels
    except ValueError:
        raise _no_layout(reader, f"a plan runs under one label, and Array {array.name!r} declares "
                                 f"{sorted(array.labels)}") from None
    return label


class QuerySide:
    """Whose segments lay out a read's queries, picked once per read at resolve: its own array's, or those of the array
    its ``queries`` names."""

    def __init__(self, array: Array):
        # the array whose segments lay out the queries
        self.array = array

    def check(self, handle: ArrayHandle, segments, step: SubmoduleStep) -> Sequence[Segment]:
        """Refuse a step whose queries don't line up with ``segments``, the read's own array's, and give the queries'
        segments."""
        return segments


class OtherArrayQueries(QuerySide):
    """Queries another array's segments lay out, which a step lists over the same requests in the same order."""

    def segments(self, handle: ArrayHandle, step: SubmoduleStep) -> Sequence[Segment]:
        """The segments that lay out ``handle``'s queries in ``step``, refused where it lists none."""
        name = self.array.name
        queries = step.state.get(name)
        if queries is None:
            raise ValueError(f"Array {handle.name!r}: a step lists it without {name!r}, whose segments lay out its "
                             "queries")
        query_segments = segments_of(queries, step)
        if query_segments is None:
            raise ValueError(f"Array {name!r}: a step lists it with no segments, its own or the step's")
        return query_segments

    def check(self, handle: ArrayHandle, segments, step: SubmoduleStep) -> Sequence[Segment]:
        queries = self.segments(handle, step)
        if [s.request_id for s in queries] != [s.request_id for s in segments]:
            raise handle._refusal(f"its segments and those of {self.array.name!r}, which lay out its queries, must "
                                  "name the same requests in the same order, with one segment to one")
        return queries


class Queries(QuerySide, ABC):
    """How a read within a step plans its queries on its ragged resource."""

    # the spec of the resource the read plans on
    spec_class: ClassVar[type[NodeResourceSpec]]

    @abstractmethod
    def plan_label(self, keys: Array) -> str:
        """The label the read's plan runs under, where ``keys`` is the read's own array."""

    @abstractmethod
    def plan(self, steps: WithinStepSteps, handle: "WithinStepHandle", segments, step: SubmoduleStep) -> None:
        """Lay out ``handle``'s read in ``steps``, over ``segments``, its own array's in ``step``."""

    @abstractmethod
    def step(self, segments, pairs: Sequence[tuple[str, str]], fixed: bool) -> Any:
        """The step of a resource whose reads lay out their queries this way."""


class OwnQueries(Queries):
    """A read whose queries are its own array's."""

    spec_class = RaggedAttentionSpec

    def plan_label(self, keys: Array) -> str:
        return _plan_label(keys, keys)

    def plan(self, steps: WithinStepSteps, handle: "WithinStepHandle", segments, step: SubmoduleStep) -> None:
        steps._label(handle.resource_key, handle.array, segments)

    def step(self, segments, pairs: Sequence[tuple[str, str]], fixed: bool) -> Any:
        return AttentionStep(segments=segments, causal=False, fixed_layout=fixed)


class CrossQueries(OtherArrayQueries, Queries):
    """A read within a step whose queries are another array's, on a ragged cross resource."""

    spec_class = RaggedCrossAttentionSpec

    def plan_label(self, keys: Array) -> str:
        # Both sides fix the plan's label, so it is one string for the life of the handle. See `cross_label`.
        return cross_label(_plan_label(self.array, keys), _plan_label(keys, keys))

    def plan(self, steps: WithinStepSteps, handle: "WithinStepHandle", segments, step: SubmoduleStep) -> None:
        key = handle.resource_key
        q_label = steps._label(key, self.array, self.segments(handle, step))
        steps._pairs.setdefault(key, []).append((q_label, steps._label(key, handle.array, segments)))

    def step(self, segments, pairs: Sequence[tuple[str, str]], fixed: bool) -> Any:
        return RaggedCrossAttentionStep(segments=tuple(segments), pairs=tuple(pairs))


class BoundedHandle(ArrayHandle):
    """Adds and reads through the bounded KV of an unbounded array, which keeps each row's newest entries in a slot and
    stores a step's keys as it attends, so an add holds k and v for its layer's read."""

    _step_calls = STEP_CALLS

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        self.reads = {}
        for bound in bindings:
            run = bound.binding.bind(array, resolved.resource_of[bound.key], resources)
            bound.binding.attach(self, bound.key, run)
        self._attend = self.reads[next(iter(array.reads))]
        self._kv = resources[array.name]
        # the starts as the kernel reads a source, (starts, layers, 1, heads, longest, 2 * head_dim), and their lengths
        self._starts: torch.Tensor | None = None
        self._start_lens: tuple[int, ...] = ()
        self._stepped = False

    def written(self, rid: str) -> int:
        """The entries the bounded KV committed for ``rid``."""
        return self._kv.written(rid)

    def set_starts(self, starts: Sequence[Mapping[str, torch.Tensor]]) -> None:
        if self._stepped:
            raise self._refusal("set_starts after the handle's first step, whose captured reads keep the starts "
                                "they read")
        lengths = self.array.start_lengths
        if lengths is None:
            raise self._refusal("set_starts, and the array declares no start_lengths")
        if not starts:
            raise self._refusal("set_starts with no start")
        heads, head_dim = self.array.entry.tensors["k"].shape
        layers, dtype = len(self.array.layers), self._kv.layer(0).dtype
        laid = []
        for i, start in enumerate(starts):
            if start.keys() != {"k", "v"}:
                raise self._refusal(f"start {i} gives fields {sorted(start)}, and the entry holds ['k', 'v']")
            n = start["k"].shape[1] if start["k"].dim() == 4 else -1
            for field, value in start.items():
                if tuple(value.shape) != (layers, n, heads, head_dim) or n not in lengths:
                    raise self._refusal(f"start {i}'s {field} is {tuple(value.shape)}, and a start is (layers "
                                        f"{layers}, n, heads {heads}, head_dim {head_dim}) with n in {lengths}")
                if value.dtype != dtype:
                    raise self._refusal(f"start {i}'s {field} is {value.dtype}, and the bounded KV holds {dtype}")
            laid.append(torch.cat([start["k"], start["v"]], dim=-1).transpose(1, 2).unsqueeze(1))
        longest = max(t.shape[-2] for t in laid)
        self._starts = torch.stack([
            torch.nn.functional.pad(t, (0, 0, 0, longest - t.shape[-2])) for t in laid
        ]).to(self._kv.layer(0).device)
        self._start_lens = tuple(t.shape[-2] for t in laid)

    def _start_of(self, declared: ArrayStep, rid: str) -> int | None:
        """The index of the start ``rid`` begins from: the step's, or for a region's step that names none the open
        step's. None for a row that neither names, which only a capture's or a replay's padding may be."""
        start = declared.starts.get(rid)
        # inside a region run eagerly, the open step is the one set aside
        open_step = self._step if self._outer is None else self._outer["_step"]
        if start is None and open_step is not None:
            start = open_step.state[self.name].starts.get(rid)
        if start is not None and not 0 <= start < len(self._start_lens):
            raise self._refusal(f"row {rid} begins from start {start}, and set_starts gave {len(self._start_lens)}")
        return start

    def begin_step(self, step) -> None:
        self._stepped = True
        super().begin_step(step)

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        if self.array.start_lengths is not None:
            rows = [
                rid for rid in (segment.request_id for segment in segments)
                if not (ctx.capture or ctx.is_padding_row(rid)) and self._start_of(declared, rid) is None
            ]
            if rows:
                raise self._refusal(f"rows {rows} begin from no start: neither the step nor the open step names one "
                                    "(ArrayStep.starts)")
        if not declared.keep:
            raise self._no_layout("keep=False on an unbounded array, whose kernel stores the step's keys as it "
                                  "attends: list a row at span 0 to keep none of its adds")
        if declared.forks:
            raise self._no_layout("a fork of an unbounded array, which the bounded KV doesn't fork")
        super()._check_storage(declared, segments, ctx)

    @torch.compiler.disable
    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        layer = self._layer_id(layer)
        if keep is False:
            raise self._no_layout(f"keep=False on layer {layer} of an unbounded array, whose kernel stores the add it "
                                  "reads")
        self._record_add(layer, keep)
        self._check_nothing_held(layer)
        self._held, self._held_layer = (fields["k"], fields["v"]), layer

    @torch.compiler.disable
    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        """Attend ``q`` (rows, T, heads, head_dim) over each row's window and this layer's add, which the kernel then
        stores. ``distance_bias`` is the `Window`'s keyword."""
        if q is None:
            raise self._no_layout("a read with no op")
        distance_bias = mask_args.pop("distance_bias", None)
        if mask_args:
            raise self._no_layout(f"mask arguments {sorted(mask_args)}, which no mask defines")
        layer = self._layer_id(layer)
        self._record_read(layer)
        k, v = self._take_hold(layer)
        source = None if self._starts is None else self._starts[:, self._pool_layer[layer]]
        return self._attend(self._pool_layer[layer], q, k, v, distance_bias, source)


class _MaxLenZeroHandle(ArrayHandle):
    """A handle on an array with ``max_len`` 0, with or without reads."""

    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        super()._check_storage(declared, segments, ctx)
        if declared.forks:
            raise self._refusal("a step forks an array with max_len 0, which keeps nothing to fork")


class WithinStepHandle(_MaxLenZeroHandle):
    """The calls on an array with ``max_len`` 0, which a block compiled alone traces. With ``compile_op`` set, the read
    stays in that graph through ``mstar::ragged_attention``. A check here runs only while not compiling: it would guard
    on the layer, and the block would retrace per layer.

    ``queries`` says whose segments lay out the read's queries. Under sequence parallelism the read's resource picks
    the exchange per step from the node's sequence shard, which says whether the step splits the array's label: the
    handle hands it whole segments and calls its ``run``, and exchanges nothing itself.
    """

    _write_refused = "write on an append-only array"

    def __init__(
        self, array: Array, resources: Mapping[str, Any], bindings: tuple[BoundOp, ...], resolved: "Resolved",
    ):
        super().__init__(array, resources)
        self._bindings = bindings
        ((key, read, self._binding),) = bindings
        self.resource_key = resolved.resource_of[key]
        self.reads = {key: self._binding.bind(array, self.resource_key, resources)}
        self.first_read = self.reads[key]
        self.queries = queries = resolved.queries[key]
        self._packed = read.packed
        # a plain attribute, which a compiled caller's trace reads as a constant
        self._plans = self._binding.plans
        self._rows = (SegmentedRows if read.segmented else RowLayout)(self)
        self.needs_step = self._plans or self._rows.must_open
        self._plan_label = queries.plan_label(array)
        # One callable per array, not per layer: a callable per layer would retrace a compiled caller per layer.
        self._attend = self._binding.attend(self.first_read, self._plan_label, self._rows)

    def begin_step(self, step) -> None:
        super().begin_step(step)
        if step.ctx.replays:
            return
        self.queries.check(self, self._segments, step)
        self._rows.begin(self._segments)

    def end_step(self, step) -> None:
        super().end_step(step)
        self._rows.end()

    def check_step(self, step) -> None:
        """Every add is scratch, so a step keeps none and has nothing to refuse as a whole."""

    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        """Hold k and v for this layer's read. Every add here is scratch."""
        if keep:
            raise self._refusal("keep=True, and max_len 0 keeps nothing between steps")
        if self._plans and not torch.compiler.is_compiling():
            self._held_layer = self._layer_id(layer)
            self._record_add(self._held_layer, False)
        self._held = fields["k"], fields["v"]

    def read(self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any) -> torch.Tensor:
        """Attend ``q`` over this layer's latest add, within each row's segment. ``q`` is (tokens, heads, head_dim), or
        (rows, len, heads, head_dim) for rows of one length, which is the view an exchange and SDPA take."""
        if q is None:
            raise self._no_layout("a read with no op")
        if "distance_bias" in mask_args:
            raise self._no_layout("distance_bias within a step")
        if mask_args:
            raise self._no_layout(f"mask arguments {sorted(mask_args)}, which no mask defines")
        if self._plans and not torch.compiler.is_compiling():
            self._record_read(self._layer_id(layer))
        # Dropped here, not at the step's end: a compiled frame would otherwise return k and v from its graph, which
        # keeps the whole projection they are views of alive through the next layer.
        k, v = self._take_hold(layer)
        if q.ndim == 3:
            if not self._packed:
                raise self._refusal("packed queries on a read declared packed=False")
            return self.first_read.run(q, k, v, label=self._plan_label)
        return self._attend(q, k, v)

    def _check_add_read(self, call: str) -> None:
        raise self._refusal(f"{call} with max_len 0, whose read a compiled block traces: a break here takes the read "
                            "out of that graph")


class QueriesOnlyHandle(_MaxLenZeroHandle):
    """An array with ``max_len`` 0 and no reads, whose segments lay out the queries of a read that names it. Its step
    plans nothing, and it takes no add or read."""

    needs_step = False

    def check_step(self, step) -> None:
        """It takes no add, so a step keeps nothing of it and has nothing to refuse as a whole."""


# Storages


class WalkReads(NamedTuple):
    """The reads of an array whose reads differ by walk: for each walk, the read it runs on each resource and the
    layers those reads cover, under None for a walk no read names. A combined walk's rows read by their own walks,
    which agree on each mask, and its layers are those every one of them covers."""

    reads: dict[str | None, dict[str, str]]
    covers: dict[str | None, frozenset[int]]

    def key(self, walk: str | None) -> str | None:
        """Where ``walk``'s reads sit: under its own name, or under None for a walk no read names."""
        return walk if walk in self.reads else None


class Resolved(NamedTuple):
    """Arrays resolved into today's resources: each array's specs, its ops' included, and its ops with the bindings that
    run them, by its name, the key of the resource each op runs on, how each read within a step or with ``queries``
    lays out its queries, and, where handles are built, the `WalkReads` of each array whose reads differ by walk."""

    specs: dict[str, list[NodeResourceSpec]]
    bound: dict[str, tuple[BoundOp, ...]]
    resource_of: dict[str, str]
    queries: dict[str, QuerySide]
    walk_reads: Mapping[str, WalkReads] = EMPTY


class Storage(ABC):
    """How today's resources hold one kind of array: its specs, its own step, its layouts and its handle."""

    handle_class: ClassVar[type[ArrayHandle]]
    # the pool sizes `kernel_settings` may set under the array's name, until the engine sizes its pools itself
    kernel_settings: ClassVar[frozenset[str]] = frozenset()
    # whether an array here holds each row's own entries, whose pages a Value's update snapshots are keyed by
    holds_row_entries: ClassVar[bool] = False

    def __init__(self):
        # `state_steps` reaches a handle's storage, for its step builder, through the handle's class
        self.handle_class.storage = self

    @abstractmethod
    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        """The specs and read keys of ``arrays``, which are every declared array this storage holds, where ``declared``
        are all the declared arrays."""

    def handle(
        self, array: Array, resources: Mapping[str, Any], setup: "StateSetup", resolved: Resolved,
    ) -> ArrayHandle:
        """``array``'s handle over a node's built ``resources``."""
        return self.handle_class(array, resources, resolved.bound[array.name], resolved)

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        """Add the step of the array's own resource, under its name, for ``declared`` in ``step`` over ``segments``."""
        return

    def takes_leader(self, array: Array) -> bool:
        """Whether ``array``'s pool takes a leader, the node that admits each request, from the nodes each walk runs."""
        return False

    def step_builder(self) -> StepBuilder:
        """What gathers the steps of this storage's arrays in one step."""
        return ArraySteps(self)

    def layouts(
        self, array: Array, by_label: Mapping[str, Layout], keyed_spans: Mapping[str, int],
    ) -> "dict[str, LabelLayout] | None":
        """Today's `LabelLayout` per label of ``array``, or None where the array's pool takes no layout."""
        return None

    def apply(self, spec: NodeResourceSpec, settings: Mapping[str, Any]) -> None:
        """Size the array's pool ``spec`` through its own YAML path, so a value here means what the same key under
        `resources:` means."""
        if settings:
            spec.apply_yaml_overrides(**settings)


class PagedStorage(Storage):
    """An append-only array that keeps entries, in a pool of KV pages. Its reads of one config share the spec of the
    first of them, in declaration order, unless a walk runs two of them with different masks. A step over several labels
    plans them as one combined plan."""

    handle_class = PagedArrayHandle
    kernel_settings = frozenset({"max_num_pages", "page_size"})
    holds_row_entries = True

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            bound = resolved.bound[array.name] = _bindings(self, array, setup.by_read)
            reads = [each for each in bound if each.key in array.reads]
            windows = [each.key for each in reads if each.binding.keeps_window]
            if len(windows) > 1:
                raise _no_layout(array, f"reads {windows} each keep a window, and the pool keeps one a label")
            others = [each for each in bound if each.key not in array.reads]
            specs, resource_of = self._read_specs(array, reads, setup.walks)
            pool = self._pool(array, setup.walks, bool(windows))
            resolved.specs[array.name] = [pool, *specs, *_op_specs(array, others)]
            resolved.resource_of.update(resource_of | _resources_of(array, others))
        return resolved

    def takes_leader(self, array: Array) -> bool:
        return len(array.nodes) > 1

    def _pool(self, array: Array, walks: "Walks", kept_window: bool) -> KVSpec:
        geometry = self._geometry(array)
        if not array.reads:
            raise _no_layout(array, "reads is empty, and PagedKVConfig needs num_qo_heads from an Attend read")
        joined = sorted(label for label in array.labels if "+" in label)
        if joined:
            raise _no_layout(array, f"labels {joined} hold a '+', which joins the labels of a step over several labels "
                                    "into the name of its plan")
        q_heads = {read.op.q_heads for read in array.reads.values()}
        if len(q_heads) > 1:
            raise _no_layout(array, f"reads have q_heads {sorted(q_heads)}, and PagedKVConfig has one num_qo_heads")
        return KVSpec(
            resource_key=array.name, nodes=array.nodes,
            leader=_leader(array, walks) if self.takes_leader(array) else None, kept_window=kept_window,
            config=self._pool_config(array, geometry, q_heads.pop()),
        )

    def _geometry(self, array: Array) -> tuple:
        """What the pool takes from ``array``'s entry, refused where the entry holds anything else: its heads, head dim
        and dtype."""
        return _kv_entry(array, "PagedKVConfig")

    def _pool_config(self, array: Array, geometry: tuple, q_heads: int | None) -> PagedKVConfig:
        heads, head_dim, dtype = geometry
        return PagedKVConfig(
            num_layers=len(array.layers), num_qo_heads=q_heads, num_kv_heads=heads, head_dim=head_dim,
            max_seq_len=array.max_len, dtype=dtype, lookahead=array.lookahead or 0,
        )

    def _read_specs(
        self, array: Array, bound: Sequence[BoundOp], walks: "Walks",
    ) -> tuple[list[NodeResourceSpec], dict[str, str]]:
        """The specs ``array``'s reads build, and the resource key each read runs on.

        Raises ``ValueError`` on two specs over one layer, since a layer reads through one resource on every walk. A
        read's first spec is the one it groups by, and any other is a spec of its own (`OpBinding.leg`), under its key,
        on the nodes that run one of the read's walks.
        """
        specs: dict[str, NodeResourceSpec] = {}
        legs: list[NodeResourceSpec] = []
        resource_of: dict[str, str] = {}
        for key, read, binding in bound:
            spec, *own = binding.specs(array, key, read)
            resource_of[key] = next((
                first for first, shared in specs.items() if shared.config == spec.config and not any(
                    array.reads[member].mask != read.mask and _share_a_walk(array.reads[member], read)
                    for member, resource in resource_of.items() if resource == first
                )
            ), key)
            if own and resource_of[key] == key:
                raise _no_layout(array, f"reads[{key!r}] builds a second spec under its own key, and its paged spec, "
                                        "which no earlier read shares, would take that key too")
            specs.setdefault(resource_of[key], spec)
            legs += [replace(leg, nodes=_running(array, read, walks)) for leg in own]
        reader: dict[int, str] = {}
        for key, read in array.reads.items():
            for layer in sorted(read_layers(array, read)):
                other = reader.setdefault(layer, key)
                if resource_of[other] != resource_of[key]:
                    raise _no_layout(array, f"reads[{other!r}] and reads[{key!r}] build different specs and both cover "
                                            f"layer {layer}, which reads through one resource on every walk")
        return [*specs.values(), *legs], resource_of

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        pre, post, rows = _forks(handle.array, declared)
        # label-major, so a step over several labels starts and ends on different ones
        labels = step_labels(segments) if segments and segments[0].label != segments[-1].label else ()
        steps[handle.name] = KVStep(
            segments=segments, commit=declared.keep, pre_forks=pre, post_forks=post, fork_rids=rows,
            sink=declared.placeholders, eager_write=declared.eager_add,
            combined_labels={labels: "+".join(labels)} if labels else {},
        )

    def layouts(
        self, array: Array, by_label: Mapping[str, Layout], keyed_spans: Mapping[str, int],
    ) -> "dict[str, LabelLayout]":
        """Each read's default binding gives the retention its pages keep, since a request has no setup. The
        bindings' checks ran when the specs were built. Under a window that releases, a request's layout is checked
        to keep the array's other reads inside the window's sink. A verifying array's layout counts the entries a row
        keeps, and its verify binding gives the rows those take (`Rewind.rows`, `Holes.rows`)."""
        from mstar.model.base import LabelLayout

        kept = [
            (key, binding) for key, read in array.reads.items()
            if (binding := _default_binding(self, read)).keeps_window
        ]
        verify = BINDINGS[self, Verify] if array.verify_span > 1 else None
        layouts = {}
        for label, layout in by_label.items():
            if verify is not None:
                layout = verify.rows(layout, array.verify_span)
            retention = None
            if kept or layout.kept_windows:
                policies = {key: binding.retention(key, layout) for key, binding in kept}
                unread = sorted(layout.kept_windows.keys() - policies.keys())
                if unread:
                    raise RuntimeError(f"state_layout[{array.name!r}][{label!r}].kept_windows: {unread} name no "
                                       "kept-window read of the array")
                for key, policy in policies.items():
                    if len(array.reads) > 1 and policy.can_release(array.max_len):
                        _check_sink(array, label, key, policy, layout)
                retention = next(iter(policies.values()), None)
            layouts[label] = LabelLayout(
                spans=layout.spans, growth=layout.growth, scratch=layout.scratch, keyed_spans=keyed_spans.get(label),
                max_growth=layout.max_growth,
                retention=retention,
            )
        return layouts


def _check_sink(array: Array, label: str, key: str, policy: RetentionPolicy, layout: Layout) -> None:
    """Raise ``RuntimeError`` where ``layout`` lets a read beside the kept window ``key`` reach past its sink."""
    where = f"state_layout[{array.name!r}][{label!r}]"
    if layout.growth:
        raise RuntimeError(f"{where}.growth: a loop's entries name no walk, and reads[{key!r}]'s kept window releases "
                           "entries the array's other reads could then reach")
    end = 0
    for span in layout.spans:
        end += span.length
        if end > policy.protected_prefix and not runs_on_walk(array.reads[key], span.walk):
            raise RuntimeError(f"{where}: a span of walk {span.walk!r} ends at entry {end}, past the "
                               f"{policy.protected_prefix} entries reads[{key!r}]'s kept window never releases, so the "
                               "reads on that walk would reach released entries")


def _running(array: Array, read: Read, walks: "Walks") -> frozenset[str]:
    """The nodes of ``array`` that run one of ``read``'s walks, or all of them where ``walks`` names none."""
    if not walks.nodes:
        return array.nodes
    return array.nodes & frozenset().union(*(nodes for walk, nodes in walks.nodes.items() if runs_on_walk(read, walk)))


def _leader(array: Array, walks: "Walks") -> str | None:
    """The node of ``array``'s pool that admits each request: the one node that runs every walk any of its nodes runs.
    None where no node or several do, so each node admits for itself."""
    if not walks.nodes:
        return None
    running = [nodes for nodes in walks.nodes.values() if not array.nodes.isdisjoint(nodes)]
    leaders = [node for node in sorted(array.nodes) if all(node in nodes for nodes in running)]
    return leaders[0] if len(leaders) == 1 else None


def _share_a_walk(a: Read, b: Read) -> bool:
    return any(runs_on_walk(a, walk) and runs_on_walk(b, walk) for walk in (None, *(a.walks or ()), *(b.walks or ())))


def _walk_reads(array: Array, resource_of: Mapping[str, str], combined: Mapping[str, Collection[str]]) -> WalkReads:
    reads: dict[str | None, dict[str, str]] = {}
    covers: dict[str | None, frozenset[int]] = {}
    for walk in (None, *{walk for read in array.reads.values() for walk in read.walks or ()}):
        covering = [key for key, read in array.reads.items() if runs_on_walk(read, walk)]
        reads[walk] = {resource_of[key]: key for key in covering}
        covers[walk] = frozenset().union(*(read_layers(array, array.reads[key]) for key in covering))
    walk_reads = WalkReads(reads, covers)
    for walk, members in combined.items():
        reads[walk] = {
            resource: key for member in sorted(members) for resource, key in reads[walk_reads.key(member)].items()
        }
        covers[walk] = frozenset.intersection(*(covers[walk_reads.key(member)] for member in members))
    return walk_reads


class PagedByWalkStorage(PagedStorage):
    """An append-only array that keeps entries, whose reads differ by walk. Each walk runs its own reads, a combined
    walk those of the walks it batches."""

    handle_class = PagedByWalkHandle


class PagedCrossStorage(PagedStorage):
    """An append-only array that keeps entries, read with another array's queries: a cross resource over its pages,
    which plans the queries by the queried array's segments in each step. Its handle holds one queried array, so for
    now the array takes no other read."""

    handle_class = PagedCrossHandle
    # its pages hold a context, not a row's own entries
    holds_row_entries = False

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        for array in arrays:
            if len(array.reads) != 1:
                raise _no_layout(array, f"reads {sorted(array.reads)}, and a cross read's array takes no other read "
                                        "yet; declare each other read on an array of its own")
        by_name = {array.name: array for array in declared}
        resolved = super().resolve(arrays, declared, setup)
        for array in arrays:
            ((key, read),) = array.reads.items()
            queried = query_array(array, read, by_name)
            if not isinstance(storage_of(queried), PagedStorage):
                raise _no_layout(array, f"reads[{key!r}] keeps entries and reads the queries of {read.queries!r}, "
                                        "which isn't an append-only array that keeps entries in pages")
            resolved.queries[key] = OtherArrayQueries(queried)
        return resolved

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        handle.queries.segments(handle, step)
        super().steps(handle, declared, step, segments, steps)


class LatentStorage(PagedStorage):
    """An append-only array of MLA latents, in a pool of KV pages in FlashInfer's MLA layout, one row per token."""

    handle_class = LatentHandle

    @staticmethod
    def _latent(array: Array) -> tuple[int, int]:
        """``array``'s ``(rank, rope_dim)``, which its pool and its handle take."""
        ckv, kpe = array.entry.tensors["ckv"], array.entry.tensors.get("kpe")
        rank = ckv.shape[0] if len(ckv.shape) == 1 else 0
        rope_dim = kpe.shape[0] if kpe is not None and len(kpe.shape) == 1 else 0
        if not rank or array.entry != LatentEntry(rank=rank, rope_dim=rope_dim, dtype=ckv.dtype):
            raise _no_layout(array, "entry must be a LatentEntry, all the MLA layout holds")
        return rank, rope_dim

    def _geometry(self, array: Array) -> tuple:
        return *self._latent(array), array.entry.tensors["ckv"].dtype

    def _pool_config(self, array: Array, geometry: tuple, q_heads: int | None) -> PagedKVConfig:
        rank, rope_dim, dtype = geometry
        return PagedKVConfig(
            num_layers=len(array.layers), num_qo_heads=q_heads, num_kv_heads=1, head_dim=rank + rope_dim,
            max_seq_len=array.max_len, layout=KVLayout.MLA, kv_lora_rank=rank, qk_rope_head_dim=rope_dim,
            dtype=dtype, lookahead=array.lookahead or 0,
        )

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = super().resolve(arrays, declared, setup)
        for array in arrays:
            keys = _paged_keys(array, declared)
            if keys is not None:
                # the key array's entries sit on these pages at each token's slot, a plane per layer of the key array
                pool = resolved.specs[array.name][0]
                read, binding = PagedKeyStorage.pick(keys)
                pool.config.aux_planes = {INDEX_PLANES: AuxPlanes(
                    num_layers=len(keys.layers), width=binding.row(keys, read).width,
                )}
        return resolved

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        if declared.keep:
            # a kept row with no key would leave its aux row as the page last held it, which a later read scores
            pickers = {read.mask.of for read in handle.array.reads.values() if isinstance(read.mask, Selected)}
            for keys in sorted(pickers):
                if not isinstance(step.state.get(keys), ArrayStep):
                    raise handle._refusal(f"a step keeps its adds without {keys!r}, whose entries sit beside each of "
                                          "its rows")
        super().steps(handle, declared, step, segments, steps)


def _paged_keys(latent: Array, declared: Sequence[Array]) -> Array | None:
    """The key array whose entries sit on ``latent``'s pages: the one a `Selected` read of ``latent`` names, where its
    storage is `PagedKeyStorage`."""
    names = {read.mask.of for read in latent.reads.values() if isinstance(read.mask, Selected)}
    keys = [array for array in declared if array.name in names and storage_of(array) is PAGED_KEYS]
    if len(keys) > 1:
        # each would take the pool's one INDEX_PLANES, plane 0 up, so their planes would alias
        raise _no_layout(latent, f"its reads pick through key arrays {sorted(array.name for array in keys)}, and its "
                                 "pages hold one key array's entries")
    return keys[0] if keys else None


class HoledStorage(LatentStorage):
    """A latent array with no ``kpe`` that verifies. Each verify step keeps its whole block in the pages, and the
    entries a row didn't keep stay as holes, marked in the rope slot such a latent leaves free, so a request holds up
    to ``max_len * verify_span`` rows."""

    handle_class = HoledHandle

    def _pool_config(self, array: Array, geometry: tuple, q_heads: int | None) -> PagedKVConfig:
        rank, _, dtype = geometry
        return PagedKVConfig(
            num_layers=len(array.layers), num_qo_heads=q_heads, num_kv_heads=1, head_dim=rank + HOLE_SLOT,
            max_seq_len=array.max_len * array.verify_span, layout=KVLayout.MLA, kv_lora_rank=rank,
            qk_rope_head_dim=HOLE_SLOT, dtype=dtype, lookahead=array.lookahead or 0,
        )


class PagedKeyStorage(Storage):
    """An append-only array of index keys, kept on the pages of the one latent array whose `Selected` read names it, in
    that pool's aux planes (``INDEX_PLANES``), a plane per layer of the key array, so they page, admit and free with the
    latents. Its pick read runs on the paged DSA resource, which also attends the latent read's picks, at that read's
    scale. The read's binding (`DsaTopK`, `DsaKPoolTopK`) lays out a row and gives the resource's config."""

    handle_class = PagedKeyHandle
    # the DSA resource's memory and the rows from which its prefill selection splits across ranks, which the box decides
    kernel_settings = frozenset({"prefill_score_bytes", "shard_min_rows", "shard_prefill"})

    @staticmethod
    def pick(array: Array) -> tuple[Read, DsaTopK]:
        """``array``'s one pick read and the binding that runs it."""
        (read,) = array.reads.values()
        return read, _default_binding(PAGED_KEYS, read)

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        # the resource plans the keys' rows from the latent pool's plan, so the keys address the latents' rows
        latent = handle._dsa.config.kv_cache
        paired = step.state.get(latent)
        if not isinstance(paired, ArrayStep):
            raise handle._refusal(f"a step lists it without {latent!r}, whose pages and plan its entries take")
        if not paired.keep:
            raise handle._refusal(f"a step lists it beside a step of {latent!r} that keeps no adds, so its entries "
                                  "would sit at rows no latent holds")
        if list(segments) != list(segments_of(paired, step)):
            raise handle._refusal(f"a step lays it out over other rows than {latent!r}, whose slots its entries take")
        steps[handle.name] = DSAStep()

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            resolved.bound[array.name] = _bindings(self, array)
            if len(array.reads) > 1:
                raise _no_layout(array, f"reads {sorted(array.reads)}, and a DSA resource runs one pick read")
            ((key, read),) = array.reads.items()
            fields = set(read.op.reads)
            if array.entry.tensors.keys() != fields or array.entry.host:
                raise _no_layout(array, f"an entry other than {sorted(fields)}, which is all a row of the aux planes "
                                        "holds")
            if len(array.labels) > 1:
                raise _no_layout(array, f"labels {sorted(array.labels)}, and a DSA plan holds one label")
            latents = [
                (other, each) for other in declared for each in other.reads.values()
                if isinstance(each.mask, Selected) and each.mask.of == array.name
            ]
            names = sorted({other.name for other, _ in latents})
            if len(names) != 1:
                raise _no_layout(array, f"latent arrays {names} pick through it, and its entries sit on one latent "
                                        "array's pages")
            latent, picked = latents[0]
            scales = sorted({each.op.scale for _, each in latents})
            if len(scales) > 1:
                raise _no_layout(array, f"{latent.name!r}'s reads pick through it at scales {scales}, and the paged "
                                        "DSA resource plans its sparse attention at one scale")
            if storage_of(latent) is not LATENT:
                # a holed array's rejected entries sit among its kept ones, which the pools would take as tokens
                raise _no_layout(array, f"its latent array {latent.name!r} is held as "
                                        f"{type(storage_of(latent)).__name__}, and its entries sit on the pages of a "
                                        "latent array that keeps one entry a position")
            if array.verify_span != latent.verify_span:
                raise _no_layout(array, f"verify_span {array.verify_span}, and its entries sit on {latent.name!r}'s "
                                        f"rows, whose settle takes a block of {latent.verify_span} back")
            if not array.layers <= latent.layers:
                raise _no_layout(array, f"layers {sorted(array.layers - latent.layers)}, which {latent.name!r} doesn't "
                                        "hold, and its entries sit beside that array's")
            dtype, latent_dtype = array.entry.tensors["k"].dtype, latent.entry.tensors["ckv"].dtype
            # the keys sit in the latent pool's pages, in its dtype: an unset one follows it, and a declared one that
            # may differ (from a declared latent dtype, or from the node's, which an unset latent dtype takes) would be
            # stored rounded to it
            if dtype is not None and dtype != latent_dtype:
                pool_dtype = "the node's" if latent_dtype is None else str(latent_dtype)
                raise _no_layout(array, f"dtype {dtype}, and its entries sit in the pages of {latent.name!r}, whose "
                                        f"dtype is {pool_dtype}: leave it unset")
            _, binding = self.pick(array)
            resolved.specs[array.name] = [DSASpec(
                resource_key=array.name, nodes=array.nodes,
                config=binding.config(array, read, latent.name, picked.op.scale),
            )]
            resolved.resource_of[key] = array.name
        return resolved


class RingStorage(Storage):
    """An append-only array whose reads are all frame windows, in a ring of frame slots per layer that keeps only what
    the layer's window reaches. Its reads share one flex attention resource, which stages every layer's mask from the
    ring's plan."""

    handle_class = RingHandle

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            bound = resolved.bound[array.name] = _bindings(self, array, setup.by_read)
            heads, head_dim, dtype = _kv_entry(array, "RingKVConfig")
            masks = {layer: read.mask for read in array.reads.values() for layer in read_layers(array, read)}
            uncovered = sorted(array.layers - masks.keys())
            if uncovered:
                raise _no_layout(array, f"layers {uncovered} have no read, and a ring sizes each layer by its read")
            tokens = {mask.tokens for mask in masks.values()}
            if len(tokens) > 1:
                raise _no_layout(array, f"reads take frames of {sorted(tokens)} entries, and a ring holds one size")
            q_heads = {read.op.q_heads for read in array.reads.values()}
            if len(q_heads) > 1:
                raise _no_layout(array, f"reads have q_heads {sorted(q_heads)}, and RingKVConfig has one num_qo_heads")
            if len(array.labels) != 1:
                raise _no_layout(array, f"labels {sorted(array.labels)}, and a ring holds one session per request")
            (frame,) = tokens
            if array.max_len < frame:
                raise _no_layout(array, f"max_len {array.max_len} holds no frame of {frame} entries")
            shared = next(iter(array.reads))
            resolved.specs[array.name] = [
                KVSpec(resource_key=array.name, nodes=array.nodes, config=RingKVConfig(
                    num_layers=len(array.layers), num_kv_heads=heads, num_qo_heads=q_heads.pop(), head_dim=head_dim,
                    tokens_per_frame=frame, max_frames=array.max_len // frame, dtype=dtype, layers=tuple(
                        RingKVLayerConfig(
                            ring_frames=masks[layer].frames // masks[layer].stride,
                            ring_buckets=masks[layer].frames // masks[layer].stride,
                            pinned_dilation=masks[layer].stride,
                        )
                        for layer in sorted(array.layers)
                    ),
                )),
                AttentionSpec(
                    resource_key=shared, nodes=array.nodes,
                    config=AttentionConfig(kv_cache=array.name, backend=AttnBackend.FLEX),
                ),
            ]
            others = [each for each in bound if each.key not in array.reads]
            resolved.resource_of.update(dict.fromkeys(array.reads, shared) | _resources_of(array, others))
        return resolved

    def steps(
        self, handle: RingHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        steps[handle.name] = RingKVStep(segments=segments)
        steps[handle.flex_key] = AttentionStep(segments=segments)


class RollingStorage(Storage):
    """An append-only array whose one read is a kept window, on one label and with no positions, in the rolling store:
    one region a request, sized when it opens, which keeps the sink and the window compacted in stream order. A step's
    position comes from the store, and the read attends the one range the store's plan gives each row."""

    handle_class = RollingHandle
    kernel_settings = frozenset({"pool_tokens"})

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            bound = resolved.bound[array.name] = _bindings(self, array, setup.by_read)
            heads, head_dim, dtype = _kv_entry(array, "RollingKVConfig")
            resolved.specs[array.name] = [
                RollingKVSpec(resource_key=array.name, nodes=array.nodes, config=RollingKVConfig(
                    num_layers=len(array.layers), num_heads=heads, head_dim=head_dim, pool_tokens=array.max_len,
                    dtype=dtype,
                )),
                *_op_specs(array, bound),
            ]
            resolved.resource_of.update(_resources_of(array, bound))
        return resolved

    def steps(
        self, handle: RollingHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        positions = {segment.request_id: handle.rolling_position(segment.request_id) for segment in segments}
        steps[handle.name] = RollingKVStep(segments=segments, positions=positions)
        if handle.attend_key is not None:
            reach = [row_layout(positions[s.request_id], s.span)[0].kept for s in segments]
            steps[handle.attend_key] = RaggedCrossAttentionStep(segments=(
                *(Segment(s.request_id, _QUERIES, s.span) for s in segments),
                *(Segment(s.request_id, _REACH, kept) for s, kept in zip(segments, reach, strict=True)),
            ), pairs=((_QUERIES, _REACH),))

    def layouts(
        self, array: Array, by_label: Mapping[str, Layout], keyed_spans: Mapping[str, int],
    ) -> "dict[str, LabelLayout]":
        """A paged array's layouts, whose row the store's spec reads each request's sizes from."""
        layouts = PagedStorage.layouts(self, array, by_label, keyed_spans)
        for label, layout in layouts.items():
            if len(layout.growth) != 1:
                raise RuntimeError(f"state_layout[{array.name!r}][{label!r}].growth is {list(layout.growth)}, and the "
                                   "rolling store's window holds one step, of one loop's growth")
        return layouts


class ValueStorage(Storage):
    """A rewritable array of one entry, in a recurrent state pool."""

    handle_class = ValueHandle
    kernel_settings = frozenset({"max_slots", "max_slots_of"})

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            resolved.specs[array.name], resolved.bound[array.name] = self._specs(array, declared)
            resolved.resource_of.update(_resources_of(array, resolved.bound[array.name]))
        return resolved

    def _specs(self, array: Array, arrays: Sequence[Array]) -> tuple[list[NodeResourceSpec], tuple[BoundOp, ...]]:
        bound = _bindings(self, array)
        ops = _op_specs(array, bound)
        # an update the model's kernels run on the blocks, which write its snapshots there too (`snapshot_rows`)
        by_caller = any(each.binding.writes_snapshots(each.declared) for each in bound)
        kv_cache, kv_peers = None, ()
        if by_caller or any(spec.writes_prefix_snapshots for spec in ops):
            # the snapshots its update kernels take are keyed by the pages of the one paged array on its nodes, or
            # where a drafter's array sits beside it, the one over the Value's own layers; they sit where the others'
            # pages end too, as a hit skips its tokens in each
            paged = [other for other in arrays if storage_of(other).holds_row_entries and other.nodes & array.nodes]
            holders = paged
            if len(paged) > 1:
                holders = [other for other in paged if other.layers == array.layers] or paged
            mamba_only = not by_caller and all(
                isinstance(spec, LinearAttnSpec) and spec.config.variant is LinearAttnVariant.MAMBA2
                for spec in ops if spec.writes_prefix_snapshots
            )
            if len(holders) == 1 and array.nodes <= holders[0].nodes:
                kv_cache = holders[0].name
                kv_peers = tuple(sorted(other.name for other in paged if other.name != kv_cache))
            elif not (mamba_only and not holders):
                raise _no_layout(array, f"its nodes must hold one append-only array, or one over its layers, the one "
                                        f"RecurrentStateConfig.kv_cache links to, and they hold "
                                        f"{[other.name for other in holders]}")
        layouts = _field_layouts(array, bound)
        blocks = {field: layouts[field].block(tensor) for field, tensor in array.entry.tensors.items()}
        for each in bound:
            blocks.update(each.binding.verify_blocks(array))
        pool = RecurrentStateSpec(
            resource_key=array.name, nodes=array.nodes,
            config=RecurrentStateConfig(
                num_layers=len(array.layers),
                blocks=blocks,
                kv_cache=kv_cache,
                kv_peers=kv_peers,
                caller_snapshots=by_caller,
                labels=tuple(sorted(array.labels)),
                prefill_rewrites=array.prefill_rewrites,
            ),
        )
        return [pool, *ops], bound

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        pre, post, rows = _forks(handle.array, declared)
        steps[handle.name] = RecurrentStep(segments=segments, pre_forks=pre, post_forks=post, fork_rids=rows)


class ValueWithHostStorage(ValueStorage):
    """A Value with host fields beside its tensor fields: the tensors in a recurrent state pool, which has no block
    for a host field, and the host fields where the engine holds them."""

    handle_class = ValueWithHostHandle

    def handle(
        self, array: Array, resources: Mapping[str, Any], setup: "StateSetup", resolved: Resolved,
    ) -> ArrayHandle:
        return ValueWithHostHandle(array, resources, resolved.bound[array.name], resolved, setup.host_fields)


class HostValueStorage(Storage):
    """A Value of host fields only, which the engine holds, so it has no spec, no step and no layout."""

    handle_class = HostValueHandle

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        return Resolved(
            {array.name: [] for array in arrays}, {array.name: _bindings(self, array) for array in arrays}, {}, {},
        )

    def handle(
        self, array: Array, resources: Mapping[str, Any], setup: "StateSetup", resolved: Resolved,
    ) -> ArrayHandle:
        return HostValueHandle(array, setup.host_fields)


class SizedValueStorage(Storage):
    """A Value whose fields take sizes each request sets, in a store that reserves each request's own bytes at
    admission and holds the tensors its steps write."""

    handle_class = SizedValueHandle
    kernel_settings = frozenset({"max_bytes"})

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            resolved.bound[array.name] = _bindings(self, array)
            resolved.specs[array.name] = [
                SizedValueSpec(resource_key=array.name, nodes=array.nodes, config=_sized_config(array)),
            ]
        return resolved

    def steps(
        self, handle: ArrayHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        steps[handle.name] = SizedValueStep(segments=segments)


class WithinStepStorage(Storage):
    """An array with ``max_len`` 0, whose adds last only the step, so it has no pool."""

    handle_class = WithinStepHandle

    def step_builder(self) -> StepBuilder:
        return WithinStepSteps()

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        """A ragged spec per read, which its binding builds: a `RaggedCrossAttentionSpec` for a read with ``queries``.
        Reads of one kind and mask, on one node set and with one config share the spec of the first of them, under its
        key, so each read is a plan on that resource rather than a resource of its own."""
        by_name = {array.name: array for array in declared}
        resolved = Resolved({}, {}, {}, {})
        shared: dict[tuple, NodeResourceSpec] = {}
        for array in arrays:
            bound, heads, head_dim, dtype = _within_step_read(array, setup)
            resolved.bound[array.name] = (bound,)
            key, read = bound.key, bound.declared
            queries = resolved.queries[key] = (OwnQueries if read.queries is None else CrossQueries)(
                query_array(array, read, by_name),
            )
            # refuses either side's second label at resolve, which validation and `build_specs` run before any handle
            queries.plan_label(array)
            config = RaggedAttentionConfig(
                num_qo_heads=read.op.q_heads, num_kv_heads=heads, head_dim=head_dim, dtype=dtype,
                sm_scale=read.op.scale,
            )
            spec = bound.binding.ragged_spec(queries, read, key, array.nodes, config)
            spec = shared.setdefault((type(spec), read.mask, array.nodes, astuple(config)), spec)
            resolved.resource_of[key] = spec.resource_key
            if bound.binding.plans and isinstance(spec, RaggedAttentionSpec):
                # the labels the node's sequence shard may split (`RaggedAttentionSpec.derive`)
                spec.labels = spec.labels | {_plan_label(array, array)}
            resolved.specs[array.name] = [spec] if bound.binding.plans and spec.resource_key == key else []
        return resolved


class QueriesOnlyStorage(Storage):
    """An array with ``max_len`` 0 and no reads, which only lays out the queries of a read that names it, so it has no
    spec."""

    handle_class = QueriesOnlyHandle

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        for array in arrays:
            if array.entry != Entry({}):
                raise ValueError(f"Array {array.name!r}: entry must be Entry({{}}), since an array with max_len 0 and "
                                 "no reads takes no add")
        return Resolved(
            {array.name: [] for array in arrays}, {array.name: _bindings(self, array) for array in arrays}, {}, {},
        )

    def handle(
        self, array: Array, resources: Mapping[str, Any], setup: "StateSetup", resolved: Resolved,
    ) -> ArrayHandle:
        return QueriesOnlyHandle(array, resources)


def _kept_at(kept: KeptWindow, length: int) -> SinkWindow:
    """What ``kept``, an unbounded array's base, keeps of a stream whose start holds ``length`` entries."""
    return SinkWindow(kept.sink + length * (kept.grows == "sink"), kept.window + length * (kept.grows == "window"))


class BoundedStorage(Storage):
    """An unbounded array with one `Window` or kept-window read, in a bounded KV that keeps each request's newest
    entries in a slot. Today's bounded pool holds one row per request and keeps a window as ``SinkWindow(0, size -
    1)``, and a kept window as its base grown by the length of the row's start."""

    handle_class = BoundedHandle
    kernel_settings = frozenset({"max_slots"})

    def resolve(self, arrays: Sequence[Array], declared: Sequence[Array], setup: "StateSetup") -> Resolved:
        resolved = Resolved({}, {}, {}, {})
        for array in arrays:
            heads, head_dim, dtype = _kv_entry(array, "BoundedKVConfig")
            if len(array.labels) != 1:
                raise _no_layout(array, f"an unbounded array takes one label, the bounded KV's one row per request, "
                                        f"and it has {sorted(array.labels)}")
            bound = resolved.bound[array.name] = _bindings(self, array, setup.by_read)
            key, read = next(iter(array.reads.items()))
            if isinstance(read.mask, Window):
                reach = read.mask.size - 1
                window = {"max_source_len": 0, "retention": SinkWindow(0, reach), "query_window": reach}
            else:
                lengths = array.start_lengths
                window = {"min_source_len": lengths[0], "max_source_len": lengths[-1],
                          "retention": functools.partial(_kept_at, array.kept_windows[key]),
                          "reverse_step_order": read.mask.last_first}
            resolved.specs[array.name] = [BoundedKVSpec(
                resource_key=array.name, nodes=array.nodes,
                config=BoundedKVConfig(
                    num_layers=len(array.layers), num_heads=heads, head_dim=head_dim, rows_per_request=1, dtype=dtype,
                    # IEEE on a float32 cache: for an entry in its nodes' dtype, the bounded KV's settled one
                    ieee=None if dtype is None else dtype == torch.float32, **window,
                ),
            )]
            resolved.resource_of.update(_resources_of(array, bound))
        return resolved

    def steps(
        self, handle: BoundedHandle, declared: ArrayStep, step: SubmoduleStep, segments, steps: dict[str, Any],
    ) -> None:
        positions = {}
        for segment in segments:
            rid = segment.request_id
            if handle.array.start_lengths is None:
                positions[rid] = StreamPosition(source_len=0, written=handle.written(rid))
            elif (start := handle._start_of(declared, rid)) is not None:
                positions[rid] = StreamPosition(
                    source_len=handle._start_lens[start], written=handle.written(rid), source=start,
                )
        steps[handle.name] = BoundedKVStep(segments=segments, positions=positions)

    def layouts(
        self, array: Array, by_label: Mapping[str, Layout], keyed_spans: Mapping[str, int],
    ) -> "dict[str, LabelLayout] | None":
        for label, layout in by_label.items():
            if layout.kept_windows:
                raise RuntimeError(f"state_layout[{array.name!r}][{label!r}].kept_windows: an unbounded array's kept "
                                   "window takes its sizes from Array.kept_windows and each row's start")
        return None


PAGED = PagedStorage()
PAGED_BY_WALK = PagedByWalkStorage()
PAGED_CROSS = PagedCrossStorage()
LATENT = LatentStorage()
HOLED = HoledStorage()
PAGED_KEYS = PagedKeyStorage()
RING = RingStorage()
ROLLING = RollingStorage()
VALUE = ValueStorage()
VALUE_WITH_HOST = ValueWithHostStorage()
HOST_VALUE = HostValueStorage()
SIZED_VALUE = SizedValueStorage()
WITHIN_STEP = WithinStepStorage()
QUERIES_ONLY = QueriesOnlyStorage()
BOUNDED = BoundedStorage()


def storage_of(array: Array) -> Storage:
    """The storage today's resources keep ``array`` in."""
    if is_value(array):
        if array.largest:
            return SIZED_VALUE
        if not array.entry.tensors:
            return HOST_VALUE
        return VALUE_WITH_HOST if array.entry.host else VALUE
    if array.rewritable:
        raise _no_layout(array, "a rewritable array has no spec unless it is a Value, of max_len 1")
    if array.max_len is None:
        masks = [read.mask for read in array.reads.values()]
        if len(masks) != 1 or not (
            isinstance(masks[0], Window) or isinstance(masks[0], Bidirectional) and masks[0].kept_window
        ):
            raise _no_layout(array, f"an unbounded array reads through one Window or kept-window read, whose window "
                                    f"the bounded KV keeps, and its reads have masks "
                                    f"{[type(mask).__name__ for mask in masks]}")
        return BOUNDED
    if array.max_len == 0:
        return WITHIN_STEP if array.reads else QUERIES_ONLY
    if array.reads and all(isinstance(read.mask, FrameWindow) for read in array.reads.values()):
        return RING
    if array.reads and all(isinstance(read.op, TopK | KPoolTopK) for read in array.reads.values()):
        return PAGED_KEYS
    if array.reads and all(isinstance(read.op, LatentAttend) for read in array.reads.values()):
        # A latent that verifies with no kpe keeps each verify block whole, its rejected entries marked as holes, and
        # no count reaches the host. One a read picks through `Selected` is rewound instead: DSA plans each row by its
        # position on the host, and the keys pool and pick positions, so the rejected entries go back before the next
        # step plans, at one host wait for the count each verify step.
        picked = any(isinstance(read.mask, Selected) for read in array.reads.values())
        return HOLED if array.verify_span > 1 and "kpe" not in array.entry.tensors and not picked else LATENT
    if keeps_one_window(array):
        return ROLLING
    if any(read.queries is not None for read in array.reads.values()):
        return PAGED_CROSS
    return PAGED_BY_WALK if reads_differ_by_walk(array) else PAGED


def paged_pools(declarations: Sequence[Array | Sampler | SeqShard]) -> frozenset[str]:
    """The keys of the KV pools ``declarations`` build, one per array kept in pages. Every write and read of these
    pools goes through the contract's calls."""
    return frozenset(
        declared.name for declared in declarations
        if isinstance(declared, Array) and isinstance(storage_of(declared), PagedStorage)
    )


def _keeps_window(mask: Mask) -> bool:
    return isinstance(mask, Bidirectional) and mask.kept_window


# `Attend` is an `AttentionSpec` on a paged array, a `CrossAttentionSpec` on one read with another array's queries, the
# bounded KV's own attention on an unbounded array and a `RaggedAttentionSpec` within a step, so a binding is per
# storage and op type. A read's mask can still swap the binding, through `OpBinding.for_mask`, by its type
# (`BlockCausal`) or a field (a kept window). The `SDPA` table below is the deployment's swap, and `EAGER_DENSE` the
# model's, through its kernel settings.
BINDINGS: dict[tuple[Storage, type[Op | Positions | Verify | None]], OpBinding] = {
    (PAGED, Attend): PagedAttend(),
    (PAGED, type(None)): PagedNoOp(),
    (PAGED, Positions): PositionsBinding(),
    (PAGED, Verify): Rewind(),
    (PAGED_BY_WALK, Attend): PagedAttend(),
    (PAGED_BY_WALK, Positions): PositionsBinding(),
    (PAGED_BY_WALK, Verify): Rewind(),
    (PAGED_CROSS, Attend): PagedCrossAttend(),
    (PAGED_CROSS, Positions): PositionsBinding(),
    (LATENT, LatentAttend): PagedLatentAttend(),
    (LATENT, Positions): PositionsBinding(),
    (LATENT, Verify): Rewind(),
    (HOLED, LatentAttend): HoledLatentAttend(),
    (HOLED, Verify): Holes(),
    (PAGED_KEYS, TopK): DsaTopK(),
    (PAGED_KEYS, KPoolTopK): DsaKPoolTopK(),
    (PAGED_KEYS, Verify): RideRewind(),
    (RING, Attend): FlexAttend(),
    (RING, Positions): CounterPositions(),
    (ROLLING, Attend): RollingAttend(),
    (ROLLING, type(None)): RollingReach(),
    (WITHIN_STEP, Attend): RaggedAttend(),
    (BOUNDED, Attend): BoundedAttend(),
    (BOUNDED, Positions): CounterPositions(),
    (VALUE, GatedDeltaNet): GDN(),
    (VALUE, Mamba2): SSD(),
    (VALUE, CausalConv): ConvOnLinearAttn(),
    (VALUE, KimiDelta): KDA(),
    (VALUE, ShortConv): ShortConvOnValue(),
    (VALUE, Verify): UpdateSettle(),
}


def rewinds(array: Array) -> bool:
    """Whether ``array``'s verify steps move its streams back by what each row didn't keep (`Rewind`), which its pool
    publishes at the length the step wrote until the next admit."""
    return array.verify_span > 1 and isinstance(BINDINGS.get((storage_of(array), Verify)), Rewind)


# What `backend: sdpa` binds in place of the default, for each storage and op type SDPA can run.
SDPA: dict[tuple[Storage, type[Op]], OpBinding] = {(WITHIN_STEP, Attend): SdpaAttend()}
# What `eager_backend: dense` binds in place of each default, by the default's type: the paged kernel on leased steps,
# the dense one on the rest.
EAGER_DENSE: dict[type[OpBinding], OpBinding] = {
    PagedAttend: EagerDenseAttend(), PageWindowAttend: PageWindowEagerDense(),
}


class Walks(NamedTuple):
    """The model's walks, where a storage needs them: the nodes each walk runs, from which a pool on several nodes takes
    its leader."""

    nodes: Mapping[str, frozenset[str]] = EMPTY


@dataclass(frozen=True)
class StateSetup:
    """What a deployment sets up for the declared state: the binding it or the model's kernel settings pick for each
    read that doesn't take the default, the store of the Values' host fields, and the walks its nodes run."""

    by_read: Mapping[str, OpBinding] = EMPTY
    host_fields: HostFields = dataclasses.field(default_factory=HostFields)
    walks: Walks = Walks()


def _default_binding(storage: Storage, read: Read) -> OpBinding | None:
    """The binding `BINDINGS` gives ``read`` on ``storage``, as its mask swaps it, or None for a pair with no entry."""
    binding = BINDINGS.get((storage, type(read.op)))
    return None if binding is None else binding.for_mask(read.mask)


def _bindings(
    storage: Storage, array: Array, chosen: Mapping[str, OpBinding] = EMPTY,
) -> tuple[BoundOp, ...]:
    """``array``'s reads, then its updates, then its positions and its verify steps, each with the binding that runs it
    on ``storage``: ``chosen``'s for a read it names, and `BINDINGS`' for the rest. Each binding checks its op.
    Refuses a pair `BINDINGS` has no entry for, and a second update of one type."""
    bound = []
    for key, read in array.reads.items():
        binding = _default_binding(storage, read)
        if binding is None:
            raise _no_binding(storage, array, f"reads[{key!r}].op", update=False)
        bound.append(BoundOp(key, read, chosen.get(key, binding)))
    unbound = sorted(key for key, op in array.updates.items() if (storage, type(op)) not in BINDINGS)
    if unbound:
        raise _no_binding(storage, array, f"updates {unbound}", update=True)
    by_type: dict[type[Op], str] = {}
    for key, op in array.updates.items():
        other = by_type.setdefault(type(op), key)
        if other != key:
            raise _no_layout(array, f"updates[{other!r}] and updates[{key!r}] are both {type(op).__name__}, and an "
                                    "update call finds its op by type")
        bound.append(BoundOp(key, op, BINDINGS[storage, type(op)]))
    if array.positions is not None:
        binding = BINDINGS.get((storage, Positions))
        if binding is None:
            raise _no_layout(array, f"positions, which today's resources don't keep on {type(storage).__name__}")
        bound.append(BoundOp(position_key(array), array.positions, binding))
    if array.verify_span > 1:
        binding = BINDINGS.get((storage, Verify))
        if binding is None:
            raise _no_layout(array, f"verify_span {array.verify_span}, which today's resources settle on no "
                                    f"{type(storage).__name__}")
        bound.append(BoundOp(array.name, Verify(array.verify_span), binding))
    for each in bound:
        declared = each.declared
        if isinstance(declared, Read) and isinstance(declared.op, Attend) and declared.op.read_args \
                and not each.binding.takes_read_args:
            raise _no_layout(array, f"reads[{each.key!r}] declares {sorted(declared.op.read_args)}, which only a "
                                    f"paged read through Causal or Window runs, not {type(each.binding).__name__}")
        each.binding.check(array, each.key, each.declared)
    return tuple(bound)


def _settling_update(array: Array) -> BoundOp:
    """The update that settles the verify steps of ``array``, a Value: of its updates, the one whose binding settles
    them (`OpBinding.settles`)."""
    storage = storage_of(array)
    settling = [
        BoundOp(key, op, BINDINGS[(storage, type(op))]) for key, op in array.updates.items()
        if BINDINGS[(storage, type(op))].settles(array)
    ]
    if len(settling) != 1:
        raise _no_layout(array, f"a Value verifies through one update that settles it, and the array has "
                                f"{[each.key for each in settling]}")
    return settling[0]


def _no_binding(storage: Storage, array: Array, where: str, *, update: bool) -> ValueError:
    """The refusal of ``where``, a read's op or an update ``storage`` has no binding for, naming the ops of that kind it
    binds: a read's op changes no field, and an update writes one."""
    kinds = sorted(
        kind.__name__ for held, kind in BINDINGS
        if held is storage and issubclass(kind, Op) and bool(kind.writes) == update
    )
    side = "update" if update else "read"
    if not kinds:
        return _no_layout(array, f"{where}: today's resources run no {side} on this array")
    return _no_layout(array, f"{where} must be {' or '.join(kinds)}, the {side}s today's resources run on this array")


def _resources_of(array: Array, bound: Sequence[BoundOp]) -> dict[str, str]:
    return {each.key: each.binding.resource(array, each.key) for each in bound}


def _op_specs(array: Array, bound: Sequence[BoundOp]) -> list[NodeResourceSpec]:
    return [spec for each in bound for spec in each.binding.specs(array, each.key, each.declared)]


def _field_layouts(array: Array, bound: Sequence[BoundOp]) -> dict[str, OpBinding]:
    """Each of ``array``'s fields with the binding that lays it out in the pool: the update's that writes it, or the
    base binding's layout as declared."""
    written = {
        field: each.binding.layout(field) for each in bound if isinstance(each.declared, Op)
        for field in each.declared.writes
    }
    return {field: written.get(field, OpBinding()) for field in array.entry.tensors}
