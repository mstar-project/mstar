"""What layers and submodules hold for declared state: a handle per array, sampler or sequence shard, over today's
resources.

A call that touches an array or a sampler runs behind a graph break, so it is plain Python in eager steps and at
capture, it never runs on a replay, and its checks live in it. A shard's `scatter` and `gather` deliberately don't break
the graph: a compiled frame of a walk the shard never splits traces them straight through.
"""

from abc import abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, overload

import torch

from mstar.engine.resources.recurrent.short_conv import ShortConvAddress, store_tail
from mstar.engine.resources.sampler.utils import FUSED_DRAW_MAX_VOCAB, FusedDrawArgs
from mstar.engine.resources.sampler.verify import DraftArgs
from mstar.engine.resources.step import PIECEWISE_WALK, Segment, StepHandle
from mstar.engine.state.contract import (
    EMPTY,
    Array,
    ArrayStep,
    CausalConv,
    GatedDeltaNet,
    KimiDelta,
    KimiDeltaWeights,
    Mamba2,
    Op,
    Reached,
    Sampler,
    SeqShard,
    ShortConv,
    read_layers,
)
from mstar.engine.verify_cut import SpecCounts

if TYPE_CHECKING:
    from mstar.engine.state.state_op import StateOp


def segments_of(declared: ArrayStep, step) -> Sequence[Segment]:
    """The segments ``declared`` lays out in ``step``: its own, or the step's where it lists None."""
    return step.segments if declared.segments is None else declared.segments


def pool_layers(array: Array) -> dict[int, int]:
    """Each of ``array``'s layers to its index in the array's pool, which holds only those layers, in order."""
    return {layer: i for i, layer in enumerate(sorted(array.layers))}


# what an array handle holds of the open step's calls: every field `begin_step` sets or clears
STEP_CALLS = (
    "_step", "_region_rows", "_segments", "label", "_keep", "_capturing", "_held", "_held_layer", "_kept", "_scratch",
    "_read", "_read_unwritten", "_updated",
)


class VerifyRun:
    """What runs an array's verify steps, which the handle opens and closes with each step. This base is the run of an
    array whose storage binds no verify entry, and it refuses a verify step and `settle`."""

    holds_corrections: bool = False

    def __init__(self, handle: "ArrayHandle"):
        self.handle = handle

    def set_lag(self, lag: int) -> None:
        """Let each step's correction fall due ``lag`` commits after its own (no-op where no corrections are held)."""

    def apply_held(self) -> frozenset:
        """Apply every correction this run's resources hold, returning the affected request ids."""
        return frozenset()

    def begin(self, declared: ArrayStep, segments: Sequence[Segment], ctx) -> None:
        """Refuse what ``declared`` asks of a verify step that this run can't settle, replays aside."""
        if declared.verify:
            raise self.handle._refusal("a verify step, and the array declares no verify span")

    def settle(self, kept: torch.Tensor) -> None:
        raise self.handle._refusal("settle, and the array declares no verify span")

    def _check_counts(self, kept: torch.Tensor) -> None:
        """Refuse ``kept`` other than one int count per row of the step, padding rows included: a settle would
        broadcast one count to every row, or truncate fractional ones. Its values reach the host only on a pool that
        rewinds (`_Counts.delta` checks them)."""
        rows = len(self.handle._segments)
        if tuple(kept.shape) != (rows,) or kept.dtype not in (torch.int32, torch.int64):
            raise self.handle._refusal(f"settle with {kept.dtype} counts of shape {tuple(kept.shape)}, and a verify "
                                       f"step of {rows} rows takes one int count per row, padding rows included")

    def check_read(self) -> None:
        """Refuse a read of the whole entry, where part of it lives elsewhere between verify steps."""

    def check_update(self) -> None:
        """Refuse an update after this step's settle."""

    def end(self, ctx) -> None:
        """Refuse a verify step whose calls didn't settle it, in an eager step or at capture."""

    def commit(self, ctx) -> None:
        """Hand the resources what a verify step kept, before they commit it."""


class ArrayHandle(StepHandle):
    """The calls on one declared array. Each kind of storage has a handle that implements the calls it runs, and
    this class refuses the rest as having no layout yet.

    ``layer`` is always the model's layer id as declared: the int, or a 0-d int64 CPU tensor holding it. A compiled
    caller passes the tensor, so that its frame doesn't guard on the layer and one frame serves every layer. Each row's
    label comes from the step's segments. A handle holds each layer's state views, built once at bind, and the
    resources hold the step's plan.
    """

    # whether a step that lists the array has anything to do for it
    needs_step = True
    # each read's runner, and the ops bound with their keys, where the storage binds them
    reads: Mapping[str, Any] = EMPTY
    _bindings: tuple = ()
    # the position resource and the dtype its `Rope` rotates in, where the array declares positions
    positions: Any = None
    rope_dtype: torch.dtype | None = None
    # the cause `write` is refused with on an append-only array's handle; None leaves it "no layout yet"
    _write_refused: str | None = None
    # whether a step may set `eager_add`: this storage can run the array's calls outside the captured graph
    takes_eager_add = False
    # what a region run eagerly inside the open step sets aside while its own calls answer to its step
    # (`begin_region`); None where they count as the open step's
    _step_calls: tuple[str, ...] | None = None

    def __init__(self, array: Array, resources: Mapping[str, Any]):
        self.array = array
        # the state ops whose fused kernel can write this array's pages (`bind_state_ops`)
        self.fused_ops: frozenset[str] = frozenset()
        self.name = array.name
        self.label = "main"

        self._pool_layer = pool_layers(array)
        # replaced by the run of the array's verify entry, where its storage binds one
        self.verify = VerifyRun(self)
        # each layer a scratch-only read reads, with its key; analysis keeps a layer's reads scratch-only on every
        # walk or on none
        self._scratch_reads = {
            layer: key for key, read in array.reads.items() if read.scratch_only for layer in read_layers(array, read)
        }

        # This step's segments, and its calls, checked in eager steps and at capture.
        # `_held` is the k and v an add left for `_held_layer`'s read, on a kernel that takes them there.
        # `_kept` holds the layers whose kept add has run, `_scratch` those with a scratch add, `_read` those read,
        # `_read_unwritten` those read before any add of theirs, and `_updated` the update calls run.
        # `_region_rows` holds the rows a region's replay gave entries inside `_step`, the open step.
        self._step = None
        self._region_rows: set[tuple[int, str]] = set()
        self._segments: Sequence[Segment] = ()
        self._open = False
        self._keep = True
        self._capturing = False
        self._held: tuple[torch.Tensor, torch.Tensor] | None = None
        self._held_layer: int | None = None
        self._kept: set[int] = set()
        self._scratch: set[int] = set()
        self._read: set[int] = set()
        self._read_unwritten: set[int] = set()
        self._updated: set[tuple[str, int]] = set()
        self._outer: dict[str, Any] | None = None

    def _refusal(self, cause: str) -> ValueError:
        return ValueError(f"Array {self.name!r}: {cause}")

    def _no_layout(self, missing: str) -> ValueError:
        return self._refusal(f"no layout yet: {missing}")

    def _unsupported(self, call: str) -> ValueError:
        return self._no_layout(f"{call} on a {type(self).__name__}")

    def _layer_id(self, layer: int | torch.Tensor) -> int:
        if not isinstance(layer, torch.Tensor):
            return layer
        # A buffer would move to the GPU, and `int()` would then sync at capture.
        if layer.ndim or layer.dtype != torch.int64 or layer.device.type != "cpu":
            raise self._refusal(f"a layer tensor must be 0-d int64 on the CPU, and this one is {layer.dtype} of shape "
                                f"{tuple(layer.shape)} on {layer.device}")
        return int(layer)

    def begin_step(self, step) -> None:
        if self._open:
            raise self._refusal("a step began while another is open")
        self._open = True
        self._step = step
        self._region_rows.clear()
        declared: ArrayStep = step.state[self.name]
        self._segments = segments_of(declared, step) or ()
        if self._segments:
            self.label = self._segments[0].label
        # on a replay too, whose `eager_add` calls still run
        self._keep = declared.keep
        self._capturing = step.ctx.capture
        for calls in (self._kept, self._scratch, self._read, self._read_unwritten, self._updated):
            calls.clear()
        # before the replay's return, since a captured step's writes reach this on a replay
        if declared.host:
            self._check_host_writes(declared, step.ctx)
        self.verify.begin(declared, self._segments, step.ctx)
        if declared.eager_add and step.ctx.resident is not None:
            # a replay skips the step's checks, and the capture's declaration may not have set it
            raise self._refusal("a resident step sets eager_add, and its calls outside the graph would address the "
                                "host's last plan, another step's")
        if step.ctx.replays:
            return
        self._check_step(declared, self._segments, step.ctx)

    def check_step(self, step) -> None:
        declared = step.state[self.name]
        if step.ctx.replays:
            # a replay's calls ran in its graph, unseen here, but an eager_add step's ran here
            if self._keep and declared.eager_add:
                self._check_covered(declared, step.ctx)
            return
        self.verify.end(step.ctx)
        if not self._keep:
            return
        only_scratch = self._scratch - self._kept
        if only_scratch:
            raise self._refusal(f"layers {sorted(only_scratch)} end on a scratch add in a step that keeps its adds, "
                                "and the step's commit would keep that add")
        if self._kept and self._kept != self.array.layers:
            raise self._refusal(f"layers {sorted(self.array.layers - self._kept)} have no add in a step that keeps "
                                "adds on others, and every layer stays the same length")
        if self._unwritten():
            raise self._refusal(f"the step ends with layer {self._held_layer}'s add unread, on a kernel that takes k "
                                "and v at the read, so nothing keeps it")
        # a capture runs the forward alone, and an eager_add step's calls run outside it
        if declared.eager_add and step.ctx.capture:
            return
        self._check_covered(declared, step.ctx)

    def _check_covered(self, declared: ArrayStep, ctx) -> None:
        if not self._calls_cover(declared, ctx):
            rows = [
                segment.request_id for segment in self._segments if segment.span
                and (segment.request_id, segment.label) not in declared.placeholders
                and (segment.request_id, segment.label) not in self._region_rows
            ]
            if rows:
                raise self._uncovered(rows)

    def _calls_cover(self, declared: ArrayStep, ctx) -> bool:
        """Whether the step's own calls gave each row it lists at span 1 or more its entries: here, a kept add ran."""
        return bool(self._kept)

    def _uncovered(self, rows: list[int]) -> ValueError:
        """The refusal of a kept step whose ``rows`` at span 1 or more got entries from neither its calls nor a
        region."""
        return self._refusal(f"a step that keeps lists rows {rows} at span above 0, which neither its adds nor a "
                             "region's step added to; list those rows at span 0")

    def commit_step(self, step) -> None:
        """Record the rows of a region's step, whose replay gave them entries inside the open step. The resources hold
        what a step keeps of the array."""
        if step.ctx.replays and step is not self._step:
            self._region_rows.update(
                (segment.request_id, segment.label)
                for segment in segments_of(step.state[self.name], step) if segment.span
            )
        self.verify.commit(step.ctx)

    def end_step(self, step) -> None:
        self._open = False
        self._step = None
        self._held = self._held_layer = None

    def begin_region(self, step) -> None:
        if self._step_calls is None or not self._open:
            return
        self._outer = {
            name: value.copy() if isinstance(value, set | dict) else value
            for name in self._step_calls for value in (getattr(self, name),)
        }
        # as `end_step` leaves them, so an add the open step holds for its read isn't the region's
        self._open = False
        self._held = self._held_layer = None
        self.begin_step(step)

    def end_region(self, step, ran: bool) -> None:
        """Back to the open step, which counts the rows the region listed at span 1 or more as given entries, as it
        counts a replay's."""
        if self._outer is None:
            return
        try:
            if ran:
                self.check_step(step)
            rows = {(segment.request_id, segment.label) for segment in self._segments if segment.span}
        finally:
            self.end_step(step)
            for name, value in self._outer.items():
                setattr(self, name, value)
            self._outer, self._open = None, True
        self._region_rows |= rows

    def _check_host_writes(self, declared: ArrayStep, ctx) -> None:
        raise self._refusal("a host write, and the array declares no host fields")

    def _check_step(self, declared: ArrayStep, segments, ctx) -> None:
        declared_labels = self.array.labels
        labels = {segment.label for segment in segments}
        if labels - declared_labels:
            raise self._refusal(f"a step touches labels {sorted(labels - declared_labels)}, and the array declares "
                                f"{sorted(declared_labels)}")
        if len(labels) > 1:
            self._check_labels(labels, segments)
        forked = {label for fork in declared.forks for label in (fork.src, fork.dst)}
        if forked - declared_labels:
            raise self._refusal(f"a fork names labels {sorted(forked - declared_labels)}, and the array declares "
                                f"{sorted(declared_labels)}")
        if declared.advance is not None or declared.position_ids is not None:
            _positions(self, "a step sets advance or position_ids, and the array declares no positions")
        if declared.eager_add and not self.takes_eager_add:
            raise self._refusal("a step sets eager_add, and this array's calls run only in the forward")
        if declared.eager_add and ctx.graph_walk == PIECEWISE_WALK:
            # its replay counts its rows as given entries (`commit_step`), so nothing would check those calls ran
            raise self._refusal("a region's step sets eager_add, and a region's calls run in its graph")
        if declared.starts and self.array.start_lengths is None:
            raise self._refusal("a step names starts, and the array declares no start_lengths")
        self._check_storage(declared, segments, ctx)

    def _check_labels(self, labels: set[str], segments) -> None:
        """Refuse a step over several ``labels`` unless this storage plans them as one."""
        raise self._no_layout(f"a step touches labels {sorted(labels)}, and a plan holds one per call")

    @abstractmethod
    def _check_storage(self, declared: ArrayStep, segments, ctx) -> None:
        """Refuse what ``declared`` asks of this array's storage that it can't do."""
        if declared.placeholders:
            raise self._refusal("a step sets placeholders, and the array has no paged entries to hold a place in")

    def _check_open(self, call: str) -> None:
        if not self._open:
            raise self._refusal(f"{call} in a step that doesn't list the array")

    def _record_add(self, layer: int, keep: bool | None) -> None:
        self._check_open("add")
        if layer not in self.array.layers:
            raise self._refusal(f"add on layer {layer}, which the array doesn't declare")
        kept = self._keep and keep is not False
        if kept and layer in self._read_unwritten:
            raise self._refusal(f"a kept add on layer {layer} after a read that no add of the layer came before, which "
                                "read the step's entries before they were written")
        if layer in self._kept:
            raise self._refusal(f"an add on layer {layer} after its kept add")
        if keep and not self._keep:
            raise self._refusal(f"keep=True on layer {layer} in a step with keep=False, whose commit keeps no add")
        (self._kept if kept else self._scratch).add(layer)

    def _record_read(self, layer: int) -> None:
        self._check_open("read")
        if layer not in self.array.layers:
            raise self._refusal(f"read on layer {layer}, which the array doesn't declare")
        if self._held_layer not in (None, layer):
            raise self._refusal(f"a read on layer {layer} would take the add of layer {self._held_layer}")
        # a kept add is the layer's last, so a layer in `_scratch` and not in `_kept` last added scratch
        if layer in self._scratch_reads and (layer in self._kept or layer not in self._scratch):
            raise self._refusal(f"a read on layer {layer} through reads[{self._scratch_reads[layer]!r}], which "
                                "declares scratch_only, and the layer's latest add in the step isn't scratch "
                                "(add(..., keep=False)), so it would see entries the step keeps")
        if layer not in self._scratch and layer not in self._kept:
            self._read_unwritten.add(layer)
        self._read.add(layer)

    def _record_update(self, field: str, layer: int) -> None:
        # not `_check_open`, whose message would be formatted on every update of every layer
        if not self._open:
            raise self._refusal(f"the update of {field} in a step that doesn't list the array")
        if (field, layer) in self._updated:
            raise self._refusal(f"a second update of {field} on layer {layer} in one step")
        self._updated.add((field, layer))

    def _check_nothing_held(self, layer: int) -> None:
        """Refuse an add on ``layer`` while another layer's add waits for its read, which would then never be stored."""
        if self._held_layer != layer and self._unwritten():
            raise self._refusal(f"an add on layer {layer} while layer {self._held_layer}'s add waits for its read, on "
                                "a kernel that takes k and v at the read")

    def _unwritten(self) -> bool:
        """Whether nothing keeps the held add: here, any add still held, which only its read stores."""
        return self._held is not None

    def _take_hold(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        held = self._held
        if held is None:
            raise self._refusal(f"a read on layer {layer} with no add before it")
        self._held = self._held_layer = None
        return held

    def add(self, layer: int | torch.Tensor, *, keep: bool | None = None, **fields: torch.Tensor) -> None:
        """Append each row's span at its next log positions. A kept add happens once per layer per step, as the
        layer's last add, and follows a read of the layer only where an add came before that read, as a world model's
        scratch passes do. ``keep`` False is scratch: it can repeat, and lasts until the next add or the end of the
        step. None takes the step's ``keep``. The resources keep or drop a step's adds as a whole, so a step that keeps
        needs each layer to end on a kept add, or each row it lists at span 1 or more to get its adds from a region
        whose own step lists it, and a step with ``keep`` False refuses ``keep=True``."""
        raise self._unsupported("add")

    @overload
    def read(self, layer: int | torch.Tensor, q: torch.Tensor, **mask_args: Any) -> torch.Tensor: ...

    @overload
    def read(self, layer: int | torch.Tensor, q: None = None, **mask_args: Any) -> Reached: ...

    def read(
        self, layer: int | torch.Tensor, q: torch.Tensor | None = None, **mask_args: Any,
    ) -> torch.Tensor | Reached:
        """Attend ``q`` through the read declared for ``layer``: kept entries from earlier steps, plus this layer's
        latest add, at the positions its mask reaches. A read that declares no op takes no ``q`` and returns the
        entries it reaches."""
        raise self._unsupported("read")

    def _add_read(
        self, layer: int | torch.Tensor, q: torch.Tensor | None, *, keep: bool | None, **keywords: Any,
    ) -> torch.Tensor | Reached:
        self._check_add_read("add_read")
        fields = self.array.entry.tensors
        self.add(layer, keep=keep, **{name: keywords.pop(name) for name in fields if name in keywords})
        return self.read(layer, q, **keywords)

    def _check_add_read(self, call: str) -> None:
        """Raise unless this storage's add and read can share one graph break. ``call`` names the caller in the
        refusal."""
        raise self._unsupported(call)

    def write(self, layer: int | torch.Tensor, *, at: torch.Tensor | None = None, **fields: torch.Tensor) -> None:
        """Overwrite entries in place, on a rewritable array. ``at`` gives each token's log position, and is omitted
        for a Value. A kept step gives each row it lists at span 1 or more every field no update op writes, by its own
        write or by a region whose own step lists the row."""
        if self._write_refused is not None:
            raise self._refusal(self._write_refused)
        raise self._unsupported("write")

    def clear(self, layer: int | torch.Tensor, *fields: str) -> None:
        """Drop ``fields`` for the step's row and give their bytes back, on a sized Value. A cleared field stays unset
        for the rest of the request."""
        raise self._unsupported("clear")

    def set_start(self, start: Mapping[str, torch.Tensor]) -> None:
        """What a row of this Value reads while it has nothing written, has span 0 or pads a step: ``start``'s tensor
        for each field it names, of one entry's shape on this rank, and zeros for the rest. A resident step reads each
        row's slot and not the start, so the node of a Value with a start stays host-planned
        (`NodeSubmodule.resident_walks`). The tensors are made at load and never written, since a captured read keeps
        their address."""
        raise self._unsupported("set_start")

    def set_starts(self, starts: Sequence[Mapping[str, torch.Tensor]]) -> None:
        """The starts an unbounded array's rows may begin from, each giving every entry field its entries, (layers, n,
        *shape) with n one of ``start_lengths``. Called once at bind; a step names each row's by its index in
        ``starts`` (`ArrayStep.starts`)."""
        raise self._unsupported("set_starts")

    def block(self, field: str, layer: int) -> torch.Tensor:
        """``layer``'s view of the entry field ``field``, for an update's op."""
        raise self._unsupported("block")

    def at_last_token(self, x: torch.Tensor, *, label: str | None = None) -> torch.Tensor:
        raise self._unsupported("at_last_token")

    def takes_fused(self, op: "StateOp") -> bool:
        """Whether ``op``'s fused kernel writes this array itself, in place of its reference running the calls."""
        return False

    def fused_target(self, layer: int, keep: bool | None) -> Any:
        """Record ``layer``'s add, which a fused op makes with ``keep`` as `add` takes it, and give where its kernel
        writes the step's entries."""
        raise self._unsupported("fused_target")

    def _pages(self) -> torch.Tensor:
        """The whole pool a fused op writes into, which the debug check and `conformance_problems` copy."""
        raise self._unsupported("_pages")

    def _slots(self, layer: int) -> tuple:
        """An index of this step's slots on ``layer`` into any tensor shaped as `_pages`."""
        raise self._unsupported("_slots")

    def _check_capture(self, walks: Collection[str]) -> None:
        """Raise if a capture replayed on ``walks`` would plan this array's reads differently on some of them."""

    def _step_ops(self, walk: str | None) -> Iterable[tuple[str, Any]]:
        """The bound ops whose steps a step on ``walk`` builds, each with the resource key its step goes under."""
        return ((bound.key, bound) for bound in self._bindings)

    def _kernel_setting(self, read: str, field: str) -> Any:
        if read not in self.reads:
            raise self._unsupported(f"kernel_setting of {read!r}")
        (binding,) = (bound.binding for bound in self._bindings if bound.key == read)
        if not binding.kernel_settings:
            raise self._refusal(f"no {field} for read {read!r}, whose binding {type(binding).__name__} takes no "
                                "kernel settings")
        if field not in binding.read_back:
            raise self._refusal(f"no {field} for read {read!r}, whose binding {type(binding).__name__} reports back "
                                f"{sorted(binding.read_back) or 'none'}")
        return getattr(self.reads[read], field)

    def _update(self, kind: type[Op], layer: int) -> tuple[Any, tuple[torch.Tensor, ...]]:
        """Record the update of type ``kind`` on each of ``layer``'s fields that ``kind`` writes, and return the
        resource that runs it and the fields' views, in the order of ``kind.writes``."""
        raise self._unsupported(f"an update of type {kind.__name__}")

    def _short_conv_address(
        self, pos: torch.Tensor, *, span: int | None = None, last: torch.Tensor | None = None,
    ) -> ShortConvAddress:
        raise self._unsupported("short_conv_address")

    def _read_rows(self, read: str) -> tuple[torch.Tensor, torch.Tensor]:
        raise self._unsupported("read_rows")

    def _openable(self) -> int:
        raise self._unsupported("openable")

    def _host(self, request: int, label: str, layer: int) -> Mapping[str, object]:
        raise self._unsupported("host")

    def _selects(self) -> bool:
        raise self._unsupported("selects")


class SamplerHandle(StepHandle):
    """The calls on one declared sampler. Its rows are the step's, padding included. ``spec``: a verifying sampler's
    acceptance counts, which whoever cuts its verify rows counts them into (`SpecCounts`)."""

    def __init__(self, sampler: Sampler, resource: Any):
        self.sampler = sampler
        self.name = sampler.name
        self.resource = resource
        self.spec = SpecCounts(", ".join(sorted(sampler.nodes)), sampler.verify) if sampler.verify else None
        self.rows = ()
        self._open = False
        self._drawn = 0
        self._fused = False
        self._drafted = False  # the open step's drafts were drawn with `draft_args`
        self._step = None  # the open step, whose arrays a `verify` settles

    def _refusal(self, cause: str) -> ValueError:
        return ValueError(f"Sampler {self.name!r}: {cause}")

    def begin_step(self, step) -> None:
        if self._open:
            raise self._refusal("a step began while another is open")
        self._open = True
        self.rows = step.ctx.padded_request_ids
        self._drawn = 0
        self._fused = False
        self._drafted = False
        self._step = step

    def check_step(self, step) -> None:
        # a step that keeps no row's sample may skip the kernel: an eager prefill short of its last chunk
        if step.ctx.replays or (not self._drawn and step.state[self.name].kept_rows == frozenset()):
            return
        if self._drawn != self.sampler.draws:
            counted = (f"counted {self._drawn} draws by sample and drew" if self._fused
                       else f"sampled {self._drawn} times")
            raise self._refusal(f"a step listing it {counted}, and draws is {self.sampler.draws}")

    def commit_step(self, step) -> None:
        """Nothing: the resource holds a sampler's state."""

    def end_step(self, step) -> None:
        self._open = False
        self._fused = False
        self._drafted = False
        self._step = None


class ShardHandle(StepHandle):
    """A node's calls on its declared `SeqShard`. Its step is the node's segments, so the engine opens it on every
    step of the node, with no entry in ``state``. It takes the label it brackets from the step's segments, as the
    array handles do: the one of its labels they open, or the step's combined label over several. The walk comes from
    the step, so a compiled frame of a walk the shard never splits traces the
    bracket straight through. Closed, it holds neither, and the bracket is the resource's outside a step: the
    identity."""

    def __init__(self, shard: SeqShard, resource: Any):
        self.shard = shard
        self.name = shard.name
        self.resource = resource
        self.label: str | None = None
        self.walk: str | None = None

    @property
    def ranks(self) -> int:
        """The sequence-parallel ranks the node's tokens split over: what a layout that must tile evenly rounds to."""
        return self.resource.group.world_size

    @property
    def needs_step(self) -> bool:
        """Whether a step must plan the shard: where it can split. Elsewhere its plan is copied, and a step nothing
        else needs skips it, the bracket then the identity."""
        return self.resource.can_split

    def begin_step(self, step) -> None:
        opened = list(dict.fromkeys(s.label for s in step.segments or () if s.label in self.shard.labels))
        self.label = opened[0] if opened else None
        if len(opened) > 1:
            combined = step.combined_labels.items()
            self.label = next((name for labels, name in combined if set(opened) <= set(labels)), None)
            if self.label is None:
                raise ValueError(f"SeqShard {self.name!r}: no layout yet: a step opens its labels {opened} in plans of "
                                 "their own, and the shard brackets one plan a step")
        self.walk = step.ctx.graph_walk

    def check_step(self, step) -> None:
        return

    def commit_step(self, step) -> None:
        """Nothing: a shard holds no state across steps."""

    def end_step(self, step) -> None:
        self.label = self.walk = None


@overload
def add_read(
    h: ArrayHandle, layer: int | torch.Tensor, q: torch.Tensor, *, keep: bool | None = None, **keywords: Any,
) -> torch.Tensor: ...


@overload
def add_read(
    h: ArrayHandle, layer: int | torch.Tensor, q: None = None, *, keep: bool | None = None, **keywords: Any,
) -> Reached: ...


@torch.compiler.disable
def add_read(
    h: ArrayHandle, layer: int | torch.Tensor, q: torch.Tensor | None = None, *, keep: bool | None = None,
    **keywords: Any,
) -> torch.Tensor | Reached:
    """`add` then `read` on ``layer`` behind one graph break, for a layer with nothing traced between them, so it
    compiles no frame for the gap. A keyword that names an entry field goes to `add`, and any other to `read`. As
    `read`, a read with no op takes no ``q`` and returns the entries it reaches."""
    return h._add_read(layer, q, keep=keep, **keywords)


@torch.compiler.disable
def causal_conv(
    h: ArrayHandle, layer: int | torch.Tensor, x: torch.Tensor, *, weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """The declared `CausalConv` over ``x``, which reads and writes ``layer``'s ``conv`` field in place."""
    run, (conv,) = h._update(CausalConv, h._layer_id(layer))
    return run.run_conv(x, conv_layer=conv, weight=weight, bias=bias, label=h.label)


@torch.compiler.disable
def gated_delta_net(
    h: ArrayHandle, layer: int | torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor,
    b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
) -> torch.Tensor:
    """The declared `GatedDeltaNet`, which reads and writes ``layer``'s ``state`` field in place."""
    run, (state,) = h._update(GatedDeltaNet, h._layer_id(layer))
    return run.run(q, k, v, a, b, state_layer=state, a_log=a_log, dt_bias=dt_bias, label=h.label)


@torch.compiler.disable
def kimi_delta(
    h: ArrayHandle, layer: int | torch.Tensor, qkv: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    weights: KimiDeltaWeights, *, gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """The declared `KimiDelta`, which reads and writes ``layer``'s ``conv`` and ``state`` in place. ``qkv`` is (tokens,
    3 * heads * head_dim) before the conv, ``g`` (tokens, head_dim) the forget gate's low-rank factor, ``beta`` (tokens,
    heads) before its sigmoid, and ``gate`` (tokens, head_dim) the output gate's low-rank factor. The fused Triton
    kernels read ``beta``, ``g`` and ``gate`` from the columns after ``qkv`` in one projection row, q | k | v | beta |
    f_a | g_a, and refuse them as separate tensors. Returns (tokens, heads * head_dim) gated and normed, or (tokens,
    heads, head_dim) under ``full_rank_gate``."""
    layer = h._layer_id(layer)
    run, (conv, state) = h._update(KimiDelta, layer)
    return run.run(h._pool_layer[layer], qkv, g, beta, conv, state, weights, gate=gate, label=h.label)


@torch.compiler.disable
def mamba2(
    h: ArrayHandle, layer: int | torch.Tensor, x: torch.Tensor, dt: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    a_log: torch.Tensor, d: torch.Tensor | None, dt_bias: torch.Tensor | None,
) -> torch.Tensor:
    """The declared `Mamba2`, which reads and writes ``layer``'s ``ssm`` field in place. ``x`` is (tokens, heads,
    head_dim), ``dt`` (tokens, heads) before its bias and softplus, and ``b`` and ``c`` (tokens, groups, state_size)."""
    run, (ssm,) = h._update(Mamba2, h._layer_id(layer))
    return run.run(x, dt, b, c, ssm_layer=ssm, a_log=a_log, d=d, dt_bias=dt_bias, label=h.label)


@torch.compiler.disable
def short_conv(h: ArrayHandle, layer: int | torch.Tensor) -> torch.Tensor:
    """The declared `ShortConv`'s ``conv`` block of ``layer``, (slots, heads, ring, width), which the caller's kernels
    read and write in place using the addressing from `short_conv_address`."""
    _, (conv,) = h._update(ShortConv, h._layer_id(layer))
    return conv


@torch.compiler.disable
def short_conv_address(
    h: ArrayHandle, pos: torch.Tensor, *, span: int | None = None, last: torch.Tensor | None = None,
) -> ShortConvAddress:
    """Ring-buffer addressing for this step's `ShortConv` kernels on ``h``: pass ``span`` for a fixed-span decode or
    verify step, or ``last`` (each row's last token, from `at_last_token`) for a prompt or mixed step. Includes prefix
    snapshot tail copies when the declared `ShortConv` sets ``writes_snapshots``."""
    return h._short_conv_address(pos, span=span, last=last)


def short_conv_store_tail(
    cache: torch.Tensor, *, x: torch.Tensor, tail: torch.Tensor | None, offset: int, width: int,
) -> None:
    """Copy a prompt or mixed step's ring-tail inputs (and any prefix snapshot tails) from ``x`` into ``cache`` at
    ``offset : offset + width`` per head, using ``tail`` from `short_conv_address`."""
    store_tail(cache, x=x, tail=tail, offset=offset, width=width)


@torch.compiler.disable
def read_rows(h: ArrayHandle, read: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows this step's read ``read`` attends, as its kernel attends them: the query offsets ``cu_seqlens_q``
    (rows + 1,) and each row's key count, this step's tokens included (rows,), int32 on the device, for a model that
    writes a read argument laid out by row (`Attend.position_bias`). Under a graph lease they are the capture's
    buffers, which each replay's plan refills."""
    return h._read_rows(read)


def scatter(h: ShardHandle, *xs: torch.Tensor | None, dim: int | None = None):
    """This rank's share of each of ``xs``, whole on every rank, along ``dim`` (the shard's axis by default), where
    this step splits the label; ``xs`` as they are otherwise. One tensor in, one out; several in, a tuple out. None
    passes through."""
    return h.resource.scatter(h.label, *xs, dim=dim, walk=h.walk)


def gather(h: ShardHandle, *xs: torch.Tensor | None, dim: int | None = None):
    """`scatter`'s inverse: every rank's share of each of ``xs``, back whole."""
    return h.resource.gather(h.label, *xs, dim=dim, walk=h.walk)


def split_range(h: ShardHandle):
    """This rank's range of the label (``start``, ``count``, and every rank's ``counts``) where this step splits it;
    None where it is copied or the step doesn't open the label."""
    return h.resource.split_range(h.label)


def host(h: ArrayHandle, request: int, label: str, layer: int | torch.Tensor) -> Mapping[str, object]:
    """One entry's host fields on the host, as the last committed step left them."""
    return h._host(request, label, h._layer_id(layer))


def openable(h: ArrayHandle) -> int:
    """How many more requests ``h``'s array can open a label for now, on the host. A Value holds one entry per request
    and label. At bind, before any request holds a slot, it is the Value's capacity."""
    return h._openable()


def _positions(h: ArrayHandle, cause: str = "the array declares no positions") -> Any:
    if h.positions is None:
        raise h._refusal(cause)
    return h.positions


def position(h: ArrayHandle, rid_handle: int, label: str) -> int:
    """The next position on ``label`` of the request at worker handle ``rid_handle``, on the host."""
    return _positions(h).position(rid_handle, label)


def positions(h: ArrayHandle) -> torch.Tensor:
    """This step's position ids in segment order, on the device. Under a graph lease the buffer runs to the bucket's
    length, past the step's tokens."""
    h._check_open("positions")
    return _positions(h).pos_ids(h.label)


def rope(
    h: ArrayHandle, q: torch.Tensor, k: torch.Tensor | None, *, at: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``q`` and ``k`` rotated with the declared `Rope`, at this step's positions, or at ``at``, (tokens,) on the
    device, for a pass that sits elsewhere. ``k`` None rotates ``q`` alone."""
    h._check_open("rope")
    rope_dtype = h.rope_dtype or q.dtype
    if at is None:
        return _positions(h).apply_qk(q, k, label=h.label, rope_dtype=rope_dtype)
    return _positions(h).apply_qk(q, k, label=h.label, rope_dtype=rope_dtype, pos_ids=at)


def selects(h: ArrayHandle) -> bool:
    """Whether this step picks through ``h``'s `TopK` read, on the host. An eager step does where some row reaches more
    entries than the read picks; where none does, each row's pick is its `Causal` reach, and the read can be skipped. A
    captured decode always picks, and a captured prefill does where its bucket holds more tokens than the read picks,
    since a replay can't skip a read its capture ran."""
    h._check_open("selects")
    return h._selects()


@torch.compiler.disable
def settle(h: ArrayHandle, kept: torch.Tensor) -> None:
    """End this verify step's block on ``h``'s array: row r keeps the first ``kept[r]`` entries its adds wrote this
    step, and the rest are as if never added. ``kept`` is (rows,) int on the device, padding rows included.

    On a Value, the entry is as if the step's updates had run over each row's first ``kept[r]`` tokens. It comes after
    the step's last update, and no read follows it."""
    h._check_open("settle")
    h.verify.settle(kept)


@torch.compiler.disable
def sample(s: SamplerHandle, logits: torch.Tensor) -> torch.Tensor:
    """One token per row of ``logits``, a fresh draw that advances each kept row's sampling state."""
    if not s._open:
        raise s._refusal("sample in a step that doesn't list the sampler")
    s._drawn += 1
    if s._drawn > s.sampler.draws:
        raise s._refusal(f"sample number {s._drawn} in one step, and draws is {s.sampler.draws}")
    return s.resource.sample(list(s.rows), logits=logits)


@torch.compiler.disable
def draft_args(s: SamplerHandle) -> DraftArgs:
    """Not frozen yet. Each row's draft parameters for this step, padding rows included, for a drafter that draws in
    its own forward: `DraftArgs.draw` draws from ``softmax(logits / T)`` at the row's temperature with no filter (the
    argmax at 0), at its verify block's positions, and the step's `verify_sampled` then takes the logits the drafts were
    drawn from. Once a step, before its verify; it advances no sampling state, and a draft at the same position of
    another step draws another number."""
    if not s._open:
        raise s._refusal("draft_args in a step that doesn't list the sampler")
    if not s.sampler.verify:
        raise s._refusal("draft_args on a sampler that declares no drafts to verify")
    if s._drawn or s._drafted:
        raise s._refusal("draft_args after the step's draft_args or verify: the step draws its drafts once, "
                         "before the verify that checks them")
    s._drafted = True
    return s.resource.draft_args(list(s.rows))


def _check_verify(s: SamplerHandle) -> None:
    if not s._open:
        raise s._refusal("verify in a step that doesn't list the sampler")
    if not s.sampler.verify:
        raise s._refusal("verify on a sampler that declares no drafts to verify")
    if not any(isinstance(declared, ArrayStep) and declared.verify for declared in s._step.state.values()):
        # the rows' entries past what they keep would stay
        raise s._refusal("verify in a step that runs no array's verify step")


@torch.compiler.disable
def verify(
    s: SamplerHandle, logits: torch.Tensor, drafts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Speculative sampling: each row's argmax ``drafts`` ``[n, k]`` checked against the target's ``logits``
    ``[n * (k + 1), V]``, its block of the last token and the drafts, as `sample` would draw from each position.
    Returns the tokens ``[n, k + 1]`` and the drafts accepted per row ``[n]``, the same on every rank: the row emits
    its first ``accepted + 1`` tokens, and a verify step settles its arrays by ``accepted + 1``. One draw of the
    step's, advancing each kept row's sampling state."""
    _check_verify(s)
    if s._drafted:
        # `verify` treats a draft as a point mass: right for any draft, but it keeps fewer sampled ones
        raise s._refusal("verify after the step's draft_args: sampled drafts must be checked "
                         "against the logits they were drawn from with verify_sampled")
    s._drawn += 1
    if s._drawn > s.sampler.draws:
        raise s._refusal(f"draw number {s._drawn} in one step, and draws is {s.sampler.draws}")
    return s.resource.verify(list(s.rows), logits, drafts)


@torch.compiler.disable
def verify_sampled(
    s: SamplerHandle, logits: torch.Tensor, drafts: torch.Tensor, draft_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Not frozen yet, like `draft_args`. Speculative sampling for drafts drawn with the step's `draft_args`:
    checks ``drafts`` ``[n, k]`` against ``logits`` ``[n * (k + 1), V]`` using ``draft_logits`` ``[n, k, V']``,
    keeping each draft with probability ``min(1, p / q)``."""
    _check_verify(s)
    if not s._drafted:
        raise s._refusal("verify_sampled with no draft_args this step drew the drafts")
    if draft_logits is None:
        raise s._refusal("verify_sampled requires draft_logits, not None")
    s._drawn += 1
    if s._drawn > s.sampler.draws:
        raise s._refusal(f"draw number {s._drawn} in one step, and draws is {s.sampler.draws}")
    return s.resource.verify(list(s.rows), logits, drafts, draft_logits)


@torch.compiler.disable
def fused_draw_args(s: SamplerHandle) -> FusedDrawArgs | None:
    """Not frozen yet, like the rest of the fused draw. Each row's sampling parameters, padding rows included, for a
    kernel in the forward that draws as `sample` would. None when `sample` would draw any other way this step, or the
    declared vocabulary is past what `draw_row` reproduces, and the model then calls `sample`."""
    if not s._open:
        raise s._refusal("fused_draw_args in a step that doesn't list the sampler")
    args = None if s.sampler.vocab_size > FUSED_DRAW_MAX_VOCAB else s.resource.fused_draw_args()
    s._fused = args is not None
    return args


@torch.compiler.disable
def drew(s: SamplerHandle, n: int) -> None:
    """Not frozen yet, like the rest of the fused draw. Count ``n`` draws a kernel made from `fused_draw_args`, and
    advance each row's sampling state as ``n`` `sample` calls would. Called after the launch, so the advance is ordered
    after the kernel's reads."""
    if not s._fused:
        raise s._refusal("drew, and no fused_draw_args this step returned arguments")
    if not (type(n) is int and n >= 1 and s._drawn + n <= s.sampler.draws):
        raise s._refusal(f"drew({n!r}) after {s._drawn} draws, and draws is {s.sampler.draws}")
    s.resource.advance_offsets(n)
    s._drawn += n


# Eager as a whole, as `AttentionManager.select_last_hidden` explains.
@torch.compiler.disable
def at_last_token(h: ArrayHandle, x: torch.Tensor, *, label: str | None = None) -> torch.Tensor:
    """``x`` at the last token of each (row, label) the step touches on ``h``, in segment order; with ``label``, only
    that label's, in row order. On a step over one label both are each row's last token, in row order."""
    return h.at_last_token(x, label=label)


def last_sampled(s: SamplerHandle) -> torch.Tensor:
    """Each row's last sampled token, on the device, for a sampler the node names in its `DeviceLoopback`."""
    if not s._open:
        raise s._refusal("last_sampled in a step that doesn't list the sampler")
    return s.resource.loopback_tokens(s.rows)


def kernel_setting(h: ArrayHandle, read: str, field: str) -> Any:
    """The value of a `kernel_settings` field in effect, YAML included, until the engine picks kernels itself."""
    return h._kernel_setting(read, field)
