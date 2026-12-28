"""A packed encoder node whose block loop replays as a captured region.

`PackedBlockLoopEncoder` packs a step's requests, every image of each, into
one call, and replays the tower's block loop as a piecewise region per patch
bucket, the whole step as one row; patch embed and the projection run eagerly
around it (the projection usually changes the row count, which a region's
output view cannot express). Eager, a ViT tower is launch-bound (~500
kernels, ~4 ms of GPU work in a ~20 ms forward on Qwen3.5 9B).

A model writes ``prepare_inputs``: the grid maths over `grids` (host values
from the walk's ``MEDIA_LAYOUT``, so no device tensor is read), returning ``NodeInputs``
with the forward's tensors in ``tensor_inputs``, the patch count as
``input_seq_len``, and ``resource_step_info`` mapping each of
``SEGMENT_LABELS`` to the spans that attend together under it (frames,
windows, ...), all over the same patches.

The tower (``self.model``) provides:

- ``embed(**tensors) -> (hidden, cos, sin)``: everything before the block
  loop, per patch
- ``encode(hidden, cos, sin) -> hidden``: the block loop
- ``project(encoded, **tensors) -> embeds``: everything after it

Each takes every tensor of ``tensor_inputs`` and ignores those it does not
use. ``config`` has ``hidden_size`` and ``head_dim``. The model declares the
patches as the array ``VISION_TOKENS`` and their attention as its read
``VISION_ATTN`` (``mstar.model.keys``). The node sends its
``output`` (on the VLM scaffold, its `MediaEncoder`'s). A tower whose block
loop returns more than the hidden states (Qwen3-Omni's deepstack taps) adds
them to the region's outputs in `_capture_block_loop` and reads them off the
replay in its own `_encode_pass`.

A replay's attention plan holds at most the read's
``max_segments_per_step`` segments under each label. A batch that would
overflow it or the top patch bucket (of the ladder the region was captured
on, the serving config's ``prefill_token_buckets`` where it names the region)
runs its requests one at a time instead, each replaying if it fits alone; a
request too large alone runs the block loop eagerly, however few its patches.

The memory a step takes grows with its patches, and a long video has far more
than any image. A tower given ``max_pass_patches`` encodes a larger step in
passes, each a run of whole segments of at most that many patches.
"""

from collections.abc import Mapping, Sequence
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import (
    PiecewiseAcceleratorGraphConfig,
    PiecewiseCallInputs,
    PiecewiseCaptureShape,
    PiecewisePackedConfig,
)
from mstar.engine.engine import ExecutingBatch
from mstar.engine.state import ArrayStep, Segment, SlotLease, SubmoduleStep, kernel_setting
from mstar.model.keys import VISION_ATTN, VISION_TOKENS
from mstar.model.multimodal import MEDIA_LAYOUT, media_grids
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs, NodeSubmodule

if TYPE_CHECKING:
    from mstar.engine.accelerator_graph_runner import PiecewiseOutput

# The tower's block loop, as a piecewise capture region
VISION_BLOCK_LOOP = "vision_block_loop"


class PackedBlockLoopEncoder(NodeSubmodule):
    # Patch-count buckets of one replay; a larger step runs eagerly.
    BLOCK_LOOP_PATCH_BUCKETS = [256, 512, 1024, 2048, 4096, 8192, 16384]
    # Requests per encoder step. Above one, every tensor of ``tensor_inputs``
    # must pack by concatenation (an index into a request's own patches does
    # not), and ``config`` has ``spatial_merge_size``, which cuts the output
    # back apart.
    MAX_BATCH_SIZE = 1
    # The ragged layouts a step plans over its patches, one label each.
    SEGMENT_LABELS: tuple[str, ...] = ("main",)
    # The tensors of ``tensor_inputs`` whose values are positions among the
    # request's patches, which a pass takes from its own first patch.
    PATCH_INDICES: frozenset[str] = frozenset()
    # The most patches encoded at once, None for all of a step's. For a tower
    # whose every tensor of ``tensor_inputs`` has a row per patch that refers to
    # no patch outside its segments, and which merges patches only within them.
    max_pass_patches: int | None = None
    # The dtype of what ``embed`` hands the block loop under the node's
    # autocast, which the replay's input buffers hold. None: autocast's.
    BLOCK_LOOP_DTYPE: torch.dtype | None = None
    # The block loop's region once declared, whose ``total_tokens`` the engine
    # sets to the serving config's ladder before it captures; None until then.
    _block_loop: PiecewisePackedConfig | None = None

    def __init__(self, model: torch.nn.Module, config: Any, output: str, max_pass_patches: int | None = None):
        super().__init__()
        self.model = model
        self.config = config
        # the node's output signal; a MediaEncoder's ``output`` on the VLM scaffold
        self.output = output
        if max_pass_patches is not None:
            # no smaller than the largest graph, whose memory is held whether or not a pass fills it
            max_pass_patches = max(max_pass_patches, self.BLOCK_LOOP_PATCH_BUCKETS[-1])
        self.max_pass_patches = max_pass_patches

    def grids(self, fwd_info: CurrentForwardPassInfo) -> list[tuple[int, int, int]]:
        """The patch grid ``(t, h, w)`` of each run this node fills, in prompt
        order, off the walk's ``MEDIA_LAYOUT``."""
        return media_grids(fwd_info.step_metadata.get(MEDIA_LAYOUT) or {}, self.output)

    def bind_node_resources(self, resources: dict[str, Any]) -> None:
        super().bind_node_resources(resources)
        # a resource whose step is the segments (a LoRA pool) reads them as the rows the
        # tower's linears see, in order; a second label would count every patch again
        if self.segment_keys and len(self.SEGMENT_LABELS) > 1:
            raise ValueError(
                f"{type(self).__name__}: {list(self.segment_keys)} take one row per segment, but "
                f"this tower declares each patch under {len(self.SEGMENT_LABELS)} labels "
                f"{list(self.SEGMENT_LABELS)}"
            )

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.vision = handles[VISION_TOKENS]

    def _declare(
        self, rows: Sequence[tuple[Any, Mapping[str, Sequence[int]]]], attention: bool = True,
    ) -> SubmoduleStep:
        """Each row's spans under each label, and the tower's attention as a step of ``VISION_TOKENS`` (none when
        not ``attention``: the replayed block loop's region declares it)."""
        return SubmoduleStep(
            segments=[
                Segment(request_id=rid, label=label, span=span)
                for rid, lengths in rows
                for label in self.SEGMENT_LABELS
                for span in lengths[label]
            ],
            state={VISION_TOKENS: ArrayStep()} if attention else {},
        )

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[NodeInputs],
        piecewise_leases: Mapping[str, SlotLease] | None = None,
        **kwargs,
    ) -> SubmoduleStep | None:
        # Leased, the captured block loop declares, plans and commits the
        # attention per replay, and that is the node's whole step, unless the
        # node has a resource whose step is its segments (a LoRA pool): no row
        # of a leased step uses it (the lean loop refuses them in `can_lease`),
        # but the bound modules outside the loop (patch embed, projection)
        # still need a planned step to run lean against, so the spans are
        # declared for the engine to add the resource's step of them
        # (`engine_step`).
        leased = bool((piecewise_leases or {}).get(VISION_BLOCK_LOOP))
        if leased and not self.segment_keys:
            return None
        return self._declare(
            [(rid, inp.resource_step_info) for rid, inp in zip(request_ids, inputs, strict=True)],
            attention=not leased,
        )

    def can_batch(self, batch: ExecutingBatch, model_inputs: list[NodeInputs]) -> bool:
        # packed, the requests must fit one replay together. Applied with the
        # block loop uncaptured too (capture off, or a node without the
        # runner), where it only splits a large step into per-request runs.
        return self._fits_capture(model_inputs)

    def max_batch_size(self, graph_walk: str) -> int | None:
        return self.MAX_BATCH_SIZE

    def get_piecewise_accelerator_graph_configs(
        self, device: torch.device, autocast_dtype: torch.dtype,
        tp_world_size: int = 1, **kwargs,
    ) -> dict[str, PiecewiseAcceleratorGraphConfig]:
        """The block loop, one replay per pass, by patch-count bucket. Batch
        size 1: a replay is the whole pass as one row, every request's
        segments in it."""
        hidden, head_dim = self.config.hidden_size, self.config.head_dim
        dtype = self.BLOCK_LOOP_DTYPE or autocast_dtype

        def make_static_inputs(shape: PiecewiseCaptureShape) -> dict[str, torch.Tensor]:
            n = shape.total_tokens
            return {
                "hidden": torch.zeros(n, hidden, dtype=dtype, device=device),
                "cos": torch.zeros(n, head_dim, dtype=dtype, device=device),
                "sin": torch.zeros(n, head_dim, dtype=dtype, device=device),
            }

        def declare_step(
            request_ids: list[str], seq_lens: list[int],
            label_seq_lens: Mapping[str, list[int]] | None = None,
        ) -> SubmoduleStep:
            (rid,) = request_ids
            # capture passes no labels: each plans the bucket's one span
            return self._declare([
                (rid, label_seq_lens or {label: seq_lens for label in self.SEGMENT_LABELS}),
            ])

        self._block_loop = PiecewisePackedConfig(
            capture_fn=self._capture_block_loop,
            make_static_inputs=make_static_inputs,
            declare_step=declare_step,
            lease_before_step=True,
            one_row_per_step=True,
            # The node's own step holds one plan, so a tower that runs in passes plans
            # every pass through the region, also one that no replay holds.
            can_lease=self._fits_capture if self.max_pass_patches is None else None,
            eager_fallback=self.max_pass_patches is not None,
            total_tokens=self.BLOCK_LOOP_PATCH_BUCKETS,
            max_eager_tokens=self.max_pass_patches,
            capture_batch_sizes=[1],
        )
        return {VISION_BLOCK_LOOP: self._block_loop}

    def max_segments_per_step(self) -> int:
        """The ceiling on segments per step of the read ``VISION_ATTN``, a YAML override included."""
        return kernel_setting(self.vision, VISION_ATTN, "max_segments_per_step")

    def _fits_capture(self, inputs: list[NodeInputs]) -> bool:
        """Whether the batch fits one replay (`_fits_replay`), under every
        label."""
        return self._fits_replay(
            sum(inp.input_seq_len for inp in inputs),
            max(sum(len(inp.resource_step_info[label]) for inp in inputs) for label in self.SEGMENT_LABELS),
        )

    def _replay_limits(self) -> tuple[int, int]:
        """The most patches and attention segments one replay takes: the top
        patch bucket of the ladder the region takes, and the attention plan's
        per-step segment ceiling, read from the resource so a YAML override
        holds."""
        buckets = self.BLOCK_LOOP_PATCH_BUCKETS if self._block_loop is None else self._block_loop.total_tokens
        # the whole step replays as one row (`one_row_per_step`)
        return max(buckets), self.max_segments_per_step()

    def _fits_replay(self, patches: int, segments: int) -> bool:
        max_patches, max_segments = self._replay_limits()
        return patches <= max_patches and segments <= max_segments

    def _capture_block_loop(self, inp: PiecewiseCallInputs) -> dict[str, torch.Tensor]:
        """The captured region: reads the runner's buffers, never rebinds."""
        s = inp.static_inputs
        return {"hidden": self.model.encode(s["hidden"], s["cos"], s["sin"])}

    @torch.compiler.disable
    def _replay_block_loop(
        self,
        engine_inputs: ModelInputsFromEngine,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        segment_lengths: Mapping[str, Sequence[int]],
    ) -> "PiecewiseOutput | None":
        """The block loop replayed once for every segment given, or None if not
        leased: views of the region's outputs (``_capture_block_loop``'s
        names), valid until the next replay. A pass that doesn't fit a replay
        runs the region eagerly."""
        if VISION_BLOCK_LOOP not in engine_inputs.piecewise_leases:
            return None
        spans = {label: list(segment_lengths[label]) for label in self.SEGMENT_LABELS}
        return engine_inputs.piecewise_runners[VISION_BLOCK_LOOP].run(
            static_inputs={"hidden": hidden, "cos": cos, "sin": sin},
            request_ids=engine_inputs.request_ids,
            seq_lens=spans[self.SEGMENT_LABELS[-1]],
            label_seq_lens=spans,
            eager=not self._fits_replay(hidden.shape[0], max(map(len, spans.values()))),
        )

    def _passes(
        self, engine_inputs: ModelInputsFromEngine, segment_lengths: Mapping[str, Sequence[int]],
    ) -> list[Mapping[str, Sequence[int]]]:
        """The step's segments as consecutive runs of at most ``max_pass_patches``
        patches, whole under every label, a larger segment in a run of its own.
        A step with no lease was planned whole, so it runs whole."""
        if self.max_pass_patches is None or VISION_BLOCK_LOOP not in engine_inputs.piecewise_leases:
            return [segment_lengths]
        ends = {label: list(accumulate(segment_lengths[label])) for label in self.SEGMENT_LABELS}
        starts, last = [0], 0
        for end in sorted(set.intersection(*map(set, ends.values()))):
            if end - starts[-1] > self.max_pass_patches and last > starts[-1]:
                starts.append(last)
            last = end
        return [
            {
                label: [n for n, end in zip(segment_lengths[label], ends[label], strict=True) if start < end <= stop]
                for label in self.SEGMENT_LABELS
            }
            for start, stop in pairwise([*starts, last])
        ]

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        """Every request's images packed end to end, in `declare_step`'s
        segment order."""
        device = self.get_device()

        def packed(name: str) -> torch.Tensor:
            parts = [inp.tensor_inputs[name] for inp in inputs]
            t = parts[0] if len(parts) == 1 else torch.cat(parts)
            # from pinned memory, so the copy does not block the host
            if t.device.type == "cpu" and device.type != "cpu":
                t = t.pin_memory()
            return t.to(device, non_blocking=True)

        out: dict[str, Any] = {name: packed(name) for name in inputs[0].tensor_inputs}
        out["segment_lengths"] = {
            label: [n for inp in inputs for n in inp.resource_step_info[label]]
            for label in self.SEGMENT_LABELS
        }
        # patches per request, to cut the output back apart
        out["row_patches"] = tuple(inp.input_seq_len for inp in inputs)
        return out

    def forward(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, **kwargs) -> NameToTensorList:
        rid = engine_inputs.request_ids[0]
        return self.forward_batched(graph_walk, engine_inputs, **kwargs)[rid]

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        segment_lengths: Mapping[str, Sequence[int]],
        row_patches: tuple[int, ...] = (),
        **tensors: torch.Tensor,
    ) -> dict[str, NameToTensorList]:
        # one pass for as many images as fit it; the ragged kernel's segments keep them apart
        passes = self._passes(engine_inputs, segment_lengths)
        if len(passes) == 1:
            outputs = self._encode_pass(engine_inputs, segment_lengths, tensors)
        else:
            label = self.SEGMENT_LABELS[0]
            patches, sizes = sum(segment_lengths[label]), {name: t.shape[0] for name, t in tensors.items()}
            assert set(sizes.values()) == {patches}, f"passes over {patches} patches can't cut tensors of {sizes} rows"
            outputs, start = {}, 0
            for spans in passes:
                stop = start + sum(spans[label])
                rows = {
                    name: t[start:stop] - start if name in self.PATCH_INDICES else t[start:stop]
                    for name, t in tensors.items()
                }
                _write_pass(outputs, self._encode_pass(engine_inputs, spans, rows), start, stop, patches)
                start = stop
        return self._split_rows(engine_inputs.request_ids, outputs, row_patches)

    def _encode_pass(
        self,
        engine_inputs: ModelInputsFromEngine,
        segment_lengths: Mapping[str, Sequence[int]],
        tensors: Mapping[str, torch.Tensor],
    ) -> NameToTensorList:
        """The node's outputs over these patches."""
        hidden, cos, sin = self._embed(**tensors)
        out = self._replay_block_loop(engine_inputs, hidden, cos, sin, segment_lengths)
        encoded = self.model.encode(hidden, cos, sin) if out is None else out.get_view("hidden")
        return {self.output: [self.model.project(encoded, **tensors)]}

    def _embed(self, **tensors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.embed(**tensors)

    def _split_rows(
        self, request_ids: list[str], outputs: NameToTensorList, row_patches: tuple[int, ...],
    ) -> dict[str, NameToTensorList]:
        """Each request's slice of every packed output, one merged row per
        ``spatial_merge_size ** 2`` patches."""
        if len(request_ids) == 1:
            return {request_ids[0]: outputs}
        out, start = {}, 0
        for rid, patches in zip(request_ids, row_patches, strict=True):
            n = patches // self.config.spatial_merge_size ** 2
            out[rid] = {name: [t[start:start + n] for t in tensors] for name, tensors in outputs.items()}
            start += n
        return out


def _write_pass(outputs: NameToTensorList, part: NameToTensorList, start: int, stop: int, patches: int) -> None:
    """Write the outputs of patches ``start:stop`` at their place in the step's, which the first pass allocates. Kept
    until the last pass and joined then, they would sit in memory twice."""
    if not outputs:
        # a merger shortens every pass alike
        outputs.update({
            name: [t.new_empty((t.shape[0] * patches // stop, *t.shape[1:])) for t in pieces]
            for name, pieces in part.items()
        })
    for name, pieces in part.items():
        for whole, piece in zip(outputs[name], pieces, strict=True):
            rows = whole.shape[0]
            whole[start * rows // patches:stop * rows // patches] = piece
