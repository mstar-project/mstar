"""An autoregressive LLM node that samples one token per row per step.

`SampledTokenDecoder` serves the VLM walk set of ``mstar.model.multimodal``
(``prefill_text``, the ``mixed`` combined walk, ``decode``, and one media
walk per subset of the model's `MediaEncoder` s, which prefills a whole
multimodal prompt as one row). It owns the engine contract: the capture
configs, device loop-back of the sampled token, the step declaration around
the sampler and the position resource, the forward through the sampler, and
the stop: a `TokenStop` over its prefill and decode walks (a stop id; a
stop, or a one-token budget, on the step the walk plan marks `FINAL_PREFILL`
ends the partition, and the model's loop cap is the decode budget). A model subclasses it with its resource steps
and its attention key, or subclasses `DeclaredTokenDecoder` on the state contract, and an MRoPE model adds its own
positions.

A media walk's row is the whole prompt's ids, each attachment expanded to
one pad per token at intake (`expand_media_pads`). Its encoders' outputs
ride as tensors named by `MediaEncoder.output`. `prepare_inputs` reads the
row's ``MEDIA_LAYOUT`` on the host and lays them out as one prompt-ordered
``MEDIA_EMBEDS`` and a ``MEDIA_MASK`` of the row's tokens, True on each
run's; the forward splices ``where(mask, media[cumsum(mask) - 1],
embed(ids))``. The layout places the rows, not the pad ids, so encoders may
share a placeholder token and a sampled id never takes a media row. The
contract that makes this capture-safe:

- a row's media tensor holds exactly the tokens of its runs, in prompt
  order (`prepare_inputs` checks each encoder's row count against the
  layout), so the packed step's media, concatenated in row order, line up
  with the cumulative mask count;
- every step of the media capture's walks brings the mask, and real tokens
  precede a replay's padding tail, so the tail's stale mask cannot shift a
  real row's index; and the captured media buffer has at least the bucket's
  tokens rows, so a tail index stays in bounds and `splice_media`'s clamp to
  the last row never binds.

A chunked media row (`split_inputs`) cuts its mask with its ids, and its
media by the mask's count before each end.

The decoder module (``self.model``, e.g. ``Qwen3DenseLM``) provides:

- ``embed(ids) -> [tokens, hidden]``
- ``forward(input_embeds, *, label, **decoder_kwargs) -> [tokens, hidden]``,
  the stack through its final norm
- ``logits(hidden) -> [rows, vocab]``
- ``embed_dtype``: the embedding's dtype

and ``config`` has ``hidden_size`` and ``stop_token_ids`` (and the model's
``max_position_embeddings`` bounds the decode loop, see `media_walks`).
The node's sampler is declared under ``mstar.model.keys``' ``SAMPLER`` key and,
on resources, its positions under ``POS_KEY`` (``ROPE`` by default).
"""

import functools
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from time import perf_counter
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL, CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import (
    AcceleratorGraphConfig,
    BatchedAcceleratorGraphConfig,
    PackedAcceleratorGraphConfig,
    decode_rows_then_prompt,
)
from mstar.engine.resources.position.config import PositionStep
from mstar.engine.resources.sampler.config import SamplerStep
from mstar.engine.resources.step import ResourceStep, Segment, SubmoduleStep
from mstar.engine.state import ArrayStep, SampleStep, at_last_token, last_sampled, position, sample, settle, verify
from mstar.engine.verify_cut import VERIFY_ACCEPTED, VERIFY_TOKENS
from mstar.model.components.token_step import TokenStepNode
from mstar.model.keys import KV_CACHE, MIXED, PREFILL_TEXT, ROPE, SAMPLER
from mstar.model.multimodal import MEDIA_LAYOUT, MediaEncoder, media_rows, media_walk_names, splice_media
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    DeviceLoopback,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    TokenStop,
    splice_loopback_ids,
)
from mstar.utils.h2d import to_device_nonblocking
from mstar.utils.profiler import PHASE_PERIOD, PhaseLaps, phase_record

# A media row's encoder rows in prompt order, and its tokens' mask of where
# they go (`SampledTokenDecoder._media_inputs`)
MEDIA_EMBEDS = "media_embeds"
MEDIA_MASK = "media_mask"


class SampledTokenDecoder(TokenStepNode, ARNodeSubmodule):
    SAMPLER = SAMPLER
    # the text-only prompt's walk; a model whose own graph names it otherwise
    # sets this
    PREFILL_WALK = PREFILL_TEXT
    # Total tokens of a packed text-prefill step, one captured graph per
    # (bucket, batch size); a longer step prefills eagerly. Static buffers are
    # sized by the largest bucket. A deployment sets its own per walk with the
    # serving config's `prefill_token_buckets`.
    PREFILL_TOKEN_BUCKETS = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    PREFILL_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16]
    # A mixed step carries the decode batch beside its prompt rows, so its
    # captures run to the decode batch: one capped below it splits the batch.
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64, 128]
    # The largest is also the scheduler's cap on rows per decode step, and a
    # step pads to the next bucket. MSTAR_DECODE_BUCKETS narrows the ladder.
    DECODE_CAPTURE_BATCH_SIZES = [
        int(x) for x in os.environ.get("MSTAR_DECODE_BUCKETS", "1,2,4,8,16,32,48,64,96,128").split(",")
    ]
    # Text plus media tokens of a whole multimodal prompt, on every media walk
    # (vision, audio or both). Capped well below a long prompt because static
    # buffers are sized by the largest bucket; past it the step runs eagerly.
    PREFILL_MEDIA_TOKEN_BUCKETS = [64, 128, 256, 512, 1024, 2048, 4096]
    # Prompt rows a mixed step may carry beside its decode rows: the
    # attention's prefill kernels are captured for this many, and a recurrent
    # state's prefill kernel gathers and scatters each such row's whole state.
    MIXED_MAX_PREFILL_ROWS = 4
    # Requests per media-walk step, of any medium: the largest caps every
    # media walk, captured or not (`max_batch_size`), so a packed step stays
    # near the top bucket (4 fit ~1000 tokens a request: a ~1000 px square
    # image plus text). Chunked prefill replaces this cap.
    PREFILL_MEDIA_CAPTURE_BATCH_SIZES = [1, 2, 4]
    # A mixed step's token ladder; None runs it on PREFILL_TOKEN_BUCKETS
    MIXED_TOKEN_BUCKETS: list[int] | None = None
    # Whether a mixed step also carries media prompt rows beside its decode rows
    # (a model listing its media walks in its combined walk): its capture then
    # holds the media buffer and its mask, so a replay splices them in.
    MIXED_MEDIA: bool = False
    # Whether the model chunks its media prompt rows (a chunkable
    # ``ChunkingPolicy`` on its media walks): their lengths are then reported
    # before prepare, so a token budget can cut them (`split_inputs`).
    CHUNKS_MEDIA: bool = False

    # The attention resource whose plan picks each prefill row's last token.
    ATTN_KEY: str
    # The position resource the step advances (a layer's ``pos_key``)
    POS_KEY: str = ROPE
    # False: only decode is captured, and every prefill (text, media, mixed)
    # runs eagerly, for a model whose prefill captures are unmeasured
    CAPTURE_PREFILL = True

    # set by `__init__`; class defaults keep a text-only node's walks working
    _encoders: tuple[MediaEncoder, ...] = ()
    _media_walks: frozenset[str] = frozenset()
    _text_prompts = True

    def __init__(
        self,
        model: torch.nn.Module,
        config: Any,
        encoders: Sequence[MediaEncoder] = (),
        text_prompts: bool = True,
    ):
        """``encoders`` are the model's media encoders, as its walks declare
        them; a text-only node passes none. ``text_prompts`` is the model's
        `MultimodalDecoderModel.TEXT_PROMPTS`: without it there is no text-only
        prefill walk, so nothing captures one or a mixed step."""
        super().__init__()
        self._text_prompts = text_prompts
        self.model = model
        self.config = config
        self._encoders = tuple(encoders)
        self._media_walks = frozenset(media_walk_names(self._encoders))
        # a prefill walk's token is the reply's first only on the step before
        # decode, which the walk plan marks
        prefills = self._media_walks | ({self.PREFILL_WALK} if self._text_prompts else set())
        self.token_stop = TokenStop(
            loop=self.DECODE_LOOP, buffer="new_token", stop_ids=frozenset(config.stop_token_ids),
            sampler=self.SAMPLER, walk=self.DECODE_WALK, prefill_walks=frozenset(prefills),
            last_prefill_flag=FINAL_PREFILL,
            # the graph runtime checks a decode row's stop ids itself, without
            # calling check_stop (measured on Qwen3.5; see TokenStop.runtime_check)
            runtime_check=True,
        )

    @functools.cached_property
    def device_loopback(self) -> DeviceLoopback | None:
        """The decode walk reads its input ids off the sampler's slot masters;
        a model that reads them off the routed token sets this None."""
        return self._decode_loopback()

    def _decode_loopback(self) -> DeviceLoopback:
        return DeviceLoopback(
            walk=self.DECODE_WALK, signal="text_inputs", sampler=self.SAMPLER, buffer="new_token",
        )

    def enable_repeats(self, walks: Collection[str]) -> None:
        """Decode reads its token off the sampler and its rows' positions off the
        position resource (`preprocess`), so a walk asked to repeat may run on
        resident tables and loop its token back, even where the node's own path
        doesn't: Canary-Qwen keeps the routed token, a measured choice of its
        own, unless a deployment asks."""
        super().enable_repeats(walks)
        if self.DECODE_WALK in self._repeat_walks and self.device_loopback is None:
            self.device_loopback = self._decode_loopback()

    def resident_walks(self) -> frozenset[str]:
        # decode alone: the walk ``enable_repeats`` vouches for
        return self._repeat_walks & {self.DECODE_WALK}

    # ------------------------------------------------------------------
    # What a model declares
    # ------------------------------------------------------------------

    def layer_steps(self) -> dict[str, ResourceStep]:
        """This step's work on the layers' resources (KV, attention, recurrent
        state, ...), in declaration order; the sampler and position steps are
        added around it."""
        raise NotImplementedError

    def prompt_positions(
        self, start: int, layout: dict, num_tokens: int,
    ) -> tuple[torch.Tensor | None, int | None]:
        """A media prompt's own position ids and how far it advances the
        position counter, for a model whose media do not take one position
        per token (MRoPE). ``start`` is the counter's value, ``layout`` the
        walk's ``MEDIA_LAYOUT`` (each run's offset, tokens and grid). Built on
        the host, from the layout alone: the scaffold moves them to the device,
        and a chunked row's cut rebuilds them (`split_inputs`). The default,
        ``(None, None)``, leaves the position resource to place every token."""
        return None, None

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        """`layer_steps` over ``segments``, with the sampler's step and the position resource's step around it."""
        return SubmoduleStep(
            segments=segments,
            steps={
                **self.layer_steps(),
                SAMPLER: SamplerStep(
                    apply_penalty=True,
                    prefill_tracked_tokens=prefill_tokens,
                ),
                self.POS_KEY: PositionStep(advance=advance),
            },
        )

    def next_position(self, rid_handle: int) -> int:
        """The position resource's counter for the request at worker handle ``rid_handle``."""
        return self.node_resources[self.POS_KEY].position(rid=rid_handle, label="main")

    def loopback_tokens(self, engine_inputs: ModelInputsFromEngine) -> torch.Tensor:
        """Each row's last sampled token, read off the sampler resource's slots."""
        return engine_inputs.resources[SAMPLER].loopback_tokens(engine_inputs.request_ids)

    def last_token_hidden(self, engine_inputs: ModelInputsFromEngine, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden`` at each row's last token, picked by the plan of the attention resource under ``ATTN_KEY``."""
        return engine_inputs.resources[self.ATTN_KEY].select_last_hidden(hidden)

    def sample_tokens(self, engine_inputs: ModelInputsFromEngine, logits: torch.Tensor) -> torch.Tensor:
        """One token per row of ``logits``, drawn by the sampler resource."""
        return engine_inputs.resources[SAMPLER].sample(engine_inputs.request_ids, logits=logits)

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine,
        num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        """Extra keyword arguments to the decoder module's forward, from
        ``preprocess``'s other outputs. None by default."""
        return {}

    # ------------------------------------------------------------------
    # Engine lifecycle
    # ------------------------------------------------------------------

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        """Decode, text prefill, mixed and vision prefill all capture."""
        def ids(n: int) -> ARNodeInputs:
            return ARNodeInputs(
                input_ids=torch.zeros(n, dtype=torch.long, device=device), input_seq_len=n,
            )

        def media(n: int) -> ARNodeInputs:
            # the prompt-ordered media of every encoder and its mask, `n` rows
            # each; the mask on the host, as `_media_inputs` builds it, since a
            # replay pads real rows with these. A row advances the position
            # counter by its own length, so a replay's padding row (n = 0)
            # moves nothing beside real rows that place their own positions.
            return ARNodeInputs(
                input_seq_len=n,
                resource_step_info=n,
                input_ids=torch.zeros(n, dtype=torch.long, device=device),
                tensor_inputs={
                    MEDIA_EMBEDS: torch.zeros(
                        (n, self.config.hidden_size), device=device, dtype=self.model.embed_dtype,
                    ),
                    MEDIA_MASK: torch.zeros(n, dtype=torch.bool),
                },
            )

        configs: list[AcceleratorGraphConfig] = [
            BatchedAcceleratorGraphConfig(
                capture_graph_walk=self.DECODE_WALK,
                single_request_inputs=self._decode_capture_row(device),
                capture_batch_sizes=self.DECODE_CAPTURE_BATCH_SIZES,
                compile_mode=self.capture_compile_mode(self.DECODE_WALK),
            ),
        ]
        if self._text_prompts and self.CAPTURE_PREFILL:
            configs += [PackedAcceleratorGraphConfig(
                capture_graph_walk=self.PREFILL_WALK,
                capture_token_lengths=self.PREFILL_TOKEN_BUCKETS,
                make_node_input=ids,
                capture_batch_sizes=self.PREFILL_CAPTURE_BATCH_SIZES,
                compile_mode=self.capture_compile_mode(self.PREFILL_WALK),
            ),
            PackedAcceleratorGraphConfig(
                capture_graph_walk=MIXED,
                capture_token_lengths=(
                    self.PREFILL_TOKEN_BUCKETS if self.MIXED_TOKEN_BUCKETS is None else self.MIXED_TOKEN_BUCKETS
                ),
                make_node_input=media if self._mixes_media else ids,
                capture_batch_sizes=self.MIXED_CAPTURE_BATCH_SIZES,
                compile_mode=self.capture_compile_mode(MIXED),
                # the layout the resources split; a replay's padding rows stay empty
                token_layout=decode_rows_then_prompt,
                input_seq_dims={MEDIA_EMBEDS: 0, MEDIA_MASK: 0} if self._mixes_media else None,
            )]
        if self._encoders and self.CAPTURE_PREFILL:
            walks = media_walk_names(self._encoders)
            # one capture every media walk replays
            configs.append(PackedAcceleratorGraphConfig(
                capture_graph_walk=walks[0],
                replay_graph_walks=walks,
                capture_token_lengths=self.PREFILL_MEDIA_TOKEN_BUCKETS,
                make_node_input=media,
                capture_batch_sizes=self.PREFILL_MEDIA_CAPTURE_BATCH_SIZES,
                compile_mode=self.capture_compile_mode(walks[0]),
                # the media buffer is [tokens, hidden], and hidden can equal a bucket
                input_seq_dims={MEDIA_EMBEDS: 0, MEDIA_MASK: 0},
            ))
        return configs

    def _decode_capture_row(self, device: torch.device) -> ARNodeInputs:
        """The decode capture's row: one token."""
        return ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long, device=device), input_seq_len=1)

    def capture_compile_mode(self, graph_walk: str) -> str | None:
        """The torch.compile mode of the capture ``graph_walk`` names; None
        takes the deployment's compile level (mstar serve -O)."""
        del graph_walk
        return None

    def max_batch_size(self, graph_walk: str) -> int | None:
        return max(self.PREFILL_MEDIA_CAPTURE_BATCH_SIZES) if graph_walk in self._media_walks else None

    @property
    def _mixes_media(self) -> bool:
        return self.MIXED_MEDIA and bool(self._encoders)

    def max_rows_in_combined(self, graph_walk: str) -> int | None:
        prompt = graph_walk == self.PREFILL_WALK or (self._mixes_media and graph_walk in self._media_walks)
        return self.MIXED_MAX_PREFILL_ROWS if prompt else None

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    def _media_inputs(
        self, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList,
    ) -> ARNodeInputs:
        """A whole multimodal prompt as one row: its ids, and its encoders'
        rows in prompt order (``MEDIA_EMBEDS``) with the mask of the tokens
        they replace (``MEDIA_MASK``), both laid out from the row's
        ``MEDIA_LAYOUT``: slices of the encoders' outputs at host offsets, so
        no device sync.

        Each medium's row count, none when its output is missing, is checked
        against the tokens its runs take, on host values only; a mismatch
        fails this request (a captured replay would otherwise splice in the
        previous step's rows). A model placing its own positions
        (`prompt_positions`) hands them over as ``custom_pos_ids``, and its
        counter advance as the row's ``resource_step_info``; `declare_step`
        passes that to the position resource, whose default (the token
        count) would misplace everything after the first image.
        """
        ids = inputs["text_inputs"][0]
        layout = fwd_info.step_metadata.get(MEDIA_LAYOUT) or {}
        mask, runs = media_rows(layout, ids.shape[0])
        unknown = {r.output for r in runs} - {e.output for e in self._encoders}
        if unknown:
            raise ValueError(f"the prompt's media layout names {sorted(unknown)}, which no encoder of this node sends")
        outputs: dict[str, torch.Tensor] = {}
        for e in self._encoders:
            pads = sum(r.tokens for r in runs if r.output == e.output)
            rows = inputs[e.output][0] if inputs.get(e.output) else None
            found = 0 if rows is None else rows.shape[0]
            if found != pads:
                raise ValueError(f"{e.output} has {found} rows for the prompt's {pads} pads")
            if found:
                outputs[e.output] = rows
        if len(outputs) == 1:
            # one encoder's runs read its output whole, in order
            (embeds,) = outputs.values()
        else:
            # each run takes the next rows of its encoder's output, in prompt
            # order; a run of no tokens takes none (its encoder may send none)
            cursor = dict.fromkeys(outputs, 0)
            pieces = []
            for r in runs:
                if r.tokens:
                    at = cursor[r.output]
                    pieces.append(outputs[r.output][at:at + r.tokens])
                    cursor[r.output] += r.tokens
            embeds = torch.cat(pieces) if pieces else None
        media = {} if embeds is None else {MEDIA_EMBEDS: embeds, MEDIA_MASK: mask}
        # the stream's counter is keyed by the worker's handle (AGENTS.md invariant 14)
        start = self.next_position(fwd_info.rid_handle)
        pos_ids, advance = self.prompt_positions(start, layout, ids.shape[0])
        if pos_ids is not None:
            pos_ids = to_device_nonblocking(pos_ids, self.get_device())
        return ARNodeInputs(
            input_seq_len=ids.shape[0],
            input_ids=ids,
            custom_pos_ids=pos_ids,
            tensor_inputs=media,
            resource_step_info=advance,
        )

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        has_loopback: bool = False,
        **kwargs: Any,
    ) -> ARNodeInputs:
        if graph_walk in self._media_walks:
            return self._media_inputs(fwd_info, inputs)
        if (row := self.uniform_row_inputs(graph_walk, has_loopback)) is not None:
            # one token per row, read off the sampler's slot master in
            # `preprocess`; the routed signal is empty (or ignored) here
            return row
        input_ids = inputs["text_inputs"][0]
        return ARNodeInputs(input_seq_len=input_ids.shape[0], input_ids=input_ids)

    def get_input_sequence_len(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList, **kwargs,
    ) -> InputSeqLenInfo | None:
        if graph_walk == self.DECODE_WALK:
            return InputSeqLenInfo(1)
        # a media row's ids hold a pad per media token, so they measure it; it
        # is left unmeasured, and admitted whole, unless the model chunks it
        media = self.CHUNKS_MEDIA and graph_walk in self._media_walks
        if (graph_walk == self.PREFILL_WALK or media) and "text_inputs" in inputs:
            return InputSeqLenInfo(inputs["text_inputs"][0].shape[0])
        return None

    def split_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo,
        inputs: ARNodeInputs, start: int, end: int,
    ) -> ARNodeInputs:
        """A media row's chunk also takes its part of the row's mask, the
        media rows that part marks (the mask's count before ``start`` to its
        count before ``end``, host values), and the part of the row's position
        advance its tokens place: the advance through ``end`` less that
        through ``start``, so a row's chunks advance by the whole row's."""
        if graph_walk not in self._media_walks:
            return super().split_inputs(graph_walk, fwd_info, inputs, start, end)
        cut = super().split_inputs(
            graph_walk, fwd_info, replace(inputs, tensor_inputs={}, resource_step_info=None), start, end,
        )
        layout = fwd_info.step_metadata.get(MEDIA_LAYOUT) or {}
        mask = inputs.tensor_inputs.get(MEDIA_MASK)
        if mask is not None:
            a, b = int(mask[:start].sum()), int(mask[:end].sum())
            # a chunk without media carries none, as a row without media does
            if b > a:
                cut.tensor_inputs = {MEDIA_EMBEDS: inputs.tensor_inputs[MEDIA_EMBEDS][a:b], MEDIA_MASK: mask[start:end]}
        if inputs.resource_step_info is not None:
            through = self._advance_through(layout, inputs, end) - self._advance_through(layout, inputs, start)
            cut.resource_step_info = through
        return cut

    def _advance_through(self, layout: Mapping, inputs: ARNodeInputs, t: int) -> int:
        """How far a media row's first ``t`` tokens move the position counter:
        one past the largest position they hold, from the row's first. The
        row's own positions are on the device by now, so they are rebuilt on
        the host from the layout (based at 0: the advance doesn't depend on
        where the row starts)."""
        if t == 0:
            return 0
        if t >= inputs.input_seq_len:
            return int(inputs.resource_step_info)
        pos, _ = self.prompt_positions(0, layout, inputs.input_seq_len)
        return int(pos[..., :t].max()) + 1

    def speculative_input_seq_len(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, prev_seq_len: int,
    ) -> int | None:
        if graph_walk == self.DECODE_WALK:
            return 1
        return super().speculative_input_seq_len(graph_walk, fwd_info, prev_seq_len)

    @staticmethod
    def _has_loopback_rows(inputs: Sequence[ARNodeInputs]) -> bool:
        """Whether the step's ids come off the sampler: a row without ids is a
        loop-back decode row."""
        return any(inp.input_ids is None for inp in inputs)

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[ARNodeInputs],
    ) -> dict[str, torch.Tensor | Any]:
        if self._has_loopback_rows(inputs):
            # every row's last sampled token, read by slot (padding rows read
            # slot 0); a row whose last step ran elsewhere brought its own
            t0 = perf_counter() if PHASE_PERIOD else 0.0
            laps = PhaseLaps("engine.preprocess.loopback.")
            ids = self.loopback_tokens(engine_inputs)
            laps.lap("tokens")
            decode = graph_walk == self.DECODE_WALK
            if not decode or any(inp.input_ids is not None and inp.input_seq_len for inp in inputs):
                ids = splice_loopback_ids(ids, inputs, decode)
            laps.lap("splice")
            if PHASE_PERIOD:
                phase_record("engine.preprocess.loopback", perf_counter() - t0)
            out = {"input_ids": ids}
            if not decode:
                # a mixed step's media prompt rows
                self._pack_media(out, graph_walk, inputs)
            return out
        out = {"input_ids": torch.cat([inp.input_ids for inp in inputs], dim=0)}
        self._pack_media(out, graph_walk, inputs)
        return out

    def _pack_media(self, out: dict, graph_walk: str, inputs: list[ARNodeInputs]) -> None:
        """A media step's ``MEDIA_EMBEDS``, its rows' in row order as the
        forward's cumulative mask count reads them, and its ``MEDIA_MASK``: one
        host mask and one copy, a row without media (a decode or text row)
        masking nothing. Every step of a walk a media capture replays brings
        the mask, zeros when no row has media, so a replay never splices in
        the rows a previous step left in the static buffer."""
        if graph_walk not in self._media_walks and not (graph_walk == MIXED and self._mixes_media):
            return
        rows: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        plain = 0
        for inp in inputs:
            mask = inp.tensor_inputs.get(MEDIA_MASK)
            if mask is None:
                plain += inp.input_seq_len
                continue
            if plain:
                masks.append(torch.zeros(plain, dtype=torch.bool))
                plain = 0
            masks.append(mask)
            rows.append(inp.tensor_inputs[MEDIA_EMBEDS])
        if plain or not masks:
            masks.append(torch.zeros(plain, dtype=torch.bool))
        if rows:
            out[MEDIA_EMBEDS] = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        out[MEDIA_MASK] = to_device_nonblocking(
            masks[0] if len(masks) == 1 else torch.cat(masks), out["input_ids"].device,
        )

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[ARNodeInputs],
        per_request_info: Mapping[int, CurrentForwardPassInfo] | None = None,
        **kwargs,
    ) -> SubmoduleStep:
        # A prompt's ids, media pads and sentinels included, feed the
        # repetition penalty, as in transformers and vLLM. A mixed step's
        # decode rows track their token through the sampler as usual.
        prefill_tokens = {
            rid: inp.input_ids for rid, inp in zip(request_ids, inputs, strict=True)
            if (inp.graph_walk or graph_walk) != self.DECODE_WALK
        } if graph_walk != self.DECODE_WALK else {}

        # None advances by the span; a media prompt placing its own
        # positions advances by what it says (see `_media_inputs`), and so does
        # each such row of a mixed step, beside rows advancing by their span
        def places_own(inp: ARNodeInputs) -> bool:
            return (inp.graph_walk or graph_walk) in self._media_walks and inp.resource_step_info is not None

        advance = None
        if any(places_own(inp) for inp in inputs):
            advance = tuple(
                int(inp.resource_step_info) if places_own(inp) else int(inp.input_seq_len) for inp in inputs
            )

        return self.node_step(
            [
                Segment(request_id=rid, label="main", span=inp.input_seq_len)
                for rid, inp in zip(request_ids, inputs, strict=True)
            ],
            prefill_tokens,
            advance,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> torch.Tensor:
        # a captured graph stages only tensors; anything else would be baked in at capture
        assert all(isinstance(t, torch.Tensor) for t in tensors.values()), (
            f"preprocess outputs the forward reads must be tensors: {sorted(tensors)}"
        )
        if input_ids is None:
            input_ids = self.loopback_tokens(engine_inputs)
        media, mask = tensors.pop(MEDIA_EMBEDS, None), tensors.pop(MEDIA_MASK, None)
        decoder_kwargs = self.decoder_kwargs(graph_walk, engine_inputs, input_ids.shape[0], **tensors)
        embeds = self.model.embed(input_ids)
        # a host shape: an eager step without media skips it
        if media is not None and media.shape[0]:
            embeds = splice_media(embeds, mask, media)
        hidden = self.model(embeds, label="main", **decoder_kwargs)
        if graph_walk != self.DECODE_WALK:
            # only the last token of each prefill row feeds the head
            hidden = self.last_token_hidden(engine_inputs, hidden)
        return self.sample_tokens(engine_inputs, self.model.logits(hidden))

    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> NameToTensorList:
        return {"new_token": self._forward(graph_walk, engine_inputs, input_ids, **tensors)}

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> BatchedModelOutput:
        new_tokens = self._forward(graph_walk, engine_inputs, input_ids, **tensors)
        # Row i is request i: one clone and one D2H copy per step instead of
        # one per request.
        return BatchedModelOutput(
            row_outputs={"new_token": new_tokens},
            # A keyed label's `PrefixKeys` names the prompt's `text_inputs`; its replies extend the
            # keys from this host copy. One tensor under two names is copied once.
            check_stop_buffers={"new_token": new_tokens, "text_inputs": new_tokens},
        )

    # ------------------------------------------------------------------
    # Post-step
    # ------------------------------------------------------------------

    def step_is_input_free(self, graph_walk: str) -> bool:
        # decode rows are one token each; the prefill walks feed
        # `prefill_tokens` from the inputs
        return graph_walk == self.DECODE_WALK


class DeclaredTokenDecoder(SampledTokenDecoder):
    """A `SampledTokenDecoder` on the state contract, which steps the array under ``KV_CACHE`` and the sampler under
    ``SAMPLER`` through their handles. It folds into `SampledTokenDecoder` once no subclass is left on resources.

    Given a ``drafter`` (speculative decoding), every decode step verifies drafts: each row runs its last token and the
    drafter's ``k`` drafts, ``k + 1`` entries of the array, and keeps ``accepted + 1`` of them (`_verify`). The model
    declares the array's ``verify_span`` of ``k + 1`` and ``Sampler(verify=k)``. A decode row reads its token routed,
    the last of the run the engine's token cut emitted (`TokenStop.verify_walk`), and no step mixes a prompt into
    decode. ``asynchronous`` instead reads it off the sampler's slot master, where the verify put it, so the engine
    can plan a step while the one before it runs; the run is still routed, for the cut. With ``fallback`` too, the
    engine plans each step once the last one is cut where it can't plan ahead, instead of refusing to start; the rows
    still read their anchors on the device. The drafter is a module with:

    - ``k``, the drafts a step, and ``taps``, the decoder layers whose entering streams it reads;
    - ``carries``, the names of the arrays it carries between steps beside its layers' entries in ``KV_CACHE`` (a
      `Value`), which every step of the node lists and writes;
    - ``propose(anchor [n]) -> drafts [n, k]``, run first in a verify step, whose adds are scratch;
    - ``prompted(taps [tokens, ...], input_ids [tokens], sampled [rows])``, run last in a prompt step, once it sampled
      each row's first token, which keeps its entries of the step's rows;
    - ``verified(taps [n * (k + 1), ...], tokens [n, k + 1], accepted [n])``, run last in a verify step, after its
      settle, which keeps its entries of the blocks.
    """

    KV_CACHE = KV_CACHE
    # the drafts a decode row verifies: the drafter's k, 0 on a node without one
    _drafts: int = 0
    # whether a verify row reads its token off the sampler's slot master instead of the routed run
    _asynchronous: bool = False

    def __init__(
        self, model: torch.nn.Module, config: Any, encoders: Sequence[MediaEncoder] = (), text_prompts: bool = True,
        drafter: torch.nn.Module | None = None, asynchronous: bool = False, fallback: bool = False,
    ):
        super().__init__(model, config, encoders, text_prompts)
        self.drafter = drafter
        if drafter is None:
            if asynchronous:
                raise ValueError(f"{type(self).__name__}: asynchronous verify needs a drafter")
            return
        self._asynchronous = asynchronous
        self.verify_ahead_optional = asynchronous and fallback
        if encoders:
            raise ValueError(f"{type(self).__name__}: a drafter verifies on a text-only node, and this one has "
                             f"encoders {[e.node for e in encoders]}")
        self._drafts = drafter.k
        # a verify row emits a run, which the engine's token cut ends; the runtime's check reads one token
        self.token_stop = replace(self.token_stop, runtime_check=False, verify_walk=self.DECODE_WALK)

    @functools.cached_property
    def device_loopback(self) -> DeviceLoopback | None:
        # a synchronous verify row's token is the last of its routed run
        return None if self._drafts and not self._asynchronous else self._decode_loopback()

    def device_loopback_signals(self, graph_walk: str) -> frozenset[str]:
        # a verify step routes its run, which the engine's token cut ends, and only its next token stays on the device
        if self._drafts and graph_walk == self.DECODE_WALK:
            return frozenset()
        return super().device_loopback_signals(graph_walk)

    def inline_signals(self, graph_walk: str) -> dict[str, str]:
        if self._drafts and graph_walk == self.DECODE_WALK:
            return {}
        return super().inline_signals(graph_walk)

    def uniform_row_inputs(self, graph_walk: str, has_loopback: bool = False) -> ARNodeInputs | None:
        if self._drafts and graph_walk == self.DECODE_WALK:
            # a verify row's block, its anchor read in `preprocess`
            return ARNodeInputs(input_seq_len=self._drafts + 1) if has_loopback and self.reads_loopback(
                graph_walk) else None
        return super().uniform_row_inputs(graph_walk, has_loopback)

    def enable_repeats(self, walks: Collection[str]) -> None:
        if self._drafts and self.DECODE_WALK in walks:
            raise ValueError(f"{type(self).__name__} verifies drafts on {self.DECODE_WALK!r}, whose steps a repeat "
                             "can't run: drop it from step_repeats")
        super().enable_repeats(walks)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.kv = handles[self.KV_CACHE]
        self.sampler = handles[self.SAMPLER]

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        # a node that verifies declares no repetition penalty, so counts no prompt
        sampled = SampleStep(apply_penalty=False) if self._drafts else SampleStep(prompt_tokens=prefill_tokens)
        return SubmoduleStep(segments=segments, state={
            self.KV_CACHE: ArrayStep(advance=advance), self.SAMPLER: sampled, **self._drafter_state(),
        })

    def _drafter_state(self) -> dict[str, ArrayStep]:
        """The steps of the arrays the drafter carries, which every step of a drafting node writes."""
        return {name: ArrayStep() for name in self.drafter.carries} if self._drafts else {}

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        """On a node that verifies, no mixed step is captured (`_decode_capture_row` for its decode capture)."""
        configs = super().get_accelerator_graph_configs(device, tp_world_size)
        if not self._drafts:
            return configs
        return [config for config in configs if config.capture_graph_walk != MIXED]

    def _decode_capture_row(self, device: torch.device) -> ARNodeInputs:
        # a verify row: its propose, target, verify and observe replay as one graph
        return ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long, device=device), input_seq_len=self._drafts + 1)

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList,
        has_loopback: bool = False, **kwargs: Any,
    ) -> ARNodeInputs:
        if self._drafts and graph_walk == self.DECODE_WALK:
            if has_loopback and self.reads_loopback(graph_walk):
                return ARNodeInputs(input_seq_len=self._drafts + 1)
            # the anchor is the last token the row emitted: its prompt's sample, or its last run's
            return ARNodeInputs(input_seq_len=self._drafts + 1, input_ids=inputs["text_inputs"][0].reshape(-1)[-1:])
        return super().prepare_inputs(graph_walk, fwd_info, inputs, has_loopback, **kwargs)

    def get_input_sequence_len(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, **kwargs,
    ) -> InputSeqLenInfo | None:
        if self._drafts and graph_walk == self.DECODE_WALK:
            return InputSeqLenInfo(self._drafts + 1)
        return super().get_input_sequence_len(graph_walk, fwd_info, inputs, **kwargs)

    def speculative_input_seq_len(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, prev_seq_len: int,
    ) -> int | None:
        if self._drafts and graph_walk == self.DECODE_WALK:
            return self._drafts + 1
        return super().speculative_input_seq_len(graph_walk, fwd_info, prev_seq_len)

    def declare_step(
        self, graph_walk: str, request_ids: list[str], inputs: list[ARNodeInputs],
        per_request_info: Mapping[int, CurrentForwardPassInfo] | None = None, **kwargs,
    ) -> SubmoduleStep:
        if not self._drafts or graph_walk != self.DECODE_WALK:
            return super().declare_step(graph_walk, request_ids, inputs, per_request_info, **kwargs)
        # each row's block is a verify block of the array, which `settle` cuts to what the row keeps
        return SubmoduleStep(
            segments=[
                Segment(request_id=rid, label="main", span=inp.input_seq_len)
                for rid, inp in zip(request_ids, inputs, strict=True)
            ],
            state={
                self.KV_CACHE: ArrayStep(verify=True), self.SAMPLER: SampleStep(apply_penalty=False),
                **self._drafter_state(),
            },
        )

    def _forward(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> torch.Tensor:
        if not self._drafts:
            return super()._forward(graph_walk, engine_inputs, input_ids, **tensors)
        if graph_walk == self.DECODE_WALK:
            raise RuntimeError(f"{type(self).__name__}: a verify step runs batched (`forward_batched`)")
        # a prompt: the target, the reply's first token, and the drafter's entries of the prompt's rows
        model = self.model
        decoder_kwargs = self.decoder_kwargs(graph_walk, engine_inputs, input_ids.shape[0], **tensors)
        hidden, taps = model(model.embed(input_ids), label="main", taps=self.drafter.taps, **decoder_kwargs)
        sampled = self.sample_tokens(engine_inputs, model.logits(self.last_token_hidden(engine_inputs, hidden)))
        self.drafter.prompted(taps, input_ids, sampled)
        return sampled

    def forward_batched(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> BatchedModelOutput:
        if not self._drafts or graph_walk != self.DECODE_WALK:
            return super().forward_batched(graph_walk, engine_inputs, input_ids, **tensors)
        tokens, accepted = self._verify(engine_inputs, input_ids, **tensors)
        # each row's whole block, which the engine's token cut trims to the run it emits
        return BatchedModelOutput(
            row_outputs={"new_token": tokens},
            check_stop_buffers={VERIFY_TOKENS: tokens, VERIFY_ACCEPTED: accepted},
        )

    def _verify(
        self, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor, **tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A verify step: the drafter drafts from each row's anchor, the target runs every row's block ``[anchor,
        d1 .. dk]``, the sampler verifies the drafts against its logits, the array keeps each row's ``accepted + 1``
        entries, and the drafter keeps its entries of the blocks from the target's taps and the verdict. Returns the
        tokens ``[n, k + 1]`` and the drafts accepted ``[n]``."""
        drafter, model = self.drafter, self.model
        anchor = input_ids.reshape(-1)
        drafts = drafter.propose(anchor)
        block = torch.cat([anchor[:, None], drafts], dim=1).reshape(-1)
        decoder_kwargs = self.decoder_kwargs(self.DECODE_WALK, engine_inputs, block.shape[0], **tensors)
        hidden, taps = model(model.embed(block), label="main", taps=drafter.taps, **decoder_kwargs)
        tokens, accepted = verify(self.sampler, model.logits(hidden), drafts)
        settle(self.kv, accepted + 1)
        drafter.verified(taps, tokens, accepted)
        return tokens, accepted

    def next_position(self, rid_handle: int) -> int:
        return position(self.kv, rid_handle, "main")

    def loopback_tokens(self, engine_inputs: ModelInputsFromEngine) -> torch.Tensor:
        return last_sampled(self.sampler)

    def last_token_hidden(self, engine_inputs: ModelInputsFromEngine, hidden: torch.Tensor) -> torch.Tensor:
        return at_last_token(self.kv, hidden)

    def sample_tokens(self, engine_inputs: ModelInputsFromEngine, logits: torch.Tensor) -> torch.Tensor:
        return sample(self.sampler, logits)
