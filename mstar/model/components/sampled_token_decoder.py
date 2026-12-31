"""An autoregressive LLM node that samples one token per row per step.

`SampledTokenDecoder` serves the VLM walk set of ``mstar.model.multimodal``
(``prefill_text``, the ``mixed`` combined walk, ``decode``, and one media
walk per subset of the model's `MediaEncoder` s, which prefills a whole
multimodal prompt as one row). It owns the engine contract: the capture
configs, device loop-back of the sampled token, the step declaration over
the array and the sampler, the forward through the sampler, and
the stop: a `TokenStop` over its prefill and decode walks (a stop id; a
stop, or a one-token budget, on the step the walk plan marks `FINAL_PREFILL`
ends the partition, and the model's loop cap is the decode budget). An MRoPE model adds its own positions.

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
The node steps the array under ``mstar.model.keys``' ``KV_CACHE`` key and the
sampler under its ``SAMPLER`` key through their handles.
"""

import functools
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from time import perf_counter
from typing import Any

import numpy as np
import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL, CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import (
    AcceleratorGraphConfig,
    BatchedAcceleratorGraphConfig,
    PackedAcceleratorGraphConfig,
    decode_rows_then_prompt,
    trim_ladder,
)
from mstar.engine.state import (
    ArrayStep,
    SampleStep,
    Segment,
    SubmoduleStep,
    at_last_token,
    last_sampled,
    position,
    sample,
    settle,
    verify,
)
from mstar.engine.verify_cut import VERIFY_ACCEPTED, VERIFY_TOKENS
from mstar.model.components.token_step import TokenStepNode
from mstar.model.keys import KV_CACHE, MIXED, PREFILL_TEXT, SAMPLER
from mstar.model.multimodal import (
    MEDIA_EMBEDS,
    MEDIA_LAYOUT,
    MEDIA_MASK,
    MediaEncoder,
    media_walk_names,
    pack_media,
    prompt_media,
    splice_media,
)
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    ChunkingPolicy,
    DeviceLoopback,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    TokenStop,
    splice_loopback_ids,
)
from mstar.utils.h2d import to_device_nonblocking
from mstar.utils.knobs import decode_step_requests
from mstar.utils.profiler import PHASE_PERIOD, PhaseLaps, phase_record

# How far a media prompt through each of its tokens moves the position counter,
# a host array in the row's ``tensor_inputs`` where the model places its media
MEDIA_ADVANCES = "media_advances"


class SampledTokenDecoder(TokenStepNode, ARNodeSubmodule):
    """Given a ``drafter`` (speculative decoding), every decode step verifies drafts: each row runs its last token and
    the drafter's ``k`` drafts, ``k + 1`` entries of the array, and keeps ``accepted + 1`` of them (`_verify`). The
    model declares the array's ``verify_span`` of ``k + 1`` and ``Sampler(verify=k)``. A decode row reads its token
    routed, the last of the run the engine's token cut emitted (`TokenStop.verify_walk`), and no step mixes a prompt
    into decode. ``asynchronous`` instead reads it off the sampler's slot master, where the verify put it, so the
    engine can plan a step while the one before it runs; the run is still routed, for the cut. With ``fallback`` too,
    the engine plans each step once the last one is cut where it can't plan ahead, instead of refusing to start; the
    rows still read their anchors on the device. The drafter is a module with:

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
    # captures end at the first size that holds the largest decode batch and a
    # prompt: with a smaller one, a prompt waits until fewer requests decode.
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64, 128, 192, 256, 384, 512]
    # The largest is also the scheduler's cap on rows per decode step, and a
    # step pads to the next bucket. 512 is as many requests as the Rust frontend
    # lets in by default, and steps end at 256 unless `decode_step_requests` is
    # raised. MSTAR_DECODE_BUCKETS replaces the ladder.
    DECODE_CAPTURE_BATCH_SIZES = [
        int(x) for x in os.environ.get(
            "MSTAR_DECODE_BUCKETS", "1,2,4,8,16,32,48,64,96,128,160,192,256,384,512",
        ).split(",")
    ]
    # The ladder's end on a node that verifies drafts, whose rows run `k + 1` tokens each. With three drafts, 128
    # rows already fill the GPU, and the graphs of a larger step would hold the logits of every drafted token.
    MAX_VERIFY_ROWS = 128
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
    # image plus text).
    PREFILL_MEDIA_CAPTURE_BATCH_SIZES = [1, 2, 4]
    # A mixed step's token ladder; None runs it on PREFILL_TOKEN_BUCKETS
    MIXED_TOKEN_BUCKETS: list[int] | None = None
    # Whether a mixed step also carries media prompt rows beside its decode rows
    # (a model listing its media walks in its combined walk): its capture then
    # holds the media buffer and its mask, so a replay splices them in.
    MIXED_MEDIA: bool = False
    # Only for a drafter that consumes media through the target's hidden states.
    DRAFT_MEDIA = False

    # The tokens a prompt or mixed step runs at most, on a model that chunks its
    # prompts (`prompt_chunks`), and a prefill capture bucket, since a step over
    # it pads to the next bucket up. 2048 measured best on Qwen3.5 0.8B-9B: 1024
    # costs 3-10% throughput in steps and speculation, 4096 gives back most of
    # the short-prompt TTFT gain and doubles decode ITL p99 at c48
    MAX_BATCH_TOKENS = 2048

    # False: only decode is captured, and every prefill (text, media, mixed)
    # runs eagerly, for a model whose prefill captures are unmeasured
    CAPTURE_PREFILL = True

    # set by `__init__`; class defaults keep a text-only node's walks working
    _encoders: tuple[MediaEncoder, ...] = ()
    _media_walks: frozenset[str] = frozenset()
    _text_prompts = True
    # the drafts a decode row verifies: the drafter's k, 0 on a node without one
    _drafts: int = 0
    # whether a verify row reads its token off the sampler's slot master instead of the routed run
    _asynchronous: bool = False

    def __init__(
        self,
        model: torch.nn.Module,
        config: Any,
        encoders: Sequence[MediaEncoder] = (),
        text_prompts: bool = True,
        drafter: torch.nn.Module | None = None,
        asynchronous: bool = False,
        fallback: bool = False,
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
        self.drafter = drafter
        if drafter is not None:
            if encoders and not self.DRAFT_MEDIA:
                raise ValueError(f"{type(self).__name__}: a drafter verifies on a text-only node, and this one has "
                                 f"encoders {[e.node for e in encoders]}")
            self._drafts = drafter.k
            self._asynchronous = asynchronous
            self.verify_ahead_optional = asynchronous and fallback
            # a verify row emits a run, which the engine's token cut ends; the runtime's check reads one token
            self.token_stop = replace(self.token_stop, runtime_check=False, verify_walk=self.DECODE_WALK)
        elif asynchronous:
            raise ValueError(f"{type(self).__name__}: asynchronous verify needs a drafter")

    @classmethod
    def prompt_chunks(cls, encoders: Sequence[MediaEncoder] = ()) -> tuple[ChunkingPolicy, ...]:
        """A model's `get_chunking_policies` for this node: a prompt, with the media of ``encoders`` or without, runs in
        chunks of at most ``MAX_BATCH_TOKENS`` tokens, the decode rows beside a chunk included."""
        prompts = (cls.PREFILL_WALK, *media_walk_names(encoders))
        return (
            ChunkingPolicy(walks=prompts, chunkable=True, max_batch_tokens=cls.MAX_BATCH_TOKENS),
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=cls.MAX_BATCH_TOKENS),
        )

    @functools.cached_property
    def device_loopback(self) -> DeviceLoopback | None:
        """The decode walk reads its input ids off the sampler's slot masters;
        a model that reads them off the routed token sets this None, and so
        does a synchronous verify row, whose token is the last of its routed run."""
        return None if self._drafts and not self._asynchronous else self._decode_loopback()

    def _decode_loopback(self) -> DeviceLoopback:
        return DeviceLoopback(
            walk=self.DECODE_WALK, signal="text_inputs", sampler=self.SAMPLER, buffer="new_token",
        )

    def enable_repeats(self, walks: Collection[str]) -> None:
        """Decode reads its token off the sampler and its rows' positions off the
        array (`preprocess`), so a walk asked to repeat may run on
        resident tables and loop its token back, even where the node's own path
        doesn't: Canary-Qwen keeps the routed token, a measured choice of its
        own, unless a deployment asks."""
        if self._drafts and self.DECODE_WALK in walks:
            raise ValueError(f"{type(self).__name__} verifies drafts on {self.DECODE_WALK!r}, whose steps a repeat "
                             "can't run: drop it from step_repeats")
        super().enable_repeats(walks)
        if self.DECODE_WALK in self._repeat_walks and self.device_loopback is None:
            self.device_loopback = self._decode_loopback()

    def resident_walks(self) -> frozenset[str]:
        # decode alone: the walk ``enable_repeats`` vouches for
        return self._repeat_walks & {self.DECODE_WALK}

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

    # ------------------------------------------------------------------
    # What a model declares
    # ------------------------------------------------------------------

    def prompt_positions(
        self, start: int, layout: dict, num_tokens: int,
    ) -> tuple[torch.Tensor | None, int | None]:
        """A media prompt's own position ids and how far it advances the
        position counter, for a model whose media do not take one position
        per token (MRoPE). ``start`` is the counter's value, ``layout`` the
        walk's ``MEDIA_LAYOUT`` (each run's offset, tokens and grid). Built on
        the host, from the layout alone: the scaffold moves them to the device.
        The default, ``(None, None)``, leaves the array to place every token."""
        return None, None

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.kv = handles[self.KV_CACHE]
        self.sampler = handles[self.SAMPLER]

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        # a node that verifies declares no repetition penalty, so counts no prompt
        sampled = SampleStep(apply_penalty=False) if self._drafts else SampleStep(prompt_tokens=prefill_tokens)
        return SubmoduleStep(segments=segments, state={
            self.KV_CACHE: ArrayStep(advance=advance), self.SAMPLER: sampled,
            **self._drafter_state(),
        })

    def _drafter_state(self) -> dict[str, ArrayStep]:
        """The steps of the arrays the drafter carries, which every step of a drafting node writes."""
        return {name: ArrayStep() for name in self.drafter.carries} if self._drafts else {}

    def next_position(self, rid_handle: int) -> int:
        return position(self.kv, rid_handle, "main")

    def loopback_tokens(self, engine_inputs: ModelInputsFromEngine) -> torch.Tensor:
        return last_sampled(self.sampler)

    def last_token_hidden(self, engine_inputs: ModelInputsFromEngine, hidden: torch.Tensor) -> torch.Tensor:
        return at_last_token(self.kv, hidden)

    def sample_tokens(self, engine_inputs: ModelInputsFromEngine, logits: torch.Tensor) -> torch.Tensor:
        return sample(self.sampler, logits)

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
        """Decode, text prefill, mixed and vision prefill all capture. On a node that verifies, no mixed step is
        captured (`_decode_capture_row` for its decode capture)."""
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

        decode_sizes = trim_ladder(
            self.DECODE_CAPTURE_BATCH_SIZES, self.MAX_VERIFY_ROWS if self._drafts else decode_step_requests(),
        )
        configs: list[AcceleratorGraphConfig] = [
            BatchedAcceleratorGraphConfig(
                capture_graph_walk=self.DECODE_WALK,
                single_request_inputs=self._decode_capture_row(device),
                capture_batch_sizes=decode_sizes,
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
                capture_batch_sizes=trim_ladder(self.MIXED_CAPTURE_BATCH_SIZES, decode_sizes[-1] + 1),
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
        if self._drafts:
            return [config for config in configs if config.capture_graph_walk != MIXED]
        return configs

    def _decode_capture_row(self, device: torch.device) -> ARNodeInputs:
        """The decode capture's row: one token, and a verify row's drafts after it, whose propose, target, verify and
        observe replay as one graph."""
        return ARNodeInputs(
            input_ids=torch.zeros(1, dtype=torch.long, device=device), input_seq_len=self._drafts + 1,
        )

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
        rows with the mask of the tokens they replace (`prompt_media`, which
        checks each medium's row count and fails this request on a mismatch).
        A model placing its own positions (`prompt_positions`) hands them over
        as ``custom_pos_ids``, and its counter advance as the row's
        ``resource_step_info``; `declare_step` passes that to the array as the
        row's advance, whose default (the token count) would misplace everything
        after the first image.
        """
        ids = inputs["text_inputs"][0]
        layout = fwd_info.step_metadata.get(MEDIA_LAYOUT) or {}
        media = prompt_media(layout, ids.shape[0], inputs, [e.output for e in self._encoders])
        # the stream's counter is keyed by the worker's handle (AGENTS.md invariant 14)
        start = self.next_position(fwd_info.rid_handle)
        pos_ids, advance = self.prompt_positions(start, layout, ids.shape[0])
        if pos_ids is not None:
            # kept for `split_inputs`, since the positions leave the host here
            through = np.maximum.accumulate(pos_ids.numpy().max(axis=0)) + 1 - start
            media[MEDIA_ADVANCES] = torch.from_numpy(through)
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
        if self._drafts and graph_walk == self.DECODE_WALK:
            if has_loopback and self.reads_loopback(graph_walk):
                return ARNodeInputs(input_seq_len=self._drafts + 1)
            # the anchor is the last token the row emitted: its prompt's sample, or its last run's
            return ARNodeInputs(input_seq_len=self._drafts + 1, input_ids=inputs["text_inputs"][0].reshape(-1)[-1:])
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
            return InputSeqLenInfo(self._drafts + 1)
        # a media row's ids hold a pad per media token, so they measure it
        if (graph_walk == self.PREFILL_WALK or graph_walk in self._media_walks) and "text_inputs" in inputs:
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
        mask = inputs.tensor_inputs.get(MEDIA_MASK)
        if mask is not None:
            # numpy counts on this thread, where torch would wake its whole CPU pool at every cut
            a, b = (int(np.count_nonzero(mask[:t].numpy())) for t in (start, end))
            # a chunk without media carries none, as a row without media does
            if b > a:
                cut.tensor_inputs = {MEDIA_EMBEDS: inputs.tensor_inputs[MEDIA_EMBEDS][a:b], MEDIA_MASK: mask[start:end]}
        if inputs.resource_step_info is not None:
            cut.resource_step_info = self._advance_through(inputs, end) - self._advance_through(inputs, start)
        return cut

    @staticmethod
    def _advance_through(inputs: ARNodeInputs, t: int) -> int:
        """How far a media row's first ``t`` tokens move the position counter:
        one past the largest position they hold, from the row's first."""
        if t == 0:
            return 0
        if t >= inputs.input_seq_len:
            return int(inputs.resource_step_info)
        return int(inputs.tensor_inputs[MEDIA_ADVANCES][t - 1])

    def speculative_input_seq_len(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, prev_seq_len: int,
    ) -> int | None:
        if graph_walk == self.DECODE_WALK:
            return self._drafts + 1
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
        """A media step's ``MEDIA_EMBEDS`` and ``MEDIA_MASK`` (`pack_media`).
        Every step of a walk a media capture replays brings the mask, zeros
        when no row has media, so a replay never splices in the rows a previous
        step left in the static buffer."""
        if graph_walk not in self._media_walks and not (graph_walk == MIXED and self._mixes_media):
            return
        out.update(pack_media(inputs, out["input_ids"].device))

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[ARNodeInputs],
        per_request_info: Mapping[int, CurrentForwardPassInfo] | None = None,
        **kwargs,
    ) -> SubmoduleStep:
        if self._drafts and graph_walk == self.DECODE_WALK:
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

    def _embed_inputs(self, input_ids: torch.Tensor, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        """Consume the media inputs before forwarding the remaining tensors to `decoder_kwargs`.
        A drafting node takes its taps from the same spliced prompt as the target."""
        media, mask = tensors.pop(MEDIA_EMBEDS, None), tensors.pop(MEDIA_MASK, None)
        embeds = self.model.embed(input_ids)
        # a host shape: an eager step without media skips it
        if media is not None and media.shape[0]:
            embeds = splice_media(embeds, mask, media)
        return embeds

    def _forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> torch.Tensor:
        if self._drafts:
            return self._prompt_and_drafter(graph_walk, engine_inputs, input_ids, **tensors)
        # a captured graph stages only tensors; anything else would be baked in at capture
        assert all(isinstance(t, torch.Tensor) for t in tensors.values()), (
            f"preprocess outputs the forward reads must be tensors: {sorted(tensors)}"
        )
        if input_ids is None:
            input_ids = self.loopback_tokens(engine_inputs)
        embeds = self._embed_inputs(input_ids, tensors)
        decoder_kwargs = self.decoder_kwargs(graph_walk, engine_inputs, input_ids.shape[0], **tensors)
        hidden = self.model(embeds, label="main", **decoder_kwargs)
        if graph_walk != self.DECODE_WALK:
            # only the last token of each prefill row feeds the head
            hidden = self.last_token_hidden(engine_inputs, hidden)
        return self.sample_tokens(engine_inputs, self.model.logits(hidden))

    def _prompt_and_drafter(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor, **tensors: torch.Tensor,
    ) -> torch.Tensor:
        """A drafting node's prompt step: the target, the reply's first token, and the drafter's entries of the
        prompt's rows."""
        if graph_walk == self.DECODE_WALK:
            raise RuntimeError(f"{type(self).__name__}: a verify step runs batched (`forward_batched`)")
        model = self.model
        embeds = self._embed_inputs(input_ids, tensors)
        decoder_kwargs = self.decoder_kwargs(graph_walk, engine_inputs, input_ids.shape[0], **tensors)
        hidden, taps = model(embeds, label="main", taps=self.drafter.taps, **decoder_kwargs)
        sampled = self.sample_tokens(engine_inputs, model.logits(self.last_token_hidden(engine_inputs, hidden)))
        self.drafter.prompted(taps, input_ids, sampled)
        return sampled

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
        if self._drafts and graph_walk == self.DECODE_WALK:
            tokens, accepted = self._verify(engine_inputs, input_ids, **tensors)
            # each row's whole block, which the engine's token cut trims to the run it emits
            return BatchedModelOutput(
                row_outputs={"new_token": tokens},
                check_stop_buffers={VERIFY_TOKENS: tokens, VERIFY_ACCEPTED: accepted},
            )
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
        # every decode row spans one token, and its drafts after it on a node that verifies; a prefill step hands the
        # sampler its prompt's tokens from the inputs (`SampleStep.prompt_tokens`)
        return graph_walk == self.DECODE_WALK
