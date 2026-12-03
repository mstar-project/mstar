"""PersonaPlex node submodules: LM, MimiEncoder and MimiDecoder.

The LM runs one reference ``LMGen`` step per graph iteration ([PP]
models/lm.py:814-958). Frame ``i`` of the request is:

    conditioning, i < N_emb:          replay voice embedding i (step_embeddings);
                                      restore the preset cache after the last
    conditioning, then 6 + N_text + 6: silence / persona token / silence frames
    generate, j = i - conditioning:   user frame j; sample text and 16 depth codes

Conditioning targets are fully provided (every channel is forced), so those
frames skip the text head, depformer and samplers: NVIDIA runs them, but only
to consume RNG, and the cache keeps the forced values either way. So conditioning
does not depend on the model's output: process_prompt builds each frame's input
and the cache after it (``conditioning_inputs``), and each frame writes that cache
to the request's slot in the ``LM_CACHE`` pool.

The generate step reads each row's cache from the pool, updates it and writes it
back, all as tensor work with no host reads, so the step is captured as one
accelerator graph. Requests in the same walk batch, at their own offsets. The user's
codebooks are always forced, so the depformer runs 8 of its 16 depth steps. A
request's first frame also forces the agent's acoustic codebooks, so only the first
of those samples anything that is kept; the other 7 draw samples that are dropped.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.state import ArrayStep, SampleStep, Segment, SlotLease, SubmoduleStep, add_read, host, rope, sample
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    ModelInputsFromEngine,
    NodeInputs,
    NodeSubmodule,
    StopPolicy,
)
from mstar.utils.h2d import PinnedStager

from . import config as cfg
from .components.delayed_cache import CacheRows, commit_rows, prepare_rows
from .components.mimi import MimiCodec, pad_to_frames
from .components.mimi_stream import IncrementalMimiDecoder
from .weights import PersonaPlexLM

GENERATE_WALKS = frozenset({cfg.GENERATE_WALK, cfg.GENERATE_AUDIO_WALK})
LM_WALKS = GENERATE_WALKS | {cfg.CONDITIONING_WALK}


class StateTemporalBackend:
    """Temporal attention through the ``LM_KV`` array's handle: the declared RoPE (Moshi's adjacent pairs), then
    each layer adds this step's keys and values and reads its causal attention."""

    def __init__(self, kv):
        self.kv = kv

    def rope(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return rope(self.kv, q, k)

    def attend(self, layer_idx: int, q, k, v) -> torch.Tensor:
        return add_read(self.kv, layer_idx, q, k=k, v=v)


class ConditioningFrame(NamedTuple):
    embeds: torch.Tensor  # [1, D] temporal input
    model_input: torch.Tensor  # [1, 17, 1] the tokens it embeds
    rows: CacheRows  # the cache after this frame


class GenerateFrame(NamedTuple):
    rows: CacheRows
    agent_frame: torch.Tensor  # [B, 8, 1]
    text_frame: torch.Tensor  # [B]
    model_input: torch.Tensor  # [B, 17, 1]
    forced: torch.Tensor  # [B, 17]


def read_cache_rows(cache) -> CacheRows:
    """This step's rows from the ``LM_CACHE`` Value. Only a padding row is fresh: conditioning wrote the others.
    Zeros are valid tokens, so it needs no start state."""
    fields = cache.read(0).fields
    return CacheRows(fields["tokens"], fields["provided"].bool(), fields["offset"])


def write_cache_rows(cache, rows: CacheRows) -> None:
    cache.write(0, tokens=rows.tokens, provided=rows.provided.long(), offset=rows.offset)


def _sampled_token_ids(tokens: torch.Tensor, expected: torch.Tensor, source: str) -> torch.Tensor:
    """Adapt eager FlashInfer's int32 IDs to the cache's strict int64 contract."""
    if not isinstance(tokens, torch.Tensor):
        raise ValueError(f"{source} must return a tensor")
    if tokens.shape != expected.shape:
        raise ValueError(f"{source} must return shape {tuple(expected.shape)}, got {tuple(tokens.shape)}")
    if tokens.device != expected.device:
        raise ValueError(f"{source} must return tokens on {expected.device}, got {tokens.device}")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{source} must return int32 or int64 tokens, got {tokens.dtype}")
    return tokens.to(torch.long)


class LMSubmodule(ARNodeSubmodule):
    """Temporal transformer + depformer + delayed token cache, up to ``max_batch_size`` requests a step."""

    disable_torch_compile = True

    def __init__(self, lm: PersonaPlexLM, max_batch_size: int = cfg.DEFAULT_MAX_BATCH_SIZE):
        super().__init__()
        self.lm = lm
        self._max_batch_size = max_batch_size
        self._backend: StateTemporalBackend | None = None
        self.register_buffer("_delays", torch.tensor(cfg.DELAYS, device=next(lm.parameters()).device),
                             persistent=False)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.cache = handles[cfg.LM_CACHE]
        self.text_sampler, self.depth_sampler = handles[cfg.TEXT_SAMPLER], handles[cfg.DEPTH_SAMPLER]
        self._backend = StateTemporalBackend(handles[cfg.LM_KV])

    # ------------------------------------------------------------------ frame logic (engine-free)

    @staticmethod
    def check_conditioning(step_metadata: dict, inputs: NameToTensorList) -> None:
        """The conditioning tensors process_prompt built agree with the request's counts."""
        frames = int(step_metadata["conditioning_frames"])
        if inputs["voice_embeddings"][0].shape[0] != int(step_metadata["num_voice_embeddings"]) or any(
            inputs[name][0].shape[0] != frames for name in cfg.CONDITIONING_EDGES
        ):
            raise ValueError("the conditioning tensors disagree with the request metadata")

    def conditioning_frame(self, frame: int, step_metadata: dict, inputs: NameToTensorList) -> ConditioningFrame:
        """Conditioning frame ``frame``'s input embedding and the cache after it, from what process_prompt built."""
        device = self.get_device()
        dtype = self.lm.temporal.text_emb.weight.dtype
        model_input = inputs[cfg.CONDITIONING_EDGES[0]][0][frame : frame + 1]
        if frame < int(step_metadata["num_voice_embeddings"]):
            # [PP] models/lm.py:853-873: the voice replay feeds its embeddings, not its tokens
            embeds = inputs["voice_embeddings"][0][frame].to(device=device, dtype=dtype).reshape(1, -1)
        else:
            embeds = self.lm.temporal.embed_codes(model_input.to(device))[:, 0].to(dtype)
        tokens, provided, offset = (inputs[name][0][frame : frame + 1] for name in cfg.CONDITIONING_EDGES[1:])
        return ConditioningFrame(embeds, model_input, CacheRows(tokens, provided.bool(), offset))

    def generate_frame(
        self,
        rows: CacheRows,
        user: torch.Tensor,
        backend,
        sample_text: Callable[[torch.Tensor], torch.Tensor],
        sample_depth: Callable[[torch.Tensor, int], torch.Tensor],
    ) -> GenerateFrame:
        """One generate frame of each row: tensors in, tensors out, with no host reads.

        ``user`` is each row's user codes ``[B, 8]``; the samplers map ``[B, vocab]``
        logits to ``[B]`` tokens.
        """
        prepared = prepare_rows(rows, user, self._delays)
        target, forced = prepared.target, prepared.forced
        dtype = self.lm.temporal.text_emb.weight.dtype
        embeds = self.lm.temporal.embed_codes(prepared.model_input)[:, 0].to(dtype)
        hidden, text_logits = self.lm.temporal.forward_embeddings(embeds, backend)
        sampled_text = _sampled_token_ids(sample_text(text_logits.float()), target[:, 0], "text sampler")
        next_text = torch.where(forced[:, 0], target[:, 0], sampled_text)

        def sample_audio(logits: torch.Tensor, step: int) -> torch.Tensor:
            return _sampled_token_ids(sample_depth(logits, step), target[:, 0], f"depth sampler step {step}")

        audio = self.lm.depth.run_frame(
            next_text, hidden, target[:, 1:], forced[:, 1:], sample_audio, steps=cfg.AUDIO_CODEBOOKS_PER_STREAM
        )
        committed, output = commit_rows(prepared, sampled_text, audio, self._delays)
        # Delay-0 channels from the previous step, delay-1 from this one ([PP] models/lm.py:899-952).
        # B=1 column views can report contiguous while retaining stride 17;
        # worker byte serialization requires a physical stride of one.
        return GenerateFrame(
            committed,
            output[:, 1 : 1 + cfg.AUDIO_CODEBOOKS_PER_STREAM].contiguous(),
            output[:, 0, 0].clone(memory_format=torch.contiguous_format),
            prepared.model_input,
            forced,
        )

    # ------------------------------------------------------------------ engine contract

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, **kwargs
    ) -> ARNodeInputs | None:
        """Per request, on the host: the frame comes from the loop's own count, not from a tensor.

        Returns None for an iteration past the walk's planned frames, which the engine skips.
        """
        del kwargs
        if graph_walk == cfg.CONDITIONING_WALK:
            with torch.no_grad():
                return self._prepare_conditioning(fwd_info, inputs)
        if graph_walk not in GENERATE_WALKS:
            raise ValueError(f"unknown PersonaPlex LM walk {graph_walk!r}")
        j = fwd_info.dynamic_loop_iter_counts.get(cfg.DECODE_LOOP, 0)
        if j >= int(fwd_info.step_metadata["num_user_frames"]):
            return None
        codes = inputs["user_audio_codes"][0]
        if j == 0:
            expected = (1, cfg.AUDIO_CODEBOOKS_PER_STREAM, int(fwd_info.step_metadata["num_user_frames"]))
            if tuple(codes.shape) != expected:
                raise ValueError(f"user_audio_codes has shape {tuple(codes.shape)}")
        return ARNodeInputs(input_seq_len=1, tensor_inputs={"user_frame": codes[:, :, j].to(self.get_device()).long()})

    def _prepare_conditioning(self, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList) -> ARNodeInputs | None:
        meta = fwd_info.step_metadata
        frame = fwd_info.dynamic_loop_iter_counts.get(cfg.CONDITIONING_LOOP, 0)
        if frame >= int(meta["conditioning_frames"]):
            return None
        if frame == 0:
            self.check_conditioning(meta, inputs)
        # The same frame prepared again (a refused admit) gives the same inputs: nothing here advances.
        result = self.conditioning_frame(frame, meta, inputs)
        return ARNodeInputs(input_embeds=result.embeds, input_seq_len=1, tensor_inputs=result.rows._asdict())

    def preprocess(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, inputs: list[ARNodeInputs]
    ) -> dict[str, Any]:
        del engine_inputs
        with torch.no_grad():
            if graph_walk in GENERATE_WALKS:
                return {"user_frame": torch.cat([inp.tensor_inputs["user_frame"] for inp in inputs])}
            device = self.get_device()
            return {
                "input_embeds": torch.cat([inp.input_embeds for inp in inputs]),
                **{name: torch.cat([inp.tensor_inputs[name] for inp in inputs]).to(device)
                   for name in CacheRows._fields},
            }

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[ARNodeInputs],
        slot_lease: SlotLease | None = None,
        piecewise_leases: Mapping[str, SlotLease] | None = None,
        **kwargs,
    ) -> SubmoduleStep:
        """One causal token per request; samplers only where frames sample."""
        del slot_lease, piecewise_leases, kwargs
        state = {cfg.LM_KV: ArrayStep(), cfg.LM_CACHE: ArrayStep()}
        if graph_walk in GENERATE_WALKS:
            state[cfg.TEXT_SAMPLER] = SampleStep(apply_penalty=False)
            state[cfg.DEPTH_SAMPLER] = SampleStep(apply_penalty=False)
        return SubmoduleStep(
            segments=[Segment(request_id=rid, label=cfg.KV_LABEL, span=inp.input_seq_len)
                      for rid, inp in zip(request_ids, inputs, strict=True)],
            state=state,
        )

    def _engine_step(self, graph_walk, engine_inputs, **staged) -> dict[str, torch.Tensor]:
        del engine_inputs
        if self._backend is None:
            raise RuntimeError("LM state is not bound")
        if graph_walk == cfg.CONDITIONING_WALK:
            self.lm.temporal.forward_embeddings(staged["input_embeds"], self._backend, text_logits=False)
            rows = CacheRows(staged["tokens"], staged["provided"], staged["offset"])
            write_cache_rows(self.cache, rows)
            return {cfg.CONDITIONING_TICK: rows.offset}
        frame = self.generate_frame(
            read_cache_rows(self.cache), staged["user_frame"], self._backend,
            lambda logits: sample(self.text_sampler, logits),
            lambda logits, _step: sample(self.depth_sampler, logits.float()),
        )
        write_cache_rows(self.cache, frame.rows)
        return {"agent_frame": frame.agent_frame, "text_frame": frame.text_frame}

    @torch.no_grad()
    def forward(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, **staged) -> NameToTensorList:
        outputs = self._engine_step(graph_walk, engine_inputs, **staged)
        return {name: [tensor] for name, tensor in outputs.items()}

    @torch.no_grad()
    def forward_batched(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, **staged
    ) -> BatchedModelOutput:
        # Row outputs: the engine clones the real rows once, so a later replay cannot overwrite them.
        return BatchedModelOutput(row_outputs=self._engine_step(graph_walk, engine_inputs, **staged))

    def get_accelerator_graph_configs(self, device: torch.device, tp_world_size: int = 1) -> list:
        """Capture the generate step at batch sizes up to the deployment's ``max_batch_size``."""
        del tp_world_size
        from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, geometric_batch_sizes

        template = ARNodeInputs(
            input_seq_len=1,
            tensor_inputs={"user_frame": torch.zeros(1, cfg.AUDIO_CODEBOOKS_PER_STREAM, dtype=torch.long,
                                                     device=device)},
        )
        return [BatchedAcceleratorGraphConfig(
            capture_graph_walk=cfg.GENERATE_WALK,
            replay_graph_walks=[cfg.GENERATE_WALK, cfg.GENERATE_AUDIO_WALK],
            single_request_inputs=template,
            capture_batch_sizes=geometric_batch_sizes(self._max_batch_size),
            compile=False,
            input_seq_dims={"user_frame": 0},
        )]

    def get_stop_policies(self, graph_walk: str) -> dict[str, StopPolicy] | None:
        """No row is read: each LM loop's cap is its exact frame count (``get_loop_caps``), and the
        runtime ends a loop at its cap."""
        return {} if graph_walk in LM_WALKS else None

    def can_batch(self, batch, model_inputs: list[NodeInputs]) -> bool:
        # A batch holds one walk, so its rows agree on which heads run; one row takes ``forward``.
        del batch
        return len(model_inputs) > 1

    def max_batch_size(self, graph_walk: str) -> int:
        del graph_walk
        return self._max_batch_size


class _MimiSubmodule(NodeSubmodule):
    """Mimi runs in fp32 like the reference ([PP] models/loaders.py:129-163).

    The encoder runs once per request over its whole clip and does not batch;
    the decoder batches any chunks, padded to the widest.
    """

    disable_torch_compile = True

    def __init__(self, codec: MimiCodec):
        super().__init__()
        self.codec = codec


class MimiEncoderSubmodule(_MimiSubmodule):
    """User PCM -> ``user_audio_codes`` ``[1, 8, N_user]``, the last frame zero-padded ([PP] models/lm.py:131-150)."""

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs) -> NodeInputs:
        del graph_walk, kwargs
        audio = inputs["audio_inputs"][0]
        pcm = pad_to_frames(audio.to(device=self.get_device(), dtype=torch.float32).reshape(1, 1, -1))
        expected = int(fwd_info.step_metadata["num_user_frames"]) * cfg.FRAME_SIZE
        if pcm.shape[-1] != expected:
            raise ValueError(f"user audio pads to {pcm.shape[-1]} samples, metadata expects {expected}")
        return NodeInputs(tensor_inputs={"pcm": pcm})

    @torch.no_grad()
    def forward(self, graph_walk, engine_inputs, pcm: torch.Tensor, **kwargs) -> NameToTensorList:
        del graph_walk, engine_inputs, kwargs
        return {"user_audio_codes": [self.codec.encode(pcm)]}


class MimiDecoderSubmodule(_MimiSubmodule):
    """Streamed agent frames -> 24 kHz PCM, equal to one whole-track decode ([PP] offline.py:300-307)
    up to floating-point rounding.

    Each chunk decodes only its new frames, from the stream's decoder state
    (``IncrementalMimiDecoder``), which lives in the ``mimi_state`` Value: a
    step reads its rows' state and writes the new state back. A batch pads its
    chunks to the widest, so on a GPU a row's rounding can depend on the chunks
    it is decoded with (``max_batch_size: 1`` decodes every request alone).
    Emission stops at the input's sample count, which the Value's ``emitted``
    host field tracks; the stream can end on an empty chunk, which still runs.
    """

    def __init__(self, codec: MimiCodec, max_batch_size: int = cfg.DEFAULT_MAX_BATCH_SIZE):
        super().__init__(codec)
        self.incremental = IncrementalMimiDecoder(codec)
        self._max_batch_size = max_batch_size
        self._lengths_stager = PinnedStager(torch.long, numel=max_batch_size)

    @staticmethod
    def stream_codes(chunk: torch.Tensor) -> torch.Tensor:
        """``[k, 1, 8, 1]`` (k stacked ``[1, 8, 1]`` frames) or one ``[1, 8, 1]`` frame -> ``[8, k]``, in order."""
        if chunk.dim() == 4 and chunk.shape[1:] == (1, cfg.AUDIO_CODEBOOKS_PER_STREAM, 1):
            frames = chunk[:, 0, :, 0]
        elif chunk.dim() == 3 and chunk.shape == (1, cfg.AUDIO_CODEBOOKS_PER_STREAM, 1):
            frames = chunk[:, :, 0]
        else:
            raise ValueError(f"agent frames must be [k, 1, 8, 1] or [1, 8, 1], got {tuple(chunk.shape)}")
        return frames.transpose(0, 1).contiguous()

    def prepare_inputs(self, graph_walk, fwd_info, inputs, is_final_stream_chunk=False, **kwargs) -> NodeInputs | None:
        del graph_walk, kwargs
        chunk = inputs.get("agent_frame") or []
        if not chunk and not is_final_stream_chunk:
            return None
        # Read, not counted here: admit can refuse the step and run this again. The decoder is serial, so the
        # previous step has committed and the count is current.
        emitted = host(self.state, fwd_info.rid_handle, "main", 0)[cfg.MIMI_EMITTED]
        codes = self.stream_codes(chunk[0].to(self.get_device()).long()) if chunk else None
        frames = 0 if codes is None else codes.shape[1]
        # what this chunk sends: its frames' samples, cut at the input's sample count
        keep = min(frames * cfg.FRAME_SIZE, max(int(fwd_info.step_metadata["num_samples"]) - emitted, 0))
        kwargs = {"frames": frames, "keep": keep, "emitted": emitted + keep}
        if codes is None:
            # A stream can end on an empty final chunk; it must still run to flush and close the stream.
            return NodeInputs(kwargs=kwargs)
        return NodeInputs(tensor_inputs={"codes": codes}, kwargs=kwargs, input_seq_len=frames)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.state = handles[cfg.MIMI_STATE]

    def declare_step(self, graph_walk, request_ids, inputs, slot_lease=None, piecewise_leases=None,
                     **kwargs) -> SubmoduleStep:
        """Every row reads and writes its stream's decoder state, and commits its samples sent."""
        del graph_walk, slot_lease, piecewise_leases, kwargs
        sent = {(rid, "main", 0): {cfg.MIMI_EMITTED: inp.kwargs["emitted"]}
                for rid, inp in zip(request_ids, inputs, strict=True)}
        return SubmoduleStep(segments=[Segment(request_id=rid, label="main", span=1) for rid in request_ids],
                             state={cfg.MIMI_STATE: ArrayStep(host=sent)})

    def preprocess(self, graph_walk, engine_inputs, inputs):
        """The batch's chunks as ``[B, 8, width]``, right-padded to its widest, and each row's real length."""
        del graph_walk, engine_inputs
        frames = [inp.kwargs["frames"] for inp in inputs]
        width = max(frames)
        if width == 0:
            return {"codes": None, "lengths": None}
        device = self.get_device()
        rows = [inp.tensor_inputs["codes"] if n else torch.zeros(cfg.AUDIO_CODEBOOKS_PER_STREAM, 0, dtype=torch.long,
                                                                  device=device)
                for inp, n in zip(inputs, frames, strict=True)]
        codes = torch.stack([torch.nn.functional.pad(row, (0, width - row.shape[1])) for row in rows])
        lengths = torch.empty(len(inputs), dtype=torch.long, device=device)
        self._lengths_stager.copy_(lengths, frames)
        return {"codes": codes, "lengths": lengths}

    def can_batch(self, batch, model_inputs) -> bool:
        del batch, model_inputs
        return True

    def max_batch_size(self, graph_walk: str) -> int:
        # The deployment's cap, as for the LM: 1 decodes every request alone, so its audio does not
        # depend on what else is being served (batch shape changes TF32 rounding).
        del graph_walk
        return self._max_batch_size

    @torch.no_grad()
    def _decode(self, engine_inputs, codes, lengths) -> torch.Tensor:
        """``[B, 1, width * 1920]`` PCM from each row's state; a row's samples past its length are padding."""
        state = self.state.read(0).fields
        if codes is None:
            # only empty final chunks: nothing to decode, and a kept step writes its rows' state, unchanged here
            self.state.write(0, **state)
            return torch.zeros(len(engine_inputs.request_ids), 1, 0, device=self.get_device())
        # a fresh stream, and a padding row on the sink, read zeros: the decoder's own left padding
        pcm, new = self.incremental(codes, state, lengths)
        self.state.write(0, **new)
        return pcm

    def forward(self, graph_walk, engine_inputs, codes, lengths, **kwargs) -> NameToTensorList:
        del graph_walk, kwargs
        return {"audio_output": [self._decode(engine_inputs, codes, lengths)]}

    def forward_batched(self, graph_walk, engine_inputs, codes, lengths, **kwargs) -> BatchedModelOutput:
        del graph_walk, kwargs
        return BatchedModelOutput(row_outputs={"audio_output": self._decode(engine_inputs, codes, lengths)})

    def postprocess(self, request_id, request_info, outputs, inputs=None, **kwargs) -> None:
        """Cut the row to what prepare_inputs counted it sends: its chunk's frames, stopped at the input's
        sample count."""
        del request_id, request_info, kwargs
        if "audio_output" not in outputs:
            return
        if inputs is None:
            raise ValueError("decoder postprocess needs the pass's inputs for its chunk length")
        audio = outputs["audio_output"][0].reshape(-1)[: inputs.kwargs["keep"]]
        outputs["audio_output"][0] = audio.reshape(1, 1, -1)
