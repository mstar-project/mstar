"""PersonaPlex-7B: offline, preloaded-input replay of a full-duplex speech model.

Nodes:
    MimiEncoder - user PCM -> 8-codebook Mimi codes (whole sequence, ring mask)
    LM          - temporal transformer + depformer + delayed token cache;
                  one 80 ms frame (one temporal forward) per iteration
    MimiDecoder - streamed agent codes -> 24 kHz PCM chunks, at most the input's length

Walks, in the LM partition's ``walk_plan`` order:
    encode_user_audio - MimiEncoder; persists ``user_audio_codes``
    conditioning      - Loop over LM: voice embeddings, 6 silence, persona text,
                        6 silence ([PP] models/lm.py:1110-1121); each frame
                        writes the request's token cache to the ``LM_CACHE`` pool
    generate[_audio]  - Loop over LM, one iteration per user frame; each
                        ``agent_frame`` streams to the codec partition, and
                        ``generate`` also sends each frame's ``text_frame`` to
                        the client as it is produced
    codec_chunk       - MimiDecoder over each chunk of streamed agent frames

Two async partitions: ``LM`` runs the first three walks in order and streams
``agent_frame`` to ``Codec``, which decodes it in chunks while generation goes on.

The LM is one node name in two walks (``Sequential`` keys a walk's nodes by name).
Its loop-backs are consumed and seeded empty at iteration 0. Each loop's cap is its
exact frame count, and the runtime ends it there; ``max_iters`` is the budget ceiling.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import PartitionDefinition, WalkStep
from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Attend,
    Causal,
    Entry,
    KVEntry,
    Layout,
    Positions,
    Read,
    Rope,
    Sampler,
    SampleSettings,
    TensorType,
    Value,
)
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Loop, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.model.base import KVLabel, Model, ProcessPromptOutput, TensorAndMetadata
from mstar.model.utils import check_kv_pools_fit
from mstar.streaming.chunk_policy import ScheduledLeftContextChunkPolicy
from mstar.streaming.topology import Connection, PartitionTopology, StreamingGraphEdge

from . import config as cfg
from .components.delayed_cache import conditioning_edges
from .voice import VOICES_ARCHIVE, extract_voice_presets, load_voice_preset, resolve_voice_path

logger = logging.getLogger(__name__)

DEFAULT_REPO = "nvidia/personaplex-7b-v1"  # [PP] models/loaders.py:45
TEXT_TOKENIZER_NAME = "tokenizer_spm_32k_3.model"  # [PP] models/loaders.py:42
LM_CHECKPOINT_NAME = "model.safetensors"  # [PP] models/loaders.py:43
MIMI_CHECKPOINT_NAME = "tokenizer-e351c8d8-checkpoint125.safetensors"  # [PP] models/loaders.py:44
GENERATE_AUDIO_WALK = cfg.GENERATE_AUDIO_WALK
LM_LOOP_BACKS = {
    cfg.CONDITIONING_WALK: (cfg.CONDITIONING_TICK,),
    cfg.GENERATE_WALK: ("agent_frame", "text_frame"),
}
# 128 pages x 128 tokens x 512 KiB a token (32 layers x 32 heads x 128 dims, K+V, bf16) = 8 GiB
DEFAULT_KV_PAGES = 128
# process_prompt's frame counts, read back by get_loop_caps; a client cannot set it.
LOOP_FRAMES_KWARG = "personaplex_loop_frames"
# The request keys process_prompt and get_request_resource_configs read.
SAMPLING_KWARGS = ("temp_text", "temp_audio", "topk_text", "topk_audio", "greedy")
REQUEST_KWARGS = frozenset({"voice", "text_prompt", *SAMPLING_KWARGS})


def node_precision(node_name: str) -> NodePrecision:
    """Every node keeps the dtypes it is built and loaded in (bf16 LM, fp32 Mimi), without autocast, as
    NVIDIA's reference runs them; so the LM's KV declares its bf16 itself."""
    if node_name not in (cfg.LM_NODE, cfg.MIMI_ENCODER_NODE, cfg.MIMI_DECODER_NODE):
        raise ValueError(f"Unknown PersonaPlex node {node_name!r}")
    return NodePrecision(None)


class PersonaPlexModel(Model):
    """NVIDIA PersonaPlex-7B (``nvidia/personaplex-7b-v1``), single GPU."""

    INTERNAL_KWARGS = (LOOP_FRAMES_KWARG,)

    def __init__(
        self,
        model_path_hf: str = DEFAULT_REPO,
        cache_dir: str | None = None,
        voice_dir: str | None = None,
        max_batch_size: int = cfg.DEFAULT_MAX_BATCH_SIZE,
        stream_chunk_schedule: Sequence[int] = cfg.STREAM_CHUNK_SCHEDULE,
        stream_chunk_frames: int = cfg.STREAM_CHUNK_FRAMES,
        skip_weight_loading: bool = False,
        **kwargs,
    ):
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or max_batch_size < 1:
            raise ValueError(f"max_batch_size must be an integer >= 1, got {max_batch_size!r}")
        if not isinstance(stream_chunk_schedule, (list, tuple)) or any(
            isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= cfg.STREAM_CHUNK_FRAMES
            for n in (*stream_chunk_schedule, stream_chunk_frames)
        ):
            # The decoder pads a batch to its widest chunk, so its memory grows with the chunk; the
            # shipped config's peak was measured at the default, the widest chunk allowed.
            raise ValueError(
                f"stream_chunk_schedule and stream_chunk_frames must be integers from 1 to {cfg.STREAM_CHUNK_FRAMES}, "
                f"got {stream_chunk_schedule!r} and {stream_chunk_frames!r}"
            )
        self.stream_chunk_schedule = tuple(stream_chunk_schedule)
        self.stream_chunk_frames = stream_chunk_frames
        self.model_path_hf = model_path_hf or DEFAULT_REPO
        self.cache_dir = cache_dir
        self.voice_dir = voice_dir
        self.max_batch_size = max_batch_size
        # Dummy mode: get_submodule returns None, so the graph runs without weights.
        self.skip_weight_loading = skip_weight_loading
        self.lm_config = cfg.LMArchConfig()
        # Loaded lazily on the data worker so construction never touches the (gated) repo.
        self.tokenizer = None
        self._submodule_cache: dict[str, torch.nn.Module | None] = {}

    # ------------------------------------------------------------------
    # Model ABC: structure
    # ------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        """The LM's paged temporal KV (interleaved RoPE, causal), its two samplers and its token cache, and the
        decoder's stream state.

        The depformer's 16-step KV is frame-local scratch inside the LM
        submodule, not declared state: the reference rebuilds it every frame
        ([PP] models/lm.py:1142), as Qwen3-TTS's code predictor does.
        """
        from .components.mimi_stream import mimi_state_blocks

        c = self.lm_config
        lm = frozenset({cfg.LM_NODE})
        cache = (cfg.NUM_CODEBOOKS, cfg.CACHE_SIZE)
        return [
            Array(
                cfg.LM_KV, nodes=lm, layers=frozenset(range(c.num_layers)),
                # the LM runs outside engine autocast, so its KV can't take the node's dtype
                entry=KVEntry(heads=c.num_heads, head_dim=c.head_dim, dtype=torch.bfloat16),
                max_len=cfg.MAX_TEMPORAL_FORWARDS,
                # Moshi rotates adjacent pairs ([PP] modules/rope.py): FlashInfer's interleave=True.
                positions=Positions(rope=Rope(theta=float(c.rope_theta), interleave=True)),
                reads={cfg.LM_ATTN: Read(mask=Causal(), op=Attend(q_heads=c.num_heads))},
            ),
            Sampler(cfg.TEXT_SAMPLER, nodes=lm, vocab_size=c.text_card, penalty=False),
            # one draw per agent depth step the depformer runs
            Sampler(cfg.DEPTH_SAMPLER, nodes=lm, vocab_size=c.card, penalty=False,
                    draws=cfg.AUDIO_CODEBOOKS_PER_STREAM),
            Value(cfg.LM_CACHE, nodes=lm, layers=frozenset({0}), entry=Entry({
                "tokens": TensorType(cache, dtype=torch.int64),
                "provided": TensorType(cache, dtype=torch.int64),
                "offset": TensorType((), dtype=torch.int64),
            })),
            # the decoder's per-stream state, and the samples it has sent
            Value(cfg.MIMI_STATE, nodes=frozenset({cfg.MIMI_DECODER_NODE}), layers=frozenset({0}), entry=Entry(
                {name: TensorType(shape, dtype=dtype) for name, (shape, dtype) in mimi_state_blocks().items()},
                host={cfg.MIMI_EMITTED: int},
            )),
        ]

    def kernel_settings(self) -> dict[str, dict[str, int]]:
        """Default pool sizes; a deployment's ``resources:`` block overrides each. The generic 2048-page KV
        pool would not fit a 96 GB GPU at this KV geometry, and a Value pool takes one sink slot."""
        return {
            cfg.LM_KV: {"max_num_pages": DEFAULT_KV_PAGES},
            cfg.MIMI_STATE: {"max_slots": cfg.DEFAULT_DECODER_STREAMS + 1},
        }

    @staticmethod
    def _state_layout() -> dict[str, dict[str, Layout]]:
        """One temporal KV entry per LM iteration, in both loops."""
        return {cfg.LM_KV: {cfg.KV_LABEL: Layout(growth=((cfg.CONDITIONING_LOOP, 1), (cfg.DECODE_LOOP, 1)))}}

    def validate_config_yaml(self, config: dict, config_path: str) -> None:
        """Refuse a request cap the KV pool or a state pool cannot hold.

        Nothing preempts a request once a pool is full, so
        ``max_concurrent_requests`` full-length requests must fit next to each
        pool's sink; requests over the cap wait in the conductor.
        """
        check_kv_pools_fit(
            self, config, config_path, logger, request_layouts=self._state_layout(),
            # a full-length request: its conditioning and user frames fill MAX_TEMPORAL_FORWARDS together
            loop_caps={cfg.CONDITIONING_LOOP: 0, cfg.DECODE_LOOP: cfg.MAX_TEMPORAL_FORWARDS},
        )

    def _lm_node(self, walk: str) -> GraphNode:
        inputs = {
            cfg.CONDITIONING_WALK: [cfg.CONDITIONING_TICK, "voice_embeddings", *cfg.CONDITIONING_EDGES],
            cfg.GENERATE_WALK: ["agent_frame", "text_frame", "user_audio_codes"],
        }[walk]
        return GraphNode(
            name=cfg.LM_NODE, input_names=inputs,
            outputs=[GraphEdge(next_node=cfg.LM_NODE, name=name) for name in LM_LOOP_BACKS[walk]],
        )

    def _generate_walk(self, with_text: bool) -> GraphSection:
        lm = self._lm_node(cfg.GENERATE_WALK)
        # Each frame's agent codes stream to the codec partition, which decodes
        # them in chunks while the loop goes on.
        lm.outputs.append(StreamingGraphEdge(
            next_node=cfg.MIMI_DECODER_NODE, name="agent_frame", target_partition=cfg.CODEC_PARTITION,
        ))
        if with_text:
            # Each frame's text goes straight to the client: an accumulated client output is
            # sent only when the loop ends, after the worker has reused the frames' host buffers.
            lm.outputs.append(GraphEdge(next_node=EMIT_TO_CLIENT, name="text_frame", output_modality="text"))
        return Loop(name=cfg.DECODE_LOOP, section=lm, max_iters=cfg.MAX_TEMPORAL_FORWARDS, outputs=[])

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        encode = GraphNode(
            name=cfg.MIMI_ENCODER_NODE, input_names=["audio_inputs"],
            outputs=[GraphEdge(next_node=EMPTY_DESTINATION, name="user_audio_codes", persist=True)],
        )
        conditioning = Loop(
            name=cfg.CONDITIONING_LOOP, section=self._lm_node(cfg.CONDITIONING_WALK),
            max_iters=cfg.MAX_TEMPORAL_FORWARDS,
            outputs=[],
        )
        # Serial: with async scheduling on, a GH200 sweep showed no throughput
        # gain at 1-32 sessions and p95 decoder steps of 149-459 ms.
        decoder = GraphNode(
            name=cfg.MIMI_DECODER_NODE, input_names=["agent_frame"], consumes_stream=True,
            enable_async_scheduling=False,
            outputs=[GraphEdge(next_node=EMIT_TO_CLIENT, name="audio_output", output_modality="audio")],
        )
        return {
            cfg.ENCODE_USER_AUDIO_WALK: encode,
            cfg.CONDITIONING_WALK: conditioning,
            cfg.GENERATE_WALK: self._generate_walk(with_text=True),
            GENERATE_AUDIO_WALK: self._generate_walk(with_text=False),
            cfg.CODEC_WALK: decoder,
        }

    def get_partitions(self) -> list[PartitionDefinition]:
        return [
            PartitionDefinition(
                name=cfg.LM_PARTITION,
                graph_walks={cfg.ENCODE_USER_AUDIO_WALK, cfg.CONDITIONING_WALK, cfg.GENERATE_WALK, GENERATE_AUDIO_WALK},
            ),
            PartitionDefinition(name=cfg.CODEC_PARTITION, graph_walks={cfg.CODEC_WALK}),
        ]

    def get_partition_topology(self) -> PartitionTopology:
        # Chunks of stream_chunk_schedule, then stream_chunk_frames new frames, with no
        # overlap: the decoder keeps its own left context. The stream ends with the LM
        # partition, after its generate walk.
        return PartitionTopology(partitions=[cfg.LM_PARTITION, cfg.CODEC_PARTITION], connections=[
            Connection(
                from_partition=cfg.LM_PARTITION, to_partition=cfg.CODEC_PARTITION, edge_name="agent_frame",
                chunk_policy_factory=lambda: ScheduledLeftContextChunkPolicy(
                    schedule=self.stream_chunk_schedule, chunk=self.stream_chunk_frames, left_context=0),
            ),
        ])

    # ------------------------------------------------------------------
    # Model ABC: request I/O (data worker)
    # ------------------------------------------------------------------

    def load_audio(self, filepath: str, device: str) -> TensorAndMetadata:
        """Decode at 24 kHz and keep channel 0, not a downmix ([PP] models/lm.py:121-129; offline.py:259)."""
        # Outside the try: a missing FFmpeg runtime fails here and is a server fault (500).
        from torchcodec.decoders import AudioDecoder

        limit_seconds = cfg.MAX_USER_AUDIO_SAMPLES / cfg.SAMPLE_RATE
        too_long = (f"PersonaPlex user audio is longer than {limit_seconds:.1f} s, the most "
                    f"{cfg.MAX_TEMPORAL_FORWARDS} temporal forwards can hold")
        try:
            decoder = AudioDecoder(filepath, sample_rate=cfg.SAMPLE_RATE)
            # Bound the upload before decoding it: a small compressed file can hold hours.
            header = decoder.metadata.duration_seconds_from_header
            if header is not None and header > limit_seconds:
                raise ValueError(f"{too_long} ({header:.1f} s)")
            # Headers can be absent or wrong, so decode at most one frame past the limit.
            stop = (cfg.MAX_USER_AUDIO_SAMPLES + cfg.FRAME_SIZE) / cfg.SAMPLE_RATE
            samples = decoder.get_samples_played_in_range(0.0, stop).data
        except RuntimeError as exc:
            # torchcodec reports undecodable bytes as RuntimeError; the data worker maps
            # ValueError to a 400. The message omits the server-side upload path.
            raise ValueError("PersonaPlex cannot decode the uploaded audio") from exc
        if samples.dim() != 2 or samples.shape[0] < 1:
            raise ValueError("PersonaPlex cannot decode the uploaded audio")
        if samples.shape[-1] > cfg.MAX_USER_AUDIO_SAMPLES:
            raise ValueError(too_long)
        audio = samples[0].to(torch.float32)
        return TensorAndMetadata(
            data=audio,
            metadata=dict(sample_rate=cfg.SAMPLE_RATE, num_channels=1, source_channels=int(samples.shape[0]),
                          num_samples=int(audio.shape[-1])),
        )

    def _ensure_tokenizer(self):
        if self.tokenizer is None:
            import sentencepiece
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(self.model_path_hf, TEXT_TOKENIZER_NAME, cache_dir=self.cache_dir)
            self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=path)
        return self.tokenizer

    def _voice_dir(self) -> str | None:
        """``voice_dir``, or the repo's extracted ``voices.tgz`` when unset (not in dummy mode)."""
        if self.voice_dir is None and not self.skip_weight_loading:
            self.voice_dir = str(extract_voice_presets(self._download(VOICES_ARCHIVE)))
        return self.voice_dir

    def warmup_preprocess(self) -> None:
        """Fetch the tokenizer and voice presets before the first request."""
        if self.skip_weight_loading:
            return
        self._ensure_tokenizer()
        self._voice_dir()

    def get_voices(self) -> list[str] | None:
        """Preset names for ``GET /v1/audio/voices``; never downloads (runs in the API process)."""
        voice_dir = self.voice_dir
        if voice_dir is None and not self.skip_weight_loading:
            from huggingface_hub import try_to_load_from_cache

            archive = try_to_load_from_cache(self.model_path_hf, VOICES_ARCHIVE, cache_dir=self.cache_dir)
            voice_dir = Path(archive).parent / "voices" if isinstance(archive, str) else None
        if voice_dir is None or not Path(voice_dir).is_dir():
            return None
        return sorted(path.stem for path in Path(voice_dir).glob("*.pt")) or None

    @staticmethod
    def wrap_with_system_tags(text: str) -> str:
        """[PP] offline.py:83-90."""
        cleaned = text.strip()
        if cleaned.startswith(cfg.SYSTEM_TAG) and cleaned.endswith(cfg.SYSTEM_TAG):
            return cleaned
        return f"{cfg.SYSTEM_TAG} {cleaned} {cfg.SYSTEM_TAG}"

    @staticmethod
    def _validate_sampling(kwargs: dict) -> None:
        for name in ("temp_text", "temp_audio"):
            value = kwargs.get(name)
            if value is None:
                continue
            try:
                # float() of a huge JSON integer overflows; that is still the client's error
                finite = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite or value < 0:
                raise ValueError(f"PersonaPlex {name} must be a finite number >= 0, got {value!r}")
        for name in ("topk_text", "topk_audio"):
            value = kwargs.get(name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"PersonaPlex {name} must be an integer >= 1, got {value!r}")
        if kwargs.get("greedy") is not None and not isinstance(kwargs["greedy"], bool):
            raise ValueError(f"PersonaPlex greedy must be a boolean, got {kwargs['greedy']!r}")

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        **kwargs,
    ) -> ProcessPromptOutput:
        """Validate the request and build the conditioning tensors.

        Request checks run on the data worker (here and in ``load_audio``), where
        a ValueError becomes a 400 before any GPU work; the conductor-side checks
        in ``walk_plan`` repeat the context budget as a backstop.
        """
        if "audio" not in output_modalities or not set(output_modalities) <= {"audio", "text"}:
            raise ValueError(f"PersonaPlex outputs audio (optionally with text); got {output_modalities}")
        audio = (tensors or {}).get("audio_inputs") or []
        if "audio" not in input_modalities or len(audio) != 1:
            raise ValueError("PersonaPlex needs exactly one user audio input (24 kHz; channel 0 is used)")
        num_samples = int(audio[0].shape[-1])
        if num_samples == 0:
            raise ValueError("PersonaPlex user audio is empty")
        self._validate_sampling(kwargs)
        if prompt and kwargs.get("text_prompt") is not None:
            raise ValueError("give the persona as the prompt or as model_kwargs['text_prompt'], not both")
        persona = prompt if prompt else kwargs.get("text_prompt", cfg.DEFAULT_TEXT_PROMPT)
        if not isinstance(persona, str) or not persona.strip():
            # The reference would iterate None for an empty prompt and fail ([PP] offline.py:241-243).
            raise ValueError("PersonaPlex persona text prompt must be non-empty")
        preset = load_voice_preset(resolve_voice_path(self._voice_dir(), kwargs.get("voice")),
                                   dim=self.lm_config.dim)
        tokens = list(self._ensure_tokenizer().encode(self.wrap_with_system_tags(persona)))
        if not tokens:
            raise ValueError("PersonaPlex persona text prompt tokenized to nothing")
        persona_tokens = torch.tensor(tokens, dtype=torch.long)
        if persona_tokens.min() < 0 or persona_tokens.max() >= cfg.TEXT_CARD:
            raise ValueError("persona tokens fall outside the 32000-token text vocabulary")
        user_frames = math.ceil(num_samples / cfg.FRAME_SIZE)
        cfg.validate_context_budget(
            voice_embeddings=preset.num_embeddings, text_tokens=len(tokens), user_frames=user_frames,
        )
        conditioning = preset.num_embeddings + 2 * cfg.SILENCE_FRAMES + len(tokens)
        built = conditioning_edges(preset.num_embeddings, tokens, preset.cache.cpu().long())
        return ProcessPromptOutput({
            "voice_embeddings": [preset.embeddings],
            **{name: [tensor] for name, tensor in built.items()},
        }, {
            "state_layout": self._state_layout(),
            LOOP_FRAMES_KWARG: {cfg.CONDITIONING_LOOP: conditioning, cfg.DECODE_LOOP: user_frames},
        })

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        growth = ((cfg.CONDITIONING_WALK, cfg.CONDITIONING_LOOP), (cfg.GENERATE_WALK, cfg.DECODE_LOOP),
                  (cfg.GENERATE_AUDIO_WALK, cfg.DECODE_LOOP))
        return {cfg.LM_KV: {cfg.KV_LABEL: KVLabel(growth=growth)}}

    def request_kwargs(self) -> frozenset[str]:
        # max_output_tokens is not read: the user audio fixes the length
        return REQUEST_KWARGS

    def get_loop_caps(self, **model_kwargs) -> dict[str, int]:
        # Each loop runs exactly this many frames, and the runtime ends it at its cap (no stop check reads a row).
        return dict(model_kwargs.get(LOOP_FRAMES_KWARG) or {})

    def postprocess(self, output: torch.Tensor, modality: str, request_kwargs: dict | None = None) -> bytes:
        """Audio: PCM16. Text: one frame's token as its SentencePiece piece ([PP] offline.py:286-295).

        Tokens 0-3 (EPAD/BOS/EOS/PAD) become empty bytes; NVIDIA's offline
        script logs them as labels instead.
        """
        del request_kwargs
        if modality == "audio":
            pcm = output.detach().cpu()
            if pcm.is_floating_point():
                pcm = (pcm.clamp(-1, 1) * 32767).to(torch.int16)
            return pcm.contiguous().numpy().tobytes()
        if modality == "text":
            if output.numel() != 1:
                raise ValueError(f"PersonaPlex emits one text token per frame, got shape {tuple(output.shape)}")
            token = int(output.reshape(-1)[0])
            if token <= cfg.TEXT_PAD_TOKEN_ID:
                return b""
            return self._ensure_tokenizer().id_to_piece(token).replace("▁", " ").encode("utf-8")
        raise ValueError(f"Unsupported PersonaPlex output modality: {modality!r}")

    # ------------------------------------------------------------------
    # Model ABC: forward-pass orchestration (conductor)
    # ------------------------------------------------------------------

    def get_max_output_tokens(self, **model_kwargs):
        # The input audio fixes the output length (one agent frame per user
        # frame), and process_prompt has already bounded it, so a client
        # max_output_tokens is ignored, as in Nemotron Duplex. Text frames carry
        # no conductor_new_token, so the conductor's cap never counts them.
        del model_kwargs
        return cfg.MAX_TEMPORAL_FORWARDS

    def get_node_precision(self, node_name: str) -> NodePrecision:
        return node_precision(node_name)

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        """Reference defaults ([PP] offline.py:363-374); ``greedy`` maps to temperature 0.

        An option sent as ``null`` is unset, as for the shared sampling parameters.
        """
        del input_modalities, output_modalities
        kw = model_kwargs or {}

        def option(name, default):
            value = kw.get(name)
            return default if value is None else value

        greedy = bool(option("greedy", False))
        return {
            cfg.TEXT_SAMPLER: SampleSettings(
                temperature=0.0 if greedy else float(option("temp_text", cfg.TEXT_TEMPERATURE)),
                top_k=int(option("topk_text", cfg.TEXT_TOP_K)), top_p=1.0,
            ),
            cfg.DEPTH_SAMPLER: SampleSettings(
                temperature=0.0 if greedy else float(option("temp_audio", cfg.AUDIO_TEMPERATURE)),
                top_k=int(option("topk_audio", cfg.AUDIO_TOP_K)), top_p=1.0,
            ),
        }

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        """LM: encode_user_audio -> conditioning -> generate[_audio]. Codec: its
        stream-fed walk, which ends when the decoder takes the stream's final chunk.

        Every step carries the request's counts, read off the upload's dims, so the
        decoder never emits past the input's length, whichever chunk comes last.
        """
        del input_modalities, model_kwargs
        audio = input_signals.get("audio_inputs") or []
        if len(audio) != 1:
            raise ValueError("PersonaPlex request is missing audio_inputs")
        num_samples = int(audio[0].dims[-1])
        budget = {"num_samples": num_samples, "num_user_frames": math.ceil(num_samples / cfg.FRAME_SIZE)}
        if partition_name == cfg.CODEC_PARTITION:
            return [WalkStep(cfg.CODEC_WALK, step_metadata=budget)]
        if partition_name != cfg.LM_PARTITION:
            raise ValueError(f"Unknown PersonaPlex partition: {partition_name!r}")
        # Backstops only: process_prompt rejected these on the data worker.
        for name in ("voice_embeddings", *cfg.CONDITIONING_EDGES):
            if len(input_signals.get(name) or []) != 1:
                raise ValueError(f"PersonaPlex request is missing {name}")
        # One LM iteration per voice embedding, silence frame and persona token.
        counts = {
            "num_voice_embeddings": int(input_signals["voice_embeddings"][0].dims[0]),
            "conditioning_frames": int(input_signals[cfg.CONDITIONING_EDGES[-1]][0].dims[0]),
            **budget,
        }
        counts["num_text_tokens"] = (
            counts["conditioning_frames"] - counts["num_voice_embeddings"] - 2 * cfg.SILENCE_FRAMES
        )
        if counts["num_text_tokens"] < 1:
            raise ValueError("PersonaPlex conditioning holds no persona tokens")
        cfg.validate_context_budget(
            voice_embeddings=counts["num_voice_embeddings"], text_tokens=counts["num_text_tokens"],
            user_frames=counts["num_user_frames"],
        )
        generate = cfg.GENERATE_WALK if "text" in output_modalities else GENERATE_AUDIO_WALK
        return [WalkStep(walk, step_metadata=counts)
                for walk in (cfg.ENCODE_USER_AUDIO_WALK, cfg.CONDITIONING_WALK, generate)]

    # ------------------------------------------------------------------
    # Model ABC: submodules
    # ------------------------------------------------------------------

    def get_submodule(
        self, node_name: str, device="cpu", tp_group=None, precision: NodePrecision = NodePrecision(None),
    ) -> torch.nn.Module | None:
        # single GPU; submodules load in their own dtypes, and the worker applies a deployment's
        # `nodes.<name>.precision` after load
        del tp_group, precision
        if self.skip_weight_loading:
            return None
        if node_name not in self._submodule_cache:
            self._submodule_cache[node_name] = self._create_submodule(node_name, device)
        return self._submodule_cache[node_name]

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.model_path_hf, filename, cache_dir=self.cache_dir)

    def _create_submodule(self, node_name: str, device) -> torch.nn.Module:
        """Load one node from the gated checkpoint."""
        from .submodules import LMSubmodule, MimiDecoderSubmodule, MimiEncoderSubmodule

        if node_name == cfg.LM_NODE:
            from .weights import build_lm, iter_lm_checkpoint

            path = self._download(LM_CHECKPOINT_NAME)
            lm = build_lm(self.lm_config, iter_lm_checkpoint(path, device=device), device=device)
            logger.info("Loaded PersonaPlex LM from %s", path)
            return LMSubmodule(lm, max_batch_size=self.max_batch_size)
        if node_name in (cfg.MIMI_ENCODER_NODE, cfg.MIMI_DECODER_NODE):
            from safetensors.torch import load_file

            from .components.mimi import load_mimi_codec

            # Separate instances per node, like Wan2.2's VAEs; NVIDIA's other_mimi is omitted:
            # offline.py discards its outputs ([PP] offline.py:101,108,120).
            codec = load_mimi_codec(load_file(self._download(MIMI_CHECKPOINT_NAME)), device=device)
            if node_name == cfg.MIMI_ENCODER_NODE:
                return MimiEncoderSubmodule(codec)
            decoder = MimiDecoderSubmodule(codec, max_batch_size=self.max_batch_size)
            declared = next(a for a in self.declare_state() if a.name == cfg.MIMI_STATE).entry.tensors
            loaded = decoder.incremental.state_blocks()
            if {name: (tuple(t.shape), t.dtype) for name, t in declared.items()} != loaded:
                raise ValueError("the loaded Mimi decoder's stream state does not match the mimi_state blocks declared")
            return decoder
        raise ValueError(f"PersonaPlex has no node {node_name!r}")
