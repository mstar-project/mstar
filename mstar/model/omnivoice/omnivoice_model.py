"""OmniVoice: massively multilingual zero-shot TTS by masked diffusion.

Two graph walks:

``encode_reference``
    Codec-encode the cloning reference once per request; the tokens persist
    from this walk into the generation walk rather than being re-encoded at
    every diffusion step.  Cloning requests only.

``speech_gen`` / ``speech_gen_clone``
    ``Loop(backbone) -> code2wav -> client``.  Separate walks per mode so the
    backbone's ``input_names`` are exact rather than carrying an empty
    reference edge through the non-cloning path — wan22's T2V/I2V split.

What M* adds over running the reference's own server: several requests share a
diffusion step, and every decoding knob stays per-request.  ``num_step``,
``guidance_scale``, ``duration`` and ``instruct`` ride ``step_metadata`` and are
resolved once per request, so two callers can ask for 16 and 32 steps in the
same batch.  A fixed-pipeline port has to pick one value for the whole server.
"""

import logging
import math
import os
from typing import Any

import numpy as np
import torch

from mstar.communication.tensors import NameToTensorList
from mstar.engine.precision import NodePrecision
from mstar.engine.state import Array, Attend, Block, Entry, Read, TensorType
from mstar.graph.base import (
    GraphEdge,
    GraphNode,
    GraphSection,
    Loop,
    Sequential,
    TensorPointerInfo,
)
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.model.base import Model, ProcessPromptOutput, WalkStep
from mstar.model.omnivoice.components.backbone import (
    OmniVoiceBackbone,
    assert_flashinfer_api,
    assert_flashinfer_patched,
)
from mstar.model.omnivoice.components.codec import load_codec, post_process
from mstar.model.omnivoice.components.text import (
    build_prefix,
    resolve_instruct,
    resolve_language,
)
from mstar.model.omnivoice.config import OmniVoiceConfig
from mstar.model.omnivoice.submodules import (
    BACKBONE_ATTN,
    BACKBONE_TOKENS,
    TARGET_LEN,
    UNMASK_LOOP_NAME,
    OmniVoiceBackboneSubmodule,
    OmniVoiceCode2WavSubmodule,
    OmniVoiceRefEncoderSubmodule,
)
from mstar.model.submodule_base import NodeSubmodule

logger = logging.getLogger(__name__)

# Every model_kwargs key a request may carry. The speech adapter maps the
# OpenAI ``voice`` onto ``instruct``.
REQUEST_KWARGS = frozenset({
    "num_step", "guidance_scale", "t_shift", "layer_penalty_factor", "position_temperature",
    "class_temperature", "postprocess_output", "pad_duration", "fade_duration",
    "speed", "duration", "language", "instruct", "ref_text", "denoise",
})


def _number(kwargs: dict, key: str, default: float, rule: str = "", ok=None) -> float:
    """``kwargs[key]`` as a finite JSON number satisfying ``ok``; ``default`` when absent."""
    value = kwargs.get(key)
    if value is None:
        return float(default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number{' ' + rule if rule else ''}; got {value!r}")
    if ok is not None and not ok(value):
        raise ValueError(f"{key} must be {rule}; got {value!r}")
    return float(value)


def _flag(kwargs: dict, key: str, default: bool) -> bool:
    value = kwargs.get(key)
    if value is None:
        return default
    # 0 and 1 as well: JSON clients send them for booleans
    if isinstance(value, str) or value not in (True, False):
        raise ValueError(f"{key} must be true or false; got {value!r}")
    return bool(value)


def _text(kwargs: dict, key: str) -> str | None:
    value = kwargs.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{key} must be a non-empty string; got {value!r}")
    return value


def resolve_step_knobs(kwargs: dict, defaults) -> dict:
    """The per-request unmask knobs, validated; ValueError names the bad one
    (``output_shaping`` checks the output knobs)."""
    num_step = kwargs.get("num_step", defaults.num_step)
    # past the unmask loop's max_iters, the conductor refuses it (get_loop_caps)
    if isinstance(num_step, bool) or not isinstance(num_step, int) or num_step < 1:
        raise ValueError(f"num_step must be an integer >= 1; got {num_step!r}")
    return {
        "num_step": num_step,
        # 0 disables CFG
        "guidance_scale": _number(kwargs, "guidance_scale", defaults.guidance_scale),
        "t_shift": _number(kwargs, "t_shift", defaults.t_shift, "> 0", lambda v: v > 0),
        "layer_penalty_factor": _number(kwargs, "layer_penalty_factor", defaults.layer_penalty_factor),
        # 0 is argmax / no Gumbel noise
        "position_temperature": _number(
            kwargs, "position_temperature", defaults.position_temperature, ">= 0", lambda v: v >= 0
        ),
        "class_temperature": _number(
            kwargs, "class_temperature", defaults.class_temperature, ">= 0", lambda v: v >= 0
        ),
    }


# Request kwarg: a clone's reference RMS, the level ``postprocess`` matches
REF_RMS_KEY = "output_ref_rms"

# The longest silence pad, or fade, a request may ask for at each end, in seconds
MAX_SHAPING_SECONDS = 10.0


def output_shaping(kwargs: dict) -> dict:
    """The request's output-shaping kwargs as ``post_process`` takes them.
    ``process_prompt`` reads them too, so a bad value fails the request before
    it generates."""
    shaping = {"enabled": _flag(kwargs, "postprocess_output", True)}
    for key in ("pad_duration", "fade_duration"):
        shaping[key] = _number(
            kwargs, key, 0.1, f"in [0, {MAX_SHAPING_SECONDS:g}] seconds", lambda v: 0 <= v <= MAX_SHAPING_SECONDS,
        )
    return shaping


class OmniVoiceModel(Model):
    """k2-fsa/OmniVoice."""

    ENCODE_REFERENCE_WALK = "encode_reference"
    SPEECH_GEN_WALK = "speech_gen"
    SPEECH_GEN_CLONE_WALK = "speech_gen_clone"

    UNMASK_LOOP_NAME = UNMASK_LOOP_NAME
    # The canvas length process_prompt settles (it needs the tokenizer and the
    # duration estimator), which reaches the backbone as step metadata, and a
    # clone's reference level, which `postprocess` matches.
    INTERNAL_KWARGS = (TARGET_LEN, REF_RMS_KEY)

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        skip_weight_loading: bool = False,
        **kwargs,
    ):
        # Point a deployment at a mounted checkpoint instead of the Hub: the
        # registry entry names the public k2-fsa weights, but a fine-tune of
        # the same architecture is served from a local volume just as often.
        # _refresh_checkpoint_defaults is what catches a fine-tune whose
        # config actually diverged. Documented in
        # docs/mintlify/environment_variables.mdx#models.
        self.model_path_hf = os.environ.get("MSTAR_OMNIVOICE_MODEL_PATH") or model_path_hf
        self.cache_dir = cache_dir
        self.config = OmniVoiceConfig()
        # Uploads decode at the Higgs-Audio-v2 codec's rate, not 16 kHz: a 16 kHz
        # reference would not error, it would clone a voice pitched and paced wrong.
        self.AUDIO_INPUT_RATE = self.config.sample_rate
        if "backbone_graphs" in kwargs:
            self.config.backbone_graphs = bool(kwargs["backbone_graphs"])
        self.skip_weight_loading = skip_weight_loading

        # Loaded lazily on the data worker so construction never hits the
        # network; the compute workers never touch either.
        self.tokenizer = None
        self._duration_estimator = None

        self._submodule_cache: dict[str, NodeSubmodule | None] = {}
        self._codec: torch.nn.Module | None = None
        self._codec_hop: int | None = None

    # ------------------------------------------------------------------
    # Model ABC: structure
    # ------------------------------------------------------------------

    def declare_state(self) -> list[Array]:
        """The backbone's tokens within one unmask step; nothing else, since every node here is stateless.

        There is deliberately no KV cache.  The canvas is rewritten each
        iteration and attention is bidirectional, so the prefix attends *into*
        the region that changed and its hidden states change with it — nothing
        computed at step k is valid at step k+1.  Sampling is not a declared
        sampler either: the reveal picks cells by confidence rank across the
        whole canvas rather than drawing one token per position.
        """
        body = self.config.backbone
        t = TensorType((body.num_key_value_heads, body.head_dim), dtype=getattr(torch, self.config.load_dtype), shard=0)
        return [Array(
            BACKBONE_TOKENS, nodes={"backbone"}, layers=frozenset(range(body.num_hidden_layers)),
            entry=Entry({"k": t, "v": t}), max_len=0,
            reads={BACKBONE_ATTN: Read(mask=Block(), op=Attend(q_heads=body.num_attention_heads))},
        )]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        return {BACKBONE_ATTN: {"max_segments_per_request": 2}}  # the conditional and unconditional documents

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        encode_reference = GraphNode(
            name="ref_encoder",
            input_names=["ref_audio_inputs"],
            outputs=[
                GraphEdge(
                    next_node=EMPTY_DESTINATION,
                    name="ref_audio_tokens",
                    persist=True,
                ),
            ],
        )
        return {
            self.ENCODE_REFERENCE_WALK: encode_reference,
            self.SPEECH_GEN_WALK: self._build_speech_walk(clone=False),
            self.SPEECH_GEN_CLONE_WALK: self._build_speech_walk(clone=True),
        }

    def _build_speech_walk(self, clone: bool) -> GraphSection:
        """Unmask loop, then codec decode.

        The prefix edges are inputs to the loop rather than loop-carried: they
        are constant for the request, and the conductor re-injects external
        inputs at the start of each iteration.
        """
        backbone_inputs = [
            "prefix_ids",
            "prefix_audio_mask",
            "audio_tokens",
            "step_index",
        ]
        if clone:
            # Only the cloning walk carries this edge, so the non-cloning walk
            # does not wait on an input that will never arrive. The backbone
            # appends these tokens to the prefix — the canvas layout is
            # [style | text | ref | target], so the reference goes last.
            backbone_inputs.insert(2, "ref_audio_tokens")

        unmask_loop = Loop(
            name=UNMASK_LOOP_NAME,
            section=GraphNode(
                name="backbone",
                input_names=backbone_inputs,
                outputs=[
                    GraphEdge(next_node="backbone", name="audio_tokens"),
                    GraphEdge(next_node="backbone", name="step_index"),
                ],
                enable_async_scheduling=True,
            ),
            # Ceiling only; each request's num_step is the loop's cap.
            max_iters=self.config.generation.max_num_step,
            outputs=[
                # Matched by name against the section's loop-back edges: the
                # final iteration's canvas routes onward to the codec.
                GraphEdge(next_node="code2wav", name="audio_tokens"),
            ],
        )

        code2wav = GraphNode(
            name="code2wav",
            input_names=["audio_tokens"],
            outputs=[
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="audio_output",
                    output_modality="audio",
                ),
            ],
        )
        return Sequential([unmask_loop, code2wav])

    # ------------------------------------------------------------------
    # Model ABC: I/O
    # ------------------------------------------------------------------

    def _ensure_data_worker_assets(self):
        """Load the tokenizer and duration estimator on first use.

        The checkpoint's config is read here too. The data worker never builds
        a submodule, so it would otherwise keep this file's generation
        defaults while the compute workers run the checkpoint's, and
        ``process_prompt`` reads ``denoise`` from them.
        """
        if self.tokenizer is not None:
            return
        from transformers import AutoTokenizer

        from omnivoice.utils.duration import RuleDurationEstimator

        self._duration_estimator = RuleDurationEstimator()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path_hf, cache_dir=self.cache_dir
        )
        self._refresh_from_checkpoint_config()

    def warmup_preprocess(self) -> None:
        """Load the tokenizer and duration estimator in the preprocess worker at
        start-up, so the first request does not pay for them."""
        self._ensure_data_worker_assets()

    def _refresh_from_checkpoint_config(self) -> None:
        """Pull the checkpoint's config without loading any weights."""
        from transformers import AutoConfig

        # ``omnivoice`` resolves to the class the installed package registers
        # with AutoConfig; the checkpoint repo ships no code.
        try:
            config = AutoConfig.from_pretrained(
                self.model_path_hf, cache_dir=self.cache_dir,
                trust_remote_code=False,
            )
        except Exception as exc:  # noqa: BLE001
            # A config this loader cannot parse is not fatal on the data
            # worker: the defaults in config.py still produce valid requests,
            # and the compute worker reads the real thing when it loads the
            # weights.
            logger.warning(
                "OmniVoice: could not read the checkpoint config on the data "
                "worker (%s); using the defaults in config.py.", exc,
            )
            return
        self._refresh_checkpoint_defaults(config)

    def _estimate_target_tokens(
        self,
        text: str,
        ref_text: str | None,
        num_ref_audio_tokens: int | None,
        speed: float,
    ) -> int:
        """Target canvas length in codec frames.

        Without a reference the estimator still needs one to calibrate against,
        so the reference's own stand-in pair is used — a short English phrase
        and the frame count it occupies.
        """
        if num_ref_audio_tokens is None or not ref_text:
            ref_text = "Nice to meet you."
            num_ref_audio_tokens = 25
        est = self._duration_estimator.estimate_duration(
            text, ref_text, num_ref_audio_tokens
        )
        if speed != 1.0:
            est = est / speed
        return max(1, int(est))

    def max_input_files(self) -> dict[str, int]:
        # refused before the data worker decodes anything; process_prompt reads only one clip
        return {"audio": 1, "image": 0, "video": 0}

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        **kwargs,
    ) -> ProcessPromptOutput:
        """Validate, then build the canvas prefix on the data worker.

        Every malformed-request check runs here, before the tokenizer, so a
        bad knob is a 400 without any work; ``walk_plan`` repeats only the
        cheap step-knob checks.

        The prefix is built once and shipped, not rebuilt per iteration —
        tokenizing the text 32 times would be the dominant cost for a short
        utterance.
        """
        if not prompt:
            raise ValueError("OmniVoice requires a non-empty text prompt")
        if set(output_modalities) != {"audio"}:
            raise ValueError("OmniVoice generates audio only")
        resolve_step_knobs(kwargs, self.config.generation)
        speed = _number(kwargs, "speed", 1.0, "> 0", lambda v: v > 0)
        target_len = None
        if kwargs.get("duration") is not None:
            duration = _number(kwargs, "duration", 0.0, "> 0 (seconds)", lambda v: v > 0)
            target_len = self.config.target_tokens_for_seconds(duration)
            if target_len < 1:
                raise ValueError(
                    f"duration {duration}s is shorter than one codec frame ({1 / self.config.frame_rate:.3f}s)"
                )
        language = _text(kwargs, "language")
        instruct = _text(kwargs, "instruct")
        denoise = _flag(kwargs, "denoise", self.config.generation.denoise)
        output_shaping(kwargs)

        self._ensure_data_worker_assets()

        # The data worker keys loaded media by modality: an uploaded reference
        # arrives as "audio_inputs". It is re-emitted under the graph's own
        # edge name below so the node contract does not depend on that.
        ref_audio = (tensors or {}).get("audio_inputs")
        ref_text = _text(kwargs, "ref_text")
        if ref_audio and not ref_text:
            # The reference auto-transcribes with Whisper when ref_text is
            # missing. That is a second model on the serving path and a second
            # failure mode, so it is not in v1: the caller supplies the
            # transcript, or clones without one at reduced quality.
            raise ValueError(
                "Voice cloning needs ref_text alongside ref_audio. "
                "Auto-transcription is not served; transcribe the reference "
                "yourself and pass the text."
            )

        num_ref_tokens = None
        ref_waveform = None
        ref_rms = None
        if ref_audio:
            ref_waveform, ref_rms, ref_text = self._prepare_reference(
                ref_audio[0], ref_text
            )
            # Exact, not estimated: encode downsamples by a whole hop, so the
            # frame count follows from the sample count and the canvas length
            # can be settled before the GPU encode runs.
            hop = self._codec_hop_length()
            num_ref_tokens = int(ref_waveform.shape[-1]) // hop
            if num_ref_tokens < 1:
                raise ValueError(
                    f"Reference audio is shorter than one codec hop ({hop} samples)"
                )

        if target_len is None:
            target_len = self._estimate_target_tokens(
                prompt, ref_text, num_ref_tokens, speed
            )

        seconds = self.config.seconds_for_target_tokens(target_len)
        if seconds > self.config.max_target_seconds:
            # The reference splits past this point into crossfaded chunks. That
            # is a second graph walk and is not in v1, so the request is
            # rejected rather than silently truncated.
            raise ValueError(
                f"Requested speech is {seconds:.1f}s, over the {self.config.max_target_seconds:.0f}s "
                "single-canvas limit. Split the text and concatenate, or pass a "
                "shorter duration."
            )

        prefix_ids, prefix_audio_mask = build_prefix(
            tokenizer=self.tokenizer,
            text=prompt,
            num_audio_codebook=self.config.num_audio_codebook,
            language=resolve_language(language),
            instruct=resolve_instruct(instruct, prompt),
            ref_text=ref_text,
            # The reference tokens are not available on the data worker; the
            # ref_encoder walk supplies them, and the backbone appends them to
            # the prefix. The style span still has to know a reference is
            # coming, hence the flag.
            ref_audio_tokens=None,
            has_reference=bool(ref_audio),
            denoise=denoise,
        )

        out: NameToTensorList = {
            "prefix_ids": [prefix_ids],
            "prefix_audio_mask": [prefix_audio_mask],
        }
        metadata = {TARGET_LEN: target_len}
        if ref_audio:
            out["ref_audio_inputs"] = [ref_waveform]
            # The *original* RMS, measured before the level normalisation in
            # _prepare_reference: ``postprocess`` uses it to put the clone back
            # at the source's loudness, so a quiet reference yields quiet speech.
            metadata[REF_RMS_KEY] = float(ref_rms)
        return ProcessPromptOutput(out, metadata)

    def _prepare_reference(
        self, waveform: torch.Tensor, ref_text: str | None
    ) -> tuple[torch.Tensor, float, str | None]:
        """The reference conditioning the encoder expects, and its true level.

        A port of the CPU half of the reference's ``create_voice_clone_prompt``.
        Three steps, all of which the checkpoint was trained behind:

        - level: a reference quieter than RMS 0.1 is brought up to it, so the
          encoder always sees the same loudness. The *original* RMS is returned
          and `post_process` scales the clone back down by it; without the
          normalisation here the quiet reference would be attenuated twice.
        - silence: trimmed with the reference's own settings. Long-audio
          trimming is skipped because a user-supplied transcript would stop
          matching the audio.
        - transcript: punctuated, as the reference does.
        """
        from omnivoice.utils.audio import remove_silence
        from omnivoice.utils.text import add_punctuation

        audio = waveform.float()
        rms = float(audio.pow(2).mean().sqrt())
        if 0.0 < rms < 0.1:
            audio = audio * (0.1 / rms)

        flat = audio.reshape(1, -1)
        trimmed = remove_silence(
            flat.numpy(), self.config.sample_rate, mid_sil=200, lead_sil=100, trail_sil=200
        )
        # .float() because remove_silence round-trips through pydub and comes
        # back float64; the encoder is fed float32 everywhere else.
        trimmed = torch.as_tensor(trimmed).float().reshape(-1)
        if trimmed.numel() == 0:
            raise ValueError("Reference audio is empty after silence removal.")

        seconds = trimmed.numel() / self.config.sample_rate
        if seconds > 20.0:
            logger.warning(
                "OmniVoice: reference audio is %.1fs (>20s), which slows "
                "generation and degrades the clone; 3-10s is the sweet spot.",
                seconds,
            )
        return trimmed, rms, add_punctuation(ref_text) if ref_text else ref_text

    def _codec_hop_length(self) -> int:
        """The codec's hop, read from its config without loading the weights."""
        if self._codec is not None:
            return int(self._codec.config.hop_length)
        if self._codec_hop is not None:
            return self._codec_hop
        from transformers import AutoConfig

        from mstar.model.omnivoice.config import CODEC_SUBFOLDER

        cfg = AutoConfig.from_pretrained(
            self.model_path_hf, subfolder=CODEC_SUBFOLDER, cache_dir=self.cache_dir
        )
        self._codec_hop = int(cfg.hop_length)
        return self._codec_hop

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        # Backstops: process_prompt already rejected each of these.
        if not input_signals.get("prefix_ids") or TARGET_LEN not in model_kwargs:
            raise ValueError("OmniVoice requires a processed prompt (prefix_ids, target_len)")
        target_output = output_modalities[0] if output_modalities else "audio"
        if target_output != "audio":
            raise ValueError(
                f"OmniVoice only generates audio; got output modality {target_output!r}."
            )

        if input_signals.get("ref_audio_inputs"):
            walks = [self.ENCODE_REFERENCE_WALK, self.SPEECH_GEN_CLONE_WALK]
        else:
            walks = [self.SPEECH_GEN_WALK]

        # What the submodules read from ``request_info.step_metadata``.
        request = {
            # from process_prompt, which settles it on the data worker
            TARGET_LEN: int(model_kwargs[TARGET_LEN]),
            **resolve_step_knobs(model_kwargs, self.config.generation),
        }
        return [WalkStep(walk, step_metadata=request) for walk in walks]

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """No autocast anywhere: the backbone's fused flashinfer kernels need
        one dtype throughout (RMSNorm rejects autocast's mixed dtypes).

        No blanket dtype: the loader casts only the backbone's llm, audio
        embeddings and heads to ``load_dtype`` and leaves the codec (the
        reference's ``audio_tokenizer``, shared with the two codec nodes) fp32,
        since in float16 the DAC decoder underflows to silence.
        """
        if node_name not in ("backbone", "ref_encoder", "code2wav"):
            raise ValueError(f"Unknown OmniVoice node {node_name!r}")
        return NodePrecision(None, autocast=False)

    def get_loop_caps(self, **model_kwargs) -> dict[str, int]:
        # the loop ends on the request's own num_step, and is never speculated past it;
        # past the loop's max_iters the conductor refuses the request
        num_step = model_kwargs.get("num_step", self.config.generation.num_step)
        if isinstance(num_step, int) and not isinstance(num_step, bool) and num_step >= 1:
            return {UNMASK_LOOP_NAME: num_step}
        return {}

    def request_kwargs(self) -> frozenset[str]:
        return REQUEST_KWARGS

    def get_output_sample_rate(self, modality: str = "audio") -> int:
        return self.config.sample_rate

    def postprocess(
        self, output: torch.Tensor, modality: str, request_kwargs: dict | None = None, **kwargs,
    ) -> bytes:
        """The decoded waveform shaped as the reference does it (silence trim,
        level, fade and pad; ``post_process``), as raw PCM16 bytes the handler
        wraps in the requested container.

        This host work runs here, on the API side, rather than in the worker's
        code2wav step, where it held up the unmask loop of every other request.
        """
        if modality != "audio":
            raise ValueError(f"Unsupported modality for OmniVoice: {modality!r}")
        if output.numel() == 0:
            return b""
        kw = request_kwargs or {}
        waveform = output.detach().float().cpu().numpy().reshape(-1)
        if not np.isfinite(waveform).all():
            # code2wav poisons a canvas that still held MASK cells with NaN (see there)
            raise RuntimeError(
                "OmniVoice decoded a waveform that is not finite: its canvas still held masked cells "
                "at decode (the unmask loop ended early), or the codec itself produced NaN or inf."
            )
        waveform = post_process(
            waveform,
            config=self.config,
            # None means "no reference to match" and selects peak
            # normalisation instead; that is a different code path, not a
            # default value, so it must stay None rather than become 0.
            ref_rms=kw.get(REF_RMS_KEY),
            **output_shaping(kw),
        )
        return (np.clip(waveform, -1, 1) * 32767).astype(np.int16).tobytes()

    # ------------------------------------------------------------------
    # Model ABC: submodule loading
    # ------------------------------------------------------------------

    def get_submodule(
        self,
        node_name: str,
        device: str = "cpu",
        tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule | None:
        # tp_group / precision exist for interface parity:
        # OmniVoice declares no sharded nodes, and the weights load in the
        # checkpoint's own dtypes.
        if node_name in self._submodule_cache:
            return self._submodule_cache[node_name]
        submodule = self._create_submodule(node_name, device)
        self._submodule_cache[node_name] = submodule
        if submodule is not None:
            logger.info("Loaded OmniVoice submodule for node %s", node_name)
        return submodule

    def _get_codec(self, device: str) -> torch.nn.Module:
        if self._codec is None:
            self._codec = load_codec(self.model_path_hf, self.cache_dir).to(device)
            self.config.frame_rate = float(self._codec.config.frame_rate)
            self.config.sample_rate = int(self._codec.config.sample_rate)
        return self._codec

    def _create_submodule(self, node_name: str, device: str) -> NodeSubmodule | None:
        """Build one node from the checkpoint.

        Dummy mode returns None for every node, so the engines can run their
        graph without weights, GPU or network.
        """
        if self.skip_weight_loading:
            return None

        if node_name in ("ref_encoder", "code2wav"):
            codec = self._get_codec(device)
            if node_name == "ref_encoder":
                return OmniVoiceRefEncoderSubmodule(codec, self.config)
            return OmniVoiceCode2WavSubmodule(codec, self.config)

        if node_name == "backbone":
            # The checkpoint's own class owns the weight layout (a Qwen3 body
            # plus the audio embedding table and head); M* borrows the loaded
            # modules and drives them through its own graph. Loading through
            # the reference class is what keeps parity free — see
            # components/backbone.py.
            from omnivoice.models.omnivoice import OmniVoice

            fi = assert_flashinfer_api()
            dtype = getattr(torch, self.config.load_dtype)
            reference = OmniVoice.from_pretrained(
                self.model_path_hf,
                cache_dir=self.cache_dir,
                dtype=dtype,
            ).eval()
            self._refresh_checkpoint_defaults(reference.config)
            if self._codec is None and reference.audio_tokenizer is not None:
                # from_pretrained already built one (~800 MB fp32); a second
                # copy for the codec nodes would be pure waste on a shared GPU.
                self._codec = reference.audio_tokenizer.to(device)
                self.config.frame_rate = float(self._codec.config.frame_rate)
                self.config.sample_rate = int(self._codec.config.sample_rate)
            # Cast explicitly and verify. `dtype=` on from_pretrained does not
            # always reach every module, and a checkpoint whose config says
            # float32 can come back float32 -- which is exactly how the fused
            # RMSNorm ended up with float32 weights under float16 activations.
            # Cast the BACKBONE only. The reference never casts its codec:
            # from_pretrained(dtype=...) touches modules built during loading,
            # and audio_tokenizer is assigned afterwards, so upstream runs a
            # float32 codec against a float16 backbone. Casting the whole model
            # -- which an unqualified .to(dtype) does -- pushes the DAC decoder
            # into float16, where it underflows to digital silence: measured
            # peak 0 on a 3.32s output that should have peaked near full scale.
            reference = reference.to(device)
            reference.llm.to(dtype)
            reference.audio_embeddings.to(dtype)
            reference.audio_heads.to(dtype)
            actual = next(reference.llm.parameters()).dtype
            if actual != dtype:
                raise RuntimeError(
                    f"OmniVoice backbone loaded as {actual}, expected {dtype}. "
                    "The fused flashinfer kernels need one dtype throughout."
                )
            logger.info("OmniVoice loaded: backbone %s, codec %s", actual,
                        next(reference.audio_tokenizer.parameters()).dtype)
            # After .to(device): apply_flashinfer sizes its attention workspace
            # against model.device, and patching on CPU would allocate it there.
            fi.apply_flashinfer(reference, enable_cuda_graph=False)
            assert_flashinfer_patched(reference)
            # mstar's layer loop attends through its own resource, so the
            # reference's packed runner (a 128 MB workspace) is never used
            del reference._fi_runner
            backbone = OmniVoiceBackbone(reference).eval()
            return OmniVoiceBackboneSubmodule(backbone, self.config)

        return None

    # Sampling knobs a checkpoint may retune. Overridden from its config.json
    # when present; the values in config.py are only the fallback. Kept
    # separate from the architecture fields below, which are checked instead
    # of overridden.
    _GENERATION_OVERRIDES = (
        "num_step", "guidance_scale", "t_shift", "layer_penalty_factor",
        "position_temperature", "class_temperature", "denoise",
    )

    def _refresh_checkpoint_defaults(self, checkpoint_config) -> None:
        """Take the checkpoint's generation defaults; hard-fail on architecture drift.

        Two different things:

        - Generation knobs are a property of the checkpoint, so a fine-tune
          that was tuned at 16 steps is honoured rather than silently run at
          this file's 32. A per-request value in ``step_metadata`` still wins.
        - ``num_audio_codebook`` / ``audio_vocab_size`` / ``audio_mask_id``
          are not overridable. The unmask step indexes the audio table by
          codebook and drives the MASK class to -inf by id, so a checkpoint
          that moved either would run and quietly produce noise.
        """
        gen_config = getattr(checkpoint_config, "generation_config", None) or checkpoint_config
        for attr in self._GENERATION_OVERRIDES:
            value = getattr(gen_config, attr, None)
            if value is not None:
                setattr(self.config.generation, attr, value)

        for attr in ("num_audio_codebook", "audio_vocab_size", "audio_mask_id"):
            expected = getattr(self.config, attr)
            actual = getattr(checkpoint_config, attr, expected)
            if int(actual) != int(expected):
                raise ValueError(
                    f"OmniVoice checkpoint declares {attr}={actual}, but this "
                    f"integration is written against {expected}. The unmask "
                    "step's indexing depends on it; update config.py and the "
                    "parity test rather than overriding this."
                )
