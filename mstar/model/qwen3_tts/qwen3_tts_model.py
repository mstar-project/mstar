"""Qwen3-TTS model contract and two-partition streaming topology.

One class serves every 12 Hz checkpoint: 0.6B/1.7B CustomVoice (built-in
speakers, style instructions on 1.7B), 1.7B VoiceDesign (voice described by
an instruction) and 1.7B Base (voice cloned from reference audio). They share
one architecture: an autoregressive Talker predicts one 12 Hz codec frame per
step, group 0 from the Talker language model and groups 1-15 from a small
depth-wise CodePredictor, and the speech-tokenizer decoder turns those frames
into 24 kHz PCM. What differs is only the prefill conditioning, which is
derived from ``config.json`` (``Qwen3TTSModelConfig``), never from the
registry key.

Architecture (two asynchronous partitions):
    Talker     - text/voice prefill, then autoregressive 16-group codec frames
    RefEncoder - (Base) reference clip -> x-vector + codec frames, feeds the prefill
    Codec      - speech-tokenizer decoder producing PCM chunks, its state kept per stream

Streaming topology:
    Talker --[codec_tokens, ScheduledLeftContextChunkPolicy((1, 3, 8, 16), 25, 0)]--> Codec

Request state machine:
    Talker: talker_prefill | talker_prefill_clone -> talker_decode loop -> done on EOS/token limit
    Codec:  waits for streamed frames -> codec_chunk -> emits audio -> waits

This class runs in the API/conductor side. It owns request validation, graph
and partition declarations, walk plans, sampling defaults, and
lazy worker-side construction. Heavy weights are not loaded in ``__init__``.
"""

import contextlib
import hashlib
import importlib.metadata
import importlib.util
import inspect
import logging
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import PartitionDefinition
from mstar.engine.precision import NodePrecision, apply_precision, materialize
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
    Span,
    TensorType,
    Value,
)
from mstar.graph.base import (
    GraphEdge,
    GraphNode,
    GraphSection,
    Loop,
    Sequential,
    TensorPointerInfo,
)
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.model.audio_watermark import (
    AudioSealWatermarker,
    AudioWatermarkConfig,
    import_audioseal,
    watermark_geometry,
)
from mstar.model.base import (
    ClientChunk,
    KVLabel,
    Model,
    ProcessPromptOutput,
    TensorAndMetadata,
    WalkStep,
)
from mstar.model.components.lora.modules import PER_SEGMENT, LoraRoot
from mstar.model.qwen3_tts.config import (
    CHATML_ASSISTANT_PREFIX_TOKEN_IDS,
    CHATML_ASSISTANT_SUFFIX_TOKEN_IDS,
    CLONE_BUDGET_MARGIN,
    CLONE_BUDGET_S,
    CLONE_BUDGET_S_PER_TOKEN,
    CODE_PRED_SAMPLER,
    CODEC_STATE,
    LANGUAGE_ID_KEY,
    LENGTH_BUDGET_KEY,
    PROMPT_LAYOUT_KEY,
    REF_CLIP_KEY,
    REF_SAMPLES_KEY,
    SPEAKER_ID_KEY,
    TALKER_ATTN,
    TALKER_KV,
    TALKER_MIXED,
    TALKER_SAMPLER,
    TALKER_TEXT,
    WATERMARK_STATE,
    Qwen3TTSModelConfig,
    mono_samples,
)
from mstar.model.submodule_base import NodeSubmodule
from mstar.model.utils import load_generation_defaults
from mstar.streaming.chunk_policy import FixedChunkPolicy, ScheduledLeftContextChunkPolicy
from mstar.streaming.topology import CLIENT, ClientStreamLimits, Connection, PartitionTopology, StreamingGraphEdge


def clip_digest(clip: torch.Tensor) -> str:
    """Content key of a reference clip (its float32 samples), under which its conditioning is memoised."""
    samples = clip.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.blake2b(samples.numpy().tobytes(), digest_size=16).hexdigest()


logger = logging.getLogger(__name__)

# sampler knobs: plain or ``talker_<knob>`` for the Talker, ``code_predictor_<knob>`` for groups 1-15
SAMPLING_KNOBS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "penalize_prompt")
# deprecated HF-name prefix for the CodePredictor knobs
_DEPRECATED_CODE_PRED_PREFIX = "subtalker_"
_warned_deprecated: set[str] = set()


def _text(kwargs: dict[str, Any], name: str, default: str) -> str:
    """A string request knob; a non-string is a ValueError, never ``str()``."""
    value = kwargs.get(name, default)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string; got {value!r}")
    return value


def _flag(kwargs: dict[str, Any], name: str, default: bool) -> bool:
    """A boolean request knob; a non-bool is a ValueError, never truthiness."""
    value = kwargs.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false; got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------


def _resolve_model_metadata(repo_id: str, cache_dir: str | None) -> str:
    """Resolve only the files needed to construct config and tokenize input.

    The API and conductor processes do not need model tensors. Downloading a
    metadata-only snapshot here keeps them from allocating or transferring the
    multi-gigabyte checkpoint. Workers fetch the complete snapshot lazily from
    ``get_submodule``.
    """
    local_path = Path(repo_id)
    if local_path.is_dir():
        return str(local_path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "speech_tokenizer/config.json",
        ],
    )


@contextlib.contextmanager
def _transformers_v4_decorators():
    """Let qwen-tts' ``@check_model_inputs()`` (transformers 4.x) apply under 5.x.

    5.x takes the function directly; patched only while the module executes.
    """
    from transformers.utils import generic

    original = generic.check_model_inputs
    if "func" not in inspect.signature(original).parameters:
        yield
        return

    def check_model_inputs(func=None):
        return original(func) if func is not None else original

    generic.check_model_inputs = check_model_inputs
    try:
        yield
    finally:
        generic.check_model_inputs = original


def _adapt_tokenizer_module(module) -> None:
    """Fill in what transformers 5.x removed, on the private module only.

    The decoder config asks for the ``default`` RoPE (dropped from
    ``ROPE_INIT_FUNCTIONS``), and the mask builders renamed ``input_embeds``
    to ``inputs_embeds`` and dropped ``cache_position``. transformers 5.21
    made ``MimiModel.upsample`` and ``decoder_transformer`` read-only
    properties, which the encoder sets to ``None``; plain class attributes
    let it.
    """
    module.Qwen3TTSTokenizerV2Encoder.upsample = None
    module.Qwen3TTSTokenizerV2Encoder.decoder_transformer = None
    rope = module.ROPE_INIT_FUNCTIONS
    if "default" not in rope:
        def default_rope(config, device=None, seq_len=None, layer_type=None):
            del seq_len, layer_type
            head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
            return 1.0 / (config.rope_theta ** exponent), 1.0

        module.ROPE_INIT_FUNCTIONS = {**rope, "default": default_rope}

    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        builder = getattr(module, name)
        params = inspect.signature(builder).parameters
        if "input_embeds" in params:
            continue

        def adapted(*args, _builder=builder, _params=params, **kwargs):
            if "input_embeds" in kwargs:
                kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
            if "cache_position" not in _params:
                kwargs.pop("cache_position", None)
            return _builder(*args, **kwargs)

        setattr(module, name, adapted)


#: qwen-tts pins transformers==4.57.3, which most environments with other
#: extras cannot satisfy; only its source files are used, so its pins are skipped.
QWEN_TTS_INSTALL = 'uv pip install --no-deps "qwen-tts==0.1.1"'

#: Where transformers 5.21+ puts the flat Mimi checkpoint's encoder half (its
#: ``conversion_mapping`` for ``MimiModel``); the quantizer keeps its names.
_MIMI_NESTED_ENCODER = {
    "encoder.layers.": "encoder.encoder_seanet.layers.",
    "encoder_transformer.": "encoder.encoder_transformer.",
    "downsample.": "encoder.downsample.",
}


@lru_cache(maxsize=1)
def _load_qwen3_tts_codec_classes() -> tuple[type, type, type]:
    """Load only qwen-tts' 12 Hz speech-tokenizer modules.

    Returns the decoder config class, the decoder (codes -> waveform) and the
    encoder (waveform -> codes, used for voice-clone reference audio).

    ``qwen_tts.__init__`` eagerly imports its high-level inference package,
    which in turn imports the unrelated 25 Hz tokenizer and pysox.  Pysox
    probes for a system ``sox`` executable at import time and emits a warning
    even though the 12 Hz decoder used here never calls it. Load the two exact
    source files under an M*-private package name so their relative import
    works without executing those broad ``__init__`` files or claiming the
    public ``qwen_tts`` names in ``sys.modules``.
    """
    try:
        distribution = importlib.metadata.distribution("qwen-tts")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError(
            "Qwen3-TTS Codec requires the 'qwen-tts' package, installed "
            f"without its dependencies: {QWEN_TTS_INSTALL} (see "
            "docs/installation.rst)"
        ) from exc

    source_root = Path(distribution.locate_file(
        "qwen_tts/core/tokenizer_12hz"
    ))
    private_package = "_mstar_qwen3_tts_tokenizer_12hz"
    config_name = (
        f"{private_package}.configuration_qwen3_tts_tokenizer_v2"
    )
    model_name = f"{private_package}.modeling_qwen3_tts_tokenizer_v2"
    loaded_names = [private_package, config_name, model_name]

    package_spec = importlib.util.spec_from_file_location(
        private_package,
        source_root / "__init__.py",
        submodule_search_locations=[str(source_root)],
    )
    if package_spec is None:
        raise ImportError(f"Cannot load qwen-tts package from {source_root}")
    sys.modules[private_package] = importlib.util.module_from_spec(package_spec)

    def load_private_module(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load qwen-tts module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        config_module = load_private_module(
            config_name,
            source_root / "configuration_qwen3_tts_tokenizer_v2.py",
        )
        with _transformers_v4_decorators():
            model_module = load_private_module(
                model_name,
                source_root / "modeling_qwen3_tts_tokenizer_v2.py",
            )
        _adapt_tokenizer_module(model_module)
    except Exception:
        for name in loaded_names:
            sys.modules.pop(name, None)
        raise

    return (
        config_module.Qwen3TTSTokenizerV2DecoderConfig,
        model_module.Qwen3TTSTokenizerV2Decoder,
        model_module.Qwen3TTSTokenizerV2Encoder,
    )


# ---------------------------------------------------------------------------
# Checkpoint completeness
# ---------------------------------------------------------------------------

# Fused M* parameters and the per-shard checkpoint keys that feed them
# (mirrors ``LLAMA_STACKED_PARAMS`` in the loader).
_FUSED_SOURCES = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def _checkpoint_keys(checkpoint_dir: str | Path, prefix: str) -> set[str]:
    """Tensor names under ``prefix`` in a (possibly sharded) safetensors checkpoint."""
    import json

    from safetensors import safe_open

    root = Path(checkpoint_dir)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf-8") as f:
            names = json.load(f)["weight_map"].keys()
    else:
        with safe_open(str(root / "model.safetensors"), framework="pt") as f:
            names = list(f.keys())
    return {name.removeprefix(prefix) for name in names if name.startswith(prefix)}


def _expected_checkpoint_keys(module: torch.nn.Module) -> set[str]:
    """Checkpoint keys an M* module consumes: its state dict (parameters and
    persistent buffers), with fused projections expanded to their shards."""
    expected: set[str] = set()
    for name in module.state_dict():
        for fused, sources in _FUSED_SOURCES.items():
            if f".{fused}." in name:
                expected.update(name.replace(f".{fused}.", f".{source}.") for source in sources)
                break
        else:
            expected.add(name)
    return expected


def _load_buffers(
    module: torch.nn.Module,
    weights,
) -> set[str]:
    """Copy checkpoint tensors into the module's persistent buffers.

    ``load_hf_weights`` only fills parameters. Codec quantizers keep their
    codebooks in buffers (``embed_sum`` / ``cluster_usage``), so a checkpoint
    must be able to refill those too. Returns the buffer names it filled.
    """
    persistent = set(module.state_dict()) - set(dict(module.named_parameters()))
    buffers = {name: buf for name, buf in module.named_buffers() if name in persistent}
    loaded: set[str] = set()
    for name, tensor in weights:
        target = buffers.get(name)
        if target is None:
            continue
        target.copy_(tensor.to(device=target.device, dtype=target.dtype))
        loaded.add(name)
    return loaded


def _verify_checkpoint_coverage(
    module: torch.nn.Module,
    loaded: set[str],
    checkpoint_keys: set[str],
    component: str,
) -> None:
    """Fail startup on any state left uninitialized or any key left unused.

    Both directions matter: a missing key means random weights (or default
    buffers) would serve requests; an unused key means the checkpoint carries
    a component this port silently ignores (the 1.7B code predictor
    projection, or a quantizer codebook kept in buffers, for example).
    """
    expected = set(module.state_dict())
    missing = sorted(expected - loaded)
    if missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"{component} checkpoint did not initialize {len(missing)} "
            f"tensors: {preview}"
        )
    unused = sorted(
        key for key in checkpoint_keys - _expected_checkpoint_keys(module)
        if "rotary_emb" not in key
    )
    if unused:
        preview = ", ".join(unused[:8])
        raise RuntimeError(
            f"{component} checkpoint has {len(unused)} tensors this port does "
            f"not load: {preview}"
        )


# ---------------------------------------------------------------------------
# Model contract
# ---------------------------------------------------------------------------


_CODEC_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def codec_dtype(value: str | torch.dtype) -> torch.dtype:
    """The codec decoder dtype named by a deployment's ``codec_dtype``."""
    if isinstance(value, torch.dtype):
        return value
    try:
        return _CODEC_DTYPES[str(value)]
    except KeyError:
        raise ValueError(
            f"codec_dtype must be one of {sorted(_CODEC_DTYPES)}, got {value!r}"
        ) from None


class Qwen3TTSModel(Model):
    """Qwen3-TTS 12 Hz model contract (CustomVoice, VoiceDesign, Base).

    GPU computation is split into an autoregressive Talker partition and a
    streaming Codec partition. This class owns only model-level scheduling,
    prompt processing, configuration, and output encoding.
    """

    DECODE_LOOP = "talker_decode_loop"
    # the opt-in watermark, off unless ``model_kwargs`` turns it on (``__init__``)
    audio_watermark = AudioWatermarkConfig()
    # Streams the codec state pool holds (about 5 MiB each in float32); a
    # deployment sizes it with ``resources: {codec_state: {max_slots: ...}}``.
    MAX_CODEC_STREAMS = 256

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_path_hf = model_path_hf
        self.cache_dir = cache_dir
        # Server-init knob (deployment YAML ``model_kwargs``): the speech
        # codec decoder's dtype. float32 reproduces the reference decoder
        # bit for bit. bfloat16 is not faster on B300: cuDNN's heuristics run
        # several of its convs on a kernel without tensor cores.
        self.codec_dtype = codec_dtype(kwargs.get("codec_dtype", "float32"))
        # Server-init knob: opt-in AudioSeal watermark on the codec's output
        # (``mstar.model.audio_watermark``), marked inside the codec's step.
        # Checked here so a missing package fails the server at startup, not at
        # the first request. The stream state it declares is sized by its generator.
        self.audio_watermark = AudioWatermarkConfig.parse(kwargs.get("audio_watermark"))
        if self.audio_watermark.enabled:
            import_audioseal()
            self.watermark_geometry = watermark_geometry(self.audio_watermark)
        # Server-init knob: the 1.7B CodePredictor's depth loop as one persistent kernel on Hopper
        # (``mstar.model.qwen3_tts.components.depth_frame``). Its codes can differ from the loop's in the last bits.
        self.depth_kernel = bool(kwargs.get("depth_kernel", False))

        # The lightweight API-side object needs config and tokenizer only.
        self.local_dir = _resolve_model_metadata(model_path_hf, cache_dir)
        # Rejects unknown ``tts_model_type`` values; every supported variant
        # is handled below through the config's capability properties.
        self.config = Qwen3TTSModelConfig.from_pretrained(self.local_dir)
        # Server-init knobs: the codec's chunk ramp and steady chunk, in frames
        # (a bigger first chunk gives a client more audio to play while the
        # next one is made; a smaller one, earlier first audio).
        codec = self.config.codec
        if kwargs.get("codec_chunk_schedule") is not None:
            codec.chunk_schedule = tuple(int(n) for n in kwargs["codec_chunk_schedule"])
        if kwargs.get("codec_chunk_frames") is not None:
            codec.chunk_frames = int(kwargs["codec_chunk_frames"])
        if not codec.chunk_schedule or min(*codec.chunk_schedule, codec.chunk_frames) < 1:
            raise ValueError(
                f"codec_chunk_schedule {codec.chunk_schedule} and codec_chunk_frames {codec.chunk_frames} "
                "must be positive frame counts"
            )
        if self.audio_watermark.enabled and codec.samples_per_frame % self.watermark_geometry.hop:
            raise ValueError(
                f"audio_watermark marks whole frames of {self.watermark_geometry.hop} samples, which don't divide "
                f"the codec's {codec.samples_per_frame} samples per frame, so a stream would hold a partial frame "
                "between chunks"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.local_dir,
            cache_dir=cache_dir,
            fix_mistral_regex=True,
        )

        # Each worker asks only for nodes assigned to it. Cache the resulting
        # wrappers so Talker and Codec weights are materialized at most once.
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}

    def _ensure_full_snapshot(self) -> str:
        """Make all weight files available immediately before worker loading."""
        if (Path(self.local_dir) / "model.safetensors").is_file():
            return self.local_dir
        if Path(self.model_path_hf).is_dir():
            raise FileNotFoundError(
                f"No model.safetensors found in {self.model_path_hf}"
            )
        from huggingface_hub import snapshot_download

        self.local_dir = snapshot_download(
            repo_id=self.model_path_hf,
            cache_dir=self.cache_dir,
        )
        return self.local_dir

    # -----------------------------------------------------------------------
    # Model ABC: resources
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        """Talker paged KV with its read and positions, whether TTS EOS was fed, its two samplers, the Codec's
        per-stream decoder state, and with the watermark on, its per-stream generator caches.

        The CodePredictor's frame-local KV scratch is its ``DepthKV``'s (overwritten every step)."""
        from mstar.model.qwen3_tts.components.incremental_codec import codec_state_entry

        talker = self.config.talker
        # min_p is on where the checkpoint defaults it on, so that default is not refused
        defaults = self._generation_defaults()
        states = [
            Array(
                TALKER_KV, nodes={"Talker"}, layers=frozenset(range(talker.num_hidden_layers)),
                entry=KVEntry(heads=talker.num_key_value_heads, head_dim=talker.head_dim),
                max_len=talker.max_position_embeddings, positions=Positions(rope=Rope(theta=talker.rope_theta)),
                reads={TALKER_ATTN: Read(mask=Causal(), op=Attend(q_heads=talker.num_attention_heads))},
            ),
            Sampler(
                TALKER_SAMPLER, nodes={"Talker"}, vocab_size=talker.vocab_size, penalty=True,
                min_p=bool(defaults.get("min_p")),
            ),
            # groups 1-15 of each frame, the depth loop's draws
            Sampler(
                CODE_PRED_SAMPLER, nodes={"Talker"}, vocab_size=talker.code_predictor.vocab_size, penalty=False,
                min_p=bool(defaults.get("code_predictor_min_p")),
                draws=self.config.num_code_groups - 1,
            ),
            Value(TALKER_TEXT, nodes={"Talker"}, layers=frozenset({0}), entry=Entry({}, host={"eos_fed": bool})),
            Value(
                CODEC_STATE, nodes={"Codec"}, layers=frozenset({0}),
                entry=codec_state_entry(self.config.codec, self.codec_dtype),
            ),
        ]
        if self.audio_watermark.enabled:
            caches = Entry({"caches": TensorType((self.watermark_geometry.cache_size,), dtype=torch.float32)})
            states.append(Value(WATERMARK_STATE, nodes={"Codec"}, layers=frozenset({0}), entry=caches))
        return states

    def lora_roots(self) -> tuple[LoraRoot, ...]:
        """Per-request adapters on the Talker: every linear of its stack and the
        codec-group-0 head (one row per request: the last token's), named as the
        checkpoint does (``talker.*``) or as the Talker alone does. The text projection
        takes none: the prefill runs it in ``prepare_inputs``, outside the step. The CodePredictor's
        depth loop and the speaker / codec models are not served."""
        from mstar.model.qwen3_tts.components.talker import Qwen3TTSTalkerModel
        return (LoraRoot(
            node="Talker", build=lambda group: Qwen3TTSTalkerModel(self.config, comm_group=group),
            rows={"codec_head": PER_SEGMENT},
            exclude={"text_projection": "the prefill projects it in prepare_inputs, outside the planned step"},
        ),)

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        settings = {
            # Every checkpoint has two query heads per KV head: the CUDA-core
            # decode kernel wins, since the tensor-core one pads them to a tile
            TALKER_ATTN: {"decode_tensor_cores": False},
            # streams being decoded at once, + 1 for the pool's sink slot
            CODEC_STATE: {"max_slots": self.MAX_CODEC_STREAMS + 1},
        }
        if self.audio_watermark.enabled:
            settings[WATERMARK_STATE] = {"max_slots": self.MAX_CODEC_STREAMS + 1}
        return settings

    def validate_config_yaml(self, config: dict, config_path: str) -> None:
        """Refuse a watermark pool sized apart from the codec's: every codec step reads and writes both for each row,
        so a stream without a watermark slot would wait while its codec slot sat idle."""
        if not self.audio_watermark.enabled:
            return
        resources = config.get("resources") or {}
        slots = {
            label: int((resources.get(label) or {}).get("max_slots") or self.MAX_CODEC_STREAMS + 1)
            for label in (CODEC_STATE, WATERMARK_STATE)
        }
        if slots[CODEC_STATE] != slots[WATERMARK_STATE]:
            raise ValueError(
                f"{config_path}: resources.{CODEC_STATE} holds {slots[CODEC_STATE]} slots and "
                f"resources.{WATERMARK_STATE} {slots[WATERMARK_STATE]}, and with audio_watermark on they must match"
            )

    # -----------------------------------------------------------------------
    # Model ABC: walk graph declaration
    # -----------------------------------------------------------------------

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        """Declare prefill, autoregressive decode, and codec chunk walks.

        ``talker_input_embeds`` is the recurrent Talker edge. ``codec_tokens``
        crosses the asynchronous partition boundary and is buffered according
        to ``get_partition_topology`` before Codec is scheduled. Base
        checkpoints add a clone prefill (RefEncoder -> Talker) and a codec walk
        that also receives the reference frame count to trim.
        """
        def talker_prefill_node(input_names: list[str]) -> GraphNode:
            # Prefill seeds both recurrent paths: the embedding for the next
            # Talker step is persisted, while the first codec frame(s) start
            # the Talker-to-Codec stream.
            return GraphNode(
                name="Talker",
                input_names=input_names,
                outputs=[
                    GraphEdge(
                        next_node=EMPTY_DESTINATION,
                        name="talker_input_embeds",
                        persist=True,
                    ),
                    StreamingGraphEdge(
                        next_node="Codec",
                        name="codec_tokens",
                        target_partition="Codec",
                    ),
                ],
            )

        def codec_node(input_names: list[str]) -> GraphNode:
            # Codec is deliberately a separate walk/engine so waveform decoding
            # can overlap with subsequent Talker steps.
            return GraphNode(
                name="Codec",
                input_names=input_names,
                outputs=[
                    GraphEdge(
                        next_node=EMIT_TO_CLIENT,
                        name="audio_chunk",
                        output_modality="audio",
                    ),
                ],
            )

        # Each loop iteration predicts one complete 16-group codec frame and
        # feeds the summed codec embedding back into the next Talker step,
        # with the frame's text token from the client's ``text_in`` stream.
        talker_decode = Loop(
            name="talker_decode_loop",
            section=GraphNode(
                name="Talker",
                input_names=["talker_input_embeds", "text_in"],
                consumes_stream=True,
                outputs=[
                    GraphEdge(
                        next_node="Talker",
                        name="talker_input_embeds",
                    ),
                    StreamingGraphEdge(
                        next_node="Codec",
                        name="codec_tokens",
                        target_partition="Codec",
                    ),
                ],
            ),
            max_iters=self.config.talker.max_position_embeddings,
            outputs=[],
        )
        walks = {
            "talker_prefill": talker_prefill_node(list(self.PREFILL_INPUTS)),
            "talker_decode": talker_decode,
            "codec_chunk": codec_node(["codec_tokens"]),
        }
        if self.config.supports_reference_audio:
            ref_encoder = GraphNode(
                name="RefEncoder",
                input_names=list(self.REF_ENCODER_INPUTS),
                outputs=[
                    GraphEdge(next_node="Talker", name="speaker_embed"),
                    GraphEdge(next_node="Talker", name="ref_codes"),
                ],
            )
            walks["talker_prefill_clone"] = Sequential([
                ref_encoder,
                talker_prefill_node([*self.PREFILL_INPUTS, "speaker_embed", "ref_codes"]),
            ])
        return walks

    def get_combined_graph_walks(self) -> dict[str, dict[str, set[str]]]:
        # A prefill is the decode forward over a longer row (both emit one
        # frame per row), so a new prompt can ride the decode step instead of
        # a step of its own that every decode row waits behind.
        walks = {"talker_prefill", "talker_decode"}
        if self.config.supports_reference_audio:
            walks.add("talker_prefill_clone")
        return {"Talker": {TALKER_MIXED: walks}}

    # -----------------------------------------------------------------------
    # Asynchronous partitions and stream buffering
    # -----------------------------------------------------------------------

    def get_partitions(self) -> list[PartitionDefinition]:
        """Split autoregressive generation from independently scheduled audio."""
        talker_walks = {"talker_prefill", "talker_decode"}
        codec_walks = {"codec_chunk"}
        if self.config.supports_reference_audio:
            talker_walks.add("talker_prefill_clone")
        return [
            PartitionDefinition(
                name="Talker",
                graph_walks=talker_walks,
            ),
            PartitionDefinition(
                name="Codec",
                graph_walks=codec_walks,
            ),
        ]

    def get_partition_topology(self) -> PartitionTopology:
        """Feed the decode its text, and buffer codec frames in a ramp of
        chunks of new frames.

        ``text_in`` takes one text token per decode frame: the ones the
        prefill left (``text_stream_start``), then any the client appends. It
        keeps popping empty chunks once it ends, which the decode reads as TTS
        EOS and then TTS PAD; the loop ends on codec EOS.

        The first Codec invocation runs after ``chunk_schedule[0]`` frames so
        audio starts flowing early; chunks then grow to ``chunk_frames``. No
        chunk repeats earlier frames: the codec keeps its decoder state per
        stream (``CODEC_STATE``). Only an in-context clone's first chunk carries
        context, the reference tail primed into the stream.
        """
        codec = self.config.codec
        return PartitionTopology(
            partitions=["Talker", "Codec"],
            connections=[
                Connection(
                    from_partition=CLIENT,
                    to_partition="Talker",
                    edge_name="text_in",
                    chunk_policy_factory=lambda: FixedChunkPolicy(chunk_size=1, continue_after_done=True),
                    limits=ClientStreamLimits(max_items=self.config.talker.max_position_embeddings),
                ),
                Connection(
                    from_partition="Talker",
                    to_partition="Codec",
                    edge_name="codec_tokens",
                    chunk_policy_factory=lambda: ScheduledLeftContextChunkPolicy(
                        schedule=codec.chunk_schedule,
                        chunk=codec.chunk_frames,
                        left_context=0,
                    ),
                ),
            ],
        )

    # -----------------------------------------------------------------------
    # API preprocessing
    # -----------------------------------------------------------------------

    # Prompt templates of the reference ``qwen_tts`` inference wrapper. The
    # assistant wrapper is fixed at 3 + 5 tokens (``_check_chatml`` verifies it
    # on the host), which is how the text span is located inside the tokenized turn.
    ASSISTANT_TEMPLATE = "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    INSTRUCT_TEMPLATE = "<|im_start|>user\n{instruct}<|im_end|>\n"
    REFERENCE_TEMPLATE = "<|im_start|>assistant\n{text}<|im_end|>\n"
    # API tensors the Talker prefill consumes; the clone prefill adds the
    # RefEncoder's ``speaker_embed`` and ``ref_codes`` to them. The layout and
    # the speaker and language tags ride in step metadata.
    PREFILL_INPUTS = ("text_inputs",)
    # API tensors the RefEncoder consumes (the reference clip).
    REF_ENCODER_INPUTS = ("audio_inputs",)

    def max_input_files(self) -> dict[str, int]:
        return {"audio": 1}

    def load_audio(self, filepath: str, device: str) -> TensorAndMetadata:
        """Decode a reference clip to 24 kHz mono float32 (speaker encoder + codec rate)."""
        from mstar.model.components.audio_features import load_reference_clip

        rate = self.config.codec.input_sample_rate
        audio = load_reference_clip(filepath, rate, self.config.reference_max_seconds, self._check_reference_duration)
        return TensorAndMetadata(data=audio.to(device), metadata={"sample_rate": rate, "num_channels": 1})

    def _tokenize(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer(text, return_tensors="pt", padding=True)
        ids = encoded["input_ids"]
        if ids.ndim == 2:
            ids = ids[0]
        return ids.to(dtype=torch.long)

    def _resolve_speaker(self, kwargs: dict[str, Any]) -> tuple[str | None, int]:
        """Map ``voice``/``speaker`` onto a codec speaker tag (``-1`` = none).

        CustomVoice checkpoints carry named speakers and fall back to the
        default one. VoiceDesign and Base have none: the voice comes from the
        instruction or the reference audio, so naming one is an error rather
        than something to ignore silently.
        """
        requested = kwargs.get("speaker", kwargs.get("voice"))
        if requested is not None and (not isinstance(requested, str) or not requested):
            raise ValueError(f"voice must be a non-empty name; got {requested!r}")
        if requested is None:
            requested = self.config.default_speaker
            if requested is None:
                return None, -1
        elif not self.config.has_builtin_speakers:
            raise ValueError(
                f"Qwen3-TTS {self.config.tts_model_type} checkpoints have no "
                "built-in speakers; describe the voice with 'instruct' "
                "(VoiceDesign) or supply reference audio (Base) instead of 'voice'"
            )
        speaker = requested.lower()
        if speaker not in self.config.talker.spk_id:
            supported = ", ".join(sorted(self.config.talker.spk_id))
            raise ValueError(
                f"Unsupported Qwen3-TTS speaker {speaker!r}; supported: {supported}"
            )
        return speaker, self.config.talker.spk_id[speaker]

    def _resolve_language(self, kwargs: dict[str, Any], speaker: str | None) -> int:
        """Map ``language`` onto a codec language tag (``-1`` = automatic)."""
        language = _text(kwargs, "language", self.config.default_language).lower()
        dialect = (
            self.config.talker.spk_is_dialect.get(speaker, False)
            if speaker is not None
            else False
        )
        if dialect and language in {"auto", "chinese"}:
            language = str(dialect).lower()

        # Validate after applying the speaker's dialect. Otherwise a malformed
        # dialect mapping falls through ``dict.get(..., -1)`` below and silently
        # degrades to automatic language selection.
        if language != "auto" and language not in self.config.talker.codec_language_id:
            supported = ", ".join(
                ["auto", *sorted(self.config.talker.codec_language_id)]
            )
            raise ValueError(
                f"Unsupported Qwen3-TTS language {language!r}; supported: {supported}"
            )
        return self.config.talker.codec_language_id.get(language, -1)

    def _resolve_instruct(self, kwargs: dict[str, Any]) -> str:
        """Style/voice instruction; ``instructions`` is the OpenAI field name."""
        name = "instruct" if "instruct" in kwargs else "instructions"
        instruct = _text(kwargs, name, "").strip()
        if instruct and not self.config.supports_instruct:
            raise ValueError(
                f"Qwen3-TTS {self.config.tts_model_size} "
                f"{self.config.tts_model_type} does not support instructions"
            )
        if not instruct and self.config.requires_instruct:
            raise ValueError(
                "Qwen3-TTS VoiceDesign requires an 'instruct' describing the voice"
            )
        return instruct

    def _check_reference_duration(self, seconds: float) -> None:
        low, high = self.config.reference_min_seconds, self.config.reference_max_seconds
        if not low <= seconds <= high:
            raise ValueError(
                f"Qwen3-TTS reference clip is {seconds:.2f} s; it must be "
                f"between {low:g} and {high:g} s"
            )

    def _resolve_reference(
        self, kwargs: dict[str, Any], tensors: NameToTensorList | None, input_modalities: list[str],
    ) -> tuple[str, int]:
        """Voice-clone reference: (transcript, frames). ``frames == 0`` means x-vector only.

        Base needs exactly one reference clip. In-context cloning (the
        default) also needs the clip's transcript; ``x_vector_only_mode``
        drops both the transcript and the frames and conditions on the
        x-vector alone.
        """
        clips = (tensors or {}).get("audio_inputs", [])
        if not self.config.supports_reference_audio:
            if clips or "audio" in input_modalities:
                raise ValueError(
                    f"Qwen3-TTS {self.config.tts_model_type} does not take reference "
                    "audio; voice cloning needs a Base checkpoint"
                )
            return "", 0
        if len(clips) != 1:
            raise ValueError(
                "Qwen3-TTS Base clones a voice from exactly one reference clip "
                f"(got {len(clips)}); pass it as the request's audio input"
            )
        # Both modes run the speaker encoder over the whole clip.
        num_samples = mono_samples(clips[0])
        self._check_reference_duration(num_samples / self.config.codec.input_sample_rate)
        ref_text = _text(kwargs, "ref_text", "").strip()
        if _flag(kwargs, "x_vector_only_mode", False):
            return "", 0
        if not ref_text:
            raise ValueError(
                "Qwen3-TTS Base needs 'ref_text' (the reference clip's transcript) "
                "unless 'x_vector_only_mode' is set"
            )
        frames = self.config.codec.frames_for_samples(num_samples)
        if frames < 1:
            raise ValueError("Qwen3-TTS reference clip is empty")
        return ref_text, frames

    INTERNAL_KWARGS = (
        PROMPT_LAYOUT_KEY, SPEAKER_ID_KEY, LANGUAGE_ID_KEY, REF_CLIP_KEY, REF_SAMPLES_KEY, LENGTH_BUDGET_KEY,
    )
    LENGTH_KWARGS = ("max_output_tokens", "max_new_tokens")

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        **kwargs: Any,
    ) -> ProcessPromptOutput:
        """Validate a request against the checkpoint variant and tokenize it.

        Produces the ``PREFILL_INPUTS`` tensors. ``text_inputs`` is the
        optional instruction turn, the assistant turn and (in-context clone)
        the reference transcript turn, all in the reference ChatML templates.
        The metadata carries, as host values for the prefill's step metadata,
        ``PROMPT_LAYOUT_KEY`` ``[instruct_len, text_len, stream_text,
        ref_text_len, ref_frames]``, the codec speaker and language tags, and
        a clone's ``REF_CLIP_KEY`` digest, ``REF_SAMPLES_KEY`` sample count and
        ``LENGTH_BUDGET_KEY`` frame budget (none for live text). ``stream_text`` follows the
        reference default per variant (whole text in the prefill for
        CustomVoice and VoiceDesign, one token per frame for Base) unless the
        request sets ``non_streaming_mode``. An in-context clone's
        ``stream_lead_items`` reports the reference frames that lead the codec
        stream: the first chunk's context, never audio of their own.
        ``text_in`` is the first chunk of the decode's text stream: the text
        tokens the prefill leaves, one item each.
        """
        # a leading newline would merge with the template's "assistant\n" into one token,
        # changing the ChatML prefix the text span is sized from; it carries no speech
        prompt = (prompt or "").lstrip()
        if not prompt:
            raise ValueError("Qwen3-TTS requires a non-empty text prompt")
        if "audio" in input_modalities and not self.config.supports_reference_audio:
            raise ValueError(
                f"Qwen3-TTS {self.config.tts_model_type} does not take reference "
                "audio; voice cloning needs a Base checkpoint"
            )
        allowed = {"text", "audio"} if self.config.supports_reference_audio else {"text"}
        if "text" not in input_modalities or not set(input_modalities) <= allowed:
            raise ValueError(
                "Qwen3-TTS currently supports text input only"
                + (" (plus one reference clip for Base)" if self.config.supports_reference_audio else "")
            )
        if set(output_modalities) != {"audio"}:
            raise ValueError("Qwen3-TTS supports audio output only")

        speaker, speaker_id = self._resolve_speaker(kwargs)
        language_id = self._resolve_language(kwargs, speaker)
        instruct = self._resolve_instruct(kwargs)
        ref_text, ref_frames = self._resolve_reference(kwargs, tensors, input_modalities)
        stream_text = not _flag(
            kwargs, "non_streaming_mode", self.config.default_non_streaming_mode,
        )
        if "text_in" in kwargs.get("open_streams", ()) and not (stream_text and not ref_frames):
            # the prefill pairs the whole text (non-streaming) or the clone's
            # reference frames with it, so no text can follow the opening
            raise ValueError(
                "Qwen3-TTS takes live text only with non_streaming_mode: false and no "
                "in-context clone (x_vector_only_mode for Base); send the whole text in "
                "a one-shot call instead"
            )

        assistant_ids = self._tokenize(self.ASSISTANT_TEMPLATE.format(text=prompt))
        wrapper_len = len(CHATML_ASSISTANT_PREFIX_TOKEN_IDS) + len(
            CHATML_ASSISTANT_SUFFIX_TOKEN_IDS
        )
        text_len = assistant_ids.numel() - wrapper_len
        if text_len < 1:
            raise ValueError("Qwen3-TTS prompt tokenized to no text tokens")
        self._check_chatml(assistant_ids)
        instruct_ids = (
            self._tokenize(self.INSTRUCT_TEMPLATE.format(instruct=instruct))
            if instruct
            else assistant_ids.new_empty(0)
        )
        ref_ids = (
            self._tokenize(self.REFERENCE_TEMPLATE.format(text=ref_text))
            if ref_frames
            else assistant_ids.new_empty(0)
        )
        metadata: dict[str, Any] = {
            PROMPT_LAYOUT_KEY: [instruct_ids.numel(), text_len, int(stream_text), ref_ids.numel(), ref_frames],
            SPEAKER_ID_KEY: speaker_id,
            LANGUAGE_ID_KEY: language_id,
        }
        lead = min(ref_frames, self.config.codec.clone_lead_frames)
        if lead:
            metadata["stream_lead_items"] = {"codec_tokens": lead}
        clips = (tensors or {}).get("audio_inputs", [])
        if clips:
            metadata[REF_CLIP_KEY] = clip_digest(clips[0])
            metadata[REF_SAMPLES_KEY] = mono_samples(clips[0])
        from mstar.model.qwen3_tts.submodules import prefill_rows, text_stream_start

        # a clone's x-vector takes the speaker row
        clone = "audio" in input_modalities
        # live text arrives after the prompt, so its length isn't known here
        if clone and "text_in" not in kwargs.get("open_streams", ()):
            metadata[LENGTH_BUDGET_KEY] = self.clone_length_budget(text_len)
        rows = prefill_rows(metadata[PROMPT_LAYOUT_KEY], language_id, speaker_id >= 0 or clone)
        metadata["state_layout"] = {TALKER_KV: {"main": Layout(
            spans=(Span("rows", "talker_prefill_clone" if clone else "talker_prefill", rows, rows, "text_inputs"),),
            growth=(("talker_decode_loop", 1),),
        )}}
        prefix = len(CHATML_ASSISTANT_PREFIX_TOKEN_IDS)
        spoken = torch.cat([ref_ids[prefix:ref_ids.numel() - 2], assistant_ids[prefix:prefix + text_len]])
        start = text_stream_start(metadata[PROMPT_LAYOUT_KEY])
        streamed = spoken[start:] if start is not None else spoken[:0]
        return ProcessPromptOutput({
            "text_inputs": [torch.cat([instruct_ids, assistant_ids, ref_ids])],
            "text_in": self._text_items(streamed),
        }, metadata)

    @staticmethod
    def _text_items(ids: torch.Tensor) -> list[torch.Tensor]:
        """``text_in`` items: one ``(1,)`` id each."""
        return list(ids.view(-1, 1).unbind(0))

    def process_stream_chunk(self, chunk: ClientChunk) -> NameToTensorList:
        """Live text: each append's tokens join ``text_in``, one item each.

        Each append is tokenized alone, which matches tokenizing the whole
        text when the cut falls before a space or at punctuation. Only the
        text-streaming layout with no in-context clone takes it: in
        ``non_streaming_mode`` and an in-context clone the prefill's pairing
        fixes the text's length and where TTS EOS sits, so ``process_prompt``
        refuses a live opening.
        """
        if chunk.tensors:
            raise ValueError("Qwen3-TTS takes text appends only")
        return {"text_in": self._text_items(self._tokenize(chunk.text))} if chunk.text else {}

    @staticmethod
    def _check_chatml(assistant_ids: torch.Tensor) -> None:
        """Check the fixed assistant-turn wrapper the text span is sized from."""
        ids = assistant_ids.tolist()
        prefix = list(CHATML_ASSISTANT_PREFIX_TOKEN_IDS)
        suffix = list(CHATML_ASSISTANT_SUFFIX_TOKEN_IDS)
        if ids[:len(prefix)] != prefix:
            raise ValueError(
                f"Qwen3-TTS ChatML assistant prefix changed; expected token IDs {prefix}, got {ids[:len(prefix)]}"
            )
        if ids[-len(suffix):] != suffix:
            raise ValueError(
                f"Qwen3-TTS ChatML assistant suffix changed; expected token IDs {suffix}, got {ids[-len(suffix):]}"
            )

    # -----------------------------------------------------------------------
    # Walk plan
    # -----------------------------------------------------------------------

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        """Talker prefills (a request with a reference clip takes the clone
        prefill, whose RefEncoder runs first), then decodes. Codec has no API
        inputs: it runs its chunk walk whenever the stream has a chunk ready.
        """
        if partition_name == "Talker":
            clone = "audio" in input_modalities
            prompt = {key: model_kwargs[key] for key in (PROMPT_LAYOUT_KEY, SPEAKER_ID_KEY, LANGUAGE_ID_KEY)}
            if clone:
                prompt[REF_CLIP_KEY] = model_kwargs[REF_CLIP_KEY]
                prompt[REF_SAMPLES_KEY] = model_kwargs[REF_SAMPLES_KEY]
            if "audio" not in output_modalities:
                return []
            prefill = WalkStep("talker_prefill_clone" if clone else "talker_prefill", step_metadata=prompt)
            # the decode reads where its text stream ends from the layout
            decode = WalkStep("talker_decode", step_metadata={PROMPT_LAYOUT_KEY: model_kwargs[PROMPT_LAYOUT_KEY]})
            return [prefill, decode]
        if partition_name == "Codec":
            return [WalkStep("codec_chunk")] if "audio" in output_modalities else []
        raise ValueError(f"Unknown Qwen3-TTS partition: {partition_name!r}")

    # -----------------------------------------------------------------------
    # Sampling and output encoding
    # -----------------------------------------------------------------------

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        """Per-request sampling: Talker head (group 0) + CodePredictor (1-15).

        Plain keys target the Talker; ``talker_<knob>`` wins over a plain one.
        ``code_predictor_<knob>`` drives the CodePredictor's sampler, and the
        deprecated ``subtalker_<knob>`` is read only when it is absent."""
        del input_modalities, output_modalities
        model_kwargs = model_kwargs or {}
        defaults = self._generation_defaults()
        talker, code_pred = {}, {}
        for knob in SAMPLING_KNOBS:
            for key in ("talker_" + knob, knob):
                if key in model_kwargs:
                    talker[knob] = model_kwargs[key]
                    break
            else:
                if knob in defaults:
                    talker[knob] = defaults[knob]
            key = "code_predictor_" + knob
            old = _DEPRECATED_CODE_PRED_PREFIX + knob
            if key in model_kwargs:
                code_pred[knob] = model_kwargs[key]
            elif old in model_kwargs:
                if old not in _warned_deprecated:
                    _warned_deprecated.add(old)
                    logger.warning("Qwen3-TTS: %r is deprecated; send %r", old, key)
                code_pred[knob] = model_kwargs[old]
            elif key in defaults:
                code_pred[knob] = defaults[key]
        return {
            TALKER_SAMPLER: SampleSettings(
                **talker, ignore_eos=model_kwargs.get("ignore_eos", False),
            ),
            CODE_PRED_SAMPLER: SampleSettings(**code_pred),
        }

    def _generation_defaults(self) -> dict:
        """Talker knobs plain, CodePredictor knobs ``code_predictor_``: the
        checkpoint's ``generation_config.json`` over the config dataclass.
        ``do_sample: false`` there is a temperature-0 default."""
        cached = getattr(self, "_generation_defaults_cache", None)
        if cached is None:
            generation = self.config.generation
            local_dir = getattr(self, "local_dir", None)
            cached = {
                "temperature": generation.temperature,
                "top_k": generation.top_k,
                "top_p": generation.top_p,
                "repetition_penalty": generation.repetition_penalty,
                "max_output_tokens": generation.max_new_tokens,
                "code_predictor_temperature": generation.subtalker_temperature,
                "code_predictor_top_k": generation.subtalker_top_k,
                "code_predictor_top_p": generation.subtalker_top_p,
                **load_generation_defaults(local_dir),
                **load_generation_defaults(
                    local_dir, prefix="subtalker_", stage="code_predictor_",
                ),
            }
            # the config dataclass's own switch, for a checkpoint without the json
            if generation.subtalker_dosample is False:
                cached["code_predictor_temperature"] = 0.0
            self._generation_defaults_cache = cached
        return cached

    def clone_length_budget(self, text_tokens: int) -> int:
        """The frames a clone of ``text_tokens`` target-text tokens may run without an explicit
        ``max_output_tokens`` (see ``CLONE_BUDGET_S``)."""
        codec = self.config.codec
        frames_per_s = codec.output_sample_rate / codec.decode_upsample_rate
        return math.ceil(CLONE_BUDGET_MARGIN * (CLONE_BUDGET_S + CLONE_BUDGET_S_PER_TOKEN * text_tokens) * frames_per_s)

    def get_max_output_tokens(self, **model_kwargs: Any) -> int:
        """The request's ``max_output_tokens``, else the checkpoint's default, capped for a clone
        by its text's budget."""
        requested = model_kwargs.get("max_output_tokens")
        if requested is not None:
            return requested
        default = self._generation_defaults()["max_output_tokens"]
        return min(default, model_kwargs.get(LENGTH_BUDGET_KEY, default))

    def request_kwargs(self) -> frozenset[str]:
        prefixes = ("", "talker_", "code_predictor_", _DEPRECATED_CODE_PRED_PREFIX)
        return frozenset(
            {prefix + knob for prefix in prefixes for knob in SAMPLING_KNOBS}
            | {
                "ignore_eos", "max_output_tokens", "seed",
                "voice", "speaker", "language", "instruct", "instructions",
                "non_streaming_mode", "ref_text", "x_vector_only_mode",
            }
        )

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        return {TALKER_KV: {"main": KVLabel(growth=(("talker_decode", "talker_decode_loop"),))}}

    def get_output_sample_rate(self, modality: str = "audio") -> int:
        return self.config.codec.output_sample_rate

    # -----------------------------------------------------------------------
    # Lazy worker-side submodule and weight loading
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        if node_name == "Talker":
            return NodePrecision(torch.bfloat16, autocast=False)
        if node_name == "RefEncoder":
            # the speaker encoder runs in the Talker's dtype, as the reference
            # does; the mel front end and the codec encoder stay fp32
            return NodePrecision(
                torch.bfloat16, fp32_modules=("mel_front_end", "codec_encoder"), autocast=False,
            )
        if node_name == "Codec":
            # the loader sets the decoder to codec_dtype; nothing else casts it
            return NodePrecision(None, autocast=False)
        raise ValueError(f"Unknown Qwen3-TTS node: {node_name!r}")

    def get_submodule(
        self,
        node_name: str,
        device: str = "cpu",
        tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule | None:
        """Build only the node assigned to this worker and cache the wrapper."""
        if node_name not in ("Talker", "Codec", "RefEncoder"):
            raise ValueError(f"Unknown Qwen3-TTS node: {node_name!r}")
        if node_name in self._submodule_cache:
            return self._submodule_cache[node_name]

        self._ensure_full_snapshot()
        if node_name == "Talker":
            submodule = self._create_talker_submodule(device=device, tp_group=tp_group, precision=precision)
        elif node_name == "RefEncoder":
            submodule = self._create_ref_encoder_submodule(device=device, precision=precision)
        else:
            submodule = self._create_codec_submodule(device=device)
        self._submodule_cache[node_name] = submodule
        return submodule

    def _create_talker_submodule(
        self,
        device: str,
        tp_group=None,
        precision: NodePrecision = NodePrecision(None),
        ) -> NodeSubmodule:
        from mstar.model.components.code_predictor_kernels import ResidualCodePredictor
        from mstar.model.loader import LLAMA_STACKED_PARAMS, load_hf_weights
        from mstar.model.loader.iterators import iter_safetensors_shards
        from mstar.model.qwen3_tts.components.talker import Qwen3TTSTalkerModel
        from mstar.model.qwen3_tts.submodules import TalkerSubmodule

        # Construct on meta first so worker startup never holds both a random
        # initialization and checkpoint tensors in device memory.
        with torch.device("meta"):
            talker = Qwen3TTSTalkerModel(self.config, comm_group=tp_group)
        talker = materialize(talker, precision, device, at="model")

        # The top-level checkpoint interleaves Talker and CodePredictor under
        # ``talker.*``; the Talker's rules drop the CodePredictor's keys.
        rules = talker.checkpoint_rules()
        weights = iter_safetensors_shards(self.local_dir, device=device, prefix=rules.prefix)
        loaded = rules.load(talker, ((name.removeprefix(rules.prefix), t) for name, t in weights))
        cp_prefix = "talker.code_predictor."
        talker_keys = {
            key for key in _checkpoint_keys(self.local_dir, "talker.")
            if not key.startswith("code_predictor.")
        }
        _verify_checkpoint_coverage(talker, loaded, talker_keys, "Qwen3-TTS Talker")
        talker.eval()

        # CodePredictor is small and depth-wise. It is loaded separately from
        # ``talker.code_predictor.*`` and remains replicated under Talker TP.
        with torch.device("meta"):
            # the frame's embedding sum rounds to the model dtype after every add, as
            # this Talker always has (the reference sums in fp32, rounded once)
            code_predictor = ResidualCodePredictor(
                self.config.code_predictor, self.config.talker.hidden_size, TalkerSubmodule.MAX_BATCH_SIZE,
                embed_sum_dtype=None,
            )
        code_predictor = materialize(code_predictor, precision, device, at="code_predictor")
        cp_weights = (
            (name.removeprefix(cp_prefix), tensor)
            for name, tensor in iter_safetensors_shards(
                self.local_dir, device=device, prefix=cp_prefix
            )
        )
        loaded = load_hf_weights(
            code_predictor,
            cp_weights,
            stacked_params=LLAMA_STACKED_PARAMS,
        )
        _verify_checkpoint_coverage(
            code_predictor,
            loaded,
            _checkpoint_keys(self.local_dir, cp_prefix),
            "Qwen3-TTS CodePredictor",
        )
        # the depth loop reads the loaded weights folded and stacked
        code_predictor.consolidate_stacked_weights()
        code_predictor.depth.make(next(code_predictor.parameters()).dtype, device)
        code_predictor.eval()
        return TalkerSubmodule(talker, code_predictor, self.config, depth_kernel=self.depth_kernel)

    def _create_codec_submodule(self, device: str) -> NodeSubmodule:
        """Build the official speech-tokenizer decoder from its sub-checkpoint."""
        try:
            decoder_config_cls, decoder_cls, _ = _load_qwen3_tts_codec_classes()
        except ImportError as exc:
            raise ImportError(
                f"Qwen3-TTS Codec could not load qwen-tts' speech tokenizer: {exc}"
            ) from exc

        from mstar.model.loader import load_hf_weights
        from mstar.model.loader.iterators import iter_safetensors_shards
        from mstar.model.qwen3_tts.submodules import CodecSubmodule

        # Reuse the official decoder implementation, but keep graph scheduling,
        # chunk padding, overlap trimming, and output transport in M*. The
        # 114M-parameter module is built on the CPU rather than on ``meta``:
        # its rotary tables are non-persistent buffers that ``to_empty`` would
        # leave uninitialized (no checkpoint tensor refills them).
        decoder_config = decoder_config_cls(**self.config.codec.decoder_kwargs())
        decoder = decoder_cls(decoder_config).to(device=device)

        codec_dir = Path(self.local_dir) / "speech_tokenizer"
        prefix = "decoder."

        def weights():
            for name, tensor in iter_safetensors_shards(codec_dir, device=device, prefix=prefix):
                yield name.removeprefix(prefix), tensor

        loaded = load_hf_weights(decoder, weights()) | _load_buffers(decoder, weights())
        _verify_checkpoint_coverage(
            decoder, loaded, _checkpoint_keys(codec_dir, prefix), "Qwen3-TTS Codec"
        )
        decoder.eval()
        if self.codec_dtype != torch.float32:
            decoder.to(dtype=self.codec_dtype)
        watermark = self.audio_watermark
        watermarker = AudioSealWatermarker.build(watermark, device) if watermark.enabled else None
        return CodecSubmodule(decoder, self.config, watermarker=watermarker)

    def _create_ref_encoder_submodule(
        self, device: str, precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule:
        """Speaker encoder (main checkpoint) + codec encoder (speech tokenizer) for Base."""
        if not self.config.supports_reference_audio or self.config.speaker_encoder is None:
            raise ValueError(
                f"Qwen3-TTS {self.config.tts_model_type} has no reference-audio encoder"
            )
        from transformers import MimiConfig

        from mstar.model.loader import load_hf_weights
        from mstar.model.loader.iterators import iter_safetensors_shards
        from mstar.model.qwen3_tts.components.speaker_encoder import Qwen3TTSSpeakerEncoder, speaker_mel
        from mstar.model.qwen3_tts.submodules import RefEncoderSubmodule

        # The x-vector is computed in the Talker's dtype, as the reference does.
        speaker_encoder = Qwen3TTSSpeakerEncoder(self.config.speaker_encoder)
        speaker_encoder = apply_precision(speaker_encoder, precision, at="speaker_encoder")
        speaker_encoder = speaker_encoder.to(device=device)
        prefix = "speaker_encoder."

        def speaker_weights():
            for name, tensor in iter_safetensors_shards(self.local_dir, device=device, prefix=prefix):
                yield name.removeprefix(prefix), tensor

        loaded = load_hf_weights(speaker_encoder, speaker_weights())
        _verify_checkpoint_coverage(
            speaker_encoder, loaded, _checkpoint_keys(self.local_dir, prefix), "Qwen3-TTS speaker encoder"
        )
        speaker_encoder.eval()

        # Mimi encoder of the speech tokenizer: reference clip -> codec frames.
        # Float32 like the decoder; built on the CPU for its non-persistent
        # buffers (rotary tables, convolution geometry). Its quantizer keeps
        # the codebooks in persistent buffers, which the checkpoint refills.
        _, _, encoder_cls = _load_qwen3_tts_codec_classes()
        codec_encoder = encoder_cls(MimiConfig(**self.config.codec.encoder_config)).to(device=device)
        codec_dir = Path(self.local_dir) / "speech_tokenizer"
        encoder_prefix = "encoder."
        # The checkpoint keeps Mimi's flat layout; transformers 5.21+ nests the encoder half.
        nested = hasattr(codec_encoder.encoder, "encoder_seanet")

        def module_key(name: str) -> str:
            for flat, moved in _MIMI_NESTED_ENCODER.items():
                if nested and name.startswith(flat):
                    return moved + name.removeprefix(flat)
            return name

        def encoder_weights():
            for name, tensor in iter_safetensors_shards(codec_dir, device=device, prefix=encoder_prefix):
                yield module_key(name.removeprefix(encoder_prefix)), tensor

        loaded = load_hf_weights(codec_encoder, encoder_weights()) | _load_buffers(codec_encoder, encoder_weights())
        checkpoint_keys = {module_key(key) for key in _checkpoint_keys(codec_dir, encoder_prefix)}
        _verify_checkpoint_coverage(codec_encoder, loaded, checkpoint_keys, "Qwen3-TTS codec encoder")
        codec_encoder.eval()
        return RefEncoderSubmodule(
            speaker_encoder,
            speaker_mel(self.config.speaker_encoder).to(device=device),
            codec_encoder,
            self.config,
        )
