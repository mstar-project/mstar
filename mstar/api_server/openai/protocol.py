"""Pydantic request models for the OpenAI-compatible endpoints.

Requests are validated here; unknown fields are allowed (``extra="allow"``) so
the OpenAI client's ``extra_body`` flows through as model_kwargs. Responses are
built as plain dicts in the serving handlers to keep the multimodal shapes
(audio in ``message.audio``, images as data URLs) flexible.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Allow a field literally named ``model`` without pydantic's protected-namespace
# warning, and accept unknown fields as passthrough model_kwargs.
_CFG = ConfigDict(extra="allow", protected_namespaces=())


class ChatMessage(BaseModel):
    model_config = _CFG
    role: str
    content: str | list[dict[str, Any]] | None = None


class StreamOptions(BaseModel):
    # a bool as pydantic reads one ("false" is False), like the Rust frontend's flex::opt_bool
    include_usage: bool | None = None


class ChatCompletionRequest(BaseModel):
    model_config = _CFG

    messages: list[ChatMessage]
    model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    n: int | None = 1
    seed: int | None = None
    # a string or a list of them, checked by the adapter (``stop_strings``) with the words
    # mstar-server's adapters use; the chat route ends the answer at the first to appear
    stop: Any = None
    # the stop string that ends the answer goes out as its end (vLLM's field); null or false cut it off
    include_stop_str_in_output: bool | None = False
    stream: bool | None = False
    # {"include_usage": true} ends a stream with a chunk that carries ``usage``
    stream_options: StreamOptions | None = None

    # Multimodal output (OpenAI chat-completions ``modalities`` and ``audio``)
    modalities: list[str] | None = None
    audio: dict[str, Any] | None = None  # {"voice": ..., "format": "wav"}


class SpeechRequest(BaseModel):
    """OpenAI ``/v1/audio/speech`` (text-to-speech)."""

    model_config = _CFG

    input: str
    model: str | None = None
    voice: str | None = None
    response_format: str = "wav"
    speed: float | None = 1.0
    stream: bool | None = False
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = Field(None, ge=-2**63, le=2**63 - 1)  # the conductor's seed is an int64


class TranscriptionRequest(BaseModel):
    """OpenAI ``/v1/audio/transcriptions`` (speech-to-text), minus the file.

    The endpoint is multipart; the router reads the audio upload itself and
    validates the remaining form fields through this model. Unknown fields
    (``extra_body`` from the OpenAI client, or extra multipart fields) pass
    through as ``model_kwargs``.
    """

    model_config = _CFG

    model: str | None = None
    # ISO-639-1 code (``"en"``). ``None`` lets a model that can detect the
    # language do so.
    language: str | None = None
    # Text the model conditions on before transcribing (Whisper's ``<|prev|>``
    # prompt, an LLM decoder's context).
    prompt: str | None = None
    # ``json`` | ``text`` | ``verbose_json`` | ``srt`` | ``vtt``
    response_format: str = "json"
    temperature: float | None = 0.0
    # ``["segment"]`` and/or ``["word"]``, only read for ``verbose_json``.
    timestamp_granularities: list[str] | None = None
    stream: bool | None = False
    seed: int | None = None


class ImageGenerationRequest(BaseModel):
    """OpenAI ``/v1/images/generations``."""

    model_config = _CFG

    prompt: str
    model: str | None = None
    n: int | None = 1
    size: str | None = None
    response_format: str = "b64_json"
    seed: int | None = None


class VideoGenerationRequest(BaseModel):
    """``/v1/videos/generations`` (text/image/video-to-video).

    Not an OpenAI-standard surface; modeled on the image endpoint. ``image`` (a
    URL or data URI) conditions image-to-video; ``video`` conditions
    video-to-video. Extra knobs (``guidance_scale``, ``num_inference_steps``,
    ``negative_prompt``, ``condition_frame_indexes_vision``,
    ``condition_video_keep`` …) flow through via ``extra_body``.
    """

    model_config = _CFG

    prompt: str
    model: str | None = None
    n: int | None = 1
    size: str | None = None
    response_format: str = "b64_json"
    seed: int | None = None
    num_frames: int | None = None
    fps: float | None = None
    image: str | None = None  # URL or data URI for image-to-video conditioning
    video: str | None = None  # URL or data URI for video-to-video conditioning


class VoiceCard(BaseModel):
    """One entry of ``GET /v1/audio/voices``. ``id`` is what ``voice`` accepts;
    ``name`` duplicates it for clients that render a voice picker."""

    id: str
    name: str


class VoiceList(BaseModel):
    object: str = "list"
    voices: list[VoiceCard] = Field(default_factory=list)
    default_voice: str | None = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "mstar"
    # a LoRA adapter's base model; None (and left out of the JSON) for the base itself
    parent: str | None = None


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)


class LoadLoraAdapterRequest(BaseModel):
    lora_name: str
    lora_path: str


class UnloadLoraAdapterRequest(BaseModel):
    lora_name: str
