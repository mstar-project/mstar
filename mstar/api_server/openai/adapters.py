"""Per-model translation between OpenAI-shaped requests and mstar's request path.

The OpenAI endpoints are model-agnostic; everything model-specific lives here.
An adapter translates an OpenAI request into :class:`SubmitArgs` (the arguments
``APIServer.submit_request`` expects) and declares which OpenAI surfaces the
model supports. Output chunks are translated back to OpenAI shapes by the
serving handlers, which are generic across models.

``model_kwargs`` is non-standardized across models, so each adapter maps the
standard OpenAI fields (``temperature``, ``top_p``, ``max_tokens``, ``seed``,
``voice``, ``modalities`` …) onto the keys its model actually honors (see
:func:`_apply_sampling`). Knobs that aren't OpenAI-standard (``top_k``,
``repetition_penalty``, or model-namespaced keys like ``talker_top_p``) are not
first-class fields — pass them via the OpenAI client's ``extra_body`` and they
flow through verbatim as model_kwargs (see :func:`_passthrough`).

Models whose outputs have no OpenAI-standard representation (robot actions from
Pi0.5, world-model latents from V-JEPA 2) intentionally have **no** adapter:
they are served only through the native ``/generate`` endpoint and the Python
SDK, and ``/v1/*`` returns 404 for them (they do not fall back to chat). New
OpenAI-capable models opt in by adding an adapter and registering it in
:data:`ADAPTER_REGISTRY`.
"""

from __future__ import annotations

import http.client
import logging
import re
import ssl
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mstar.api_server import media_io
from mstar.api_server.openai import glm_chat, inkling_chat
from mstar.api_server.openai.protocol import ChatCompletionRequest
from mstar.api_server.openai.speech_chunking import _cut_evenly, split_sentences
from mstar.engine.resources.lora.config import LORA_ADAPTER_KWARG
from mstar.model.multimodal import GLM_TEMPLATE_KWARGS, PromptPart
from mstar.model.qwen3_asr.constants import ASR_TEXT_TAG
from mstar.model.registry import qwen_3_5_dense_sizes as QWEN_3_5_DENSE_SIZES
from mstar.model.whisper.config import WORDS_MARKER
from mstar.utils.generation_kwargs import is_server_knob, normalize_generation_kwargs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # for type checkers / IDEs only (annotations are lazy via __future__)
    from mstar.api_server.openai.protocol import (
        ImageGenerationRequest,
        SpeechRequest,
        TranscriptionRequest,
        VideoGenerationRequest,
    )


@dataclass
class SubmitArgs:
    text: str | None = None
    file_paths: dict[str, list[str]] | None = None
    input_modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=lambda: ["text"])
    model_kwargs: dict = field(default_factory=dict)
    # Ordered text/attachment sequence. None from entrypoints with no ordering
    # to preserve, which keep the legacy attachments-then-text layout.
    prompt_parts: list[PromptPart] | None = None


@dataclass(frozen=True)
class ChatLimits:
    """What the served model bounds a chat by, which ``chat_to_request`` takes from the route.

    ``max_items`` is the model's prompt limit (``prompt_limit``): every message, tool, content part and past call
    renders to at least one prompt token, so a chat listing more could never fit, and is refused before the work of
    rendering it. A lower bound, not a tuning knob. None where the model names no limit, which an adapter that reads
    it refuses at startup (``check_model``).
    """

    max_items: int | None = None
    images: bool = False  # set by the deployment, never by a request

    @classmethod
    def of(cls, model) -> ChatLimits:
        """``model``'s limits; none without a model."""
        if model is None:
            return cls()
        return cls(model.prompt_limit(), any(m.modality == "image" for m in getattr(model, "media", ())))


@dataclass
class Transcript:
    """A finished transcription as the serving layer reports it.

    ``text`` is the clean transcript. ``language`` is an ISO-639-1 code when the
    model reported one (detected or forced). ``segments`` / ``words`` carry
    ``{"start", "end", "text"}`` / ``{"start", "end", "word"}`` in seconds when
    the model emitted timestamps; empty otherwise. ``unfinished`` says the
    output stopped inside a segment (a start timestamp with no end): the text
    after the last closed segment is provisional, and a long-form driver
    re-decodes that audio from the last segment end.
    """
    text: str
    language: str | None = None
    segments: list[dict] = field(default_factory=list)
    words: list[dict] = field(default_factory=list)
    unfinished: bool = False


def _media_string(part: dict, ptype: str, field: str, needs: str) -> str:
    """``part[ptype][field]``. A part without one is refused: dropped, the model would answer as if nothing was sent."""
    ref = part.get(ptype)
    value = ref.get(field) if isinstance(ref, dict) else None
    if not value or not isinstance(value, str):
        raise ValueError(f"{ptype} needs {needs}")
    return value


def flatten_messages(
    messages: list, upload_dir: Path, allow_remote: bool = False
) -> tuple[str | None, dict[str, list[str]], list[str], list[PromptPart]]:
    """Flatten OpenAI chat ``messages`` into (text, file_paths, input_modalities, parts).

    ``parts`` is the ordered sequence as written; the other three derive from
    it — text newline-joined, attachments persisted under ``upload_dir`` and
    grouped by modality, ``input_modalities`` the per-part modality sequence.
    So an attachment's position and a repeated modality both survive. Each
    text part carries its message's role, so a reply stays its own turn.
    """
    parts: list[PromptPart] = []
    file_paths: dict[str, list[str]] = {}
    # a text part's pieces, by its index, joined once at the end: joined as they
    # came, a long run of one role's messages copied its text once per message
    pieces: dict[int, list[str]] = {}

    def add_file(modality: str, path: str) -> None:
        # shortcut: always a user turn, so the model can't tell an image it made from one it was
        # sent, and a reply that is only an image leaves no assistant turn; a feature like
        # multi-turn editing would give the turn break between two attachments a text slot
        paths = file_paths.setdefault(modality, [])
        parts.append(PromptPart(modality=modality, index=len(paths), role="user"))
        paths.append(path)

    def add_text(text: str, role: str) -> None:
        # Adjacent text parts were newline-joined before ordering was kept;
        # merge them here, across messages of one role too (the layout has no
        # slot for the boundary between them), so only text an attachment or a
        # role change separates gets its own part, and the rendered prompt
        # keeps the separator it used to have.
        if parts and parts[-1].modality == "text" and parts[-1].role == role:
            pieces[len(parts) - 1].append(text)
            return
        pieces[len(parts)] = [text]
        parts.append(PromptPart(modality="text", text=text, role=role))

    try:
        for msg in messages or []:
            # Messages may be pydantic ChatMessage objects or plain dicts.
            if isinstance(msg, dict):
                role, content = msg.get("role"), msg.get("content")
            else:
                role, content = getattr(msg, "role", None), getattr(msg, "content", None)
            if role == "developer":  # OpenAI's newer name for system
                role = "system"
            elif role not in ("system", "user", "assistant"):
                raise ValueError(f"a message's role must be system, developer, user or assistant, not {role!r}")
            if content is None:
                continue
            if isinstance(content, str):
                if content:
                    add_text(content, role)
                continue
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("a content part must be an object")
                ptype = part.get("type")
                # an assistant's refusal, sent back as OpenAI returned it, is read as its text
                if ptype == "text" or (ptype == "refusal" and role == "assistant"):
                    if part.get(ptype) is not None and not isinstance(part[ptype], str):
                        raise ValueError(f"a {ptype} part needs a string")
                    if part.get(ptype):
                        add_text(part[ptype], role)
                elif ptype in ("image_url", "video_url", "audio_url"):  # video and audio are extensions
                    url = _media_string(part, ptype, "url", "a URL string")
                    mod, path = media_io.resolve_media_ref(url, upload_dir, allow_remote=allow_remote)
                    # a MIME that names no modality (application/octet-stream) takes the part's
                    add_file(mod if mod != "unknown" else ptype.removesuffix("_url"), path)
                elif ptype == "input_audio":  # OpenAI-native audio input (base64 + format)
                    data = _media_string(part, ptype, "data", "a base64 data string")
                    fmt = part[ptype].get("format")
                    if fmt is not None and not isinstance(fmt, str):
                        raise ValueError("input_audio's format must be a string")
                    mod, path = media_io.save_base64(data, "wav" if fmt is None else fmt, "audio", upload_dir)
                    add_file(mod, path)
                else:  # dropped, the model would answer as if nothing was sent
                    raise ValueError(
                        "a content part's type must be text, image_url, video_url, audio_url or input_audio"
                    )
    except BaseException:
        # A refused chat is never submitted, so no deferred cleanup covers
        # the attachments saved before the refusal.
        media_io.remove_uploads(file_paths, upload_dir)
        raise

    parts = [replace(p, text="\n".join(pieces[i])) if len(pieces.get(i, ())) > 1 else p for i, p in enumerate(parts)]
    text_parts = [p.text for p in parts if p.modality == "text"]
    text = "\n".join(text_parts) if text_parts else None
    return text, file_paths, [p.modality for p in parts], parts


def _checked_messages(messages: list, prompt_reads: Callable[[str, dict], bool]) -> list:
    """``messages`` as `flatten_messages` checks them for a model whose prompt reads them itself: a tool turn, which it
    refuses, as user text, and without the parts ``prompt_reads`` (role, part) says only that prompt reads."""
    return [m.model_copy(update={
        "role": "user" if m.role == "tool" else m.role,
        "content": [p for p in m.content if not prompt_reads(m.role, p)] if isinstance(m.content, list) else m.content,
    }) for m in messages]


def _glm_prompt_reads(role: str, part: dict) -> bool:
    """A tool result only GLM's templates read: a tool search's references, or one of several calls' outputs."""
    return role == "tool" and (part.get("type") == "tool_reference" or "output" in part)


def _inkling_prompt_reads(role: str, part: dict) -> bool:
    """A part only Inkling's prompt reads (`inkling2.prompt`)."""
    return part.get("type") in (None, "input_text", "thinking", "tool_error")


def _passthrough(req) -> dict:
    """Unknown request fields (e.g. from the OpenAI client's ``extra_body``)
    flow through verbatim as model_kwargs."""
    extra = getattr(req, "model_extra", None) or {}
    return dict(extra)


# OpenAI request bookkeeping that changes no reply: dropped from a chat's
# model_kwargs, so a client that sends it on every call (LiveKit's
# ``stream_options``) is not logged as ignoring it. Dynamo's bridge strips the same.
CHAT_ENVELOPE_KEYS = ("stream_options", "parallel_tool_calls", "user", "store", "metadata", "service_tier")
# the longest stop string a chat takes, in characters (mstar-server's ``MAX_STOP_CHARS``)
MAX_STOP_CHARS = 256
# Chat fields no adapter serves, refused when on (``best_of`` and ``response_format`` have their own off values)
UNSERVED_CHAT_FIELDS = ("logprobs", "top_logprobs", "logit_bias", "presence_penalty", "frequency_penalty",
                        "stop_token_ids")
# the tool fields, and the deprecated names of the first two
TOOL_FIELDS = ("tools", "tool_choice", "functions", "function_call")
# What a chat's top level carries that the server reads, or sets (``reply_prefix``, from tool_choice), itself:
# ``ChatCompletionRequest``'s declared fields and the ones the chat refusal and the adapters read, besides the
# generation knobs and ``lora_adapter`` (`_is_request_field`). None is a template variable, so under
# ``chat_template_kwargs`` one is refused (`_refuse_nested_request_fields`). mstar-server's ``is_request_field``.
CHAT_REQUEST_FIELDS = frozenset((
    *ChatCompletionRequest.model_fields,
    *UNSERVED_CHAT_FIELDS, "best_of", "response_format", *TOOL_FIELDS, *CHAT_ENVELOPE_KEYS, "reply_prefix",
))


def _is_request_field(key: str) -> bool:
    """Whether the server reads ``key`` at a chat's top level: a chat field (`CHAT_REQUEST_FIELDS`), a generation
    knob (``top_k``, ``max_output_tokens``, ``talker_temperature``), or the LoRA adapter to run under."""
    return key in CHAT_REQUEST_FIELDS or key == LORA_ADAPTER_KWARG or is_server_knob(key)


def check_stop_strings(stops: list[str], field: str) -> list[str]:
    """``stops``, sent as the request field ``field`` (chat's ``stop``, Messages'
    ``stop_sequences``), capped as OpenAI caps ``stop``: at most 4, none empty,
    each of at most ``MAX_STOP_CHARS`` characters, as every token is matched
    against each. mstar-server's ``check_stops``."""
    if len(stops) > 4:
        raise ValueError(f"{field} takes at most 4 strings, got {len(stops)}")
    if "" in stops:
        raise ValueError("a stop string cannot be empty")
    if any(len(s) > MAX_STOP_CHARS for s in stops):
        raise ValueError(f"a stop string takes at most {MAX_STOP_CHARS} characters")
    return stops


def _chat_stop_strings(req) -> list[str]:
    """``stop``, as OpenAI takes it: a string or up to 4. The serving layer matches them on the decoded answer and
    ends the request at the first; their length is capped, as every token is matched against each.
    mstar-server's ``chat_stop_strings``."""
    stop = req.stop
    if stop is None:
        return []
    if isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        stops = stop
    else:
        raise ValueError("stop must be a string or a list of strings")
    return check_stop_strings(stops, "stop")


def _refuse_tool_calls(mk: dict) -> None:
    """Refuse a chat whose fields ``mk`` ask the model to call a tool, where no
    parser splits a call out of the reply: a client sent plain text takes it
    for the model declining every tool. An empty ``tools`` and a
    ``tool_choice`` of ``none`` or ``auto`` ask for no call; clients send them
    by default. A ``tool_choice`` of ``none`` asks for no call even when
    ``tools`` lists some. Their older names, ``functions`` and
    ``function_call``, follow the same rules.
    """
    choice = mk.get("tool_choice")
    function_call = mk.get("function_call")
    if (
        (mk.get("tools") not in (None, []) and choice != "none")
        or (mk.get("functions") not in (None, []) and function_call != "none")
        or choice == "required"
        or isinstance(choice, dict)
        or function_call not in (None, "none", "auto")
    ):
        raise ValueError("tool calling is not supported for this model")


def _refuse_nested_request_fields(mk: dict) -> None:
    """Refuse a request field (`_is_request_field`) under ``chat_template_kwargs``, naming it.

    The template's variables are read as flat keys (`_flatten_template_kwargs`), so a nested field would be a second
    spelling of one the server reads at the top level only: ``tools`` would reach the template but not the reply
    parser, ``logprobs: true`` would get a 200 without them. One spelling per field. The 400 gives no place to send
    it, since a field the server sets itself (``reply_prefix`` on GLM) is refused at the top level too.
    """
    nested = mk.get("chat_template_kwargs")
    if isinstance(nested, dict) and (fields := sorted(filter(_is_request_field, nested))):
        raise ValueError(f"{fields[0]} is a request field, not a template variable: "
                         "chat_template_kwargs can't carry it")


def _refuse_unserved_chat(req, mk: dict, serves_tool_calls: bool = False) -> None:
    """Refuse a chat that asks for more than one plain reply: more choices, log
    probs, sampling penalties, a response format, or a tool call, or that sends
    a request field under ``chat_template_kwargs``; and check its ``stop``,
    which every chat takes (`_chat_stop_strings`). Every chat adapter starts
    here. ``mk`` is the request's :func:`_passthrough`; an off value of one of
    these fields (``logprobs: false``, ``tools: []``) is dropped from it.

    Every chat adapter here returns one choice, ended at a stop token, a stop
    string or max_tokens, as plain sampled text, so any of these dropped answers
    a different request with a 200. An adapter whose output parser splits tool
    calls out of the reply (``serves_tool_calls``) keeps the tool fields in
    ``mk`` and checks them itself; the others go through :func:`_refuse_tool_calls`.
    """
    _refuse_nested_request_fields(mk)
    if req.n not in (None, 1):
        raise ValueError(f"n={req.n}: this model returns one choice")
    for name in UNSERVED_CHAT_FIELDS:
        if mk.pop(name, None):
            raise ValueError(f"{name} is not supported")
    if mk.pop("best_of", None) not in (None, 1):
        raise ValueError("best_of is not supported; this model returns one choice")
    if mk.pop("response_format", None) not in (None, {"type": "text"}):
        raise ValueError("response_format needs constrained decoding; only {'type': 'text'} is served")
    if not serves_tool_calls:
        _refuse_tool_calls(mk)
        for name in TOOL_FIELDS:
            mk.pop(name, None)
    for name in CHAT_ENVELOPE_KEYS:
        # an adapter that serves tool calls reads parallel_tool_calls itself
        if not (serves_tool_calls and name == "parallel_tool_calls"):
            mk.pop(name, None)
    _chat_stop_strings(req)


def _flatten_template_kwargs(mk: dict) -> None:
    """Each ``chat_template_kwargs`` key onto a flat one, which wins. vLLM-style
    clients send template variables this way (``enable_thinking``, Muse
    Glimmer's ``reasoning_strength``); the model reads them flat, and logs a
    key it does not read as ignored. A request field never gets here nested:
    the chat refusal turned it away (`_refuse_nested_request_fields`)."""
    template_kwargs = mk.pop("chat_template_kwargs", None) or {}
    if not isinstance(template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    for key, value in template_kwargs.items():
        mk.setdefault(key, value)


def _apply_sampling(
    req,
    mk: dict,
    *,
    temperature_key: str = "temperature",
    top_p_key: str = "top_p",
    max_tokens_key: str | None = "max_output_tokens",
) -> dict:
    """Map the OpenAI-standard sampling fields onto a model's ``model_kwargs``.

    Behavior is common across models, but the target key names differ (e.g.
    Qwen3-Omni's speech route targets its Talker with ``talker_temperature``;
    a plain key sets a model's primary stage), so callers pass them in. ``setdefault`` lets an
    explicit ``extra_body`` value win over the standard field.

    Handled (the OpenAI-standard scalars): ``temperature``, ``top_p``, ``seed``,
    and ``max_tokens`` / ``max_completion_tokens``. Non-standard knobs
    (``top_k``, ``repetition_penalty``, model-namespaced keys) are not OpenAI
    fields — send them via ``extra_body`` and they pass through :func:`_passthrough`.
    ``seed`` is honored by the conductor, which uses it in place of the
    request-id-derived RNG seed.
    """
    temperature = getattr(req, "temperature", None)
    if temperature is not None:
        mk.setdefault(temperature_key, temperature)
    top_p = getattr(req, "top_p", None)
    if top_p is not None:
        mk.setdefault(top_p_key, top_p)
    seed = getattr(req, "seed", None)
    if seed is not None:
        mk.setdefault("seed", seed)
    if max_tokens_key:
        # is-not-None, not ``or``: an explicit 0 must reach validation (a 400), not fall through
        max_tokens = getattr(req, "max_completion_tokens", None)
        if max_tokens is None:
            max_tokens = getattr(req, "max_tokens", None)
        if max_tokens is not None:
            mk.setdefault(max_tokens_key, max_tokens)
    return mk


class OpenAIAdapter:
    """Base adapter. A model subclasses this and implements the surfaces it
    supports; an unimplemented surface raises and the endpoint returns 404.
    Models with no OpenAI-standard output have no adapter (see the module
    docstring) and are reached only via ``/generate`` / the SDK.
    """

    # Each flag gates exactly one OpenAI surface:
    supports_chat: bool = False     # POST /v1/chat/completions
    supports_speech: bool = False   # POST /v1/audio/speech
    supports_images: bool = False   # POST /v1/images/generations and /v1/images/edits
    supports_videos: bool = False   # POST /v1/videos/generations
    supports_realtime: bool = False  # /v1/realtime (bidirectional speech WebSocket)
    supports_transcriptions: bool = False  # POST /v1/audio/transcriptions
    # POST /v1/messages (Anthropic) and /v1/responses, translated onto chat: a
    # text-only chat that serves roles and tools
    supports_messages: bool = False
    supports_responses: bool = False
    # the chat template's reasoning_effort levels, least first, which /v1/responses maps onto
    reasoning_efforts: tuple[str, ...] = ()
    # Longest clip the model transcribes in one request. Longer uploads are cut
    # into windows of this length by the transcription route (None means unlimited).
    max_audio_seconds: float | None = None
    # Window length for long uploads when shorter than the clip bound (None:
    # the bound); a request can override it with ``window_seconds`` in extra_body.
    window_seconds: float | None = None
    # Cut a long upload into the fewest windows of at most the window length,
    # of about equal length, instead of full windows and a remainder.
    balanced_windows: bool = False
    # Uploads up to this length run as one window even when longer than the
    # window length (None: the window length). A request's ``window_seconds``
    # sets both.
    whole_seconds: float | None = None
    # How far back from its nominal boundary a cut may move to the quietest
    # frame, and the frame length compared (None: the route's defaults).
    window_search_seconds: float | None = None
    window_frame_seconds: float | None = None
    # How the windows of a long upload run: "sequential" feeds each window the
    # previous transcript as ``initial_prompt`` (openai-whisper's carry-over),
    # "parallel" submits them all at once. A request can override with
    # ``long_form`` in extra_body.
    long_form: str = "sequential"
    # Sequential long form: decode every window with timestamps and start the
    # next one where the last closed segment ended, instead of at a fixed
    # boundary (openai-whisper's seek). Needs ``parse_transcript`` to report
    # segments and ``unfinished``.
    seeks_by_timestamps: bool = False
    # Sequential long form: a window whose text compresses better than this
    # (gzip bytes ratio) is a repetition loop and is decoded again at rising
    # temperatures (openai-whisper's fallback). None disables the check.
    compression_ratio_threshold: float | None = 2.4
    # Streaming transcription over /v1/realtime: the model must be able to
    # continue a hypothesis it is handed (see ``realtime_step_request``).
    supports_realtime_transcription: bool = False

    # ``/v1/audio/speech`` sentence chunking: inputs of at
    # least ``speech_chunk_min_chars`` characters are split into sentence
    # groups of about ``speech_chunk_max_chars`` and synthesized as ordered
    # sub-requests. ``None`` keeps the whole text in one request unless the
    # client sends ``sentence_chunking: true``.
    speech_chunk_min_chars: int | None = None
    speech_chunk_max_chars: int = 400
    # sub-requests kept in flight ahead of the one being streamed
    speech_chunk_lookahead: int = 2
    # most sub-requests one input may split into; longer inputs get a 400
    speech_chunk_max_pieces: int = 32

    def split_speech_text(self, text: str) -> list[str]:
        """The sentence chunks of a ``/v1/audio/speech`` input that chunking applies to."""
        return split_sentences(text, max_chars=self.speech_chunk_max_chars)

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:  # noqa: ARG002
        """``req`` as a submission. ``limits`` are the served model's (`ChatLimits`), which an adapter that bounds
        what a chat lists reads, and so takes no default (GLM's); None where the caller has no model, for the
        others."""
        # Output modalities vary by model: e.g. Qwen3-Omni speech output also
        # emits text, whereas BAGEL chat is text-only.
        raise NotImplementedError("chat is not supported by this model")

    def make_output_parser(self, req: ChatCompletionRequest) -> Any:  # noqa: ARG002
        """A parser for a chat reply with structure inside its text (reasoning,
        tool calls), or None to return the text as ``content``."""
        return None

    def check_model(self, model) -> None:  # noqa: ARG002
        """Refuses, at startup, a served ``model`` that lacks what this adapter
        reads of it (a ValueError). The default reads nothing."""

    def stop_strings(self, req: ChatCompletionRequest) -> list[str]:
        """The strings the chat handler ends the reply at (``stop``), checked as
        every chat checks them (`_chat_stop_strings`)."""
        return _chat_stop_strings(req)

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        raise NotImplementedError("audio/speech is not supported by this model")

    def speech_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        """``speech_to_request`` plus a client-sent ``speed``; the model's request_kwargs reads or logs it.

        Only a sent one: ``SpeechRequest.speed`` defaults to 1.0, which would be logged as ignored.
        """
        args = self.speech_to_request(req, upload_dir)
        if "speed" in req.model_fields_set:
            args.model_kwargs.setdefault("speed", req.speed)
        return args

    def image_to_request(self, req: ImageGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        raise NotImplementedError("image generation is not supported by this model")

    def video_to_request(self, req: VideoGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        raise NotImplementedError("video generation is not supported by this model")

    def image_edit_to_request(self, prompt: str, image_path: str, extra_kwargs: dict) -> SubmitArgs:  # noqa: ARG002
        raise NotImplementedError("image editing is not supported by this model")

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:  # noqa: ARG002
        raise NotImplementedError("audio/transcriptions is not supported by this model")

    def parse_transcript(self, text: str, req: TranscriptionRequest) -> Transcript:  # noqa: ARG002
        """Structured view of a model's raw text stream. The default is plain
        text; a model whose stream carries control tokens (Whisper's language
        and timestamp tokens, an LLM decoder's tags) parses them here."""
        return Transcript(text=text.strip())

    def final_text(self, text: str) -> str:
        """The finished transcript's text as the client gets it (a response,
        or the stream's ``transcript.text.done``); not applied to partial
        text, which only grows. The default passes it through."""
        return text

    def stream_text(self, raw: str) -> str:
        """The client-facing text of the raw stream so far. It must only
        grow as ``raw`` does, so a model with control tokens strips them and
        holds back a tail that may still turn out to be one. The default
        passes the text through."""
        return raw

    def realtime_step_request(self, req: TranscriptionRequest, audio_path: str, prefix: str) -> SubmitArgs:  # noqa: ARG002
        """One streaming step: transcribe ``audio_path`` (everything heard so
        far) continuing from ``prefix``, the stable part of the previous raw
        hypothesis. Models that cannot continue a hypothesis leave this
        unimplemented and stay off ``/v1/realtime``."""
        raise NotImplementedError("realtime transcription is not supported by this model")


def _size_kwargs(size: str | None, mk: dict) -> None:
    """OpenAI ``size`` (``WxH``) onto the model's ``width`` / ``height``."""
    if not size:
        return
    try:
        width, height = (int(v) for v in size.lower().split("x"))
    except ValueError:
        raise ValueError(f"size must be 'WxH' (e.g. '1024x1024'); got {size!r}") from None
    mk.setdefault("width", width)
    mk.setdefault("height", height)


class BagelAdapter(OpenAIAdapter):
    """BAGEL: text chat (text out) + text-to-image / image editing.

    Chat honors ``temperature`` / ``top_p`` / ``max_tokens`` / ``seed``, and
    ``top_k`` / ``repetition_penalty`` / ``penalize_prompt`` via ``extra_body``
    (``min_p`` is refused). Images map ``size`` (``WxH``) onto ``width`` /
    ``height``; on an edit they bound the output, keeping the input's aspect.
    """

    supports_chat = True
    supports_images = True

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        mk = _passthrough(req)
        _refuse_unserved_chat(req, mk)
        text, file_paths, in_mods, parts = flatten_messages(req.messages, upload_dir)
        _apply_sampling(req, mk)
        return SubmitArgs(
            text=text,
            file_paths=file_paths or None,
            input_modalities=in_mods,
            output_modalities=["text"],
            model_kwargs=mk,
            prompt_parts=parts,
        )

    def image_to_request(self, req: ImageGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        mk = _passthrough(req)
        _size_kwargs(getattr(req, "size", None), mk)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["image"],
            model_kwargs=mk,
        )

    def image_edit_to_request(self, prompt: str, image_path: str, extra_kwargs: dict) -> SubmitArgs:
        # Image editing: the input image + prompt produce an edited image
        # (BAGEL's I2I path). Extra kwargs (e.g. cfg_*_scale, seed) pass through.
        mk = dict(extra_kwargs or {})
        _size_kwargs(mk.pop("size", None), mk)
        return SubmitArgs(
            text=prompt,
            file_paths={"image": [image_path]},
            input_modalities=["image", "text"],
            output_modalities=["image"],
            model_kwargs=mk,
        )


class Qwen3OmniAdapter(OpenAIAdapter):
    """Qwen3-Omni: multimodal chat (text, optionally + speech) and TTS.

    Sampling is split across three stages: the Thinker (text) takes plain or
    ``thinker_*`` keys, the Talker (speech) ``talker_*``, and the Talker's
    CodePredictor (residual codec groups) ``code_predictor_*``; a stage key wins
    over a plain one. Everything
    except temperature/top_p is not an OpenAI field (``talker_top_k``,
    ``talker_repetition_penalty``, ``code_predictor_top_k``, …) — pass those
    via ``extra_body``. A speech request's ``speed`` is reported as ignored.
    """

    supports_chat = True
    supports_speech = True
    supports_realtime = True
    # A stop string ends a reply on its text, and mstar-server's whole reply read for stop strings carries no
    # audio, so a chat that asks for audio takes none. mstar-server's ``STOP_WITH_AUDIO``.
    _STOP_WITH_AUDIO = ("stop sequences are not supported with audio output; "
                        "the reply ends at a stop token or max_tokens")

    def _voice(self, req) -> str | None:
        audio_cfg = getattr(req, "audio", None) or {}
        if isinstance(audio_cfg, dict) and audio_cfg.get("voice") is not None:
            return audio_cfg["voice"]
        return getattr(req, "voice", None)

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        mk = _passthrough(req)
        _refuse_unserved_chat(req, mk)
        # Speech output also emits text, so request both modalities when audio is asked for.
        want_audio = bool(req.modalities and "audio" in req.modalities)
        if want_audio and self.stop_strings(req):
            raise ValueError(self._STOP_WITH_AUDIO)
        text, file_paths, in_mods, parts = flatten_messages(req.messages, upload_dir)
        out_mods = ["text", "audio"] if want_audio else ["text"]
        _apply_sampling(req, mk, temperature_key="thinker_temperature", top_p_key="thinker_top_p")
        voice = self._voice(req)
        # is-not-None: an empty voice reaches the model, which refuses it
        if voice is not None:
            mk["voice"] = voice
        return SubmitArgs(
            text=text,
            file_paths=file_paths or None,
            input_modalities=in_mods,
            output_modalities=out_mods,
            model_kwargs=mk,
            prompt_parts=parts,
        )

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        # Qwen3-Omni is a chat model; /v1/audio/speech returns the audio of its
        # spoken response to ``input`` (the handler keeps only the audio).
        mk = _passthrough(req)
        if getattr(req, "voice", None) is not None:
            mk["voice"] = req.voice
        # Talker (speech) sampling; max_tokens is not an OpenAI speech field.
        _apply_sampling(req, mk, temperature_key="talker_temperature", top_p_key="talker_top_p", max_tokens_key=None)
        return SubmitArgs(
            text=req.input,
            input_modalities=["text"],
            output_modalities=["text", "audio"],
            model_kwargs=mk,
        )


class Qwen3_5Adapter(OpenAIAdapter):
    """The VLM chat models (Qwen3.5, Qwen3.8, Muse Glimmer and Phi-4-multimodal):
    text, image, video and audio chat (``image_url`` / ``video_url`` /
    ``audio_url`` / ``input_audio`` parts, as the model takes them), text out.

    Chat only; the other ``/v1/*`` surfaces stay 404. Sampling keys:
    ``temperature``, ``top_p``, ``max_output_tokens`` and ``seed``, plus
    non-OpenAI fields via ``extra_body``, which the model reads:

    * ``top_k`` and ``min_p``; a ``min_p`` above 0 is refused unless the
      checkpoint's generation_config sets one.
    * ``repetition_penalty`` — counts the prompt's tokens as well as the
      generated ones unless ``penalize_prompt`` is false.
    * ``enable_thinking`` (default true) — Qwen's template opens a ``<think>``
      block; for Muse Glimmer false means reasoning strength low.
    * ``reasoning_effort`` — Muse Glimmer's reasoning strength.

    ``chat_template_kwargs`` keys are read as flat ones, and a flat key wins.
    """

    supports_chat = True

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        mk = _passthrough(req)
        _refuse_unserved_chat(req, mk)
        _apply_sampling(req, mk)
        # before the attachments are saved, since a malformed value refuses the request
        _flatten_template_kwargs(mk)
        text, file_paths, in_mods, parts = flatten_messages(req.messages, upload_dir)
        return SubmitArgs(
            text=text,
            file_paths=file_paths or None,
            input_modalities=in_mods,
            output_modalities=["text"],
            model_kwargs=mk,
            prompt_parts=parts,
        )


class OrpheusAdapter(OpenAIAdapter):
    """Orpheus: text-to-speech (audio out only). ``temperature`` / ``top_p`` /
    ``seed`` map directly; ``top_k``, ``repetition_penalty`` and
    ``penalize_prompt`` travel through ``extra_body``. ``speed`` is not an
    Orpheus control and is reported as ignored."""

    supports_speech = True
    # 2,048 output tokens are about 25 s of speech (some 350 characters), and a
    # longer input is cut off there, so long inputs go as sentence chunks well under it
    speech_chunk_min_chars = 250
    speech_chunk_max_chars = 200

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        mk = _passthrough(req)
        if getattr(req, "voice", None) is not None:
            mk["voice"] = req.voice
        _apply_sampling(req, mk, temperature_key="temperature", top_p_key="top_p", max_tokens_key=None)
        return SubmitArgs(
            text=req.input,
            input_modalities=["text"],
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class OmniVoiceAdapter(OpenAIAdapter):
    """OmniVoice: zero-shot TTS in three modes over one endpoint.

    Mode follows from what the caller sends, as it does in the reference:
    ``ref_audio`` + ``ref_text`` clones a voice, ``instruct`` designs one from a
    description (OpenAI's ``instructions``), and neither lets the model pick.
    ``voice`` is accepted as an alias for ``instruct`` too.

    ``speed`` is a real OmniVoice knob (it scales the estimated duration). The
    decoding knobs -- ``num_step``, ``guidance_scale``, ``t_shift``,
    ``language``, ``duration``, the two temperatures -- arrive through
    ``extra_body`` and stay per-request all the way to the unmask loop.

    ``temperature`` / ``top_p`` are NOT mapped: OmniVoice does not sample one
    token per position, it ranks the whole canvas by confidence. The nearest
    knobs are ``class_temperature`` (which token) and ``position_temperature``
    (which cell reveals next), and silently aliasing the OpenAI fields onto
    either would mislead.
    """

    supports_speech = True

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        # OpenAI's field is ``instructions``; the model reads ``instruct``.
        instructions = mk.pop("instructions", None)
        if instructions:
            mk.setdefault("instruct", instructions)
        # is-not-None, so an empty voice reaches the model and is refused there
        if getattr(req, "voice", None) is not None and mk.get("instruct") is None:
            mk["instruct"] = req.voice
        mk.pop("voice", None)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)

        file_paths = None
        ref_audio = mk.pop("ref_audio", None)
        input_modalities = ["text"]
        if ref_audio:
            path = _resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile+torchcodec")
            # Keyed by modality: the data worker iterates the dict and
            # loads each group through the matching loader.
            file_paths = {"audio": [path]}
            input_modalities = ["text", "audio"]

        return SubmitArgs(
            text=req.input,
            file_paths=file_paths,
            input_modalities=input_modalities,
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class Qwen3TTSAdapter(OpenAIAdapter):
    """Qwen3-TTS (CustomVoice / VoiceDesign / Base): text-to-speech, audio only.

    ``voice`` selects a built-in speaker (CustomVoice). ``instructions`` (the
    OpenAI field; ``instruct`` also accepted) carries the style or voice
    description. Non-standard knobs travel through ``extra_body``:
    ``language``, ``non_streaming_mode``, ``top_k``, ``repetition_penalty``,
    the residual-group ``code_predictor_*`` sampling, ``max_output_tokens``.
    ``temperature`` / ``top_p`` / ``seed`` map onto the Talker sampler.
    ``speed`` is not a Qwen3-TTS control and is reported as ignored.

    Inputs of 600+ characters are synthesized as ordered sentence chunks:
    each Talker request stays near the lengths the model was trained on
    and the chunks batch like independent requests.
    Benchmark sentences (5-40 words) never reach the threshold.
    """

    supports_speech = True
    speech_chunk_min_chars = 600
    speech_chunk_max_chars = 400

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        if getattr(req, "voice", None) is not None:
            mk["voice"] = req.voice
        # OpenAI's field is ``instructions``; the model reads ``instruct``.
        instructions = mk.pop("instructions", None)
        if instructions:
            mk.setdefault("instruct", instructions)
        _apply_sampling(req, mk, temperature_key="temperature", top_p_key="top_p", max_tokens_key=None)
        # Voice clone (Base): ``ref_audio`` is a data URL, an http(s) URL (when
        # the server allows it) or bare base64. It becomes the
        # request's audio input for one request; ``ref_text`` and
        # ``x_vector_only_mode`` ride along as model kwargs. Named, persisted
        # voices come with the shared voice registry (engine/voice-registry).
        ref_audio = mk.pop("ref_audio", None)
        if ref_audio:
            path = _resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile")
            return SubmitArgs(
                text=req.input,
                file_paths={"audio": [path]},
                input_modalities=["audio", "text"],
                output_modalities=["audio"],
                model_kwargs=mk,
            )
        return SubmitArgs(
            text=req.input,
            input_modalities=["text"],
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class KokoroAdapter(OpenAIAdapter):
    """Kokoro-82M: text-to-speech, audio out only.

    ``voice`` is a bundled voice or a blend (``af_bella+af_sky``,
    ``af_bella(2)+af_sky(1)``) and ``speed`` scales the predicted durations;
    both are real model knobs. Kokoro does not sample, so
    ``temperature`` / ``top_p`` are ignored. ``lang_code`` (a G2P language
    override; the default follows the voice's prefix) and ``phonemes`` (skip
    G2P) arrive through ``extra_body``.
    """

    supports_speech = True

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        mk = _passthrough(req)
        if getattr(req, "voice", None) is not None:
            mk.setdefault("voice", req.voice)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        return SubmitArgs(
            text=req.input,
            input_modalities=["text"],
            output_modalities=["audio"],
            model_kwargs=mk,
        )


# A ref_audio URL that did not deliver: an HTTP error status or a refused
# redirect (HTTPError), DNS or connect failures (URLError), a timeout, a dropped
# connection, a TLS failure or a body cut short. These are the request's fault.
_REF_AUDIO_FETCH_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    ConnectionError,
    ssl.SSLError,
)


def _ref_audio_fetch_failure(exc: BaseException) -> str:
    """What went wrong with a ref_audio fetch, in words that name no server path."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    return type(exc).__name__


def _resolve_ref_audio(ref: str, upload_dir: Path, decoder: str) -> str:
    """A reference voice clip from the request: a data URL, an http(s) URL (only
    when the server allows remote fetch), or bare base64 that ``decoder`` (the
    model's audio loader) can open. Returns its path. Every form gets the same
    ``check_ref_audio``, so a clip the data worker would fail on, or one longer
    than ``MAX_REF_AUDIO_SECONDS``, is a 400 here.

    A clip that is not audio, malformed base64 and a failed fetch are 400s.
    Failing to store the clip (a full disk, ``upload_dir`` permissions) is the
    server's fault: a 500 whose text, like the 400s, names no server path."""
    if not isinstance(ref, str):
        raise ValueError(f"ref_audio must be a data URL or base64 string, got {type(ref).__name__}")
    try:
        bare = not (ref.startswith("data:") or ref.split(":", 1)[0].lower() in ("http", "https"))
        if not bare:
            try:
                path = media_io.resolve_media_ref(ref, upload_dir)[1]
            except _REF_AUDIO_FETCH_ERRORS as exc:
                raise ValueError(f"could not fetch ref_audio ({_ref_audio_fetch_failure(exc)})") from exc
        else:
            try:
                _, path = media_io.save_base64(ref, "wav", "audio", upload_dir)
            except ValueError:
                raise ValueError(media_io.BARE_REF_AUDIO_REFUSAL) from None
        media_io.check_saved_ref_audio(path, decoder, bare)
    except OSError as exc:
        logger.error("could not store a ref_audio upload under %s: %r", upload_dir, exc)
        raise RuntimeError("the server could not store ref_audio") from None
    return path


class ChatterboxAdapter(OpenAIAdapter):
    """Chatterbox / Chatterbox-Turbo: zero-shot TTS with voice cloning.

    ``voice`` is either ``"default"`` (the voice shipped with the checkpoint)
    or the name of a preset clip in the deployment's ``voices_dir``. A
    reference clip for cloning comes through ``ref_audio`` in ``extra_body``
    (a data URL, bare base64 or, when the server allows it, an http(s) URL;
    paths on the server are refused, and so is a clip over 60 s or below
    8 kHz) and is loaded by the worker like an uploaded file.
    The model's own knobs (``exaggeration``, ``cfg_weight``, ``min_p``,
    ``repetition_penalty``, ``top_k``, ``n_cfm_timesteps``, ``watermark``,
    ``max_output_tokens`` and, for the multilingual checkpoint,
    ``language_id``) pass through ``extra_body`` verbatim;
    ``temperature``/``top_p``/``seed`` are the standard fields. Turbo refuses a
    non-zero ``cfg_weight`` / ``exaggeration`` / ``min_p``. ``speed`` is not a
    Chatterbox control and is reported as ignored.
    """

    supports_speech = True

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        if getattr(req, "voice", None) is not None:
            mk.setdefault("voice", req.voice)
        _apply_sampling(req, mk, temperature_key="temperature", top_p_key="top_p", max_tokens_key=None)
        file_paths = None
        input_modalities = ["text"]
        ref_audio = mk.pop("ref_audio", None)
        if ref_audio:
            path = _resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile+torchcodec")
            file_paths = {"audio": [path]}
            input_modalities = ["text", "audio"]
        return SubmitArgs(
            text=req.input,
            file_paths=file_paths,
            input_modalities=input_modalities,
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class FishS2ProAdapter(OpenAIAdapter):
    """Fish Audio S2-Pro: text-to-speech with optional reference-audio voice cloning.

    The voice comes from a reference clip: ``ref_audio`` in ``extra_body`` (a
    data URL, bare base64, or, when the server allows remote fetch, an http(s)
    URL; paths on the server are refused) with its transcript in ``ref_text``. Without
    one the model picks a voice. ``voice`` and ``speed`` are not S2-Pro
    controls and are reported as ignored; inline ``[tag]`` prosody control is part of
    the input text. ``temperature`` / ``top_p`` / ``seed`` are the standard
    fields; ``top_k``, ``repetition_penalty``, ``do_sample`` and
    ``max_new_tokens`` pass through ``extra_body``. Long inputs are
    synthesized as ordered sentence chunks, as for Qwen3-TTS.
    """

    supports_speech = True
    speech_chunk_min_chars = 600
    speech_chunk_max_chars = 400

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        _apply_sampling(req, mk, temperature_key="temperature", top_p_key="top_p", max_tokens_key=None)
        # not an S2-Pro control; a sent one is forwarded so it is logged as ignored
        if getattr(req, "voice", None) is not None:
            mk.setdefault("voice", req.voice)
        ref_audio = mk.pop("ref_audio", None)
        if ref_audio:
            path = _resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile")
            return SubmitArgs(
                text=req.input,
                file_paths={"audio": [path]},
                input_modalities=["text", "audio"],
                output_modalities=["audio"],
                model_kwargs=mk,
            )
        mk.pop("ref_text", None)
        return SubmitArgs(
            text=req.input,
            input_modalities=["text"],
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class CosyVoice3Adapter(OpenAIAdapter):
    """Fun-CosyVoice3: TTS that always clones a voice.

    ``voice`` names a preset in the deployment's ``voices_dir`` (with its
    transcript in ``<voice>.txt``); ``ref_audio`` in ``extra_body`` uploads a
    clip instead (a data URL, an http(s) URL when the server allows remote
    media, or bare base64 audio; never a server path), with its transcript in
    ``ref_text``. ``instructions`` becomes ``instruct``. ``temperature``,
    ``top_p`` and ``seed`` are the standard fields; ``top_k``, ``ras_window``,
    ``ras_tau``, ``n_cfm_timesteps`` and ``max_new_tokens`` (25 Hz speech
    tokens) pass through ``extra_body``. A sent ``speed`` is reported as ignored.

    Long text is synthesized in sentence chunks, as the reference frontend
    (``text_normalize``) does: pieces of about 80 tokens, or 60 to 80
    characters for text with Chinese, cut at sentence ends (and at ``：`` and
    ``、`` with Chinese), with a short tail merged into the piece before it.
    A Chinese piece over 300 characters is cut again at its commas.
    In one request the LM ends long text early or garbles its end. Without Chinese, an estimate of the Qwen2 BPE token
    count stands in for the reference's real one, so Hangul, kana and
    Cyrillic pieces stay near 80 tokens as English ones do.
    """

    supports_speech = True
    _CHARS_PER_TOKEN = 4
    speech_chunk_max_chars = 80 * _CHARS_PER_TOKEN
    # nothing shorter than the smallest piece (80 characters of Chinese) is split
    speech_chunk_min_chars = 81

    # A sentence of the reference's ``split_paragraph(lang="zh")``: up to a CJK
    # sentence or clause mark (with a closing quote), or a Latin one before a
    # space or the end, so "3.5" stays whole.
    _ZH_SENTENCE = re.compile(r".*?(?:[。？！；：、][\"”]?|[.?!;](?=\s|\Z)|\Z)", re.DOTALL)
    # The same with commas, for a piece too long for the LM.
    _ZH_CLAUSE = re.compile(r".*?(?:[。？！；：、，][\"”]?|[.?!;,](?=\s|\Z)|\Z)", re.DOTALL)
    # A Han character is one token of this tokenizer, and Latin text fewer per
    # character, so a piece's length bounds its tokens. The LM takes 512 tokens
    # of prompt text and text: 7 for the system prompt, at most about 200 for
    # the transcript of a 30 s reference clip, and 300 for the piece.
    _ZH_MAX_PIECE_CHARS = 300

    def split_speech_text(self, text: str) -> list[str]:
        if re.search(r"[\u4e00-\u9fff]", text):  # the reference's ``contains_chinese``
            return self._split_chinese(text)
        # The reference counts real tokens here; characters per token differ
        # by script (Hangul or kana about 1.5, Cyrillic about 2.7, English about 4.7).
        chars_per_token = len(text) / max(1.0, self._estimated_tokens(text))
        max_chars = min(self.speech_chunk_max_chars, max(80, int(80 * chars_per_token)))
        return split_sentences(text, max_chars=max_chars, min_chars=int(20 * chars_per_token))

    @classmethod
    def _split_chinese(cls, text: str) -> list[str]:
        """Text with Chinese cut as the reference cuts it: sentences joined with
        nothing between them until a piece is past 60 characters and the next
        sentence would take it past 80, a tail under 20 merged into the piece
        before it, and a longer sentence kept whole rather than wrapped.

        A piece over ``_ZH_MAX_PIECE_CHARS``, which the reference would send
        whole but which could take a request past the LM's 512 tokens (a 400,
        or audio cut short when it is not the first piece), is cut again at
        commas as well, as ``split_paragraph(comma_split=True)`` cuts, after a clause over
        80 characters (a run with no punctuation) is cut into even parts; every
        piece of that is under 160 characters."""
        pieces: list[str] = []
        for piece in cls._group_chinese(cls._ZH_SENTENCE.findall(text)):
            if len(piece) <= cls._ZH_MAX_PIECE_CHARS:
                pieces.append(piece)
                continue
            clauses = cls._ZH_CLAUSE.findall(piece)
            pieces += cls._group_chinese([c for clause in clauses for c in _cut_evenly(clause, 80)])
        return pieces

    @staticmethod
    def _group_chinese(sentences: list[str]) -> list[str]:
        """The grouping of the reference's ``split_paragraph(lang="zh")``."""
        pieces: list[str] = []
        current = ""
        for sentence in sentences:
            if len(current + sentence) > 80 and len(current) > 60:
                pieces.append(current)
                current = ""
            current += sentence
        if current.strip():
            if len(current) < 20 and pieces:
                pieces[-1] += current
            else:
                pieces.append(current)
        return [piece.strip() for piece in pieces]

    @classmethod
    def _estimated_tokens(cls, text: str) -> float:
        """An upper estimate of the Qwen2 BPE token count of ``text``."""
        return sum(
            1 / cls._CHARS_PER_TOKEN if ord(ch) < 0x80 else 0.5 if ord(ch) < 0x800 else 1.0 for ch in text
        )

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        if getattr(req, "voice", None):
            mk.setdefault("voice", req.voice)
        instructions = mk.pop("instructions", None)
        if instructions:
            mk.setdefault("instruct", instructions)
        _apply_sampling(req, mk, temperature_key="temperature", top_p_key="top_p", max_tokens_key=None)
        file_paths = None
        input_modalities = ["text"]
        ref_audio = mk.pop("ref_audio", None)
        if ref_audio:
            file_paths = {"audio": [_resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile")]}
            input_modalities = ["text", "audio"]
        return SubmitArgs(
            text=req.input,
            file_paths=file_paths,
            input_modalities=input_modalities,
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class VoxCPM2Adapter(OpenAIAdapter):
    """VoxCPM2: multilingual TTS at 48 kHz, with voice design and cloning.

    The mode follows from what the caller sends, as in the reference:
    ``instructions`` (or ``instruct``) designs a voice from a description,
    ``ref_audio`` clones one, and ``ref_audio`` + ``ref_text`` continues the
    clip ("ultimate cloning"). ``ref_audio`` is a data URL, bare base64 audio
    that soundfile (the model's loader) opens, or, when the server allows
    remote media, an http(s) URL. A request cannot name a file on the server,
    not even one under ``upload_dir``. ``voice`` is required by the OpenAI
    schema but VoxCPM2 has no named voices, so it is dropped; a sent ``speed``
    is reported as ignored.
    ``seed`` fixes the diffusion noise; ``cfg_value``, ``min_len`` and
    ``max_new_tokens`` (patches of 160 ms) pass through ``extra_body``.
    """

    supports_speech = True

    def speech_to_request(self, req: SpeechRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        instructions = mk.pop("instructions", None)
        if instructions:
            mk.setdefault("instruct", instructions)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        file_paths = None
        input_modalities = ["text"]
        ref_audio = mk.pop("ref_audio", None)
        if ref_audio:
            file_paths = {"audio": [_resolve_ref_audio(ref_audio, upload_dir, decoder="soundfile")]}
            input_modalities = ["text", "audio"]
        return SubmitArgs(
            text=req.input,
            file_paths=file_paths,
            input_modalities=input_modalities,
            output_modalities=["audio"],
            model_kwargs=mk,
        )


class Cosmos3Adapter(OpenAIAdapter):
    """NVIDIA Cosmos3: text-to-image and text/image-to-video generation.

    ``size`` ("WxH") maps to the generation resolution; ``seed`` and any
    extra knobs (``guidance_scale``, ``num_inference_steps``, ``negative_prompt``,
    and for video ``num_frames`` / ``fps``) pass through via ``extra_body``.
    """

    supports_images = True
    supports_videos = True

    def image_to_request(self, req: ImageGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        mk = _passthrough(req)
        if getattr(req, "size", None):
            mk.setdefault("size", req.size)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["image"],
            model_kwargs=mk,
        )

    def video_to_request(self, req: VideoGenerationRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        if getattr(req, "size", None):
            mk.setdefault("size", req.size)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        # num_frames / fps are first-class video fields (not in extra_body).
        if getattr(req, "num_frames", None) is not None:
            mk.setdefault("num_frames", req.num_frames)
        if getattr(req, "fps", None) is not None:
            mk.setdefault("fps", req.fps)
        # Image-to-video: the conditioning frame (URL / data URI) is persisted and
        # loaded by the worker, which VAE-encodes it into the clean frame-0 anchor.
        # Video-to-video: the conditioning video is persisted the same way; the
        # worker VAE-encodes its prefix and pins the requested clean latent
        # frames (condition_frame_indexes_vision / condition_video_keep via
        # extra_body).
        image = getattr(req, "image", None)
        video = getattr(req, "video", None)
        if image and video:
            raise ValueError("Provide either 'image' or 'video' conditioning, not both.")
        if image:
            _, path = media_io.resolve_media_ref(image, upload_dir)
            return SubmitArgs(
                text=req.prompt,
                file_paths={"image": [path]},
                input_modalities=["image", "text"],
                output_modalities=["video"],
                model_kwargs=mk,
            )
        if video:
            _, path = media_io.resolve_media_ref(video, upload_dir)
            return SubmitArgs(
                text=req.prompt,
                file_paths={"video": [path]},
                input_modalities=["video", "text"],
                output_modalities=["video"],
                model_kwargs=mk,
            )
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["video"],
            model_kwargs=mk,
        )


class Cosmos3EdgeAdapter(Cosmos3Adapter):
    """Cosmos3-Edge: the generator surfaces of :class:`Cosmos3Adapter` plus
    chat (the reasoner: the understanding tower served as a VLM).

    Chat requests take the OpenAI ``messages`` layout with image / video
    attachments in order; ``temperature`` / ``top_p`` / ``max_tokens`` map to
    the reasoner's sampler (``max_tokens`` defaults to 2048), and ``extra_body``
    knobs (``enable_thinking``, ``top_k``, ``repetition_penalty``,
    ``penalize_prompt``, ``video_fps`` / ``video_num_frames``) pass through;
    ``min_p`` is refused.
    """

    supports_chat = True

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        mk = _passthrough(req)
        _refuse_unserved_chat(req, mk)
        _apply_sampling(req, mk)
        # Read before the attachments are saved, since a malformed value refuses the request.
        _flatten_template_kwargs(mk)
        text, file_paths, in_mods, parts = flatten_messages(req.messages, upload_dir)
        return SubmitArgs(
            text=text,
            file_paths=file_paths or None,
            input_modalities=in_mods,
            output_modalities=["text"],
            model_kwargs=mk,
            prompt_parts=parts,
        )


class Wan22Adapter(OpenAIAdapter):
    """Wan2.2-TI2V-5B: text/image-to-video generation (video only).

    ``size`` ("WxH") maps to the model's ``width`` / ``height`` kwargs; ``seed``
    and any extra knobs (``guidance_scale``, ``num_inference_steps``,
    ``negative_prompt``) pass through via ``extra_body``. ``fps`` is a playback
    rate (the mp4 container rate), not a generation knob — see
    ``Wan22Model.postprocess``.
    """

    supports_videos = True

    def video_to_request(self, req: VideoGenerationRequest, upload_dir: Path) -> SubmitArgs:
        mk = _passthrough(req)
        if getattr(req, "size", None):
            # Unlike cosmos3, the model has no "size" kwarg — its generation
            # knobs are width/height, so the adapter does the split here.
            try:
                width, height = (int(v) for v in req.size.lower().split("x"))
            except ValueError:
                raise ValueError(f"size must be 'WxH' (e.g. '832x480'); got {req.size!r}") from None
            mk.setdefault("width", width)
            mk.setdefault("height", height)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        # num_frames / fps are first-class video fields (not in extra_body).
        if getattr(req, "num_frames", None) is not None:
            mk.setdefault("num_frames", req.num_frames)
        if getattr(req, "fps", None) is not None:
            mk.setdefault("fps", req.fps)
        # Image-to-video: the conditioning frame (URL / data URI) is persisted
        # and loaded by the worker, which VAE-encodes it into the frame-0
        # anchor. Wan2.2 has no video-conditioned mode.
        if getattr(req, "video", None):
            raise ValueError("Wan2.2 does not support 'video' conditioning; provide 'image' or neither.")
        image = getattr(req, "image", None)
        if image:
            _, path = media_io.resolve_media_ref(image, upload_dir)
            return SubmitArgs(
                text=req.prompt,
                file_paths={"image": [path]},
                input_modalities=["image", "text"],
                output_modalities=["video"],
                model_kwargs=mk,
            )
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["video"],
            model_kwargs=mk,
        )


class LTX25Adapter(OpenAIAdapter):
    """LTX-2.5: text-to-audio+video generation.

    Returns one mp4 with the generated audio muxed in as an AAC track by default;
    ``audio: false`` in ``extra_body`` asks for video alone. ``size`` ("WxH") maps to
    the model's ``width`` / ``height``; ``seed``, ``num_frames`` and ``fps`` are
    first-class fields, and the model's other knobs (``recipe``) pass through via
    ``extra_body``. No image or video conditioning yet.
    """

    supports_videos = True

    def video_to_request(self, req: VideoGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        if getattr(req, "image", None) or getattr(req, "video", None):
            raise ValueError("LTX-2.5 (this port) is text-to-video only; omit 'image' and 'video'.")
        mk = _passthrough(req)
        with_audio = mk.pop("audio", None)
        if with_audio is None:  # unset: sound, the model's default
            with_audio = True
        if not isinstance(with_audio, bool):  # "false" is truthy
            raise ValueError(f"audio must be true or false, got {with_audio!r}")
        if getattr(req, "size", None):
            try:
                width, height = (int(v) for v in req.size.lower().split("x"))
            except ValueError:
                raise ValueError(f"size must be 'WxH' (e.g. '960x544'); got {req.size!r}") from None
            mk.setdefault("width", width)
            mk.setdefault("height", height)
        for name in ("seed", "num_frames", "fps"):
            if getattr(req, name, None) is not None:
                mk.setdefault(name, getattr(req, name))
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["video", "audio"] if with_audio else ["video"],
            model_kwargs=mk,
        )


class MiniMaxH3Adapter(OpenAIAdapter):
    """MiniMax-H3: one mp4 with the 32 kHz stereo audio as AAC (``extra_body.audio: false``
    for video alone). ``size`` is "WxH"; ``image`` is the first frame and
    ``extra_body.last_image`` the last; the other knobs pass through ``extra_body``. Only
    24 fps.
    """

    supports_videos = True

    def video_to_request(self, req: VideoGenerationRequest, upload_dir: Path) -> SubmitArgs:
        if getattr(req, "video", None):
            raise ValueError("MiniMax-H3 takes keyframes ('image', extra_body 'last_image'), not a 'video'.")
        if getattr(req, "fps", None) not in (None, 24, 24.0):
            raise ValueError(f"MiniMax-H3 generates at 24 fps; got fps={req.fps!r}")
        if getattr(req, "n", None) not in (None, 1):
            raise ValueError(f"MiniMax-H3 generates one video per request; got n={req.n!r}")
        mk = _passthrough(req)
        with_audio = mk.pop("audio", None)
        if with_audio is None:  # unset or null: the default, sound
            with_audio = True
        if not isinstance(with_audio, bool):
            raise ValueError(f"extra_body 'audio' must be true or false; got {with_audio!r}")
        last_image = mk.pop("last_image", None)
        if getattr(req, "size", None):
            try:
                width, height = (int(v) for v in req.size.lower().split("x"))
            except ValueError:
                raise ValueError(f"size must be 'WxH' (e.g. '1344x768'); got {req.size!r}") from None
            mk.setdefault("width", width)
            mk.setdefault("height", height)
        for name in ("seed", "num_frames"):
            if getattr(req, name, None) is not None:
                mk.setdefault(name, getattr(req, name))
        refs = [(anchor, ref) for anchor, ref in (("first", getattr(req, "image", None)), ("last", last_image))
                if ref is not None]
        for anchor, ref in refs:
            if not isinstance(ref, str):
                name = "image" if anchor == "first" else "extra_body 'last_image'"
                raise ValueError(f"{name} must be a data URL; got {type(ref).__name__}")
        paths: list[str] = []
        try:
            for _, ref in refs:
                paths.append(media_io.resolve_media_ref(ref, upload_dir)[1])
        except BaseException:
            # a refused request is never submitted, so no deferred cleanup covers the
            # keyframe saved before the refusal
            media_io.remove_uploads({"image": paths}, upload_dir)
            raise
        if paths:
            mk["keyframe_anchors"] = [anchor for anchor, _ in refs]
        return SubmitArgs(
            text=req.prompt,
            file_paths={"image": paths} if paths else None,
            input_modalities=["image", "text"] if paths else ["text"],
            output_modalities=["video", "audio"] if with_audio else ["video"],
            model_kwargs=mk,
        )


class DiffusionImageAdapter(OpenAIAdapter):
    """Generic adapter for the DiT-scaffold image models (FLUX.2 klein, Z-Image, ...):
    text-to-image and reference-image editing.

    ``size`` ("WxH") maps to the models' ``width`` / ``height`` kwargs; ``seed`` is
    honoured by the conductor; every other knob (``num_inference_steps``,
    ``guidance_scale`` on models that take it, ``negative_prompt``) passes through
    ``extra_body``. ``n`` is served as ``n`` concurrent requests by the images handler,
    which the equal-shape batching then runs together.
    """

    supports_images = True

    def image_to_request(self, req: ImageGenerationRequest, upload_dir: Path) -> SubmitArgs:  # noqa: ARG002
        mk = _passthrough(req)
        _size_kwargs(getattr(req, "size", None), mk)
        if getattr(req, "seed", None) is not None:
            mk.setdefault("seed", req.seed)
        return SubmitArgs(
            text=req.prompt,
            input_modalities=["text"],
            output_modalities=["image"],
            model_kwargs=mk,
        )

    def image_edit_to_request(self, prompt: str, image_path: str, extra_kwargs: dict) -> SubmitArgs:
        mk = dict(extra_kwargs or {})
        _size_kwargs(mk.pop("size", None), mk)
        return SubmitArgs(
            text=prompt,
            file_paths={"image": [image_path]},
            input_modalities=["image", "text"],
            output_modalities=["image"],
            model_kwargs=mk,
        )

# Whisper-style control tokens: ``<|en|>`` (language), ``<|12.34|>`` (timestamp),
# and the task/format markers. ASR models render the ones that carry
# information (language, timestamps) into their text stream so the adapter can
# lift them out here. Everything else is dropped.
_CONTROL_TOKEN = re.compile(r"<\|([^|<>]*)\|>")
# a control token cut off by the end of the stream so far
_PARTIAL_CONTROL_TOKEN = re.compile(r"<(\|[^|<>]*\|?)?$")
_TIMESTAMP = re.compile(r"^\d+\.\d{2}$")
_LANGUAGE = re.compile(r"^[a-z]{2,3}$")


def _transcription_kwargs(req: TranscriptionRequest) -> dict:
    """Map the OpenAI transcription fields shared by every ASR model onto
    ``model_kwargs``. ``language`` / ``temperature`` / ``seed`` pass through
    under their own names; ``prompt`` becomes ``initial_prompt`` (the
    conditioning text, named as faster-whisper does — ``prompt`` itself is
    the request's text argument); a timestamped ``response_format`` or an
    explicit granularity asks the model for timestamps. A model that does not
    read one of them logs it as ignored. ``temperature`` goes only when sent:
    its 0.0 default would be logged on every request to a model without a
    sampler."""
    mk = _passthrough(req)
    if req.language:
        mk.setdefault("language", req.language)
    if req.prompt:
        mk.setdefault("initial_prompt", req.prompt)
    if "temperature" in req.model_fields_set and req.temperature is not None:
        mk.setdefault("temperature", req.temperature)
    if req.seed is not None:
        mk.setdefault("seed", req.seed)
    granularities = set(req.timestamp_granularities or ())
    if "word" in granularities:
        mk.setdefault("timestamps", "word")
    elif granularities or req.response_format in ("verbose_json", "srt", "vtt"):
        mk.setdefault("timestamps", "segment")
    # checked here too, so a bad knob is a 400 before a stream commits to a 200
    return normalize_generation_kwargs(mk)


class WhisperAdapter(OpenAIAdapter):
    """Whisper (large-v3, large-v3-turbo): speech-to-text.

    The transcript stream is Whisper's own token stream rendered as text.
    ``parse_transcript`` lifts ``<|xx|>`` language and ``<|s.ss|>`` timestamp
    tokens into :class:`Transcript` and ``stream_text`` hides them, but the model
    today forces ``language`` (default ``en``, no detection) and
    ``<|notimestamps|>``, so neither appears and long uploads are cut at fixed
    window boundaries.
    """

    supports_transcriptions = True
    # Whisper hears one 30 s window. The route cuts longer uploads into them and
    # runs them at once; ``long_form="sequential"`` asks for openai-whisper's
    # loop instead, each window starting where the previous one's last segment
    # closed.
    max_audio_seconds = 30.0
    long_form = "parallel"
    seeks_by_timestamps = True

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        return SubmitArgs(
            # Whisper is conditioned by its forced token prompt, not free text, so
            # ``prompt`` reaches the model as the ``initial_prompt`` kwarg
            # (``<|startofprev|>`` context).
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=_transcription_kwargs(req),
        )

    def stream_text(self, raw: str) -> str:
        raw = raw.partition(WORDS_MARKER)[0]  # word timings follow the transcript
        return _CONTROL_TOKEN.sub("", _PARTIAL_CONTROL_TOKEN.sub("", raw))

    def parse_transcript(self, text: str, req: TranscriptionRequest) -> Transcript:
        text, _, timed_words = text.partition(WORDS_MARKER)
        language, segments, parts, unfinished = _parse_timestamped(text)
        clean = " ".join(p.strip() for p in parts if p.strip())
        for idx, seg in enumerate(segments):
            seg["id"] = idx
        words = [
            {"word": seg["text"], "start": seg["start"], "end": seg["end"]}
            for seg in _parse_timestamped(timed_words)[1]
        ] if timed_words else []
        return Transcript(
            text=clean, language=language or req.language, segments=segments, words=words,
            unfinished=unfinished,
        )


def _parse_timestamped(text: str) -> tuple[str | None, list[dict], list[str], bool]:
    """Walk Whisper's rendered stream: ``(language, closed segments, text
    pieces in order, whether a segment was left open)``. A segment is the
    text between a start and an end timestamp; text outside timestamps is
    kept as is."""
    language: str | None = None
    segments: list[dict] = []
    parts: list[str] = []
    start: float | None = None
    buffer: list[str] = []
    cursor = 0
    for match in _CONTROL_TOKEN.finditer(text):
        span = text[cursor:match.start()]
        cursor = match.end()
        (buffer if start is not None else parts).append(span)
        token = match.group(1)
        if _TIMESTAMP.match(token):
            stamp = float(token)
            if start is None:
                start = stamp
            else:
                segment_text = "".join(buffer).strip()
                if segment_text:
                    segments.append({"start": start, "end": stamp, "text": segment_text})
                    parts.append(segment_text)
                buffer = []
                start = None
        elif language is None and _LANGUAGE.match(token):
            language = token
    tail = text[cursor:]
    (buffer if start is not None else parts).append(tail)
    if start is not None and "".join(buffer).strip():
        # an open segment at the end of the stream: keep its text, no end
        parts.append("".join(buffer).strip())
    return language, segments, parts, start is not None


class Qwen3ASRAdapter(OpenAIAdapter):
    """Qwen3-ASR: an LLM decoder that writes ``language {Name}<asr_text>{text}``
    (or the text alone when the language is forced). Hears up to 20 minutes per
    request, but the route cuts an upload into 30 s windows and runs them at once,
    which is several times faster and needs far fewer KV pages;
    ``window_seconds=1200`` asks for the whole file as one request. Continues a
    hypothesis through ``assistant_prefix``, which is what the realtime session
    needs."""

    supports_transcriptions = True
    supports_realtime_transcription = True
    max_audio_seconds = 1200.0
    window_seconds = 30.0
    long_form = "parallel"
    # 2.4 is Whisper's bound for a 30 s window. The ratio grows with length,
    # so a 20 minute transcript of ordinary speech can pass it.
    compression_ratio_threshold = None

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        kwargs = _transcription_kwargs(req)
        # the model writes no timestamps; the route's segments come from the windows
        kwargs.pop("timestamps", None)
        # checked here too so a streaming request gets a 400 before it starts
        if "<|audio_pad|>" in str(kwargs.get("initial_prompt") or ""):
            raise ValueError("the prompt must not contain <|audio_pad|>")
        return SubmitArgs(
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=kwargs,
        )

    def realtime_step_request(self, req: TranscriptionRequest, audio_path: str, prefix: str) -> SubmitArgs:
        args = self.transcription_to_request(req, audio_path)
        if prefix:
            args.model_kwargs["assistant_prefix"] = prefix
        return args

    def stream_text(self, raw: str) -> str:
        # A detected language opens the stream as ``language X<asr_text>``.
        # Hold the text back until the tag has arrived and show what follows
        # it. A forced language skips the line, so plain text streams as is.
        if ASR_TEXT_TAG in raw:
            return raw.split(ASR_TEXT_TAG, 1)[1]
        head = raw.lstrip()
        if head.startswith("language") and len(head) < 40 and "\n" not in head:
            return ""
        return raw

    def final_text(self, text: str) -> str:
        from mstar.model.qwen3_asr.repetition import fix_repetitions

        # the reference SDK collapses repetition loops in every finished transcript
        return fix_repetitions(text)

    def parse_transcript(self, text: str, req: TranscriptionRequest) -> Transcript:
        raw = text.strip()
        if ASR_TEXT_TAG not in raw:
            return Transcript(text=raw, language=req.language)
        meta, body = raw.split(ASR_TEXT_TAG, 1)
        language = None
        for line in meta.splitlines():
            line = line.strip()
            if line.lower().startswith("language "):
                language = line[len("language "):].strip() or None
                break
        if language and language.lower() == "none":
            language = None
        return Transcript(text=body.strip(), language=req.language or _qwen3_language_code(language))


def _qwen3_language_code(name: str | None) -> str | None:
    """The ISO code clients expect (what Whisper reports too) for a language
    name Qwen3-ASR wrote; a name outside its list passes through."""
    if not name:
        return None
    from mstar.model.qwen3_asr.config import LANGUAGE_CODES

    for code, canonical in LANGUAGE_CODES.items():
        if canonical.lower() == name.lower():
            return code
    return name


def _untimed_transcription_kwargs(req: TranscriptionRequest, model: str, *, translates: bool = False) -> dict:
    """``model_kwargs`` for a model that takes no conditioning text and emits
    no timestamps: the OpenAI ``prompt`` is dropped, granularities refused.
    Whisper's ``task`` is the caller's to read when the model ``translates``;
    otherwise anything but ``transcribe`` is refused, not silently ignored."""
    mk = _transcription_kwargs(req)
    mk.pop("initial_prompt", None)
    if req.timestamp_granularities:
        raise ValueError(f"{model} does not produce timestamps; leave timestamp_granularities unset")
    mk.pop("timestamps", None)
    if not translates:
        task = mk.pop("task", None)
        if task not in (None, "transcribe"):
            raise ValueError(f"{model} only transcribes; task must be 'transcribe'; got {task!r}")
    return mk


class _UntimedTranscriptionAdapter(OpenAIAdapter):
    """The FastConformer ASR models' adapters: plain text, which a
    SentencePiece vocabulary starts with a space."""

    # greedy, unconditioned windows: a retry could only swap a correct
    # transcript for a sampled one
    compression_ratio_threshold = None

    def stream_text(self, raw: str) -> str:
        # parse_transcript strips the text, so the deltas drop the leading
        # space too; lstrip keeps a growing stream growing
        return raw.lstrip()


class CanaryAdapter(_UntimedTranscriptionAdapter):
    """NVIDIA Canary: speech recognition, and translation to or from English.

    ``language`` is the speech's language (English by default); an
    ``extra_body`` ``target_language`` other than it asks for a translation.
    The decoder takes no free-text conditioning and emits no timestamps, so
    ``prompt`` is dropped and timestamp granularities are refused.
    """

    supports_transcriptions = True
    # Canary was trained on clips of up to 40 s; windows don't condition on
    # each other, so they run in parallel
    max_audio_seconds = 40.0
    long_form = "parallel"

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        from mstar.model.canary.config import check_task

        mk = _untimed_transcription_kwargs(req, "Canary", translates=True)
        # Whisper's convention: translate means into English
        task = mk.pop("task", None)
        if task not in (None, "transcribe", "translate"):
            raise ValueError(f"task must be 'transcribe' or 'translate'; got {task!r}")
        source = mk.get("language") or "en"
        target = mk.get("target_language") or ("en" if task == "translate" else source)
        mk["language"], mk["target_language"] = check_task(source, target)
        if not isinstance(mk.get("punctuation", True), bool):
            raise ValueError(f"punctuation must be true or false; got {mk['punctuation']!r}")
        return SubmitArgs(
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=mk,
        )


class CanaryQwenAdapter(_UntimedTranscriptionAdapter):
    """NVIDIA Canary-Qwen: English speech recognition by an LLM, under its
    trained instruction. OpenAI's ``prompt`` is context for the transcript
    (and carries the previous window in sequential long form), which this
    model was not trained to take, so it is dropped; no timestamps."""

    supports_transcriptions = True
    max_audio_seconds = 40.0
    long_form = "parallel"

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        from mstar.model.utils import base_language

        mk = _untimed_transcription_kwargs(req, "Canary-Qwen")
        if base_language(mk.get("language") or "en") != "en":
            raise ValueError("Canary-Qwen transcribes English only")
        return SubmitArgs(
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=mk,
        )


class TransducerAdapter(_UntimedTranscriptionAdapter):
    """NVIDIA Parakeet / Nemotron ASR: transducer speech recognition.

    Parakeet-TDT (``detects_language``) detects the language from the speech
    and refuses only a ``language`` it doesn't know; Nemotron takes it as its
    prompt (a locale such as ``en-US``, a bare code, or ``auto``), checked
    against the checkpoint's locales when the upload is preprocessed. Neither
    takes free-text conditioning or emits timestamps here.
    """

    supports_transcriptions = True
    # full attention over the clip; longer uploads run as independent windows
    max_audio_seconds = 600.0
    long_form = "parallel"

    def __init__(self, detects_language: bool = False):
        self.detects_language = detects_language

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        mk = _untimed_transcription_kwargs(req, "this model")
        if self.detects_language:
            from mstar.model.parakeet.config import check_detected_language

            check_detected_language(mk.get("language"))
        return SubmitArgs(
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=mk,
        )


class HiggsAudioAdapter(OpenAIAdapter):
    """Higgs-Audio v3 STT: an instruction-following LLM decoder, so the OpenAI
    ``prompt`` is the transcription instruction (the model has a default)."""

    supports_transcriptions = True
    # The model drops or repeats text on long audio, so uploads go as windows of
    # at most 30 s. It takes no previous text, so they run at once.
    max_audio_seconds = 30.0
    long_form = "parallel"

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        mk = _transcription_kwargs(req)
        mk.pop("initial_prompt", None)
        return SubmitArgs(
            text=req.prompt or "",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio", "text"],
            output_modalities=["text"],
            model_kwargs=mk,
        )


class TextChatAdapter(OpenAIAdapter):
    """Text-only LLMs: chat messages in, text out. The model's ``process_prompt``
    applies its own chat template; sampling fields reach it as model_kwargs."""

    supports_chat = True
    # set by a subclass whose output parser splits tool calls out of the reply
    serves_tool_calls = False

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        return self._llm_chat(req, upload_dir, images=False)

    def _llm_chat(self, req: ChatCompletionRequest, upload_dir: Path, *, images: bool) -> SubmitArgs:
        mk = _passthrough(req)
        _refuse_unserved_chat(req, mk, serves_tool_calls=self.serves_tool_calls)
        for name in ("max_tokens", "max_completion_tokens"):
            value = getattr(req, name, None)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        _apply_sampling(req, mk)
        mk = normalize_generation_kwargs(mk)
        text, file_paths, modalities, parts = flatten_messages(req.messages, upload_dir, allow_remote=False)
        other = sorted(set(modalities) - ({"text", "image"} if images else {"text"}))
        if other:
            media_io.remove_uploads(file_paths, upload_dir)
            takes = "text and images" if images else "text only"
            raise ValueError(f"this model takes {takes}; the messages carry {other}")
        if not text and not file_paths:
            raise ValueError("messages carry no text content")
        return SubmitArgs(
            text=text,
            file_paths=file_paths or None,
            input_modalities=modalities,
            output_modalities=["text"],
            model_kwargs=mk,
            prompt_parts=parts,
        )


# Without a grammar the prompt can open a call but not hold its name to the tools offered: a name the
# model made up would come back as text with a 200, to a request that required a call.
_REQUIRED_OVER_SEVERAL = ("tool_choice 'required' takes one tool, since the model would name the function and "
                          "could name one not offered; name it in tool_choice, or use 'auto'")


class GlmChatAdapter(TextChatAdapter):
    """GLM-5.2 / GLM-5.3: the messages with their roles, and ``tools``, go to
    the checkpoint's chat template; the reply comes back with
    ``reasoning_content`` and ``tool_calls`` split out (see ``glm_chat``).
    Anthropic's ``/v1/messages`` and OpenAI's ``/v1/responses`` are translated
    onto this chat.

    ``tool_choice`` is ``"auto"`` (default), ``"none"`` (the tools stay out of
    the prompt), ``"required"`` over one tool or a named function. With no
    grammar, the prompt forces the call: it ends in ``<tool_call>`` and the
    name. ``"required"`` over several tools is a 400, since the model would
    name the function and could name one not offered. The call opens the
    reply, so a forced call does not reason, and ``enable_thinking`` with it
    is a 400. ``parallel_tool_calls: false`` ends the request at the end of
    its first call, as does a named function: it is the one call asked for.

    ``enable_thinking`` (GLM-5.2 only: GLM-5.3 always reasons, and turning it
    off is a 400), ``reasoning_effort`` and ``clear_thinking`` reach the
    template, flat in ``extra_body`` or under ``chat_template_kwargs``, a flat
    key winning as on every chat (`_flatten_template_kwargs`); any other key
    reaches the model flat, which logs it as ignored, and a request field
    under ``chat_template_kwargs`` is a 400 on every chat.
    """

    supports_messages = True
    supports_responses = True
    serves_tool_calls = True

    def __init__(self, *, always_thinks: bool, reasoning_efforts: tuple[str, ...]):
        self.always_thinks = always_thinks
        # the template's reasoning_effort levels, least first; it reads any other as the last
        self.reasoning_efforts = reasoning_efforts

    def check_model(self, model) -> None:
        """What a chat lists is capped by the model's prompt limit (`ChatLimits`), so a model naming none is refused."""
        if ChatLimits.of(model).max_items is None:
            raise ValueError(f"{type(model).__name__} names no prompt limit (prompt_limit), which caps a GLM chat")

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits,
    ) -> SubmitArgs:
        # the served model's, which names a limit (check_model)
        glm_chat.check_counts(req.messages, (req.model_extra or {}).get("tools"), limits.max_items)
        # the template takes each turn from template_messages below, so the base checks read a copy
        checked = req.model_copy(update={"messages": _checked_messages(req.messages, _glm_prompt_reads)})
        args = super().chat_to_request(checked, upload_dir, limits)
        mk = args.model_kwargs
        tools, template_kwargs, forced = self._options(mk)
        thinking = template_kwargs.get("enable_thinking")
        if self.always_thinks and thinking is not None and not thinking:
            # the template has no switch, so off would still reason
            raise ValueError("this model always reasons; enable_thinking cannot turn it off")
        mk["messages"] = glm_chat.template_messages(req.messages)
        if tools:
            mk["tools"] = tools
        glm_chat.check_numbers([mk["messages"], tools])
        glm_chat.check_numbers(template_kwargs, integers=False)
        if forced is not None:
            # GLM-5.3's prompt ends inside <think>: an empty reasoning, as the template
            # renders a turn without one
            mk["reply_prefix"] = (glm_chat.THINK_END if self.always_thinks else "") + glm_chat.CALL_START + forced
        mk["chat_template_kwargs"] = template_kwargs
        return args

    def make_output_parser(self, req: ChatCompletionRequest) -> glm_chat.GlmReplyParser:
        # normalized as chat_to_request's are, so the parser and the prompt agree
        # (a flat null switch is unset in both)
        mk = normalize_generation_kwargs(_passthrough(req))
        # a named function is the one call asked for: the parser takes no other (below), so a second call would
        # come back as text
        single_call = mk.get("parallel_tool_calls") is False or isinstance(mk.get("tool_choice"), dict)
        tools, template_kwargs, forced = self._options(mk)
        # truthiness, as the GLM-5.2 template reads it
        thinking = self.always_thinks or bool(template_kwargs.get("enable_thinking", True))
        params = glm_chat.tool_parameters(tools) if tools else None
        if forced is not None:
            # the prompt opened a call to this function: a name the model goes on to write
            # (get_weather -> get_weather_hourly) is not another tool's call
            params = {forced: params[forced]}
        return glm_chat.GlmReplyParser(
            thinking=thinking, tools=params, forced_call=forced, single_call=single_call,
        )

    def _options(self, mk: dict) -> tuple[list | None, dict, str | None]:
        """Takes ``tools``, ``tool_choice`` and the template's keys out of ``mk``.
        The third is the function a forced ``tool_choice`` opens the reply's
        call to."""
        if "reply_prefix" in mk:
            raise ValueError("reply_prefix is not served; tool_choice sets what the reply opens with")
        # the deprecated names of tools and tool_choice: an off value drops
        functions, function_call = mk.pop("functions", None), mk.pop("function_call", None)
        if functions not in (None, []) or function_call not in (None, "none", "auto"):
            raise ValueError("functions and function_call are not served; send tools and tool_choice")
        # false ends the reply at its first call (the parser's single_call); read, not sent on
        parallel = mk.pop("parallel_tool_calls", None)
        if parallel is not None and not isinstance(parallel, bool):
            raise ValueError(f"parallel_tool_calls must be a boolean, got {parallel!r}")
        tools = mk.pop("tools", None) or None
        choice = mk.pop("tool_choice", None)
        names = list(glm_chat.tool_parameters(tools)) if tools is not None else []
        # no request field is nested by now (`_refuse_nested_request_fields`), only template variables
        _flatten_template_kwargs(mk)
        template_kwargs = {key: mk.pop(key) for key in GLM_TEMPLATE_KWARGS if key in mk}
        forced = None
        if choice == "none":
            tools = None
        elif choice == "required" or isinstance(choice, dict):
            if not names:
                raise ValueError(f"tool_choice {choice!r} needs tools")
            if choice == "required":
                if len(names) > 1:
                    raise ValueError(_REQUIRED_OVER_SEVERAL)
                forced = names[0]
            else:
                fn = choice.get("function")
                forced = fn.get("name") if choice.get("type") == "function" and isinstance(fn, dict) else None
                if forced not in names:
                    raise ValueError(f"tool_choice {choice!r} names no function in tools {names}")
            if template_kwargs.get("enable_thinking"):
                raise ValueError("a forced tool call opens the reply, which leaves no room to reason; "
                                 "leave enable_thinking unset, or use tool_choice 'auto'")
            if not self.always_thinks:
                # the prompt ends in <think></think>, as a turn that does not reason
                template_kwargs["enable_thinking"] = False
        elif choice not in (None, "auto"):
            raise ValueError(f"tool_choice takes 'auto', 'none', 'required' or "
                             f"{{'type': 'function', 'function': {{'name': ...}}}}; got {choice!r}")
        return tools, template_kwargs, forced


class InklingChatAdapter(TextChatAdapter):
    """Inkling 2: the messages with their roles, past reasoning and calls, and the tool fields go to the model's
    prompt (`inkling2.prompt`); the reply comes back with ``reasoning_content`` and ``tool_calls`` split out, as
    vLLM's and SGLang's ``inkling`` parsers split it (`inkling_chat`).

    ``tool_choice`` is ``"auto"`` (default), ``"none"`` (only developer tools remain, calls are suppressed),
    ``"required"`` or a named function, which the prompt asks for in the reference's words, the named function
    the only tool it declares.

    A named function, and ``"required"`` where the request's ``tools`` hold one tool, always get that call: the
    prompt ends inside it (``forced_call``), as GLM's forced calls open, so no reasoning comes before it.
    ``"required"`` over several tools is asked for and not held to, as on vLLM (SGLang can hold it with a
    structural tag), so the reply may be text, with ``finish_reason: "stop"``. A reply under ``"required"`` may
    go on after its first call, with reasoning, text or more calls, unless ``parallel_tool_calls`` is false.

    ``parallel_tool_calls: false`` ends the request at the end of its first call, as does a named function, so a
    second call drops. ``reasoning_effort`` reaches the prompt as on the text chat, top level or in
    ``chat_template_kwargs``. ``stop`` ends the answer at a stop string, as on GLM's chat.
    """

    serves_tool_calls = True

    def chat_to_request(
        self, req: ChatCompletionRequest, upload_dir: Path, limits: ChatLimits | None = None,
    ) -> SubmitArgs:
        # the prompt takes each turn from the messages below, so the base checks read a copy
        checked = req.model_copy(update={"messages": _checked_messages(req.messages, _inkling_prompt_reads)})
        images = limits is not None and limits.images
        args = self._llm_chat(checked, upload_dir, images=images)
        try:
            mk = args.model_kwargs
            self._tool_fields(mk)
            messages = glm_chat.template_messages(req.messages, developer="developer")
            if images:
                # Only image positions belong in the prompt. The data worker reads the uploaded files.
                for message in messages:
                    content = message.get("content")
                    if not isinstance(content, list):
                        continue
                    for i, part in enumerate(content):
                        kind = part.get("type") if isinstance(part, dict) else None
                        if kind == "image_url":
                            ref = part.get("image_url")
                            url = ref.get("url") if isinstance(ref, dict) else None
                            if not isinstance(url, str) or url[:11].lower() != "data:image/":
                                raise ValueError("image_url needs an image data URL")
                            content[i] = {"type": "image"}
                        elif kind in ("image", "input_image", "image_pil", "audio_url", "video_url", "input_audio"):
                            raise ValueError("Inkling chat takes images as image_url parts")
            mk["messages"] = messages
            glm_chat.check_numbers([messages, mk.get("tools")])
        except BaseException:
            if args.file_paths:
                media_io.remove_uploads(args.file_paths, upload_dir)
            raise
        return args

    def make_output_parser(self, req: ChatCompletionRequest) -> inkling_chat.InklingReplyParser:
        # normalized as chat_to_request's are, so the parser and the prompt agree
        mk = normalize_generation_kwargs(_passthrough(req))
        single_call = mk.get("parallel_tool_calls") is False or isinstance(mk.get("tool_choice"), dict)
        # Developer messages can declare tools even when the request has no top-level tools.
        calls = mk.get("tool_choice") != "none"
        self._tool_fields(mk)
        return inkling_chat.InklingReplyParser(forced_call=mk.get("forced_call"), single_call=single_call, calls=calls)

    def _tool_fields(self, mk: dict) -> None:
        """Refuses tool fields of a shape the prompt can't serve, and leaves in ``mk`` what changes the prompt:
        unless ``tool_choice`` is ``"none"``, the tools, a ``tool_choice`` of ``"required"`` or a named function,
        the function whose call it forces (``forced_call``), and ``parallel_tool_calls: false``. What a choice
        needs of the tools declared, which a developer message adds to, the prompt checks (`inkling2.prompt`)."""
        for key in ("reply_prefix", "forced_call"):
            if key in mk:
                raise ValueError(f"{key} is not served; tool_choice sets what the reply opens with")
        functions, function_call = mk.pop("functions", None), mk.pop("function_call", None)
        if functions not in (None, []) or function_call not in (None, "none", "auto"):
            raise ValueError("functions and function_call are not served; send tools and tool_choice")
        parallel = mk.pop("parallel_tool_calls", None)
        if parallel is not None and not isinstance(parallel, bool):
            raise ValueError(f"parallel_tool_calls must be a boolean, got {parallel!r}")
        tools = mk.pop("tools", None) or None
        names = list(glm_chat.tool_parameters(tools)) if tools is not None else []
        choice = mk.pop("tool_choice", None)
        fn = choice.get("function") if isinstance(choice, dict) and choice.get("type") == "function" else None
        named = isinstance(fn, dict) and isinstance(fn.get("name"), str)
        if choice not in (None, "auto", "none", "required") and not named:
            raise ValueError(f"tool_choice takes 'auto', 'none', 'required' or "
                             f"{{'type': 'function', 'function': {{'name': ...}}}}; got {choice!r}")
        if choice == "none":
            return
        if tools is not None:
            mk["tools"] = tools
        if choice == "required" or named:
            mk["tool_choice"] = choice
        if named:
            mk["forced_call"] = fn["name"]
        elif choice == "required" and len(names) == 1:
            mk["forced_call"] = names[0]
        if parallel is False:
            mk["parallel_tool_calls"] = False


class OmnilingualASRAdapter(OpenAIAdapter):
    """Omnilingual ASR CTC: speech-to-text in 1,600+ languages, no language code.

    The model hears at most 40 s (the reference rejects longer clips) and is
    most accurate on shorter ones, so a clip of up to 20 s is transcribed
    whole, exactly as the reference does, and a longer upload is cut into the
    fewest windows of at most 16 s, of about equal length, each ending at the
    quietest 0.1 s within 5 s of its boundary. The windows run in parallel: a
    CTC model takes no conditioning text, so they are independent.
    ``window_seconds`` in extra_body (5 to 40) sets both lengths for one
    request. ``language``, ``prompt`` and ``temperature`` have no
    effect (argmax CTC decoding has nothing to condition or sample). There
    are no timestamps: each window with text is one segment spanning it, so
    ``srt`` / ``vtt`` get one cue and ``verbose_json`` one segment per window.
    """

    supports_transcriptions = True
    max_audio_seconds = 40.0
    # CER on FLEURS concatenations is lowest with clips up to 20 s heard whole
    # and longer ones cut into balanced windows of at most 16 s at a pause (40 s
    # windows more than double it)
    window_seconds = 16.0
    whole_seconds = 20.0
    balanced_windows = True
    window_search_seconds = 5.0
    window_frame_seconds = 0.1
    long_form = "parallel"
    # argmax decoding has no temperature to fall back to
    compression_ratio_threshold = None

    def transcription_to_request(self, req: TranscriptionRequest, audio_path: str) -> SubmitArgs:
        return SubmitArgs(
            text="",
            file_paths={"audio": [audio_path]},
            input_modalities=["audio"],
            output_modalities=["text"],
            model_kwargs=_transcription_kwargs(req),
        )


# Only models with an OpenAI-standard surface are registered. Action/world-model
# models (pi05, vjepa2) are deliberately absent → /v1/* 404s; use /generate.
ADAPTER_REGISTRY: dict[str, OpenAIAdapter] = {
    "bagel": BagelAdapter(),
    "chatterbox": ChatterboxAdapter(),
    "chatterbox_multilingual": ChatterboxAdapter(),
    "chatterbox_turbo": ChatterboxAdapter(),
    "fish_s2_pro": FishS2ProAdapter(),
    "cosyvoice3": CosyVoice3Adapter(),
    "qwen3_omni": Qwen3OmniAdapter(),
    "omnivoice": OmniVoiceAdapter(),
    "orpheus": OrpheusAdapter(),
    "qwen3_tts": Qwen3TTSAdapter(),
    "qwen3_tts_1p7b": Qwen3TTSAdapter(),
    "qwen3_tts_voicedesign": Qwen3TTSAdapter(),
    "qwen3_tts_base": Qwen3TTSAdapter(),
    "kokoro": KokoroAdapter(),
    "voxcpm2": VoxCPM2Adapter(),
    "cosmos3": Cosmos3Adapter(),
    "cosmos3_droid": Cosmos3Adapter(),
    "cosmos3_edge": Cosmos3EdgeAdapter(),
    # no chat: the policy checkpoint ships no vision encoder, so its deployment has no reasoner
    "cosmos3_edge_droid": Cosmos3Adapter(),
    "cosmos3_super": Cosmos3Adapter(),
    "cosmos3_super_i2v_4step": Cosmos3Adapter(),
    "cosmos3_super_t2i_4step": Cosmos3Adapter(),
    "wan22": Wan22Adapter(),
    "ltx2_5": LTX25Adapter(),
    "minimax_h3": MiniMaxH3Adapter(),
    "whisper_large": WhisperAdapter(),
    "whisper_large_v3_turbo": WhisperAdapter(),
    "qwen3_asr": Qwen3ASRAdapter(),
    "qwen3_asr_realtime": Qwen3ASRAdapter(),
    "canary": CanaryAdapter(),
    "canary_qwen": CanaryQwenAdapter(),
    "parakeet": TransducerAdapter(detects_language=True),
    "nemotron_asr": TransducerAdapter(),
    "higgs_audio": HiggsAudioAdapter(),
    "omnilingual_asr_ctc_300m": OmnilingualASRAdapter(),
    "omnilingual_asr_ctc_1b": OmnilingualASRAdapter(),
    "omnilingual_asr_ctc_3b": OmnilingualASRAdapter(),
    "omnilingual_asr_ctc_7b": OmnilingualASRAdapter(),
    "flux2_klein": DiffusionImageAdapter(),
    "flux2_klein_9b": DiffusionImageAdapter(),
    "z_image_turbo": DiffusionImageAdapter(),
    "glm52": GlmChatAdapter(always_thinks=False, reasoning_efforts=("high", "max")),
    "glm5_next": GlmChatAdapter(always_thinks=True, reasoning_efforts=("low", "high", "max")),
    # reasoning, content and tool calls split as vLLM's and SGLang's inkling parsers split them
    "inkling2_mini": InklingChatAdapter(),
    # chat with images; reasoning_effort and the sampling defaults are the model's
    "muse_glimmer": Qwen3_5Adapter(),
    # chat with images and audio (image_url, audio_url and input_audio parts)
    "phi4mm": Qwen3_5Adapter(),
    "ripple_65b": TextChatAdapter(),
    # image_url and text parts in, text out, like Qwen3.5's chat
    "deepseek_ocr": Qwen3_5Adapter(),
}

# One key per size; every size takes the same adapter.
ADAPTER_REGISTRY.update({
    f"qwen3_5_{size}b": Qwen3_5Adapter() for size in QWEN_3_5_DENSE_SIZES
})
# Qwen3.8-27B is the Qwen3.5 architecture and chat template family.
ADAPTER_REGISTRY["qwen3_8_27b"] = Qwen3_5Adapter()
# dense Qwen3, text only: the model applies its own chat template
ADAPTER_REGISTRY["qwen3_8b"] = TextChatAdapter()


def get_adapter(model_name: str) -> OpenAIAdapter | None:
    return ADAPTER_REGISTRY.get(model_name)
