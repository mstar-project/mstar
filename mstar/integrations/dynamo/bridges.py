"""Bridge Dynamo endpoint requests onto an embedded APIServer.

The Dynamo frontend forwards OpenAI request bodies to Text-input backends
(the backend owns templating/tokenization). Requests are translated through
the same per-model adapters the native ``/v1`` routes use, submitted via
``APIServer.submit_request``, and results stream back from
``iter_result_chunks``:

- chat: OpenAI ``chat.completion.chunk`` dicts, one per text delta
  (the envelope the frontend expects from Text/Chat backends);
- images: a single ``{"created": ..., "data": [{"b64_json": ...}]}``
  response after all image chunks arrive;
- speech: a single ``NvAudioSpeechResponse``-shaped dict; the frontend
  unwraps ``b64_json`` into a raw audio-bytes response;
- videos: a single ``NvVideosResponse``-shaped dict carrying the mp4 as
  ``b64_json``, served on its own endpoint (a minimal video body is not
  distinguishable from an image body, so they can't share one);
- realtime: OpenAI Realtime events over a bidirectional endpoint
  (:class:`RealtimeBridge`) — appended audio is committed into independent
  chat-shaped requests whose text/audio chunks stream back as
  ``response.*`` events.
- tensor: KServe Predict v2 requests (the frontend's ``ModelInfer`` /
  ``ModelStreamInfer`` gRPC route) translated through a per-model
  :data:`TENSOR_SPECS` entry (:class:`TensorBridge`); pi05 maps camera
  frames + state + prompt onto the multipart shape ``/generate`` takes
  and returns the action trajectory as one Float32 tensor; vjepa2_ac
  maps an encoded context clip + action/state trajectories onto the
  same shape and returns predicted latent grids — one batched
  response by default, one response per rollout step when the
  request parameters ask for ``stream_rollout``.
- transcriptions: Dynamo's ``NvCreateAudioTranscriptionRequest`` (the upload
  as ``audio_b64``) transcribed by ``transcription_driver``, which windows
  long uploads, limits and cleans them up as mstar-server's route does; one
  ``NvAudioTranscriptionResponse``-shaped dict (``json`` or
  ``verbose_json``) comes back, on its own endpoint.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import importlib.util
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from mstar.api_server.openai._util import check_inline_result, image_count
from mstar.api_server.openai.adapters import (
    CHAT_ENVELOPE_KEYS,
    ChatLimits,
    OpenAIAdapter,
    SubmitArgs,
    _refuse_tool_calls,
)
from mstar.api_server.openai.protocol import (
    ChatCompletionRequest,
    ImageGenerationRequest,
    SpeechRequest,
    TranscriptionRequest,
    VideoGenerationRequest,
)
from mstar.api_server.openai.realtime_events import (
    content_event,
    decode_base64,
    error_event,
    response_object,
    server_event,
)
from mstar.utils.client_errors import scrub_paths
from mstar.utils.generation_kwargs import offset_seed
from mstar.utils.utf8_stream import Utf8Stream

if TYPE_CHECKING:
    from mstar.api_server.entrypoint import APIServer
    from mstar.api_server.request_types import ResultChunk

logger = logging.getLogger(__name__)

# Dropped before validation so they don't reach model_kwargs through the
# extra-field passthrough. The protocol models use extra="allow", so any
# field that is neither typed nor stripped flows to the model verbatim —
# that is how documented extra_body knobs (top_k, repetition_penalty,
# ignore_eos) reach a model. Two tiers:
#   - Dynamo router/frontend envelope fields: never model input.
#   - OpenAI-standard fields with no M* mapping: stripped so they don't
#     pollute model_kwargs. When a model starts consuming min_tokens or
#     eos_token_ids, delete it here and it flows through. The rest are
#     ``adapters.CHAT_ENVELOPE_KEYS``, which every chat adapter drops as
#     well; this strips them from every body, image and video too.
_STRIP_KEYS = {
    # Dynamo envelope / bookkeeping
    "routing", "output_options", "sampling_options", "stop_conditions",
    "token_ids", "batch_token_ids", "bootstrap_info", "multi_modal_data",
    "guided_decoding",
    "nvext", "extra_args", "annotations", "trace", "disaggregated_params",
    "backend_instance_id",
    # OpenAI-standard, no M* mapping today. Not tools, tool_choice, the
    # penalties, logit_bias, logprobs, top_logprobs or response_format: the chat
    # adapter refuses a chat that sets one of them on.
    "min_tokens", "eos_token_ids", *CHAT_ENVELOPE_KEYS,
}

# Image-request fields that ride nvext (mirrors Dynamo's NvCreateImageRequest);
# flattened onto the adapter request so they pass through as model_kwargs.
_IMAGE_NVEXT_KEYS = ("negative_prompt", "num_inference_steps", "guidance_scale", "seed")

# Video-request fields that ride nvext (mirrors Dynamo's NvCreateVideoRequest).
# fps / num_frames are first-class fields on the M* video request; the rest
# pass through as model_kwargs.
_VIDEO_NVEXT_KEYS = (
    "negative_prompt", "num_inference_steps", "guidance_scale", "seed",
    "fps", "num_frames",
)


def _clean(request: dict) -> dict:
    return {k: v for k, v in request.items() if k not in _STRIP_KEYS}


def _image_body(request: dict) -> dict:
    """NvCreateImageRequest -> body for the native image request model."""
    check_inline_result(request.get("response_format"))  # n is served, as on the native route
    body = _clean(request)
    body.pop("response_format", None)  # checked above; null would fail the request model
    for key in _IMAGE_NVEXT_KEYS:
        value = (request.get("nvext") or {}).get(key)
        if value is not None:
            body.setdefault(key, value)
    return body


def _video_body(request: dict) -> dict:
    """NvCreateVideoRequest -> body for the native video request model."""
    check_inline_result(request.get("response_format"))
    if request.get("output_format") not in (None, "mp4"):
        raise ValueError(f"unsupported output_format {request['output_format']!r}; only 'mp4'")
    body = _clean(request)
    body.pop("response_format", None)  # checked above; null would fail the request model
    for key in _VIDEO_NVEXT_KEYS:
        value = (request.get("nvext") or {}).get(key)
        if value is not None:
            body.setdefault(key, value)
    # An explicit num_frames wins; otherwise derive it from fps * seconds
    # when both are present. With neither, the model's defaults apply.
    seconds = body.pop("seconds", None)
    if body.get("num_frames") is None and seconds and body.get("fps"):
        body["num_frames"] = int(round(body["fps"] * seconds))
    body.pop("output_format", None)
    body.pop("stream", None)
    reference = body.pop("input_reference", None)
    if reference:
        body["image"] = reference  # image-to-video conditioning
    return body


def _speech_body(request: dict) -> dict:
    """NvCreateAudioSpeechRequest -> body for the native speech request model."""
    if request.get("data_source") == "url":
        raise ValueError("data_source 'url' needs a media store; use 'b64_json'")
    # For speech, response_format is the audio codec (wav/mp3/...); null is the default.
    fmt = (request.get("response_format") or "wav").lower()
    body = _clean(request)
    body.pop("data_source", None)
    body["response_format"] = fmt
    return body


if importlib.util.find_spec("dynamo") is None:
    # the bridges are importable (and tested) without the dynamo extra
    _PUBLIC_400_BASES: tuple[type[Exception], ...] = (ValueError,)
else:
    from dynamo.llm.exceptions import InvalidArgument as _DynamoInvalidArgument

    _PUBLIC_400_BASES = (_DynamoInvalidArgument, ValueError)


class _BadRequestError(*_PUBLIC_400_BASES):
    """A refusal whose text reaches the client: an HTTP 400, or an error event
    with code 400 once a stream has started.

    Dynamo shows a handler's error text to the client only when it raised
    Dynamo's ``InvalidArgument``; any other exception, a ``ValueError``
    included, reaches the client as a generic message.
    """

    status_code = code = 400


class _EngineRefusalError(Exception):
    """Dynamo reads both ``code`` and ``message`` to preserve HTTP status codes
    404, 409, 413, 429 and 503. It substitutes its own status text for non-400
    codes and passes through custom text only for 400 (``_BadRequestError``).
    """

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = self.code = status_code
        self.message = message


@contextlib.contextmanager
def _refused_as_bad_request(statuses: tuple[int, ...] = (400,)):
    """A ``ValueError`` or ``TypeError`` is the client's: it is refused with its
    text, server paths cut to base names, as the native routes refuse one
    (``exception_status_text``). So is an ``APIError`` carrying one of
    ``statuses``: ``submit_request`` raises a 400 for an unknown LoRA adapter,
    and a transcription a 400 or 413."""
    try:
        yield
    except _BadRequestError:
        raise
    except ValueError as exc:
        raise _BadRequestError(scrub_paths(str(exc))) from exc
    except TypeError as exc:
        # Match native routes (400 via exception_status_text) while logging the traceback so
        # internal signature drift or adapter TypeErrors are never silently swallowed.
        logger.error("dynamo bridge TypeError refused as 400: %s", exc, exc_info=exc)
        raise _BadRequestError(scrub_paths(str(exc))) from exc
    except Exception as exc:
        if getattr(exc, "status_code", None) not in statuses:
            raise
        detail = getattr(exc, "detail", None)
        raise _BadRequestError(scrub_paths(str(exc if detail is None else detail))) from exc


def _error_chunk_error(chunk: ResultChunk) -> Exception:
    """Only 4xx and 503 are intentional refusals. Keep other failures private."""
    text = chunk.data.decode("utf-8", "replace")
    metadata = getattr(chunk, "metadata", None)
    status = metadata.get("status") if isinstance(metadata, dict) else None
    if isinstance(status, int):
        if status == 400:
            return _BadRequestError(scrub_paths(text))
        if 400 < status < 500 or status == 503:
            return _EngineRefusalError(status, scrub_paths(text))
    return RuntimeError(text)


class RequestBridge:
    """Translate one endpoint's requests for a single embedded server."""

    def __init__(self, server: APIServer, adapter: OpenAIAdapter, served_model_name: str):
        self.server = server
        self.adapter = adapter
        self.served_model_name = served_model_name

    async def generate(self, request: dict, context=None):
        """Endpoint handler. Chat, speech, and image requests share the
        endpoint; their bodies are distinguishable — chat carries
        ``messages``, speech carries ``input``, images carry ``prompt``."""
        if "messages" in request:
            async for out in self._chat(request, context):
                yield out
        elif "input" in request:
            yield await self._speech(request, context)
        elif "prompt" in request:
            yield await self._images(request, context)
        else:
            raise _BadRequestError(
                "request has none of 'messages' (chat), 'input' (speech), 'prompt' (images)"
            )

    # ------------------------------------------------------------------
    # chat
    # ------------------------------------------------------------------

    async def _chat(self, request: dict, context):
        body = _clean(request)
        # Dynamo reads a client's chat_template_kwargs into chat_template_args and
        # forwards it under that name; Qwen3.5 and Cosmos3-Edge read enable_thinking from it
        if "chat_template_args" in body:
            body.setdefault("chat_template_kwargs", body.pop("chat_template_args"))
        modalities = body.get("modalities")
        if modalities and set(modalities) != {"text"}:
            # Dynamo's chat stream delta carries no audio/image fields, so
            # non-text chat output cannot reach the client here. Don't run
            # the model for outputs that would be dropped — speech lives on
            # /v1/audio/speech, live audio on /v1/realtime.
            logger.warning(
                "chat request asked for modalities %s; forcing text-only on this endpoint",
                modalities,
            )
            body["modalities"] = ["text"]
        with _refused_as_bad_request():
            req = ChatCompletionRequest.model_validate(body)
            # the bridge parses no tool call out of a reply, even where the adapter serves them
            _refuse_tool_calls(req.model_extra or {})
            if self.adapter.stop_strings(req):
                # matched on the decoded answer by the native chat route; the bridge streams
                # the model's text as it comes and would run past the stop
                raise ValueError("stop is not supported on this endpoint")
            args = self.adapter.chat_to_request(req, self.server.upload_dir, ChatLimits.of(self.server.model))
        rid = self._submit(args, prefix="chatcmpl")
        created = int(time.time())

        def envelope(delta: dict, finish: str | None = None) -> dict:
            return {
                "id": rid,
                "created": created,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                "model": self.served_model_name,
                "object": "chat.completion.chunk",
            }

        cancelled = False
        dropped: set[str] = set()
        text = Utf8Stream()
        try:
            async for chunk in _stream_chunks(self.server, rid, context):
                if chunk.modality == "text":
                    # a token that completes no character (or an end token) sends no delta
                    if content := text.feed(chunk.data):
                        yield envelope({"role": "assistant", "content": content})
                elif chunk.modality == "error":
                    raise _error_chunk_error(chunk)
                else:
                    dropped.add(chunk.modality)
            cancelled = _client_gone(context)
            if not cancelled:
                if tail := text.flush():
                    yield envelope({"role": "assistant", "content": tail})
                yield envelope({"role": "assistant", "content": ""}, finish="stop")
        finally:
            self.server.abort_request(rid)
            if dropped:
                logger.info(
                    "request %s produced non-text chunks (%s) that chat deltas cannot carry",
                    rid, ", ".join(sorted(dropped)),
                )
            logger.info("request %s finished (cancelled=%s)", rid, cancelled)

    # ------------------------------------------------------------------
    # images
    # ------------------------------------------------------------------

    async def _images(self, request: dict, context) -> dict:
        with _refused_as_bad_request():
            body = _image_body(request)
            req = ImageGenerationRequest.model_validate(body)

            reference = body.get("input_reference")
            if reference:
                from mstar.api_server import media_io
                # one engine request, as on the native route, which refuses an n it would drop
                check_inline_result(None, req.n)
                _, path = media_io.resolve_media_ref(reference, self.server.upload_dir)
                extra = dict(req.model_extra or {})
                extra.pop("input_reference", None)
                # seed is a declared field, so model_extra never carries it; the
                # edit adapter expects it in extra_kwargs (the native multipart
                # route feeds it from a form field).
                if req.seed is not None:
                    extra.setdefault("seed", req.seed)
                submits = [self.adapter.image_edit_to_request(req.prompt, path, extra)]
            else:
                # OpenAI ``n``: n engine requests submitted up front, image i
                # seeded seed + i — the native create_images contract, so image 0
                # is bit-identical to the same request with n=1.
                args = self.adapter.image_to_request(req, self.server.upload_dir)
                n = image_count(req)
                submits = [args]
                seed = args.model_kwargs.get("seed")
                for i in range(1, n):
                    kwargs = dict(args.model_kwargs)
                    if seed is not None:
                        kwargs["seed"] = offset_seed(int(seed), i)
                    submits.append(dataclasses.replace(args, model_kwargs=kwargs))

        rids = [self._submit(args, prefix="img") for args in submits]
        images: list[bytes] = []
        try:
            for rid in rids:
                async for chunk in _stream_chunks(self.server, rid, context):
                    if chunk.modality == "image":
                        images.append(chunk.data)
                    elif chunk.modality == "error":
                        raise _error_chunk_error(chunk)
                if _client_gone(context):
                    break
        finally:
            for rid in rids:
                self.server.abort_request(rid)

        if _client_gone(context):
            raise RuntimeError("request cancelled")
        if len(images) < len(rids):
            raise RuntimeError(f"produced {len(images)} of {len(rids)} images")
        return {
            "created": int(time.time()),
            "data": [{"b64_json": base64.b64encode(img).decode("ascii")} for img in images],
        }

    # ------------------------------------------------------------------
    # speech
    # ------------------------------------------------------------------

    async def _speech(self, request: dict, context) -> dict:
        """``/v1/audio/speech`` bodies (``NvCreateAudioSpeechRequest`` in, one
        ``NvAudioSpeechResponse`` out; the frontend unwraps ``b64_json`` into
        a raw audio-bytes response with the codec's content type)."""
        started = time.monotonic()
        with _refused_as_bad_request():
            body = _speech_body(request)
            from mstar.api_server import media_io
            model = self.server.model
            sample_rate = model.get_output_sample_rate("audio") if model is not None else 24000
            # refuse a codec we cannot produce before the request costs GPU time
            fmt = media_io.check_audio_format(body["response_format"], sample_rate=sample_rate)
            req = SpeechRequest.model_validate(body)
            args = self.adapter.speech_request(req, self.server.upload_dir)

        rid = self._submit(args, prefix="speech")
        pcm = bytearray()
        try:
            async for chunk in _stream_chunks(self.server, rid, context):
                if chunk.modality == "audio":
                    pcm.extend(chunk.data)
                elif chunk.modality == "error":
                    raise _error_chunk_error(chunk)
        finally:
            self.server.abort_request(rid)

        if _client_gone(context):
            raise RuntimeError("request cancelled")
        if not pcm:
            raise RuntimeError("no audio produced")
        audio_bytes, _ = media_io.pcm16_to_container(bytes(pcm), sample_rate, fmt)
        return {
            "id": rid,
            "object": "audio.speech",
            "model": self.served_model_name,
            "status": "completed",
            "progress": 100,
            "created": int(time.time()),
            "data": [{
                "output_format": fmt,
                "b64_json": base64.b64encode(audio_bytes).decode("ascii"),
            }],
            "inference_time_s": round(time.monotonic() - started, 3),
        }

    # ------------------------------------------------------------------
    # videos
    # ------------------------------------------------------------------

    async def videos(self, request: dict, context=None):
        """Dedicated endpoint handler for ``/v1/videos`` bodies
        (``NvCreateVideoRequest`` in, one ``NvVideosResponse`` out)."""
        started = time.monotonic()
        with _refused_as_bad_request():
            body = _video_body(request)
            req = VideoGenerationRequest.model_validate(body)
            check_inline_result(req.response_format, req.n)  # one engine request, one video
            args = self.adapter.video_to_request(req, self.server.upload_dir)

        rid = self._submit(args, prefix="vid")
        videos: list[bytes] = []
        audios = []
        try:
            async for chunk in _stream_chunks(self.server, rid, context):
                if chunk.modality == "video":
                    videos.append(chunk.data)
                elif chunk.modality == "audio":
                    audios.append(chunk)
                elif chunk.modality == "error":
                    raise _error_chunk_error(chunk)
        finally:
            self.server.abort_request(rid)

        if _client_gone(context):
            raise RuntimeError("request cancelled")
        if not videos:
            raise RuntimeError("no video produced")
        # Mirror the native videos route: a sound request also emits a raw PCM
        # chunk per video, muxed into the mp4 as an AAC track and rescaled to
        # the request frame rate; a failed mux degrades to the plain video.
        request_fps = args.model_kwargs.get("fps")
        data = []
        for i, video in enumerate(videos):
            if i < len(audios):
                from mstar.api_server import media_io
                audio = audios[i]
                try:
                    # ffprobe + ffmpeg, up to minutes: off the event loop every request shares
                    video = await asyncio.to_thread(
                        media_io.mux_mp4_with_pcm16,
                        video,
                        audio.data,
                        sample_rate=int((audio.metadata or {}).get("sample_rate", 48000)),
                        num_channels=int((audio.metadata or {}).get("num_channels", 2)),
                        video_fps=float(request_fps) if request_fps else None,
                    )
                except Exception:  # noqa: BLE001 — degrade to video-only, keep serving
                    logger.exception("Muxing generated audio into the mp4 failed; returning video only")
            data.append({
                "output_format": "mp4",
                "b64_json": base64.b64encode(video).decode("ascii"),
            })
        yield {
            "id": rid,
            "object": "video",
            "model": self.served_model_name,
            "status": "completed",
            "progress": 100,
            "created": int(time.time()),
            "data": data,
            "inference_time_s": round(time.monotonic() - started, 3),
        }

    # ------------------------------------------------------------------
    # transcriptions
    # ------------------------------------------------------------------

    async def transcriptions(self, request: dict, context=None):
        """Dedicated endpoint handler for ``/v1/audio/transcriptions``
        (``NvCreateAudioTranscriptionRequest`` in, one
        ``NvAudioTranscriptionResponse`` out), transcribed by
        ``transcription_driver``."""
        from mstar.api_server.openai import transcription_driver

        with _refused_as_bad_request():
            # off the event loop: an upload is up to 23 MiB of base64
            upload = await asyncio.to_thread(_transcription_upload, request)
        # a ValueError, TypeError, 400 or 413 keeps its text as a 400; anything
        # else is the server's
        with _refused_as_bad_request(_TRANSCRIPTION_REFUSALS):
            planner = await transcription_driver.plan_upload(
                self.server, self.adapter, upload.req, upload.audio, upload.filename,
            )
        req = upload.req
        # the upload is saved: neither its base64 nor its bytes outlive planning
        del request, upload
        if _client_gone(context):
            # it left while the upload was decoded and planned: nothing goes to the engine
            planner.cleanup()
            raise RuntimeError("request cancelled")
        with _refused_as_bad_request(_TRANSCRIPTION_REFUSALS):
            result = await transcription_driver.run(
                self.server, self.adapter, req, planner, raw_request=_ContextDisconnect(context),
            )
        if result is None or _client_gone(context):
            raise RuntimeError("request cancelled")
        # NvAudioTranscriptionResponse has no id, model or created, unlike the other routes' bodies
        yield transcription_driver.response_body(result, req)

    # ------------------------------------------------------------------

    def _submit(self, args: SubmitArgs, prefix: str) -> str:
        return _submit(self.server, args, prefix)


# the formats Dynamo's route accepts; both come back as JSON
_TRANSCRIPTION_FORMATS = ("json", "verbose_json")
_TRANSCRIPTION_FIELDS = ("language", "prompt", "response_format", "temperature", "timestamp_granularities")
# transcription_driver's refusals: a 413 (an upload over the duration limit) keeps
# its text as a 400, since Dynamo shows the text of no other status
_TRANSCRIPTION_REFUSALS = (400, 413)


class _TranscriptionUpload(NamedTuple):
    audio: bytes
    filename: str | None
    req: TranscriptionRequest


def _transcription_upload(request: dict) -> _TranscriptionUpload:
    """A Dynamo transcription request's audio, file name and validated fields.
    Its ``model`` is the served name, which selects no LoRA adapter here, as on
    the bridges' other routes."""
    encoded = request.get("audio_b64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("transcription request has no 'audio_b64'")
    try:
        audio = decode_base64(encoded)
    except ValueError:
        raise ValueError("'audio_b64' is not base64") from None
    if not audio:
        raise ValueError("audio/transcriptions received an empty 'file'")
    req = TranscriptionRequest.model_validate(
        {k: request[k] for k in _TRANSCRIPTION_FIELDS if request.get(k) is not None}
    )
    if req.response_format not in _TRANSCRIPTION_FORMATS:
        raise ValueError(
            f"response_format must be one of {list(_TRANSCRIPTION_FORMATS)}; got {req.response_format!r}"
        )
    return _TranscriptionUpload(audio, request.get("filename"), req)


class _ContextDisconnect:
    """The ``is_disconnected`` that ``collect_results`` polls, read off the
    Dynamo request context."""

    def __init__(self, context):
        self.context = context

    async def is_disconnected(self) -> bool:
        return _client_gone(self.context)


def _submit(server: APIServer, args: SubmitArgs, prefix: str) -> str:
    from mstar.api_server import media_io

    rid = f"{prefix}-{uuid.uuid4()}"
    try:
        # its refusals (generation kwargs out of range, an unknown modality or
        # LoRA adapter) are raised before the request is queued
        with _refused_as_bad_request():
            server.submit_request(
                text=args.text,
                file_paths=args.file_paths,
                input_modalities=args.input_modalities,
                output_modalities=args.output_modalities,
                model_kwargs=args.model_kwargs,
                prompt_parts=args.prompt_parts,
                streaming=True,
                request_id=rid,
            )
    finally:
        # the bridges save each request's media under upload_dir, and nothing
        # downstream deletes it once the request is read. The delay starts at
        # submit, as on the Rust frontend's chat route.
        media_io.schedule_upload_cleanup(args.file_paths, server.upload_dir)
    logger.info("request %s submitted (out=%s)", rid, args.output_modalities)
    return rid


def _client_gone(context) -> bool:
    """True once the caller stopped the request or dropped the connection."""
    if context is None:
        return False
    if context.is_stopped():
        return True
    is_killed = getattr(context, "is_killed", None)
    return bool(is_killed is not None and is_killed())


async def _stream_chunks(server: APIServer, rid: str, context):
    """Yield result chunks until the stream ends or the client goes away.

    Checking for cancellation only when a chunk arrives is not enough:
    media requests emit nothing until the work is nearly done, so an
    abandoned generation would run to completion while queued requests
    wait behind it. Racing the context's killed-or-stopped future cancels
    between chunks too, and catches dropped connections that never flip
    ``is_stopped()``. Callers distinguish exhaustion from cancellation
    via :func:`_client_gone`.
    """
    waiter = getattr(context, "async_killed_or_stopped", None) if context is not None else None
    stop = asyncio.ensure_future(waiter()) if waiter is not None else None
    chunks = aiter(server.iter_result_chunks(rid))
    try:
        while True:
            if _client_gone(context):
                return
            if stop is None:
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    return
                if _client_gone(context):
                    return
                yield chunk
                continue
            next_chunk = asyncio.ensure_future(anext(chunks))
            done, _ = await asyncio.wait(
                {next_chunk, stop}, return_when=asyncio.FIRST_COMPLETED
            )
            if next_chunk not in done:
                next_chunk.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                    await next_chunk
                return
            try:
                chunk = next_chunk.result()
            except StopAsyncIteration:
                return
            if stop.done() or _client_gone(context):
                return
            yield chunk
    finally:
        if stop is not None:
            stop.cancel()


# ----------------------------------------------------------------------
# realtime
# ----------------------------------------------------------------------

def _drain(queue: asyncio.Queue) -> None:
    while not queue.empty():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            break


class _RealtimeTurn:
    """One committed utterance and the response events it produces.

    ``events`` buffers this turn's server events for in-order forwarding
    (``None`` marks the end of the turn's response); bounded so a turn
    waiting for its forwarding slot backpressures its own engine drain
    instead of buffering without limit.
    """

    def __init__(self) -> None:
        self.response_id = f"resp_{uuid.uuid4().hex}"
        self.item_id = f"item_{uuid.uuid4().hex}"
        self.events: asyncio.Queue = asyncio.Queue(maxsize=256)
        self.task: asyncio.Task | None = None


class RealtimeBridge:
    """Serve one ``/v1/realtime`` connection per handler invocation.

    The frontend parses client frames into typed OpenAI Realtime events and
    forwards them as dicts on ``request_stream``; every yielded dict must
    deserialize into the frontend's typed server-event enum, so only
    spec-shaped events leave here. Turn model (single utterance): appended
    audio buffers until ``input_audio_buffer.commit``; each commit becomes
    one independent chat-shaped engine request (audio in, text+audio out)
    whose chunks are translated to ``response.*`` events. Turns may overlap
    in the engine, but their responses are forwarded strictly in commit
    order. ``conversation.item.*`` / ``response.*`` client events are
    accepted and ignored.
    """

    def __init__(
        self,
        server: APIServer,
        adapter,
        served_model_name: str,
        max_concurrent_turns: int = 2,
    ) -> None:
        self.server = server
        self.adapter = adapter
        self.served_model_name = served_model_name
        self.max_concurrent_turns = max_concurrent_turns

    # -- server-event shapes -------------------------------------------

    @staticmethod
    def _session_updated(session) -> dict:
        return server_event("session.updated", session=session)

    @staticmethod
    def _committed(turn: _RealtimeTurn) -> dict:
        return server_event("input_audio_buffer.committed", previous_item_id=None, item_id=turn.item_id)

    # -- utterance -> engine -------------------------------------------

    def _utterance_args(self, session, pcm: bytes) -> SubmitArgs:
        """Build the chat-shaped submit args for one committed utterance.

        The body is exactly what the native ``/v1/chat/completions`` route
        would see (one user turn with an ``input_audio`` part), so the
        model's chat adapter does the whole translation.
        """
        from mstar.api_server import media_io

        session = session if isinstance(session, dict) else {}
        audio_cfg = session.get("audio") or {}
        fmt = (audio_cfg.get("input") or {}).get("format") or {}
        rate = int(fmt.get("rate") or 24000) if isinstance(fmt, dict) else 24000
        wav = media_io.pcm16_to_wav_bytes(pcm, rate)

        body: dict = {
            "model": self.served_model_name,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {
                        "data": base64.b64encode(wav).decode("ascii"),
                        "format": "wav",
                    },
                }],
            }],
        }
        modalities = session.get("output_modalities")
        text_only = isinstance(modalities, list) and modalities and "audio" not in modalities
        if not text_only:
            body["modalities"] = ["audio"]
        voice = (audio_cfg.get("output") or {}).get("voice")
        if voice:
            body["audio"] = {"voice": voice}
        max_tokens = session.get("max_output_tokens")
        if isinstance(max_tokens, int):
            body["max_completion_tokens"] = max_tokens

        req = ChatCompletionRequest.model_validate(body)
        return self.adapter.chat_to_request(req, self.server.upload_dir, ChatLimits.of(self.server.model))

    async def _run_turn(self, turn: _RealtimeTurn, args: SubmitArgs, context) -> None:
        """Drive one utterance through the engine and buffer its events.

        Always closes ``turn.events`` with the ``None`` sentinel; failures
        emit ``error`` plus a terminal ``response.done(status=failed)`` that
        carries the response id, so the client can correlate.
        """
        events = turn.events
        want_audio = "audio" in args.output_modalities
        modalities = ["audio"] if want_audio else ["text"]
        try:
            await events.put(server_event("response.created", response=response_object(
                turn.response_id, "in_progress", modalities)))
            rid = _submit(self.server, args, prefix="rt")
            sent_audio = False
            stopped = False
            text_parts: list[str] = []
            text = Utf8Stream()
            etype = ("response.output_audio_transcript.delta" if want_audio
                     else "response.output_text.delta")
            try:
                # _stream_chunks races the context's killed-or-stopped future,
                # so a dropped socket aborts the turn instead of generating
                # into a queue nobody reads until the model finishes.
                async for chunk in _stream_chunks(self.server, rid, context):
                    if chunk.modality == "text":
                        delta = text.feed(chunk.data)
                        # the reply's end token decodes to nothing, and a
                        # character split across tokens waits for its last byte
                        if not delta:
                            continue
                        text_parts.append(delta)
                        await events.put(content_event(etype, turn.response_id, turn.item_id, delta=delta))
                    elif chunk.modality == "audio":
                        sent_audio = True
                        await events.put(content_event(
                            "response.output_audio.delta", turn.response_id, turn.item_id,
                            delta=base64.b64encode(chunk.data).decode("ascii")))
                    elif chunk.modality == "error":
                        raise _error_chunk_error(chunk)
                stopped = _client_gone(context)
            finally:
                self.server.abort_request(rid)
            if stopped:
                # Connection torn down mid-turn; claim no completed response.
                return
            if tail := text.flush():
                text_parts.append(tail)
                await events.put(content_event(etype, turn.response_id, turn.item_id, delta=tail))
            if sent_audio:
                await events.put(content_event("response.output_audio.done", turn.response_id, turn.item_id))
            if not want_audio:
                await events.put(content_event("response.output_text.done", turn.response_id, turn.item_id,
                                               text="".join(text_parts)))
            await events.put(server_event("response.done", response=response_object(
                turn.response_id, "completed", modalities)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — engine failures travel in-band
            if isinstance(exc, (_BadRequestError, _EngineRefusalError)):
                logger.info("realtime turn %s refused: %s", turn.response_id, exc)
                kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
                message = str(exc)
            else:
                logger.exception("realtime turn %s failed", turn.response_id)
                kind, message = "server_error", "generation failed"
            await events.put(error_event(message, kind=kind, code="generation_error"))
            await events.put(server_event("response.done", response=response_object(
                turn.response_id, "failed", modalities,
                status_details={
                    "type": "failed",
                    "error": {"code": "generation_error", "type": kind},
                })))
        finally:
            await events.put(None)

    # -- connection orchestration --------------------------------------

    async def generate(self, request_stream, context=None):
        """Bidirectional endpoint handler; one invocation per connection.

        A pump task demuxes client events and buffers audio; each commit
        spawns a turn task (capped by a semaphore) whose buffered events the
        loop below forwards in commit order, one turn's response completing
        before the next begins. Request-stream end is not cancellation —
        the turns already in flight finish and their responses flush.
        """
        out_stream: asyncio.Queue = asyncio.Queue()
        turns: list[_RealtimeTurn] = []
        session = None
        pcm = bytearray()
        slots = asyncio.Semaphore(self.max_concurrent_turns)

        async def pump() -> None:
            nonlocal session, pcm
            try:
                async for event in request_stream:
                    if _client_gone(context):
                        break
                    etype = event.get("type") if isinstance(event, dict) else None
                    if etype == "session.update":
                        # The frontend parses client frames into typed structs
                        # before forwarding. Legacy flat fields
                        # (input_audio_format: "pcm16") are unknown keys there
                        # and never reach us, and a partial audio object — only
                        # input, only output, or a format outside the typed
                        # shapes (audio/pcm with its rate, audio/pcmu,
                        # audio/pcma) — closes the socket upstream as a
                        # malformed frame. What arrives here is a complete GA
                        # audio object or nothing.
                        served_in = {}
                        if isinstance(session, dict):
                            served_in = (session.get("audio") or {}).get("input") or {}
                        session = event.get("session")
                        audio_in = {}
                        if isinstance(session, dict):
                            audio_in = (session.get("audio") or {}).get("input") or {}
                        fmt = (audio_in.get("format") or {}) if isinstance(audio_in, dict) else {}
                        refused = None
                        if isinstance(fmt, dict) and fmt.get("type") not in (None, "audio/pcm"):
                            refused = (f"unsupported input audio format {fmt.get('type')!r}; "
                                       "only audio/pcm is supported")
                        elif isinstance(fmt, dict) and fmt.get("rate") not in (None, 24000):
                            refused = f"unsupported input audio rate {fmt.get('rate')!r}; only 24000 is supported"
                        if refused:
                            # keep reading the audio as before, and echo that
                            out_stream.put_nowait(error_event(
                                refused, kind="invalid_request_error", code="unsupported_audio_format"))
                            kept = served_in.get("format") if isinstance(served_in, dict) else None
                            audio_in = {**audio_in, "format": kept or {"type": "audio/pcm", "rate": 24000}}
                            session = {**session, "audio": {**session["audio"], "input": audio_in}}
                        if isinstance(audio_in, dict) and audio_in.get("turn_detection") is not None:
                            # no server turn detection: say so, and echo the
                            # session as served rather than as asked
                            out_stream.put_nowait(error_event(
                                "server turn detection is not supported; set audio.input.turn_detection "
                                "to null and end each turn with input_audio_buffer.commit",
                                kind="invalid_request_error",
                                code="unsupported_turn_detection"))
                            session = {**session, "audio": {**session["audio"],
                                                            "input": {**audio_in, "turn_detection": None}}}
                        out_stream.put_nowait(self._session_updated(session))
                    elif etype == "input_audio_buffer.append":
                        try:
                            # the length may be odd: a sample split across two appends is
                            # joined in pcm, and a commit takes whole samples only
                            pcm.extend(decode_base64(event.get("audio", "")))
                        except Exception:  # noqa: BLE001 — refuse the malformed chunk, keep the session
                            out_stream.put_nowait(error_event(
                                "audio is not base64",
                                kind="invalid_request_error",
                                code="invalid_audio"))
                    elif etype == "input_audio_buffer.commit":
                        # whole samples only: an odd trailing byte waits for
                        # the rest of its sample in the next append
                        whole = len(pcm) - len(pcm) % 2
                        if not whole:
                            out_stream.put_nowait(error_event(
                                "input audio buffer is empty",
                                kind="invalid_request_error",
                                code="input_audio_buffer_commit_empty"))
                            continue
                        try:
                            with _refused_as_bad_request():
                                args = self._utterance_args(session, bytes(pcm[:whole]))
                        except _BadRequestError as exc:  # the session asked for what can't be served
                            logger.info("realtime: utterance refused: %s", exc)
                            out_stream.put_nowait(error_event(str(exc), kind="invalid_request_error"))
                            pcm = pcm[whole:]
                            continue
                        except Exception:  # noqa: BLE001 — keep the session usable
                            logger.exception("realtime: building the utterance request failed")
                            out_stream.put_nowait(error_event(
                                "building the utterance request failed", kind="server_error"))
                            pcm = pcm[whole:]
                            continue
                        pcm = pcm[whole:]
                        await slots.acquire()
                        turn = _RealtimeTurn()
                        turns.append(turn)
                        out_stream.put_nowait(self._committed(turn))
                        out_stream.put_nowait(turn)
                        turn.task = asyncio.create_task(self._run_turn(turn, args, context))
                        turn.task.add_done_callback(lambda _: slots.release())
                    elif etype == "input_audio_buffer.clear":
                        pcm = bytearray()
                    else:
                        logger.debug("realtime: ignoring client event %s", etype)
            finally:
                # No more turns/events will be queued; the forwarder stops
                # after draining every turn already on out_stream.
                out_stream.put_nowait(None)

        pump_task = asyncio.create_task(pump())
        try:
            while True:
                item = await out_stream.get()
                if item is None:
                    break
                if isinstance(item, _RealtimeTurn):
                    while True:
                        event = await item.events.get()
                        if event is None:
                            break
                        yield event
                    turns.remove(item)
                else:
                    yield item
        finally:
            pump_task.cancel()
            for turn in turns:
                if turn.task is not None:
                    turn.task.cancel()
            # Unblock turn tasks parked on a full events queue so their
            # cancellation propagates, then drive everything to completion.
            for turn in turns:
                _drain(turn.events)
            await asyncio.gather(
                pump_task,
                *(turn.task for turn in turns if turn.task is not None),
                return_exceptions=True,
            )


# ----------------------------------------------------------------------
# tensor (KServe Predict v2 models)
# ----------------------------------------------------------------------

# The frontend's tensor route parses KServe ModelInfer requests into dicts
# shaped like its internal tensor protocol: {"id", "model", "parameters",
# "tensors": [{"metadata": {"name", "data_type", "shape", "parameters"},
# "data": {"data_type", "values"}}]}. Responses take the same shape back
# (validated: dtype must match the data variant, shape must multiply out
# to the element count), and a unary ModelInfer requires exactly one
# response. Dtype names in these dicts are the internal variant names
# ("Uint8"/"Float32"/"Bytes"), not the KServe wire strings ("UINT8"/...).


class Pi05TensorSpec:
    """pi05: camera frames + robot state + task prompt in, one action
    trajectory out. Translated onto the multipart shape ``/generate``
    takes — encoded image files, prompt text, ``robot_state`` in
    model_kwargs — so the bridge adds no new native capability."""

    # Baked into the pi05 weights (action_in/out_proj); the trajectory
    # length varies with the server's action_horizon, the width does not.
    action_dim = 32

    def model_config(self, served_model_name: str) -> dict:
        return {
            "name": served_model_name,
            "inputs": [
                # cameras x H x W x RGB; all cameras equal size per request,
                # images[0] is the primary camera.
                {"name": "images", "data_type": "Uint8", "shape": [-1, -1, -1, 3]},
                {"name": "state", "data_type": "Float32", "shape": [-1]},
                {"name": "prompt", "data_type": "Bytes", "shape": [1]},
            ],
            "outputs": [
                {"name": "actions", "data_type": "Float32", "shape": [-1, self.action_dim]},
            ],
        }

    def submit_args(self, tensors: dict[str, dict], upload_dir, parameters=None) -> SubmitArgs:
        import numpy as np
        from PIL import Image

        images = tensors.get("images")
        prompt = tensors.get("prompt")
        if images is None or prompt is None:
            raise ValueError("pi05 needs 'images' and 'prompt' input tensors")

        prompt_values = prompt["data"]["values"]
        if len(prompt_values) != 1:
            raise ValueError("'prompt' must hold exactly one string element")
        text = bytes(prompt_values[0]).decode("utf-8")

        shape = [int(d) for d in images["metadata"]["shape"]]
        if len(shape) != 4 or shape[3] != 3:
            raise ValueError(
                f"'images' must be [cameras, height, width, 3] uint8, got shape {shape}"
            )
        values = images["data"]["values"]
        if isinstance(values, (bytes, bytearray)):
            frames = np.frombuffer(bytes(values), dtype=np.uint8).reshape(shape)
        else:
            frames = np.asarray(values, dtype=np.uint8).reshape(shape)

        upload_dir = Path(upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        tag = uuid.uuid4().hex
        paths = []
        for i, frame in enumerate(frames):
            path = upload_dir / f"tensor_{tag}_cam{i}.png"
            Image.fromarray(np.ascontiguousarray(frame), mode="RGB").save(path)
            paths.append(str(path))

        model_kwargs = {}
        state = tensors.get("state")
        if state is not None:
            model_kwargs["robot_state"] = [float(v) for v in state["data"]["values"]]

        return SubmitArgs(
            text=text,
            file_paths={"image": paths},
            input_modalities=["image", "text"],
            output_modalities=["action"],
            model_kwargs=model_kwargs,
        )

    def output_tensors(self, chunk) -> list[dict] | None:
        if chunk.modality != "action":
            return None
        import numpy as np

        actions = np.frombuffer(chunk.data, dtype="<f4")
        if actions.size == 0 or actions.size % self.action_dim:
            raise ValueError(
                f"action chunk holds {actions.size} float32 values, "
                f"not a non-empty multiple of {self.action_dim}"
            )
        steps = actions.size // self.action_dim
        return [{
            "metadata": {
                "name": "actions",
                "data_type": "Float32",
                "shape": [steps, self.action_dim],
            },
            "data": {"data_type": "Float32", "values": actions.tolist()},
        }]

    def aggregate_chunks(self, parameters) -> bool:
        return False


def _parameter_value(value):
    """Unwrap a KServe request parameter. The frontend forwards values
    tagged by variant ({"int64": 4}, {"bool": True}, ...); plain scalars
    pass through unchanged."""
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value.values()))
    return value


class VJepa2AcTensorSpec:
    """vjepa2_ac: a context clip plus per-timestep action/state
    trajectories in, predicted latent grids out. The encoded video file
    rides a Bytes tensor verbatim into the multipart shape ``/generate``
    takes; ``rollout_horizon`` and ``stream_rollout`` ride the request
    parameters map into model_kwargs. Emission defaults to one batched
    response (safe for unary ModelInfer, which rejects multiple
    responses); ``stream_rollout`` selects one response per rollout step
    for ModelStreamInfer clients."""

    # Baked into the AC ViT-g weights; latent chunks reshape to
    # [n_tokens, hidden_size].
    hidden_size = 1408

    def model_config(self, served_model_name: str) -> dict:
        return {
            "name": served_model_name,
            "inputs": [
                # One element: the encoded video file bytes (any container
                # the server's decoder can probe).
                {"name": "video", "data_type": "Bytes", "shape": [1]},
                {"name": "actions", "data_type": "Float32", "shape": [-1, -1]},
                {"name": "states", "data_type": "Float32", "shape": [-1, -1]},
            ],
            "outputs": [
                {"name": "latents", "data_type": "Float32", "shape": [-1, self.hidden_size]},
            ],
        }

    @staticmethod
    def _trajectory(tensor: dict, name: str) -> list[list[float]]:
        shape = [int(d) for d in tensor["metadata"]["shape"]]
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
            raise ValueError(f"'{name}' must be [timesteps, dim] float32, got shape {shape}")
        rows, dim = shape
        values = [float(v) for v in tensor["data"]["values"]]
        return [values[i * dim : (i + 1) * dim] for i in range(rows)]

    def submit_args(self, tensors: dict[str, dict], upload_dir, parameters=None) -> SubmitArgs:
        video = tensors.get("video")
        actions = tensors.get("actions")
        states = tensors.get("states")
        if video is None or actions is None or states is None:
            raise ValueError("vjepa2_ac needs 'video', 'actions' and 'states' input tensors")

        video_values = video["data"]["values"]
        if len(video_values) != 1:
            raise ValueError("'video' must hold exactly one encoded-file element")
        video_bytes = bytes(video_values[0])
        if not video_bytes:
            raise ValueError("'video' element is empty")

        action_rows = self._trajectory(actions, "actions")
        state_rows = self._trajectory(states, "states")
        if (len(action_rows), len(action_rows[0])) != (len(state_rows), len(state_rows[0])):
            raise ValueError(
                "'actions' and 'states' must share one [timesteps, dim] shape, got "
                f"{actions['metadata']['shape']} vs {states['metadata']['shape']}"
            )

        upload_dir = Path(upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"tensor_{uuid.uuid4().hex}.mp4"
        path.write_bytes(video_bytes)

        model_kwargs = {"actions": action_rows, "states": state_rows}
        parameters = parameters or {}
        horizon = _parameter_value(parameters.get("rollout_horizon"))
        if horizon is not None:
            model_kwargs["rollout_horizon"] = int(horizon)
        stream = _parameter_value(parameters.get("stream_rollout"))
        if stream is not None:
            model_kwargs["stream_rollout"] = bool(stream)

        return SubmitArgs(
            file_paths={"video": [str(path)]},
            input_modalities=["video"],
            output_modalities=["video"],
            model_kwargs=model_kwargs,
        )

    def output_tensors(self, chunk) -> list[dict] | None:
        if chunk.modality != "video":
            return None
        import numpy as np

        latents = np.frombuffer(chunk.data, dtype="<f4")
        if latents.size == 0 or latents.size % self.hidden_size:
            raise ValueError(
                f"latent chunk holds {latents.size} float32 values, "
                f"not a non-empty multiple of {self.hidden_size}"
            )
        tokens = latents.size // self.hidden_size
        return [{
            "metadata": {
                "name": "latents",
                "data_type": "Float32",
                "shape": [tokens, self.hidden_size],
            },
            "data": {"data_type": "Float32", "values": latents.tolist()},
        }]

    def aggregate_chunks(self, parameters) -> bool:
        # The engine emits one latent chunk per rollout iteration in both
        # walks; only a stream_rollout client wants them as separate
        # responses. Everyone else gets one merged response, which is what
        # a unary ModelInfer requires.
        return not bool(_parameter_value((parameters or {}).get("stream_rollout")))


TENSOR_SPECS = {
    "pi05": Pi05TensorSpec(),
    "vjepa2_ac": VJepa2AcTensorSpec(),
}


def get_tensor_spec(model_name: str):
    return TENSOR_SPECS.get(model_name)


def _merge_tensor(merged: dict, tensor: dict) -> None:
    """Concatenate a chunk's tensor onto the accumulated one of the same
    name (leading dimension grows; trailing dims and dtype must match)."""
    name = tensor["metadata"]["name"]
    existing = merged.get(name)
    if existing is None:
        merged[name] = tensor
        return
    old_meta, new_meta = existing["metadata"], tensor["metadata"]
    if (old_meta["shape"][1:] != new_meta["shape"][1:]
            or old_meta["data_type"] != new_meta["data_type"]):
        raise ValueError(
            f"cannot aggregate chunks of {name!r}: "
            f"{old_meta['shape']} vs {new_meta['shape']}"
        )
    old_meta["shape"] = [
        old_meta["shape"][0] + new_meta["shape"][0], *old_meta["shape"][1:]
    ]
    existing["data"]["values"].extend(tensor["data"]["values"])


class TensorBridge:
    """Serve one tensor model's KServe requests against an embedded server."""

    def __init__(self, server: APIServer, spec, served_model_name: str):
        self.server = server
        self.spec = spec
        self.served_model_name = served_model_name

    async def generate(self, request: dict, context=None):
        named = {t["metadata"]["name"]: t for t in request.get("tensors", [])}
        parameters = request.get("parameters") or {}
        with _refused_as_bad_request():
            args = self.spec.submit_args(named, self.server.upload_dir, parameters)
        # An aggregating spec folds every mapped chunk into ONE response —
        # required for unary ModelInfer when the engine emits multiple
        # chunks per request. Non-aggregating requests get one response
        # per mapped chunk (ModelStreamInfer territory).
        aggregate = self.spec.aggregate_chunks(parameters)
        rid = _submit(self.server, args, prefix="tensor")
        produced = False
        merged: dict[str, dict] = {}
        try:
            async for chunk in _stream_chunks(self.server, rid, context):
                if chunk.modality == "error":
                    raise _error_chunk_error(chunk)
                tensors = self.spec.output_tensors(chunk)
                if not tensors:
                    continue
                if aggregate:
                    for tensor in tensors:
                        _merge_tensor(merged, tensor)
                else:
                    produced = True
                    yield {
                        "id": request.get("id"),
                        "model": request.get("model") or self.served_model_name,
                        "tensors": tensors,
                    }
        finally:
            self.server.abort_request(rid)
        cancelled = _client_gone(context)
        if merged and not cancelled:
            produced = True
            yield {
                "id": request.get("id"),
                "model": request.get("model") or self.served_model_name,
                "tensors": list(merged.values()),
            }
        if not produced and not cancelled:
            raise RuntimeError("no tensor output produced")
