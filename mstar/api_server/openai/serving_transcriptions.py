"""/v1/audio/transcriptions handler (speech-to-text) for the Python frontend.

The route is multipart: the router reads the audio upload and the form
fields, validates the fields as a :class:`TranscriptionRequest`, and hands
both here. ``transcription_driver`` windows and transcribes the upload (see
its docstring for long uploads); this module answers in the requested format,
or streams.

Response formats
    ``json`` (text only), ``verbose_json`` (language, duration, segments,
    words), ``text``, ``srt``, ``vtt``. Streaming returns OpenAI's
    transcription event stream — ``transcript.text.delta`` per text chunk
    (per accepted window in sequential long form, whose text is only final
    once its window is), ``transcript.text.done`` with the full text at the
    end, then ``[DONE]``.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse

from mstar.api_server.errors import APIError
from mstar.api_server.openai import transcription_driver as driver
from mstar.api_server.openai._util import SSE_DONE, error_type, sse
from mstar.api_server.openai.adapters import Transcript
from mstar.api_server.openai.audio_windows import Window, WindowPlanner
from mstar.api_server.streaming_response import ReleasingStreamingResponse
from mstar.utils.utf8_stream import Utf8Stream

logger = logging.getLogger(__name__)

RESPONSE_FORMATS = ("json", "text", *driver.TIMED_FORMATS)
# largest upload the route reads
MAX_UPLOAD_BYTES = 512 * 2**20


async def create_transcription(
    api, model_name, adapter, req, audio_bytes: bytes, filename: str | None,
    raw_request=None,
):
    fmt = (req.response_format or "json").lower()
    if fmt not in RESPONSE_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"response_format must be one of {list(RESPONSE_FORMATS)}; got {fmt!r}",
        )
    # the driver's APIError keeps its status and detail (exception_status_text)
    upload = await driver.plan_upload(api, adapter, req, audio_bytes, filename)
    if req.stream:
        # the stream owns the files and windows from here
        return ReleasingStreamingResponse(
            _stream(api, adapter, req, upload.planner, upload.mode, raw_request),
            release=upload.planner.cleanup,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    result = await driver.run(api, adapter, req, upload, raw_request)
    transcript, duration = result
    if fmt == "text":
        return PlainTextResponse(transcript.text)
    if fmt == "srt":
        return PlainTextResponse(render_srt(transcript.segments or _whole(transcript, duration)))
    if fmt == "vtt":
        return PlainTextResponse(render_vtt(transcript.segments or _whole(transcript, duration)))
    return JSONResponse(driver.response_body(result, req))


def _whole(transcript: Transcript, duration: float | None) -> list[dict]:
    """One segment spanning the file, for timed formats on a model that did
    not emit timestamps."""
    return [{"id": 0, "start": 0.0, "end": duration or 0.0, "text": transcript.text}]


def _fmt_time(seconds: float, sep: str) -> str:
    total_ms = int(round(max(seconds, 0.0) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def render_srt(segments: list[dict]) -> str:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        lines.append(str(i))
        lines.append(f"{_fmt_time(seg['start'], ',')} --> {_fmt_time(seg['end'], ',')}")
        lines.append(seg["text"].strip())
        lines.append("")
    return "\n".join(lines)


def render_vtt(segments: list[dict]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        lines.append(f"{_fmt_time(seg['start'], '.')} --> {_fmt_time(seg['end'], '.')}")
        lines.append(seg["text"].strip())
        lines.append("")
    return "\n".join(lines)


def _error_event(message: str, status: int | None) -> str:
    status = status or 500
    return sse({
        "type": "error",
        "error": {"message": message, "type": error_type(status), "code": status},
    })


def _stream_error_event(exc: Exception) -> str:
    """In band, since the stream has sent its 200: the request's reason (an
    HTTPException or APIError: a bad upload, a timeout), or a server error (no
    FFmpeg, no memory, a bug), which is logged."""
    if isinstance(exc, (HTTPException, APIError)):
        return _error_event(str(exc.detail), exc.status_code)
    logger.exception("Streamed transcription failed")
    return _error_event(f"transcription failed ({type(exc).__name__})", 500)


async def _stream(api, adapter, req, planner: WindowPlanner, mode: str, raw_request=None):
    """Deltas as they come for one window or parallel windows (in window
    order); sequential long form emits each window's text once the window
    is accepted, since only then is it known to stand."""
    windows: list[Window] = []
    inflight: set[str] = set()
    share = driver.window_share(api).join()
    try:
        if mode == "parallel" or planner.single:
            windows = planner.fixed() if planner.single else await asyncio.to_thread(planner.fixed)
            # The stream carries text only, and a window decoded with timestamps
            # can stop early and leave its tail to the next one (see _tail).
            window_req = req if planner.single else req.model_copy(
                update={"response_format": "json", "timestamp_granularities": None},
            )
            submitted = 0
            # the final text joins windows by a space, so the stream sends one
            # before a window's first text: a silent window adds none
            spoken = False
            for i, window in enumerate(windows):
                while submitted < len(windows) and driver._room(share, inflight, submitted, i):
                    driver._submit(api, adapter, window_req, windows[submitted], streaming=True, inflight=inflight)
                    submitted += 1
                raw, emitted, gap = "", "", spoken
                # holds back a character split across tokens until its last byte
                decoder = Utf8Stream()
                async for c in api.iter_result_chunks(window.request_id):
                    if c.modality == "error":
                        yield _error_event(c.data.decode("utf-8", "replace"), (c.metadata or {}).get("status"))
                        yield SSE_DONE
                        return
                    if c.modality != "text" or not c.data:
                        continue
                    raw += decoder.feed(c.data)
                    delta, emitted = _stream_delta(adapter.stream_text(raw), emitted)
                    if delta:
                        if gap:
                            yield sse({"type": "transcript.text.delta", "delta": " "})
                            gap = False
                        yield sse({"type": "transcript.text.delta", "delta": delta})
                tail = decoder.flush()
                if tail:
                    raw += tail
                    delta, emitted = _stream_delta(adapter.stream_text(raw), emitted)
                    if delta:
                        if gap:
                            yield sse({"type": "transcript.text.delta", "delta": " "})
                        yield sse({"type": "transcript.text.delta", "delta": delta})
                inflight.discard(window.request_id)
                window.raw_text = raw
                # as merge_windows, which joins only the windows with text
                spoken = spoken or bool(emitted.strip())
                await asyncio.sleep(0)
        else:
            spoken = False
            async for window in driver._sequential(api, adapter, req, planner, inflight, raw_request):
                windows.append(window)
                if window.transcript.text:
                    if spoken:
                        yield sse({"type": "transcript.text.delta", "delta": " "})
                    yield sse({"type": "transcript.text.delta", "delta": window.transcript.text})
                    spoken = True
                await asyncio.sleep(0)
        transcript = driver.merge_windows(windows, adapter, req)
        yield sse({
            "type": "transcript.text.done",
            "text": transcript.text,
            "usage": driver._usage(planner.duration),
        })
        yield SSE_DONE
    except Exception as exc:
        yield _stream_error_event(exc)
        yield SSE_DONE
    finally:
        share.leave()
        driver._release(api, inflight)
        planner.cleanup()


def _stream_delta(text: str, emitted: str) -> tuple[str, str]:
    """The part of the clean text so far not sent yet. Deltas are
    append-only, so a revision of sent text is not resent."""
    if text.startswith(emitted):
        return text[len(emitted):], text
    return "", emitted
