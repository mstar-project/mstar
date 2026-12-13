"""Transcribes an upload for ``/v1/audio/transcriptions`` behind the Dynamo worker.

The Dynamo integration's transcription bridge hands an upload and its
validated :class:`TranscriptionRequest` here, and the Rust frontend's planner
hook shares :func:`check_planned`. The adapter turns them into a
``submit_request`` and, once the text stream is in, lifts the model's control
tokens (language, timestamps) into a :class:`Transcript`. A refusal is an
:class:`~mstar.api_server.errors.APIError` carrying its HTTP status.

Long uploads
    A model that hears a bounded clip (``adapter.max_audio_seconds``, 30 s
    for Whisper) gets the upload served as consecutive windows of at most
    that length, each its own engine request; the windows' texts are joined
    and their timestamps offset by the window start. An adapter's
    ``window_seconds`` cuts shorter windows than its bound: Qwen3-ASR hears
    20 minutes but cuts 30 s windows, and a request's ``window_seconds`` can
    ask for the whole file.

    The adapter's ``long_form`` picks the mode, and a request can override it;
    every transcription adapter in ``adapters.py`` defaults to ``parallel``.

    ``sequential`` is openai-whisper's ``transcribe`` loop.
    Windows run in order, each conditioned on the transcript so far
    (``initial_prompt``, when the model reads it) and on the language the
    first window settled. When
    the adapter ``seeks_by_timestamps`` every window is decoded with
    timestamps, and a window that stopped inside a segment gives that
    unfinished segment up: the next window starts where the last closed
    segment ended, so no word is split by a boundary. A window whose text
    compresses better than ``compression_ratio_threshold`` is a repetition
    loop and is decoded again, first without the conditioning text (the
    usual cause), then at rising temperatures; once a temperature above 0.5
    was needed, the transcript so far stops conditioning the windows after
    it, which keeps one bad window from infecting the rest.
    (openai-whisper's log-probability and no-speech thresholds need
    per-token probabilities the engine does not report; they are not applied.)

    ``parallel`` cuts fixed windows, each at the quietest moment shortly
    before its nominal boundary, with no conditioning, and keeps up to
    :data:`PARALLEL_INFLIGHT` of them on the engine at once, fewer while other
    uploads share the server's concurrency cap (:class:`WindowShare`). With timestamps
    (a non-streamed timed format), a window that stopped inside a segment
    keeps its closed segments as in sequential mode, and the audio from the
    last of them to the cut is decoded as one more window.

    Uploads longer than ``audio_windows.MAX_DURATION_SECONDS`` are rejected. Every
    window still on the engine when the request ends (error, disconnect) is
    released, and the upload and window files are deleted.

Response bodies
    :func:`response_body` answers ``json`` (text only) or ``verbose_json``
    (language, duration, segments, words), the formats Dynamo's frontend
    takes; it does not stream.
"""

from __future__ import annotations

import asyncio
import math
import os
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from mstar.api_server import media_io
from mstar.api_server.errors import APIError
from mstar.api_server.openai import audio_windows
from mstar.api_server.openai.adapters import Transcript
from mstar.api_server.openai.audio_windows import (
    CUT_FRAME_SECONDS,
    CUT_SEARCH_SECONDS,
    Window,
    WindowPlanner,
)

TIMED_FORMATS = ("verbose_json", "srt", "vtt")
LONG_FORM_MODES = ("sequential", "parallel")
# how much of the transcript so far conditions the next window (the model
# keeps only its last ~220 tokens anyway)
CARRY_OVER_CHARS = 1200
# openai-whisper's fallback schedule, used unless the caller pinned a temperature
TEMPERATURE_FALLBACK = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# a window that needed a temperature above this stops conditioning the next
PROMPT_RESET_TEMPERATURE = 0.5
# a seek shorter than this re-hears too much for too little, so take the window
MIN_SEEK_SECONDS = 1.0
# parallel mode: a window's unfinished tail shorter than this is not decoded again
MIN_REDECODE_SECONDS = 0.5
# parallel mode: windows on the engine at once for one upload. A decode batch can
# hold no more than this many of one upload's windows, so a small value starves a
# lone upload of batching; uploads at once split the config's cap (WindowShare).
PARALLEL_INFLIGHT = 32
# shortest window a request may ask for (``window_seconds``)
MIN_WINDOW_SECONDS = 5.0


class PlannedUpload(NamedTuple):
    planner: WindowPlanner
    mode: str


class Transcription(NamedTuple):
    transcript: Transcript
    duration: float | None


@dataclass(slots=True)
class WindowShare:
    """How many windows an upload cut in parallel keeps on the engine.

    A window past the config's ``max_concurrent_requests`` waits in the
    conductor with its audio already staged in shared memory, so the uploads
    being transcribed split the cap between them, at least one window each; a
    lone upload keeps up to :data:`PARALLEL_INFLIGHT`, as does every upload
    when there is no cap. Only the event loop touches it.
    """

    cap: int | None
    uploads: int = 0

    def per_upload(self) -> int:
        if not self.cap:
            return PARALLEL_INFLIGHT
        return max(1, min(PARALLEL_INFLIGHT, self.cap // max(1, self.uploads)))

    def join(self) -> WindowShare:
        self.uploads += 1
        return self

    def leave(self) -> None:
        self.uploads -= 1


def window_share(api) -> WindowShare:
    """The API server's share, made on first use."""
    share = getattr(api, "window_share", None)
    if share is None:
        share = api.window_share = WindowShare(getattr(api, "max_concurrent_requests", None))
    return share


def save_upload(audio_bytes: bytes, filename: str | None, upload_dir: Path) -> str:
    """Persist the uploaded audio under ``upload_dir`` and return its path.

    Only the final path component of the client's name is kept, so an
    embedded ``../`` cannot escape the directory; the extension is kept
    because the data worker's decoder sniffs the container by it.
    """
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    base = os.path.basename(filename or "") or "audio.wav"
    path = upload_dir / f"{uuid.uuid4()}_{base}"
    path.write_bytes(audio_bytes)
    return str(path)


def compression_ratio(text: str) -> float:
    """UTF-8 bytes over their zlib size: a repetition loop scores far above
    prose (openai-whisper's ``compression_ratio``)."""
    data = text.encode("utf-8")
    return len(data) / max(1, len(zlib.compress(data)))


def planner_for(adapter, audio_path: str, upload_dir: Path, window_seconds: float | None = None) -> WindowPlanner:
    """The adapter's window policy for one upload; ``window_seconds`` (a
    request's override) sets the window and the longest upload heard whole."""
    if window_seconds is None:
        window_seconds = adapter.window_seconds or adapter.max_audio_seconds
        whole_seconds = adapter.whole_seconds
    else:
        whole_seconds = window_seconds
    return WindowPlanner(
        audio_path, window_seconds, upload_dir,
        balanced=adapter.balanced_windows,
        search_seconds=CUT_SEARCH_SECONDS if adapter.window_search_seconds is None else adapter.window_search_seconds,
        frame_seconds=CUT_FRAME_SECONDS if adapter.window_frame_seconds is None else adapter.window_frame_seconds,
        whole_seconds=whole_seconds,
    )


def _long_form_mode(adapter, req) -> str:
    mode = (getattr(req, "model_extra", None) or {}).get("long_form") or adapter.long_form
    if mode not in LONG_FORM_MODES:
        raise APIError(400, f"long_form must be one of {list(LONG_FORM_MODES)}; got {mode!r}")
    return mode


def _window_seconds(adapter, req) -> float | None:
    """The request's ``window_seconds`` (extra_body), checked against the
    model's clip bound, or None when the request leaves it to the adapter."""
    cap = adapter.max_audio_seconds
    value = (getattr(req, "model_extra", None) or {}).get("window_seconds")
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = math.nan
    if cap is None or not MIN_WINDOW_SECONDS <= value <= cap:
        bound = f"between {MIN_WINDOW_SECONDS:g} and {cap:g}" if cap is not None else "unset (no clip bound)"
        raise APIError(400, f"window_seconds must be {bound} for this model")
    return value


def _window_request(req, language: str | None, carry_over: str | None, *, timestamps: bool = False):
    """The per-window request: the caller's, with the language settled by
    the first window, the transcript so far as the conditioning text and,
    when the driver seeks by timestamps, segment timestamps switched on."""
    update: dict = {}
    if language and not req.language:
        update["language"] = language
    if carry_over is not None:
        update["prompt"] = carry_over
    if timestamps and not req.timestamp_granularities and req.response_format not in TIMED_FORMATS:
        update["timestamp_granularities"] = ["segment"]
    return req.model_copy(update=update) if update else req


def _attempts(req, carry_over: str | None) -> list[tuple[float, str | None]]:
    """The ``(temperature, conditioning text)`` ladder for one window.

    The first attempt is the caller's temperature with the transcript so far
    as the prompt. A repetition loop is nearly always the prompt's doing, so
    the first retry is the same greedy decode without it, and only then does
    the temperature climb (openai-whisper's schedule, whose retries keep the
    prompt but also sample five candidates and pick by log-probability, which
    the engine does not offer). A pinned temperature is never escalated.
    """
    base = req.temperature or 0.0
    ladder = [(base, carry_over)]
    if carry_over:
        ladder.append((base, None))
    if not req.temperature:
        ladder.extend((t, None) for t in TEMPERATURE_FALLBACK if t > base)
    return ladder


def _reads(api, key: str) -> bool:
    """Whether the model reads ``key``; one that declares nothing may."""
    model = getattr(api, "model", None)
    declared = model.request_kwargs() if model is not None else None
    return declared is None or key in declared


def _submit(api, adapter, req, window: Window, inflight: set[str]) -> str:
    args = adapter.transcription_to_request(req, window.path)
    args.model_kwargs.pop("long_form", None)
    args.model_kwargs.pop("window_seconds", None)
    request_id = f"transcr-{uuid.uuid4().hex}"
    api.submit_request(
        text=args.text,
        file_paths=args.file_paths,
        input_modalities=args.input_modalities,
        output_modalities=args.output_modalities,
        model_kwargs=args.model_kwargs,
        prompt_parts=args.prompt_parts,
        streaming=False,
        request_id=request_id,
        model=req.model,
    )
    inflight.add(request_id)
    window.request_id = request_id
    return request_id


async def _collect(api, window: Window, inflight: set[str], raw_request=None) -> str | None:
    """The window's raw text, or None once the client is gone (collect_results
    aborted the window and returned nothing). collect_results releases the
    request on completion, HTTP errors, and cancellation; ``_release`` covers
    windows whose collection never started."""
    try:
        chunks = await api.collect_results(window.request_id, raw_request)
    except BaseException as exc:
        # collect_results released it: an HTTP error (the API server's, which
        # carries a status_code) or a cancellation
        if isinstance(exc, asyncio.CancelledError) or isinstance(getattr(exc, "status_code", None), int):
            inflight.discard(window.request_id)
        raise
    inflight.discard(window.request_id)
    if not chunks and raw_request is not None and await raw_request.is_disconnected():
        return None
    return _text_of(chunks)


def _release(api, inflight: set[str]) -> None:
    """Abort every window still on the engine (the request ended early)."""
    for request_id in inflight:
        api.release_request(request_id)
    inflight.clear()


def _text_of(chunks) -> str:
    # a byte-level BPE token can end mid-character, so decode the joined bytes
    data = bytearray()
    for c in chunks:
        if c.modality == "text":
            data += c.data
        elif c.modality == "error":
            raise APIError(
                int((c.metadata or {}).get("status") or 500), c.data.decode("utf-8", "replace"),
            )
    return data.decode("utf-8", "replace")


def _carry_over(texts: list[str]) -> str:
    joined = " ".join(t for t in texts if t).strip()
    return joined[-CARRY_OVER_CHARS:]


def _closed(t: Transcript) -> Transcript:
    """``t`` without its unfinished last segment, whose audio the next window
    hears again from the last closed segment's end."""
    end = t.segments[-1]["end"]
    return Transcript(
        text=" ".join(s["text"].strip() for s in t.segments if s["text"].strip()),
        language=t.language,
        segments=list(t.segments),
        words=[w for w in t.words if w["end"] <= end + 1e-6],
    )


async def _tail(adapter, req, planner: WindowPlanner, window: Window) -> Window | None:
    """The unfinished tail of a parallel window decoded with timestamps, as a
    window of its own, or None. Near its end Whisper writes the next segment's
    start and ends the window, leaving that speech to the next window, which in
    parallel mode starts at the fixed cut instead. As in sequential mode, such a
    window keeps its closed segments, and the audio from the last of them to
    the cut is decoded again."""
    if not adapter.seeks_by_timestamps or planner.single:
        return None
    parsed = adapter.parse_transcript(window.raw_text, req)
    if not (parsed.unfinished and parsed.segments):
        return None
    end = parsed.segments[-1]["end"]
    if not MIN_SEEK_SECONDS <= end <= window.duration - MIN_REDECODE_SECONDS:
        return None
    window.transcript = _closed(parsed)
    return await asyncio.to_thread(planner.cut, window.offset + end, window.duration - end)


async def _sequential(api, adapter, req, planner: WindowPlanner, inflight: set[str], raw_request=None):
    """openai-whisper's loop over the upload; yields each window once its
    transcript is accepted (see the module docstring)."""
    language = req.language
    texts: list[str] = []     # accepted window texts, the conditioning source
    reset_since = 0           # texts before this index no longer condition
    # route-added conditioning and timestamps go only to a model that reads them
    seeks = bool(adapter.seeks_by_timestamps) and not planner.single and _reads(api, "timestamps")
    conditions = _reads(api, "initial_prompt")
    samples = _reads(api, "temperature")
    offset = 0.0
    while True:
        window = planner.whole() if planner.single else await asyncio.to_thread(planner.window_at, offset)
        carry = _carry_over(texts[reset_since:]) if texts and conditions else None
        for temperature, prompt in _attempts(req, carry):
            attempt = _window_request(req, language, prompt, timestamps=seeks)
            # every attempt carries its rung, so the greedy retry without the
            # prompt stays greedy whatever the checkpoint defaults to
            if samples:
                attempt = attempt.model_copy(update={"temperature": temperature})
            _submit(api, adapter, attempt, window, inflight)
            text = await _collect(api, window, inflight, raw_request)
            if text is None:
                return  # the client is gone, submit nothing more
            window.raw_text = text
            parsed = adapter.parse_transcript(window.raw_text, attempt)
            window.temperature = temperature
            window.compression_ratio = compression_ratio(parsed.text)
            threshold = adapter.compression_ratio_threshold
            if threshold is None or window.compression_ratio <= threshold:
                break
        consumed = window.duration
        if seeks and parsed.unfinished and parsed.segments:
            end = parsed.segments[-1]["end"]
            if MIN_SEEK_SECONDS <= end < window.duration:
                consumed = end
                parsed = _closed(parsed)
        window.transcript = parsed
        texts.append(parsed.text)
        if window.temperature > PROMPT_RESET_TEMPERATURE:
            reset_since = len(texts)
        language = language or parsed.language
        yield window
        offset += consumed
        if planner.done(offset):
            return


def merge_windows(windows: list[Window], adapter, req) -> Transcript:
    """Stitch the windows: texts joined by a space, segments/words shifted by
    the window's start time (segments also carry the temperature and
    compression ratio their window was accepted at; a window without
    timestamps is one segment), the language from the first window that
    reported one, and the text as the adapter finishes it (``final_text``)."""
    texts: list[str] = []
    segments: list[dict] = []
    words: list[dict] = []
    language = None
    for window in windows:
        t = window.transcript or adapter.parse_transcript(window.raw_text, req)
        if t.text:
            texts.append(t.text)
        # a window of unknown length (a headerless upload to an unbounded model) gets none
        untimed = [{"start": 0.0, "end": window.duration, "text": t.text}] if t.text and window.duration else []
        window_segments = t.segments or untimed
        for seg in window_segments:
            segments.append({
                **seg, "start": seg["start"] + window.offset, "end": seg["end"] + window.offset,
                "temperature": (req.temperature or 0.0) if window.temperature is None else window.temperature,
                "compression_ratio": window.compression_ratio,
            })
        for word in t.words:
            words.append({**word, "start": word["start"] + window.offset, "end": word["end"] + window.offset})
        language = language or t.language
    for idx, seg in enumerate(segments):
        seg["id"] = idx
    text = adapter.final_text(" ".join(texts))
    return Transcript(text=text, language=language or req.language, segments=segments, words=words)


async def plan_upload(api, adapter, req, audio_bytes: bytes, filename: str | None) -> PlannedUpload:
    """The request's checks, then the upload saved and planned, before any
    window runs (so before a stream commits to a 200)."""
    mode = _long_form_mode(adapter, req)
    try:
        # the adapter checks the fields; before a stream commits to a 200
        adapter.transcription_to_request(req, "")
    except ValueError as exc:
        raise APIError(400, str(exc)) from None
    window = _window_seconds(adapter, req)
    # off the event loop: the write and the header probe block for as long as
    # the upload is large
    audio_path = await asyncio.to_thread(save_upload, audio_bytes, filename, api.upload_dir)
    try:
        planner = await asyncio.to_thread(planner_for, adapter, audio_path, api.upload_dir, window)
    except BaseException:
        Path(audio_path).unlink(missing_ok=True)
        raise
    await check_planned(planner)
    return PlannedUpload(planner, mode)


async def check_planned(planner: WindowPlanner) -> None:
    """A planned upload's checks: past the duration limit by its header, then
    decoded when it will be windowed. A refusal, or any other failure, deletes
    its files."""
    limit = audio_windows.MAX_DURATION_SECONDS
    try:
        if planner.duration is not None and planner.duration > limit:
            raise APIError(413, f"audio is {planner.duration:.0f} s; the limit is {limit} s")
        # off the event loop: a windowed upload, or one with no duration in
        # its header, decodes here; the rest skip the thread hop, which costs
        # every short request event-loop time under load
        if planner.decodes:
            await asyncio.to_thread(planner.prepare)
    except media_io.AudioTooLongError:
        planner.cleanup()
        raise APIError(413, f"audio is longer than the {limit} s limit") from None
    except ValueError as exc:
        planner.cleanup()
        raise APIError(400, str(exc)) from None
    except BaseException:
        planner.cleanup()
        raise


async def run(api, adapter, req, upload: PlannedUpload, raw_request=None) -> Transcription:
    """Transcribe a planned upload. Its files are deleted, and every window
    still on the engine released, however this ends. ``raw_request`` needs
    only an async ``is_disconnected()``: a client that left stops the windows."""
    planner, mode = upload
    inflight: set[str] = set()
    share = window_share(api).join()
    tail_reads: dict[int, asyncio.Task] = {}
    try:
        if mode == "parallel" or planner.single:
            windows = planner.fixed() if planner.single else await asyncio.to_thread(planner.fixed)
            # each tail goes to the engine as soon as its window is in, beside
            # the windows still decoding, and counts against the upload's share
            # until its text is read, which happens as it lands
            tails: dict[int, Window] = {}
            collected = 0
            async for window in _parallel(api, adapter, req, windows, inflight, share, raw_request):
                tail = await _tail(adapter, req, planner, window)
                if tail is not None:
                    _submit(api, adapter, req, tail, inflight)
                    tails[collected] = tail
                    tail_reads[collected] = asyncio.create_task(_collect(api, tail, inflight, raw_request))
                collected += 1
            # fewer than all means the client is gone: the tails in flight are released below
            if collected == len(windows) and tails:
                for index, tail in tails.items():
                    text = await tail_reads[index]
                    if text is None:
                        break
                    tail.raw_text = text
                merged = []
                for index, window in enumerate(windows):
                    merged += [window, tails[index]] if index in tails else [window]
                windows = merged
        else:
            windows = [w async for w in _sequential(api, adapter, req, planner, inflight, raw_request)]
        duration = planner.duration
    finally:
        # Started reads release themselves on cancellation; _release handles
        # tails whose read task never started.
        for read in tail_reads.values():
            read.cancel()
        try:
            await asyncio.gather(*tail_reads.values(), return_exceptions=True)
        finally:
            # also when a second cancellation interrupts the wait above
            share.leave()
            _release(api, inflight)
            planner.cleanup()
    return Transcription(merge_windows(windows, adapter, req), duration)


def response_body(result: Transcription, req) -> dict:
    """The ``json`` or ``verbose_json`` body (``req.response_format``)."""
    if (req.response_format or "json").lower() == "verbose_json":
        return _verbose(result.transcript, req, result.duration)
    return {"text": result.transcript.text}


def _verbose(transcript: Transcript, req, duration: float | None) -> dict:
    granularities = set(req.timestamp_granularities or ())
    body: dict = {
        "task": "transcribe",
        "language": transcript.language,
        "duration": duration,
        "text": transcript.text,
    }
    if not granularities or "segment" in granularities:
        body["segments"] = [
            {
                "id": seg.get("id", i),
                "seek": 0,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
                "tokens": [],
                "temperature": seg.get("temperature", req.temperature or 0.0),
                "avg_logprob": 0.0,
                "compression_ratio": seg.get("compression_ratio", 0.0),
                "no_speech_prob": 0.0,
            }
            for i, seg in enumerate(transcript.segments)
        ]
    if "word" in granularities:
        body["words"] = list(transcript.words)
    body["usage"] = _usage(duration)
    return body


def _usage(duration: float | None) -> dict:
    return {"type": "duration", "seconds": int(math.ceil(duration)) if duration else 0}


def _room(share: WindowShare, inflight: set[str], submitted: int, index: int) -> bool:
    """Whether window ``submitted`` goes to the engine before window ``index`` is
    read: always if it is that window, else while the upload is under its share."""
    return submitted <= index or len(inflight) < share.per_upload()


async def _parallel(
    api, adapter, req, windows: list[Window], inflight: set[str], share: WindowShare, raw_request=None,
):
    """Collect ``windows`` in order with up to the upload's share on the
    engine, yielding each once its raw text is in."""
    submitted = 0
    for index, window in enumerate(windows):
        while submitted < len(windows) and _room(share, inflight, submitted, index):
            _submit(api, adapter, req, windows[submitted], inflight)
            submitted += 1
        text = await _collect(api, window, inflight, raw_request)
        if text is None:
            return  # the client is gone, submit nothing more
        window.raw_text = text
        yield window
