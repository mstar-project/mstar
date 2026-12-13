"""transcription_driver without a web framework: the checks before any window
runs, the windows on the engine and their release, and the response bodies,
as the Dynamo bridge uses them."""

from __future__ import annotations

import asyncio
import io
import re
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic")

from mstar.api_server.errors import APIError  # noqa: E402
from mstar.api_server.openai import audio_windows  # noqa: E402
from mstar.api_server.openai import transcription_driver as driver  # noqa: E402
from mstar.api_server.openai.adapters import ADAPTER_REGISTRY  # noqa: E402
from mstar.api_server.openai.protocol import TranscriptionRequest  # noqa: E402

LOOP = " the apostle and" * 60


def _wav(seconds: float, rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x01" * int(seconds * rate))
    return buf.getvalue()


def _can_read_audio_duration() -> bool:
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(_wav(1))
        f.flush()
        return audio_windows.audio_duration_seconds(f.name) is not None


# an upload is cut into windows only once its duration is read
requires_audio_duration = pytest.mark.skipif(
    not _can_read_audio_duration(), reason="long-form windowing needs soundfile or torchcodec"
)


def _text(*parts: str) -> list:
    return [SimpleNamespace(modality="text", data=p.encode(), metadata={}) for p in parts]


def _split(text: str, size: int = 2) -> list:
    """``text`` in chunks of ``size`` bytes, which cuts every multi-byte character across two."""
    data = text.encode("utf-8")
    return [SimpleNamespace(modality="text", data=data[i:i + size], metadata={}) for i in range(0, len(data), size)]


def _error(text: str, status: int) -> list:
    return [SimpleNamespace(modality="error", data=text.encode(), metadata={"status": status})]


class _Server:
    """The API server as the driver uses it. Each submission is answered with
    the next of ``answers``: chunks, or an exception that ``collect_results``
    raises after releasing the request, as the real one does."""

    def __init__(self, upload_dir, answers=(), default=None):
        self.upload_dir = upload_dir
        self.model = None
        self.answers = list(answers)
        self.default = _text("") if default is None else default
        self.submits: list[dict] = []
        # the length of each window file submitted, in seconds
        self.wav_seconds: list[float] = []
        self.released: list[str] = []
        self.in_flight_at_collect: list[int] = []
        self._answers: dict = {}
        self._collected = 0

    def submit_request(self, **kwargs):
        self.submits.append(kwargs)
        path = kwargs["file_paths"]["audio"][0]
        if re.search(r"_w\d{4}$", Path(path).stem):
            with wave.open(path) as wf:
                self.wav_seconds.append(wf.getnframes() / wf.getframerate())
        self._answers[kwargs["request_id"]] = self.answers.pop(0) if self.answers else self.default
        return kwargs["request_id"]

    async def collect_results(self, request_id, raw_request=None):
        self.in_flight_at_collect.append(len(self.submits) - self._collected)
        self._collected += 1
        if raw_request is not None and await raw_request.is_disconnected():
            self.released.append(request_id)
            return []
        answer = self._answers[request_id]
        if isinstance(answer, Exception):
            self.released.append(request_id)
            raise answer
        return answer

    def release_request(self, request_id):
        self.released.append(request_id)

    def no_files_left(self) -> bool:
        return not any(self.upload_dir.iterdir())


class _Client:
    """``raw_request``: gone once ``gone`` is set."""

    def __init__(self):
        self.gone = False

    async def is_disconnected(self) -> bool:
        return self.gone


def _transcribe(server, seconds=1.0, raw_request=None, model="whisper_large", **fields):
    adapter = ADAPTER_REGISTRY[model]
    req = TranscriptionRequest(model=model, **fields)

    async def go():
        planned = await driver.plan_upload(server, adapter, req, _wav(seconds), "speech.wav")
        return await driver.run(server, adapter, req, planned, raw_request)
    return req, asyncio.run(go())


def test_a_short_upload_is_one_window_and_both_bodies_read_its_transcript(tmp_path):
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", " Hello.", "<|1.00|>")])
    req, result = _transcribe(server, response_format="verbose_json")
    assert len(server.submits) == 1 and server.no_files_left()
    assert driver.response_body(result, req.model_copy(update={"response_format": "json"})) == {"text": "Hello."}
    body = driver.response_body(result, req)
    assert (body["text"], body["language"], body["duration"]) == ("Hello.", "en", 1.0)
    assert [(s["start"], s["end"], s["text"]) for s in body["segments"]] == [(0.0, 1.0, "Hello.")]


@pytest.mark.parametrize("fields,message", [
    ({"long_form": "zigzag"}, "long_form must be one of"),
    ({"window_seconds": 1}, "window_seconds must be between 5 and 30"),
    ({"top_k": "1.5"}, "top_k"),
])
def test_a_refusal_before_any_window_is_a_400_and_leaves_no_file(tmp_path, fields, message):
    server = _Server(tmp_path)
    with pytest.raises(APIError) as refused:
        _transcribe(server, **fields)
    assert refused.value.status_code == 400 and message in refused.value.detail
    assert not server.submits and server.no_files_left()


@requires_audio_duration
def test_an_upload_over_the_duration_limit_is_a_413(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_windows, "MAX_DURATION_SECONDS", 60)
    server = _Server(tmp_path)
    with pytest.raises(APIError) as refused:
        _transcribe(server, seconds=61)
    assert (refused.value.status_code, refused.value.detail) == (413, "audio is 61 s; the limit is 60 s")
    assert not server.submits and server.no_files_left()


@requires_audio_duration
def test_parallel_windows_stay_within_the_upload_s_share(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "PARALLEL_INFLIGHT", 2)
    server = _Server(tmp_path, [_text(f" w{i}") for i in range(5)])
    _, result = _transcribe(server, seconds=140, long_form="parallel")
    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert server.in_flight_at_collect == [2, 2, 2, 2, 1]
    assert server.no_files_left()


@requires_audio_duration
def test_a_window_that_fails_releases_the_others_once_each(tmp_path):
    """``collect_results`` released the failed window itself; the driver releases
    only the windows still on the engine."""
    server = _Server(tmp_path, [APIError(400, "bad window"), _text(" two"), _text(" three")])
    with pytest.raises(APIError):
        _transcribe(server, seconds=70, long_form="parallel")
    assert len(server.submits) == 3
    assert sorted(server.released) == sorted(s["request_id"] for s in server.submits)
    assert server.no_files_left()


@requires_audio_duration
def test_an_error_chunk_fails_the_upload_and_releases_the_tail_out(tmp_path):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    server = _Server(tmp_path, [cut, _error("bad window", 400), _text(" three")])
    with pytest.raises(APIError) as failed:
        _transcribe(server, seconds=85, long_form="parallel", language="en", response_format="verbose_json")
    assert (failed.value.status_code, failed.value.detail) == (400, "bad window")
    # the tail went out after window 0 came back, and its read was cancelled with the request
    assert len(server.submits) == 4 and server.submits[3]["request_id"] in server.released
    assert server.no_files_left()


@requires_audio_duration
def test_a_repetitive_window_first_drops_the_prompt_then_warms_up(tmp_path):
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " Hello there.", "<|20.00|>"),
        _text("<|0.00|>", LOOP, "<|29.00|>"),           # window 2: greedy with the prompt loops
        _text("<|0.00|>", LOOP, "<|29.00|>"),           # greedy without it still loops
        _text("<|0.00|>", " Fine now.", "<|10.00|>"),   # 0.2 without the prompt: accepted
        _text("<|0.00|>", " The end.", "<|15.00|>"),
    ])
    req, result = _transcribe(server, seconds=75, long_form="sequential", response_format="verbose_json")
    assert result.transcript.text == "Hello there. Fine now. The end."
    assert [s["model_kwargs"]["temperature"] for s in server.submits] == [0.0, 0.0, 0.0, 0.2, 0.0]
    assert [s["model_kwargs"].get("initial_prompt") for s in server.submits] == [
        None, "Hello there.", None, None, "Hello there. Fine now.",
    ]
    segment = driver.response_body(result, req)["segments"][1]
    assert segment["temperature"] == 0.2 and segment["compression_ratio"] < 2.4


@requires_audio_duration
def test_a_pinned_temperature_is_not_escalated(tmp_path):
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", LOOP, "<|29.00|>"), _text("<|0.00|>", " two", "<|15.00|>")])
    _transcribe(server, seconds=45, temperature=0.3, long_form="sequential")
    assert [s["model_kwargs"]["temperature"] for s in server.submits] == [0.3, 0.3]


@requires_audio_duration
@pytest.mark.parametrize("mode, submitted", [("parallel", 9), ("sequential", 2)])
def test_a_client_gone_mid_upload_stops_submitting(tmp_path, monkeypatch, mode, submitted):
    # fewer than the upload's 20 windows, so some are left unsubmitted
    monkeypatch.setattr(driver, "PARALLEL_INFLIGHT", 8)
    client = _Client()
    server = _Server(tmp_path, [_text(f" w{i}") for i in range(20)])
    collect = server.collect_results

    async def leave_at_the_second_window(request_id, raw_request=None):
        if len(server.submits) > 1 and server.submits[1]["request_id"] == request_id:
            client.gone = True
        return await collect(request_id, raw_request)
    server.collect_results = leave_at_the_second_window
    _transcribe(server, seconds=10 * 60, raw_request=client, long_form=mode)
    assert len(server.submits) == submitted
    assert set(server.released) == {s["request_id"] for s in server.submits[1:]}
    assert server.no_files_left()


def _segments(req, result) -> list[tuple]:
    return [(s["start"], s["end"], s["text"]) for s in driver.response_body(result, req)["segments"]]


def test_save_upload_keeps_extension_and_drops_directories(tmp_path):
    path = driver.save_upload(b"x", "../../evil.flac", tmp_path)
    assert Path(path).parent == tmp_path and path.endswith("_evil.flac")
    assert Path(path).read_bytes() == b"x"


def test_uploads_split_the_concurrency_cap():
    share = driver.WindowShare
    assert share(cap=None, uploads=3).per_upload() == driver.PARALLEL_INFLIGHT
    assert share(cap=64, uploads=1).per_upload() == driver.PARALLEL_INFLIGHT
    assert share(cap=64, uploads=4).per_upload() == 16
    assert share(cap=64, uploads=100).per_upload() == 1


@pytest.mark.parametrize("started", [False, True], ids=["unstarted", "collecting"])
def test_a_cancelled_window_releases_only_windows_not_already_collected(tmp_path, started):
    server = _Server(tmp_path)
    window = audio_windows.Window("window.wav", 0, 1, request_id="current")
    inflight = {"current", "unread"}

    async def cancel():
        waiting = asyncio.Event()

        async def collect(request_id, raw_request=None):
            waiting.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                server.release_request(request_id)  # collect_results owns this release
                raise

        server.collect_results = collect
        task = asyncio.create_task(driver._collect(server, window, inflight))
        if started:
            await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    assert inflight == ({"unread"} if started else {"current", "unread"})
    driver._release(server, inflight)
    assert sorted(server.released) == ["current", "unread"]
    assert not inflight


@pytest.mark.parametrize("model", ["higgs_audio", "whisper_large"])
def test_windows_without_timestamps_are_one_segment_each(model):
    """A window that decoded no timestamps (Higgs never emits them, and M*
    Whisper decodes with ``<|notimestamps|>``) is one segment spanning it, so
    the segments are timed to the windows."""
    req = TranscriptionRequest(model=model, response_format="verbose_json")
    windows = [
        audio_windows.Window(path="", offset=0.0, duration=30.0, raw_text="one"),
        audio_windows.Window(path="", offset=30.0, duration=15.0, raw_text="two"),
    ]
    t = driver.merge_windows(windows, ADAPTER_REGISTRY[model], req)
    assert t.text == "one two"
    assert [(s["start"], s["end"], s["text"]) for s in t.segments] == [(0.0, 30.0, "one"), (30.0, 45.0, "two")]


@requires_audio_duration
def test_parallel_submits_every_window_without_conditioning(tmp_path):
    server = _Server(tmp_path, [_text(" one"), _text(" two"), _text(" three")])
    _, result = _transcribe(server, seconds=61, long_form="parallel", language="en")
    assert result.transcript.text == "one two three"
    assert len(server.submits) == 3
    assert all("initial_prompt" not in s["model_kwargs"] for s in server.submits)
    assert all("long_form" not in s["model_kwargs"] for s in server.submits)
    assert server.no_files_left()


@requires_audio_duration
def test_sequential_carries_language_and_text(tmp_path):
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " First window.", "<|29.00|>"),
        _text("<|0.00|>", " Second window.", "<|10.00|>"),
        _text("<|0.00|>", " Tail.", "<|5.00|>"),
    ])
    req, result = _transcribe(server, seconds=65, long_form="sequential", response_format="verbose_json")
    body = driver.response_body(result, req)
    assert (body["text"], body["language"]) == ("First window. Second window. Tail.", "en")
    assert [(s["start"], s["end"]) for s in body["segments"]] == [(0.0, 29.0), (30.0, 40.0), (60.0, 65.0)]
    assert body["duration"] == pytest.approx(65.0)
    # windows 2 and 3 are conditioned on the transcript so far and the detected language
    assert "initial_prompt" not in server.submits[0]["model_kwargs"]
    assert server.submits[1]["model_kwargs"]["initial_prompt"] == "First window."
    assert server.submits[1]["model_kwargs"]["language"] == "en"
    assert server.submits[2]["model_kwargs"]["initial_prompt"] == "First window. Second window."
    # each window is its own file
    assert len({s["file_paths"]["audio"][0] for s in server.submits}) == 3
    assert server.no_files_left()


@requires_audio_duration
def test_sequential_keeps_higgs_audios_instruction(tmp_path):
    """Higgs-Audio takes no previous text, so every window keeps the client's instruction."""
    from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel

    server = _Server(tmp_path, [_text(" one"), _text(" two"), _text(" three")])
    server.model = object.__new__(HiggsAudioModel)
    _, result = _transcribe(server, seconds=65, model="higgs_audio", long_form="sequential", prompt="Q")
    assert result.transcript.text == "one two three"
    assert [s["text"] for s in server.submits] == ["Q", "Q", "Q"]


@requires_audio_duration
def test_sequential_seeks_to_the_last_closed_segment(tmp_path):
    server = _Server(tmp_path, [
        # stopped inside a segment: "Sec" is provisional and 20 s is where to resume
        _text("<|en|>", "<|0.00|>", " First.", "<|20.00|>", "<|20.00|>", " Sec"),
        _text("<|0.00|>", " Second.", "<|29.00|>"),
        _text("<|0.00|>", " Third.", "<|15.00|>"),
    ])
    req, result = _transcribe(server, seconds=65, long_form="sequential", response_format="verbose_json")
    assert result.transcript.text == "First. Second. Third."
    assert [(s[0], s[1]) for s in _segments(req, result)] == [(0.0, 20.0), (20.0, 49.0), (50.0, 65.0)]
    # the unfinished segment neither reaches the transcript nor conditions the next window
    assert server.submits[1]["model_kwargs"]["initial_prompt"] == "First."
    assert server.submits[2]["model_kwargs"]["initial_prompt"] == "First. Second."
    # window 2 starts at 20 s and is a full window, window 3 starts where it ended (50 s)
    assert [round(t, 2) for t in server.wav_seconds] == [30.0, 30.0, 15.0]


@requires_audio_duration
def test_sequential_json_decodes_windows_with_timestamps(tmp_path):
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " one", "<|29.50|>"), _text("<|0.00|>", " two", "<|15.00|>"),
    ])
    _, result = _transcribe(server, seconds=45, long_form="sequential")
    assert result.transcript.text == "one two"
    assert all(s["model_kwargs"]["timestamps"] == "segment" for s in server.submits)


@requires_audio_duration
def test_a_short_seek_or_no_closed_segment_takes_the_whole_window(tmp_path):
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " open ended"),                  # no closed segment
        _text("<|0.00|>", " a", "<|0.50|>", "<|0.50|>", " tail"),    # closed too early to seek to
        _text("<|0.00|>", " last", "<|5.00|>"),
    ])
    _, result = _transcribe(server, seconds=65, long_form="sequential")
    assert result.transcript.text == "open ended a tail last"
    assert [round(t, 2) for t in server.wav_seconds] == [30.0, 30.0, 5.0]


@requires_audio_duration
def test_a_window_accepted_hot_stops_conditioning_the_next(tmp_path):
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", " Hello there.", "<|20.00|>")]
                     + [_text("<|0.00|>", LOOP, "<|29.00|>")] * 5   # prompt, no prompt, 0.2, 0.4, 0.6
                     + [_text("<|0.00|>", " Warm.", "<|10.00|>"), _text("<|0.00|>", " The end.", "<|15.00|>")])
    _, result = _transcribe(server, seconds=75, long_form="sequential")
    assert result.transcript.text == "Hello there. Warm. The end."
    assert [s["model_kwargs"]["temperature"] for s in server.submits] == [0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 0.0]
    # the window accepted at 0.8 does not condition the one after it
    assert "initial_prompt" not in server.submits[7]["model_kwargs"]


@requires_audio_duration
def test_a_parallel_window_that_stops_inside_a_segment_decodes_its_tail(tmp_path):
    """Whisper writes the next segment's start near a window's end and stops;
    in parallel mode the next window starts at the cut, so the audio from the
    last closed segment to the cut is decoded as a window of its own."""
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off"),
        _text("<|0.00|>", " Two.", "<|29.00|>"),
        _text("<|0.00|>", " Three.", "<|1.00|>"),
        _text("<|0.00|>", " The tail.", "<|4.00|>"),
    ])
    req, result = _transcribe(server, seconds=61, long_form="parallel", language="en", response_format="verbose_json")
    # the open segment's partial text gives way to the tail's decode
    assert result.transcript.text == "One. The tail. Two. Three."
    assert _segments(req, result)[:2] == [(0.0, 20.0, "One."), (20.0, 24.0, "The tail.")]
    assert len(server.submits) == 4
    assert server.wav_seconds[3] == pytest.approx(server.wav_seconds[0] - 20.0, abs=1e-3)
    assert server.no_files_left()


@requires_audio_duration
@pytest.mark.parametrize("last_end", ["0.50", "29.80"])
def test_an_unfinished_parallel_window_keeps_its_text_when_there_is_no_tail_to_decode(tmp_path, last_end):
    """A seek point under a second in, or a tail under half a second, is left
    as it is, as sequential mode does with a seek under a second."""
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " One.", f"<|{last_end}|>", f"<|{last_end}|>", " open"),
        _text("<|0.00|>", " Two.", "<|29.00|>"),
        _text("<|0.00|>", " Three.", "<|1.00|>"),
    ])
    _, result = _transcribe(server, seconds=61, long_form="parallel", language="en", response_format="verbose_json")
    assert result.transcript.text == "One. open Two. Three."
    assert len(server.submits) == 3


@requires_audio_duration
def test_a_failed_tail_fails_the_upload(tmp_path):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    server = _Server(tmp_path, [cut, _text("<|0.00|>", " Two.", "<|29.00|>"), _text("<|0.00|>", " Three.", "<|1.00|>"),
                                _error("bad tail", 400)])
    with pytest.raises(APIError) as failed:
        _transcribe(server, seconds=61, long_form="parallel", language="en", response_format="verbose_json")
    assert (failed.value.status_code, failed.value.detail) == (400, "bad tail")
    assert server.no_files_left()


@requires_audio_duration
def test_a_finished_tail_frees_its_place_in_the_share(tmp_path, monkeypatch):
    """Tails are read as they land, so an upload whose windows all stop inside a
    segment keeps its share instead of falling back to one window at a time."""
    monkeypatch.setattr(driver, "PARALLEL_INFLIGHT", 4)
    server = _Server(tmp_path, default=_text("<|0.00|>", " Done.", "<|20.00|>", "<|20.40|>", " cut off"))
    tails, windows_out, seen = set(), [], []
    real_tail, real_submit, collect = driver._tail, driver._submit, server.collect_results

    async def tail(*args):
        window = await real_tail(*args)
        if window is not None:
            tails.add(id(window))
        return window

    def submit(api, adapter, req, window, inflight):
        if id(window) not in tails:
            windows_out.append(window)
        return real_submit(api, adapter, req, window, inflight)

    async def collect_window(request_id, raw_request=None):
        # a tail comes back at once; a window lets the loop run first, as the engine would
        if not any(w.request_id == request_id for w in windows_out):
            return await collect(request_id, raw_request)
        seen.append(len(windows_out))
        await asyncio.sleep(0)
        return await collect(request_id, raw_request)

    monkeypatch.setattr(driver, "_tail", tail)
    monkeypatch.setattr(driver, "_submit", submit)
    server.collect_results = collect_window
    _transcribe(server, seconds=8 * 30 + 25, long_form="parallel", language="en", response_format="verbose_json")
    assert len(tails) >= 7
    # a window's tail holds a place until the next window is awaited, so the
    # lookahead runs one behind 4; counted until read, it would stay at 4
    assert seen[:6] == [4, 4, 5, 6, 7, 8]


@requires_audio_duration
def test_an_upload_beside_another_keeps_its_half_of_the_cap(tmp_path):
    """Windows past the cap would wait in the conductor with their audio staged,
    so a second upload holds back the first's lookahead to its share."""
    server = _Server(tmp_path, [_text(f" w{i}") for i in range(5)])
    server.window_share = driver.WindowShare(cap=4, uploads=1)
    _, result = _transcribe(server, seconds=140, long_form="parallel")
    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert server.in_flight_at_collect == [2, 2, 2, 2, 1]
    assert server.window_share.uploads == 1


@requires_audio_duration
def test_a_client_gone_after_a_parallel_tail_releases_it_and_submits_nothing_more(tmp_path, monkeypatch):
    """A window's tail is submitted as soon as that window is in. Once the
    client is found gone, nothing more is submitted and every request still
    on the engine, the tail included, is released."""
    # fewer than the upload's 20 windows, so some are left unsubmitted
    monkeypatch.setattr(driver, "PARALLEL_INFLIGHT", 8)
    client = _Client()
    # window 0 stopped inside a segment, so it has a tail to decode
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")]
                     + [_text("<|0.00|>", f" w{i}.", "<|29.00|>") for i in range(1, 30)])
    collect = server.collect_results

    async def leave_at_the_second_window(request_id, raw_request=None):
        if len(server.submits) > 1 and server.submits[1]["request_id"] == request_id:
            client.gone = True
        return await collect(request_id, raw_request)

    server.collect_results = leave_at_the_second_window
    _transcribe(server, seconds=10 * 60, raw_request=client, long_form="parallel", language="en",
                response_format="verbose_json")
    # the tail went out when window 0 came back, before the disconnect; it
    # counts against the upload's 8, so no ninth window went out
    assert len(server.submits) == 8 + 1
    # the tail's file is cut after every fixed window's, so it has the highest _wNNNN
    tail = max(server.submits, key=lambda sub: sub["file_paths"]["audio"][0])["request_id"]
    assert tail in server.released
    assert server.no_files_left()


@requires_audio_duration
def test_an_undecodable_upload_is_a_400(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("Error opening 'long.wav': Format not recognised.")

    class _Decoder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("decode_av_frame: /src/torchcodec/_core/SingleStreamDecoder.cpp")

    # the header reads fine, the payload does not: libsndfile and FFmpeg both refuse it
    monkeypatch.setattr(audio_windows.media_io, "read_soundfile_capped", refuse)
    decoders = SimpleNamespace(AudioDecoder=_Decoder)
    monkeypatch.setitem(sys.modules, "torchcodec", SimpleNamespace(decoders=decoders))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", decoders)
    server = _Server(tmp_path)
    with pytest.raises(APIError) as refused:
        _transcribe(server, seconds=61, long_form="parallel")
    assert refused.value.status_code == 400
    assert "could not decode" in refused.value.detail and "torchcodec" not in refused.value.detail
    assert not server.submits and server.no_files_left()


# a leading space, five 3-byte CJK characters and a 4-byte emoji, which a
# byte-level BPE splits across tokens
UTF8_TEXT = " 真正的存在😀"


def test_both_bodies_keep_characters_split_across_chunks(tmp_path):
    server = _Server(tmp_path, [_text("<|zh|>", "<|0.00|>") + _split(UTF8_TEXT) + _text("<|1.50|>")])
    req, result = _transcribe(server, response_format="verbose_json")
    body = driver.response_body(result, req)
    assert (body["language"], body["text"]) == ("zh", UTF8_TEXT.strip())
    assert _segments(req, result) == [(0.0, 1.5, UTF8_TEXT.strip())]


@requires_audio_duration
def test_sequential_windows_keep_split_characters(tmp_path):
    server = _Server(tmp_path, [
        _text("<|zh|>", "<|0.00|>") + _split(" 真正的") + _text("<|29.50|>"),
        _text("<|0.00|>") + _split(" 存在😀") + _text("<|15.00|>"),
    ])
    req, result = _transcribe(server, seconds=45, long_form="sequential", response_format="verbose_json")
    assert result.transcript.text == "真正的 存在😀"
    assert [s[2] for s in _segments(req, result)] == ["真正的", "存在😀"]
    assert server.submits[1]["model_kwargs"]["initial_prompt"] == "真正的"


@requires_audio_duration
def test_a_truncated_character_does_not_continue_into_the_next_window(tmp_path):
    # window 1 stops mid-character; window 2 opening on a stray continuation
    # byte is its own request and must not complete it
    cut = " 真".encode("utf-8")
    server = _Server(tmp_path, [
        [SimpleNamespace(modality="text", data=cut[:2], metadata={}),
         SimpleNamespace(modality="text", data=cut[2:3], metadata={})],
        [SimpleNamespace(modality="text", data=cut[3:], metadata={})] + _text(" 正"),
    ])
    _, result = _transcribe(server, seconds=45, long_form="parallel")
    assert result.transcript.text == "� � 正"
