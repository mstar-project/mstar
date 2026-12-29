"""transcription_driver without a web framework: the checks before any window
runs, the windows on the engine and their release, and the response bodies,
as the Dynamo bridge uses them."""

from __future__ import annotations

import asyncio
import io
import re
import sys
import tempfile
import threading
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


@requires_audio_duration
def test_a_short_upload_is_one_window_and_both_bodies_read_its_transcript(tmp_path):
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", " Hello.", "<|1.00|>")])
    req, result = _transcribe(server, response_format="verbose_json")
    assert len(server.submits) == 1 and server.no_files_left()
    assert driver.response_body(result, req.model_copy(update={"response_format": "json"})) == {"text": "Hello."}
    body = driver.response_body(result, req)
    assert (body["text"], body["language"], body["duration"]) == ("Hello.", "en", 1.0)
    assert [(s["start"], s["end"], s["text"]) for s in body["segments"]] == [(0.0, 1.0, "Hello.")]


@pytest.mark.parametrize("fields,message", [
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
    _, result = _transcribe(server, seconds=140)
    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert server.in_flight_at_collect == [2, 2, 2, 2, 1]
    assert server.no_files_left()


@requires_audio_duration
def test_a_window_that_fails_releases_the_others_once_each(tmp_path):
    """``collect_results`` released the failed window itself; the driver releases
    only the windows still on the engine."""
    server = _Server(tmp_path, [APIError(400, "bad window"), _text(" two"), _text(" three")])
    with pytest.raises(APIError):
        _transcribe(server, seconds=70)
    assert len(server.submits) == 3
    assert sorted(server.released) == sorted(s["request_id"] for s in server.submits)
    assert server.no_files_left()


@requires_audio_duration
def test_an_error_chunk_fails_the_upload_and_releases_the_tail_out(tmp_path):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    server = _Server(tmp_path, [cut, _error("bad window", 400), _text(" three")])
    with pytest.raises(APIError) as failed:
        _transcribe(server, seconds=85, language="en", response_format="verbose_json")
    assert (failed.value.status_code, failed.value.detail) == (400, "bad window")
    # the tail went out after window 0 came back, and its read was cancelled with the request
    assert len(server.submits) == 4 and server.submits[3]["request_id"] in server.released
    assert server.no_files_left()


@requires_audio_duration
def test_a_client_gone_mid_upload_stops_submitting(tmp_path, monkeypatch):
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
    _transcribe(server, seconds=10 * 60, raw_request=client)
    assert len(server.submits) == 9
    assert set(server.released) == {s["request_id"] for s in server.submits[1:]}
    assert server.no_files_left()


def _segments(req, result) -> list[tuple]:
    return [(s["start"], s["end"], s["text"]) for s in driver.response_body(result, req)["segments"]]


def test_save_upload_keeps_extension_and_drops_directories(tmp_path):
    path = driver.save_upload(b"x", "../../evil.flac", tmp_path)
    assert Path(path).parent == tmp_path and path.endswith("_evil.flac")
    assert Path(path).read_bytes() == b"x"


def test_a_failed_write_removes_the_partial_upload(tmp_path, monkeypatch):
    write = Path.write_bytes

    def partial(path, data):
        write(path, data[:10])
        raise OSError("interrupted write")

    monkeypatch.setattr(Path, "write_bytes", partial)
    with pytest.raises(OSError, match="interrupted write"):
        driver.save_upload(_wav(1), "speech.wav", tmp_path)
    assert not list(tmp_path.iterdir())


def test_cancelling_during_the_write_cleans_up_after_the_writer(tmp_path, monkeypatch):
    started, resume, written = threading.Event(), threading.Event(), threading.Event()
    write = Path.write_bytes

    def paused(path, data):
        started.set()
        assert resume.wait(5)
        size = write(path, data)
        written.set()
        return size

    monkeypatch.setattr(Path, "write_bytes", paused)
    server = _Server(tmp_path)
    req = TranscriptionRequest(model="whisper_large")

    async def cancel():
        task = asyncio.create_task(driver.plan_upload(
            server, ADAPTER_REGISTRY[req.model], req, _wav(1), "speech.wav",
        ))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            resume.set()

    asyncio.run(cancel())  # shuts down the executor, including the paused writer
    assert written.is_set()
    assert server.no_files_left() and not server.submits


def test_uploads_split_the_concurrency_cap():
    share = driver.FanoutShare
    assert share(cap=None, active=3).per_request() == driver.PARALLEL_INFLIGHT
    assert share(cap=64, active=1).per_request() == driver.PARALLEL_INFLIGHT
    assert share(cap=64, active=4).per_request() == 16
    assert share(cap=64, active=100).per_request() == 1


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
    _, result = _transcribe(server, seconds=61, language="en")
    assert result.transcript.text == "one two three"
    assert len(server.submits) == 3
    assert all("initial_prompt" not in s["model_kwargs"] for s in server.submits)
    assert server.no_files_left()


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
    req, result = _transcribe(server, seconds=61, language="en", response_format="verbose_json")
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
    as it is."""
    server = _Server(tmp_path, [
        _text("<|en|>", "<|0.00|>", " One.", f"<|{last_end}|>", f"<|{last_end}|>", " open"),
        _text("<|0.00|>", " Two.", "<|29.00|>"),
        _text("<|0.00|>", " Three.", "<|1.00|>"),
    ])
    _, result = _transcribe(server, seconds=61, language="en", response_format="verbose_json")
    assert result.transcript.text == "One. open Two. Three."
    assert len(server.submits) == 3


@requires_audio_duration
def test_a_failed_tail_fails_the_upload(tmp_path):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    server = _Server(tmp_path, [cut, _text("<|0.00|>", " Two.", "<|29.00|>"), _text("<|0.00|>", " Three.", "<|1.00|>"),
                                _error("bad tail", 400)])
    with pytest.raises(APIError) as failed:
        _transcribe(server, seconds=61, language="en", response_format="verbose_json")
    assert (failed.value.status_code, failed.value.detail) == (400, "bad tail")
    assert server.no_files_left()


@requires_audio_duration
@pytest.mark.parametrize("cap, expected", [(1, [1, 1, 1, 1]), (3, [3, 2, 1, 1])])
def test_a_tail_and_fixed_windows_share_the_last_slot(tmp_path, cap, expected):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    second, third, tail = _text(" Two."), _text(" Three."), _text(" Tail.")
    server = _Server(tmp_path, [cut, tail, second, third] if cap == 1 else [cut, second, third, tail])
    share = server.fanout_share = driver.FanoutShare(cap=cap)
    collect = server.collect_results

    async def shrink_share(request_id, raw_request=None):
        # With cap 3, two more uploads join after all three fixed windows
        # went out. The tail has to wait for the outstanding windows.
        if share.active == 1 and cap == 3:
            share.join()
            share.join()
        return await collect(request_id, raw_request)

    server.collect_results = shrink_share
    _, result = _transcribe(server, seconds=85, language="en", response_format="verbose_json")
    assert server.in_flight_at_collect == expected
    assert result.transcript.text == "One. Tail. Two. Three."
    assert server.no_files_left()


@requires_audio_duration
@pytest.mark.parametrize("cap", [1, 2])
def test_a_failed_tail_stops_lookahead(tmp_path, cap):
    cut = _text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")
    server = _Server(tmp_path, [cut] + [_text(" Two.")] * (cap - 1) + [APIError(400, "bad tail")])
    server.max_concurrent_requests = cap
    collect = server.collect_results

    async def read(request_id, raw_request=None):
        if cap == 2 and request_id == server.submits[1]["request_id"]:
            await asyncio.sleep(0)  # the tail fails during the second fixed window
        return await collect(request_id, raw_request)

    server.collect_results = read
    with pytest.raises(APIError, match="bad tail"):
        _transcribe(server, seconds=85, language="en", response_format="verbose_json")
    assert len(server.submits) == cap + 1
    assert server.released == [server.submits[-1]["request_id"]]
    assert server.no_files_left()


@requires_audio_duration
@pytest.mark.parametrize("method, expected_submits", [("fixed", 0), ("cut", 3)])
def test_client_leaving_during_a_cut_stops_new_submissions(tmp_path, monkeypatch, method, expected_submits):
    client = _Client()
    server = _Server(tmp_path, [_text("<|en|>", "<|0.00|>", " One.", "<|20.00|>", "<|20.40|>", " cut off")])
    server.max_concurrent_requests = 3
    cut = getattr(driver.WindowPlanner, method)

    def leave(planner, *args):
        result = cut(planner, *args)
        client.gone = True
        return result

    monkeypatch.setattr(driver.WindowPlanner, method, leave)
    _, result = _transcribe(server, seconds=85, raw_request=client, language="en", response_format="verbose_json")
    assert result is None
    assert len(server.submits) == expected_submits
    assert sorted(server.released) == sorted(s["request_id"] for s in server.submits[1:])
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
    _transcribe(server, seconds=8 * 30 + 25, language="en", response_format="verbose_json")
    assert len(tails) >= 7
    # a window's tail holds a place until the next window is awaited, so the
    # lookahead runs one behind 4; counted until read, it would stay at 4
    assert seen[:6] == [4, 4, 5, 6, 7, 8]


@requires_audio_duration
def test_an_upload_beside_another_keeps_its_half_of_the_cap(tmp_path):
    """Windows past the cap would wait in the conductor with their audio staged,
    so a second upload holds back the first's lookahead to its share."""
    server = _Server(tmp_path, [_text(f" w{i}") for i in range(5)])
    server.fanout_share = driver.FanoutShare(cap=4, active=1)
    _, result = _transcribe(server, seconds=140)
    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert server.in_flight_at_collect == [2, 2, 2, 2, 1]
    assert server.fanout_share.active == 1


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
    _transcribe(server, seconds=10 * 60, raw_request=client, language="en",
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
    from mstar.model.components import media_io as model_media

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
    # torchcodec stays selected: with a decoder this broken, the process would pick PyAV, which reads the file
    torchcodec = model_media._Decoders(model_media._TorchcodecAudio(), model_media._TorchcodecVideo())
    monkeypatch.setattr(model_media, "_decoders", lambda: torchcodec)
    server = _Server(tmp_path)
    with pytest.raises(APIError) as refused:
        _transcribe(server, seconds=61)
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
def test_a_truncated_character_does_not_continue_into_the_next_window(tmp_path):
    # window 1 stops mid-character; window 2 opening on a stray continuation
    # byte is its own request and must not complete it
    cut = " 真".encode("utf-8")
    server = _Server(tmp_path, [
        [SimpleNamespace(modality="text", data=cut[:2], metadata={}),
         SimpleNamespace(modality="text", data=cut[2:3], metadata={})],
        [SimpleNamespace(modality="text", data=cut[3:], metadata={})] + _text(" 正"),
    ])
    _, result = _transcribe(server, seconds=45)
    assert result.transcript.text == "� � 正"
