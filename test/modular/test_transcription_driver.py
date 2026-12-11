"""transcription_driver without a web framework: the checks before any window
runs, the windows on the engine and their release, and the response bodies,
as the Python route and the Dynamo bridge use them."""

from __future__ import annotations

import asyncio
import io
import tempfile
import wave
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


def _error(text: str, status: int) -> list:
    return [SimpleNamespace(modality="error", data=text.encode(), metadata={"status": status})]


class _Server:
    """The API server as the driver uses it. Each submission is answered with
    the next of ``answers``: chunks, or an exception that ``collect_results``
    raises after releasing the request, as the real one does."""

    def __init__(self, upload_dir, answers=()):
        self.upload_dir = upload_dir
        self.model = None
        self.answers = list(answers)
        self.submits: list[dict] = []
        self.released: list[str] = []
        self.in_flight_at_collect: list[int] = []
        self._answers: dict = {}
        self._collected = 0

    def submit_request(self, **kwargs):
        self.submits.append(kwargs)
        self._answers[kwargs["request_id"]] = self.answers.pop(0) if self.answers else _text("")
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
