"""``/v1/audio/transcriptions`` on ``mstar-server``.

Sends multipart uploads to the real ``mstar-server`` binary and bridge backed
by a scripted ASR stub, checking responses (status, content type, parsed JSON /
text / SRT / VTT / SSE events), window planning, parallel and sequential
long-form drivers, temperature fallback, generation-kwarg validation, upload
cleanup, and every ported ASR adapter.
"""

import asyncio
import contextlib
import io
import json
import math
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")
np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")

from test_rust_frontend import BINARY, _Chunk, _free_port, _wait_healthy
from test_rust_release import _leave, _until

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.api_server.openai.audio_windows import MAX_DURATION_SECONDS, WindowPlanner
from mstar.api_server.rust_frontend import (
    OPENAI_ADAPTER_ENV,
    RustFrontendBridge,
    openai_adapter_class,
    transcription_facts,
)
from mstar.utils import generation_kwargs

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

WORDS_MARKER = "<|startoflm|>"


def _wav(seconds: float, rate: int = 16_000, channels: int = 1, quiet=()) -> bytes:
    """A tone of ``seconds`` with silence over each ``quiet`` span, as a WAV."""
    t = np.arange(int(seconds * rate)) / rate
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    x += np.random.default_rng(0).normal(0, 0.003, x.shape)
    for start, end in quiet:
        x[int(start * rate):int(end * rate)] *= 0.001
    if channels > 1:
        x = np.stack([x] * channels, axis=1)
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


SHORT = _wav(6.0)
LONG = _wav(70.0, quiet=[(27.5, 28.4), (55.0, 56.5)])
# 44.1 kHz stereo, which the planner resamples as it decodes
LONG_STEREO = _wav(65.0, rate=44_100, channels=2, quiet=[(28.0, 29.0)])
BALANCED = _wav(25.0, quiet=[(11.0, 12.0)])


def _multipart(fields: list[tuple[str, str]], file: tuple[str, bytes] | None) -> tuple[bytes, str]:
    boundary = "----mstarasr"
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields
    )
    if file is not None:
        name, data = file
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                 "Content-Type: audio/wav\r\n\r\n").encode() + data + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def _pieces(text: str, size: int = 5) -> list:
    """``text`` as text chunks of ``size`` bytes, split mid-character as BPE tokens are."""
    data = text.encode()
    return [_Chunk("text", data[i:i + size]) for i in range(0, len(data), size)]


class _Model:
    def __init__(self, request_kwargs):
        self._kwargs = request_kwargs

    def request_kwargs(self):
        return self._kwargs


def _hello(record, i):
    return _pieces("hello")


class _ASRStub:
    """Scripted data plane: each submission's chunks come from
    ``script(record, index)``, ``record`` being what was submitted."""

    def __init__(self, model_name: str, upload_dir: Path, request_kwargs=None, cap=None):
        self.model_name = model_name
        self.model = _Model(request_kwargs)
        self.upload_dir = upload_dir
        self.max_concurrent_requests = cap
        self.metrics = None
        self.script = _hello
        self.reset()

    def reset(self):
        self.submits: list[dict] = []
        self._chunks: dict = {}
        self.released: list = []

    def submit_request(self, *, text=None, file_paths=None, input_modalities, output_modalities,
                       model_kwargs=None, prompt_parts=None, streaming=True, request_id=None, model=None,
                       report_usage=False):
        path = (file_paths or {}).get("audio", [None])[0]
        try:
            info = sf.info(path)
            seconds = round(info.frames / info.samplerate, 4)
        except Exception:  # noqa: BLE001 — an upload no decoder reads
            seconds = None
        record = {"text": text, "in": input_modalities, "out": output_modalities,
                  "mk": model_kwargs or {}, "streaming": streaming, "seconds": seconds}
        self.submits.append(record)
        self._chunks[request_id] = self.script(record, len(self.submits) - 1)
        return request_id

    async def collect_results(self, request_id, raw_request=None):
        return self._chunks.get(request_id, [])

    async def iter_result_chunks(self, request_id):
        for c in self._chunks.get(request_id, []):
            await asyncio.sleep(0)
            yield c

    def release_request(self, request_id):
        self.released.append(request_id)

    def submission_key(self, request_id):
        return request_id

    def relay_chunks_to(self, key, sink, tag):
        pass

    def abort_submission(self, key):
        self.released.append(key)

    def abort_request(self, request_id):
        self.released.append(request_id)


@contextlib.contextmanager
def _rust(model: str, stub: _ASRStub):
    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_asr_")
    facts = transcription_facts(stub, ADAPTER_REGISTRY[model])
    env = dict(os.environ, **{OPENAI_ADAPTER_ENV: openai_adapter_class(model)})
    if facts is not None:
        env["MSTAR_TRANSCRIPTION"] = json.dumps(facts)
    proc = subprocess.Popen([BINARY, model, str(port), bridge_dir, str(stub.upload_dir)], env=env)
    bridge = RustFrontendBridge(stub, bridge_dir)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _wait_healthy(port)
        yield port, bridge
    finally:
        bridge.stop()
        proc.terminate()
        proc.wait(timeout=10)


_STACKS: dict = {}


@pytest.fixture(scope="module")
def stacks():
    with contextlib.ExitStack() as exits:
        def get(model: str, request_kwargs=None, cap=None):
            key = (model, None if request_kwargs is None else tuple(sorted(request_kwargs)), cap)
            if key not in _STACKS:
                stub = _ASRStub(model, Path(tempfile.mkdtemp(prefix="mstar_asr_up_")), request_kwargs, cap)
                _STACKS[key] = (stub, exits.enter_context(_rust(model, stub))[0])
            return _STACKS[key]
        yield get
        _STACKS.clear()


def _read(status: int, ctype: str, body: bytes):
    """Parse a response according to its ``Content-Type``: JSON, SSE events, or text."""
    if ctype.startswith("application/json"):
        return status, ctype, json.loads(body)
    if ctype.startswith("text/event-stream"):
        events = []
        for block in body.decode().split("\n\n"):
            if block.startswith("data: "):
                payload = block[len("data: "):]
                events.append(payload if payload == "[DONE]" else json.loads(payload))
        return status, ctype, events
    return status, ctype, body.decode()


def _empty(directory: Path, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(directory.iterdir()):
            return True
        time.sleep(0.05)
    return False


def _transcribe(stacks, model, fields, file=("speech.wav", SHORT), script=None, request_kwargs=None, cap=None):
    """POST ``/v1/audio/transcriptions`` to ``mstar-server`` and return
    ``((status, content_type, parsed_body), submits)``."""
    stub, port = stacks(model, request_kwargs, cap)
    stub.script = script or _hello
    body, ctype = _multipart(fields, file)
    stub.reset()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = (r.status, r.headers.get("content-type", ""), r.read())
    except urllib.error.HTTPError as e:
        raw = (e.code, e.headers.get("content-type", ""), e.read())
    assert _empty(stub.upload_dir), "mstar-server left files"
    return _read(*raw), stub.submits


# ── scripted models ──────────────────────────────────────────────────────────

def _whisper(stop_inside=False, loop_when_prompted=False, loop_below=None):
    """Whisper's rendered stream for a window: two timed segments when asked for
    timestamps (the second left open with ``stop_inside``), word timings after
    the marker, and a repetition loop at temperature 0 under a prompt, or on
    every second window below temperature ``loop_below``."""
    def script(record, i):
        mk, d = record["mk"], record["seconds"] or 6.0
        head = "" if mk.get("language") else "<|en|>"
        if loop_when_prompted and mk.get("initial_prompt") and not mk.get("temperature"):
            return _pieces(head + " la" * 60)
        if loop_below is not None and round(d) % 2 == 0 and (mk.get("temperature") or 0.0) < loop_below:
            return _pieces(head + " na" * 60)
        if not mk.get("timestamps"):
            return _pieces(f"{head} the window of {d:.2f} s, café")
        a, b = round(d * 0.4, 2), round(d * 0.8, 2)
        text = f"{head}<|0.00|> first part {i}<|{a:.2f}|><|{a:.2f}|> second part<|{b:.2f}|>"
        if stop_inside:
            text += f"<|{b:.2f}|> cut off"
        if mk.get("timestamps") == "word":
            text += f"{WORDS_MARKER}<|0.00|> first<|0.40|><|0.40|> part<|0.90|>"
        return _pieces(text)
    return script


WHISPER_CASES = {
    "json": [("model", "whisper_large")],
    "text": [("response_format", "text")],
    "srt": [("response_format", "srt")],
    "vtt": [("response_format", "VTT")],
    "verbose": [("response_format", "verbose_json"), ("timestamp_granularities[]", "segment"),
                ("timestamp_granularities[]", "word")],
    "verbose-words-only": [("response_format", "verbose_json"), ("timestamp_granularities[]", "word")],
    "language-and-prompt": [("language", "de"), ("prompt", "Hallo"), ("temperature", "0.2"), ("seed", "7")],
    "extra-kwargs": [("top_k", "5"), ("beam", '{"n": 2}'), ("note", "plain text")],
    # declared text fields stay text, however they would parse as JSON
    "text-fields-as-sent": [("prompt", "2024"), ("language", "null")],
    # an empty field is json; the timestamp checks read it as sent
    "empty-format": [("response_format", "")],
    "empty-format-words": [("response_format", ""), ("timestamp_granularities[]", "word")],
    "stream": [("stream", "true")],
    "stream-verbose": [("stream", "true"), ("response_format", "verbose_json")],
}

AUDIO_SPECS = {
    "short": (SHORT, 1, 6.0),
    "long": (LONG, 3, 70.0),
    "long-stereo": (LONG_STEREO, 3, 65.0),
}


@pytest.mark.parametrize("case", list(WHISPER_CASES))
@pytest.mark.parametrize("audio", ["short", "long", "long-stereo"])
def test_whisper_answers_every_format_and_audio_shape(stacks, case, audio):
    wav_bytes, want_windows, total_seconds = AUDIO_SPECS[audio]
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", WHISPER_CASES[case], ("speech.wav", wav_bytes), _whisper(),
    )
    assert status == 200, (case, audio, body)
    assert len(submits) == want_windows
    assert sum(s["seconds"] for s in submits) == pytest.approx(total_seconds, abs=0.05)
    assert all(s["in"] == ["audio", "text"] and s["out"] == ["text"] for s in submits)
    want_streaming = case in ("stream", "stream-verbose")
    assert all(s["streaming"] is want_streaming for s in submits)

    untimed_text = " ".join(f"the window of {s['seconds']:.2f} s, café" for s in submits)
    timed_text = " ".join(f"first part {i} second part" for i in range(want_windows))

    if case == "json":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {} for s in submits)
        assert body == {"text": untimed_text}
    elif case == "text":
        assert ctype.startswith("text/plain")
        assert all(s["mk"] == {} for s in submits)
        assert body == untimed_text
    elif case == "srt":
        assert ctype.startswith("text/plain")
        assert all(s["mk"] == {"timestamps": "segment"} for s in submits)
        assert body.startswith("1\n00:00:00,000 --> ")
        assert body.count(" --> ") == 2 * want_windows
        for i in range(want_windows):
            assert f"first part {i}" in body
        assert "second part" in body
    elif case == "vtt":
        # uppercase "VTT" formats as VTT, while the case-sensitive timestamp check leaves timestamps off
        assert ctype.startswith("text/plain")
        assert all(s["mk"] == {} for s in submits)
        assert body.startswith("WEBVTT\n\n00:00:00.000 --> ")
        assert body.count(" --> ") == want_windows
        for s in submits:
            assert f"the window of {s['seconds']:.2f} s, café" in body
    elif case in ("verbose", "verbose-words-only"):
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {"timestamps": "word"} for s in submits)
        assert body["task"] == "transcribe"
        assert body["language"] == "en"
        assert body["duration"] == pytest.approx(total_seconds, abs=0.05)
        assert body["text"] == timed_text
        assert body["usage"] == {"type": "duration", "seconds": math.ceil(total_seconds)}
        assert len(body["words"]) == 2 * want_windows
        assert [w["word"] for w in body["words"]] == ["first", "part"] * want_windows
        assert [w["start"] for w in body["words"]] == sorted(w["start"] for w in body["words"])
        if case == "verbose":
            assert len(body["segments"]) == 2 * want_windows
            assert [seg["id"] for seg in body["segments"]] == list(range(2 * want_windows))
            assert [seg["start"] for seg in body["segments"]] == sorted(seg["start"] for seg in body["segments"])
        else:
            assert "segments" not in body
    elif case == "language-and-prompt":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {"language": "de", "initial_prompt": "Hallo", "temperature": 0.2, "seed": 7}
                   for s in submits)
        assert body == {"text": untimed_text}
    elif case == "extra-kwargs":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {"top_k": 5, "beam": {"n": 2}, "note": "plain text"} for s in submits)
        assert body == {"text": untimed_text}
    elif case == "text-fields-as-sent":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {"initial_prompt": "2024", "language": "null"} for s in submits)
        assert body == {"text": untimed_text}
    elif case == "empty-format":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {} for s in submits)
        assert body == {"text": untimed_text}
    elif case == "empty-format-words":
        assert ctype.startswith("application/json")
        assert all(s["mk"] == {"timestamps": "word"} for s in submits)
        assert body == {"text": timed_text}
    elif case in ("stream", "stream-verbose"):
        assert ctype.startswith("text/event-stream")
        # single-window stream keeps verbose_json timestamps; multi-window parallel stream strips them
        want_timed = case == "stream-verbose" and audio == "short"
        assert all(s["mk"] == ({"timestamps": "segment"} if want_timed else {}) for s in submits)
        expected_text = timed_text if want_timed else untimed_text
        assert body[-1] == "[DONE]"
        assert body[-2] == {
            "type": "transcript.text.done",
            "text": expected_text,
            "usage": {"type": "duration", "seconds": math.ceil(total_seconds)},
        }
        deltas = body[:-2]
        assert deltas and all(e["type"] == "transcript.text.delta" for e in deltas)
        assert " ".join("".join(e["delta"] for e in deltas).split()) == expected_text


@pytest.mark.parametrize("fields", [
    [("response_format", "verbose_json")],
    [("response_format", "json")],
    [("stream", "true"), ("response_format", "verbose_json")],
], ids=["verbose", "json", "stream"])
def test_a_parallel_window_that_stops_inside_a_segment_decodes_its_tail(stacks, fields):
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("long.wav", LONG), _whisper(stop_inside=True),
    )
    assert status == 200, body
    if fields == [("response_format", "verbose_json")]:
        assert ctype.startswith("application/json")
        # 3 main parallel windows + 3 re-decoded unfinished tails
        assert len(submits) == 6
        segs = body["segments"]
        assert len(segs) == 12
        assert [seg["start"] for seg in segs] == sorted(seg["start"] for seg in segs)
        assert all(seg["start"] < seg["end"] for seg in segs)
        assert 68.5 < segs[-1]["end"] <= 70.05
        assert body["text"].count("cut off") == 3
    elif fields == [("response_format", "json")]:
        assert ctype.startswith("application/json")
        assert len(submits) == 3
        assert body["text"].count("the window of") == 3
    else:
        assert ctype.startswith("text/event-stream")
        assert len(submits) == 3
        assert all(s["streaming"] for s in submits)
        assert body[-1] == "[DONE]"
        assert body[-2]["type"] == "transcript.text.done"
        assert body[-2]["text"].count("the window of") == 3


@pytest.mark.parametrize("fields", [
    [("long_form", "sequential"), ("response_format", "verbose_json")],
    [("long_form", "sequential"), ("response_format", "srt")],
    [("long_form", "sequential")],
    [("long_form", "sequential"), ("temperature", "0.3")],
    [("long_form", "sequential"), ("stream", "true")],
    [("long_form", "sequential"), ("window_seconds", "12")],
], ids=["verbose", "srt", "json", "pinned-temperature", "stream", "window-seconds"])
@pytest.mark.parametrize("stop_inside", [False, True], ids=["closed", "stops-inside"])
def test_sequential_long_form_runs(stacks, fields, stop_inside):
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("long.wav", LONG),
        _whisper(stop_inside=stop_inside, loop_when_prompted=True),
    )
    assert status == 200, body
    assert all(not s["streaming"] for s in submits)
    assert all("long_form" not in s["mk"] and "window_seconds" not in s["mk"] for s in submits)
    assert all(s["mk"].get("timestamps") == "segment" for s in submits)
    # every window after the first carries the language settled by window 0
    assert all(s["mk"].get("language") == "en" for s in submits[1:])

    field_map = dict(fields)
    if field_map.get("temperature") == "0.3":
        assert all(s["mk"].get("temperature") == 0.3 for s in submits)
        assert all("initial_prompt" in s["mk"] for s in submits[1:])
        assert len(submits) >= (4 if stop_inside else 3)
    else:
        # window 1+ loops under initial_prompt and retries without it
        assert any("initial_prompt" in s["mk"] for s in submits[1:])
        assert any("initial_prompt" not in s["mk"] for s in submits[1:])

    if field_map.get("window_seconds") == "12":
        assert all(s["seconds"] <= 12.01 for s in submits)
        assert len(submits) >= 6

    if field_map.get("stream") == "true":
        assert ctype.startswith("text/event-stream")
        assert body[-1] == "[DONE]"
        assert body[-2]["type"] == "transcript.text.done"
        assert "".join(e["delta"] for e in body[:-2]) == body[-2]["text"]
    elif field_map.get("response_format") == "srt":
        assert ctype.startswith("text/plain")
        assert body.startswith("1\n00:00:00,000 --> ")
        assert "first part 0" in body
    elif field_map.get("response_format") == "verbose_json":
        assert ctype.startswith("application/json")
        assert body["language"] == "en"
        assert body["duration"] == pytest.approx(70.0, abs=0.05)
        assert [seg["start"] for seg in body["segments"]] == sorted(seg["start"] for seg in body["segments"])
    else:
        assert ctype.startswith("application/json")
        assert body["text"]


@pytest.mark.parametrize("fields", [
    [("long_form", "sequential"), ("response_format", "verbose_json")],
    [("long_form", "sequential"), ("stream", "true")],
], ids=["verbose", "stream"])
def test_a_looping_window_warms_up_and_stops_conditioning(stacks, fields):
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("long.wav", LONG),
        _whisper(loop_when_prompted=True, loop_below=0.6),
    )
    assert status == 200, body
    temps = [s["mk"].get("temperature", 0.0) for s in submits]
    assert max(temps) >= 0.6, "the ladder never climbed"
    # window 0 climbs 0.0 -> 0.2 -> 0.4 -> 0.6
    assert temps[:4] == [0.0, 0.2, 0.4, 0.6]
    # after a window needed temperature > 0.5, the next window is not conditioned on prior text
    assert "initial_prompt" not in submits[4]["mk"]
    if dict(fields).get("stream") == "true":
        assert ctype.startswith("text/event-stream")
        assert body[-1] == "[DONE]"
        assert body[-2]["type"] == "transcript.text.done"
        assert "".join(e["delta"] for e in body[:-2]) == body[-2]["text"]
    else:
        assert ctype.startswith("application/json")
        assert body["segments"][0]["temperature"] == 0.6


@pytest.mark.parametrize("request_kwargs", [{"language", "temperature", "seed"}, None], ids=["declared", "undeclared"])
def test_the_drivers_add_conditioning_and_timestamps_only_for_a_model_that_reads_them(stacks, request_kwargs):
    fields = [("long_form", "sequential"), ("response_format", "verbose_json")]
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("long.wav", LONG),
        _whisper(stop_inside=True, loop_when_prompted=True), request_kwargs=request_kwargs,
    )
    assert status == 200, body
    assert ctype.startswith("application/json")
    if request_kwargs is not None:
        # model does not declare initial_prompt or timestamps: no conditioning, no seeking back
        assert all("initial_prompt" not in s["mk"] for s in submits)
        assert len(submits) == 3
        assert "cut off" in body["text"]
    else:
        # undeclared model may read both: conditions on prior text and seeks back on open segments
        assert any("initial_prompt" in s["mk"] for s in submits)
        assert len(submits) > 3


@pytest.mark.parametrize("cap", [2, 64])
@pytest.mark.parametrize("stream", ["false", "true"])
def test_windows_in_flight_follow_the_share(stacks, cap, stream):
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", [("stream", stream)], ("long.wav", LONG),
        _whisper(stop_inside=True), cap=cap,
    )
    assert status == 200, body
    assert len(submits) == 3
    assert all(s["streaming"] is (stream == "true") for s in submits)
    assert sum(s["seconds"] for s in submits) == pytest.approx(70.0, abs=0.05)
    assert submits[0]["seconds"] > 25.0 and submits[1]["seconds"] > 25.0 and submits[2]["seconds"] < 20.0
    expected_text = " ".join(f"the window of {s['seconds']:.2f} s, café" for s in submits)
    if stream == "true":
        assert ctype.startswith("text/event-stream")
        assert body[-1] == "[DONE]"
        assert body[-2]["type"] == "transcript.text.done"
        assert body[-2]["text"] == expected_text
        deltas = body[:-2]
        assert deltas and all(e["type"] == "transcript.text.delta" for e in deltas)
        assert " ".join("".join(e["delta"] for e in deltas).split()) == expected_text
    else:
        assert ctype.startswith("application/json")
        assert body == {"text": expected_text}


def _failing(at: int, status: int = 503):
    def script(record, i):
        if i == at:
            return [_Chunk("text", b" partial"), _Chunk("error", b"the engine gave up", {"status": status})]
        return _whisper()(record, i)
    return script


@pytest.mark.parametrize("stream", ["false", "true"])
@pytest.mark.parametrize("at", [0, 1])
def test_a_failed_window_fails_the_upload(stacks, stream, at):
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", [("stream", stream)], ("long.wav", LONG), _failing(at),
    )
    if stream == "false":
        assert status == 503
        assert ctype.startswith("application/json")
        assert body == {"error": {"message": "the engine gave up", "type": "server_error", "code": 503}}
    else:
        assert status == 200
        assert ctype.startswith("text/event-stream")
        assert body[-1] == "[DONE]"
        assert body[-2] == {
            "type": "error",
            "error": {"message": "the engine gave up", "type": "server_error", "code": 503},
        }
        assert not any(isinstance(e, dict) and e.get("type") == "transcript.text.done" for e in body)
        prefix = body[:-2]
        assert all(isinstance(e, dict) and e["type"] == "transcript.text.delta" for e in prefix)
        if at == 0:
            # window 0 emits only its single partial chunk before the error; no later window deltas leak
            assert prefix == [{"type": "transcript.text.delta", "delta": " partial"}]
        else:
            deltas = "".join(e["delta"] for e in prefix)
            assert deltas == f" the window of {submits[0]['seconds']:.2f} s, café  partial"


# case -> (fields, expected_message_substrings)
REFUSALS = {
    "bad-format": ([("response_format", "xml")], ["response_format must be one of", "'xml'"]),
    "bad-long-form": ([("long_form", "batch")], ["long_form must be one of", "'batch'"]),
    "long-form-not-a-string": ([("long_form", "[1]")], ["long_form must be one of", "[1]"]),
    "window-too-short": ([("window_seconds", "2")], ["window_seconds must be between 5 and 30 for this model"]),
    "window-not-a-number": ([("window_seconds", "soon")], ["window_seconds must be between 5 and 30 for this model"]),
    "temperature-not-a-number": (
        [("temperature", "hot")], ["1 validation error for TranscriptionRequest", "temperature"],
    ),
    "pydantic-several": (
        [("prompt", "1.5"), ("seed", "x"), ("stream", "maybe")],
        ["2 validation errors for TranscriptionRequest", "stream", "seed"],
    ),
    "granularities-not-a-list": (
        [("timestamp_granularities", "word")],
        ["1 validation error for TranscriptionRequest", "timestamp_granularities"],
    ),
    "seed-fractional": ([("seed", "5.5")], ["1 validation error for TranscriptionRequest", "seed"]),
    "seed-past-int64": ([("seed", str(2**70))], ["seed must fit in a signed 64-bit integer"]),
    "top-k-past-int64": ([("top_k", str(2**64))], ["top_k must fit in a signed 64-bit integer"]),
    "bad-knob": ([("top_p", "2")], ["top_p"]),
    "bad-knob-order": ([("top_k", "1.5"), ("temperature", "-1")], ["top_k"]),
    "response-format-null": ([("response_format", "null")], ["response_format must be one of", "'null'"]),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_refused_request_returns_400(stacks, case):
    fields, needles = REFUSALS[case]
    (status, ctype, body), submits = _transcribe(stacks, "whisper_large", fields)
    assert status == 400, (case, body)
    assert ctype.startswith("application/json")
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == 400
    for needle in needles:
        assert needle in body["error"]["message"], (case, body["error"]["message"])
    assert submits == []


# every knob normalize_generation_kwargs checks (the sampler's rules and its own):
# Rust's copy of the tables must refuse each before a stream commits to a 200
KNOBS = [*generation_kwargs._REAL_RULES, *generation_kwargs._INT_RULES, *generation_kwargs._BOOL_KNOBS]


@pytest.mark.parametrize("value", ["nope", "-1000000000"])
@pytest.mark.parametrize("knob", KNOBS)
def test_every_generation_knob_is_validated(stacks, knob, value):
    fields = [(knob, value), ("stream", "true")]
    (status, ctype, body), submits = _transcribe(stacks, "whisper_large", fields)
    if (knob, value) == ("guidance_scale", "-1000000000"):
        assert status == 200, body
        assert ctype.startswith("text/event-stream")
        assert len(submits) == 1
        assert submits[0]["mk"]["guidance_scale"] == -1000000000.0
        return
    assert status == 400, (knob, value, body)
    assert ctype.startswith("application/json")
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == 400
    assert knob in body["error"]["message"], body["error"]["message"]
    assert submits == []


@pytest.mark.parametrize("file,message", [
    (None, "audio/transcriptions requires a 'file' upload"),
    (("speech.wav", b""), "audio/transcriptions received an empty 'file'"),
], ids=["no-file", "empty-file"])
def test_a_missing_or_empty_upload_is_refused(stacks, file, message):
    (status, ctype, body), submits = _transcribe(stacks, "whisper_large", [("model", "whisper_large")], file)
    assert status == 400
    assert ctype.startswith("application/json")
    assert body == {"error": {"message": message, "type": "invalid_request_error", "code": 400}}
    assert submits == []


def test_an_upload_no_decoder_reads_goes_whole_to_the_model(stacks):
    fields = [("response_format", "verbose_json")]
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("speech.webm", b"not audio at all"), _hello,
    )
    assert status == 200, body
    assert ctype.startswith("application/json")
    assert len(submits) == 1
    assert submits[0]["seconds"] is None
    assert submits[0]["mk"] == {"timestamps": "segment"}
    assert body["text"] == "hello"
    assert body["duration"] is None
    assert body["segments"] == []
    assert body["usage"] == {"type": "duration", "seconds": 0}


def _as(subtype: str, seconds: float, channels: int = 1, fmt: str = "WAV") -> bytes:
    """A tone of ``seconds`` as a ``fmt`` file of ``subtype``."""
    x = np.asarray(sf.read(io.BytesIO(_wav(seconds, channels=channels)))[0])
    buf = io.BytesIO()
    sf.write(buf, x, 16_000, format=fmt, subtype=subtype)
    return buf.getvalue()


def _with_header(wav: bytes, riff: int | None = None, data: int | None = None, block: int | None = None) -> bytes:
    """``wav`` (a canonical 44-byte header) with its RIFF size, data size or block align overwritten."""
    out = bytearray(wav)
    for at, value, width in ((4, riff, 4), (40, data, 4), (32, block, 2)):
        if value is not None:
            out[at:at + width] = value.to_bytes(width, "little")
    return bytes(out)


WAV_HEADERS = {
    "pcm16-short": _wav(6.0),
    "pcm16-over-a-window": _wav(40.0),
    "pcm8": _as("PCM_U8", 6.0),
    "pcm24": _as("PCM_24", 6.0),
    "pcm32": _as("PCM_32", 6.0),
    "float": _as("FLOAT", 6.0),
    "double": _as("DOUBLE", 6.0),
    "extensible": _as("PCM_16", 6.0, channels=3, fmt="WAVEX"),
    # what libsndfile reads differently from the header, or refuses
    "unclosed": _with_header(_wav(40.0), riff=8, data=0),
    "padded-frames": _with_header(_wav(6.0), block=4),
    "streamed-size": _with_header(_wav(6.0), data=0xFFFF_FFFF),
}
# the uploads the Rust side plans from the header, without the planner
LOCAL = {"pcm16-short", "pcm8", "pcm24", "pcm32", "float", "double", "extensible"}


@pytest.mark.parametrize("header", list(WAV_HEADERS))
def test_a_wav_upload_is_planned_and_answered(stacks, monkeypatch, header):
    plans = []
    windows = RustFrontendBridge._windows

    def counted(self, msg):
        if msg.get("op") == "plan":
            plans.append(msg)
        return windows(self, msg)

    monkeypatch.setattr(RustFrontendBridge, "_windows", counted)
    wav_bytes = WAV_HEADERS[header]
    with tempfile.TemporaryDirectory() as d:
        wav_path = Path(d) / "speech.wav"
        wav_path.write_bytes(wav_bytes)
        planner = WindowPlanner(str(wav_path), 30.0, Path(d))
        if planner.decodes:
            planner.prepare()
        want_windows = planner.fixed()
        want_duration = planner.duration
        planner.cleanup()

    fields = [("response_format", "verbose_json")]
    (status, ctype, body), submits = _transcribe(
        stacks, "whisper_large", fields, ("speech.wav", wav_bytes), _whisper(),
    )
    assert status == 200, body
    assert ctype.startswith("application/json")
    assert (not plans) == (header in LOCAL)
    assert len(submits) == len(want_windows)
    for sub, want_w in zip(submits, want_windows, strict=True):
        assert sub["seconds"] == pytest.approx(want_w.duration, abs=0.05)
    segs = body["segments"]
    assert len(segs) == 2 * len(want_windows)
    assert [seg["start"] for seg in segs] == sorted(seg["start"] for seg in segs)
    assert all(seg["start"] < seg["end"] for seg in segs)
    assert segs[0]["start"] == pytest.approx(0.0, abs=1e-4)
    assert segs[-1]["end"] == pytest.approx(
        want_windows[-1].offset + round(want_windows[-1].duration * 0.8, 2), abs=0.05,
    )
    assert body["language"] == "en"
    if want_duration is None:
        assert body["duration"] is None
    else:
        assert body["duration"] == pytest.approx(want_duration, abs=1e-4)


def test_an_upload_past_the_cap_is_a_413(stacks):
    over = _wav(31 * 60, rate=8000)
    (status, ctype, body), submits = _transcribe(stacks, "whisper_large", [], ("long.wav", over))
    assert status == 413
    assert ctype.startswith("application/json")
    assert body == {
        "error": {
            "message": f"audio is {31 * 60} s; the limit is {MAX_DURATION_SECONDS} s",
            "type": "invalid_request_error",
            "code": 413,
        },
    }
    assert submits == []


def test_a_model_without_the_route_is_a_404(stacks):
    (status, ctype, body), submits = _transcribe(stacks, "kokoro", [])
    assert status == 404
    assert ctype.startswith("application/json")
    assert body == {
        "error": {
            "message": "Model 'kokoro' does not support this endpoint",
            "type": "invalid_request_error",
            "code": 404,
        },
    }
    assert submits == []


class _HoldingASRStub(_ASRStub):
    """Each window sends its script's chunks, then holds until it is aborted."""

    async def iter_result_chunks(self, request_id):
        for c in self._chunks.get(request_id, []):
            yield c
        while request_id not in self.released:
            await asyncio.sleep(0.005)


@pytest.mark.parametrize("audio", ["one-window", "windows"])
@pytest.mark.parametrize("when", ["before", "mid"])
def test_a_stream_whose_client_leaves_releases_its_windows_and_upload(audio, when):
    """Every window still on the engine is aborted, and the upload, its windows
    and the bridge's planner for them are gone."""
    stub = _HoldingASRStub("whisper_large", Path(tempfile.mkdtemp(prefix="mstar_asr_up_")))
    stub.script = _hello if when == "mid" else (lambda record, i: [])
    file = ("speech.wav", SHORT if audio == "one-window" else LONG)
    body, ctype = _multipart([("stream", "true")], file)
    with _rust("whisper_large", stub) as (port, bridge):
        if when == "mid":
            _leave(port, "/v1/audio/transcriptions", body, ctype, read=b"hello")
        else:
            _leave(port, "/v1/audio/transcriptions", body, ctype, once=lambda: stub.submits)
        _until(lambda: sorted(stub.released) == sorted(stub._chunks), what="every window's abort")
        _until(lambda: not bridge._keys and not bridge._planners, what="the bridge to forget the upload")
        assert _empty(stub.upload_dir), "the upload or its windows were left"
    assert len(stub.submits) == (1 if audio == "one-window" else 3)


# ── the other ASR adapters ───────────────────────────────────────────────────

def _qwen3_asr(record, i):
    mk = record["mk"]
    if mk.get("language"):
        return _pieces(" hello " + "again " * 30 + "world " * 3)
    head = "language None" if i % 2 else "language German"
    return _pieces(f"{head}<asr_text>guten Tag {i} " + "ja" * 25)


def _plain(record, i):
    return _pieces(f" heard {record['seconds']} s")


def _check_plain_stream(status, ctype, body, submits, want_windows, expected_mk=None, lstripped=True):
    assert status == 200, body
    assert ctype.startswith("text/event-stream")
    assert len(submits) == want_windows
    assert all(s["streaming"] for s in submits)
    if expected_mk is not None:
        assert all(s["mk"] == expected_mk for s in submits)
    expected_text = " ".join(f"heard {s['seconds']} s" for s in submits)
    assert body[-1] == "[DONE]"
    assert body[-2]["type"] == "transcript.text.done"
    assert body[-2]["text"] == expected_text
    deltas = body[:-2]
    assert deltas and all(e["type"] == "transcript.text.delta" for e in deltas)
    joined = "".join(e["delta"] for e in deltas)
    if lstripped:
        assert not deltas[0]["delta"].startswith(" ")
        assert joined == expected_text
    else:
        assert joined == " ".join(f" heard {s['seconds']} s" for s in submits)
        assert " ".join(joined.split()) == body[-2]["text"]


def _check_400(status, ctype, body, submits, needle):
    assert status == 400, body
    assert ctype.startswith("application/json")
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == 400
    assert needle in body["error"]["message"], body["error"]["message"]
    assert submits == []


OTHERS = {
    "qwen3_asr": [
        [("response_format", "verbose_json")],
        [("language", "en")],
        [("stream", "true")],
        [("window_seconds", "1200"), ("response_format", "verbose_json")],
        [("prompt", "<|audio_pad|>")],
    ],
    "canary": [
        [("language", "de-DE")],
        [("task", "translate"), ("language", "fr")],
        [("target_language", "de"), ("language", "fr")],
        [("language", "xx")],
        [("punctuation", '"yes"')],
        [("task", "summarize")],
        [("timestamp_granularities[]", "word")],
        [("target_language", "5")],
        # an untimed stream: its text is lstripped (_plain's leading space)
        [("stream", "true")],
    ],
    "canary_qwen": [[("language", "en_US")], [("language", "de")], [("task", "translate")], [("stream", "true")]],
    "parakeet": [[("language", "auto")], [("language", "xx")], [("language", "")], [("prompt", "dropped")],
                 [("stream", "true")]],
    "nemotron_asr": [[("language", "xx")], [("task", "transcribe")], [("task", "translate")], [("stream", "true")]],
    "higgs_audio": [[("prompt", "Transcribe, please.")], [("response_format", "srt")]],
    "omnilingual_asr_ctc_300m": [
        [("response_format", "verbose_json")],
        [("window_seconds", "6"), ("response_format", "vtt")],
        [("stream", "true")],
    ],
}


@pytest.mark.parametrize("model,idx,fields", [(m, i, f) for m, cases in OTHERS.items() for i, f in enumerate(cases)],
                         ids=[f"{m}-{i}" for m, cases in OTHERS.items() for i in range(len(cases))])
def test_every_asr_adapter_answers_as_expected(stacks, model, idx, fields):
    script = _qwen3_asr if model == "qwen3_asr" else _plain
    audio = BALANCED if model.startswith("omnilingual") else LONG
    (status, ctype, body), submits = _transcribe(stacks, model, fields, ("speech.wav", audio), script)

    plain_text = " ".join(f"heard {s['seconds']} s" for s in submits)
    if model == "qwen3_asr":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 3 and all(s["mk"] == {} for s in submits)
            assert body["language"] == "de"
            assert body["text"] == "guten Tag 0 ja guten Tag 1 ja guten Tag 2 ja"
            assert len(body["segments"]) == 3
        elif idx == 1:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 3 and all(s["mk"] == {"language": "en"} for s in submits)
            assert body == {"text": " ".join(["hello again world world world"] * 3)}
        elif idx == 2:
            assert status == 200 and ctype.startswith("text/event-stream")
            assert len(submits) == 3 and all(s["streaming"] for s in submits)
            assert body[-1] == "[DONE]"
            assert body[-2]["type"] == "transcript.text.done"
            assert body[-2]["text"] == "guten Tag 0 ja guten Tag 1 ja guten Tag 2 ja"
            deltas = "".join(e["delta"] for e in body[:-2])
            # _pieces splits into 5-byte chunks so "langu" leaks before Qwen3Asr.stream_text sees "language"
            assert deltas == "langu langu langu"
            assert "<asr_text>" not in deltas and "language German" not in deltas
        elif idx == 3:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 1 and "window_seconds" not in submits[0]["mk"]
            assert body["language"] == "de"
            assert body["text"] == "guten Tag 0 ja"
            assert len(body["segments"]) == 1
            assert body["duration"] == pytest.approx(70.0, abs=0.05)
        else:
            _check_400(status, ctype, body, submits, "the prompt must not contain <|audio_pad|>")
    elif model == "canary":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 2
            assert all(s["mk"] == {"language": "de", "target_language": "de"} for s in submits)
            assert body == {"text": plain_text}
        elif idx == 1:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 2
            assert all(s["mk"] == {"language": "fr", "target_language": "en"} for s in submits)
            assert body == {"text": plain_text}
        elif idx == 2:
            _check_400(status, ctype, body, submits, "Canary translates to or from English only; got 'fr' -> 'de'")
        elif idx == 3:
            _check_400(status, ctype, body, submits, "Canary does not support language 'xx'")
        elif idx == 4:
            _check_400(status, ctype, body, submits, "punctuation must be true or false; got 'yes'")
        elif idx == 5:
            _check_400(status, ctype, body, submits, "task must be 'transcribe' or 'translate'; got 'summarize'")
        elif idx == 6:
            _check_400(status, ctype, body, submits,
                       "Canary does not produce timestamps; leave timestamp_granularities unset")
        elif idx == 7:
            _check_400(status, ctype, body, submits, "a language is a code such as 'en'; got 5")
        else:
            _check_plain_stream(status, ctype, body, submits, 2, {"language": "en", "target_language": "en"})
    elif model == "canary_qwen":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 2 and all(s["mk"] == {"language": "en_US"} for s in submits)
            assert body == {"text": plain_text}
        elif idx == 1:
            _check_400(status, ctype, body, submits, "Canary-Qwen transcribes English only")
        elif idx == 2:
            _check_400(status, ctype, body, submits,
                       "Canary-Qwen only transcribes; task must be 'transcribe'; got 'translate'")
        else:
            _check_plain_stream(status, ctype, body, submits, 2, {})
    elif model == "parakeet":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 1 and submits[0]["mk"] == {"language": "auto"}
            assert body == {"text": plain_text}
        elif idx == 1:
            _check_400(status, ctype, body, submits, "unsupported language 'xx'; Parakeet detects one of:")
        elif idx in (2, 3):
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 1 and submits[0]["mk"] == {}
            assert body == {"text": plain_text}
        else:
            _check_plain_stream(status, ctype, body, submits, 1, {})
    elif model == "nemotron_asr":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 1 and submits[0]["mk"] == {"language": "xx"}
            assert body == {"text": plain_text}
        elif idx == 1:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 1 and submits[0]["mk"] == {}
            assert body == {"text": plain_text}
        elif idx == 2:
            _check_400(status, ctype, body, submits,
                       "this model only transcribes; task must be 'transcribe'; got 'translate'")
        else:
            _check_plain_stream(status, ctype, body, submits, 1, {})
    elif model == "higgs_audio":
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 3
            assert all(s["text"] == "Transcribe, please." and "initial_prompt" not in s["mk"] for s in submits)
            assert body == {"text": plain_text}
        else:
            assert status == 200 and ctype.startswith("text/plain")
            assert len(submits) == 3 and all(s["mk"] == {"timestamps": "segment"} for s in submits)
            assert body.count(" --> ") == 3 and "heard" in body
    else:  # omnilingual_asr_ctc_300m
        assert all(s["in"] == ["audio"] for s in submits)
        if idx == 0:
            assert status == 200 and ctype.startswith("application/json")
            assert len(submits) == 2
            assert body["text"] == plain_text
            segs = body["segments"]
            assert len(segs) == 2
            assert [seg["text"] for seg in segs] == [f"heard {s['seconds']} s" for s in submits]
            assert segs[0]["start"] == pytest.approx(0.0, abs=1e-4)
            assert segs[0]["end"] == pytest.approx(submits[0]["seconds"], abs=0.05)
            assert segs[1]["start"] == pytest.approx(submits[0]["seconds"], abs=0.05)
            assert segs[1]["end"] == pytest.approx(25.0, abs=0.05)
            assert body["duration"] == pytest.approx(25.0, abs=0.05)
        elif idx == 1:
            assert status == 200 and ctype.startswith("text/plain")
            assert len(submits) >= 5
            assert all(s["seconds"] <= 6.01 for s in submits)
            assert sum(s["seconds"] for s in submits) == pytest.approx(25.0, abs=0.05)
            assert body.startswith("WEBVTT\n\n")
            assert body.count(" --> ") == len(submits)
        else:
            _check_plain_stream(status, ctype, body, submits, 2, lstripped=False)


def test_the_launcher_hands_each_asr_adapter_its_tables():
    stub = _ASRStub("parakeet", Path(tempfile.gettempdir()))
    assert transcription_facts(stub, ADAPTER_REGISTRY["parakeet"])["detects_language"] is True
    assert "detects_language" not in transcription_facts(stub, ADAPTER_REGISTRY["nemotron_asr"])
    assert ["en", "English"] in transcription_facts(stub, ADAPTER_REGISTRY["qwen3_asr"])["language_codes"]
    assert "en" in transcription_facts(stub, ADAPTER_REGISTRY["canary"])["languages"]
    assert transcription_facts(stub, ADAPTER_REGISTRY["kokoro"]) is None
