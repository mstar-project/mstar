"""``/v1/audio/transcriptions`` on ``mstar-server`` keeps characters whose UTF-8
bytes a byte-level BPE split across tokens (Whisper's CJK and emoji), in every
response path.

Self-contained so it runs without ``soundfile``/``torchcodec``: WAV duration
and decoding for the long-form window planner come from the stdlib here.
"""

import asyncio
import io
import json
import urllib.request
import wave
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")
np = pytest.importorskip("numpy")

from test_rust_frontend import BINARY, _Chunk, _model_stack

from mstar.api_server import media_io
from mstar.api_server.openai import audio_windows
from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.api_server.rust_frontend import TRANSCRIPTION_ENV, transcription_facts

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

# a leading space, five 3-byte CJK characters and a 4-byte emoji
TEXT = " 真正的存在😀"


class _StubAPI:
    def __init__(self):
        self.model_name = "whisper_large"
        self.model = None
        self.metrics = None
        self.upload_dir = Path(".")
        self.submits: list = []
        self.queued_chunks: list = []
        self._chunks: dict = {}

    def reset(self, queued_chunks):
        self.submits = []
        self.queued_chunks = list(queued_chunks)
        self._chunks = {}

    def submit_request(self, **kw):
        self.submits.append(kw)
        self._chunks[kw["request_id"]] = self.queued_chunks.pop(0)
        return kw["request_id"]

    async def iter_result_chunks(self, request_id):
        for c in self._chunks.get(request_id, []):
            await asyncio.sleep(0)
            yield c

    def submission_key(self, request_id):
        return request_id

    def relay_chunks_to(self, key, sink, tag):
        pass

    def abort_submission(self, key):
        pass

    def abort_request(self, request_id):
        pass


def _wav_seconds(path: str) -> float | None:
    try:
        with wave.open(path) as wf:
            return wf.getnframes() / wf.getframerate()
    except (wave.Error, EOFError):
        return None


def _read_wav(path: str, sample_rate: int = 16_000, max_seconds: float | None = None):
    with wave.open(path) as wf:
        assert wf.getframerate() == sample_rate
        return np.frombuffer(wf.readframes(wf.getnframes()), "<i2").astype(np.float32) / 32768


@pytest.fixture(scope="module")
def rust_stack():
    stub = _StubAPI()
    facts = transcription_facts(stub, ADAPTER_REGISTRY["whisper_large"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(audio_windows, "audio_duration_seconds", _wav_seconds)
        mp.setattr(media_io, "decode_audio", _read_wav)
        with _model_stack("whisper_large", stub, env={TRANSCRIPTION_ENV: json.dumps(facts)}) as (port, upload_dir):
            stub.upload_dir = Path(upload_dir)
            yield port, stub


def _text(*parts):
    return [_Chunk("text", p.encode("utf-8")) for p in parts]


def _split(text: str, size: int = 2):
    """``text`` as chunks of ``size`` bytes, which cuts every multi-byte
    character of :data:`TEXT` across two chunks."""
    data = text.encode("utf-8")
    return [_Chunk("text", data[i:i + size]) for i in range(0, len(data), size)]


def _wav_bytes(seconds: float, sample_rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x01" * int(seconds * sample_rate))
    return buf.getvalue()


def _multipart(fields: dict[str, str], seconds: float) -> tuple[bytes, str]:
    boundary = "----mstarutf8"
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    )
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + _wav_bytes(seconds) + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def _post(port: int, data: dict[str, str], seconds: float = 5.0) -> dict:
    body, ctype = _multipart({"model": "whisper_large", **data}, seconds)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": ctype},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        return json.loads(r.read())


def _stream_events(port: int, data: dict[str, str], seconds: float = 5.0) -> list[dict]:
    body, ctype = _multipart({"model": "whisper_large", "stream": "true", **data}, seconds)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": ctype},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        lines = [ln for ln in r.read().decode("utf-8").splitlines() if ln.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    return [json.loads(ln[len("data: "):]) for ln in lines[:-1]]


def _deltas(events: list[dict]) -> list[str]:
    return [e["delta"] for e in events if e["type"] == "transcript.text.delta"]


def test_json_keeps_characters_split_across_chunks(rust_stack):
    port, stub = rust_stack
    stub.reset([_text("<|zh|>") + _split(TEXT)])
    assert _post(port, {}) == {"text": TEXT.strip()}


def test_verbose_json_segments_keep_characters_split_across_chunks(rust_stack):
    port, stub = rust_stack
    stub.reset([_text("<|zh|>", "<|0.00|>") + _split(TEXT) + _text("<|1.50|>")])
    body = _post(port, {"response_format": "verbose_json"})
    assert body["language"] == "zh" and body["text"] == TEXT.strip()
    assert [(s["start"], s["end"], s["text"]) for s in body["segments"]] == [(0.0, 1.5, TEXT.strip())]


def test_stream_deltas_carry_only_whole_characters(rust_stack):
    port, stub = rust_stack
    stub.reset([_text("<|zh|>") + _split(TEXT)])
    events = _stream_events(port, {})
    deltas = _deltas(events)
    assert all("\ufffd" not in d for d in deltas), deltas
    assert "".join(deltas) == TEXT
    assert events[-1]["type"] == "transcript.text.done" and events[-1]["text"] == TEXT.strip()


def test_sequential_long_form_keeps_split_characters_per_window(rust_stack):
    port, stub = rust_stack
    stub.reset([
        _text("<|zh|>", "<|0.00|>") + _split(" 真正的") + _text("<|29.50|>"),
        _text("<|0.00|>") + _split(" 存在😀") + _text("<|15.00|>"),
    ])
    body = _post(port, {"response_format": "verbose_json", "long_form": "sequential"}, seconds=45)
    assert body["text"] == "真正的 存在😀"
    assert [s["text"] for s in body["segments"]] == ["真正的", "存在😀"]
    assert len(stub.submits) == 2
    assert stub.submits[1]["model_kwargs"]["initial_prompt"] == "真正的"


def test_streaming_parallel_windows_keep_split_characters(rust_stack):
    port, stub = rust_stack
    stub.reset([_text("<|zh|>") + _split(" 真正的"), _split(" 存在😀")])
    events = _stream_events(port, {"long_form": "parallel"}, seconds=45)
    assert "".join(_deltas(events)) == " 真正的" + " " + " 存在😀"
    assert events[-1]["text"] == "真正的 存在😀"


def test_a_truncated_character_does_not_continue_into_the_next_window(rust_stack):
    # window 1 stops mid-character; window 2 opening on a stray continuation
    # byte is its own request and must not complete it
    cut = " 真".encode("utf-8")
    windows = [
        [_Chunk("text", cut[:2]), _Chunk("text", cut[2:3])],
        [_Chunk("text", cut[3:]), _Chunk("text", " 正".encode("utf-8"))],
    ]
    port, stub = rust_stack
    stub.reset(windows)
    assert _post(port, {"long_form": "parallel"}, seconds=45) == {"text": "\ufffd \ufffd 正"}
    stub.reset(windows)
    events = _stream_events(port, {"long_form": "parallel"}, seconds=45)
    assert "".join(_deltas(events)) == " \ufffd \ufffd 正"
    assert events[-1]["text"] == "\ufffd \ufffd 正"
