"""``/v1/realtime`` transcription on mstar-server.

Each session sends client events to mstar-server, served by one scripted ASR
(it continues from the assistant prefix as Qwen3-ASR does), and checks the
server events and every step the engine got: its kwargs and the audio it heard.
Turn detection runs the real Silero VAD through ONNX Runtime.
"""

import base64
import contextlib
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")
pytest.importorskip("websockets")
np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")

import websockets.exceptions
import websockets.sync.client
from test_rust_frontend import BINARY, _Chunk, _free_port, _wait_healthy

from mstar.api_server import media_io
from mstar.api_server.openai import realtime_vad
from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.api_server.rust_frontend import (
    OPENAI_ADAPTER_ENV,
    REALTIME_ENV,
    TRANSCRIPTION_ENV,
    RustFrontendBridge,
    openai_adapter_class,
    realtime_facts,
    transcription_facts,
)

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")
needs_vad = pytest.mark.skipif(realtime_vad.silero_factory() is None, reason="Silero VAD is not installed")
HAS_SMART_TURN = realtime_vad.silero_factory() is not None and realtime_vad.smart_turn() is not None

CLIP = Path(__file__).parents[1] / "qwen3-omni" / "audio.wav"


def _speech_24k() -> np.ndarray:
    audio, rate = sf.read(CLIP, dtype="float32")
    assert rate == 24000
    return audio


def _speech_16k() -> np.ndarray:
    r = media_io.StreamResampler(24000, 16000)
    return np.concatenate([r.push(_speech_24k()), r.flush()])


def _pcm(audio: np.ndarray) -> str:
    pcm = np.clip(np.rint(audio.astype(np.float64) * 32768), -32768, 32767).astype("<i2").tobytes()
    return base64.b64encode(pcm).decode()


class _ByteTokenizer:
    """A byte-level BPE with no merges, so one token is one byte: a stable
    prefix holds back ``unfixed_tokens`` bytes and backs off inside a
    multi-byte character, the same on every machine and with nothing to
    download. It has what the realtime route and the bridge use of a fast HF
    tokenizer: ``encode``, ``decode``, and the ``backend_tokenizer`` the
    bridge saves for mstar-server."""

    is_fast = True

    def __init__(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers

        vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        self.backend_tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        self.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.backend_tokenizer.decoder = decoders.ByteLevel()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int]) -> str:
        return self.backend_tokenizer.decode(ids)


class _Model:
    def __init__(self):
        self.tokenizer = _ByteTokenizer()

    def request_kwargs(self):
        return None


class _ASR:
    """Scripted ASR engine: a step's text grows with the audio it heard and
    continues from its assistant prefix; language "xx" is a 400, as is a prompt
    "paths" (its error naming the upload and other paths), and a prompt "boom"
    a 500."""

    def __init__(self, upload_dir: Path):
        self.model_name = "qwen3_asr"
        # no ClientAudio stream: this model is transcribed, not conversed with
        self.client_audio = []
        self.model = _Model()
        self.upload_dir = upload_dir
        self.metrics = None
        self.fatal_error = None
        self.steps: list[dict] = []
        self._chunks: dict = {}

    def cleanup(self):
        pass

    def submit_request(self, *, text=None, file_paths=None, input_modalities, output_modalities, model_kwargs=None,
                       prompt_parts=None, streaming=True, request_id=None, model=None, **_):
        path = file_paths["audio"][0]
        data, rate = sf.read(path, dtype="int16")
        mk = dict(model_kwargs or {})
        self.steps.append({"mk": mk, "seconds": len(data) / rate, "pcm": data.copy()})
        if mk.get("language") == "xx":
            chunks = [_Chunk("error", b"unsupported language 'xx' (see /srv/models/qwen/config.json)", {"status": 400})]
        elif mk.get("initial_prompt") == "paths":
            error = (f"cannot read {self.upload_dir}/rt-abc-1.wav "
                     "(not under /models/, nor /tmp, nor '/srv/my models/a b.json')")
            chunks = [_Chunk("error", error.encode(), {"status": 400})]
        elif mk.get("initial_prompt") == "boom":
            chunks = [_Chunk("error", b"CUDA error: device-side assert", {"status": 500})]
        else:
            head = "" if mk.get("language") else "language English<asr_text>"
            full = head + " ".join(f"wörd{i}" for i in range(int(len(data) / rate * 2)))
            prefix = mk.get("assistant_prefix") or ""
            out = full[len(prefix):] if full.startswith(prefix) else full
            chunks = [_Chunk("text", out.encode()[i:i + 7]) for i in range(0, len(out.encode()), 7)]
        self._chunks[request_id] = chunks
        return request_id

    async def collect_results(self, request_id, raw_request=None):
        return self._chunks.pop(request_id, [])

    async def iter_result_chunks(self, request_id):
        for c in self._chunks.pop(request_id, []):
            yield c

    def release_request(self, request_id):
        pass

    def submission_key(self, request_id):
        return request_id

    def relay_chunks_to(self, key, sink, tag):
        pass

    def abort_submission(self, key):
        pass


@contextlib.contextmanager
def _rust(server: _ASR, **extra_env):
    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_rt_")
    adapter = ADAPTER_REGISTRY["qwen3_asr"]
    env = dict(os.environ, **{
        OPENAI_ADAPTER_ENV: openai_adapter_class("qwen3_asr"),
        TRANSCRIPTION_ENV: json.dumps(transcription_facts(server, adapter)),
        REALTIME_ENV: json.dumps(realtime_facts(server, adapter, bridge_dir)),
    }, **extra_env)
    proc = subprocess.Popen([BINARY, "qwen3_asr", str(port), bridge_dir, str(server.upload_dir)], env=env)
    bridge = RustFrontendBridge(server, bridge_dir)
    threading.Thread(target=bridge.run, daemon=True).start()
    try:
        assert _wait_healthy(port)
        yield port
    finally:
        bridge.stop()
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="module")
def stack():
    server = _ASR(Path(tempfile.mkdtemp(prefix="mstar_rt_up_")))
    with _rust(server) as port:
        yield server, port


END = {"type": "mstar.end"}


def _normalized(events: list[dict]) -> list[dict]:
    """Ids and timestamps aside: items numbered in order of appearance, error ids as X."""
    items: dict = {}
    out = []
    for e in events:
        e = {k: v for k, v in e.items() if k not in ("event_id", "created")}
        if e.get("type") == "error":
            message = re.sub(r"error id [0-9a-f]{12}", "error id X", e["error"]["message"])
            e = {**e, "error": {**e["error"], "message": message}}
        if "item_id" in e:
            e["item_id"] = items.setdefault(e["item_id"], len(items))
        if "session" in e:
            e["session"] = {**e["session"], "id": "S"}
        out.append(e)
    return out


def _is_end(e: dict) -> bool:
    return e.get("type") == "error" and e["error"]["message"] == "unknown event 'mstar.end'"


def _rust_session(port, frames):
    events = []
    with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription",
                                        compression=None, max_size=None) as ws:
        events.append(json.loads(ws.recv(timeout=30)))
        for f in [*frames, json.dumps(END)]:
            ws.send(f)
        while not _is_end(events[-1]):
            events.append(json.loads(ws.recv(timeout=60)))
    return events


def _run(stack, events):
    server, port = stack
    frames = [e if isinstance(e, (str, bytes)) else json.dumps(e) for e in events]
    server.steps = []
    out = _normalized(_rust_session(port, frames))
    return out, list(server.steps)


def _appends(audio: np.ndarray, rate: int, seconds: float = 0.3) -> list[dict]:
    n = int(rate * seconds)
    return [{"type": "input_audio_buffer.append", "audio": _pcm(audio[i:i + n])} for i in range(0, len(audio), n)]


def _session(**session) -> dict:
    return {"type": "transcription_session.update", "session": session}


def _errors(events: list[dict]) -> list[dict]:
    return [e["error"] for e in events[:-1] if e["type"] == "error"]


def test_client_committed_items_stream(stack):
    audio = _speech_16k()[: 16000 * 7]
    events = [*_appends(audio[: 16000 * 4], 16000), {"type": "input_audio_buffer.commit"},
              _session(mstar={"chunk_seconds": 1.0, "unfixed_tokens": 3, "unfixed_chunks": 0},
                       input_audio_transcription={"language": "en"}),
              *_appends(audio[16000 * 4:], 16000, 0.7), {"type": "input_audio_buffer.commit"}]
    out, steps = _run(stack, events)
    assert _errors(out) == []
    assert out[0]["type"] == "transcription_session.created"
    assert out[0]["session"]["input_audio_format"] == "pcm16"
    updated = [e for e in out if e["type"] == "transcription_session.updated"]
    assert len(updated) == 1
    assert updated[0]["session"]["mstar"]["chunk_seconds"] == 1.0
    assert updated[0]["session"]["mstar"]["unfixed_tokens"] == 3
    assert updated[0]["session"]["mstar"]["unfixed_chunks"] == 0
    assert updated[0]["session"]["input_audio_transcription"]["language"] == "en"
    completed = [e for e in out if e["type"] == "conversation.item.input_audio_transcription.completed"]
    want_transcripts = [
        (0, " ".join(f"wörd{i}" for i in range(8))),
        (1, " ".join(f"wörd{i}" for i in range(6))),
    ]
    assert [(e["item_id"], e["transcript"]) for e in completed] == want_transcripts
    for item_id, want_text in want_transcripts:
        deltas = "".join(
            e["delta"] for e in out
            if e["type"] == "conversation.item.input_audio_transcription.delta" and e["item_id"] == item_id
        )
        assert deltas == want_text
    assert [s["seconds"] for s in steps] == [2.0, 4.0, 1.0, 2.0, 3.0]
    assert all(s["mk"].get("language") == "en" for s in steps[2:])
    # the second item's steps continue from the stable prefix of the hypothesis so far
    assert any(step["mk"].get("assistant_prefix") for step in steps[2:])
    assert all("\ufffd" not in (step["mk"].get("assistant_prefix") or "") for step in steps)


def test_24khz_input_is_resampled(stack):
    audio = _speech_24k()[: 24000 * 5]
    events = [_session(input_audio_format={"type": "audio/pcm", "rate": 24000}), *_appends(audio, 24000, 0.11),
              {"type": "input_audio_buffer.commit"}, *_appends(audio[:24000], 24000, 0.4),
              {"type": "input_audio_buffer.clear"}]
    out, steps = _run(stack, events)
    assert _errors(out) == []
    assert out[1]["type"] == "transcription_session.updated"
    assert out[1]["session"]["input_audio_format"] == {"type": "audio/pcm", "rate": 24000}
    assert out[1]["session"]["mstar"]["sample_rate"] == 24000
    assert any(e["type"] == "input_audio_buffer.cleared" for e in out)
    completed = [e for e in out if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert len(completed) == 1 and completed[0]["transcript"] == " ".join(f"wörd{i}" for i in range(10))
    res = media_io.StreamResampler(24000, 16000)
    decoded = media_io.to_pcm16(audio).astype(np.float32) / 32768.0
    want_pcm = media_io.to_pcm16(np.concatenate([res.push(decoded), res.flush()]))
    assert steps[-1]["pcm"].shape == want_pcm.shape
    assert np.max(np.abs(steps[-1]["pcm"].astype(np.int32) - want_pcm.astype(np.int32))) <= 1


def _check_vad_turns(out: list[dict], steps: list[dict], *, expected_turns: int | None = None) -> None:
    started = [(i, e) for i, e in enumerate(out) if e["type"] == "input_audio_buffer.speech_started"]
    stopped = [(i, e) for i, e in enumerate(out) if e["type"] == "input_audio_buffer.speech_stopped"]
    committed = [(i, e) for i, e in enumerate(out) if e["type"] == "input_audio_buffer.committed"]
    completed = [
        (i, e) for i, e in enumerate(out) if e["type"] == "conversation.item.input_audio_transcription.completed"
    ]
    assert started and len(started) == len(stopped)
    if expected_turns is not None:
        assert len(started) == expected_turns
    assert steps
    by_commit = {e["item_id"]: (i, e) for i, e in committed}
    by_complete = {e["item_id"]: (i, e) for i, e in completed}
    vad_ids = []
    for (i_start, s), (i_stop, e) in zip(started, stopped, strict=True):
        assert s["audio_start_ms"] < e["audio_end_ms"] and s["item_id"] == e["item_id"]
        item_id = s["item_id"]
        vad_ids.append(item_id)
        assert item_id in by_commit and item_id in by_complete
        i_commit, _ = by_commit[item_id]
        i_done, done_ev = by_complete[item_id]
        assert i_start < i_stop < i_commit < i_done
        deltas = "".join(
            ev["delta"] for ev in out
            if ev["type"] == "conversation.item.input_audio_transcription.delta" and ev["item_id"] == item_id
        )
        assert done_ev["transcript"] and done_ev["transcript"] == deltas
    # explicit trailing input_audio_buffer.commit may add one empty item if the last turn already closed
    extra = [e for _, e in completed if e["item_id"] not in vad_ids]
    assert len(extra) <= 1 and all(e["transcript"] == "" for e in extra)


@needs_vad
@pytest.mark.parametrize("rate", [16000, 24000])
def test_server_vad_cuts_turns(stack, rate):
    speech = _speech_16k() if rate == 16000 else _speech_24k()
    gap = np.zeros(int(rate * 1.2), dtype=np.float32)
    audio = np.concatenate([speech[: rate * 3], gap, speech[rate * 5: rate * 8], gap])
    fmt = "pcm16" if rate == 16000 else {"type": "audio/pcm", "rate": 24000}
    events = [_session(input_audio_format=fmt, turn_detection={"type": "server_vad", "silence_duration_ms": 600}),
              *_appends(audio, rate, 0.25), {"type": "input_audio_buffer.commit"}]
    out, steps = _run(stack, events)
    assert _errors(out) == []
    assert out[1]["type"] == "transcription_session.updated"
    assert out[1]["session"]["turn_detection"]["type"] == "server_vad"
    assert out[1]["session"]["turn_detection"]["silence_duration_ms"] == 600
    _check_vad_turns(out, steps, expected_turns=2)


@pytest.mark.skipif(not HAS_SMART_TURN, reason="no Smart Turn weights (hf download pipecat-ai/smart-turn-v3)")
@pytest.mark.parametrize("eagerness", ["high", "auto"])
def test_semantic_vad_asks_the_end_of_turn_model(stack, eagerness):
    speech = _speech_16k()
    pause = np.zeros(int(16000 * 0.9), dtype=np.float32)
    audio = np.concatenate([speech[: 16000 * 4], pause, speech[16000 * 6: 16000 * 9], np.zeros(16000 * 3, np.float32)])
    events = [_session(turn_detection={"type": "semantic_vad", "eagerness": eagerness}),
              *_appends(audio, 16000, 0.25), {"type": "input_audio_buffer.commit"}]
    out, steps = _run(stack, events)
    assert _errors(out) == []
    assert out[1]["type"] == "transcription_session.updated"
    assert out[1]["session"]["turn_detection"]["type"] == "semantic_vad"
    assert out[1]["session"]["turn_detection"]["eagerness"] == eagerness
    _check_vad_turns(out, steps)


REFUSED_UPDATES = {
    "rate": ({"input_audio_format": {"type": "audio/pcm", "rate": 44000}},
             "input_audio_format.rate 44000 Hz is not supported"),
    "rate-float": ({"input_audio_format": {"type": "audio/pcm", "rate": 16000.0}},
                   "input_audio_format.rate 16000.0 Hz is not supported"),
    "rate-bool": ({"input_audio_format": {"type": "audio/pcm", "rate": True}},
                  "input_audio_format.rate True Hz is not supported"),
    "format": ({"input_audio_format": "mp3"},
               "input_audio_format must be pcm16, g711_ulaw, g711_alaw or an object; got 'mp3'"),
    "format-type": ({"input_audio_format": {"type": "audio/opus"}},
                    'input_audio_format.type must be "audio/pcm", "audio/pcmu" or "audio/pcma"; got \'audio/opus\''),
    "format-no-type": ({"input_audio_format": {"rate": 16000}},
                       'input_audio_format.type must be "audio/pcm", "audio/pcmu" or "audio/pcma"; got None'),
    "format-extra": ({"input_audio_format": {"type": "audio/pcm", "rate": 24000, "channels": 2}},
                     "input_audio_format takes only type and rate; got ['channels']"),
    "g711-rate": ({"input_audio_format": {"type": "audio/pcmu", "rate": 16000}},
                  "input_audio_format: audio/pcmu is 8000 Hz; got rate 16000"),
    "g711-rate-bool": ({"input_audio_format": {"type": "audio/pcma", "rate": True}},
                       "input_audio_format: audio/pcma is 8000 Hz; got rate True"),
    "turn-type": ({"turn_detection": {"type": "magic"}}, "turn_detection type 'magic' is not supported"),
    "turn-key": ({"turn_detection": {"type": "server_vad", "speed": 1}}, "turn_detection.'speed' is not supported"),
    "idle": ({"turn_detection": {"type": "server_vad", "idle_timeout_ms": 5}},
             "turn_detection.idle_timeout_ms is not supported"),
    "threshold": ({"turn_detection": {"type": "server_vad", "threshold": 2}},
                  "turn_detection.threshold must be a number between 0 and 1; got 2"),
    "silence": ({"turn_detection": {"type": "server_vad", "silence_duration_ms": 1.5}},
                "turn_detection.silence_duration_ms must be an integer between 0 and 10000; got 1.5"),
    "flag": ({"turn_detection": {"type": "server_vad", "create_response": "yes"}},
             "turn_detection.create_response must be a boolean; got 'yes'"),
    "eagerness": ({"turn_detection": {"type": "semantic_vad", "eagerness": "very"}},
                  "turn_detection.eagerness must be one of low, medium, high, auto; got 'very'"),
    # refused where the end-of-turn model (or Silero) is missing
    **({} if HAS_SMART_TURN else {"semantic": ({"turn_detection": {"type": "semantic_vad"}}, "is unavailable here")}),
    "chunk": ({"mstar": {"chunk_seconds": "fast"}}, "mstar.chunk_seconds must be a number between 0.5 and 300"),
    "chunk-cap": ({"mstar": {"chunk_seconds": 1000}}, "mstar.chunk_seconds must be a number between 0.5 and 300"),
    "unfixed": ({"mstar": {"unfixed_tokens": -1}}, "mstar.unfixed_tokens must be an integer >= 0; got -1"),
    "unfixed-float": ({"mstar": {"unfixed_chunks": 1.5}}, "mstar.unfixed_chunks must be an integer >= 0; got 1.5"),
    "language": ({"input_audio_transcription": {"language": 5}},
                 "input_audio_transcription.language must be a string; got 5"),
    "language-long": ({"input_audio_transcription": {"language": "x" * 40}},
                      "input_audio_transcription.language must be at most 32 characters"),
    "not-objects": ({"mstar": [1, 2, 3, 4, 5, 6]}, "mstar must be an object"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_UPDATES))
def test_a_refused_update(stack, case):
    update, needle = REFUSED_UPDATES[case]
    out, steps = _run(stack, [_session(**update), _session()])
    assert steps == []
    assert out[1]["type"] == "error" and out[1]["error"]["type"] == "invalid_request_error"
    assert needle in out[1]["error"]["message"]
    assert out[2]["type"] == "transcription_session.updated"
    assert out[2]["session"] == out[0]["session"]


def test_protocol_errors(stack):
    audio = _speech_16k()[:16000]
    events = [
        b"\x00binary", "not json", "[1, 2]", {"type": "nope", "x": [1, 2, 3, 4, 5]},
        {"type": "input_audio_buffer.append", "audio": "!!!"},
        {"type": "input_audio_buffer.append", "audio": None},
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x01\x02\x03").decode()},
        *_appends(audio, 16000),
        {"type": "input_audio_buffer.commit"},
        _session(input_audio_transcription={"language": "xx"}),
        *_appends(audio[:16000], 16000, 1.0), {"type": "input_audio_buffer.commit"},
        _session(input_audio_transcription={"language": None, "prompt": "boom"}),
        *_appends(audio[:16000], 16000, 1.0), {"type": "input_audio_buffer.commit"},
        _session(input_audio_transcription={"prompt": "paths"}),
        *_appends(audio[:16000], 16000, 1.0), {"type": "input_audio_buffer.commit"},
        _session(mstar={"chunk_seconds": 0.1}),
    ]
    out, steps = _run(stack, events)
    assert len(steps) == 4
    assert _errors(out) == [
        {"type": "invalid_request_error", "message": "an event must be a JSON text message, not binary"},
        {"type": "invalid_request_error", "message": "not JSON"},
        {"type": "invalid_request_error", "message": "an event must be a JSON object"},
        {"type": "invalid_request_error", "message": "unknown event 'nope'"},
        {"type": "invalid_request_error", "code": "invalid_audio", "message": "audio is not base64"},
        {"type": "invalid_request_error", "code": "invalid_audio", "message": "audio is not base64"},
        {"type": "invalid_request_error", "message": "unsupported language 'xx' (see config.json)"},
        {"type": "server_error", "message": "realtime step failed (error id X)"},
        {"type": "invalid_request_error",
         "message": "cannot read <upload>/rt-abc-1.wav (not under , nor /tmp, nor 'a b.json')"},
    ]
    completed = [e for e in out if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert [(e["item_id"], e["transcript"]) for e in completed] == [(0, "wörd0 wörd1"), (1, ""), (2, ""), (3, "")]
    updated = [e for e in out if e["type"] == "transcription_session.updated"]
    assert updated[-1]["session"]["mstar"]["chunk_seconds"] == 0.5


def test_an_append_or_item_past_the_cap_is_refused(stack):
    # one append past 300 s, at 8 kHz G.711 (one byte a sample), then an item
    # that two appends take past it
    long = base64.b64encode(np.full(8000 * 301, 0xFF, np.uint8).tobytes()).decode()
    half = _pcm(np.zeros(16000 * 160, dtype=np.float32))
    events = [_session(input_audio_format="g711_ulaw"), {"type": "input_audio_buffer.append", "audio": long},
              _session(input_audio_format="pcm16"), {"type": "input_audio_buffer.append", "audio": half},
              {"type": "input_audio_buffer.append", "audio": half}]
    out, steps = _run(stack, events)
    assert _errors(out) == [
        {"type": "invalid_request_error",
         "message": "an append holds at most 300 s of audio; send it in shorter appends"},
        {"type": "invalid_request_error",
         "message": "the item would pass 300 s of audio; commit or clear the input audio buffer first"},
    ]
    assert len(steps) == 1 and steps[0]["seconds"] == 160.0


@pytest.mark.parametrize("fmt", [
    "g711_ulaw", "g711_alaw", {"type": "audio/pcmu"}, {"type": "audio/pcma", "rate": 8000},
    {"type": "audio/pcm", "rate": 8000}, {"type": "audio/pcm", "rate": 11025}, {"type": "audio/pcm", "rate": 22050},
    {"type": "audio/pcm", "rate": 32000}, {"type": "audio/pcm", "rate": 44100}, {"type": "audio/pcm", "rate": 48000},
], ids=lambda f: f if isinstance(f, str) else f"{f['type'].split('/')[1]}-{f.get('rate', 'default')}")
def test_every_input_format_reaches_the_engine(stack, fmt):
    law = {"g711_ulaw": "audio/pcmu", "g711_alaw": "audio/pcma"}.get(fmt) if isinstance(fmt, str) else (
        fmt["type"] if fmt["type"] != "audio/pcm" else None)
    rate = 8000 if law else fmt["rate"]
    r = media_io.StreamResampler(24000, rate)
    audio = np.concatenate([r.push(_speech_24k()[: 24000 * 5]), r.flush()])
    if law:
        coded = media_io.g711_encode(media_io.to_pcm16(audio), law)
        n = int(rate * 0.3)
        appends = [{"type": "input_audio_buffer.append", "audio": base64.b64encode(coded[i:i + n]).decode()}
                   for i in range(0, len(coded), n)]
        decoded = media_io.g711_decode(coded, law).astype(np.float32) / 32768.0
    else:
        appends = _appends(audio, rate, 0.13)
        decoded = media_io.to_pcm16(audio).astype(np.float32) / 32768.0
    events = [_session(input_audio_format=fmt), *appends, {"type": "input_audio_buffer.commit"}]
    out, steps = _run(stack, events)
    assert _errors(out) == []
    assert out[1]["type"] == "transcription_session.updated"
    assert out[1]["session"]["mstar"]["sample_rate"] == rate
    completed = [e for e in out if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert len(completed) == 1 and completed[0]["transcript"]
    assert steps, "the engine heard nothing"
    res = media_io.StreamResampler(rate, 16000)
    want_pcm = media_io.to_pcm16(np.concatenate([res.push(decoded), res.flush()]))
    assert steps[-1]["pcm"].shape == want_pcm.shape
    assert np.max(np.abs(steps[-1]["pcm"].astype(np.int32) - want_pcm.astype(np.int32))) <= 1


def test_a_model_without_realtime_is_closed_with_pythons_reason(stack):
    _, port = stack
    with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime?intent=conversation") as ws:
        with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
            ws.recv(timeout=10)
    reason = "unsupported intent 'conversation'; use intent=transcription"
    assert (closed.value.rcvd.code, closed.value.rcvd.reason) == (1008, reason)



# what uvicorn (websockets) closes a socket with when a frame passes ws_max_message_mb
TOO_BIG = (1009, "frame with 2000 bytes exceeds limit of 1000 bytes")


def test_a_client_that_closes_gets_the_close_handshake(stack):
    """A client's Close is answered with one, as uvicorn answers it; without the
    answer the client sees the connection drop (1006)."""
    _, port = stack
    ws = websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription", compression=None)
    ws.recv(timeout=30)  # transcription_session.created
    ws.close()
    assert ws.close_code == 1000


def test_a_message_past_the_limit_closes_the_socket_as_uvicorn_does():
    with _rust(_ASR(Path(tempfile.mkdtemp(prefix="mstar_rt_up_"))), MSTAR_WS_MAX_BYTES="1000") as port:
        url = f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription"
        with websockets.sync.client.connect(url, compression=None, max_size=None) as ws:
            ws.recv(timeout=10)   # the greeting frame
            ws.send("x" * 2000)
            with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
                ws.recv(timeout=10)
    assert (closed.value.rcvd.code, closed.value.rcvd.reason) == TOO_BIG
