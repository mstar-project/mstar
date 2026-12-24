"""``/v1/realtime`` conversations on mstar-server.

One scripted full-duplex model serves mstar-server: it records the call's
opening and every append's samples, and plays a fixed script of text and audio
chunks (each stamped with its loop step and turn marks, as the data worker
stamps them). Each case sends client events and checks every server event (ids
numbered in order of appearance), how the socket closed, and the audio the
stream got.
"""

import asyncio
import base64
import contextlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")
pytest.importorskip("websockets")
np = pytest.importorskip("numpy")

import websockets.exceptions
import websockets.sync.client
from test_rust_frontend import BINARY, _Chunk, _free_port, _wait_healthy

from mstar.api_server import media_io
from mstar.api_server.errors import APIError
from mstar.api_server.rust_frontend import REALTIME_ENV, RustFrontendBridge, realtime_facts
from mstar.streaming.topology import CLIENT, ClientAudio, Connection

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

FRAME = 1280   # the stream's frame: 80 ms at 16 kHz
BUDGET = 4 * 16000 * 4   # float32 bytes of input a call takes: 4 s


class _Model:
    turn_tokens = (1, 2)
    turn_idle_steps = None
    turn_silence_rms = 0.005
    channels = 1

    def get_output_audio_channels(self, modality="audio"):
        return self.channels

    def get_output_sample_rate(self, modality="audio"):
        return 24000

    def get_default_voice(self):
        return "Aria"


class _Duplex:
    """One live call at a time: plays ``script`` as the call's output once the
    call has heard audio, then ends it (``end``) or waits until the call is
    aborted or rejected. ``refuse`` opens are refused at capacity first; past
    ``BUDGET`` an append is refused as the call's input cap refuses it, and an
    append of one sample of 0.5 fails inside the server."""

    def __init__(self, upload_dir: Path, **model):
        self.model_name = "duplex_test"
        self.model = _Model()
        for k, v in model.items():
            setattr(self.model, k, v)
        self.client_audio = [Connection(CLIENT, "Encoder", "audio_in", chunk_policy_factory=lambda: None,
                                        audio=ClientAudio(16000, FRAME))]
        self.client_streams = frozenset({"audio_in"})
        self.takes_stream_input = True
        self.upload_dir = upload_dir
        self.metrics = None
        self.fatal_error = None
        self.reset()

    def reset(self, script=(), end=True, refuse=0):
        self.script, self.end, self.refuse = list(script), end, refuse
        self.submits, self.appends, self.aborted, self.rejected = [], [], [], []
        self.call = None

    def cleanup(self):
        pass

    async def wait_for_request_id(self, request_id, timeout=None):
        return None

    def submit_request(self, *, request_id=None, **kw):
        if self.refuse:
            self.refuse -= 1
            raise APIError(503, "at capacity")
        self.submits.append({k: kw.get(k) for k in ("text", "input_modalities", "output_modalities", "end_input")})
        self.call = {"rid": request_id, "bytes": 0, "error": None, "over": False}
        return request_id

    def submission_key(self, request_id):
        return request_id

    def relay_chunks_to(self, key, sink, tag):
        pass

    def taking_input(self, key):
        return self.call is not None and self.call["rid"] == key and not self.call["over"]

    def stream_input(self, key, file_paths=None, end_input=False, *, text=None, file_streams=None,
                     model_kwargs=None, on_late=None, samples=None):
        assert file_paths is None and text is None and set(samples) == {"audio_in"}
        audio = samples["audio_in"]
        assert audio.dtype == np.float32
        if not self.taking_input(key):
            return False
        if audio.size == 1 and audio[0] == 0.5:
            raise RuntimeError("the stream's buffer is gone")
        if self.call["bytes"] + audio.nbytes > BUDGET:
            raise ValueError(f"call input is past {BUDGET} bytes")
        self.call["bytes"] += audio.nbytes
        self.appends.append(audio.copy())
        return True

    def reject_input(self, key, error, status):
        if not self.taking_input(key):
            return False
        self.rejected.append(error)
        self.call["error"], self.call["over"] = (error, status), True
        return True

    async def iter_result_chunks(self, request_id):
        call = self.call
        # a duplex model speaks once it hears: the script plays after the first append
        while self.script and not self.appends and not call["over"]:
            await asyncio.sleep(0.002)
        for chunk in self.script:
            yield chunk
            await asyncio.sleep(0)
        while not self.end and not call["over"]:
            await asyncio.sleep(0.005)
        if call["error"] is not None:
            error, status = call["error"]
            yield _Chunk("error", error.encode(), {"status": status})
        call["over"] = True

    def abort_submission(self, key, outcome="abort"):
        self.aborted.append(key)
        if self.call is not None:
            self.call["over"] = True


@contextlib.contextmanager
def _rust(server: _Duplex, **extra_env):
    port = _free_port()
    bridge_dir = tempfile.mkdtemp(prefix="mstar_conv_")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MSTAR_")} | extra_env
    env[REALTIME_ENV] = json.dumps(realtime_facts(server, None, bridge_dir))
    proc = subprocess.Popen([BINARY, server.model_name, str(port), bridge_dir, str(server.upload_dir)], env=env)
    bridge = RustFrontendBridge(server, bridge_dir)
    threading.Thread(target=bridge.run, daemon=True).start()
    try:
        assert _wait_healthy(port)
        yield port
    finally:
        bridge.stop()
        proc.terminate()
        proc.wait(timeout=10)


MODELS = {
    "marks": {},
    "idle": {"turn_idle_steps": 2},
    "no-turns": {"turn_tokens": None},
    "stereo": {"channels": 2},
}


@pytest.fixture(scope="module")
def stacks():
    with contextlib.ExitStack() as exits:
        made = {}

        def get(kind):
            if kind not in made:
                server = _Duplex(Path(tempfile.mkdtemp(prefix="mstar_conv_up_")), **MODELS[kind])
                made[kind] = (server, exits.enter_context(_rust(server)))
            return made[kind]
        yield get


_IDS = re.compile(r"\b(resp|item|sess|event)_[0-9a-f]{12,16}\b")


def _normalized(events: list[dict]) -> list[dict]:
    """Ids numbered in order of appearance (event ids dropped), error ids as X."""
    seen: dict = {}

    def number(m):
        return f"{m.group(1)}_{seen.setdefault(m.group(0), len(seen))}"
    out = []
    for e in events:
        e = {k: v for k, v in e.items() if k != "event_id"}
        text = re.sub(r"error id [0-9a-f]{12}", "error id X", json.dumps(e, sort_keys=True))
        out.append(json.loads(_IDS.sub(number, text)))
    return out


def _rust_session(port, frames, until, linger):
    events, code = [], None
    try:
        with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime", compression=None,
                                            max_size=None) as ws:
            events.append(json.loads(ws.recv(timeout=30)))
            for f in frames:
                if isinstance(f, float):
                    time.sleep(f)
                    continue
                ws.send(f)
            while until is None or not until(events):
                events.append(json.loads(ws.recv(timeout=30)))
            time.sleep(linger)
    except websockets.exceptions.ConnectionClosed as closed:
        code = closed.rcvd.code if closed.rcvd is not None else None
    return events, code


def _run(stacks, kind, events, *, script=(), end=True, refuse=0, until=None, linger=0.0):
    """Run one session on ``/v1/realtime`` and return ``(events, close_code, call)``.
    ``events`` may hold floats, seconds to wait; ``until`` stops reading (the socket
    left open), else the session reads until the server closes it."""
    server, port = stacks(kind)
    frames = [e if isinstance(e, (str, bytes, float)) else json.dumps(e) for e in events]
    server.reset(script, end, refuse)
    evs, code = _rust_session(port, frames, until, linger)
    return _normalized(evs), code, {"submits": server.submits, "appends": list(server.appends),
                                    "rejected": server.rejected}


def _text(step, data=b"", mark=None):
    return _Chunk("text", data, {"step": step, **({"turn": [mark]} if mark else {})})


def _audio(step, level=None):
    level = step * 100 if level is None else level
    return _Chunk("audio", np.full(1920, level, dtype="<i2").tobytes(), {"sample_rate": 24000, "step": step})


def _append(pcm: bytes) -> dict:
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}


def _tone(rate, seconds, amp=8000):
    return (np.sin(2 * np.pi * 440 * np.arange(int(rate * seconds)) / rate) * amp).astype("<i2")


QUIET = _append(b"\0\0" * 480)
# answered with an error after every event before it: reading up to it reads everything they caused
END = {"type": "mstar.end"}


def _is_end(e: dict) -> bool:
    return e.get("type") == "error" and e["error"]["message"] == "unknown event 'mstar.end'"


def _kinds(events):
    return [e["type"] for e in events]


def _responses(events):
    """Summarize each completed/ended response and check non-overlapping lifecycles."""
    open_rid = None
    out = []
    for e in events:
        if e["type"] == "response.created":
            assert open_rid is None, f"overlapping responses: {open_rid} and {e['response']['id']}"
            open_rid = e["response"]["id"]
        elif e["type"] == "response.done":
            resp = e["response"]
            rid = resp["id"]
            assert rid == open_rid
            open_rid = None
            transcript = resp["output"][0]["content"][0]["transcript"]
            deltas = "".join(
                x["delta"] for x in events
                if x["type"] == "response.output_audio_transcript.delta" and x["response_id"] == rid
            )
            assert deltas == transcript
            audio_deltas = [
                x["delta"] for x in events
                if x["type"] == "response.output_audio.delta" and x["response_id"] == rid
            ]
            out.append((resp["status"], resp.get("status_details"), transcript, len(audio_deltas)))
    assert open_rid is None, f"unclosed response: {open_rid}"
    return out


SCRIPTS = {
    # a reply over steps 1-4 of six, turn tokens decoding to nothing as nemotron's BOS / EOS do
    "one-reply": (
        [*(_text(i, d, m) for i, (d, m) in enumerate(
            [(b"", None), (b"", "start"), (b"Hi", None), (b" there", None), (b"", "end"), (b"", None)])),
         *(_audio(i) for i in range(6))],
        [("completed", None, "Hi there", 4)],
    ),
    # audio ahead of its text, and a reply that starts while the one before waits for its audio
    "paired-by-step": (
        [_text(0), _audio(0), _audio(1), _text(1, mark="start"), _text(2, b"Hi"), _text(3),
         _text(4, mark="end"), _text(5), _text(6, mark="start"), _text(7, b"Yo"),
         _text(8, mark="end"), _text(9), *(_audio(i) for i in range(2, 10))],
        [("completed", None, "Hi", 4), ("completed", None, "Yo", 3)],
    ),
    "no-end-mark": (
        [_text(0), _text(1, mark="start"), _text(2, b"Hi"), _text(3, mark="start"), _text(4, b"Yo"),
         _text(5, mark="end"), _text(6), *(_audio(i) for i in range(7))],
        [("completed", None, "Hi", 2), ("completed", None, "Yo", 3)],
    ),
    # the call ends inside a reply: it finishes incomplete
    "ends-mid-reply": (
        [_text(0, mark="start"), _text(1, b"Half"), _audio(0), _audio(1)],
        [("incomplete", {"type": "incomplete"}, "Half", 2)],
    ),
    # a character split across two chunks, its tail held until the end mark
    "split-utf8": (
        [_text(0, mark="start"), _text(1, "wö".encode()[:2]), _text(2, "wö".encode()[2:] + b"!"),
         _text(3, mark="end"), *(_audio(i) for i in range(4))],
        [("completed", None, "wö!", 4)],
    ),
}


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_replies(stacks, name):
    script, expected = SCRIPTS[name]
    evs, code, call = _run(stacks, "marks", [QUIET], script=script)
    assert code == 1000
    assert evs[0]["type"] == "session.created"
    assert [e for e in evs if e["type"] == "error"] == []
    assert _responses(evs) == expected
    assert call["submits"] == [{"text": None, "input_modalities": [], "output_modalities": ["text", "audio"],
                                "end_input": False}]
    assert call["appends"]


def test_a_reply_that_ends_on_quiet(stacks):
    # turn_idle_steps=2: no end mark; the reply ends two steps after its last text and its last audible audio
    texts = [b"Hi", b" you", b"", b"", b"", b"Again", b"", b"", b"", b""]
    levels = [3000, 3000, 3000, 0, 0, 3000, 0, 0, 0, 0]
    script = [c for i in range(10) for c in (_text(i, texts[i]), _audio(i, levels[i]))]
    evs, code, _ = _run(stacks, "idle", [QUIET], script=script)
    assert code == 1000
    assert [e for e in evs if e["type"] == "error"] == []
    assert _responses(evs) == [("completed", None, "Hi you", 5), ("completed", None, "Again", 3)]


@pytest.mark.parametrize("status", [400, 503])
def test_a_failed_call_finishes_its_reply_and_closes(stacks, status):
    script = [_text(0, mark="start"), _text(1, b"Half"), _audio(0), _audio(1),
              _Chunk("error", b"the engine failed reading /srv/ckpt/model.safetensors", {"status": status})]
    evs, code, _ = _run(stacks, "marks", [QUIET], script=script)
    assert code == (1011 if status >= 500 else 1000)
    errors = [e["error"] for e in evs if e["type"] == "error"]
    assert errors == [{"type": "server_error" if status >= 500 else "invalid_request_error",
                       "message": "the engine failed reading model.safetensors"}]
    assert _responses(evs) == [("failed", {"type": "failed"}, "Half", 2)]


@pytest.mark.parametrize("fmt", [
    {"type": "audio/pcm", "rate": 24000}, {"type": "audio/pcm", "rate": 16000}, {"type": "audio/pcm", "rate": 48000},
    {"type": "audio/pcm", "rate": 11025}, {"type": "audio/pcmu"}, {"type": "audio/pcma"},
], ids=lambda f: f"{f['type'].split('/')[1]}-{f.get('rate', 8000)}")
def test_audio_reaches_the_stream_and_the_client(stacks, fmt):
    """In: the client's codec and rate, resampled to the stream's 16 kHz. Out:
    the model's 24 kHz PCM16 in the client's format."""
    rate = fmt.get("rate", 8000)
    tone = _tone(rate, 0.5)
    sent = tone.tobytes() if fmt["type"] == "audio/pcm" else media_io.g711_encode(tone, fmt["type"])
    width = len(sent) // len(tone)
    appends, start = [], 0
    for n in (7, 333, 1000, 2, len(tone)):   # samples, ending mid-frame
        appends.append(_append(sent[start * width:(start + n) * width]))
        start += n
    update = {"type": "session.update", "session": {"audio": {"input": {"format": fmt}, "output": {"format": fmt}}}}
    out_tone = _tone(24000, 7680 / 24000)
    script = [
        *(_text(i, d, m) for i, (d, m) in enumerate(
            [(b"", None), (b"", "start"), (b"Hi", None), (b" there", None), (b"", "end"), (b"", None)])),
        _audio(0),
        *(_Chunk("audio", out_tone[(i - 1) * 1920:i * 1920].tobytes(), {"sample_rate": 24000, "step": i})
          for i in range(1, 5)),
        _audio(5),
    ]
    # the call stays open, so every append is taken; END and the reply can interleave
    evs, code, call = _run(stacks, "marks", [update, *appends, END], script=script, end=False,
                           until=lambda evs: "response.done" in _kinds(evs) and any(_is_end(e) for e in evs))
    assert code is None
    evs = [e for e in evs if not _is_end(e)]
    assert [e for e in evs if e["type"] == "error"] == []
    assert evs[1]["type"] == "session.updated"
    assert evs[1]["session"]["audio"]["input"]["format"] == fmt
    assert evs[1]["session"]["audio"]["output"]["format"] == fmt
    assert call["submits"] == [{"text": None, "input_modalities": [], "output_modalities": ["text", "audio"],
                                "end_input": False}]
    assert _responses(evs)[0][:3] == ("completed", None, "Hi there")
    # input audio: decoded and resampled to the stream's 16 kHz
    decoded = (tone.astype(np.float32) / 32768.0 if fmt["type"] == "audio/pcm"
               else media_io.g711_decode(sent, fmt["type"]).astype(np.float32) / 32768.0)
    want = decoded if rate == 16000 else media_io.StreamResampler(rate, 16000).push(decoded)
    heard = np.concatenate(call["appends"])
    assert heard.size >= want.size >= 0.45 * 16000
    np.testing.assert_allclose(heard[:want.size], want, atol=1e-5)
    # output audio: 4 steps * 1920 samples at 24 kHz, encoded at the client's rate and codec
    raw_out = b"".join(base64.b64decode(e["delta"]) for e in evs if e["type"] == "response.output_audio.delta")
    assert len(raw_out) % width == 0
    assert abs(len(raw_out) // width - 7680 * rate / 24000) <= 2
    got_out = (np.frombuffer(raw_out, dtype="<i2").astype(np.float32) / 32768.0 if fmt["type"] == "audio/pcm"
               else media_io.g711_decode(raw_out, fmt["type"]).astype(np.float32) / 32768.0)
    out_f32 = out_tone.astype(np.float32) / 32768.0
    if rate == 24000:
        want_out = out_f32
    else:
        res = media_io.StreamResampler(24000, rate)
        want_out = np.concatenate([res.push(out_f32), res.flush()])
    assert got_out.shape == want_out.shape
    tol = 0.02 if fmt["type"] == "audio/pcm" else 0.08
    assert float(np.max(np.abs(got_out - want_out))) < tol


SETTINGS = {
    "instructions": ({"instructions": "Be brief."}, True, None, []),
    "ignored-options": (
        {"output_modalities": ["text"], "tools": [{"type": "function"}], "max_output_tokens": 5,
         "audio": {"input": {"transcription": {"model": "x"}, "noise_reduction": {},
                             "turn_detection": {"type": "semantic_vad", "create_response": False}},
                   "output": {"voice": "alloy", "speed": 1.5}}},
        True, "unsupported", [
            'output_modalities must be ["audio"]',
            "tools are not supported",
            "max_output_tokens is not supported",
            "audio.input.transcription is not supported",
            "audio.input.noise_reduction is not supported",
            "audio.input.turn_detection.create_response must be true",
            "audio.output.voice must be 'Aria'",
            "audio.output.speed is not supported",
        ],
    ),
    "accepted-defaults": (
        {"output_modalities": ["audio"], "max_output_tokens": "inf", "tools": [],
         "audio": {"input": {"turn_detection": {"type": "semantic_vad", "interrupt_response": True}},
                   "output": {"voice": "Aria", "speed": 1}}},
        True, None, [],
    ),
    "turn-null": ({"audio": {"input": {"turn_detection": None}}}, True, "unsupported",
                  ["audio.input.turn_detection null is not supported"]),
    "turn-type": ({"audio": {"input": {"turn_detection": {"type": "magic"}}}}, True, "unsupported",
                  ["audio.input.turn_detection.type must be server_vad or semantic_vad; got 'magic'"]),
    "refused-type": ({"type": "transcription"}, False, None, ['session.type must be "realtime"']),
    "refused-instructions": ({"instructions": 5}, False, None, ["instructions must be a string; got 5"]),
    "refused-format": ({"audio": {"input": {"format": {"type": "audio/pcmu", "rate": 16000}}}}, False, None,
                       ["audio.input.format: audio/pcmu is 8000 Hz; got rate 16000"]),
    "refused-audio": ({"audio": [1]}, False, None, ["audio must be an object"]),
    "refused-turn": ({"audio": {"input": {"turn_detection": "server_vad"}}}, False, None,
                     ["audio.input.turn_detection must be an object"]),
}


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_a_session_update(stacks, name):
    session, accepted, err_code, needles = SETTINGS[name]
    evs, code, _ = _run(stacks, "marks", [{"type": "session.update", "session": session}, END],
                        until=lambda evs: _is_end(evs[-1]))
    assert code is None
    errors = [e["error"] for e in evs[:-1] if e["type"] == "error"]
    assert len(errors) == len(needles)
    for err, needle in zip(errors, needles, strict=True):
        assert err["type"] == "invalid_request_error"
        assert err.get("code") == err_code
        assert needle in err["message"]
    updated = [e["session"] for e in evs if e["type"] == "session.updated"]
    assert len(updated) == (1 if accepted else 0)
    if name == "instructions":
        assert updated[0]["instructions"] == "Be brief."
    elif name == "accepted-defaults":
        assert updated[0]["audio"]["input"]["turn_detection"] == {"type": "semantic_vad"}
    elif name == "ignored-options":
        assert updated[0]["output_modalities"] == ["audio"]
        assert updated[0]["audio"]["input"]["turn_detection"] == {"type": "server_vad"}
        assert updated[0]["audio"]["output"]["voice"] == "Aria"


def test_settings_are_fixed_once_audio_flows(stacks):
    events = [{"type": "session.update", "session": {"instructions": "Hi."}}, QUIET,
              {"type": "session.update", "session": {"instructions": "Other."}},
              {"type": "session.update", "session": {"audio": {"output": {"format": {"type": "audio/pcmu"}}}}},
              {"type": "session.update", "session": {"instructions": "Hi.", "tools": [1]}}, END]
    evs, code, call = _run(stacks, "marks", events, end=False, until=lambda evs: _is_end(evs[-1]))
    assert code is None
    assert call["submits"] == [{"text": "Hi.", "input_modalities": ["text"], "output_modalities": ["text", "audio"],
                                "end_input": False}]
    errors = [e["error"] for e in evs[:-1] if e["type"] == "error"]
    assert errors == [
        {"type": "invalid_request_error", "message": "instructions and audio formats are fixed once audio flows"},
        {"type": "invalid_request_error", "message": "instructions and audio formats are fixed once audio flows"},
        {"type": "invalid_request_error", "code": "unsupported", "message": "tools are not supported"},
    ]
    updated = [e["session"] for e in evs if e["type"] == "session.updated"]
    assert len(updated) == 2
    assert all(s["instructions"] == "Hi." and s["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
               for s in updated)


def test_client_events(stacks):
    item = {"type": "message", "role": "user", "content": [{"type": "input_audio", "audio": QUIET["audio"]}]}
    events = ["{not json", "[1]", b"\x00", {"type": "response.create"}, {"type": "conversation.item.truncate"},
              {"type": "nope"}, {"type": 5}, {"type": "conversation.item.create", "item": item},
              {"type": "conversation.item.create", "item": {**item, "id": "mine"}},
              {"type": "conversation.item.create", "item": {"type": "message", "role": "assistant", "content": []}},
              {"type": "conversation.item.create", "item": {**item, "content": [{"type": "input_text"}]}},
              {"type": "conversation.item.create"}, {"type": "input_audio_buffer.commit"},
              {"type": "input_audio_buffer.append", "audio": None},
              {"type": "input_audio_buffer.append", "audio": "A!"}, {"type": "input_audio_buffer.append"},
              {"type": "input_audio_buffer.clear"}, END]
    evs, code, call = _run(stacks, "marks", events, end=False, until=lambda evs: _is_end(evs[-1]))
    assert code is None
    assert len(call["submits"]) == 1
    errors = [e["error"] for e in evs[:-1] if e["type"] == "error"]
    unsupported_item = {"type": "invalid_request_error", "code": "unsupported",
                        "message": "conversation.item.create takes only a user message of input_audio parts"}
    keep_streaming = "this model decides when it speaks; keep streaming input_audio_buffer.append"
    assert errors == [
        {"type": "invalid_request_error", "message": "not JSON"},
        {"type": "invalid_request_error", "message": "an event must be a JSON object"},
        {"type": "invalid_request_error", "message": "an event must be a JSON text message, not binary"},
        {"type": "invalid_request_error", "code": "unsupported",
         "message": f"response.create is not supported: {keep_streaming}"},
        {"type": "invalid_request_error", "code": "unsupported",
         "message": f"conversation.item.truncate is not supported: {keep_streaming}"},
        {"type": "invalid_request_error", "message": "unknown event 'nope'"},
        {"type": "invalid_request_error", "message": "unknown event 5"},
        unsupported_item,
        unsupported_item,
        unsupported_item,
        {"type": "invalid_request_error", "code": "invalid_audio", "message": "audio is not base64"},
        {"type": "invalid_request_error", "code": "invalid_audio", "message": "audio is not base64"},
    ]
    non_errors = [e for e in evs[:-1] if e["type"] != "error"]
    assert _kinds(non_errors) == [
        "session.created",
        "conversation.item.added", "conversation.item.done",
        "conversation.item.added", "conversation.item.done",
        "input_audio_buffer.committed",
        "input_audio_buffer.cleared",
    ]
    done_items = [e["item"] for e in non_errors if e["type"] == "conversation.item.done"]
    assert done_items[0]["id"].startswith("item_") and done_items[1]["id"] == "mine"
    assert all(it["status"] == "completed" and it["content"] == [{"type": "input_audio"}] for it in done_items)


def test_a_refused_open_keeps_none_of_its_append(stacks):
    """An append whose call could not open is not taken, its half sample
    included, and the socket goes on: the next append opens the call."""
    fmt = {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}
    events = [fmt, _append(b"\x01\x02\x03"), _append(np.array([1000, -2000, 7], "<i2").tobytes() + b"\x09"),
              {"type": "input_audio_buffer.commit"}]
    evs, code, call = _run(stacks, "marks", events, end=False, refuse=1,
                           until=lambda evs: evs[-1]["type"] == "input_audio_buffer.committed")
    assert code is None
    assert _kinds(evs) == ["session.created", "session.updated", "error", "input_audio_buffer.committed"]
    assert evs[2]["error"] == {"type": "server_error", "message": "at capacity"}
    assert len(call["submits"]) == 1
    np.testing.assert_array_equal(np.concatenate(call["appends"]), np.array([1000, -2000, 7], np.float32) / 32768)


def test_an_append_past_the_calls_budget_ends_the_call(stacks):
    fmt = {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}
    events = [fmt, _append(_tone(16000, 3).tobytes()), _append(_tone(16000, 3).tobytes())]
    evs, code, call = _run(stacks, "marks", events, end=False)
    assert code == 1000
    want = f"append rejected: call input is past {BUDGET} bytes"
    assert call["rejected"] == [want]
    assert [e["error"] for e in evs if e["type"] == "error"] == [{"type": "invalid_request_error", "message": want}]


def test_an_append_that_fails_inside_the_server_is_an_error_event(stacks):
    fmt = {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}
    events = [fmt, _append(np.array([16384], "<i2").tobytes()), END]
    evs, code, _ = _run(stacks, "marks", events, end=False, until=lambda evs: _is_end(evs[-1]))
    assert code is None
    errors = [e["error"] for e in evs[:-1] if e["type"] == "error"]
    assert errors == [{"type": "server_error", "message": "the append failed (error id X)"}]


def test_a_paused_client_is_padded_with_whole_frames_of_silence(stacks):
    """The model steps only on audio it hears: a client that pauses is padded
    with silence once it is a frame past the jitter allowance behind."""
    fmt = {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}
    events = [fmt, _append(_tone(16000, 0.25).tobytes()), 1.2, {"type": "input_audio_buffer.commit"}]
    _, code, call = _run(stacks, "marks", events, end=False,
                         until=lambda evs: evs[-1]["type"] == "input_audio_buffer.committed")
    assert code is None
    tone, *pads = call["appends"]
    assert tone.size == 4000 and pads and all(not p.any() and p.size % FRAME == 0 for p in pads)
    assert 6 * FRAME <= sum(p.size for p in pads) <= 13 * FRAME


@pytest.mark.parametrize(("kind", "query", "expected_reason"), [
    ("marks", "?intent=transcription", "this model serves /v1/realtime conversations; omit intent"),
    ("marks", "?intent=conversation", "unsupported intent 'conversation'; omit intent for a conversation"),
    ("marks", "?intent=", "unsupported intent ''; omit intent for a conversation"),
    ("no-turns", "",
     "this model has no turn tokens, so it can't serve OpenAI Realtime conversations; use /generate/ws"),
    ("no-turns", "?intent=conversation", "unsupported intent 'conversation'; use intent=transcription"),
    ("stereo", "", "this model speaks in 2 channels, and a conversation's audio is mono; use /generate/ws"),
])
def test_the_route_is_refused(stacks, kind, query, expected_reason):
    _, port = stacks(kind)
    with websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime{query}") as ws:
        with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
            ws.recv(timeout=10)
    assert (closed.value.rcvd.code, closed.value.rcvd.reason) == (1008, expected_reason)



# what uvicorn (websockets) closes a socket with when a frame passes ws_max_message_mb
TOO_BIG = (1009, "frame with 2000 bytes exceeds limit of 1000 bytes")


def test_a_message_past_the_limit_closes_the_socket_as_uvicorn_does():
    with _rust(_Duplex(Path(tempfile.mkdtemp(prefix="mstar_conv_up_"))), MSTAR_WS_MAX_BYTES="1000") as port:
        url = f"ws://127.0.0.1:{port}/v1/realtime"
        with websockets.sync.client.connect(url, compression=None, max_size=None) as ws:
            ws.recv(timeout=10)   # the greeting frame
            ws.send("x" * 2000)
            with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
                ws.recv(timeout=10)
    assert (closed.value.rcvd.code, closed.value.rcvd.reason) == TOO_BIG


def test_a_client_that_closes_mid_call_gets_the_close_handshake(stacks):
    """A client's Close is answered with one, as uvicorn answers it; without the
    answer the client sees the connection drop (1006)."""
    server, port = stacks("marks")
    server.reset(end=False)  # the call stays open until it is aborted
    ws = websockets.sync.client.connect(f"ws://127.0.0.1:{port}/v1/realtime", compression=None, max_size=None)
    ws.recv(timeout=30)  # session.created
    ws.send(json.dumps(QUIET))
    deadline = time.monotonic() + 10
    while not server.submits and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.submits, "the append never opened the call"
    ws.close()
    assert ws.close_code == 1000
    while not server.aborted and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.aborted, "closing the socket did not abort the call"
