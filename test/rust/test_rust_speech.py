"""``/v1/audio/speech`` on ``mstar-server`` for every ported speech adapter class.

Runs the real ``mstar-server`` binary and bridge against a scripted data plane
stub, checking submitted requests (piece texts, modalities, model kwargs,
offset seeds, voice-cloning clips), refusals, response headers, container bytes,
streaming WAV/PCM framing, and SSE event framing. Skipped unless ``mstar_rust``
and the server binary are available."""
import base64
import io
import json
import random
import re
import socket
import struct
import wave
from pathlib import Path

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _Chunk, _model_stack, _StubAPIServer
from test_rust_openai_adapters import NOT_PORTED, _classes, _model_of, _post

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.api_server.openai.speech_chunking import split_sentences
from mstar.api_server.rust_frontend import LIBSNDFILE_ENV, soundfile_library
from mstar.utils.generation_kwargs import offset_seed

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

SPEECH_CLASSES = sorted(c for c, a in _classes().items()
                        if a.supports_speech and (c, "speech") not in NOT_PORTED)


def test_the_speech_classes_are_the_ported_ones():
    # every speech class the registry has
    assert SPEECH_CLASSES == sorted(c for c, a in _classes().items() if a.supports_speech) == [
        "ChatterboxAdapter", "CosyVoice3Adapter", "FishS2ProAdapter", "KokoroAdapter", "OmniVoiceAdapter",
        "OrpheusAdapter", "Qwen3OmniAdapter", "Qwen3TTSAdapter", "VoxCPM2Adapter",
    ]


def _piece_pcm_chunks(text: str) -> list[bytes]:
    """The non-empty PCM16 audio chunks ``_audio(text)`` emits."""
    pcm = text.encode()[:6].ljust(6, b"\0")
    return [pcm, pcm[::-1] * 3]


def _audio(text: str) -> list[_Chunk]:
    """The backend's answer to a piece: PCM16 derived from its text, with a
    text chunk and an empty audio chunk the route must skip."""
    first, second = _piece_pcm_chunks(text)
    return [_Chunk("audio", first), _Chunk("text", b"spoken"), _Chunk("audio", b""), _Chunk("audio", second)]


def _scripted(text: str) -> list[_Chunk]:
    if text and "refuse" in text:
        return [_Chunk("error", b"input refused by the model", {"status": 400})]
    return _audio(text or "")


class _RustSpeechStub(_StubAPIServer):
    async def iter_result_chunks(self, request_id):
        for c in _scripted(self.texts.get(request_id)):
            yield c


_RID = re.compile(r"^speech-[0-9a-f]{32}")
SSE_TYPE = "text/event-stream; charset=utf-8"
STREAMING_WAV_HEADER = (
    b"RIFF\xff\xff\xff\xffWAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\xff\xff\xff\xff"
)


def _wav_header(data_size: int | None, rate: int = 24000) -> bytes:
    """44-byte mono 16-bit PCM WAV header (streaming placeholders when ``data_size is None``)."""
    riff_size = 0xFFFFFFFF if data_size is None else 36 + data_size
    chunk_size = 0xFFFFFFFF if data_size is None else data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", riff_size, b"WAVE", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16, b"data", chunk_size,
    )


def _sse_frame(raw) -> dict:
    """One ``data: ...\\n\\n`` frame's JSON, checking that it is exactly one."""
    raw = raw if isinstance(raw, bytes) else raw.encode()
    assert raw.startswith(b"data: ") and raw.endswith(b"\n\n"), raw
    assert b"\n\n" not in raw[:-2], f"more than one event in one frame: {raw!r}"
    return json.loads(raw[len(b"data: "):-2])


def _sse_pieces(pieces) -> list[dict]:
    """One event per HTTP chunk, in order."""
    return [_sse_frame(piece) for piece in pieces]


def _sse_body(body: bytes) -> list[dict]:
    """The events of one whole SSE body, for an answer read without its chunks."""
    assert body.endswith(b"\n\n"), body
    return [_sse_frame(frame + b"\n\n") for frame in body.split(b"\n\n")[:-1]]


def _rust_submits(submitted: list[dict]) -> list[dict]:
    return [{"rid": _RID.sub("speech-*", s["rid"]), "text": s["text"], "in": s["in"], "out": s["out"],
             "mk": s["mk"], "files": s["files"], "streaming": s["streaming"]} for s in submitted]


def _rust_answer(port, stub, body):
    stub.submitted.clear()
    status, headers, data = _http(port, body)
    return (status, headers.get("content-type"), headers.get("cache-control"), b"".join(data),
            _rust_submits(stub.submitted))


def _http(port, body, timeout=15):
    """(status, headers, body chunks) of one POST, the chunked body kept as the
    server framed it."""
    payload = json.dumps(body).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload)
        raw = b""
        while chunk := s.recv(65536):
            raw += chunk
    head, rest = raw.split(b"\r\n\r\n", 1)
    lines = head.decode().split("\r\n")
    headers = {k.lower(): v.strip() for k, v in (line.split(":", 1) for line in lines[1:])}
    status = int(lines[0].split()[1])
    if headers.get("transfer-encoding") != "chunked":
        return status, headers, [rest]
    chunks = []
    while True:
        size, rest = rest.split(b"\r\n", 1)
        n = int(size, 16)
        if n == 0:
            return status, headers, chunks
        chunks.append(rest[:n])
        rest = rest[n + 2:]


def _plan_pieces(adapter, body: dict) -> list[str]:
    """Expected sentence chunks for ``body`` under ``adapter``."""
    text = body["input"]
    requested = body.get("sentence_chunking")
    min_chars = getattr(adapter, "speech_chunk_min_chars", None)
    if requested is False or (requested is None and (min_chars is None or len(text) < min_chars)):
        return [text]
    split = getattr(adapter, "split_speech_text", None)
    chunks = split(text) if split else split_sentences(text, max_chars=getattr(adapter, "speech_chunk_max_chars", 400))
    return chunks or [text]


_DECLARED_SPEECH = {"input", "model", "voice", "response_format", "speed", "stream", "stream_format",
                    "temperature", "top_p", "seed"}
_INSTRUCT_CLASSES = {"Qwen3TTSAdapter", "CosyVoice3Adapter", "OmniVoiceAdapter", "VoxCPM2Adapter"}
_CLONING_CLASSES = {"ChatterboxAdapter", "CosyVoice3Adapter", "FishS2ProAdapter", "OmniVoiceAdapter",
                    "Qwen3TTSAdapter", "VoxCPM2Adapter"}


def _expected_mk(cls: str, body: dict, index: int) -> dict:
    """Expected ``model_kwargs`` for chunk ``index`` of ``body`` on ``cls``."""
    mk = {k: v for k, v in body.items() if k not in _DECLARED_SPEECH and k != "sentence_chunking"}
    if cls in _INSTRUCT_CLASSES:
        inst = mk.pop("instructions", None)
        if inst:
            mk.setdefault("instruct", inst)
    if cls in _CLONING_CLASSES and not mk.get("ref_audio"):
        mk.pop("ref_audio", None)
    if cls == "FishS2ProAdapter" and not mk.get("ref_audio"):
        mk.pop("ref_text", None)
    if "voice" in body and body["voice"] is not None:
        voice = body["voice"]
        if cls == "OmniVoiceAdapter":
            if mk.get("instruct") is None:
                mk["instruct"] = voice
            mk.pop("voice", None)
        elif cls == "CosyVoice3Adapter":
            if voice:
                mk.setdefault("voice", voice)
        elif cls != "VoxCPM2Adapter":
            mk["voice"] = voice
    if cls == "Qwen3OmniAdapter":
        if "temperature" in body and body["temperature"] is not None:
            mk.setdefault("talker_temperature", body["temperature"])
        if "top_p" in body and body["top_p"] is not None:
            mk.setdefault("talker_top_p", body["top_p"])
    elif cls not in {"KokoroAdapter", "OmniVoiceAdapter", "VoxCPM2Adapter"}:
        if "temperature" in body and body["temperature"] is not None:
            mk.setdefault("temperature", body["temperature"])
        if "top_p" in body and body["top_p"] is not None:
            mk.setdefault("top_p", body["top_p"])
    if "seed" in body and body["seed"] is not None:
        mk.setdefault("seed", int(body["seed"]))
    if "speed" in body:
        speed = body["speed"]
        mk.setdefault("speed", None if speed is None else float(speed))
    if index > 0 and isinstance(mk.get("seed"), int) and not isinstance(mk["seed"], bool):
        mk["seed"] = offset_seed(mk["seed"], index)
    return mk


def _sentence(i: int) -> str:
    return f"This is sentence {i}, which the model reads aloud at an even pace."


LONG = " ".join(_sentence(i) for i in range(14))  # past Qwen3-TTS's 600 characters

SPEECH_CASES = {
    "benchmark": {"model": "qwen3_tts_1p7b", "input": "The quick brown fox jumps over the lazy dog.",
                  "voice": "ryan", "language": "English", "response_format": "wav"},
    "all-fields": {"input": "Привет, 世界. ¿Qué tal?", "voice": "vivian", "language": "Auto",
                   "instructions": "Speak slowly.", "temperature": 0.6, "top_p": 0.85, "seed": 11,
                   "speed": 1.5, "top_k": 30, "repetition_penalty": 1.05, "code_predictor_top_k": 40,
                   "non_streaming_mode": False, "max_output_tokens": 512, "ref_text": "unused",
                   "x_vector_only_mode": True, "response_format": "pcm"},
    "instruct-wins": {"input": "Hi.", "instructions": "calm", "instruct": "bright", "speed": None},
    "empty-fields": {"input": "Hi.", "instructions": "", "ref_audio": "", "voice": "", "response_format": ""},
    # strings where flex deserialization coerces declared fields; temperature and top_p are passed on as sent
    "strings": {"input": "Hi.", "seed": "7", "speed": "2", "stream": "false"},
    "chunked": {"input": LONG, "seed": 9223372036854775806, "voice": "ryan"},
    "unchunked": {"input": LONG, "seed": 5, "sentence_chunking": False},
    "forced-short": {"input": "  Hello there.  ", "sentence_chunking": True, "seed": 1},
    "forced-cjk": {"input": "海は広い。" * 90 + "Done!", "sentence_chunking": True},
    # U+0897 sits on an even cut: it is a mark in newer Unicode tables but
    # unassigned in the pinned UCD 15.0.0 table (see unicode_marks.py / unicode_marks.rs).
    "mark-on-an-even-cut": {"input": "a" * 267 + "\u0897" + "b" * 533, "sentence_chunking": True},
    # OpenAI's own streaming switch, which its SDK (and LiveKit's TTS plugin)
    # sends instead of ``stream``: it streams on its own, and ``"sse"`` wraps
    # the bytes in ``speech.audio.delta`` events. An explicit ``null`` is "not sent".
    "stream-format-sse": {"input": "Hi there, friend.", "voice": "ryan", "stream_format": "sse"},
    "stream-format-sse-pcm": {"input": LONG, "stream_format": "sse", "response_format": "pcm", "seed": 3},
    "stream-format-audio": {"input": "Hi.", "voice": "ryan", "stream_format": "audio"},
    "stream-format-audio-pcm": {"input": LONG, "stream_format": "audio", "response_format": "pcm"},
    "stream-format-null": {"input": "Hi.", "stream_format": None},
}


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("case", sorted(SPEECH_CASES))
@pytest.mark.parametrize("cls", SPEECH_CLASSES)
def test_speech_submits_and_answers_every_adapter_and_case(cls, case, stream):
    model = _model_of(cls)
    adapter = ADAPTER_REGISTRY[model]
    body = {**SPEECH_CASES[case], "stream": stream} if case != "strings" else SPEECH_CASES[case]
    stub = _RustSpeechStub()
    with _model_stack(model, stub) as (port, _upload):
        status, ctype, cache_control, data, submits = _rust_answer(port, stub, body)

    assert status == 200, (cls, case, stream, data)
    fmt = (body.get("response_format") or "wav").lower()
    sf = body.get("stream_format")
    req_stream = False if case == "strings" else stream
    is_streaming = req_stream or (sf in ("audio", "sse") and fmt in ("wav", "pcm"))
    is_sse = is_streaming and sf == "sse"

    expected_ctype = SSE_TYPE if is_sse else ("audio/pcm" if fmt == "pcm" else "audio/wav")
    assert ctype == expected_ctype
    assert cache_control == ("no-cache" if is_streaming else None)

    pieces = _plan_pieces(adapter, body)
    expected_out = ["text", "audio"] if cls == "Qwen3OmniAdapter" else ["audio"]
    expected_rids = ["speech-*"] if len(pieces) == 1 else [f"speech-*-{i}" for i in range(len(pieces))]
    assert submits == [
        {
            "rid": expected_rids[i],
            "text": piece,
            "in": ["text"],
            "out": expected_out,
            "mk": _expected_mk(cls, body, i),
            "files": None,
            "streaming": is_streaming,
        }
        for i, piece in enumerate(pieces)
    ]

    pcm_chunks = [chunk for piece in pieces for chunk in _piece_pcm_chunks(piece)]
    all_pcm = b"".join(pcm_chunks)
    if is_sse:
        expected_chunks = ([STREAMING_WAV_HEADER] if fmt == "wav" else []) + pcm_chunks
        expected_events = [
            {"type": "speech.audio.delta", "audio": base64.b64encode(c).decode("ascii")}
            for c in expected_chunks
        ] + [{"type": "speech.audio.done"}]
        assert _sse_body(data) == expected_events
    elif fmt == "pcm":
        assert data == all_pcm
    elif is_streaming:
        assert data == STREAMING_WAV_HEADER + all_pcm
    else:
        assert data == _wav_header(len(all_pcm)) + all_pcm


def test_a_long_qwen3_tts_input_goes_out_as_pieces_with_offset_seeds():
    """A long Qwen3-TTS input splits into ordered pieces with 64-bit wrapping seeds."""
    body = {**SPEECH_CASES["chunked"], "stream": True}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        status, _, _, _, submits = _rust_answer(port, stub, body)
    assert status == 200
    assert [s["rid"] for s in submits] == [f"speech-*-{i}" for i in range(len(submits))]
    assert len(submits) == 3
    assert [s["mk"]["seed"] for s in submits] == [2**63 - 2, 2**63 - 1, -(2**63)]
    assert " ".join(s["text"] for s in submits) == LONG


# case -> (model, body, expected_status, expected_type, expected_message_substring, submits_empty)
REFUSALS = {
    "stream-mp3": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream": True, "response_format": "MP3"},
        400, "invalid_request_error", "response_format 'mp3' cannot be streamed by this server; use one of: wav, pcm",
        True,
    ),
    "stream-flac-orpheus": (
        "orpheus", {"input": "Hi.", "stream": True, "response_format": "flac"},
        400, "invalid_request_error", "response_format 'flac' cannot be streamed by this server; use one of: wav, pcm",
        True,
    ),
    "too-many-pieces": (
        "qwen3_tts_1p7b", {"input": " ".join(_sentence(i) for i in range(200))},
        400, "invalid_request_error", "sentence chunks; at most 32 are allowed", True,
    ),
    "forced-too-many": (
        "orpheus", {"input": " ".join(_sentence(i) for i in range(200)), "sentence_chunking": "yes", "stream": True},
        400, "invalid_request_error", "sentence chunks; at most 32 are allowed", True,
    ),
    "engine-refusal-stream": (
        "qwen3_tts_1p7b", {"input": "please refuse", "stream": True},
        400, "invalid_request_error", "input refused by the model", False,
    ),
    "engine-refusal": (
        "qwen3_tts_1p7b", {"input": "please refuse"},
        400, "invalid_request_error", "input refused by the model", False,
    ),
    # stream_format takes "audio" and "sse"; anything else is refused before any
    # work: a string quoted with Python-style repr, any other JSON type named.
    "stream-format-wav": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": "wav"},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got 'wav'", True,
    ),
    "stream-format-case": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": "SSE"},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got 'SSE'", True,
    ),
    "stream-format-empty": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": ""},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got ''", True,
    ),
    "stream-format-true": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": True},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a boolean", True,
    ),
    "stream-format-false": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": False},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a boolean", True,
    ),
    "stream-format-zero": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": 0},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-negative-zero": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": -0.0},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-int": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": 1},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-bigint": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": 2**63},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-float": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": 1e-5},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-float-big": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": 1e16},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got a number", True,
    ),
    "stream-format-list": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream_format": ["sse", 1, None]},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got an array", True,
    ),
    "stream-format-quote": (
        "orpheus", {"input": "Hi.", "stream_format": "it's"},
        400, "invalid_request_error", "stream_format must be 'audio' or 'sse', got \"it's\"", True,
    ),
    # a format no stream carries is still refused as a stream when `stream` asks
    # for one, whatever stream_format says
    "stream-sse-mp3": (
        "qwen3_tts_1p7b", {"input": "Hi.", "stream": True, "stream_format": "sse", "response_format": "mp3"},
        400, "invalid_request_error", "response_format 'mp3' cannot be streamed by this server; use one of: wav, pcm",
        True,
    ),
    "second-piece-refused": (
        "qwen3_tts_1p7b", {"input": LONG + " Now refuse this one."},
        400, "invalid_request_error", "input refused by the model", False,
    ),
    "no-speech": (
        "qwen3_5_0.8b", {"input": "Hi."},
        404, "invalid_request_error", "Model 'qwen3_5_0.8b' does not support this endpoint", True,
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_speech_refusals_return_expected_status_and_error(case):
    model, body, want_status, want_type, want_msg, want_empty = REFUSALS[case]
    stub = _RustSpeechStub()
    with _model_stack(model, stub) as (port, _upload):
        status, data = _post(port, "/v1/audio/speech", body)
    assert status == want_status, (case, status, data)
    err = json.loads(data)["error"]
    assert err["type"] == want_type
    assert err["code"] == want_status
    assert want_msg in err["message"], err["message"]
    if want_empty:
        assert stub.submitted == []
    else:
        assert stub.submitted


def test_without_libsndfile_a_compressed_format_is_refused():
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub, env={LIBSNDFILE_ENV: ""}) as (port, _upload):
        mp3 = _post(port, "/v1/audio/speech", {"input": "Hi.", "response_format": "mp3"})
    message = "response_format 'mp3' cannot be produced by this server; use one of: wav, pcm"
    assert (mp3[0], json.loads(mp3[1])["error"]["message"]) == (400, message)
    assert stub.submitted == []


@pytest.mark.parametrize("fmt", ["mp3", "flac", "opus", "MP3"])
@pytest.mark.parametrize("case", ["benchmark", "chunked"])
def test_a_compressed_speech_encodes_valid_audio(case, fmt):
    """mstar-server encodes compressed speech with libsndfile into a valid
    container readable by ``soundfile``."""
    libsndfile = soundfile_library()
    if libsndfile is None:
        pytest.skip("soundfile is not installed")
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    model = "qwen3_tts_1p7b"
    body = {**SPEECH_CASES[case], "response_format": fmt, "stream": False}
    stub = _RustSpeechStub()
    with _model_stack(model, stub, env={LIBSNDFILE_ENV: libsndfile}) as (port, _upload):
        status, ctype, cache_control, data, submits = _rust_answer(port, stub, body)
    norm = fmt.lower()
    assert status == 200, data
    assert cache_control is None
    assert ctype == {"mp3": "audio/mpeg", "flac": "audio/flac", "opus": "audio/ogg"}[norm]
    if norm == "flac":
        assert data.startswith(b"fLaC")
    elif norm == "opus":
        assert data.startswith(b"OggS")
    else:
        assert data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    pieces = _plan_pieces(ADAPTER_REGISTRY[model], body)
    all_pcm = b"".join(c for p in pieces for c in _piece_pcm_chunks(p))
    expected_pcm = np.frombuffer(all_pcm, dtype="<i2")
    expected_frames = len(expected_pcm)
    if norm == "flac":
        samples, sample_rate = sf.read(io.BytesIO(data), dtype="int16")
        assert sample_rate == 24000
        assert len(samples) == expected_frames
        np.testing.assert_array_equal(samples, expected_pcm)
    else:
        samples, sample_rate = sf.read(io.BytesIO(data), dtype="float32")
        assert len(samples) > 0
        if norm == "mp3":
            assert sample_rate == 24000
        else:
            assert sample_rate in (24000, 48000)
        expected_out_frames = expected_frames * sample_rate / 24000
        assert abs(len(samples) - expected_out_frames) <= 0.15 * sample_rate
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        assert rms > 0.05
    assert len(submits) == len(pieces)
    assert all(not s["streaming"] for s in submits)


@pytest.mark.parametrize("fmt", ["wav", "pcm"])
@pytest.mark.parametrize("text", ["Short.", LONG], ids=["one-piece", "three-pieces"])
def test_a_streamed_speech_is_framed_chunk_by_chunk(text, fmt):
    """The WAV header, then one HTTP chunk per audio chunk of each piece, in order."""
    body = {"input": text, "stream": True, "response_format": fmt, "voice": "ryan"}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        status, headers, chunks = _http(port, body)
    pieces = _plan_pieces(ADAPTER_REGISTRY["qwen3_tts_1p7b"], body)
    expected = ([STREAMING_WAV_HEADER] if fmt == "wav" else []) + [
        c for p in pieces for c in _piece_pcm_chunks(p)
    ]
    assert status == 200
    assert headers.get("content-type") == ("audio/wav" if fmt == "wav" else "audio/pcm")
    assert headers.get("cache-control") == "no-cache"
    assert chunks == expected
    assert len(chunks) == 2 * len(stub.submitted) + (fmt == "wav")
    if fmt == "wav":
        assert chunks[0] == STREAMING_WAV_HEADER


@pytest.mark.parametrize("fmt", ["wav", "pcm"])
@pytest.mark.parametrize("text", ["Short.", LONG], ids=["one-piece", "three-pieces"])
def test_an_sse_speech_stream_is_framed_event_by_event(text, fmt):
    """``stream_format="sse"``: one ``speech.audio.delta`` per piece the raw
    stream writes (the open-ended WAV header among them, which is a piece of its
    own), then ``speech.audio.done``, each its own HTTP chunk."""
    body = {"input": text, "stream_format": "sse", "response_format": fmt, "voice": "ryan"}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        status, headers, chunks = _http(port, body)
    assert (status, headers.get("content-type"), headers.get("cache-control")) == (200, SSE_TYPE, "no-cache")
    events = _sse_pieces(chunks)
    pieces = _plan_pieces(ADAPTER_REGISTRY["qwen3_tts_1p7b"], body)
    expected_raw = ([STREAMING_WAV_HEADER] if fmt == "wav" else []) + [
        c for p in pieces for c in _piece_pcm_chunks(p)
    ]
    assert events == [
        {"type": "speech.audio.delta", "audio": base64.b64encode(c).decode("ascii")}
        for c in expected_raw
    ] + [{"type": "speech.audio.done"}]
    assert b"".join(base64.b64decode(e["audio"]) for e in events[:-1]) == b"".join(expected_raw)


def test_an_sse_speech_stream_ends_a_failure_with_an_in_band_error_event():
    """A refusal on a later piece arrives after the 200, so the stream ends
    with an ``error`` event and no ``speech.audio.done``."""
    body = {"input": LONG + " Now please refuse this one.", "stream_format": "sse"}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        status, headers, chunks = _http(port, body)
    assert (status, headers.get("content-type"), headers.get("cache-control")) == (200, SSE_TYPE, "no-cache")
    events = _sse_pieces(chunks)
    pieces = _plan_pieces(ADAPTER_REGISTRY["qwen3_tts_1p7b"], body)
    refused_at = next(i for i, p in enumerate(pieces) if "refuse" in p)
    expected_raw = [STREAMING_WAV_HEADER] + [c for p in pieces[:refused_at] for c in _piece_pcm_chunks(p)]
    assert events[:-1] == [
        {"type": "speech.audio.delta", "audio": base64.b64encode(c).decode("ascii")}
        for c in expected_raw
    ]
    assert events[-1] == {"type": "error", "error": {
        "message": "input refused by the model", "type": "invalid_request_error", "code": 400}}
    assert not any(e["type"] == "speech.audio.done" for e in events)


@pytest.mark.parametrize("sf", ["audio", "sse"])
def test_stream_format_does_not_stream_a_compressed_container(sf):
    """``stream_format`` forces a stream only for a format that can be streamed,
    so the OpenAI SDK's default mp3 still answers as one whole body; an explicit
    ``stream: true`` is refused with ``cannot be streamed``."""
    plain = {"input": "Hi.", "response_format": "mp3"}
    switched, streamed = {**plain, "stream_format": sf}, {**plain, "stream": True}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        was_plain, was_switched, was_streamed = [_rust_answer(port, stub, b) for b in (plain, switched, streamed)]
    assert was_switched == was_plain, "stream_format changed a compressed answer"
    assert was_switched[2] is None, "a streamed answer would set Cache-Control"
    if was_switched[0] == 200:  # libsndfile is loaded for mp3
        assert was_switched[4] and all(not s["streaming"] for s in was_switched[4])
    else:  # no encoder, refused before any engine work
        assert was_switched[0] == 400
        assert "cannot be streamed" not in json.loads(was_switched[3])["error"]["message"]
        assert was_switched[4] == []
    assert was_streamed[0] == 400
    assert json.loads(was_streamed[3]) == {"error": {
        "message": "response_format 'mp3' cannot be streamed by this server; use one of: wav, pcm",
        "type": "invalid_request_error",
        "code": 400,
    }}
    assert was_streamed[4] == []


def test_stream_format_is_not_forwarded_as_a_model_kwarg():
    """``SpeechRequest`` declares ``stream_format``, so it never lands in the
    flattened ``extra`` that becomes ``model_kwargs``."""
    body = {"input": "Hi.", "stream_format": "sse", "voice": "ryan", "seed": 4, "top_k": 30}
    stub = _RustSpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        status, ctype, cache_control, _, submits = _rust_answer(port, stub, body)
    assert (status, ctype, cache_control) == (200, SSE_TYPE, "no-cache")
    assert submits and all(s["streaming"] for s in submits)
    assert all("stream_format" not in s["mk"] for s in submits)
    assert [s["mk"] for s in submits] == [{"seed": 4, "top_k": 30, "voice": "ryan"}]


def test_split_sentences_matches_python_on_random_long_inputs():
    """Piece texts over inputs built from the splitter's edge cases: terminators
    with and without closers, CJK ends, paragraph breaks, clause marks, runs
    with no spaces, combining marks, and Python's whitespace (U+001C and U+00A0)."""
    words = ["word", "longerword", "3.5", "end.", 'quote."', "aside!)", "really?'", "semi;", "海は広い。",
             "質問？", "clause,", "colon:", "，中文", "\n\n", "\n \t\n", "\u00a0", "\u001c", "a\u0301b\u0301",
             "x" * 120, "é" * 450, "e\u0301" * 300, "Done.”", "  "]
    rng = random.Random(1234)
    texts = []
    while len(texts) < 120:
        text = " ".join(rng.choice(words) for _ in range(rng.randint(30, 150)))
        if len(text.strip()) > 400:
            texts.append(text)
    stub = _RustSpeechStub()
    with _model_stack("orpheus", stub) as (port, _upload):
        for text in texts:
            stub.submitted.clear()
            status, data = _post(port, "/v1/audio/speech", {"input": text, "sentence_chunking": True})
            want = split_sentences(text, max_chars=ADAPTER_REGISTRY["orpheus"].speech_chunk_max_chars)
            if len(want) > 32:
                assert (status, json.loads(data)["error"]["message"]) == (
                    400, f"input splits into {len(want)} sentence chunks; at most 32 are allowed")
                continue
            assert status == 200
            assert [s["text"] for s in stub.submitted] == want, text


@pytest.mark.parametrize("script", ["chinese", "other"])
def test_cosyvoice3_cuts_long_text_as_its_python_adapter_does(script):
    """CosyVoice3 splits by its own rules (``split_speech_text``): Chinese as the
    reference's ``split_paragraph``, re-cut at commas past 300 characters, and
    other text by an estimate of its tokens."""
    model = _model_of("CosyVoice3Adapter")
    adapter = ADAPTER_REGISTRY[model]
    chinese = ["今天天气很好。", "我们去公园吧！", "你觉得呢？", "第一；第二：", "苹果、香蕉、", "他说：“好的。”",
               "价格是3.5元。", "没有标点的长句子" * 9, "这是一个逗号，", "Hello world. ", "数字123，", "\n\n", " ",
               "”", "。。", "a" * 90]
    other = ["안녕하세요. ", "こんにちは。", "Привет, мир! ", "The price is 3.5 dollars. ", "Really?", "end; ",
             "ok, ", "x" * 130, "é" * 200, "Done.” ", "\n\n", "  "]
    words = chinese if script == "chinese" else other
    rng = random.Random(7 if script == "chinese" else 8)
    texts = []
    while len(texts) < 80:
        text = "".join(rng.choice(words) for _ in range(rng.randint(10, 80)))
        if len(text) >= 81 and (script == "other" or any("\u4e00" <= c <= "\u9fff" for c in text)):
            texts.append(text)
    stub = _RustSpeechStub()
    with _model_stack(model, stub) as (port, _upload):
        for text in texts:
            stub.submitted.clear()
            status, data = _post(port, "/v1/audio/speech", {"input": text})
            want = adapter.split_speech_text(text) or [text]
            if len(want) > 32:
                assert (status, json.loads(data)["error"]["message"]) == (
                    400, f"input splits into {len(want)} sentence chunks; at most 32 are allowed")
                continue
            assert status == 200, data
            assert [s["text"] for s in stub.submitted] == want, text


# ── voice cloning: ref_audio ────────────────────────────────────────────────

def _wav(seconds: float, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(seconds * rate))
    return buf.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# case -> (builder, expected_wav_bytes_if_valid_or_None, expected_error_substring_if_refused)
CLONES = {
    "data-url": (lambda: f"data:audio/wav;base64,{_b64(_wav(2))}", lambda: _wav(2), None),
    "bare": (lambda: _b64(_wav(2)), lambda: _wav(2), None),
    "bare-unpadded": (lambda: _b64(_wav(2.0001)).rstrip("="), lambda: _wav(2.0001), None),
    "not-audio": (
        lambda: f"data:audio/wav;base64,{_b64(b'no audio here')}", None,
        "ref_audio must be audio the model can decode",
    ),
    "bare-server-path": (
        lambda: _b64(b"/etc/passwd"), None,
        "server file paths are refused",
    ),
    "too-long": (
        lambda: f"data:audio/wav;base64,{_b64(_wav(61))}", None,
        "or shorter",
    ),
    "below-8-khz": (
        lambda: f"data:audio/wav;base64,{_b64(_wav(2, rate=4000))}", None,
        "ref_audio must be audio the model can decode",
    ),
    "not-a-string": (
        lambda: 7, None,
        "ref_audio must be a data URL or base64 string, got int",
    ),
}


def _with_bytes(submits: list[dict]) -> list[dict]:
    """Submits with each uploaded file's bytes in place of its path."""
    return [{**s, "files": {m: [Path(p).read_bytes() for p in ps] for m, ps in (s["files"] or {}).items()}}
            for s in submits]


CLONING = ["ChatterboxAdapter", "CosyVoice3Adapter", "FishS2ProAdapter", "OmniVoiceAdapter",
           "Qwen3TTSAdapter", "VoxCPM2Adapter"]


@pytest.mark.parametrize("case", sorted(CLONES))
@pytest.mark.parametrize("cls", CLONING)
def test_voice_clip_is_accepted_or_refused(cls, case):
    """mstar-server saves the clip and checks it with the model's loader
    (``check_saved_ref_audio``) before anything is submitted, forwarding the
    exact uploaded bytes on valid clips and refusing invalid ones with 400."""
    pytest.importorskip("soundfile")
    if cls in ("ChatterboxAdapter", "OmniVoiceAdapter"):
        pytest.importorskip("torchcodec")  # their loader falls back to FFmpeg
    model = _model_of(cls)
    ref_fn, expected_wav_fn, expected_err = CLONES[case]
    body = {"input": "Hi.", "voice": "ryan", "ref_audio": ref_fn()}
    stub = _RustSpeechStub()
    with _model_stack(model, stub) as (port, upload):
        stub.upload_dir = upload
        status, headers, data = _http(port, body)
        rust_submits = _with_bytes(_rust_submits(stub.submitted))
    rust_body = b"".join(data)
    if expected_err is not None:
        assert status == 400, (cls, case, rust_body)
        err = json.loads(rust_body)["error"]
        assert err["type"] == "invalid_request_error"
        assert err["code"] == 400
        assert expected_err in err["message"], err["message"]
        assert rust_submits == []
        return
    assert status == 200, rust_body
    assert headers.get("content-type") == "audio/wav"
    expected_pcm = b"".join(_piece_pcm_chunks("Hi."))
    assert rust_body == _wav_header(len(expected_pcm)) + expected_pcm
    assert len(rust_submits) == 1
    sub = rust_submits[0]
    assert sub["in"] == (["audio", "text"] if cls == "Qwen3TTSAdapter" else ["text", "audio"])
    assert sub["out"] == ["audio"]
    assert sub["files"] == {"audio": [expected_wav_fn()]}
    assert "ref_audio" not in sub["mk"]


@pytest.mark.parametrize(
    "empty_chunks",
    [
        [],
        [_Chunk("audio", b"")],
        [_Chunk("text", b"spoken only")],
    ],
    ids=["no-chunks", "empty-audio", "text-only"],
)
def test_empty_speech_reply_returns_500_instead_of_200(empty_chunks):
    """A speech piece that completes without PCM bytes must fail with HTTP 500
    (or an in-band error on a later chunked piece), never a silent HTTP 200."""
    import asyncio
    import threading

    class _EmptySpeechStub(_StubAPIServer):
        def __init__(self):
            super().__init__()
            self.release_empty: threading.Event | None = None

        async def iter_result_chunks(self, request_id):
            text = self.texts.get(request_id) or ""
            if "empty-piece" in text:
                if self.release_empty is not None:
                    await asyncio.to_thread(self.release_empty.wait, 10)
                for c in empty_chunks:
                    yield c
                return
            for c in _audio(text):
                yield c

    stub = _EmptySpeechStub()
    with _model_stack("qwen3_tts_1p7b", stub) as (port, _upload):
        for body in (
            {"input": "empty-piece", "response_format": "wav", "stream": False},
            {"input": "empty-piece", "response_format": "pcm", "stream": False},
            {"input": "empty-piece", "response_format": "wav", "stream": True},
            {"input": "empty-piece", "response_format": "pcm", "stream": True},
            {"input": "empty-piece", "response_format": "wav", "stream_format": "sse"},
            {"input": "empty-piece", "response_format": "pcm", "stream_format": "sse"},
        ):
            status, headers, data = _http(port, body)
            assert status == 500, (body, status, headers, data)
            assert json.loads(b"".join(data)) == {
                "error": {"message": "model produced no audio", "type": "server_error", "code": 500}
            }

        # Multi-piece: earlier pieces produce audio, a later piece produces none.
        multi = LONG + " Now trigger empty-piece."
        pieces = _plan_pieces(ADAPTER_REGISTRY["qwen3_tts_1p7b"], {"input": multi})
        empty_at = next(i for i, p in enumerate(pieces) if "empty-piece" in p)
        assert empty_at > 0
        expected_prefix_chunks = [c for p in pieces[:empty_at] for c in _piece_pcm_chunks(p)]
        expected_prefix_pcm = b"".join(expected_prefix_chunks)

        status, _, data = _http(port, {"input": multi, "stream": False})
        assert status == 500, (status, data)
        assert json.loads(b"".join(data))["error"]["message"] == "model produced no audio"

        status, headers, chunks = _http(port, {"input": multi, "stream_format": "sse"})
        assert (status, headers.get("content-type")) == (200, SSE_TYPE)
        events = _sse_pieces(chunks)
        assert events[:-1] == [
            {"type": "speech.audio.delta", "audio": base64.b64encode(c).decode("ascii")}
            for c in [STREAMING_WAV_HEADER, *expected_prefix_chunks]
        ]
        assert events[-1] == {
            "type": "error",
            "error": {"message": "model produced no audio", "type": "server_error", "code": 500},
        }
        assert not any(e["type"] == "speech.audio.done" for e in events)

        # Raw streamed transfer: gate the empty piece until the client receives
        # piece 0's PCM so hyper flushes headers + PCM before the body error
        # aborts the chunked transfer without a terminal 0\r\n\r\n.
        stub.release_empty = threading.Event()
        payload = json.dumps({"input": multi, "response_format": "pcm", "stream": True}).encode()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
                sock.sendall(
                    b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                    b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload
                )
                raw = b""
                while b"\r\n\r\n" not in raw:
                    part = sock.recv(65536)
                    assert part, f"connection closed before headers: {raw!r}"
                    raw += part
                head, rest = raw.split(b"\r\n\r\n", 1)
                lines = head.decode().split("\r\n")
                raw_headers = {k.lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:])}
                assert lines[0].startswith("HTTP/1.1 200 ")
                assert raw_headers.get("content-type") == "audio/pcm"
                assert raw_headers.get("transfer-encoding") == "chunked"

                received_pcm = bytearray()
                while len(received_pcm) < len(expected_prefix_pcm):
                    while b"\r\n" not in rest:
                        part = sock.recv(65536)
                        assert part, f"closed before prefix PCM arrived: {bytes(received_pcm)!r}"
                        rest += part
                    size_line, after = rest.split(b"\r\n", 1)
                    n = int(size_line, 16)
                    assert n > 0, f"unexpected clean EOF before empty piece: {bytes(received_pcm)!r}"
                    while len(after) < n + 2:
                        part = sock.recv(65536)
                        assert part, f"truncated mid-chunk: {after!r}"
                        after += part
                    received_pcm.extend(after[:n])
                    rest = after[n + 2:]

                assert bytes(received_pcm) == expected_prefix_pcm
                stub.release_empty.set()

                tail = bytearray(rest)
                while part := sock.recv(65536):
                    tail.extend(part)
                assert not bytes(tail).endswith(b"0\r\n\r\n"), f"raw stream ended cleanly: {bytes(tail)!r}"
        finally:
            stub.release_empty.set()
            stub.release_empty = None
