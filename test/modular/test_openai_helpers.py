"""Pure-Python unit tests for OpenAI helper modules and adapters.

Covers ``audio_windows``, ``media_io.split_windows``, ``media_io.StreamResampler``,
``realtime_events``, and the Whisper / Higgs-Audio / Chatterbox adapters without
any Python web framework.
"""

from __future__ import annotations

import base64
import tracemalloc
from pathlib import Path

import pytest

from mstar.api_server import media_io
from mstar.api_server.openai import audio_windows, realtime_events

# ---------------------------------------------------------------------------
# audio_windows.WindowPlanner / plan_windows
# ---------------------------------------------------------------------------


def test_cleanup_while_a_thread_cuts_leaves_no_files(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")

    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16_000 * 75, dtype="float32"), 16_000)
    planner = audio_windows.WindowPlanner(str(path), 30.0, tmp_path)
    write = audio_windows.media_io.write_wav

    def disconnect_after_a_window(*args, **kwargs):
        # a client disconnect runs the request's cleanup while the thread cuts on
        out = write(*args, **kwargs)
        planner.cleanup()
        return out

    monkeypatch.setattr(audio_windows.media_io, "write_wav", disconnect_after_a_window)
    with pytest.raises(RuntimeError):
        planner.fixed()
    assert not list(tmp_path.iterdir())


def test_plan_windows_drops_a_tail_too_short_to_hold_speech(tmp_path):
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")

    path = tmp_path / "long.wav"
    # silence cuts at the boundary, leaving 10 ms that a model would refuse
    sf.write(path, np.zeros(16_000 * 60 + 160, dtype="float32"), 16_000)
    windows = audio_windows.plan_windows(str(path), 30.0, tmp_path)
    assert [round(w.duration, 3) for w in windows] == [30.0, 30.0]
    planner = audio_windows.WindowPlanner(str(path), 30.0, tmp_path)
    assert [round(w.duration, 3) for w in planner.fixed()] == [30.0, 30.0]


def test_plan_windows_cuts_only_bounded_models(tmp_path):
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")

    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16_000 * 75, dtype="float32"), 16_000)
    whole = audio_windows.plan_windows(str(path), None, tmp_path)
    assert len(whole) == 1 and whole[0].path == str(path) and whole[0].duration == pytest.approx(75.0)
    windows = audio_windows.plan_windows(str(path), 30.0, tmp_path)
    assert [w.offset for w in windows] == [0.0, 30.0, 60.0]
    assert [round(w.duration, 3) for w in windows] == [30.0, 30.0, 15.0]
    assert all(Path(w.path).exists() for w in windows)
    short = audio_windows.plan_windows(str(path), 80.0, tmp_path)
    assert len(short) == 1


def test_higgs_audio_windows_a_long_upload(tmp_path):
    """Higgs-Audio drops or repeats text on long audio; a long upload was sent whole, with a 200."""
    pytest.importorskip("pydantic")
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")
    from mstar.api_server.openai import adapters

    adapter = adapters.HiggsAudioAdapter()
    max_seconds = adapter.window_seconds or adapter.max_audio_seconds
    assert max_seconds is not None
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16_000 * 45, dtype="float32"), 16_000)
    assert len(audio_windows.WindowPlanner(str(path), max_seconds, tmp_path).fixed()) > 1


# ---------------------------------------------------------------------------
# media_io.split_windows / StreamResampler
# ---------------------------------------------------------------------------


def test_split_windows_cuts_at_the_quietest_point():
    np = pytest.importorskip("numpy")

    audio = np.ones(16_000 * 75, dtype="float32")
    audio[16_000 * 28 : 16_000 * 28 + 8_000] = 0.0  # a pause at 28.0-28.5 s
    pieces = media_io.split_windows(audio, 30.0, 16_000, search_seconds=2.0)
    assert [len(p) / 16_000 for p in pieces] == [28.5, 30.0, 16.5]
    assert sum(len(p) for p in pieces) == len(audio)
    fixed = media_io.split_windows(audio, 30.0, 16_000)
    assert [len(p) / 16_000 for p in fixed] == [30.0, 30.0, 15.0]


def test_stream_resampler_is_split_invariant_and_keeps_time():
    np = pytest.importorskip("numpy")
    from mstar.api_server.media_io import StreamResampler

    rng = np.random.default_rng(0)
    n = 24000 * 2 + 7
    x = (np.sin(2 * np.pi * 1000 * np.arange(n) / 24000) * 0.5).astype(np.float32)
    r = StreamResampler(24000, 16000)
    whole = np.concatenate([r.push(x), r.flush()])
    pieces, i = [], 0
    while i < n:
        step = int(rng.integers(1, 700))
        pieces.append(r.push(x[i : i + step]))
        i += step
    pieces.append(r.flush())
    assert whole.size == -(-n * 2 // 3)
    assert np.array_equal(np.concatenate(pieces), whole)
    exact = np.sin(2 * np.pi * 1000 * np.arange(whole.size) / 16000) * 0.5
    assert np.abs(whole[50:-50] - exact[50:-50]).max() < 1e-4
    # above the 8 kHz Nyquist of the output: filtered, not folded back
    for hz in (8250, 10000):  # just past the Nyquist folds to just under it
        alias = np.sin(2 * np.pi * hz * np.arange(n) / 24000).astype(np.float32)
        out = np.concatenate([r.push(alias), r.flush()])
        assert np.sqrt((out[100:-100] ** 2).mean()) < 1e-3, hz


# ---------------------------------------------------------------------------
# realtime_events
# ---------------------------------------------------------------------------


def test_whitespace_in_base64_costs_memory_linear_in_the_payload():
    """A frame of short base64 pieces between spaces is decoded without a
    Python object per piece, so a client cannot turn one large frame into
    hundreds of megabytes; non-ASCII is refused like any non-base64."""
    payload = "AAAA " * 200_000  # 1 MB
    tracemalloc.start()
    try:
        raw = realtime_events.decode_base64(payload)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(raw) == 600_000 and raw == b"\x00" * 600_000
    assert peak < 5_000_000, peak
    with pytest.raises(ValueError):
        realtime_events.decode_base64("AAAA\u00a0AAAA")


def test_decode_base64_accepts_wrapped_lines_and_rejects_bad_input():
    wrapped = base64.encodebytes(b"hello realtime audio").decode("ascii")
    assert realtime_events.decode_base64(wrapped) == b"hello realtime audio"
    assert realtime_events.decode_base64(" \t\r\n" + wrapped + "\v\f") == b"hello realtime audio"
    with pytest.raises(ValueError):
        realtime_events.decode_base64("not!base64")
    with pytest.raises(AttributeError):
        realtime_events.decode_base64(123)  # type: ignore[arg-type]


def test_realtime_event_builders():
    ev1 = realtime_events.server_event("session.created", session={"id": "s1"})
    ev2 = realtime_events.server_event("session.created", session={"id": "s1"})
    assert ev1["type"] == "session.created" and ev1["session"] == {"id": "s1"}
    assert ev1["event_id"].startswith("event_") and ev1["event_id"] != ev2["event_id"]

    err_plain = realtime_events.error_event("bad audio")
    assert err_plain["type"] == "error"
    assert err_plain["error"] == {"type": "invalid_request_error", "message": "bad audio"}

    err_coded = realtime_events.error_event("nope", kind="server_error", code="unsupported")
    assert err_coded["error"] == {"type": "server_error", "message": "nope", "code": "unsupported"}

    resp = realtime_events.response_object("resp_1", "in_progress", ["audio"])
    assert resp == {
        "id": "resp_1",
        "object": "realtime.response",
        "status": "in_progress",
        "output_modalities": ["audio"],
        "max_output_tokens": "inf",
        "output": [],
    }
    resp_failed = realtime_events.response_object(
        "resp_2",
        "failed",
        ["text"],
        output=[{"id": "item_1"}],
        status_details={"type": "failed", "error": {"message": "boom"}},
    )
    assert resp_failed["output"] == [{"id": "item_1"}]
    assert resp_failed["status_details"] == {"type": "failed", "error": {"message": "boom"}}

    ce = realtime_events.content_event("response.output_audio.delta", "resp_1", "item_1", delta="AAAA")
    assert ce["type"] == "response.output_audio.delta"
    assert ce["response_id"] == "resp_1" and ce["item_id"] == "item_1"
    assert ce["output_index"] == 0 and ce["content_index"] == 0 and ce["delta"] == "AAAA"
    assert ce["event_id"].startswith("event_")


# ---------------------------------------------------------------------------
# WhisperAdapter / HiggsAudioAdapter / ChatterboxAdapter / ADAPTER_REGISTRY
# ---------------------------------------------------------------------------


def test_whisper_request_maps_openai_fields():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    req = TranscriptionRequest(
        model="whisper_large",
        language="de",
        prompt="Guten Tag",
        temperature=0.2,
        seed=3,
        response_format="json",
    )
    sa = adapters.WhisperAdapter().transcription_to_request(req, "/tmp/a.wav")
    assert sa.file_paths == {"audio": ["/tmp/a.wav"]}
    assert sa.input_modalities == ["audio", "text"] and sa.output_modalities == ["text"]
    assert sa.text == ""
    assert sa.model_kwargs == {"language": "de", "initial_prompt": "Guten Tag", "temperature": 0.2, "seed": 3}


def test_whisper_parse_lifts_language_and_segments():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    req = TranscriptionRequest(response_format="verbose_json")
    raw = "<|en|><|0.00|> Hello there.<|1.50|><|1.50|> How are you?<|3.20|>"
    t = adapters.WhisperAdapter().parse_transcript(raw, req)
    assert t.language == "en"
    assert t.text == "Hello there. How are you?"
    assert t.segments == [
        {"start": 0.0, "end": 1.5, "text": "Hello there.", "id": 0},
        {"start": 1.5, "end": 3.2, "text": "How are you?", "id": 1},
    ]


def test_whisper_parse_plain_text_and_forced_language():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    req = TranscriptionRequest(language="fr")
    t = adapters.WhisperAdapter().parse_transcript(" Bonjour tout le monde ", req)
    assert t.text == "Bonjour tout le monde" and t.language == "fr" and t.segments == []


def test_whisper_parse_keeps_text_of_an_unterminated_segment():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    req = TranscriptionRequest()
    t = adapters.WhisperAdapter().parse_transcript("<|en|><|0.00|> cut off", req)
    assert t.text == "cut off" and t.segments == []


def test_whisper_stream_text_hides_control_tokens():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters

    ad = adapters.WhisperAdapter()
    assert ad.stream_text("<|en|>") == ""
    assert ad.stream_text("<|en|><|0.00|> Hello") == " Hello"
    assert ad.stream_text("<|en|><|0.00|> Hello world") == " Hello world"


def test_whisper_stream_text_holds_back_a_split_control_token():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters

    ad = adapters.WhisperAdapter()
    assert ad.stream_text("<|e") == ""
    assert ad.stream_text("<|en|><|0.00|> Hi<") == " Hi"
    assert ad.stream_text("<|en|><|0.00|> Hi<|1.0") == " Hi"
    assert ad.stream_text("<|en|><|0.00|> Hi<|1.00|>") == " Hi"


def test_whisper_words_follow_the_transcript_after_the_marker():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    ad = adapters.WhisperAdapter()
    req = TranscriptionRequest(
        model="whisper_large",
        response_format="verbose_json",
        timestamp_granularities=["word"],
    )
    raw = (
        "<|en|><|0.00|> Hello there.<|1.20|>"
        "<|startoflm|><|0.02|>Hello<|0.60|><|0.60|>there.<|1.18|>"
    )
    t = ad.parse_transcript(raw, req)
    assert t.text == "Hello there." and t.language == "en"
    assert [(s["start"], s["end"], s["text"]) for s in t.segments] == [(0.0, 1.2, "Hello there.")]
    assert t.words == [
        {"word": "Hello", "start": 0.02, "end": 0.6},
        {"word": "there.", "start": 0.6, "end": 1.18},
    ]
    assert not t.unfinished
    # streaming clients never see the timings
    assert ad.stream_text(raw) == " Hello there."


def test_higgs_request_uses_prompt_as_instruction():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    req = TranscriptionRequest(prompt="Transcribe verbatim.", language="en")
    sa = adapters.HiggsAudioAdapter().transcription_to_request(req, "/tmp/a.wav")
    assert sa.text == "Transcribe verbatim."
    assert "initial_prompt" not in sa.model_kwargs and sa.model_kwargs["language"] == "en"


@pytest.mark.parametrize("name", ["whisper_large", "qwen3_asr"])
def test_asr_models_cut_a_long_upload_unless_asked_not_to(name):
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters

    adapter = adapters.ADAPTER_REGISTRY[name]
    assert adapter.long_form == "parallel"
    assert (adapter.window_seconds or adapter.max_audio_seconds) == 30.0


@pytest.mark.parametrize(
    "ref,message",
    [
        ("/etc/passwd", "server file paths are refused"),
        ("file:///etc/passwd", "server file paths are refused"),
        (123, "got int"),
        ({"url": "x"}, "got dict"),
    ],
)
def test_chatterbox_adapter_refuses_a_bad_ref_audio(ref, message, tmp_path):
    # refused as a client error (ValueError) before anything is opened
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import SpeechRequest

    req = SpeechRequest.model_validate({"model": "chatterbox", "input": "hi", "ref_audio": ref})
    with pytest.raises(ValueError, match=message):
        adapters.ChatterboxAdapter().speech_to_request(req, tmp_path)
