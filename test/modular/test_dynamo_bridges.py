"""Unit tests for the Dynamo request bridges (body translation and the
realtime event translation against a seam double — no server, no Dynamo
runtime). The registration mapping tests skip when the ai-dynamo bindings
aren't installed."""

import asyncio
import base64
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mstar.api_server.errors import APIError
from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, Qwen3_5Adapter
from mstar.api_server.openai.protocol import ImageGenerationRequest, SpeechRequest, VideoGenerationRequest
from mstar.integrations.dynamo.bridges import (
    TENSOR_SPECS,
    RealtimeBridge,
    RequestBridge,
    TensorBridge,
    _BadRequestError,
    _clean,
    _image_body,
    _speech_body,
    _video_body,
    get_tensor_spec,
)

PNG_1X1 = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
    "QVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_clean_strips_bookkeeping_keeps_knobs():
    body = _clean({
        "messages": [], "top_k": 5, "repetition_penalty": 1.1,
        "routing": {}, "nvext": {"seed": 1}, "stop_conditions": {}, "user": "u",
    })
    assert "messages" in body and body["top_k"] == 5 and body["repetition_penalty"] == 1.1
    assert not {"routing", "nvext", "stop_conditions", "user"} & body.keys()


def test_clean_keeps_ignore_eos_flowing_to_model_kwargs():
    # Models read ignore_eos from model_kwargs (benchmark parity), so it
    # must survive cleaning and reach model_kwargs through the adapter.
    from mstar.api_server.openai.protocol import ChatCompletionRequest

    body = _clean({"messages": [], "ignore_eos": True, "min_tokens": 5})
    assert body["ignore_eos"] is True and "min_tokens" not in body

    req = ChatCompletionRequest.model_validate(
        {"messages": [{"role": "user", "content": "hi"}], "ignore_eos": True}
    )
    args = ADAPTER_REGISTRY["qwen3_omni"].chat_to_request(req, None)
    assert args.model_kwargs["ignore_eos"] is True


def test_image_body_flattens_nvext_and_rejects_url():
    body = _image_body({
        "prompt": "x", "model": "m", "size": "512x512",
        "nvext": {"seed": 3, "guidance_scale": 5.0},
    })
    assert body["seed"] == 3 and body["guidance_scale"] == 5.0 and body["size"] == "512x512"
    # a null response_format is the default, not a str the request model refuses
    ImageGenerationRequest.model_validate(_image_body({"prompt": "x", "response_format": None}))
    with pytest.raises(ValueError, match="b64_json"):
        _image_body({"prompt": "x", "response_format": "url"})


def test_video_body_derives_num_frames_from_seconds():
    body = _video_body({
        "prompt": "x", "model": "m", "seconds": 2, "nvext": {"fps": 16},
    })
    assert body["num_frames"] == 32 and body["fps"] == 16
    assert "seconds" not in body


def test_video_body_explicit_num_frames_wins():
    body = _video_body({
        "prompt": "x", "seconds": 10, "nvext": {"fps": 16, "num_frames": 8},
    })
    assert body["num_frames"] == 8


def test_video_body_reference_and_no_leakage():
    body = _video_body({
        "prompt": "x", "input_reference": PNG_1X1, "stream": False,
        "output_format": "mp4", "user": "u",
    })
    assert body["image"] == PNG_1X1
    assert not {"input_reference", "stream", "output_format", "user"} & body.keys()
    with pytest.raises(ValueError, match="b64_json"):
        _video_body({"prompt": "x", "response_format": "url"})
    with pytest.raises(ValueError, match="output_format"):
        _video_body({"prompt": "x", "output_format": "mjpeg"})


def test_video_body_through_cosmos3_adapter():
    body = _video_body({
        "prompt": "a fox", "model": "m", "size": "832x480", "seconds": 2,
        "nvext": {"fps": 16, "num_inference_steps": 20, "seed": 7},
    })
    req = VideoGenerationRequest.model_validate(body)
    args = ADAPTER_REGISTRY["cosmos3"].video_to_request(req, None)
    assert args.output_modalities == ["video"]
    assert args.model_kwargs["num_frames"] == 32
    assert args.model_kwargs["size"] == "832x480"
    assert args.model_kwargs["num_inference_steps"] == 20


def test_video_body_through_wan22_adapter_splits_size():
    body = _video_body({"prompt": "x", "size": "832x480", "nvext": {"num_frames": 49}})
    req = VideoGenerationRequest.model_validate(body)
    args = ADAPTER_REGISTRY["wan22"].video_to_request(req, None)
    assert args.model_kwargs["width"] == 832 and args.model_kwargs["height"] == 480


def test_speech_body_codec_survives_and_url_rejected():
    body = _speech_body({
        "input": "hi", "model": "m", "voice": "tara",
        "response_format": "MP3", "data_source": "b64_json",
    })
    assert body["response_format"] == "mp3" and "data_source" not in body
    req = SpeechRequest.model_validate(body)
    args = ADAPTER_REGISTRY["orpheus"].speech_to_request(req, None)
    assert args.text == "hi" and args.model_kwargs["voice"] == "tara"
    with pytest.raises(ValueError, match="media store"):
        _speech_body({"input": "x", "data_source": "url"})


def test_model_type_mapping():
    pytest.importorskip("dynamo.llm")
    from mstar.api_server.openai.adapters import get_adapter
    from mstar.integrations.dynamo.worker import _model_type

    # The pyo3 ModelType has no __eq__; compare the flag-set string form.
    assert str(_model_type(get_adapter("bagel"))) == "chat,images"
    assert str(_model_type(get_adapter("orpheus"))) == "audios"
    assert str(_model_type(get_adapter("qwen3_omni"))) == "chat,audios"
    # cosmos3's video surface registers on its own endpoint, not in this mask
    assert str(_model_type(get_adapter("cosmos3"))) == "images"
    assert get_adapter("cosmos3").supports_videos


def test_an_asr_model_registers_a_transcriptions_endpoint(tmp_path):
    pytest.importorskip("dynamo.llm")
    from mstar.integrations.dynamo.worker import _surfaces

    (surface,) = _surfaces(SimpleNamespace(upload_dir=tmp_path), "whisper_large", "whisper")
    assert surface.suffix == "_transcriptions"
    assert str(surface.model_type) == "transcriptions"
    assert surface.handler.__func__ is RequestBridge.transcriptions
    assert not surface.bidirectional


def test_every_model_with_an_adapter_surface_registers(tmp_path):
    """A model whose only surface the worker doesn't register would exit after
    loading, as the ASR models did."""
    pytest.importorskip("dynamo.llm")
    from mstar.integrations.dynamo.worker import _surfaces

    flags = ("supports_chat", "supports_speech", "supports_images", "supports_videos",
             "supports_realtime", "supports_transcriptions")
    for name, adapter in ADAPTER_REGISTRY.items():
        if any(getattr(adapter, flag, False) for flag in flags):
            assert _surfaces(SimpleNamespace(upload_dir=tmp_path), name, name), name
    # the models served before keep the surfaces they had
    for name, suffixes in {"qwen3_omni": ["", "_realtime"], "cosmos3": ["", "_videos"],
                           "orpheus": [""], "pi05": ["_tensor"]}.items():
        surfaces = _surfaces(SimpleNamespace(upload_dir=tmp_path), name, name)
        assert [s.suffix for s in surfaces] == suffixes, name


def test_realtime_surface_flags():
    # Realtime registers on its own bidirectional endpoint, gated by the flag.
    assert ADAPTER_REGISTRY["qwen3_omni"].supports_realtime
    assert not ADAPTER_REGISTRY["orpheus"].supports_realtime
    assert not ADAPTER_REGISTRY["bagel"].supports_realtime


# ----------------------------------------------------------------------
# realtime bridge (seam double; no engine)
# ----------------------------------------------------------------------

PCM = b"\x00\x10" * 200  # 200 PCM16 samples


class _Ctx:
    def __init__(self):
        self.stopped = False

    def is_stopped(self):
        return self.stopped


class _FakeRealtimeServer:
    """Seam double: records submits, streams scripted chunks, records aborts.
    Optionally flips ``stop_ctx.stopped`` after ``stop_after`` chunks."""

    def __init__(self, chunks, upload_dir, stop_ctx=None, stop_after=None):
        self.chunks = chunks
        self.upload_dir = Path(upload_dir)
        self.model = None
        self.submitted = []
        self.aborted = []
        self._stop_ctx = stop_ctx
        self._stop_after = stop_after

    def submit_request(self, **kwargs):
        self.submitted.append(kwargs)
        return kwargs.get("request_id")

    async def iter_result_chunks(self, request_id):
        for i, chunk in enumerate(self.chunks):
            yield chunk
            if self._stop_ctx is not None and i + 1 == self._stop_after:
                self._stop_ctx.stopped = True

    def abort_request(self, request_id):
        self.aborted.append(request_id)


async def _client_events(items):
    for item in items:
        yield item


def _run_connection(server, events):
    bridge = RealtimeBridge(server, ADAPTER_REGISTRY["qwen3_omni"], "q3o")
    ctx = server._stop_ctx or _Ctx()

    async def collect():
        out = []
        async for event in bridge.generate(_client_events(events), ctx):
            out.append(event)
        return out

    return asyncio.run(collect())


def _chunk(modality, data):
    return SimpleNamespace(modality=modality, data=data, metadata={})


class _AsyncCtx(_Ctx):
    """Context double with the killed-or-stopped future the runtime provides."""

    def __init__(self, fire_after=0.01):
        super().__init__()
        self.fire_after = fire_after
        self.killed = False

    def is_killed(self):
        return self.killed

    async def _fire(self):
        await asyncio.sleep(self.fire_after)
        self.killed = True
        return True

    def async_killed_or_stopped(self):
        return asyncio.ensure_future(self._fire())


class _BlockingServer(_FakeRealtimeServer):
    """Server double whose result stream never emits — a media request
    mid-generation."""

    async def iter_result_chunks(self, request_id):
        await asyncio.Event().wait()
        yield  # pragma: no cover


def test_realtime_full_turn(tmp_path):
    server = _FakeRealtimeServer([
        _chunk("text", b"hello"),
        _chunk("audio", b"\x01\x02\x03\x04"),
        _chunk("text", b""),  # the end token decodes to nothing: no delta
    ], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {
            "type": "realtime", "model": "q3o",
            "audio": {"output": {"voice": "cherry"}},
        }},
        {"type": "input_audio_buffer.append",
         "audio": base64.b64encode(PCM).decode("ascii")},
        {"type": "input_audio_buffer.commit"},
    ])

    assert [e["type"] for e in out] == [
        "session.updated",
        "input_audio_buffer.committed",
        "response.created",
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.done",
    ]
    audio_delta = next(e for e in out if e["type"] == "response.output_audio.delta")
    assert base64.b64decode(audio_delta["delta"]) == b"\x01\x02\x03\x04"
    assert out[-1]["response"]["status"] == "completed"
    # Every content event carries the same response/item ids.
    rids = {e["response_id"] for e in out if "response_id" in e}
    assert rids == {out[-1]["response"]["id"]}

    # The submit is chat-shaped: the committed buffer landed as a WAV file,
    # speech output was requested, and the session voice mapped through.
    sub = server.submitted[0]
    assert sub["input_modalities"] == ["audio"]
    assert sub["output_modalities"] == ["text", "audio"]
    assert sub["model_kwargs"]["voice"] == "cherry"
    wav = Path(sub["file_paths"]["audio"][0]).read_bytes()
    assert wav[:4] == b"RIFF" and PCM in wav
    assert server.aborted  # release runs even on clean completion


def _committed_pcm(server) -> list[bytes]:
    out = []
    for sub in server.submitted:
        with wave.open(sub["file_paths"]["audio"][0], "rb") as wf:
            out.append(wf.readframes(wf.getnframes()))
    return out


def _append(raw: bytes) -> dict:
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(raw).decode("ascii")}


def test_realtime_joins_samples_split_across_appends(tmp_path):
    """Odd-length appends (a byte stream forwarded as it is read) are joined,
    not dropped; a commit takes whole samples and the byte of a sample split
    across it starts the next turn."""
    server = _FakeRealtimeServer([_chunk("text", b"ok")], tmp_path)
    tone = (np.sin(np.arange(4800) * 0.05) * 8000).astype("<i2").tobytes()
    first, second = tone[:4800], tone[4800:]
    events = [{"type": "session.update", "session": {"type": "realtime", "model": "q3o"}}]
    events += [_append(first[:-1][i:i + 1001]) for i in range(0, len(first) - 1, 1001)]
    events += [_append(first[-1:] + second[:1]), {"type": "input_audio_buffer.commit"}]
    events += [_append(second[1:]), {"type": "input_audio_buffer.commit"}]
    out = _run_connection(server, events)
    assert [e["type"] for e in out].count("input_audio_buffer.committed") == 2
    assert "error" not in [e["type"] for e in out]
    assert _committed_pcm(server) == [first, second]


@pytest.mark.parametrize("audio", ["%%%", None])
def test_realtime_malformed_append_is_a_client_error(tmp_path, audio):
    server = _FakeRealtimeServer([_chunk("text", b"ok")], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o"}},
        {"type": "input_audio_buffer.append", "audio": audio},
        _append(PCM),
        {"type": "input_audio_buffer.commit"},
    ])
    assert out[1]["type"] == "error" and out[1]["error"]["code"] == "invalid_audio"
    assert _committed_pcm(server) == [PCM]


def test_realtime_line_wrapped_base64_is_accepted(tmp_path):
    """``base64.encodebytes`` wraps lines every 76 characters, as main accepted."""
    server = _FakeRealtimeServer([_chunk("text", b"ok")], tmp_path)
    tone = (np.sin(np.arange(1600) * 0.05) * 8000).astype("<i2").tobytes()
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o"}},
        {"type": "input_audio_buffer.append", "audio": base64.encodebytes(tone).decode("ascii")},
        {"type": "input_audio_buffer.commit"},
    ])
    assert "error" not in [e["type"] for e in out]
    assert _committed_pcm(server) == [tone]


def test_realtime_empty_commit_errors(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o"}},
        {"type": "input_audio_buffer.commit"},
    ])
    assert [e["type"] for e in out] == ["session.updated", "error"]
    assert out[1]["error"]["code"] == "input_audio_buffer_commit_empty"
    assert not server.submitted


def test_realtime_text_only_session(tmp_path):
    server = _FakeRealtimeServer([
        _chunk("text", b"a"),
        _chunk("text", b"b"),
    ], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {
            "type": "realtime", "model": "q3o", "output_modalities": ["text"],
        }},
        {"type": "input_audio_buffer.append",
         "audio": base64.b64encode(PCM).decode("ascii")},
        {"type": "input_audio_buffer.commit"},
    ])
    types = [e["type"] for e in out]
    assert types == [
        "session.updated",
        "input_audio_buffer.committed",
        "response.created",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.done",
    ]
    assert next(e for e in out if e["type"] == "response.output_text.done")["text"] == "ab"
    assert out[-1]["response"]["output_modalities"] == ["text"]
    assert server.submitted[0]["output_modalities"] == ["text"]


def test_realtime_bad_input_is_survivable(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    out = _run_connection(server, [
        # Non-PCM input format: error event, session stays usable.
        {"type": "session.update", "session": {
            "type": "realtime", "model": "q3o",
            "audio": {"input": {"format": {"type": "audio/pcmu"}}},
        }},
        # Half a sample: nothing whole to commit yet.
        {"type": "input_audio_buffer.append",
         "audio": base64.b64encode(b"\x00").decode("ascii")},
        {"type": "input_audio_buffer.commit"},
    ])
    types = [e["type"] for e in out]
    assert types == ["error", "session.updated", "error"]
    assert out[0]["error"]["code"] == "unsupported_audio_format"
    assert out[2]["error"]["code"] == "input_audio_buffer_commit_empty"
    assert not server.submitted


def test_realtime_stop_mid_turn(tmp_path):
    ctx = _Ctx()
    server = _FakeRealtimeServer([
        _chunk("text", b"partial"),
        _chunk("audio", b"\x01\x02"),
    ], tmp_path, stop_ctx=ctx, stop_after=1)
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o"}},
        {"type": "input_audio_buffer.append",
         "audio": base64.b64encode(PCM).decode("ascii")},
        {"type": "input_audio_buffer.commit"},
    ])
    types = [e["type"] for e in out]
    # The first chunk made it out; the turn then observed the stop and
    # claimed no completed response.
    assert "response.output_audio_transcript.delta" in types
    assert "response.done" not in types
    assert server.aborted


def test_realtime_turn_aborts_on_dropped_socket(tmp_path):
    # A dropped socket flips is_killed, not is_stopped. The turn must abort
    # instead of generating to completion into a queue nobody reads.
    server = _BlockingServer([], tmp_path)
    ctx = _AsyncCtx()
    bridge = RealtimeBridge(server, ADAPTER_REGISTRY["qwen3_omni"], "q3o")

    async def collect():
        out = []
        async for event in bridge.generate(_client_events([
            {"type": "input_audio_buffer.append",
             "audio": base64.b64encode(PCM).decode("ascii")},
            {"type": "input_audio_buffer.commit"},
        ]), ctx):
            out.append(event)
        return out

    async def run():
        return await asyncio.wait_for(collect(), timeout=5)

    out = asyncio.run(run())
    types = [e["type"] for e in out]
    assert "response.created" in types
    assert "response.done" not in types
    assert server.aborted


def test_realtime_session_validates_pcm_rate(tmp_path):
    # audio/pcm at a rate other than 24 kHz would silently play back wrong;
    # reject it up front. 24000 (and an absent rate) stay accepted.
    server = _FakeRealtimeServer([], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {
            "type": "realtime", "model": "q3o",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}},
        }},
        {"type": "session.update", "session": {
            "type": "realtime", "model": "q3o",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}},
        }},
    ])
    errors = [e for e in out if e["type"] == "error"]
    assert len(errors) == 1
    assert "24000" in errors[0]["error"]["message"]
    assert [e["type"] for e in out].count("session.updated") == 2


# ----------------------------------------------------------------------
# request bridge (seam double; no engine)
# ----------------------------------------------------------------------

def test_chat_forces_text_only_output(tmp_path):
    server = _FakeRealtimeServer([
        _chunk("text", b"hi"),
        _chunk("audio", b"\x00\x01"),
    ], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["qwen3_omni"], "q3o")

    async def run():
        return [out async for out in bridge.generate({
            "messages": [{"role": "user", "content": "hello"}],
            "modalities": ["text", "audio"],
        }, _Ctx())]

    out = asyncio.run(run())
    # Dynamo chat deltas cannot carry audio: the request is coerced to
    # text-only before the engine runs, and stray non-text chunks drop
    # without erroring the stream.
    assert server.submitted[0]["output_modalities"] == ["text"]
    contents = [o["choices"][0]["delta"].get("content") for o in out]
    assert "hi" in contents
    assert out[-1]["choices"][0]["finish_reason"] == "stop"


def test_chat_reaches_the_server_with_its_prompt_parts(tmp_path):
    """Without them the model plans from the layout alone: one user turn."""
    server = _FakeRealtimeServer([_chunk("text", b"hi")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["qwen3_omni"], "q3o")

    async def run():
        return [out async for out in bridge.generate({"messages": [
            {"role": "user", "content": "Name a color."},
            {"role": "assistant", "content": "Blue."},
            {"role": "user", "content": "Another."},
        ]}, _Ctx())]

    asyncio.run(run())
    parts = server.submitted[0].get("prompt_parts") or []
    assert [(p.role, p.text) for p in parts] == [
        ("user", "Name a color."), ("assistant", "Blue."), ("user", "Another."),
    ], "the bridge dropped the prompt parts, so the chat reaches the model as one user turn"


def _chat_through_bridge(server, fields, adapter=ADAPTER_REGISTRY["qwen3_omni"]):
    bridge = RequestBridge(server, adapter, "q3o")

    async def run():
        return [out async for out in bridge.generate({
            "messages": [{"role": "user", "content": "Weather in Paris?"}], **fields,
        }, _Ctx())]

    return asyncio.run(run())


TOOLS_REFUSED = "tool calling is not supported for this model"


@pytest.mark.parametrize(("fields", "message"), [
    ({"tools": [{"type": "function", "function": {"name": "get_weather"}}]}, TOOLS_REFUSED),
    ({"tool_choice": "required"}, TOOLS_REFUSED),
    ({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, TOOLS_REFUSED),
    ({"presence_penalty": 0.5}, "presence_penalty is not supported"),
    ({"response_format": {"type": "json_object"}},
     "response_format needs constrained decoding; only {'type': 'text'} is served"),
], ids=["tools", "required", "named", "penalty", "json"])
@pytest.mark.parametrize("model", ["qwen3_omni", "glm52"])
def test_a_chat_that_asks_for_an_unserved_field_is_a_400_with_the_adapters_message(tmp_path, fields, message, model):
    """Stripped before the adapter, the fields left a chat that ran and ignored them.
    The bridge parses no call out of a reply, so GLM's adapter, which serves them, is refused too.

    Dynamo sends the client the text of a refusal raised as its ``InvalidArgument``.
    """
    server = _FakeRealtimeServer([_chunk("text", b"hi")], tmp_path)
    # the worker's APIServer refuses at startup a GLM that names no prompt limit (GlmChatAdapter.check_model)
    server.model = SimpleNamespace(prompt_limit=lambda: 4096)
    with pytest.raises(_BadRequestError) as refused:
        _chat_through_bridge(server, fields, ADAPTER_REGISTRY[model])
    assert str(refused.value) == message, "the client gets a 400 without the adapter's own message"
    assert not server.submitted, "the chat reached the model, which ignores the field"


@pytest.mark.parametrize("model", ["qwen3_omni", "glm52"])
def test_a_chat_with_a_stop_string_is_a_400(tmp_path, model):
    """The bridge streams the model's text as it comes and applies no stop string, so it
    refuses a chat that sends one, whichever adapter serves the model."""
    server = _FakeRealtimeServer([_chunk("text", b"hi")], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        _chat_through_bridge(server, {"stop": ["\n"]}, ADAPTER_REGISTRY[model])
    assert str(refused.value) == "stop is not supported on this endpoint"
    assert not server.submitted


def test_the_chat_fields_clients_send_by_default_reach_the_model(tmp_path):
    server = _FakeRealtimeServer([_chunk("text", b"hi")], tmp_path)
    _chat_through_bridge(server, {"tools": [], "tool_choice": "auto", "presence_penalty": 0, "logprobs": False,
                                  "response_format": None})
    assert server.submitted, "a client's default chat fields refused a plain chat"


def test_a_chat_s_template_kwargs_reach_the_model(tmp_path):
    """Dynamo forwards a client's chat_template_kwargs as chat_template_args (its serde
    alias), which was stripped: Qwen3.5 and Cosmos3-Edge thought whatever the client asked."""
    server = _FakeRealtimeServer([_chunk("text", b"hi")], tmp_path)
    _chat_through_bridge(server, {"chat_template_args": {"enable_thinking": False}}, adapter=Qwen3_5Adapter())
    assert server.submitted[0]["model_kwargs"]["enable_thinking"] is False


def test_images_cancel_before_first_chunk(tmp_path):
    # Media requests emit nothing until nearly done; a client that goes
    # away mid-generation must still cancel promptly.
    server = _BlockingServer([], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["bagel"], "bagel")

    async def run():
        return await bridge._images({"prompt": "a cat", "model": "bagel"}, _AsyncCtx())

    with pytest.raises(RuntimeError, match="cancelled"):
        asyncio.run(run())
    assert server.aborted


def test_images_n_follows_native_seed_contract(tmp_path):
    # n engine requests, image i seeded seed + i — the create_images
    # contract, so image 0 matches the same request with n=1.
    server = _FakeRealtimeServer([_chunk("image", b"png-bytes")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["bagel"], "bagel")

    async def run():
        return await bridge._images(
            {"prompt": "a cat", "model": "bagel", "n": 3, "nvext": {"seed": 7}},
            _Ctx())

    result = asyncio.run(run())
    seeds = [s["model_kwargs"].get("seed") for s in server.submitted]
    assert seeds == [7, 8, 9]
    assert len(result["data"]) == 3

    server.submitted.clear()
    unseeded = asyncio.run(bridge._images(
        {"prompt": "a cat", "model": "bagel", "n": 2}, _Ctx()))
    assert [s["model_kwargs"].get("seed") for s in server.submitted] == [None, None]
    assert len(unseeded["data"]) == 2


@pytest.mark.parametrize("n", [0, -1, 11])
def test_images_n_outside_one_to_the_cap_is_400_before_submit(tmp_path, monkeypatch, n):
    monkeypatch.delenv("MSTAR_MAX_IMAGES_PER_REQUEST", raising=False)
    server = _FakeRealtimeServer([_chunk("image", b"png-bytes")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["bagel"], "bagel")
    with pytest.raises(_BadRequestError) as refused:
        asyncio.run(bridge._images({"prompt": "a cat", "model": "bagel", "n": n}, _Ctx()))
    assert str(refused.value) == f"n must be between 1 and 10, got {n}"
    assert not server.submitted


def test_images_edit_carries_declared_seed(tmp_path):
    # seed is a declared request field, so model_extra never carries it; the
    # edit path must hand it to the adapter explicitly.
    server = _FakeRealtimeServer([_chunk("image", b"png-bytes")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["bagel"], "bagel")
    ref = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()

    async def run():
        return await bridge._images(
            {"prompt": "make it night", "model": "bagel",
             "input_reference": ref, "nvext": {"seed": 5}},
            _Ctx())

    result = asyncio.run(run())
    assert len(server.submitted) == 1
    submit = server.submitted[0]
    assert submit["model_kwargs"].get("seed") == 5
    assert submit["file_paths"]["image"]
    assert len(result["data"]) == 1


def test_images_edit_refuses_n_it_would_drop(tmp_path):
    """An edit is one engine request, so n=2 came back as one image."""
    server = _FakeRealtimeServer([_chunk("image", b"png-bytes")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["bagel"], "bagel")
    ref = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
    with pytest.raises(_BadRequestError) as refused:
        asyncio.run(bridge._images(
            {"prompt": "make it night", "model": "bagel", "input_reference": ref, "n": 2}, _Ctx()))
    assert str(refused.value) == "n=2: this route returns one result per request"
    assert not server.submitted
    assert not list(tmp_path.iterdir())  # refused before the reference image is saved


def test_videos_refuse_n_they_would_drop(tmp_path):
    """A video request is one engine request, so n=2 came back as one video."""
    server = _FakeRealtimeServer([_chunk("video", b"mp4")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5")
    async def drain():
        return [r async for r in bridge.videos({"prompt": "x", "model": "ltx2_5", "n": 2}, _Ctx())]

    with pytest.raises(_BadRequestError) as refused:
        asyncio.run(drain())
    assert str(refused.value) == "n=2: this route returns one result per request"
    assert not server.submitted


def _speech_refusal(bridge):
    return asyncio.run(bridge._speech({"input": "hi", "model": "orpheus", "data_source": "url"}, _Ctx()))


def _video_refusal(bridge):
    async def drain():
        return [r async for r in bridge.videos({"prompt": "x", "model": "ltx2_5", "output_format": "webm"}, _Ctx())]
    return asyncio.run(drain())


def _body_refusal(bridge):
    async def drain():
        return [r async for r in bridge.generate({"model": "orpheus"}, _Ctx())]
    return asyncio.run(drain())


@pytest.mark.parametrize("model,refuse,message", [
    ("orpheus", _speech_refusal, "data_source 'url' needs a media store; use 'b64_json'"),
    ("ltx2_5", _video_refusal, "unsupported output_format 'webm'; only 'mp4'"),
    ("orpheus", _body_refusal, "request has none of 'messages' (chat), 'input' (speech), 'prompt' (images)"),
])
def test_a_request_refused_before_submit_is_a_400_with_its_text(tmp_path, model, refuse, message):
    """Dynamo shows the client a handler's error text only for its ``InvalidArgument``,
    which ``_BadRequestError`` is when the dynamo extra is installed; a plain
    ``ValueError`` reaches the client as "Invalid request"."""
    server = _FakeRealtimeServer([_chunk("audio", b"\x00\x00")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY[model], model)
    with pytest.raises(_BadRequestError) as refused:
        refuse(bridge)
    assert str(refused.value) == message
    assert not server.submitted


def test_a_request_submit_request_refuses_is_a_400_with_its_text(tmp_path):
    """``submit_request`` checks generation kwargs before it queues the request."""
    server = _FakeRealtimeServer([], tmp_path)

    def refuse(**kwargs):
        raise ValueError("num_inference_steps must be an integer >= 1; got 0")
    server.submit_request = refuse
    bridge = RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5")

    async def drain():
        return [r async for r in bridge.videos({"prompt": "x", "model": "ltx2_5"}, _Ctx())]
    with pytest.raises(_BadRequestError) as refused:
        asyncio.run(drain())
    assert str(refused.value) == "num_inference_steps must be an integer >= 1; got 0"


@pytest.mark.parametrize("status,refused", [(400, True), (409, False), (503, False)])
def test_submit_request_s_400_api_error_is_a_refusal(tmp_path, status, refused):
    """``submit_request`` raises an ``APIError`` for an unknown LoRA adapter (400),
    a request id in use (409) and a failed engine (503); only the 400 is the client's."""
    server = _FakeRealtimeServer([], tmp_path)

    def refuse(**kwargs):
        raise APIError(status_code=status, detail="unknown LoRA adapter 'x'")
    server.submit_request = refuse
    bridge = RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5")

    async def drain():
        return [r async for r in bridge.videos({"prompt": "x", "model": "ltx2_5"}, _Ctx())]
    with pytest.raises(Exception) as failed:
        asyncio.run(drain())
    assert isinstance(failed.value, _BadRequestError) == refused
    if refused:
        assert str(failed.value) == "unknown LoRA adapter 'x'"


def test_a_refusal_s_server_paths_are_cut_to_base_names(tmp_path):
    """As on the native routes (``exception_status_text``)."""
    server = _FakeRealtimeServer([], tmp_path)

    def refuse(**kwargs):
        raise ValueError("cannot read '/srv/mstar/uploads/abc/frame.png'")
    server.submit_request = refuse
    bridge = RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5")

    async def drain():
        return [r async for r in bridge.videos({"prompt": "x", "model": "ltx2_5"}, _Ctx())]
    with pytest.raises(_BadRequestError) as refused:
        asyncio.run(drain())
    assert "/srv/mstar" not in str(refused.value) and "frame.png" in str(refused.value)


@pytest.mark.parametrize("model,run", [
    ("orpheus", lambda b: asyncio.run(b._speech({"input": "hi", "model": "orpheus"}, _Ctx()))),
    ("ltx2_5", lambda b: asyncio.run(_drain(b.videos({"prompt": "x", "model": "ltx2_5"}, _Ctx())))),
])
def test_an_engine_error_after_submit_stays_private(tmp_path, model, run):
    """A ``ValueError`` while the engine's results are read is the server's, not a
    refusal: its text can name internals."""
    server = _FakeRealtimeServer([], tmp_path)

    async def failing(request_id):
        raise ValueError("bad frame in /opt/mstar/cache/kernel.bin")
        yield
    server.iter_result_chunks = failing
    bridge = RequestBridge(server, ADAPTER_REGISTRY[model], model)
    with pytest.raises(ValueError) as failed:
        run(bridge)
    assert not isinstance(failed.value, _BadRequestError)
    assert server.submitted


async def _drain(stream):
    return [r async for r in stream]


def _error_chunk(text, status):
    return SimpleNamespace(modality="error", data=text.encode(), metadata={"status": status})


_CHAT = ("qwen3_omni", lambda b: asyncio.run(_drain(b.generate(
    {"messages": [{"role": "user", "content": "hi"}], "model": "q3o"}, _Ctx()))))
_SPEECH = ("orpheus", lambda b: asyncio.run(b._speech({"input": "hi", "model": "orpheus"}, _Ctx())))
_VIDEOS = ("ltx2_5", lambda b: asyncio.run(_drain(b.videos({"prompt": "x", "model": "ltx2_5"}, _Ctx()))))


@pytest.mark.parametrize("model,run", [_CHAT, _SPEECH, _VIDEOS], ids=["chat", "speech", "videos"])
def test_an_engine_s_400_error_chunk_is_a_refusal_with_its_text(tmp_path, model, run):
    """The data worker answers a prompt too long, or input its preprocessing refused,
    with an error chunk of status 400 whose text is meant for the client."""
    message = "Prompt too long: 9000 tokens exceeds max_seq_len 8192"
    server = _FakeRealtimeServer([_error_chunk(message, 400)], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        run(RequestBridge(server, ADAPTER_REGISTRY[model], model))
    assert str(refused.value) == message


@pytest.mark.parametrize("model,run", [_CHAT, _SPEECH, _VIDEOS], ids=["chat", "speech", "videos"])
@pytest.mark.parametrize("metadata", [{"status": 500}, {}], ids=["500", "no-status"])
def test_an_engine_s_other_error_chunks_stay_private(tmp_path, model, run, metadata):
    chunk = SimpleNamespace(modality="error", data=b"internal error (error id abc)", metadata=metadata)
    server = _FakeRealtimeServer([chunk], tmp_path)
    with pytest.raises(RuntimeError):
        run(RequestBridge(server, ADAPTER_REGISTRY[model], model))


def test_a_tensor_request_s_400_error_chunk_is_a_refusal(tmp_path):
    server = _FakeRealtimeServer([_error_chunk("state has 3 values; expected 8", 400)], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        _run_tensor(server, _pi05_request(_pi05_frames()))
    assert str(refused.value) == "state has 3 values; expected 8"


def test_a_type_error_before_submit_is_a_refusal_too(tmp_path, caplog):
    """The native routes refuse a ``TypeError`` from client input as a 400 too, logging its traceback."""
    server = _FakeRealtimeServer([], tmp_path)

    def refuse(**kwargs):
        raise TypeError("guidance_scale must be a number, got 'high'")
    server.submit_request = refuse
    with caplog.at_level("ERROR", logger="mstar.integrations.dynamo.bridges"):
        with pytest.raises(_BadRequestError) as refused:
            _VIDEOS[1](RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5"))
    assert str(refused.value) == "guidance_scale must be a number, got 'high'"
    assert any(r.exc_info is not None and "guidance_scale" in r.getMessage() for r in caplog.records)


def test_a_400_without_a_detail_is_refused_with_its_own_text(tmp_path):
    class _RefusedError(Exception):
        status_code = 400
        detail = None

    server = _FakeRealtimeServer([], tmp_path)

    def refuse(**kwargs):
        raise _RefusedError("unknown LoRA adapter 'x'")
    server.submit_request = refuse
    with pytest.raises(_BadRequestError) as refused:
        _VIDEOS[1](RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5"))
    assert str(refused.value) == "unknown LoRA adapter 'x'"


_ONE_TURN = [
    {"type": "session.update", "session": {"type": "realtime", "model": "q3o"}},
    {"type": "input_audio_buffer.append", "audio": base64.b64encode(PCM).decode("ascii")},
    {"type": "input_audio_buffer.commit"},
]


@pytest.mark.parametrize(
    "status,kind,message",
    [
        (400, "invalid_request_error", "bad input at foo.wav"),
        (500, "server_error", "generation failed"),
    ],
    ids=["400", "500"],
)
def test_a_realtime_turn_s_error_is_labeled_by_whose_it_is(tmp_path, status, kind, message):
    """A 400 keeps its scrubbed refusal text; a server error hides internal text."""
    server = _FakeRealtimeServer([_error_chunk("bad input at /srv/mstar/foo.wav", status)], tmp_path)
    out = _run_connection(server, _ONE_TURN)
    (error,) = [e for e in out if e["type"] == "error"]
    assert error["error"]["type"] == kind and error["error"]["message"] == message
    done = [e for e in out if e["type"] == "response.done"][-1]
    assert done["response"]["status_details"]["error"]["type"] == kind


@pytest.mark.parametrize("raised,kind,message", [
    (ValueError("instructions must be a string"), "invalid_request_error", "instructions must be a string"),
    (RuntimeError("tokenizer at /srv/mstar/tok failed"), "server_error", "building the utterance request failed"),
], ids=["refused", "failed"])
def test_a_realtime_utterance_that_cannot_be_built(tmp_path, monkeypatch, raised, kind, message):
    """A refusal keeps its text; a server failure's text, which can name internals, is
    not sent. Either way the session stays usable."""
    def build(self, session, pcm):
        raise raised
    monkeypatch.setattr(RealtimeBridge, "_utterance_args", build)
    server = _FakeRealtimeServer([], tmp_path)
    out = _run_connection(server, _ONE_TURN)
    (error,) = [e for e in out if e["type"] == "error"]
    assert error["error"] == {"type": kind, "message": message}
    assert not server.submitted


def test_videos_mux_the_audio_off_the_event_loop(tmp_path, monkeypatch):
    from mstar.api_server import media_io

    server = _FakeRealtimeServer([_chunk("video", b"mp4"), _chunk("audio", b"\x01\x00")], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["ltx2_5"], "ltx2_5")

    def fake_mux(video, audio, **kwargs):
        # ffmpeg can run for minutes: off the worker's event loop, which serves every other request
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return b"muxed"

    monkeypatch.setattr(media_io, "mux_mp4_with_pcm16", fake_mux)

    async def run():
        return [out async for out in bridge.videos({"prompt": "a dog barking", "model": "ltx2_5"}, _Ctx())]

    (out,) = asyncio.run(run())
    assert base64.b64decode(out["data"][0]["b64_json"]) == b"muxed"


# ----------------------------------------------------------------------
# tensor bridge (seam double; no engine)
# ----------------------------------------------------------------------

def _tensor(name, data_type, shape, values):
    return {
        "metadata": {"name": name, "data_type": data_type, "shape": shape},
        "data": {"data_type": data_type, "values": values},
    }


def _pi05_frames(cameras=2, h=4, w=5):
    n = cameras * h * w * 3
    return (np.arange(n, dtype=np.int64) % 251).astype(np.uint8).reshape(
        cameras, h, w, 3
    )


def _pi05_request(frames, prompt=b"pick up the block", state=None, req_id="req-1"):
    tensors = [
        _tensor("images", "Uint8", list(frames.shape), frames.flatten().tolist()),
        _tensor("prompt", "Bytes", [1], [list(prompt)]),
    ]
    if state is not None:
        tensors.append(_tensor("state", "Float32", [len(state)], state))
    return {"id": req_id, "model": "pi05", "parameters": {}, "tensors": tensors}


def _run_tensor(server, request, ctx=None):
    bridge = TensorBridge(server, TENSOR_SPECS["pi05"], "pi05")
    ctx = ctx or server._stop_ctx or _Ctx()

    async def collect():
        out = []
        async for response in bridge.generate(request, ctx):
            out.append(response)
        return out

    return asyncio.run(collect())


def test_tensor_spec_registry_and_config():
    assert get_tensor_spec("pi05") is TENSOR_SPECS["pi05"]
    assert get_tensor_spec("qwen3_omni") is None
    config = TENSOR_SPECS["pi05"].model_config("served-name")
    assert config["name"] == "served-name"
    assert [(t["name"], t["data_type"], t["shape"]) for t in config["inputs"]] == [
        ("images", "Uint8", [-1, -1, -1, 3]),
        ("state", "Float32", [-1]),
        ("prompt", "Bytes", [1]),
    ]
    assert config["outputs"] == [
        {"name": "actions", "data_type": "Float32", "shape": [-1, 32]},
    ]


def test_tensor_full_request(tmp_path):
    frames = _pi05_frames()
    state = [float(i) / 10 for i in range(32)]
    actions = (np.arange(50 * 32, dtype="<f4") / 100).reshape(50, 32)
    server = _FakeRealtimeServer([_chunk("action", actions.tobytes())], tmp_path)

    out = _run_tensor(server, _pi05_request(frames, state=state))

    assert len(out) == 1
    assert out[0]["id"] == "req-1" and out[0]["model"] == "pi05"
    (result,) = out[0]["tensors"]
    assert result["metadata"] == {
        "name": "actions", "data_type": "Float32", "shape": [50, 32],
    }
    got = np.array(result["data"]["values"], dtype="<f4").reshape(50, 32)
    assert np.array_equal(got, actions)

    sub = server.submitted[0]
    assert sub["text"] == "pick up the block"
    assert sub["input_modalities"] == ["image", "text"]
    assert sub["output_modalities"] == ["action"]
    assert sub["model_kwargs"]["robot_state"] == state
    paths = sub["file_paths"]["image"]
    assert len(paths) == 2
    from PIL import Image
    for i, path in enumerate(paths):
        assert np.array_equal(np.asarray(Image.open(path)), frames[i])
    assert server.aborted


def test_tensor_state_is_optional(tmp_path):
    server = _FakeRealtimeServer(
        [_chunk("action", np.zeros(32, dtype="<f4").tobytes())], tmp_path
    )
    out = _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)))
    assert out[0]["tensors"][0]["metadata"]["shape"] == [1, 32]
    assert "robot_state" not in server.submitted[0]["model_kwargs"]


@pytest.mark.parametrize("refused", [False, True])
def test_a_submit_schedules_its_uploads_for_cleanup(tmp_path, monkeypatch, refused):
    """The bridges save a request's media under upload_dir, and nothing past the
    submit deletes it, so each submit hands it to the deferred cleanup the
    native routes use, also when the server refuses it."""
    from mstar.api_server import media_io
    from mstar.api_server.openai.adapters import SubmitArgs
    from mstar.integrations.dynamo.bridges import _submit

    scheduled = []
    monkeypatch.setattr(media_io, "schedule_upload_cleanup", lambda paths, root: scheduled.append((paths, root)))

    class Server(_FakeRealtimeServer):
        def submit_request(self, **kwargs):
            super().submit_request(**kwargs)
            if refused:
                raise ValueError("refused")

    server = Server([], tmp_path)
    args = SubmitArgs(text="hi", file_paths={"image": [str(tmp_path / "a.png")]}, input_modalities=["image", "text"])
    if refused:
        with pytest.raises(_BadRequestError, match="refused"):
            _submit(server, args, "req")
    else:
        _submit(server, args, "req")
    assert server.submitted and scheduled == [(args.file_paths, server.upload_dir)]


def test_tensor_prompt_as_bytes(tmp_path):
    # The request-plane codec may deliver Bytes elements as byte strings
    # instead of int lists; both must decode.
    server = _FakeRealtimeServer(
        [_chunk("action", np.zeros(32, dtype="<f4").tobytes())], tmp_path
    )
    request = _pi05_request(_pi05_frames(cameras=1))
    request["tensors"][1]["data"]["values"] = [b"open the drawer"]
    _run_tensor(server, request)
    assert server.submitted[0]["text"] == "open the drawer"


def test_tensor_missing_inputs_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    request = {"id": "r", "model": "pi05", "tensors": [
        _tensor("prompt", "Bytes", [1], [list(b"x")]),
    ]}
    with pytest.raises(_BadRequestError, match="images"):
        _run_tensor(server, request)
    assert not server.submitted and not server.aborted


def test_tensor_bad_images_shape_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    request = _pi05_request(_pi05_frames(cameras=1))
    request["tensors"][0]["metadata"]["shape"] = [4, 5, 3]  # missing camera dim
    with pytest.raises(_BadRequestError, match="cameras"):
        _run_tensor(server, request)
    assert not server.submitted


def test_tensor_error_chunk_raises(tmp_path):
    server = _FakeRealtimeServer([_chunk("error", b"engine exploded")], tmp_path)
    with pytest.raises(RuntimeError, match="engine exploded"):
        _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)))
    assert server.aborted


def test_tensor_misaligned_action_bytes(tmp_path):
    server = _FakeRealtimeServer([_chunk("action", b"\x00" * 4)], tmp_path)
    with pytest.raises(ValueError, match="multiple of 32"):
        _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)))
    assert server.aborted


def test_tensor_no_output_raises(tmp_path):
    server = _FakeRealtimeServer([_chunk("text", b"stray")], tmp_path)
    with pytest.raises(RuntimeError, match="no tensor output"):
        _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)))
    assert server.aborted


def test_tensor_stop_before_output(tmp_path):
    ctx = _Ctx()
    server = _FakeRealtimeServer([
        _chunk("text", b"ignored"),
        _chunk("action", np.zeros(32, dtype="<f4").tobytes()),
    ], tmp_path, stop_ctx=ctx, stop_after=1)
    out = _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)))
    # Stopped after the first (non-action) chunk: no response, no
    # "no output" error — a cancel is not a failure — and the abort ran.
    assert out == []
    assert server.aborted


def test_tensor_cancel_before_first_chunk(tmp_path):
    server = _BlockingServer([], tmp_path)
    out = _run_tensor(server, _pi05_request(_pi05_frames(cameras=1)), ctx=_AsyncCtx())
    assert out == []
    assert server.aborted


# ----------------------------------------------------------------------
# tensor bridge: vjepa2_ac (seam double; no engine)
# ----------------------------------------------------------------------

VJEPA2_D = 1408


def _vjepa2_trajectories(rows=4, dim=7):
    # Integer-valued floats survive the float32 round-trip exactly.
    actions = [[float(i * 10 + j) for j in range(dim)] for i in range(rows)]
    states = [[float(i * 10 + j + 100) for j in range(dim)] for i in range(rows)]
    return actions, states


def _vjepa2_request(video=b"ftyp-not-a-real-mp4", actions=None, states=None,
                    parameters=None, req_id="vj-1"):
    default_a, default_s = _vjepa2_trajectories()
    actions = actions if actions is not None else default_a
    states = states if states is not None else default_s
    a = np.asarray(actions, dtype="<f4")
    s = np.asarray(states, dtype="<f4")
    tensors = [
        _tensor("video", "Bytes", [1], [list(video)]),
        _tensor("actions", "Float32", list(a.shape), a.flatten().tolist()),
        _tensor("states", "Float32", list(s.shape), s.flatten().tolist()),
    ]
    return {"id": req_id, "model": "vjepa2_ac",
            "parameters": parameters or {}, "tensors": tensors}


def _run_vjepa2(server, request, ctx=None):
    bridge = TensorBridge(server, TENSOR_SPECS["vjepa2_ac"], "vjepa2_ac")
    ctx = ctx or server._stop_ctx or _Ctx()

    async def collect():
        out = []
        async for response in bridge.generate(request, ctx):
            out.append(response)
        return out

    return asyncio.run(collect())


def test_vjepa2_spec_registry_and_config():
    assert get_tensor_spec("vjepa2_ac") is TENSOR_SPECS["vjepa2_ac"]
    config = TENSOR_SPECS["vjepa2_ac"].model_config("served-name")
    assert config["name"] == "served-name"
    assert [(t["name"], t["data_type"], t["shape"]) for t in config["inputs"]] == [
        ("video", "Bytes", [1]),
        ("actions", "Float32", [-1, -1]),
        ("states", "Float32", [-1, -1]),
    ]
    assert config["outputs"] == [
        {"name": "latents", "data_type": "Float32", "shape": [-1, VJEPA2_D]},
    ]


def test_vjepa2_full_request(tmp_path):
    latents = (np.arange(6 * VJEPA2_D, dtype="<f4") / 1000).reshape(6, VJEPA2_D)
    server = _FakeRealtimeServer([_chunk("video", latents.tobytes())], tmp_path)
    video = b"ftyp-not-a-real-mp4" * 3
    actions, states = _vjepa2_trajectories()
    request = _vjepa2_request(video=video,
                              parameters={"rollout_horizon": {"int64": 3}})

    out = _run_vjepa2(server, request)

    assert len(out) == 1
    assert out[0]["id"] == "vj-1" and out[0]["model"] == "vjepa2_ac"
    (result,) = out[0]["tensors"]
    assert result["metadata"] == {
        "name": "latents", "data_type": "Float32", "shape": [6, VJEPA2_D],
    }
    got = np.array(result["data"]["values"], dtype="<f4").reshape(6, VJEPA2_D)
    assert np.array_equal(got, latents)

    sub = server.submitted[0]
    assert sub["text"] is None
    assert sub["input_modalities"] == ["video"]
    assert sub["output_modalities"] == ["video"]
    assert sub["model_kwargs"]["actions"] == actions
    assert sub["model_kwargs"]["states"] == states
    assert sub["model_kwargs"]["rollout_horizon"] == 3
    (path,) = sub["file_paths"]["video"]
    assert path.endswith(".mp4")
    assert Path(path).read_bytes() == video
    assert Path(path).parent == Path(tmp_path)
    assert server.aborted


def test_vjepa2_batched_rollout_aggregates(tmp_path):
    # The engine emits one chunk per rollout iteration even in the batched
    # walk; without stream_rollout they must fold into ONE response.
    steps = [np.full((2, VJEPA2_D), float(i), dtype="<f4") for i in range(3)]
    server = _FakeRealtimeServer(
        [_chunk("video", s.tobytes()) for s in steps], tmp_path
    )
    out = _run_vjepa2(server, _vjepa2_request(
        parameters={"rollout_horizon": {"int64": 3}}
    ))
    assert len(out) == 1
    (result,) = out[0]["tensors"]
    assert result["metadata"]["shape"] == [6, VJEPA2_D]
    got = np.array(result["data"]["values"], dtype="<f4").reshape(3, 2, VJEPA2_D)
    for i in range(3):
        assert np.all(got[i] == float(i))


def test_vjepa2_streaming_rollout(tmp_path):
    steps = [np.full((2, VJEPA2_D), float(i), dtype="<f4") for i in range(3)]
    server = _FakeRealtimeServer(
        [_chunk("video", s.tobytes()) for s in steps], tmp_path
    )
    out = _run_vjepa2(server, _vjepa2_request(parameters={
        "rollout_horizon": {"int64": 3}, "stream_rollout": {"bool": True},
    }))
    assert len(out) == 3
    for i, response in enumerate(out):
        (result,) = response["tensors"]
        assert result["metadata"]["shape"] == [2, VJEPA2_D]
        assert result["data"]["values"][0] == float(i)
    kwargs = server.submitted[0]["model_kwargs"]
    assert kwargs["rollout_horizon"] == 3
    assert kwargs["stream_rollout"] is True


def test_vjepa2_plain_parameter_values(tmp_path):
    # Untagged scalars (tests, future HTTP route) unwrap the same way.
    server = _FakeRealtimeServer(
        [_chunk("video", np.zeros(VJEPA2_D, dtype="<f4").tobytes())], tmp_path
    )
    _run_vjepa2(server, _vjepa2_request(
        parameters={"rollout_horizon": 2, "stream_rollout": True}
    ))
    kwargs = server.submitted[0]["model_kwargs"]
    assert kwargs["rollout_horizon"] == 2
    assert kwargs["stream_rollout"] is True


def test_vjepa2_defaults_to_single_pass(tmp_path):
    server = _FakeRealtimeServer(
        [_chunk("video", np.zeros(VJEPA2_D, dtype="<f4").tobytes())], tmp_path
    )
    out = _run_vjepa2(server, _vjepa2_request())
    assert out[0]["tensors"][0]["metadata"]["shape"] == [1, VJEPA2_D]
    assert set(server.submitted[0]["model_kwargs"]) == {"actions", "states"}


def test_vjepa2_video_bytes_as_bytestring(tmp_path):
    server = _FakeRealtimeServer(
        [_chunk("video", np.zeros(VJEPA2_D, dtype="<f4").tobytes())], tmp_path
    )
    request = _vjepa2_request()
    request["tensors"][0]["data"]["values"] = [b"raw-container-bytes"]
    _run_vjepa2(server, request)
    (path,) = server.submitted[0]["file_paths"]["video"]
    assert Path(path).read_bytes() == b"raw-container-bytes"


def test_vjepa2_missing_inputs_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    request = _vjepa2_request()
    request["tensors"] = request["tensors"][:2]  # drop states
    with pytest.raises(_BadRequestError, match="states"):
        _run_vjepa2(server, request)
    assert not server.submitted and not server.aborted


def test_vjepa2_bad_trajectory_shape_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    request = _vjepa2_request()
    request["tensors"][1]["metadata"]["shape"] = [28]  # flattened, not [n, d]
    with pytest.raises(_BadRequestError, match="timesteps"):
        _run_vjepa2(server, request)
    assert not server.submitted


def test_vjepa2_trajectory_mismatch_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    actions, states = _vjepa2_trajectories(rows=3)
    request = _vjepa2_request(actions=actions, states=states[:2])
    with pytest.raises(_BadRequestError, match="share"):
        _run_vjepa2(server, request)
    assert not server.submitted


def test_vjepa2_empty_video_error(tmp_path):
    server = _FakeRealtimeServer([], tmp_path)
    with pytest.raises(_BadRequestError, match="empty"):
        _run_vjepa2(server, _vjepa2_request(video=b""))
    assert not server.submitted


def test_vjepa2_misaligned_latent_bytes(tmp_path):
    server = _FakeRealtimeServer([_chunk("video", b"\x00" * 4)], tmp_path)
    with pytest.raises(ValueError, match="multiple of 1408"):
        _run_vjepa2(server, _vjepa2_request())
    assert server.aborted


def test_realtime_refuses_server_turn_detection(tmp_path):
    """The bridge has no turn detection: a session asking for it gets an
    error and an echo with turn_detection null, not a silent no-op."""
    server = _FakeRealtimeServer([_chunk("text", b"ok")], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 500}}}}},
        _append(PCM),
        {"type": "input_audio_buffer.commit"},
    ])
    assert [e["type"] for e in out][:2] == ["error", "session.updated"]
    assert out[0]["error"]["code"] == "unsupported_turn_detection"
    echoed = out[1]["session"]["audio"]["input"]
    assert echoed["turn_detection"] is None and echoed["format"]["rate"] == 24000
    assert "input_audio_buffer.committed" in [e["type"] for e in out]


@pytest.mark.parametrize("fmt", [{"type": "audio/pcm", "rate": 16000}, {"type": "audio/pcmu"}])
def test_realtime_refused_format_is_not_applied(tmp_path, fmt):
    """A refused input format leaves the audio read as before: the echo says
    24 kHz PCM, and the committed WAV is 24 kHz, not the rate just refused."""
    server = _FakeRealtimeServer([_chunk("text", b"ok")], tmp_path)
    out = _run_connection(server, [
        {"type": "session.update", "session": {"type": "realtime", "model": "q3o",
                                               "audio": {"input": {"format": fmt}}}},
        _append(PCM),
        {"type": "input_audio_buffer.commit"},
    ])
    assert [e["type"] for e in out][:2] == ["error", "session.updated"]
    assert out[0]["error"]["code"] == "unsupported_audio_format"
    assert out[1]["session"]["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    with wave.open(server.submitted[0]["file_paths"]["audio"][0], "rb") as wf:
        assert wf.getframerate() == 24000 and wf.readframes(wf.getnframes()) == PCM


def _build_server(monkeypatch, tmp_path, config, idle_hold="off"):
    """Run the Dynamo worker's ``build_server`` on ``config`` with the model,
    server, conductor and CPU setup stubbed; returns what it built and what it
    held."""
    import yaml

    from mstar.api_server import entrypoint
    from mstar.integrations.dynamo import worker

    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config))
    seen = {"held": 0}

    def hold_idle():
        seen["held"] += 1
        return "held"

    monkeypatch.setattr("mstar.model.registry.get_model_class", lambda name: lambda **kw: SimpleNamespace())
    monkeypatch.setattr(entrypoint, "deployment_cpu_plan", lambda c: None)
    monkeypatch.setattr(entrypoint.cpus, "install", lambda plan: None)
    monkeypatch.setattr(entrypoint.cpus, "hold_idle", hold_idle)
    monkeypatch.setattr(entrypoint.knobs, "idle_hold", lambda: idle_hold)
    monkeypatch.setattr(entrypoint, "APIServer", lambda **kw: seen.setdefault("server", SimpleNamespace(**kw)))
    monkeypatch.setattr(worker.mp, "get_context", lambda method: SimpleNamespace(Process=lambda **kw: seen.setdefault(
        "conductor", SimpleNamespace(start=lambda: None, pid=1, **kw))))
    # build_server keeps the API key from the processes it starts by popping it
    monkeypatch.delenv("MSTAR_API_KEY", raising=False)
    worker.build_server(SimpleNamespace(
        config=str(path), cache_dir=None, socket_path_prefix="p", upload_dir="u", timeout=1,
        tensor_comm_protocol="TCP", log_level="INFO"))
    return seen


def test_the_worker_builds_its_server_on_the_deployment_config(monkeypatch, tmp_path):
    """Without it a Dynamo worker had no prefix-cache keys, LoRA adapters or request limits."""
    config = {"model": "whisper_large", "preprocess_torch_threads": None, "max_call_input_mb": 1}
    seen = _build_server(monkeypatch, tmp_path, config)
    assert seen["server"].model_config == config
    # the conductor reads the same config, which the server resolved (``resolve_lora_spec``)
    assert seen["conductor"].kwargs == {"model_config": config}


@pytest.mark.parametrize("hold", ["qos", "off"])
def test_the_worker_takes_the_idle_hold_the_config_asks_for(monkeypatch, tmp_path, hold):
    """``knobs: idle_hold: qos`` holds the CPUs out of deep idle for the
    worker's life, as it does for the native server."""
    seen = _build_server(monkeypatch, tmp_path, {"model": "whisper_large", "preprocess_torch_threads": None}, hold)
    assert seen["held"] == (1 if hold == "qos" else 0)


def test_the_worker_runs_the_deployment_s_warmups_before_it_serves(monkeypatch):
    """Without them the first Dynamo request of a shape paid its compile."""
    from mstar.api_server import entrypoint
    from mstar.integrations.dynamo import worker

    events = []
    server = SimpleNamespace(
        model_config={"model": "whisper_large", "warmup_requests": [{"text": "hi"}]}, model=None,
        fatal_error=None, cleanup=lambda: None, finalize_setup=lambda: events.append("setup"))
    monkeypatch.setattr(worker, "build_server", lambda args: (server, None, "whisper_large"))
    monkeypatch.setattr(entrypoint, "_data_parallel_replicas",
                        lambda model, path: entrypoint.DataParallelReplicas(1, 1))
    monkeypatch.setattr(entrypoint, "_node_replicas", lambda model, path: {})
    monkeypatch.setattr(entrypoint, "_run_warmup_requests",
                        lambda server, specs, replicas, **kw: events.append(("warmup", specs, kw)))
    monkeypatch.setattr(entrypoint, "_shutdown_conductor_process", lambda proc: None)
    monkeypatch.setattr(worker, "serve", lambda server, name, args: events.append("serve"))
    worker._serve_until_shutdown(SimpleNamespace(config="c.yaml", cache_dir="/models"))
    assert events == ["setup", ("warmup", [{"text": "hi"}], {"cache_dir": "/models"}), "serve"]


def test_the_worker_counts_each_node_s_replicas_before_it_serves(monkeypatch):
    """Without the count a Dynamo worker took sessions on a node it runs on two replicas, where a resumed request
    finds its session on the other one about half the time; the server refuses them from the count."""
    from mstar.api_server import entrypoint
    from mstar.integrations.dynamo import worker

    served = []
    server = SimpleNamespace(
        model_config={"model": "cosmos3_edge"}, model="the model", fatal_error=None, cleanup=lambda: None,
        finalize_setup=lambda: None)
    monkeypatch.setattr(worker, "build_server", lambda args: (server, None, "cosmos3_edge"))
    monkeypatch.setattr(entrypoint, "_node_replicas",
                        lambda model, path: {"dit": 2} if (model, path) == ("the model", "c.yaml") else {})
    monkeypatch.setattr(entrypoint, "_shutdown_conductor_process", lambda proc: None)
    monkeypatch.setattr(worker, "serve", lambda server, name, args: served.append(dict(server.node_replicas)))
    worker._serve_until_shutdown(SimpleNamespace(config="c.yaml", cache_dir=None))
    assert served == [{"dit": 2}]


# ----------------------------------------------------------------------
# transcriptions (seam double; no engine)
# ----------------------------------------------------------------------


class _TranscriptionServer:
    """Seam double for ``transcription_driver``'s API server: records submits and
    releases, answers every window with ``chunks`` (text, or a chunk as is), and
    polls the disconnect check as ``collect_results`` does."""

    def __init__(self, chunks, upload_dir, collect_error=None):
        self.chunks = chunks
        self.upload_dir = Path(upload_dir)
        self.model = None
        self.collect_error = collect_error
        self.submitted = []
        self.released = []

    def submit_request(self, **kwargs):
        self.submitted.append(kwargs)
        return kwargs["request_id"]

    async def collect_results(self, request_id, raw_request=None):
        if self.collect_error is not None:
            self.released.append(request_id)
            raise self.collect_error
        if raw_request is not None and await raw_request.is_disconnected():
            self.released.append(request_id)
            return []
        return [SimpleNamespace(modality="text", data=c.encode(), metadata={}) if isinstance(c, str) else c
                for c in self.chunks]

    def release_request(self, request_id):
        self.released.append(request_id)


def _wav_upload(seconds=1.0, rate=16_000):
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x01" * int(seconds * rate))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _transcribe(server, fields=None, context=None, model="whisper_large"):
    """A request as Dynamo's frontend sends it (``NvCreateAudioTranscriptionRequest``)."""
    bridge = RequestBridge(server, ADAPTER_REGISTRY[model], model)
    body = {"audio_b64": _wav_upload(), "filename": "speech.wav", "model": model,
            "response_format": "json", **(fields or {})}
    body = {k: v for k, v in body.items() if v is not None}
    return asyncio.run(_drain(bridge.transcriptions(body, context or _Ctx())))


def _no_files_left(server):
    return not any(server.upload_dir.iterdir()) if server.upload_dir.exists() else True


def test_a_transcription_is_served_as_the_native_route_serves_it(tmp_path):
    server = _TranscriptionServer(["<|en|>", " Hello", " world"], tmp_path)
    out = _transcribe(server, {"language": "en", "temperature": 0.0})
    assert out == [{"text": "Hello world"}]
    (submit,) = server.submitted
    assert submit["input_modalities"] == ["audio", "text"]
    assert submit["model_kwargs"]["language"] == "en"
    assert submit["streaming"] is False
    # the served name Dynamo sends as model selects no LoRA adapter, as on the other routes
    assert submit["model"] is None
    (saved,) = submit["file_paths"]["audio"]
    assert saved.endswith("_speech.wav")
    assert _no_files_left(server), "the upload outlived its request"


def test_a_verbose_json_transcription_carries_language_segments_and_usage(tmp_path):
    server = _TranscriptionServer(
        ["<|de|>", "<|0.00|>", " Hallo", "<|0.80|>", "<|0.80|>", " Welt", "<|1.40|>"], tmp_path)
    (body,) = _transcribe(server, {"response_format": "verbose_json",
                                   "timestamp_granularities": ["segment", "word"]})
    assert body["language"] == "de" and body["text"] == "Hallo Welt"
    assert [(s["start"], s["end"], s["text"]) for s in body["segments"]] == [
        (0.0, 0.8, "Hallo"), (0.8, 1.4, "Welt"),
    ]
    assert body["words"] == []  # the stub's text carries no word timings
    assert body["usage"]["type"] == "duration"
    assert server.submitted[0]["model_kwargs"]["timestamps"] == "word"


@pytest.mark.parametrize("fields,message", [
    ({"audio_b64": None}, "transcription request has no 'audio_b64'"),
    ({"audio_b64": "not base64!"}, "'audio_b64' is not base64"),
    ({"audio_b64": "===="}, "'audio_b64' is not base64"),
    ({"audio_b64": "  \n"}, "audio/transcriptions received an empty 'file'"),
    ({"response_format": "srt"}, "response_format must be one of ['json', 'verbose_json']; got 'srt'"),
    ({"temperature": "hot"}, "temperature"),
], ids=["no-audio", "not-base64", "padding-only", "whitespace-only", "srt", "temperature"])
def test_a_transcription_refused_before_submit_is_a_400_with_its_text(tmp_path, fields, message):
    server = _TranscriptionServer(["hi"], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        _transcribe(server, fields)
    assert message in str(refused.value)
    assert not server.submitted


def test_an_engine_s_400_on_a_transcription_keeps_its_text(tmp_path):
    refusal = APIError(400, "Prompt too long: read /srv/mstar/uploads/a_speech.wav")
    server = _TranscriptionServer([], tmp_path, collect_error=refusal)
    with pytest.raises(_BadRequestError) as refused:
        _transcribe(server)
    assert str(refused.value) == "Prompt too long: read a_speech.wav"
    assert _no_files_left(server)


def test_a_server_error_on_a_transcription_stays_private(tmp_path):
    timed_out = APIError(500, "Request timed out")
    server = _TranscriptionServer([], tmp_path, collect_error=timed_out)
    with pytest.raises(APIError) as failed:
        _transcribe(server)
    assert not isinstance(failed.value, _BadRequestError)
    assert _no_files_left(server)


@pytest.mark.parametrize("status,refused", [(400, True), (500, False)])
def test_an_engine_s_error_chunk_on_a_transcription(tmp_path, status, refused):
    """An error chunk among a window's results: a 400 keeps its text, any other is the server's."""
    server = _TranscriptionServer([_error_chunk("preprocessing failed: /srv/mstar/a.wav", status)], tmp_path)
    with pytest.raises(Exception) as failed:
        _transcribe(server)
    assert isinstance(failed.value, _BadRequestError) == refused
    if refused:
        assert str(failed.value) == "preprocessing failed: a.wav"
    assert server.submitted and _no_files_left(server)


def test_an_upload_over_the_duration_limit_is_a_400_with_its_text(tmp_path, monkeypatch):
    """A 413 on the native route; Dynamo shows the text of a 400 only."""
    from mstar.api_server.openai import audio_windows

    path = tmp_path / "probe.wav"
    path.write_bytes(base64.b64decode(_wav_upload()))
    if audio_windows.audio_duration_seconds(str(path)) is None:
        pytest.skip("reading an upload's duration needs soundfile or torchcodec")
    path.unlink()
    monkeypatch.setattr(audio_windows, "MAX_DURATION_SECONDS", 0.5)
    server = _TranscriptionServer(["hi"], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        _transcribe(server)
    assert str(refused.value) == "audio is 1 s; the limit is 0.5 s"
    assert not server.submitted and _no_files_left(server)


def test_a_window_submit_request_refuses_is_a_400_with_its_text(tmp_path):
    """As on the bridges' other routes: ``submit_request`` checks before it queues."""
    server = _TranscriptionServer(["hi"], tmp_path)

    def refuse(**kwargs):
        raise ValueError("temperature must be >= 0; got -1")
    server.submit_request = refuse
    with pytest.raises(_BadRequestError) as refused:
        _transcribe(server)
    assert str(refused.value) == "temperature must be >= 0; got -1"
    assert _no_files_left(server)


def test_a_window_submit_request_s_409_stays_private(tmp_path):
    server = _TranscriptionServer(["hi"], tmp_path)

    def refuse(**kwargs):
        raise APIError(409, "request id in use")
    server.submit_request = refuse
    with pytest.raises(APIError) as failed:
        _transcribe(server)
    assert not isinstance(failed.value, _BadRequestError)
    assert _no_files_left(server)


def test_a_value_error_from_the_route_is_a_400_as_on_the_native_route(tmp_path, monkeypatch):
    """``exception_status_text`` answers a ``ValueError`` with a 400 and its text, server
    paths cut to base names; a bare one would reach the client as "Invalid request"."""
    from mstar.api_server.openai import transcription_driver

    def refuse(*args, **kwargs):
        raise ValueError("bad window in /srv/mstar/uploads/x_w0001.wav")
    monkeypatch.setattr(transcription_driver, "merge_windows", refuse)
    server = _TranscriptionServer(["<|en|>", " Hello"], tmp_path)
    with pytest.raises(_BadRequestError) as refused:
        _transcribe(server)
    assert str(refused.value) == "bad window in x_w0001.wav"
    assert _no_files_left(server)


def test_uploads_share_the_server_s_window_budget(tmp_path):
    """``window_share`` splits the engine between uploads; it must live on the
    server, not on a per-request view of it."""
    server = _TranscriptionServer(["<|en|>", " Hello"], tmp_path)
    _transcribe(server)
    share = server.window_share
    _transcribe(server)
    assert server.window_share is share and share.uploads == 0


def test_a_long_upload_is_windowed_and_its_files_deleted(tmp_path):
    """Whisper hears 30 s: a 70 s upload goes to the engine as windows, whose texts are
    joined and whose files are deleted."""
    from mstar.api_server.openai import audio_windows

    path = tmp_path / "probe.wav"
    path.write_bytes(base64.b64decode(_wav_upload()))
    if audio_windows.audio_duration_seconds(str(path)) is None:
        pytest.skip("windowing an upload needs soundfile or torchcodec")
    path.unlink()
    server = _TranscriptionServer(["<|en|>", " part"], tmp_path)
    bridge = RequestBridge(server, ADAPTER_REGISTRY["whisper_large"], "whisper_large")
    body = {"audio_b64": _wav_upload(70), "filename": "long.wav", "response_format": "json"}
    (out,) = asyncio.run(_drain(bridge.transcriptions(body, _Ctx())))
    assert len(server.submitted) >= 3
    assert out == {"text": " ".join(["part"] * len(server.submitted))}
    assert _no_files_left(server)


def test_a_transcription_whose_client_left_releases_its_window_and_cleans_up(tmp_path):
    ctx = _Ctx()
    server = _TranscriptionServer(["<|en|>", " Hello"], tmp_path)
    submit = server.submit_request

    def submit_then_leave(**kwargs):
        ctx.stopped = True  # the client leaves once its window is queued
        return submit(**kwargs)
    server.submit_request = submit_then_leave
    with pytest.raises(RuntimeError, match="request cancelled"):
        _transcribe(server, context=ctx)
    assert server.released == [server.submitted[0]["request_id"]]
    assert _no_files_left(server)


def test_a_transcription_whose_client_left_while_it_was_planned_submits_nothing(tmp_path, monkeypatch):
    from mstar.api_server.openai import transcription_driver

    ctx = _Ctx()
    check_planned = transcription_driver.check_planned

    async def leave_while_planned(planner):
        ctx.stopped = True
        await check_planned(planner)
    monkeypatch.setattr(transcription_driver, "check_planned", leave_while_planned)
    server = _TranscriptionServer(["hi"], tmp_path)
    with pytest.raises(RuntimeError, match="request cancelled"):
        _transcribe(server, context=ctx)
    assert not server.submitted and _no_files_left(server)
