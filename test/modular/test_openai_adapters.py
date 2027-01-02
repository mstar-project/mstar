"""Unit tests for the OpenAI request adapters (pydantic + numpy; no fastapi)."""

import base64
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("numpy")

from mstar.api_server.openai import adapters  # noqa: E402
from mstar.api_server.openai.protocol import (  # noqa: E402
    ChatCompletionRequest,
    ImageGenerationRequest,
    SpeechRequest,
    VideoGenerationRequest,
)


def test_bagel_chat_maps_max_tokens(tmp_path):
    req = ChatCompletionRequest(model="bagel", messages=[{"role": "user", "content": "hi"}], max_tokens=32)
    sa = adapters.BagelAdapter().chat_to_request(req, tmp_path)
    assert sa.text == "hi"
    assert sa.output_modalities == ["text"]
    assert sa.model_kwargs["max_output_tokens"] == 32


def test_bagel_chat_decodes_image_input(tmp_path):
    raw = b"\x89PNG-data"
    url = "data:image/png;base64," + base64.b64encode(raw).decode()
    req = ChatCompletionRequest(
        model="bagel",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
    )
    sa = adapters.BagelAdapter().chat_to_request(req, tmp_path)
    assert "image" in sa.file_paths
    assert Path(sa.file_paths["image"][0]).read_bytes() == raw
    assert "image" in sa.input_modalities and "text" in sa.input_modalities


@pytest.mark.parametrize("ptype", ["image_url", "video_url", "audio_url"])
def test_an_untyped_attachment_takes_its_part_s_modality(tmp_path, ptype):
    """An application/octet-stream data URL (or object-store URL) was modality "unknown", a 400."""
    url = "data:application/octet-stream;base64," + base64.b64encode(b"\x89PNG").decode()
    req = ChatCompletionRequest(messages=[{"role": "user", "content": [{"type": ptype, ptype: {"url": url}}]}])
    assert adapters.Qwen3_5Adapter().chat_to_request(req, tmp_path).input_modalities == [ptype[:-4]]


def test_a_chat_request_keeps_each_message_role(tmp_path):
    req = ChatCompletionRequest(model="bagel", messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "Another."},
    ])
    sa = adapters.BagelAdapter().chat_to_request(req, tmp_path)
    assert [(p.role, p.text) for p in sa.prompt_parts] == [
        ("system", "Be brief."), ("user", "Name a color."), ("assistant", "Blue."), ("user", "Another."),
    ], "a ChatMessage's role was dropped, so the chat reaches the model as one user turn"


@pytest.mark.parametrize("part", [
    "hello", None, {}, {"type": None}, {"type": "file", "file": {"file_id": "f"}}, {"type": "input_image"},
    {"type": "refusal", "refusal": "No."},  # an assistant's only
])
def test_a_part_of_an_unknown_type_is_refused(tmp_path, part):
    """It was dropped, so the model answered as if nothing was sent."""
    url = "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": url}}, part,
    ]}]
    with pytest.raises(ValueError, match="content part"):
        adapters.flatten_messages(messages, tmp_path)
    assert not list(tmp_path.iterdir()), "the refused chat's image was left on disk"


def test_an_assistant_refusal_is_read_as_its_text(tmp_path):
    messages = [{"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}]
    text, _, _, parts = adapters.flatten_messages(messages, tmp_path)
    assert text == "No."
    assert [(p.role, p.text) for p in parts] == [("assistant", "No.")]


def test_qwen3_chat_audio_and_sampling(tmp_path):
    req = ChatCompletionRequest(
        model="qwen3_omni",
        messages=[{"role": "user", "content": "say hi"}],
        modalities=["text", "audio"],
        audio={"voice": "Ethan"},
        temperature=0.3,
        top_p=0.8,
    )
    sa = adapters.Qwen3OmniAdapter().chat_to_request(req, tmp_path)
    assert sa.output_modalities == ["text", "audio"]
    assert sa.model_kwargs["thinker_temperature"] == 0.3
    assert sa.model_kwargs["thinker_top_p"] == 0.8
    assert sa.model_kwargs["voice"] == "Ethan"


def test_orpheus_speech_maps_voice_and_sampling(tmp_path):
    req = SpeechRequest(model="orpheus", input="hi", voice="tara", temperature=0.7, top_p=0.5, seed=11)
    sa = adapters.OrpheusAdapter().speech_to_request(req, tmp_path)
    assert sa.output_modalities == ["audio"]
    assert sa.model_kwargs == {"voice": "tara", "temperature": 0.7, "top_p": 0.5, "seed": 11}


def test_qwen3_speech_maps_talker_sampling(tmp_path):
    # talker_top_p was previously missing; the shared sampling helper adds it.
    req = SpeechRequest(model="qwen3_omni", input="hi", voice="Ethan", temperature=0.5, top_p=0.7, seed=123)
    sa = adapters.Qwen3OmniAdapter().speech_to_request(req, tmp_path)
    assert sa.output_modalities == ["text", "audio"]
    assert sa.model_kwargs["talker_temperature"] == 0.5
    assert sa.model_kwargs["talker_top_p"] == 0.7
    assert sa.model_kwargs["seed"] == 123
    assert sa.model_kwargs["voice"] == "Ethan"


def test_qwen3_tts_speech_maps_voice_instructions_and_extra_body(tmp_path):
    req = SpeechRequest(
        input="hello", voice="Vivian", instructions="speak slowly",
        temperature=0.7, top_p=0.9, seed=3, language="English", non_streaming_mode=False,
    )
    sa = adapters.Qwen3TTSAdapter().speech_to_request(req, tmp_path)
    assert sa.text == "hello"
    assert sa.input_modalities == ["text"] and sa.output_modalities == ["audio"]
    mk = sa.model_kwargs
    assert mk["voice"] == "Vivian"
    # OpenAI's ``instructions`` becomes the model's ``instruct`` (and only that).
    assert mk["instruct"] == "speak slowly" and "instructions" not in mk
    assert (mk["temperature"], mk["top_p"], mk["seed"]) == (0.7, 0.9, 3)
    assert mk["language"] == "English" and mk["non_streaming_mode"] is False
    assert "max_output_tokens" not in mk
    for key in ("qwen3_tts", "qwen3_tts_1p7b", "qwen3_tts_voicedesign", "qwen3_tts_base"):
        assert isinstance(adapters.get_adapter(key), adapters.Qwen3TTSAdapter)
    # Long inputs are sentence-chunked by the speech handler; short ones are not.
    assert adapters.Qwen3TTSAdapter.speech_chunk_min_chars == 600
    assert adapters.Qwen3TTSAdapter.speech_chunk_max_chars == 400


def test_omnivoice_speech_maps_instructions_onto_instruct(tmp_path):
    req = SpeechRequest(input="hello", instructions="a calm female voice")
    mk = adapters.OmniVoiceAdapter().speech_to_request(req, tmp_path).model_kwargs
    assert mk["instruct"] == "a calm female voice" and "instructions" not in mk


def test_qwen3_tts_speech_reference_audio_becomes_audio_input(tmp_path, monkeypatch):
    # the decode check itself runs on real clips in test_media_paths.py
    checked = []
    monkeypatch.setattr(adapters.media_io, "check_ref_audio", lambda path, decoder: checked.append(decoder))
    wav = base64.b64encode(b"RIFF....WAVEfmt ").decode()
    req = SpeechRequest(
        input="clone me", ref_audio=f"data:audio/wav;base64,{wav}", ref_text="reference words",
        x_vector_only_mode=False,
    )
    sa = adapters.Qwen3TTSAdapter().speech_to_request(req, tmp_path)
    assert checked == ["soundfile"]
    assert sa.input_modalities == ["audio", "text"] and sa.output_modalities == ["audio"]
    (path,) = sa.file_paths["audio"]
    assert Path(path).is_file() and Path(path).read_bytes() == b"RIFF....WAVEfmt "
    assert "ref_audio" not in sa.model_kwargs
    assert sa.model_kwargs["ref_text"] == "reference words"
    assert sa.model_kwargs["x_vector_only_mode"] is False

    # Bare base64 (vLLM-Omni style) is covered with real clips in test_media_paths.py.
    # No reference -> plain text request.
    sa = adapters.Qwen3TTSAdapter().speech_to_request(SpeechRequest(input="x", voice="vivian"), tmp_path)
    assert sa.input_modalities == ["text"] and sa.file_paths is None


def test_chat_and_image_honor_seed(tmp_path):
    chat = ChatCompletionRequest(model="bagel", messages=[{"role": "user", "content": "x"}], seed=7)
    assert adapters.BagelAdapter().chat_to_request(chat, tmp_path).model_kwargs["seed"] == 7
    img = ImageGenerationRequest(model="bagel", prompt="a cat", seed=9)
    assert adapters.BagelAdapter().image_to_request(img, tmp_path).model_kwargs["seed"] == 9


def test_extra_body_non_standard_knobs_pass_through(tmp_path):
    # top_k / repetition_penalty aren't OpenAI fields → flow via extra_body verbatim.
    req = ChatCompletionRequest(
        model="qwen3_omni", messages=[{"role": "user", "content": "x"}],
        talker_top_k=50, talker_repetition_penalty=1.05,
    )
    mk = adapters.Qwen3OmniAdapter().chat_to_request(req, tmp_path).model_kwargs
    assert mk["talker_top_k"] == 50 and mk["talker_repetition_penalty"] == 1.05


@pytest.mark.parametrize("adapter", [adapters.Qwen3_5Adapter, adapters.Cosmos3EdgeAdapter], ids=lambda a: a.__name__)
@pytest.mark.parametrize(("fields", "want"), [
    ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
    # every key, as Muse Glimmer reads reasoning_strength and current_date; a flat key wins
    ({"chat_template_kwargs": {"reasoning_strength": "low", "current_date": "2026-11-08"},
      "reasoning_strength": "high"},
     {"reasoning_strength": "high", "current_date": "2026-11-08"}),
], ids=["false", "every-key"])
def test_a_thinking_chat_reads_the_template_kwargs_flat(adapter, fields, want, tmp_path):
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
    mk = adapter().chat_to_request(req, tmp_path).model_kwargs
    assert mk == want


def test_text_chat_maps_text_and_sampling(tmp_path):
    adapter = adapters.TextChatAdapter()
    assert adapter.supports_chat
    req = ChatCompletionRequest(
        model="llm", messages=[{"role": "user", "content": "hi"}],
        temperature=0.0, top_p=0.9, max_tokens=64, repetition_penalty=1.1,
    )
    sa = adapter.chat_to_request(req, tmp_path)
    assert sa.text == "hi"
    assert sa.input_modalities == ["text"] and sa.output_modalities == ["text"]
    assert sa.model_kwargs == {
        "repetition_penalty": 1.1, "temperature": 0.0, "top_p": 0.9, "max_output_tokens": 64,
    }
    assert [p.modality for p in sa.prompt_parts] == ["text"]


def test_text_chat_keeps_each_turn(tmp_path):
    req = ChatCompletionRequest(model="llm", messages=[
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."}, {"role": "user", "content": "Another."},
    ])
    sa = adapters.TextChatAdapter().chat_to_request(req, tmp_path)
    assert [(p.role, p.text) for p in sa.prompt_parts] == [
        ("system", "Be brief."), ("user", "Name a color."), ("assistant", "Blue."), ("user", "Another."),
    ]


def test_glm52_serves_text_chat():
    assert isinstance(adapters.get_adapter("glm52"), adapters.TextChatAdapter)
    assert isinstance(adapters.get_adapter("qwen3_8b"), adapters.TextChatAdapter)


def test_bagel_image(tmp_path):
    req = ImageGenerationRequest(model="bagel", prompt="a cat")
    sa = adapters.BagelAdapter().image_to_request(req, tmp_path)
    assert sa.text == "a cat" and sa.output_modalities == ["image"]


def test_extra_body_passthrough(tmp_path):
    # Unknown fields (OpenAI client extra_body) flow through as model_kwargs.
    req = ChatCompletionRequest(model="bagel", messages=[{"role": "user", "content": "x"}], think_mode=True)
    sa = adapters.BagelAdapter().chat_to_request(req, tmp_path)
    assert sa.model_kwargs.get("think_mode") is True


_CHAT_ADAPTERS = [
    adapters.BagelAdapter, adapters.Qwen3OmniAdapter, adapters.Qwen3_5Adapter, adapters.Cosmos3EdgeAdapter,
    adapters.TextChatAdapter,
]
_FUNCTION = {"name": "get_weather"}
_NAMED = {"type": "function", "function": _FUNCTION}


@pytest.mark.parametrize("adapter", _CHAT_ADAPTERS, ids=lambda a: a.__name__)
@pytest.mark.parametrize("fields", [
    {"tools": [_NAMED]}, {"tool_choice": "required"}, {"tool_choice": _NAMED},
    {"functions": [_FUNCTION]}, {"function_call": _FUNCTION},
], ids=["tools", "required", "named", "functions", "function_call"])
def test_a_chat_that_asks_for_a_tool_call_is_refused(tmp_path, adapter, fields):
    """Plain text back would read as the model declining the tool. The ValueError is what makes it a 400."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "Weather in Paris?"}], **fields)
    with pytest.raises(ValueError, match="^tool calling is not supported for this model$"):
        adapter().chat_to_request(req, tmp_path)


@pytest.mark.parametrize("adapter", _CHAT_ADAPTERS, ids=lambda a: a.__name__)
@pytest.mark.parametrize(("fields", "error"), [
    ({"n": 2}, "n=2"),
    ({"logprobs": True}, "logprobs"), ({"presence_penalty": 1.5}, "presence_penalty"),
    ({"best_of": 3}, "best_of"), ({"response_format": {"type": "json_object"}}, "response_format"),
], ids=lambda f: str(f) if isinstance(f, dict) else "")
def test_a_chat_asking_for_more_than_one_plain_reply_is_refused(tmp_path, adapter, fields, error):
    """Every chat adapter returns one choice of plain sampled text, ended at a
    stop token; dropping any of these was a 200."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
    with pytest.raises(ValueError, match=f"^{error}"):
        adapter().chat_to_request(req, tmp_path)


@pytest.mark.parametrize("adapter", _CHAT_ADAPTERS, ids=lambda a: a.__name__)
@pytest.mark.parametrize("fields", [
    {"n": 1}, {"n": None}, {"stop": None}, {"stop": []},
    {"tools": []}, {"tools": None}, {"tool_choice": "none"}, {"tool_choice": "auto"}, {"tool_choice": None},
    {"functions": []}, {"functions": None}, {"function_call": "none"}, {"function_call": "auto"},
    {"function_call": None},
    {"tools": [_NAMED], "tool_choice": "none"}, {"functions": [_FUNCTION], "function_call": "none"},
    {"logprobs": False}, {"presence_penalty": 0}, {"best_of": 1}, {"response_format": {"type": "text"}},
    # request bookkeeping (LiveKit sends stream_options on every call)
    {"stream_options": {"include_usage": True}, "user": "u1", "store": False, "metadata": {"k": "v"},
     "service_tier": "auto", "parallel_tool_calls": True},
], ids=lambda f: ",".join(f"{k}={v}" for k, v in f.items()))
def test_the_tool_fields_clients_send_by_default_pass(tmp_path, adapter, fields):
    """And are dropped, so the server does not log them as ignored."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
    sa = adapter().chat_to_request(req, tmp_path)
    assert sa.text == "hi", "a client's default tool fields refused a plain chat"
    assert set(fields).isdisjoint(sa.model_kwargs)


# one adapter of each chat class the registry serves, so a new one is held to the shared refusal too
_REGISTRY_CHATS = {type(a).__name__: a for a in adapters.ADAPTER_REGISTRY.values() if a.supports_chat}


@pytest.mark.parametrize("cls", sorted(_REGISTRY_CHATS))
@pytest.mark.parametrize(("fields", "stops"), [
    ({"stop": "."}, ["."]), ({"stop": ["END", "\n\n"]}, ["END", "\n\n"]),
    ({"stop": ["END"], "include_stop_str_in_output": False}, ["END"]),
    ({"stop": ["END"], "include_stop_str_in_output": None}, ["END"]),
    ({"stop": ["END"], "include_stop_str_in_output": True}, ["END"]),
    ({"stop": []}, []), ({"stop": None}, []),
], ids=lambda f: str(f) if isinstance(f, dict) else "")
def test_every_chat_takes_stop_strings(cls, fields, stops, tmp_path):
    """The chat route ends the answer at the first stop string, whatever the model; neither field reaches it."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **fields)
    adapter = _REGISTRY_CHATS[cls]
    mk = adapter.chat_to_request(req, tmp_path, adapters.ChatLimits(4096)).model_kwargs
    assert adapter.stop_strings(req) == stops
    assert req.include_stop_str_in_output is fields.get("include_stop_str_in_output", False)
    assert {"stop", "include_stop_str_in_output"} <= adapters.CHAT_REQUEST_FIELDS
    assert {"stop", "include_stop_str_in_output"}.isdisjoint(mk)


# the values mstar-server's `flex::opt_bool` (rust/server/src/protocol.rs) reads, and to what
_LAX_BOOLS = [(True, True), (1, True), (1.0, True), ("true", True), ("yes", True), ("1", True),
              (False, False), (0, False), (0.0, False), (-0.0, False), ("off", False), (None, None)]


@pytest.mark.parametrize(("value", "want"), _LAX_BOOLS, ids=repr)
def test_the_bool_switches_read_as_mstar_server_reads_them(value, want):
    """``include_stop_str_in_output``, ``stream`` and ``include_usage`` read a bool as pydantic reads one, and
    mstar-server's ``protocol.rs`` tests read the same values the same way."""
    req = ChatCompletionRequest(messages=[], include_stop_str_in_output=value, stream=value,
                                stream_options={"include_usage": value})
    assert (req.include_stop_str_in_output, req.stream, req.stream_options.include_usage) == (want, want, want)


@pytest.mark.parametrize("value", [2, 1.5, 2.0, "1.0", "maybe"], ids=repr)
def test_the_bool_switches_refuse_what_mstar_server_refuses(value):
    import pydantic

    for field in ("include_stop_str_in_output", "stream"):
        with pytest.raises(pydantic.ValidationError):
            ChatCompletionRequest(messages=[], **{field: value})
    with pytest.raises(pydantic.ValidationError):
        ChatCompletionRequest(messages=[], stream_options={"include_usage": value})


@pytest.mark.parametrize("cls", sorted(_REGISTRY_CHATS))
@pytest.mark.parametrize(("stop", "error"), [
    ("", "a stop string cannot be empty"), (["END", ""], "a stop string cannot be empty"),
    (["a", "b", "c", "d", "e"], "stop takes at most 4 strings, got 5"),
    ("é" * 257, "a stop string takes at most 256 characters"),
    (5, "stop must be a string or a list of strings"), (False, "stop must be a string or a list of strings"),
    (["END", 1], "stop must be a string or a list of strings"),
], ids=repr)
def test_every_chat_checks_stop_strings_alike(cls, stop, error, tmp_path):
    """The caps mstar-server's ``chat_stop_strings`` holds every chat to, in its words."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], stop=stop)
    with pytest.raises(ValueError, match=f"^{error}$"):
        _REGISTRY_CHATS[cls].chat_to_request(req, tmp_path, adapters.ChatLimits(4096))


def test_a_qwen3_omni_chat_that_asks_for_audio_takes_no_stop_strings(tmp_path):
    """mstar-server's whole reply read for stop strings carries no audio, so audio and a stop string are a 400."""
    audio = {"messages": [{"role": "user", "content": "hi"}], "modalities": ["text", "audio"]}
    with pytest.raises(ValueError, match="^stop sequences are not supported with audio output; "):
        adapters.Qwen3OmniAdapter().chat_to_request(ChatCompletionRequest(**audio, stop=["END"]), tmp_path)
    for req in (ChatCompletionRequest(**audio), ChatCompletionRequest(**audio, stop=[]),
                ChatCompletionRequest(messages=audio["messages"], modalities=["text"], stop=["END"])):
        adapters.Qwen3OmniAdapter().chat_to_request(req, tmp_path)


# what the server reads flat besides the chat fields: generation knobs, a stage's, and the LoRA adapter
NESTED_KNOBS = ("top_k", "min_p", "repetition_penalty", "max_output_tokens", "max_new_tokens", "talker_temperature",
                "ignore_eos", "lora_adapter")


@pytest.mark.parametrize("cls", sorted(_REGISTRY_CHATS))
@pytest.mark.parametrize(("field", "value"), [
    *((field, False) for field in sorted(adapters.CHAT_REQUEST_FIELDS) + list(NESTED_KNOBS)),
    ("stop", ["END"]), ("include_stop_str_in_output", True),
])
def test_a_request_field_under_chat_template_kwargs_is_refused_on_every_chat(cls, field, value, tmp_path):
    """Read flat, a nested ``tools`` reached the template but not the reply parser, a nested ``logprobs: true``
    got a 200 without them, and a nested ``top_k`` set sampling where a nested ``temperature`` was refused;
    whatever its value, the 400 names the field."""
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}],
                                chat_template_kwargs={"current_date": "2026-11-08", field: value})
    with pytest.raises(ValueError, match=f"^{field} is a request field, not a template variable: "
                                         "chat_template_kwargs can't carry it$"):
        _REGISTRY_CHATS[cls].chat_to_request(req, tmp_path, adapters.ChatLimits(4096))


@pytest.mark.parametrize("key", ["enable_thinking", "talker_enable_thinking", "current_date", "reasoning_effort"])
def test_a_template_variable_is_not_a_request_field(key):
    """``enable_thinking`` is checked as a knob, but the template reads it."""
    assert not adapters._is_request_field(key)


def test_qwen3_chat_audio_url_input(tmp_path):
    raw = b"RIFFfakewavbytes"
    url = "data:audio/wav;base64," + base64.b64encode(raw).decode()
    req = ChatCompletionRequest(
        model="qwen3_omni",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "transcribe"},
            {"type": "audio_url", "audio_url": {"url": url}},
        ]}],
    )
    sa = adapters.Qwen3OmniAdapter().chat_to_request(req, tmp_path)
    assert "audio" in sa.file_paths
    assert Path(sa.file_paths["audio"][0]).read_bytes() == raw
    assert "audio" in sa.input_modalities


def test_bagel_image_edit(tmp_path):
    image_path = str(tmp_path / "in.png")
    sa = adapters.BagelAdapter().image_edit_to_request("make it neon", image_path, {"cfg_img_scale": 2.0})
    assert sa.text == "make it neon"
    assert sa.file_paths == {"image": [image_path]}
    assert sa.input_modalities == ["image", "text"]
    assert sa.output_modalities == ["image"]
    assert sa.model_kwargs == {"cfg_img_scale": 2.0}


@pytest.mark.parametrize("audio", ["false", 0])
def test_ltx2_5_refuses_an_audio_toggle_that_is_not_a_boolean(tmp_path, audio):
    req = VideoGenerationRequest(prompt="a cat", audio=audio)
    with pytest.raises(ValueError, match="audio must be true or false"):
        adapters.LTX25Adapter().video_to_request(req, tmp_path)
    # null is unset: the default, sound
    req = VideoGenerationRequest(prompt="a cat", audio=None)
    assert adapters.LTX25Adapter().video_to_request(req, tmp_path).output_modalities == ["video", "audio"]


def test_registry():
    assert {"bagel", "qwen3_omni", "orpheus"} <= set(adapters.ADAPTER_REGISTRY)
    assert adapters.get_adapter("pi05") is None
    assert adapters.get_adapter("bagel").supports_chat


@pytest.mark.parametrize("adapter", [
    adapters.OrpheusAdapter(), adapters.Qwen3OmniAdapter(), adapters.Qwen3TTSAdapter(),
    adapters.ChatterboxAdapter(), adapters.KokoroAdapter(), adapters.OmniVoiceAdapter(), adapters.FishS2ProAdapter(),
    adapters.CosyVoice3Adapter(), adapters.VoxCPM2Adapter(),
])
def test_every_speech_adapter_forwards_only_a_sent_speed(adapter, tmp_path):
    """A sent ``speed`` reaches model_kwargs, for the model to read or log as ignored; the 1.0 default does not."""
    sent = adapter.speech_request(SpeechRequest(input="hi", voice="v", speed=1.2), tmp_path)
    assert sent.model_kwargs["speed"] == 1.2
    unsent = adapter.speech_request(SpeechRequest(input="hi", voice="v"), tmp_path)
    assert "speed" not in unsent.model_kwargs


@pytest.mark.parametrize("body", [
    {"messages": []},
    {"messages": [{"role": "user"}]},
    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": -5},
    {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0},
    # extra_body overrides max_tokens: a string or null took the conductor's batch down
    {"messages": [{"role": "user", "content": "hi"}], "max_output_tokens": "lots"},
    {"messages": [{"role": "user", "content": "hi"}], "max_output_tokens": 0},
    {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": "1.1x"},
    # an image was decoded to disk and dropped: the model answered as if it saw it
    {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]}]},
])
def test_text_chat_refuses_what_it_cannot_serve(body, tmp_path):
    # a ValueError is the route's 400; past the adapter these failed as a 500 or ran
    with pytest.raises(ValueError):
        adapters.TextChatAdapter().chat_to_request(ChatCompletionRequest(**body), tmp_path)


def test_text_chat_maps_max_tokens(tmp_path):
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=7)
    sa = adapters.TextChatAdapter().chat_to_request(req, tmp_path)
    assert sa.text == "hi" and sa.model_kwargs["max_output_tokens"] == 7


def test_text_chat_coerces_numeric_extra_body(tmp_path):
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}],
                                max_output_tokens="256", repetition_penalty="1.1")
    mk = adapters.TextChatAdapter().chat_to_request(req, tmp_path).model_kwargs
    assert mk["max_output_tokens"] == 256 and mk["repetition_penalty"] == 1.1


@pytest.mark.parametrize("field", [
    {"n": 2}, {"stop": ["a", "b", "c", "d", "e"]}, {"stop": ["END", ""]}, {"logprobs": True}, {"top_logprobs": 5},
    {"logit_bias": {"100": -100}}, {"presence_penalty": 1.5}, {"frequency_penalty": 0.5},
    {"best_of": 2}, {"response_format": {"type": "json_object"}}, {"stop_token_ids": [2]},
])
def test_text_chat_refuses_what_it_would_ignore(field, tmp_path):
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **field)
    with pytest.raises(ValueError, match=next(iter(field))):
        adapters.TextChatAdapter().chat_to_request(req, tmp_path)


def test_text_chat_passes_those_fields_off(tmp_path):
    req = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], n=1, stop=[], logprobs=False,
        top_logprobs=0, logit_bias={}, presence_penalty=0, frequency_penalty=0.0,
        best_of=1, response_format={"type": "text"}, stop_token_ids=[],
    )
    assert adapters.TextChatAdapter().chat_to_request(req, tmp_path).model_kwargs == {}
