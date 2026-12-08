"""Anthropic's /v1/messages on the GLM chat path: the request translates onto
the chat adapter, and the reply comes back as a message or its event stream."""

import json
import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from mstar.api_server.entrypoint import APIServer  # noqa: E402
from mstar.api_server.request_types import USAGE, ResultChunk  # noqa: E402
from mstar.api_server.served_models import ServedModels  # noqa: E402


class _Chunk(ResultChunk):
    """A result chunk, its request's id left out."""

    def __init__(self, modality, data, metadata=None, **fields):
        super().__init__(request_id="r", modality=modality, data=data, metadata=metadata or {}, **fields)


def _usage_chunks(*parts, finish="stop"):
    """A reply as the API server hands it out: text chunks, each ``(text, tokens)``, that
    carry their token count and the prompt's, then the usage chunk that closes a reply
    the engine ended (a handler that ends it first never reads that one)."""
    usage = {"prompt_tokens": 11, "completion_tokens": sum(n for _, n in parts), "finish_reason": finish}
    return [*(_Chunk("text", text, num_tokens=n, prompt_tokens=11) for text, n in parts), _Chunk(USAGE, b"", usage)]


class _StubAPI:
    """The APIServer as the agent routes use it: submit, then read the chunks
    in batches; a reader that stops early aborts the request."""

    open_result_stream = APIServer.open_result_stream
    lora_kwargs = APIServer.lora_kwargs

    def __init__(self, model_name):
        self.model_name = model_name
        self.served_models = ServedModels.of(model_name, None)
        self.limit = 4096  # the loaded model's prompt limit, which a GLM model names (check_model)
        self.model = types.SimpleNamespace(prompt_limit=lambda: self.limit)
        self.upload_dir = "/nonexistent"
        self.last_submit = None
        self.next_chunks: list = []
        self.aborted: list = []
        self.ended: dict = {}  # how each submission stopped early ended

    def submit_request(self, **kw):
        self.last_submit = kw
        return kw["request_id"]

    def submission_key(self, request_id):
        return request_id

    def abort_submission(self, key, outcome="abort"):
        # once per submission, as the real one: after a handler ends a whole
        # reply (a success), the stream's close aborts nothing more
        if key not in self.ended:
            self.ended[key] = outcome
            self.aborted.append(key)

    async def iter_result_chunk_batches(self, request_id):
        finished = False
        try:
            if self.next_chunks:
                yield list(self.next_chunks)
            finished = True
        finally:
            if not finished:
                self.abort_submission(request_id)

WEATHER = {"name": "get_weather", "description": "Weather by city",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}
CALL = b"<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"


@pytest.fixture
def client_and_stub(monkeypatch):
    import mstar.api_server

    fake_ep = types.ModuleType("mstar.api_server.entrypoint")
    stub = _StubAPI("glm52")
    fake_ep.api_server = stub
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", fake_ep)
    monkeypatch.setattr(mstar.api_server, "entrypoint", fake_ep, raising=False)

    from mstar.api_server.openai.router import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app), stub


def _body(**kw):
    return {"model": "glm-5.2", "max_tokens": 256, "messages": [{"role": "user", "content": "weather in Paris?"}],
            **kw}


def _limits():
    """A served GLM's limits: its prompt limit caps what a request lists."""
    from mstar.api_server.openai.adapters import ChatLimits

    return ChatLimits(4096)


def _to_chat(body, **kw):
    """``serving_messages.to_chat_request`` under a served GLM's limits."""
    from mstar.api_server.openai import serving_messages

    return serving_messages.to_chat_request(body, limits=_limits(), **kw)


def _events(text):
    """The data of each server-sent event; the event name must match its type."""
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        data = json.loads(lines["data"])
        assert lines["event"] == data["type"]
        out.append(data)
    return out


def test_a_conversation_translates_onto_the_chat_template(client_and_stub):
    req = _to_chat(_body(
        system=[{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Use tools."}],
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Need it.", "signature": "sig"},
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "no such city"}],
                 "is_error": True},
                {"type": "text", "text": "and Rome?"}]},
        ],
        tools=[WEATHER], tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        stop_sequences=["END"], temperature=0.2, top_k=20, metadata={"user_id": "u"},
        thinking={"type": "enabled", "budget_tokens": 2048}, max_tokens=4096,
    ))
    msgs = [m.model_dump(exclude_none=True) for m in req.messages]
    assert msgs == [
        {"role": "system", "content": "You are terse.\nUse tools."},
        {"role": "user", "content": "weather?"},
        # an input as Python's json writes it back, the text the renderer reads (multimodal.glm_messages)
        {"role": "assistant", "content": "Checking.", "reasoning_content": "Need it.", "tool_calls": [{
            "id": "toolu_1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Error: no such city"},
        {"role": "user", "content": "and Rome?"},
    ]
    extra = req.model_extra
    assert extra["tools"] == [{"type": "function", "function": {
        "name": "get_weather", "parameters": WEATHER["input_schema"], "description": "Weather by city"}}]
    assert extra["tool_choice"] == "auto" and extra["parallel_tool_calls"] is False
    assert extra["enable_thinking"] is True and extra["top_k"] == 20 and "metadata" not in extra
    assert req.max_tokens == 4096 and req.temperature == 0.2 and req.stop == ["END"]


IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}
DOCUMENT = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
IMAGE_REMOVED = "[image removed: this model can't view images]"
DOCUMENT_REMOVED = "[document removed: this model can't read documents]"


def test_an_image_or_a_document_past_the_question_reads_as_a_placeholder(client_and_stub):
    """In an earlier turn, or in a tool's result (Claude Code reading a PNG, in the last message too), an image
    or a document reaches the model as a placeholder saying it can't see it; in the last user message, it is a
    400, as that message asks about it."""
    read = [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "chart.png"}}]
    req = _to_chat(_body(messages=[
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, IMAGE, DOCUMENT]},
        {"role": "assistant", "content": read},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "chart.png"}, IMAGE, DOCUMENT]}]},
    ]))
    msgs = [m.model_dump(exclude_none=True) for m in req.messages]
    assert msgs[0] == {"role": "user", "content": f"what is this?\n{IMAGE_REMOVED}\n{DOCUMENT_REMOVED}"}
    assert msgs[2] == {"role": "tool", "tool_call_id": "t1",
                       "content": f"chart.png\n{IMAGE_REMOVED}\n{DOCUMENT_REMOVED}"}
    for media, kind in ((IMAGE, "an image, and this model can't view"), (DOCUMENT, "a document, and this model "
                                                                          "can't read")):
        last = {"role": "user", "content": [{"type": "text", "text": "and this?"}, media]}
        with pytest.raises(ValueError, match=f"^the last user message sends {kind}"):
            _to_chat(_body(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hi."},
                                     last]))
    # over HTTP: the session goes on, and the model sees the placeholder
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"It is a chart.", 4))
    r = client.post("/v1/messages", json=_body(messages=[
        {"role": "user", "content": "look at chart.png"}, {"role": "assistant", "content": read},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [IMAGE]}]}]))
    assert r.status_code == 200, r.text
    assert IMAGE_REMOVED in json.dumps(stub.last_submit["model_kwargs"]["messages"])


def test_claude_codes_request_translates():
    # the shape Claude Code 2.1.309 sends: context editing, an effort, adaptive thinking,
    # and a system message after the first user turn
    from mstar.api_server.openai import adapters

    adapter = adapters.get_adapter("glm5_next")
    req = _to_chat(_body(
        system=[{"type": "text", "text": "You are Claude Code."},
                {"type": "text", "text": "Be careful.", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": [{"type": "text", "text": "fix the test"}]},
                  {"role": "system", "content": [{"type": "text", "text": "# Environment\ncwd: /repo",
                                                  "cache_control": {"type": "ephemeral"}}]}],
        tools=[WEATHER], thinking={"type": "adaptive", "display": "updates"},
        context_management={"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        output_config={"effort": "high"}, metadata={"user_id": "{}"}, max_tokens=32000,
    ), efforts=adapter.reasoning_efforts)
    assert [(m.role, m.content) for m in req.messages] == [
        ("system", "You are Claude Code.\nBe careful."), ("user", "fix the test"),
        ("system", "# Environment\ncwd: /repo")]
    mk = adapter.chat_to_request(req, "/nonexistent", _limits()).model_kwargs
    assert [m["role"] for m in mk["messages"]] == ["system", "user", "system"]
    # keep 'all' is the template's clear_thinking off; effort high is the template's high
    assert mk["chat_template_kwargs"] == {"enable_thinking": True, "clear_thinking": False, "reasoning_effort": "high"}


# Claude Code 2.1.309's tool search, as recorded: a deferred tool, the search's call, and its
# result, which references the tool instead of describing it
_FETCH = {"name": "WebFetch", "description": "Fetches a URL.", "defer_loading": True,
          "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}
_SEARCH = {"name": "ToolSearch", "description": "Fetches deferred tools' schemas.",
           "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
_LOADED = [
    {"role": "user", "content": "read https://example.com"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "call_6a3f", "name": "ToolSearch",
                                       "input": {"query": "select:WebFetch", "max_results": 1}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_6a3f",
                                  "content": [{"type": "tool_reference", "tool_name": "WebFetch"}]}]},
]
# the two branches of the GLM-5.2 and GLM-5.3 templates that read these: the tool list skips
# deferred tools, and a result of tool references lists the tools it names
_REFERENCE_TEMPLATE = (
    "{% for t in tools %}{% set f = t['function'] %}{% if not f.defer_loading %}<tool>{{ f.name }}</tool>"
    "{% endif %}{% endfor %}"
    "{% for m in messages %}{% if m.role == 'tool' and m.content is not string %}<tool_response><tools>"
    "{% for tr in m.content %}{% for t in tools %}{% if t['function'].name == tr.name %}"
    "{{ t['function'].name }}:{{ t['function'].parameters | tojson }}{% endif %}{% endfor %}{% endfor %}"
    "</tools></tool_response>{% endif %}{% endfor %}")


def test_a_tool_search_result_lists_the_tool_it_loads():
    """A deferred tool stays out of the tool list until a result references it, and the
    reference reaches the template as the tool's name."""
    import jinja2
    import torch

    from mstar.api_server.openai import adapters
    from mstar.model.multimodal import render_chat_template

    class _Tokenizer:
        chat_template = _REFERENCE_TEMPLATE

        def apply_chat_template(self, messages, tools=None, **kw):
            text = jinja2.Environment().from_string(self.chat_template).render(messages=messages, tools=tools)
            return torch.tensor([list(text.encode())])

    adapter = adapters.get_adapter("glm5_next")
    req = _to_chat(_body(messages=_LOADED, tools=[_SEARCH, _FETCH]),
                                              efforts=adapter.reasoning_efforts)
    assert req.messages[-1].content == [{"type": "tool_reference", "name": "WebFetch"}]
    mk = adapter.chat_to_request(req, "/nonexistent", _limits()).model_kwargs
    text = bytes(render_chat_template(_Tokenizer(), "", None, mk).tolist()).decode()
    listed, response = text.split("<tool_response>")
    assert listed == "<tool>ToolSearch</tool>"
    assert response.startswith("<tools>WebFetch:") and '"url"' in response


def test_a_tool_result_with_text_keeps_its_references_for_the_template():
    """A tool turn per run of text and of references, in order, so the template
    still lists the tool a mixed result loads, and its text still reads."""
    import jinja2
    import torch

    from mstar.api_server.openai import adapters
    from mstar.model.multimodal import render_chat_template

    class _Tokenizer:
        chat_template = _REFERENCE_TEMPLATE + "{% for m in messages %}{% if m.content is string %}" \
            "[{{ m.content }}]{% endif %}{% endfor %}"

        def apply_chat_template(self, messages, tools=None, **kw):
            text = jinja2.Environment().from_string(self.chat_template).render(messages=messages, tools=tools)
            return torch.tensor([list(text.encode())])

    adapter = adapters.get_adapter("glm5_next")
    result = [{"type": "text", "text": "Found one."}, {"type": "tool_reference", "tool_name": "WebFetch"},
              {"type": "text", "text": "Use it."}]
    req = _to_chat(_body(messages=[*_LOADED[:2], {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_6a3f", "content": result}]}], tools=[_SEARCH, _FETCH]),
        efforts=adapter.reasoning_efforts)
    assert [(m.role, m.content) for m in req.messages[2:]] == [
        ("tool", "Found one."), ("tool", [{"type": "tool_reference", "name": "WebFetch"}]), ("tool", "Use it.")]
    assert {m.model_extra["tool_call_id"] for m in req.messages[2:]} == {"call_6a3f"}
    mk = adapter.chat_to_request(req, "/nonexistent", _limits()).model_kwargs
    text = bytes(render_chat_template(_Tokenizer(), "", None, mk).tolist()).decode()
    assert "<tools>WebFetch:" in text and "[Found one.]" in text and "[Use it.]" in text


def test_a_request_can_turn_its_prefix_cache_off():
    from mstar.api_server.openai import adapters

    req = _to_chat(_body(prefix_cache=False))
    mk = adapters.get_adapter("glm52").chat_to_request(req, "/nonexistent", _limits()).model_kwargs
    assert mk["prefix_cache"] is False


@pytest.mark.parametrize("effort, glm52, glm53", [
    ("low", "high", "low"), ("medium", "high", "high"), ("high", "high", "high"), ("xhigh", "max", "max"),
    ("max", "max", "max"),
])
def test_effort_maps_onto_each_templates_levels(effort, glm52, glm53):
    from mstar.api_server.openai import adapters

    for model, want in (("glm52", glm52), ("glm5_next", glm53)):
        req = _to_chat(_body(output_config={"effort": effort}),
                                                  efforts=adapters.get_adapter(model).reasoning_efforts)
        assert req.model_extra["reasoning_effort"] == want


@pytest.mark.parametrize("choice, want", [
    ({"type": "any"}, "required"),
    ({"type": "tool", "name": "get_weather"}, {"type": "function", "function": {"name": "get_weather"}}),
    ({"type": "none"}, "none"),
])
def test_tool_choice_maps_onto_chat(choice, want):
    req = _to_chat(_body(tools=[WEATHER], tool_choice=choice))
    assert req.model_extra["tool_choice"] == want


@pytest.mark.parametrize("body, message", [
    (_body(max_tokens=None), "max_tokens"),
    (_body(messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}]}]),
     "the last user message sends an image, and this model can't view images"),
    (_body(system=[{"type": "image", "source": {}}]), "system takes text blocks only; got a 'image' block"),
    (_body(tools=[{"type": "web_search_20250305", "name": "web_search"}]), "server tool"),
    (_body(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure:"}]), "prefill"),
    (_body(thinking={"type": "enabled", "budget_tokens": 512}), "budget_tokens"),
    (_body(thinking={"type": "enabled", "budget_tokens": 4096}, max_tokens=1024), "less than max_tokens"),
    (_body(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": [
        {"type": "redacted_thinking", "data": "x"}]}, {"role": "user", "content": "go"}]), "redacted_thinking"),
    (_body(container="c1"), "container"),
    (_body(stop_sequences=["", "x"]), "stop_sequences"),
    # the chat's stop caps (adapters.check_stop_strings), naming the field sent
    (_body(stop_sequences=[f"s{i}" for i in range(5)]), "stop_sequences takes at most 4 strings, got 5"),
    (_body(stop_sequences=["x" * 257]), "a stop string takes at most 256 characters"),
    (_body(tool_choice={"type": "tool"}), "name"),
    (_body(messages=[{"role": "tool", "content": "x"}]), "role"),
    (_body(context_management={"edits": [{"type": "clear_tool_uses_20250919"}]}), "context_management"),
    (_body(context_management={"edits": [{"type": "clear_thinking_20251015",
                                           "keep": {"type": "thinking_turns", "value": 1}}]}), "keep 'all'"),
    (_body(output_config={"format": {"type": "json_schema", "schema": {}}}), "constrained decoding"),
    (_body(output_config={"effort": "extreme"}), "output_config.effort"),
    (_body(prefix_cache="no"), "prefix_cache"),
    (_body(tools=[{**WEATHER, "strict": True}]), "strict schemas need constrained decoding"),
    (_body(temperature=True), "temperature must be a number, not a boolean; got True"),
    (_body(top_k=False), "top_k must be a number, not a boolean; got False"),
    (_body(thinking={"type": "adaptive", "display": "full"}), "thinking.display"),
    # the caps, the stub's prompt limit
    (_body(messages=[{"role": "user", "content": "hi"}] * 4097), "at most 4096 messages"),
    (_body(tools=[WEATHER] * 4097), "at most 4096 tools"),
    (_body(messages=[{"role": "user", "content": [{"type": "text", "text": "x"}] * 4097}]),
     "at most 4096 content blocks"),
    (_body(messages=[{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
        {"type": "tool_reference"}]}]}]), "tool_name"),
    # a forced call opens the reply, so Anthropic refuses it with thinking on too
    (_body(tools=[WEATHER], tool_choice={"type": "any"}, thinking={"type": "enabled", "budget_tokens": 1024},
           max_tokens=4096), "enable_thinking"),
])
def test_what_cannot_be_served_is_an_anthropic_400(client_and_stub, body, message):
    client, stub = client_and_stub
    r = client.post("/v1/messages", json={k: v for k, v in body.items() if v is not None})
    assert r.status_code == 400 and stub.last_submit is None
    err = r.json()
    assert err["type"] == "error" and err["error"]["type"] == "invalid_request_error"
    assert message in err["error"]["message"]


@pytest.mark.parametrize("path, body, message", [
    ("/v1/messages", _body(messages=[{"role": "user", "content": "hi"}] * 9), "messages takes at most 8 messages"),
    ("/v1/messages", _body(tools=[WEATHER] * 9), "tools takes at most 8 tools"),
    ("/v1/messages/count_tokens", {"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}] * 9},
     "messages takes at most 8 messages"),
    ("/v1/responses", {"model": "glm-5.2", "input": [{"role": "user", "content": "hi"}] * 9},
     "input takes at most 8 items"),
])
def test_an_agent_request_is_capped_by_the_loaded_models_prompt_limit(client_and_stub, path, body, message):
    """The chat's caps (``glm_chat.caps``): one past the prompt limit is refused, naming it, before it is
    translated, counted or submitted."""
    client, stub = client_and_stub
    stub.limit = 8
    r = client.post(path, json=body)
    assert r.status_code == 400 and stub.last_submit is None
    assert r.json()["error"]["message"] == message + ", as each takes a token of the model's 8-token prompt; got 9"


@pytest.mark.parametrize("path, body", [
    ("/v1/messages", _body()),
    ("/v1/responses", {"model": "glm-5.2", "input": [{"role": "user", "content": "hi"}]}),
])
def test_an_agent_request_is_translated_and_built_off_the_event_loop(client_and_stub, monkeypatch, path, body):
    """As chat builds its request (``asyncio.to_thread``): the translation and the adapter's build go over every
    message, which at the caps held the loop that serves every request."""
    import threading

    from mstar.api_server.openai import adapters, serving_messages, serving_responses

    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hi.", 1))
    threads = {}

    def recorded(name, fn):
        def run(*args, **kwargs):
            threads[name] = threading.get_ident()
            return fn(*args, **kwargs)
        return run

    for module in (serving_messages, serving_responses):
        monkeypatch.setattr(module, "to_chat_request", recorded("translated", module.to_chat_request))
    monkeypatch.setattr(adapters.GlmChatAdapter, "chat_to_request",
                        recorded("built", adapters.GlmChatAdapter.chat_to_request))
    monkeypatch.setattr(stub, "submit_request", recorded("submitted", stub.submit_request))
    assert client.post(path, json=body).status_code == 200
    assert threads["translated"] == threads["built"] != threads["submitted"]


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens", "/v1/responses"])
def test_a_method_an_agent_route_does_not_take_is_its_405_under_a_root_path_too(path):
    """Behind an ingress that keeps ``MSTAR_ROOT_PATH``'s prefix the route answers as on the bare path, in its
    protocol's shape and not the framework's ``{"detail": ...}`` (test_rust_messages.py holds mstar-server to
    the same answers)."""
    from mstar.api_server import entrypoint

    bare = TestClient(entrypoint.app).get(path)
    prefixed = TestClient(entrypoint.app, root_path="/proj/job").get("/proj/job" + path)
    assert (bare.status_code, bare.headers.get("allow"), "detail" in bare.json()) == (405, "POST", False)
    assert (prefixed.status_code, prefixed.headers.get("allow"), prefixed.json()) == (405, "POST", bare.json())


def test_a_model_without_the_api_is_an_anthropic_404(client_and_stub):
    client, stub = client_and_stub
    stub.model_name = "bagel"
    r = client.post("/v1/messages", json=_body())
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"


@pytest.mark.parametrize("stream", [False, True])
def test_the_model_field_picks_a_lora_adapter_as_on_chat(client_and_stub, stream):
    client, stub = client_and_stub
    stub.served_models = ServedModels(base=["glm52"], digests={"sql": b"\x01" * 32})
    stub.next_chunks = _usage_chunks((b"Hm.</think>Hi.", 3))
    r = client.post("/v1/messages", json=_body(model="sql", stream=stream))
    assert stub.last_submit["model_kwargs"]["lora_adapter"] == "sql"
    message = _events(r.text)[0]["message"] if stream else r.json()
    assert message["model"] == "sql"
    r = client.post("/v1/messages", json=_body(model="nope"))
    assert r.status_code == 400 and "unknown LoRA adapter" in r.json()["error"]["message"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e400", "18446744073709551617"])
def test_a_number_json_does_not_have_is_an_anthropic_400(client_and_stub, number):
    client, stub = client_and_stub
    body = json.dumps(_body(tools=[WEATHER])).replace('"type": "integer"', f'"type": "integer", "maximum": {number}')
    r = client.post("/v1/messages", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert "not JSON" in r.json()["error"]["message"] and stub.last_submit is None


def test_a_body_is_walked_for_a_wide_number_only_when_reading_it_made_one(monkeypatch):
    """`_first_wide` walks every value of a body on the event loop, for an integer past 64 bits or, in a Messages
    body, a number past a double. Only reading the body makes either, so a body that made none is not walked."""
    from mstar.api_server.openai import router

    walked = []
    first_wide = router._first_wide
    monkeypatch.setattr(router, "_first_wide", lambda body, inputs: walked.append(inputs) or first_wide(body, inputs))
    numbers = [18446744073709551615, -9223372036854775808, 1.5e308, 0]
    plain = json.dumps(_body(metadata={"n": numbers})).encode()
    for inputs in (False, True):
        assert router._json_body(plain, inputs)["metadata"] == {"n": numbers}
    assert walked == []

    kept = json.dumps(_body(messages=[{"role": "assistant", "content": [
        {"type": "tool_use", "id": "t", "name": "f", "input": {"x": "NUMBER"}}]}]))
    for number in ("18446744073709551616", "1e400"):
        body = router._json_body(kept.replace('"NUMBER"', number).encode(), inputs=True)
        assert str(body["messages"][0]["content"][0]["input"]["x"]) == number  # past the input, so kept
    assert walked == [True, True]
    with pytest.raises(ValueError, match="^18446744073709551616 is out of range$"):
        router._json_body(b'{"metadata": {"n": 18446744073709551616}}')
    assert walked == [True, True, False]


def test_a_body_nested_past_the_decoders_depth_is_an_anthropic_400(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/messages", content="[" * 100_000, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert "nests too deeply" in r.json()["error"]["message"] and stub.last_submit is None


def test_a_stop_sequence_list_past_a_cap_is_a_400(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/messages", json=_body(stop_sequences=[f"stop {i}" for i in range(10_000)]))
    assert r.status_code == 400 and stub.last_submit is None


def test_a_reply_is_a_message_with_thinking_text_and_tool_use(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Need weather.</think>", 4), (b"Checking. ", 2), (CALL, 9))
    r = client.post("/v1/messages", json=_body(tools=[WEATHER]))
    assert r.status_code == 200
    msg = r.json()
    assert msg["type"] == "message" and msg["role"] == "assistant" and msg["model"] == "glm52"
    assert msg["content"][:2] == [
        {"type": "thinking", "thinking": "Need weather.", "signature": ""},
        {"type": "text", "text": "Checking."},
    ]
    use = msg["content"][2]
    assert use["type"] == "tool_use" and use["name"] == "get_weather" and use["input"] == {"city": "Paris"}
    assert msg["stop_reason"] == "tool_use" and msg["stop_sequence"] is None
    assert msg["usage"] == {"input_tokens": 11, "output_tokens": 15}
    assert stub.last_submit["model_kwargs"]["max_output_tokens"] == 256


def test_a_call_goes_out_as_written_and_comes_back_as_the_checkpoints_template_renders_its_input(client_and_stub):
    """A call's input goes out as the parser wrote it, each value as the model wrote it: past 64 bits, past
    serde's 128 levels, a number in the model's own form. Sent back, the input renders, through the checkpoint's
    own template (vendored beside the reply reference), as that template renders the object: the call the model
    wrote, but for the form Python's json gives a number (6.02e+23). mstar-server passes on the same text
    (test_rust_messages)."""
    import pathlib
    import runpy

    pytest.importorskip("transformers")
    from mstar.model.multimodal import GLM_TEMPLATE_KWARGS, glm_messages

    client, stub = client_and_stub
    deep = "[" * 300 + "]" * 300
    values = {"id": "18446744073709551617", "x": "6.02e23", "d": deep, "s": 'a "q"'}
    call = "<tool_call>put" + "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in values.items()) + "</tool_call>"
    stub.next_chunks = _usage_chunks((b"go</think>", 1), (call.encode(), 9))
    tools = [{"name": "put", "input_schema": {"type": "object", "properties": {k: {} for k in values}}}]
    r = client.post("/v1/messages", json=_body(tools=tools))
    assert f'"input":{{"id": 18446744073709551617, "x": 6.02e23, "d": {deep}, "s": "a \\"q\\""}}' in r.text
    [use] = [block for block in r.json()["content"] if block["type"] == "tool_use"]
    turn = _body(tools=tools, messages=[
        {"role": "user", "content": "go"}, {"role": "assistant", "content": [use]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "ok"}]}])
    stub.next_chunks = _usage_chunks((b"done", 1))
    assert client.post("/v1/messages", json=turn).status_code == 200
    mk = stub.last_submit["model_kwargs"]
    assert mk["messages"][1]["tool_calls"][0]["function"]["arguments"] == json.dumps(use["input"], ensure_ascii=False)
    gen = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[2] / "scripts/gen_glm_reply_reference.py"))
    tok = gen["renderer"]("glm52")
    switches = {k: v for k, v in mk["chat_template_kwargs"].items() if k in GLM_TEMPLATE_KWARGS}
    ours = tok.apply_chat_template(glm_messages(mk["messages"]), tools=mk["tools"], tokenize=False, **switches)
    theirs = [dict(m) for m in mk["messages"]]
    theirs[1] = {**theirs[1], "tool_calls": [{**c, "function": {**c["function"], "arguments": use["input"]}}
                                              for c in theirs[1]["tool_calls"]]}
    assert ours == tok.apply_chat_template(theirs, tools=mk["tools"], tokenize=False, **switches)
    assert call.replace("6.02e23", "6.02e+23") in ours


def test_a_call_python_json_cannot_write_back_goes_out_as_text_and_comes_back_as_written(client_and_stub):
    """A lone surrogate's escape and a number past a double in a call: the reply's input holds each as text
    (``glm_chat._arg_json``), so a client that sends the history back with its JSON library, as httpx writes a
    body, can send it, and the next turn is served with the call as the model wrote it. Written raw into an
    input, which no reply holds, either is refused as the chat route refuses it in a call's arguments, and
    elsewhere in the body 1e400 is a 400 too; a value a key written twice drops is not read, as on mstar-server
    (anthropic/body.rs)."""
    from mstar.model.multimodal import glm_messages

    client, stub = client_and_stub
    values = {"v": '["\\ud800", "\\udc00x"]', "x": "[1e400, -1E+999]", "s": 'a "q"'}
    call = "<tool_call>put" + "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in values.items()) + "</tool_call>"
    stub.next_chunks = _usage_chunks((b"go</think>", 1), (call.encode(), 9))
    tools = [{"name": "put", "input_schema": {"type": "object", "properties": {k: {} for k in values}}}]
    r = client.post("/v1/messages", json=_body(tools=tools))
    [use] = [block for block in r.json()["content"] if block["type"] == "tool_use"]
    assert use["input"] == values
    history = _body(tools=tools, messages=[
        {"role": "user", "content": "go"}, {"role": "assistant", "content": [use]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "ok"}]}])
    stub.next_chunks = _usage_chunks((b"done", 1))
    r = client.post("/v1/messages", content=json.dumps(history, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                    headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text
    [msg] = [m for m in stub.last_submit["model_kwargs"]["messages"] if m.get("tool_calls")]
    [back] = [m for m in glm_messages([msg]) if m.get("tool_calls")]
    assert back["tool_calls"][0]["function"]["arguments"] == values  # strings, which the template writes bare

    turn = json.dumps({**history, "messages": [
        history["messages"][0], {"role": "assistant", "content": [{**use, "input": "INPUT"}]}, history["messages"][2]]})
    not_json = "tool call arguments are not JSON: "
    for sent, status, message in (
            (turn.replace('"INPUT"', '{"x": [1e400]}'), 400, not_json + repr('{"x": [1e400]}')),
            (turn.replace('"INPUT"', '{"v": ["\\ud800"]}'), 400, not_json + repr('{"v": ["\\ud800"]}')),
            (turn.replace('"INPUT"', '{"a": 1}').replace('"max_tokens"', '"temperature": 1e400, "max_tokens"'), 400,
             "the request body is not JSON: 1e400 is out of range"),
            (turn.replace('"INPUT"', '{"a": 1e400, "a": 1}'), 200, None)):
        stub.next_chunks = _usage_chunks((b"done", 1))
        r = client.post("/v1/messages", content=sent, headers={"content-type": "application/json"})
        assert (r.status_code, r.json().get("error", {}).get("message")) == (status, message), r.text


@pytest.mark.parametrize("finish, reason", [("stop", "end_turn"), ("length", "max_tokens")])
def test_why_a_reply_ended(client_and_stub, finish, reason):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (b"Hello", 1), finish=finish)
    assert client.post("/v1/messages", json=_body()).json()["stop_reason"] == reason


def test_a_stop_sequence_ends_the_reply_and_is_named(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (b"one two", 2), (b" three", 1), finish="length")
    msg = client.post("/v1/messages", json=_body(stop_sequences=["two"])).json()
    assert msg["content"][-1] == {"type": "text", "text": "one "}
    assert (msg["stop_reason"], msg["stop_sequence"]) == ("stop_sequence", "two")
    # the request's usage chunk is never read: the counts came with the text
    assert msg["usage"] == {"input_tokens": 11, "output_tokens": 4}
    assert stub.aborted == [stub.last_submit["request_id"]]
    assert stub.ended == {stub.last_submit["request_id"]: "success"}  # a whole reply, served


@pytest.mark.parametrize("stream", [False, True])
def test_a_stop_sequence_after_a_whole_call_is_the_stop_reason(client_and_stub, stream):
    """Anthropic gives a stop_sequence with that stop_reason only, so the stop that
    ended the reply wins over the call before it."""
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (CALL, 9), (b"Done. END and more", 4))
    r = client.post("/v1/messages", json=_body(tools=[WEATHER], stop_sequences=["END"], stream=stream))
    stop = _events(r.text)[-2]["delta"] if stream else r.json()
    assert (stop["stop_reason"], stop["stop_sequence"]) == ("stop_sequence", "END")
    if not stream:
        assert [b["type"] for b in r.json()["content"]] == ["thinking", "tool_use", "text"]


def test_a_call_cut_off_by_max_tokens_has_no_tool_use(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (CALL[:60], 6), finish="length")
    msg = client.post("/v1/messages", json=_body(tools=[WEATHER])).json()
    assert [b["type"] for b in msg["content"]] == ["thinking"] and msg["stop_reason"] == "max_tokens"


def test_the_stream_is_anthropics_event_sequence(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Need ", 1), (b"weather.</think>", 3), (b"Checking.", 2),
                                     (CALL[:45], 5), (CALL[45:], 4))
    r = client.post("/v1/messages", json=_body(tools=[WEATHER], stream=True))
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"]
    start = events[0]["message"]
    assert start["content"] == [] and start["usage"]["input_tokens"] == 11 and start["stop_reason"] is None
    blocks = [e for e in events if e["type"] == "content_block_start"]
    assert [b["content_block"]["type"] for b in blocks] == ["thinking", "text", "tool_use"]
    assert [b["index"] for b in blocks] == [0, 1, 2]
    assert blocks[2]["content_block"]["name"] == "get_weather" and blocks[2]["content_block"]["input"] == {}
    deltas = [e["delta"] for e in events if e["type"] == "content_block_delta"]
    assert "".join(d.get("thinking", "") for d in deltas) == "Need weather."
    assert "".join(d.get("text", "") for d in deltas) == "Checking."
    assert json.loads("".join(d.get("partial_json", "") for d in deltas)) == {"city": "Paris"}
    # each block stops before the next starts
    assert [e["index"] for e in events if e["type"] == "content_block_stop"] == [0, 1, 2]
    order = [(e["type"], e.get("index")) for e in events if e["type"].startswith("content_block_")]
    assert order.index(("content_block_stop", 0)) < order.index(("content_block_start", 1))
    assert events[-2]["delta"] == {"stop_reason": "tool_use", "stop_sequence": None}
    assert events[-2]["usage"] == {"output_tokens": 15}
    # a thinking block ends in a signature_delta, as Anthropic's do, of an empty signature
    thinking = [e for e in events if e.get("index") == 0]
    assert [e["type"] for e in thinking[-2:]] == ["content_block_delta", "content_block_stop"]
    assert thinking[-2]["delta"] == {"type": "signature_delta", "signature": ""}


@pytest.mark.parametrize("meanwhile", [None, '"x'], ids=["no-batches", "held-batches"])
def test_a_held_call_pings_each_ping_every_of_silence(monkeypatch, meanwhile):
    """anthropic/reply.rs's a_held_call_pings_each_ping_every_of_silence has the same streams. While a tool_use is
    held, each PING_EVERY_S the stream sends nothing is a ping, whether no batch arrives (the parser holds a value
    that is not a string whole) or held batches do (a string value streaming); the batch it waited on still comes,
    a text block never pings, and a client that leaves mid-wait ends the reply."""
    import asyncio

    from mstar.api_server.openai import reply, serving_messages

    monkeypatch.setattr(serving_messages, "PING_EVERY_S", 0.05)
    head = {"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"a": '}}]}
    last = [{"tool_calls": [{"function": {"arguments": "[1]}"}}]}, reply.Finish("tool_calls", reply.Usage(11, 4))]

    async def run(first, then, leave=False, after=2.0, meanwhile=None):
        """The stream of a reply that sends ``first``, then ``meanwhile``'s arguments every 10 ms, then ``then``
        once two pings went out, or ``after`` seconds passed (far past them, so a stream that never pings ends)."""
        go, ended = asyncio.Event(), []
        asyncio.get_running_loop().call_later(after, go.set)

        async def events():
            try:
                yield [{"reasoning_content": "x"}, *first]
                while meanwhile is not None and not go.is_set():
                    await asyncio.sleep(0.01)
                    yield [{"tool_calls": [{"function": {"arguments": meanwhile}}]}]
                await go.wait()
                yield then
            finally:
                ended.append(True)

        out, stream = [], serving_messages._stream("glm52", "msg_1", events(), reply.Usage(11))
        async for s in stream:
            out.append(s)
            if "".join(out).count("event: ping") == 2:
                if leave:
                    await stream.aclose()
                    await asyncio.sleep(0.01)
                    break
                go.set()
        # a copy: asyncio.run's shutdown would end a reply still waiting
        return [e["type"] for e in _events("".join(out))], list(ended)

    kinds, _ = asyncio.run(run([head], last, meanwhile=meanwhile))
    # between the thinking block's end and the call's, which goes out whole at the finish
    assert kinds[:5] == ["message_start", "content_block_start", "content_block_delta", "content_block_delta",
                         "content_block_stop"]
    held = ["content_block_delta"] * (len(kinds) - 13)  # what arrived while the pings went out
    assert bool(held) == (meanwhile is not None)
    assert kinds[5:] == ["ping", "ping", "content_block_start", "content_block_delta", *held,
                         "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
    kinds, _ = asyncio.run(run([{"content": "a"}], [reply.Finish("stop", reply.Usage(11, 2))], after=0.25))
    assert "ping" not in kinds
    _, ended = asyncio.run(run([head], last, leave=True, meanwhile=meanwhile))
    assert ended == [True]

    # what reading the reply raises while a call is held reaches the stream's reader, which would otherwise wait
    async def failing():
        async def events():
            yield [{"reasoning_content": "x"}, head]
            raise RuntimeError("the reply broke")
        return [s async for s in serving_messages._stream("glm52", "msg_1", events(), reply.Usage(11))]

    with pytest.raises(RuntimeError, match="the reply broke"):
        asyncio.run(asyncio.wait_for(failing(), 5))


@pytest.mark.parametrize("display, shown", [("omitted", False), ("summarized", True), ("updates", True)])
def test_thinking_display_omitted_sends_empty_thinking_blocks(client_and_stub, display, shown):
    """summarized and updates get the reasoning whole, as nothing summarizes it."""
    client, stub = client_and_stub
    for stream in (False, True):
        stub.next_chunks = _usage_chunks((b"secret plan</think>", 3), (b"Hi.", 1))
        r = client.post("/v1/messages", json=_body(thinking={"type": "adaptive", "display": display},
                                                   stream=stream))
        assert ("secret plan" in r.text) is shown
        if not stream:
            assert r.json()["content"][0] == {"type": "thinking", "thinking": "secret plan" if shown else "",
                                              "signature": ""}
        else:
            kinds = [e["delta"]["type"] for e in _events(r.text) if e["type"] == "content_block_delta"]
            assert kinds == ["thinking_delta"] * shown + ["signature_delta", "text_delta"]


def test_a_stream_reports_a_failure_in_band(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = [_Chunk("text", b"Hi</think>", num_tokens=1, prompt_tokens=3),
                        _Chunk("error", b"worker died", {"status": 500})]
    events = _events(client.post("/v1/messages", json=_body(stream=True)).text)
    assert events[-1] == {"type": "error", "error": {"type": "api_error", "message": "worker died"}}
    assert "message_stop" not in [e["type"] for e in events] and stub.aborted == []


def test_a_stream_the_engine_refuses_answers_with_its_status(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = [_Chunk("error", b"prompt too long", {"status": 400})]
    r = client.post("/v1/messages", json=_body(stream=True))
    assert r.status_code == 400
    assert r.json() == {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt too long"}}
    assert stub.aborted == []


@pytest.mark.parametrize("model_name", ["glm52", "glm5_next"])
def test_count_tokens_counts_what_the_real_model_returns(client_and_stub, model_name):
    """Both GLMs' process_prompt returns a ProcessPromptOutput, not a dict."""
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
    from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
    from mstar.model.glm52.glm52_model import Glm52Model

    client, stub = client_and_stub
    stub.model_name = model_name
    stub.model = (Glm52Model("", tokenizer_mode="byte", config_variant="full") if model_name == "glm52"
                  else Glm5NextModel(model_path_hf="", tokenizer_mode="byte"))
    body = {"model": "glm", "messages": [{"role": "user", "content": "how many tokens is this?"}]}
    req = _to_chat(body, counting=True)
    args = ADAPTER_REGISTRY[model_name].chat_to_request(req, None, _limits())
    out = stub.model.process_prompt(args.text, args.input_modalities, args.output_modalities, **args.model_kwargs)

    r = client.post("/v1/messages/count_tokens", json=body)
    assert r.status_code == 200, r.text
    assert r.json() == {"input_tokens": out.new_input_tensors["text_inputs"][0].numel()}


@pytest.mark.parametrize("model_name", ["glm52", "glm5_next"])
def test_count_tokens_counts_a_prompt_past_the_serving_limit(client_and_stub, model_name):
    """A client counts to learn whether a conversation still fits, so the count is
    the answer, where generation refuses the prompt (a `PromptTooLongError`)."""
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
    from mstar.model.base import PromptTooLongError
    from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
    from mstar.model.glm52.glm52_model import Glm52Model

    client, stub = client_and_stub
    stub.model_name = model_name
    if model_name == "glm52":
        stub.model = Glm52Model("", tokenizer_mode="byte", config_variant="full")
        limit = stub.model.config.max_prompt_tokens
    else:
        stub.model = Glm5NextModel(model_path_hf="", tokenizer_mode="byte")
        limit = stub.model.config.context_limit
    body = {"messages": [{"role": "user", "content": "x" * (limit + 1)}]}
    r = client.post("/v1/messages/count_tokens", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["input_tokens"] > limit
    req = _to_chat(body, counting=True)
    args = ADAPTER_REGISTRY[model_name].chat_to_request(req, None, _limits())
    with pytest.raises(PromptTooLongError, match="served with at most"):
        stub.model.process_prompt(args.text, args.input_modalities, args.output_modalities, **args.model_kwargs)


def test_count_tokens_checks_the_lora_adapter_its_model_names(client_and_stub):
    """As generation checks it, so an unknown adapter is not counted and then refused."""
    import torch

    client, stub = client_and_stub
    stub.served_models = ServedModels(base=["glm52"], digests={"sql": b"\x01" * 32})
    stub.model.count_prompt_tokens = lambda *a, **kw: torch.zeros(3).numel()
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/messages/count_tokens", json={**body, "model": "sql"}).json() == {"input_tokens": 3}
    r = client.post("/v1/messages/count_tokens", json={**body, "model": "nope"})
    assert r.status_code == 400 and "unknown LoRA adapter" in r.json()["error"]["message"]
    assert r.json() == client.post("/v1/messages", json={**body, "model": "nope", "max_tokens": 8}).json()


def test_count_tokens_renders_the_prompt_as_the_request_does(client_and_stub):
    """The model counts what the data worker renders for the request, each turn's
    role included, and nothing is submitted."""
    client, stub = client_and_stub
    calls = []

    def count_prompt_tokens(text, input_modalities, output_modalities, **kw):
        calls.append(((text, input_modalities, output_modalities), kw))
        return 3

    stub.model.count_prompt_tokens = count_prompt_tokens
    body = {"system": "Be brief.", "tools": [WEATHER],
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."},
                         {"role": "user", "content": "bye"}]}
    assert client.post("/v1/messages/count_tokens", json=body).json() == {"input_tokens": 3}
    assert stub.last_submit is None
    assert client.post("/v1/messages", json={**body, "model": "glm-5.2", "max_tokens": 8}).status_code == 200
    ((args, kw),) = calls
    sent = stub.last_submit
    assert args == (sent["text"], sent["input_modalities"], sent["output_modalities"])
    assert kw.pop("prompt_parts") == sent["prompt_parts"]
    assert [p.role for p in sent["prompt_parts"]] == ["system", "user", "assistant", "user"]
    # and every model kwarg the request renders with: all but its token budget
    assert kw == {k: v for k, v in sent["model_kwargs"].items() if k != "max_output_tokens"}
    r = client.post("/v1/messages/count_tokens", json={**body, "max_tokens": 5})
    assert r.status_code == 400 and "max_tokens" in r.json()["error"]["message"]
