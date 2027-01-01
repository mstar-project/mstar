"""GLM-5.2 / GLM-5.3 chat on mstar-server (``GlmChat``, rust/server/src/adapters/glm.rs).

Each chat goes to mstar-server over HTTP and the real bridge. A chat reaches the
backend as ``GlmChatAdapter`` builds it: the messages and tools in their order,
the template switches, a forced call's prefix; or is refused with a 400 in
OpenAI's error envelope. The reply comes back split into reasoning, content and
tool calls, whole and streamed, stop strings and ``parallel_tool_calls: false``
included, in every chunking of the model's bytes. Skipped unless the
``mstar_rust`` extension is installed and the server binary is built."""
import json
from dataclasses import asdict

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _Chunk, _model_stack, _StubAPIServer
from test_rust_openai_adapters import PNG, _post, _python_request

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, ChatLimits
from mstar.api_server.rust_frontend import CHAT_TEMPLATE_ENV, chat_template_facts
from mstar.utils.client_errors import scrub_paths

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather by city", "parameters": {
    "type": "object",
    "properties": {"zip": {"type": "string"}, "city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city"],
}}}
TIME = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
CALL = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value><arg_key>zip</arg_key>"
        "<arg_value>75001</arg_value></tool_call>")
ARGS = "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"


class _Limited:
    """A loaded model whose prompt is at most ``limit`` tokens (None: no limit)."""

    def __init__(self, limit):
        self.limit = limit

    def prompt_limit(self):
        return self.limit

    def get_output_sample_rate(self, modality):
        return 24000


# the served model's prompt limit, which GLM chat's caps are
LIMIT = 4096
SERVED = _Limited(LIMIT)


def _glm_stack(model, stub, loaded=SERVED, **env):
    """mstar-server for ``model`` with the chat template facts its launcher passes
    for the ``loaded`` model."""
    facts = json.dumps(chat_template_facts(ADAPTER_REGISTRY[model], loaded))
    return _model_stack(model, stub, env={CHAT_TEMPLATE_ENV: facts, **env})


def _chat(model, **fields):
    return {"model": model, "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather in Paris?"},
    ], **fields}


# ── a chat reaches the backend as GlmChatAdapter builds it ──────────────────

AGENT_TURN = [
    {"role": "developer", "content": "French."},
    {"role": "user", "content": "weather in Paris?", "name": "kirill"},
    {"role": "assistant", "content": None, "reasoning_content": "Look it up.", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"zeta": 1, "city": "Paris", "alpha": [2, {"b": 1, "a": 0}]}'}},
        {"type": "function", "function": {"name": "get_time", "arguments": {"tz": "CET", "at": "now"}}},
    ]},
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "12:00"}]},
]

GLM_CASES = {
    "plain": _chat("glm52", temperature=0.3, top_p="0.9", max_tokens=16, seed=2, top_k=5),
    "tools-and-switches": _chat("glm52", tools=[WEATHER, TIME], tool_choice="auto", enable_thinking=False,
                                chat_template_kwargs={"reasoning_effort": "high", "thinking": False,
                                                      "tokenize": False}),
    "flat-switches-win-over-nested": _chat("glm5_next", reasoning_effort="low",
                                           chat_template_kwargs={"reasoning_effort": "max", "clear_thinking": False}),
    "flat-thinking-wins-over-nested": _chat("glm52", enable_thinking=True, chat_template_kwargs={
        "enable_thinking": False, "reasoning_strength": "low"}),
    "agent-turn": {"model": "glm5_next", "messages": AGENT_TURN, "tools": [WEATHER, TIME]},
    "agent-turn-glm52": {"model": "glm52", "messages": AGENT_TURN, "tools": [TIME, WEATHER],
                         "parallel_tool_calls": True},
    "empty-arguments": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "get_time", "arguments": "  "}}]},
        {"role": "tool", "content": "noon"}]},
    "forced-one": _chat("glm52", tools=[WEATHER], tool_choice="required"),
    "forced-of-two": _chat("glm52", tools=[WEATHER, TIME], tool_choice="required"),
    "forced-named": _chat("glm52", tools=[WEATHER, TIME],
                          tool_choice={"type": "function", "function": {"name": "get_weather"}}),
    "glm53-forced-of-two": _chat("glm5_next", tools=[WEATHER, TIME], tool_choice="required"),
    "glm53-forced-named": _chat("glm5_next", tools=[WEATHER, TIME],
                                tool_choice={"type": "function", "function": {"name": "get_weather"}}),
    "tool-choice-none": _chat("glm52", tools=[WEATHER], tool_choice="none"),
    "parallel-off": _chat("glm52", tools=[WEATHER], parallel_tool_calls=False),
    "stop-strings": _chat("glm52", stop=["END", "\n\n"]),
    "stop-string": _chat("glm52", stop="END"),
    "falsy-switch-nested": _chat("glm52", chat_template_kwargs={"enable_thinking": 0}),
    "null-switch": _chat("glm52", enable_thinking=None),
    "glm53-thinking-on": _chat("glm5_next", enable_thinking=True),
    "glm53-thinking-null-nested": _chat("glm5_next", chat_template_kwargs={"enable_thinking": None}),
    "envelope-and-off-values": _chat("glm52", stream_options={"include_usage": True}, user="u1", store=False,
                                     logprobs=False, response_format={"type": "text"}, tools=[], functions=[],
                                     prefix_cache=False),
    # refusals, in the adapter's order
    "glm53-thinking-off": _chat("glm5_next", chat_template_kwargs={"enable_thinking": False}),
    "glm53-thinking-off-flat": _chat("glm5_next", enable_thinking=False),
    "flat-switch-not-a-bool": _chat("glm52", enable_thinking=0),
    "required-without-tools": _chat("glm52", tool_choice="required"),
    "tool-choice-any": _chat("glm52", tools=[WEATHER], tool_choice="any"),
    "named-unknown": _chat("glm52", tools=[WEATHER], tool_choice={"type": "function", "function": {"name": "nope"}}),
    "named-flat": _chat("glm52", tools=[WEATHER], tool_choice={"type": "function", "name": "get_weather"}),
    "forced-with-thinking": _chat("glm52", tools=[WEATHER], tool_choice="required", enable_thinking=True),
    "reply-prefix": _chat("glm52", reply_prefix="<tool_call>get_weather"),
    "parallel-not-a-bool": _chat("glm52", tools=[WEATHER], parallel_tool_calls="no"),
    "parallel-zero": _chat("glm52", tools=[WEATHER], parallel_tool_calls=0),
    "tool-without-function": _chat("glm52", tools=[{"type": "function"}]),
    "tools-a-string": _chat("glm52", tools="get_weather"),
    "tools-a-dict": _chat("glm52", tools={"name": "get_weather"}),
    "parameters-a-string": _chat("glm52", tools=[{"type": "function", "function": {"name": "f", "parameters": "{}"}}]),
    "properties-a-list": _chat("glm52", tools=[
        {"type": "function", "function": {"name": "f", "parameters": {"properties": ["a"]}}}]),
    "template-kwargs-a-string": _chat("glm52", chat_template_kwargs="thinking"),
    "five-stops": _chat("glm52", stop=["a", "b", "c", "d", "e"]),
    "stop-a-number": _chat("glm52", stop=5),
    "stop-false": _chat("glm52", stop=False),
    "stop-list-with-a-number": _chat("glm52", stop=["END", 1]),
    "empty-stop": _chat("glm52", stop=["END", ""]),
    "long-stop": _chat("glm52", stop="é" * 257),
    "legacy-functions": _chat("glm52", functions=[WEATHER["function"]]),
    "legacy-function-call": _chat("glm52", tools=[WEATHER], function_call={"name": "get_weather"}),
    "legacy-off-values": _chat("glm52", functions=[], function_call="auto"),
    "arguments-not-json": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}]},
    "arguments-a-list": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}]},
    "arguments-nan": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": '{"x": NaN}'}}]}]},
    "arguments-past-64-bits": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"id": 18446744073709551617}'}}]}]},
    # arguments text reaches the renderer as the client sent it, past serde's 128 levels too
    "arguments-as-written": {"model": "glm5_next", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": (
            ' {"ids": [-9223372036854775809, 123456789012345678901234567890], "x": 6.02e23,'
            ' "s": "\\u00e9 中文 \\ud83d\\ude00", "deep": ' + "[" * 300 + "]" * 300 + "}\n")}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]},
    "arguments-lone-surrogate": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": '{"x": "\\ud800"}'}}]}]},
    "arguments-past-a-double": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": '{"x": [1e400]}'}}]}]},
    "arguments-a-json-string": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": '"{}"'}}]}]},
    "arguments-object-past-64-bits": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": {"id": 18446744073709551617}}}]}]},
    "arguments-u64-max": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"id": 18446744073709551615}'}}]},
        {"role": "tool", "content": "ok"}]},
    "schema-bound-past-64-bits": _chat("glm52", tools=[{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"n": {"type": "integer", "maximum": 20000000000000000001}}}}}]),
    # a float is a float on both, however large; its digits read as the same double
    "schema-float-bounds": _chat("glm52", tools=[{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"n": {"type": "number", "maximum": 1e30, "minimum": -2e19,
                                               "multipleOf": 0.1, "default": 2.2250738585072014e-308}}}}}]),
    # the caps, the served model's prompt limit, refused before the chat is copied
    "messages-past-the-cap": {"model": "glm52", "messages": [{"role": "user", "content": "hi"}] * (LIMIT + 1)},
    "tools-past-the-cap": _chat("glm52", tools=[WEATHER] * (LIMIT + 1)),
    "parts-past-the-cap": {"model": "glm52", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "x"}] * (LIMIT + 1)}]},
    "calls-past-the-cap": {"model": "glm52", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}] * (LIMIT + 1)}]},
    "messages-at-the-cap": {"model": "glm52", "messages": [{"role": "user", "content": "hi"}] * LIMIT},
    # a request field under chat_template_kwargs, which every chat refuses naming it
    "nested-tools": _chat("glm52", chat_template_kwargs={"tools": [WEATHER], "reasoning_effort": "high"}),
    "nested-tool-choice": _chat("glm52", tools=[WEATHER], chat_template_kwargs={"tool_choice": "required"}),
    "nested-reply-prefix": _chat("glm5_next", chat_template_kwargs={"reply_prefix": "<tool_call>get_weather"}),
    "nested-logprobs": _chat("glm52", chat_template_kwargs={"logprobs": True}),
    "call-without-name": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}]},
    "call-without-function": {"model": "glm52", "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [{"id": "x"}]}]},
    "role-function": {"model": "glm52", "messages": [{"role": "function", "content": "x"},
                                                      {"role": "user", "content": "hi"}]},
    # a tool search's result and several calls' outputs, which only the template reads, and only in a tool turn
    "tool-references": {"model": "glm52", "messages": [{"role": "user", "content": "hi"}, {
        "role": "tool", "content": [{"type": "tool_reference", "name": "get_weather"}]}], "tools": [WEATHER]},
    "tool-outputs": {"model": "glm5_next", "messages": [{"role": "user", "content": "hi"}, {
        "role": "tool", "content": [{"tool_call_id": "a", "output": "x"}, {"tool_call_id": "b", "output": "y"}]}]},
    "tool-reference-in-a-user-turn": {"model": "glm52", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "tool_reference", "name": "get_weather"}]}]},
    "assistant-refusal": {"model": "glm52", "messages": [{"role": "user", "content": "hi"}, {
        "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}, {"type": "refusal", "refusal": None}]},
        {"role": "user", "content": "why?"}]},
    "image": {"model": "glm5_next", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]}]},
    # a refusal that quotes the client: paths cut to their base names on both
    "refusal-quoting-a-path": _chat("glm52", tools=[WEATHER], tool_choice={
        "type": "function", "function": {"name": "/srv/secrets/key.pem"}}),
    "logprobs": _chat("glm52", logprobs=True),
    "n": _chat("glm52", n=2),
}


@pytest.fixture(scope="module")
def glm_servers():
    """One mstar-server per GLM over a recording stub, for the whole module."""
    import contextlib

    with contextlib.ExitStack() as stack:
        servers = {}
        for model in ("glm52", "glm5_next"):
            stub = _GlmStub()
            port, upload = stack.enter_context(_glm_stack(model, stub))
            servers[model] = (port, upload, stub)
        yield servers


def _submission(text, input_modalities, output_modalities, model_kwargs, prompt_parts):
    """What a submit carried, the template's messages and tools also as text,
    which keeps their key order."""
    mk = model_kwargs or {}
    return {"text": text, "in": list(input_modalities), "out": list(output_modalities), "mk": mk,
            "parts": [asdict(p) for p in prompt_parts or []],
            "ordered": [json.dumps(mk.get("messages")), json.dumps(mk.get("tools"))]}


@pytest.mark.parametrize("case", sorted(GLM_CASES))
def test_a_glm_chat_reaches_the_backend_as_the_adapter_builds_it(case, glm_servers, tmp_path):
    """Over HTTP: refused with ``GlmChatAdapter``'s 400 (paths scrubbed) in OpenAI's
    error envelope, or submitted as ``GlmChatAdapter`` builds it, the template's
    messages and tools also in the same key order, which the template renders."""
    pytest.importorskip("pydantic")
    body = GLM_CASES[case]
    model = body["model"]
    try:
        want = ADAPTER_REGISTRY[model].chat_to_request(_python_request(body), tmp_path, ChatLimits.of(SERVED))
        refusal = None
    except ValueError as e:
        want, refusal = None, scrub_paths(str(e))
    port, _upload, stub = glm_servers[model]
    before = len(stub.submitted)
    status, data = _post(port, "/v1/chat/completions", body, timeout=30)
    if refusal is not None:
        assert (status, json.loads(data)) == (
            400, {"error": {"message": refusal, "type": "invalid_request_error", "code": 400}})
        assert len(stub.submitted) == before
        return
    assert status == 200, data
    sub = stub.submitted[-1]
    assert _submission(sub["text"], sub["in"], sub["out"], sub["mk"], sub["parts"]) == _submission(
        want.text, want.input_modalities, want.output_modalities, want.model_kwargs, want.prompt_parts)
    assert not sub["files"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
@pytest.mark.parametrize("where", ["tools", "arguments", "switch", "nested switch"])
def test_a_number_json_does_not_have_is_refused(number, where, glm_servers):
    """NaN, infinity, and numbers past a double are not valid JSON: mstar-server
    refuses the body with a 400 in OpenAI's error envelope without submitting it."""
    import urllib.error
    import urllib.request

    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "n": {"type": "number", "maximum": "NUMBER" if where == "tools" else 1}}}}}]
    arguments = {"n": "NUMBER" if where == "arguments" else 1}
    switches = {"clear_thinking": "NUMBER"} if where == "switch" else \
        {"chat_template_kwargs": {"clear_thinking": "NUMBER"}} if where == "nested switch" else {}
    body = json.dumps({"model": "glm52", "tools": tools, **switches, "messages": [{"role": "user", "content": "go"}, {
        "role": "assistant", "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": "f", "arguments": arguments}}]}, {"role": "tool", "tool_call_id": "c", "content": "ok"}]})
    raw = body.replace('"NUMBER"', number).encode()
    port, _upload, stub = glm_servers["glm52"]
    before = len(stub.submitted)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=raw,
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=30)
    err = json.loads(e.value.read())
    assert (e.value.code, err["error"]["type"], err["error"]["code"]) == (400, "invalid_request_error", 400)
    assert err["error"]["message"]
    assert len(stub.submitted) == before


@pytest.mark.parametrize("case, key, flat", [
    ("flat-switches-win-over-nested", "reasoning_effort", "low"),
    ("flat-thinking-wins-over-nested", "enable_thinking", True),
])
def test_a_flat_template_switch_wins_over_a_nested_one(case, key, flat, glm_servers):
    """Every chat's rule (`flatten_template_kwargs`, `_flatten_template_kwargs`): sent both ways, the flat value
    reaches the template."""
    body = GLM_CASES[case]
    assert body[key] == flat and body["chat_template_kwargs"][key] != flat
    port, _upload, stub = glm_servers[body["model"]]
    status, data = _post(port, "/v1/chat/completions", body, timeout=30)
    assert status == 200, data
    assert stub.submitted[-1]["mk"]["chat_template_kwargs"][key] == flat


@pytest.mark.parametrize("limit, over, message", [
    (8, {"messages": [{"role": "user", "content": "hi"}] * 9},
     "a chat takes at most 8 messages, as each takes a token of the model's 8-token prompt; got 9"),
    (8, {"messages": [{"role": "user", "content": "hi"}], "tools": [WEATHER] * 9},
     "a chat takes at most 8 tools, as each takes a token of the model's 8-token prompt; got 9"),
])
@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_the_caps_are_the_loaded_models_prompt_limit(model, limit, over, message):
    """The launcher passes the loaded model's prompt limit (`chat_template_facts`):
    one past it is refused with a 400 naming it, and the same chat one shorter is submitted."""
    loaded = _Limited(limit)
    at = {key: value[1:] if len(value) > 1 else value for key, value in over.items()}
    stub = _GlmStub()
    with _glm_stack(model, stub, loaded) as (port, _upload):
        status, data = _post(port, "/v1/chat/completions", {"model": model, **over}, timeout=30)
        assert (status, json.loads(data)) == (
            400, {"error": {"message": message, "type": "invalid_request_error", "code": 400}})
        assert not stub.submitted
        status, data = _post(port, "/v1/chat/completions", {"model": model, **at}, timeout=30)
        assert status == 200, data
        assert len(stub.submitted) == 1


@pytest.mark.parametrize("facts", [None, {"always_thinks": False, "template_kwargs": [], "max_items": None}],
                         ids=["no-facts", "no-prompt-limit"])
def test_mstar_server_refuses_to_start_glm_chat_without_a_prompt_limit(facts):
    """The caps are the prompt limit, so mstar-server exits at startup, naming what is missing, rather than serve
    a GLM chat without one; the launcher never passes such facts (`GlmChatAdapter.check_model`)."""
    import os
    import subprocess

    from test_rust_frontend import _free_port

    from mstar.api_server.rust_frontend import OPENAI_ADAPTER_ENV

    env = {k: v for k, v in os.environ.items() if k != CHAT_TEMPLATE_ENV}
    env[OPENAI_ADAPTER_ENV] = "GlmChatAdapter"
    if facts is not None:
        env[CHAT_TEMPLATE_ENV] = json.dumps(facts)
    run = subprocess.run([BINARY, "glm52", str(_free_port())], env=env, capture_output=True, text=True, timeout=30,
                         check=False)
    assert run.returncode != 0
    assert f"GlmChatAdapter: {'GLM chat needs' if facts is None else CHAT_TEMPLATE_ENV}" in run.stderr, run.stderr


# ── the reply comes back as the Python chat route split it ──────────────────

# the error chunk a failing engine sends: its text and status
ENGINE_FAILED = (b"engine failed", 500)


class _GlmStub(_StubAPIServer):
    """The data plane answering each submission with ``reply``'s bytes, a
    token a chunk with the prompt's 11, then the ``usage`` chunk; or an
    ``error`` chunk in place of the rest when ``fail_after`` chunks are out,
    its text and status ``error``. A reply the frontend should end itself
    (``ends_early``) waits for its abort instead of a usage chunk, so the
    abort finds the submission live."""

    def __init__(self):
        super().__init__()
        self.reply, self.finish, self.fail_after, self.ends_early = [b"ok"], "stop", None, False
        self.error = ENGINE_FAILED
        self.outcomes = {}
        self.finished = set()

    async def iter_result_chunks(self, request_id):
        try:
            async for chunk in self._chunks(request_id):
                yield chunk
        finally:
            self.finished.add(request_id)

    async def _chunks(self, request_id):
        import asyncio

        for i, data in enumerate(self.reply):
            if i == self.fail_after:
                yield _Chunk("error", self.error[0], {"status": self.error[1]})
                return
            yield _Chunk("text", data, num_tokens=1, prompt_tokens=11)
        if self.ends_early:
            for _ in range(200):
                if request_id in self.outcomes:
                    return
                await asyncio.sleep(0.05)
            return
        yield _Chunk("usage", b"", {"prompt_tokens": 11, "completion_tokens": len(self.reply),
                                    "finish_reason": self.finish})

    def abort_submission(self, key, outcome="abort"):
        if key is not None:
            self.outcomes.setdefault(key, outcome)
        super().abort_submission(key)


class _CountingModel:
    """``count_prompt_tokens`` as count_tokens calls it: a "prompt" whose length
    is that of its arguments written out, the template's messages and tools in
    their order, so two frontends count alike only for the same arguments."""

    def count_prompt_tokens(self, text, input_modalities, output_modalities, prompt_parts=None, **model_kwargs):
        parts = [asdict(p) for p in prompt_parts or []]
        kwargs = {k: model_kwargs[k] for k in sorted(model_kwargs)}
        return len(json.dumps([text, input_modalities, output_modalities, parts, kwargs], ensure_ascii=False))

    def prompt_limit(self):
        return LIMIT


# what differs per request, per frontend: timestamps, and ids, which are held to
# the same relations (an item_id names the item whose id it is, a call_id the call)
TIMES = {"created", "created_at"}
IDS = {"id", "item_id", "call_id"}


def _canonical(obj, names: dict):
    """``obj`` with timestamps blanked and each distinct id named by its kind (the
    prefix it starts with) and the order it first appears in, keys in sorted order,
    so two answers compare equal only if their ids relate alike."""
    import re

    if isinstance(obj, dict):
        out = {}
        for k, v in sorted(obj.items()):
            if k in TIMES:
                out[k] = "*"
            elif k in IDS and isinstance(v, str):
                if v not in names:
                    names[v] = f"{re.match(r'[A-Za-z]*[_-]?', v).group()}#{len(names)}"
                out[k] = names[v]
            else:
                out[k] = _canonical(v, names)
        return out
    if isinstance(obj, list):
        return [_canonical(v, names) for v in obj]
    return obj


def _answer(status, data: bytes, stream: bool):
    """The body with timestamps blanked and ids named alike (``_canonical``); a
    stream as its (event, data) pairs, its ids named across the stream."""
    names: dict = {}
    if not stream or status != 200:
        return status, _canonical(json.loads(data), names)
    events = []
    for block in data.decode().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if line and not line.startswith(":"):
                name, _, value = line.partition(":")
                fields[name] = value[1:] if value.startswith(" ") else value
        if "data" in fields:
            events.append([fields.get("event"), _canonical(json.loads(fields["data"]), names)])
    return status, events


def _rust_answer(port, stub, path, body, stream=False, headers=None):
    """mstar-server's answer, the outcomes the bridge stopped the request with,
    and what it submitted."""
    import time
    import urllib.error
    import urllib.request

    stub.outcomes, before = {}, len(stub.submitted)
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    submitted = None
    if len(stub.submitted) > before:
        sub = stub.submitted[-1]
        deadline = time.time() + 15
        while sub["rid"] not in stub.finished and time.time() < deadline:
            time.sleep(0.01)
        submitted = _submission(sub["text"], sub["in"], sub["out"], sub["mk"], sub["parts"])
    return _answer(status, raw, stream), sorted(stub.outcomes.values()), submitted


def _translated_alike(answer, submitted, want, model, tmp_path):
    """Hold mstar-server's answer and submission to ``want``: either a chat dict
    whose ``GlmChatAdapter.chat_to_request`` submission (or refusal) it must match,
    or an explicit 400 refusal message."""
    status, body = answer
    if isinstance(want, dict):
        try:
            args = ADAPTER_REGISTRY[model].chat_to_request(_python_request(want), tmp_path, ChatLimits.of(SERVED))
        except ValueError as e:
            want = scrub_paths(str(e))
        else:
            assert status == 200, body
            mk, parts = args.model_kwargs, args.prompt_parts
            assert submitted == _submission(args.text, args.input_modalities, args.output_modalities, mk, parts)
            return
    assert (status, body["error"]["message"], submitted) == (400, want, None)


TIME_CALL = "<tool_call>get_time</tool_call>"
# a call's JSON values go in as written, past 64 bits and serde's 128 levels; the rest (a lone surrogate's
# escape, 1e400, NaN, a JSON string) and a string-only value go in as text
PUT = {"type": "function", "function": {"name": "put", "parameters": {"type": "object", "properties": {
    "v": {}, "n": {"type": "number"}, "zip": {"type": "string"}, "s": {"type": "string"}, "u": {}, "big": {},
    "nan": {"type": "number"}, "q": {}, "w": {}, "e": {"type": "number"}, "z": {}, "long": {}}}}}
PUT_VALUES = {
    "v": ('{"ids": [18446744073709551617, -9223372036854775809, 123456789012345678901234567890], "deep": '
          + "[" * 300 + "]" * 300 + ', "s": "é 中文 😀 \\" \\\\ \\n \\u00e9"}'),
    "n": "6.02e23", "zip": "94110", "s": 'a < b and "q"\n\tdone', "u": '["\\ud800"]', "big": "[1e400]",
    "nan": "NaN", "q": '"quoted"', "w": '{"k":[1,2.50]}', "e": "1e5", "z": "-0", "long": "9" * 5000,
}
PUT_CALL = "<tool_call>put" + "".join(
    f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in PUT_VALUES.items()) + "</tool_call>"
UNOFFERED ="ok</think><tool_call>rm_rf<arg_key>path</arg_key><arg_value>/</arg_value></tool_call>"
# name: (model, request fields, the model's reply, its finish reason, whether the frontend ends it)
REPLY_CASES = {
    "reasoning": ("glm52", {}, "Two plus two.</think>\n\nIt is 4.", "stop", False),
    "glm53-reasoning": ("glm5_next", {}, "hmm, <b>bold</b>?</think>Hi there", "stop", False),
    "thinking-off": ("glm52", {"enable_thinking": False}, "Hello </think> there", "stop", False),
    "tool-call": ("glm52", {"tools": [WEATHER]}, "I need the weather.</think>\n" + CALL, "stop", False),
    "two-calls": ("glm5_next", {"tools": [WEATHER, TIME]}, "Plan</think>\n" + CALL + "\n" + TIME_CALL, "stop", False),
    "forced-one": ("glm52", {"tools": [WEATHER], "tool_choice": "required"}, ARGS, "stop", False),
    # a named function's call is the reply, which ends with it
    "forced-named": ("glm5_next", {"tools": [WEATHER, TIME], "tool_choice": {
        "type": "function", "function": {"name": "get_weather"}}}, ARGS, "stop", True),
    # the named call is the reply's one: a second, to another offered tool, is not markup in content
    "forced-named-then-another": ("glm52", {"tools": [WEATHER, TIME], "tool_choice": {
        "type": "function", "function": {"name": "get_weather"}}}, ARGS + "\n" + TIME_CALL, "stop", True),
    "unoffered-call": ("glm52", {"tools": [WEATHER]}, UNOFFERED, "stop", False),
    "unoffered-call-in-reasoning": ("glm52", {"tools": [WEATHER]},
                                    "think " + UNOFFERED.removeprefix("ok</think>") + " more</think>Done", "stop",
                                    False),
    "cut-in-call": ("glm52", {"tools": [WEATHER], "max_tokens": 12}, "ok</think>" + CALL[:70], "length", False),
    "single-call": ("glm52", {"tools": [WEATHER], "parallel_tool_calls": False},
                    "Plan</think>" + CALL + "\nMore" + CALL, "stop", True),
    "stop-string": ("glm52", {"stop": ["END"], "enable_thinking": False}, "abcENDdef and more", "stop", True),
    "stop-string-included": ("glm52", {"stop": ["END"], "include_stop_str_in_output": True, "enable_thinking": False},
                             "abcENDdef and more", "stop", True),
    # the space before a call, which the parser drops: an included stop that ends in it goes out through its end
    "stop-in-dropped-space-included": ("glm52", {"tools": [WEATHER], "stop": ["\n\n"],
                                                 "include_stop_str_in_output": True, "enable_thinking": False},
                                       "Done.\n\n" + CALL, "stop", True),
    "stop-not-in-reasoning": ("glm5_next", {"stop": ["END", "\n\n"]},
                              "the END of it</think>An answer, then END here", "stop", True),
    "stop-cuts-off-a-call": ("glm52", {"tools": [WEATHER], "stop": ["END"], "enable_thinking": False},
                             "doneEND" + CALL, "stop", True),
    # a stop after a whole call still finishes as "tool_calls", and the call stays in it
    "stop-after-a-call": ("glm52", {"tools": [WEATHER], "stop": ["END"], "enable_thinking": False},
                          CALL + "Done.END more", "tool_calls", True),
    "stop-after-a-call-included": ("glm52", {"tools": [WEATHER], "stop": ["END"],
                                             "include_stop_str_in_output": True, "enable_thinking": False},
                                   CALL + "Done.END more", "tool_calls", True),
    # the space the parser holds at the end of the reply: a stop in it ends the reply when it arrives, while
    # the stream is still open (the stub waits for the abort)
    "stop-in-held-space": ("glm52", {"stop": ["\n\n"], "enable_thinking": False}, "Done.\n\n", "stop", True),
    "stop-in-held-space-included": ("glm52", {"stop": ["\n\n"], "include_stop_str_in_output": True,
                                              "enable_thinking": False}, "Done.\n\n", "stop", True),
    # bytes-1 and bytes-5 cut the stop inside its characters
    "stop-split-characters": ("glm52", {"stop": ["é😀"], "enable_thinking": False}, "It is é😀 here", "stop",
                              True),
    "stop-split-characters-included": ("glm52", {"stop": ["é😀"], "include_stop_str_in_output": True,
                                                 "enable_thinking": False}, "It is é😀 here", "stop", True),
    "stop-never-matches": ("glm52", {"stop": ["\n\n"], "enable_thinking": False}, "one line, held \n", "length",
                           False),
    "length": ("glm5_next", {"max_tokens": 5}, "cut off mid reasoning", "length", False),
    "null-switch": ("glm52", {"enable_thinking": None}, "Two plus two.</think>\n\nIt is 4.", "stop", False),
    "include-usage": ("glm52", {"stream_options": {"include_usage": True}}, "r</think>Hi", "stop", False),
    "split-characters": ("glm52", {"enable_thinking": False}, "中文 😀 é", "stop", False),
    "values-as-written": ("glm5_next", {"tools": [PUT]}, "Saving.</think>" + PUT_CALL, "stop", False),
}
_PUT_RAW_KEYS = {"v", "n", "w", "e", "z", "long"}
PUT_EXPECTED_ARGS = "{" + ", ".join(
    f"{json.dumps(k)}: {v if k in _PUT_RAW_KEYS else json.dumps(v, ensure_ascii=False)}"
    for k, v in PUT_VALUES.items()
) + "}"
_WEATHER_CALL = {"name": "get_weather", "arguments": '{"city": "Paris", "days": 3, "zip": "75001"}'}
_FORCED_WEATHER_CALL = {"name": "get_weather", "arguments": '{"city": "Paris"}'}
# name: (reasoning_content, content, tool_calls, finish_reason)
REPLY_EXPECTED = {
    "reasoning": ("Two plus two.", "It is 4.", [], "stop"),
    "glm53-reasoning": ("hmm, <b>bold</b>?", "Hi there", [], "stop"),
    "thinking-off": ("", "Hello </think> there", [], "stop"),
    "tool-call": ("I need the weather.", "", [_WEATHER_CALL], "tool_calls"),
    "two-calls": ("Plan", "", [_WEATHER_CALL, {"name": "get_time", "arguments": "{}"}], "tool_calls"),
    "forced-one": ("", "", [_FORCED_WEATHER_CALL], "tool_calls"),
    "forced-named": ("", "", [_FORCED_WEATHER_CALL], "tool_calls"),
    "forced-named-then-another": ("", "", [_FORCED_WEATHER_CALL], "tool_calls"),
    "unoffered-call": ("ok", UNOFFERED.removeprefix("ok</think>"), [], "stop"),
    "unoffered-call-in-reasoning": ("think " + UNOFFERED.removeprefix("ok</think>") + " more", "Done", [], "stop"),
    "cut-in-call": ("ok", "", [{"name": "get_weather", "arguments": '{"city": "Paris</arg_val'}], "length"),
    "single-call": ("Plan", "", [_WEATHER_CALL], "tool_calls"),
    "stop-string": ("", "abc", [], "stop"),
    "stop-string-included": ("", "abcEND", [], "stop"),
    "stop-in-dropped-space-included": ("", "Done.\n\n", [], "stop"),
    "stop-not-in-reasoning": ("the END of it", "An answer, then ", [], "stop"),
    "stop-cuts-off-a-call": ("", "done", [], "stop"),
    "stop-after-a-call": ("", "Done.", [_WEATHER_CALL], "tool_calls"),
    "stop-after-a-call-included": ("", "Done.END", [_WEATHER_CALL], "tool_calls"),
    "stop-in-held-space": ("", "Done.", [], "stop"),
    "stop-in-held-space-included": ("", "Done.\n\n", [], "stop"),
    "stop-split-characters": ("", "It is ", [], "stop"),
    "stop-split-characters-included": ("", "It is é😀", [], "stop"),
    "stop-never-matches": ("", "one line, held", [], "length"),
    "length": ("cut off mid reasoning", "", [], "length"),
    "null-switch": ("Two plus two.", "It is 4.", [], "stop"),
    "include-usage": ("r", "Hi", [], "stop"),
    "split-characters": ("", "中文 😀 é", [], "stop"),
    "values-as-written": ("Saving.", "", [{"name": "put", "arguments": PUT_EXPECTED_ARGS}], "tool_calls"),
}
# how the reply's bytes are cut into chunks
CHUNKINGS = {"whole": None, "bytes-1": 1, "bytes-5": 5}


def _normalized(status, data: bytes, stream: bool):
    """The body with ids and timestamps blanked; SSE as its list of events."""
    def blank(obj):
        if isinstance(obj, dict):
            return {k: ("*" if k in ("id", "created") else blank(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [blank(v) for v in obj]
        return obj

    if not stream or status != 200:
        return status, blank(json.loads(data))
    events = [line[len("data:"):].strip() for line in data.decode().splitlines()
              if line.startswith("data:")]
    return status, [e if e == "[DONE]" else blank(json.loads(e)) for e in events]


def _pieces(text: str, size) -> list[bytes]:
    data = text.encode()
    return [data] if size is None else [data[i:i + size] for i in range(0, len(data), size)]


def _rust_reply(port, stub, body, stream):
    """The answer, and the outcomes the bridge stopped the request with once the
    data plane's side of it ended (an abort can trail the response)."""
    import time

    stub.outcomes = {}
    status, data = _post(port, "/v1/chat/completions", {**body, "stream": stream}, timeout=30)
    rid = stub.submitted[-1]["rid"]
    deadline = time.time() + 15
    while rid not in stub.finished and time.time() < deadline:
        time.sleep(0.01)
    return _normalized(status, data, stream), sorted(stub.outcomes.values())


def _collapsed(names):
    """Event names with each run of one name as one."""
    return [n for i, n in enumerate(names) if i == 0 or names[i - 1] != n]


def _folded(answer):
    """What a client makes of an answer in any chunking: a stream joined into
    its reply, and no usage, whose token counts follow the chunks."""
    status, body = answer
    if status != 200:
        return answer
    if isinstance(body, dict):
        return status, {k: v for k, v in body.items() if k != "usage"}
    if body and isinstance(body[0], dict | str):  # chat: data lines
        reply = {"reasoning_content": "", "content": "", "tool_calls": [], "finish_reason": None, "tail": []}
        for event in body:
            if event == "[DONE]" or "error" in event:
                reply["tail"].append(event)
                continue
            for choice in event["choices"]:
                delta = choice["delta"]
                for key in ("reasoning_content", "content"):
                    reply[key] += delta.get(key) or ""
                for call in delta.get("tool_calls", []):
                    if "id" in call:
                        reply["tool_calls"].append({"name": call["function"]["name"], "arguments": ""})
                    reply["tool_calls"][call["index"]]["arguments"] += call["function"]["arguments"]
                reply["finish_reason"] = choice["finish_reason"] or reply["finish_reason"]
        return status, reply
    names = _collapsed([name for name, _ in body])
    final = [data["response"] for _, data in body if "response" in data]
    if final:  # responses: the last response object holds every item whole
        return status, (names, {k: v for k, v in final[-1].items() if k != "usage"})
    blocks, stop = {}, None  # messages
    for name, data in body:
        if name == "content_block_start":
            blocks[data["index"]] = dict(data["content_block"])
        elif name == "content_block_delta":
            for key, value in data["delta"].items():
                if key != "type":
                    blocks[data["index"]][key] = blocks[data["index"]].get(key, "") + value
        elif name in ("message_delta", "error"):
            stop = data.get("delta", data)
    return status, (names, blocks, stop)


@pytest.mark.parametrize("case", sorted(REPLY_CASES))
def test_mstar_server_splits_a_glm_reply(case):
    """Every GLM reply case splits into the expected reasoning, content, tool calls
    and finish_reason, whole and streamed, identically across every chunking."""
    model, fields, reply, finish, ends_early = REPLY_CASES[case]
    want_reasoning, want_content, want_calls, want_finish = REPLY_EXPECTED[case]
    want_outcomes = ["success"] if ends_early else []
    include_usage = bool((fields.get("stream_options") or {}).get("include_usage"))
    body = _chat(model, **fields)
    stub = _GlmStub()
    stub.finish, stub.ends_early = finish, ends_early
    baseline = {}
    with _glm_stack(model, stub) as (port, _upload):
        for chunking, size in CHUNKINGS.items():
            stub.reply = _pieces(reply, size)
            for stream in (False, True):
                answer, outcomes = _rust_reply(port, stub, body, stream)
                assert outcomes == want_outcomes, (chunking, stream)
                status, payload = answer
                assert status == 200, (chunking, stream, payload)
                if not stream:
                    assert (payload["object"], payload["model"]) == ("chat.completion", model)
                    choice = payload["choices"][0]
                    msg = choice["message"]
                    assert msg["role"] == "assistant"
                    assert msg.get("reasoning_content", "") == want_reasoning
                    assert ("reasoning_content" in msg) == bool(want_reasoning)
                    assert msg["content"] == (None if not want_content and want_calls else want_content)
                    assert ("tool_calls" in msg) == bool(want_calls)
                    assert [c["function"] for c in msg.get("tool_calls", [])] == want_calls
                    assert all(c["type"] == "function" for c in msg.get("tool_calls", []))
                    assert choice["finish_reason"] == want_finish
                    usage = payload["usage"]
                    assert usage["prompt_tokens"] == 11 and usage["completion_tokens"] > 0
                    assert usage["total_tokens"] == 11 + usage["completion_tokens"]
                else:
                    assert payload[-1] == "[DONE]"
                    assert payload[0]["choices"][0]["delta"]["role"] == "assistant"
                    if include_usage:
                        assert payload[-2]["choices"] == []
                        usage = payload[-2]["usage"]
                        assert usage["prompt_tokens"] == 11 and usage["completion_tokens"] > 0
                        assert usage["total_tokens"] == 11 + usage["completion_tokens"]
                        assert payload[-3]["choices"][0]["finish_reason"] == want_finish
                    else:
                        assert payload[-2]["choices"][0]["finish_reason"] == want_finish
                    assert _folded(answer)[1] == {
                        "reasoning_content": want_reasoning,
                        "content": want_content,
                        "tool_calls": want_calls,
                        "finish_reason": want_finish,
                        "tail": ["[DONE]"],
                    }
                folded = _folded(answer)
                if stream not in baseline:
                    baseline[stream] = folded
                else:
                    assert folded == baseline[stream], (chunking, stream)


def _checkpoint_renderer(model):
    """What a submission's messages and tools render to, a generation prompt after them, through the
    checkpoint's own chat template (vendored beside the reply reference)."""
    import runpy
    from pathlib import Path

    pytest.importorskip("transformers")
    from mstar.model.multimodal import GLM_TEMPLATE_KWARGS, glm_messages

    gen = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/gen_glm_reply_reference.py"))
    tok = gen["renderer"](model)

    def rendered(mk):
        switches = {k: v for k, v in mk.get("chat_template_kwargs", {}).items() if k in GLM_TEMPLATE_KWARGS}
        return tok.apply_chat_template(glm_messages(mk["messages"]), tools=mk.get("tools"),
                                       add_generation_prompt=True, tokenize=False, **switches)

    return rendered


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_call_mstar_server_read_renders_back_as_the_model_wrote_it(model):
    """The round trip on mstar-server: the call it reads from the model's reply, sent back unchanged as
    history, reaches the backend as what the checkpoint's own template renders to the reply the model wrote,
    token for token; test_glm_chat.py holds the Python route to it."""
    rendered = _checkpoint_renderer(model)
    reply = "Saving.</think>" + PUT_CALL
    body = {"model": model, "messages": [{"role": "user", "content": "save it"}], "tools": [PUT]}
    stub = _GlmStub()
    with _glm_stack(model, stub) as (port, _upload):
        stub.reply = [reply.encode()]
        status, data = _post(port, "/v1/chat/completions", body, timeout=30)
        assert status == 200, data
        prompt = rendered(stub.submitted[-1]["mk"])
        message = json.loads(data)["choices"][0]["message"]
        call = message["tool_calls"][0]
        history = {**body, "messages": [*body["messages"], message,
                                        {"role": "tool", "tool_call_id": call["id"], "content": "saved"}]}
        status, data = _post(port, "/v1/chat/completions", history, timeout=30)
        assert status == 200, data
        whole = rendered(stub.submitted[-1]["mk"])
    assert whole.startswith(prompt)
    assert whole[len(prompt):].startswith(reply + "<|observation|>")


# values a client's JSON library cannot send back as JSON: Python's json writes a number past a double as
# Infinity, which both frontends refuse, and cannot encode a lone surrogate
PAST_JSON = {"n": "-1e999", "big": "[1e400]", "u": '["\\ud800"]',
             "v": '{"\\udc00": [1.7976931348623159e308, "\\ude00x"]}'}


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_value_a_json_library_cannot_send_back_is_text_and_renders_back_as_written(model, tmp_path):
    """A number past a double and a lone surrogate's escape in a call: mstar-server writes each as text. A
    client that reads the arguments and writes them back with its JSON library, as httpx sends a body, then
    sends that text, which reaches the backend as ``GlmChatAdapter`` builds it, and the next prompt renders
    the reply the model wrote, token for token."""
    pytest.importorskip("pydantic")
    rendered = _checkpoint_renderer(model)
    reply = "Saving.</think><tool_call>put" + "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in PAST_JSON.items()) + "</tool_call>"
    body = {"model": model, "messages": [{"role": "user", "content": "save it"}], "tools": [PUT]}
    stub = _GlmStub()
    with _glm_stack(model, stub) as (port, _upload):
        stub.reply = [reply.encode()]
        status, data = _post(port, "/v1/chat/completions", body, timeout=30)
        assert status == 200, data
        prompt = rendered(stub.submitted[-1]["mk"])
        message = json.loads(data)["choices"][0]["message"]
        call = message["tool_calls"][0]
        assert call["function"]["name"] == "put"
        assert json.loads(call["function"]["arguments"]) == PAST_JSON
        sent = json.dumps(json.loads(call["function"]["arguments"]), ensure_ascii=False, allow_nan=False)
        sent.encode("utf-8")
        history = {**body, "messages": [
            *body["messages"],
            {**message, "tool_calls": [{**call, "function": {**call["function"], "arguments": sent}}]},
            {"role": "tool", "tool_call_id": call["id"], "content": "saved"}]}
        status, data = _post(port, "/v1/chat/completions", history, timeout=30)
        assert status == 200, data
        sub = stub.submitted[-1]
    want = ADAPTER_REGISTRY[model].chat_to_request(_python_request(history), tmp_path, ChatLimits.of(SERVED))
    assert _submission(sub["text"], sub["in"], sub["out"], sub["mk"], sub["parts"]) == _submission(
        want.text, want.input_modalities, want.output_modalities, want.model_kwargs, want.prompt_parts)
    whole = rendered(sub["mk"])
    assert whole.startswith(prompt)
    assert whole[len(prompt):].startswith(reply + "<|observation|>")


def test_a_reply_that_fails_mid_stream_is_an_in_band_error():
    """Whole: the error's status and OpenAI body. Streamed: partial deltas, then
    the in-band error, then ``[DONE]``."""
    body = _chat("glm52", tools=[WEATHER])
    stub = _GlmStub()
    stub.reply, stub.fail_after = _pieces("plan</think>Checking " + CALL, 7), 4
    err = {"error": {"message": "engine failed", "type": "server_error", "code": 500}}
    with _glm_stack("glm52", stub) as (port, _upload):
        (status, whole), outcomes = _rust_reply(port, stub, body, False)
        assert (status, whole, outcomes) == (500, err, [])
        (status, events), outcomes = _rust_reply(port, stub, body, True)
        assert (status, outcomes) == (200, [])
        assert events[-2:] == [err, "[DONE]"]
        assert _folded((status, events))[1] == {
            "reasoning_content": "plan",
            "content": "Checking",
            "tool_calls": [],
            "finish_reason": None,
            "tail": [err, "[DONE]"],
        }


def test_a_plain_chat_stream_that_fails_ends_as_a_glm_one():
    """A chat that parses nothing and sends no stop strings streams through the same writer: a
    failure is the error, then ``[DONE]``, whatever the model."""
    model = "qwen3_5_0.8b"
    body = {"model": model, "messages": [{"role": "user", "content": "weather in Paris?"}]}
    assert ADAPTER_REGISTRY[model].make_output_parser(None) is None
    stub = _GlmStub()
    stub.reply, stub.fail_after = _pieces("It is sunny in Paris today.", 6), 3
    err = {"error": {"message": "engine failed", "type": "server_error", "code": 500}}
    with _model_stack(model, stub) as (port, _upload):
        (status, events), outcomes = _rust_reply(port, stub, body, True)
    assert (status, outcomes) == (200, [])
    assert events[-2:] == [err, "[DONE]"]
    assert _folded((status, events))[1] == {
        "reasoning_content": "",
        "content": "It is sunny in Par",
        "tool_calls": [],
        "finish_reason": None,
        "tail": [err, "[DONE]"],
    }


@pytest.mark.parametrize("include", [False, True], ids=["cut", "included"])
@pytest.mark.parametrize("model", ["qwen3_5_0.8b", "ripple_65b"])
def test_a_plain_chat_ends_at_a_stop_string(model, include):
    """Every chat takes ``stop``: a reply with no parser ends at the first stop string, whole and streamed, in
    every chunking, with the stop cut off unless ``include_stop_str_in_output``, and its request ends in the
    engine as a success."""
    body = {"model": model, "messages": [{"role": "user", "content": "weather in Paris?"}],
            "stop": ["END"], "include_stop_str_in_output": include}
    want = "It is sunnyEND" if include else "It is sunny"
    stub = _GlmStub()
    stub.ends_early = True
    with _model_stack(model, stub) as (port, _upload):
        for chunking, size in CHUNKINGS.items():
            stub.reply = _pieces("It is sunnyEND in Paris today.", size)
            for stream in (False, True):
                (status, payload), outcomes = _rust_reply(port, stub, body, stream)
                assert (status, outcomes) == (200, ["success"]), (chunking, stream, payload)
                if stream:
                    assert _folded((status, payload))[1] == {
                        "reasoning_content": "", "content": want, "tool_calls": [], "finish_reason": "stop",
                        "tail": ["[DONE]"],
                    }, (chunking, stream)
                else:
                    choice = payload["choices"][0]
                    assert (choice["message"]["content"], choice["finish_reason"]) == (want, "stop"), chunking


def _refused_in_the_data_worker(exc: Exception) -> tuple[bytes, int]:
    """The text and status of the error chunk the data worker sends for a request it refuses at intake
    (``PreprocessWorkerThread._fail_request``), without its thread."""
    import queue

    from mstar.api_server.data_worker import PreprocessWorkerThread

    worker = type("_Intake", (), {"_fail_request": PreprocessWorkerThread._fail_request})()
    worker.out_queue = queue.Queue()
    worker._fail_request("r1", exc, "preprocessing", abort=False, intake=True)
    chunk = worker.out_queue.get_nowait()
    return chunk.data, chunk.metadata["status"]


def test_a_prompt_the_data_worker_refuses_is_a_400_in_its_own_words_on_every_route():
    """A prompt past the model's limit is refused in the data worker (the GLMs' ``process_prompt`` raises a
    `PromptTooLongError`), before any output: chat, Messages and Responses answer a 400 with the refusal as it
    was raised, in each route's error envelope, streamed too."""
    from mstar.model.base import PromptTooLongError

    refusal = "prompt is 70000 tokens; GLM-5.3 is served with at most 65536"
    question = [{"role": "user", "content": "weather in Paris?"}]
    routes = {
        "/v1/chat/completions": _chat("glm5_next"),
        "/v1/messages": {"model": "glm5_next", "max_tokens": 256, "messages": question},
        "/v1/responses": {"model": "glm5_next", "input": question},
    }
    expected = {
        "/v1/chat/completions": (400, {"error": {"message": refusal, "type": "invalid_request_error", "code": 400}}),
        "/v1/messages": (400, {"type": "error", "error": {"type": "invalid_request_error", "message": refusal}}),
        "/v1/responses": (400, {"error": {"message": refusal, "type": "invalid_request_error", "code": 400}}),
    }
    stub = _GlmStub()
    stub.reply, stub.fail_after, stub.error = [b"ok"], 0, _refused_in_the_data_worker(PromptTooLongError(refusal))
    with _glm_stack("glm5_next", stub) as (port, _upload):
        for path, body in routes.items():
            for stream in (False, True):
                answer, _outcomes, _sent = _rust_answer(port, stub, path, {**body, "stream": stream}, stream)
                assert answer == expected[path], (path, stream)


def test_a_client_that_leaves_mid_reply_aborts_it():
    """Leaving mid-stream stops the request in the engine as an abort, not as
    a reply the client had whole."""
    from test_rust_release import _leave, _until

    stub = _GlmStub()
    stub.reply, stub.ends_early = [b"Plan</think>", b"Hello", b" there"], True
    with _glm_stack("glm52", stub) as (port, _upload):
        _leave(port, "/v1/chat/completions", json.dumps(_chat("glm52", stream=True)).encode(), read=b"Hello")
        _until(lambda: stub.outcomes, what="the abort")
    assert list(stub.outcomes.values()) == ["abort"]
