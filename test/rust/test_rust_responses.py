"""OpenAI's ``/v1/responses`` on mstar-server (``rust/server/src/responses/``),
stateless, for Codex on the GLMs.

Each request goes to mstar-server over the real bridge. A request is refused in
OpenAI's error envelope, or translated into the chat submitted by the live
``GlmChatAdapter``: the template's messages and tools in their order. A reply
comes back as an OpenAI response object or its SSE stream with the expected
output items, status, and outcome; cut into smaller chunks, the model's bytes
must come to the same reply. Skipped unless the ``mstar_rust`` extension is
installed and the server binary is built."""
import contextlib
import json

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY
from test_rust_glm_chat import (
    CALL,
    LIMIT,
    WEATHER,
    _folded,
    _glm_stack,
    _GlmStub,
    _pieces,
    _rust_answer,
    _translated_alike,
)

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

TOOL = {"type": "function", "name": "get_weather", "description": "Weather by city",
        "parameters": WEATHER["function"]["parameters"], "strict": False}
# why a request past a cap (the served prompt limit, LIMIT) is refused
WHY = f", as each takes a token of the model's {LIMIT}-token prompt"
# what an image or a file the model can't take reads as (reply.media_text)
IMAGE_REMOVED = "[image removed: this model can't view images]"
DOCUMENT_REMOVED = "[document removed: this model can't read documents]"


def _codex(model="glm52", **fields):
    return {"model": model, "input": [{"type": "message", "role": "user",
                                       "content": [{"type": "input_text", "text": "weather in Paris?"}]}], **fields}


def _chat(model="glm52", **fields):
    """The chat ``_codex(model)`` asks for, with ``fields``."""
    return {"model": model, "messages": [{"role": "user", "content": "weather in Paris?"}], "stream": False, **fields}


# TOOL as a chat tool: the client's keys in its order, which the template renders
CHAT_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather by city", "parameters": WEATHER["function"]["parameters"]}}


CODEX_TURN = [
    {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be careful."}]},
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
    {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Need it."}],
     "encrypted_content": None},
    {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather",
     "arguments": '{"zip": "75001", "city": "Paris"}'},
    {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "It is sunny."}]},
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "and Rome?"}]},
]

# name: (Responses body, the chat it asks for or its refusal)
REQUEST_CASES = {
    "codex-turn": (_codex(
        "glm5_next", instructions="You are Codex.", input=CODEX_TURN, tools=[TOOL], tool_choice="auto",
        parallel_tool_calls=False, reasoning={"effort": "medium", "summary": "auto"}, store=False,
        include=["reasoning.encrypted_content"], text={"format": {"type": "text"}, "verbosity": "medium"},
        prompt_cache_key="k", metadata={"a": "b"}, client_metadata={"c": "d"}, stream_options={"x": 1},
        service_tier="auto", truncation="disabled", user="u", safety_identifier="s", max_output_tokens=4096,
        temperature=0.7, top_p=0.95),
        _chat(
            "glm5_next",
            messages=[
                {"role": "system", "content": "You are Codex."},
                {"role": "developer", "content": "Be careful."},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need it.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"zip\": \"75001\", \"city\": \"Paris\"}",
                            },
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                {"role": "assistant", "content": "It is sunny."},
                {"role": "user", "content": "and Rome?"},
            ],
            max_tokens=4096,
            temperature=0.7,
            top_p=0.95,
            parallel_tool_calls=False,
            tools=[CHAT_TOOL],
            tool_choice="auto",
            reasoning_effort="high",
        )),
    "string-input": ({"model": "glm52", "input": "hello"},
        _chat(messages=[{"role": "user", "content": "hello"}])),
    "reasoning-then-message": (_codex(input=[
        {"type": "message", "role": "user", "content": "q"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "From the summary."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]},
        {"type": "message", "role": "user", "content": "again"}]),
        _chat(
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "From the summary.", "content": "No."},
                {"role": "user", "content": "again"},
            ],
        )),
    "two-calls-one-turn": (_codex(input=[
        {"type": "message", "role": "user", "content": "q"},
        {"type": "function_call", "call_id": "a", "name": "get_weather", "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "get_weather", "arguments": '{"city": "Rome"}'},
        {"type": "function_call_output", "call_id": "a", "output": [{"type": "input_text", "text": "rain"}]},
        {"type": "function_call_output", "call_id": "b", "output": "sun"}], tools=[TOOL]),
        _chat(
            messages=[
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        },
                        {
                            "id": "b",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "a", "content": "rain"},
                {"role": "tool", "tool_call_id": "b", "content": "sun"},
            ],
            tools=[CHAT_TOOL],
        )),
    "effort-none": (_codex(reasoning={"effort": "none"}),
        _chat(enable_thinking=False)),
    "effort-xhigh": (_codex(reasoning={"effort": "xhigh"}),
        _chat(reasoning_effort="max")),
    "effort-minimal-glm53": (_codex("glm5_next", reasoning={"effort": "minimal"}),
        _chat("glm5_next", reasoning_effort="low")),
    "effort-high-glm53": (_codex("glm5_next", reasoning={"effort": "high"}),
        _chat("glm5_next", reasoning_effort="high")),
    "prefix-cache-off": (_codex(prefix_cache=False),
        _chat(prefix_cache=False)),
    "tool-choice-function": (_codex(tools=[TOOL], tool_choice={"type": "function", "name": "get_weather"}),
        _chat(tools=[CHAT_TOOL], tool_choice={"type": "function", "function": {"name": "get_weather"}})),
    "tool-choice-required": (_codex(tools=[TOOL], tool_choice="required"),
        _chat(tools=[CHAT_TOOL], tool_choice="required")),
    "tool-without-parameters": (_codex(tools=[{"type": "function", "name": "now"}]),
        _chat(
            tools=[
                {
                    "type": "function",
                    "function": {"name": "now", "parameters": {"type": "object", "properties": {}}},
                },
            ],
        )),
    # the template renders a tool's keys in the order they come: the client's
    "tool-keys-in-the-clients-order": (_codex(tools=[{"parameters": TOOL["parameters"], "type": "function",
                                                      "description": "Weather by city", "name": "get_weather"}]),
        _chat(tools=[{"type": "function", "function": {"parameters": TOOL["parameters"],
                                                       "description": "Weather by city", "name": "get_weather"}}])),
    "store-zero": (_codex(store=0),
        _chat()),
    "top-logprobs-false": (_codex(top_logprobs=False),
        _chat()),
    "stream-off-values": (_codex(stream=None, background=False, conversation=None),
        _chat()),
    "glm53-effort-none": (_codex("glm5_next", reasoning={"effort": "none"}),
        _chat("glm5_next", enable_thinking=False)),
    "not-an-object": ([_codex()],
        "the request body must be a JSON object"),
    "unknown-field": (_codex(modalities=["text"]),
        "unsupported field(s) ['modalities']"),
    "previous-response-id": (_codex(previous_response_id="resp_1"),
        "previous_response_id='resp_1' is not served: responses are stateless and not stored"),
    "store-true": (_codex(store=True),
        "store=True is not served: responses are stateless and not stored"),
    "background": (_codex(background=True),
        "background=True is not served: responses are stateless and not stored"),
    "top-logprobs": (_codex(top_logprobs=5),
        "top_logprobs=5 is not served: responses are stateless and not stored"),
    "truncation-auto": (_codex(truncation="auto"),
        "truncation='auto' is not served: responses are stateless and not stored"),
    "service-tier-flex": (_codex(service_tier="flex"),
        "service_tier='flex' is not served: responses are stateless and not stored"),
    "include-other": (_codex(include=["message.output_text.logprobs"]),
        "include takes only 'reasoning.encrypted_content'; got ['message.output_text.logprobs']"),
    "text-json-schema": (_codex(text={"format": {"type": "json_schema", "schema": {}}}),
        "text takes the text format only, structured output needs constrained decoding; got {'format': "
        "{'type': 'json_schema', 'schema': {}}}"),
    "text-verbosity-low": (_codex(text={"verbosity": "low"}),
        "text takes the text format only, structured output needs constrained decoding; got {'verbosity': 'low'}"),
    "text-a-string": (_codex(text="plain"),
        "text takes the text format only, structured output needs constrained decoding; got 'plain'"),
    "input-empty": (_codex(input=[]),
        "input must be a string or a non-empty list of items"),
    "input-item-a-string": (_codex(input=["hi"]),
        "input items are objects; got 'hi'"),
    "item-web-search": (_codex(input=[{"type": "web_search_call", "id": "w"}]),
        "input item type 'web_search_call' is not served; send message, function_call, function_call_output "
        "or reasoning items"),
    "role-tool": (_codex(input=[{"type": "message", "role": "tool", "content": "x"}]),
        "a message's role must be user, assistant, system or developer, not 'tool'"),
    # an image or a file: a placeholder in an earlier user message or a call's output, a 400 in the last user message
    "image-in-the-last-message": (_codex(input=[{"type": "message", "role": "user",
                                                "content": [{"type": "input_image", "image_url": "data:"}]}]),
        "the last user message sends an image, and this model can't view images"),
    "file-in-the-last-message": (_codex(input=[{"type": "message", "role": "user",
                                               "content": [{"type": "input_file", "file_data": "JVBE"}]}]),
        "the last user message sends a document, and this model can't read documents"),
    "image-in-a-developer-message": (_codex(input=[
        {"type": "message", "role": "developer", "content": [{"type": "input_image", "image_url": "data:"}]},
        {"type": "message", "role": "user", "content": "q"}]),
        "a developer message's content takes text parts only; got 'input_image' (the model reads text)"),
    "media-in-history": (_codex(input=[
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "what is this? "}, {"type": "input_image", "image_url": "data:"},
            {"type": "input_file", "file_id": "file_1"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I can't see it."}]},
        {"type": "message", "role": "user", "content": "fine"}]),
        _chat(messages=[
            {"role": "user", "content": "what is this? " + IMAGE_REMOVED + DOCUMENT_REMOVED},
            {"role": "assistant", "content": "I can't see it."},
            {"role": "user", "content": "fine"}])),
    # Codex's view_image: the image comes back in the call's output, the last item
    "image-in-a-call-output": (_codex(input=[
        {"type": "message", "role": "user", "content": "look at chart.png"},
        {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": '{"path": "chart.png"}'},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_image", "image_url": "data:image/png;base64,iVBO", "detail": "high"}]}]),
        _chat(messages=[
            {"role": "user", "content": "look at chart.png"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "view_image", "arguments": '{"path": "chart.png"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": IMAGE_REMOVED}])),
    "audio-in-history": (_codex(input=[
        {"type": "message", "role": "user", "content": [{"type": "input_audio", "input_audio": {}}]},
        {"type": "message", "role": "user", "content": "q"}]),
        "a user message's content takes text parts only; got 'input_audio' (the model reads text)"),
    "content-a-number": (_codex(input=[{"type": "message", "role": "user", "content": 5}]),
        "a user message's content must be a string or a list of content parts"),
    "function-call-missing-name": (_codex(input=[{"type": "message", "role": "user", "content": "q"},
                                                {"type": "function_call", "call_id": "a", "arguments": "{}"}]),
        "a function_call item needs its call_id, name and arguments"),
    "output-missing-call-id": (_codex(input=[{"type": "function_call_output", "output": "x"}]),
        "a function_call_output item needs its call_id"),
    "encrypted-only-reasoning": (_codex(input=[{"type": "reasoning", "summary": [], "encrypted_content": "e"},
                                              {"type": "message", "role": "user", "content": "q"}]),
        "a reasoning item with only encrypted_content cannot be read; send its content"),
    "reasoning-not-text": (_codex(input=[{"type": "reasoning", "content": [{"type": "reasoning_text", "text": 5}]},
                                        {"type": "message", "role": "user", "content": "q"}]),
        "a reasoning item's content and summary are text parts; got {'type': 'reasoning', 'content': "
        "[{'type': 'reasoning_text', 'text': 5}]}"),
    "ends-with-assistant": (_codex(input=[{"type": "message", "role": "user", "content": "q"},
                                         {"type": "message", "role": "assistant", "content": "a"}]),
        "the input ends with an assistant turn; end with a user message or a function_call_output"),
    "tool-web-search": (_codex(tools=[{"type": "web_search"}]),
        "tools take function tools only; 'web_search' is not served"),
    "tool-no-name": (_codex(tools=[{"type": "function"}]),
        "a function tool needs a name; got {'type': 'function'}"),
    "tool-strict": (_codex(tools=[{**TOOL, "strict": True}]),
        "tool 'get_weather': strict schemas need constrained decoding; send strict: false"),
    "tools-not-a-list": (_codex(tools={"type": "function"}),
        "tools must be a list"),
    "tool-choice-bad": (_codex(tools=[TOOL], tool_choice={"type": "custom"}),
        "tool_choice takes 'auto', 'none', 'required' or a function by name; got {'type': 'custom'}"),
    "reasoning-a-string": (_codex(reasoning="high"),
        "reasoning must be an object; got 'high'"),
    "reasoning-summary-detailed": (_codex(reasoning={"summary": "detailed"}),
        "reasoning.summary='detailed': no summary is made; the reasoning comes whole"),
    "effort-bad": (_codex(reasoning={"effort": "max"}),
        "reasoning.effort takes none, minimal, low, medium, high or xhigh; got 'max'"),
    "prefix-cache-not-a-bool": (_codex(prefix_cache=1),
        "prefix_cache must be a boolean; got 1"),
    "max-output-tokens-bool": (_codex(max_output_tokens=True),
        "max_output_tokens must be a number, not a boolean; got True"),
    "top-p-bool": (_codex(top_p=False),
        "top_p must be a number, not a boolean; got False"),
    "reasoning-content-a-number": (_codex(input=[{"type": "reasoning", "content": 7},
                                                {"type": "message", "role": "user", "content": "q"}]),
        "a reasoning item's content and summary are text parts; got {'type': 'reasoning', 'content': 7}"),
    "reasoning-summary-a-string": (_codex(input=[{"type": "reasoning", "summary": "plan"},
                                                {"type": "message", "role": "user", "content": "q"}]),
        "a reasoning item's content and summary are text parts; got {'type': 'reasoning', 'summary': 'plan'}"),
    # the caps, the served model's prompt limit, refused before the request is translated
    "input-past-the-cap": (_codex(input=[{"type": "message", "role": "user", "content": "hi"}] * (LIMIT + 1)),
        f"input takes at most {LIMIT} items{WHY}; got {LIMIT + 1}"),
    "tools-past-the-cap": (_codex(tools=[TOOL] * (LIMIT + 1)),
        f"tools takes at most {LIMIT} tools{WHY}; got {LIMIT + 1}"),
    "parts-past-the-cap": (_codex(input=[
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}] * (LIMIT // 2)},
        {"type": "function_call_output", "call_id": "c",
         "output": [{"type": "input_text", "text": "x"}] * (LIMIT // 2 + 1)}]),
        f"a request takes at most {LIMIT} content parts in all{WHY}; got {LIMIT + 1}"),
    # with no LoRA served, any model name runs the model (with LoRA: test_..._lora_served)
    "any-model-without-lora": (_codex(model="no-such-adapter"),
        _chat("no-such-adapter")),
}


@pytest.fixture(scope="module")
def servers():
    """One mstar-server per GLM, for the whole module."""
    with contextlib.ExitStack() as stack:
        out = {}
        for model in ("glm52", "glm5_next"):
            stub = _GlmStub()
            port, _upload = stack.enter_context(_glm_stack(model, stub))
            out[model] = (port, stub)
        yield out


def _model(body):
    return body.get("model") if isinstance(body, dict) and body.get("model") in ("glm52", "glm5_next") else "glm52"


@pytest.mark.parametrize("case", sorted(REQUEST_CASES))
def test_a_response_request_is_translated_or_refused(case, servers, tmp_path):
    """A Responses request is refused in OpenAI's error shape or translated into
    the chat ``GlmChatAdapter`` submits."""
    pytest.importorskip("pydantic")
    body, want = REQUEST_CASES[case]
    port, stub = servers[_model(body)]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = [b"ok"], "stop", False, None
    answer, _, submitted = _rust_answer(port, stub, "/v1/responses", body)
    if answer[0] != 200:
        assert (answer[1]["error"]["type"], answer[1]["error"]["code"]) == ("invalid_request_error", 400)
    else:
        assert (answer[1]["object"], answer[1]["status"]) == ("response", "completed")
    _translated_alike(answer, submitted, want, _model(body), tmp_path)


def test_an_unknown_adapter_is_refused_with_lora_served():
    """With LoRA served, a model naming an adapter the deployment serves runs under
    it, and any other name is refused with a 400."""
    from mstar.api_server.rust_frontend import SERVED_MODELS_ENV, served_models_json
    from mstar.api_server.served_models import ServedModels

    served = ServedModels(base=["glm52"], digests={"sql": b"\x01" * 32}, lora=True)
    stub = _GlmStub()
    with _glm_stack("glm52", stub, **{SERVED_MODELS_ENV: served_models_json(served)}) as (port, _upload):
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/responses", _codex(model="sql"))
        assert (status, body["object"], body["model"]) == (200, "response", "sql")
        assert submitted["mk"]["lora_adapter"] == "sql"
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/responses", _codex(model="no-such-adapter"))
        assert (status, body, submitted) == (
            400,
            {"error": {
                "message": "unknown LoRA adapter 'no-such-adapter'; this deployment serves ['sql']",
                "type": "invalid_request_error",
                "code": 400,
            }},
            None,
        )


# name: (model, request fields, the model's reply, its finish reason, whether the frontend ends it)
REPLY_CASES = {
    "reasoning-and-text": ("glm52", {}, "Let me think.</think>\n\nHello, Paris.", "stop", False),
    "function-call": ("glm52", {"tools": [TOOL]}, "Need the weather.</think>" + CALL, "stop", False),
    "text-then-calls": ("glm5_next", {"tools": [TOOL]}, "Plan</think>Checking." + CALL + CALL, "stop", False),
    "incomplete-call": ("glm52", {"tools": [TOOL], "max_output_tokens": 10}, "x</think>" + CALL[:60], "length",
                        False),
    "eos-inside-arguments": ("glm52", {"tools": [TOOL]}, "x</think>" + CALL[:60], "stop", False),
    "single-call": ("glm52", {"tools": [TOOL], "parallel_tool_calls": False}, "go</think>" + CALL + CALL, "stop",
                    True),
    "incomplete-reasoning": ("glm5_next", {"max_output_tokens": 4}, "still reasoning", "length", False),
    "thinking-off": ("glm52", {"reasoning": {"effort": "none"}}, "Hello </think> there", "stop", False),
}


def _reasoning_item(text: str, status: str = "completed") -> dict:
    return {"type": "reasoning", "status": status, "summary": [], "content": [{"type": "reasoning_text", "text": text}]}


def _message_item(text: str, status: str = "completed") -> dict:
    return {"type": "message", "status": status, "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]}


def _call_item(name: str, arguments: str, status: str = "completed") -> dict:
    return {"type": "function_call", "status": status, "name": name, "arguments": arguments}


_WEATHER_ARGS = '{"city": "Paris", "days": 3, "zip": "75001"}'
# name: (response status, incomplete_details, output items without ids)
REPLY_EXPECTED = {
    "reasoning-and-text": (
        "completed", None, [_reasoning_item("Let me think."), _message_item("Hello, Paris.")],
    ),
    "function-call": (
        "completed", None, [_reasoning_item("Need the weather."), _call_item("get_weather", _WEATHER_ARGS)],
    ),
    "text-then-calls": (
        "completed", None,
        [_reasoning_item("Plan"), _message_item("Checking."),
         _call_item("get_weather", _WEATHER_ARGS), _call_item("get_weather", _WEATHER_ARGS)],
    ),
    "incomplete-call": (
        "incomplete", {"reason": "max_output_tokens"},
        [_reasoning_item("x"), _call_item("get_weather", '{"city": "Pari', "incomplete")],
    ),
    "eos-inside-arguments": (
        "incomplete", None,
        [_reasoning_item("x"), _call_item("get_weather", '{"city": "Pari', "incomplete")],
    ),
    "single-call": (
        "completed", None, [_reasoning_item("go"), _call_item("get_weather", _WEATHER_ARGS)],
    ),
    "incomplete-reasoning": (
        "incomplete", {"reason": "max_output_tokens"}, [_reasoning_item("still reasoning", "incomplete")],
    ),
    "thinking-off": (
        "completed", None, [_message_item("Hello </think> there")],
    ),
}


def _strip_item_ids(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in item.items() if k not in ("id", "call_id")} for item in items]


def _check_response_object(resp: dict, model: str, want_status: str, want_inc, want_items: list[dict]) -> None:
    assert (resp["object"], resp["model"], resp["status"]) == ("response", model, want_status)
    assert resp["incomplete_details"] == want_inc
    assert resp["error"] is None
    assert _strip_item_ids(resp["output"]) == want_items
    usage = resp["usage"]
    assert usage["input_tokens"] == 11 and usage["input_tokens_details"] == {"cached_tokens": 0}
    assert usage["output_tokens"] > 0 and usage["total_tokens"] == 11 + usage["output_tokens"]


@pytest.mark.parametrize("case", sorted(REPLY_CASES))
def test_a_response_reply(case, servers):
    """Every Responses reply produces the expected items, status, SSE lifecycle,
    and outcome, whole and streamed; in 3-byte chunks it must come to the same."""
    model, fields, reply, finish, ends_early = REPLY_CASES[case]
    want_status, want_inc, want_items = REPLY_EXPECTED[case]
    want_outcomes = ["success"] if ends_early else []
    body = _codex(model, **fields)
    port, stub = servers[model]
    whole = {}
    for size in (None, 3):
        for stream in (False, True):
            stub.reply, stub.finish, stub.ends_early, stub.fail_after = _pieces(reply, size), finish, ends_early, None
            answer, outcomes, _ = _rust_answer(port, stub, "/v1/responses", {**body, "stream": stream}, stream)
            assert outcomes == want_outcomes, (size, stream)
            status, payload = answer
            assert status == 200, (size, stream, payload)
            if not stream:
                _check_response_object(payload, model, want_status, want_inc, want_items)
            else:
                assert [name for name, _ in payload[:2]] == ["response.created", "response.in_progress"]
                assert all(data["response"]["status"] == "in_progress" for _, data in payload[:2])
                assert [data["sequence_number"] for _, data in payload] == list(range(len(payload)))
                want_terminal = "response.completed" if want_status == "completed" else "response.incomplete"
                assert payload[-1][0] == want_terminal
                _check_response_object(payload[-1][1]["response"], model, want_status, want_inc, want_items)
            if size is None:
                whole[stream] = (_folded(answer), outcomes)
            else:
                assert (_folded(answer), outcomes) == whole[stream], (size, stream)


@pytest.mark.parametrize("value", ['["\\ud800", "\\udc00x"]', "[1e400, -1E+999]"])
def test_a_call_a_json_library_cannot_send_back_goes_out_as_text_and_comes_back_as_written(value, servers):
    """A lone surrogate's escape and a number past a double in a call: the function_call item's arguments hold
    the value as text. A client that reads the arguments and writes them back with its JSON library, as httpx
    writes a body, can then send the item back, and the next turn submits the value as the model wrote it."""
    from mstar.model.multimodal import glm_messages

    port, stub = servers["glm52"]
    body = _codex(tools=[{"type": "function", "name": "nest",
                          "parameters": {"type": "object", "properties": {"v": {}}}}])
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = _pieces(
        f"x</think><tool_call>nest<arg_key>v</arg_key><arg_value>{value}</arg_value></tool_call>", None), "stop", \
        False, None
    (status, resp), _, _ = _rust_answer(port, stub, "/v1/responses", body)
    assert (status, resp["object"], resp["status"]) == (200, "response", "completed")
    [call] = [item for item in resp["output"] if item["type"] == "function_call"]
    assert call["name"] == "nest" and json.loads(call["arguments"]) == {"v": value}
    sent = json.dumps(json.loads(call["arguments"]), ensure_ascii=False, allow_nan=False)
    turn = {**body, "input": [*body["input"], {**call, "arguments": sent},
                              {"type": "function_call_output", "call_id": call["call_id"], "output": "done"}]}
    raw = json.dumps(turn, ensure_ascii=False, allow_nan=False).encode("utf-8")
    stub.reply = _pieces("x</think>Done.", None)
    (status, _), _, submitted = _rust_answer(port, stub, "/v1/responses", raw)
    assert status == 200 and submitted is not None
    [call_msg] = [m for m in submitted["mk"]["messages"] if m.get("tool_calls")]
    assert call_msg["tool_calls"][0]["function"]["arguments"] == sent
    [back] = [m for m in glm_messages(submitted["mk"]["messages"]) if m.get("tool_calls")]
    assert back["tool_calls"][0]["function"]["arguments"] == {"v": value}  # a string, which the template writes bare


def test_a_response_that_fails_is_failed(servers):
    """Whole: the error's status and OpenAI body. Streamed: ``response.failed``
    after what went out, the open item closed ``incomplete``."""
    body = _codex(tools=[TOOL])
    pieces = _pieces("plan</think>Checking " + CALL, 7)
    port, stub = servers["glm52"]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = pieces, "stop", False, 4
    answer, outcomes, _ = _rust_answer(port, stub, "/v1/responses", {**body, "stream": False}, False)
    assert (answer, outcomes) == (
        (500, {"error": {"message": "engine failed", "type": "server_error", "code": 500}}), [])
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = pieces, "stop", False, 4
    (status, events), outcomes, _ = _rust_answer(port, stub, "/v1/responses", {**body, "stream": True}, True)
    assert (status, outcomes) == (200, [])
    assert [name for name, _ in events[:2]] == ["response.created", "response.in_progress"]
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
    assert events[-1][0] == "response.failed"
    failed = events[-1][1]["response"]
    assert (failed["status"], failed["error"], failed["usage"]) == (
        "failed", {"code": "server_error", "message": "engine failed"}, None)
    assert _strip_item_ids(failed["output"]) == [
        _reasoning_item("plan", "completed"),
        _message_item("Checking", "incomplete"),
    ]


def test_a_body_that_is_not_json_is_a_400(servers):
    """Malformed JSON or non-JSON numbers like Infinity are refused with a 400."""
    port, stub = servers["glm52"]
    for raw in (b"{not json", b'{"temperature": Infinity}'):
        (status, body), _, _ = _rust_answer(port, stub, "/v1/responses", raw)
        assert (status, body["error"]["type"], body["error"]["code"]) == (400, "invalid_request_error", 400)
        assert body["error"]["message"].startswith("the request body is not JSON: ")


def test_integers_within_64_bits_come_back_whole_and_larger_are_refused(servers):
    """Integers past 64 bits (which serde would read as floats) and numbers past a
    double or 4300 digits are refused with a 400; 64-bit integers echo whole."""
    port, stub = servers["glm52"]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = [b"ok"], "stop", False, None
    for past in ("18446744073709551617", "-9223372036854775809"):
        raw = f'{{"model": "glm52", "input": "hi", "metadata": {{"n": {past}}}}}'.encode()
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/responses", raw)
        assert (status, body, submitted) == (
            400,
            {"error": {"message": f"the request body is not JSON: {past} is out of range",
                       "type": "invalid_request_error", "code": 400}},
            None,
        )
    # an integer past 4300 digits or a number past a double (the first in the text, even in a
    # dropped duplicate key), then the first integer past 64 bits in the body
    for metadata, refused in (
        ('{"n": 18446744073709551617, "m": 1e400}', "1e400"),
        ('{"m": 1e400, "m": 1}', "1e400"),
        ('{"n": 18446744073709551617, "m": ' + "9" * 4301 + "}", None),
        ('{"m": ' + "1" * 5000 + ".0e400}", "1" * 5000 + ".0e400"),
        ('{"n": 1, "m": [18446744073709551618], "n": 2}', "18446744073709551618"),
        ('{"n": 18446744073709551617, "n": 1}', "18446744073709551617"),
        ('{"a": ' + "9" * 310 + ', "a": 1}', "9" * 310),
        ('{"m": 1, "n": 18446744073709551617, "m": 18446744073709551618}', "18446744073709551617"),
    ):
        raw = f'{{"model": "glm52", "input": "hi", "metadata": {metadata}}}'.encode()
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/responses", raw)
        assert (status, body["error"]["type"], body["error"]["code"], submitted) == (
            400, "invalid_request_error", 400, None), metadata
        if refused is not None:
            assert body["error"]["message"] == f"the request body is not JSON: {refused} is out of range"
        else:
            assert "Exceeds the limit (4300 digits)" in body["error"]["message"]
    big, small = 12345678901234567891, -9223372036854775807
    tool = {**TOOL, "parameters": {"type": "object", "properties": {"n": {"type": "integer", "maximum": big}}}}
    body = _codex(tools=[tool], metadata={"n": small})
    (status, resp), _, _ = _rust_answer(port, stub, "/v1/responses", body)
    assert (status, resp["object"], resp["status"]) == (200, "response", "completed")
    assert resp["tools"][0]["parameters"]["properties"]["n"]["maximum"] == big
    assert resp["metadata"] == {"n": small}


def test_a_client_that_leaves_mid_response_aborts_it():
    from test_rust_release import _leave, _until

    stub = _GlmStub()
    stub.reply, stub.ends_early = [b"Plan</think>", b"Hello", b" there"], True
    with _glm_stack("glm52", stub) as (port, _upload):
        _leave(port, "/v1/responses", json.dumps(_codex(stream=True)).encode(), read=b"Hello")
        _until(lambda: stub.outcomes, what="the abort")
    assert list(stub.outcomes.values()) == ["abort"]
