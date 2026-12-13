"""Anthropic's ``/v1/messages`` and ``/v1/messages/count_tokens`` on mstar-server
(``rust/server/src/anthropic/``), for Claude Code on the GLMs.

Each request goes to mstar-server over the real bridge. A request is refused in
Anthropic's error envelope, or translated into the chat submitted by the live
``GlmChatAdapter``: the template's messages and tools in their order. A reply
comes back as an Anthropic message or its SSE stream with the expected content
blocks, ``stop_reason``, and outcome; cut into smaller chunks, the model's
bytes must come to the same reply. Skipped unless the ``mstar_rust`` extension
is installed and the server binary is built."""
import contextlib
import json

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY
from test_rust_glm_chat import (
    CALL,
    LIMIT,
    WEATHER,
    _CountingModel,
    _folded,
    _glm_stack,
    _GlmStub,
    _Limited,
    _pieces,
    _rust_answer,
    _translated_alike,
)

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, ChatLimits
from mstar.api_server.openai.token_counting import prompt_tokens

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

TOOL = {"name": "get_weather", "description": "Weather by city", "input_schema": WEATHER["function"]["parameters"]}
# a tool whose argument takes any JSON
ANY_TOOL = {"name": "nest", "input_schema": {"type": "object", "properties": {"v": {}}}}
KEY = "s3cret-key"
# why a request past a cap (the served prompt limit, LIMIT) is refused
WHY = f", as each takes a token of the model's {LIMIT}-token prompt"
# what an image or a document the model can't take reads as (reply.media_text)
IMAGE_REMOVED = "[image removed: this model can't view images]"
DOCUMENT_REMOVED = "[document removed: this model can't read documents]"


def _body(model="glm52", **fields):
    return {"model": model, "max_tokens": 256, "messages": [{"role": "user", "content": "weather in Paris?"}],
            **fields}


def _chat(model="glm52", **fields):
    """The chat ``_body(model)`` asks for, with ``fields``."""
    return {"model": model, "messages": [{"role": "user", "content": "weather in Paris?"}], "max_tokens": 256,
            "stream": False, **fields}


def _counted(chat):
    """The chat a ``count_tokens`` body asks for, which generates nothing."""
    return {k: v for k, v in chat.items() if k not in ("max_tokens", "stream")}


# TOOL, SEARCH and FETCH as chat tools: the client's keys in its order, which the template renders
CHAT_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather by city", "parameters": WEATHER["function"]["parameters"]}}


# Claude Code 2.1.309's tool search, as recorded: a deferred tool, the search's call, and its result
FETCH = {"name": "WebFetch", "description": "Fetches a URL.", "defer_loading": True,
         "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}
SEARCH = {"name": "ToolSearch", "description": "Fetches deferred tools' schemas.",
          "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
CHAT_SEARCH = {"type": "function", "function": {
    "name": "ToolSearch", "description": "Fetches deferred tools' schemas.", "parameters": SEARCH["input_schema"]}}
CHAT_FETCH = {"type": "function", "function": {
    "name": "WebFetch", "description": "Fetches a URL.", "defer_loading": True, "parameters": FETCH["input_schema"]}}
LOADED = [
    {"role": "user", "content": "read https://example.com"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "call_6a3f", "name": "ToolSearch",
                                       "input": {"query": "select:WebFetch", "max_results": 1}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_6a3f",
                                  "content": [{"type": "tool_reference", "tool_name": "WebFetch"}]}]},
]
CONVERSATION = [
    {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "Need it.", "signature": "sig"},
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"zip": "75001", "city": "Paris"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "no such city"}],
         "is_error": True},
        {"type": "text", "text": "and Rome?"}]},
]

def _sent_back(input_text: str) -> bytes:
    """A Messages body, as the client's bytes, sending back a call whose input is ``input_text``."""
    body = _body(messages=[{"role": "user", "content": "go"}, {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "nest", "input": "INPUT"}]}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}])
    return json.dumps(body).replace('"INPUT"', input_text).encode()


def _called(arguments: str) -> list:
    """The chat messages ``_sent_back`` asks for, its call's arguments ``arguments``."""
    return [{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "nest", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "ok"}]


DEEP_INPUT = ('{"id": 18446744073709551617, "n": -9223372036854775809, "d": ' + "[" * 300 + "]" * 300
              + ', "big": 123456789012345678901234567890}')
EXCEEDS = ("Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; "
           "use sys.set_int_max_str_digits() to increase the limit")

# name: (Messages body, the chat it asks for or its refusal)
REQUEST_CASES = {
    "conversation": (_body(
        system=[{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Use tools."}],
        messages=CONVERSATION, tools=[TOOL], tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        stop_sequences=["END"], temperature=0.2, top_k=20, metadata={"user_id": "u"},
        thinking={"type": "enabled", "budget_tokens": 2048}, max_tokens=4096),
        _chat(
            messages=[
                {"role": "system", "content": "You are terse.\nUse tools."},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "Checking.",
                    "reasoning_content": "Need it.",
                    "tool_calls": [
                        {
                            "id": "toolu_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"zip": "75001", "city": "Paris"}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "toolu_1", "content": "Error: no such city"},
                {"role": "user", "content": "and Rome?"},
            ],
            max_tokens=4096,
            temperature=0.2,
            top_k=20,
            tools=[CHAT_TOOL],
            tool_choice="auto",
            parallel_tool_calls=False,
            enable_thinking=True,
        )),
    "claude-code": (_body(
        "glm5_next",
        system=[{"type": "text", "text": "You are Claude Code."},
                {"type": "text", "text": "Be careful.", "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": [{"type": "text", "text": "fix the test"}]},
                  {"role": "system", "content": [{"type": "text", "text": "# Environment\ncwd: /repo",
                                                  "cache_control": {"type": "ephemeral"}}]},
                  {"role": "user", "content": "go on"}],
        tools=[TOOL], thinking={"type": "adaptive", "display": "updates"},
        context_management={"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        output_config={"effort": "high"}, metadata={"user_id": "{}"}, max_tokens=32000),
        _chat(
            "glm5_next",
            messages=[
                {"role": "system", "content": "You are Claude Code.\nBe careful."},
                {"role": "user", "content": "fix the test"},
                {"role": "system", "content": "# Environment\ncwd: /repo"},
                {"role": "user", "content": "go on"},
            ],
            max_tokens=32000,
            tools=[CHAT_TOOL],
            enable_thinking=True,
            clear_thinking=False,
            reasoning_effort="high",
        )),
    "tool-search": (_body("glm5_next", messages=LOADED, tools=[SEARCH, FETCH]),
        _chat(
            "glm5_next",
            messages=[
                {"role": "user", "content": "read https://example.com"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_6a3f",
                            "type": "function",
                            "function": {
                                "name": "ToolSearch",
                                "arguments": '{"query": "select:WebFetch", "max_results": 1}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_6a3f",
                    "content": [{"type": "tool_reference", "name": "WebFetch"}],
                },
            ],
            tools=[CHAT_SEARCH, CHAT_FETCH],
        )),
    "tool-result-mixing-references": (_body(messages=[
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": [
            {"type": "tool_reference", "tool_name": "WebFetch"}, {"type": "tool_reference", "tool_name": "Grep"},
            {"type": "text", "text": "and more"}, {"type": "text", "text": "and less"}]}]}],
        tools=[SEARCH, FETCH]),
        _chat(
            messages=[
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "ToolSearch", "arguments": "{}"},
                        },
                    ],
                },
                # a tool turn per run, so the template still expands the references
                {"role": "tool", "tool_call_id": "t1", "content": [
                    {"type": "tool_reference", "name": "WebFetch"}, {"type": "tool_reference", "name": "Grep"}]},
                {"role": "tool", "tool_call_id": "t1", "content": "Error: and more\nand less"},
            ],
            tools=[CHAT_SEARCH, CHAT_FETCH],
        )),
    "prefix-cache-off": (_body(prefix_cache=False),
        _chat(prefix_cache=False)),
    "effort-xhigh": (_body(output_config={"effort": "xhigh"}),
        _chat(reasoning_effort="max")),
    "effort-low-glm52": (_body(output_config={"effort": "low"}),
        _chat(reasoning_effort="high")),
    "effort-medium-glm53": (_body("glm5_next", output_config={"effort": "medium"}),
        _chat("glm5_next", reasoning_effort="high")),
    "effort-max-glm53": (_body("glm5_next", output_config={"effort": "max"}),
        _chat("glm5_next", reasoning_effort="max")),
    "tool-choice-any": (_body(tools=[TOOL], tool_choice={"type": "any"}),
        _chat(tools=[CHAT_TOOL], tool_choice="required")),
    "tool-choice-tool": (_body("glm5_next", tools=[TOOL], tool_choice={"type": "tool", "name": "get_weather"}),
        _chat("glm5_next", tools=[CHAT_TOOL], tool_choice={"type": "function", "function": {"name": "get_weather"}})),
    "tool-choice-none": (_body(tools=[TOOL], tool_choice={"type": "none"}),
        _chat(tools=[CHAT_TOOL], tool_choice="none")),
    "thinking-disabled": (_body(thinking={"type": "disabled"}),
        _chat(enable_thinking=False)),
    "string-system": (_body(system="Answer in French."),
        _chat(
            messages=[
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "weather in Paris?"},
            ],
        )),
    "empty-system": (_body(system=[]),
        _chat()),
    "stream-zero": (_body(stream=0),
        _chat()),
    "glm53-thinking-disabled": (_body("glm5_next", thinking={"type": "disabled"}),
        _chat("glm5_next", enable_thinking=False)),
    "not-an-object": ([_body()],
        "the request body must be a JSON object"),
    "unknown-field": (_body(service_tier="auto", container="x"),
        "unsupported field(s) ['container', 'service_tier']"),
    "no-max-tokens": ({"model": "glm52", "messages": [{"role": "user", "content": "hi"}]},
        "max_tokens is required, a positive integer; got None"),
    "max-tokens-zero": (_body(max_tokens=0),
        "max_tokens is required, a positive integer; got 0"),
    "max-tokens-bool": (_body(max_tokens=True),
        "max_tokens is required, a positive integer; got True"),
    "max-tokens-float": (_body(max_tokens=5.0),
        "max_tokens is required, a positive integer; got 5.0"),
    "empty-messages": (_body(messages=[]),
        "messages must be a non-empty list"),
    "role-tool": (_body(messages=[{"role": "tool", "content": "x"}]),
        "a message's role must be user, assistant or system, not 'tool'"),
    # an image or a document: a placeholder in an earlier turn or a tool result, a 400 in the last user message
    "image-in-the-last-message": (_body(messages=[{"role": "user", "content": [
        {"type": "text", "text": "what is this?"}, {"type": "image", "source": {}}]}]),
        "the last user message sends an image, and this model can't view images"),
    "document-in-the-last-message": (_body(messages=[
        {"role": "user", "content": [{"type": "document", "source": {}}]}]),
        "the last user message sends a document, and this model can't read documents"),
    "media-in-history": (_body(messages=[
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image", "source": {}},
                                     {"type": "document", "source": {}}]},
        {"role": "assistant", "content": "I can't see it."},
        {"role": "user", "content": "fine"}]),
        _chat(messages=[
            {"role": "user", "content": "what is this?\n" + IMAGE_REMOVED + "\n" + DOCUMENT_REMOVED},
            {"role": "assistant", "content": "I can't see it."},
            {"role": "user", "content": "fine"}])),
    # Claude Code's Read of a PNG, in the last message: the result is the tool's, not the user's question
    "image-in-a-tool-result": (_body(messages=[
        {"role": "user", "content": "look at chart.png"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "chart.png"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}]}]}]),
        _chat(messages=[
            {"role": "user", "content": "look at chart.png"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "chart.png\n" + IMAGE_REMOVED}])),
    "unknown-block": (_body(messages=[{"role": "user", "content": [{"type": "audio"}]}]),
        "a user message takes text, image, document and tool_result blocks; got 'audio'"),
    "document-in-system": (_body(system=[{"type": "document", "source": {}}]),
        "system takes text blocks only; got a 'document' block (the model reads text)"),
    "system-not-text": (_body(system=5),
        "system must be a string or a list of content blocks"),
    "block-without-type": (_body(system=["plain"]),
        "system takes text blocks only; got a 'str' block"),
    "redacted-thinking": (_body(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": [
        {"type": "redacted_thinking", "data": "x"}]}, {"role": "user", "content": "go"}]),
        "an assistant message takes text, thinking and tool_use blocks; got 'redacted_thinking'"),
    "prefill": (_body(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure,"}]),
        "a final assistant message (prefill) is not supported; end with a user turn"),
    "content-a-number": (_body(messages=[{"role": "user", "content": 5}]),
        "a message's content must be a string or a list of blocks; got 5"),
    "server-tool": (_body(tools=[{"type": "web_search_20250305", "name": "web_search"}]),
        "tools take client tools with an input_schema; 'web_search_20250305' is a server tool"),
    "tool-no-schema": (_body(tools=[{"name": "f"}]),
        "a tool needs a name and an input_schema object; got {'name': 'f'}"),
    "tools-not-a-list": (_body(tools={"name": "f"}),
        "tools must be a list"),
    "tool-choice-bad": (_body(tools=[TOOL], tool_choice={"type": "required"}),
        "tool_choice takes type auto, any, tool or none; got {'type': 'required'}"),
    "tool-choice-tool-no-name": (_body(tools=[TOOL], tool_choice={"type": "tool"}),
        "tool_choice of type tool needs a name"),
    "budget-low": (_body(thinking={"type": "enabled", "budget_tokens": 100}),
        "thinking.budget_tokens must be an integer of at least 1024; got 100"),
    "budget-over-max": (_body(thinking={"type": "enabled", "budget_tokens": 4096}, max_tokens=2048),
        "thinking.budget_tokens (4096) must be less than max_tokens (2048)"),
    "thinking-bad-type": (_body(thinking={"type": "on"}),
        "thinking takes type enabled, adaptive or disabled; got {'type': 'on'}"),
    "context-clear-tool-uses": (_body(context_management={"edits": [{"type": "clear_tool_uses_20250919"}]}),
        "context_management edit {'type': 'clear_tool_uses_20250919'} is not served; only clear_thinking "
        "with keep 'all' is"),
    "context-not-a-list": (_body(context_management={"edits": "all"}),
        "context_management takes a list of edits; got {'edits': 'all'}"),
    "context-extra-key": (_body(context_management={"edits": [], "x": 1}),
        "context_management takes a list of edits; got {'edits': [], 'x': 1}"),
    "output-format": (_body(output_config={"format": {"type": "json_schema"}}),
        "output_config.format (structured output) needs constrained decoding, which is not served"),
    "output-extra-key": (_body(output_config={"effort": "high", "verbosity": "low", "a": 1}),
        "output_config takes effort only; got ['a', 'effort', 'verbosity']"),
    "effort-bad": (_body(output_config={"effort": "extreme"}),
        "output_config.effort takes low, medium, high, xhigh or max; got 'extreme'"),
    "stops-not-a-list": (_body(stop_sequences="END"),
        "stop_sequences must be a list of non-empty strings; got 'END'"),
    "stops-empty-string": (_body(stop_sequences=["END", ""]),
        "stop_sequences must be a list of non-empty strings; got ['END', '']"),
    # the stop caps (check_stop_strings, reply::check_stops), named stop_sequences, on both
    "stops-5":(_body(stop_sequences=[f"s{i}" for i in range(5)]),
        "stop_sequences takes at most 4 strings, got 5"),
    "stop-too-long": (_body(stop_sequences=["x" * 257]),
        "a stop string takes at most 256 characters"),
    "prefix-cache-not-a-bool": (_body(prefix_cache="no"),
        "prefix_cache must be a boolean; got 'no'"),
    "tool-result-no-id": (_body(messages=[{"role": "user", "content": [{"type": "tool_result", "content": "x"}]}]),
        "a tool_result block needs its tool_use_id"),
    "tool-use-input-a-string": (_body(messages=[
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": "{}"}]},
        {"role": "user", "content": "go"}]),
        "a tool_use block's input must be an object; got '{}'"),
    "tool-reference-no-name": (_body(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "tool_reference"}]}]}]),
        "a tool_reference block needs its tool_name; got {'type': 'tool_reference'}"),
    "temperature-bool": (_body(temperature=True),
        "temperature must be a number, not a boolean; got True"),
    "top-k-bool": (_body(top_k=False),
        "top_k must be a number, not a boolean; got False"),
    "tool-strict": (_body(tools=[{**TOOL, "strict": True}]),
        "tool 'get_weather': strict schemas need constrained decoding; send strict: false"),
    "tool-strict-false": (_body(tools=[{**TOOL, "strict": False}]),
        _chat(tools=[CHAT_TOOL])),
    # the template renders a tool's keys in the order they come: the client's
    "tool-keys-in-the-clients-order": (_body(tools=[{"input_schema": TOOL["input_schema"], "name": "get_weather",
                                                     "description": "Weather by city"}]),
        _chat(tools=[{"type": "function", "function": {"parameters": TOOL["input_schema"], "name": "get_weather",
                                                       "description": "Weather by city"}}])),
    "thinking-display-bad": (_body(thinking={"type": "adaptive", "display": "full"}),
        "thinking.display takes summarized, omitted or updates; got 'full'"),
    "thinking-display-omitted": (_body(thinking={"type": "enabled", "budget_tokens": 1024, "display": "omitted"},
                                       max_tokens=2048),
        _chat(enable_thinking=True, max_tokens=2048)),
    # the caps, the served model's prompt limit, refused before the request is translated
    "messages-past-the-cap": (_body(messages=[{"role": "user", "content": "hi"}] * (LIMIT + 1)),
        f"messages takes at most {LIMIT} messages{WHY}; got {LIMIT + 1}"),
    "tools-past-the-cap": (_body(tools=[TOOL] * (LIMIT + 1)),
        f"tools takes at most {LIMIT} tools{WHY}; got {LIMIT + 1}"),
    "blocks-past-the-cap": (_body(system=[{"type": "text", "text": "x"}] * (LIMIT // 2), messages=[
        {"role": "user", "content": [{"type": "text", "text": "x"}] * (LIMIT // 2 + 1)}]),
        f"a request takes at most {LIMIT} content blocks in all{WHY}; got {LIMIT + 1}"),
    # with no LoRA served, any model name runs the model (with LoRA: test_..._lora_served)
    "any-model-without-lora": (_body(model="no-such-adapter"),
        _chat("no-such-adapter")),
    # a call sent back: its input as Python's json writes it back, the object the template renders, whatever
    # form the client's json gave it, past 64 bits and serde's 128 levels too (anthropic/body.rs)
    "tool-use-input-in-any-form": (_sent_back(
        '{"a":[1,2.50],"x":6.02e23,"y":1e5,"z":-0,"w":-0.0,"s":"\\u00e9\\n\\u0001\\/","k":1,"k":{"b":null},"e":{}}'),
        _chat(messages=_called(
            '{"a": [1, 2.5], "x": 6.02e+23, "y": 100000.0, "z": 0, "w": -0.0, "s": "é\\n\\u0001/", "k": {"b": null}, '
            '"e": {}}'))),
    "tool-use-input-past-64-bits-and-serdes-depth": (_sent_back(DEEP_INPUT), _chat(messages=_called(DEEP_INPUT))),
    # what no reply's input holds (the parser writes each as text): a lone surrogate's escape and a number past
    # a double reach the chat in the call's arguments as written, which it refuses as on its own route (a key
    # written twice is one key, its last value: the 1e400 it drops is never read)
    "tool-use-input-lone-surrogate": (_sent_back('{"s": "\\uD800 \\udc00", "\\ud800": [1E400], "\\uD800": -1e999}'),
        "tool call arguments are not JSON: " + repr('{"s": "\\ud800 \\udc00", "\\ud800": -1e999}')),
    "tool-use-input-past-a-double": (_sent_back('{"x": 1e400, "y": 1e400, "y": 2}'),
        "tool call arguments are not JSON: " + repr('{"x": 1e400, "y": 2}')),
    "tool-use-input-past-a-double-a-key-drops": (_sent_back('{"y": 1e400, "y": 2}'),
        _chat(messages=_called('{"y": 2}'))),
    "past-a-double-elsewhere": (json.dumps(_body(metadata={"user_id": "u"})).replace('"u"', "1e400").encode(),
        "the request body is not JSON: 1e400 is out of range"),
    "past-a-double-a-key-drops": (_sent_back('{"a": 1}').replace(
        b'"max_tokens"', b'"metadata": {"user_id": 1e400}, "metadata": {"user_id": "u"}, "max_tokens"'),
        _chat(messages=_called('{"a": 1}'))),
    # mstar-server reads a body apart down to each block, each level as a dict keeps it (the rest of a value read
    # whole: test_a_value_a_nested_key_drops_is_read_by_mstar_server_alone)
    "past-a-double-a-message-key-drops": (_sent_back('{"a": 1}').replace(
        b'"role": "assistant"', b'"role": [1e400], "role": "assistant"'), _chat(messages=_called('{"a": 1}'))),
    "an-integer-past-a-double-a-block-key-drops": (_sent_back('{"a": 1}').replace(
        b'"type": "tool_use"', b'"type": [-' + b"9" * 310 + b'], "type": "tool_use"'),
        _chat(messages=_called('{"a": 1}'))),
    # the first number refused in the body as a dict keeps it, of either kind
    "wide-before-past-a-double": (
        json.dumps(_body(metadata={"user_id": "u"})).replace('"u"', '18446744073709551617, "x": 1e400').encode(),
        "the request body is not JSON: 18446744073709551617 is out of range"),
    "wide-before-past-a-double-in-a-list-input": (_sent_back("[18446744073709551617, 1e400]"),
        "the request body is not JSON: 18446744073709551617 is out of range"),
    # but an integer past 4300 digits is refused as Python's json reads it, wherever it is
    "digits-in-an-input-before-past-a-double": (_sent_back('{"x": ' + "9" * 4301 + "}").replace(
        b'"max_tokens"', b'"metadata": {"user_id": 1e400}, "max_tokens"'), "the request body is not JSON: " + EXCEEDS),
    "digits-in-a-value-a-key-drops": (json.dumps(_body(temperature=0)).replace(
        '"temperature": 0', '"temperature": ' + "9" * 4301 + ', "temperature": 0').encode(),
        "the request body is not JSON: " + EXCEEDS),
    # past an input object, an integer past 64 bits is refused: mstar-server would read it as a float
    "integer-past-64-bits-elsewhere": (
        json.dumps(_body(metadata={"user_id": "u"})).replace('"u"', "18446744073709551617").encode(),
        "the request body is not JSON: 18446744073709551617 is out of range"),
    "input-not-an-object-past-64-bits": (_sent_back("[18446744073709551617]"),
        "the request body is not JSON: 18446744073709551617 is out of range"),
}


@pytest.fixture(scope="module")
def servers():
    """One mstar-server per GLM, for the whole module."""
    with contextlib.ExitStack() as stack:
        out = {}
        for model in ("glm52", "glm5_next"):
            stub = _GlmStub()
            stub.model = _CountingModel()
            port, _upload = stack.enter_context(_glm_stack(model, stub))
            out[model] = (port, stub)
        yield out


def _model(body):
    return body.get("model") if isinstance(body, dict) and body.get("model") in ("glm52", "glm5_next") else "glm52"


@pytest.mark.parametrize("case", sorted(REQUEST_CASES))
def test_a_message_request_is_translated_or_refused(case, servers, tmp_path):
    """A Messages request is refused in Anthropic's error shape or translated into
    the chat ``GlmChatAdapter`` submits."""
    pytest.importorskip("pydantic")
    body, want = REQUEST_CASES[case]
    port, stub = servers[_model(body)]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = [b"ok"], "stop", False, None
    answer, _, submitted = _rust_answer(port, stub, "/v1/messages", body)
    if answer[0] != 200:
        assert (answer[1]["type"], answer[1]["error"]["type"]) == ("error", "invalid_request_error")
    else:
        assert (answer[1]["type"], answer[1]["role"]) == ("message", "assistant")
    _translated_alike(answer, submitted, want, _model(body), tmp_path)


# a key written twice in a value mstar-server reads whole (metadata here): the value it drops is read too, so a number
# serde holds no double of or reads as a float in it is refused
DROPPED_CASES = {
    "past-a-double-a-nested-key-drops": (b'{"user_id": [1e400], "user_id": "u"}', "1e400"),
    "an-integer-past-a-double-a-nested-key-drops": (
        b'{"user_id": [-' + b"9" * 310 + b'], "user_id": "u"}', "-" + "9" * 310),
    "past-64-bits-a-nested-key-drops": (b'{"user_id": 18446744073709551617, "user_id": "u"}', "18446744073709551617"),
}


@pytest.mark.parametrize("case", sorted(DROPPED_CASES))
def test_a_value_a_nested_key_drops_is_refused(case, servers):
    """mstar-server refuses an out-of-range number even in a duplicate nested key it drops."""
    metadata, token = DROPPED_CASES[case]
    body = _sent_back('{"a": 1}').replace(b'"max_tokens"', b'"metadata": ' + metadata + b', "max_tokens"')
    port, stub = servers["glm52"]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = [b"ok"], "stop", False, None
    (status, answer), _, submitted = _rust_answer(port, stub, "/v1/messages", body)
    assert (status, answer, submitted) == (
        400,
        {"type": "error", "error": {"type": "invalid_request_error",
                                    "message": f"the request body is not JSON: {token} is out of range"}},
        None,
    )


def test_an_unknown_adapter_is_refused_with_lora_served():
    """With LoRA served, a model naming an adapter the deployment serves runs under
    it, and any other name is refused with Anthropic's 400."""
    from mstar.api_server.rust_frontend import SERVED_MODELS_ENV, served_models_json
    from mstar.api_server.served_models import ServedModels

    served = ServedModels(base=["glm52"], digests={"sql": b"\x01" * 32}, lora=True)
    stub = _GlmStub()
    with _glm_stack("glm52", stub, **{SERVED_MODELS_ENV: served_models_json(served)}) as (port, _upload):
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/messages", _body(model="sql"))
        assert (status, body["type"], body["model"]) == (200, "message", "sql")
        assert submitted["mk"]["lora_adapter"] == "sql"
        (status, body), _, submitted = _rust_answer(port, stub, "/v1/messages", _body(model="no-such-adapter"))
        assert (status, body, submitted) == (
            400,
            {"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "unknown LoRA adapter 'no-such-adapter'; this deployment serves ['sql']",
            }},
            None,
        )


# name: (count_tokens body, the chat it asks for or its refusal)
COUNT_CASES = {
    "conversation": ({k: v for k, v in REQUEST_CASES["conversation"][0].items()
                     if k not in ("max_tokens", "stop_sequences", "temperature", "top_k", "metadata")},
        _counted(_chat(
            messages=[
                {"role": "system", "content": "You are terse.\nUse tools."},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "Checking.",
                    "reasoning_content": "Need it.",
                    "tool_calls": [
                        {
                            "id": "toolu_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"zip": "75001", "city": "Paris"}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "toolu_1", "content": "Error: no such city"},
                {"role": "user", "content": "and Rome?"},
            ],
            tools=[CHAT_TOOL],
            tool_choice="auto",
            parallel_tool_calls=False,
            enable_thinking=True,
        ))),
    "tools-and-effort": ({"model": "glm5_next", "messages": [{"role": "user", "content": "hi"}], "tools": [TOOL],
                         "output_config": {"effort": "low"}},
        _counted(_chat(
            "glm5_next",
            messages=[{"role": "user", "content": "hi"}],
            tools=[CHAT_TOOL],
            reasoning_effort="low",
        ))),
    "max-tokens-is-unknown": (_body(),
        "unsupported field(s) ['max_tokens']"),
    "glm53-thinking-disabled": ({"model": "glm5_next", "messages": [{"role": "user", "content": "hi"}],
                                "thinking": {"type": "disabled"}},
        _counted(_chat("glm5_next", messages=[{"role": "user", "content": "hi"}], enable_thinking=False))),
    "not-an-object": ("hi",
        "the request body must be a JSON object"),
}

@pytest.mark.parametrize("case", sorted(COUNT_CASES))
def test_count_tokens_counts_the_prompt(case, servers, tmp_path):
    """Asks the model's ``count_prompt_tokens`` (here one that counts its
    arguments) for the prompt ``GlmChatAdapter`` renders, or refuses with
    Anthropic's 400 envelope."""
    pytest.importorskip("pydantic")
    from test_rust_openai_adapters import _python_request

    body, want = COUNT_CASES[case]
    model = _model(body)
    port, stub = servers[model]
    (status, answer), _, _ = _rust_answer(port, stub, "/v1/messages/count_tokens", body)
    if isinstance(want, dict):
        try:
            args = ADAPTER_REGISTRY[model].chat_to_request(_python_request(want), tmp_path,
                                                           ChatLimits.of(_CountingModel()))
        except ValueError as e:
            want = str(e)
        else:
            rendered = prompt_tokens(_CountingModel(), args.text, args.input_modalities, args.output_modalities,
                                     args.prompt_parts, args.model_kwargs)
            assert (status, answer) == (200, {"input_tokens": rendered})
            return
    assert (status, answer) == (400, {"type": "error", "error": {"type": "invalid_request_error", "message": want}})


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_count_tokens_counts_a_prompt_past_the_serving_limit(model):
    """The real GLM, in its reduced byte mode: a prompt generation would refuse
    is counted by ``count_tokens``."""
    from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
    from mstar.model.glm52.glm52_model import Glm52Model

    if model == "glm52":
        real = Glm52Model("", tokenizer_mode="byte", config_variant="full")
        limit = real.config.max_prompt_tokens
    else:
        real = Glm5NextModel(model_path_hf="", tokenizer_mode="byte")
        limit = real.config.context_limit
    text = "x" * (limit + 1)
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    stub = _GlmStub()
    stub.model = real
    with _glm_stack(model, stub, real) as (port, _upload):
        (status, answer), _, submitted = _rust_answer(port, stub, "/v1/messages/count_tokens", body)
    expected = prompt_tokens(real, text, ["text"], ["text"], None, {})
    assert (status, answer) == (200, {"input_tokens": expected})
    assert answer["input_tokens"] > limit and submitted is None


_ONE_PAST = ", as each takes a token of the model's 8-token prompt; got 9"


@pytest.mark.parametrize("path, over, message", [
    ("/v1/messages", _body(messages=[{"role": "user", "content": "hi"}] * 9),
     "messages takes at most 8 messages" + _ONE_PAST),
    ("/v1/messages", _body(tools=[TOOL] * 9), "tools takes at most 8 tools" + _ONE_PAST),
    ("/v1/messages/count_tokens", {"model": "glm52", "messages": [{"role": "user", "content": "hi"}] * 9},
     "messages takes at most 8 messages" + _ONE_PAST),
    ("/v1/responses", {"model": "glm52", "input": [{"role": "user", "content": "hi"}] * 9},
     "input takes at most 8 items" + _ONE_PAST),
])
def test_the_agent_routes_caps_are_the_loaded_models_prompt_limit(path, over, message):
    """The agent routes hold a request to the chat's caps, the loaded model's prompt limit: one past it is
    refused in the route's error envelope, naming it, before anything is counted or submitted, and one fewer
    is submitted."""
    loaded = _Limited(8)
    stub = _GlmStub()
    expected_err = (
        {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        if path.startswith("/v1/messages")
        else {"error": {"message": message, "type": "invalid_request_error", "code": 400}}
    )
    with _glm_stack("glm52", stub, loaded) as (port, _upload):
        (status, answer), _, submitted = _rust_answer(port, stub, path, over)
        assert (status, answer, submitted) == (400, expected_err, None)
        if path != "/v1/messages/count_tokens":
            at = {key: value[1:] if isinstance(value, list) and len(value) == 9 else value
                  for key, value in over.items()}
            (status, _), _, submitted = _rust_answer(port, stub, path, at)
            assert status == 200 and submitted is not None


def test_count_tokens_checks_the_lora_adapter():
    """With LoRA served, an adapter the deployment does not serve is refused with
    Anthropic's 400, and one it serves is counted."""
    from mstar.api_server.rust_frontend import SERVED_MODELS_ENV, served_models_json
    from mstar.api_server.served_models import ServedModels

    served = ServedModels(base=["glm52"], digests={"sql": b"\x01" * 32}, lora=True)
    stub = _GlmStub()
    stub.model = _CountingModel()
    with _glm_stack("glm52", stub, **{SERVED_MODELS_ENV: served_models_json(served)}) as (port, _upload):
        (status, answer), _, submitted = _rust_answer(
            port, stub, "/v1/messages/count_tokens", {"model": "sql", "messages": [{"role": "user", "content": "hi"}]})
        assert status == 200 and set(answer) == {"input_tokens"} and answer["input_tokens"] > 0 and submitted is None
        (status, answer), _, submitted = _rust_answer(
            port, stub, "/v1/messages/count_tokens",
            {"model": "no-such-adapter", "messages": [{"role": "user", "content": "hi"}]})
        assert (status, answer, submitted) == (
            400,
            {"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "unknown LoRA adapter 'no-such-adapter'; this deployment serves ['sql']",
            }},
            None,
        )


# name: (model, request fields, the model's reply, its finish reason, whether the frontend ends it)
REPLY_CASES = {
    "reasoning-and-text": ("glm52", {}, "Let me think.</think>\n\nHello, Paris.", "stop", False),
    "tool-use": ("glm52", {"tools": [TOOL]}, "Need the weather.</think>" + CALL, "stop", False),
    "two-tool-uses": ("glm5_next", {"tools": [TOOL]}, "Plan</think>" + CALL + CALL, "stop", False),
    "stop-sequence": ("glm52", {"stop_sequences": ["END"], "thinking": {"type": "disabled"}},
                      "plain answer END and the rest", "stop", True),
    "stop-not-in-thinking": ("glm5_next", {"stop_sequences": ["END"]}, "an END here</think>no stop", "stop",
                             False),
    "stop-after-a-tool-use": ("glm52", {"tools": [TOOL], "stop_sequences": ["END"]},
                              "x</think>" + CALL + "Done. END and more", "stop", True),
    "thinking-omitted": ("glm52", {"thinking": {"type": "adaptive", "display": "omitted"}},
                         "Let me think.</think>\n\nHello, Paris.", "stop", False),
    "cut-call": ("glm52", {"tools": [TOOL], "max_tokens": 10}, "x</think>" + CALL[:60], "length", False),
    "cut-between-arguments": ("glm52", {"tools": [TOOL]}, "x</think>" + CALL[:CALL.index("<arg_key>days")],
                              "length", False),
    "model-ends-inside-a-call": ("glm5_next", {"tools": [TOOL]}, "x</think>" + CALL[:60], "stop", False),
    "cut-after-a-whole-call": ("glm52", {"tools": [TOOL]}, "x</think>" + CALL + CALL[:60], "length", False),
    "model-ends-inside-a-call-after-a-whole-one": ("glm52", {"tools": [TOOL]}, "x</think>" + CALL + CALL[:60],
                                                   "stop", False),
    "single-call": ("glm52", {"tools": [TOOL], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
                    "go</think>" + CALL + CALL, "stop", True),
    # a named tool is the one call asked for: the frontend ends the request at its end
    "forced-tool": ("glm5_next", {"tools": [TOOL], "tool_choice": {"type": "tool", "name": "get_weather"}},
                    "<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>", "stop", True),
    "max-tokens": ("glm5_next", {"max_tokens": 4}, "still reasoning", "length", False),
    # a value goes out as the model wrote it: past serde's 128 levels, past 64 bits, in its own number form
    "value-past-serdes-depth": ("glm52", {"tools": [ANY_TOOL]}, "x</think><tool_call>nest<arg_key>v</arg_key>"
                                "<arg_value>" + "[" * 300 + "]" * 300 + "</arg_value></tool_call>", "stop", False),
    "numbers-as-written": ("glm52", {"tools": [ANY_TOOL]}, "x</think><tool_call>nest<arg_key>v</arg_key>"
                           "<arg_value>[1, 6.02e23, 1e5, 18446744073709551617, -0]</arg_value></tool_call>", "stop",
                           False),
}


_WEATHER_USE = {"type": "tool_use", "name": "get_weather", "input": {"city": "Paris", "days": 3, "zip": "75001"}}
_DEEP_LIST = json.loads("[" * 300 + "]" * 300)
# name: (expected blocks without tool_use ids, stop_reason, stop_sequence)
REPLY_EXPECTED = {
    "reasoning-and-text": (
        [{"type": "thinking", "thinking": "Let me think.", "signature": ""}, {"type": "text", "text": "Hello, Paris."}],
        "end_turn", None,
    ),
    "tool-use": (
        [{"type": "thinking", "thinking": "Need the weather.", "signature": ""}, _WEATHER_USE],
        "tool_use", None,
    ),
    "two-tool-uses": (
        [{"type": "thinking", "thinking": "Plan", "signature": ""}, _WEATHER_USE, _WEATHER_USE],
        "tool_use", None,
    ),
    "stop-sequence": ([{"type": "text", "text": "plain answer "}], "stop_sequence", "END"),
    "stop-not-in-thinking": (
        [{"type": "thinking", "thinking": "an END here", "signature": ""}, {"type": "text", "text": "no stop"}],
        "end_turn", None,
    ),
    "stop-after-a-tool-use": (
        [{"type": "thinking", "thinking": "x", "signature": ""}, _WEATHER_USE, {"type": "text", "text": "Done. "}],
        "stop_sequence", "END",
    ),
    "thinking-omitted": (
        [{"type": "thinking", "thinking": "", "signature": ""}, {"type": "text", "text": "Hello, Paris."}],
        "end_turn", None,
    ),
    "cut-call": ([{"type": "thinking", "thinking": "x", "signature": ""}], "max_tokens", None),
    "cut-between-arguments": ([{"type": "thinking", "thinking": "x", "signature": ""}], "max_tokens", None),
    "model-ends-inside-a-call": ([{"type": "thinking", "thinking": "x", "signature": ""}], "end_turn", None),
    "cut-after-a-whole-call": (
        [{"type": "thinking", "thinking": "x", "signature": ""}, _WEATHER_USE], "max_tokens", None,
    ),
    "model-ends-inside-a-call-after-a-whole-one": (
        [{"type": "thinking", "thinking": "x", "signature": ""}, _WEATHER_USE], "tool_use", None,
    ),
    "single-call": ([{"type": "thinking", "thinking": "go", "signature": ""}, _WEATHER_USE], "tool_use", None),
    "forced-tool": (
        [{"type": "tool_use", "name": "get_weather", "input": {"city": "Rome"}}], "tool_use", None,
    ),
    "max-tokens": ([{"type": "thinking", "thinking": "still reasoning", "signature": ""}], "max_tokens", None),
    "value-past-serdes-depth": (
        [{"type": "thinking", "thinking": "x", "signature": ""},
         {"type": "tool_use", "name": "nest", "input": {"v": _DEEP_LIST}}],
        "tool_use", None,
    ),
    "numbers-as-written": (
        [{"type": "thinking", "thinking": "x", "signature": ""},
         {"type": "tool_use", "name": "nest", "input": {"v": [1, 6.02e23, 1e5, 18446744073709551617, 0]}}],
        "tool_use", None,
    ),
}


def _block_summary(block: dict, streamed: bool) -> dict:
    if block["type"] == "tool_use":
        return {"type": "tool_use", "name": block["name"],
                "input": json.loads(block["partial_json"]) if streamed else block["input"]}
    return dict(block)


@pytest.mark.parametrize("case", sorted(REPLY_CASES))
def test_a_message_reply(case, servers):
    """Every Messages reply produces the expected Anthropic blocks, stop_reason,
    and outcome, whole and streamed; in 3-byte chunks it must come to the same."""
    model, fields, reply, finish, ends_early = REPLY_CASES[case]
    want_blocks, want_reason, want_seq = REPLY_EXPECTED[case]
    want_outcomes = ["success"] if ends_early else []
    body = _body(model, **fields)
    port, stub = servers[model]
    whole = {}
    for size in (None, 3):
        for stream in (False, True):
            stub.reply, stub.finish, stub.ends_early, stub.fail_after = _pieces(reply, size), finish, ends_early, None
            answer, outcomes, _ = _rust_answer(port, stub, "/v1/messages", {**body, "stream": stream}, stream)
            assert outcomes == want_outcomes, (size, stream)
            status, payload = answer
            assert status == 200, (size, stream, payload)
            if not stream:
                assert (payload["type"], payload["role"], payload["model"]) == ("message", "assistant", model)
                assert [_block_summary(b, False) for b in payload["content"]] == want_blocks
                assert (payload["stop_reason"], payload["stop_sequence"]) == (want_reason, want_seq)
                assert payload["usage"]["input_tokens"] == 11 and payload["usage"]["output_tokens"] > 0
            else:
                assert payload[0][0] == "message_start"
                assert payload[0][1]["message"]["model"] == model
                assert payload[0][1]["message"]["usage"] == {"input_tokens": 11, "output_tokens": 0}
                assert payload[-2][0] == "message_delta"
                assert payload[-2][1]["delta"] == {"stop_reason": want_reason, "stop_sequence": want_seq}
                assert payload[-2][1]["usage"]["output_tokens"] > 0
                assert payload[-1] == ["message_stop", {"type": "message_stop"}]
                _names, blocks, stop = _folded(answer)[1]
                assert [_block_summary(blocks[i], True) for i in sorted(blocks)] == want_blocks
                assert stop == {"stop_reason": want_reason, "stop_sequence": want_seq}
                if case == "thinking-omitted":
                    assert not any(
                        name == "content_block_delta" and data["delta"]["type"] == "thinking_delta"
                        for name, data in payload
                    )
                if case == "numbers-as-written":
                    assert blocks[1]["partial_json"] == '{"v": [1, 6.02e23, 1e5, 18446744073709551617, -0]}'
            if size is None:
                whole[stream] = (_folded(answer), outcomes)
            else:
                assert (_folded(answer), outcomes) == whole[stream], (size, stream)


# values of a call a client's JSON library cannot send back as JSON: Python's json cannot encode a lone surrogate,
# and writes a number past a double as Infinity
PAST_JSON = ('["\\ud800", "\\udc00x"]', "[1e400, -1E+999]")


@pytest.mark.parametrize("value", ["6.02e23", "123456789012345678901234567890", "-9223372036854775809",
                                   "[" * 300 + "]" * 300, *PAST_JSON])
def test_a_call_comes_back_through_the_chat(value, servers):
    """A call goes out as the model wrote it, a number past 64 bits and a value past serde's 128 levels too, and
    the client's next turn, which sends it back as it came, submits the prompt with the call's arguments intact.
    A lone surrogate's escape and a number past a double go out as text, which a client's JSON library can
    send back, as httpx sends a body: the next prompt then renders them as the model wrote them."""
    from mstar.model.multimodal import glm_messages

    port, stub = servers["glm52"]
    body = _body(tools=[ANY_TOOL])
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = _pieces(
        f"x</think><tool_call>nest<arg_key>v</arg_key><arg_value>{value}</arg_value></tool_call>", None), "stop", \
        False, None
    (status, message), _, _ = _rust_answer(port, stub, "/v1/messages", body)
    [call] = [block for block in message["content"] if block["type"] == "tool_use"]
    assert (status, call["input"]) == (200, {"v": value if value in PAST_JSON else json.loads(value)})
    turn = {**body, "messages": [*body["messages"], {"role": "assistant", "content": message["content"]}, {
        "role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "done"}]}]}
    if value in PAST_JSON:
        raw = json.dumps(turn, ensure_ascii=False, allow_nan=False).encode("utf-8")
    else:
        # the input as it came, which Python's json writes back otherwise (6.02e23 as 6.02e+23)
        raw = json.dumps(turn).replace(json.dumps(call["input"]), '{"v": ' + value + "}").encode()
    stub.reply = _pieces("x</think>Done.", None)
    (status, _), _, submitted = _rust_answer(port, stub, "/v1/messages", raw)
    assert status == 200 and submitted is not None
    [call_msg] = [m for m in submitted["mk"]["messages"] if m.get("tool_calls")]
    expected_args = json.dumps({"v": value if value in PAST_JSON else json.loads(value)}, ensure_ascii=False)
    assert call_msg["tool_calls"][0]["function"]["arguments"] == expected_args
    if value in PAST_JSON:
        [sent] = [m for m in glm_messages(submitted["mk"]["messages"]) if m.get("tool_calls")]
        # a string, which the template writes bare
        assert sent["tool_calls"][0]["function"]["arguments"] == {"v": value}


def _tool_uses(answer):
    """The tool_use blocks a Messages answer, whole or streamed, hands a client."""
    _status, body = answer
    if isinstance(body, dict):
        return [block for block in body["content"] if block["type"] == "tool_use"]
    return [data["content_block"] for name, data in body
            if name == "content_block_start" and data["content_block"]["type"] == "tool_use"]


def _stop_reason(answer):
    """A Messages answer's ``stop_reason``, whole or streamed."""
    _status, body = answer
    if isinstance(body, dict):
        return body["stop_reason"]
    return next(data["delta"]["stop_reason"] for name, data in body if name == "message_delta")


@pytest.mark.parametrize("reply, finish, whole_calls, reason", [
    ("x</think>" + CALL[:60], "length", 0, "max_tokens"),  # inside a value
    ("x</think>" + CALL[:CALL.index("<arg_key>days")], "length", 0, "max_tokens"),  # between two arguments
    ("x</think>" + CALL[:60], "stop", 0, "end_turn"),  # the model's own end
    ("x</think>" + CALL + CALL[:60], "length", 1, "max_tokens"),  # after a whole call
    ("x</think>" + CALL + CALL[:60], "stop", 1, "tool_use"),  # the model's own end, after a whole call
])
def test_a_call_the_reply_ended_inside_goes_out_in_neither_form(reply, finish, whole_calls, reason, servers):
    """A client would run what it has of a cut call (the SDK reads ``{}`` or the arguments so far): neither the
    message nor the stream holds one, in any chunking, while a whole call before it goes out (``Finish.cut_call``).
    A model that ended inside a call after a whole one stopped for that tool: Anthropic pairs a ``tool_use`` block
    with ``stop_reason: "tool_use"`` only."""
    body = _body(tools=[TOOL])
    port, stub = servers["glm52"]
    for size in (None, 3):
        for stream in (False, True):
            stub.reply, stub.finish, stub.ends_early, stub.fail_after = _pieces(reply, size), finish, False, None
            answer, _, _ = _rust_answer(port, stub, "/v1/messages", {**body, "stream": stream}, stream)
            assert answer[0] == 200 and len(_tool_uses(answer)) == whole_calls, (size, stream)
            assert _stop_reason(answer) == reason, (size, stream)


def test_a_reply_that_fails_is_an_anthropic_error(servers):
    """Whole: the error's status and Anthropic body. Streamed: an in-band
    ``error`` event after what went out, and no ``message_stop``."""
    body = _body(tools=[TOOL])
    pieces = _pieces("plan</think>Checking " + CALL, 7)
    err = {"type": "error", "error": {"type": "api_error", "message": "engine failed"}}
    port, stub = servers["glm52"]
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = pieces, "stop", False, 4
    answer, outcomes, _ = _rust_answer(port, stub, "/v1/messages", {**body, "stream": False}, False)
    assert (answer, outcomes) == ((500, err), [])
    stub.reply, stub.finish, stub.ends_early, stub.fail_after = pieces, "stop", False, 4
    answer, outcomes, _ = _rust_answer(port, stub, "/v1/messages", {**body, "stream": True}, True)
    assert (answer[0], outcomes) == (200, [])
    names, blocks, stop = _folded(answer)[1]
    assert names[0] == "message_start" and names[-1] == "error" and "message_stop" not in names
    assert blocks == {
        0: {"type": "thinking", "thinking": "plan", "signature": ""},
        1: {"type": "text", "text": "Checking"},
    }
    assert stop == err and answer[1][-1] == ["error", err]


# the routes the key guards, how a client sends it, and the status (as the Python middleware answered)
AUTH_CASES = {
    "x-api-key": ("/v1/messages", {"x-api-key": KEY}, 200),
    "x-api-key-spaced": ("/v1/messages", {"x-api-key": f"  {KEY} "}, 200),
    "bearer": ("/v1/messages", {"Authorization": f"Bearer {KEY}"}, 200),
    "wrong-bearer-right-x-api-key": ("/v1/messages", {"Authorization": "Bearer no", "x-api-key": KEY}, 200),
    "wrong-x-api-key": ("/v1/messages", {"x-api-key": "no"}, 401),
    "no-key": ("/v1/messages", {}, 401),
    "count-tokens-x-api-key": ("/v1/messages/count_tokens", {"x-api-key": KEY}, 200),
    "count-tokens-no-key": ("/v1/messages/count_tokens", {}, 401),
    "chat-x-api-key": ("/v1/chat/completions", {"x-api-key": KEY}, 401),
}


@pytest.mark.parametrize("case", sorted(AUTH_CASES))
def test_the_api_key_is_taken_as_x_api_key_on_anthropics_routes_only(case):
    """A refusal on an Anthropic route is in Anthropic's shape; elsewhere
    ``x-api-key`` is no key."""
    path, headers, want = AUTH_CASES[case]
    body = {"model": "glm52", "messages": [{"role": "user", "content": "hi"}]}
    if path == "/v1/messages":
        body["max_tokens"] = 8
    stub = _GlmStub()
    stub.model = _CountingModel()
    with _glm_stack("glm52", stub, MSTAR_API_KEY=KEY) as (port, _upload):
        (status, answer), _, submitted = _rust_answer(port, stub, path, body, headers=headers)
    assert status == want
    assert submitted is None or status == 200, "a refused request reaches the backend"
    if status == 401 and path.startswith("/v1/messages"):
        message = "missing or invalid API key; send 'x-api-key: <key>' or 'Authorization: Bearer <key>'"
        assert answer == {"type": "error", "error": {"type": "authentication_error", "message": message}}
    elif status == 401:
        assert answer["error"]["message"] == "missing or invalid API key; send 'Authorization: Bearer <key>'"


def _expected_413(path: str) -> dict:
    """The 413 body for a 1 MiB limit on ``path``, in its route's error envelope."""
    message = "request body is larger than the 1 MiB limit (MSTAR_MAX_BODY_MB)"
    if path.startswith("/v1/messages"):
        return {"type": "error", "error": {"type": "request_too_large", "message": message}}
    return {"error": {"message": message, "type": "invalid_request_error", "code": 413}}


def test_a_body_over_the_limit_is_an_anthropic_413():
    """The body limit answers Anthropic's routes in Anthropic's shape and comes
    before the model is asked whether it serves the route."""
    stub = _GlmStub()
    big = json.dumps(_body(system="x" * (2 << 20))).encode()
    with _glm_stack("glm52", stub, MSTAR_MAX_BODY_MB="1") as (port, _upload):
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            (status, body), _, submitted = _rust_answer(port, stub, path, big)
            assert (status, body, submitted) == (413, _expected_413(path), None)


AGENT_PATHS = ("/v1/messages", "/v1/messages/count_tokens", "/v1/responses")


def _send(port, method, path, data=None):
    """mstar-server's status, ``allow`` header and JSON body; ``data`` may be a
    generator, which goes chunked, with no Content-Length."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.headers.get("allow"), json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("allow"), json.loads(e.read() or b"null")


@pytest.mark.parametrize("model", ["glm52", "qwen3_5_0.8b"])
def test_a_chunked_body_over_the_limit_is_413_whatever_the_model_serves(model):
    """The body limit comes before the model is asked whether it serves the route,
    for a chunked body too, which only a read can measure."""
    from test_rust_frontend import _model_stack, _StubAPIServer

    def chunks():
        for _ in range(32):
            yield b"x" * (64 << 10)

    stack = (_glm_stack(model, _GlmStub(), MSTAR_MAX_BODY_MB="1") if model == "glm52"
             else _model_stack(model, _StubAPIServer(), env={"MSTAR_MAX_BODY_MB": "1"}))
    with stack as (port, _upload):
        for path in AGENT_PATHS:
            status, _allow, body = _send(port, "POST", path, chunks())
            assert (status, body) == (413, _expected_413(path)), path


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
def test_a_body_refused_after_expect_100_continue_gets_its_413_without_its_rest(chunked):
    """curl sends ``Expect: 100-continue`` with a body over 1 MiB or a chunked one, and stops sending when the
    answer comes early. One byte past the limit its 413 goes out: ``drain_refused_body`` does not wait for the
    rest of such a body, which the client here never sends."""
    import socket

    limit = 1 << 20
    length = "Transfer-Encoding: chunked" if chunked else f"Content-Length: {2 * limit}"
    sent = b"x" * (limit + 1)
    if chunked:
        sent = f"{len(sent):x}\r\n".encode() + sent
    with _glm_stack("glm52", _GlmStub(), MSTAR_MAX_BODY_MB="1") as (port, _upload):
        for path in AGENT_PATHS:
            # the timeout is half of what a drain would wait for the rest (DRAIN_REFUSED_BODY)
            with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
                conn.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{length}\r\n"
                             "Expect: 100-continue\r\n\r\n".encode())
                reply = conn.makefile("rb")
                assert (reply.readline(), reply.readline()) == (b"HTTP/1.1 100 Continue\r\n", b"\r\n"), path
                conn.sendall(sent)
                assert reply.readline() == b"HTTP/1.1 413 Payload Too Large\r\n", path


@pytest.mark.parametrize("root", ["", "/proj/job"], ids=["bare", "under-a-root-path"])
def test_a_method_the_route_does_not_take_is_its_405_in_the_protocols_shape(root):
    """Disallowed methods answer 405 with ``Allow: POST`` in each route's error
    envelope, behind an ingress that keeps ``MSTAR_ROOT_PATH``'s prefix too."""
    with _glm_stack("glm52", _GlmStub(), MSTAR_ROOT_PATH=root) as (port, _upload):
        for path in AGENT_PATHS:
            want_body = (
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Method Not Allowed"}}
                if path.startswith("/v1/messages")
                else {"error": {"message": "Method Not Allowed", "type": "invalid_request_error", "code": 405}}
            )
            for method in ("GET", "PUT", "DELETE", "PATCH"):
                assert _send(port, method, root + path) == (405, "POST", want_body), (method, path)


def test_a_saturated_server_refuses_in_the_protocols_shape():
    """mstar-server's admission cap: Messages keeps Anthropic's envelope and
    Responses M*'s; count_tokens runs outside the cap."""
    message = "server saturated: too many concurrent requests"
    stub = _GlmStub()
    stub.model = _CountingModel()
    with _glm_stack("glm52", stub, MSTAR_MAX_CONCURRENT_REQUESTS="0") as (port, _upload):
        status, _, body = _send(port, "POST", "/v1/messages", json.dumps(_body()).encode())
        assert (status, body) == (503, {"type": "error", "error": {"type": "overloaded_error", "message": message}})
        status, _, body = _send(port, "POST", "/v1/responses", json.dumps({"model": "glm52", "input": "hi"}).encode())
        assert (status, body) == (503, {"error": {"message": message, "type": "server_error", "code": 503}})
        status, _, body = _send(port, "POST", "/v1/messages/count_tokens",
                                json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
        assert status == 200 and set(body) == {"input_tokens"}


def test_a_body_that_is_not_json_is_an_anthropic_400(servers):
    """The decoder's own words differ (serde's and Python's json share none)."""
    port, stub = servers["glm52"]
    for raw in (b"{not json", b'{"max_tokens": NaN}', b'{"x": 1e400}'):
        (status, body), _, _ = _rust_answer(port, stub, "/v1/messages", raw)
        assert (status, body["type"], body["error"]["type"]) == (400, "error", "invalid_request_error")
        assert body["error"]["message"].startswith("the request body is not JSON: ")


def test_a_model_without_messages_gets_anthropics_404():
    from test_rust_frontend import _model_stack, _StubAPIServer

    with _model_stack("qwen3_5_0.8b", _StubAPIServer()) as (port, _upload):
        (status, body), _, _ = _rust_answer(port, _GlmStub(), "/v1/messages", _body())
    assert (status, body) == (404, {"type": "error", "error": {
        "type": "not_found_error", "message": "Model 'qwen3_5_0.8b' does not support this endpoint"}})


def test_a_client_that_leaves_mid_message_aborts_it():
    from test_rust_release import _leave, _until

    stub = _GlmStub()
    stub.reply, stub.ends_early = [b"Plan</think>", b"Hello", b" there"], True
    with _glm_stack("glm52", stub) as (port, _upload):
        _leave(port, "/v1/messages", json.dumps(_body(stream=True)).encode(), read=b"Hello")
        _until(lambda: stub.outcomes, what="the abort")
    assert list(stub.outcomes.values()) == ["abort"]
