"""GLM chat: messages and tools reach the chat template, and the reply comes
back split into reasoning, content and tool calls, streamed or whole."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pydantic")

from mstar.api_server.openai import adapters, glm_chat, serving_chat  # noqa: E402
from mstar.api_server.openai.protocol import ChatCompletionRequest  # noqa: E402
from mstar.api_server.openai.reply import Finish, OutputParser, Usage  # noqa: E402

WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}},
}}}
TOOLS = glm_chat.tool_parameters([WEATHER])
CALL = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value><arg_key>zip</arg_key>"
        "<arg_value>75001</arg_value></tool_call>")


def _parser(thinking=True, tools=TOOLS):
    return glm_chat.GlmReplyParser(thinking=thinking, tools=tools)


def _message(parser, text) -> dict:
    """A whole reply's chat ``message``, as the chat handler builds it from the parser's deltas."""
    events = [*parser.feed(text), *parser.finish(), Finish(parser.finish_reason, Usage())]
    return serving_chat._text_response("glm52", "chatcmpl-0", events)["choices"][0]["message"]


def _calls(deltas):
    """The calls the deltas stream, put together: index, id, name and arguments."""
    calls = {}
    for d in deltas:
        for c in d.get("tool_calls", []):
            if "id" in c:
                calls[c["index"]] = {"index": c["index"], "id": c["id"], "function": dict(c["function"])}
            else:
                calls[c["index"]]["function"]["arguments"] += c["function"]["arguments"]
    return list(calls.values())


def _streamed(text, pieces, **kw):
    """The deltas of ``text`` fed in ``pieces``-character chunks, merged back."""
    p = _parser(**kw)
    deltas = []
    for i in range(0, len(text), pieces):
        deltas += p.feed(text[i:i + pieces])
    deltas += p.finish()
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    return reasoning, content, _calls(deltas), p.finish_reason


def test_tool_call_types_arguments_by_schema():
    p = _parser()
    msg = _message(p, "I need the weather.</think>\n" + CALL)
    assert msg["content"] is None and msg["reasoning_content"] == "I need the weather."
    (call,) = msg["tool_calls"]
    assert call["type"] == "function" and call["id"].startswith("call_") and "index" not in call
    assert call["function"]["name"] == "get_weather"
    # the string-typed zip stays a string though it parses as a number
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris", "days": 3, "zip": "75001"}
    assert p.finish_reason == "tool_calls"


@pytest.mark.parametrize("text", [
    "Thinking it over.</think>\n\nHere: " + CALL + "\n" + CALL,
    "Plan</think>The answer is <b>bold</b> and a < b.",
    "No close tag, the reply was cut off mid reasoning <thi",
    "Call straight from reasoning " + CALL,
    "x</think>" + CALL[:40],
])
def test_streaming_in_any_chunks_matches_the_whole_reply(text):
    whole = _streamed(text, len(text))
    for pieces in (1, 2, 3, 7):
        got = _streamed(text, pieces)
        assert got[:2] == whole[:2] and got[3] == whole[3]
        assert [c["function"] for c in got[2]] == [c["function"] for c in whole[2]]


def _whole_call_arguments(body, tools):
    """The call's arguments read whole with a regex: the oracle for the streamed pieces."""
    import re

    props = tools[body.partition("<arg_key>")[0].strip()]
    pairs = re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", body, re.DOTALL)
    values = [f"{json.dumps(k.strip(), ensure_ascii=False)}: {glm_chat._arg_json(v, props.get(k.strip()))}"
              for k, v in pairs]
    return "{" + ", ".join(values) + "}"


EDIT = glm_chat.tool_parameters([{"type": "function", "function": {"name": "edit", "parameters": {
    "type": "object", "properties": {
        "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": ["string", "null"]},
        "line": {"type": "integer"}, "opts": {"type": "object"}, "tags": {"type": "array"}, "any": {}}}}}])


@pytest.mark.parametrize("body", [
    "edit<arg_key>path</arg_key><arg_value>src/a.py</arg_value>",
    'edit<arg_key>old</arg_key><arg_value>if a < b and "q" in s:\n\treturn \\x</arg_value>'
    "<arg_key>new</arg_key><arg_value>é√ 😀 </arg_valu </arg_value>",
    'edit<arg_key>line</arg_key><arg_value>3.0</arg_value><arg_key>opts</arg_key><arg_value>{"a": [1, "<"]}'
    '</arg_value><arg_key>tags</arg_key><arg_value>["x"]</arg_value><arg_key>any</arg_key><arg_value>nope'
    "</arg_value>",
    "edit\n<arg_key> path </arg_key>\n<arg_value>a</arg_value>\n<arg_key>line</arg_key> <arg_value>7</arg_value>\n",
    "edit",
    "edit<arg_key>unknown</arg_key><arg_value>NaN</arg_value><arg_key>old</arg_key><arg_value></arg_value>",
])
def test_streamed_arguments_add_up_to_the_whole_calls_json_in_any_chunking(body):
    text = "plan</think>Sure. <tool_call>" + body + "</tool_call>"
    want = _whole_call_arguments(body, EDIT)
    for pieces in (1, 2, 3, 5, 7, 11, len(text)):
        p, deltas = _parser(tools=EDIT), []
        for i in range(0, len(text), pieces):
            deltas += p.feed(text[i:i + pieces])
        deltas += p.finish()
        (call,) = _calls(deltas)
        assert call["function"] == {"name": "edit", "arguments": want}
        assert "".join(d.get("content", "") for d in deltas) == "Sure."


def test_a_call_streams_as_it_is_written():
    p = _parser(tools=EDIT)
    # the id and name go out before the arguments are read
    first = p.feed("x</think><tool_call>edit<arg_key>pa")
    assert first[-1]["tool_calls"][0]["function"] == {"name": "edit", "arguments": ""}
    assert p.feed("th</arg_key><arg_value>src/") == [{"tool_calls": [{"index": 0, "function": {
        "arguments": '{"path": "src/'}}]}]
    # a string value goes out as it comes, all but what may start an end tag
    assert p.feed("a <") == [{"tool_calls": [{"index": 0, "function": {"arguments": "a "}}]}]
    assert p.feed("b> </arg_v") == [{"tool_calls": [{"index": 0, "function": {"arguments": "<b> "}}]}]
    assert p.feed("alue></tool_call>") == [{"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}]


def test_the_glm_parser_is_the_output_parser_the_reply_reads():
    """`reply.OutputParser` names every member `reply_events` reads, and GLM's adapter returns one."""
    parser = adapters.get_adapter("glm52").make_output_parser(_chat(tools=[WEATHER]))
    assert isinstance(parser, OutputParser)
    assert not isinstance(object(), OutputParser)


def test_a_single_call_parser_is_done_at_the_end_of_its_call():
    p = glm_chat.GlmReplyParser(thinking=True, tools=TOOLS, single_call=True)
    deltas = p.feed("Plan</think>" + CALL[:-3])
    assert not p.done
    deltas += p.feed(CALL[-3:] + "\nMore text" + CALL)
    assert p.done and p.feed("x") == [] and p.finish() == []
    assert [c["function"]["name"] for c in _calls(deltas)] == ["get_weather"] and p.finish_reason == "tool_calls"
    assert not any("content" in d for d in deltas)


def test_two_calls_take_indices_and_drop_the_space_between():
    reasoning, content, calls, finish = _streamed("Plan</think>\n" + CALL + "\n" + CALL + "\n", 5)
    assert [c["index"] for c in calls] == [0, 1] and content == "" and finish == "tool_calls"


def test_a_call_ends_the_reasoning_without_a_close_tag():
    reasoning, content, calls, _ = _streamed("Look it up " + CALL, 4)
    assert reasoning == "Look it up " and content == "" and len(calls) == 1


def test_a_call_to_an_unoffered_function_stays_text():
    text = "ok</think><tool_call>rm_rf<arg_key>path</arg_key><arg_value>/</arg_value></tool_call>"
    _, content, calls, finish = _streamed(text, 3)
    assert calls == [] and content.startswith("<tool_call>rm_rf") and finish == "stop"


@pytest.mark.parametrize("pieces", [1, 3, 200])
def test_an_unoffered_call_in_the_reasoning_stays_reasoning(pieces):
    """It is text where it was written: the reasoning goes on after it, and the answer starts at ``</think>``."""
    unoffered = "<tool_call>rm_rf<arg_key>path</arg_key><arg_value>/</arg_value></tool_call>"
    reasoning, content, calls, finish = _streamed(f"think {unoffered} more</think>Done", pieces)
    assert (reasoning, content, calls, finish) == (f"think {unoffered} more", "Done", [], "stop")
    # cut off before its name ends, too
    assert _streamed("think <tool_call>get_wea", pieces) == ("think <tool_call>get_wea", "", [], "stop")


def test_without_tools_a_call_tag_is_text():
    _, content, calls, _ = _streamed("ok</think>" + CALL, 3, tools=None)
    assert calls == [] and content == CALL


def test_a_call_cut_off_before_its_name_ends_is_text():
    _, content, calls, finish = _streamed("ok</think>" + CALL[:20], 6)
    assert calls == [] and content == CALL[:20] and finish == "stop"


@pytest.mark.parametrize("cut, arguments", [
    (len("<tool_call>get_weather<arg_key>"), ""),
    (len("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Par"), '{"city": "Par'),
    (len("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key>"
         "<arg_value>3"), '{"city": "Paris", "days": '),
])
def test_a_call_cut_off_after_its_name_stays_a_call_as_far_as_it_got(cut, arguments):
    for pieces in (1, 4, cut):
        _, content, calls, finish = _streamed("ok</think>" + CALL[:cut], pieces)
        assert content == "" and [c["function"] for c in calls] == [{"name": "get_weather", "arguments": arguments}]
        # not tool_calls: the arguments are not whole
        assert finish == "stop"


@pytest.mark.parametrize("thinking, text, message", [
    (True, "Two plus two.</think>\n\nIt is 4.", {"content": "It is 4.", "reasoning_content": "Two plus two."}),
    (False, "Hello </think> there", {"content": "Hello </think> there"}),
    # a stray <think> in the reasoning and </think> in the answer drop
    (True, "<think>hmm</think>A</think>B", {"content": "AB", "reasoning_content": "hmm"}),
    (True, "r</think>A<think>more</think>B", {"content": "AB", "reasoning_content": "rmore"}),
    (True, "ok</think>Let me check. <tool_call>", {"content": "Let me check. <tool_call>", "reasoning_content": "ok"}),
], ids=["reasoning", "thinking-off", "stray-tags", "think-reopens", "cut-at-call-tag"])
def test_a_whole_reply_splits_into_reasoning_and_content(thinking, text, message):
    assert _message(_parser(thinking=thinking), text) == {"role": "assistant", **message}


@pytest.mark.parametrize("schema, raw, want", [
    # the schema allows only a string: the text is one, though it reads as JSON
    ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "94110", "94110"),
    ({"type": ["string", "null"]}, "true", "true"),
    ({"enum": ["1", "2"]}, "1", "1"),
    ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "5", 5),
    ({"type": "number"}, "3", 3),
    # JSON off its schema is still the model's value, its type as written
    ({"type": "integer"}, "3.5", 3.5),
    ({"type": "integer"}, "3.0", 3.0),
    ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "2e1", 20.0),
    ({"type": "integer"}, "[1, 2]", [1, 2]),
    # not JSON a client can send back: a string, which the template writes back bare
    ({"type": "number"}, "NaN", "NaN"),
    ({}, "Infinity", "Infinity"),
    ({"type": "number"}, "1e400", "1e400"),
    ({}, '"\\ud800"', '"\\ud800"'),
    # a JSON string: the template writes a string bare, so its quotes are the model's
    ({}, '"quoted"', '"quoted"'),
    ({"type": "integer"}, '"5"', '"5"'),
    ({"type": "array"}, '["a", 1]', ["a", 1]),
    ({"anyOf": {"type": "string"}}, "3", 3),  # a malformed schema admits anything
    ({"enum": 5}, "3", 3),
])
def test_an_argument_is_its_json_unless_its_text_is_a_string(schema, raw, want):
    tools = glm_chat.tool_parameters([{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object", "properties": {"a": schema}}}}])
    call = f"<tool_call>f<arg_key>a</arg_key><arg_value>{raw}</arg_value></tool_call>"
    msg = _message(_parser(tools=tools), "x</think>" + call)
    args = json.loads(msg["tool_calls"][0]["function"]["arguments"])  # strict JSON
    assert args == {"a": want} and type(args["a"]) is type(want)


DEEP = "[" * 20000 + "]" * 20000

# glm_reply.rs's a_value_goes_into_the_arguments_as_the_model_wrote_it has the same cases
WRITTEN = [
    ({}, "18446744073709551617", "18446744073709551617"),
    ({}, "-9223372036854775809", "-9223372036854775809"),
    ({}, "123456789012345678901234567890", "123456789012345678901234567890"),
    ({"type": "number"}, "6.02e23", "6.02e23"),
    ({"type": "integer"}, " 12345678901234567891 ", "12345678901234567891"),
    ({}, "[1,2.50]", "[1,2.50]"),
    ({"type": "number"}, "1e5", "1e5"),
    ({"type": "integer"}, "1e20", "1e20"),
    ({"type": "integer"}, "-0.0", "-0.0"),
    ({"type": "integer"}, "7.5e-1", "7.5e-1"),
    ({"type": "object"}, '{"k":"\\u00e9"}', '{"k":"\\u00e9"}'),
    ({}, '{"ids": [1, 123456789012345678901234567890]}', '{"ids": [1, 123456789012345678901234567890]}'),
    ({}, '["\\ud83d\\ude00", "中文"]', '["\\ud83d\\ude00", "中文"]'),
    ({}, DEEP, DEEP),
    ({}, '["\\ud800"]', '"[\\"\\\\ud800\\"]"'),
    ({}, "[1e400]", '"[1e400]"'),
    ({}, '{"\\udc00": [-1e999]}', '"{\\"\\\\udc00\\": [-1e999]}"'),
]


@pytest.mark.parametrize("schema, raw, want", WRITTEN, ids=range(len(WRITTEN)))
def test_a_value_goes_into_the_arguments_as_the_model_wrote_it(schema, raw, want):
    """Every digit and level of it: a number past 64 bits stays the number, at any depth, with no cap of our
    own. Only what a client's JSON library can't send back is a string: a lone surrogate's escape, and a number
    past a double."""
    tools = glm_chat.tool_parameters([{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object", "properties": {"a": schema}}}}])
    call = f"<tool_call>f<arg_key>a</arg_key><arg_value>{raw}</arg_value></tool_call>"
    assert _message(_parser(tools=tools), "x</think>" + call)["tool_calls"][0]["function"]["arguments"] == \
        f'{{"a": {want}}}'


def test_a_partial_tag_is_held_until_it_resolves():
    p = _parser()
    assert p.feed("Plan</thi") == [{"reasoning_content": "Plan"}]
    assert p.feed("nk>Done <tool") == [{"content": "Done"}]
    assert p.feed("box> here") == [{"content": " <toolbox> here"}]
    assert p.finish() == []


def test_messages_reach_the_template_in_its_shape():
    msgs = glm_chat.template_messages([
        {"role": "developer", "content": "French."},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    # the client's text, which the renderer reads (multimodal.glm_messages)
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
    assert "content" not in msgs[2]  # GLM-5.2's template prints a null as "None"
    with pytest.raises(ValueError, match="not JSON"):
        glm_chat.template_messages([{"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": "{oops"}}]}])
    with pytest.raises(ValueError, match="function name"):
        glm_chat.template_messages([{"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}])


@pytest.mark.parametrize("arguments", [
    '{"x": NaN}', '{"x": -Infinity}', '{"x": [1e400]}', '{"x": "\\ud800"}', '{"\\udc00": 1}', '{"x": "\ud800"}',
    '{"x": 1,}'])
def test_arguments_json_does_not_have_are_refused(arguments):
    """What `json_text` reads as no JSON a call's arguments hold, the same on both (glm.rs); the parser never
    writes it, as it writes such a value as a string."""
    with pytest.raises(ValueError, match="not JSON"):
        glm_chat.template_messages([{"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": arguments}}]}])


def test_json_text_reads_what_pythons_json_reads_as_text_and_finite_numbers():
    """Python's json is the oracle, short of its recursion: random texts from JSON's pieces read as JSON by
    ``json_text`` exactly when json.loads reads them to finite numbers and text (glm_reply.rs fuzzes its
    ``json_text`` against serde, and the reference's ``json_texts`` hold both to the same verdicts)."""
    import math
    import random

    def portable(v):
        if isinstance(v, float):
            return math.isfinite(v)
        if isinstance(v, str):
            return not re.search("[\ud800-\udfff]", v)
        if isinstance(v, list):
            return all(map(portable, v))
        return not isinstance(v, dict) or all(map(portable, [*v, *v.values()]))

    frags = ["{", "}", "[", "]", ",", ":", " ", '"', '"a"', "1", "-", "0", ".", "e", "+", "5", "true", "null", "fals",
             "\\", "u", "d800", "dc00", "\\ud83d", "\\ude00", "\\n", "\n", "x", "é", "1e400", "NaN", '""']
    rng, read = random.Random(1207), 0
    for _ in range(20000):
        text = "".join(rng.choice(frags) for _ in range(rng.randint(0, 12)))
        try:
            want = text.strip(" \t\n\r") if portable(json.loads(text, parse_constant=float)) else None
        except ValueError:
            want = None
        assert glm_chat.json_text(text) == want, text
        read += want is not None
    assert read > 300
    deep = "[" * 100000 + "]" * 100000
    assert glm_chat.json_text(deep) == deep and glm_chat.json_text(deep + "]") is None


@pytest.mark.parametrize("arguments", ['[1]', '"{}"', "3"])
def test_arguments_not_an_object_are_refused(arguments):
    with pytest.raises(ValueError, match="must be a JSON object, got " + re.escape(repr(arguments))):
        glm_chat.template_messages([{"role": "assistant", "tool_calls": [
            {"function": {"name": "f", "arguments": arguments}}]}])


@pytest.mark.parametrize("body", [
    {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
        {"function": {"name": "f", "arguments": {"id": -9223372036854775809}}}]}]},
    {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer", "maximum": 20000000000000000000}}}}}]},
])
def test_an_integer_past_64_bits_the_template_reads_as_a_value_is_refused(body, tmp_path):
    """In the tools, or arguments a client sends as an object: mstar-server reads one as a float, so the
    template would render it otherwise there (glm.rs reads the body's literals, protocol::chat_wide_integer)."""
    with pytest.raises(ValueError, match="integers in messages and tools must be within 64 bits"):
        adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS)
    # the largest that is not passes as it is
    body = {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
        {"function": {"name": "f", "arguments": {"id": 18446744073709551615}}}]}]}
    mk = adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS).model_kwargs
    assert mk["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"id": 18446744073709551615}


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("where", ["tools", "arguments", "switch", "nested switch"])
def test_nan_or_infinity_the_template_reads_as_a_value_is_refused(number, where, tmp_path):
    """Python's json reads NaN, Infinity and 1e400, mstar-server refuses the body as no JSON: both refuse."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "n": {"type": "number", "maximum": number if where == "tools" else 1}}}}}]
    messages = [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
        {"function": {"name": "f", "arguments": {"n": number if where == "arguments" else 1}}}]}]
    switches = {"clear_thinking": number} if where == "switch" else \
        {"chat_template_kwargs": {"clear_thinking": number}} if where == "nested switch" else {}
    with pytest.raises(ValueError, match="is not a JSON number"):
        adapters.get_adapter("glm52").chat_to_request(
            _chat(tools=tools, messages=messages, **switches), tmp_path, LIMITS)


def test_a_float_is_a_float_however_large(tmp_path):
    """A float reads as the same double on both frontends, so none is refused: a schema's 1e30 or 2e19."""
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "n": {"type": "number", "maximum": 1e30, "minimum": -2e19}}}}}]
    mk = adapters.get_adapter("glm52").chat_to_request(_chat(tools=tools), tmp_path, LIMITS).model_kwargs
    assert mk["tools"] == tools


def test_arguments_as_text_reach_the_template_as_written(tmp_path):
    """Arguments as text, as every reply gives them, reach the renderer as that text (both frontends), which
    gives the template each value as the model wrote it: a call the chat returned comes back without a 400,
    every digit as written."""
    from mstar.model.multimodal import glm_messages

    arguments = ' {"id": 18446744073709551617, "n": -9223372036854775809, "x": 6.02e23, "s": "a\\u00e9",' \
                '"o": {"k":[1,2.50]}} '
    body = {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
        {"function": {"name": "f", "arguments": arguments}}]}]}
    mk = adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS).model_kwargs
    assert mk["messages"][1]["tool_calls"][0]["function"]["arguments"] == arguments.strip()
    assert glm_messages(mk["messages"])[1]["tool_calls"][0]["function"]["arguments"] == {
        "id": "18446744073709551617", "n": "-9223372036854775809", "x": "6.02e23", "s": "aé", "o": '{"k":[1,2.50]}'}


class _Limited:
    """A served model whose prompt is at most ``limit`` tokens (None: it names no limit)."""

    def __init__(self, limit):
        self.limit = limit

    def prompt_limit(self):
        return self.limit

    def prompt_lora_adapters(self):
        return frozenset()


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_glm_model_without_a_prompt_limit_is_refused_at_startup(model, tmp_path):
    """The caps are the prompt limit, so a GLM model naming none never serves a chat: `APIServer` refuses it
    (`check_model`), as mstar-server refuses chat template facts without one."""
    from mstar.api_server import entrypoint

    adapter = adapters.get_adapter(model)
    adapter.check_model(_Limited(8))
    with pytest.raises(ValueError, match="names no prompt limit"):
        adapter.check_model(_Limited(None))
    with pytest.raises(ValueError, match="names no prompt limit"):
        entrypoint.APIServer(upload_dir=str(tmp_path / "uploads"), model=_Limited(None), model_name=model)


@pytest.mark.parametrize("kind", ["messages", "tools", "parts", "calls"])
def test_each_cap_is_the_models_prompt_limit(kind, tmp_path):
    """Each message, tool, content part and past call renders to at least one token, so a chat listing more of
    one than the prompt limit (`ChatLimits.of`) could never fit: refused, naming the limit. One at it goes on."""
    limits = adapters.ChatLimits.of(_Limited(8))

    def chat(n):
        if kind == "messages":
            return _chat(messages=[{"role": "user", "content": "hi"}] * n)
        if kind == "tools":
            return _chat(tools=[WEATHER] * n)
        if kind == "parts":
            return _chat(messages=[{"role": "user", "content": [{"type": "text", "text": "x"}] * n}])
        return _chat(messages=[{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": "{}"}}] * n}])

    glm = adapters.get_adapter("glm52")
    glm.chat_to_request(chat(8), tmp_path, limits)
    with pytest.raises(ValueError, match="at most 8 .*the model's 8-token prompt; got 9"):
        glm.chat_to_request(chat(9), tmp_path, limits)


def test_a_long_run_of_one_roles_messages_flattens_in_linear_time(tmp_path):
    """Their text joins once: joined message by message, 6,000 messages of 4 kB
    copied some 70 GB."""
    import time

    messages = [{"role": "user", "content": "x" * 4096} for _ in range(6000)]
    start = time.perf_counter()
    text, _, _, parts = adapters.flatten_messages(messages, tmp_path)
    assert time.perf_counter() - start < 1.0
    assert len(parts) == 1 and parts[0].text == text == "\n".join(m["content"] for m in messages)


@pytest.mark.parametrize("role", ["function", "observation", None])
def test_a_role_the_templates_skip_is_refused(role):
    with pytest.raises(ValueError, match="role"):
        glm_chat.template_messages([{"role": role, "content": "x"}, {"role": "user", "content": "hi"}])


def _chat(**body):
    body.setdefault("messages", [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather in Paris?"},
    ])
    return ChatCompletionRequest(model="glm52", **body)


# a served GLM's, which names a prompt limit (`check_model`)
LIMITS = adapters.ChatLimits(4096)


def test_a_null_switch_is_unset_for_the_reply_too(tmp_path):
    """A flat ``enable_thinking: null`` reaches the template as unset, so GLM-5.2
    reasons, and the reply is split as one that reasons."""
    adapter = adapters.get_adapter("glm52")
    req = _chat(enable_thinking=None)
    assert "enable_thinking" not in adapter.chat_to_request(req, tmp_path, LIMITS).model_kwargs["chat_template_kwargs"]
    message = _message(adapter.make_output_parser(req), "Two plus two.</think>\n\nIt is 4.")
    assert (message["reasoning_content"], message["content"]) == ("Two plus two.", "It is 4.")


def test_adapter_sends_messages_tools_and_template_switches(tmp_path):
    adapter = adapters.get_adapter("glm52")
    req = _chat(tools=[WEATHER], tool_choice="auto", enable_thinking=False,
                chat_template_kwargs={"reasoning_effort": "high", "thinking": False, "tokenize": False})
    mk = adapter.chat_to_request(req, tmp_path, LIMITS).model_kwargs
    assert [m["role"] for m in mk["messages"]] == ["system", "user"]
    assert mk["tools"] == [WEATHER] and "tool_choice" not in mk
    assert mk["chat_template_kwargs"] == {"reasoning_effort": "high", "enable_thinking": False}
    assert "enable_thinking" not in mk
    # a key the template doesn't read reaches the model flat, as on every chat, which logs it as ignored
    assert (mk["thinking"], mk["tokenize"]) == (False, False)
    p = adapter.make_output_parser(req)
    assert _message(p, "Hi") == {"role": "assistant", "content": "Hi"}  # thinking off


def test_a_flat_switch_wins_over_a_nested_one_as_on_every_chat(tmp_path):
    """`_flatten_template_kwargs`'s rule: GLM-5.2 reasons with a flat ``enable_thinking: true`` beside a nested
    false, as Qwen3.5 does, and the reply is split as one that reasons."""
    adapter = adapters.get_adapter("glm52")
    req = _chat(enable_thinking=True, chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "high"})
    assert adapter.chat_to_request(req, tmp_path, LIMITS).model_kwargs["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "high"}
    message = _message(adapter.make_output_parser(req), "Two plus two.</think>\n\nIt is 4.")
    assert (message["reasoning_content"], message["content"]) == ("Two plus two.", "It is 4.")


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_an_agent_turn_with_a_tool_result_reaches_the_template(model, tmp_path):
    req = _chat(tools=[WEATHER], messages=[
        {"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ])
    mk = adapters.get_adapter(model).chat_to_request(req, tmp_path, LIMITS).model_kwargs
    assert [m["role"] for m in mk["messages"]] == ["user", "assistant", "tool"]
    assert mk["messages"][2] == {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}


@pytest.mark.parametrize("value", [None, 0, ""])
def test_a_falsy_enable_thinking_turns_thinking_off(value, tmp_path):
    # the GLM-5.2 template reads truthiness: its prompt ends in <think></think>
    p = adapters.get_adapter("glm52").make_output_parser(_chat(chat_template_kwargs={"enable_thinking": value}))
    assert _message(p, "Hello there!") == {"role": "assistant", "content": "Hello there!"}


def test_glm53_always_reasons(tmp_path):
    adapter = adapters.get_adapter("glm5_next")
    assert _message(adapter.make_output_parser(_chat()), "hmm</think>Hi")["reasoning_content"] == "hmm"
    adapter.chat_to_request(_chat(enable_thinking=True), tmp_path, LIMITS)
    # a null switch is unset, as mstar-server reads it too
    adapter.chat_to_request(_chat(chat_template_kwargs={"enable_thinking": None}), tmp_path, LIMITS)
    for value in (False, 0, ""):
        with pytest.raises(ValueError, match="enable_thinking"):
            adapter.chat_to_request(_chat(chat_template_kwargs={"enable_thinking": value}), tmp_path, LIMITS)


def test_tool_choice_none_leaves_the_tools_out(tmp_path):
    adapter = adapters.get_adapter("glm52")
    req = _chat(tools=[WEATHER], tool_choice="none")
    assert "tools" not in adapter.chat_to_request(req, tmp_path, LIMITS).model_kwargs
    assert _message(adapter.make_output_parser(req), "x</think>" + CALL)["content"] == CALL


@pytest.mark.parametrize("body", [
    {"tool_choice": "required"},
    {"tools": [WEATHER], "tool_choice": "any"},
    {"tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "get_time"}}},
    {"tools": [WEATHER], "tool_choice": {"type": "function", "name": "get_weather"}},
    {"tools": [WEATHER], "tool_choice": "required", "enable_thinking": True},
    {"reply_prefix": "<tool_call>get_weather"},
    {"tools": [WEATHER], "parallel_tool_calls": "no"},
    {"tools": [WEATHER], "parallel_tool_calls": 0},
    {"tools": [{"type": "function"}]},
    {"tools": "get_weather"},
    {"tools": [{"type": "function", "function": {"name": "f", "parameters": "{}"}}]},
    {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"properties": ["a"]}}}]},
    {"chat_template_kwargs": "thinking"},
])
def test_adapter_refuses_what_it_cannot_honour(body, tmp_path):
    with pytest.raises(ValueError):
        adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS)


@pytest.mark.parametrize("body", [
    {"functions": [{"name": "get_weather", "parameters": {}}]},
    {"function_call": {"name": "get_weather"}},
    {"tools": [WEATHER], "function_call": "auto", "functions": [WEATHER["function"]]},
])
def test_the_legacy_function_fields_are_refused(body, tmp_path):
    """Their tools would be dropped and the reply read as plain text."""
    with pytest.raises(ValueError, match="functions and function_call are not served; send tools and tool_choice"):
        adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS)


def test_the_legacy_function_fields_off_drop(tmp_path):
    req = _chat(functions=[], function_call="none")
    mk = adapters.get_adapter("glm52").chat_to_request(req, tmp_path, LIMITS).model_kwargs
    assert "functions" not in mk and "function_call" not in mk


def test_stop_strings_are_capped(tmp_path):
    adapter = adapters.get_adapter("glm52")
    assert adapter.stop_strings(_chat(stop=["END", "x" * adapters.MAX_STOP_CHARS])) == ["END", "x" * 256]
    with pytest.raises(ValueError, match="a stop string takes at most 256 characters"):
        adapter.chat_to_request(_chat(stop="é" * 257), tmp_path, LIMITS)
    with pytest.raises(ValueError, match="stop takes at most 4 strings, got 5"):
        adapter.chat_to_request(_chat(stop=list("abcde")), tmp_path, LIMITS)
    # the adapter's words, as mstar-server's, not the request model's validation list
    for stop in (5, False, ["END", 1], {"s": "END"}):
        with pytest.raises(ValueError, match="^stop must be a string or a list of strings$"):
            adapter.chat_to_request(_chat(stop=stop), tmp_path, LIMITS)


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_refused_image_leaves_no_upload(model, tmp_path):
    """The chat route cleans up only what it submits; a text model refuses an image after
    it was decoded to disk."""
    png = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4"
           "DwABBAEAwS2OUAAAAABJRU5ErkJggg==")
    messages = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                             {"type": "image_url", "image_url": {"url": png}}]}]
    with pytest.raises(ValueError, match="text only"):
        adapters.get_adapter(model).chat_to_request(_chat(messages=messages), tmp_path, LIMITS)
    assert list(tmp_path.iterdir()) == []


TIME = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}


ARGS = "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"


@pytest.mark.parametrize("model, choice, tools, prefix, thinking, reply", [
    # the function is named, and the reply starts at the arguments
    ("glm52", "required", [WEATHER], "<tool_call>get_weather", False, ARGS),
    ("glm52", {"type": "function", "function": {"name": "get_weather"}}, [WEATHER, TIME],
     "<tool_call>get_weather", False, ARGS),
    ("glm5_next", "required", [WEATHER], "</think><tool_call>get_weather", None, ARGS),
    ("glm5_next", {"type": "function", "function": {"name": "get_weather"}}, [WEATHER, TIME],
     "</think><tool_call>get_weather", None, ARGS),
])
def test_a_forced_tool_choice_opens_the_call_in_the_prompt(model, choice, tools, prefix, thinking, reply, tmp_path):
    adapter = adapters.get_adapter(model)
    req = _chat(tools=tools, tool_choice=choice)
    mk = adapter.chat_to_request(req, tmp_path, LIMITS).model_kwargs
    assert mk["reply_prefix"] == prefix and mk["tools"] == tools
    # GLM-5.2's prompt ends <think></think>, as a turn that does not reason
    assert mk["chat_template_kwargs"].get("enable_thinking") is thinking
    p = adapter.make_output_parser(req)
    msg = _message(p, reply)
    (call,) = msg["tool_calls"]
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    assert msg["content"] is None and "reasoning_content" not in msg and p.finish_reason == "tool_calls"


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_forced_function_is_the_only_one_its_call_can_name(model):
    """A forced get_weather's call cannot turn into one to get_weather_hourly."""
    hourly = {"type": "function", "function": {
        "name": "get_weather_hourly", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
    req = _chat(tools=[WEATHER, hourly], tool_choice={"type": "function", "function": {"name": "get_weather"}})
    p = adapters.get_adapter(model).make_output_parser(req)
    msg = _message(p, "_hourly" + ARGS)
    assert not msg.get("tool_calls") and p.finish_reason == "stop"
    assert msg["content"].startswith("<tool_call>get_weather_hourly")


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_a_named_function_is_the_replys_one_call(model):
    """The parser takes the named function alone, so a second call, to another offered tool, would come back as
    markup in ``content`` beside ``finish_reason: tool_calls``: the reply ends at the end of the named call."""
    req = _chat(tools=[WEATHER, TIME], tool_choice={"type": "function", "function": {"name": "get_weather"}})
    p = adapters.get_adapter(model).make_output_parser(req)
    msg = _message(p, ARGS + "\n<tool_call>get_time</tool_call>")
    assert [c["function"]["name"] for c in msg["tool_calls"]] == ["get_weather"]
    assert msg["content"] is None and p.done and p.finish_reason == "tool_calls"


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_required_over_several_tools_is_refused(model, tmp_path):
    """The prompt can open a call but not hold its name to the tools offered: a name the model made up would be
    text with a 200, to a request that required a call."""
    adapter = adapters.get_adapter(model)
    req = _chat(tools=[WEATHER, TIME], tool_choice="required")
    for build in (lambda: adapter.chat_to_request(req, tmp_path, LIMITS), lambda: adapter.make_output_parser(req)):
        with pytest.raises(ValueError, match="'required' takes one tool"):
            build()


class _RecordingTokenizer:
    chat_template = "{{ messages }}"
    refuse = False

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kw):
        import torch
        from jinja2 import TemplateError

        if self.refuse:
            raise TemplateError("tool messages must follow a call")
        self.calls.append((messages, kw))
        return torch.tensor([[1, 2, 3]])

    def encode(self, text, add_special_tokens=True):
        assert not add_special_tokens  # no [gMASK]<sop> mid prompt
        return [100 + len(text)]


def _glm52():
    from mstar.model.glm52.config import Glm52ModelConfig
    from mstar.model.glm52.glm52_model import Glm52Model

    m = object.__new__(Glm52Model)
    m.config = Glm52ModelConfig.reduced()
    m._tokenizer_mode, m._tokenizer = "hf", _RecordingTokenizer()
    return m


def _glm53():
    from mstar.model.glm5_next.glm5_next_model import Glm5NextModel

    m = Glm5NextModel("x", tokenizer_mode="byte")
    m._tokenizer_mode, m._tokenizer = "hf", _RecordingTokenizer()
    return m


@pytest.mark.parametrize("make", [_glm52, _glm53])
def test_process_prompt_renders_the_chat(make, tmp_path):
    pytest.importorskip("torch")
    m = make()
    mk = adapters.get_adapter("glm52").chat_to_request(
        _chat(tools=[WEATHER], reasoning_effort="high"), tmp_path, LIMITS).model_kwargs
    out = m.process_prompt("ignored", ["text"], ["text"], **mk)
    assert out.new_input_tensors["text_inputs"][0].tolist() == [1, 2, 3]
    messages, kw = m._tokenizer.calls[-1]
    assert [x["role"] for x in messages] == ["system", "user"]
    assert kw["tools"] == [WEATHER] and kw["reasoning_effort"] == "high"
    assert kw["add_generation_prompt"] is True
    # a bare prompt (``/generate``) is one user turn, and only the template's switches
    # pass (tokenize=False would make it return a str)
    m.process_prompt("hello", ["text"], ["text"], chat_template_kwargs={"tokenize": False, "enable_thinking": False})
    messages, kw = m._tokenizer.calls[-1]
    assert messages == [{"role": "user", "content": "hello"}] and kw["tools"] is None
    assert "tokenize" not in kw and kw["enable_thinking"] is False
    with pytest.raises(ValueError, match="messages"):
        m.process_prompt("hello", ["text"], ["text"], messages="hi")
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        m.process_prompt("hello", ["text"], ["text"], chat_template_kwargs="thinking")
    m._tokenizer.refuse = True
    with pytest.raises(ValueError, match="refused"):
        m.process_prompt("hello", ["text"], ["text"])


# What a GLM template reads of a chat, in a few branches: each turn in its role, a call's
# arguments as an object, the tools, the thinking switch, and a refusal of its own.
_GLM_LIKE_TEMPLATE = (
    "{%- if messages[0].role == 'tool' -%}{{ raise_exception('a tool turn follows a call') }}{%- endif -%}"
    "{%- for m in messages -%}<|{{ m.role }}|>{{ m.content or '' }}"
    "{%- for c in m.tool_calls or [] -%}<tool_call>{{ c.function.name }}"
    "{%- for k, v in c.function.arguments.items() -%}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>"
    "{%- endfor -%}</tool_call>{%- endfor -%}{%- endfor -%}"
    "{%- for t in tools or [] -%}[{{ t.function.name }}]{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|assistant|>"
    "{%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- else -%}<think>{%- endif -%}"
    "{%- endif -%}")


def _real_tokenizer():
    """A transformers fast tokenizer built in memory (no download), a character a
    token and each GLM tag one special token, under ``_GLM_LIKE_TEMPLATE``."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    # dense ids, so the special tokens added after them take ids of their own
    vocab = {"[UNK]": 0, **{chr(i): i - 31 for i in range(32, 127)}}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("."), "isolated")
    tok.decoder = tokenizers.decoders.Fuse()
    t = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    t.add_special_tokens({"additional_special_tokens": [
        "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]})
    t.chat_template = _GLM_LIKE_TEMPLATE
    return t


def test_a_chat_renders_through_a_real_tokenizers_template(tmp_path):
    """render_chat_template with transformers' own apply_chat_template, not a stand-in:
    the ids are the rendered chat's, the switches pass, a forced call's prefix follows as
    tokens, and the template's own refusal is a 400."""
    pytest.importorskip("torch")
    from mstar.model.multimodal import glm_messages, render_glm_chat

    tok = _real_tokenizer()
    body = {"messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}, {"role": "user", "content": "and Rome?"}]}
    adapter = adapters.get_adapter("glm52")
    mk = adapter.chat_to_request(_chat(**body, tools=[WEATHER], enable_thinking=False), tmp_path, LIMITS).model_kwargs
    ids = render_glm_chat(tok, "", None, mk)
    assert tok.decode(ids.tolist()) == (
        "<|system|>Be brief.<|user|>weather?<|assistant|><tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>Paris</arg_value></tool_call><|tool|>sunny<|user|>and Rome?[get_weather]"
        "<|assistant|><think></think>")
    assert ids.tolist() == tok.apply_chat_template(glm_messages(mk["messages"]), tools=mk["tools"],
                                                   add_generation_prompt=True, return_dict=False, enable_thinking=False)
    mk = adapter.chat_to_request(_chat(tools=[WEATHER], tool_choice="required"), tmp_path, LIMITS).model_kwargs
    ids = render_glm_chat(tok, "", None, mk).tolist()
    assert tok.decode(ids).endswith("<|assistant|><think></think><tool_call>get_weather")
    assert ids[-len("get_weather") - 1] == tok.convert_tokens_to_ids("<tool_call>")
    with pytest.raises(ValueError, match="the chat template refused the chat: a tool turn follows a call"):
        render_glm_chat(tok, "", None, {"messages": [{"role": "tool", "content": "x"}]})


REFERENCE_GENERATOR = Path(__file__).resolve().parents[2] / "scripts/gen_glm_reply_reference.py"


def _reference_generator() -> dict:
    """``scripts/gen_glm_reply_reference.py``'s globals; its templates render through transformers."""
    import runpy

    pytest.importorskip("transformers")
    return runpy.run_path(str(REFERENCE_GENERATOR))


@pytest.mark.parametrize("model, thinking", [("glm52", True), ("glm52", False), ("glm5_next", True)])
def test_a_tool_loop_through_the_checkpoints_own_template_reads_back_as_its_messages(model, thinking):
    """Each assistant turn of a tool loop as the checkpoint's own chat template writes it (vendored beside the
    reply reference), after the prompt the chat route renders before it: the route's parser for that request
    reads it as the turn's reasoning, content and calls. GLM's format, not the parser's own record of itself; the
    reference holds the same turns for the Rust parser."""
    gen = _reference_generator()
    turns = list(gen["loop_turns"](model, thinking))
    assert [m.get("tool_calls") is not None for _, _, m in turns] == [True, False]
    for body, reply, message in turns:
        got = _message(adapters.get_adapter(model).make_output_parser(ChatCompletionRequest(**body)), reply)
        want = gen["expected"](message)
        assert (got.get("reasoning_content") or "", got["content"] or "") == (want["reasoning"], want["content"])
        assert [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in got.get("tool_calls") or []] \
            == [[name, json.loads(arguments)] for name, arguments in want["calls"]]


RENDERED_BACK = [
    # (the argument's schema, the text the model writes, which its call renders back to as history)
    ({}, "18446744073709551617"),
    ({}, "-9223372036854775809"),
    ({"type": "integer"}, "123456789012345678901234567890"),
    ({"type": "number"}, "123456789012345678901234567890.0"),
    ({}, "9" * 5000),
    ({"type": "number"}, "6.02e+23"),
    ({"type": "number"}, "6.02e23"),
    ({"type": "number"}, "1e5"),
    ({}, "-0"),
    ({}, "1e-400"),
    ({"type": "integer"}, "3.0"),
    ({}, "[" * 3000 + "]" * 3000),
    ({}, "[" * 20000 + "]" * 20000),
    ({}, "[1,2.50]"),
    ({}, '{"a": [1, {"b": null, "c": true}], "d": "é 中文 😀 \\" \\\\ \\n"}'),
    ({}, '{"k":"\\u00e9", "k2" :  [ ] }'),
    ({"type": "string"}, "94110"),
    ({"type": "string"}, 'a < b and "q"\n\tdone 😀'),
    ({}, "plain text"),
    ({"type": "number"}, "NaN"),
    ({}, "Infinity"),
    ({}, '"quoted"'),
    ({}, '"\\ud800"'),
    ({}, '["\\udc00", 1]'),
    ({}, "[1e400]"),
    ({"type": "object"}, '{"\\ud800": [-1e999, "\\ude00x"]}'),
]


def _call_and_its_turn_rendered_back(model, schema, written, client=lambda arguments: arguments):
    """The arguments a client gets for a call the model wrote the value ``written`` in, and the turn that call
    renders to, through the checkpoint's own template (vendored beside the reply reference), once it is sent
    back as history with its arguments as ``client`` returns them; beside the reply the model wrote."""
    gen = _reference_generator()
    tok = gen["renderer"](model)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"a": schema, "b": {"type": "integer"}}}}}]
    body = {"model": model, "messages": [{"role": "user", "content": "go"}], "tools": tools}
    prompt = gen["rendered"](tok, model, body, generation=True)
    reply = (f"Calling.</think><tool_call>f<arg_key>a</arg_key><arg_value>{written}</arg_value>"
             "<arg_key>b</arg_key><arg_value>7</arg_value></tool_call>")
    message = _message(adapters.get_adapter(model).make_output_parser(ChatCompletionRequest(**body)), reply)
    call = message["tool_calls"][0]
    arguments = call["function"]["arguments"]
    sent = {**message, "tool_calls": [{**call, "function": {**call["function"], "arguments": client(arguments)}}]}
    history = {**body, "messages": [*body["messages"], sent,
                                    {"role": "tool", "tool_call_id": call["id"], "content": "ok"}]}
    whole = gen["rendered"](tok, model, history, generation=True)
    assert whole.startswith(prompt)
    return arguments, whole[len(prompt):], reply + "<|observation|>"


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
@pytest.mark.parametrize("schema, written", RENDERED_BACK, ids=range(len(RENDERED_BACK)))
def test_a_call_sent_back_renders_as_the_model_wrote_it_through_the_checkpoints_own_template(
        model, schema, written):
    """A call parsed from the model's reply and sent back unchanged as history renders, through the
    checkpoint's own template, to the reply the model wrote, token for token: every value, JSON in any form, at
    any depth or length, a string, or text that is no JSON a client can send back. The arguments are the
    client's text to the renderer on both frontends (glm.rs passes them on as this adapter does), so
    mstar-server's prompt is this one."""
    arguments, turn, reply = _call_and_its_turn_rendered_back(model, schema, written)
    # the client gets JSON as the model wrote it, and anything else, or what the schema allows only as a
    # string, as a string
    text = glm_chat.json_text(written)
    a = written if schema != {"type": "string"} and text is not None and not text.startswith('"') else \
        json.dumps(written, ensure_ascii=False)
    assert arguments == f'{{"a": {a}, "b": 7}}'
    assert turn.startswith(reply)


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
@pytest.mark.parametrize("written", [
    "1e400", "[1e400]", "-1e999", '{"x": [1, 1.7976931348623159e308]}', '["\\ud800"]', '["\\ud83d", "\\ude00"]',
    '{"\\udc00": [-1e999, "\\ude00x"]}'])
def test_a_value_a_json_library_cannot_send_back_goes_out_as_text_and_renders_back_as_written(model, written):
    """A number past a double and a lone surrogate's escape are JSON a common client cannot send back: Python's
    json writes the number as ``Infinity``, which both frontends refuse, and cannot encode the surrogate, so
    every later turn of the chat failed. The parser writes such a value as text. A client that reads the
    arguments and writes them back with its JSON library, as httpx sends a body, then sends that text, and the
    next prompt still renders the reply the model wrote, token for token."""

    def through_a_json_library(arguments):
        sent = json.dumps(json.loads(arguments), ensure_ascii=False, allow_nan=False)
        sent.encode("utf-8")
        return sent

    arguments, turn, reply = _call_and_its_turn_rendered_back(model, {}, written, through_a_json_library)
    assert json.loads(arguments) == {"a": written, "b": 7}
    assert turn.startswith(reply)


def test_a_value_an_object_nests_past_pythons_recursion_is_a_400():
    """Arguments a client sends as an object reach the template as values, which its ``tojson`` writes by
    recursion: one nested past it is the client's to fix, a ValueError (a 400), not a 500."""
    from mstar.model.multimodal import render_glm_chat

    deep: list = []
    for _ in range(30000):
        deep = [deep]
    tok = _reference_generator()["renderer"]("glm52")
    with pytest.raises(ValueError, match="nests too deeply"):
        render_glm_chat(tok, "", None, {"messages": [{"role": "user", "content": "go"}, {
            "role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"a": deep}}}]}]})


def test_the_reply_reference_is_what_its_generator_writes():
    """The cases the Rust parser replays (glm_reply.rs) are regenerated, not edited: what the Python parser and the
    vendored templates make of them now. A change to either regenerates the file, which the Rust test then reads."""
    gen = _reference_generator()
    assert gen["REFERENCE"].read_text() == gen["reference"](), "run scripts/gen_glm_reply_reference.py"


class _NoTemplateTokenizer(_RecordingTokenizer):
    chat_template = None

    def __call__(self, text, return_tensors=None):
        import types

        import torch

        return types.SimpleNamespace(input_ids=torch.tensor([[7, 8]]))


@pytest.mark.parametrize("make", [_glm52, _glm53])
@pytest.mark.parametrize("body", [{}, {"tools": [WEATHER]}, {"tools": [WEATHER], "tool_choice": "required"}])
def test_a_checkpoint_without_a_chat_template_refuses_a_chat(make, body, tmp_path):
    """Flattened, the chat would lose its roles and tools, and the reply parser
    would read an answer the template never opened as reasoning or a call."""
    pytest.importorskip("torch")
    m = make()
    m._tokenizer = _NoTemplateTokenizer()
    mk = adapters.get_adapter("glm52").chat_to_request(_chat(**body), tmp_path, LIMITS).model_kwargs
    with pytest.raises(ValueError, match="no chat template"):
        m.process_prompt("ignored", ["text"], ["text"], **mk)
    # a bare prompt (/generate) still tokenizes as it is
    assert m.process_prompt("hello", ["text"], ["text"]).new_input_tensors["text_inputs"][0].tolist() == [7, 8]


@pytest.mark.parametrize("make", [_glm52, _glm53])
def test_process_prompt_ends_with_the_reply_prefix(make, tmp_path):
    pytest.importorskip("torch")
    m = make()
    mk = adapters.get_adapter("glm52").chat_to_request(
        _chat(tools=[WEATHER], tool_choice="required"), tmp_path, LIMITS).model_kwargs
    out = m.process_prompt("ignored", ["text"], ["text"], **mk)
    assert out.new_input_tensors["text_inputs"][0].tolist() == [1, 2, 3, 100 + len("<tool_call>get_weather")]
    m._tokenizer_mode = "byte"
    out = m.process_prompt("hi", ["text"], ["text"], reply_prefix="<t")
    assert out.new_input_tensors["text_inputs"][0].tolist() == list(b"hi<t")


@pytest.mark.parametrize("make", [_glm52, _glm53])
def test_count_tokens_counts_the_prompt_process_prompt_renders_past_the_limit_too(make, tmp_path):
    """``count_prompt_tokens`` (Anthropic's ``count_tokens``) is the length of the ids ``process_prompt`` serves,
    with the template and in the byte mode, and goes on counting past the prompt limit, where a client counts to
    learn that a conversation no longer fits."""
    pytest.importorskip("torch")
    m = make()
    mk = adapters.get_adapter("glm52").chat_to_request(
        _chat(tools=[WEATHER], tool_choice="required"), tmp_path, LIMITS).model_kwargs
    served = m.process_prompt("ignored", ["text"], ["text"], **mk).new_input_tensors["text_inputs"][0]
    assert m.count_prompt_tokens("ignored", ["text"], ["text"], **mk) == served.numel() == 4
    m._tokenizer_mode = "byte"
    served = m.process_prompt("hi", ["text"], ["text"], reply_prefix="<t").new_input_tensors["text_inputs"][0]
    assert m.count_prompt_tokens("hi", ["text"], ["text"], reply_prefix="<t") == served.numel() == 4
    long = "x" * (m.prompt_limit() + 1)
    with pytest.raises(ValueError, match="served"):
        m.process_prompt(long, ["text"], ["text"])
    assert m.count_prompt_tokens(long, ["text"], ["text"]) == m.prompt_limit() + 1


@pytest.mark.parametrize("raw", ["1e400", "[1e309]", "-1e999", '{"x": 1e400}'])
def test_an_overflowing_number_stays_text(raw):
    # json.loads gives inf; dumped back it is "Infinity", which JSON.parse rejects
    tools = glm_chat.tool_parameters([{"type": "function", "function": {"name": "f", "parameters": {}}}])
    call = f"<tool_call>f<arg_key>a</arg_key><arg_value>{raw}</arg_value></tool_call>"
    args = json.loads(_message(_parser(tools=tools), "x</think>" + call)["tool_calls"][0]["function"]["arguments"])
    assert args == {"a": raw}


def test_a_long_call_is_read_once_and_parses_as_whole():
    # linear in the call's length: a feed searches its own text for the end tag
    write = glm_chat.tool_parameters([{"type": "function", "function": {"name": "write", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}])
    body = "x = 1  # filler line\n" * 5000
    text = ("plan</think><tool_call>write<arg_key>path</arg_key><arg_value>a.py</arg_value>"
            "<arg_key>content</arg_key><arg_value>" + body + "</arg_value></tool_call>")
    p, deltas, longest = _parser(tools=write), [], 0
    for i in range(0, len(text), 4):
        deltas += p.feed(text[i:i + 4])
        longest = max(longest, len(p._buf))
    deltas += p.finish()
    # what is still searched for the end tag stays a feed long, whatever the call's length
    assert longest < len(glm_chat.CALL_END) + 4
    [call] = _calls(deltas)
    assert json.loads(call["function"]["arguments"]) == {"path": "a.py", "content": body}
    assert _message(_parser(tools=write), text)["tool_calls"][0]["function"] == call["function"]


@pytest.mark.parametrize("make", [_glm52, _glm53])
def test_the_chat_stays_in_the_data_worker(make, tmp_path):
    from mstar.communication import wire
    from mstar.utils.ipc_format import ConductorMessage, ConductorMessageType, NewRequestConductor

    tool = {"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"n": {"type": "integer", "maximum": 2**64 - 1}}}}}
    mk = adapters.get_adapter("glm52").chat_to_request(_chat(tools=[tool]), tmp_path, LIMITS).model_kwargs
    mk["reply_prefix"] = "<tool_call>f"
    # what the data worker sends the conductor: the chat stays behind, and what goes encodes
    sent = {k: v for k, v in mk.items() if k not in make().PREPROCESS_ONLY_KWARGS}
    assert {"messages", "tools", "chat_template_kwargs"} <= set(mk)
    assert not {"messages", "tools", "reply_prefix"} & set(sent)
    body = NewRequestConductor("r", {}, ["text"], ["text"], {}, sent)
    wire.encode(ConductorMessage(message_type=ConductorMessageType.NEW_REQUEST, body=body))


@pytest.mark.parametrize("stops, text, want, stop", [
    (["END"], "abcENDdef", "abc", "END"),
    (["END"], "abcENdef", "abcENdef", None),
    (["xyz", "y"], "axyz", "ax", "y"),  # the stop that completes first wins
    (["bc", "abc"], "zabcd", "z", "abc"),  # of two ending together, the longer
    (["\n\n"], "a\nb\n\nc", "a\nb", "\n\n"),
])
def test_a_stop_string_ends_the_text_in_any_chunking(stops, text, want, stop):
    from mstar.api_server.openai.reply import StopMatcher

    for pieces in (1, 2, 3, len(text)):
        m, out, got = StopMatcher(stops), "", None
        for i in range(0, len(text), pieces):
            emitted, got = m.feed(text[i:i + pieces])
            out += emitted
            if got is not None:
                break
        if got is None:
            out += m.flush()
        assert (out, got) == (want, stop)


def test_a_stop_string_holds_back_only_what_may_start_it():
    from mstar.api_server.openai.reply import StopMatcher

    m = StopMatcher(["</answer>"])
    assert m.feed("plain text") == ("plain text", None)
    assert m.feed(" and </ans") == (" and ", None)
    assert m.feed("wer") == ("", None) and m.feed(">!") == ("", "</answer>")


def _reply_events(pieces, parser, stops, finish="stop"):
    """Every event ``reply_events`` makes of a reply arriving as ``pieces``, a
    token each, then the usage chunk that closes it."""
    import asyncio

    from mstar.api_server.openai import reply
    from mstar.api_server.request_types import USAGE, ResultChunk

    chunks = [ResultChunk(request_id="r", modality="text", data=p.encode(), metadata={}, num_tokens=1,
                          prompt_tokens=3) for p in pieces]
    chunks.append(ResultChunk(request_id="r", modality=USAGE, data=b"", metadata={
        "prompt_tokens": 3, "completion_tokens": len(pieces), "finish_reason": finish}))

    async def batches():
        for c in chunks:
            yield [c]

    async def run():
        return [e async for batch in reply._events(batches(), lambda: None, parser, stops, reply.Usage())
                for e in batch]

    return asyncio.run(run())


@pytest.mark.parametrize("pieces", [["Done.\n\n<tool_call>get_time</tool_call>"],
                                    ["Done.\n", "\n<tool_call>get_time</tool_call>"]])
def test_a_stop_in_the_space_before_a_call_ends_the_reply_before_it(pieces):
    """The parser drops the space that ends the answer when the call starts; a
    stop that ends in it still ends the reply, so the call never goes out."""
    from mstar.api_server.openai import reply

    tools = glm_chat.tool_parameters([{"type": "function", "function": {"name": "get_time"}}])
    events = _reply_events(pieces, _parser(thinking=False, tools=tools), ["\n\n"])
    assert [(r.kind, r.text) for r in reply.runs(events)] == [("content", "Done.")]
    assert (events[-1].reason, events[-1].stop_string) == ("stop", "\n\n")
    # a space no stop ends in drops as before, and the call goes out
    events = _reply_events(["Done. \n<tool_call>get_time</tool_call>"], _parser(thinking=False, tools=tools),
                           ["\n\n"])
    assert [r.kind for r in reply.runs(events)] == ["content", "call"] and events[-1].reason == "tool_calls"
    assert reply.runs(events)[0].text == "Done."


def test_a_stop_finishes_with_an_empty_chunk_however_the_chunks_were_batched():
    """As mstar-server sends it, which reads a chunk at a time: the text before
    the stop in its own chunk, then an empty finish chunk, then [DONE]."""
    import asyncio

    from mstar.api_server.openai import reply
    from mstar.api_server.request_types import ResultChunk

    chunks = [ResultChunk(request_id="r", modality="text", data=t, metadata={}, num_tokens=1, prompt_tokens=3)
              for t in (b"OK", b"END")]

    async def batches():
        yield chunks  # both drained at once

    async def run():
        events = reply._events(batches(), lambda: None, _parser(thinking=False), ["END"], reply.Usage())
        return "".join([s async for s in serving_chat._stream_events(events, "glm52", "r")])

    sse = asyncio.run(run())
    data = [json.loads(b[len("data: "):]) for b in sse.split("\n\n") if b.startswith("data: {")]
    assert [(d["choices"][0]["delta"], d["choices"][0]["finish_reason"]) for d in data] == [
        ({"role": "assistant", "content": "OK"}, None), ({}, "stop")]
    assert sse.endswith("data: [DONE]\n\n")


def test_a_chat_stream_sends_no_modality_but_text_audio_and_images():
    """As on main: a chunk of another modality goes nowhere, rather than out as an image."""
    import asyncio

    from mstar.api_server.openai import reply

    async def events():
        yield [reply.Media("video_frame", b"\0\1")]
        yield [{"content": "hi"}, Finish("stop", Usage())]

    async def run():
        return "".join([s async for s in serving_chat._stream_events(events(), "m", "r")])

    data = [json.loads(b[len("data: "):]) for b in asyncio.run(run()).split("\n\n") if b.startswith("data: {")]
    assert [(d["choices"][0]["delta"], d["choices"][0]["finish_reason"]) for d in data] == [
        ({"role": "assistant", "content": "hi"}, "stop")]


def test_a_stop_at_the_end_of_a_reply_the_budget_cut_is_its_finish():
    events = _reply_events(["Done.", "\n\n"], _parser(thinking=False), ["\n\n"], finish="length")
    assert (events[-1].reason, events[-1].stop_string) == ("stop", "\n\n")


def test_any_reply_parses_alike_in_any_chunking_and_whole_calls_are_json():
    """Seeded fuzz over tags, partial tags and text: chunking never changes the
    reply, and a reply whose calls all closed has JSON arguments."""
    import random

    tools = glm_chat.tool_parameters([
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "s": {"type": "string"}, "n": {"type": "integer"}, "o": {}}}}},
        {"type": "function", "function": {"name": "g", "parameters": {}}}])
    frags = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>",
             "</arg_value>", "f", "g", "h", "s", "n", "o", " ", "\n", "<", "</", "x", "1", '"q"', "é", "[1]",
             "</arg_v", "<tool"]

    def run(text, size, **kw):
        p, deltas = glm_chat.GlmReplyParser(tools=tools, **kw), []
        for i in range(0, len(text), size):
            deltas += p.feed(text[i:i + size])
        deltas += p.finish()
        reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
        content = "".join(d.get("content", "") for d in deltas)
        return reasoning, content, [c["function"] for c in _calls(deltas)], p.finish_reason, p.done

    rng = random.Random(0)
    for _ in range(1500):
        text = "".join(rng.choice(frags) for _ in range(rng.randint(0, 40)))
        kw = {"thinking": rng.random() < 0.5, "single_call": rng.random() < 0.3,
              "forced_call": rng.choice([None, None, "", "f", "h"])}
        whole = run(text, max(1, len(text)), **kw)
        for size in (1, 2, 3, 7):
            assert run(text, size, **kw) == whole, (text, size, kw)
        if whole[3] == "tool_calls":
            for fn in whole[2]:
                json.loads(fn["arguments"])
