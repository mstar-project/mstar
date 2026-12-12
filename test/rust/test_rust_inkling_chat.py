"""Inkling 2 chat on mstar-server (``InklingChat``, rust/server/src/adapters/inkling.rs).

Each chat goes to both frontends over HTTP, as test_rust_glm_chat.py sends GLM's: a chat reaches the backend as
the Python route submits it (the messages, tools and a forced call's opening), or is refused alike, status and
body; and the reply comes back as the Python route writes it, split into reasoning, content and tool calls,
whole and streamed, event by event, in every chunking of the model's bytes. Skipped unless the ``mstar_rust``
extension is installed and the server binary is built."""
import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _model_stack
from test_rust_glm_chat import (
    CHUNKINGS,
    TIME,
    WEATHER,
    _GlmStub,
    _pieces,
    _python_answer,
    _python_submission,
    _rust_reply,
    _submission,
)
from test_rust_openai_adapters import _normalized, _post

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")

MODEL = "inkling2_mini"
M, THINK, TEXT, CALL, END, STOP = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                                   "<|content_invoke_tool_json|>", "<|end_message|>",
                                   "<|content_model_end_sampling|>")


def _chat(**fields):
    return {"model": MODEL, "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather in Paris?"},
    ], **fields}


def _call(name, args):
    return f'{M}{name}{CALL}{{"name":"{name}","args":{args}}}{END}'


AGENT_TURN = [
    {"role": "developer", "content": "French."},
    {"role": "user", "content": "weather in Paris?"},
    {"role": "assistant", "content": None, "reasoning_content": "Look it up.", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
    ]},
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
]

CASES = {
    "plain": _chat(temperature=0.3, max_tokens=16, reasoning_effort="low"),
    "tools": _chat(tools=[WEATHER, TIME], tool_choice="auto"),
    "agent-turn": {"model": MODEL, "messages": AGENT_TURN, "tools": [WEATHER, TIME]},
    "forced-one": _chat(tools=[WEATHER], tool_choice="required"),
    "forced-named": _chat(tools=[WEATHER, TIME], tool_choice={"type": "function", "function": {"name": "get_time"}}),
    "tool-choice-none": _chat(tools=[WEATHER], tool_choice="none"),
    "parallel-off": _chat(tools=[WEATHER], parallel_tool_calls=False),
    "template-kwargs": _chat(chat_template_kwargs={"reasoning_effort": "high"}),
    # refusals, in the adapter's order
    "forced-of-two": _chat(tools=[WEATHER, TIME], tool_choice="required"),
    "required-without-tools": _chat(tool_choice="required"),
    "named-unknown": _chat(tools=[WEATHER], tool_choice={"type": "function", "function": {"name": "nope"}}),
    "tool-choice-any": _chat(tools=[WEATHER], tool_choice="any"),
    "parallel-not-a-bool": _chat(tools=[WEATHER], parallel_tool_calls="no"),
    "reply-prefix": _chat(reply_prefix=M),
    "legacy-functions": _chat(functions=[WEATHER["function"]]),
    "arguments-not-json": {"model": MODEL, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}]},
    "role-function": {"model": MODEL, "messages": [{"role": "function", "content": "x"},
                                                   {"role": "user", "content": "hi"}]},
}


@pytest.fixture(scope="module")
def server():
    stub = _GlmStub()
    with _model_stack(MODEL, stub) as (port, upload):
        yield port, upload, stub


@pytest.mark.parametrize("case", sorted(CASES))
def test_an_inkling_chat_reaches_the_backend_as_the_python_route_submits_it(case, server):
    pytest.importorskip("pydantic")
    body = CASES[case]
    py = _python_answer("/v1/chat/completions", body, [b"ok"], "stop")
    port, _upload, stub = server
    before = len(stub.submitted)
    status, data = _post(port, "/v1/chat/completions", body, timeout=30)
    if py.status != 200:
        import json

        assert (status, json.loads(data)) == (py.status, json.loads(py.data))
        assert len(stub.submitted) == before and not py.submitted
        return
    assert status == 200, data
    sub = stub.submitted[-1]
    assert _submission(sub["text"], sub["in"], sub["out"], sub["mk"], sub["parts"]) == \
        _python_submission(py.submitted[-1])


REPLY_CASES = {
    "reasoning-then-text": ({}, f"{M}{THINK}Two plus two.{END}{M}{TEXT}It is 4.{END}", "stop", False),
    "tool-call": ({"tools": [WEATHER]}, f"{M}{THINK}Need weather.{END}" + _call("get_weather", '{"city":"Paris"}'),
                  "stop", False),
    "two-calls-then-text": ({"tools": [WEATHER, TIME]},
                            _call("get_weather", '{"city":"Paris","days":3}') + _call("get_time", "{}")
                            + f"{M}{TEXT}Done.{END}", "stop", False),
    "forced-one": ({"tools": [WEATHER], "tool_choice": "required"}, f'{{"city":"Oslo"}}}}{END}', "stop", False),
    # a named function's call is the reply, which ends with it
    "forced-named": ({"tools": [WEATHER, TIME], "tool_choice": {"type": "function", "function": {
        "name": "get_weather"}}}, f'{{"city":"Oslo"}}}}{END}' + _call("get_time", "{}"), "stop", True),
    "parallel-off": ({"tools": [WEATHER], "parallel_tool_calls": False},
                     _call("get_weather", '{"city":"Rome"}') + _call("get_weather", '{"city":"Nice"}'), "stop", True),
    "cut-inside-a-call": ({"tools": [WEATHER]}, f'{M}get_weather{CALL}{{"name":"get_weather","args":{{"city":"Pa',
                          "length", False),
    "tool-error-and-raw-call": ({}, f"{M}<|content_tool_error|>boom{END}{M}<|content_invoke_tool_text|>do it{END}",
                                "stop", False),
    # the arguments end where their JSON value closes; what the model writes after it in the block drops
    "text-after-the-arguments": ({"tools": [WEATHER]}, f'{M}get_weather{CALL}{{"name":"get_weather","args":'
                                 f'{{"city":"Pa}}ris","n":[1,{{"a":2}}]}}}} then I said{END}', "stop", False),
    "forced-then-text": ({"tools": [WEATHER], "tool_choice": "required"}, f'{{"city":"Oslo"}}}} hm{END}', "stop",
                         False),
    "headerless": ({}, "just text, é and 中文", "stop", False),
    "header-without-kind": ({}, f"{M}hello{END}", "stop", False),
    # read past the stop token, as under ignore_eos: it closes its block as an end of message would
    "past-end-sampling": ({"tools": [WEATHER]}, f"{M}{TEXT}hi{STOP}{M}{TEXT}more{END}"
                          + _call("get_weather", '{"city":"Rome"}').replace(END, STOP), "stop", False),
    # tools sent with tool_choice none: a call the model writes anyway drops, as vLLM drops it
    "none-drops-calls": ({"tools": [WEATHER], "tool_choice": "none"},
                         f"{M}{TEXT}visible{END}" + _call("get_weather", '{"city":"Rome"}'), "stop", False),
    "spaces-before-the-arguments": ({"tools": [WEATHER]}, f'{M}get_weather{CALL}{{"name":"get_weather","args":'
                                    f'  \n {{"city":"Rome"}} }}{END}', "stop", False),
}


@pytest.mark.parametrize("case", sorted(REPLY_CASES))
def test_both_frontends_split_an_inkling_reply_alike(case):
    fields, reply, finish, ends_early = REPLY_CASES[case]
    body = _chat(**fields)
    stub = _GlmStub()
    stub.finish, stub.ends_early = finish, ends_early
    with _model_stack(MODEL, stub) as (port, _upload):
        for chunking, size in CHUNKINGS.items():
            stub.reply = _pieces(reply, size)
            for stream in (False, True):
                answer, outcomes = _rust_reply(port, stub, body, stream)
                for batch in (1, 2) if stream else (1,):
                    py = _python_answer("/v1/chat/completions", {**body, "stream": stream}, stub.reply, finish,
                                        batch=batch)
                    assert (answer, outcomes) == (_normalized(py.status, py.data, stream), py.outcomes), (
                        chunking, stream, batch)
