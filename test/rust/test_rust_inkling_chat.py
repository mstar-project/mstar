"""Inkling 2 chat on mstar-server (``InklingChat``, rust/server/src/adapters/inkling.rs).

Each chat goes to mstar-server over HTTP and the real bridge, as test_rust_glm_chat.py sends GLM's. A chat
reaches the backend as ``InklingChatAdapter`` builds it (the messages, tool fields and forced call), or is
refused with its 400 in OpenAI's error envelope. The reply comes back split into reasoning, content and tool
calls, whole and streamed, in every chunking of the model's bytes. Skipped unless the ``mstar_rust`` extension
is installed and the server binary is built."""
import json

import pytest

pytest.importorskip("mstar_rust")

from test_rust_frontend import BINARY, _model_stack
from test_rust_glm_chat import CHUNKINGS, SERVED, TIME, WEATHER, _folded, _GlmStub, _pieces, _rust_reply, _submission
from test_rust_openai_adapters import _post, _python_request

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, ChatLimits
from mstar.utils.client_errors import scrub_paths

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
    "required": _chat(tools=[WEATHER, TIME], tool_choice="required"),
    "required-one": _chat(tools=[WEATHER], tool_choice="required", parallel_tool_calls=False),
    # the request's own tools count, not a developer turn's
    "required-one-beside-a-developer-tool": {"model": MODEL, "messages": [
        {"role": "developer", "content": "French.", "tools": [TIME]}, {"role": "user", "content": "hi"}],
        "tools": [WEATHER], "tool_choice": "required"},
    "required-of-a-developer-tool": {"model": MODEL, "messages": [
        {"role": "developer", "content": "French.", "tools": [TIME]}, {"role": "user", "content": "hi"}],
        "tool_choice": "required"},
    "named": _chat(tools=[WEATHER, TIME], tool_choice={"type": "function", "function": {"name": "get_time"}}),
    "tool-choice-none": _chat(tools=[WEATHER], tool_choice="none"),
    "parallel-off": _chat(tools=[WEATHER], parallel_tool_calls=False),
    "template-kwargs": _chat(chat_template_kwargs={"reasoning_effort": "high"}),
    "stop-strings": _chat(stop=["END", "\n\n"]),
    # parts only the prompt reads, and a refusal, which it reads as text
    "prompt-parts": {"model": MODEL, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "input_text", "text": "a"}, {"text": "b"},
                                     {"type": None, "text": "c"}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "d"}, {"type": "refusal", "refusal": "No."},
                                          {"type": "refusal", "refusal": ""}]},
        {"role": "tool", "content": [{"type": "tool_error", "text": "e"}]}]},
    "unknown-part": {"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "file", "file": {"file_id": "f"}}]}]},
    # a developer turn's tools, which the prompt declares, and an open final turn
    "continued-with-developer-tools": {"model": MODEL, "messages": [
        {"role": "developer", "content": "French.", "tools": [TIME]}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Bonjour"}], "tools": [WEATHER], "continue_final_message": True},
    # refusals (stop's own are GLM's cases: the parsing is shared); a chat with two faults gets the first one the
    # adapter checks, stop before the tool fields
    "stop-before-tool-choice": _chat(tools=[WEATHER], tool_choice="any", stop=5),
    "tool-choice-any": _chat(tools=[WEATHER], tool_choice="any"),
    "parallel-not-a-bool": _chat(tools=[WEATHER], parallel_tool_calls="no"),
    "reply-prefix": _chat(reply_prefix=M),
    "forced-call": _chat(tools=[WEATHER], forced_call="get_weather"),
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
def test_an_inkling_chat_reaches_the_backend_as_the_adapter_builds_it(case, server, tmp_path):
    """Refused with ``InklingChatAdapter``'s 400 (paths scrubbed) in OpenAI's error envelope, or submitted as
    ``InklingChatAdapter`` builds it."""
    pytest.importorskip("pydantic")
    body = CASES[case]
    try:
        want = ADAPTER_REGISTRY[MODEL].chat_to_request(_python_request(body), tmp_path, ChatLimits.of(SERVED))
        refusal = None
    except ValueError as e:
        want, refusal = None, scrub_paths(str(e))
    port, _upload, stub = server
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


_DEVELOPER_TOOLS = [
    {"role": "developer", "content": "Use a clock.", "tools": [TIME]},
    {"role": "user", "content": "What time is it?"},
]
_CLOCK_REPLY = f"{M}{TEXT}visible{END}" + _call("get_time", "{}")

REPLY_CASES = {
    "reasoning-then-text": ({}, f"{M}{THINK}Two plus two.{END}{M}{TEXT}It is 4.{END}", "stop", False),
    "tool-call": ({"tools": [WEATHER]}, f"{M}{THINK}Need weather.{END}" + _call("get_weather", '{"city":"Paris"}'),
                  "stop", False),
    "two-calls-then-text": ({"tools": [WEATHER, TIME]},
                            _call("get_weather", '{"city":"Paris","days":3}') + _call("get_time", "{}")
                            + f"{M}{TEXT}Done.{END}", "stop", False),
    # a stop string after whole calls still finishes as "tool_calls", and the calls stay in it
    "two-calls-then-stop": ({"tools": [WEATHER, TIME], "stop": ["ne."]},
                            _call("get_weather", '{"city":"Paris","days":3}') + _call("get_time", "{}")
                            + f"{M}{TEXT}Done. More{END}", "stop", True),
    "two-calls-then-stop-included": ({"tools": [WEATHER, TIME], "stop": ["ne."],
                                      "include_stop_str_in_output": True},
                                     _call("get_weather", '{"city":"Paris","days":3}') + _call("get_time", "{}")
                                     + f"{M}{TEXT}Done. More{END}", "stop", True),
    "forced-one": ({"tools": [WEATHER], "tool_choice": "required"}, f'{{"city":"Oslo"}}}}{END}', "stop", False),
    # a named function's call is the reply, which ends with it
    "forced-named": ({"tools": [WEATHER, TIME], "tool_choice": {"type": "function", "function": {
        "name": "get_weather"}}}, f'{{"city":"Oslo"}}}}{END}' + _call("get_time", "{}"), "stop", True),
    "required-of-two": ({"tools": [WEATHER, TIME], "tool_choice": "required"},
                        f"{M}{THINK}Look it up.{END}" + _call("get_weather", '{"city":"Oslo"}'), "stop", False),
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
    "developer-auto": ({"messages": _DEVELOPER_TOOLS, "tool_choice": "auto"}, _CLOCK_REPLY, "stop", False),
    "developer-none": ({"messages": _DEVELOPER_TOOLS, "tool_choice": "none"}, _CLOCK_REPLY, "stop", False),
    "developer-none-empty": ({"messages": _DEVELOPER_TOOLS, "tool_choice": "none", "tools": []},
                             _CLOCK_REPLY, "stop", False),
    "none-drops-calls": ({"tools": [WEATHER], "tool_choice": "none"},
                         f"{M}{TEXT}visible{END}" + _call("get_weather", '{"city":"Rome"}'), "stop", False),
    "spaces-before-the-arguments": ({"tools": [WEATHER]}, f'{M}get_weather{CALL}{{"name":"get_weather","args":'
                                    f'  \n {{"city":"Rome"}} }}{END}', "stop", False),
}
_ROME = {"name": "get_weather", "arguments": '{"city":"Rome"}'}
_OSLO = {"name": "get_weather", "arguments": '{"city":"Oslo"}'}
_TWO_CALLS = [{"name": "get_weather", "arguments": '{"city":"Paris","days":3}'},
              {"name": "get_time", "arguments": "{}"}]
# name: (reasoning_content, content, tool_calls, finish_reason)
REPLY_EXPECTED = {
    "reasoning-then-text": ("Two plus two.", "It is 4.", [], "stop"),
    "tool-call": ("Need weather.", "", [{"name": "get_weather", "arguments": '{"city":"Paris"}'}], "tool_calls"),
    "two-calls-then-text": ("", "Done.", [{"name": "get_weather", "arguments": '{"city":"Paris","days":3}'},
                                          {"name": "get_time", "arguments": "{}"}], "tool_calls"),
    "two-calls-then-stop": ("", "Do", _TWO_CALLS, "tool_calls"),
    "two-calls-then-stop-included": ("", "Done.", _TWO_CALLS, "tool_calls"),
    "forced-one": ("", "", [_OSLO], "tool_calls"),
    "forced-named": ("", "", [_OSLO], "tool_calls"),
    "required-of-two": ("Look it up.", "", [_OSLO], "tool_calls"),
    "parallel-off": ("", "", [_ROME], "tool_calls"),
    "cut-inside-a-call": ("", "", [{"name": "get_weather", "arguments": '{"city":"Pa'}], "length"),
    "tool-error-and-raw-call": ("", "boomdo it", [], "stop"),
    "text-after-the-arguments": ("", "", [{"name": "get_weather", "arguments": '{"city":"Pa}ris","n":[1,{"a":2}]}'}],
                                 "tool_calls"),
    "forced-then-text": ("", "", [_OSLO], "tool_calls"),
    "headerless": ("", "just text, é and 中文", [], "stop"),
    "header-without-kind": ("", "hello", [], "stop"),
    "past-end-sampling": ("", "himore", [_ROME], "tool_calls"),
    "developer-auto": ("", "visible", [{"name": "get_time", "arguments": "{}"}], "tool_calls"),
    "developer-none": ("", "visible", [], "stop"),
    "developer-none-empty": ("", "visible", [], "stop"),
    "none-drops-calls": ("", "visible", [], "stop"),
    "spaces-before-the-arguments": ("", "", [_ROME], "tool_calls"),
}


@pytest.mark.parametrize("case", sorted(REPLY_CASES))
def test_mstar_server_splits_an_inkling_reply(case):
    """Each reply splits into the expected reasoning, content, tool calls and finish_reason, whole and streamed,
    in every chunking of the model's bytes."""
    fields, reply, finish, ends_early = REPLY_CASES[case]
    reasoning, content, calls, want_finish = REPLY_EXPECTED[case]
    body = _chat(**fields)
    stub = _GlmStub()
    stub.finish, stub.ends_early = finish, ends_early
    with _model_stack(MODEL, stub) as (port, _upload):
        for chunking, size in CHUNKINGS.items():
            stub.reply = _pieces(reply, size)
            for stream in (False, True):
                answer, outcomes = _rust_reply(port, stub, body, stream)
                assert outcomes == (["success"] if ends_early else []), (chunking, stream)
                status, payload = answer
                assert status == 200, (chunking, stream, payload)
                if stream:
                    assert _folded(answer)[1] == {"reasoning_content": reasoning, "content": content,
                                                  "tool_calls": calls, "finish_reason": want_finish,
                                                  "tail": ["[DONE]"]}, chunking
                    continue
                choice = payload["choices"][0]
                msg = choice["message"]
                assert msg.get("reasoning_content", "") == reasoning, chunking
                assert ("reasoning_content" in msg) == bool(reasoning), chunking
                assert msg["content"] == (None if not content and calls else content), chunking
                assert [c["function"] for c in msg.get("tool_calls", [])] == calls, chunking
                assert ("tool_calls" in msg) == bool(calls), chunking
                assert choice["finish_reason"] == want_finish, chunking


@pytest.mark.parametrize("only_image", [False, True])
def test_inkling_images_keep_their_order_and_stay_out_of_model_kwargs(tmp_path, only_image):
    from types import SimpleNamespace

    from test_rust_openai_adapters import PNG

    from mstar.api_server.rust_frontend import CHAT_TEMPLATE_ENV, chat_template_facts

    served = SimpleNamespace(prompt_limit=lambda: 8192, media=(SimpleNamespace(modality="image"),))
    adapter = ADAPTER_REGISTRY[MODEL]
    env = {CHAT_TEMPLATE_ENV: json.dumps(chat_template_facts(adapter, served))}
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
    upper = {"type": "image_url", "image_url": {"url": f"data:IMAGE/PNG;base64,{PNG}"}}
    parts = [image] if only_image else [image, {"type": "text", "text": "Compare."}, upper]
    body = _chat(messages=[{"role": "user", "content": parts}])
    want = adapter.chat_to_request(_python_request(body), tmp_path, ChatLimits.of(served))
    assert len(want.file_paths["image"]) == (1 if only_image else 2)
    assert PNG not in json.dumps(want.model_kwargs)
    assert want.model_kwargs["messages"][0]["content"][0] == {"type": "image"}
    stub = _GlmStub()
    with _model_stack(MODEL, stub, env) as (port, _upload):
        status, data = _post(port, "/v1/chat/completions", body, timeout=30)
        assert status == 200, data
        sub = stub.submitted[-1]
        assert len(sub["files"]["image"]) == len(want.file_paths["image"])
        assert _submission(sub["text"], sub["in"], sub["out"], sub["mk"], sub["parts"]) == _submission(
            want.text, want.input_modalities, want.output_modalities, want.model_kwargs, want.prompt_parts)


@pytest.mark.parametrize("bad", ["no-encoder", "empty-url", "audio", "tool", "bad-text", "bad-url"])
def test_refused_inkling_images_leave_no_uploads(tmp_path, bad):
    from pathlib import Path

    from test_rust_openai_adapters import PNG

    from mstar.api_server.rust_frontend import CHAT_TEMPLATE_ENV

    images = bad != "no-encoder"
    url = {"empty-url": "", "audio": "data:audio/wav;base64,AA=="}.get(bad, f"data:image/png;base64,{PNG}")
    parts = [{"type": "text", "text": "Describe."}, {"type": "image_url", "image_url": {"url": url}}]
    if bad == "bad-text":
        parts.append({"type": "text", "text": 1})
    if bad == "bad-url":
        parts.append({"type": "image_url", "image_url": "invalid"})
    body = _chat(messages=[{"role": "user", "content": parts}])
    if bad == "tool":
        body.update(tools=[WEATHER], parallel_tool_calls="invalid")
    with pytest.raises(ValueError):
        ADAPTER_REGISTRY[MODEL].chat_to_request(_python_request(body), tmp_path, ChatLimits(images=images))
    assert not list(tmp_path.iterdir())
    stub = _GlmStub()
    with _model_stack(MODEL, stub, {CHAT_TEMPLATE_ENV: json.dumps({"images": images})}) as (port, upload):
        status, data = _post(port, "/v1/chat/completions", body, timeout=30)
        assert status == 400, data
        assert not stub.submitted and not list(Path(upload).iterdir())
