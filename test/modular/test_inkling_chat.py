"""Inkling 2's chat reply parser (`inkling_chat.InklingReplyParser`) and its adapter's request side.

The parser cases are vLLM's (``tests/parser/engine/test_inkling.py``), each reply prefixed with the
``<|message_model|>`` that vLLM's prompt holds and Inkling writes itself on M*; every reply is also fed in every
chunking of 1, 2, 3, 7 and 64 characters, which must give the same split."""

import json

import pytest

from mstar.api_server.openai.inkling_chat import (
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
    TEXT,
    THINKING,
    TOOL_ERROR,
    TOOL_JSON,
    TOOL_TEXT,
    InklingReplyParser,
    forced_prefix,
)


def _tool_block(name: str, args: str) -> str:
    return f'{name}{TOOL_JSON}{{"name":"{name}","args":{args}}}{END_MESSAGE}'


def _split(reply: str, chunk: int | None = None, **kwargs):
    """The reasoning, content and calls (name, arguments) a parser makes of ``reply`` fed in ``chunk``-character
    pieces (whole when None), and the parser."""
    parser = InklingReplyParser(**kwargs)
    pieces = [reply] if chunk is None else [reply[i:i + chunk] for i in range(0, len(reply), chunk)]
    deltas = [d for piece in pieces for d in parser.feed(piece)] + parser.finish()
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    calls: dict[int, dict] = {}
    for d in deltas:
        for call in d.get("tool_calls", []):
            entry = calls.setdefault(call["index"], {"name": None, "arguments": "", "id": None})
            fn = call.get("function", {})
            if "name" in fn:
                assert entry["name"] is None, "a call's name goes out once"
                entry["name"], entry["id"] = fn["name"], call["id"]
            entry["arguments"] += fn.get("arguments", "")
    return reasoning, content, [calls[i] for i in sorted(calls)], parser


def _check(reply: str, **kwargs):
    """``_split`` whole, and the same split in every chunking."""
    whole = _split(reply, **kwargs)
    for chunk in (1, 2, 3, 7, 64):
        got = _split(reply, chunk, **kwargs)
        assert got[:2] == whole[:2], f"chunks of {chunk}"
        assert [(c["name"], c["arguments"]) for c in got[2]] == [(c["name"], c["arguments"]) for c in whole[2]]
    return whole


# -- vLLM's cases ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["", END_MESSAGE, END_SAMPLING])
def test_bare_text_after_model_opener(suffix):
    reasoning, content, calls, _ = _check(f"{MESSAGE_MODEL}hello world{suffix}")
    assert (reasoning, content, calls) == ("", "hello world", [])


def test_plain_text():
    assert _check(f"{MESSAGE_MODEL}{TEXT}hello world{END_MESSAGE}")[:3] == ("", "hello world", [])


def test_reasoning_text_tool():
    reasoning, content, calls, parser = _check(
        f"{MESSAGE_MODEL}{THINKING}I should check the weather.{END_MESSAGE}"
        f"{MESSAGE_MODEL}{TEXT}Let me check.{END_MESSAGE}"
        f"{MESSAGE_MODEL}" + _tool_block("get_weather", '{"city":"SF"}'))
    assert (reasoning, content) == ("I should check the weather.", "Let me check.")
    assert [c["name"] for c in calls] == ["get_weather"]
    assert json.loads(calls[0]["arguments"]) == {"city": "SF"}
    assert calls[0]["id"].startswith("call_")
    assert parser.finish_reason == "tool_calls" and not parser.cut_call


def test_tool_header_name_is_not_visible_content():
    _, content, calls, _ = _check(MESSAGE_MODEL + _tool_block("get_weather", '{"city":"SF"}'))
    assert content == "" and [c["name"] for c in calls] == ["get_weather"]


def test_parallel_tool_calls():
    _, _, calls, _ = _check(MESSAGE_MODEL + _tool_block("a", "{}") + MESSAGE_MODEL + _tool_block("b", '{"x":[1,2]}'))
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [("a", {}), ("b", {"x": [1, 2]})]


def test_nested_args():
    args = '{"q":{"deep":{"list":[{"k":"v"}]}},"s":"a}b"}'
    _, _, calls, _ = _check(MESSAGE_MODEL + _tool_block("f", args))
    assert calls[0]["arguments"] == args, "the arguments as the model wrote them"


def test_invoke_tool_text_is_visible_text():
    assert _check(f"{MESSAGE_MODEL}{TOOL_TEXT}do something{END_MESSAGE}")[:3] == ("", "do something", [])


def test_tool_error_is_visible_text():
    assert _check(f"{MESSAGE_MODEL}{TOOL_ERROR}boom{END_MESSAGE}")[:3] == ("", "boom", [])


def test_end_sampling_closes_blocks():
    reply = f"{MESSAGE_MODEL}{THINKING}hm{END_MESSAGE}{MESSAGE_MODEL}{TEXT}hi{END_SAMPLING}"
    reasoning, content, _, parser = _check(reply)
    assert (reasoning, content) == ("hm", "hi")
    assert not parser.done, "the engine ends the request at its stop token"


def test_the_reply_reads_on_past_end_sampling():
    """Under ``ignore_eos`` the engine samples past the stop token, and the reply reads on, as vLLM's does: the
    stop token closes its block as an end of message would."""
    reply = (f"{MESSAGE_MODEL}{TEXT}hi{END_SAMPLING}{MESSAGE_MODEL}{THINKING}more{END_MESSAGE}"
             + MESSAGE_MODEL + _tool_block("f", '{"a":1}').replace(END_MESSAGE, END_SAMPLING) + "tail")
    reasoning, content, calls, parser = _check(reply)
    assert (reasoning, content) == ("more", "hitail")
    assert [(c["name"], c["arguments"]) for c in calls] == [("f", '{"a":1}')] and parser.finish_reason == "tool_calls"


def test_tool_choice_none_non_streaming():
    """vLLM's: with tools sent and ``tool_choice: "none"``, a call block drops."""
    reply = (f"{MESSAGE_MODEL}{THINKING}plan{END_MESSAGE}{MESSAGE_MODEL}{TEXT}visible{END_MESSAGE}"
             + MESSAGE_MODEL + _tool_block("f", '{"a":1}'))
    reasoning, content, calls, parser = _check(reply, calls=False)
    assert (reasoning, content, calls) == ("plan", "visible", []) and parser.finish_reason == "stop"


def test_tool_choice_none_streaming():
    reply = f"{MESSAGE_MODEL}{TEXT}visible{END_MESSAGE}{MESSAGE_MODEL}" + _tool_block("f", '{"a":1}')
    assert _check(reply, calls=False)[1:3] == ("visible", [])
    # cut off inside the dropped call: nothing of it either
    assert _check(f'{MESSAGE_MODEL}{TOOL_JSON}{{"name":"f","args":{{"a"', calls=False)[1:3] == ("", [])


def test_multiple_reasoning_blocks_concatenate():
    reasoning, content, _, _ = _check(
        f"{MESSAGE_MODEL}{THINKING}one{END_MESSAGE}{MESSAGE_MODEL}{TEXT}mid{END_MESSAGE}"
        f"{MESSAGE_MODEL}{THINKING}two{END_MESSAGE}")
    assert (reasoning, content) == ("onetwo", "mid")


def test_text_after_tool_call():
    _, content, calls, _ = _check(MESSAGE_MODEL + _tool_block("f", "{}") + f"{MESSAGE_MODEL}{TEXT}done{END_MESSAGE}")
    assert [c["name"] for c in calls] == ["f"] and content == "done"


def test_incomplete_tool_call_at_eos():
    """Cut off inside the arguments: the call as far as it got, and no ``tool_calls`` finish."""
    _, _, calls, parser = _check(f'{MESSAGE_MODEL}{TOOL_JSON}{{"name":"d","args":{{"k":"v"')
    assert [(c["name"], c["arguments"]) for c in calls] == [("d", '{"k":"v"')]
    assert parser.cut_call and parser.finish_reason == "stop"


def test_prose_marker_is_structural():
    assert _check(f"{MESSAGE_MODEL}{TEXT}see {TEXT} token{END_MESSAGE}")[1] == "see  token"


# -- M*'s cases -----------------------------------------------------------------------------------------------


def test_text_without_any_header_is_content():
    assert _check("just text")[:3] == ("", "just text", [])


def test_a_call_that_never_reaches_its_arguments_is_content():
    _, content, calls, parser = _check(f'{MESSAGE_MODEL}{TOOL_JSON}{{"nam')
    assert (content, calls, parser.cut_call) == ('{"nam', [], False)
    _, content, calls, _ = _check(f"{MESSAGE_MODEL}{TOOL_JSON}not json{END_MESSAGE}")
    assert (content, calls) == ("not json", [])


def test_arguments_stream_as_written():
    """The arguments go out in pieces that are each a prefix-extension of what the model wrote; the payload's
    closing brace never does."""
    args = '{"city":"San Francisco","days":3}'
    parser = InklingReplyParser()
    reply = MESSAGE_MODEL + _tool_block("get_weather", args)
    pieces = []
    for ch in reply:
        for d in parser.feed(ch):
            for call in d.get("tool_calls", []):
                pieces.append(call["function"].get("arguments", ""))
    for d in parser.finish():
        for call in d.get("tool_calls", []):
            pieces.append(call["function"]["arguments"])
    assert "".join(pieces) == args
    assert len([p for p in pieces if p]) > 3, "the arguments stream, not one piece at the end"


def test_what_follows_the_arguments_value_drops():
    """The arguments end where their JSON value closes (as vLLM carves them): text the model writes after it,
    before the block's end, never reaches them."""
    reply = f'{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args":{{"a":"x}}","b":[1,{{"c":2}}]}}}} then more{END_MESSAGE}'
    _, content, calls, parser = _check(reply)
    assert (content, [(c["name"], c["arguments"]) for c in calls]) == ("", [("f", '{"a":"x}","b":[1,{"c":2}]}')])
    assert parser.finish_reason == "tool_calls"
    _, _, calls, _ = _check(f'{{"city":"Oslo"}}}} and then I said{END_MESSAGE}', forced_call="get_weather")
    assert calls[0]["arguments"] == '{"city":"Oslo"}'


def test_whitespace_before_the_arguments_is_not_theirs():
    """Spaces after ``"args":`` are not the arguments', however the reply is cut into pieces."""
    _, _, calls, _ = _check(f'{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args":  \n {{"a": 1}} }}{END_MESSAGE}')
    assert calls[0]["arguments"] == '{"a": 1}'
    _, _, calls, _ = _check(f'  {{"city":"Oslo"}}}}{END_MESSAGE}', forced_call="get_weather")
    assert calls[0]["arguments"] == '{"city":"Oslo"}'
    assert _check(f'{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args": 5 }}{END_MESSAGE}')[2][0]["arguments"] == "5"


def test_a_payload_that_never_reaches_its_arguments_stays_text():
    """A call whose name never closes is text, and searching it stops past a bound."""
    payload = '{"name":"' + "x" * 3000
    _, content, calls, parser = _split(f"{MESSAGE_MODEL}{TOOL_JSON}{payload}{END_MESSAGE}", 7)
    assert (content, calls) == (payload, []) and parser._headless
    # a head that ends past the bound is text in every chunking, whole too
    long_head = '{"name":"' + "y" * 1100 + '","args":{}}'
    assert _check(f"{MESSAGE_MODEL}{TOOL_JSON}{long_head}{END_MESSAGE}")[1:3] == (long_head, [])


def test_a_forced_call_begins_inside_its_arguments():
    _, content, calls, parser = _check(f'{{"city":"Paris"}}}}{END_MESSAGE}', forced_call="get_weather")
    assert content == "" and [(c["name"], c["arguments"]) for c in calls] == [("get_weather", '{"city":"Paris"}')]
    assert parser.finish_reason == "tool_calls"
    assert forced_prefix("get_weather") == f'{MESSAGE_MODEL}get_weather{TOOL_JSON}{{"name":"get_weather","args":'


def test_single_call_ends_the_reply_at_its_first_call():
    reply = MESSAGE_MODEL + _tool_block("a", "{}") + MESSAGE_MODEL + _tool_block("b", "{}")
    _, _, calls, parser = _check(reply, single_call=True)
    assert [c["name"] for c in calls] == ["a"] and parser.done


def test_reasoning_reads_the_open_block():
    parser = InklingReplyParser()
    parser.feed(f"{MESSAGE_MODEL}{THINKING}thinking")
    assert parser.reasoning
    parser.feed(f"{END_MESSAGE}{MESSAGE_MODEL}{TEXT}answer")
    assert not parser.reasoning


def test_a_split_marker_is_held_back():
    parser = InklingReplyParser()
    assert parser.feed(f"{MESSAGE_MODEL}{TEXT}hello <|end_mes") == [{"content": "hello "}]
    assert parser.feed("sage|>") == []
    assert parser.finish() == []


# -- the adapter's request side -------------------------------------------------------------------------------


def _chat(**body):
    from mstar.api_server.openai.protocol import ChatCompletionRequest

    return ChatCompletionRequest(model="inkling2_mini", **body)


WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}
TIME = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}


def test_the_adapter_sends_the_turns_and_tools_to_the_template(tmp_path):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    adapter = ADAPTER_REGISTRY["inkling2_mini"]
    req = _chat(messages=[
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
    ], tools=[WEATHER])
    mk = adapter.chat_to_request(req, tmp_path).model_kwargs
    assert [m["role"] for m in mk["messages"]] == ["system", "user", "assistant", "tool"]
    assert mk["tools"] == [WEATHER] and "reply_prefix" not in mk


@pytest.mark.parametrize("choice,forced", [
    ("required", "get_weather"), ({"type": "function", "function": {"name": "get_weather"}}, "get_weather"),
])
def test_a_forced_call_opens_the_reply(tmp_path, choice, forced):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    adapter = ADAPTER_REGISTRY["inkling2_mini"]
    req = _chat(messages=[{"role": "user", "content": "Weather?"}], tools=[WEATHER], tool_choice=choice)
    assert adapter.chat_to_request(req, tmp_path).model_kwargs["reply_prefix"] == forced_prefix(forced)
    parser = adapter.make_output_parser(req)
    assert parser.feed('{"city":"Oslo"}}' + END_MESSAGE)[0]["tool_calls"][0]["function"]["name"] == forced


@pytest.mark.parametrize("body,error", [
    ({"tools": [WEATHER, TIME], "tool_choice": "required"}, "takes one tool"),
    ({"tool_choice": "required"}, "needs tools"),
    ({"tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "nope"}}}, "names no function"),
    ({"tools": [WEATHER], "tool_choice": "sometimes"}, "tool_choice takes"),
    ({"tools": [WEATHER], "parallel_tool_calls": "no"}, "must be a boolean"),
])
def test_the_adapter_refuses_what_it_cannot_serve(tmp_path, body, error):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    with pytest.raises(ValueError, match=error):
        ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(
            _chat(messages=[{"role": "user", "content": "hi"}], **body), tmp_path)


def test_tool_choice_none_keeps_the_tools_out_of_the_prompt(tmp_path):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    req = _chat(messages=[{"role": "user", "content": "hi"}], tools=[WEATHER], tool_choice="none")
    assert "tools" not in ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(req, tmp_path).model_kwargs


def _png_url() -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_an_image_goes_to_the_template_as_its_placeholder_and_to_intake_as_a_file(tmp_path):
    """Each image part becomes the empty item the template writes the image token for, in its place among the
    turn's text, and its bytes a saved file: the data URL never reaches the template."""
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    req = _chat(messages=[{"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": _png_url()}},
        {"type": "text", "text": "One word."},
    ]}], tools=[WEATHER])
    args = ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(req, tmp_path)
    assert args.model_kwargs["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, {"type": "image", "image": ""},
        {"type": "text", "text": "One word."},
    ]}]
    assert len(args.file_paths["image"]) == 1 and args.input_modalities.count("image") == 1
    # an image alone is a prompt too
    alone = _chat(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _png_url()}}]}])
    assert ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(alone, tmp_path).model_kwargs["messages"][0][
        "content"] == [{"type": "image", "image": ""}]


def test_audio_is_refused_and_its_upload_removed(tmp_path):
    import base64

    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    wav = base64.b64encode(b"RIFF" + b"\0" * 40).decode()
    req = _chat(messages=[{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}},
    ]}])
    with pytest.raises(ValueError, match="takes text and image only"):
        ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(req, tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("body,error", [
    ({"tools": [WEATHER], "tool_choice": "any"}, "tool_choice takes"),
    ({"max_tokens": 0}, "at least 1"),
    ({"reply_prefix": "x"}, "reply_prefix is not served"),
])
def test_a_chat_refused_after_its_image_is_saved_leaves_no_upload(tmp_path, body, error):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    req = _chat(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _png_url()}}]}],
                **body)
    with pytest.raises(ValueError, match=error):
        ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(req, tmp_path)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_an_image_outside_a_user_or_tool_turn_is_refused(tmp_path):
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY

    req = _chat(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": [
        {"type": "image_url", "image_url": {"url": _png_url()}}]}, {"role": "user", "content": "and?"}])
    with pytest.raises(ValueError, match="images go in user and tool turns; this chat has one in a turn of role "
                                         "assistant"):
        ADAPTER_REGISTRY["inkling2_mini"].chat_to_request(req, tmp_path)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))
