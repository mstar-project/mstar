"""OpenAI's /v1/responses, stateless, on the GLM chat path: input items
translate onto the chat adapter, and the reply comes back as a response
object or its event stream."""

import json
import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_anthropic_messages import _Chunk, _events, _StubAPI, _usage_chunks  # noqa: E402


@pytest.fixture
def client_and_stub(monkeypatch):
    import mstar.api_server

    fake_ep = types.ModuleType("mstar.api_server.entrypoint")
    stub = _StubAPI("glm5_next")
    fake_ep.api_server = stub
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", fake_ep)
    monkeypatch.setattr(mstar.api_server, "entrypoint", fake_ep, raising=False)

    from mstar.api_server.openai.router import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app), stub


SHELL = {"type": "function", "name": "shell", "description": "Run a command", "strict": False,
         "parameters": {"type": "object", "properties": {"command": {"type": "array", "items": {"type": "string"}},
                                                         "workdir": {"type": "string"}}}}
CALL = (b"<tool_call>shell<arg_key>command</arg_key><arg_value>[\"ls\", \"-a\"]</arg_value>"
        b"<arg_key>workdir</arg_key><arg_value>/repo</arg_value></tool_call>")


def _codex(**kw):
    """A request as Codex sends one."""
    return {"model": "glm-5.3", "instructions": "You are a coding agent.", "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list the repo"}]}],
        "tools": [SHELL], "tool_choice": "auto", "parallel_tool_calls": False, "store": False, "stream": False,
        "reasoning": {"effort": "medium", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "conv-1", "client_metadata": {"session_id": "s1"}, **kw}


def _limits():
    """A served GLM's limits: its prompt limit caps what a request lists."""
    from mstar.api_server.openai.adapters import ChatLimits

    return ChatLimits(4096)


def _to_chat(body, efforts=()):
    """``serving_responses.to_chat_request`` under a served GLM's limits."""
    from mstar.api_server.openai import serving_responses

    return serving_responses.to_chat_request(body, efforts, _limits())


def test_input_items_translate_onto_the_chat_template():
    from mstar.api_server.openai import adapters

    req = _to_chat(_codex(input=[
        {"type": "message", "role": "developer", "content": "Prefer rg."},
        {"role": "user", "content": "list the repo"},
        {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "ls it"}]},
        {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": '{"command": ["ls"]}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "a.py\nb.py"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Two files."}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "and hidden ones?"}]},
    ], max_output_tokens=900), ("low", "high", "max"))
    msgs = [m.model_dump(exclude_none=True) for m in req.messages]
    assert msgs == [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "developer", "content": "Prefer rg."},
        {"role": "user", "content": "list the repo"},
        {"role": "assistant", "reasoning_content": "ls it", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": '{"command": ["ls"]}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "a.py\nb.py"},
        {"role": "assistant", "content": "Two files."},
        {"role": "user", "content": "and hidden ones?"},
    ]
    extra = req.model_extra
    assert extra["tools"] == [{"type": "function", "function": {
        "name": "shell", "parameters": SHELL["parameters"], "description": "Run a command"}}]
    assert extra["parallel_tool_calls"] is False and extra["reasoning_effort"] == "high"
    assert req.max_tokens == 900 and "prompt_cache_key" not in extra and "client_metadata" not in extra
    levels = ("low", "high", "max")
    assert _to_chat(_codex(prefix_cache=False), levels).model_extra["prefix_cache"] is False
    with pytest.raises(ValueError, match="prefix_cache"):
        _to_chat(_codex(prefix_cache=0), levels)
    # the GLM template takes it as it is: tool results, calls, reasoning
    mk = adapters.get_adapter("glm5_next").chat_to_request(req, "/nonexistent", _limits()).model_kwargs
    assert [m["role"] for m in mk["messages"]] == ["system", "system", "user", "assistant", "tool", "assistant", "user"]
    # a call's arguments as the client's text, which the renderer reads (multimodal.glm_messages)
    assert mk["messages"][3]["tool_calls"][0]["function"]["arguments"] == '{"command": ["ls"]}'


@pytest.mark.parametrize("effort, glm52, glm53", [
    ("minimal", "high", "low"), ("low", "high", "low"), ("medium", "high", "high"),
    ("high", "high", "high"), ("xhigh", "max", "max"),
])
def test_reasoning_effort_maps_onto_each_templates_levels(effort, glm52, glm53):
    from mstar.api_server.openai import adapters

    for model, want in (("glm52", glm52), ("glm5_next", glm53)):
        req = _to_chat(_codex(reasoning={"effort": effort}),
                                                adapters.get_adapter(model).reasoning_efforts)
        assert req.model_extra["reasoning_effort"] == want


def test_effort_none_turns_thinking_off_where_the_model_can(client_and_stub):
    req = _to_chat(_codex(reasoning={"effort": "none"}), ("high", "max"))
    assert req.model_extra["enable_thinking"] is False
    client, _ = client_and_stub  # GLM-5.3 always reasons
    r = client.post("/v1/responses", json=_codex(reasoning={"effort": "none"}))
    assert r.status_code == 400 and "always reasons" in r.json()["error"]["message"]


@pytest.mark.parametrize("field, message", [
    ({"previous_response_id": "resp_1"}, "previous_response_id"),
    ({"store": True}, "store"),
    ({"background": True}, "background"),
    ({"conversation": "conv_1"}, "conversation"),
    ({"tools": [{"type": "web_search"}]}, "web_search"),
    ({"tools": [{"type": "custom", "name": "apply_patch"}]}, "custom"),
    ({"tools": [dict(SHELL, strict=True)]}, "strict"),
    ({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:"}]}]},
     "the last user message sends an image, and this model can't view images"),
    ({"input": [{"role": "developer", "content": [{"type": "input_image", "image_url": "data:"}]},
                {"role": "user", "content": "go"}]}, "takes text parts only; got 'input_image' (the model reads text)"),
    ({"text": {"format": {"type": "json_schema", "name": "x", "schema": {}}}}, "constrained decoding"),
    ({"text": "json"}, "constrained decoding"),
    ({"text": {"format": "json_object"}}, "constrained decoding"),
    ({"reasoning": {"effort": "high", "summary": "detailed"}}, "summary"),
    ({"include": ["message.output_text.logprobs"]}, "include"),
    ({"input": [{"type": "item_reference", "id": "msg_1"}]}, "item_reference"),
    ({"input": [{"type": "reasoning", "summary": [], "encrypted_content": "gAAA"},
                {"role": "user", "content": "go"}]}, "encrypted_content"),
    ({"input": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Sure"}]}, "assistant turn"),
    ({"truncation": "auto"}, "truncation"),
    ({"seed": 3}, "seed"),
    ({"tool_choice": {"type": "file_search"}}, "tool_choice"),
    # the caps, the stub's prompt limit
    ({"input": [{"role": "user", "content": "hi"}] * 4097}, "at most 4096 items"),
    ({"max_output_tokens": True}, "max_output_tokens must be a number, not a boolean; got True"),
    ({"input": [{"type": "reasoning", "content": 5}, {"role": "user", "content": "go"}]},
     "a reasoning item's content and summary are text parts"),
    ({"input": [{"type": "reasoning", "summary": "plan"}, {"role": "user", "content": "go"}]},
     "a reasoning item's content and summary are text parts"),
    ({"tools": [SHELL] * 4097}, "at most 4096 tools"),
    ({"input": [{"role": "user", "content": [{"type": "input_text", "text": "x"}] * 4097}]},
     "at most 4096 content parts"),
])
def test_what_needs_state_or_a_server_tool_is_a_400(client_and_stub, field, message):
    client, stub = client_and_stub
    r = client.post("/v1/responses", json=_codex(**field))
    assert r.status_code == 400 and stub.last_submit is None
    assert message in r.json()["error"]["message"] and r.json()["error"]["type"] == "invalid_request_error"


IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,iVBO", "detail": "high"}
FILE = {"type": "input_file", "file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"}
IMAGE_REMOVED = "[image removed: this model can't view images]"
DOCUMENT_REMOVED = "[document removed: this model can't read documents]"


def test_an_image_or_a_file_past_the_question_reads_as_a_placeholder(client_and_stub):
    """In an earlier user message, or in a call's output (Codex's ``view_image``, the last item too), an image
    or a file reaches the model as a placeholder saying it can't see it; in the last user message, it is a 400."""
    view = {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": '{"path": "chart.png"}'}
    levels = ("low", "high", "max")
    req = _to_chat(_codex(input=[
        {"role": "user", "content": [{"type": "input_text", "text": "what is this? "}, IMAGE, FILE]},
        view, {"type": "function_call_output", "call_id": "c1", "output": [IMAGE, FILE]},
    ]), levels)
    msgs = [m.model_dump(exclude_none=True) for m in req.messages]
    assert msgs[1] == {"role": "user", "content": f"what is this? {IMAGE_REMOVED}{DOCUMENT_REMOVED}"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": IMAGE_REMOVED + DOCUMENT_REMOVED}
    for media, kind in ((IMAGE, "an image, and this model can't view"), (FILE, "a document, and this model "
                                                                        "can't read")):
        with pytest.raises(ValueError, match=f"^the last user message sends {kind}"):
            _to_chat(_codex(input=[{"role": "user", "content": "hi"}, {"role": "user", "content": [media]}]), levels)
    # over HTTP: the session goes on, and the model sees the placeholder
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>A chart.", 4))
    r = client.post("/v1/responses", json=_codex(input=[
        {"role": "user", "content": "look at chart.png"}, view,
        {"type": "function_call_output", "call_id": "c1", "output": [IMAGE]}]))
    assert r.status_code == 200, r.text
    assert IMAGE_REMOVED in json.dumps(stub.last_submit["model_kwargs"]["messages"])


def test_a_reply_is_a_response_with_reasoning_message_and_call(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"List ", 2), (b"it.</think>", 2), (b"Listing.", 2), (CALL, 20))
    r = client.post("/v1/responses", json=_codex())
    assert r.status_code == 200
    resp = r.json()
    assert resp["object"] == "response" and resp["status"] == "completed" and resp["model"] == "glm5_next"
    assert resp["store"] is False and resp["error"] is None and resp["incomplete_details"] is None
    reasoning, message, call = resp["output"]
    assert reasoning["type"] == "reasoning" and reasoning["summary"] == []
    assert reasoning["content"] == [{"type": "reasoning_text", "text": "List it."}]
    assert message["type"] == "message" and message["role"] == "assistant" and message["status"] == "completed"
    assert message["content"] == [{"type": "output_text", "text": "Listing.", "annotations": [], "logprobs": []}]
    assert call["type"] == "function_call" and call["name"] == "shell" and call["status"] == "completed"
    assert call["call_id"].startswith("call_") and call["id"].startswith("fc")
    assert json.loads(call["arguments"]) == {"command": ["ls", "-a"], "workdir": "/repo"}
    assert resp["usage"] == {"input_tokens": 11, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 26,
                             "output_tokens_details": {"reasoning_tokens": 4}, "total_tokens": 37}
    # one call (parallel_tool_calls false) and the effort reach the request
    mk = stub.last_submit["model_kwargs"]
    assert mk["chat_template_kwargs"] == {"reasoning_effort": "high"} and "parallel_tool_calls" not in mk


def test_a_reply_cut_off_by_max_output_tokens_is_incomplete(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (CALL[:70], 7), finish="length")
    resp = client.post("/v1/responses", json=_codex(max_output_tokens=9)).json()
    assert resp["status"] == "incomplete" and resp["incomplete_details"] == {"reason": "max_output_tokens"}
    call = resp["output"][-1]
    assert call["status"] == "incomplete" and call["arguments"] == '{"command": ["ls", "-a"]'[:len(call["arguments"])]


@pytest.mark.parametrize("stream", [False, True])
def test_a_reply_the_model_ended_inside_a_calls_arguments_is_incomplete(client_and_stub, stream):
    """EOS inside the arguments: the call is not whole, so neither it nor the
    response is completed, though the budget did not cut it."""
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>", 2), (CALL[:70], 7), finish="stop")
    r = client.post("/v1/responses", json=_codex(stream=stream))
    if stream:
        events = _events(r.text)
        assert events[-1]["type"] == "response.incomplete"
        (done,) = [e for e in events if e["type"] == "response.output_item.done" and e["item"]["type"] ==
                   "function_call"]
        assert done["item"]["status"] == "incomplete"
        resp = events[-1]["response"]
    else:
        resp = r.json()
    assert (resp["status"], resp["incomplete_details"], resp["output"][-1]["status"]) == (
        "incomplete", None, "incomplete")
    arguments = resp["output"][-1]["arguments"]
    assert arguments and arguments == '{"command": ["ls", "-a"]'[:len(arguments)]


def test_the_stream_is_the_responses_event_sequence(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"List ", 2), (b"it.</think>", 2), (b"Listing.", 2), (CALL[:50], 8),
                                     (CALL[50:], 12))
    r = client.post("/v1/responses", json=_codex(stream=True))
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    kinds = [e["type"] for e in events]
    # OpenAI's opening: created, then in_progress, each with the response in progress
    assert kinds[:2] == ["response.created", "response.in_progress"] and kinds[-1] == "response.completed"
    assert all(e["response"]["status"] == "in_progress" and e["response"]["output"] == [] for e in events[:2])
    added = [e for e in events if e["type"] == "response.output_item.added"]
    done = [e for e in events if e["type"] == "response.output_item.done"]
    assert [e["item"]["type"] for e in added] == ["reasoning", "message", "function_call"]
    assert [e["item"].get("content") for e in added] == [[], [], None]
    assert [e["output_index"] for e in done] == [0, 1, 2]
    # each item is done before the next is added
    assert kinds.index("response.output_item.done") < [i for i, k in enumerate(kinds)
                                                       if k == "response.output_item.added"][1]
    assert "".join(e["delta"] for e in events if e["type"] == "response.reasoning_text.delta") == "List it."
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "Listing."
    args = "".join(e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta")
    (args_done,) = [e for e in events if e["type"] == "response.function_call_arguments.done"]
    assert args == args_done["arguments"] and json.loads(args)["workdir"] == "/repo"
    assert [e["part"]["type"] for e in events if e["type"] == "response.content_part.added"] == [
        "reasoning_text", "output_text"]
    final = events[-1]["response"]
    assert final["status"] == "completed" and [i["status"] for i in final["output"]] == ["completed"] * 3
    assert final["output"] == [e["item"] for e in done] and final["usage"]["output_tokens"] == 26
    # the terminal event's usage is whole, as a strict Responses schema reads it
    assert final["usage"]["input_tokens_details"] == {"cached_tokens": 0}


def test_a_stream_reports_a_failure_as_response_failed(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = [_Chunk("text", b"Hm", num_tokens=1, prompt_tokens=3),
                        _Chunk("error", b"worker died", {"status": 500})]
    events = _events(client.post("/v1/responses", json=_codex(stream=True)).text)
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["error"] == {"code": "server_error", "message": "worker died"}
    assert stub.aborted == []


def test_a_stream_the_engine_refuses_answers_with_its_status(client_and_stub):
    client, stub = client_and_stub
    stub.next_chunks = [_Chunk("error", b"prompt too long", {"status": 400})]
    r = client.post("/v1/responses", json=_codex(stream=True))
    assert r.status_code == 400 and r.json()["error"]["message"] == "prompt too long"
    assert stub.aborted == []


@pytest.mark.parametrize("stream", [False, True])
def test_the_model_field_picks_a_lora_adapter_as_on_chat(client_and_stub, stream):
    from mstar.api_server.served_models import ServedModels

    client, stub = client_and_stub
    stub.served_models = ServedModels(base=["glm5_next"], digests={"sql": b"\x01" * 32})
    stub.next_chunks = _usage_chunks((b"Hm.</think>Hi.", 3))
    r = client.post("/v1/responses", json=_codex(model="sql", stream=stream))
    assert stub.last_submit["model_kwargs"]["lora_adapter"] == "sql"
    response = _events(r.text)[-1]["response"] if stream else r.json()
    assert response["model"] == "sql"
    r = client.post("/v1/responses", json=_codex(model="nope"))
    assert r.status_code == 400 and "unknown LoRA adapter" in r.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_keeps_integers_within_64_bits_whole_and_refuses_larger(client_and_stub, stream):
    """mstar-server reads JSON integers into 64 bits, so both frontends echo those
    whole (a tool schema may name a large bound) and refuse larger ones, in the
    same words (test_rust_responses.py)."""
    client, stub = client_and_stub
    stub.next_chunks = _usage_chunks((b"Hm.</think>Hi.", 3))
    big, small = 12345678901234567891, -9223372036854775807  # past 2**63 and float's 53 bits, no powers of two
    tool = {**SHELL, "parameters": {"type": "object", "properties": {"n": {"type": "integer", "maximum": big}}}}
    r = client.post("/v1/responses", json=_codex(tools=[tool], metadata={"n": small}, stream=stream))
    response = _events(r.text)[-1]["response"] if stream else r.json()
    assert response["status"] == "completed" and response["metadata"] == {"n": small}
    assert response["tools"][0]["parameters"]["properties"]["n"]["maximum"] == big
    for past in ("18446744073709551617", "-9223372036854775809"):
        r = client.post("/v1/responses", content=f'{{"model": "m", "input": "hi", "metadata": {{"n": {past}}}}}',
                        headers={"content-type": "application/json"})
        assert (r.status_code, r.json()["error"]["message"]) == (
            400, f"the request body is not JSON: {past} is out of range")


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_a_number_json_does_not_have_is_a_400(client_and_stub, number):
    client, stub = client_and_stub
    r = client.post("/v1/responses", content=f'{{"model": "m", "input": "hi", "metadata": {{"n": {number}}}}}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 400 and "not JSON" in r.json()["error"]["message"]
    assert stub.last_submit is None


def test_a_body_nested_past_the_decoders_depth_is_a_400(client_and_stub):
    client, stub = client_and_stub
    r = client.post("/v1/responses", content='{"input": ' + "[" * 100_000, headers={"content-type": "application/json"})
    assert r.status_code == 400 and "nests too deeply" in r.json()["error"]["message"]
    assert stub.last_submit is None


def test_a_model_without_the_api_is_a_404(client_and_stub):
    client, stub = client_and_stub
    stub.model_name = "bagel"
    assert client.post("/v1/responses", json=_codex()).status_code == 404
