"""Anthropic's ``POST /v1/messages`` (and ``/v1/messages/count_tokens``),
translated onto the chat path: the request becomes a chat request for the
model's adapter, and its ``reply`` events come back as a message or its
server-sent events. What the model cannot serve is a 400, not dropped: an
image or a document in the last user message, server tools, a client tool's
``strict`` schema, redacted thinking, a final assistant turn (prefill) and
unknown fields. ``metadata`` and a block's ``cache_control`` are hints and
drop.

Where the APIs differ:

* An image or a document in an earlier turn or a tool result reads as a
  placeholder that says the model can't see it (``reply.media_text``), so a
  session goes on after Claude Code reads a PNG.

* ``thinking`` absent leaves the model's default, where Anthropic does not
  think unless asked. ``budget_tokens`` is checked as Anthropic checks it but
  not enforced. ``output_config.effort`` picks the template's reasoning level.
* ``context_management`` is served for keeping every thinking block, which the
  template is told to do; other edits are a 400.
* A system message between turns goes to the template where it is.
* Deferred tools (``defer_loading``) and the ``tool_reference`` blocks a tool
  search returns go to the template, which lists a deferred tool once a result
  references it (both GLM templates do). A result that mixes references with
  text is a tool turn per run of each, so its references still expand.
* A reply's ``thinking`` block carries an empty ``signature`` (a stream's ends
  in a ``signature_delta`` of one): the reasoning is not signed, and a past
  turn's thinking is read whatever its signature. ``thinking.display``
  ``omitted`` sends the blocks empty; ``summarized`` and ``updates`` send the
  reasoning whole, as nothing summarizes it.
* A call the reply ended inside, by ``max_tokens`` or the model, is left out
  of the message and the stream, which holds a ``tool_use`` block until its
  call is whole: a client would run what it has of it. While it holds one, a
  ``ping`` event goes out each ``PING_EVERY_S`` seconds of silence, so a long
  call (a file the model writes) is not a silence a proxy or an idle watchdog
  cuts.
* Stop sequences match the answer's text, not the thinking or a call's input.
  One that ends the reply is its ``stop_reason``, after a whole call too.
"""

from __future__ import annotations

import asyncio
import json
import re
import time

from mstar.api_server.openai import glm_chat, reply
from mstar.api_server.openai._util import RawJSON, rid, sse
from mstar.api_server.openai.adapters import ChatLimits, check_stop_strings
from mstar.api_server.openai.protocol import ChatCompletionRequest
from mstar.utils.threads import ThreadPool

# count_tokens renders and tokenizes on these threads, on either frontend, as many
# at once as mstar-server's permits (anthropic::COUNTING): a flood of counts waits
# here rather than filling the executor every to_thread call shares
COUNT_THREADS = 8
_counting = ThreadPool(max_workers=COUNT_THREADS, thread_name_prefix="mstar-count")

_FIELDS ={"model", "messages", "system", "max_tokens", "stop_sequences", "stream", "temperature", "top_p",
           "top_k", "tools", "tool_choice", "thinking", "metadata", "context_management", "output_config",
           "prefix_cache"}
_COUNT_FIELDS = {"model", "messages", "system", "tools", "tool_choice", "thinking", "context_management",
                 "output_config"}
_EFFORT_RANK = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 3}

_STOP_REASONS = {"tool_calls": "tool_use", "length": "max_tokens"}

# while a stream holds a tool_use block, a ping goes out when it has sent nothing for this
# long (anthropic::reply::PING_EVERY): under the read timeouts proxies set (60 s at nginx)
PING_EVERY_S = 10.0


def error_type(status: int) -> str:
    """Anthropic's error ``type`` for an HTTP status."""
    return {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error",
            503: "overloaded_error", 529: "overloaded_error"}.get(
        status, "invalid_request_error" if 400 <= status < 500 else "api_error")


def error_body(status: int, message: str) -> dict:
    return {"type": "error", "error": {"type": error_type(status), "message": message}}


def to_chat_request(body, *, limits: ChatLimits, counting: bool = False,
                    efforts: tuple[str, ...] = ()) -> ChatCompletionRequest:
    """The chat request a Messages request asks for; its stop sequences are the chat's ``stop``.
    ``limits`` are the served model's, which cap what the request lists as they cap a chat.
    ``counting`` reads a ``count_tokens`` body, which has no ``max_tokens``.
    ``efforts`` are the template's reasoning levels, least first."""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    unknown = sorted(set(body) - (_COUNT_FIELDS if counting else _FIELDS))
    if unknown:
        raise ValueError(f"unsupported field(s) {unknown}")
    _check_counts(body, limits)
    # the model names a LoRA adapter as on chat completions; with none served any name runs the model
    chat: dict = {"model": body.get("model"),
                  "messages": _system(body.get("system")) + _messages(body.get("messages"))}
    if not counting:
        max_tokens = body.get("max_tokens")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError(f"max_tokens is required, a positive integer; got {max_tokens!r}")
        chat["max_tokens"] = max_tokens
        reply.refuse_bool_numbers(body, ("temperature", "top_p", "top_k"))
        for key in ("temperature", "top_p", "top_k"):
            if body.get(key) is not None:
                chat[key] = body[key]
        if "prefix_cache" in body:  # M*'s per-request opt-out, as on chat completions
            if not isinstance(body["prefix_cache"], bool):
                raise ValueError(f"prefix_cache must be a boolean; got {body['prefix_cache']!r}")
            chat["prefix_cache"] = body["prefix_cache"]
        chat["stream"] = body.get("stream") or False
    if body.get("tools"):
        chat["tools"] = _tools(body["tools"])
    if body.get("tool_choice") is not None:
        chat.update(_tool_choice(body["tool_choice"]))
    thinking = _thinking(body.get("thinking"), body.get("max_tokens"))
    if thinking is not None:
        chat["enable_thinking"] = thinking
    if _keeps_all_thinking(body.get("context_management")):
        chat["clear_thinking"] = False
    chat.update(_output_config(body.get("output_config"), efforts))
    stops = body.get("stop_sequences") or []
    if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops):
        raise ValueError(f"stop_sequences must be a list of non-empty strings; got {stops!r}")
    if stops:
        # the chat's stop, capped as the adapter caps it (``stop_strings``), with this field's name
        chat["stop"] = check_stop_strings(stops, "stop_sequences")
    return ChatCompletionRequest(**chat)


def _check_counts(body: dict, limits: ChatLimits) -> None:
    """Refuses a request past the chat's caps (``glm_chat.caps``) before it is
    translated: messages, tools, and content blocks in all, the blocks of tool
    results included. A tool reference, which the template expands into a
    tool's definition, is one of those blocks, so the cap holds them too."""
    (max_messages, max_tools, max_blocks), why = glm_chat.caps(limits.max_items)
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    if len(messages) > max_messages:
        raise ValueError(f"messages takes at most {max_messages} messages{why}; got {len(messages)}")
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) > max_tools:
        raise ValueError(f"tools takes at most {max_tools} tools{why}; got {len(tools)}")
    blocks = 0
    for content in [body.get("system"), *(m.get("content") for m in messages if isinstance(m, dict))]:
        if not isinstance(content, list):
            continue
        blocks += len(content)
        for block in content:
            inner = block.get("content") if isinstance(block, dict) and block.get("type") == "tool_result" else None
            if isinstance(inner, list):
                blocks += len(inner)
    if blocks > max_blocks:
        raise ValueError(f"a request takes at most {max_blocks} content blocks in all{why}; got {blocks}")


def _text(blocks, where: str, media: bool = False) -> str:
    """The text of a string or a list of text blocks, a block a line; with
    ``media``, an image or a document block reads as its placeholder
    (``reply.media_text``)."""
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        raise ValueError(f"{where} must be a string or a list of content blocks")
    texts = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if media and kind in ("image", "document"):
            texts.append(reply.media_text(kind, last=False))
        elif kind == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        else:
            raise ValueError(f"{where} takes text blocks only; got a {kind or type(block).__name__!r} block"
                             + (" (the model reads text)" if kind in ("image", "document") else ""))
    return "\n".join(texts)


def _system(system) -> list[dict]:
    if system is None:
        return []
    text = _text(system, "system")
    return [{"role": "system", "content": text}] if text else []


def _messages(messages) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out: list[dict] = []
    for i, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"a message's role must be user, assistant or system, not {role!r}")
        content = m.get("content")
        if role == "system":
            out += _system(content)
            continue
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not isinstance(blocks, list):
            raise ValueError(f"a message's content must be a string or a list of blocks; got {content!r}")
        out.extend(_user(blocks, last=i == len(messages) - 1) if role == "user" else [_assistant(blocks)])
    if messages[-1].get("role") == "assistant":
        raise ValueError("a final assistant message (prefill) is not supported; end with a user turn")
    return out


def _user(blocks: list, last: bool) -> list[dict]:
    """A user turn: each tool result is a tool turn, text between them a user
    turn, and an image or a document reads as ``reply.media_text`` does, the
    last message's a 400."""
    out: list[dict] = []
    texts: list[str] = []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            texts.append(_text([block], "a user message"))
        elif kind in ("image", "document"):
            texts.append(reply.media_text(kind, last))
        elif kind == "tool_result":
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
                texts = []
            if not isinstance(block.get("tool_use_id"), str):
                raise ValueError("a tool_result block needs its tool_use_id")
            out += [{"role": "tool", "tool_call_id": block["tool_use_id"], "content": c} for c in _tool_result(block)]
        else:
            raise ValueError(f"a user message takes text, image, document and tool_result blocks; got {kind!r}")
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    return out


def _tool_result(block: dict) -> list:
    """A tool result's contents for the template, a tool turn each: its text
    (an image or a document in it read as ``reply.media_text`` does, in any
    message), and the tool references a tool search answers with, by name,
    which the template expands into the tools' definitions. A result that mixes
    the two is a turn per run of each, in order, so its references still
    expand."""
    content = block.get("content") or ""
    if not isinstance(content, list) or not content:
        return [_result_text(block, content)]
    is_ref = [isinstance(b, dict) and b.get("type") == "tool_reference" for b in content]
    for ref, b in zip(is_ref, content, strict=True):
        if ref and not isinstance(b.get("tool_name"), str):
            raise ValueError(f"a tool_reference block needs its tool_name; got {b!r}")
    out = []
    start = 0
    for i in range(1, len(content) + 1):
        if i < len(content) and is_ref[i] == is_ref[start]:
            continue
        run = content[start:i]
        out.append([{"type": "tool_reference", "name": b["tool_name"]} for b in run] if is_ref[start]
                   else _result_text(block, run))
        start = i
    return out


def _result_text(block: dict, content) -> str:
    result = _text(content, "a tool_result's content", media=True)
    return "Error: " + result if block.get("is_error") else result  # the template has no flag for it


_LONE = re.compile("[\ud800-\udfff]")


def _input_text(value: dict) -> str:
    """A tool_use input as text, the call's arguments the renderer reads: as ``json.dumps(value,
    ensure_ascii=False)`` writes it, but a lone surrogate as its ``\\udxxx`` escape (no text) and a number past
    a double as written (RawJSON, as ``router._json_body`` keeps one in an input). The chat adapter refuses both
    in a call's arguments (``glm_arguments.json_text``), and so names each as the client wrote it.
    anthropic/body.rs's ``canonical`` writes the same."""
    out: list[str] = []
    stack: list = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, _Piece):
            out.append(v)
        elif isinstance(v, dict):
            out.append("{")
            stack.append(_Piece("}"))
            for k, (key, item) in reversed(list(enumerate(v.items()))):
                stack += [item, _Piece(_string(key) + ": ")] + ([_Piece(", ")] if k else [])
        elif isinstance(v, list):
            out.append("[")
            stack.append(_Piece("]"))
            for k, item in reversed(list(enumerate(v))):
                stack += [item] + ([_Piece(", ")] if k else [])
        elif isinstance(v, RawJSON):
            out.append(v)
        elif isinstance(v, str):
            out.append(_string(v))
        else:
            out.append(json.dumps(v))
    return "".join(out)


class _Piece(str):
    """Text `_input_text` writes as it is."""


def _string(s: str) -> str:
    return _LONE.sub(lambda m: f"\\u{ord(m.group()):04x}", json.dumps(s, ensure_ascii=False))


def _assistant(blocks: list) -> dict:
    texts, thinking, calls = [], [], []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            texts.append(_text([block], "an assistant message"))
        elif kind == "thinking":
            if not isinstance(block.get("thinking"), str):
                raise ValueError("a thinking block needs its thinking text")
            thinking.append(block["thinking"])
        elif kind == "tool_use":
            if not isinstance(block.get("id"), str) or not isinstance(block.get("name"), str):
                raise ValueError("a tool_use block needs its id and name")
            if not isinstance(block.get("input"), dict):
                raise ValueError(f"a tool_use block's input must be an object; got {block.get('input')!r}")
            # as text, which the renderer reads (multimodal.glm_messages), as mstar-server writes the input's own
            # text back (anthropic/body.rs's canonical)
            calls.append({"id": block["id"], "type": "function",
                          "function": {"name": block["name"], "arguments": _input_text(block["input"])}})
        else:
            raise ValueError(f"an assistant message takes text, thinking and tool_use blocks; got {kind!r}")
    message: dict = {"role": "assistant", "content": "\n".join(texts) or None}
    if thinking:
        message["reasoning_content"] = "\n".join(thinking)
    if calls:
        message["tool_calls"] = calls
    return message


def _tools(tools) -> list[dict]:
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type", "custom") != "custom":
            kind = tool.get("type") if isinstance(tool, dict) else tool
            raise ValueError(f"tools take client tools with an input_schema; {kind!r} is a server tool")
        if not isinstance(tool.get("name"), str) or not isinstance(tool.get("input_schema"), dict):
            raise ValueError(f"a tool needs a name and an input_schema object; got {tool!r}")
        if tool.get("strict"):
            raise ValueError(f"tool {tool['name']!r}: strict schemas need constrained decoding; send strict: false")
        # the chat tool a chat client sends: its keys in the client's order, which the template renders it in
        fn = {}
        for key, value in tool.items():
            if key == "name":
                fn["name"] = value
            elif key == "description" and value:
                fn["description"] = value
            elif key == "input_schema":
                fn["parameters"] = value
            elif key == "defer_loading" and value:
                fn["defer_loading"] = True  # listed once a tool_reference loads it
        out.append({"type": "function", "function": fn})
    return out


def _tool_choice(choice) -> dict:
    kind = choice.get("type") if isinstance(choice, dict) else None
    chat = {"auto": "auto", "any": "required", "none": "none"}.get(kind)
    if kind == "tool":
        if not isinstance(choice.get("name"), str):
            raise ValueError("tool_choice of type tool needs a name")
        chat = {"type": "function", "function": {"name": choice["name"]}}
    if chat is None:
        raise ValueError(f"tool_choice takes type auto, any, tool or none; got {choice!r}")
    out: dict = {"tool_choice": chat}
    if choice.get("disable_parallel_tool_use"):
        out["parallel_tool_calls"] = False
    return out


def _keeps_all_thinking(config) -> bool:
    """``context_management``: whether it asks to keep every thinking block. Other
    edits would take content out of the prompt, which is not served."""
    if config is None:
        return False
    edits = config.get("edits") if isinstance(config, dict) else None
    if not isinstance(edits, list) or set(config) != {"edits"}:
        raise ValueError(f"context_management takes a list of edits; got {config!r}")
    for edit in edits:
        kind = edit.get("type") if isinstance(edit, dict) else None
        if not (isinstance(kind, str) and kind.startswith("clear_thinking_") and edit.get("keep") == "all"
                and set(edit) == {"type", "keep"}):
            raise ValueError(f"context_management edit {edit!r} is not served; only clear_thinking with "
                             "keep 'all' is")
    return bool(edits)


def _output_config(config, efforts: tuple[str, ...]) -> dict:
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"output_config must be an object; got {config!r}")
    if "format" in config:
        raise ValueError("output_config.format (structured output) needs constrained decoding, which is not served")
    if set(config) - {"effort"}:
        raise ValueError(f"output_config takes effort only; got {sorted(config)}")
    effort = config.get("effort")
    if effort is None:
        return {}
    if effort not in _EFFORT_RANK:
        raise ValueError(f"output_config.effort takes low, medium, high, xhigh or max; got {effort!r}")
    return {"reasoning_effort": reply.template_level(
        _EFFORT_RANK[effort], efforts, f"output_config.effort={effort!r}")}


def _omits_thinking(thinking) -> bool:
    """``thinking.display: "omitted"``: the reply's thinking blocks go out empty."""
    return isinstance(thinking, dict) and thinking.get("type") != "disabled" and thinking.get("display") == "omitted"


def _thinking(thinking, max_tokens) -> bool | None:
    if thinking is None:
        return None
    kind = thinking.get("type") if isinstance(thinking, dict) else None
    if kind == "disabled":
        return False
    if kind not in ("enabled", "adaptive"):
        raise ValueError(f"thinking takes type enabled, adaptive or disabled; got {thinking!r}")
    display = thinking.get("display")
    if display not in (None, "summarized", "omitted", "updates"):
        raise ValueError(f"thinking.display takes summarized, omitted or updates; got {display!r}")
    if kind == "adaptive":
        return True
    budget = thinking.get("budget_tokens")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1024:
        raise ValueError(f"thinking.budget_tokens must be an integer of at least 1024; got {budget!r}")
    if isinstance(max_tokens, int) and budget >= max_tokens:
        raise ValueError(f"thinking.budget_tokens ({budget}) must be less than max_tokens ({max_tokens})")
    # a target, not a bound: the model's reasoning is bounded by max_tokens only
    return True


async def create_message(api, model_name, adapter, body, raw_request=None):
    # translated and built off the event loop, as chat builds its request: at the caps it takes a while
    req, stops, args = await asyncio.to_thread(_translated, api, adapter, body)
    parser = adapter.make_output_parser(req)
    request_id = rid("msg")
    model_name = reply.submit(api, request_id, model_name, req, args)
    usage = reply.Usage()
    omit = _omits_thinking(body.get("thinking"))
    if req.stream:
        events = await reply.stream_events(api, request_id, raw_request, parser, stops, usage)
        return reply.sse_response(api, request_id, _stream(model_name, request_id, events, usage, omit))
    events = reply.reply_events(api, request_id, parser, stops, usage)
    return _message(model_name, request_id, await reply.collect(events, raw_request), omit)


def _translated(api, adapter, body):
    """The chat request ``body`` asks for, its stop sequences as the adapter checks a chat's ``stop``
    (``stop_strings``), and the submission ``adapter`` builds from it."""
    limits = ChatLimits.of(api.model)
    req = to_chat_request(body, efforts=adapter.reasoning_efforts, limits=limits)
    args = adapter.chat_to_request(req, api.upload_dir, limits)
    return req, adapter.stop_strings(req), args


async def count_tokens(api, adapter, body) -> dict:
    """``input_tokens`` of the prompt a Messages request renders, past the
    model's serving limit too (``prompt_tokens``). Translated and counted on
    the counting threads. A request listing more than the prompt limit is
    refused as generation refuses it (``ChatLimits``): it could not fit."""
    return {"input_tokens": await on_counting_threads(_count, api, adapter, body)}


def _count(api, adapter, body) -> int:
    limits = ChatLimits.of(api.model)
    req = to_chat_request(body, counting=True, efforts=adapter.reasoning_efforts, limits=limits)
    args = adapter.chat_to_request(req, api.upload_dir, limits)
    # the LoRA adapter its model names is checked as generation checks it; the
    # count is the prompt's, whichever adapter would run it
    api.lora_kwargs(req.model, args.model_kwargs)
    return prompt_tokens(api.model, args.text, args.input_modalities, args.output_modalities, args.prompt_parts,
                         args.model_kwargs)


async def on_counting_threads(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_counting, fn, *args)


def prompt_tokens(model, text, input_modalities, output_modalities, prompt_parts, model_kwargs) -> int:
    """The tokens ``model`` renders a submission's prompt to, as the data worker
    would, but past its serving limit too (``GlmPrompt.count_prompt_tokens``,
    as only the GLMs serve these routes): a client counts to learn whether a
    conversation still fits. Both frontends' ``count_tokens`` count with this."""
    return model.count_prompt_tokens(text, input_modalities, output_modalities, prompt_parts=prompt_parts,
                                     **(model_kwargs or {}))


def _stop(finish: reply.Finish, called: bool) -> dict:
    """``stop_reason`` and ``stop_sequence``: a stop sequence that ended the reply
    is the reason, after a whole call too, as Anthropic gives a ``stop_sequence``
    with that reason only. A model that ended its reply inside a call, which goes
    out in neither form (``Finish.cut_call``), after a whole one that went out
    (``called``) stopped for that tool: Anthropic pairs a ``tool_use`` block with
    that reason only, and a client runs tools on it."""
    if finish.stop_string is not None:
        return {"stop_reason": "stop_sequence", "stop_sequence": finish.stop_string}
    if finish.cut_call and finish.reason == "stop" and called:
        return {"stop_reason": "tool_use", "stop_sequence": None}
    return {"stop_reason": _STOP_REASONS.get(finish.reason, "end_turn"), "stop_sequence": None}


def _message(model_name, request_id, events, omit_thinking=False) -> dict:
    finish = events[-1]
    runs = reply.runs(events)
    calls = [run for run in runs if run.kind == "call"]
    # the reply ended inside its last call (Finish.cut_call): a client would run what it has of it
    cut = calls[-1] if finish.cut_call and calls else None
    content = []
    for run in runs:
        if run.kind == "reasoning":
            content.append({"type": "thinking", "thinking": "" if omit_thinking else run.text, "signature": ""})
        elif run.kind == "content":
            content.append({"type": "text", "text": run.text})
        elif run is not cut:
            # a whole call's arguments are the JSON the parser wrote (glm_chat._arg_json), which goes out as it
            # is: every value as the model wrote it, mstar-server's too
            content.append({"type": "tool_use", "id": run.call["id"], "name": run.call["name"],
                            "input": RawJSON(run.call["arguments"])})
    return {
        "id": request_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content,
        **_stop(finish, any(block["type"] == "tool_use" for block in content)),
        "usage": {"input_tokens": finish.usage.prompt, "output_tokens": finish.usage.completion},
    }


async def _stream(model_name, request_id, events, usage: reply.Usage, omit_thinking=False):
    """The Messages stream. ``message_start`` goes out with the first block,
    not before it, as clients time the first token from the first event. A
    thinking block ends in a ``signature_delta``, as Anthropic's do, of an empty
    signature; with ``omit_thinking`` it has no ``thinking_delta``. A
    ``tool_use`` block is held until its call is whole, the next block or a
    finish that did not cut it (``Finish.cut_call``): a cut call never goes out,
    as a client would run what it has of it. While one is held, each
    ``PING_EVERY_S`` seconds the stream sends nothing, a ``ping`` goes out:
    the parser holds a value that is not a string whole, so a long one sends
    no batch at all."""
    started = False
    sent_at = time.monotonic()  # when the stream last sent something
    block = None  # the open block's kind: "thinking", "text" or "tool_use"
    index = -1
    held: list[str] = []  # the open tool_use block's events, until its call is whole
    called = False  # a tool_use block went out

    def start() -> str:
        nonlocal started
        started = True
        message = {"id": request_id, "type": "message", "role": "assistant", "model": model_name, "content": [],
                   "stop_reason": None, "stop_sequence": None,
                   "usage": {"input_tokens": usage.prompt, "output_tokens": 0}}
        return sse({"type": "message_start", "message": message}, "message_start")

    def open_block(kind: str, content_block: dict) -> list[str]:
        nonlocal block, index
        out = close_block()
        block, index = kind, index + 1
        start_block = sse({"type": "content_block_start", "index": index, "content_block": content_block},
                          "content_block_start")
        (held if kind == "tool_use" else out).append(start_block)
        return out

    def close_block() -> list[str]:
        """The open block's end, after its held events: the next block, or a finish, makes its call whole."""
        nonlocal block, called
        if block is None:
            return []
        called = called or block == "tool_use"
        out = [*held, *([delta({"type": "signature_delta", "signature": ""})] if block == "thinking" else [])]
        held.clear()
        block = None
        return [*out, sse({"type": "content_block_stop", "index": index}, "content_block_stop")]

    def delta(d: dict) -> str:
        return sse({"type": "content_block_delta", "index": index, "delta": d}, "content_block_delta")

    def ping_due() -> float | None:
        return sent_at + PING_EVERY_S if block == "tool_use" else None

    async for batch in _pinging(events, ping_due):
        if batch is None:
            sent_at = time.monotonic()
            yield sse({"type": "ping"}, "ping")
            continue
        out: list[str] = []
        for e in batch:
            if isinstance(e, reply.Failure):
                # the HTTP status is committed: the failure travels in-band
                out.append(sse(error_body(e.status, e.message), "error"))
                continue
            if not started:
                out.append(start())
            if isinstance(e, reply.Finish):
                if e.cut_call and block == "tool_use":
                    held.clear()  # the reply ended inside the call: it never went out
                    block = None
                out += close_block()
                out.append(sse({"type": "message_delta", "delta": _stop(e, called),
                                "usage": {"output_tokens": e.usage.completion}}, "message_delta"))
                out.append(sse({"type": "message_stop"}, "message_stop"))
            elif "reasoning_content" in e:
                if block != "thinking":
                    out += open_block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
                if not omit_thinking:
                    out.append(delta({"type": "thinking_delta", "thinking": e["reasoning_content"]}))
            elif "content" in e:
                if block != "text":
                    out += open_block("text", {"type": "text", "text": ""})
                out.append(delta({"type": "text_delta", "text": e["content"]}))
            elif "tool_calls" in e:
                (call,) = e["tool_calls"]
                fn = call["function"]
                if "id" in call:
                    out += open_block("tool_use", {"type": "tool_use", "id": call["id"], "name": fn["name"],
                                                   "input": {}})
                if fn.get("arguments"):
                    held.append(delta({"type": "input_json_delta", "partial_json": fn["arguments"]}))
        if out:
            sent_at = time.monotonic()
            yield "".join(out)


async def _pinging(batches, ping_due):
    """``batches``, with a ``None`` each time ``ping_due()`` (a ``time.monotonic``
    time, or ``None`` for no ping) passes before the next batch arrives.

    From the first ping due, a task reads the batches into a queue of one: a
    wait on the queue can time out without cancelling a read, which would close
    ``batches`` and so abort the request. It costs a few µs a batch; a task per
    batch, raced with ``asyncio.wait``, costs about 75."""
    batches = aiter(batches)
    handed: asyncio.Queue = asyncio.Queue(maxsize=1)  # a batch, None at the end, or what reading raised
    reader = None

    async def read():
        try:
            while (batch := await anext(batches, None)) is not None:
                await handed.put(batch)
        except Exception as exc:  # noqa: BLE001 - raised to the stream's reader below
            await handed.put(exc)
            return
        await handed.put(None)

    try:
        while True:
            due = ping_due()
            if reader is None and due is None:
                batch = await anext(batches, None)
            else:
                reader = reader or asyncio.ensure_future(read())
                timeout = None if due is None else max(due - time.monotonic(), 0)
                try:
                    async with asyncio.timeout(timeout):
                        batch = await handed.get()
                except TimeoutError:
                    batch = _PING
                if isinstance(batch, Exception):
                    raise batch
            if batch is _PING:
                yield None
                continue
            if batch is None:
                return
            yield batch
    finally:
        if reader is not None:
            reader.cancel()


_PING = object()  # _pinging's ping, in place of a batch
