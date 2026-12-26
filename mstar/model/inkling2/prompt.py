"""Inkling 2's prompt: a chat rendered straight to token ids, as the reference renderer renders it.

The reference is Thinking Machines' ``tml-renderers``, which SGLang serves Inkling with
(``sglang/srt/parser/inkling_renderer.py``) and vLLM's native renderer reproduces
(``vllm/renderers/inkling_encoding.py``, ``render_inkling2_messages``). A prompt is a run of blocks,
each a role token, an author (a tool result's or a call's function), a kind token, a payload and
``<|end_message|>``. A past assistant turn closes with ``<|content_model_end_sampling|>``, and the
prompt ends between blocks: the model opens its own turn::

    <|message_system|>tool_declare<|content_xml|>[{"description":"...","name":"get_weather",...}]<|end_message|>
    <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>
    <|message_user|><|content_text|>Weather in Paris?<|end_message|>
    <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>
    <|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>sunny<|end_message|>

The framing tokens are the vocabulary's ids, and every payload and author is encoded as text, so a message
that spells ``<|end_message|>`` stays those characters. The checkpoint's ``chat_template.jinja`` renders the
same blocks to text, and tokenizing that text turns such a spelling into real framing: a prompt injection.

Where the template and the reference differ, this follows the reference, whose prompts the model was trained on:

- ``tool_choice`` ``"required"``, a named function, and ``parallel_tool_calls: false`` add the reference's
  instruction to the first system message, or else to the effort block; a named function is the only tool
  declared. The template has neither.
- A developer message's ``tools`` are declared after the request's, even under ``tool_choice: "none"``.
- ``continue_final_message`` leaves a final assistant message of text alone open, at the prompt's end, unless a
  call is forced.
- A numeric effort is rounded to two decimals, and may come as a numeric string.
- Numbers in tools and past calls are spelled as the reference spells them (``1e-7``, not ``1e-07``).
- An assistant turn with nothing in it renders nothing, not a lone ``<|content_model_end_sampling|>``.

Where this departs from the reference, on purpose:

- ``forced_call``, a function's name, ends the prompt inside a call to it, up to its arguments, so the reply is
  that call. The reference only asks for the call.
- ``enable_thinking: false`` is effort 0, the template's ``none``, rather than ignored, since it is the nearest
  the model comes to what the client asked for.
- Only prepared attachments can supply image slots. The grid for each image comes from the media loader.
- A named ``tool_choice`` is ``{"type": "function", "function": {"name": ...}}`` only, not also the flat
  ``{"type": "function", "name": ...}``; the frontends take that one shape.
- What the reference renders without an instruction is refused, as the model would not be asked for what the
  client asked: ``"required"`` with no tools declared, a named function that is not declared, and any other
  ``tool_choice`` string.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from mstar.utils.fast_tokenize import encode_texts

MESSAGE_USER, MESSAGE_MODEL, MESSAGE_SYSTEM, MESSAGE_TOOL = (
    "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>")
END_MESSAGE, END_SAMPLING = "<|end_message|>", "<|content_model_end_sampling|>"
ROLES = {"system": MESSAGE_SYSTEM, "developer": MESSAGE_SYSTEM, "user": MESSAGE_USER,
         "assistant": MESSAGE_MODEL, "tool": MESSAGE_TOOL}
KINDS = {"text": "<|content_text|>", "thinking": "<|content_thinking|>", "tool_error": "<|content_tool_error|>",
         "xml": "<|content_xml|>", "invoke_tool_json": "<|content_invoke_tool_json|>"}
FRAMING = (*dict.fromkeys(ROLES.values()), *KINDS.values(), END_MESSAGE, END_SAMPLING)

EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
DEFAULT_EFFORT = 0.9
_IMAGE_PARTS = ("image", "input_image", "image_url", "image_pil")
# The checkpoint keeps the marker. Only the slots (<|unused_200054|>) take image embeddings.
IMAGE_MARKER_ID = 200005
IMAGE_SLOT_ID = 200054


def reasoning_effort(value: Any) -> float:
    """A request's ``reasoning_effort``: unset is 0.9; a level's name, its number; else a number in [0, 0.99],
    which may come as a numeric string."""
    if value is None:
        return DEFAULT_EFFORT
    effort = value
    if isinstance(value, str):
        effort = EFFORTS.get(value)
        if effort is None:
            try:
                effort = float(value)
            except ValueError:
                raise ValueError(f"reasoning_effort takes {', '.join(EFFORTS)} or a number in [0, 0.99]; "
                                 f"got {value!r}") from None
    if isinstance(effort, bool) or not isinstance(effort, (int, float)) or not 0.0 <= effort <= 0.99:
        raise ValueError(f"reasoning_effort must be in [0, 0.99], got {value!r}")
    return float(effort)


class InklingPrompt:
    """Renders a chat to Inkling 2's prompt ids: ``vocab`` gives each framing token's id, and ``encode_texts``
    must encode each of a list of texts as ordinary text, a spelled framing token included."""

    def __init__(self, vocab: Mapping[str, int], encode_texts: Callable[[list[str]], list[list[int]]]):
        missing = [t for t in FRAMING if t not in vocab]
        if missing:
            raise ValueError(f"Inkling 2's tokenizer has no {missing}")
        self._ids = {t: vocab[t] for t in FRAMING}
        self._encode = encode_texts

    @classmethod
    def from_tokenizer(cls, tokenizer) -> InklingPrompt:
        """The prompt on a Hugging Face fast tokenizer: the framing tokens' ids from its vocabulary, and the
        texts through `fast_tokenize.encode_texts`, plain text, all in one batch. It pickles, as a model's
        workers receive it."""
        return cls(tokenizer.get_vocab(), partial(encode_texts, tokenizer))

    def render(
        self, messages: Sequence[Mapping[str, Any]], request: Mapping[str, Any], *,
        image_grids: Sequence[tuple[int, int, int]] = (),
    ) -> list[int]:
        """``messages`` with the request's ``tools``, ``tool_choice``, ``parallel_tool_calls``,
        ``reasoning_effort``, ``enable_thinking`` and ``continue_final_message``, each top level or in
        ``chat_template_kwargs`` (vLLM-style clients send template variables there), a top-level one winning.
        With ``continue_final_message``, a final assistant message of text alone is left open, for the reply
        to continue. ``forced_call``, which the chat route sets, opens a call to that function instead.
        Supply one (1, rows, cols) grid per image in message order. Media intake uses (1, 1, 1) where it
        expands the single slot itself, after preparing the attachment."""
        nested = request.get("chat_template_kwargs") or {}
        if not isinstance(nested, Mapping):
            raise ValueError("chat_template_kwargs must be an object")

        def get(key):
            return request[key] if request.get(key) is not None else nested.get(key)

        effort = get("reasoning_effort")
        if effort is None and get("enable_thinking") is False:
            effort = "none"
        flags = {key: get(key) for key in ("parallel_tool_calls", "continue_final_message")}
        for key, value in flags.items():
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean, got {value!r}")
        forced = request.get("forced_call")
        if forced is not None and not isinstance(forced, str):
            raise ValueError(f"forced_call must be a function's name, got {forced!r}")
        messages = list(messages)
        continued = flags["continue_final_message"] and messages and forced is None
        prefix = _continued(messages[-1]) if continued else None
        if prefix is not None:
            messages.pop()
        tools, instruction = _declared_tools(
            get("tools"), get("tool_choice"), flags["parallel_tool_calls"] is not False, messages)
        return self._render(messages, tools, instruction, reasoning_effort(effort), prefix, forced, image_grids)

    def _render(self, messages: list, tools: list, instruction: str | None, effort: float,
                prefix: str | None, forced: str | None, image_grids: Sequence[tuple[int, int, int]]) -> list[int]:
        images = iter(image_grids)
        # framing ids, with None where a text goes; the texts are encoded at the end, in one batch
        ids: list[int | None] = []
        texts: list[str] = []
        if tools:
            self._block(ids, texts, MESSAGE_SYSTEM, "tool_declare", "xml", _dumps(tools, legacy_floats=False))
        # the reference's quantization: to thousandths, then hundredths
        effort_text: str | None = f"Thinking effort level: {round(round(effort * 1000) / 1000 * 100) / 100:g}"
        if instruction is not None:
            if messages and _role(messages[0]) in ("system", "developer"):
                messages[0] = _with_text(messages[0], instruction)
            else:
                effort_text = f"{effort_text}\n\n{instruction}"
        call_names: dict[str, str] = {}
        for message in messages:
            role = _role(message)
            if effort_text is not None and role not in ("system", "developer"):
                self._block(ids, texts, MESSAGE_SYSTEM, None, "text", effort_text)
                effort_text = None
            author = None
            if role == "tool":
                author = message.get("name") or call_names.get(str(message.get("tool_call_id") or ""))
            blocks = _blocks(message, role, call_names)
            for kind, text, block_author in blocks:
                slots = 0
                if kind == "image":
                    grid = next(images, None)
                    if grid is None:
                        raise ValueError("a message carries an image without a prepared attachment")
                    t, rows, cols = grid
                    if t != 1 or rows <= 0 or cols <= 0:
                        raise ValueError(f"expected an image grid (1, rows, cols), got {grid!r}")
                    slots = rows * cols
                self._block(ids, texts, ROLES[role], block_author or author, kind, text, slots)
            if role == "assistant" and blocks:
                ids.append(self._ids[END_SAMPLING])
        if effort_text is not None:
            self._block(ids, texts, MESSAGE_SYSTEM, None, "text", effort_text)
        if prefix is not None:
            ids += [self._ids[MESSAGE_MODEL], self._ids[KINDS["text"]], None]
            texts.append(prefix)
        if next(images, None) is not None:
            raise ValueError("more image attachments than image parts in messages")
        if forced is not None:
            ids += [self._ids[MESSAGE_MODEL], None, self._ids[KINDS["invoke_tool_json"]], None]
            texts += [forced, f'{{"name":{_dumps(forced)},"args":']
        encoded = iter(self._encode(texts))
        return [i for slot in ids for i in (next(encoded) if slot is None else (slot,))]

    def _block(self, ids: list, texts: list, role_token: str, author: str | None, kind: str, text: str,
               slots: int = 0) -> None:
        if not isinstance(text, str):
            raise ValueError(f"a message's text must be a string, got {text!r}")
        ids.append(self._ids[role_token])
        if author:
            ids.append(None)
            texts.append(str(author))
        if kind == "image":
            ids.append(IMAGE_MARKER_ID)
            ids.extend([IMAGE_SLOT_ID] * slots)
        else:
            ids += [self._ids[KINDS[kind]], None]
            texts.append(text)
        ids.append(self._ids[END_MESSAGE])


def _declared_tools(tools: Any, choice: Any, parallel: bool, messages: list) -> tuple[list, str | None]:
    """The tools the prompt declares, the request's (none under ``tool_choice: "none"``) and then each developer
    message's, and the instruction ``tool_choice`` and ``parallel_tool_calls`` add, in the reference's words."""
    lists = [None if choice == "none" else tools, *(m.get("tools") for m in messages if _role(m) == "developer")]
    if any(t is not None and not isinstance(t, list) for t in lists):
        raise ValueError("tools must be a list")
    tools = [tool for t in lists for tool in t or []]
    named = choice.get("function") if isinstance(choice, Mapping) and choice.get("type") == "function" else None
    if choice is None or choice == "auto":
        instruction = None if parallel else \
            "If you call a function, call at most one function in your next response."
    elif choice == "none":
        instruction = None
    elif choice == "required":
        quantity = "at least one" if parallel else "exactly one"
        instruction = f"Call {quantity} of the provided functions in your next response."
    elif isinstance(named, Mapping):
        name = named.get("name")
        tools = [t for t in tools if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping)
                 and t["function"].get("name") == name]
        if not tools:
            raise ValueError(f"tool_choice {choice!r} names no function in the request's or a developer "
                             f"message's tools")
        once = "" if parallel else " exactly once"
        instruction = f"Call the function named {json.dumps(name)}{once} in your next response."
    else:
        raise ValueError(f"tool_choice takes 'auto', 'none', 'required' or "
                         f"{{'type': 'function', 'function': {{'name': ...}}}}; got {choice!r}")
    if not tools:
        if choice == "required":
            raise ValueError("tool_choice 'required' needs tools, the request's or a developer message's")
        return [], None
    return [_tool_spec(t) for t in tools], instruction


def _tool_spec(tool: Any) -> dict:
    fn = tool.get("function") if isinstance(tool, Mapping) else None
    if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
        raise ValueError(f"tools take {{'type': 'function', 'function': {{'name': ...}}}}, got {tool!r}")
    fn = {k: v for k, v in fn.items() if v is not None}
    parameters = fn.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError(f"tool {fn['name']!r}: parameters must be a JSON object")
    return {"description": fn.get("description", ""), "name": fn["name"], "parameters": _numbers(parameters),
            "type": tool.get("type") or "function"}


def _role(message: Any) -> str:
    role = message.get("role") if isinstance(message, Mapping) else None
    if role not in ROLES:
        raise ValueError(f"role {role!r} is not supported; use system, developer, user, assistant or tool")
    return role


def _continued(message: Any) -> str | None:
    """The text a reply continues, for an assistant message of a text string alone; else None, and the message
    renders as a closed turn."""
    if _role(message) != "assistant" or not isinstance(message.get("content"), str) or message.get("tool_calls") \
            or _reasoning(message):
        return None
    return message["content"]


def _reasoning(message: Mapping) -> Any:
    reasoning = message.get("reasoning")
    return message.get("reasoning_content") if reasoning is None else reasoning


def _with_text(message: Mapping, text: str) -> dict:
    content = message.get("content")
    if isinstance(content, str) and content:
        content = f"{content}\n\n{text}"
    elif not content:
        content = text
    else:
        content = [*content, {"type": "text", "text": text}]
    return {**message, "content": content}


def _blocks(message: Mapping, role: str, call_names: dict[str, str]) -> list[tuple[str, str, str | None]]:
    """A message's blocks, (kind, payload, author), each past call recording its id's function in
    ``call_names`` for the tool results that answer it."""
    content = message.get("content")
    if role != "assistant":
        return [(kind, text, None) for kind, text in _parts(content)]
    reasoning = _reasoning(message)
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("an assistant message's reasoning_content must be a string")
    calls = message.get("tool_calls") or []
    if content == "" and (calls or reasoning):
        content = None
    blocks = [("thinking", reasoning, None)] if reasoning else []
    blocks += [(kind, text, None) for kind, text in _parts(content)]
    for call in calls:
        fn = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
            raise ValueError(f"tool_calls entries need a function name, got {call!r}")
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                raise ValueError(f"tool call arguments are not JSON: {fn['arguments']!r}") from None
        if not isinstance(args, Mapping):
            raise ValueError(f"tool call arguments must be a JSON object, got {fn['arguments']!r}")
        if call.get("id"):
            call_names[str(call["id"])] = fn["name"]
        # only the top-level names sorted, as the reference writes a call
        args = _numbers(args)
        args_json = _dumps({k: args[k] for k in sorted(args)}, sort_keys=False)
        blocks.append(("invoke_tool_json", f'{{"name":{_dumps(fn["name"])},"args":{args_json}}}', fn["name"]))
    return blocks


def _parts(content: Any) -> list[tuple[str, str]]:
    """A message's content as (kind, text) blocks: a string is one text block, even empty."""
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)]
    if not isinstance(content, list):
        raise ValueError("message content must be a string or a list of parts")
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(("text", part))
            continue
        kind = part.get("type") if isinstance(part, Mapping) else "?"
        if kind in (None, "text", "input_text"):
            out.append(("text", part.get("text") or ""))
        elif kind == "thinking":
            out.append(("thinking", part.get("thinking") or ""))
        elif kind == "tool_error":
            out.append(("tool_error", part.get("text") or ""))
        elif kind in _IMAGE_PARTS:
            out.append(("image", ""))
        else:
            raise ValueError(f"unsupported content part {part!r}")
    return out


# -- the reference's JSON ----------------------------------------------------------------------------------


def _numbers(value: Any) -> Any:
    """``value`` with the reference's numbers: an integer past 64 bits is a float, and NaN, infinity or an
    integer past a double is refused."""

    def finite(text: str) -> float:
        number = float(text)
        if not math.isfinite(number):
            raise ValueError(f"{text[:32]} in a chat's tools or calls is past a double")
        return number

    def bounded(text: str) -> int | float:
        number = int(text)
        return number if -(1 << 63) <= number < 1 << 64 else finite(text)

    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"a chat's tools and calls must be JSON: {exc}") from None
    return json.loads(text, parse_float=finite, parse_int=bounded)


def _dumps(value: Any, *, legacy_floats: bool = True, sort_keys: bool = True) -> str:
    """Compact JSON as the reference writes it: a float as Python's ``repr``, but positional from 1e-5 up to
    1e16, and with ``legacy_floats`` an exponent without its ``+`` (a call's ``1e16``, a tool's ``1e+16``)."""
    if isinstance(value, Mapping):
        keys = sorted(value) if sort_keys else value
        return "{" + ",".join(f"{_dumps(k)}:{_dumps(value[k], legacy_floats=legacy_floats, sort_keys=sort_keys)}"
                              for k in keys) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_dumps(v, legacy_floats=legacy_floats, sort_keys=sort_keys) for v in value) + "]"
    if isinstance(value, float):
        text = repr(value)
        if "e" not in text:
            return text
        mantissa, exponent = text.split("e")
        exponent = int(exponent)
        if -5 <= exponent < 16:
            sign = "-" if mantissa.startswith("-") else ""
            digits = mantissa.lstrip("-").replace(".", "")
            point = exponent + 1
            if point <= 0:
                return f"{sign}0.{'0' * -point}{digits}"
            if point >= len(digits):
                return f"{sign}{digits}{'0' * (point - len(digits))}.0"
            return f"{sign}{digits[:point]}.{digits[point:]}"
        return f"{mantissa}e{'+' if exponent >= 0 and not legacy_floats else ''}{exponent}"
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
