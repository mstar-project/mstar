"""Inkling 2 chat: the reply split back into reasoning, content and tool calls, as vLLM's ``inkling`` parser
(``vllm/parser/inkling.py``) and SGLang's (``sglang/srt/parser/inkling_output.py``) split it.

A reply is a run of blocks, each a header and a payload::

    <|message_model|><|content_thinking|>...reasoning...<|end_message|>
    <|message_model|><|content_text|>...visible text...<|end_message|>
    <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}<|end_message|>

and ends at ``<|content_model_end_sampling|>``, the model's stop token. Between the role marker and the kind
marker a header may name the function; it is metadata and never goes out. The markers are the checkpoint's
special tokens, which the frontends read as their text: a reply spelling one in ordinary characters reads as
the marker (SGLang tells them apart by id).
"""

from __future__ import annotations

import json
import re
import uuid

MESSAGE_MODEL = "<|message_model|>"
THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
TOOL_JSON = "<|content_invoke_tool_json|>"
TOOL_TEXT = "<|content_invoke_tool_text|>"
TOOL_ERROR = "<|content_tool_error|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
MARKERS = (MESSAGE_MODEL, THINKING, TEXT, TOOL_JSON, TOOL_TEXT, TOOL_ERROR, END_MESSAGE, END_SAMPLING)
# what each kind marker opens: a raw tool call or a tool error reads as visible text, as both references read it
_KINDS = {THINKING: "reasoning", TEXT: "content", TOOL_TEXT: "content", TOOL_ERROR: "content", TOOL_JSON: "call"}
# JSON's whitespace, which a payload's may be (the same set on both frontends, not Python's \s)
_WS = " \t\r\n"
# a call's payload up to its arguments: the template writes {"name":NAME,"args":{...}}
_CALL_HEAD = re.compile(r'[ \t\r\n]*\{[ \t\r\n]*"name"[ \t\r\n]*:[ \t\r\n]*("(?:[^"\\]|\\.)*")'
                        r'[ \t\r\n]*,[ \t\r\n]*"args"[ \t\r\n]*:[ \t\r\n]*')
# a call's head must end within this many characters of its payload: a longer payload without one is text, and is
# no longer searched on every piece; bounding the search by position keeps the split the same however it's cut
_HEAD_MAX = 1024


def forced_prefix(name: str) -> str:
    """What a reply forced to call ``name`` opens with (``tool_choice`` "required" over one tool, or a named
    function): the call's header and payload up to its arguments, as the template writes a past call."""
    return f'{MESSAGE_MODEL}{name}{TOOL_JSON}{{"name":{json.dumps(name, ensure_ascii=False)},"args":'



def check_images(messages) -> None:
    """Refuses an image outside a user or tool turn, in a part of another type than ``image_url`` or with no URL.
    The chat template writes an image token for each, so the request would fail only once submitted."""
    for m in messages:
        role, content = (m.get("role"), m.get("content")) if isinstance(m, dict) else (m.role, m.content)
        for part in content if isinstance(content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in ("image", "input_image"):
                raise ValueError(f"images go in image_url parts; this chat has a part of type {kind}")
            if kind != "image_url":
                continue
            if role not in ("user", "tool"):
                raise ValueError(f"images go in user and tool turns; this chat has one in a turn of role {role}")
            ref = part.get("image_url")
            if not (isinstance(ref, dict) and ref.get("url")):
                raise ValueError("an image_url part needs a url")


def template_parts(message: dict) -> dict:
    """A message with its content list as the chat template reads it: text parts as ``{"type", "text"}`` and
    each image as the empty item the template writes the image token for (`multimodal.messages_from_parts`),
    so a data URL never reaches the template; intake fills the token with the saved image, in order."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "image_url":
            parts.append({"type": "image", "image": ""})
        elif kind == "text":
            parts.append({"type": "text", "text": part.get("text") or ""})
        else:
            parts.append(part)
    return {**message, "content": parts}


class InklingReplyParser:
    """Splits a streamed Inkling reply into OpenAI deltas: ``reasoning_content``, ``content`` and
    ``tool_calls``. ``feed`` holds back text that may be the start of a marker; ``finish`` flushes the rest.

    As vLLM's and SGLang's parsers:

    1. A thinking block is reasoning; a text block, a raw tool call (``<|content_invoke_tool_text|>``) and a
       tool error are content.
    2. A JSON tool call is a call, under the name its payload gives, offered or not (neither reference checks
       it against the request's tools), unless the request sent tools with ``tool_choice: "none"``: then the
       block drops, as vLLM drops it (``calls=False``).
    3. Output with no header is content.
    4. A block cut off at the end of the reply is closed as its kind; a call whose payload never reached its
       arguments is content.
    5. A header that ends with no kind marker is content.
    6. ``<|content_model_end_sampling|>`` closes the open block, as ``<|end_message|>`` does. It is the model's
       stop token, so the engine ends the request there, unless the request ignores it (``ignore_eos``): then
       the reply reads on, as vLLM's does.

    A call streams as vLLM's do: its id and name once its payload reaches the arguments, then the arguments
    in pieces as they are written, from their JSON value's first character to where it closes (as vLLM's
    ``extract_json_member_object`` carves it): strings and nesting are tracked, and whatever the model writes
    after the value, before the block's end, drops. A reply cut off inside a call keeps the call as far as it
    got, with no ``tool_calls`` finish (``cut_call``).

    Where vLLM's differs: it reads a call's payload whole, so a call with no ``args`` member is a call with
    ``{}``, ``args`` may come before ``name``, and ``args`` that are no object refuse the call; here the payload
    streams from its head, ``{"name":...,"args":``, as the template writes it, so a call without that head is
    text and any JSON value is the arguments. vLLM also trims the reasoning's trailing whitespace and drops
    whitespace-only text before a call; here both go out as written.

    ``forced_call``: the function the prompt opened a call to (`forced_prefix`), whose arguments the reply
    begins with; the reply has no reasoning before it. ``single_call``: the reply ends at the end of its first
    call (``parallel_tool_calls: false`` or a named function); ``done`` turns true, and what follows drops.
    ``calls``: false drops every call block (tools sent with ``tool_choice: "none"``).
    """

    def __init__(self, *, forced_call: str | None = None, single_call: bool = False, calls: bool = True):
        self._single_call = single_call
        self._calls_allowed = calls
        self.done = False
        self._buf = ""
        self._calls = 0
        self._cut = False
        self._header = ""
        # a call's payload so far, and how much of its arguments went out
        self._payload = ""
        self._args_at: int | None = None
        self._sent = 0
        self._headless = False
        self._reset_scan()
        # deltas due before the reply's first text: a forced call's start
        self._pending: list[dict] = []
        if forced_call is None:
            self._state = "boundary"
        else:
            self._state = "call"
            self._args_at = 0
            self._pending.append(self._call_start(forced_call))

    # -- the protocol `reply.reply_events` reads --------------------------------------------------------

    @property
    def reasoning(self) -> bool:
        """Whether the text read so far leaves the reply inside its reasoning."""
        return self._state == "reasoning"

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self._calls and not self._cut else "stop"

    @property
    def cut_call(self) -> bool:
        """The reply ended inside a call, whose arguments are not whole."""
        return self._cut

    def feed(self, text: str) -> list[dict]:
        out, self._pending = self._pending, []
        if self.done or self._state == "done":
            return out
        self._buf += text
        while not self.done and self._state != "done":
            at, marker = _next_marker(self._buf)
            if marker is None:
                keep = _partial_marker(self._buf)
                self._text(self._buf[: len(self._buf) - keep], out)
                self._buf = self._buf[len(self._buf) - keep:]
                break
            self._text(self._buf[:at], out)
            self._buf = self._buf[at + len(marker):]
            self._marker(marker, out)
        return out

    def finish(self) -> list[dict]:
        out = self.feed("")
        if self.done or self._state == "done":
            return out
        self._text(self._buf, out)
        self._buf = ""
        if self._state == "call":
            if self._args_at is None:
                out.append({"content": self._payload})
            else:
                # cut off inside the arguments: what was written goes out, and the call is not whole
                self._scan_args()
                end = len(self._payload) if self._args_end is None else self._args_end
                self._send_args(self._payload[self._args_at:end], out)
                self._cut = True
        elif self._state == "header" and self._header:
            out.append({"content": self._header})
        self._state = "done"
        return out

    # -- the state machine -------------------------------------------------------------------------------

    def _text(self, text: str, out: list[dict]) -> None:
        if not text:
            return
        state = self._state
        if state == "reasoning":
            out.append({"reasoning_content": text})
        elif state in ("content", "boundary"):
            # no header: the model's text, as both references read it
            out.append({"content": text})
        elif state == "header":
            self._header += text
        elif state == "call":
            self._payload += text
            self._stream_call(out)

    def _marker(self, marker: str, out: list[dict]) -> None:
        if marker == MESSAGE_MODEL:
            self._close(out)
            self._state, self._header = "header", ""
        elif marker in _KINDS:
            if self._state == "call":
                # a block opened inside a call's payload: the call ends there, as at its end marker
                self._close(out)
            self._state = _KINDS[marker]
            self._header = ""
            if self._state == "call" and not self._calls_allowed:
                self._state = "dropped"
            elif self._state == "call":
                self._payload, self._args_at, self._sent = "", None, 0
                self._headless = False
                self._reset_scan()
        else:  # END_MESSAGE, END_SAMPLING
            self._close(out)

    def _close(self, out: list[dict]) -> None:
        """Ends the open block as its kind."""
        if self._state == "header" and self._header:
            out.append({"content": self._header})
        elif self._state == "call":
            if self._args_at is None:
                out.append({"content": self._payload})
            else:
                self._scan_args()
                args = self._payload[self._args_at:]
                # a value that never closed: as far as it got
                args = args[: self._args_end - self._args_at] if self._args_end is not None else args.rstrip(_WS)
                self._send_args(args, out)
                self._calls += 1
                if self._single_call:
                    self.done = True
        self._header = ""
        self._state = "boundary"

    def _stream_call(self, out: list[dict]) -> None:
        if self._args_at is None:
            head = None if self._headless else _CALL_HEAD.match(self._payload, 0, _HEAD_MAX)
            if head is None:
                self._headless = len(self._payload) >= _HEAD_MAX
                return
            try:
                name = json.loads(head.group(1))
                # a lone surrogate's escape is no name mstar-server's JSON reads
                name.encode("utf-8")
            except ValueError:
                return
            self._args_at = head.end()
            out.append(self._call_start(name))
        self._scan_args()
        self._send_args(self._payload[self._args_at:self._scan if self._args_end is None else self._args_end], out)

    def _reset_scan(self) -> None:
        # where the arguments' JSON value has been read to, and its nesting there
        self._scan, self._depth, self._in_string, self._escape = 0, 0, False, False
        self._args_end: int | None = None

    def _scan_args(self) -> None:
        """Reads the arguments' JSON value on from where the last read stopped; ``_args_end`` is where it closes,
        once it has."""
        p, i = self._payload, max(self._scan, self._args_at)
        while i < len(p) and self._args_end is None:
            ch = p[i]
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                    if self._depth == 0:
                        self._args_end = i + 1
            elif ch == '"':
                self._in_string = True
            elif ch in "{[":
                self._depth += 1
            elif ch in "}]":
                if self._depth == 0:
                    # a bare value, ended by the payload's own brace
                    self._args_end = i
                else:
                    self._depth -= 1
                    if self._depth == 0:
                        self._args_end = i + 1
            elif self._depth == 0 and ch in _WS and i == self._args_at:
                # before the value: not part of it
                self._args_at += 1
            elif self._depth == 0 and ch in "," + _WS:
                self._args_end = i
            i += 1
        self._scan = i

    def _call_start(self, name: str) -> dict:
        return {"tool_calls": [{
            "index": self._calls, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": ""},
        }]}

    def _send_args(self, args: str, out: list[dict]) -> None:
        if len(args) > self._sent:
            out.append({"tool_calls": [{"index": self._calls, "function": {"arguments": args[self._sent:]}}]})
            self._sent = len(args)


def _next_marker(text: str) -> tuple[int, str | None]:
    """The first marker in ``text`` and where it starts."""
    best, found = len(text), None
    for marker in MARKERS:
        at = text.find(marker, 0, best + len(marker))
        if at != -1 and at < best:
            best, found = at, marker
    return best, found


def _partial_marker(text: str) -> int:
    """Length of the longest end of ``text`` that may begin a marker."""
    start = text.rfind("<", max(0, len(text) - max(map(len, MARKERS))))
    while start >= 0:
        tail = text[start:]
        if any(m.startswith(tail) for m in MARKERS):
            return len(tail)
        start = text.find("<", start + 1)
    return 0
