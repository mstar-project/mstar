"""A GLM tool call's arguments as JSON text: what both chat frontends check a
call's ``arguments`` against (``glm_chat``, and ``glm_reply.rs`` on
mstar-server), and how the renderer reads them back for the chat template
(``multimodal.glm_messages``). Read without recursion, to any depth.
"""

from __future__ import annotations

import json
import math
import re

# the space JSON takes around a value, and its tokens: a number's fraction and exponent are its groups
_SPACE = re.compile(r"[ \t\n\r]*+")
_STRING = re.compile(r'"(?:[^"\\\x00-\x1f]++|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*+"')
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*+)(\.[0-9]++)?+([eE][+-]?[0-9]++)?+")
_SURROGATE = re.compile("[\ud800-\udfff]")


def json_text(text: str) -> str | None:
    """``text`` as one JSON value, without the space around it, or None when it
    is not one a call's arguments hold: JSON as RFC 8259 writes it, nested to
    any depth, with no lone surrogate, written as a character or as an escape
    (``"\\ud800"``), and no number with a fraction or exponent past a double
    (``1e400``). A client's JSON library sends neither back (Python's writes
    ``Infinity``, and cannot encode the surrogate), so the reply parser writes
    such a value as text. An integer is JSON at any length. ``glm_reply.rs``'s
    ``json_text`` reads the same."""
    start = _SPACE.match(text).end()
    end = _value_end(text, start)
    return text[start:end] if end >= 0 and _SPACE.match(text, end).end() == len(text) else None


def arguments_values(text: str) -> dict:
    """A call's arguments, JSON text `json_text` reads as an object, as the
    chat template reads them back: each member's key, and its value as the
    template writes the model's own text back. The template writes a string
    bare and any other value through ``tojson``, so a string is its text and
    any other value its own JSON text as written, which the template, as a
    string, writes bare too: digits, depth and spacing as the model wrote them,
    which Python's json would write back in its own form. A key given twice is
    there once, its last value, as JSON readers take it."""
    i = _SPACE.match(text, 1).end()  # past the {
    values: dict = {}
    while not text.startswith("}", i):
        key = _STRING.match(text, i)
        i = _SPACE.match(text, _SPACE.match(text, key.end()).end() + 1).end()  # past the :
        end = _value_end(text, i)
        value = text[i:end]
        values[json.loads(key.group())] = json.loads(value) if value.startswith('"') else value
        i = _SPACE.match(text, end).end()
        if text.startswith(",", i):
            i = _SPACE.match(text, i + 1).end()
    return values


def _is_text(literal: str) -> bool:
    """Whether a JSON string literal holds text: no surrogate outside a pair, written as a character or an escape."""
    return not _SURROGATE.search(json.loads(literal))


def _value_end(text: str, i: int) -> int:
    """Where the JSON value that starts at ``i`` ends (`json_text`'s), or -1."""
    closers: list[str] = []  # what closes each bracket open around i
    while True:
        # a value starts at i
        c = text[i:i + 1]
        if c in ("{", "["):
            i = _SPACE.match(text, i + 1).end()
            closer = "}" if c == "{" else "]"
            if text.startswith(closer, i):
                i += 1
            else:
                closers.append(closer)
                if closer == "}" and (i := _key(text, i)) < 0:
                    return -1
                continue
        elif c == '"':
            m = _STRING.match(text, i)
            if m is None or not _is_text(m.group()):
                return -1
            i = m.end()
        elif m := _NUMBER.match(text, i):
            if (m.group(1) or m.group(2)) and not math.isfinite(float(m.group())):
                return -1
            i = m.end()
        elif text.startswith(("true", "null"), i):
            i += 4
        elif text.startswith("false", i):
            i += 5
        else:
            return -1
        # the value ends at i, and with it each bracket it closes
        while True:
            if not closers:
                return i
            i = _SPACE.match(text, i).end()
            c = text[i:i + 1]
            if c == ",":
                i = _SPACE.match(text, i + 1).end()
                if closers[-1] == "}" and (i := _key(text, i)) < 0:
                    return -1
                break
            if c != closers[-1]:
                return -1
            closers.pop()
            i += 1


def _key(text: str, i: int) -> int:
    """Where the value of the object member whose key starts at ``i`` starts, or -1."""
    m = _STRING.match(text, i)
    if m is None or not _is_text(m.group()):
        return -1
    i = _SPACE.match(text, m.end()).end()
    return _SPACE.match(text, i + 1).end() if text.startswith(":", i) else -1
