#!/usr/bin/env python3
"""Write ``rust/server/src/adapters/testdata/glm_reply_reference.json``, the
whole GLM replies the Rust reply parser (``glm_reply.rs``) must split into
reasoning, content and tool calls, each with the settings a chat request can
read it under.

Three kinds of reply:

- ``STRUCTURED`` replies, under each setting;
- randomized replies, one per outcome;
- each assistant turn of a tool loop (``LOOP``) as GLM-5.2's and GLM-5.3's own
  chat templates write it (``TEMPLATES``, vendored beside the reference), cut
  after the prompt the chat route renders before that turn.

The first two record what ``glm_chat.GlmReplyParser`` made of the reply. The
third records it for the turn's own message, which is GLM's format and neither
parser's; the script refuses to write a reference the Python parser reads
otherwise. Then ``json_texts``: texts with what ``glm_arguments.json_text`` reads
them as, which ``glm_reply.rs``'s ``json_text`` must read the same.
``test/modular/test_glm_chat.py`` checks that the checked-in file is what this
writes, and reads the tool loop through each template on the chat route's own
adapter and parser.

Run from the repository root, with transformers installed::

    python scripts/gen_glm_reply_reference.py
"""

from __future__ import annotations

import json
import random
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTDATA = ROOT / "rust/server/src/adapters/testdata"
REFERENCE = TESTDATA / "glm_reply_reference.json"

# model: (checkpoint, revision, its chat_template.jinja as vendored); both MIT
TEMPLATES = {
    "glm52": ("zai-org/GLM-5.2-FP8", "f33c6dc501ee5a2c7e35155653b1b1abbc320951",
              TESTDATA / "glm52_chat_template.jinja"),
    "glm5_next": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
                  TESTDATA / "glm53_chat_template.jinja"),
}

LOOP_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"enum": ["c", "f"]}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "number"}, "exact": {"type": "boolean"},
        "filters": {"type": "object"}, "tags": {"type": "array"}}}}},
]
# a client's chat: two calls, their results, the answer
LOOP = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Weather in Paris, and the note on a < b?"},
    {"role": "assistant", "reasoning_content": "Two lookups.", "content": "Checking both.", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Paris", "days": 3, "units": "c"}'}},
        {"id": "call_2", "type": "function", "function": {
            "name": "search", "arguments": json.dumps({
                "query": 'a < b "note"\nline two', "limit": 2.5, "exact": True,
                "filters": {"year": 2026, "tags": ["x"]}, "tags": ["a", 1]})}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21 C"},
    {"role": "tool", "tool_call_id": "call_2", "content": "one note"},
    {"role": "assistant", "reasoning_content": "Both in.", "content": "Sunny, 21 C; one note found."},
]

TOOL_SETS = {
    "fuzz": [
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "s": {"type": "string"}, "n": {"type": "integer"}, "o": {}}}}},
        {"type": "function", "function": {"name": "g", "parameters": {}}},
    ],
    "edit": [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": ["string", "null"]},
        "line": {"type": "integer"}, "opts": {"type": "object"}, "tags": {"type": "array"}, "any": {},
        "num": {"type": "number"}, "flag": {"type": "boolean"},
        "zip": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "pick": {"enum": [1, "a", None, 2.5]}}}}}],
    "weather": [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "get_weather_hourly", "parameters": {"type": "object",
                                                                                     "properties": {}}}},
    ],
    "loop": LOOP_TOOLS,
}

FRAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>",
         "</arg_value>", "f", "g", "h", "s", "n", "o", " ", "\n", "<", "</", "x", "1", '"q"', "é", "[1]",
         "</arg_v", "<tool", "😀", "中文", "\u2028", "\t", "  ", "3.0", "1e400", "NaN", '{"a": [1, "<"]}',
         "94110", "true", "null", "-0", "12345678901234567890123", "\\", '"', "\x01", "Paris"]
EDIT_FRAGS = ["edit", "path", "old", "new", "line", "opts", "tags", "any", "num", "flag", "zip", "pick",
              "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "</tool_call>", "<tool_call>", "</think>",
              "3", "3.5", "2e1", '{"k": 1}', "[1, 2]", "a < b", "</arg_valu ", "1", "a", "2.5", "None", " ", "\n"]
WEATHER_CALL = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
                "<arg_key>days</arg_key><arg_value>3</arg_value><arg_key>zip</arg_key>"
                "<arg_value>75001</arg_value></tool_call>")
STRUCTURED = [
    ("weather", "I need the weather.</think>\n" + WEATHER_CALL),
    ("weather", "Thinking it over.</think>\n\nHere: " + WEATHER_CALL + "\n" + WEATHER_CALL),
    ("weather", "Plan</think>The answer is <b>bold</b> and a < b."),
    ("weather", "No close tag, the reply was cut off mid reasoning <thi"),
    ("weather", "Call straight from reasoning " + WEATHER_CALL),
    ("weather", "x</think>" + WEATHER_CALL[:40]),
    ("weather", "ok</think><tool_call>rm_rf<arg_key>path</arg_key><arg_value>/</arg_value></tool_call>"),
    # an unoffered call stays in the reasoning it was written in, whole or cut off
    ("weather", "think <tool_call>rm_rf<arg_key>path</arg_key><arg_value>/</arg_value></tool_call> more</think>Done"),
    ("weather", "think <tool_call>get_wea"),
    ("weather", "<think>hmm</think>A</think>B"),
    ("weather", "r</think>A<think>more</think>B"),
    ("weather", "ok</think>Let me check. <tool_call>"),
    ("weather", "_hourly<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"),
    ("weather", "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"),
    ("edit", 'plan</think>Sure. <tool_call>edit<arg_key>old</arg_key><arg_value>if a < b and "q" in s:\n\treturn \\x'
             '</arg_value><arg_key>new</arg_key><arg_value>é√ 😀 </arg_valu </arg_value></tool_call>'),
    ("edit", 'plan</think><tool_call>edit<arg_key>line</arg_key><arg_value>3.0</arg_value><arg_key>opts</arg_key>'
             '<arg_value>{"a": [1, "<"]}</arg_value><arg_key>tags</arg_key><arg_value>["x"]</arg_value>'
             '<arg_key>any</arg_key><arg_value>nope</arg_value></tool_call>'),
    ("edit", "plan</think><tool_call>edit\n<arg_key> path </arg_key>\n<arg_value>a</arg_value>\n<arg_key>line"
             "</arg_key> <arg_value>7</arg_value>\n</tool_call>"),
    ("edit", "x</think><tool_call>edit<arg_key>num</arg_key><arg_value>1e400</arg_value><arg_key>pick</arg_key>"
             "<arg_value>2.5</arg_value><arg_key>zip</arg_key><arg_value>94110</arg_value><arg_key>line</arg_key>"
             "<arg_value>123456789012345678901234567890.0</arg_value><arg_key>flag</arg_key><arg_value>true"
             "</arg_value></tool_call>"),
    # values JSON can carry go in as the model wrote them, past 64 bits too; what it can't (a lone surrogate,
    # 1e400, NaN) and a JSON string go in as their text
    ("edit", "x</think><tool_call>edit<arg_key>line</arg_key><arg_value>-9223372036854775809</arg_value>"
             '<arg_key>opts</arg_key><arg_value>{"ids": [123456789012345678901234567890], "x": 6.02e23, '
             '"s": "é 中文 \\ud83d\\ude00"}</arg_value><arg_key>tags</arg_key><arg_value>[[[["x"]]]]</arg_value>'
             '<arg_key>any</arg_key><arg_value>["\\ud800"]</arg_value><arg_key>num</arg_key><arg_value>[1e400]'
             '</arg_value><arg_key>flag</arg_key><arg_value>"quoted"</arg_value><arg_key>pick</arg_key>'
             "<arg_value>NaN</arg_value></tool_call>"),
]
# texts `glm_arguments.json_text` reads, with what it reads them as, for glm_reply.rs's json_text
JSON_TEXTS = ["1", " 1 ", "-0", "01", "1.", ".5", "1e5", "1E+5", "1e400", "-1e400", "1e-400", "1.7976931348623157e308",
              "1.7976931348623159e308", "123456789012345678901234567890", "6.02e23", '"a"', '"\\ud800"',
              '"\\ud83d\\ude00"', '"\\ude00"', '"\\ud83d x"', '"\\\\ud800"', '"\\ud83d\\u0041"', "[1, 2]", "[1,]",
              '{"a":1}', '{"a":1,}', '{"a" 1}', "{1:2}", '{"\\ud800": 1}', "[[[[]]]]",
              '{"a": [1, {"b": null}], "c": true}', "true", "tru", "nul", "NaN", "Infinity", "", "   ", "[", "]",
              "{}", "[]", '"\x01"', '"\t"', '"é😀"', "\ufeff1", "1 2", "[1 2]", '"\\x"', '"\\u12"', '"\\u12G4"',
              "false", "falsey", "[true,false,null]", "\u20281", "1\x0c", "-", "-a", "1e", "1e+", "0.0e-0", '"/\\/"']
# where an assistant turn ends: the next role's tag (the model stops at it)
TURN_END = re.compile(r"<\|(?:observation|user|system|assistant)\|>")


def parsed(text: str, tools: str | None, thinking: bool, forced: str | None, single_call: bool) -> dict:
    """What ``GlmReplyParser`` makes of the whole reply ``text`` under these settings: its
    reasoning, content, and calls as [name, arguments], its finish reason and whether it
    ended the reply. ``forced`` is the function the prompt opened a call to, which the chat
    route takes only from the tools offered, and holds the parser to."""
    from mstar.api_server.openai import glm_chat

    params = glm_chat.tool_parameters(TOOL_SETS[tools]) if tools else None
    if forced is not None:
        params = {forced: params[forced]}
    p = glm_chat.GlmReplyParser(thinking=thinking, tools=params, forced_call=forced, single_call=single_call)
    deltas = [*p.feed(text), *p.finish()]
    calls: list[list[str]] = []
    for d in deltas:
        for c in d.get("tool_calls", []):
            if "id" in c:
                calls.append([c["function"]["name"], c["function"]["arguments"]])
            else:
                calls[c["index"]][1] += c["function"]["arguments"]
    return {"reasoning": "".join(d.get("reasoning_content", "") for d in deltas),
            "content": "".join(d.get("content", "") for d in deltas),
            "calls": calls, "finish_reason": p.finish_reason, "done": p.done}


def renderer(model: str):
    """A tokenizer holding ``model``'s vendored chat template, rendered as the served
    checkpoint's is (transformers' ``apply_chat_template``); only its text is read, so
    its vocabulary is one unknown token."""
    import tokenizers
    import transformers

    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]")
    tok.chat_template = TEMPLATES[model][2].read_text()
    return tok


def rendered(tok, model: str, body: dict, *, generation: bool) -> str:
    """``body``'s chat as the chat route renders it for ``model`` (``render_glm_chat``),
    as text: the adapter's messages, their calls' arguments read, tools and template switches."""
    from mstar.api_server.openai.adapters import ChatLimits, get_adapter
    from mstar.api_server.openai.protocol import ChatCompletionRequest
    from mstar.model.multimodal import GLM_TEMPLATE_KWARGS, glm_messages

    # a deployment's prompt limit, which the loop is far inside
    limits = ChatLimits(4096)
    mk = get_adapter(model).chat_to_request(ChatCompletionRequest(**body), Path(tempfile.gettempdir()),
                                            limits).model_kwargs
    switches = {k: v for k, v in mk["chat_template_kwargs"].items() if k in GLM_TEMPLATE_KWARGS}
    return tok.apply_chat_template(glm_messages(mk["messages"]), tools=mk.get("tools"),
                                   add_generation_prompt=generation, tokenize=False, **switches)


def loop_turns(model: str, thinking: bool):
    """Each assistant turn of ``LOOP`` as ``model``'s template writes it: the chat request
    before the turn, the reply (the turn's text after that request's prompt, up to the next
    role), and the turn's message. Without ``thinking`` (GLM-5.2's ``enable_thinking:
    false``) the turns carry no reasoning."""
    tok = renderer(model)
    messages = LOOP if thinking else [{k: v for k, v in m.items() if k != "reasoning_content"} for m in LOOP]
    switches = {} if thinking else {"enable_thinking": False}
    for n, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        body = {"model": model, "messages": messages[:n], "tools": LOOP_TOOLS, **switches}
        prompt = rendered(tok, model, body, generation=True)
        whole = rendered(tok, model, {**body, "messages": messages[:n + 1]}, generation=False)
        if not whole.startswith(prompt):
            raise SystemExit(f"{model}: the turn's rendering does not continue its prompt:\n{prompt!r}\n{whole!r}")
        yield body, TURN_END.split(whole[len(prompt):])[0], message


def expected(message: dict) -> dict:
    """The reply a turn's message is: its reasoning, content and calls, as the parser reports them."""
    calls = [[c["function"]["name"], c["function"]["arguments"]] for c in message.get("tool_calls", [])]
    return {"reasoning": message.get("reasoning_content", ""), "content": message.get("content") or "",
            "calls": calls, "finish_reason": "tool_calls" if calls else "stop", "done": False}


def same(got: dict, want: dict) -> bool:
    """Equal, the calls' arguments compared as JSON."""
    def norm(r):
        return {**r, "calls": [[name, json.loads(args)] for name, args in r["calls"]]}
    return norm(got) == norm(want)


def _json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def outcome(case: dict) -> tuple:
    """What tells two randomized cases apart: their settings and the shape of the parse."""
    return (case["tools"], case["thinking"], case["forced_call"] is not None, case["single_call"],
            bool(case["reasoning"]), bool(case["content"]), len(case["calls"]),
            all(_json(args) for _, args in case["calls"]), case["finish_reason"], case["done"])


def cases() -> list[dict]:
    """The reference's cases, in order."""
    out = []
    for tools, text in STRUCTURED:
        for forced in (None, "get_weather") if tools == "weather" else (None,):
            for thinking in (True, False):
                out.append({"tools": tools, "thinking": thinking, "forced_call": forced, "single_call": False,
                            "text": text, **parsed(text, tools, thinking, forced, False)})
    rng, seen = random.Random(1110), set()
    for _ in range(2000):
        tools = rng.choice(["fuzz", "fuzz", "edit", None])
        frags = EDIT_FRAGS if tools == "edit" else FRAGS
        text = "".join(rng.choice(frags) for _ in range(rng.randint(0, 40)))
        if tools == "edit" and rng.random() < 0.7:
            text = rng.choice(["", "plan</think>", "x"]) + "<tool_call>" + text
        thinking = rng.random() < 0.5
        single = rng.random() < 0.3
        forced = rng.choice([None, None, "f", "g"]) if tools == "fuzz" else None
        case = {"tools": tools, "thinking": thinking, "forced_call": forced, "single_call": single,
                "text": text, **parsed(text, tools, thinking, forced, single)}
        if outcome(case) not in seen:
            seen.add(outcome(case))
            out.append(case)
    for model, thinking in (("glm52", True), ("glm52", False), ("glm5_next", True)):
        checkpoint, revision, _ = TEMPLATES[model]
        for n, (_body, reply, message) in enumerate(loop_turns(model, thinking)):
            want = expected(message)
            got = parsed(reply, "loop", thinking, None, False)
            if not same(got, want):
                raise SystemExit(f"{model}: GlmReplyParser reads turn {n} otherwise:\n{got}\n{want}")
            out.append({"source": f"{checkpoint}@{revision[:8]} template, turn {n}", "tools": "loop",
                        "thinking": thinking, "forced_call": None, "single_call": False, "text": reply, **got})
    return out


def json_texts() -> list[list]:
    """``JSON_TEXTS``, each with what ``glm_arguments.json_text`` reads it as (None: no
    JSON a call's arguments hold)."""
    from mstar.model.glm_arguments import json_text

    return [[text, json_text(text)] for text in JSON_TEXTS]


def reference() -> str:
    """The reference file's text: the tool sets, then a case a line, so a change diffs case by case, then the
    JSON texts."""
    lines = ",\n".join(json.dumps(case, ensure_ascii=True) for case in cases())
    texts = ",\n".join(json.dumps(pair, ensure_ascii=True) for pair in json_texts())
    return (f'{{"tool_sets": {json.dumps(TOOL_SETS, ensure_ascii=True)},\n"cases": [\n{lines}\n],\n'
            f'"json_texts": [\n{texts}\n]}}\n')


def main() -> None:
    REFERENCE.write_text(reference())
    print(f"wrote {REFERENCE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
