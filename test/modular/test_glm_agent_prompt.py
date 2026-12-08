"""The same tools through chat completions, Messages and Responses: each route's
request renders, through the checkpoint's own chat template (vendored beside
the GLM reply reference) and the served models' prompt path, the prompt the
template renders for a chat client's request with those tools. The template
writes a tool's keys in the order they come, so a translated tool keeps the
client's order."""

import runpy
import types
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("transformers")

import torch  # noqa: E402

from mstar.api_server.openai import adapters, serving_messages, serving_responses  # noqa: E402
from mstar.api_server.openai.protocol import ChatCompletionRequest  # noqa: E402
from mstar.model.multimodal import GlmPrompt  # noqa: E402

GENERATOR = Path(__file__).resolve().parents[2] / "scripts/gen_glm_reply_reference.py"

WEATHER = {"name": "get_weather", "description": "Weather by city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}
# a client may send a tool's keys in another order, which the template keeps
SEARCH = {"name": "search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
          "description": "Search the web"}
SYSTEM, QUESTION = "Be brief.", "Weather in Oslo?"

CHAT = {"model": "glm", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}],
        "tools": [{"type": "function", "function": tool} for tool in (WEATHER, SEARCH)]}
# the same request as Claude Code sends it on Messages, and as Codex sends it on Responses
MESSAGES = {"model": "glm", "max_tokens": 256, "system": SYSTEM, "messages": [{"role": "user", "content": QUESTION}],
            "tools": [{("input_schema" if key == "parameters" else key): value for key, value in tool.items()}
                      for tool in (WEATHER, SEARCH)]}
RESPONSES = {"model": "glm", "instructions": SYSTEM, "input": [{"role": "user", "content": QUESTION}],
             "tools": [{"type": "function", **tool, "strict": False} for tool in (WEATHER, SEARCH)]}
LIMITS = adapters.ChatLimits(4096)


class _TextTokenizer:
    """A tokenizer holding ``tok``'s template, whose ids are the rendered prompt's bytes."""

    def __init__(self, tok):
        self._tok, self.chat_template = tok, tok.chat_template

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, return_tensors=None,
                            return_dict=None, **switches):
        text = self._tok.apply_chat_template(messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                             tokenize=False, **switches)
        return torch.tensor([list(text.encode())])


def _served_prompt(model, tok, req, upload_dir) -> str:
    """The prompt the served model renders for ``req``: the chat adapter's submission, through ``GlmPrompt``."""
    args = adapters.get_adapter(model).chat_to_request(req, upload_dir, LIMITS)
    glm = types.SimpleNamespace(_tokenizer_mode="hf", tokenizer=_TextTokenizer(tok))
    return bytes(GlmPrompt.glm_prompt_ids(glm, args.text, args.prompt_parts, args.model_kwargs).tolist()).decode()


@pytest.mark.parametrize("model", ["glm52", "glm5_next"])
def test_the_same_tools_render_the_same_prompt_on_every_route(model, tmp_path):
    tok = runpy.run_path(str(GENERATOR))["renderer"](model)
    direct = tok.apply_chat_template(CHAT["messages"], tools=CHAT["tools"], add_generation_prompt=True,
                                     tokenize=False)
    # the template writes each tool's keys as they come
    assert '{"name": "get_weather", "description": ' in direct and '{"name": "search", "parameters": ' in direct
    efforts = adapters.get_adapter(model).reasoning_efforts
    routes = {
        "chat": ChatCompletionRequest(**CHAT),
        "messages": serving_messages.to_chat_request(MESSAGES, limits=LIMITS, efforts=efforts),
        "responses": serving_responses.to_chat_request(RESPONSES, efforts, LIMITS),
    }
    for route, req in routes.items():
        assert _served_prompt(model, tok, req, tmp_path) == direct, route
