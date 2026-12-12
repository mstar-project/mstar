"""Inkling 2's prompt from a chat (`Inkling2Model._prompt_ids`): the turns in their roles, a past call's arguments
as the object the template writes back, the tools, and a forced call's opening. Needs the checkpoint's tokenizer
files in the local Hugging Face cache."""

import pytest
from huggingface_hub import try_to_load_from_cache

MODEL = "thinkingmachines/Inkling-2-Mini"
pytestmark = pytest.mark.skipif(
    not isinstance(try_to_load_from_cache(MODEL, "chat_template.jinja"), str),
    reason="Inkling 2's tokenizer files are not in the local cache",
)

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather by city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}


@pytest.fixture(scope="module")
def model():
    from mstar.model.inkling2.inkling2_model import Inkling2Model

    return Inkling2Model(MODEL)


def _render(model, **kwargs) -> str:
    ids = model._prompt_ids([], {}, **kwargs)
    return model.tokenizer.decode(ids.tolist())


def test_a_chat_renders_each_turn_its_call_and_its_result(model):
    text = _render(model, messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "reasoning_content": "Use the tool.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
    ], tools=[WEATHER], reasoning_effort="low")
    assert '<|message_system|>tool_declare<|content_xml|>[{"description":"Weather by city"' in text
    assert "<|message_system|><|content_text|>Be brief.<|end_message|>" in text
    assert "Thinking effort level: 0.2" in text
    assert "<|message_user|><|content_text|>Weather in Paris?<|end_message|>" in text
    assert "<|message_model|><|content_thinking|>Use the tool.<|end_message|>" in text
    assert ('<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}'
            '<|end_message|><|content_model_end_sampling|>') in text
    assert "<|message_tool|>get_weather<|content_text|>Sunny<|end_message|>" in text


def test_a_forced_call_opens_the_reply(model):
    from mstar.api_server.openai.inkling_chat import forced_prefix

    text = _render(model, messages=[{"role": "user", "content": "Weather?"}], tools=[WEATHER],
                   reply_prefix=forced_prefix("get_weather"))
    assert text.endswith('<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":')


@pytest.mark.parametrize("arguments,error", [("not json", "not JSON"), ("[1, 2]", "a JSON object")])
def test_a_past_call_with_bad_arguments_is_refused(model, arguments, error):
    with pytest.raises(ValueError, match=error):
        _render(model, messages=[{"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}]}])
