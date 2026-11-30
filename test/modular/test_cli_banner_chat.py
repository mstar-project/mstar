"""``mstar serve`` prints a chat call, for the SDK and for the OpenAI client, for the VLMs whose adapter serves
/v1/chat/completions: the Qwen3.5 sizes, Qwen3.8, Muse Glimmer and Phi-4-multimodal."""

import pytest

from mstar.api_server.openai.adapters import get_adapter
from mstar.cli.main import _next_steps

CHATS = ["qwen3_5_0.8b", "qwen3_5_2b", "qwen3_5_4b", "qwen3_5_9b", "qwen3_5_27b", "qwen3_8_27b", "muse_glimmer",
         "phi4mm"]


@pytest.mark.parametrize("model", CHATS)
def test_a_vlm_banner_shows_the_sdk_and_the_openai_chat_call(model):
    assert get_adapter(model).supports_chat  # the adapter declares the chat route
    banner = _next_steps(model, "0.0.0.0", 8000)
    assert 'print(client.chat("Hello!").text)' in banner
    assert f'oai.chat.completions.create(model="{model}", ' in banner


def test_a_name_that_only_looks_like_qwen3_5_gets_no_chat_call():
    """``mstar serve qwen3_5_custom --config <a speech config>`` is no chat model."""
    banner = _next_steps("qwen3_5_custom", "0.0.0.0", 8000)
    assert "client.chat(" not in banner and "chat.completions" not in banner
