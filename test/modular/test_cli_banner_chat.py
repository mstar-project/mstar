"""``mstar serve`` prints a chat call, for the SDK and for the OpenAI client, for every model whose adapter
serves /v1/chat/completions, and no OpenAI chat call for the others."""

import subprocess
import sys

import pytest

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.cli.main import _next_steps

CHATS = sorted(name for name, adapter in ADAPTER_REGISTRY.items() if adapter.supports_chat)
NO_CHATS = sorted(name for name, adapter in ADAPTER_REGISTRY.items() if not adapter.supports_chat)


def test_the_chat_models_include_the_qwen_vlms_and_the_text_llms():
    assert {"qwen3_5_0.8b", "qwen3_5_27b", "qwen3_8_27b", "phi4mm", "glm52", "cosmos3_edge"} <= set(CHATS)


@pytest.mark.parametrize("model", CHATS)
def test_a_chat_model_banner_shows_the_sdk_and_the_openai_chat_call(model):
    banner = _next_steps(model, "0.0.0.0", 8000)
    assert 'print(client.chat("Hello!").text)' in banner
    assert f'oai.chat.completions.create(model="{model}", ' in banner


@pytest.mark.parametrize("model", NO_CHATS)
def test_a_model_whose_adapter_serves_no_chat_gets_no_openai_chat_call(model):
    assert "chat.completions" not in _next_steps(model, "0.0.0.0", 8000)


SDK_CHAT = 'print(client.chat("Hello!").text)'


@pytest.mark.parametrize("model, sdk, openai", [
    ("cosmos3_edge", True, True),
    ("glm52", True, True),
    ("cosmos3_edge_droid", False, False),  # no reasoner in the policy checkpoint
    ("bagel_cfg_parallel", True, False),  # these three chat on /generate only
    ("command_a_plus", True, False),
    ("minicpm_o", True, False),
    ("kokoro", False, False),
])
def test_which_banners_show_which_chat_call(model, sdk, openai):
    banner = _next_steps(model, "0.0.0.0", 8000)
    assert (SDK_CHAT in banner, "chat.completions" in banner) == (sdk, openai)


def test_a_name_that_only_looks_like_qwen3_5_gets_no_chat_call():
    """``mstar serve qwen3_5_custom --config <a speech config>`` is no chat model."""
    banner = _next_steps("qwen3_5_custom", "0.0.0.0", 8000)
    assert "client.chat(" not in banner and "chat.completions" not in banner


def test_the_cli_imports_without_the_adapters():
    code = "import sys, mstar.cli.main; print('mstar.api_server.openai.adapters' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout == "False\n"
