"""`mstar.integrations.art`: the process ART starts as its server, and what a server it
started answers differently (capabilities, chat log-probs on by default)."""

import json
import sys
from types import SimpleNamespace

import pytest

from mstar.api_server.openai.adapters import _refuse_unserved_chat
from mstar.integrations import art
from mstar.integrations.art import runtime

# What ART's launcher passes (`art.vllm_runtime.build_vllm_runtime_server_cmd`), as the
# Unsloth backend fills it in its one-GPU mode.
ART_ARGV = [
    "--model=Qwen/Qwen3.5-0.8B", "--port=8000", "--host=127.0.0.1", "--cuda-visible-devices=0",
    "--lora-path=/ckpt/0000", "--served-model-name=agent@0",
    "--engine-args-json=" + json.dumps({
        "allowed_local_media_path": "/tmp", "enable_sleep_mode": True, "generation_config": "vllm",
        "enable_lora": True, "max_loras": 2, "gpu_memory_utilization": 0.85, "max_model_len": 1024,
    }),
    "--server-args-json=" + json.dumps({
        "return_tokens_as_token_ids": True, "enable_auto_tool_choice": True, "tool_call_parser": "hermes",
    }),
]


def test_capabilities_say_openai_compatible():
    # what ART's validator (`art.serving_capabilities.ServingCapabilities`) takes for a
    # server that is not its own runtime: no feature flags, protocol version 0
    assert art.CAPABILITIES == {"runtime": "openai_compatible", "protocol_version": 0}


def test_parse_args_takes_arts_flags():
    args = runtime.parse_args(ART_ARGV)
    assert (args.model, args.port, args.host) == ("Qwen/Qwen3.5-0.8B", 8000, "127.0.0.1")
    assert args.cuda_visible_devices == "0"
    assert args.engine_args_json["max_loras"] == 2
    assert args.server_args_json["tool_call_parser"] == "hermes"


@pytest.mark.parametrize("flag", ["--nnodes=2", "--process-uuid=abc", "--initial-generation-id=agent@3"])
def test_parse_args_refuses_modes_it_does_not_serve(flag, capsys):
    with pytest.raises(SystemExit):
        runtime.parse_args([*ART_ARGV, flag])
    assert "not served by M*" in capsys.readouterr().err


def test_model_name_comes_from_the_registry(monkeypatch):
    monkeypatch.delenv("MSTAR_ART_MODEL", raising=False)
    assert runtime.model_name("Qwen/Qwen3.5-0.8B") == "qwen3_5_0.8b"
    with pytest.raises(SystemExit, match="MSTAR_ART_MODEL"):
        runtime.model_name("nobody/unknown-model")
    monkeypatch.setenv("MSTAR_ART_MODEL", "qwen3_5_2b")
    assert runtime.model_name("anything") == "qwen3_5_2b"


def test_serving_config_turns_on_sleep_logprobs_and_lora():
    base = {"model": "qwen3_5_0.8b", "max_seq_len": 32768, "knobs": {"gc_gen0_threshold": 50000},
            "resources": {"gdn_state": {"max_slots": 129}}}
    config = runtime.serving_config(base, runtime.parse_args(ART_ARGV))
    assert config["knobs"] == {"gc_gen0_threshold": 50000, "sleep_mode": True}
    assert config["max_seq_len"] == 1024
    assert config["resources"]["sampler"] == {"enable_logprobs": True}
    assert config["model_kwargs"] == {"sampling_defaults": art.SAMPLING_DEFAULTS}
    assert config["resources"]["lora"] == {
        "runtime_updates": True, "max_slots": 2, "adapters": {"agent@0": "/ckpt/0000"},
    }
    assert config["resources"]["gdn_state"] == {"max_slots": 129}
    assert base["knobs"] == {"gc_gen0_threshold": 50000}, "the shipped config is not changed"


def test_dedicated_mode_leaves_sleep_off_and_a_lora_path_needs_a_name():
    argv = [a for a in ART_ARGV if not a.startswith(("--engine-args-json", "--served-model-name"))]
    args = runtime.parse_args([*argv, "--engine-args-json={}"])
    with pytest.raises(SystemExit, match="served-model-name"):
        runtime.serving_config({}, args)
    args.lora_path = None
    assert "knobs" not in runtime.serving_config({}, args)


def test_command_runs_mstar_serve_beside_this_interpreter(monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    argv, env = runtime.command("qwen3_5_0.8b", "/tmp/c.yaml", runtime.parse_args(ART_ARGV))
    assert argv[0].startswith(str(__import__("pathlib").Path(sys.executable).parent))
    assert argv[1:] == ["serve", "qwen3_5_0.8b", "--config", "/tmp/c.yaml", "--port", "8000", "--host", "127.0.0.1"]
    assert env[art.ART_RUNTIME_ENV] == "1" and env["CUDA_VISIBLE_DEVICES"] == "0"


def test_the_api_key_art_sets_becomes_the_servers(monkeypatch):
    # ART hands its runtime the key it will send as VLLM_API_KEY
    monkeypatch.setenv("VLLM_API_KEY", "k1")
    monkeypatch.delenv("MSTAR_API_KEY", raising=False)
    _, env = runtime.command("qwen3_5_0.8b", "/tmp/c.yaml", runtime.parse_args(ART_ARGV))
    assert env["MSTAR_API_KEY"] == "k1"


def _chat_kwargs(mk):
    _refuse_unserved_chat(SimpleNamespace(n=None, stop=None), mk)
    return mk


def test_a_server_art_started_returns_logprobs_unless_a_chat_says_no(monkeypatch):
    monkeypatch.setenv(art.ART_RUNTIME_ENV, "1")
    assert _chat_kwargs({}) == {"return_logprobs": True}
    assert _chat_kwargs({"logprobs": False}) == {}
    assert _chat_kwargs({"return_logprobs": False}) == {"return_logprobs": False}
    monkeypatch.delenv(art.ART_RUNTIME_ENV)
    assert _chat_kwargs({}) == {}


def test_the_model_samples_unset_fields_as_vllm_does():
    # ART's runtime serves vLLM's defaults (generation_config "vllm"); M*'s own sample cooler
    neutral = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0}
    assert art.SAMPLING_DEFAULTS == neutral
    config = runtime.serving_config({"model_kwargs": {"sampling_defaults": {"top_k": 5}}}, runtime.parse_args(ART_ARGV))
    assert config["model_kwargs"]["sampling_defaults"] == {**art.SAMPLING_DEFAULTS, "top_k": 5}


def test_sampling_defaults_replace_the_checkpoints(monkeypatch):
    from mstar.model import multimodal_decoder

    monkeypatch.setattr(multimodal_decoder.MultimodalDecoderModel, "_resolve_model_metadata", lambda self: "/ckpt")
    monkeypatch.setattr(multimodal_decoder, "load_generation_defaults", lambda d: {"temperature": 0.7, "top_k": 20})
    model = multimodal_decoder.MultimodalDecoderModel("repo", sampling_defaults={"temperature": 1.0})
    assert model.sampling_defaults == {"temperature": 1.0, "top_k": 20}
    with pytest.raises(ValueError, match="sampling_defaults"):
        multimodal_decoder.MultimodalDecoderModel("repo", sampling_defaults={"tempreature": 1.0})
    with pytest.raises(ValueError, match="top_p"):
        multimodal_decoder.MultimodalDecoderModel("repo", sampling_defaults={"top_p": 0})


def test_a_keyless_sleep_mode_server_binds_only_loopback(monkeypatch):
    from mstar.api_server import entrypoint

    monkeypatch.setenv("MSTAR_SLEEP_MODE", "1")
    monkeypatch.delenv("MSTAR_SERVER_HOST", raising=False)
    monkeypatch.setattr(entrypoint.app, "include_router", lambda router: None)
    with pytest.raises(SystemExit, match="loopback"):
        entrypoint._include_sleep_routes({}, "0.0.0.0", None)
    for host in ("127.0.0.1", "localhost", "::1"):
        entrypoint._include_sleep_routes({}, host, None)
    entrypoint._include_sleep_routes({}, "0.0.0.0", "a-key")
    # the Rust frontend binds MSTAR_SERVER_HOST when it is set
    monkeypatch.setenv("MSTAR_SERVER_HOST", "0.0.0.0")
    with pytest.raises(SystemExit, match="0.0.0.0"):
        entrypoint._include_sleep_routes({}, "127.0.0.1", None)
