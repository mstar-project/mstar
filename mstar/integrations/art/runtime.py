"""The process ART starts as its inference server: ART's vLLM runtime flags in, ``mstar serve`` out.

ART runs ``$ART_VLLM_RUNTIME_BIN --model=<hf repo> --port=<n> --host=<h>
--cuda-visible-devices=<ids> [--lora-path=<adapter dir>] --served-model-name=<name>
--engine-args-json=<vLLM engine args> --server-args-json=<vLLM server args>``
(``art.vllm_runtime.build_vllm_runtime_server_cmd``). This module takes those flags,
writes a serving config from the model's shipped one, and replaces itself with
``mstar serve`` on it:

- the model is the registry's model whose checkpoint repo is ``--model``
  (``MSTAR_ART_MODEL`` names it instead, ``MSTAR_ART_CONFIG`` a whole config);
- ``enable_sleep_mode`` (on in ART's one-GPU mode) turns the ``sleep_mode`` knob on;
- the sampler returns log-probs, which ART trains on, and the model samples what a request
  leaves unset as vLLM does (``model_kwargs: sampling_defaults``), as ART's runtime does;
- LoRA is on with runtime loads (``/v1/load_lora_adapter``), ``max_loras`` slots and
  ``max_lora_rank``, and ``--lora-path`` is served as ``--served-model-name`` from the
  start, so ART's first rollouts find it as soon as ``/health`` answers;
- ``max_model_len`` sets ``max_seq_len``;
- the API key ART gives its runtime (``VLLM_API_KEY``) becomes M*'s (``MSTAR_API_KEY``).

The other engine and server args size vLLM's own pools or pick its parsers (among them
``gpu_memory_utilization``, ``lora_target_modules``, ``generation_config``, whose
``vllm`` the server serves anyway, and ``return_tokens_as_token_ids``, which ART reads
only when present) and are logged as ignored. Flags of ART's multi-node and in-flight
LoRA modes are refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import yaml

from mstar.integrations.art import ART_RUNTIME_ENV, SAMPLING_DEFAULTS

logger = logging.getLogger("mstar.integrations.art")

# Flags of ART modes this server does not serve: multi-node runtimes, and in-flight LoRA
# updates with a managed process identity (``/art/state``).
UNSERVED_FLAGS = (
    "--nnodes", "--node-rank", "--master-addr", "--master-port", "--headless",
    "--replica-generation", "--process-uuid", "--update-identity",
    "--initial-generation-id", "--initial-policy-version",
)
# engine args turned into config, and the server args this mapping reads
_ENGINE_ARGS_USED = frozenset({"enable_sleep_mode", "enable_lora", "max_loras", "max_lora_rank", "max_model_len"})
DEFAULT_MAX_LORAS = 2  # ART's default (`UnslothService._runtime_engine_args`)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m mstar.integrations.art", description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--engine-args-json", default="{}")
    parser.add_argument("--server-args-json", default="{}")
    args, unknown = parser.parse_known_args(argv)
    unserved = sorted({u.split("=")[0] for u in unknown if u.split("=")[0] in UNSERVED_FLAGS})
    if unserved:
        parser.error(f"{', '.join(unserved)}: ART's multi-node and in-flight LoRA modes are not served by M*")
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    for name in ("engine_args_json", "server_args_json"):
        value = json.loads(getattr(args, name))
        if not isinstance(value, dict):
            parser.error(f"--{name.replace('_', '-')} must be a JSON object")
        setattr(args, name, value)
    return args


def model_name(hf_repo: str) -> str:
    """The registry's model served from ``hf_repo`` that has a default config."""
    override = os.environ.get("MSTAR_ART_MODEL")
    if override:
        return override
    from mstar.cli.main import DEFAULT_CONFIGS
    from mstar.model.registry import HF_MODELS

    names = sorted(
        name for name, kwargs in HF_MODELS.items()
        if kwargs.get("model_path_hf") == hf_repo and name in DEFAULT_CONFIGS
    )
    if len(names) != 1:
        found = f"several ({', '.join(names)})" if names else "none"
        raise SystemExit(
            f"mstar: ART asked for {hf_repo!r}, and {found} of M*'s models serve it with a default "
            "config; set MSTAR_ART_MODEL to the model name, or MSTAR_ART_CONFIG to a serving config"
        )
    return names[0]


def serving_config(base: dict, args: argparse.Namespace) -> dict:
    """``base`` (a serving config) with what ART's flags ask for."""
    config = json.loads(json.dumps(base))  # a deep copy of plain YAML data
    engine = args.engine_args_json
    ignored = sorted(set(engine) - _ENGINE_ARGS_USED) + sorted(args.server_args_json)
    if ignored:
        logger.info("ART runtime: ignoring vLLM settings M* sizes or picks itself: %s", ", ".join(ignored))
    if engine.get("generation_config", "vllm") != "vllm":
        logger.warning(
            "ART runtime: generation_config %r is not served; unset sampling fields take vLLM's "
            "defaults (`mstar.integrations.art.SAMPLING_DEFAULTS`, as model_kwargs: sampling_defaults)",
            engine["generation_config"],
        )
    if engine.get("enable_sleep_mode", False):
        config.setdefault("knobs", {})["sleep_mode"] = True
    if engine.get("max_model_len"):
        config["max_seq_len"] = int(engine["max_model_len"])
    # vLLM's sampling for what a request leaves unset (ART's generation_config "vllm")
    model_kwargs = config.setdefault("model_kwargs", {}) or {}
    config["model_kwargs"] = model_kwargs
    model_kwargs["sampling_defaults"] = {**SAMPLING_DEFAULTS, **(model_kwargs.get("sampling_defaults") or {})}
    resources = config.setdefault("resources", {})
    resources.setdefault("sampler", {})["enable_logprobs"] = True
    lora = resources.setdefault("lora", {})
    lora["runtime_updates"] = True
    lora["max_slots"] = max(int(engine.get("max_loras") or DEFAULT_MAX_LORAS), lora.get("max_slots", 0))
    if engine.get("max_lora_rank"):
        lora["max_rank"] = max(int(engine["max_lora_rank"]), lora.get("max_rank", 0))
    if args.lora_path:
        if not args.served_model_name:
            raise SystemExit("mstar: --lora-path needs --served-model-name to serve it under")
        lora.setdefault("adapters", {})[args.served_model_name] = str(Path(args.lora_path).resolve())
    return config


def command(model: str, config_path: str, args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """The ``mstar serve`` command line and environment."""
    bin_dir = Path(sys.executable).parent
    env = dict(os.environ)
    env[ART_RUNTIME_ENV] = "1"
    # ART gives its runtime the key it sends (``server_args.api_key``) as VLLM_API_KEY
    if env.get("VLLM_API_KEY"):
        env["MSTAR_API_KEY"] = env["VLLM_API_KEY"]
    # FlashInfer's JIT finds ninja on PATH, beside this interpreter
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    argv = [str(bin_dir / "mstar"), "serve", model, "--config", config_path,
            "--port", str(args.port), "--host", args.host]
    return argv, env


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config_override = os.environ.get("MSTAR_ART_CONFIG")
    if config_override:
        with open(config_override) as f:
            base = yaml.safe_load(f)
        model = base.get("model") or model_name(args.model)
    else:
        from mstar.cli.main import _resolve_config

        model = model_name(args.model)
        with open(_resolve_config(model, None)) as f:
            base = yaml.safe_load(f)
    config = serving_config(base, args)
    fd, config_path = tempfile.mkstemp(prefix=f"mstar-art-{args.port}-", suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    argv_, env = command(model, config_path, args)
    logger.info("ART runtime: serving %s (%s) on port %d with %s", model, args.model, args.port, config_path)
    os.execvpe(argv_[0], argv_, env)
