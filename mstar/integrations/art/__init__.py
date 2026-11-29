"""Serve an M* deployment as the rollout server of ART (OpenPipe's Agent Reinforcement Trainer).

ART's default backend trains a LoRA adapter with Unsloth on the same GPU as its
inference server, which it starts itself: before each training step it calls the
server's ``/sleep`` to take its GPU memory, ``/wake_up`` after, then loads the new
adapter through ``/v1/load_lora_adapter``. It starts the program named by
``ART_VLLM_RUNTIME_BIN`` with its vLLM runtime's flags, so::

    ART_VLLM_RUNTIME_BIN="<mstar venv>/bin/python -m mstar.integrations.art"

makes it start M* instead (`runtime.main`). That process sets ``MSTAR_ART_RUNTIME``
for the server, under which both HTTP frontends serve ``GET /art/capabilities``
(`CAPABILITIES`), and a chat returns its log-probs unless it says otherwise, as ART's own
runtime makes the default and ART's rollouts rely on. The model samples what a request
leaves unset as vLLM does (`SAMPLING_DEFAULTS`, which the config `runtime.main` writes
sets as the model's ``sampling_defaults``).

Nothing outside this package imports ART; it is never imported by ART either. The
server it starts needs a model that supports sleep (``Model.SUPPORTS_SLEEP``).
"""

from __future__ import annotations

import os

ART_RUNTIME_ENV = "MSTAR_ART_RUNTIME"

# What a server ART started answers on GET /art/capabilities: an OpenAI-compatible server,
# with none of the optional features of ART's own runtime (``art_vllm``), which ART's
# default training path (``step_lora``) doesn't need. ART's one-GPU path refuses a server
# with no answer here (a 404), and reads nothing but the feature flags from one; its
# validator (``serving_capabilities.ServingCapabilities``) takes ``openai_compatible`` at
# protocol version 0. Mirrored in rust/server/src/art.rs.
CAPABILITIES = {"runtime": "openai_compatible", "protocol_version": 0}

# vLLM's sampling defaults, which ART's runtime serves (ART sets ``generation_config:
# "vllm"``, so a checkpoint's generation_config.json doesn't apply either): what a chat
# leaves unset samples from the model's distribution as it is, the one its log-probs
# describe. M*'s own defaults sample cooler (temperature 0.6).
SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0}


def art_runtime() -> bool:
    """Whether this server was started by ART, through `runtime.main`."""
    return os.environ.get(ART_RUNTIME_ENV) == "1"
