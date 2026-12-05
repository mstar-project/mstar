"""Dense Qwen3's one node, on the shared `DeclaredTokenDecoder`. Under
``model_kwargs.draft`` every decode step is a verify step (speculative
decoding): the drafter in the node proposes ``k`` drafts and the target checks
them in the same forward, on the scaffold's verify path."""
from __future__ import annotations

from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder


class Qwen3LMSubmodule(DeclaredTokenDecoder):
    """``model`` is a `Qwen3DenseLM` that attends through the node's ``kv_cache``
    array. ``drafter`` (a hosted drafter module) makes decode verify its drafts,
    k a step as the engine binds."""

    # Tokens a drafting node's prompt step runs (its chunking budget, `Qwen3Model.get_chunking_policies`): a
    # wave of long prompts then runs as several steps rather than one that holds every row behind it. vLLM's
    # chunked prefill budget; a deployment sets its own with the serving config's ``max_batch_tokens``. A plain
    # node doesn't chunk: unmeasured there.
    MAX_BATCH_TOKENS = 8192

    def resident_walks(self) -> frozenset[str]:
        # decode's preprocess reads only the loop-back tokens; its positions and KV
        # locations are planned by the resources. An uncaptured node has no resident
        # step, so a draft block's `mode: auto` verifies synchronously.
        return frozenset({self.DECODE_WALK}) if self.accelerator_graph else frozenset()
