"""Dense Qwen3's one node, on the shared `DeclaredTokenDecoder`."""
from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder


class Qwen3LMSubmodule(DeclaredTokenDecoder):
    """``model`` is a `Qwen3DenseLM` that attends through the node's ``kv_cache`` array, and ``drafter``, when the
    model drafts, a `DSparkDrafter` or an `Eagle3Drafter` whose layers follow it there."""

    def resident_walks(self) -> frozenset[str]:
        # decode's preprocess reads only its rows' tokens; its positions and KV locations are planned by the
        # resources, a verify step's whole block a row
        return frozenset({self.DECODE_WALK})
