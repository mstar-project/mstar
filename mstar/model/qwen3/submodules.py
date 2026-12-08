"""Dense Qwen3's one node, on the shared `DeclaredTokenDecoder`."""
from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder


class Qwen3LMSubmodule(DeclaredTokenDecoder):
    """``model`` is a `Qwen3DenseLM` that attends through the node's ``kv_cache`` array, and ``drafter``, when the
    model drafts, a `DSparkDrafter` whose layers follow it there."""

    def resident_walks(self) -> frozenset[str]:
        # decode's preprocess reads only the loop-back tokens; its positions and KV
        # locations are planned by the resources. A verify row reads its token routed.
        return frozenset() if self._drafts else frozenset({self.DECODE_WALK})
