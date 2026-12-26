"""Ripple's one node, on the shared `SampledTokenDecoder`."""
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder


class RippleLLMSubmodule(SampledTokenDecoder):
    # Tokens a step runs (the chunking budget). As on Qwen3.5, whose measurement stops at 9B.
    MAX_BATCH_TOKENS = 2048
