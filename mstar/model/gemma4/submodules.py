"""Gemma 4's LLM node on the shared decoder scaffold (`DeclaredTokenDecoder`).

What is Gemma 4's own: the step writes two arrays, the sliding layers' (the
scaffold's ``KV_CACHE``, which keeps the positions) and the global layers'
(``GLOBAL_KV``), and the global layers' RoPE is built in the forward from the
step's positions (`ProportionalRope`).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, positions
from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder
from mstar.model.gemma4.config import GLOBAL_KV
from mstar.model.submodule_base import ModelInputsFromEngine


class LLMSubmodule(DeclaredTokenDecoder):
    # Tokens a chunked prefill step runs (`Gemma4Model.get_chunking_policies`), as Qwen3.5's and
    # Ripple's nodes do, so no prompt step holds the decode rows beside it past this.
    MAX_BATCH_TOKENS = 2048
    # Qwen3.5's ladder up to the budget: powers of two, and 1152-1792 so a prompt a little past
    # 1024 tokens doesn't pad to 2048.
    PREFILL_TOKEN_BUCKETS = [32, 64, 128, 256, 512, 1024, 1152, 1280, 1536, 1792, 2048]
    # A mixed step's decode rows (up to the largest mixed capture batch) leave its chunk at least
    # `min_chunk_tokens`, so it can pass the budget by that many: Qwen3.5's slack rung.
    MIXED_TOKEN_BUCKETS = [
        32, 64, 128, 256, 512, 1024, 2048, MAX_BATCH_TOKENS + DeclaredTokenDecoder.MIXED_CAPTURE_BATCH_SIZES[-1],
    ]

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        return SubmoduleStep(
            segments=segments,
            state={
                self.KV_CACHE: ArrayStep(advance=advance),
                GLOBAL_KV: ArrayStep(),
                self.SAMPLER: SampleStep(prompt_tokens=prefill_tokens),
            },
        )

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        # under a graph lease the buffer runs to the bucket's length
        return {"positions": positions(self.kv)[:num_tokens]}
