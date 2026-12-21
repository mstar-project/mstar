"""Inkling 2's LLM node on the shared token-decoder scaffold.

What is Inkling 2's own: the step lists the ``SCONV`` Value beside the KV, and the forward is told whether
the step is a decode one, whose rows are one token each, padding rows too; a prefill or mixed step's rows
are read off the step itself (`Inkling2ForCausalLM.step_inputs`). Decode, prefill and mixed steps are all
captured, as on every LLM here, so the first prompt after startup replays what later ones do.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from mstar.engine.accelerator_graph_config import DETERMINISTIC_COMPILE_MODE
from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, openable
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.inkling2.config import SCONV
from mstar.model.submodule_base import ModelInputsFromEngine


class LLMSubmodule(SampledTokenDecoder):
    # Capture ladder capped by `openable(sconv)` in `get_accelerator_graph_configs`
    # (each live request holds one SCONV slot).
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256]
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64, 128, 256]
    # The tokens a prompt or mixed step carries (`Inkling2Model.get_chunking_policies`): the largest captured
    # prompt bucket, so every prompt step replays, and a step's memory stays below what one 30k-token step took
    MAX_BATCH_TOKENS = 8192

    def get_accelerator_graph_configs(self, device: torch.device, tp_world_size: int = 1):
        sconv = getattr(self, "state_handles", {}).get(SCONV) or getattr(self.model, "sconv", None)
        slots = openable(sconv) if sconv is not None else None
        if slots is not None:
            self.DECODE_CAPTURE_BATCH_SIZES = [b for b in type(self).DECODE_CAPTURE_BATCH_SIZES if b <= slots]
            self.MIXED_CAPTURE_BATCH_SIZES = [b for b in type(self).MIXED_CAPTURE_BATCH_SIZES if b <= slots]
        return super().get_accelerator_graph_configs(device, tp_world_size)

    def capture_compile_mode(self, graph_walk: str) -> str | None:
        # Inductor fusion + cuBLAS GEMMs without coordinate-descent tuning (the looped sub-block stack compiles in
        # ~1 min instead of >15 min at -O1), in Inductor's deterministic mode: torch.compile's default mode times a
        # reduction kernel's candidate configs on the device and keeps the fastest, so two server processes ran the
        # same norms with different reduction orders and parted on greedy text within ~100 tokens.
        del graph_walk
        return DETERMINISTIC_COMPILE_MODE

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        return SubmoduleStep(
            segments=segments,
            state={
                self.KV_CACHE: ArrayStep(advance=advance),
                SCONV: ArrayStep(),
                self.SAMPLER: SampleStep(prompt_tokens=prefill_tokens),
            },
        )

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        return {"decode": graph_walk == self.DECODE_WALK}
