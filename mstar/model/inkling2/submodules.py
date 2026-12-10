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

from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, settle, verify
from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder
from mstar.model.inkling2.components.dspark import DRAFT_KV
from mstar.model.inkling2.config import SCONV
from mstar.model.submodule_base import ModelInputsFromEngine


class LLMSubmodule(DeclaredTokenDecoder):
    # the SCONV pool's slots cap a step's rows (configs/inkling2_mini.yaml: 65)
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64]
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64]
    # The tokens a prompt or mixed step carries (`Inkling2Model.get_chunking_policies`): the largest captured
    # prompt bucket, so every prompt step replays, and a step's memory stays below what one 30k-token step took
    MAX_BATCH_TOKENS = 8192

    def __init__(self, model: torch.nn.Module, config: Any, drafter: torch.nn.Module | None = None):
        # Grouped KV (full + sliding) has no resident planner yet, so verify runs synchronously.
        super().__init__(model, config, drafter=drafter, asynchronous=False)
        self.draft_kv = None

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        super().bind_state(handles)
        self.draft_kv = handles.get(DRAFT_KV)
        if self.drafter is not None:
            self.drafter.bind_state(handles)

    def capture_compile_mode(self, graph_walk: str) -> str | None:
        # Inductor fusion + cuBLAS GEMMs + Triton MoE without coordinate-descent tuning;
        # Inkling's looped sub-block stack compiles cleanly in ~1 min instead of >15 min at -O1.
        del graph_walk
        return "default"

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        sampled = SampleStep(apply_penalty=False) if self._drafts else SampleStep(prompt_tokens=prefill_tokens)
        state: dict[str, Any] = {
            self.KV_CACHE: ArrayStep(advance=advance),
            SCONV: ArrayStep(),
            self.SAMPLER: sampled,
            **self._drafter_state(),
        }
        if self._drafts:
            state[DRAFT_KV] = ArrayStep(advance=advance)
        return SubmoduleStep(segments=segments, state=state)

    def declare_step(
        self, graph_walk: str, request_ids: list[str], inputs: list[Any],
        per_request_info: Mapping[int, Any] | None = None, **kwargs,
    ) -> SubmoduleStep:
        if not self._drafts or graph_walk != self.DECODE_WALK:
            return super().declare_step(graph_walk, request_ids, inputs, per_request_info, **kwargs)
        return SubmoduleStep(
            segments=[
                Segment(request_id=rid, label="main", span=inp.input_seq_len)
                for rid, inp in zip(request_ids, inputs, strict=True)
            ],
            state={
                self.KV_CACHE: ArrayStep(verify=True),
                DRAFT_KV: ArrayStep(verify=True),
                SCONV: ArrayStep(),
                self.SAMPLER: SampleStep(apply_penalty=False),
                **self._drafter_state(),
            },
        )

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        if self._drafts and graph_walk == self.DECODE_WALK:
            return {"decode": False, "verify_span": self._drafts + 1}
        return {"decode": graph_walk == self.DECODE_WALK}

    def _verify(
        self, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor, **tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drafter, model = self.drafter, self.model
        anchor = input_ids.reshape(-1)
        drafts = drafter.propose(anchor)
        block = torch.cat([anchor[:, None], drafts], dim=1).reshape(-1)
        decoder_kwargs = self.decoder_kwargs(self.DECODE_WALK, engine_inputs, block.shape[0], **tensors)
        sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        hidden, taps = model(
            model.embed(block), label="main", taps=drafter.taps, sconv_pending=sconv_pending, **decoder_kwargs,
        )
        tokens, accepted = verify(self.sampler, model.logits(hidden), drafts)
        settle(self.kv, accepted + 1)
        settle(self.draft_kv, accepted + 1)
        model.model.settle_sconv(sconv_pending, accepted)
        drafter.verified(taps, tokens, accepted)
        return tokens, accepted


