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

from mstar.communication.tensors import NameToTensorList
from mstar.engine.accelerator_graph_config import DETERMINISTIC_COMPILE_MODE
from mstar.engine.state import (
    ArrayStep,
    SampleStep,
    Segment,
    SubmoduleStep,
    draft_args,
    openable,
    settle,
    verify_sampled,
)
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.inkling2.components.dspark import DRAFT_KV
from mstar.model.inkling2.config import SCONV, VISION_TOKENS
from mstar.model.multimodal import MEDIA_LAYOUT, media_grids, vision_encoder
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs, NodeSubmodule
from mstar.utils.h2d import to_device_nonblocking


class VisionSubmodule(NodeSubmodule):
    """Encode the request's images together, keeping each image's attention independent."""

    disable_torch_compile = True
    OUTPUT = vision_encoder().output

    def __init__(self, encoder: torch.nn.Module):
        super().__init__()
        self.encoder = encoder

    def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs) -> NodeInputs:
        images = inputs["pixel_values"]
        pixels = images[0] if len(images) == 1 else torch.cat(images)
        grids = media_grids(fwd_info.step_metadata[MEDIA_LAYOUT], self.OUTPUT)
        merge = self.encoder.merge_size
        spans = [h * merge * w * merge + 1 for _, h, w in grids]
        return NodeInputs(
            tensor_inputs={"pixels": to_device_nonblocking(pixels, self.get_device())},
            kwargs={"grids": grids},
            resource_step_info={"main": spans},
        )

    def declare_step(
        self, graph_walk: str, request_ids: list[str], inputs: list[NodeInputs], **kwargs,
    ) -> SubmoduleStep:
        return SubmoduleStep(
            segments=[
                Segment(request_id=rid, label="main", span=span)
                for rid, inp in zip(request_ids, inputs, strict=True)
                for span in inp.resource_step_info["main"]
            ],
            state={VISION_TOKENS: ArrayStep()},
        )

    def forward(self, graph_walk, engine_inputs, pixels, grids) -> NameToTensorList:
        return {self.OUTPUT: [self.encoder(pixels, grids)]}


class LLMSubmodule(SampledTokenDecoder):
    # Capture ladder capped by `openable(sconv)` in `get_accelerator_graph_configs`
    # (each live request holds one SCONV slot).
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256]
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64, 128, 256]
    # The tokens a prompt or mixed step carries (`Inkling2Model.get_chunking_policies`): the largest captured
    # prompt bucket, so every prompt step replays, and a step's memory stays below what one 30k-token step took
    MAX_BATCH_TOKENS = 8192
    # DSpark keeps the target's taps after image placement, never a fresh embedding of the placeholder ids.
    DRAFT_MEDIA = True
    CHUNKS_MEDIA = True
    # split_inputs slices media embeddings by their positions in the expanded prompt.
    cuts_tensor_inputs = True
    PREFILL_MEDIA_TOKEN_BUCKETS = [*SampledTokenDecoder.PREFILL_MEDIA_TOKEN_BUCKETS, MAX_BATCH_TOKENS]

    def resident_walks(self) -> frozenset[str]:
        # an asynchronous verify step's rows read their positions, KV pages (both groups' of each pool) and state
        # slots off the resources' tables, so the engine can plan it while the last one runs
        # (`Engine._plan_verify_ahead`); a synchronous one's host plans them
        return frozenset({self.DECODE_WALK}) if self._asynchronous else super().resident_walks()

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
        state: dict[str, Any] = {
            self.KV_CACHE: ArrayStep(advance=advance),
            SCONV: ArrayStep(),
            self.SAMPLER: SampleStep(prompt_tokens=prefill_tokens),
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
                # every row a block of k + 1, a capture's padding rows too (`_decode_capture_row`), so the drafter's
                # full and window reads can plan their blocks off the resident tables
                DRAFT_KV: ArrayStep(verify=True, fixed_layout=True),
                SCONV: ArrayStep(verify=True),
                self.SAMPLER: SampleStep(),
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
        # each draft sampled at its request's temperature, as the checkpoint's DSpark drafts; verify keeps a draft
        # with probability min(1, p / q) against the distribution it came from. The step's draft parameters come
        # once, before the drafter's loop, so the loop and its draws compile in the node's frame.
        drafts, draft_logits = drafter.propose(anchor, draw=draft_args(self.sampler).draw)
        block = torch.cat([anchor[:, None], drafts], dim=1).reshape(-1)
        decoder_kwargs = self.decoder_kwargs(self.DECODE_WALK, engine_inputs, block.shape[0], **tensors)
        hidden, taps = model(model.embed(block), label="main", taps=drafter.taps, **decoder_kwargs)
        tokens, accepted = verify_sampled(self.sampler, model.logits(hidden), drafts, draft_logits)
        # The anchor belongs to every history. The drafter indexes the last kept tap with the zero-based count.
        kept = accepted + 1
        settle(self.kv, kept)
        settle(self.state_handles[DRAFT_KV], kept)
        settle(model.sconv, kept)
        drafter.verified(taps, tokens, accepted)
        return tokens, accepted
