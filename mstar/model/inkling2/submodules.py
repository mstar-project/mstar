"""Inkling 2's nodes: the LLM on the shared token-decoder scaffold, and the vision tower on the packed
block-loop encoder.

What is Inkling 2's own in the LLM: the step lists the ``SCONV`` Value beside the KV, and the forward is told whether
the step is a decode one, whose rows are one token each, padding rows too; a prefill or mixed step's rows
are read off the step itself (`Inkling2ForCausalLM.step_inputs`). Decode, prefill and mixed steps are all
captured, as on every LLM here, so the first prompt after startup replays what later ones do.

In the tower: each image is one attention segment, its class token then its patches, so the rows a step
replays are its patches plus one per image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import DETERMINISTIC_COMPILE_MODE
from mstar.engine.state import (
    ArrayStep,
    SampleStep,
    Segment,
    SubmoduleStep,
    draft_args,
    kernel_setting,
    openable,
    settle,
    verify_sampled,
)
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.components.qwen3_vit import vision_interpolation
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.inkling2.components.dspark import DRAFT_KV
from mstar.model.inkling2.components.vision import patch_rows, rotary_positions
from mstar.model.inkling2.config import SCONV, VISION_ATTN, VISION_TOKENS
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs
from mstar.utils.h2d import to_device_nonblocking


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
    # `SampledTokenDecoder.split_inputs` slices `MEDIA_EMBEDS` and `MEDIA_MASK` cleanly at a prefix hit boundary.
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
                # every row a block of k + 1, a capture's padding rows too (`_decode_capture_row`), so the drafter's
                # full and window reads can plan their blocks off the resident tables
                DRAFT_KV: ArrayStep(verify=True, fixed_layout=True),
                SCONV: ArrayStep(verify=True),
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


class VisionEncoderSubmodule(PackedBlockLoopEncoder):
    """Inkling 2's ViT, tiles to LLM-width embeddings. The grid maths runs on the host in `prepare_inputs`; the
    patch rows of a packed step are built in `preprocess`, since an index into one request's rows doesn't pack
    by concatenation."""

    MAX_BATCH_SIZE = 8
    # the replay's buffers, so its rotary cos and sin stay fp32 as the reference keeps them; the rows are
    # bf16 values, exact in fp32, and go back to bf16 in `encode`
    BLOCK_LOOP_DTYPE = torch.float32
    # the engine would compile `forward_batched` whole, whose per-step bookkeeping guards on the batch size
    disable_torch_compile = True

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.vision = handles[VISION_TOKENS]

    def _declare(
        self, rows: Sequence[tuple[Any, Mapping[str, Sequence[int]]]], attention: bool = True,
    ) -> SubmoduleStep:
        state = {VISION_TOKENS: ArrayStep()} if attention else {}
        return SubmoduleStep(segments=super()._declare(rows).segments, state=state)

    def max_segments_per_step(self) -> int:
        return kernel_setting(self.vision, VISION_ATTN, "max_segments_per_step")

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, **kwargs: Any,
    ) -> NodeInputs:
        device = self.get_device()
        merge = self.config.merge
        # each image's tile grid, in patches
        grids = [(h * merge, w * merge) for _, h, w in self.grids(fwd_info)]
        indices, weights = vision_interpolation(
            [(1, h, w) for h, w in grids], self.config.posemb_grid, merge, align_corners=False)
        segments = [h * w + 1 for h, w in grids]
        return NodeInputs(
            # the block loop's rows, which the engine leases a captured bucket by
            input_seq_len=sum(segments),
            tensor_inputs={
                "pixel_values": torch.cat(inputs["pixel_values"], dim=0),
                "interp_indices": to_device_nonblocking(indices, device),
                "interp_weights": to_device_nonblocking(weights, device),
                "positions": to_device_nonblocking(rotary_positions(grids, merge), device),
            },
            # one segment per image: its class token and patches attend to each other alone
            resource_step_info={"main": segments},
        )

    def preprocess(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        out = super().preprocess(graph_walk, engine_inputs, inputs)
        out["patch_index"] = to_device_nonblocking(patch_rows(out["segment_lengths"]["main"]), self.get_device())
        # each request's patches, without its class tokens, which `_split_rows` cuts the merged output by
        out["row_patches"] = tuple(inp.input_seq_len - len(inp.resource_step_info["main"]) for inp in inputs)
        return out
