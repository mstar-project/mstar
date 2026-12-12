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
from mstar.engine.accelerator_graph_config import AcceleratorGraphConfig
from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, kernel_setting
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.components.qwen3_vit import vision_interpolation
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.inkling2.components.vision import patch_rows, rotary_positions
from mstar.model.inkling2.config import SCONV, VISION_TOKENS
from mstar.model.keys import VISION_ATTN
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs
from mstar.utils.h2d import to_device_nonblocking


class LLMSubmodule(SampledTokenDecoder):
    # the SCONV pool's slots cap a step's rows (configs/inkling2_mini.yaml: 65)
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64]
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64]
    # The tokens a prompt or mixed step carries (`Inkling2Model.get_chunking_policies`), text or image: the
    # largest captured prompt bucket, so every prompt step replays, and a step's memory stays below what one
    # 30k-token step took
    MAX_BATCH_TOKENS = 8192
    PREFILL_MEDIA_TOKEN_BUCKETS = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    # an image prompt is cut into steps by that budget too: a 12 MP photo is 7,676 tokens
    CHUNKS_MEDIA = True
    # Steps replay CUDA graphs of the eager kernels plus two compiled regions (`compile_regions`). Compiled whole,
    # each captured shape traced every one of the 48 visits apart (a layer frame takes its visit, and its state
    # calls read by it): the recompile limit was reached after about two shapes, so most captures ran the layers
    # uncompiled anyway, and start-up spent 8 of its 10 minutes compiling
    disable_torch_compile = True

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        configs = super().get_accelerator_graph_configs(device, tp_world_size)
        for config in configs:
            config.compile = False
        return configs

    def compile_regions(self) -> dict[str, list[tuple]]:
        """The residuals' state mix and the loop layers' message gates, with dynamic sizes. Each is one function
        every layer calls, so all visits and buckets share a few graphs, warmed here: the mix's six (bf16 states
        with one query or several, the MLP input's fp32 ones with one, each for one token or more) and the
        gates' (one token; more, with a sliding visit's input or a full one's, a view into the mix's three
        outputs, beside a message, a view into its four). Serving adds one gate graph during capture, for the
        layout of the views' base, so a server holds ten, none compiled on a request."""
        text, device = self.model.model, self.get_device()
        hidden, query_dtype = self.config.hidden_size, text.final_input.query.dtype
        mixes = [
            (torch.zeros(queries, hidden, dtype=query_dtype, device=device),
             torch.zeros(tokens, 3, hidden, dtype=dtype, device=device))
            for dtype, queries in ((torch.bfloat16, 1), (torch.bfloat16, 3), (torch.float32, 1)) for tokens in (1, 16)
        ]
        gates = [f"model.model.layers.{layer}.gates.{name}"
                 for layer in range(self.config.core_start, self.config.core_end) for name in ("q", "k", "v", "mlp")]
        def mixed(tokens: int, outputs: int) -> torch.Tensor:
            # one of a mix's outputs, as `StateMix` and its `unbind` give them
            return torch.zeros(tokens, outputs, hidden, device=device).unbind(1)[0]

        examples = [(mixed(1, 1), mixed(1, 4)), (mixed(16, 1), mixed(16, 4)), (mixed(16, 3), mixed(16, 4))]
        return {"model.model.state_mix": mixes, gates[0]: examples, **{path: [] for path in gates[1:]}}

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
