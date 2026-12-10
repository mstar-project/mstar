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

from mstar.engine.accelerator_graph_config import AcceleratorGraphConfig
from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep
from mstar.model.components.sampled_token_decoder import DeclaredTokenDecoder
from mstar.model.inkling2.config import SCONV
from mstar.model.submodule_base import ModelInputsFromEngine


class LLMSubmodule(DeclaredTokenDecoder):
    # the SCONV pool's slots cap a step's rows (configs/inkling2_mini.yaml: 65)
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64]
    MIXED_CAPTURE_BATCH_SIZES = [4, 16, 64]
    # The tokens a prompt or mixed step carries (`Inkling2Model.get_chunking_policies`): the largest captured
    # prompt bucket, so every prompt step replays, and a step's memory stays below what one 30k-token step took
    MAX_BATCH_TOKENS = 8192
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


