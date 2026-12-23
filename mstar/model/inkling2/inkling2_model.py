"""Thinking Machines' Inkling 2 Mini: a looped mixture-of-experts language model. The checkpoint takes text and
images; this serves text in, text out.

24 stored decoder layers, the middle 12 run three times a token, 48 visits in all (see `config`).
Dense weights run in bf16; the checkpoint's NVFP4 and MXFP8 routed experts stay packed in their native
formats — on Blackwell they quantize their activations as the checkpoint requires, and on Hopper they run
Humming on bf16 activations (`weight_loader`, `Inkling2Experts`).

State, per request:

- ``KV_CACHE``: k and v of every visit, read through an `Attend` with a per-query distance bias and
  sinks, causally by the 8 full-attention visits and through a 1024-token window by the 40
  sliding-window ones. One pool keeps every token of the first and a window of the second.
- ``SCONV``: each visit's four short-convolution inputs (key, value, after attention, after the
  MLP) by position, a ring a row that holds a verify block and the taps before it (`ShortConv`),
  which the convolution kernels read and write in place. A prompt step's kernels also write the
  rings of the prefix snapshots it keeps (`ShortConv.writes_snapshots`, `short_conv_address`), so a
  prefix hit restores the ring as a cold run left it at the hit's boundary.

The prefix cache keys the prompt and its replies.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import torch
from transformers import AutoTokenizer

from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Attend,
    Causal,
    Entry,
    KVEntry,
    Layout,
    Positions,
    Read,
    Sampler,
    ShortConv,
    TensorType,
    Value,
    Window,
)
from mstar.model.base import KVLabel, PrefixKeys, ProcessPromptOutput
from mstar.model.inkling2.config import (
    ATTN_FULL,
    ATTN_SWA,
    KV_CACHE,
    SAMPLER,
    SCONV,
    SHORT_CONV,
    Inkling2Config,
)
from mstar.model.inkling2.prompt import InklingPrompt
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.model.multimodal import PromptPart, messages_from_parts
from mstar.model.multimodal_decoder import MultimodalDecoderModel
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule

logger = logging.getLogger(__name__)

# fp32 in the reference, and fp32 here: the attention residuals' queries and the message queries (fp32 in
# the checkpoint) and their scaled copies, plus the experts' fp32 score bias, NVFP4 scales, and unit output scales.
# The message gates' output projections are bf16 in the checkpoint, and their bf16 GEMMs accumulate in fp32.
_FP32_MODULES = (
    "*.attention_input", "*.mlp_input", "*.final_input", "*.message_input",
    "*.experts.gate_bias", "*.experts.*_amax", "*.experts.*_denominator", "*.experts.ones",
)


class Inkling2Model(MultimodalDecoderModel):
    NAME = "Inkling 2"
    METADATA_FILES = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        # the unembedding's output precision (`Inkling2Config.from_hf`)
        "hf_quant_config.json",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs: Any):
        super().__init__(model_path_hf, cache_dir)
        config = Inkling2Config.from_hf(self.local_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)
        self.prompt = InklingPrompt.from_tokenizer(self.tokenizer)
        # a chat turn ends on the tokenizer's eos, which config.json may not name
        eos = self.tokenizer.eos_token_id
        if eos is not None and eos not in config.stop_token_ids:
            config = replace(config, stop_token_ids=(*config.stop_token_ids, eos))
        logger.info("Inkling 2: %s logits (hf_quant_config.json)", "fp32" if config.unembed_fp32 else "bf16")
        self.config = config

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c = self.config
        # the read applies the output gate and the sink before its one rounding, as vLLM's kernels do
        heads = dict(q_heads=c.num_attention_heads, sinks=True, gate=True)
        ring = 1 << (c.conv_kernel_size - 1).bit_length()
        state: list[Array | Sampler] = [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings, positions=Positions(),
                reads={
                    ATTN_FULL: Read(mask=Causal(), op=Attend(**heads, position_bias=c.rel_extent),
                                    layers=c.full_visits),
                    ATTN_SWA: Read(mask=Window(c.sliding_window), op=Attend(**heads, position_bias=c.sliding_window),
                                   layers=c.sliding_visits),
                },
                lookahead=0,
            ),
            Value(
                SCONV, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                # each KV head's columns: its key and value head, then its share of the attention and MLP streams, in
                # the compute dtype they arrive in (bf16 when served), so the ring holds them exactly at any precision
                entry=Entry({"conv": TensorType((c.num_key_value_heads, ring, c.sconv_width), dtype=None)}),
                # a prompt step's kernels write the snapshot rings too (`Inkling2ForCausalLM.step_inputs`)
                updates={SHORT_CONV: ShortConv(kernel=c.conv_kernel_size, writes_snapshots=True)},
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=c.unpadded_vocab_size,
                min_p=bool(self.sampling_defaults.get("min_p")),
            ),
        ]
        return state

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """A prompt is cut into steps of at most `LLMSubmodule.MAX_BATCH_TOKENS` tokens; the convolution states and
        the KV carry each row from one chunk to the next."""
        from mstar.model.inkling2.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        policies = [ChunkingPolicy(walks=(LLMSubmodule.PREFILL_WALK,), chunkable=True, max_batch_tokens=budget)]
        policies.append(ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget))
        return {"LLM": tuple(policies)}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        label = KVLabel(growth=(("decode", "decode_loop"),),
                        keys=PrefixKeys("text_inputs", (PREFILL_TEXT,), growth=True))
        return {KV_CACHE: {"main": label}}

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        out.metadata["state_layout"][SCONV] = {"main": Layout()}
        return out

    # -----------------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------------

    # a chat's turns, tool fields and continuation (`InklingChatAdapter`), read by `_prompt_ids` alone
    PREPROCESS_ONLY_KWARGS = ("messages", "tools", "tool_choice", "forced_call", "parallel_tool_calls",
                              "continue_final_message")

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_effort", "chat_template_kwargs", *self.PREPROCESS_ONLY_KWARGS}

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        """The chat's prompt (`prompt.InklingPrompt`): ``messages`` where the chat route sends them, else the
        prompt's parts as turns, with the tools, ``tool_choice``'s instruction and the thinking effort."""
        messages = kwargs.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ValueError("messages must be a list of chat messages")
        try:
            ids = self.prompt.render(messages or messages_from_parts(parts), kwargs)
        except RecursionError:
            # a value a client sent nested past Python's recursion: the client's to fix, as a 400
            raise ValueError("Inkling 2's prompt could not render the chat: a value nests too deeply") from None
        return torch.tensor(ids, dtype=torch.long)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 weights, no autocast: each fp32 step is explicit in the layers, and `_FP32_MODULES` keep the
        parameters the reference keeps in fp32."""
        return NodePrecision(torch.bfloat16, fp32_modules=_FP32_MODULES if node_name == "LLM" else (),
                             autocast=False)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name != "LLM":
            return None
        if tp_group is not None and tp_group.world_size > 1:
            raise ValueError("Inkling 2 runs on one GPU: the LLM node has no tensor-parallel layers yet")
        from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
        from mstar.model.inkling2.submodules import LLMSubmodule
        from mstar.model.inkling2.weight_loader import detect_expert_formats, load_inkling2_weights

        c = self.config
        from mstar.model.inkling2.components.experts import check_device

        check_device(device)  # before downloading or reading the checkpoint
        weights_dir = self._resolve_weights()
        expert_formats = detect_expert_formats(weights_dir)
        model = self._build(lambda: Inkling2ForCausalLM(c, expert_formats=expert_formats), precision, device, "model")
        load_inkling2_weights(model, weights_dir, device=device)
        for layer in model.model.layers:
            layer.experts.finalize()
        model.model.finalize()
        model.requires_grad_(False).eval()
        logger.info("Loaded Inkling 2 LLM onto %s", device)
        return LLMSubmodule(model, self.config)
