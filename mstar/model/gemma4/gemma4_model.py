"""Google's Gemma 4: 31B dense and 26B-A4B MoE, text in and text out.

One ``LLM`` node on the multimodal decoder scaffold: text-only prompts prefill
on ``prefill_text``, then decode loops. The sliding and global layers keep
their K/V in two arrays (see ``config``). The vision tower, and E2B/E4B's
per-layer embeddings, aren't served yet.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError
from transformers import AutoTokenizer

from mstar.engine.precision import NodePrecision
from mstar.engine.state import Array, Attend, Causal, KVEntry, Positions, Read, Rope, Sampler, Window
from mstar.model.base import KVLabel, ProcessPromptOutput
from mstar.model.gemma4.config import (
    GLOBAL_ATTN,
    GLOBAL_KV,
    KV_CACHE,
    SAMPLER,
    SLIDING_ATTN,
    Gemma4Config,
)
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.model.multimodal import PromptPart, messages_from_parts
from mstar.model.multimodal_decoder import MIXED_SPLIT, DeclaredDecoderModel
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)


class Gemma4Model(DeclaredDecoderModel):
    NAME = "Gemma 4"
    METADATA_FILES = (
        "config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs: Any):
        super().__init__(model_path_hf, cache_dir)
        self.config = Gemma4Config.from_hf(self.local_dir)
        # a chat turn also ends on the ids generation_config.json lists
        generation = Path(self.local_dir) / "generation_config.json"
        if generation.exists():
            eos = json.loads(generation.read_text()).get("eos_token_id") or ()
            eos = (eos,) if isinstance(eos, int) else tuple(eos)
            ids = tuple(dict.fromkeys((*self.config.stop_token_ids, *eos)))
            self.config = dataclasses.replace(self.config, stop_token_ids=ids)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        t = self.config.text
        # Gemma 4 attends at scale 1: its q and k norms carry the scale
        attend = Attend(q_heads=t.num_attention_heads, scale=1.0)
        return [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=t.sliding_layers,
                entry=KVEntry(heads=t.num_key_value_heads, head_dim=t.head_dim),
                max_len=t.max_position_embeddings,
                # The reference rounds cos/sin to the activations' dtype, as this table does. It also
                # rounds each product before the add, which the rope kernel's fp32 rotation doesn't:
                # a rounding-level difference, like the fused residual add + norm's.
                positions=Positions(rope=Rope(theta=t.sliding_rope_theta, table_dtype=torch.bfloat16)),
                reads={SLIDING_ATTN: Read(mask=Window(t.sliding_window), op=attend)},
            ),
            # rotated in the forward (`ProportionalRope`), at the sliding array's positions
            Array(
                GLOBAL_KV, nodes={"LLM"}, layers=t.global_layers,
                entry=KVEntry(heads=t.num_global_key_value_heads, head_dim=t.global_head_dim),
                max_len=t.max_position_embeddings,
                reads={GLOBAL_ATTN: Read(mask=Causal(), op=attend)},
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=t.vocab_size, penalty=True,
                min_p=self._sampler_spec(t.vocab_size).enable_min_p,
            ),
        ]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        return {SLIDING_ATTN: {"splits": (MIXED_SPLIT,)}, GLOBAL_ATTN: {"splits": (MIXED_SPLIT,)}}

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        # not yet dropped: no drop and rebuild has run through these two pools
        return {}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        from mstar.model.gemma4.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        return {"LLM": (
            ChunkingPolicy(walks=(PREFILL_TEXT,), chunkable=True, max_batch_tokens=budget),
            # carries the budget for the steps that mix a chunk with decode rows
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),
        )}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # No prefix keys: a pool that keeps a sliding window doesn't prefix cache yet, and
        # the global pool alone can't skip a prefix the sliding layers recompute.
        label = {"main": KVLabel(growth=(("decode", self.DECODE_LOOP),))}
        return {KV_CACHE: label, GLOBAL_KV: label}

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        layout = out.metadata["state_layout"]
        # every step writes both arrays alike
        layout[GLOBAL_KV] = layout[KV_CACHE]
        out.metadata.pop("keyed_spans", None)
        return out

    # -----------------------------------------------------------------------
    # I/O
    # -----------------------------------------------------------------------

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        template_kwargs = {}
        enable_thinking = kwargs.get("enable_thinking")
        if enable_thinking is not None:
            if not isinstance(enable_thinking, bool):
                raise ValueError(f"enable_thinking must be a boolean; got {enable_thinking!r}")
            template_kwargs["enable_thinking"] = enable_thinking
        try:
            text = self.tokenizer.apply_chat_template(
                messages_from_parts(parts), tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"Gemma 4's chat template refused the chat: {exc}") from exc
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 under bf16 autocast, as the model has served; the global layers' RoPE
        frequencies stay fp32 (bf16 puts a global angle off by radians a few thousand
        positions in)."""
        del node_name
        return NodePrecision(torch.bfloat16, fp32_modules=("*.global_inv_freq",), autocast=True)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name != "LLM":
            return None
        from mstar.model.gemma4.components.language_model import Gemma4ForCausalLM
        from mstar.model.gemma4.submodules import LLMSubmodule
        from mstar.model.gemma4.weight_loader import load_text_weights

        if precision.param_dtype != torch.bfloat16:
            # the sliding RoPE table rounds to bf16, as the reference's cos/sin do (`declare_state`)
            raise NotImplementedError(f"Gemma 4 runs in bfloat16, not {precision.param_dtype}")
        text = self.config.text
        model = self._build(lambda: Gemma4ForCausalLM(text, tp_group), precision, device, "model")
        load_text_weights(model, self._resolve_weights(), text, device=device)
        model.requires_grad_(False).eval()
        logger.info("Loaded the Gemma 4 LLM onto %s", device)
        return LLMSubmodule(model, self.config, self.encoders)
