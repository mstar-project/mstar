"""OpenAI's gpt-oss-20b and gpt-oss-120b: one ``LLM`` node on the shared decoder scaffold, text in and out.

The chat is OpenAI's harmony format, which the checkpoint's own template renders; a reply streams back as the
model writes it, its channel markers kept (`TextChunkDetokenizer` keeps special tokens), so a client sees the
``analysis`` channel's reasoning and the ``final`` channel's answer as harmony text. Decoding stops at
``<|return|>``, ``<|call|>`` (a tool call, which the client runs) or ``<|endoftext|>``.
"""
import logging
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError

from mstar.engine.precision import NodePrecision, apply_precision
from mstar.engine.state import Array, Attend, Causal, KVEntry, Positions, Read, Rope, Sampler, Window
from mstar.model.gpt_oss.config import ATTN_FULL, ATTN_SLIDING, KV_CACHE, SAMPLER, GptOssConfig
from mstar.model.keys import MIXED
from mstar.model.multimodal import PromptPart, chat_turns
from mstar.model.multimodal_decoder import MIXED_SPLIT, DeclaredDecoderModel
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)

_REASONING_EFFORTS = ("low", "medium", "high")
_FINAL = "<|channel|>final<|message|>"
_MESSAGE_ENDS = ("<|return|>", "<|end|>")


def harmony_final(content: str) -> str:
    """A past assistant turn as the template takes it. A client sends back the harmony text this model replied with,
    markers and all, which the template refuses; it renders a past turn's final message alone and drops its
    reasoning, so the turn keeps the text after its last final-channel header, up to that message's end. Only a
    reply, which opens on a channel header, is read so: other text goes to the template as it is."""
    if not content.lstrip().startswith("<|channel|>"):
        return content
    if "<|call|>" in content:
        # the template renders a past call from a message's tool_calls, which the chat layer doesn't carry
        raise ValueError("a past assistant turn makes a tool call (<|call|>); gpt-oss's tool calls aren't served")
    _, found, final = content.rpartition(_FINAL)
    if not found:
        # cut off while reasoning
        return ""
    for end in _MESSAGE_ENDS:
        final = final.split(end, 1)[0]
    return final


class GptOssModel(DeclaredDecoderModel):
    NAME = "gpt-oss"
    METADATA_FILES = (
        "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, experts_backend: str | None = None):
        """``experts_backend`` (the serving config's ``model_kwargs``): ``flashinfer_sm90`` or ``bf16``
        (`Mxfp4Experts`); None picks FlashInfer's on Hopper and bf16 elsewhere."""
        from transformers import AutoTokenizer

        from mstar.model.components.mxfp4_moe import BACKENDS

        if experts_backend is not None and experts_backend not in BACKENDS:
            raise ValueError(f"experts_backend is one of {BACKENDS} or unset, got {experts_backend!r}")
        self.experts_backend = experts_backend
        super().__init__(model_path_hf, cache_dir)
        self.config = GptOssConfig.from_hf(self.local_dir)
        # generation_config.json samples with no temperature or top-p of its own; OpenAI's recommended 1.0 and 1.0
        self.sampling_defaults = {"temperature": 1.0, "top_p": 1.0, **self.sampling_defaults}
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, local_files_only=True)

    def _resolve_weights(self) -> str:
        """The HF-format snapshot alone: the repos also hold the weights again as OpenAI's own checkpoint
        (``original/``) and for Metal (``metal/``), as large as the model itself."""
        if Path(self.model_path_hf).is_dir():
            return self.model_path_hf
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id=self.model_path_hf, cache_dir=self.cache_dir, ignore_patterns=["original/*", "metal/*"],
        )

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c = self.config
        every = frozenset(range(c.num_hidden_layers))
        sliding = frozenset(i for i, s in enumerate(c.is_sliding) if s)
        attend = Attend(q_heads=c.num_attention_heads, sinks=True)
        return [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=every,
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings,
                # the reference rounds its YaRN cos/sin to bf16 before rotating
                positions=Positions(rope=Rope(
                    theta=c.rope_theta, rotary_dim=c.head_dim, table_dtype=torch.bfloat16, yarn=c.yarn,
                )),
                reads={
                    ATTN_SLIDING: Read(mask=Window(c.sliding_window), op=attend, layers=sliding),
                    ATTN_FULL: Read(mask=Causal(), op=attend, layers=every - sliding),
                },
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=c.vocab_size, penalty=True,
                min_p=self._sampler_spec(c.vocab_size).enable_min_p,
            ),
        ]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        return {ATTN_SLIDING: {"splits": (MIXED_SPLIT,)}, ATTN_FULL: {"splits": (MIXED_SPLIT,)}}

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        # not yet dropped: no drop and rebuild has run through its sliding-window KV pool
        return {}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        from mstar.model.gpt_oss.submodules import GptOssLLMSubmodule

        budget = GptOssLLMSubmodule.MAX_BATCH_TOKENS
        return {"LLM": (
            ChunkingPolicy(walks=(GptOssLLMSubmodule.PREFILL_WALK,), chunkable=True, max_batch_tokens=budget),
            # carries the budget for the steps that mix a chunk with decode rows
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),
        )}

    # -----------------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------------

    def request_kwargs(self) -> frozenset[str]:
        # the harmony template reads no enable_thinking; its reasoning has three efforts, never off
        return (super().request_kwargs() - {"enable_thinking"}) | {"reasoning_effort"}

    def _prompt_ids(
        self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs,
    ) -> torch.Tensor:
        effort = kwargs.get("reasoning_effort")
        if effort is not None and effort not in _REASONING_EFFORTS:
            raise ValueError(f"{self.NAME}'s reasoning_effort is one of {_REASONING_EFFORTS}, got {effort!r}")
        messages = []
        for turn in chat_turns(parts):
            text = "".join(part.text or "" for part in turn.parts)
            messages.append({"role": turn.role, "content": harmony_final(text) if turn.role == "assistant" else text})
        template_kwargs = {} if effort is None else {"reasoning_effort": effort}
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"{self.NAME}'s chat template refused the chat: {exc}") from exc
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 under bf16 autocast, as the model has served; the attention sinks stay fp32, as
        the kernel reads them (the checkpoint's bf16 values convert exactly)."""
        del node_name
        return NodePrecision(torch.bfloat16, fp32_modules=("*.sinks",), autocast=True)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        from mstar.model.gpt_oss.language_model import GptOssForCausalLM
        from mstar.model.gpt_oss.submodules import GptOssLLMSubmodule
        from mstar.model.gpt_oss.weight_loader import load_weights

        if node_name != "LLM":
            return None
        # built on the device, so no host copy of the weights is made and moved, and in the
        # policy's dtypes before the weights load
        torch.set_default_dtype(precision.param_dtype)
        try:
            with torch.device(device):
                model = apply_precision(GptOssForCausalLM(self.config, tp_group), precision, "model")
        finally:
            torch.set_default_dtype(torch.float32)
        load_weights(model, Path(self._resolve_weights()), device=device)
        # a serving config that raises the step budget past this, or turns chunking off, runs its larger steps on the
        # largest bucket's tactic
        backend = model.finalize(self.experts_backend, max_tokens=GptOssLLMSubmodule.MAX_BATCH_TOKENS)
        model.requires_grad_(False).eval()
        logger.info("Loaded %s onto %s; its MXFP4 experts run on %s", self.NAME, device, backend)
        return GptOssLLMSubmodule(model, self.config)
