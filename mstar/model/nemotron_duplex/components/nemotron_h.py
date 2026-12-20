"""Nemotron-H hybrid Mamba-2 / attention / MLP backbone for Nemotron Duplex (the ``nano`` LLM).

Delegates the shared hybrid backbone layers to :mod:`mstar.model.components.nemotron_h`
and wraps them in :class:`NemotronHForCausalLM` with the duplex checkpoint's
``stt_model.`` remapper and optional ``function_head``.
"""

from __future__ import annotations

import torch
from torch import nn

from mstar.model.components.nemotron_h import (
    Mamba2Mixer,
    NemotronHAttention,
    NemotronHCache,
    NemotronHMLP,
    _rms_fp32,
)
from mstar.model.components.nemotron_h import (
    NemotronHBlock as _SharedNemotronHBlock,
)
from mstar.model.components.nemotron_h import (
    NemotronHLLM as _SharedNemotronHLLM,
)
from mstar.model.components.norm import MambaRMSNormGated
from mstar.model.nemotron_duplex.config import MAMBA_STATE, NANO_ATTN, NANO_KV, NanoConfig

_RMSNormGated = MambaRMSNormGated


class NemotronHBlock(_SharedNemotronHBlock):
    """Pre-norm residual block bound to Nemotron Duplex's state keys."""

    def __init__(self, config: NanoConfig, kind: str, layer_idx: int):
        super().__init__(config, kind, layer_idx, attn_key=NANO_ATTN, kv_key=NANO_KV, mamba_key=MAMBA_STATE)


class NemotronHLLM(_SharedNemotronHLLM):
    """The ``llm`` container bound to Nemotron Duplex's state keys."""

    def __init__(self, config: NanoConfig):
        super().__init__(config, attn_key=NANO_ATTN, kv_key=NANO_KV, mamba_key=MAMBA_STATE)


class NemotronHForCausalLM(nn.Module):
    def __init__(self, config: NanoConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.llm = NemotronHLLM(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Function-calling head (custom_outputs: function_tokens/function_logits).
        if config.has_function_head:
            self.function_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(self, input_embeds) -> torch.Tensor:
        return self.llm(input_embeds)

    def offline_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence offline forward: ``input_ids`` (L,) -> logits (L, vocab)."""
        hidden = self.embed_tokens(input_ids)
        hidden = self.llm.offline_forward(hidden)
        return self.lm_head(hidden)

    def prefill(self, input_embeds: torch.Tensor):
        """Cached O(T) prefill over embeddings."""
        return self.llm.prefill(input_embeds)

    def decode_step(self, input_embed: torch.Tensor, cache: NemotronHCache) -> torch.Tensor:
        """Cached O(T) decode of one token."""
        return self.llm.decode_step(input_embed, cache)

    @staticmethod
    def remap(name: str) -> str | None:
        """Map a composite-checkpoint key to a nano param path, or ``None`` to skip."""
        if not name.startswith("stt_model."):
            return None
        rest = name[len("stt_model."):]
        if rest.startswith(("embed_tokens.", "lm_head.", "function_head.", "llm.")):
            return rest
        return None

    def load_weights(self, weights):
        from mstar.model.loader import load_hf_weights

        return load_hf_weights(self, weights, stacked_params=[], name_remapper=self.remap)


__all__ = [
    "Mamba2Mixer",
    "MambaRMSNormGated",
    "NemotronHAttention",
    "NemotronHBlock",
    "NemotronHCache",
    "NemotronHForCausalLM",
    "NemotronHLLM",
    "NemotronHMLP",
    "_RMSNormGated",
    "_rms_fp32",
]
