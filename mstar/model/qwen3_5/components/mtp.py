"""Qwen3.5's multi-token-prediction layer (the checkpoint's ``mtp.*``), which drafts for speculative decoding.

Row ``p`` takes the stack's normed output at ``p`` and the embedding of the token at ``p + 1``, and its output, through
the stack's LM head, predicts the token at ``p + 2``: ``norm(layer(fc([norm_e(embed) | norm_h(hidden)])))``. Its one
gated full-attention layer keeps its K/V as one more layer of the KV array (`Qwen3_5Config.mtp_layer`), at the row's
own position, so it shares the stack's pages, positions and settle.
"""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.qwen3_5.components.language_model import RopeCache, _build_full_attn_layer, _norm
from mstar.model.qwen3_5.config import Qwen3_5Config


def mtp_draft_tokens(config: Qwen3_5Config, value: object) -> int:
    """The drafts a decode step verifies, a deployment's ``mtp_num_draft_tokens``: 0 (off) or more, on a checkpoint
    whose MTP layer this build drafts with."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"mtp_num_draft_tokens must be an integer from 0 (off), got {value!r}")
    if value:
        check_mtp_layer(config)
    return value


def check_mtp_layer(config: Qwen3_5Config) -> None:
    """Refuse a checkpoint whose MTP layers this build doesn't draft with."""
    if config.mtp_num_hidden_layers != 1:
        raise ValueError(f"Qwen3.5 drafts with one MTP layer, and the checkpoint has {config.mtp_num_hidden_layers}")
    if config.mtp_use_dedicated_embeddings:
        # drafting through the stack's table instead would accept next to nothing
        raise ValueError("the checkpoint's MTP layer has its own embedding table (mtp_use_dedicated_embeddings), "
                         "which this build doesn't load")


class Qwen3_5MTP(nn.Module):
    """``fc``, its two input norms, one decoder layer writing KV layer ``config.mtp_layer``, and the final norm."""

    def __init__(self, config: Qwen3_5Config, comm_group: CommGroup):
        super().__init__()
        check_mtp_layer(config)
        hidden = config.hidden_size
        self.comm_group = comm_group
        # replicated: its input is the replicated hidden state
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = _norm(config)
        self.pre_fc_norm_hidden = _norm(config)
        self.rope_cache = RopeCache()
        self.layers = nn.ModuleList([_build_full_attn_layer(config, self.rope_cache, comm_group, config.mtp_layer)])
        self.norm = _norm(config)
        layer = self.layers[0]
        # the residual adds fuse into the next norm, which also reduces the TP partial sums
        layer.self_attn.o_proj.reduce_results = False
        layer.mlp.down_proj.reduce_results = False

    def _input(self, hidden: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat((self.pre_fc_norm_embedding(embeds), self.pre_fc_norm_hidden(hidden)), dim=-1))

    def _after_attention(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        cg = self.comm_group if self.comm_group.world_size > 1 else None
        layer = self.layers[0]
        h, residual = layer.post_attention_layernorm.forward_residual(h, x, cg)
        normed, _ = self.norm.forward_residual(layer.mlp(h), residual, cg)
        return normed

    def forward(
        self, hidden: torch.Tensor, embeds: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor],
        keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Every row through attention, its K/V a kept add; past attention only the rows ``keep`` indexes (all by
        default), whose outputs it returns."""
        x = self._input(hidden, embeds)
        self.rope_cache.set(*cos_sin)
        layer = self.layers[0]
        h = layer.self_attn(layer.input_layernorm(x))
        if keep is not None:
            h, x = h.index_select(0, keep), x.index_select(0, keep)
        return self._after_attention(h, x)

    def forward_block_row(
        self, hidden: torch.Tensor, embeds: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor], row: int,
        block: int, rows: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """One draft pass, a row per request at ``row`` of the verify block, its K/V a scratch add
        (`Qwen3_5Attention.forward_block_row`); ``cos_sin`` the row's tables."""
        x = self._input(hidden, embeds)
        self.rope_cache.set(*cos_sin)
        layer = self.layers[0]
        h = layer.self_attn.forward_block_row(layer.input_layernorm(x), row, block, rows)
        return self._after_attention(h, x)
