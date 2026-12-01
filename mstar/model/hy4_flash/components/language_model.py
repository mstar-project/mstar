"""The assembled Hy4-flash text backbone: decoder layers over iHC streams, the streams' head, and the fp32 LM head.
Module names follow the checkpoint's, so the loader maps names one to one."""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.components import RMSNorm
from mstar.model.components.distributed import ColumnParallelLinear, VocabParallelEmbedding
from mstar.model.hy4_flash.components.attention import Hy4Attention
from mstar.model.hy4_flash.components.engram import EngramLayer
from mstar.model.hy4_flash.components.ihc import HCSite, HyperHead, merge
from mstar.model.hy4_flash.components.moe import DenseMLP, LatentMoE


class Hy4DecoderLayer(nn.Module):
    """Engram (on its layers) into the streams, then attention and the FFN, each read from and written back into the
    streams by its hyper-connection. Each block ends in its sandwich norm (``self_attn.post_proj_norm``, the FFN's
    ``post_fc2_norm`` / ``combine_output_norm``)."""

    def __init__(self, config, layer_idx: int, comm_group: CommGroup | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.engram_layer = (EngramLayer(config, layer_idx, comm_group)
                             if layer_idx in config.engram_layers else None)
        self.hc_attn_layer = HCSite(config)
        self.hc_mlp_layer = HCSite(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Hy4Attention(config, config.layer_types[layer_idx], layer_idx, comm_group)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        dense = config.mlp_layer_types[layer_idx] == "dense"
        self.mlp = DenseMLP(config, comm_group) if dense else LatentMoE(config, comm_group)

    def forward(self, streams: torch.Tensor, position_ids: torch.Tensor, ngrams: torch.Tensor | None,
                engram_mask: torch.Tensor | None) -> torch.Tensor:
        if self.engram_layer is not None:
            streams = streams + self.engram_layer(streams, ngrams, engram_mask)
        post, x = self.attn_in(streams)
        streams, post, x = self.mlp_in(post, self.self_attn(x, position_ids), streams)
        return self.mlp_out(post, self.mlp(x), streams)

    # the elementwise work between the blocks, each a region the engine may compile on its own
    def attn_in(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The attention block's input: its hyper-connection's read of the streams, normed."""
        post, x = self.hc_attn_layer(streams)
        return post, self.input_layernorm(x)

    def mlp_in(self, post: torch.Tensor, y: torch.Tensor, streams: torch.Tensor):
        """The attention block's output written back, and the FFN block's normed input."""
        streams = merge(post, y, streams)
        post, x = self.hc_mlp_layer(streams)
        return streams, post, self.post_attention_layernorm(x)

    def mlp_out(self, post: torch.Tensor, y: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
        """The FFN block's output written back."""
        return merge(post, y, streams)


class Hy4FlashLanguageModel(nn.Module):
    """``model.*`` of the checkpoint's text tower."""

    def __init__(self, config, comm_group: CommGroup | None = None):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size, embedding_dim=config.hidden_size, comm_group=comm_group,
            padding_idx=config.pad_token_id,
        )
        self.layers = nn.ModuleList([Hy4DecoderLayer(config, i, comm_group) for i in range(config.num_hidden_layers)])
        self.hc_head = HyperHead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, ngrams: torch.Tensor | None = None,
                engram_mask: torch.Tensor | None = None, rows: torch.Tensor | None = None) -> torch.Tensor:
        """``(T,)`` ids -> the normed hidden states, of ``rows`` alone when given (the rows the caller samples)."""
        x = self.embed_tokens(input_ids)
        streams = x.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()
        for layer in self.layers:
            streams = layer(streams, position_ids, ngrams, engram_mask)
        if rows is not None:
            streams = streams.index_select(0, rows)
        return self.norm(self.hc_head(streams))


class Hy4FlashForCausalLM(nn.Module):
    """The text tower and its LM head, which runs in fp32 as the reference keeps it."""

    def __init__(self, config, comm_group: CommGroup | None = None):
        super().__init__()
        self.config = config
        self.model = Hy4FlashLanguageModel(config, comm_group)
        self.lm_head = ColumnParallelLinear(comm_group or CommGroup.trivial(), input_size=config.hidden_size,
                                            output_size=config.vocab_size, bias=False, gather_output=True)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            return self.lm_head(hidden.float())

    def forward(self, input_ids, position_ids, ngrams=None, engram_mask=None, rows=None) -> torch.Tensor:
        return self.logits(self.model(input_ids, position_ids, ngrams, engram_mask, rows))
