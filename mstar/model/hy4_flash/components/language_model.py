"""The assembled Hy4-flash text backbone: decoder layers over iHC streams, the streams' head, and the fp32 LM head.
Module names follow the checkpoint's, so the loader maps names one to one."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.components import RMSNorm, fp32_logits
from mstar.model.components import hyper_connection_kernels as hck
from mstar.model.components.distributed import ColumnParallelLinear, VocabParallelEmbedding
from mstar.model.hy4_flash.components.attention import Hy4Attention
from mstar.model.hy4_flash.components.engram import EngramLayer
from mstar.model.hy4_flash.components.ihc import HCSite, HyperConnection, HyperHead, merge
from mstar.model.hy4_flash.components.moe import DenseMLP, LatentMoE

# a block's output and the gains it is written back with, which the next read writes first
Write = tuple[torch.Tensor, torch.Tensor]


def _fused_read(hc: HyperConnection | HyperHead, norm: RMSNorm, streams: torch.Tensor, write: Write | None):
    """A hyper-connection's read (a block's, or the head's) and the norm after it through the fused kernels, ``write``
    written first: the streams, the post gains (None at the head) and the normed input."""
    head = isinstance(hc, HyperHead)
    fn, scale, base = ((hc.hc_head_fn, hc.hc_head_scale, hc.hc_head_base) if head
                       else (hc.hc_fn, hc.hc_scale, hc.hc_base))
    return hck.hc_read(streams, fn, scale, base, norm.weight, rms_eps=hc.norm_eps, hc_eps=hc.hc_eps,
                       norm_eps=norm.variance_epsilon, magnitude=None if head else hc.magnitude, write=write)


class Hy4DecoderLayer(nn.Module):
    """Engram (on its layers) into the streams, then attention and the FFN, each read from and written back into the
    streams by its hyper-connection. Each block ends in its sandwich norm (``self_attn.post_proj_norm``, the FFN's
    ``post_fc2_norm`` / ``combine_output_norm``). A layer takes the previous layer's FFN write, which its first read
    writes back, and leaves its own to the next: with the fused kernels (``fused_hc``) each write rides the read
    after it."""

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
        # the reads through `hyper_connection_kernels` where they serve the streams
        self.fused_hc = config.tuned_kernels

    def forward(self, streams: torch.Tensor, position_ids: torch.Tensor, ngrams: torch.Tensor | None,
                engram_mask: torch.Tensor | None, write: Write | None = None) -> tuple[torch.Tensor, Write]:
        """The streams after this layer's attention and the FFN's write, which the caller passes on."""
        if self.engram_layer is not None:
            # the Engram block reads the streams themselves
            if write is not None:
                streams, write = self.mlp_out(*write, streams), None
            streams = streams + self.engram_layer(streams, ngrams, engram_mask)
        streams, post, x = self.attn_in(streams, write)
        streams, post, x = self.mlp_in(post, self.self_attn(x, position_ids), streams)
        return streams, (post, self.mlp(x))

    def _fused(self, streams: torch.Tensor) -> bool:
        return self.fused_hc and hck.available(streams)

    # the elementwise work between the blocks, each a region the engine may compile on its own (unfused)
    def attn_in(self, streams: torch.Tensor, write: Write | None = None):
        """``write`` written back, then the attention block's input: its hyper-connection's read of the streams,
        normed. Returns the streams, the read's post gains and the input."""
        if self._fused(streams):
            return _fused_read(self.hc_attn_layer.hc_pre, self.input_layernorm, streams, write)
        if write is not None:
            streams = merge(*write, streams)
        post, x = self.hc_attn_layer(streams)
        return streams, post, self.input_layernorm(x)

    def mlp_in(self, post: torch.Tensor, y: torch.Tensor, streams: torch.Tensor):
        """The attention block's output written back, and the FFN block's normed input."""
        if self._fused(streams):
            return _fused_read(self.hc_mlp_layer.hc_pre, self.post_attention_layernorm, streams, (post, y))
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
        write = None
        for layer in self.layers:
            streams, write = layer(streams, position_ids, ngrams, engram_mask, write)
        if rows is not None:
            streams = streams.index_select(0, rows)
            write = (write[0].index_select(0, rows), write[1].index_select(0, rows))
        return self.head(streams, write)

    def head(self, streams: torch.Tensor, write: Write) -> torch.Tensor:
        """The last FFN's write, then the streams' collapse and the model's norm."""
        if self.layers[-1]._fused(streams):
            return _fused_read(self.hc_head, self.norm, streams, write)[2]
        return self.norm(self.hc_head(merge(*write, streams)))


class Hy4FlashForCausalLM(nn.Module):
    """The text tower and its LM head, which runs in fp32 as the reference keeps it: the hidden states in fp32 against
    the head's weights, which the checkpoint stores in bf16 and which stay so."""

    def __init__(self, config, comm_group: CommGroup | None = None):
        super().__init__()
        self.config = config
        self.model = Hy4FlashLanguageModel(config, comm_group)
        self.lm_head = ColumnParallelLinear(comm_group or CommGroup.trivial(), input_size=config.hidden_size,
                                            output_size=config.vocab_size, bias=False, gather_output=True)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self.lm_head
        with torch.autocast(hidden.device.type, enabled=False):
            x = hidden.float()
            if head.weight.dtype == torch.float32:
                return head(x)
            # this rank's columns of the head's window (`ColumnParallelLinear.output_start`), on one path on every rank
            start = head._local_output_start
            w = head.weight[start:]
            # no kernel here (the CPU): the weights widened for the call
            local = fp32_logits.fp32_logits(x, w) if fp32_logits.available(x, w) else F.linear(x, w.float())
            if start:
                local = F.pad(local, (start, 0), value=float("-inf"))
            return head._gather(local)

    def forward(self, input_ids, position_ids, ngrams=None, engram_mask=None, rows=None) -> torch.Tensor:
        return self.logits(self.model(input_ids, position_ids, ngrams, engram_mask, rows))
