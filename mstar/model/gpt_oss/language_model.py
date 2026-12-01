"""gpt-oss's text stack: alternating sliding-window (128) and full attention layers, each a GQA attention with
learned sinks and a top-4 MoE of MXFP4 experts.

Ported from transformers' ``modeling_gpt_oss.py`` (Apache-2.0). Per layer: pre-norm attention (biased q/k/v/o,
YaRN RoPE on every layer, one sink logit per head in the softmax), then a pre-norm MoE: a biased router whose top-4
logits are softmaxed, and experts with biases and a clamped SwiGLU.

Every layer writes one paged KV cache, which keeps only the window of the sliding layers' K/V; they read it through
a windowed `Attend`, the full ones through a causal one.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.engine.state import add_read, rope
from mstar.model.components import RMSNorm
from mstar.model.components.attention import Attention
from mstar.model.components.distributed import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from mstar.model.components.mxfp4_moe import FLASHINFER_SM90, Mxfp4Experts
from mstar.model.gpt_oss.config import ATTN_FULL, ATTN_SLIDING, KV_CACHE, GptOssConfig
from mstar.utils.fused_moe.mxfp4 import autotune_flashinfer_sm90


class GptOssAttention(Attention):
    """GQA with biased projections and learned sinks, sharded by head."""

    def __init__(self, config: GptOssConfig, layer_idx: int, comm_group: CommGroup):
        sliding = config.is_sliding[layer_idx]
        super().__init__(
            hidden_size=config.hidden_size, num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim, qkv_bias=True, o_bias=True,
            attn_key=ATTN_SLIDING if sliding else ATTN_FULL, kv_key=KV_CACHE,
            # every layer rotates, by the array's declared YaRN `Rope`
            pos_key=KV_CACHE, layer=layer_idx,
        )
        tp = comm_group.world_size
        self.tp_rank = comm_group.rank
        self.num_heads = divide(config.num_attention_heads, tp)
        self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
        self.qkv_proj = QKVParallelLinear(
            comm_group=comm_group, hidden_size=config.hidden_size, head_size=config.head_dim,
            total_num_heads=config.num_attention_heads, total_num_kv_heads=config.num_key_value_heads, bias=True,
        )
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.o_proj = RowParallelLinear(
            comm_group=comm_group, input_size=config.num_attention_heads * config.head_dim,
            output_size=config.hidden_size, bias=True, input_is_parallel=True, reduce_results=True,
        )
        # fp32: the kernel reads them so, and the checkpoint's bf16 values convert exactly
        self.sinks = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False)
        self.sinks.weight_loader = self._load_sinks

    def _load_sinks(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None) -> None:
        """This rank's heads of the checkpoint's ``(num_attention_heads,)`` sinks."""
        param.data.copy_(loaded_weight.narrow(0, self.tp_rank * self.num_heads, self.num_heads))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[0]
        q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        q, k, v = self.qkv_proj(hidden_states).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(n, self.num_heads, self.head_dim)
        k = k.view(n, self.num_kv_heads, self.head_dim)
        v = v.view(n, self.num_kv_heads, self.head_dim)
        q, k = rope(self.state, q, k)
        out = add_read(self.state, self.layer, q, k=k, v=v, sinks=self.sinks)
        return self.o_proj(out.reshape(n, q_dim))


class GptOssRouter(nn.Module):
    """``softmax(top_k(x W^T + b))``: the top-k logits renormalized among themselves."""

    def __init__(self, config: GptOssConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.weight = nn.Parameter(torch.empty(config.num_local_experts, config.hidden_size))
        self.bias = nn.Parameter(torch.empty(config.num_local_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(hidden_states, self.weight, self.bias)
        top, ids = torch.topk(logits, self.top_k, dim=-1)
        return torch.softmax(top.float(), dim=-1), ids


class GptOssMoE(nn.Module):
    def __init__(self, config: GptOssConfig):
        super().__init__()
        self.router = GptOssRouter(config)
        self.experts = Mxfp4Experts(
            num_experts=config.num_local_experts, hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size, swiglu_alpha=config.swiglu_alpha,
            swiglu_limit=config.swiglu_limit,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weights, ids = self.router(hidden_states)
        return self.experts(hidden_states, weights, ids)


class GptOssDecoderLayer(nn.Module):
    def __init__(self, config: GptOssConfig, layer_idx: int, comm_group: CommGroup):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GptOssAttention(config, layer_idx, comm_group)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = GptOssMoE(config)


class GptOssTextModel(nn.Module):
    def __init__(self, config: GptOssConfig, comm_group: CommGroup | None = None):
        super().__init__()
        comm_group = comm_group or CommGroup.trivial()
        if comm_group.world_size > 1:
            # the MXFP4 experts hold every expert whole on one rank (`Mxfp4Experts`)
            raise ValueError(
                f"gpt-oss runs on one GPU here, not a TP group of {comm_group.world_size}: tensor and expert "
                "parallelism of its MXFP4 experts aren't implemented"
            )
        self.comm_group = comm_group
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, comm_group=comm_group)
        self.layers = nn.ModuleList(GptOssDecoderLayer(config, i, comm_group) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        # each residual add is deferred into the next norm, which updates the stream in place
        residual = embeds.clone()
        h = self.layers[0].input_layernorm(embeds)
        out = None
        for layer in self.layers:
            if out is not None:
                h, residual = layer.input_layernorm.forward_residual(out, residual)
            a = layer.self_attn(h)
            h, residual = layer.post_attention_layernorm.forward_residual(a, residual)
            out = layer.mlp(h)
        normed, _ = self.norm.forward_residual(out, residual)
        return normed


class GptOssForCausalLM(nn.Module):
    """The decoder contract `SampledTokenDecoder` drives."""

    def __init__(self, config: GptOssConfig, comm_group: CommGroup | None = None):
        super().__init__()
        self.config = config
        self.model = GptOssTextModel(config, comm_group)
        # gathers the vocab so the sampler is TP-oblivious
        self.lm_head = ColumnParallelLinear(
            comm_group=self.model.comm_group, input_size=config.hidden_size,
            output_size=config.vocab_size, bias=False, gather_output=True,
        )

    def finalize(self, experts_backend: str | None = None) -> str:
        """Lay out every layer's experts for the device's kernel, once the weights are loaded, and tune FlashInfer's
        MoE for their shape (every layer shares it). Returns the backend."""
        backends = {layer.mlp.experts.finalize(experts_backend) for layer in self.model.layers}
        (backend,) = backends
        if backend == FLASHINFER_SM90:
            experts = self.model.layers[0].mlp.experts
            autotune_flashinfer_sm90(experts._flashinfer, self.config.num_experts_per_tok,
                                     self.model.embed_tokens.weight.dtype)
        return backend

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(self, embeds: torch.Tensor, *, label: str) -> torch.Tensor:
        # each row's label comes from the step's segments, so ``label`` goes unread
        return self.model(embeds)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)
