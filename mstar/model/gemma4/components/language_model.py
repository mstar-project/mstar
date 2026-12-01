"""Gemma 4's text stack: five sliding-window layers to one global, on two KV arrays.

Ported from transformers' ``modeling_gemma4.py`` (Apache-2.0). Per layer: four
sandwich RMSNorms (plain ``weight``, not Gemma 3's ``1 + weight``) around
attention and a gelu-tanh MLP, and the layer's output scaled by its learned
``layer_scalar``. Attention runs at softmax scale 1: q and k are RMS-normed with
a weight, v without one.

* Sliding layers: ``head_dim`` 256, ``num_key_value_heads``, default RoPE at
  theta 10k through the sliding array's positions, a 1024-token window.
* Global layers: ``global_head_dim`` 512 and ``num_global_key_value_heads``; with
  ``attention_k_eq_v`` they have no ``v_proj`` and V is the key projection
  before its norm and rotation. "Proportional" RoPE rotates only the first
  quarter of the angles, at ``theta^(-2i / 512)``, which no position resource
  computes, so `ProportionalRope` builds those angles from the step's positions.
* 26B-A4B: beside each layer's dense MLP, 128 experts (top 8) routed off the
  attention residual; the two branches are post-normed apart, summed, and
  post-normed again.

TP shards by head. The post-norms sit between each row-parallel projection and
its residual add, so each reduces its projection's partial sums in one fused
all-reduce + norm kernel (the MoE branch's experts reduce in theirs).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.state import add_read, rope
from mstar.model.components import RMSNorm
from mstar.model.components.decoder_layer import eager_frame
from mstar.model.components.distributed import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from mstar.model.components.distributed.mlp import ParallelGatedMLP
from mstar.model.components.gemma4 import Gemma4TextConfig, inv_freq_proportional
from mstar.model.components.moe import FusedExperts
from mstar.model.components.norm import rms_norm_no_weight
from mstar.model.gemma4.config import GLOBAL_KV, KV_CACHE

try:
    from mstar.utils.fused_moe import fused_experts as _fused_experts
except ImportError:  # pragma: no cover -- no triton
    _fused_experts = None


class ProportionalRope:
    """The global layers' rotation at this step's positions, built once a step.

    Only the first ``rotated`` of the ``head_dim // 2`` angles have a frequency, so
    rotate-half pairs dims ``i`` and ``i + head_dim // 2`` for ``i < rotated`` and
    leaves the rest as they are. cos/sin round to the activations' dtype before
    the rotation, as the reference's do.
    """

    def __init__(self, head_dim: int, theta: float, partial: float):
        self._args = (head_dim, theta, partial)
        self.rotated = int(partial * head_dim // 2)
        self.half = head_dim // 2
        self.cos: torch.Tensor | None = None
        self.sin: torch.Tensor | None = None

    def inv_freq(self, device=None) -> torch.Tensor:
        """The rotated angles' frequencies in fp32 on ``device``, for the owner's buffer."""
        return inv_freq_proportional(*self._args, device=device)[:self.rotated]

    def set(self, positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype) -> None:
        angles = positions[:, None].float() * inv_freq
        self.cos = angles.cos().to(dtype)[:, None, :]
        self.sin = angles.sin().to(dtype)[:, None, :]

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(tokens, heads, head_dim)``."""
        r, half = self.rotated, self.half
        x1, x2 = x[..., :r], x[..., half:half + r]
        out1 = x1 * self.cos - x2 * self.sin
        out2 = x2 * self.cos + x1 * self.sin
        return torch.cat([out1, x[..., r:half], out2, x[..., half + r:]], dim=-1)


class Gemma4Attention(nn.Module):
    def __init__(
        self, config: Gemma4TextConfig, layer: int, comm_group: CommGroup, global_rope: ProportionalRope,
    ):
        super().__init__()
        self.sliding = config.is_sliding[layer]
        self.head_dim = config.head_dim if self.sliding else config.global_head_dim
        kv_heads = config.num_key_value_heads if self.sliding else config.num_global_key_value_heads
        self.k_is_v = config.attention_k_eq_v and not self.sliding
        self.eps = config.rms_norm_eps
        # q, k and v in one GEMM; without a v_proj, q and k (`qk_proj`, which the loader fills by layer)
        proj = QKVParallelLinear(
            comm_group=comm_group, hidden_size=config.hidden_size, head_size=self.head_dim,
            total_num_heads=config.num_attention_heads, total_num_kv_heads=kv_heads,
            bias=config.attention_bias, v_head_size=0 if self.k_is_v else None,
        )
        if self.k_is_v:
            self.qk_proj = proj
        else:
            self.qkv_proj = proj
        self.num_heads = proj.num_heads
        self.num_kv_heads = proj.num_kv_heads
        # returns partial sums, which `post_attention_layernorm` reduces
        self.o_proj = RowParallelLinear(
            comm_group=comm_group, input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size, bias=config.attention_bias,
            input_is_parallel=True, reduce_results=False,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.k_norm = RMSNorm(self.head_dim, eps=self.eps)
        self._state_key = KV_CACHE if self.sliding else GLOBAL_KV
        self.global_rope = global_rope
        # a layer of its array, named by its index in the stack (`pool_layers`)
        self.layer = torch.tensor(layer, device="cpu")
        self.state = None

    def bind_state(self, handles: dict) -> None:
        self.state = handles[self._state_key]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[0]
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        if self.k_is_v:
            q, k = self.qk_proj(hidden_states).split([q_dim, kv_dim], dim=-1)
            v = k
        else:
            q, k, v = self.qkv_proj(hidden_states).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = self.q_norm(q.reshape(n, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(n, self.num_kv_heads, self.head_dim))
        v = rms_norm_no_weight(v.reshape(n, self.num_kv_heads, self.head_dim), self.eps)
        if self.sliding:
            q, k = rope(self.state, q, k)
        else:
            q, k = self.global_rope.apply(q), self.global_rope.apply(k)
        out = add_read(self.state, self.layer, q, k=k, v=v)
        return self.o_proj(out.reshape(n, q_dim))


class Gemma4Router(nn.Module):
    """26B-A4B's router: the residual RMS-normed without a weight, scaled by ``scale``
    and ``hidden ** -0.5``, a softmax over every expert in fp32, the top k
    renormalized, then each weighted by its expert's ``per_expert_scale``."""

    def __init__(self, config: Gemma4TextConfig):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.top_k = config.top_k_experts
        self.root = config.hidden_size ** -0.5
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scale = nn.Parameter(torch.ones(config.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = rms_norm_no_weight(residual, self.eps)
        x = x * self.scale * self.root
        probs = F.softmax(self.proj(x), dim=-1, dtype=torch.float32)
        weights, experts = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.per_expert_scale[experts], experts


class Gemma4Experts(FusedExperts):
    """The routed experts, gelu-tanh rather than SwiGLU's silu: the fused kernel's
    ``gelu`` is the tanh approximation."""

    def _dispatch(self, hidden_states, routing_weights, selected_experts, skip_invalid, alignment=None, lora=None):
        if lora is not None:
            raise NotImplementedError("Gemma 4's experts take no LoRA")
        device = hidden_states.device.type
        if device == "meta":
            return torch.empty_like(hidden_states)
        if device == "cuda":  # NVIDIA and ROCm
            if _fused_experts is None:
                # the loop below syncs on every expert's token count, which a captured step can't
                raise RuntimeError("Gemma 4's experts need the Triton fused MoE kernel on a GPU; install triton")
            # The routing weights stay fp32, as the reference's. The kernel scales its fp32 accumulator
            # by them where the reference rounds the expert's output to bf16 first: a rounding-level
            # difference, like the fused residual add + norm's.
            return _fused_experts(
                hidden_states, self.gate_up_proj, self.down_proj, routing_weights, selected_experts,
                activation="gelu", skip_invalid=skip_invalid, alignment=alignment,
            )
        if device != "cpu":
            raise NotImplementedError(f"Gemma 4's experts run on CUDA, ROCm or the CPU, not {device}")
        return _experts_loop(
            hidden_states, self.gate_up_proj, self.down_proj, routing_weights, selected_experts,
            self.num_local_experts,
        )


def _experts_loop(
    x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, weights: torch.Tensor, experts: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """The reference's per-expert loop, off CUDA. ``experts`` may hold the sentinel
    ``num_experts``, whose slots add nothing."""
    out = torch.zeros_like(x)
    for e in range(num_experts):
        token, slot = torch.where(experts == e)
        if token.numel() == 0:
            continue
        g, u = F.linear(x[token], gate_up[e]).chunk(2, dim=-1)
        y = F.linear(F.gelu(g, approximate="tanh") * u, down[e]) * weights[token, slot, None]
        out.index_add_(0, token, y.to(out.dtype))
    return out


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self, config: Gemma4TextConfig, layer: int, comm_group: CommGroup, global_rope: ProportionalRope,
    ):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.self_attn = Gemma4Attention(config, layer, comm_group, global_rope)
        # returns partial sums, which `post_feedforward_layernorm` (with MoE, `_1`) reduces
        self.mlp = ParallelGatedMLP(
            hidden_size=hidden, intermediate_size=config.intermediate_size, comm_group=comm_group,
            activation="gelu_tanh", reduce_results=False,
        )
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)
        self.pre_feedforward_layernorm = RMSNorm(hidden, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(hidden, eps=eps)
        # a parameter, not a buffer, so the checkpoint loader reaches it
        self.layer_scalar = nn.Parameter(torch.ones(1), requires_grad=False)
        self.moe = config.enable_moe_block
        if self.moe:
            self.router = Gemma4Router(config)
            self.experts = Gemma4Experts(
                num_experts=config.num_experts, hidden_size=hidden,
                intermediate_size=config.moe_intermediate_size, comm_group=comm_group,
            )
            self.post_feedforward_layernorm_1 = RMSNorm(hidden, eps=eps)
            self.pre_feedforward_layernorm_2 = RMSNorm(hidden, eps=eps)
            self.post_feedforward_layernorm_2 = RMSNorm(hidden, eps=eps)

    def forward(self, x: torch.Tensor, h: torch.Tensor, cg: CommGroup) -> torch.Tensor:
        """``x``, the residual stream, which this overwrites, and ``h``, its input norm, in;
        the next residual stream out."""
        a = self.post_attention_layernorm(self.self_attn(h), cg)
        # one fused kernel, which normalizes the fp32 sum and stores it rounded; the reference
        # rounds the sum first, a rounding-level difference
        h, residual = self.pre_feedforward_layernorm.forward_residual(a, x)
        if not self.moe:
            m = self.post_feedforward_layernorm(self.mlp(h), cg)
        else:
            dense = self.post_feedforward_layernorm_1(self.mlp(h), cg)
            weights, experts = self.router(residual)
            routed = self.experts(self.pre_feedforward_layernorm_2(residual), weights, experts)
            m = self.post_feedforward_layernorm(dense + self.post_feedforward_layernorm_2(routed, cg))
        return (residual + m) * self.layer_scalar


class Gemma4TextModel(nn.Module):
    def __init__(self, config: Gemma4TextConfig, comm_group: CommGroup | None = None):
        super().__init__()
        if comm_group is None:
            comm_group = CommGroup.trivial()
        self.config = config
        self.comm_group = comm_group
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, comm_group=comm_group)
        self._set_embed_scale()
        self.global_rope = ProportionalRope(
            config.global_head_dim, config.global_rope_theta, config.global_partial_rotary_factor,
        )
        self.register_buffer("global_inv_freq", self.global_rope.inv_freq(), persistent=False)
        self.layers = nn.ModuleList(
            Gemma4DecoderLayer(config, i, comm_group, self.global_rope) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _apply(self, fn, recurse=True):
        # The engine casts the node to its dtype, which would round the frequencies (bf16 puts a
        # global angle off by radians at a few thousand positions): rebuild them in fp32 wherever
        # the buffer moved.
        result = super()._apply(fn, recurse=recurse)
        self.global_inv_freq = self.global_rope.inv_freq(self.global_inv_freq.device)
        self._set_embed_scale()
        return result

    def _set_embed_scale(self) -> None:
        """sqrt(hidden) rounded to the weights' dtype, as the reference scales by (on the CPU,
        whatever device the module is on), again after every cast."""
        scale = torch.tensor(self.config.hidden_size ** 0.5, device="cpu")
        self._embed_scale = float(scale.to(self.embed_tokens.weight.dtype))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self._embed_scale

    @eager_frame
    def forward(self, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """``hidden``: ``(tokens, hidden)``; ``positions``: the step's ``(tokens,)`` ids. The loop
        runs uncompiled and each layer compiles as a frame of its own, which every layer of a
        kind reuses, rather than all 60 inlined into one graph."""
        self.global_rope.set(positions, self.global_inv_freq, hidden.dtype)
        cg = self.comm_group
        # the residual stream is updated in place, so not the caller's tensor
        x = hidden.clone()
        for layer in self.layers:
            x = layer(x, layer.input_layernorm(x), cg)
        return self.norm(x)


class Gemma4ForCausalLM(nn.Module):
    def __init__(self, config: Gemma4TextConfig, comm_group: CommGroup | None = None):
        super().__init__()
        self.config = config
        self.model = Gemma4TextModel(config, comm_group)
        # gathers the vocab so the sampler is TP-oblivious; tied, so its
        # [vocab/tp, hidden] shard is the embedding's
        self.lm_head = ColumnParallelLinear(
            comm_group=self.model.comm_group, input_size=config.hidden_size,
            output_size=config.vocab_size, bias=False, gather_output=True,
        )
        self._tie()
        self._cap = config.final_logit_softcapping

    def _tie(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _apply(self, fn, recurse=True):
        # a move that replaces parameters (meta to a device, `to_empty`) unties them
        result = super()._apply(fn, recurse=recurse)
        self._tie()
        return result

    # The decoder contract `SampledTokenDecoder` drives.

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(input_ids)

    def forward(self, input_embeds: torch.Tensor, *, label: str, positions: torch.Tensor) -> torch.Tensor:
        """``(tokens, hidden)`` in, the stack's normed output out. Each row's label comes from
        the step's segments, so ``label`` goes unread."""
        return self.model(input_embeds, positions)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """``cap * tanh(lm_head(x) / cap)``, in fp32 from the head's output.

        The reference caps in the head's dtype, rounding each step. Done here, that moved real-weight
        logprobs further from the reference, not closer (the 31B's greedy parity prompts): at |logit| 16 to 30 a
        bf16 step is 0.125, so rounding a capped logit whose input already differs by kernel error
        can move it a whole step. fp32 also has no rounding for a compiled graph to fuse away."""
        x = self.lm_head(hidden).float()
        return x if self._cap is None else torch.tanh(x / self._cap) * self._cap
