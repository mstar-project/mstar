"""Inkling 2's looped text stack.

Every decoder layer reads its input through an *attention residual*: a learned query attends over
the outputs of the blocks so far (one every ``layers_per_block`` layers, the embeddings first) and
the layer's own partial sum, instead of adding everything into one running stream. The loop core
runs ``num_passes`` times; each pass restarts from the state before the core, and from the second
pass on each core layer gates its query, key, value and MLP inputs with a *message* that a second
learned query takes from the previous pass's last block and output.

Attention has no rotary embedding. Each query instead adds a learned bias per backward distance
(a mix, per token and head, of ``d_rel`` profiles over ``rel_extent`` distances) and a sink logit
of its own, and gates its output with a sigmoid of the layer input; keys and values pass through a
short causal convolution first (in the full-attention layers one whose taps also depend on the
token). The bias and sinks reach the attention as read arguments of an `Attend` that declares them, and each visit's
convolution states live in the ``SCONV`` Value, read whole and written back each step.

Numerics follow the reference (transformers' ``inkling2_loop``): the residual stream is bf16
between layers and fp32 within one, the attention residuals, routers, convolutions and message
gates run in fp32, and each projection's output is rounded where the reference rounds it.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.state import add_read, at_last_token, positions
from mstar.model.components.decoder_layer import eager_frame
from mstar.model.components.moe import FusedExperts, NoAuxTcRouter
from mstar.model.inkling2.config import KV_CACHE, SCONV, Inkling2Config


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unweighted RMS norm in fp32, the reference's ``UnweightedRMSNorm`` on an fp32 input."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """``weight * x / rms(x)``, computed in fp32 and returned in ``x``'s dtype."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight * _rms(x, self.eps)).to(x.dtype)


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Each head vector scaled down to ``threshold`` where its L2 norm is larger, in fp32."""
    x = x.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


class AttnResidual(nn.Module):
    """``queries`` learned queries attending over the normed block states and the partial sum: one fp32
    output per query, each a softmax mix of the normed states."""

    def __init__(self, hidden_size: int, queries: int = 1):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(queries, hidden_size))

    def forward(self, block_states: list[torch.Tensor], partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return _attend_states(self.query, [*block_states, partial])


def _attend_states(query: torch.Tensor, states: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    stacked = _rms(torch.stack(states, dim=-2), 1e-6)  # (tokens, n, hidden)
    scores = torch.einsum("tnh,qh->tqn", stacked, query.float()) * stacked.shape[-1] ** -0.5
    weights = scores.softmax(dim=-1, dtype=torch.float32)
    return torch.einsum("tqn,tnh->tqh", weights, stacked).unbind(1)


class MessageResidual(nn.Module):
    """The four messages (query, key, value, MLP) each core layer takes from the previous pass: its last
    block state and its output, mixed by four learned queries per core layer."""

    def __init__(self, num_loop_layers: int, hidden_size: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(num_loop_layers, 4, hidden_size))

    def forward(self, block_states: list[torch.Tensor], output: torch.Tensor, loop_layer: int):
        return _attend_states(self.query[loop_layer], [*block_states, output])


class MessageGate(nn.Module):
    """``(1 - forget) * x + gain * message``, both gates ``tanh`` of a rank-``rank`` projection of the
    normed input and message."""

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden_size, rank, bias=False)
        self.forget_proj = nn.Linear(rank, hidden_size, bias=False)
        self.gain_proj = nn.Linear(rank, hidden_size, bias=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        x, message = x.float(), message.float()
        g = torch.cat([_rms(x, self.eps), _rms(message, self.eps)], dim=-1)
        g = self.down_proj(g.to(self.down_proj.weight.dtype)).float()
        forget = torch.tanh(self.forget_proj(g.to(self.forget_proj.weight.dtype)).float())
        gain = torch.tanh(self.gain_proj(g.to(self.gain_proj.weight.dtype)).float())
        return (1 - forget) * x + gain * message


class ConvIndex(NamedTuple):
    """Where a step's convolutions read, into ``cat(state rows, tokens)``: each token's window, lag ``j``
    at column ``j``, and each row's new state, oldest first. Built once a step (`conv_index`)."""

    window: torch.Tensor  # (tokens, kernel)
    state: torch.Tensor  # (rows, kernel - 1)


def conv_index(cu_seqlens: torch.Tensor, num_tokens: int, kernel: int) -> ConvIndex:
    """`ConvIndex` for packed rows ``cu_seqlens`` (rows + 1,) and ``num_tokens`` tokens, which may pass
    the rows' last (a bucket's padding, whose windows read tokens and whose outputs go unread)."""
    rows = cu_seqlens.numel() - 1
    held = kernel - 1
    cu = cu_seqlens.long()
    tok = torch.arange(num_tokens, device=cu.device)
    # each token's row: the rows whose end it has passed (not searchsorted, whose Inductor lowering refuses a
    # sliced boundaries tensor)
    row = (tok[:, None] >= cu[None, 1:]).sum(-1).clamp(max=max(rows - 1, 0))
    local = tok - cu[row]
    lag = torch.arange(kernel, device=cu.device)
    back = local[:, None] - lag[None, :]
    window = torch.where(back >= 0, rows * held + tok[:, None] - lag[None, :], row[:, None] * held + held + back)
    end = (cu[1:] - cu[:-1])[:, None] + torch.arange(held, device=cu.device)[None, :]
    from_state = torch.arange(rows, device=cu.device)[:, None] * held + end
    state = torch.where(end < held, from_state, rows * held + cu[:-1, None] + end - held)
    return ConvIndex(window, state)


def _windows(x: torch.Tensor, state: torch.Tensor, idx: ConvIndex) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's last ``kernel`` inputs ``(tokens, kernel, channels)``, lag-major, and each row's new
    state ``(rows, channels, kernel - 1)``, from ``x`` (tokens, channels) and the rows' state."""
    rows, channels, held = state.shape
    ext = torch.cat([state.transpose(1, 2).reshape(rows * held, channels), x])
    return ext[idx.window], ext[idx.state].transpose(1, 2).contiguous()


class StaticConv(nn.Module):
    """Depthwise causal convolution plus the input, over ``sqrt(kernel + 1)``, in fp32."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, kernel))

    def forward(self, x: torch.Tensor, state: torch.Tensor, idx: ConvIndex) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        windows, new_state = _windows(xf, state, idx)
        # the checkpoint's tap k multiplies the input kernel - 1 - k back
        taps = self.weight.float()[:, 0].flip(-1).T
        out = (windows * taps).sum(1)
        return ((out + xf) / math.sqrt(taps.shape[0] + 1)).to(x.dtype), new_state


class DynamicConv(nn.Module):
    """Causal convolution whose taps are static per channel plus per token, projected from ``dynamic_input``
    and shared within each head, plus the input, over ``sqrt(2 * kernel + 1)``, in fp32."""

    def __init__(self, channels: int, input_size: int, heads: int, kernel: int):
        super().__init__()
        self.heads, self.kernel = heads, kernel
        # tap j multiplies the input j back
        self.static_weight = nn.Parameter(torch.zeros(kernel, channels))
        self.weight_proj = nn.Linear(input_size, heads * kernel, bias=False)

    def forward(
        self, x: torch.Tensor, dynamic_input: torch.Tensor, state: torch.Tensor, idx: ConvIndex,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, channels = x.shape
        xf = x.float()
        windows, new_state = _windows(xf, state, idx)
        # (tokens, heads, kernel) -> (tokens, kernel, heads, 1), beside the static taps (kernel, heads, head_dim)
        dynamic = self.weight_proj(dynamic_input).float().view(tokens, self.heads, self.kernel).transpose(1, 2)
        weights = self.static_weight.float().view(self.kernel, self.heads, -1) + dynamic[..., None]
        out = (windows.view(tokens, self.kernel, self.heads, -1) * weights).sum(1).reshape(tokens, channels)
        return ((out + xf) / math.sqrt(2 * self.kernel + 1)).to(x.dtype), new_state


class StepInputs(NamedTuple):
    """What every layer of one step shares: the convolutions' index and the full-attention layers' log
    scale per token (``1 + alpha * log(max((position + 1) / n_floor, 1))``)."""

    conv: ConvIndex
    log_scale: torch.Tensor  # (tokens,) fp32


class Inkling2Attention(nn.Module):
    def __init__(self, config: Inkling2Config, layer: int):
        super().__init__()
        c = config
        self.full = not c.is_sliding(layer)
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.qk_clip, self.rel_clip, self.eps = c.qk_l2_clip, c.rel_l2_clip, c.rms_norm_eps
        q_dim, kv_dim = self.heads * self.head_dim, self.kv_heads * self.head_dim
        extent = c.rel_extent if self.full else c.sliding_window
        self.q_proj = nn.Linear(c.hidden_size, q_dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(self.heads, self.head_dim))
        self.k_proj = nn.Linear(c.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, kv_dim, bias=False)
        if self.full:
            self.k_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
            self.v_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
        else:
            self.k_conv = StaticConv(kv_dim, c.conv_kernel_size)
            self.v_conv = StaticConv(kv_dim, c.conv_kernel_size)
        self.rel_proj = nn.Linear(c.hidden_size, self.heads * c.d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(self.heads, c.d_rel))
        self.rel_logits = nn.Parameter(torch.zeros(c.d_rel, extent))
        self.sink_proj = nn.Linear(c.hidden_size, self.heads, bias=False)
        self.gate_proj = nn.Linear(c.hidden_size, q_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, c.hidden_size, bias=False)
        self.kv = None

    def bind_state(self, handles) -> None:
        self.kv = handles[KV_CACHE]

    def _scaled_clip(
        self, x: torch.Tensor, scale: torch.Tensor, threshold: float, step: StepInputs, factor: float = 1.0,
    ) -> torch.Tensor:
        """The reference's ``ScaledL2Clip``, and in a full-attention layer its log scale after it, times ``factor``
        before the one cast back."""
        out = _l2_clip(x.float() * scale.float(), threshold)
        if self.full:
            out = out * step.log_scale[: out.shape[0], None, None]
        return (out * factor if factor != 1.0 else out).to(x.dtype)

    def forward(
        self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, visit: int, k_state: torch.Tensor,
        v_state: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = xq.shape[0]
        q = self._scaled_clip(self.q_proj(xq).view(tokens, self.heads, self.head_dim), self.q_scale, self.qk_clip, step)
        if self.full:
            k, k_state = self.k_conv(self.k_proj(xk), xk, k_state, step.conv)
            v, v_state = self.v_conv(self.v_proj(xv), xv, v_state, step.conv)
        else:
            k, k_state = self.k_conv(self.k_proj(xk), k_state, step.conv)
            v, v_state = self.v_conv(self.v_proj(xv), v_state, step.conv)
        k = _l2_clip(k.view(tokens, self.kv_heads, self.head_dim), self.qk_clip).to(xk.dtype)
        v = _rms(v.view(tokens, self.kv_heads, self.head_dim), self.eps).to(xv.dtype)
        # the read adds its bias before the softmax scale and the reference after it, so the bias is divided by the
        # scale, head_dim ** -0.5, on the way in
        rel = self._scaled_clip(self.rel_proj(xq).view(tokens, self.heads, -1), self.rel_scale, self.rel_clip, step,
                                factor=self.head_dim ** 0.5)
        bias = rel @ self.rel_logits
        sinks = self.sink_proj(xq)
        out = add_read(self.kv, visit, q, k=k, v=v, distance_bias=bias, sinks=sinks)
        gate = torch.sigmoid(self.gate_proj(xq).float())
        out = (out.reshape(tokens, -1).float() * gate).to(xq.dtype)
        return self.o_proj(out), k_state, v_state


class Inkling2DecoderLayer(nn.Module):
    def __init__(self, config: Inkling2Config, layer: int):
        super().__init__()
        c = config
        self.layer = layer
        self.full = not c.is_sliding(layer)
        self.boundary = c.is_block_boundary(layer)
        self.attention_input = AttnResidual(c.hidden_size, 3 if self.full else 1) if layer > 0 else None
        self.mlp_input = AttnResidual(c.hidden_size)
        self.attn = Inkling2Attention(c, layer)
        if self.full:
            self.q_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.k_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.v_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        else:
            self.input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attn_conv = StaticConv(c.hidden_size, c.conv_kernel_size)
        self.mlp_conv = StaticConv(c.hidden_size, c.conv_kernel_size)
        self.router = NoAuxTcRouter(
            c.hidden_size, c.num_experts, c.num_experts_per_tok, routed_scaling_factor=c.route_scale,
            norm_topk_prob=True,
        )
        self.experts = FusedExperts(
            num_experts=c.num_experts, hidden_size=c.hidden_size, intermediate_size=c.moe_intermediate_size,
            softcaps=(c.mlp_gate_softcap, c.mlp_up_softcap),
        )
        self.gates = None
        if c.is_loop_layer(layer):
            self.gates = nn.ModuleDict({
                name: MessageGate(c.hidden_size, c.loop_gate_rank, c.rms_norm_eps) for name in ("q", "k", "v", "mlp")
            })
        self.sconv = None

    def bind_state(self, handles) -> None:
        self.sconv = handles[SCONV]

    def _inputs(self, x: torch.Tensor, block_states: list[torch.Tensor], messages) -> tuple[torch.Tensor, ...]:
        """The query, key and value inputs, bf16."""
        dt = x.dtype
        if self.full:
            xq, xk, xv = self.attention_input(block_states, x)
            if messages is not None:
                xq, xk, xv = (self.gates[n](t, m) for n, t, m in zip("qkv", (xq, xk, xv), messages[:3], strict=True))
            return self.q_input_norm(xq).to(dt), self.k_input_norm(xk).to(dt), self.v_input_norm(xv).to(dt)
        h = x if self.attention_input is None else self.attention_input(block_states, x)[0]
        if messages is None:
            shared = self.input_norm(h).to(dt)
            return shared, shared, shared
        return tuple(self.input_norm(self.gates[n](h, m)).to(dt) for n, m in zip("qkv", messages[:3], strict=True))

    def forward(
        self, x: torch.Tensor, block_states: list[torch.Tensor], messages, visit: int, step: StepInputs,
    ) -> torch.Tensor:
        dt = x.dtype
        state = self.sconv.read(visit).fields
        xq, xk, xv = self._inputs(x, block_states, messages)
        attn, k_state, v_state = self.attn(xq, xk, xv, visit, state["k"], state["v"], step)
        attn, attn_state = self.attn_conv(attn, state["attn"], step.conv)
        residual = h = attn.float()
        if self.boundary:
            block_states = [*block_states, x]
        else:
            residual = h = x.float() + h
        m = self.mlp_input(block_states, h)[0]
        if messages is not None:
            m = self.gates["mlp"](m, messages[3])
        m = self.post_attention_norm(m).to(dt)
        weights, experts, _ = self.router(m)
        moe = self.experts(m, weights, experts)
        moe, mlp_state = self.mlp_conv(moe, state["mlp"], step.conv)
        self.sconv.write(visit, k=k_state, v=v_state, attn=attn_state, mlp=mlp_state)
        return (residual + moe.float()).to(dt)


class Inkling2TextModel(nn.Module):
    def __init__(self, config: Inkling2Config):
        super().__init__()
        c = self.config = config
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.embed_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.layers = nn.ModuleList(Inkling2DecoderLayer(c, layer) for layer in range(c.num_hidden_layers))
        self.message_input = MessageResidual(c.num_loop_layers, c.hidden_size)
        self.final_input = AttnResidual(c.hidden_size)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    @eager_frame
    def _run(self, layers, h, block_states, step, loop_pass=0, previous=None):
        """``layers`` from ``h``, appending each block boundary's input to ``block_states``; on a later pass
        each core layer takes its messages from ``previous`` (the last pass's last block states, output).
        Dynamo skips this frame and compiles each layer's: traced, the loop would break the graph at every
        state call of every visit."""
        c = self.config
        for layer in layers:
            messages = None
            if previous is not None:
                messages = self.message_input(*previous, layer - c.core_start)
            out = self.layers[layer](h, block_states, messages, c.visit(layer, loop_pass), step)
            if c.is_block_boundary(layer):
                block_states = [*block_states, h]
            h = out
        return h, block_states

    @eager_frame
    def forward(self, embeds: torch.Tensor, step: StepInputs) -> torch.Tensor:
        c = self.config
        h, block_states = self._run(range(c.core_start), embeds, [], step)
        start_h, start_states = h, block_states
        core = range(c.core_start, c.core_end)
        h, block_states = self._run(core, h, block_states, step)
        for loop_pass in range(1, c.num_passes):
            # the pass's blocks past its first, which restates the input to the core
            previous = (block_states[len(start_states) + 1:], h)
            h, block_states = self._run(core, start_h, start_states, step, loop_pass, previous)
        h, block_states = self._run(range(c.core_end, c.num_hidden_layers), h, block_states, step)
        h = self.final_input(block_states, h)[0]
        return self.norm(h).to(embeds.dtype)


class Inkling2ForCausalLM(nn.Module):
    """The decoder contract `SampledTokenDecoder` drives: ``embed``, ``forward`` and ``logits``."""

    def __init__(self, config: Inkling2Config):
        super().__init__()
        self.config = config
        self.model = Inkling2TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.unpadded_vocab_size, bias=False)
        self.kv = None

    def bind_state(self, handles) -> None:
        self.kv = handles[KV_CACHE]

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(input_ids)

    def step_inputs(self, decode: bool, num_tokens: int) -> StepInputs:
        c = self.config
        device = self.lm_head.weight.device
        tokens = torch.arange(num_tokens, device=device)
        if decode:
            # one token a row, padding rows too
            cu_seqlens = torch.arange(num_tokens + 1, dtype=torch.int32, device=device)
        else:
            # each row's last token, as the step's plan places it (a capture's padding row, empty, gets the
            # previous row's): the rows' token offsets, in the step's own buffers, so a replay reads its own
            last = at_last_token(self.kv, tokens)
            cu_seqlens = torch.cat([last.new_zeros(1), last + 1]).to(torch.int32)
        pos = positions(self.kv)[:num_tokens].float()
        log_scale = 1.0 + c.log_scaling_alpha * torch.log(((pos + 1) / c.log_scaling_n_floor).clamp(min=1.0))
        return StepInputs(conv_index(cu_seqlens, num_tokens, c.conv_kernel_size), log_scale)

    def forward(self, input_embeds: torch.Tensor, *, label: str, decode: bool = False) -> torch.Tensor:
        """``(tokens, hidden)`` embeddings in, the stack's normed output out. ``decode``: every row is one token,
        as a decode step's are. ``label`` goes unread: every row's label comes from the step's segments."""
        return self.model(input_embeds, self.step_inputs(decode, input_embeds.shape[0]))

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return _softcap(self.lm_head(hidden).float(), self.config.final_logit_softcap)


def router_logits_fp32(router: NoAuxTcRouter, x: torch.Tensor) -> torch.Tensor:
    """The router's logits as the reference takes them, for tests: fp32 input times the fp32 weight."""
    return F.linear(x.float(), router.weight.float())
