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
gates run in fp32, and each projection's output is rounded where the reference rounds it. The
distance bias reaches the read as its two factors, and the read multiplies them (`Attend.position_bias`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.state import add_read, at_last_token, positions
from mstar.model.components.decoder_layer import eager_frame
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.moe import FusedExperts, NoAuxTcRouter
from mstar.model.components.norm import RMSNorm, rms_norm_no_weight
from mstar.model.inkling2.config import KV_CACHE, SCONV, Inkling2Config
from mstar.utils.causal_conv1d import causal_conv1d_update


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unweighted RMS norm in fp32, the reference's ``UnweightedRMSNorm`` on an fp32 input."""
    return rms_norm_no_weight(x.float(), eps)


def _rms_norm_cast(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype,
) -> torch.Tensor:
    """Traceable fp32 RMSNorm cast to ``out_dtype`` (exact ``_rms_norm_portable`` math, fusable by Inductor)."""
    xf = x.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(variance + eps) * weight.float()).to(out_dtype)


def _log_scale(pos: torch.Tensor, alpha: float, n_floor: int) -> torch.Tensor:
    return 1.0 + alpha * torch.log(((pos + 1) / n_floor).clamp(min=1.0))


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Each head vector scaled down to ``threshold`` where its L2 norm is larger, in fp32."""
    x = x.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


class StateMix(nn.Module):
    """Each query's softmax mix of the pre-normed block states and ``partial``, fp32 ``(tokens, queries, hidden)``."""

    def forward(
        self, query: torch.Tensor, normed_blocks: torch.Tensor, partial: torch.Tensor,
    ) -> torch.Tensor:
        q = query.float()
        scale = partial.shape[-1] ** -0.5
        p = _rms(partial, 1e-6)  # (tokens, hidden) fp32
        block_scores = torch.einsum("tbh,qh->tqb", normed_blocks, q) * scale
        partial_scores = torch.einsum("th,qh->tq", p, q).unsqueeze(-1) * scale
        weights = torch.cat([block_scores, partial_scores], dim=-1).softmax(dim=-1, dtype=torch.float32)
        return torch.einsum("tqb,tbh->tqh", weights[..., :-1], normed_blocks) + weights[..., -1:] * p[:, None, :]


class AttnResidual(nn.Module):
    """``queries`` learned queries attending over the pre-normed block states and the partial sum: one fp32
    output per query, each a softmax mix of the normed states."""

    def __init__(self, hidden_size: int, mix: StateMix, queries: int = 1):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(queries, hidden_size))
        self.mix = mix

    def forward(self, normed_blocks: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.mix(self.query.detach(), normed_blocks, partial).unbind(1)


class MessageResidual(nn.Module):
    """The four messages (query, key, value, MLP) every core layer takes from the previous pass: its last
    block states and its output, mixed in one batched call ``(num_loop_layers, 4, tokens, hidden)``."""

    def __init__(self, num_loop_layers: int, hidden_size: int, mix: StateMix):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(num_loop_layers, 4, hidden_size))
        self.mix = mix

    def forward(self, normed_blocks: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        q = self.query.detach().reshape(-1, self.query.shape[-1])
        mixed = self.mix(q, normed_blocks, output)  # (tokens, num_loop_layers * 4, hidden)
        return mixed.view(output.shape[0], self.query.shape[0], 4, -1).permute(1, 2, 0, 3).contiguous()


class MessageGate(nn.Module):
    """``(1 - forget) * x + gain * message``, both gates ``tanh`` of a rank-``rank`` projection of the
    normed input and message."""

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden_size, rank, bias=False)
        self.up_proj = FusedColumnLinear(rank, {"forget": hidden_size, "gain": hidden_size})
        self.eps = eps

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        x, message = x.float(), message.float()
        g = torch.cat([_rms(x, self.eps), _rms(message, self.eps)], dim=-1)
        g = self.down_proj(g.to(self.down_proj.weight.dtype)).float()
        forget, gain = torch.tanh(self.up_proj(g.to(self.up_proj.weight.dtype)).float()).chunk(2, dim=-1)
        return (1 - forget) * x + gain * message


class ConvIndex(NamedTuple):
    """Where a step's convolutions read, into ``cat(state rows, tokens)``: each token's window, lag ``j``
    at column ``j``, and each row's new state, oldest first. Built once a prefill/mixed step (`conv_index`).
    A decode step (one token a row) skips `conv_index` and carries only each row's index into its states."""

    window: torch.Tensor | None = None  # (tokens, kernel), None on decode
    state: torch.Tensor | None = None  # (rows, kernel - 1), None on decode
    decode_rows: torch.Tensor | None = None  # (rows,) int32, a decode step's


@eager_frame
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
    """Depthwise causal convolution plus the input, over ``sqrt(kernel + 1)``, in fp32. A decode step runs on
    M*'s causal conv1d kernel (``causal_conv1d_update``, as the GDN layers' decode does), with the input and the
    scale folded into its taps (`finalize`); a prompt step gathers each token's window, since the kernel's varlen
    form plans each step on the host, which a captured prompt step can't from the model."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, kernel))
        # NaN until `finalize` runs, so a decode without it shows rather than reading zeros
        self.register_buffer("folded", torch.full((channels, kernel), math.nan), persistent=False)

    def finalize(self) -> None:
        """The decode kernel's taps, after the weights load: the checkpoint's (tap k multiplies the input
        kernel - 1 - k back, as the kernel's do), the input added to the last, all over ``sqrt(kernel + 1)``."""
        with torch.no_grad():
            folded = self.weight.float()[:, 0].clone()
            folded[:, -1] += 1.0
            self.folded = (folded / math.sqrt(folded.shape[-1] + 1)).contiguous()

    def forward(self, x: torch.Tensor, state: torch.Tensor, idx: ConvIndex) -> tuple[torch.Tensor, torch.Tensor]:
        if idx.decode_rows is not None:
            # the kernel reads x directly, computes and shifts each row's fp32 state in place, and writes x.dtype.
            # Every row is the step's own (no slot 0 to skip as the kernel's null block)
            out = causal_conv1d_update(x, state, self.folded, conv_state_indices=idx.decode_rows,
                                       null_block_id=None)
            return out, state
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
        if idx.decode_rows is not None:
            # decode has one token per row (T == rows): lag 0 is xf, lags 1..K-1 are state newest-first
            windows = torch.cat([xf.unsqueeze(1), state.flip(-1).transpose(1, 2)], dim=1)
            new_state = torch.cat([state[:, :, 1:], xf.unsqueeze(-1)], dim=-1)
        else:
            windows, new_state = _windows(xf, state, idx)
        # (tokens, heads, kernel) -> (tokens, kernel, heads, 1), beside the static taps (kernel, heads, head_dim)
        dynamic = self.weight_proj(dynamic_input).float().view(tokens, self.heads, self.kernel).transpose(1, 2)
        weights = self.static_weight.float().view(self.kernel, self.heads, -1) + dynamic[..., None]
        out = (windows.view(tokens, self.kernel, self.heads, -1) * weights).sum(1).reshape(tokens, channels)
        return ((out + xf) / math.sqrt(2 * self.kernel + 1)).to(x.dtype), new_state


class StepInputs(NamedTuple):
    """What every layer of one step shares: the convolutions' index, the full-attention layers' log
    scale per token (``1 + alpha * log(max((position + 1) / n_floor, 1))``), and the verify block span
    (1 outside speculative verification)."""

    conv: ConvIndex
    log_scale: torch.Tensor  # (tokens,) fp32
    verify_span: int = 1


class Inkling2Attention(nn.Module):
    def __init__(self, config: Inkling2Config, layer: int):
        super().__init__()
        c = config
        self.full = not c.is_sliding(layer)
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.qk_clip, self.rel_clip, self.eps = c.qk_l2_clip, c.rel_l2_clip, c.rms_norm_eps
        q_dim, kv_dim = self.heads * self.head_dim, self.kv_heads * self.head_dim
        extent = c.rel_extent if self.full else c.sliding_window
        # the query input's four projections, one GEMM; the key and value ones another where their inputs are one
        # tensor (a window visit with no loop messages), else each its rows of the fused weight
        self.query_split = (q_dim, self.heads * c.d_rel, self.heads, q_dim)
        shards = dict(zip(("q", "rel", "sink", "gate"), self.query_split, strict=True))
        self.query_proj = FusedColumnLinear(c.hidden_size, shards)
        self.kv_proj = FusedColumnLinear(c.hidden_size, {"k": kv_dim, "v": kv_dim})
        self.kv_dim = kv_dim
        self.q_scale = nn.Parameter(torch.ones(self.heads, self.head_dim))
        if self.full:
            self.k_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
            self.v_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
        else:
            self.k_conv = StaticConv(kv_dim, c.conv_kernel_size)
            self.v_conv = StaticConv(kv_dim, c.conv_kernel_size)
        self.rel_scale = nn.Parameter(torch.ones(self.heads, c.d_rel))
        self.rel_logits = nn.Parameter(torch.zeros(c.d_rel, extent))
        self.o_proj = nn.Linear(q_dim, c.hidden_size, bias=False)
        self.kv = None

    def bind_state(self, handles) -> None:
        self.kv = handles[KV_CACHE]

    def _scaled_clip(self, x: torch.Tensor, scale: torch.Tensor, threshold: float, step: StepInputs) -> torch.Tensor:
        """The reference's ``ScaledL2Clip``, and in a full-attention layer its log scale after it, each rounded as
        the reference rounds it."""
        out = _l2_clip(x.float() * scale.float(), threshold).to(x.dtype)
        if self.full:
            out = (out.float() * step.log_scale[: out.shape[0], None, None]).to(x.dtype)
        return out

    def project(
        self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, k_state: torch.Tensor,
        v_state: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        tokens = xq.shape[0]
        q_x, rel_x, sinks, gate_x = self.query_proj(xq).split(self.query_split, dim=-1)
        if xk is xv:
            k_x, v_x = self.kv_proj(xk).split((self.kv_dim, self.kv_dim), dim=-1)
        else:
            k_x = F.linear(xk, self.kv_proj.weight[: self.kv_dim])
            v_x = F.linear(xv, self.kv_proj.weight[self.kv_dim:])
        q = self._scaled_clip(q_x.view(tokens, self.heads, self.head_dim), self.q_scale, self.qk_clip, step)
        if self.full:
            k, k_state = self.k_conv(k_x, xk, k_state, step.conv)
            v, v_state = self.v_conv(v_x, xv, v_state, step.conv)
        else:
            k, k_state = self.k_conv(k_x, k_state, step.conv)
            v, v_state = self.v_conv(v_x, v_state, step.conv)
        k = _l2_clip(k.view(tokens, self.kv_heads, self.head_dim), self.qk_clip).to(xk.dtype)
        v = _rms(v.view(tokens, self.kv_heads, self.head_dim), self.eps).to(xv.dtype)
        # the distance bias as its two factors, rel @ rel_logits, which the read adds after the softmax scale
        rel = self._scaled_clip(rel_x.view(tokens, self.heads, -1), self.rel_scale, self.rel_clip, step)
        if step.verify_span > 1:
            return q, k, v, rel, sinks, gate_x, k_x, v_x
        return q, k, v, rel, sinks, gate_x, k_state, v_state

    def finish(self, attn_out: torch.Tensor, gate_x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        gate = torch.sigmoid(gate_x.float())
        out = (attn_out.reshape(attn_out.shape[0], -1).float() * gate).to(out_dtype)
        return self.o_proj(out)


@torch.compiler.disable
def _mark_dynamic(*tensors: torch.Tensor | None, dim: int = 0) -> None:
    for tensor in tensors:
        if tensor is not None:
            torch._dynamo.maybe_mark_dynamic(tensor, dim)


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2Config,
        layer: int,
        mix: StateMix,
        expert_format: Literal["nvfp4", "mxfp8"] | None = None,
    ):
        super().__init__()
        c = config
        self.layer = layer
        self.full = not c.is_sliding(layer)
        self.boundary = c.is_block_boundary(layer)
        self.eps = c.rms_norm_eps
        self.attention_input = AttnResidual(c.hidden_size, mix, 3 if self.full else 1) if layer > 0 else None
        self.mlp_input = AttnResidual(c.hidden_size, mix)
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
            softcaps=(c.mlp_gate_softcap, c.mlp_up_softcap), weight_format=expert_format,
        )
        self.gates = None
        if c.is_loop_layer(layer):
            self.gates = nn.ModuleDict({
                name: MessageGate(c.hidden_size, c.loop_gate_rank, c.rms_norm_eps) for name in ("q", "k", "v", "mlp")
            })
        self.sconv = None

    def bind_state(self, handles) -> None:
        self.sconv = handles[SCONV]

    def _inputs(
        self, x: torch.Tensor, normed_blocks: torch.Tensor, messages: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The query, key and value inputs, bf16."""
        dt = x.dtype
        if self.full:
            xq, xk, xv = self.attention_input(normed_blocks, x)
            if messages is not None:
                xq = self.gates["q"](xq, messages[0])
                xk = self.gates["k"](xk, messages[1])
                xv = self.gates["v"](xv, messages[2])
            return (
                _rms_norm_cast(xq, self.q_input_norm.weight, self.eps, dt),
                _rms_norm_cast(xk, self.k_input_norm.weight, self.eps, dt),
                _rms_norm_cast(xv, self.v_input_norm.weight, self.eps, dt),
            )
        h = x if self.attention_input is None else self.attention_input(normed_blocks, x)[0]
        if messages is None:
            shared = _rms_norm_cast(h, self.input_norm.weight, self.eps, dt)
            return shared, shared, shared
        w = self.input_norm.weight
        return (
            _rms_norm_cast(self.gates["q"](h, messages[0]), w, self.eps, dt),
            _rms_norm_cast(self.gates["k"](h, messages[1]), w, self.eps, dt),
            _rms_norm_cast(self.gates["v"](h, messages[2]), w, self.eps, dt),
        )

    def _pre_attn_body(
        self, x: torch.Tensor, normed_blocks: torch.Tensor, messages: torch.Tensor | None,
        state: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor | None, torch.Tensor | None]:
        xq, xk, xv = self._inputs(x, normed_blocks, messages)
        kv = self.attn.kv_dim
        k_in, v_in = state[:, :kv], state[:, kv : 2 * kv]
        q, k, v, rel, sinks, gate_x, k_out, v_out = self.attn.project(xq, xk, xv, k_in, v_in, step)
        if step.conv.decode_rows is not None:
            if self.full:
                k_in.copy_(k_out)
                v_in.copy_(v_out)
            return q, k, v, rel, sinks, gate_x, None, None
        return q, k, v, rel, sinks, gate_x, k_out, v_out

    # Distinct code objects so Dynamo caches full vs sliding pre-attn and gated vs ungated post-attn
    # independently without cross-guarding `self.full` or `messages is None` on one shared frame.
    def _pre_attn_full(
        self, x: torch.Tensor, normed_blocks: torch.Tensor, messages: torch.Tensor | None,
        state: torch.Tensor, step: StepInputs,
    ):
        return self._pre_attn_body(x, normed_blocks, messages, state, step)

    def _pre_attn_sliding(
        self, x: torch.Tensor, normed_blocks: torch.Tensor, messages: torch.Tensor | None,
        state: torch.Tensor, step: StepInputs,
    ):
        return self._pre_attn_body(x, normed_blocks, messages, state, step)

    def _post_attn_body(
        self, x: torch.Tensor, attn: torch.Tensor, gate_x: torch.Tensor, normed_blocks: torch.Tensor,
        messages: torch.Tensor | None, state: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        dt = x.dtype
        attn_pre = self.attn.finish(attn, gate_x, dt)
        kv = self.attn.kv_dim
        attn_in = state[:, 2 * kv : 2 * kv + x.shape[-1]]
        attn, attn_out = self.attn_conv(attn_pre, attn_in, step.conv)
        residual = h = attn.float()
        if self.boundary:
            normed_blocks = torch.cat([normed_blocks, _rms(x, 1e-6).unsqueeze(1)], dim=1)
        else:
            residual = h = x.float() + h
        m = self.mlp_input(normed_blocks, h)[0]
        if messages is not None:
            m = self.gates["mlp"](m, messages[3])
        m = _rms_norm_cast(m, self.post_attention_norm.weight, self.eps, dt)
        weights, experts, _ = self.router(m)
        if step.conv.decode_rows is not None:
            attn_ret = None
        elif step.verify_span > 1:
            attn_ret = attn_pre
        else:
            attn_ret = attn_out
        return residual, normed_blocks, m, weights, experts, attn_ret

    def _post_attn_to_router(
        self, x: torch.Tensor, attn: torch.Tensor, gate_x: torch.Tensor, normed_blocks: torch.Tensor,
        state: torch.Tensor, step: StepInputs,
    ):
        return self._post_attn_body(x, attn, gate_x, normed_blocks, None, state, step)

    def _post_attn_to_router_gated(
        self, x: torch.Tensor, attn: torch.Tensor, gate_x: torch.Tensor, normed_blocks: torch.Tensor,
        messages: torch.Tensor, state: torch.Tensor, step: StepInputs,
    ):
        return self._post_attn_body(x, attn, gate_x, normed_blocks, messages, state, step)

    def _post_moe(
        self, residual: torch.Tensor, moe: torch.Tensor, state: torch.Tensor,
        k_state: torch.Tensor | None, v_state: torch.Tensor | None, attn_state: torch.Tensor | None,
        step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kv = self.attn.kv_dim
        mlp_in = state[:, 2 * kv + moe.shape[-1] :]
        moe_conv, mlp_out = self.mlp_conv(moe, mlp_in, step.conv)
        out = (residual + moe_conv.float()).to(moe_conv.dtype)
        if step.conv.decode_rows is not None:
            return out, None
        if step.verify_span > 1:
            # Raw (tokens, 6656) bf16 conv inputs across the verify block, settled after verify()
            return out, torch.cat([k_state, v_state, attn_state, moe], dim=-1)
        return out, torch.cat([k_state, v_state, attn_state, mlp_out], dim=1)

    @eager_frame
    def forward(
        self, x: torch.Tensor, normed_blocks: torch.Tensor, messages: torch.Tensor | None,
        visit: int, step: StepInputs, sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.sconv.read(visit).fields["state"]
        _mark_dynamic(normed_blocks, dim=1)
        _mark_dynamic(x, normed_blocks, state, dim=0)
        _mark_dynamic(messages, dim=1)
        pre_attn = self._pre_attn_full if self.full else self._pre_attn_sliding
        q, k, v, rel, sinks, gate_x, k_state, v_state = pre_attn(x, normed_blocks, messages, state, step)
        attn = add_read(self.attn.kv, visit, q, k=k, v=v, bias_query=rel, bias_table=self.attn.rel_logits, sinks=sinks)
        _mark_dynamic(attn, gate_x, dim=0)
        if messages is None:
            residual, normed_blocks, m, weights, experts, attn_state = self._post_attn_to_router(
                x, attn, gate_x, normed_blocks, state, step,
            )
        else:
            residual, normed_blocks, m, weights, experts, attn_state = self._post_attn_to_router_gated(
                x, attn, gate_x, normed_blocks, messages, state, step,
            )
        _mark_dynamic(m, weights, experts, dim=0)
        moe = self.experts(m, weights, experts)
        _mark_dynamic(residual, moe, k_state, v_state, attn_state, dim=0)
        out, new_state = self._post_moe(residual, moe, state, k_state, v_state, attn_state, step)
        if sconv_pending is not None:
            # Verify step: keep only the last 2 prior taps (kept = accepted + 1 >= 1 never needs tap 0)
            sconv_pending.append((visit, state[:, :, 1:], new_state))
        else:
            self.sconv.write(visit, state=state if new_state is None else new_state)
        return out, normed_blocks


class Inkling2TextModel(nn.Module):
    def __init__(self, config: Inkling2Config, expert_formats: Mapping[int, str] | None = None):
        super().__init__()
        c = self.config = config
        formats = expert_formats or {}
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.embed_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.state_mix = mix = StateMix()
        self.layers = nn.ModuleList(
            Inkling2DecoderLayer(c, layer, mix, expert_format=formats.get(layer))
            for layer in range(c.num_hidden_layers)
        )
        self.message_input = MessageResidual(c.num_loop_layers, c.hidden_size, mix)
        self.final_input = AttnResidual(c.hidden_size, mix)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def _finish(self, normed_blocks: torch.Tensor, h: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return _rms_norm_cast(self.final_input(normed_blocks, h)[0], self.norm.weight, self.norm.variance_epsilon,
                              out_dtype)

    @eager_frame
    def _run(
        self, layers, h, normed_blocks, step, loop_pass=0, all_messages=None,
        tap_set: frozenset[int] = frozenset(), collected: dict[int, torch.Tensor] | None = None,
        sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
    ):
        """``layers`` from ``h``; each boundary layer appends its normed input to ``normed_blocks``, and on a
        later pass each core layer slices its 4 messages from the pass's batched ``all_messages``."""
        c = self.config
        for layer in layers:
            visit = c.visit(layer, loop_pass)
            if collected is not None and visit in tap_set:
                collected[visit] = h
            messages = None if all_messages is None else all_messages[layer - c.core_start]
            h, normed_blocks = self.layers[layer](
                h, normed_blocks, messages, visit, step, sconv_pending=sconv_pending,
            )
        return h, normed_blocks

    @eager_frame
    def forward(
        self, embeds: torch.Tensor, step: StepInputs, *,
        taps: tuple[int, ...] = (),
        sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        tap_set = frozenset(taps)
        collected: dict[int, torch.Tensor] | None = {} if taps else None
        _mark_dynamic(embeds, step.log_scale, step.conv.decode_rows, step.conv.window, step.conv.state, dim=0)
        normed_blocks = embeds.new_empty((embeds.shape[0], 0, embeds.shape[1]), dtype=torch.float32)
        h, normed_blocks = self._run(
            range(c.core_start), embeds, normed_blocks, step,
            tap_set=tap_set, collected=collected, sconv_pending=sconv_pending,
        )
        start_h, start_normed = h, normed_blocks
        start_blocks = start_normed.shape[1]
        core = range(c.core_start, c.core_end)
        h, normed_blocks = self._run(
            core, h, normed_blocks, step,
            tap_set=tap_set, collected=collected, sconv_pending=sconv_pending,
        )
        for loop_pass in range(1, c.num_passes):
            # the pass's blocks past its first, which restates the input to the core
            prev_blocks = normed_blocks[:, start_blocks + 1 :]
            _mark_dynamic(prev_blocks, dim=1)
            _mark_dynamic(prev_blocks, h, dim=0)
            all_messages = self.message_input(prev_blocks, h)
            h, normed_blocks = self._run(
                core, start_h, start_normed, step, loop_pass, all_messages,
                tap_set=tap_set, collected=collected, sconv_pending=sconv_pending,
            )
        h, normed_blocks = self._run(
            range(c.core_end, c.num_hidden_layers), h, normed_blocks, step,
            tap_set=tap_set, collected=collected, sconv_pending=sconv_pending,
        )
        _mark_dynamic(normed_blocks, dim=1)
        _mark_dynamic(h, normed_blocks, dim=0)
        out = self._finish(normed_blocks, h, embeds.dtype)
        if collected is not None:
            if c.num_visits in tap_set:
                collected[c.num_visits] = out
            return out, torch.stack([collected[v] for v in taps], dim=1)
        return out

    @eager_frame
    def settle_sconv(
        self, sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]], accepted: torch.Tensor,
    ) -> None:
        """Settle each visit's 3-tap SCONV state from its deferred verify-block inputs using each row's
        ``accepted`` count (0..k): ``ext = [t=-2, t=-1, x_0..x_k]`` -> ``ext[:, :, accepted : accepted + 3]``."""
        if not sconv_pending:
            return
        bs = accepted.shape[0]
        held = self.config.conv_kernel_size - 1
        offsets = torch.arange(held, dtype=torch.int64, device=accepted.device)
        base_idx = accepted.to(torch.int64)[:, None, None] + offsets[None, None, :]
        sconv = self.layers[0].sconv
        for visit, tail, block_x in sconv_pending:
            channels = tail.shape[1]
            span = block_x.shape[0] // bs
            ext = torch.cat([tail, block_x.view(bs, span, channels).transpose(1, 2).float()], dim=-1)
            new_state = ext.gather(2, base_idx.expand(bs, channels, held)).contiguous()
            sconv.write(visit, state=new_state)


class Inkling2ForCausalLM(nn.Module):
    """The decoder contract `SampledTokenDecoder` drives: ``embed``, ``forward`` and ``logits``."""

    def __init__(self, config: Inkling2Config, expert_formats: Mapping[int, str] | None = None):
        super().__init__()
        self.config = config
        self.model = Inkling2TextModel(config, expert_formats=expert_formats)
        self.lm_head = nn.Linear(config.hidden_size, config.unpadded_vocab_size, bias=False)
        self.kv = None

    def bind_state(self, handles) -> None:
        self.kv = handles[KV_CACHE]

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(input_ids)

    @torch.compiler.disable
    def step_inputs(self, decode: bool, num_tokens: int, verify_span: int = 1) -> StepInputs:
        c = self.config
        device = self.lm_head.weight.device
        pos = positions(self.kv)[:num_tokens].float()
        log_scale = _log_scale(pos, c.log_scaling_alpha, c.log_scaling_n_floor)
        if decode and verify_span == 1:
            # one token a row, padding rows too: skip conv_index() completely
            conv = ConvIndex(decode_rows=torch.arange(num_tokens, dtype=torch.int32, device=device))
        elif verify_span > 1:
            rows = num_tokens // verify_span
            cu_seqlens = torch.arange(0, (rows + 1) * verify_span, verify_span, dtype=torch.int32, device=device)
            conv = conv_index(cu_seqlens, num_tokens, c.conv_kernel_size)
            _mark_dynamic(log_scale, conv.window, conv.state, dim=0)
        else:
            # each row's last token, as the step's plan places it (a capture's padding row, empty, gets the
            # previous row's): the rows' token offsets, in the step's own buffers, so a replay reads its own
            tokens = torch.arange(num_tokens, device=device)
            last = at_last_token(self.kv, tokens)
            cu_seqlens = torch.cat([last.new_zeros(1), last + 1]).to(torch.int32)
            conv = conv_index(cu_seqlens, num_tokens, c.conv_kernel_size)
            _mark_dynamic(log_scale, conv.window, conv.state, dim=0)
        return StepInputs(conv, log_scale, verify_span=verify_span)

    @eager_frame
    def forward(
        self, input_embeds: torch.Tensor, *, label: str, decode: bool = False,
        taps: tuple[int, ...] = (), verify_span: int = 1,
        sconv_pending: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """``(tokens, hidden)`` embeddings in, the stack's normed output out (and stacked ``taps`` when given).
        ``decode``: every row is one token, as a non-verify decode step's are. ``verify_span > 1``: each row
        holds ``verify_span`` tokens and defers ``SCONV`` writes into ``sconv_pending``."""
        step = self.step_inputs(decode, input_embeds.shape[0], verify_span=verify_span)
        return self.model(input_embeds, step, taps=taps, sconv_pending=sconv_pending)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return _softcap(self.lm_head(hidden).float(), self.config.final_logit_softcap)

