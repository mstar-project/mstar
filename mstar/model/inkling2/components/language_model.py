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
convolution inputs live in the ``SCONV`` Value by position, which vLLM's short-conv kernels read and write in place
(`ConvSlots`).

Numerics follow the reference (transformers' ``inkling2_loop``): the residual stream is bf16
between layers and fp32 within one, the attention residuals, routers, convolutions and message
gates run in fp32, and each projection's output is rounded where the reference rounds it. The
unembedding is the exception: its output is fp32 where the checkpoint's ``hf_quant_config.json`` declares it so
(Inkling-2-Mini's does, and vLLM computes it so), where transformers rounds it to bf16
(`Inkling2Config.unembed_fp32`). The attention's inputs come out of vLLM's attention prologue: q and r clipped, the
key and value convolutions, and the distance bias sheared as the read takes it, laid out by the rows the read attends
(`Attend.position_bias`, `read_rows`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.state import add_read, at_last_token, positions, read_rows, row_slots, short_conv, snapshot_rows
from mstar.model.components.decoder_layer import eager_frame
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.norm import RMSNorm
from mstar.model.inkling2.components.experts import Inkling2Experts
from mstar.model.inkling2.config import ATTN_FULL, ATTN_SWA, KV_CACHE, SCONV, Inkling2Config
from mstar.model.inkling2.ops import conv_mix as conv_mix_ops
from mstar.model.inkling2.ops import sconv as sconv_ops
from mstar.model.inkling2.ops.attn_res import attn_res
from mstar.model.inkling2.ops.conv_mix import conv_mix
from mstar.model.inkling2.ops.linear import linear
from mstar.model.inkling2.ops.loop import blend_rms_norm, pair_rms_norm
from mstar.model.inkling2.ops.norm import rms_norm


def _log_scale(pos: torch.Tensor, alpha: float, n_floor: int) -> torch.Tensor:
    return 1.0 + alpha * torch.log(((pos + 1) / n_floor).clamp(min=1.0))


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _linear_fp32_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` in fp32: on CUDA the bf16 GEMM writes its fp32 accumulator, with no fp32 copy of the
    weight (1.84 GB for Inkling-2-Mini's head); on the CPU both operands go up to fp32."""
    if not x.is_cuda:
        return F.linear(x.float(), weight.float())
    if not x.dtype == weight.dtype == torch.bfloat16:
        raise TypeError(f"the fp32-output unembedding takes bf16 operands, got {x.dtype} by {weight.dtype}")
    flat = x.reshape(-1, x.shape[-1])
    return torch.mm(flat, weight.t(), out_dtype=torch.float32).reshape(*x.shape[:-1], weight.shape[0])


class AttnResidual(nn.Module):
    """``queries`` learned queries attending over the stored blocks ``(blocks, tokens, hidden)`` and the partial sum,
    each source RMS-normed: one softmax mix per query (`attn_res`), fp32, or through the next sublayer's RMSNorm
    when given its weights. The mixes run on the queries over ``sqrt(hidden)``, made once at load (`finalize`)."""

    def __init__(self, hidden_size: int, queries: int = 1):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(queries, hidden_size))
        # NaN until `finalize` runs, so a mix without it shows
        self.register_buffer("scaled_query", torch.full((queries, hidden_size), math.nan), persistent=False)

    def finalize(self) -> None:
        with torch.no_grad():
            self.scaled_query = (self.query.float().flatten(0, -2) * self.query.shape[-1] ** -0.5).contiguous()

    # one opaque op on views of the layer loop's stack (`StaticConv.forward`)
    @eager_frame
    def forward(
        self, blocks: torch.Tensor, partial: torch.Tensor, addend: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None, norm_eps: float = 0.0,
    ) -> torch.Tensor:
        """The queries' mixes of ``blocks`` and ``partial`` (+ ``addend``), (queries, tokens, hidden): fp32, or
        ``partial``'s dtype after the RMSNorm whose weights ``norm_weight`` (queries, hidden) gives."""
        return attn_res(blocks, partial, addend, self.scaled_query, norm_weight, norm_eps, True)


class MessageResidual(AttnResidual):
    """The four messages (query, key, value, MLP) a core layer takes from the previous pass: that pass's blocks
    past its first and its output, mixed by the layer's four queries in one call ``(4, tokens, hidden)`` fp32 as
    the layer runs (vLLM 01aeb8a loop.py: one mix of all four streams' messages a layer), so a step holds one
    layer's messages, 288 MiB at an 8,192-token prompt step where the pass's 48 took 3.4 GiB."""

    def __init__(self, num_loop_layers: int, hidden_size: int):
        super().__init__(hidden_size, num_loop_layers * 4)
        self.query = nn.Parameter(torch.zeros(num_loop_layers, 4, hidden_size))

    @eager_frame
    def forward(self, blocks: torch.Tensor, output: torch.Tensor, layer: int) -> torch.Tensor:
        """Core layer ``layer``'s (0-based within the core) four messages."""
        return attn_res(blocks, output, None, self.scaled_query[4 * layer : 4 * layer + 4], None, 0.0, True)


class MessageGates(nn.Module):
    """One layer's message gates for ``streams`` at once: each stream's ``(1 - forget) * x + gain * message``, both
    gates ``tanh`` of a rank-``rank`` projection (bf16, fp32 accumulation) of the normed input and message, then the
    sublayer's RMSNorm. The streams' weights stack in two fused linears, ``down_proj`` a stream's rows after
    another's and ``up_proj`` each stream's gain then forget rows, so each projection is one batched GEMM over the
    streams, between two kernels (`pair_rms_norm`, `blend_rms_norm`)."""

    def __init__(self, streams: tuple[str, ...], hidden_size: int, rank: int):
        super().__init__()
        self.streams = tuple(streams)
        self.down_proj = FusedColumnLinear(2 * hidden_size, {s: rank for s in self.streams})
        gates = {f"{s}.{g}": hidden_size for s in self.streams for g in ("gain", "forget")}
        self.up_proj = FusedColumnLinear(rank, gates)

    def forward(
        self, x: torch.Tensor, message: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float,
    ) -> torch.Tensor:
        """fp32 ``x`` (streams, tokens, hidden), which may broadcast over the streams, and ``message`` (streams,
        tokens, hidden) -> (streams, tokens, hidden) bf16 after each stream's RMSNorm, ``norm_weight`` (streams,
        hidden)."""
        streams = len(self.streams)
        pair = pair_rms_norm(x, message)  # (streams, tokens, 2 * hidden) bf16
        down = self.down_proj.weight.view(streams, -1, pair.shape[-1])
        hidden = torch.bmm(pair, down.transpose(1, 2))
        up = self.up_proj.weight.view(streams, -1, hidden.shape[-1]).transpose(1, 2)
        if hidden.is_cuda:
            gain_forget = torch.bmm(hidden, up, out_dtype=torch.float32)
        else:
            # no bf16 -> fp32 bmm on the CPU; fp32 products of bf16 values are exact
            gain_forget = torch.bmm(hidden.float(), up.float())
        return blend_rms_norm(x, message, gain_forget, norm_weight, norm_eps)


class ConvSlots(NamedTuple):
    """Where a step's short convolutions keep their inputs, in each visit's ``SCONV`` block (`ShortConv`): one ring
    of entries per row, at the row's slot, the input at position p in entry ``p % ring`` of the ring; vLLM's
    conv-state cache metadata with one cache block a row. Built once a step (`Inkling2ForCausalLM.step_inputs`).

    A decode or verify step writes each token's input in its row's ring as the kernel convolves it: the taps before
    the step were written by earlier steps, and those inside it come from the forward, and the ring holds both, so
    neither write lands on what the other reads. A rejected draft's entry lies past the row's length, where the next
    step writes before it reads, so nothing settles a verify step. A prompt row may be longer than the ring, so a
    prompt step's tokens write the sink's ring instead, and ``tail`` then copies each row's last ``kernel - 1``
    inputs into its own ring. Only rows that pad the step hold the sink, and their tokens neither read nor write
    (slot -1), so no real row ever reads what lands in the sink's ring, and the writes that race there stay inside
    its block. A prefix snapshot the step keeps is a ring in a slot of its own (`snapshot_rows`), and ``tail`` copies
    the ``kernel - 1`` inputs before its boundary there too: all a hit there reads from before its own tokens."""

    pos: torch.Tensor  # (tokens,) int64: each token's position
    seq_idx: torch.Tensor  # (tokens,) int32: each token's row
    query_start: torch.Tensor  # (tokens,) int32: the first token of each token's row
    block_table: torch.Tensor  # (rows, 1) int32: each row's slot, whose ring its taps are read from
    slot_mapping: torch.Tensor  # (tokens,) int64: slot * ring + position % ring, where a token's input goes; -1: none
    kv_rows: torch.Tensor  # (tokens,) int64, an arange: the K/V conv's output row of each token (`attention_prologue`)
    tail: torch.Tensor | None = None  # a prompt step's (3, (rows + snapshots) * (kernel - 1)) int64: token, slot, entry


def conv_slots(
    pos: torch.Tensor, slots: torch.Tensor, sink: int, ring: int, kernel: int, *, span: int | None = None,
    last: torch.Tensor | None = None, snapshots: torch.Tensor | None = None,
) -> ConvSlots:
    """`ConvSlots` for a step of tokens at ``pos`` over rows at ``slots`` (rows,), padding rows on ``sink``: a decode
    or verify step whose rows hold ``span`` tokens each, padding rows too, or a prompt or mixed step whose rows end at
    ``last`` (rows,), each row's last token (a padding row, empty, has the previous row's), and keep ``snapshots``
    (`snapshot_rows`)."""
    tokens = torch.arange(pos.shape[0], device=pos.device)
    if span is not None:
        seq_idx = tokens // span
        slot = slots[seq_idx]
        slot_mapping = torch.where(slot == sink, -1, slot.long() * ring + pos % ring)
        return ConvSlots(pos, seq_idx.int(), (seq_idx * span).int(), slots[:, None], slot_mapping, tokens)
    cu = torch.cat([last.new_zeros(1), last + 1])
    # each token's row: the rows that end before it
    seq_idx = torch.searchsorted(last, tokens).clamp(max=slots.shape[0] - 1)
    # every token writes the sink's ring, and a bucket's padding past the rows writes nowhere
    slot_mapping = torch.where(tokens < cu[-1], sink * ring + pos % ring, -1)
    lags = torch.arange(kernel - 1, device=pos.device)
    back = torch.maximum(last[:, None] - lags, cu[:-1, None]).clamp(max=pos.shape[0] - 1).flatten()
    tail = torch.stack([back, slots.long().repeat_interleave(kernel - 1), pos[back] % ring])
    if snapshots is not None:
        # a snapshot ``offset`` tokens into its row takes the inputs before it; a (0, 0, sink) one writes the sink
        row, offset, snap = snapshots.long().unbind(1)
        before = (cu[row, None] + offset[:, None] - 1 - lags).clamp(min=0).flatten()
        tail = torch.cat([tail, torch.stack([before, snap.repeat_interleave(kernel - 1), pos[before] % ring])], dim=1)
    return ConvSlots(pos, seq_idx.int(), cu[seq_idx].int(), slots[:, None], slot_mapping, tokens, tail)


class StaticConv(nn.Module):
    """Depthwise causal convolution plus the input, over ``sqrt(kernel + 1)``, in fp32; tap k multiplies the input
    kernel - 1 - k back. Its inputs live in columns ``[offset, offset + channels / heads)`` of each head of a visit's
    ``SCONV`` block. A sublayer's output convolution runs there in place fused with the next attention residual
    (`conv_mix`); the key and value convolutions of a window layer run in `sconv_ops.attention_prologue` instead,
    which takes ``weight`` alone."""

    def __init__(self, channels: int, kernel: int, offset: int = 0):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, kernel))
        self.offset = offset

    # one opaque op on views of the layer loop's stack, whose block count and aliasing vary visit to visit: a compiled
    # frame around it would only add a variant per visit kind and recompile per token count
    @eager_frame
    def forward(
        self, x: torch.Tensor, conv: torch.Tensor, slots: ConvSlots, out: torch.Tensor, blocks: torch.Tensor,
        last: torch.Tensor | None, queries: torch.Tensor, norm_weight: torch.Tensor | None, norm_eps: float,
        addend: torch.Tensor | None = None, residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The convolution of ``x`` (tokens, channels), whose inputs it writes into ``conv``, the visit's block, into
        ``out``, or with ``addend`` ``(residual + addend) + conv(x)`` in fp32, each rounded to ``x``'s dtype; then
        ``queries``' mixes of ``blocks`` and ``(last +) out`` (`AttnResidual`), fp32 or through the next sublayer's
        RMSNorm. ``residual`` may be ``out`` itself."""
        return conv_mix(
            x, self.weight[:, 0], conv, slots.pos, slots.block_table, slots.seq_idx, slots.slot_mapping,
            slots.query_start, slots.tail, self.offset, x.shape[-1] // conv.shape[1], out, residual, addend, blocks,
            last, queries, norm_weight, norm_eps,
        )


class DynamicConv(nn.Module):
    """Causal convolution whose taps are static per channel plus per token, projected from the layer input and
    shared within each head, plus the input, over ``sqrt(2 * kernel + 1)``, in fp32: a full-attention layer's key
    and value convolutions, which run in `sconv_ops.attention_prologue`."""

    def __init__(self, channels: int, input_size: int, heads: int, kernel: int):
        super().__init__()
        # tap j multiplies the input j back
        self.static_weight = nn.Parameter(torch.zeros(kernel, channels))
        # each token's taps, (tokens, heads * kernel), a head's kernel taps together
        self.weight_proj = nn.Linear(input_size, heads * kernel, bias=False)


class StepInputs(NamedTuple):
    """What every layer of one step shares: where the convolutions keep their inputs, the full-attention layers' log
    scale per token (``1 + alpha * log(max((position + 1) / n_floor, 1))``), the rows each read attends, by which the
    prologue shears the distance bias (`read_rows`), and which tokens pad the step, which skip the experts."""

    conv: ConvSlots
    log_scale: torch.Tensor  # (tokens,) fp32
    full_rows: tuple[torch.Tensor, torch.Tensor]  # the full-attention read's cu_seqlens_q and key counts
    window_rows: tuple[torch.Tensor, torch.Tensor]  # the window read's
    padding: torch.Tensor | None = None  # (tokens,) bool; None: no token pads the step


class Inkling2Attention(nn.Module):
    def __init__(self, config: Inkling2Config, layer: int):
        super().__init__()
        c = config
        self.full = not c.is_sliding(layer)
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.qk_clip, self.rel_clip, self.eps = c.qk_l2_clip, c.rel_l2_clip, c.rms_norm_eps
        q_dim, kv_dim = self.heads * self.head_dim, self.kv_heads * self.head_dim
        extent = c.rel_extent if self.full else c.sliding_window
        # the six projections in one weight, vLLM's ``qkvr`` layout: the query input's four rows, then the key's and
        # the value's (`project`)
        self.split = (q_dim, self.heads * c.d_rel, q_dim, self.heads, kv_dim, kv_dim)
        self.qkv_proj = FusedColumnLinear(c.hidden_size, dict(zip(("q", "rel", "gate", "sink", "k", "v"), self.split,
                                                                  strict=True)))
        self.q_side = sum(self.split[:4])
        self.q_scale = nn.Parameter(torch.ones(self.heads, self.head_dim))
        if self.full:
            self.k_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
            self.v_conv = DynamicConv(kv_dim, c.hidden_size, self.kv_heads, c.conv_kernel_size)
        else:
            self.k_conv = StaticConv(kv_dim, c.conv_kernel_size)
            self.v_conv = StaticConv(kv_dim, c.conv_kernel_size)
        self.rel_scale = nn.Parameter(torch.ones(self.heads, c.d_rel))
        self.rel_logits = nn.Parameter(torch.zeros(c.d_rel, extent))
        # the relative projection as the prologue reads it, made once at load (`finalize`); NaN until then
        self.register_buffer("rel_proj_shifted", torch.full((8, c.d_rel + 1, extent + 512), math.nan),
                             persistent=False)
        self.o_proj = nn.Linear(q_dim, c.hidden_size, bias=False)
        self.kv = None

    def bind_state(self, handles) -> None:
        self.kv = handles[KV_CACHE]

    def finalize(self) -> None:
        with torch.no_grad():
            self.rel_proj_shifted = sconv_ops.shift_rel_proj(self.rel_logits, not self.full)

    def project(
        self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, conv: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = xq.shape[0]
        # vLLM's projection (01aeb8a nvidia/attention.py `_project`): one GEMM where the three inputs are one tensor
        # (the first visit, or a window visit with no loop messages), else one per input on its rows of the weight
        weight = self.qkv_proj.weight
        if xk is xq and xv is xq:
            q_x, rel_x, gate_x, sinks, k_x, v_x = linear(xq, weight).split(self.split, dim=-1)
        else:
            q_x, rel_x, gate_x, sinks = linear(xq, weight[: self.q_side]).split(self.split[:4], dim=-1)
            k_end = self.q_side + self.split[4]
            k_x, v_x = linear(xk, weight[self.q_side : k_end]), linear(xv, weight[k_end:])
        if self.full:
            weights = (self.k_conv.static_weight, self.v_conv.static_weight)
            dynamic = (self.k_conv.weight_proj(xk), self.v_conv.weight_proj(xv))
            tau, rows = step.log_scale[:tokens], step.full_rows
        else:
            weights, dynamic = (self.k_conv.weight[:, 0], self.v_conv.weight[:, 0]), (None, None)
            tau, rows = None, step.window_rows
        s = step.conv
        # vLLM's prologue (01aeb8a nvidia/attention.py `_attention`): q and r clipped (and log-scaled), the key and
        # value convolutions, the key's L2 clip and the value's RMS norm, and the distance bias the read adds after
        # the softmax scale, sheared for the rows it attends
        q, k, v, rel = sconv_ops.attention_prologue(
            q_x.view(tokens, self.heads, self.head_dim), rel_x.view(tokens, self.heads, -1), k_x, v_x, self.q_scale,
            self.rel_scale, tau, self.rel_proj_shifted, *weights, *dynamic, conv, s.pos, s.block_table, s.seq_idx,
            s.slot_mapping, s.query_start, s.tail, s.kv_rows, *rows, self.qk_clip, self.rel_clip, self.eps,
        )
        return q, k, v, rel, sinks, gate_x

    def finish(self, attn: torch.Tensor) -> torch.Tensor:
        """The output projection of the read's gated output (tokens, heads, head_dim)."""
        return linear(attn.reshape(attn.shape[0], -1), self.o_proj.weight)


# Dynamo refuses to trace `maybe_mark_dynamic`: it skips this frame, which holds no tensor work, as it skips the frames
# that call it. Inlined into a frame it traces, the call marks nothing, the tensors' sizes being traced already.
@eager_frame
def _mark_dynamic(*tensors: torch.Tensor | None, dim: int = 0) -> None:
    if torch.compiler.is_compiling():
        return
    for tensor in tensors:
        if tensor is not None:
            torch._dynamo.maybe_mark_dynamic(tensor, dim)


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2Config,
        layer: int,
        expert_format: Literal["nvfp4", "mxfp8"],
    ):
        super().__init__()
        c = config
        self.layer = layer
        self.full = not c.is_sliding(layer)
        self.boundary = c.is_block_boundary(layer)
        self.eps = c.rms_norm_eps
        self.attention_input = AttnResidual(c.hidden_size, 3 if self.full else 1) if layer > 0 else None
        self.mlp_input = AttnResidual(c.hidden_size)
        self.attn = Inkling2Attention(c, layer)
        if self.full:
            self.q_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.k_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.v_input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        else:
            self.input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        # the attention inputs' norm weights stacked, (3 or 1, hidden), as the mix kernel takes them (`finalize`)
        self.register_buffer("input_norms", torch.full((3 if self.full else 1, c.hidden_size), math.nan),
                             persistent=False)
        self.post_attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        # each SCONV head's columns: its key and value head (`attention_prologue`), then its share of these two streams
        stream = c.hidden_size // c.num_key_value_heads
        self.attn_conv = StaticConv(c.hidden_size, c.conv_kernel_size, offset=2 * c.head_dim)
        self.mlp_conv = StaticConv(c.hidden_size, c.conv_kernel_size, offset=2 * c.head_dim + stream)
        # the router and the routed experts in one: they route the tokens themselves
        self.experts = Inkling2Experts(
            num_experts=c.num_experts, hidden_size=c.hidden_size, intermediate_size=c.moe_intermediate_size,
            top_k=c.num_experts_per_tok, route_scale=c.route_scale,
            softcaps=(c.mlp_gate_softcap, c.mlp_up_softcap), weight_format=expert_format,
        )
        self.gates = None
        if c.is_loop_layer(layer):
            # the query, key and value inputs' gates run together; the MLP input's after the attention
            self.gates = nn.ModuleDict({
                "qkv": MessageGates(("q", "k", "v"), c.hidden_size, c.loop_gate_rank),
                "mlp": MessageGates(("mlp",), c.hidden_size, c.loop_gate_rank),
            })
        self.sconv = None

    def bind_state(self, handles) -> None:
        self.sconv = handles[SCONV]

    def finalize(self) -> None:
        """After the weights load: the stacked input norms and the residuals' scaled queries."""
        norms = (self.q_input_norm, self.k_input_norm, self.v_input_norm) if self.full else (self.input_norm,)
        with torch.no_grad():
            self.input_norms = torch.stack([n.weight for n in norms]).contiguous()
        self.attn.finalize()
        for module in (self.attention_input, self.mlp_input):
            if module is not None:
                module.finalize()

    def _inputs(
        self, x: torch.Tensor | None, mixes: torch.Tensor | None, messages: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The query, key and value inputs, bf16: the first layer's input ``x`` normed, or the attention residual's
        ``mixes`` (queries, tokens, hidden), which the last layer's output convolution made through the input norms,
        or with messages fp32 mixes through the gates, whose last kernel applies the norms."""
        if self.attention_input is None:
            # the first layer reads its input directly
            shared = rms_norm(x, self.input_norm.weight, self.eps, x.dtype)
            return shared, shared, shared
        if messages is None:
            if not self.full:
                # one tensor three times, which `project` runs as one GEMM
                shared = mixes[0]
                return shared, shared, shared
            xq, xk, xv = mixes.unbind(0)
            return xq, xk, xv
        norms = self.input_norms
        if not self.full:
            # one mix and norm, broadcast over the three gates
            mixes, norms = mixes.expand(3, -1, -1), norms.expand(3, -1)
        xq, xk, xv = self.gates["qkv"](mixes, messages[:3], norms, self.eps).unbind(0)
        return xq, xk, xv

    def _pre_attn_body(
        self, x: torch.Tensor | None, mixes: torch.Tensor | None, messages: torch.Tensor | None,
        conv: torch.Tensor, step: StepInputs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xq, xk, xv = self._inputs(x, mixes, messages)
        return self.attn.project(xq, xk, xv, conv, step)

    # Distinct code objects so Dynamo caches full vs sliding pre-attn and gated vs ungated routing
    # independently without cross-guarding `self.full` or `messages is None` on one shared frame.
    def _pre_attn_full(
        self, x: torch.Tensor | None, mixes: torch.Tensor | None, messages: torch.Tensor | None,
        conv: torch.Tensor, step: StepInputs,
    ):
        return self._pre_attn_body(x, mixes, messages, conv, step)

    def _pre_attn_sliding(
        self, x: torch.Tensor | None, mixes: torch.Tensor | None, messages: torch.Tensor | None,
        conv: torch.Tensor, step: StepInputs,
    ):
        return self._pre_attn_body(x, mixes, messages, conv, step)

    def _route_body(self, m: torch.Tensor, messages: torch.Tensor | None) -> torch.Tensor:
        """The MLP input from the attention residual's mix ``m`` (1, tokens, hidden), bf16 through the norm, or with
        messages fp32 through the gate; the experts route it themselves."""
        if messages is not None:
            m = self.gates["mlp"](m, messages[3:], self.post_attention_norm.weight[None], self.eps)
        return m[0]

    def _route(self, m: torch.Tensor):
        return self._route_body(m, None)

    def _route_gated(self, m: torch.Tensor, messages: torch.Tensor):
        return self._route_body(m, messages)

    @eager_frame
    def forward(
        self, stack: torch.Tensor, blocks: int, mixes: torch.Tensor | None, messages: torch.Tensor | None,
        visit: int, step: StepInputs, next_query: torch.Tensor, next_norm: torch.Tensor | None, next_eps: float,
    ) -> tuple[int, torch.Tensor]:
        """The visit on ``stack``, its ``blocks`` completed blocks then the partial sum of the block it runs in, from
        the attention residual's ``mixes`` (None on the first layer, which reads the partial sum). Its output, the new
        partial sum, lands in the stack; returns the completed blocks after it and the next visit's mixes:
        ``next_query`` through ``next_norm`` (fp32 without it). Each output convolution runs fused with the next mix,
        vLLM's loop (01aeb8a loop.py ``_run_layer``)."""
        # the visit's block of convolution inputs, which the convolutions read and write in place
        conv = short_conv(self.sconv, visit)
        partial = stack[blocks]
        # the first layer alone reads the partial sum (the embeddings); a later one's is a view at its own offset
        first = partial if self.attention_input is None else None
        _mark_dynamic(first, dim=0)
        _mark_dynamic(mixes, messages, dim=1)
        pre_attn = self._pre_attn_full if self.full else self._pre_attn_sliding
        q, k, v, rel, sinks, gate_x = pre_attn(first, mixes, messages, conv, step)
        # the read applies the output gate and the sink to its fp32 output before rounding it once
        attn = add_read(self.attn.kv, visit, q, k=k, v=v, bias_logits=rel, sinks=sinks, gate=gate_x)
        _mark_dynamic(attn, dim=0)
        out = self.attn.finish(attn)
        # the attention's output convolved, and the MLP input: the mix of the blocks (on a boundary layer the partial
        # sum one of them) and (the partial sum +) it
        attn_out = torch.empty_like(out)
        last = None if self.boundary else partial
        norm = None if messages is not None else self.post_attention_norm.weight[None]
        m = self.attn_conv(out, conv, step.conv, attn_out, stack[: blocks + self.boundary], last,
                           self.mlp_input.scaled_query, norm, self.eps)
        _mark_dynamic(m, dim=1)
        m = self._route(m) if messages is None else self._route_gated(m, messages)
        _mark_dynamic(m, dim=0)
        moe = self.experts(m, step.padding)
        # the layer's output, in fp32 before one rounding: (the partial sum +) attention, then the MLP's convolved,
        # the new partial sum; and the next visit's mixes
        blocks += self.boundary
        return blocks, self.mlp_conv(moe, conv, step.conv, stack[blocks], stack[:blocks], None, next_query,
                                     next_norm, next_eps, addend=attn_out, residual=last)


class Inkling2TextModel(nn.Module):
    def __init__(self, config: Inkling2Config, expert_formats: Mapping[int, str]):
        """``expert_formats``: each layer's routed-expert format (`weight_loader.detect_expert_formats`)."""
        super().__init__()
        c = self.config = config
        missing = [layer for layer in range(c.num_hidden_layers) if layer not in expert_formats]
        if missing:
            raise ValueError(f"no routed-expert format for layers {missing}: Inkling 2's experts are NVFP4 or MXFP8")
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.embed_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.layers = nn.ModuleList(
            Inkling2DecoderLayer(c, layer, expert_format=expert_formats[layer])
            for layer in range(c.num_hidden_layers)
        )
        self.message_input = MessageResidual(c.num_loop_layers, c.hidden_size)
        self.final_input = AttnResidual(c.hidden_size)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def finalize(self) -> None:
        """What the layers and residuals compute once from the loaded weights (`Inkling2DecoderLayer.finalize`,
        `AttnResidual.finalize`), and the fused conv + mix kernel's build where it runs (`conv_mix_ops.prepare`)."""
        for layer in self.layers:
            layer.finalize()
        self.message_input.finalize()
        self.final_input.finalize()
        conv_mix_ops.prepare(self.embed_tokens.weight.device, self.config.hidden_size, self.config.conv_kernel_size)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        return rms_norm(x, self.embed_norm.weight, self.config.rms_norm_eps, x.dtype)

    @property
    def max_blocks(self) -> int:
        """The completed blocks a forward holds at most: each pass restarts from the blocks before the core, and the
        layers after it continue the last pass's, so every layer once (vLLM 01aeb8a loop.py ``_max_loop_blocks``)."""
        return sum(map(self.config.is_block_boundary, range(self.config.num_hidden_layers)))

    def _next_mix(self, visits: list[tuple[int, int]], i: int) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """The queries, norm weights (None: fp32 mixes) and norm eps of the mix after visit ``i``: the next visit's
        attention inputs, or the stack's output after the last."""
        if i + 1 == len(visits):
            return self.final_input.scaled_query, self.norm.weight[None], self.norm.variance_epsilon
        layer, loop_pass = visits[i + 1]
        nxt = self.layers[layer]
        # messages blend into fp32 mixes (and a pass restart discards its own)
        return nxt.attention_input.scaled_query, None if loop_pass else nxt.input_norms, nxt.eps

    @eager_frame
    def forward(
        self, embeds: torch.Tensor, step: StepInputs, *, taps: tuple[int, ...] = (),
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Every visit in turn, each on the stack of the blocks so far and the partial sum it adds to; on a later pass
        each core layer mixes its 4 messages from the previous pass's blocks past its first and its output as it
        runs. With ``taps``, visits, also each one's input (``num_visits``: the output), (tokens, taps, hidden)."""
        c = self.config
        s = step.conv
        _mark_dynamic(embeds, step.log_scale, s.pos, s.seq_idx, s.query_start, s.block_table, s.slot_mapping,
                      s.kv_rows, step.padding, *step.full_rows, *step.window_rows, dim=0)
        _mark_dynamic(s.tail, dim=1)
        # every completed block, the embeddings first, then the partial sum of the block a visit runs in: each layer's
        # output lands in place, where a later one reads it as a block (vLLM's loop stack)
        stack = embeds.new_empty((self.max_blocks + 1, *embeds.shape))
        stack[0].copy_(embeds)
        # each visit's columns: a tap may repeat
        tap_columns: dict[int, list[int]] = {}
        for j, visit in enumerate(taps):
            tap_columns.setdefault(visit, []).append(j)
        tapped = embeds.new_empty((embeds.shape[0], len(taps), embeds.shape[1])) if taps else None
        core = range(c.core_start, c.core_end)
        visits = [(layer, 0) for layer in range(c.core_start)]
        visits += [(layer, loop_pass) for loop_pass in range(c.num_passes) for layer in core]
        visits += [(layer, 0) for layer in range(c.core_end, c.num_hidden_layers)]
        blocks, mixes = 0, None
        for i, (layer, loop_pass) in enumerate(visits):
            if layer == c.core_start and not loop_pass:
                start_blocks, start_partial, start_mixes = blocks, stack[blocks].clone(), None
            elif layer == c.core_start:
                # a pass restarts from the state before the core, and takes its messages from the last pass's blocks
                # past its first, which restates the input to the core (none in a core of at most one boundary), and
                # its output
                prev_pass = stack[min(start_blocks + 1, blocks) : blocks + 1].clone()
                blocks = start_blocks
                stack[blocks].copy_(start_partial)
                if start_mixes is None:
                    start_mixes = self.layers[layer].attention_input(stack[:blocks], start_partial)
                mixes = start_mixes
            visit = c.visit(layer, loop_pass)
            for j in tap_columns.get(visit, ()):
                tapped[:, j].copy_(stack[blocks])
            messages = None
            if loop_pass:
                messages = self.message_input(prev_pass[:-1], prev_pass[-1], layer - c.core_start)
            blocks, mixes = self.layers[layer](stack, blocks, mixes, messages, visit, step, *self._next_mix(visits, i))
        out = mixes[0]
        if tapped is None:
            return out
        for j in tap_columns.get(c.num_visits, ()):
            tapped[:, j].copy_(out)
        return out, tapped


class Inkling2ForCausalLM(nn.Module):
    """The decoder contract `SampledTokenDecoder` drives: ``embed``, ``forward`` and ``logits``."""

    def __init__(self, config: Inkling2Config, expert_formats: Mapping[int, str]):
        super().__init__()
        self.config = config
        self.model = Inkling2TextModel(config, expert_formats=expert_formats)
        # the checkpoint's unembedding whole, padded to vocab_size rows, and the logits the first unpadded_vocab_size
        # columns of its product: rows of 201024 logits are 16-byte aligned, as cuBLAS's SM100 GEMMs need, and rows
        # of 200058 aren't, which falls back to an SM80 kernel (8 rows 266 vs 138 us, 512 rows 1477 vs 294, B300)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.kv = self.sconv = None
        self.conv_ring = 0

    def bind_state(self, handles) -> None:
        self.kv, self.sconv = handles[KV_CACHE], handles[SCONV]
        # the entries each row's ring of convolution inputs holds, as declared (`Inkling2Model.declare_state`)
        self.conv_ring = self.sconv.array.entry.tensors["conv"].shape[1]

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(input_ids)

    def step_inputs(self, decode: bool, num_tokens: int, verify_span: int = 1) -> StepInputs:
        """The step's log scales, where its convolutions keep their inputs (`ConvSlots`) and the rows its reads
        attend, from the step's own buffers (its positions, its rows' slots and last tokens, its reads' plans), so a
        replay reads its own."""
        c = self.config
        pos = positions(self.kv)[:num_tokens]
        log_scale = _log_scale(pos.float(), c.log_scaling_alpha, c.log_scaling_n_floor)
        slots, sink = row_slots(self.sconv)
        tokens = torch.arange(num_tokens, device=pos.device)
        if decode or verify_span > 1:
            conv = conv_slots(pos, slots, sink, self.conv_ring, c.conv_kernel_size, span=verify_span)
            # every row that pads the step holds the sink, and no real row does (`row_slots`)
            padding = slots[tokens // verify_span] == sink
        else:
            # each row's last token, as the step's plan places it (a padding row, empty, has the previous row's)
            last = at_last_token(self.kv, tokens)
            conv = conv_slots(pos, slots, sink, self.conv_ring, c.conv_kernel_size, last=last,
                              snapshots=snapshot_rows(self.sconv))
            padding = tokens > last[-1]
        return StepInputs(conv, log_scale, read_rows(self.kv, ATTN_FULL), read_rows(self.kv, ATTN_SWA), padding)

    @eager_frame
    def forward(
        self, input_embeds: torch.Tensor, *, label: str, decode: bool = False,
        taps: tuple[int, ...] = (), verify_span: int = 1,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """``(tokens, hidden)`` embeddings in, the stack's normed output out (and stacked ``taps`` when given).
        ``decode``: every row is one token, as a non-verify decode step's are. ``verify_span > 1``: each row
        holds ``verify_span`` tokens."""
        step = self.step_inputs(decode, input_embeds.shape[0], verify_span=verify_span)
        return self.model(input_embeds, step, taps=taps)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The unembedding, softcapped in fp32. Its output is fp32 where the checkpoint declares it
        (`Inkling2Config.unembed_fp32`, as Inkling-2-Mini's does): a bf16 output would round the logits, to steps of
        0.125 between 16 and 32, before the softcap. The GEMM runs over the padded rows, then drops them."""
        if self.config.unembed_fp32:
            logits = _linear_fp32_out(hidden, self.lm_head.weight)
        else:
            logits = self.lm_head(hidden).float()
        return _softcap(logits[..., : self.config.unpadded_vocab_size], self.config.final_logit_softcap)

