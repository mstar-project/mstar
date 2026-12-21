# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/dspark.py
"""Inkling 2's DSpark draft kernels, vLLM's as they are, matching the reference drafter's rounding:

- `mix_rmsnorm`: the DFlare mix of the target's taps and its RMSNorm, in fp32;
- `qk_norm_rope_`: per-head Q/K RMSNorm rounded to BF16, then neox RoPE against an fp32 ``[cos | sin]`` table, and
  `rope_` for the context keys, normalized before; `rope_cos_sin` gives a step's rows of vLLM's table;
- `silu_and_mul`: the MLP's ``silu(gate) * up`` with precise exp and division, rounded once;
- `add_softcap_`: the Markov logits, ``softcap * tanh(bf16(base + bias) / softcap)``, in place over the base logits
  where vLLM writes a new tensor;
- `markov_gate`: the recurrent head's gate, each op rounded to BF16 on the bits so nothing contracts.

Each is a torch custom op, as the drafter's forward compiles whole, with an eager PyTorch path for tensors the
kernels don't run on (`kernels_on`, and BF16 where a kernel stores BF16).
"""

from __future__ import annotations

import torch

from mstar.model.inkling2.ops import HAS_TRITON, kernels_on

if HAS_TRITON:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    @triton.jit
    def _mix_rmsnorm_kernel(
        X,
        ALPHA,
        WEIGHT,
        OUT,
        ROW_STRIDE: tl.constexpr,
        TAP_STRIDE: tl.constexpr,
        HIDDEN_STRIDE: tl.constexpr,
        TAPS: tl.constexpr,
        HIDDEN: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, BLOCK)
        mixed = tl.full((BLOCK,), 0, tl.float32)
        for tap in tl.static_range(TAPS):
            x = tl.load(
                X + row * ROW_STRIDE + tap * TAP_STRIDE + h * HIDDEN_STRIDE,
                h < HIDDEN,
                0,
            ).to(tl.float32)
            alpha = tl.load(ALPHA + tap).to(tl.float32)
            mixed += x * alpha
        inv_rms = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
        weight = tl.load(WEIGHT + h, h < HIDDEN, 0).to(tl.float32)
        tl.store(OUT + row * HIDDEN + h, mixed * inv_rms * weight, h < HIDDEN)

    @triton.jit
    def _qk_norm_rope_kernel(
        X,
        Q_WEIGHT,
        K_WEIGHT,
        COS_SIN,
        POS,
        row_stride,
        q_size,
        NHQ: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        NORM: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        pos = tl.load(POS + t).to(tl.int64)

        HALF: tl.constexpr = D // 2
        half_ar = tl.arange(0, HALF)
        d_ar = tl.arange(0, D)
        cos = tl.load(COS_SIN + pos * D + half_ar).to(tl.float32)
        sin = tl.load(COS_SIN + pos * D + HALF + half_ar).to(tl.float32)

        is_q = h < NHQ
        col0 = tl.where(is_q, h * D, q_size + (h - NHQ) * D).to(tl.int64)
        row = X + t * row_stride + col0
        if NORM:
            w_ptr = tl.where(is_q, Q_WEIGHT.to(tl.int64), K_WEIGHT.to(tl.int64)).to(
                tl.pointer_type(tl.bfloat16)
            )
            x = tl.load(row + d_ar).to(tl.float32)
            ms = tl.sum(x * x, 0) / D
            inv = 1.0 / tl.sqrt(ms + EPS)
            w1 = tl.load(w_ptr + half_ar).to(tl.float32)
            w2 = tl.load(w_ptr + HALF + half_ar).to(tl.float32)
            x1 = tl.load(row + half_ar).to(tl.float32) * inv * w1
            x2 = tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2
            x1 = x1.to(tl.bfloat16).to(tl.float32)
            x2 = x2.to(tl.bfloat16).to(tl.float32)
        else:
            x1 = tl.load(row + half_ar).to(tl.float32)
            x2 = tl.load(row + HALF + half_ar).to(tl.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        tl.store(row + half_ar, o1.to(tl.bfloat16))
        tl.store(row + HALF + half_ar, o2.to(tl.bfloat16))

    @triton.jit
    def _silu_and_mul_kernel(X, Y, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        gate = tl.load(X + row * stride_x + cols, mask, other=0).to(tl.float32)
        up = tl.load(X + row * stride_x + N + cols, mask, other=0).to(tl.float32)
        silu = tl.div_rn(gate, 1.0 + tldevice.exp(-gate))
        tl.store(Y + row * N + cols, (silu * up).to(Y.dtype.element_ty), mask)

    # with the output's row stride, M*'s one change: it writes over a strided step column of the base logits
    @triton.jit
    def _add_softcap_kernel(A, B, OUT, stride_a, stride_b, stride_o, softcap, N, BLOCK: tl.constexpr):
        row = tl.program_id(1).to(tl.int64)
        cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        a = tl.load(A + row * stride_a + cols, mask, other=0).to(tl.float32)
        b = tl.load(B + row * stride_b + cols, mask, other=0).to(tl.float32)
        x = (a + b).to(tl.bfloat16)
        x = x / softcap
        x = tldevice.tanh(x)
        x = x * softcap
        tl.store(OUT + row * stride_o + cols, x.to(tl.bfloat16), mask)

    @triton.jit
    def _round_bf16(x):
        # fp32 -> bf16 -> fp32 (round to nearest even) on the bits: the compiler
        # folds an extf(truncf(x)) pair, and with it fuses mul + add into an FMA.
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _markov_gate_kernel(RAW, STATE, OUT, LATENT, RANK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, RANK)
        raw = RAW + row * 3 * RANK + c
        gate = _round_bf16(tl.load(raw))
        cand = _round_bf16(tl.load(raw + RANK))
        out = _round_bf16(tl.load(raw + 2 * RANK))
        state = tl.load(STATE + row * RANK + c).to(tl.float32)
        # Each torch op of the reference rounds to bf16; its sigmoid is
        # 1 / (1 + expf(-x)) with IEEE division.
        gate = _round_bf16(tldevice.div_rn(1.0, 1.0 + tldevice.exp(-gate)))
        cand = _round_bf16(tldevice.tanh(cand))
        keep = _round_bf16(gate * state)
        update = _round_bf16(_round_bf16(1.0 - gate) * cand)
        tl.store(OUT + row * RANK + c, (keep + update).to(tl.bfloat16))
        tl.store(LATENT + row * RANK + c, tldevice.tanh(out).to(tl.bfloat16))


def rope_inv_freq(theta: float, head_dim: int, device: torch.device) -> torch.Tensor:
    """The fp32 inverse frequencies of vLLM's RoPE table (`RotaryEmbedding._compute_inv_freq`)."""
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim))


# an op of its own, so Inductor doesn't lower the cos and sin: torch's are the table's
@torch.library.custom_op("mstar::inkling2_dspark_rope_cos_sin", mutates_args=())
def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """``[len(positions), 2 * len(inv_freq)]`` fp32: the rows at ``positions`` of vLLM's neox RoPE table ``[cos |
    sin]`` (`RotaryEmbedding._compute_cos_sin_cache`), by the same ops, so on the device it builds the table on they
    are its numbers, without its ``[max_position, head_dim]`` table (512 MiB at Inkling 2's 1M positions)."""
    freqs = torch.einsum("i,j -> ij", positions.float(), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


@rope_cos_sin.register_fake
def _rope_cos_sin_fake(positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    return inv_freq.new_empty((positions.shape[0], 2 * inv_freq.shape[0]))


@torch.library.custom_op("mstar::inkling2_mix_rmsnorm", mutates_args=())
def mix_rmsnorm(taps: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm of the ``alpha``-weighted sum of ``taps[:, i]`` (fp32 math). ``taps`` is ``(rows, taps, hidden)``; the
    output has its dtype."""
    rows, num_taps, hidden = taps.shape
    assert alpha.shape == (num_taps,) and alpha.is_contiguous()
    assert weight.shape == (hidden,) and weight.is_contiguous()
    if not kernels_on(taps.device):
        mixed = torch.zeros(rows, hidden, dtype=torch.float32, device=taps.device)
        for tap in range(num_taps):
            mixed += taps[:, tap].float() * alpha[tap].float()
        inv_rms = torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + eps)
        return (mixed * inv_rms * weight.float()).to(taps.dtype)
    out = taps.new_empty((rows, hidden))
    if rows:
        _mix_rmsnorm_kernel[(rows,)](
            taps,
            alpha,
            weight,
            out,
            *taps.stride(),
            num_taps,
            hidden,
            eps,
            triton.next_power_of_2(hidden),
            num_warps=8,
        )
    return out


@mix_rmsnorm.register_fake
def _mix_rmsnorm_fake(taps: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return taps.new_empty((taps.shape[0], taps.shape[2]))


def _rotate(x1: torch.Tensor, x2: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """The eager neox rotation of fp32 halves ``[T, H, D/2]`` by the rows ``cos_sin`` ``[T, D]``."""
    cos, sin = cos_sin[:, None].chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


@torch.library.custom_op("mstar::inkling2_dspark_qk_norm_rope_", mutates_args=("qkv",))
def qk_norm_rope_(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    eps: float,
) -> None:
    """In-place per-head Q/K RMSNorm (rounded to bf16) + neox RoPE on the leading ``num_q_heads + num_k_heads`` heads
    of the fused ``qkv``, token ``t`` rotated by row ``positions[t]`` of ``cos_sin_cache``."""
    head_dim = cos_sin_cache.shape[-1]
    if not kernels_on(qkv.device) or qkv.dtype != torch.bfloat16:
        heads = num_q_heads + num_k_heads
        x = qkv[:, : heads * head_dim].unflatten(1, (heads, head_dim)).float()
        weight = torch.cat((q_weight.expand(num_q_heads, -1), k_weight.expand(num_k_heads, -1))).float()
        x = (x * (1.0 / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * weight).to(qkv.dtype).float()
        x1, x2 = x.chunk(2, dim=-1)
        out = _rotate(x1, x2, cos_sin_cache[positions.long()])
        qkv[:, : heads * head_dim].copy_(out.flatten(1))
        return
    if qkv.shape[0]:
        _qk_norm_rope_kernel[(qkv.shape[0], num_q_heads + num_k_heads)](
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            qkv.stride(0),
            num_q_heads * head_dim,
            NHQ=num_q_heads,
            D=head_dim,
            EPS=eps,
            NORM=True,
        )


@qk_norm_rope_.register_fake
def _qk_norm_rope_fake(qkv, positions, q_weight, k_weight, cos_sin_cache, num_q_heads, num_k_heads, eps) -> None:
    return None


@torch.library.custom_op("mstar::inkling2_dspark_rope_", mutates_args=("x",))
def rope_(x: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> None:
    """In-place neox RoPE on ``x`` of shape ``(T, H, D)`` (fp32 math), token ``t`` rotated by row ``positions[t]`` of
    ``cos_sin_cache``."""
    num_tokens, num_heads, head_dim = x.shape
    assert x.stride(1) == head_dim and x.stride(2) == 1
    if not kernels_on(x.device) or x.dtype != torch.bfloat16:
        x1, x2 = x.float().chunk(2, dim=-1)
        x.copy_(_rotate(x1, x2, cos_sin_cache[positions.long()]))
        return
    if num_tokens:
        _qk_norm_rope_kernel[(num_tokens, num_heads)](
            x,
            x,
            x,
            cos_sin_cache,
            positions,
            x.stride(0),
            0,
            NHQ=0,
            D=head_dim,
            EPS=0.0,
            NORM=False,
        )


@rope_.register_fake
def _rope_fake(x, positions, cos_sin_cache) -> None:
    return None


@torch.library.custom_op("mstar::inkling2_dspark_silu_and_mul", mutates_args=())
def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` of ``x = [gate | up]`` in fp32 (precise exp/div), rounded once."""
    num_tokens, width = x.shape
    n = width // 2
    if not kernels_on(x.device):
        gate, up = x.float().chunk(2, dim=-1)
        return (gate / (1.0 + torch.exp(-gate)) * up).to(x.dtype)
    out = x.new_empty((num_tokens, n))
    if num_tokens:
        _silu_and_mul_kernel[(num_tokens, triton.cdiv(n, 1024))](
            x, out, x.stride(0), n, 1024, num_warps=4
        )
    return out


@silu_and_mul.register_fake
def _silu_and_mul_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[1] // 2))


@torch.library.custom_op("mstar::inkling2_add_softcap_", mutates_args=("x",))
def add_softcap_(x: torch.Tensor, bias: torch.Tensor, softcap: float) -> None:
    """``x = softcap * tanh((x + bias) / softcap)`` in place, over two ``[rows, V]`` tensors of one dtype whose rows
    are contiguous (``x``'s may be rows of a wider tensor), the sum rounded to that dtype and the result too, in one
    pass over the vocabulary: a draft step's logits over its base logits, with its Markov bias."""
    if x.dtype != bias.dtype or x.shape != bias.shape or x.stride(-1) != 1 or bias.stride(-1) != 1:
        raise ValueError(f"add_softcap_ takes two [rows, V] tensors of one dtype, rows contiguous; got {x.dtype} "
                         f"{tuple(x.shape)} and {bias.dtype} {tuple(bias.shape)}")
    if not kernels_on(x.device) or x.dtype != torch.bfloat16:
        x.copy_(torch.tanh((x + bias).float() / softcap) * softcap)
        return
    rows, vocab = x.shape
    if rows:
        block = 1024
        _add_softcap_kernel[(triton.cdiv(vocab, block), rows)](
            x, bias, x, x.stride(0), bias.stride(0), x.stride(0), float(softcap), vocab, BLOCK=block,
        )


def _markov_gate_torch(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The gate as the reference's torch ops, each rounded to ``state``'s dtype."""
    dtype = state.dtype
    gate, cand, out = raw.to(dtype).chunk(3, dim=-1)
    gate = torch.sigmoid(gate.float()).to(dtype)
    cand = torch.tanh(cand.float()).to(dtype)
    keep = (gate * state).to(dtype)
    update = ((1.0 - gate).to(dtype) * cand).to(dtype)
    return (keep + update).to(dtype), torch.tanh(out.float()).to(dtype)


@torch.library.custom_op("mstar::inkling2_markov_gate", mutates_args=())
def markov_gate(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The recurrent head's gating of the fp32 ``rnn_proj`` output ``raw`` (rounded to bf16 first), as the reference's
    bf16 torch ops: returns ``(gate * state + (1 - gate) * tanh(cand), tanh(out))``."""
    rows, rank = state.shape
    assert raw.shape == (rows, 3 * rank) and raw.is_contiguous()
    assert state.is_contiguous() and rank & (rank - 1) == 0
    if not kernels_on(raw.device) or state.dtype != torch.bfloat16:
        return _markov_gate_torch(raw, state)
    out, latent = torch.empty_like(state), torch.empty_like(state)
    if rows:
        _markov_gate_kernel[(rows,)](raw, state, out, latent, rank)
    return out, latent


@markov_gate.register_fake
def _markov_gate_fake(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(state), torch.empty_like(state)
