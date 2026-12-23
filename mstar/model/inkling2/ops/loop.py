# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/loop.py
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

from __future__ import annotations

import torch

from mstar.model.inkling2.ops import HAS_TRITON, kernels_on

if HAS_TRITON:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    from mstar.model.inkling2.ops.norm import rsqrt

    @triton.jit
    def _pair_rms_norm_kernel(
        Dest,
        Message,
        Out,
        stride_dest_s,
        T,
        eps,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        s = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
        message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
        dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
        message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
        out = Out + (s * T + t) * (2 * D)
        tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
        tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)

    @triton.jit
    def _blend(Dest, Message, GainForget, cols, D: tl.constexpr):
        mask = cols < D
        gain = tldevice.tanh(tl.load(GainForget + cols, mask, other=0))
        forget = tldevice.tanh(tl.load(GainForget + D + cols, mask, other=0))
        dest = tl.load(Dest + cols, mask, other=0)
        return (1.0 - forget) * dest + gain * tl.load(Message + cols, mask, other=0)

    @triton.jit
    def _blend_rms_norm_kernel(
        Dest,
        Message,
        GainForget,
        NormW,
        Out,
        stride_dest_s,
        stride_w_s,
        T,
        norm_eps,
        D: tl.constexpr,
    ):
        # A power-of-two head and a masked tail instead of one padded block: D is
        # 9 * 2^k, so the tail is exact and its mask folds away.
        HEAD: tl.constexpr = triton.next_power_of_2(D + 1) // 2
        s = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        row = s * T + t
        Dest += s * stride_dest_s + t * D
        Message += row * D
        GainForget += row * (2 * D)
        NormW += s * stride_w_s
        Out += row * D
        head = tl.arange(0, HEAD)
        x = _blend(Dest, Message, GainForget, head, D)
        sum_sq = tl.sum(x * x)
        if D > HEAD:
            tail = HEAD + tl.arange(0, triton.next_power_of_2(D - HEAD))
            x_tail = _blend(Dest, Message, GainForget, tail, D)
            sum_sq += tl.sum(x_tail * x_tail)
        rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        y = x * rstd * tl.load(NormW + head).to(tl.float32)
        tl.store(Out + head, y.to(Out.dtype.element_ty))
        if D > HEAD:
            mask = tail < D
            w = tl.load(NormW + tail, mask, other=0).to(tl.float32)
            tl.store(Out + tail, (x_tail * rstd * w).to(Out.dtype.element_ty), mask)


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@torch.library.custom_op("mstar::inkling2_pair_rms_norm", mutates_args=())
def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` of fp32 `(S, T, D)`
    inputs, weightless; `dest` may broadcast over streams (stride 0)."""
    num_streams, num_tokens, d = message.shape
    if not kernels_on(message.device):
        return torch.cat([_rms(dest.float(), 1e-6), _rms(message.float(), 1e-6)], dim=-1).to(torch.bfloat16)
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        _pair_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            out,
            dest.stride(0),
            num_tokens,
            1e-6,
            D=d,
            BLOCK=triton.next_power_of_2(d),
            num_warps=8,
        )
    return out


@pair_rms_norm.register_fake
def _pair_rms_norm_fake(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    s, t, d = message.shape
    return message.new_empty((s, t, 2 * d), dtype=torch.bfloat16)


@torch.library.custom_op("mstar::inkling2_blend_rms_norm", mutates_args=())
def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm (row `s` of `norm_weight` `(S, D)`) of
    `(1 - tanh(forget)) * dest + tanh(gain) * message`, with fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, and fp32 `(S, T, 2D)`
    `gain_forget` = `[gain, forget]`. `norm_weight` may broadcast too."""
    num_streams, num_tokens, d = message.shape
    if not kernels_on(message.device):
        gain, forget = torch.tanh(gain_forget.float()).chunk(2, dim=-1)
        x = (1.0 - forget) * dest.float() + gain * message.float()
        y = _rms(x, norm_eps) * norm_weight.float()[:, None]
        return y.to(torch.bfloat16)
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype == torch.float32
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        _blend_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            gain_forget,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            # Few rows are latency-bound and gain from more warps per row. (vLLM keeps 8 in its batch-invariant
            # mode, since the warp count sets the reduction order; M* serves Inkling 2 without one.)
            num_warps=16 if num_streams * num_tokens <= 256 else 8,
            # The blend is unfused (no FMA), as the reference.
            enable_fp_fusion=False,
        )
    return out


@blend_rms_norm.register_fake
def _blend_rms_norm_fake(
    dest: torch.Tensor, message: torch.Tensor, gain_forget: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float,
) -> torch.Tensor:
    return message.new_empty(message.shape, dtype=torch.bfloat16)
