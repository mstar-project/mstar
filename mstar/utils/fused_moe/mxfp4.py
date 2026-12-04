"""Routed experts held as MXFP4 (OCP microscaling FP4: e2m1 values, one e8m0 scale per 32 along K).

Two ways to run them, chosen once when the layer finalizes its weights (`Mxfp4Experts.finalize`):

* ``flashinfer_sm90``: FlashInfer's CUTLASS MoE with MXFP4 weights and bf16 activations (``use_w4_group_scaling``)
  on Hopper, the weights kept at 4.25 bits. One call routes, runs both GEMMs with their biases and the clamped
  SwiGLU, and sums the top-k. Hidden and intermediate are zero-padded to multiples of 128, which its tiles need;
  a zero weight row with a zero bias adds nothing to either GEMM.
* ``bf16``: the weights dequantized once to bf16 (exact: an e2m1 value times a power of two fits bf16) and run by
  the Triton fused MoE (`runner.fused_experts`) with its bias and ``swigluoai`` activation. Every other GPU,
  ROCm included; 4x the expert memory.

The checkpoint layout is gpt-oss's: ``*_blocks`` ``(E, N, K / 32, 16)`` uint8, two e2m1 codes a byte with the low
nibble first, and ``*_scales`` ``(E, N, K / 32)`` uint8 biased exponents (value ``2 ** (s - 127)``). gpt-oss
interleaves gate and up rows (gate ``2i``, up ``2i + 1``); the layouts here take them as two halves.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

# e2m1: sign, two exponent bits, one mantissa bit
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
MX_BLOCK = 32
# FlashInfer's SM90 mixed-input MoE tiles hidden and intermediate by 128 (vLLM pads the same)
_FLASHINFER_ALIGN = 128


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """``blocks`` ``(..., G, 16)`` uint8 and ``scales`` ``(..., G)`` uint8 -> ``(..., G * 32)`` in ``dtype``."""
    if blocks.shape[:-1] != scales.shape or blocks.shape[-1] != MX_BLOCK // 2:
        raise ValueError(f"MXFP4 blocks {tuple(blocks.shape)} and scales {tuple(scales.shape)} don't pair up")
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=blocks.device)
    out = torch.empty((*blocks.shape[:-1], MX_BLOCK), dtype=dtype, device=blocks.device)
    # a slice of the leading dim at a time bounds the int64 index tensors
    flat_b, flat_s, flat_o = blocks.reshape(-1, MX_BLOCK // 2), scales.reshape(-1), out.view(-1, MX_BLOCK)
    step = 1 << 22
    for i in range(0, flat_b.shape[0], step):
        b = flat_b[i:i + step]
        vals = torch.stack((lut[(b & 0x0F).long()], lut[(b >> 4).long()]), dim=-1).reshape(b.shape[0], MX_BLOCK)
        flat_o[i:i + step] = torch.ldexp(vals, flat_s[i:i + step].to(torch.int32).sub(127).unsqueeze(-1)).to(dtype)
    return out.reshape(*blocks.shape[:-2], -1)


def split_interleaved(t: torch.Tensor, dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """gpt-oss's gate rows (even) and up rows (odd) along ``dim``."""
    return t.unflatten(dim, (-1, 2)).unbind(dim + 1)


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def _pad_to(t: torch.Tensor, sizes: tuple[int, ...]) -> torch.Tensor:
    """``t`` zero-padded at the end of each dim to ``sizes``."""
    if tuple(t.shape) == sizes:
        return t.contiguous()
    out = t.new_zeros(sizes)
    out[tuple(slice(0, n) for n in t.shape)] = t
    return out


class FlashInferMxfp4(NamedTuple):
    """One layer's experts in FlashInfer's SM90 MXFP4 layout. ``w13`` holds up then gate (its ``w31`` order)."""

    w13: torch.Tensor
    w2: torch.Tensor
    s13: torch.Tensor
    s2: torch.Tensor
    b13: torch.Tensor
    b2: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    limit: torch.Tensor
    hidden: int
    hidden_padded: int


def flashinfer_sm90_layout(
    gate_up_blocks: torch.Tensor, gate_up_scales: torch.Tensor, gate_up_bias: torch.Tensor,
    down_blocks: torch.Tensor, down_scales: torch.Tensor, down_bias: torch.Tensor,
    *, alpha: float, beta: float, limit: float,
) -> FlashInferMxfp4:
    """Repack interleaved gate/up MXFP4 experts for `flashinfer_sm90_experts`: halves swapped to up then gate, each
    padded to the tile, then FlashInfer's own interleave of the weights and scales for the mixed-input GEMM."""
    from flashinfer.fused_moe import (
        interleave_moe_scales_for_sm90_mixed_gemm,
        interleave_moe_weights_for_sm90_mixed_gemm,
    )

    experts, two_inter, groups, _ = gate_up_blocks.shape
    inter, hidden = two_inter // 2, groups * MX_BLOCK
    hp, ip = _round_up(hidden, _FLASHINFER_ALIGN), _round_up(inter, _FLASHINFER_ALIGN)
    gate_w, up_w = split_interleaved(gate_up_blocks.reshape(experts, two_inter, hidden // 2))
    gate_s, up_s = split_interleaved(gate_up_scales)
    gate_b, up_b = split_interleaved(gate_up_bias)
    w31 = torch.cat((_pad_to(up_w, (experts, ip, hp // 2)), _pad_to(gate_w, (experts, ip, hp // 2))), dim=1)
    s31 = torch.cat((_pad_to(up_s, (experts, ip, hp // MX_BLOCK)), _pad_to(gate_s, (experts, ip, hp // MX_BLOCK))),
                    dim=1)
    b31 = torch.cat((_pad_to(up_b, (experts, ip)), _pad_to(gate_b, (experts, ip))), dim=1)
    w2 = _pad_to(down_blocks.reshape(experts, hidden, inter // 2), (experts, hp, ip // 2))
    s2 = _pad_to(down_scales, (experts, hp, ip // MX_BLOCK))
    b2 = _pad_to(down_bias, (experts, hp))
    device = gate_up_blocks.device

    def per_expert(value: float) -> torch.Tensor:
        return torch.full((experts,), value, dtype=torch.float32, device=device)

    return FlashInferMxfp4(
        w13=interleave_moe_weights_for_sm90_mixed_gemm(w31.contiguous(), "fp4"),
        w2=interleave_moe_weights_for_sm90_mixed_gemm(w2, "fp4"),
        s13=interleave_moe_scales_for_sm90_mixed_gemm(s31.contiguous()),
        s2=interleave_moe_scales_for_sm90_mixed_gemm(s2),
        b13=b31.to(torch.bfloat16).contiguous(), b2=b2.to(torch.bfloat16).contiguous(),
        alpha=per_expert(alpha), beta=per_expert(beta), limit=per_expert(limit),
        hidden=hidden, hidden_padded=hp,
    )


@torch.library.custom_op("mstar::flashinfer_mxfp4_moe", mutates_args=())
def _flashinfer_mxfp4_moe(
    x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
    w13: torch.Tensor, w2: torch.Tensor, s13: torch.Tensor, s2: torch.Tensor, b13: torch.Tensor, b2: torch.Tensor,
    alpha: torch.Tensor, beta: torch.Tensor, limit: torch.Tensor, hidden_padded: int, tune_max_tokens: int,
) -> torch.Tensor:
    """Opaque to Dynamo: FlashInfer's Python wrapper (its tactic lookup, workspace) is not traced per capture bucket."""
    from flashinfer.fused_moe import cutlass_fused_moe

    hidden = x.shape[1]
    xp = torch.nn.functional.pad(x, (0, hidden_padded - hidden)) if hidden_padded != hidden else x
    out = torch.empty((x.shape[0], hidden_padded), dtype=x.dtype, device=x.device)
    cutlass_fused_moe(
        input=xp.contiguous(), token_selected_experts=topk_ids.to(torch.int32).contiguous(),
        token_final_scales=topk_weights.float().contiguous(),
        fc1_expert_weights=w13, fc2_expert_weights=w2, output_dtype=x.dtype, quant_scales=[s13, s2],
        fc1_expert_biases=b13, fc2_expert_biases=b2, swiglu_alpha=alpha, swiglu_beta=beta, swiglu_limit=limit,
        use_w4_group_scaling=True, output=out, tune_max_num_tokens=tune_max_tokens,
    )
    return out[:, :hidden].contiguous() if hidden_padded != hidden else out


@_flashinfer_mxfp4_moe.register_fake
def _(x, topk_weights, topk_ids, w13, w2, s13, s2, b13, b2, alpha, beta, limit, hidden_padded, tune_max_tokens):
    return torch.empty_like(x)


def flashinfer_sm90_experts(
    x: torch.Tensor, weights: FlashInferMxfp4, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
    tune_max_tokens: int,
) -> torch.Tensor:
    """``(tokens, hidden)``: the routed experts' weighted sum, biases and clamped SwiGLU included.
    ``tune_max_tokens`` sets the token buckets FlashInfer looks its tactics up in, so it is the value they were
    tuned with (`autotune_flashinfer_sm90`). FlashInfer keeps the bucket mapping of the last value it was given
    process-wide, so every caller in a process passes the same one."""
    w = weights
    return _flashinfer_mxfp4_moe(
        x, topk_weights, topk_ids, w.w13, w.w2, w.s13, w.s2, w.b13, w.b2, w.alpha, w.beta, w.limit, w.hidden_padded,
        tune_max_tokens,
    )


@torch.no_grad()
def autotune_flashinfer_sm90(weights: FlashInferMxfp4, top_k: int, dtype: torch.dtype, tune_max_tokens: int) -> None:
    """Run FlashInfer's autotuner over the layer's shapes once, so every later call (every layer of the same shape,
    every capture) takes the tactic it measured fastest for its token bucket rather than the default. Its buckets
    are FlashInfer's own up to ``tune_max_tokens``, the largest step the node runs (`get_hybrid_num_tokens_buckets`:
    to 2048, the powers of two to 256, then steps of 256); a larger step takes the largest bucket's tactic. On one
    gpt-oss-20b layer on an H200 the tuned tactics are 1.9-2.8x faster
    from 256 to 2048 tokens; tuning to 2048 takes about 1 minute of its start (3 for the 120b's 128 experts). The
    choice lives in FlashInfer's process-wide tuner cache."""
    from flashinfer.autotuner import autotune

    experts, device = weights.w13.shape[0], weights.w13.device
    generator = torch.Generator(device).manual_seed(0)
    x = torch.randn(tune_max_tokens, weights.hidden, device=device, generator=generator).to(dtype)
    ids = torch.argsort(torch.rand(tune_max_tokens, experts, device=device, generator=generator), dim=-1)
    scores = torch.full((tune_max_tokens, top_k), 1.0 / top_k, device=device)
    with autotune(True):
        flashinfer_sm90_experts(x, weights, scores, ids[:, :top_k].to(torch.int32), tune_max_tokens)


def flashinfer_sm90_applies(device: torch.device) -> bool:
    """Whether FlashInfer's SM90 MXFP4 MoE runs on ``device``: an NVIDIA Hopper GPU with FlashInfer importable."""
    from mstar.platforms import current_platform

    if device.type != "cuda" or current_platform.is_rocm() or current_platform.cuda_capability(device) != (9, 0):
        return False
    try:
        from flashinfer.fused_moe import cutlass_fused_moe, interleave_moe_weights_for_sm90_mixed_gemm  # noqa: F401
    except ImportError:
        return False
    return True
