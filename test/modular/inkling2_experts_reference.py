"""Inkling 2's routed experts with NVFP4 or MXFP8 weights, computed the way the checkpoint requires, in PyTorch: the
oracle the GPU path (`mstar.model.inkling2.ops.experts`) is tested against. The recipe is in
`mstar.model.inkling2.ops.nvfp4_mxfp8`'s docstring.

Weights here are in the checkpoint's layout: ``w13`` rows interleave gate and up (row ``2 * i`` is gate row ``i``),
block scales are row-major. `checkpoint_layout` undoes `nvfp4_mxfp8.expert_layout`.
"""
from __future__ import annotations

import torch

from mstar.model.components.block_scaled import Nvfp4Format, e2m1_values
from mstar.utils.fp8_block import unswizzle_block_scales

_FP32_MAX = 3.4028234663852886e38
NVFP4_OUTER = 1536.0  # 6 * 256: the 4-based block scale of a token's largest block stays within E4M3's 448


def dequant_nvfp4(
    weight: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Packed NVFP4 weights ``(E, rows, cols // 2)`` uint8 (low nibble first) with E4M3 block-16 ``scale
    (E, rows, cols // 16)`` and fp32 ``global_scale (E,)``, dequantized."""
    e, rows, half_cols = weight.shape
    raw = weight.view(torch.uint8)
    values = e2m1_values(torch.stack((raw & 0xF, raw >> 4), dim=-1)).reshape(e, rows, half_cols // 8, 16)
    out = values * scale.float().unsqueeze(-1) * global_scale.float().view(e, 1, 1, 1)
    return out.reshape(e, rows, half_cols * 2).to(dtype)


def dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """MXFP8 weights ``(E, rows, cols)`` float8_e4m3fn with E8M0 block-32 ``scale (E, rows, cols // 32)`` uint8
    (0xff is NaN, 0 is 2^-127), dequantized."""
    e, rows, cols = weight.shape
    scales = scale.view(torch.uint8).view(torch.float8_e8m0fnu).float()
    out = weight.float().reshape(e, rows, cols // 32, 32) * scales.unsqueeze(-1)
    return out.reshape(e, rows, cols).to(dtype)


def _unshuffle_rows(x: torch.Tensor) -> torch.Tensor:
    *_, rows, cols = x.shape
    return x.reshape(-1, rows // 32, 4, 8, cols).transpose(2, 3).reshape(x.shape)


def checkpoint_layout(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The inverse of `expert_layout`."""
    cols = scale.shape[-1]
    flat = scale.reshape(-1)
    flat = flat.view(torch.uint8) if flat.element_size() == 1 else flat
    scales = unswizzle_block_scales(flat, scale.numel() // cols, cols).view(scale.dtype).reshape(scale.shape)
    return _unshuffle_rows(weight), _unshuffle_rows(scales)


def _f32(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32, device=like.device)


def _pairwise_sum16(e: torch.Tensor) -> torch.Tensor:
    """Sum of the last dim (16) of ``e`` as a tree over adjacent pairs, the order the kernels add in."""
    while e.shape[-1] > 1:
        e = e[..., 0::2] + e[..., 1::2]
    return e[..., 0]


def quantize_nvfp4_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The checkpoint's NVFP4 activation quantization of the rows of ``x`` ``(M, K)``: packed E2M1 values
    ``(M, K // 2)`` uint8 (even column in the low nibble), E4M3 block scales ``(M, K // 16)``, and each row's
    fp32 amax, whose ``amax / 1536`` is the row's outer scale."""
    m, k = x.shape
    xf = x.float()
    amax = xf.abs().amax(dim=1) if k else xf.new_zeros(m)
    encoder = torch.minimum(_f32(NVFP4_OUTER, xf) / amax, _f32(_FP32_MAX, xf))
    decoder = _f32(1.0, xf) / encoder
    outer = amax * _f32(1.0 / NVFP4_OUTER, xf)
    blocks = xf.view(m, k // 16, 16)
    block_max = blocks.abs().amax(dim=2)
    best_codes = best_scales = best_error = None
    for top in (6.0, 4.0):
        scale = torch.minimum(block_max * (encoder * _f32(1.0 / top, xf))[:, None], _f32(448.0, xf))
        scale = scale.to(torch.float8_e4m3fn).float()
        inverse = torch.minimum(_f32(1.0, xf) / (scale * decoder[:, None]), _f32(_FP32_MAX, xf))
        # E2M1 rounding to nearest, ties to even, saturating at 6
        codes = Nvfp4Format._codes(blocks * inverse[..., None])
        error = _pairwise_sum16(((e2m1_values(codes) * scale[..., None]) * outer[:, None, None] - blocks).abs())
        if best_error is None:
            best_codes, best_scales, best_error = codes, scale, error
        else:
            # the 4-based scale wins only with a strictly smaller error
            take = error < best_error
            best_codes = torch.where(take[..., None], codes, best_codes)
            best_scales = torch.where(take, scale, best_scales)
    codes = best_codes.view(m, k // 2, 2)
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed, best_scales.to(torch.float8_e4m3fn), amax


def quantize_mxfp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The checkpoint's MXFP8 activation quantization of the rows of ``x`` ``(M, K)``: E4M3 values and UE8M0
    block-32 scales ``(M, K // 32)`` uint8, each the power of two at or above the block's ``amax / 448``."""
    m, k = x.shape
    blocks = x.float().view(m, k // 32, 32)
    raw = blocks.abs().amax(dim=2) * _f32(1.0 / 448.0, blocks)
    exponent = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = torch.where(raw <= _f32(2.0**-127, raw), 0, torch.clamp(exponent, max=254))
    exponent = torch.where(torch.isnan(raw), 255, exponent)
    scale = torch.maximum((exponent << 23).view(torch.float32), _f32(2.0**-127, raw))
    inverse = torch.where(exponent == 0, _f32(2.0**127, raw), _f32(1.0, raw) / scale)
    inverse = torch.where(exponent == 255, _f32(0.0, raw), inverse)
    values = torch.clamp(blocks * inverse[..., None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return values.view(m, k), exponent.to(torch.uint8)


def _exact_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b.T`` of dequantized fp32 operands, their exact products summed in fp64 and rounded once to fp32:
    a tensor core's fp32 accumulation without its summation order."""
    return (a.double() @ b.double().T).float()


def nvfp4_row_scales(x_amax: torch.Tensor, w_amax: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """An NVFP4 expert GEMM's output scale per row: ``(x_amax * w_amax) * (1 / (1536 * denominator))`` in fp32,
    the input's outer scale times the weight's."""
    return (x_amax * w_amax) * (_f32(1.0, x_amax) / (_f32(NVFP4_OUTER, x_amax) * denominator.float()))


def softcapped_swiglu_reference(
    gate_up: torch.Tensor, gamma: torch.Tensor, softcaps: tuple[float, float],
) -> torch.Tensor:
    """bf16 ``cap(g) * sigmoid(g) * cap(u) * gamma`` from bf16 gate/up columns interleaved as the checkpoint's
    ``w13`` rows are (gate in the even columns), in fp32."""
    g, u = gate_up[:, 0::2].float(), gate_up[:, 1::2].float()
    cg, cu = softcaps
    act = ((cg * torch.tanh(g / cg)) * torch.sigmoid(g)) * (cu * torch.tanh(u / cu))
    return (act * gamma.float()[:, None]).to(torch.bfloat16)


def route_reference(
    hidden_states: torch.Tensor, gate_weight: torch.Tensor, bias: torch.Tensor, top_k: int, route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's ``top_k`` expert ids by ``sigmoid(logit) + bias`` (ties to the lower id) and their routing
    weights, the selected sigmoids renormalized in log space times ``route_scale``: ``(ids, weights)``."""
    logits = hidden_states.float() @ gate_weight.float().T
    keys = torch.sigmoid(logits) + bias.float()
    # a stable descending sort keeps the lower id first among equal keys
    ids = torch.sort(keys, dim=1, descending=True, stable=True).indices[:, :top_k]
    selected = logits.gather(1, ids)
    log_probs = torch.minimum(selected, torch.zeros_like(selected)) - torch.log1p(torch.exp(-selected.abs()))
    weights = torch.softmax(log_probs, dim=1) * route_scale
    return ids, weights


def fused_experts_quantized_reference(
    hidden_states: torch.Tensor,
    weight_format: str,
    w13: torch.Tensor,
    s13: torch.Tensor,
    a13: torch.Tensor | None,
    d13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    a2: torch.Tensor | None,
    d2: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    softcaps: tuple[float, float],
    quantize_activations: bool = True,
) -> torch.Tensor:
    """The routed experts as the checkpoint computes them, one selected expert at a time, on checkpoint-layout
    weights: ``w13 (E, 2 * inter, ·)`` with interleaved gate and up rows, ``w2``, their row-major block scales and,
    for NVFP4, the per-expert ``amax (E,)`` and the ``denominator (1,)`` of each projection (None for MXFP8). Without
    ``quantize_activations`` both GEMMs take bf16 activations, as on Hopper, and an NVFP4 projection's output scale is
    the weight's alone, ``amax / denominator``."""
    nvfp4 = weight_format == "nvfp4"
    tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    one = torch.ones(1, dtype=torch.float32, device=w13.device)

    def dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return dequant_nvfp4(w, s, one.expand(w.shape[0])) if nvfp4 else dequant_mxfp8(w, s)

    def gemm(a: torch.Tensor, w: torch.Tensor, w_amax, denominator) -> torch.Tensor:
        """``a @ w.T``, ``a`` quantized first unless not ``quantize_activations``, with the NVFP4 output scale."""
        if not quantize_activations:
            acc = _exact_mm(a, w)
            return acc * (w_amax / denominator) if nvfp4 else acc
        if nvfp4:
            values, scales, amax = quantize_nvfp4_rows(a)
            return _exact_mm(dequant(values[None], scales[None])[0], w) * nvfp4_row_scales(
                amax, w_amax, denominator)[:, None]
        values, scales = quantize_mxfp8_rows(a)
        return _exact_mm(dequant(values[None], scales[None])[0], w)

    rows = torch.zeros(tokens, top_k, hidden, dtype=torch.bfloat16, device=hidden_states.device)
    if tokens:
        ids = topk_ids.long()
        for e in torch.unique(ids).tolist():
            tok, slot = torch.where(ids == e)
            w_up, w_down = dequant(w13[e : e + 1], s13[e : e + 1])[0], dequant(w2[e : e + 1], s2[e : e + 1])[0]
            a13_e, a2_e = (a13[e], a2[e]) if nvfp4 else (None, None)
            acc = gemm(hidden_states[tok], w_up, a13_e, d13)
            act = softcapped_swiglu_reference(acc.to(torch.bfloat16), topk_weights[tok, slot], softcaps)
            rows[tok, slot] = gemm(act, w_down, a2_e, d2).to(torch.bfloat16)
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=hidden_states.device)
    for k in range(top_k):
        out = out + rows[:, k].float()
    return out.to(hidden_states.dtype)
