"""fp32 logits from 16-bit LM head weights (Triton): ``x (T, D) fp32 @ w (V, D).T`` accumulated in fp32, reading the
weights in their checkpoint dtype instead of a widened fp32 copy of them, so a decode step reads half the bytes.

The products are the fp32 head's: a bf16 or fp16 weight is exact in TF32, so the split-TF32 product (three
tensor-core passes, ``input_precision="tf32x3"``) of an fp32 activation with it rounds as fp32 products do, and the
sums run in fp32 (in another order than a cuBLAS SGEMM's).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover -- no Triton: the caller widens the weights
    triton = None

_BT, _BV, _BD = 16, 128, 64


def available(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel serves ``x`` and ``weight``: on the GPU, fp32 activations and 16-bit weights."""
    return (triton is not None and x.is_cuda and x.dtype == torch.float32
            and weight.dtype in (torch.bfloat16, torch.float16) and weight.stride(-1) == 1)


if triton is not None:

    @triton.jit
    def _logits_kernel(x_ptr, w_ptr, out_ptr, T, V, D, s_x, s_w, s_o,
                       BT: tl.constexpr, BV: tl.constexpr, BD: tl.constexpr):
        v = tl.program_id(0) * BV + tl.arange(0, BV)
        t = tl.program_id(1) * BT + tl.arange(0, BT)
        acc = tl.zeros([BT, BV], tl.float32)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            x = tl.load(x_ptr + t[:, None].to(tl.int64) * s_x + d[None, :], mask=(t < T)[:, None] & (d < D)[None, :],
                        other=0.0)
            w = tl.load(w_ptr + v[:, None].to(tl.int64) * s_w + d[None, :], mask=(v < V)[:, None] & (d < D)[None, :],
                        other=0.0)
            acc += tl.dot(x, tl.trans(w.to(tl.float32)), input_precision="tf32x3")
        tl.store(out_ptr + t[:, None].to(tl.int64) * s_o + v[None, :], acc, mask=(t < T)[:, None] & (v < V)[None, :])


def fp32_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x (T, D)`` fp32 times ``weight (V, D)`` 16-bit, transposed: ``(T, V)`` fp32."""
    T, D = x.shape
    V = weight.shape[0]
    x = x.contiguous()
    out = torch.empty(T, V, dtype=torch.float32, device=x.device)
    if T and V:
        _logits_kernel[(triton.cdiv(V, _BV), triton.cdiv(T, _BT))](
            x, weight, out, T, V, D, x.stride(0), weight.stride(0), out.stride(0), BT=_BT, BV=_BV, BD=_BD,
            num_warps=4, num_stages=4)
    return out
