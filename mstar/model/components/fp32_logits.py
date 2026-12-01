"""fp32 logits from bf16 LM head weights (Triton): ``x (T, D) fp32 @ w (V, D).T`` accumulated in fp32, reading the
weights in their checkpoint dtype instead of a widened fp32 copy of them, so a decode step reads half the bytes.

Each fp32 activation splits into three bf16 terms, each the rounding of what the ones before leave, which sum to it
within ``2**-24`` of its magnitude. A bf16 weight times a bf16 term is exact, so the three products sum to the fp32
head's product; the sums run in fp32 (a chunk of the width's in the tensor cores, the chunks' rounded to nearest),
in another order than a cuBLAS SGEMM's. The weights are the GEMM's wide side (``w @ x.T``), so a decode's few rows
fill the tile's narrow side, and a program covers up to ``_MAX_BT`` rows, so a decode bucket reads each weight once.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover -- no Triton: the caller widens the weights
    triton = None

# the fastest of BV 64/128/256, 4/8 warps and 3/4 stages on an H200 at Hy4-flash's head (TP1 and TP2, 1 to 64 rows)
_BV, _BD, _MAX_BT, _WARPS, _STAGES = 256, 64, 64, 8, 3


def available(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel serves ``x`` and ``weight``: on the GPU, fp32 activations and bf16 weights (an fp16
    weight's narrow range would lose the activations' low terms)."""
    return (triton is not None and x.is_cuda and x.dtype == torch.float32 and weight.dtype == torch.bfloat16
            and weight.stride(-1) == 1)


if triton is not None:

    @triton.jit
    def _logits_kernel(x_ptr, w_ptr, out_ptr, T, V, D, s_x, s_w, s_o,
                       BT: tl.constexpr, BV: tl.constexpr, BD: tl.constexpr):
        # the row blocks of one vocab block are neighbours in the grid, so its weights come from DRAM once
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        v = tl.program_id(1) * BV + tl.arange(0, BV)
        acc = tl.zeros([BV, BT], tl.float32)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            w = tl.load(w_ptr + v[:, None].to(tl.int64) * s_w + d[None, :], mask=(v < V)[:, None] & (d < D)[None, :],
                        other=0.0)
            x = tl.load(x_ptr + t[None, :].to(tl.int64) * s_x + d[:, None], mask=(d < D)[:, None] & (t < T)[None, :],
                        other=0.0)
            hi = x.to(tl.bfloat16)
            rest = x - hi.to(tl.float32)
            mid = rest.to(tl.bfloat16)
            lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
            # the chunk's sum, the small terms first, in its own accumulator: the tensor cores' adds truncate, so
            # they see a chunk's magnitude, and the running sum rounds to nearest
            part = tl.dot(w, lo)
            part = tl.dot(w, mid, part)
            acc += tl.dot(w, hi, part)
        tl.store(out_ptr + t[None, :].to(tl.int64) * s_o + v[:, None], acc, mask=(v < V)[:, None] & (t < T)[None, :])


def fp32_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x (T, D)`` fp32 times ``weight (V, D)`` bf16, transposed: ``(T, V)`` fp32."""
    T, D = x.shape
    V = weight.shape[0]
    x = x.contiguous()
    out = torch.empty(T, V, dtype=torch.float32, device=x.device)
    if T and V:
        bt = min(_MAX_BT, max(16, triton.next_power_of_2(T)))
        _logits_kernel[(triton.cdiv(T, bt), triton.cdiv(V, _BV))](
            x, weight, out, T, V, D, x.stride(0), weight.stride(0), out.stride(0), BT=bt, BV=_BV, BD=_BD,
            num_warps=_WARPS, num_stages=_STAGES)
    return out
