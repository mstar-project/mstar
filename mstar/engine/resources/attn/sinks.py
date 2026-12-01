"""Learned attention sinks (gpt-oss): one logit per query head that joins every query's softmax denominator as a key
with no value. A kernel that returns its log-sum-exp ``lse`` runs the attention without them, and its output is then
scaled by ``exp(lse) / (exp(lse) + exp(sink)) = sigmoid(lse - sink)``, which is the sink's softmax exactly."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sink_scale_kernel(
    o_ptr, lse_ptr, sink_ptr, stride_ot, stride_oh, stride_lt,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    live_h = h < HEADS
    lse = tl.load(lse_ptr + row * stride_lt + h, mask=live_h, other=0.0)
    sink = tl.load(sink_ptr + h, mask=live_h, other=0.0).to(tl.float32)
    # a row that sees no key has lse -inf, and gets 0
    scale = 1.0 / (1.0 + tl.exp(sink - lse))
    live = live_h[:, None] & (d[None, :] < HEAD_DIM)
    ptrs = o_ptr + row * stride_ot + h[:, None] * stride_oh + d[None, :]
    o = tl.load(ptrs, mask=live, other=0.0)
    tl.store(ptrs, (o.to(tl.float32) * scale[:, None]).to(o.dtype), mask=live)


def apply_sinks_(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Scale ``out`` ``[tokens, heads, head_dim]`` in place for ``sinks`` ``[heads]``, given each query's natural-log
    ``lse`` ``[tokens, heads]`` (fp32) of the attention that produced it. Returns ``out``."""
    if out.shape[0] == 0:
        return out
    if not out.is_cuda:
        out.mul_(torch.sigmoid(lse.float() - sinks.float()).unsqueeze(-1).to(out.dtype))
        return out
    tokens, heads, head_dim = out.shape
    assert out.stride(-1) == 1 and lse.stride(-1) == 1 and sinks.is_contiguous(), "contiguous heads and head dim"
    assert lse.shape == (tokens, heads) and sinks.shape == (heads,), (lse.shape, sinks.shape, out.shape)
    _sink_scale_kernel[(tokens,)](
        out, lse, sinks, out.stride(0), out.stride(1), lse.stride(0),
        HEADS=heads, HEAD_DIM=head_dim,
        BLOCK_H=triton.next_power_of_2(heads), BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return out
