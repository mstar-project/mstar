"""Absorbed MLA over each row's picked latents (Triton): flash decoding split over the picks, with an optional
value-less logit per head (a sink) in the softmax.

Row t's query, ``q_nope (T, H, rank)`` and ``q_pe (T, H, rope)``, attends the latents ``kv[slots[t, k]]`` of the
flat pool layer ``kv (slots, rank + rope)`` whose slot is not negative, scored ``(q_nope . c + q_pe . r) * scale``
and averaging ``c``, the first ``rank`` channels. A row whose picks are all dead gets zeros. Stage one runs a split
of each row's picks per program, a block of heads at once, and keeps its running max, sum and unnormalized output;
stage two merges the splits with the sink. Scores and sums are fp32, the products bf16 on the tensor cores.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

# picks per inner step, heads per program
_BLOCK_N = 32
_BLOCK_H = 16


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit
def _split_kernel(
    qn_ptr, qp_ptr, kv_ptr, slots_ptr, part_o_ptr, part_ml_ptr,
    H, K, per_split, sm_scale,
    s_qn_t, s_qn_h, s_qp_t, s_qp_h, s_kv, s_sl_t, s_po_t, s_po_h, s_po_s, s_ml_t, s_ml_h, s_ml_s,
    RANK: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # 64-bit row offsets: a long prefill's rows x heads x rank passes 2**31
    t = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1) * BLOCK_H
    split = tl.program_id(2)
    heads = h0 + tl.arange(0, BLOCK_H)
    live_h = heads < H
    d = tl.arange(0, RANK)
    r = tl.arange(0, ROPE)
    q_nope = tl.load(qn_ptr + t * s_qn_t + heads[:, None] * s_qn_h + d[None, :], mask=live_h[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * s_qp_t + heads[:, None] * s_qp_h + r[None, :], mask=live_h[:, None], other=0.0)
    m = tl.full([BLOCK_H], -1.0e30, dtype=tl.float32)
    s = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, RANK], dtype=tl.float32)
    start = split * per_split
    stop = tl.minimum(start + per_split, K)
    for n0 in range(start, stop, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        slot = tl.load(slots_ptr + t * s_sl_t + n, mask=n < stop, other=-1).to(tl.int64)
        live = slot >= 0
        row = tl.where(live, slot, 0) * s_kv
        c = tl.load(kv_ptr + row[:, None] + d[None, :], mask=live[:, None], other=0.0)
        rp = tl.load(kv_ptr + row[:, None] + RANK + r[None, :], mask=live[:, None], other=0.0)
        qk = tl.dot(q_nope, tl.trans(c)) + tl.dot(q_pe, tl.trans(rp))
        qk = tl.where(live[None, :], qk * sm_scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(qk, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(qk - m_new[:, None])
        s = s * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(c.dtype), c)
        m = m_new
    tl.store(part_o_ptr + t * s_po_t + heads[:, None] * s_po_h + split * s_po_s + d[None, :], acc,
             mask=live_h[:, None])
    base = part_ml_ptr + t * s_ml_t + heads * s_ml_h + split * s_ml_s
    tl.store(base, m, mask=live_h)
    tl.store(base + 1, s, mask=live_h)


@triton.jit
def _merge_kernel(
    part_o_ptr, part_ml_ptr, sinks_ptr, out_ptr, SPLITS,
    s_po_t, s_po_h, s_po_s, s_ml_t, s_ml_h, s_ml_s, s_o_t, s_o_h,
    RANK: tl.constexpr, HAS_SINKS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    d = tl.arange(0, RANK)
    big = tl.full([1], -1.0e30, dtype=tl.float32)
    for i in range(0, SPLITS):
        big = tl.maximum(big, tl.load(part_ml_ptr + t * s_ml_t + h * s_ml_h + i * s_ml_s))
    # no sink is a logit that weighs nothing
    sink = tl.full([1], -1.0e30, dtype=tl.float32)
    if HAS_SINKS:
        sink = tl.load(sinks_ptr + h + tl.zeros([1], dtype=tl.int32)).to(tl.float32)
    big = tl.maximum(big, sink)
    total = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([RANK], dtype=tl.float32)
    for i in range(0, SPLITS):
        at = part_ml_ptr + t * s_ml_t + h * s_ml_h + i * s_ml_s
        w = tl.exp(tl.load(at) - big)
        total += tl.load(at + 1) * w
        acc += tl.load(part_o_ptr + t * s_po_t + h * s_po_h + i * s_po_s + d) * w
    if HAS_SINKS:
        total += tl.exp(sink - big)
    out = tl.where(total > 0, acc / tl.maximum(total, 1.0e-30), 0.0)
    tl.store(out_ptr + t * s_o_t + h * s_o_h + d, out.to(out_ptr.dtype.element_ty))


def sparse_mla(
    q_nope: torch.Tensor, q_pe: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, sm_scale: float,
    sinks: torch.Tensor | None = None, splits: int | None = None,
) -> torch.Tensor:
    """``(T, H, rank)``: each row's absorbed MLA over ``kv[slots[t]]`` (``slots (T, K)``, negative for none), with a
    sink per head when ``sinks (H,)`` is given."""
    T, H, rank = q_nope.shape
    rope = q_pe.shape[-1]
    K = slots.shape[1]
    out = torch.empty(T, H, rank, dtype=q_nope.dtype, device=q_nope.device)
    if T == 0:
        return out
    if K == 0:
        return out.zero_()
    head_blocks = triton.cdiv(H, _BLOCK_H)
    if splits is None:
        # enough programs to fill the GPU at a few rows, each over at least two inner steps
        splits = max(1, min(triton.cdiv(K, 2 * _BLOCK_N), triton.cdiv(2 * _sms(q_nope.device), T * head_blocks)))
    per_split = triton.cdiv(triton.cdiv(K, splits), _BLOCK_N) * _BLOCK_N
    splits = triton.cdiv(K, per_split)
    part_o = torch.empty(T, H, splits, rank, dtype=torch.float32, device=q_nope.device)
    part_ml = torch.empty(T, H, splits, 2, dtype=torch.float32, device=q_nope.device)
    q_nope, q_pe, slots = q_nope.contiguous(), q_pe.contiguous(), slots.contiguous()
    _split_kernel[(T, head_blocks, splits)](
        q_nope, q_pe, kv, slots, part_o, part_ml,
        H, K, per_split, sm_scale,
        q_nope.stride(0), q_nope.stride(1), q_pe.stride(0), q_pe.stride(1), kv.stride(0), slots.stride(0),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_ml.stride(0), part_ml.stride(1),
        part_ml.stride(2),
        RANK=rank, ROPE=rope, BLOCK_H=_BLOCK_H, BLOCK_N=_BLOCK_N, num_warps=8, num_stages=2,
    )
    _merge_kernel[(T, H)](
        part_o, part_ml, sinks if sinks is not None else part_ml, out, splits,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_ml.stride(0), part_ml.stride(1),
        part_ml.stride(2), out.stride(0), out.stride(1),
        RANK=rank, HAS_SINKS=sinks is not None, num_warps=4,
    )
    return out
