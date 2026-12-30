"""One softmax over two banks of MLA latents, from an attention over each: ``merge_mla_banks``.

A query that attends the concatenation of two banks splits into a read per bank that also returns the
natural log-sum-exp of its scores (``return_lse``), and a weighted sum of the two results. A position
both banks hold counts once in each, as it does in the concatenation. The sum runs in the latent space,
before the value up-projection.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ModuleNotFoundError:
    _HAS_TRITON = False


def merge_mla_banks(
    o_a: torch.Tensor, lse_a: torch.Tensor, o_b: torch.Tensor, lse_b: torch.Tensor,
) -> torch.Tensor:
    """``o_a`` and ``o_b`` ``[T, H, D]``, each bank's attention, merged by ``lse_a`` and ``lse_b`` ``[T, H]``, its
    scores' natural log-sum-exp: ``(e^lse_a o_a + e^lse_b o_b) / (e^lse_a + e^lse_b)``, in fp32 and returned in
    ``o_a``'s dtype. A bank with no keys has an infinite LSE of either sign and weighs nothing, whatever its rows
    hold; a query with no keys in either gets zeros. No host read, so a CUDA graph can hold it."""
    if o_a.shape != o_b.shape or lse_a.shape != lse_b.shape or o_a.shape[:2] != lse_a.shape:
        raise ValueError(f"banks of shapes {tuple(o_a.shape)} and {tuple(o_b.shape)}, with LSEs of "
                         f"{tuple(lse_a.shape)} and {tuple(lse_b.shape)}")
    if _HAS_TRITON and o_a.is_cuda:
        return _merge_triton(o_a, lse_a, o_b, lse_b)
    return _merge_torch(o_a, lse_a, o_b, lse_b)


def _merge_torch(o_a, lse_a, o_b, lse_b) -> torch.Tensor:
    lse = torch.stack((lse_a, lse_b)).float()
    lse = torch.where(lse.isinf(), float("-inf"), lse)
    top = lse.amax(dim=0)
    weight = (lse - torch.where(top.isinf(), 0.0, top)).exp()
    weight = (weight / weight.sum(dim=0).clamp_min(1.0))[..., None]
    banks = torch.stack((o_a, o_b)).float()
    # a select: an empty bank's rows may hold anything, and 0 * inf is NaN
    return torch.where(weight > 0, weight * banks, 0.0).sum(dim=0).to(o_a.dtype)


if _HAS_TRITON:

    @triton.jit
    def _merge_kernel(
        out, a, lse_a, b, lse_b, a_token, a_head, la_token, la_head, b_token, b_head, lb_token, lb_head,
        H: "tl.constexpr", D: "tl.constexpr", BLOCK: "tl.constexpr",
    ):
        """Program ``(t, h)`` merges head h of token t. The larger of the two weights is 1 before they are
        normalized, so their sum is 0 only with no keys in either bank."""
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        inf = float("inf")
        la = tl.load(lse_a + t * la_token + h * la_head).to(tl.float32)
        lb = tl.load(lse_b + t * lb_token + h * lb_head).to(tl.float32)
        la = tl.where(la == inf, -inf, la)
        lb = tl.where(lb == inf, -inf, lb)
        top = tl.maximum(la, lb)
        top = tl.where(top == -inf, 0.0, top)
        wa = tl.exp(la - top)
        wb = tl.exp(lb - top)
        total = tl.maximum(wa + wb, 1.0)
        wa = wa / total
        wb = wb / total
        c = tl.arange(0, BLOCK)
        mask = c < D
        xa = tl.load(a + t * a_token + h * a_head + c, mask=mask, other=0.0).to(tl.float32)
        xb = tl.load(b + t * b_token + h * b_head + c, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(wa > 0.0, wa * xa, 0.0) + tl.where(wb > 0.0, wb * xb, 0.0)
        tl.store(out + (t * H + h) * D + c, y.to(out.dtype.element_ty), mask=mask)


def _merge_triton(o_a, lse_a, o_b, lse_b) -> torch.Tensor:
    tokens, heads, dim = o_a.shape
    out = o_a.new_empty(tokens, heads, dim)
    if out.numel() == 0:
        return out
    # the kernel walks a head's channels at stride 1; tokens and heads may be strided
    o_a, o_b = (o if o.stride(-1) == 1 else o.contiguous() for o in (o_a, o_b))
    _merge_kernel[(tokens, heads)](
        out, o_a, lse_a, o_b, lse_b, *o_a.stride()[:2], *lse_a.stride(), *o_b.stride()[:2], *lse_b.stride(),
        H=heads, D=dim, BLOCK=triton.next_power_of_2(dim), num_warps=2,
    )
    return out
