"""Verifying a block of draft tokens against the target (speculative sampling).

A verify row holds the last emitted token and ``k`` drafts, and the target's logits after each. Filtered as the
request samples (temperature, min-p, top-k / top-p, in `sample`'s order), they give ``p_j``. The drafts are argmaxes,
so a draft is a point mass and:

- draft ``d_j`` is accepted with probability ``p_j(d_j)``, while every draft before it was;
- at the first rejection the next token comes from ``p_j`` with ``d_j`` removed and renormalised; after ``k``
  acceptances, from ``p_{k+1}``.

The emitted tokens are then distributed as sampling the target one token at a time. A greedy row's ``p`` is a one-hot
at the argmax, so it accepts drafts while they equal the target's top token and then emits that token.

Each row draws from a counter hash of its own seed and offset (`_uniforms`), so a request's numbers are the same in any
batch, on any rank, and in a captured graph.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from mstar.engine.resources.sampler.utils import (
    FilterOrder,
    apply_min_p,
    filter_top_k_top_p,
    fused_temperature_softmax,
    greedy_tokens,
)

# keys verify's numbers apart from any other stream drawn off the same seed
_VERIFY_SALT = 0x5EC0DE5


def filtered_probs(
    logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor | None, top_p: torch.Tensor | None,
    min_p: torch.Tensor | None = None, order: FilterOrder | None = None,
) -> torch.Tensor:
    """``[R, V]`` float32: each row's distribution as `sample` draws from it, through the same kernels: the temperature
    softmax (a one-hot at the argmax for a greedy row), then min-p, then top-k and top-p, or neither with no ``top_k``.
    CUDA only, as `sample` is. Capturable."""
    if not logits.is_cuda:
        raise ValueError(f"a sampled verify runs on CUDA, as sampling does; got {logits.device.type!r}")
    with torch.cuda.device(logits.device):
        # the filters index a row's probabilities from its start, which the softmax lays out as the logits are
        probs = fused_temperature_softmax(logits.contiguous(), temperature, include_greedy=True)
        if min_p is not None:
            probs = apply_min_p(probs, min_p)
        return probs if top_k is None else filter_top_k_top_p(probs, top_k, top_p, order)


def greedy_verify(logits: torch.Tensor, drafts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`chain_verify` for rows that all sample greedily, from the target's argmax alone: ``logits`` ``[n * (k + 1),
    V]``, ``drafts`` ``[n, k]``. A greedy row's distribution is a one-hot at its argmax (`greedy_tokens`: the lowest
    index among equal maxima, where the fused softmax puts it), so a draft is accepted while it is the argmax, and the
    token after the accepted run is the argmax there. The same tokens and counts, without the vocabulary's
    probabilities. Capturable."""
    n, k = drafts.shape
    targets = greedy_tokens(logits).view(n, k + 1)
    drafts = drafts.long()
    accepted = (drafts == targets[:, :k]).long().cumprod(1).sum(1)
    last = targets.gather(1, accepted[:, None])
    keep = torch.arange(k + 1, device=logits.device)[None, :] < accepted[:, None]
    return torch.where(keep, F.pad(drafts, (0, 1)), last), accepted


def chain_verify(
    probs: torch.Tensor, drafts: torch.Tensor, seed: torch.Tensor, offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify each row's ``drafts`` ``[n, k]`` against ``probs`` ``[n * (k + 1), V]`` (`filtered_probs`), drawing at
    each row's ``seed`` and ``offset``. Returns the tokens ``[n, k + 1]`` and the drafts accepted per row ``[n]``;
    entries past ``accepted`` are valid ids with no meaning. Capturable."""
    n, k = drafts.shape
    probs = probs.view(n, k + 1, -1)
    drafts = drafts.long()
    uniforms = _uniforms(seed, offset, k + 1, probs.dtype)
    rows = torch.arange(n, device=probs.device)
    # u < p on numbers in [0, 1): a draft with p = 1 always stays
    accepted = (uniforms[:, :k] < probs[:, :k].gather(2, drafts[..., None]).squeeze(-1)).long().cumprod(1).sum(1)
    p_at = probs[rows, accepted]
    refused = accepted < k
    at = accepted.clamp(max=k - 1)
    q_at = torch.zeros_like(p_at).scatter_(1, drafts[rows, at][:, None], 1.0)
    residual = (p_at - torch.where(refused[:, None], q_at, 0.0)).clamp_min(0.0)
    # an empty residual: the refused draft held all of p (rounding), or the last row's p is empty
    weight = residual.sum(-1) > 0
    last = torch.where(weight, _inverse_cdf(residual, uniforms[:, k]),
                       torch.where(refused, drafts[rows, at], p_at.argmax(-1)))
    keep = torch.arange(k + 1, device=probs.device)[None, :] < accepted[:, None]
    return torch.where(keep, F.pad(drafts, (0, 1)), last[:, None]), accepted


def _inverse_cdf(weights: torch.Tensor, u: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """The token each row's ``u`` in [0, 1) picks from its unnormalised ``weights``, by blocks of ``block`` tokens: the
    block where ``u`` of the row's mass falls, then the token in it."""
    n, vocab = weights.shape
    pad = (-vocab) % block
    blocks = (F.pad(weights, (0, pad)) if pad else weights).view(n, -1, block)
    sums = blocks.sum(-1)
    upto = sums.cumsum(-1)
    target = u.to(upto.dtype) * upto[:, -1]
    at = torch.searchsorted(upto, target[:, None], right=True).squeeze(1)
    # never past the last block, or token, with weight, where rounding could put u * total
    at = torch.minimum(at, _last_held(sums))
    rows = torch.arange(n, device=weights.device)
    before = torch.where(at > 0, upto[rows, (at - 1).clamp(min=0)], 0.0)
    inner = blocks[rows, at]
    picked = torch.searchsorted(inner.cumsum(-1), (target - before)[:, None], right=True).squeeze(1)
    return at * block + torch.minimum(picked, _last_held(inner))


def _last_held(weights: torch.Tensor) -> torch.Tensor:
    """Each row's last index with weight (its last index when it has none)."""
    return weights.shape[-1] - 1 - (weights > 0).flip(-1).long().argmax(-1)


_M32 = 0xFFFFFFFF


def _mul32(x: torch.Tensor, c: int) -> torch.Tensor:
    """``x * c`` mod 2^32 for ``x`` below 2^32, in int64 without overflow."""
    return (x * (c & 0xFFFF) + ((x * (c >> 16)) & 0xFFFF) * 65536) & _M32


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """A 32-bit integer hash (lowbias32) of ``x`` below 2^32."""
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    return x ^ (x >> 16)


def _uniforms(seed: torch.Tensor, offset: torch.Tensor, width: int, dtype) -> torch.Tensor:
    """``[n, width]`` numbers in [0, 1): row ``r``'s are the ``offset[r]``-th onward of a stream keyed by ``seed[r]``
    alone, in device ops. Both halves of the 64-bit seed enter the chain on their own, so two seeds never share a
    stream: folded into one 32-bit key first, any 2^32 seeds would hold a pair that does."""
    seed, offset = seed.long(), offset.long()
    lo = _hash32((seed & _M32) ^ _VERIFY_SALT)[:, None]
    hi = _hash32(((seed >> 32) & _M32) ^ _VERIFY_SALT)[:, None]
    counter = offset[:, None] + torch.arange(width, device=offset.device)
    bits = _hash32(_hash32(_hash32(lo ^ (counter & _M32)) ^ hi) ^ ((counter >> 32) & _M32) ^ 0x85EBCA6B)
    # 24 bits: exact in float32, and below 1
    return ((bits >> 8).to(torch.float64) * 2.0 ** -24).to(dtype)
