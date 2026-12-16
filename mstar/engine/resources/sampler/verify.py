"""Verifying a block of draft tokens against the target (speculative sampling).

A verify row holds the last emitted token and ``k`` drafts, and the target's logits after each. Processed as the
request samples (its repetition penalty, counting the drafts before the row with what it emitted, then temperature,
min-p, top-k / top-p in `sample`'s order), they give ``p_j``. Each draft ``d_j`` was drawn from a distribution
``q_j``, and:

- draft ``d_j`` is accepted with probability ``min(1, p_j(d_j) / q_j(d_j))``, while every draft before it was;
- at the first rejection the next token comes from ``max(p_j - q_j, 0)`` renormalised; after ``k`` acceptances, from
  ``p_{k+1}``.

The emitted tokens are then distributed as sampling the target one token at a time, whatever the ``q_j`` (Leviathan et
al., 2023). A drafter that drafts argmaxes has point masses for ``q_j``: a draft is accepted with probability
``p_j(d_j)``, and a rejection draws from ``p_j`` with ``d_j`` removed. One that samples its drafts (`draft_tokens`,
from ``softmax(logits / T)`` at the row's temperature) hands its logits over, and ``q_j`` is recomputed from them, bit
for bit the numbers the draft was drawn with. A row at temperature 0 accepts drafts while they equal the target's top
token and then emits that token.

The kernels are vLLM's (`gumbel`, `rejection`), with each row's max subtracted before the temperature, so a small
temperature keeps its precision: drafts and replacement tokens are Gumbel-max draws hashed from the row's seed, a
position and each token id; the acceptance test reads a Philox number at the row's seed and position. A
row's positions are its offset onward (``offset + j`` for the ``j``-th logit row of its block), so a request's numbers
are the same in any batch, on any rank, and in a captured graph; drafting adds a salt to the position
(`gumbel._DRAFT_NOISE_SALT`), so a draft never shares noise with the verify that checks it.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from mstar.engine.resources.sampler.gumbel import gumbel_sample
from mstar.engine.resources.sampler.utils import (
    FilterOrder,
    apply_min_p,
    filter_top_k_top_p,
    fused_temperature_softmax,
    greedy_tokens,
)


class VerifyRows(NamedTuple):
    """Where each of ``n`` requests' ``k + 1`` logit rows sits, as the rejection kernels read it."""

    cu_num_logits: torch.Tensor  # [n + 1]: request i's rows start at i * (k + 1)
    idx_mapping: torch.Tensor  # [n]: request i's settings are at index i
    expanded_idx_mapping: torch.Tensor  # [n * (k + 1)]: each row's request
    expanded_local_pos: torch.Tensor  # [n * (k + 1)]: each row's place in its block
    pos: torch.Tensor  # [n * (k + 1)]: each row's position in its request's stream, its offset onward


def verify_rows(n: int, k: int, offset: torch.Tensor) -> VerifyRows:
    """The rows of ``n`` requests' verify blocks of ``k`` drafts, request ``i``'s stream at ``offset[i]``.
    Capturable."""
    device, width = offset.device, k + 1
    flat = torch.arange(n * width, device=device)
    request = flat // width
    local = flat - request * width
    return VerifyRows(
        torch.arange(0, n * width + 1, width, device=device), torch.arange(n, device=device), request, local,
        (offset.long()[:, None] + torch.arange(width, device=device)).view(-1),
    )


def filtered_probs(
    logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
    min_p: torch.Tensor | None = None, order: FilterOrder | None = None,
    penalty: torch.Tensor | None = None, seen: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[R, V]`` float32: each row's distribution as `sample` draws from it, through the same kernels: the repetition
    ``penalty`` on the tokens ``seen`` ``[R, V]`` marks (with both given), the temperature softmax (a one-hot at the
    argmax for a greedy row), then min-p, then top-k and top-p. CUDA only, as `sample` is. Capturable."""
    if not logits.is_cuda:
        raise ValueError(f"a sampled verify runs on CUDA, as sampling does; got {logits.device.type!r}")
    with torch.cuda.device(logits.device):
        # the filters index a row's probabilities from its start, which the softmax lays out as the logits are
        probs = fused_temperature_softmax(logits.contiguous(), temperature, penalty=penalty, seen_mask=seen,
                                          include_greedy=True)
        if min_p is not None:
            probs = apply_min_p(probs, min_p)
        return filter_top_k_top_p(probs, top_k, top_p, order)


def draft_seen(seen: torch.Tensor, drafts: torch.Tensor) -> torch.Tensor:
    """``[n * (k + 1), V]`` bool: the tokens a repetition penalty counts at each row of ``n`` verify blocks, row ``j``
    of request ``i``'s counting what ``seen[i]`` holds and the drafts before it, ``drafts[i, :j]``: the target's
    distribution after them, as a one-token step after each would penalize it. Capturable."""
    n, k = drafts.shape
    drafts = drafts.long()
    rows = seen[:, None, :].expand(n, k + 1, seen.shape[1]).clone()
    for i in range(k):
        # each row after draft i counts it
        rows[:, i + 1 :].scatter_(2, drafts[:, i, None, None].expand(n, k - i, 1), True)
    return rows.view(n * (k + 1), -1)


def greedy_verify(logits: torch.Tensor, drafts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`sampled_verify` for rows that all sample greedily, from the target's argmax alone: ``logits`` ``[n * (k + 1),
    V]``, ``drafts`` ``[n, k]``. A greedy row's distribution is a one-hot at its argmax (`greedy_tokens`: the lowest
    index among equal maxima, as the kernels' argmax), so a draft is accepted while it is the argmax, and the token
    after the accepted run is the argmax there. Capturable, and on any device."""
    n, k = drafts.shape
    targets = greedy_tokens(logits).view(n, k + 1)
    drafts = drafts.long()
    accepted = (drafts == targets[:, :k]).long().cumprod(1).sum(1)
    last = targets.gather(1, accepted[:, None])
    keep = torch.arange(k + 1, device=logits.device)[None, :] < accepted[:, None]
    return torch.where(keep, F.pad(drafts, (0, 1)), last), accepted


def draft_tokens(
    logits: torch.Tensor, temperature: torch.Tensor, seed: torch.Tensor, pos: torch.Tensor,
) -> torch.Tensor:
    """``[n]``: a draft per row of ``logits`` ``[n, V]``, drawn from ``softmax(logits / T)`` at the row's
    ``temperature`` (the argmax at 0) by Gumbel-max with its ``seed`` at ``pos`` on the drafting stream. CUDA only.
    Capturable, and traced whole by Dynamo."""
    if not logits.is_cuda:
        raise ValueError(f"a sampled draft runs on CUDA, as sampling does; got {logits.device.type!r}")
    with torch.cuda.device(logits.device):
        return gumbel_sample(
            logits, torch.arange(logits.shape[0], device=logits.device), temperature, seed, pos,
            apply_temperature=True, is_drafting=True,
        )


def target_tokens(
    target: torch.Tensor, temperature: torch.Tensor, seed: torch.Tensor, pos: torch.Tensor, filtered: bool = False,
) -> torch.Tensor:
    """``[n]``: a token per row of ``target`` ``[n, V]``, which holds the logits before temperature or with
    ``filtered`` the log of `filtered_probs`, as `sampled_verify` takes it: drawn by Gumbel-max with the row's ``seed``
    at ``pos`` on the verify stream (the argmax at temperature 0), so a request draws the same token in any batch.
    CUDA only. Capturable."""
    if not target.is_cuda:
        raise ValueError(f"a sampled draw runs on CUDA, as sampling does; got {target.device.type!r}")
    with torch.cuda.device(target.device):
        return gumbel_sample(
            target, torch.arange(target.shape[0], device=target.device), temperature, seed, pos,
            apply_temperature=not filtered, is_drafting=False,
        )


class DraftArgs(NamedTuple):
    """A step's draft parameters, one row a request (`draft_args`). A drafter draws in its own forward: row ``r``'s
    draft at position ``j`` of its verify block comes from ``softmax(logits / T)`` at ``temperature[r]`` (the argmax
    at 0), with ``seed[r]`` at ``offset[r] + j`` on the drafting stream, which is how `verify` reads the drafts back."""

    temperature: torch.Tensor  # [n] float32
    seed: torch.Tensor  # [n] int64
    offset: torch.Tensor  # [n] int64: each row's verify block starts here in its stream

    def draw(self, logits: torch.Tensor, position: int) -> torch.Tensor:
        """``[n]``: each row's draft at ``position`` (0 to k - 1) from ``logits`` ``[n, V]`` (`draft_tokens`)."""
        return draft_tokens(logits, self.temperature, self.seed, self.offset + position)


def sampled_verify(
    target: torch.Tensor, drafts: torch.Tensor, rows: VerifyRows, temperature: torch.Tensor, seed: torch.Tensor,
    draft_logits: torch.Tensor | None = None, filtered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify each row's ``drafts`` ``[n, k]`` against the target ``target`` ``[n * (k + 1), V]``, at each row's
    ``temperature`` and ``seed``, at the positions of ``rows``. ``target`` holds the target's logits before
    temperature, or with ``filtered`` the log of `filtered_probs` (temperature applied, and -inf blocks the resample
    skips). Returns the tokens ``[n, k + 1]`` and the drafts accepted per row ``[n]``; entries past ``accepted`` are
    the drafts (0 past the last), valid ids with no meaning. CUDA only. Capturable.

    Drafts `draft_tokens` drew come with ``draft_logits`` ``[n, k, V]``, the logits before temperature each was drawn
    from; without them the drafts are argmaxes, point masses."""
    if not target.is_cuda:
        raise ValueError(f"a sampled verify runs on CUDA, as sampling does; got {target.device.type!r}")
    # CPU users of DraftArgs need no libdevice. Load it only for CUDA verification.
    from mstar.engine.resources.sampler.rejection import rejection_sample

    k = drafts.shape[1]
    drafts = drafts.long()
    with torch.cuda.device(target.device):
        tokens, emitted = rejection_sample(
            target, draft_logits, F.pad(drafts, (1, 0)).view(-1), rows.cu_num_logits, rows.pos, rows.idx_mapping,
            rows.expanded_idx_mapping, rows.expanded_local_pos, temperature, seed, k,
            processed=filtered, skip_masked_vocab_blocks=filtered, sampled=F.pad(drafts, (0, 1)),
        )
    return tokens, emitted.long() - 1
