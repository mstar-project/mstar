"""Varlen attention for BAGEL's eager ViT fallback when flash_attn isn't installed.

BAGEL's ViT has two attention paths: the engine-owned ragged attention resource
(``use_ragged=True``) used under graph capture, and an eager fallback
(``BagelViTAttention.attend``) that packs several images into one sequence with
``cu_seqlens`` without going through the engine's ragged plan lifecycle (for
example, eager ViT forwards and non-captured steps where FlashInfer has to
zero-pad SigLIP2's head_dim=72 to 128). Because that eager path runs outside a
paged/ragged KV engine step when ``flash_attn`` is unavailable, it calls this
op directly rather than planning through the engine's ragged resource, matching
:mod:`mstar.model.components.window_attention`.

On CUDA that eager fallback calls ``flash_attn.flash_attn_varlen_func`` when
installed. On ROCm there is no ``flash_attn`` wheel, so this module dispatches
through :class:`~mstar.platforms.dispatch.PlatformDispatch` to AITER's
``flash_attn_varlen_func`` via ``mstar::varlen_attention`` when AITER actually
imports (:func:`~mstar.engine.resources.attn.ragged.aiter.aiter_varlen_unavailable_reason`).
With neither available, callers fall back to per-segment SDPA.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

from mstar.platforms.dispatch import PlatformDispatch

logger = logging.getLogger(__name__)


@torch.library.custom_op("mstar::varlen_attention", mutates_args=())
def varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Same contract as ``flash_attn_varlen_func``, with ``q`` ``[Tq, Hq, D]``
    and ``k``/``v`` ``[Tk, Hk, D]``. Causal masks are aligned bottom-right."""
    from aiter import flash_attn_varlen_func

    out = flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q.to(torch.int32), cu_seqlens_k.to(torch.int32),
        max_seqlen_q, max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    out = out[0] if isinstance(out, tuple) else out
    # match the contiguous layout the fake below promises
    return out.contiguous()


@varlen_attention.register_fake
def _(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, softmax_scale=None):
    return q.new_empty(*q.shape[:-1], v.shape[-1])


def _unavailable(*_args, **_kwargs) -> torch.Tensor:
    raise RuntimeError("varlen_attention has no kernel on this platform")


def _rocm() -> Callable[..., torch.Tensor]:
    from mstar.engine.resources.attn.ragged.aiter import aiter_varlen_unavailable_reason

    if reason := aiter_varlen_unavailable_reason():
        logger.warning(
            "AITER varlen attention is unavailable (%s); eager varlen callers will fall back to SDPA",
            reason,
        )
        return _unavailable
    return varlen_attention


_varlen_attention = PlatformDispatch("mstar::varlen_attention", rocm=_rocm, default=lambda: _unavailable)


def varlen_attention_kernel() -> Callable[..., torch.Tensor] | None:
    """This platform's varlen attention kernel, or None when none is available."""
    kernel = _varlen_attention.resolve()
    return None if kernel is _unavailable else kernel


def varlen_attention_available() -> bool:
    """True if :func:`varlen_attention` has a working kernel on this platform."""
    return varlen_attention_kernel() is not None
