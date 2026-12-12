"""Eager varlen attention for BAGEL's ViT when flash_attn isn't installed.

Captured forwards use the engine's ragged resource. In eager mode, BAGEL
uses FlashInfer ragged prefill for packed images on CUDA and unmasked SDPA
for one image. On ROCm it uses AITER's flash_attn_varlen_func. If the
platform kernel can't be imported, BAGEL uses SDPA with a block-diagonal
mask for packed images.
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


def _cuda() -> Callable[..., torch.Tensor]:
    try:
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        logger.warning("FlashInfer ragged prefill is unavailable (%s)", exc)
        return _unavailable

    from mstar.engine.resources.attn.ragged.flashinfer import flashinfer_varlen_attention

    return flashinfer_varlen_attention


def _rocm() -> Callable[..., torch.Tensor]:
    from mstar.engine.resources.attn.ragged.aiter import aiter_varlen_unavailable_reason

    if reason := aiter_varlen_unavailable_reason():
        logger.warning(
            "AITER varlen attention is unavailable (%s); eager varlen callers will fall back to SDPA",
            reason,
        )
        return _unavailable
    return varlen_attention


_varlen_attention = PlatformDispatch("mstar::varlen_attention", cuda=_cuda, rocm=_rocm, default=lambda: _unavailable)


def varlen_attention_kernel() -> Callable[..., torch.Tensor] | None:
    """Return the platform kernel or None. Pass CPU offsets to FlashInfer to
    avoid a layout readback per call, and device offsets to AITER."""
    kernel = _varlen_attention.resolve()
    return None if kernel is _unavailable else kernel


def varlen_attention_available() -> bool:
    """True if this platform has a varlen attention kernel."""
    return varlen_attention_kernel() is not None
