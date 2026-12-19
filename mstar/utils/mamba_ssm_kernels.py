"""Shared resolver for optional fused Triton Mamba-2 kernels.

Checks a locally installed ``mamba_ssm`` package first, then falls back to the
Hugging Face ``kernels`` hub package (``kernels-community/mamba-ssm``, v2).
Both the engine's ``Mamba2Manager`` (chunked SSD scan) and the shared
Nemotron-H ``RMSNormGated`` layer resolve through this module so kernel lookup
happens once per process, never on CPU, and warns clearly on fallback.
"""

from __future__ import annotations

import importlib
import logging
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _resolve_mamba_ssm_root() -> str | None:
    """Return the importable root package name providing ``ops.triton.*``, or None."""
    try:
        importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
        return "mamba_ssm"
    except Exception:
        pass
    try:
        from kernels import get_kernel

        pkg = get_kernel("kernels-community/mamba-ssm", version=2)
        return pkg.__name__
    except Exception as exc:
        logger.warning(
            "Fused Mamba-2 Triton kernels (mamba_ssm / kernels-community/mamba-ssm) "
            "unavailable (%s); falling back to PyTorch implementations.",
            exc,
        )
        return None


@lru_cache(maxsize=1)
def resolve_mamba_chunk_scan() -> Any | None:
    """Return ``mamba_chunk_scan_combined`` if available, else None."""
    root = _resolve_mamba_ssm_root()
    if root is None:
        return None
    try:
        mod = importlib.import_module(f"{root}.ops.triton.ssd_combined")
        return mod.mamba_chunk_scan_combined
    except Exception as exc:
        logger.warning("Failed to import %s.ops.triton.ssd_combined: %s", root, exc)
        return None


@lru_cache(maxsize=1)
def resolve_gated_rmsnorm() -> Any | None:
    """Return ``rmsnorm_fn`` (fused gated RMSNorm) if available, else None."""
    root = _resolve_mamba_ssm_root()
    if root is None:
        return None
    try:
        mod = importlib.import_module(f"{root}.ops.triton.layernorm_gated")
        return mod.rmsnorm_fn
    except Exception as exc:
        logger.warning("Failed to import %s.ops.triton.layernorm_gated: %s", root, exc)
        return None


@torch.compiler.disable
def run_triton_gated_rmsnorm(
    fn: Any,
    y: Tensor,
    weight: Tensor,
    z: Tensor,
    eps: float,
    group_size: int,
) -> Tensor:
    """Invoke fused Triton gated RMSNorm outside Dynamo tracing."""
    return fn(
        y,
        weight,
        None,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=False,
    )


@torch.compiler.disable
def run_triton_mamba_chunk_scan(
    fn: Any,
    x: Tensor,
    dt: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    d: Tensor | None = None,
    dt_bias: Tensor | None = None,
    initial_states: Tensor | None = None,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    chunk_size: int = 256,
    return_final_states: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Invoke fused Triton ``mamba_chunk_scan_combined`` outside Dynamo tracing."""
    init = None if initial_states is None else initial_states.to(torch.float32).contiguous()
    res = fn(
        x.contiguous(),
        dt.contiguous(),
        a.float().contiguous(),
        b.contiguous(),
        c.contiguous(),
        chunk_size=chunk_size,
        D=None if d is None else d.to(x.dtype).contiguous(),
        z=None,
        dt_bias=None if dt_bias is None else dt_bias.float().contiguous(),
        initial_states=init,
        dt_softplus=True,
        dt_limit=time_step_limit,
        return_final_states=return_final_states,
    )
    if return_final_states:
        y, final = res
        return y.to(x.dtype), final.float()
    return res.to(x.dtype)


@torch.compiler.disable
def run_eager_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` eagerly outside Dynamo so variable-shape loops never trigger recompilations."""
    return fn(*args, **kwargs)
