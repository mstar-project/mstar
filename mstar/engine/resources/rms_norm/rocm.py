"""RMSNorm kernels on AMD GPUs: Triton fused add+RMSNorm and FlashInfer's ROCm fork.

Both keep FlashInfer's numerics (fp32 math, one round-to-nearest-even store), so
AMD GPUs compute what NVIDIA ones do. AITER's are a little faster per call but
store bf16 by truncation on gfx942, which biases a residual stream that passes
through every layer.

``mstar::fused_add_rms_norm`` consults the ``fused_add_rms_norm`` kernel table
(``mstar/kernels/tables/fused_add_rms_norm/``) and runs the 2-D tile Triton
kernel (``mstar.kernels.triton.norm``) where configured, falling back to
FlashInfer's ROCm fork otherwise. FlashInfer is imported lazily so the kernel
registry can inspect this module without ROCm loaded.
"""

from __future__ import annotations

import bisect
import functools
from collections.abc import Mapping
from typing import Any

import torch

from mstar.kernels.registry import (
    Impl,
    KernelOp,
    Tolerance,
    on_reset,
    register,
    row_bounds,
)
from mstar.kernels.table import Choice

FUSED_ADD_RMS_NORM = register(KernelOp(
    name="fused_add_rms_norm",
    shape=("hidden",),
    bucket="M",
    impls=(
        Impl("triton", tolerance=Tolerance(2**-7, 1e-3)),
        Impl("flashinfer", tolerance=Tolerance(2**-7, 1e-3)),
    ),
    sweep_dtypes=("bfloat16", "float16"),
    doc="ROCm fused residual add + RMSNorm: Triton 2-D tile kernel or FlashInfer ROCm fork.",
))

_PLANS: dict[tuple[int, torch.dtype, int], tuple[tuple[int, ...], tuple[Choice, ...]] | None] = {}
on_reset(_PLANS.clear)


@functools.cache
def _flashinfer_norm():
    from mstar.utils.flashinfer_rocm import import_flashinfer_rocm

    return import_flashinfer_rocm("RMSNorm").norm


def _norm_plan(
    device: torch.device, dtype: torch.dtype, hidden: int,
) -> tuple[tuple[int, ...], tuple[Choice, ...]] | None:
    if device.type != "cuda":
        return None
    key = (device.index or 0, dtype, hidden)
    if key in _PLANS:
        return _PLANS[key]
    entry = FUSED_ADD_RMS_NORM.lookup(dtype, {"hidden": hidden}, device)
    plan: tuple[tuple[int, ...], tuple[Choice, ...]] | None
    if entry is None:
        plan = None
    else:
        plan = (row_bounds(entry.rows), tuple(choice for _, choice in entry.rows))
    _PLANS[key] = plan
    return plan


def _select_fused_add_choice(
    device: torch.device, dtype: torch.dtype, rows: int, hidden: int,
) -> Choice | None:
    plan = _norm_plan(device, dtype, hidden)
    if plan is None:
        return None
    bounds, choices = plan
    return choices[bisect.bisect_left(bounds, rows)]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    norm = _flashinfer_norm()
    # the fork's kernel takes 2-D input only; per-head norms arrive 3-D
    if x.dim() == 2:
        return norm.rmsnorm(x, weight, eps=eps)
    return norm.rmsnorm(x.reshape(-1, x.shape[-1]), weight, eps=eps).view(x.shape)


def _triton_fused_add_rmsnorm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma: bool,
    knobs: Mapping[str, Any] | None,
) -> None:
    from mstar.kernels.triton import norm as triton_norm

    triton_norm.fused_add_rms_norm(
        hidden_states,
        residual,
        weight,
        eps,
        gemma,
        knobs if knobs is not None else triton_norm.DEFAULT_KNOBS,
    )


def fused_add_rmsnorm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma: bool,
) -> None:
    if (
        hidden_states.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and hidden_states.dim() == 2
        and residual.dim() == 2
        and weight.dim() == 1
        and hidden_states.shape == residual.shape
        and weight.shape[0] == hidden_states.shape[1]
        and hidden_states.dtype == residual.dtype == weight.dtype
        and hidden_states.stride(-1) == 1
        and residual.stride(-1) == 1
        and weight.stride(-1) == 1
    ):
        choice = _select_fused_add_choice(
            hidden_states.device, hidden_states.dtype, hidden_states.shape[0], hidden_states.shape[1],
        )
        if choice is not None and choice.impl == "triton":
            _triton_fused_add_rmsnorm(hidden_states, residual, weight, eps, gemma, choice.config)
            return
    norm = _flashinfer_norm()
    fused = norm.gemma_fused_add_rmsnorm if gemma else norm.fused_add_rmsnorm
    if weight.dim() == 1 and weight.stride(-1) != 1:
        weight = weight.contiguous()
    fused(hidden_states, residual, weight, eps)
