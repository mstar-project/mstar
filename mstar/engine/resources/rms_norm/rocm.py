"""RMSNorm kernels on AMD GPUs: FlashInfer's ROCm fork, and M*'s Triton fused
add + RMSNorm where a kernel table picks it.

Both keep FlashInfer's numerics (fp32 math, one round-to-nearest-even store), so
AMD GPUs compute what NVIDIA ones do. AITER's are a little faster per call but
store bf16 by truncation on gfx942, which biases a residual stream that passes
through every layer. Imported only on ROCm.

``fused_add_rmsnorm`` reads the ``fused_add_rms_norm`` table once per (GPU,
dtype, hidden size). Each row names ``triton`` with its launch knobs
(``mstar.kernels.triton.norm``) or ``flashinfer``. Shapes without an entry, and
layouts the Triton kernel doesn't take, run FlashInfer.
"""

from __future__ import annotations

import bisect
import functools
from collections.abc import Callable
from typing import NamedTuple

import torch

from mstar.engine.resources.rms_norm.rms_norm import FUSED_ADD_RMS_NORM
from mstar.kernels.registry import on_reset, row_bounds
from mstar.kernels.table import Choice
from mstar.platforms import current_platform
from mstar.utils.flashinfer_rocm import import_flashinfer_rocm

_norm = import_flashinfer_rocm("RMSNorm").norm

# (hidden_states, residual, weight, eps, gemma), in place
FusedAddKernel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float, bool], None]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # the fork's kernel takes 2-D input only; per-head norms arrive 3-D
    if x.dim() == 2:
        return _norm.rmsnorm(x, weight, eps=eps)
    return _norm.rmsnorm(x.reshape(-1, x.shape[-1]), weight, eps=eps).view(x.shape)


def flashinfer_fused_add_rmsnorm(
    hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    eps: float, gemma: bool,
) -> None:
    fused = _norm.gemma_fused_add_rmsnorm if gemma else _norm.fused_add_rmsnorm
    # FlashInfer's kernels take a unit-stride weight; a contiguous one passes through uncopied
    fused(hidden_states, residual, weight.contiguous(), eps)


def kernel_for(choice: Choice, hidden: int, warp_size: int) -> FusedAddKernel:
    """What a table row runs at ``hidden``: FlashInfer, or the Triton kernel at the row's launch
    options. Raises ValueError for a config the kernel can't take."""
    if choice.impl == "flashinfer":
        return flashinfer_fused_add_rmsnorm
    from mstar.kernels.triton import norm as triton_norm

    options = triton_norm.launch_options(hidden, choice.config, warp_size)
    return functools.partial(triton_norm.fused_add_rms_norm, options=options)


class _Plan(NamedTuple):
    """One (GPU, dtype, hidden) entry: ``rows`` tokens run ``kernels[bisect_left(bounds, rows)]``."""

    bounds: tuple[int, ...]
    kernels: tuple[FusedAddKernel, ...]


_PLANS: dict[tuple[torch.device, torch.dtype, int], _Plan | None] = {}
on_reset(_PLANS.clear)


def _plan(device: torch.device, dtype: torch.dtype, hidden: int) -> _Plan | None:
    """The table's rows for (GPU, dtype, hidden), each row's kernel built and checked on first use;
    None without an entry."""
    key = (device, dtype, hidden)
    if key not in _PLANS:
        entry = FUSED_ADD_RMS_NORM.lookup(dtype, {"hidden": hidden}, device)
        if entry is None:
            _PLANS[key] = None
        else:
            warp_size = current_platform.warp_size(device)
            kernels = tuple(kernel_for(choice, hidden, warp_size) for _, choice in entry.rows)
            _PLANS[key] = _Plan(row_bounds(entry.rows), kernels)
    return _PLANS[key]


def fused_add_rmsnorm(
    hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    eps: float, gemma: bool,
) -> None:
    """The op's ROCm kernel, for matching fp16 / bf16 tensors (the op runs any other dtype mix
    unfused). The Triton kernel takes ``[rows, hidden]`` tensors with unit column stride (any row
    stride); other layouts run FlashInfer."""
    kernel = flashinfer_fused_add_rmsnorm
    if (
        hidden_states.dim() == 2
        and residual.shape == hidden_states.shape
        and weight.shape == hidden_states.shape[1:]
        and hidden_states.stride(-1) == residual.stride(-1) == weight.stride(-1) == 1
    ):
        rows, hidden = hidden_states.shape
        plan = _plan(hidden_states.device, hidden_states.dtype, hidden)
        if plan is not None:
            kernel = plan.kernels[bisect.bisect_left(plan.bounds, rows)]
    kernel(hidden_states, residual, weight, eps, gemma)
