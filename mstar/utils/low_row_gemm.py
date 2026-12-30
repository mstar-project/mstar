"""``x @ W.T`` for a few bf16 rows on Blackwell: FlashInfer's CuTe DSL GEMMs (``mm_bf16``).

At decode width a projection is bound by reading its weight, which these split along K over
more of the GPU than cuBLAS or Inductor's kernels do. They launch with programmatic dependent
launch, so one starts while a FlashInfer kernel before it drains. FlashInfer builds a kernel
per shape on first use and keeps it for the process.

A module opts in (:func:`take`), since a compiled forward sees one opaque op where it might
have fused the GEMM with its neighbors: worth it for a wide projection on its own, not for a
small one already in a fused kernel.
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from mstar.platforms import current_platform

if TYPE_CHECKING:
    from mstar.distributed.communication import CommGroup

logger = logging.getLogger(__name__)

MAX_ROWS = 32  # FlashInfer's bound for these kernels
_K_MULTIPLE = 128
_ALIGN_BYTES = 32  # of every operand's address


def unavailable(weight: torch.Tensor) -> str | None:
    """Why the kernels can't multiply by ``weight (N, K)``, or None when nothing about it or the GPU rules it out
    (:func:`start` runs one)."""
    if not (weight.is_cuda and current_platform.is_cuda()):
        return "they run on NVIDIA GPUs"
    try:
        capability = current_platform.cuda_capability(weight.device)
    except Exception as e:  # on this rank alone, maybe: its peers wait in the vote
        return f"the GPU didn't answer for its capability: {type(e).__name__}: {str(e)[:200]}"
    if capability not in ((10, 0), (10, 3)):
        return "they run on sm_100 and sm_103"
    if weight.dim() != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return f"they take a contiguous bf16 matrix, not {weight.dtype} {tuple(weight.shape)}"
    if not weight.numel() or weight.shape[1] % _K_MULTIPLE:
        return f"they take inputs in multiples of {_K_MULTIPLE}, not {weight.shape[1]}"
    if weight.data_ptr() % _ALIGN_BYTES:
        return f"they take a weight aligned to {_ALIGN_BYTES} bytes"
    return None


def start(weight: torch.Tensor) -> str | None:
    """Build and launch the kernel of every row count ``weight`` can meet, or return why one didn't run: FlashInfer
    without these kernels, or without the CuTe DSL they compile through. The row count picks the kernel, one that
    multiplies directly or one that splits K, and its tile, so one that runs says nothing of the next. What a capture
    or a step launches later is all built here."""
    rows = 0
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_available
        from flashinfer.gemm import mm_bf16  # noqa: F401

        if not is_cute_dsl_available():
            return "they compile through CuTe DSL, and nvidia-cutlass-dsl isn't installed"
        x = weight.new_zeros(MAX_ROWS, weight.shape[1])
        for rows in range(1, MAX_ROWS + 1):
            torch.ops.mstar.low_row_gemm(x[:rows], weight)
    except Exception as e:  # a missing package, DSL target or kernel, each its own type
        logger.warning("FlashInfer's low-row GEMM didn't start", exc_info=True)
        return f"they didn't start{f' at {rows} rows' if rows else ''}: {type(e).__name__}: {str(e)[:200]}"
    return None


def device_fault(device: torch.device) -> Exception | None:
    """What went wrong on ``device`` in what was launched on it so far, or None. A kernel runs after its launch has
    returned, so one that breaks the GPU raises here, and may not have before."""
    try:
        torch.cuda.synchronize(device)
    except Exception as e:
        return e
    return None


def take(modules: Iterable[nn.Module], group: CommGroup | None = None) -> int:
    """Turn the kernels on for the ``modules`` (each with a ``takes_low_rows`` switch) whose ``weight`` they take,
    and return how many that is. A module with no such weight, as a quantized one, keeps its own product. Call it
    with the weights loaded, before a graph captures them, on every rank of ``group`` at the same point: a module
    takes them on every rank or on none, since each rank of a tensor-parallel group routes by its own logits. All that
    can fail on one rank alone comes before the vote and is part of it, the kernels' runs too: each GPU they launched
    on is waited for once. A launch that broke a GPU, where F.linear wouldn't run either, raises on every rank."""
    from mstar.distributed.agreement import GpuFaultError, agreed_all, vote_fault

    quant_mod = sys.modules.get("mstar.model.components.quant_linear")
    quant_weight = getattr(quant_mod, "QuantWeight", ()) if quant_mod is not None else ()

    modules, started = list(modules), {}
    reasons, launched_on = [], {}  # the devices, in order
    for module in modules:
        weight = None if isinstance(module, quant_weight) else getattr(module, "weight", None)
        reason = unavailable(weight) if isinstance(weight, torch.Tensor) else "they take a plain weight"
        if reason is None:
            if weight.shape not in started:
                started[weight.shape] = start(weight)
                launched_on[weight.device] = None
            reason = started[weight.shape]
        reasons.append(reason)
    broken = next(filter(None, [device_fault(device) for device in launched_on]), None)
    if broken is not None:
        exc = GpuFaultError("a launch of FlashInfer's low-row GEMM left a GPU of this node unusable")
        exc.__cause__ = broken
        vote_fault(group, exc)
    agreed = agreed_all(group, [reason is None for reason in reasons])
    for module, fit in zip(modules, agreed, strict=True):
        module.takes_low_rows = fit
    for reason, count in Counter(filter(None, reasons)).items():
        logger.info("%d of %d projections keep their GEMM over FlashInfer's low-row one: %s",
                    count, len(modules), reason)
    return sum(agreed)


def takes_rows(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether a module that took the kernels multiplies ``x`` on them: 1 to ``MAX_ROWS`` rows, where its weight is."""
    return x.dim() == 2 and 1 <= x.shape[0] <= MAX_ROWS and x.dtype == weight.dtype and x.device == weight.device


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, *, low_row: bool) -> torch.Tensor:
    """``F.linear``, on FlashInfer's kernels for the rows of a module that took them (`takes_rows`)."""
    if low_row and bias is None and takes_rows(x, weight):
        return torch.ops.mstar.low_row_gemm(x, weight)
    return F.linear(x, weight, bias)


@torch.library.custom_op("mstar::low_row_gemm", mutates_args=())
def _low_row_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    if x.shape[0] == 1:
        # One row cut from a wider tensor keeps that tensor's stride, and torch calls it contiguous all the same. The
        # kernels take only a stride of the row's own width.
        x = x[0].unsqueeze(0)
    if x.numel() and x.data_ptr() % _ALIGN_BYTES:
        # A contiguous slice view can start at an unaligned offset. Materialize a fresh allocation so one TP rank
        # cannot silently diverge to F.linear while peers run mm_bf16.
        x = x.clone()
    if not x.numel() or x.data_ptr() % _ALIGN_BYTES or weight.data_ptr() % _ALIGN_BYTES:
        return F.linear(x, weight)
    from flashinfer.gemm import mm_bf16

    # pdl: the kernel may read the weight before the one ahead of it ends, and nothing writes a weight
    return mm_bf16(x, weight.T, backend="cute-dsl", pdl=True)


@_low_row_gemm.register_fake
def _(x, weight):
    return x.new_empty(x.shape[0], weight.shape[0])
