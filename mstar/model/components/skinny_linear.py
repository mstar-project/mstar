"""Decode-width linears on AMD GPUs through AITER's skinny GEMM.

At one or two tokens a bf16 or fp16 linear reads its weight once and does
little else, so its time is how close the kernel gets to HBM bandwidth. A
Qwen3.5-9B decode step's 129 GEMMs (15.9 GB of weights, each read once) on an
MI300X, graph replays:

- one token: ``F.linear`` (hipBLASLt) 5.28 ms, AITER's ``wvSpltK`` 4.55 ms;
- two tokens: 5.13 ms against 4.73 ms;
- three and four tokens: ``wvSpltK`` loses, 7.32 and 13.27 ms against 4.98 and
  4.96 ms, which is why ``MAX_ROWS`` is 2.

Inside a compiled decode capture Inductor turns a one-row ``mm`` into a Triton
reduction instead, at 5.1 ms of kernel time a step. vLLM's ROCm GEMM path runs
the same skinny kernel at one to four tokens.

``linear`` sends an unbiased product of that width to ``mstar::skinny_linear``
only where ``wvSpltK`` runs: an AMD GPU of the architecture it was measured on
(gfx942) with AITER installed. Every other call, a biased one included, is
``F.linear`` as before, so Inductor keeps lowering and fusing it. The op is
opaque to Inductor, so a compiled graph keeps AITER's kernel instead of fusing
the GEMM with its neighbours.
"""

from __future__ import annotations

import functools
import importlib.util

import torch
import torch.nn.functional as F

from mstar.platforms import current_platform

# Rows (tokens) up to which wvSpltK beats F.linear, measured above
MAX_ROWS = 2
# wvSpltK's fast variant holds the activations in LDS, rows x K elements up to 32 Ki,
# and takes an even number of output features
_LDS_ELEMENTS = 32 * 1024
_ARCHS = ("gfx942",)


def fits_skinny(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``x @ weight.T`` has a shape, dtype and layout ``wvSpltK``'s fast
    variant takes: one or two rows of matching bf16 or fp16 operands, a
    contiguous weight with an even output width, ``K`` a multiple of 8, and the
    rows' activations within its LDS. Tensor metadata only, so tracing resolves it."""
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    if weight.dim() != 2 or not weight.is_contiguous() or weight.shape[0] % 2:
        return False
    k = x.shape[-1]
    if k == 0 or k % 8 or weight.shape[1] != k:
        return False
    rows = x.numel() // k
    return 0 < rows <= MAX_ROWS and rows * k <= _LDS_ELEMENTS


def use_skinny(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    """Whether ``linear`` sends ``F.linear(x, weight, bias)`` to ``mstar::skinny_linear``:
    an unbiased product that ``fits_skinny``, outside autograd, on a device where
    ``wvSpltK`` runs. A bias stays on ``F.linear``, which adds it before rounding
    to the activations' dtype; the kernel has no bias epilogue."""
    if bias is not None or not x.is_cuda or torch.is_grad_enabled():
        return False
    return _kernel_available(x.device) and fits_skinny(x, weight)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``F.linear``, through AITER's skinny GEMM at decode width on AMD GPUs where it runs."""
    if not use_skinny(x, weight, bias):
        return F.linear(x, weight, bias)
    out = torch.ops.mstar.skinny_linear.default(x.reshape(-1, x.shape[-1]), weight)
    return out.view(*x.shape[:-1], weight.shape[0])


@functools.cache
def _kernel(device_index: int):
    """AITER's ``wvSpltK`` and the device's CU count on an AMD GPU of an
    architecture in ``_ARCHS`` with AITER installed; else None."""
    if not current_platform.is_rocm() or current_platform.arch(device_index) not in _ARCHS:
        return None
    if importlib.util.find_spec("aiter") is None:
        return None
    try:
        from aiter import wvSpltK
    except ImportError:
        return None
    return wvSpltK, torch.cuda.get_device_properties(device_index).multi_processor_count


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


@torch.compiler.assume_constant_result
def _kernel_available(device: torch.device) -> bool:
    """Whether ``wvSpltK`` runs on ``device``. A constant to dynamo, so a forward
    compiled where it doesn't (another architecture, no AITER) traces ``F.linear``
    and keeps Inductor's own lowering of the GEMM."""
    return _kernel(_index(device)) is not None


@torch.library.custom_op("mstar::skinny_linear", mutates_args=())
def skinny_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` ``[rows, K]`` with ``rows <= MAX_ROWS``: AITER's
    ``wvSpltK`` where it runs, ``F.linear`` on any other device (``linear``
    only calls the op where it runs)."""
    hit = _kernel(_index(x.device)) if x.is_cuda else None
    if hit is None:
        return F.linear(x, weight)
    kernel, cus = hit
    out = x.new_empty(x.shape[0], weight.shape[0])
    kernel(weight, x.contiguous(), out, x.shape[0], cus)
    return out


@skinny_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])
