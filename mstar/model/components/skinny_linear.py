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

``linear`` sends rows of that width to ``mstar::skinny_linear`` on AMD GPUs and
every other call to ``F.linear``. The op is opaque to Inductor, so the compiled
graph keeps AITER's kernel instead of fusing the GEMM with its neighbours. It
runs ``wvSpltK`` on gfx942, the one architecture it was measured on, and
``F.linear`` everywhere else.
"""

from __future__ import annotations

import functools
import importlib.util

import torch
import torch.nn.functional as F

# Rows (tokens) up to which wvSpltK beats F.linear, measured above
MAX_ROWS = 2
# wvSpltK's fast variant holds the activations in LDS, rows x K elements up to 32 Ki,
# and takes an even number of output features
_LDS_ELEMENTS = 32 * 1024
_ARCHS = ("gfx942",)


def use_skinny(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``linear`` sends ``x @ weight.T`` to ``mstar::skinny_linear``.

    Only checks that tracing can resolve (dtypes, shapes, layout); the op itself
    checks the architecture and AITER at run time.
    """
    if torch.version.hip is None or not x.is_cuda or torch.is_grad_enabled():
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    if weight.dim() != 2 or not weight.is_contiguous() or weight.shape[0] % 2:
        return False
    k = x.shape[-1]
    if k == 0 or k % 8 or weight.shape[1] != k:
        return False
    rows = x.numel() // k
    return 0 < rows <= MAX_ROWS and rows * k <= _LDS_ELEMENTS


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``F.linear``, through AITER's skinny GEMM at decode width on AMD GPUs."""
    if not use_skinny(x, weight):
        return F.linear(x, weight, bias)
    out = torch.ops.mstar.skinny_linear(x.reshape(-1, x.shape[-1]), weight)
    out = out.view(*x.shape[:-1], weight.shape[0])
    return out if bias is None else out + bias


@functools.cache
def _kernel(device_index: int):
    """AITER's ``wvSpltK`` and the device's CU count, or None where it isn't measured or installed."""
    props = torch.cuda.get_device_properties(device_index)
    if props.gcnArchName.split(":")[0] not in _ARCHS or importlib.util.find_spec("aiter") is None:
        return None
    from aiter import wvSpltK

    return wvSpltK, props.multi_processor_count


@torch.library.custom_op("mstar::skinny_linear", mutates_args=())
def skinny_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` ``[rows, K]`` with ``rows <= MAX_ROWS``: AITER's
    ``wvSpltK`` on gfx942, ``F.linear`` on any other device."""
    hit = _kernel(x.device.index if x.device.index is not None else torch.cuda.current_device()) \
        if x.is_cuda and torch.version.hip is not None else None
    if hit is None:
        return F.linear(x, weight)
    kernel, cus = hit
    out = x.new_empty(x.shape[0], weight.shape[0])
    kernel(weight, x.contiguous(), out, x.shape[0], cus)
    return out


@skinny_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])
