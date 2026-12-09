"""Fused residual add + RMSNorm in Triton: ``mstar::fused_add_rms_norm``.

In place, like FlashInfer's kernel: ``residual += hidden_states``, then
``hidden_states = norm(residual) * weight`` (``* (1 + weight)`` for Gemma).
The sum stays in fp32 for the norm and each output is rounded once, to nearest
even, so the numerics match FlashInfer's.

A program normalizes ``rows_per_program`` whole rows as one tile.
``elems_per_thread`` sets the workgroup size from the tile, so one setting
carries across hidden sizes: the warps are the padded tile over (warp size x
elements per thread), between 1 and 16.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import triton
import triton.language as tl

DEFAULT_KNOBS: Mapping[str, int] = {"elems_per_thread": 16, "rows_per_program": 1, "waves_per_eu": 0}


@triton.jit
def _fused_add_rms_norm(
    h_ptr, r_ptr, w_ptr, rows, hidden, h_stride, r_stride, eps,
    GEMMA: tl.constexpr, BLOCK_N: tl.constexpr, ROWS: tl.constexpr,
):
    # one [ROWS, BLOCK_N] tile, so every row's loads are in flight before the
    # first store (a loop over rows would wait on each row's stores)
    cols = tl.arange(0, BLOCK_N)
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    in_row = cols < hidden
    mask = (row < rows)[:, None] & in_row[None, :]
    w = tl.load(w_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
    if GEMMA:
        w = w + 1.0
    h = tl.load(h_ptr + row[:, None] * h_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row[:, None] * r_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    total = h + r
    tl.store(r_ptr + row[:, None] * r_stride + cols[None, :], total.to(r_ptr.dtype.element_ty), mask=mask)
    rms_rcp = tl.rsqrt(tl.sum(total * total, axis=1) / hidden + eps)
    out = total * rms_rcp[:, None] * w[None, :]
    tl.store(h_ptr + row[:, None] * h_stride + cols[None, :], out.to(h_ptr.dtype.element_ty), mask=mask)


def launch_options(
    hidden: int, knobs: Mapping[str, Any], device: torch.device | None = None,
) -> dict[str, int]:
    """The block width, rows per program and Triton launch options for rows of
    ``hidden`` columns at ``knobs``."""
    from mstar.platforms import current_platform

    block, rows = triton.next_power_of_2(hidden), int(knobs["rows_per_program"])
    warps = block * rows // (current_platform.warp_size(device) * int(knobs["elems_per_thread"]))
    options = {"BLOCK_N": block, "ROWS": rows, "num_warps": max(1, min(16, warps))}
    if current_platform.is_rocm():
        options["waves_per_eu"] = int(knobs.get("waves_per_eu", 0))
    return options


def fused_add_rms_norm(
    hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma: bool,
    knobs: Mapping[str, Any] = DEFAULT_KNOBS,
) -> None:
    """``mstar::fused_add_rms_norm`` on 2-D tensors with matching dtype and unit
    last-dimension stride (including 1-D contiguous ``weight``)."""
    if (
        hidden_states.dim() != 2
        or residual.dim() != 2
        or weight.dim() != 1
        or hidden_states.shape != residual.shape
        or weight.shape[0] != hidden_states.shape[1]
    ):
        raise ValueError(
            f"fused_add_rms_norm expects 2-D matching hidden_states/residual and 1-D weight, "
            f"got {tuple(hidden_states.shape)}, {tuple(residual.shape)}, {tuple(weight.shape)}"
        )
    if not (hidden_states.dtype == residual.dtype == weight.dtype):
        raise ValueError(
            f"fused_add_rms_norm requires matching dtypes, got "
            f"{hidden_states.dtype}, {residual.dtype}, {weight.dtype}"
        )
    if hidden_states.stride(-1) != 1 or residual.stride(-1) != 1 or weight.stride(-1) != 1:
        raise ValueError(
            f"fused_add_rms_norm requires unit last-dimension stride, got "
            f"hidden_states={hidden_states.stride(-1)}, residual={residual.stride(-1)}, "
            f"weight={weight.stride(-1)}"
        )
    rows, hidden = hidden_states.shape
    if rows == 0:
        return
    options = launch_options(hidden, knobs, hidden_states.device)
    grid = (triton.cdiv(rows, options["ROWS"]),)
    _fused_add_rms_norm[grid](
        hidden_states, residual, weight, rows, hidden, hidden_states.stride(0), residual.stride(0), eps,
        GEMMA=bool(gemma), **options,
    )
