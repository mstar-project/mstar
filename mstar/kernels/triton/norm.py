"""Fused residual add + RMSNorm in Triton, for ``mstar::fused_add_rms_norm`` on AMD GPUs.

In place, like FlashInfer's kernel: ``residual += hidden_states``, then
``hidden_states = norm(residual) * weight`` (``* (1 + weight)`` for Gemma).
The sum stays in fp32 for the norm and each output is rounded once, to nearest
even, so the numerics match FlashInfer's.

A program normalizes ``rows_per_program`` whole rows as one tile.
``elems_per_thread`` sets the workgroup size from the tile, so one setting
carries across hidden sizes: the warps are the padded tile over (warp size x
elements per thread), between 1 and 16. ``waves_per_eu`` is the AMD compiler's
occupancy hint (0: its own choice).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import triton
import triton.language as tl

KNOBS = ("elems_per_thread", "rows_per_program", "waves_per_eu")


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


def _power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def launch_options(hidden: int, knobs: Mapping[str, Any] | None, warp_size: int) -> dict[str, int]:
    """The kernel's launch options for rows of ``hidden`` columns at a table row's ``knobs``.

    Raises ValueError unless ``knobs`` holds exactly ``KNOBS`` as ints, with
    ``elems_per_thread`` and ``rows_per_program`` positive powers of two (they
    size the tile and the warp count, which Triton needs as powers of two) and
    ``waves_per_eu >= 0``."""
    if knobs is None or set(knobs) != set(KNOBS) or any(type(knobs[k]) is not int for k in KNOBS):
        raise ValueError(f"a triton fused_add_rms_norm config holds int {list(KNOBS)}, got {knobs}")
    elems, rows, waves = (knobs[k] for k in KNOBS)
    if not (_power_of_two(elems) and _power_of_two(rows) and waves >= 0):
        raise ValueError(f"elems_per_thread and rows_per_program must be positive powers of two and "
                         f"waves_per_eu >= 0, got {dict(knobs)}")
    block = triton.next_power_of_2(hidden)
    warps = max(1, min(16, block * rows // (warp_size * elems)))
    return {"BLOCK_N": block, "ROWS": rows, "num_warps": warps, "waves_per_eu": waves}


def fused_add_rms_norm(
    hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma: bool,
    options: Mapping[str, int],
) -> None:
    """Launch at ``options`` from :func:`launch_options` for ``hidden_states.shape[1]``. Takes
    ``[rows, hidden]`` ``hidden_states`` and ``residual`` and a ``[hidden]`` ``weight`` of one
    dtype, each with unit column stride; the caller checks (``rms_norm.rocm``)."""
    rows, hidden = hidden_states.shape
    if rows == 0:
        return
    _fused_add_rms_norm[(triton.cdiv(rows, options["ROWS"]),)](
        hidden_states, residual, weight, rows, hidden, hidden_states.stride(0), residual.stride(0), eps,
        GEMMA=bool(gemma), **options,
    )
