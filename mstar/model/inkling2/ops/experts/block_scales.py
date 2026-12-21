# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/block_scales.py
"""Operand layouts of the TRT-LLM-gen expert GEMMs.

Block scales of an `[R, C]` operand are stored in tiles of 4 columns and
128 rows (R128c4, for GEMM token tiles of 128 rows and more) or 8 rows (R8c4):
scale `(r, c)` lives at `[r // 128, c // 4, r % 32, r % 128 // 32, c % 4]`
or `[r // 8, c // 4, r % 8, c % 4]`. Expert weight rows are shuffled in
blocks of 32 for the GEMM's transposed epilogue. The weights' layout is made
at load, without Triton (`mstar.model.inkling2.ops.nvfp4_mxfp8.expert_layout`).
"""

import triton
import triton.language as tl


@triton.jit
def _scale_offsets(row, cols, COLS: tl.constexpr, TILE: tl.constexpr):
    """Offsets of scales `(row, cols)` of a `COLS`-column scale matrix for
    GEMM token tiles of `TILE` rows (0: row-major)."""
    if TILE >= 128:
        tile = (row // 128) * (COLS // 4) + cols // 4
        return tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + cols % 4
    if TILE > 0:
        tile = (row // 8) * (COLS // 4) + cols // 4
        return tile * 32 + (row % 8) * 4 + cols % 4
    return row * COLS + cols
