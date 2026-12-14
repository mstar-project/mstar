# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/mxfp8.py
"""MXFP8 (e4m3 values, ue8m0 scales per 32 elements) activation quantization:
the device functions the routing and SwiGLU kernels quantize with."""

import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from .block_scales import _scale_offsets


@triton.jit
def _mxfp8_block(groups):
    amax = tl.max(tl.abs(groups), 1)
    raw_scale = amax * (1.0 / 448.0)
    min_scale = tl.full((), 2.0**-127, tl.float32)
    exponent = ((raw_scale.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = tl.where(raw_scale <= min_scale, 0, tl.minimum(exponent, 254))
    exponent = tl.where(raw_scale != raw_scale, 255, exponent)  # noqa: PLR0124 (NaN test)
    scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), min_scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    inverse = tl.where(exponent == 0, 2.0**127, tldevice.rcp_rn(scale))
    inverse = tl.where(exponent == 255, 0.0, inverse)
    values = groups * inverse[:, None]
    values = tl.minimum(
        tl.maximum(values, -448.0), 448.0, propagate_nan=tl.PropagateNan.ALL
    )
    return values.to(tl.float8e4nv), exponent


@triton.jit
def _store_mxfp8_block(
    Values,
    Scales,
    row,
    start,
    values,
    exponent,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # Stores the block at column ``start`` of output row ``row``.
    groups = start // 32 + tl.arange(0, BLOCK // 32)
    tl.store(Scales + _scale_offsets(row, groups, N // 32, TILE), exponent)
    cols = start + tl.arange(0, BLOCK)
    tl.store(Values + row * N + cols, tl.reshape(values, (BLOCK,)))
