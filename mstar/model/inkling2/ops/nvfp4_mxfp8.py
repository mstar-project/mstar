"""Inkling 2's routed experts with NVFP4 or MXFP8 weights: the shapes their GPU path takes and its weight layout, in
PyTorch (the loader and the module need no Triton). The GPU path is vLLM's, ported as is
(`mstar.model.inkling2.ops.experts`); its PyTorch reference, the tests' oracle, is
``test/modular/inkling2_experts_reference.py``.

The checkpoint's ``hf_quant_config.json`` makes each expert GEMM quantize its input as well as its weights:

* NVFP4 layers: E2M1 values in blocks of 16 with E4M3 block scales under a per-token outer scale
  ``amax / 1536``, rounding to nearest, and the "fouroversix_mae" scale rule: each block tries the block scale
  that maps its max to 6 and the one that maps it to 4, and keeps the 4-based one only when its dequantized
  block has a strictly smaller absolute error (summed as a tree over adjacent pairs). The outer scale
  ``amax / (6 * 256)`` keeps both block scales within E4M3's 448.
* MXFP8 layers: E4M3 values in blocks of 32 with a UE8M0 scale, the power of two at or above ``amax / 448``,
  rounding to nearest.

Per token: the router picks ``top_k`` experts by ``sigmoid(logit) + bias`` and weights them by their sigmoids
renormalized (in log space) times ``route_scale``; the hidden state is quantized once; each expert's gate/up GEMM
accumulates in fp32 and rounds to bf16 (NVFP4: after the row scale ``x_amax * w_amax / (1536 * denominator)``); the
softcapped SwiGLU ``cap(g) * sigmoid(g) * cap(u)`` times the routing weight is rounded to bf16 and quantized again for
the down GEMM, which rounds each row to bf16; a token's ``top_k`` rows are summed in fp32 in slot order and rounded
to bf16.

The checkpoint's layout: ``w13`` rows interleave gate and up (row ``2 * i`` is gate row ``i``), block scales are
row-major. The Blackwell GEMMs read the rows shuffled and the scales swizzled (`expert_layout`).
"""
from __future__ import annotations

import torch

from mstar.utils.fp8_block import swizzle_block_scales


def check_expert_shapes(weight_format: str, hidden: int, inter: int) -> None:
    """Raise unless the GPU path takes experts of this ``hidden`` and ``inter``(mediate) size: ``hidden`` a
    multiple of 256 (the combine's column blocks), ``inter`` of 128 (whole 128-row scale tiles), each a power of
    two or the sum of two (a row is quantized as a power-of-two head and tail)."""
    if weight_format not in ("nvfp4", "mxfp8"):
        raise ValueError(f"unsupported expert weight_format {weight_format!r}; expected 'nvfp4' or 'mxfp8'")

    def two_pieces(n: int) -> bool:
        tail = n - (1 << (n.bit_length() - 1)) if n > 0 else 0
        return tail & (tail - 1) == 0

    if hidden % 256 or inter % 128 or not two_pieces(hidden) or not two_pieces(inter):
        raise ValueError(
            f"{weight_format} experts need a hidden size ({hidden}) that is a multiple of 256 and an intermediate "
            f"size ({inter}) that is a multiple of 128, each a power of two or the sum of two"
        )


# `shuffle_rows` is adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/block_scales.py (Apache-2.0,
# copyright contributors to the vLLM project).
def shuffle_rows(x: torch.Tensor) -> torch.Tensor:
    """``(..., R, C)`` -> the same shape with row ``4 * i + j`` of each block of 32 moved to ``8 * j + i``
    (FlashInfer's ``shuffle_matrix_a``)."""
    *_, rows, cols = x.shape
    return x.reshape(-1, rows // 32, 8, 4, cols).transpose(2, 3).reshape(x.shape).contiguous()


def expert_layout(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint-layout expert weights ``(E, rows, ·)`` and block scales ``(E, rows, ·)`` in the TRT-LLM-gen
    GEMMs' layout: rows shuffled in blocks of 32, the scales then in cuBLAS's 128-row by 4-column tiles
    (`fp8_block.swizzle_block_scales`; ``rows`` is a multiple of 128, so the experts' tiles follow each other)."""
    scale = shuffle_rows(scale)
    rows = scale.reshape(-1, scale.shape[-1])
    # one-byte scales (E4M3, E8M0) swizzle as their bytes
    tiles = swizzle_block_scales(rows.view(torch.uint8) if rows.element_size() == 1 else rows)
    return shuffle_rows(weight), tiles.view(scale.dtype).view(scale.shape)
