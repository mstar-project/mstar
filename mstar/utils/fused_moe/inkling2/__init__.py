# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/__init__.py
"""Inkling 2's routed experts as vLLM runs them. On Blackwell: the fused router, top-k and tile-padded expert layout
with the activations quantized into it (`moe.route`), FlashInfer's TRT-LLM-gen batched block-scaled GEMMs
(`trtllm_bmm`), the softcapped SwiGLU fused with the down-projection input quantization (`activation`) and the top-k
combine (`moe.combine`). On Hopper: the router and top-k, Humming's GEMMs and the SwiGLU (`moe_sm90`), and the same
combine. Imported lazily: it needs triton, and FlashInfer on Blackwell or ``humming-kernels`` on Hopper."""

import functools

import torch
import triton

from mstar.platforms import current_platform

# Triton 3.7 miscompiles a reduction over a reshaped, permuted block in one- and two-warp programs: the per-32-column
# max of `moe._load_blocks`' 256-column tail of a 2304-column row comes out wrong (and with it the scales and values
# quantized from it), where 3.8 gets it right and four warps do too. Under 3.7 the ported kernels launch with at
# least this many warps; the results are the same bits either way, as every reduction they make is exact or an
# explicit tree. Delete the workaround once the pins require Triton 3.8 or newer (torch 2.14).
MIN_WARPS = 4 if tuple(int(v) for v in triton.__version__.split(".")[:2]) < (3, 8) else 1


@functools.cache
def cuda_capability(device: torch.device) -> tuple[int, int]:
    """Cache by a tensor's concrete device, never by the unindexed current-device alias."""
    if device.index is None:
        raise ValueError(f"Inkling 2 expert kernels require an indexed tensor device, got {device}")
    capability = current_platform.cuda_capability(device)
    if capability is None:
        raise ValueError(f"Inkling 2 expert kernels require an NVIDIA GPU, got {device}")
    return capability
