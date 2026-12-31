# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/__init__.py
"""Routed experts as vLLM runs Inkling 2's. On Blackwell: the fused router, top-k and tile-padded expert layout
with the activations quantized into it (`moe.route`), FlashInfer's TRT-LLM-gen batched block-scaled GEMMs
(`trtllm_bmm`), the softcapped SwiGLU fused with the down-projection input quantization (`activation`) and the top-k
combine (`moe.combine`). On Hopper: the router and top-k, Humming's GEMMs and the SwiGLU (`moe_sm90`), and the same
combine. Submodules that need triton, FlashInfer (Blackwell), or ``humming-kernels`` (Hopper) are imported lazily;
keep this ``__init__`` lightweight so CPU weight-loader paths can import ``nvfp4_mxfp8`` without triton."""

import functools

import torch

from mstar.platforms import current_platform


@functools.cache
def cuda_capability(device: torch.device) -> tuple[int, int]:
    """Cache by a tensor's concrete device, never by the unindexed current-device alias."""
    if device.index is None:
        raise ValueError(f"the NVFP4 / MXFP8 expert kernels require an indexed tensor device, got {device}")
    capability = current_platform.cuda_capability(device)
    if capability is None:
        raise ValueError(f"the NVFP4 / MXFP8 expert kernels require an NVIDIA GPU, got {device}")
    return capability
