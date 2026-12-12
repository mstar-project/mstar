"""Inkling 2's kernels, adapted from vLLM's Inkling 2 NVIDIA ops: Triton (`norm`, `attn_res`, `loop`, `sconv`), CUDA
(`conv_mix`) and FlashInfer's low-M GEMM (`linear`), each a torch custom op with an eager PyTorch path for other
tensors."""

from __future__ import annotations

import functools

import torch

from mstar.platforms import current_platform

try:
    # the kernels' own imports, which a stand-in for Triton without them (a CPU test environment) lacks
    import triton.language.extra.libdevice  # noqa: F401

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def kernels_on(device: torch.device) -> bool:
    """Whether ops on ``device`` run their kernels (an NVIDIA GPU, which the kernels' PTX targets) rather than the
    eager path."""
    return HAS_TRITON and device.type == "cuda" and current_platform.is_cuda()


@functools.cache
def pdl(device: torch.device) -> bool:
    """Whether kernels on ``device`` launch with programmatic dependent launch (Hopper and later): each waits on
    its predecessor's grid (``gdc_wait``) before reading, so its launch overlaps the predecessor's tail."""
    return current_platform.has_cuda_capability(9, device=device)
