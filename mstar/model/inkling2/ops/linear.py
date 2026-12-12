# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/linear.py
"""bf16 linears: small batches on FlashInfer's CuTe DSL low-M kernels, larger ones on cuBLAS.

vLLM's `linear` as it is, but for three branches M* never takes: the ``out`` argument (vLLM's loop writes an output
projection into its block stack), FlashInfer autotuning (M* runs none) and the SM12x low-M GEMM (not ported). The
low-M branch is a custom op, so a compiled region calls it as one opaque kernel.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from mstar.platforms import current_platform

# Up to this many rows, FlashInfer's CuTe DSL low-M kernels run near HBM
# bandwidth (cuBLAS is up to 2x slower); larger batches use cuBLAS.
LOW_M_MAX_TOKENS = 32


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """bf16 `x @ weight.T` with fp32 accumulation."""
    if x.shape[0] > LOW_M_MAX_TOKENS:
        return F.linear(x, weight)
    return _low_m_linear(x, weight)


@functools.cache
def _sm100(device: torch.device) -> bool:
    """vLLM's `use_sm100_kernels`: a Blackwell datacenter GPU (compute capability 10.x)."""
    capability = current_platform.cuda_capability(device)
    return capability is not None and capability[0] == 10


@torch.library.custom_op("mstar::inkling2_low_m_linear", mutates_args=())
def _low_m_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # the low-M kernels take K in multiples of 128, which Inkling 2's sizes are and the tests' small models aren't
    if not _sm100(x.device) or x.shape[1] % 128:
        return F.linear(x, weight)
    from flashinfer import mm_bf16

    return mm_bf16(x, weight.t(), pdl=True, backend="cute-dsl")


@_low_m_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))
