"""Fused Triton-kernel MoE path.

Replaces the naive per-expert Python loop in
:func:`mstar.model.components.moe.dispatch_experts_fused` with a
grouped-GEMM implementation adapted from sglang's ``fused_moe_triton``.

:func:`fused_experts` covers the bf16 / fp16 unquantized path;
:func:`fused_experts_fp8` covers block-scaled FP8 W8A8 (GLM-5.2's
fp8-resident experts).  If triton is not installed the import fails and
callers fall back to the naive dispatch.  The token-alignment step uses a
vendored CUDA kernel (JIT-built on first use) with a torch fallback.
"""
from __future__ import annotations

from mstar.utils.fused_moe.nvfp4_mxfp8 import (
    dequant_mxfp8,
    dequant_nvfp4,
    fused_experts_mxfp8,
    fused_experts_nvfp4,
)

try:
    import triton as _triton  # noqa: F401
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_check  # noqa: F401
except ImportError:
    __all__ = ["dequant_mxfp8", "dequant_nvfp4", "fused_experts_mxfp8", "fused_experts_nvfp4"]
else:
    from mstar.utils.fused_moe.kernels import moe_sum_reduce_triton
    from mstar.utils.fused_moe.runner import MoeAlignment, fused_experts, fused_experts_fp8, moe_block_m

    __all__ = [
        "MoeAlignment",
        "dequant_mxfp8",
        "dequant_nvfp4",
        "fused_experts",
        "fused_experts_fp8",
        "fused_experts_mxfp8",
        "fused_experts_nvfp4",
        "moe_block_m",
        "moe_sum_reduce_triton",
    ]
