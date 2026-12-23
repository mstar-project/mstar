"""Varlen chunked Mamba-2 (SSD) Triton kernels.

Vendored from vLLM's ``model_executor/layers/mamba/ops/ssd_*.py`` (Apache-2.0),
adapted from Tri Dao and Albert Gu's mamba-ssm. Kept intact apart from removing
vLLM couplings, adding optional pool-indexed initial states and chunk-boundary
state scattering, skipping 0-length padding chunks for CUDA graph capture, and
updating post-chunk states in place when dtypes match.
"""

from mstar.utils.mamba_ssd.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
    scatter_chunk_states,
)

__all__ = [
    "mamba_chunk_scan_combined_varlen",
    "scatter_chunk_states",
]
