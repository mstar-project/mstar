"""Building C++/CUDA/HIP kernel extensions on first use."""

from mstar.kernels.hip.build import JitExtension, hip_runtime_ldflags

__all__ = ["JitExtension", "hip_runtime_ldflags"]
