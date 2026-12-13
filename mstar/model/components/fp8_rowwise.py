"""Rowwise FP8 for FLUX.2 klein. Store one scale per output channel and quantize
activations per token. The caller chooses whether to compile the PyTorch operations.
The MI325X quality measurements are in #1099.
"""

from __future__ import annotations

import torch

from mstar.model.components.quant_linear import LinearFormat, register_format
from mstar.platforms import current_platform

# hipBLASLt and cuBLASLt rowwise fp8 GEMMs require both weight dimensions in multiples of 16
_ALIGN = 16


def quantize_rows(t: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` with ``t ~= q * scale``: one fp32 scale per row of 2-D ``t``,
    mapping each row's largest magnitude to ``fp8_dtype``'s largest finite value."""
    fp8_max = torch.finfo(fp8_dtype).max
    # an all-zero row keeps a finite scale
    scale = (t.abs().amax(dim=-1, keepdim=True).float() / fp8_max).clamp(min=1e-12)
    return (t.float() / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype), scale


class Fp8RowwiseFormat(LinearFormat):
    """e4m3 rows in the GPU's native fp8 dtype (``Platform.fp8_dtype``: FNUZ on gfx942, OCP
    elsewhere), one fp32 scale per output channel, stored ``[1, N]`` as ``torch._scaled_mm`` expects."""

    name = "fp8_rowwise"
    buffers = ("weight", "weight_scale")

    def unavailable_reason(self, device: torch.device) -> str | None:
        if device.type != "cuda":
            return f"rowwise-scaled fp8 GEMMs need a GPU device, got {device}"
        if current_platform.has_rowwise_fp8_gemm(device):
            return None
        arch = current_platform.arch(device)
        label = f"{current_platform.name} {arch}" if arch else current_platform.name
        if current_platform.is_cuda() and current_platform.fp8_dtype(device) is not None:
            return f"rowwise-scaled fp8 GEMMs need sm_90 or newer, got {label}"
        return f"{label} has no rowwise fp8 GEMM"

    def check(self, out_features: int, in_features: int, dtype: torch.dtype) -> None:
        if dtype != torch.bfloat16:
            raise ValueError(f"{self.name} replaces a bf16 GEMM, got a weight of dtype {dtype}")
        if out_features % _ALIGN or in_features % _ALIGN:
            raise ValueError(
                f"{self.name} needs N and K multiples of {_ALIGN}, got {out_features}x{in_features}"
            )

    def quantize_weight(self, weight: torch.Tensor, input_amax: float | None) -> dict[str, torch.Tensor | None]:
        del input_amax  # activation scale is per token, computed on the fly
        fp8_dtype = current_platform.fp8_dtype(weight.device)
        if fp8_dtype is None:
            raise RuntimeError(
                self.unavailable_reason(weight.device) or f"{current_platform.name} has no fp8 dtype"
            )
        data, scale = quantize_rows(weight, fp8_dtype)
        return {"weight": data, "weight_scale": scale.T.contiguous()}

    def linear(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
        xq, x_scale = quantize_rows(x, weight.dtype)
        if x.is_cuda:
            return torch._scaled_mm(xq, weight.T, scale_a=x_scale, scale_b=weight_scale, out_dtype=x.dtype)
        # Host reference for tests. Deployment capability is checked at selection time.
        return ((xq.float() * x_scale) @ (weight.float() * weight_scale.T).T).to(x.dtype)


FP8_ROWWISE = register_format(Fp8RowwiseFormat())
