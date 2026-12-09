"""``mstar::fp8_rowwise_mm``: an fp8 GEMM with one scale per row of each operand.

``out[m, n] = x_scale[m] * weight_scale[n] * sum_k x[m, k] * weight[n, k]``

``x`` and ``weight`` are e4m3 in the platform's format (``Platform.fp8_dtype``):
activations quantised per token, weights per output channel. The product
accumulates in fp32 and is rounded once to ``out_dtype``. Quantising the
activations is left to the caller, in plain torch, so a compiled forward fuses
it into whatever produced them (``mstar.model.components.fp8_rowwise``).

On both GPU platforms this runs ``torch._scaled_mm`` with rowwise scales
(hipBLASLt on ROCm, PyTorch's rowwise ``_scaled_mm`` kernel on NVIDIA Hopper+).
Device eligibility is checked via ``Platform.has_rowwise_fp8_gemm`` (an
architecture capability check, not a live ``torch._scaled_mm`` probe).
"""

from __future__ import annotations

import torch

from mstar.platforms import current_platform

_CAPABILITY_CACHE: dict[int | None, bool] = {}


def clear_capability_cache() -> None:
    """Clear the cached per-device rowwise FP8 capability checks (for tests)."""
    _CAPABILITY_CACHE.clear()


def _device_cache_key(device: torch.device | None) -> int | None:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else None
    dev = torch.device(device)
    if dev.index is not None:
        return dev.index
    return torch.cuda.current_device() if torch.cuda.is_available() else None


def _reference(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    compute = torch.float64 if x_scale.dtype == torch.float64 else torch.float32
    out = (x.to(compute) * x_scale.to(compute)) @ (weight.to(compute) * weight_scale.to(compute).T).T
    return out.to(out_dtype)


def unavailable_reason(device: torch.device | None = None) -> str | None:
    """Why rowwise-scaled fp8 GEMMs cannot run here based on platform capability
    (``Platform.has_rowwise_fp8_gemm``), or None. Does not run a live ``torch._scaled_mm`` probe."""
    if device is not None and torch.device(device).type != "cuda":
        return f"rowwise-scaled fp8 GEMMs need a GPU device, not {device}"
    if current_platform.has_rowwise_fp8_gemm(device):
        return None
    arch = current_platform.arch(device)
    label = f"{current_platform.name} {arch}" if arch else current_platform.name
    if current_platform.fp8_dtype(device) is not None:
        return f"{label} has fp8 tensor cores, but rowwise-scaled fp8 GEMMs need sm_90 or newer"
    return f"{label} has no rowwise fp8 GEMM"


def _run_scaled_mm(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return torch._scaled_mm(x, weight.T, scale_a=x_scale, scale_b=weight_scale, out_dtype=out_dtype)


def _scaled_mm(device: torch.device | None = None):
    """Check platform capability (``Platform.has_rowwise_fp8_gemm``) once per device index and
    return the kernel. Does not run a live ``torch._scaled_mm`` probe."""
    if device is not None and torch.device(device).type != "cuda":
        raise RuntimeError(unavailable_reason(device))
    key = _device_cache_key(device)
    if key not in _CAPABILITY_CACHE:
        reason = unavailable_reason(device)
        if reason is not None:
            raise RuntimeError(reason)
        _CAPABILITY_CACHE[key] = True
    return _run_scaled_mm


def quantize_rows(t: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, scale)`` with ``t ~= q * scale``: one fp32 scale per row of the 2-D ``t``,
    which maps the row's largest magnitude to the format's largest finite value."""
    fp8_max = torch.finfo(fp8_dtype).max
    # an all-zero row keeps a finite scale
    scale = (t.abs().amax(dim=-1, keepdim=True).float() / fp8_max).clamp(min=1e-12)
    return (t.float() / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype), scale


@torch.library.custom_op("mstar::fp8_rowwise_mm", mutates_args=())
def fp8_rowwise_mm(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _reference(x, x_scale, weight, weight_scale, out_dtype)


@torch.library.register_kernel(fp8_rowwise_mm, "cuda")
def _fp8_rowwise_mm_cuda(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _scaled_mm(x.device)(x, x_scale, weight, weight_scale, out_dtype)


@fp8_rowwise_mm.register_fake
def _fp8_rowwise_mm_fake(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=out_dtype)


FP8_ROWWISE_MM = fp8_rowwise_mm
