"""Backend-neutral RMSNorm custom operators.

The operators keep fused accelerator implementations behind stable
``mstar::rms_norm`` and ``mstar::fused_add_rms_norm`` graph boundaries,
registered in ``mstar.kernels.registry``. NVIDIA GPUs run FlashInfer, AMD GPUs
FlashInfer's ROCm fork, XPU vllm-xpu-kernels, and other devices the portable
PyTorch implementation. The fused kernels take fp16 and bf16 only, so an fp32
input on a GPU runs the portable path too. ``mstar::fused_add_rms_norm`` is the
in-place residual add + RMSNorm: the fused kernel in half precision, the
unfused add and norm elsewhere. On AMD GPUs its kernel table can pick M*'s
Triton kernel instead, per hidden size and row count (``rocm.py``).
"""

from __future__ import annotations

import torch

from mstar.kernels.registry import Impl, KernelOp, Target, Tolerance, register
from mstar.platforms import current_platform

_FUSED_DTYPES = (torch.float16, torch.bfloat16)
_WARM_SHAPES = (
    {"rows": 1, "hidden": 4096},
    {"rows": 64, "hidden": 4096},
    {"rows": 513, "hidden": 2048},
)


def _prepare_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    norm_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    """Apply the dtype contract shared by every RMSNorm kernel: ``norm_dtype``
    if given, else the autocast dtype of a node whose policy runs under autocast,
    else ``x``'s own. A node with autocast off runs with it disabled, so it never
    sees an enclosing one."""
    orig_dtype = x.dtype
    device_type = x.device.type
    if norm_dtype is not None:
        x = x.to(norm_dtype)
    elif torch.is_autocast_enabled(device_type):
        x = x.to(torch.get_autocast_dtype(device_type))
    if weight.dtype != x.dtype:
        weight = weight.to(x.dtype)
    return x, weight, orig_dtype


def _rms_norm_portable(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    variance = x.to(acc_dtype).pow(2).mean(dim=-1, keepdim=True)
    output = x * torch.rsqrt(variance + eps).to(x.dtype)
    return output * weight


def _rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Portable RMSNorm fallback, returned in ``x``'s original dtype."""
    x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
    return _rms_norm_portable(x, weight, eps).to(orig_dtype)


def _rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty_like(x)


def _flashinfer_rmsnorm():
    import flashinfer

    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
        if x.dtype not in _FUSED_DTYPES:
            return _rms_norm_portable(x, weight, eps).to(orig_dtype)
        return flashinfer.norm.rmsnorm(x, weight, eps=eps).to(orig_dtype)

    return run


def _rocm_rmsnorm():
    from mstar.engine.resources.rms_norm.rocm import rmsnorm

    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
        if x.dtype not in _FUSED_DTYPES:
            return _rms_norm_portable(x, weight, eps).to(orig_dtype)
        return rmsnorm(x, weight, eps).to(orig_dtype)

    return run


def _vllm_xpu_rmsnorm():
    import vllm_xpu_kernels._C  # noqa: F401

    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
        output = torch.empty_like(x)
        torch.ops._C.rms_norm(output, x, weight, eps)
        return output.to(orig_dtype)

    return run


def _rms_norm_inputs(shape, dtype, device, generator=None):
    x = torch.randn(shape["rows"], shape["hidden"], dtype=dtype, device=device, generator=generator)
    weight = torch.randn(shape["hidden"], dtype=dtype, device=device, generator=generator)
    return x * 3, weight, 1e-6, None


RMS_NORM = register(
    KernelOp(
        name="rms_norm",
        shape=("hidden",),
        bucket="rows",
        schema="(Tensor x, Tensor weight, float eps, ScalarType? norm_dtype=None) -> Tensor",
        fake=_rms_norm_fake,
        reference=_rms_norm_reference,
        factories={
            "cuda": _flashinfer_rmsnorm,
            "rocm": _rocm_rmsnorm,
            "xpu": _vllm_xpu_rmsnorm,
        },
        inputs=_rms_norm_inputs,
        warm_shapes=_WARM_SHAPES,
        warm_dtypes=(torch.bfloat16,),
        tolerance=Tolerance.rounded_once(),
    )
)

rms_norm = RMS_NORM.op


def run_rms_norm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    rms_norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply the backend-neutral ``mstar::rms_norm`` custom operator."""
    return torch.ops.mstar.rms_norm(
        input,
        weight,
        eps,
        rms_norm_dtype,
    )


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma's RMSNorm, ``normed * (1 + weight)``, computed in fp32 as Hugging
    Face Gemma computes it and returned in ``x``'s dtype."""
    orig_dtype = x.dtype
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x = x.to(acc_dtype)
    var = x.square().mean(dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + eps)
    normed = normed * (1.0 + weight.to(acc_dtype))
    return normed.to(orig_dtype)


def _unfused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    residual.add_(x)
    x.copy_(gemma_rms_norm(residual, weight, eps) if gemma_mode else rms_norm(residual, weight, eps))


def _fused_add_rms_norm_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    return None


def _guard_fused_add_rms_norm(fused):
    """Run ``fused`` only on half-precision tensors of matching dtype; any other
    dtype mix runs the unfused add and norm."""

    def run(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
    ) -> None:
        if x.dtype not in _FUSED_DTYPES or not x.dtype == residual.dtype == weight.dtype:
            _unfused_add_rms_norm(x, residual, weight, eps, gemma_mode)
            return
        fused(x, residual, weight, eps, gemma_mode)

    return run


def _flashinfer_fused_add_rms_norm():
    from flashinfer.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    def run(hidden_states, residual, weight, eps, gemma):
        fused = gemma_fused_add_rmsnorm if gemma else fused_add_rmsnorm
        fused(hidden_states, residual, weight, eps)

    return _guard_fused_add_rms_norm(run)


def _rocm_fused_add_rms_norm():
    from mstar.engine.resources.rms_norm.rocm import fused_add_rmsnorm

    return _guard_fused_add_rms_norm(fused_add_rmsnorm)


def _fused_add_inputs(shape, dtype, device, generator=None):
    rows, hidden = shape["rows"], shape["hidden"]
    hidden_states = torch.randn(rows, hidden, dtype=dtype, device=device, generator=generator)
    residual = torch.randn(rows, hidden, dtype=dtype, device=device, generator=generator) * 4
    weight = torch.randn(hidden, dtype=dtype, device=device, generator=generator) * 0.5
    return hidden_states, residual, weight, 1e-6, False


def _table_unavailable(target: Target) -> str | None:
    return None if current_platform.is_rocm() else "only the ROCm kernel reads fused_add_rms_norm tables"


# In place: ``residual += x``, then ``x = rms_norm(residual)`` (Gemma's
# ``(1 + weight)`` when ``gemma_mode``). The op keeps the fused kernel behind a
# graph boundary: FlashInfer's wrapper is plain Python, so Dynamo would break
# the graph per layer without it.
FUSED_ADD_RMS_NORM = register(
    KernelOp(
        name="fused_add_rms_norm",
        shape=("hidden",),
        bucket="rows",
        impls=(
            Impl("triton", _table_unavailable, Tolerance.rounded_once(),
                 doc="M*'s 2-D tile kernel (mstar.kernels.triton.norm); config: its KNOBS"),
            Impl("flashinfer", _table_unavailable, Tolerance.rounded_once(),
                 doc="AMD FlashInfer's kernel, which shapes without an entry run"),
        ),
        doc="the in-place residual add + RMSNorm's kernel on AMD GPUs by hidden size and token count (rms_norm.rocm)",
        sweep_dtypes=("bfloat16", "float16"),
        schema="(Tensor(a!) x, Tensor(b!) residual, Tensor weight, float eps, bool gemma_mode) -> ()",
        fake=_fused_add_rms_norm_fake,
        reference=_unfused_add_rms_norm,
        factories={
            "cuda": _flashinfer_fused_add_rms_norm,
            "rocm": _rocm_fused_add_rms_norm,
            # XPU runs the portable fallback; Inductor can't fuse across the op boundary.
            "xpu": lambda: _unfused_add_rms_norm,
        },
        inputs=_fused_add_inputs,
        warm_shapes=_WARM_SHAPES,
        warm_dtypes=(torch.bfloat16,),
        tolerance=Tolerance.rounded_once(),
    )
)

fused_add_rms_norm = FUSED_ADD_RMS_NORM.op
