"""Backend-neutral RMSNorm custom operators.

The operators keep fused accelerator implementations behind stable
``mstar::rms_norm`` and ``mstar::fused_add_rms_norm`` graph boundaries. NVIDIA
GPUs run FlashInfer, AMD GPUs FlashInfer's ROCm fork, XPU vllm-xpu-kernels, and
other devices the portable PyTorch implementation. The fused kernels take fp16
and bf16 only, so an fp32 input on a GPU runs the portable path too.
``mstar::fused_add_rms_norm`` is the in-place residual add + RMSNorm: the fused
kernel in half precision, the unfused add and norm elsewhere.
"""

import torch

from mstar.platforms.dispatch import PlatformDispatch

_FUSED_DTYPES = (torch.float16, torch.bfloat16)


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


@torch.library.custom_op("mstar::rms_norm", mutates_args=())
def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Portable RMSNorm fallback, returned in ``x``'s original dtype."""
    x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
    return _rms_norm_portable(x, weight, eps).to(orig_dtype)


def _rms_norm_portable(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    output = x * torch.rsqrt(variance + eps).to(x.dtype)
    return output * weight


def _flashinfer_rmsnorm():
    import flashinfer

    return flashinfer.norm.rmsnorm


def _rocm_rmsnorm():
    from mstar.engine.resources.rms_norm.rocm import rmsnorm

    return rmsnorm


# torch calls AMD GPUs "cuda" devices too, so the kernel picks by platform
_rmsnorm = PlatformDispatch("mstar::rms_norm", cuda=_flashinfer_rmsnorm, rocm=_rocm_rmsnorm)


@torch.library.register_kernel(rms_norm, "cuda")
def _rms_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
    if x.dtype not in _FUSED_DTYPES:
        return _rms_norm_portable(x, weight, eps).to(orig_dtype)
    return _rmsnorm(x, weight, eps=eps).to(orig_dtype)


@torch.library.register_kernel(rms_norm, "xpu")
def _rms_norm_xpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    import vllm_xpu_kernels._C  # noqa: F401

    x, weight, orig_dtype = _prepare_inputs(x, weight, norm_dtype)
    output = torch.empty_like(x)
    torch.ops._C.rms_norm(output, x, weight, eps)
    return output.to(orig_dtype)


@rms_norm.register_fake
def _rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty_like(x)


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
    x = x.to(torch.float32)
    var = x.square().mean(dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + eps)
    normed = normed * (1.0 + weight.to(torch.float32))
    return normed.to(orig_dtype)


def _unfused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    residual.add_(x)
    x.copy_(gemma_rms_norm(residual, weight, eps) if gemma_mode else rms_norm(residual, weight, eps))


@torch.library.custom_op("mstar::fused_add_rms_norm", mutates_args=("x", "residual"))
def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    """In place: ``residual += x``, then ``x = rms_norm(residual)`` (Gemma's
    ``(1 + weight)`` when ``gemma_mode``). Portable fallback: the add, then
    ``mstar::rms_norm``."""
    # The portable fallback (XPU, and CUDA in fp32). Inductor can't
    # fuse the add across the op boundary; if an XPU model adopts ``run_layers``,
    # register a fused XPU kernel for this op as CUDA does below.
    _unfused_add_rms_norm(x, residual, weight, eps, gemma_mode)


def _flashinfer_fused_add_rms_norm():
    from flashinfer.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    def run(hidden_states, residual, weight, eps, gemma):
        fused = gemma_fused_add_rmsnorm if gemma else fused_add_rmsnorm
        fused(hidden_states, residual, weight, eps)

    return run


def _rocm_fused_add_rms_norm():
    from mstar.engine.resources.rms_norm.rocm import fused_add_rmsnorm

    return fused_add_rmsnorm


_fused_add_rmsnorm = PlatformDispatch(
    "mstar::fused_add_rms_norm",
    cuda=_flashinfer_fused_add_rms_norm,
    rocm=_rocm_fused_add_rms_norm,
)


@torch.library.register_kernel(fused_add_rms_norm, "cuda")
def _fused_add_rms_norm_cuda(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    """FlashInfer's fused kernel (its ROCm fork's on AMD GPUs), which takes half
    precision only, and reads ``residual`` and ``weight`` in ``x``'s dtype: any
    other mix runs unfused. It normalizes the sum before rounding it, where the
    unfused pair rounds first.

    The op, rather than calling FlashInfer's wrapper directly, keeps the kernel
    behind a graph boundary: the wrapper is plain Python (its op registration is
    a no-op), so Dynamo traces into it and breaks the graph, and each call site
    then compiles as a frame of its own, once per norm module and shape.
    """
    if x.dtype not in (torch.bfloat16, torch.float16) or not x.dtype == residual.dtype == weight.dtype:
        _unfused_add_rms_norm(x, residual, weight, eps, gemma_mode)
        return
    _fused_add_rmsnorm(x, residual, weight, eps, gemma_mode)


@fused_add_rms_norm.register_fake
def _fused_add_rms_norm_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool,
) -> None:
    return None
