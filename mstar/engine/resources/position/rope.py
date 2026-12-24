"""The rope kernel, behind a custom op.

FlashInfer reaches its kernel through a TVM-FFI call dynamo can't trace and
can't run on fake tensors. Called directly it breaks the graph once per layer,
and each break makes the layer body a frame dynamo recompiles per
``layer_idx``; behind an op with a registered fake the layer loop stays one
graph.
"""

from collections.abc import Callable
from types import ModuleType

import torch

from mstar.platforms.dispatch import PlatformDispatch
from mstar.utils.flashinfer_rocm import import_flashinfer_rocm


@torch.library.custom_op("mstar::rope_apply_qk_inplace", mutates_args={"q", "k"})
def rope_apply_qk_inplace(
    q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int | None, interleave: bool,
    rope_scale: float, rope_theta: float,
    low_freq_factor: float | None = None,
    high_freq_factor: float | None = None,
    old_context_len: float | None = None,
) -> None:
    """Reject devices without a registered RoPE kernel."""
    raise NotImplementedError(
        f"RoPE is only implemented for CUDA and XPU, not {q.device.type}"
    )


def _flashinfer_rope(rope: ModuleType, *, llama31_at_scale_1: bool = True) -> Callable[..., None]:
    """The rope kernel on FlashInfer's ``rope`` module: upstream's on NVIDIA GPUs, the ROCm
    fork's (amd-flashinfer, whose port keeps the API) on AMD GPUs. ``llama31_at_scale_1=False``
    runs Llama 3.1 arguments at ``rope_scale`` 1, where the blend is the identity, on the plain
    kernel instead of the slower Llama 3.1 one."""

    def rope_apply_qk_inplace(
        q: torch.Tensor,
        k: torch.Tensor,
        pos_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor | None,
        rotary_dim: int | None,
        interleave: bool,
        rope_scale: float,
        rope_theta: float,
        low_freq_factor: float | None = None,
        high_freq_factor: float | None = None,
        old_context_len: float | None = None,
    ) -> None:
        """Rotate q and k in place; a cos/sin table, when given, fixes the angles."""
        if cos_sin_cache is not None:
            # a precomputed table: PositionConfig.rope_table_dtype's, or on AMD GPUs
            # the manager's fp32 cache
            rope.apply_rope_with_cos_sin_cache_inplace(
                pos_ids,
                q.view(q.shape[0], -1),
                k.view(k.shape[0], -1),
                q.shape[-1],
                cos_sin_cache,
                is_neox=not interleave,
            )
            return
        rope_kwargs = dict(
            rotary_dim=rotary_dim, interleave=interleave,
            rope_scale=rope_scale, rope_theta=rope_theta,
        )
        llama31 = (
            low_freq_factor is not None
            and high_freq_factor is not None
            and old_context_len is not None
        )
        if not llama31 or (not llama31_at_scale_1 and rope_scale == 1.0):
            rope.apply_rope_pos_ids_inplace(q, k, pos_ids, **rope_kwargs)
        else:
            rope.apply_llama31_rope_pos_ids_inplace(
                q, k, pos_ids, **rope_kwargs,
                low_freq_factor=low_freq_factor,
                high_freq_factor=high_freq_factor,
                old_context_len=old_context_len,
            )

    return rope_apply_qk_inplace


def _cuda_rope() -> Callable[..., None]:
    import flashinfer

    return _flashinfer_rope(flashinfer.rope)


def _rocm_rope() -> Callable[..., None]:
    """The fork's kernels. With the fp32 cos/sin cache `RopeManager` builds from its config
    (frequency scale and Llama 3.1 blend applied), its cos/sin-cache kernel, the fastest measured
    on gfx942 at decode sizes, where its on-the-fly Llama 3.1 kernel is several times slower.
    Without one (arguments the cache was not built from, or no cache), the on-the-fly kernels."""
    return _flashinfer_rope(import_flashinfer_rocm("RoPE").rope, llama31_at_scale_1=False)


# torch calls AMD GPUs "cuda" devices too, so the kernel picks by platform
_rope = PlatformDispatch("mstar::rope_apply_qk_inplace", cuda=_cuda_rope, rocm=_rocm_rope)


@torch.library.register_kernel(rope_apply_qk_inplace, "cuda")
def _rope_apply_qk_inplace_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int | None,
    interleave: bool,
    rope_scale: float,
    rope_theta: float,
    low_freq_factor: float | None = None,
    high_freq_factor: float | None = None,
    old_context_len: float | None = None,
) -> None:
    """Rotate q and k in place with FlashInfer's kernel, its ROCm fork's on AMD GPUs."""
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"FlashInfer's RoPE takes float16 or bfloat16 q and k, not {q.dtype}; "
            "set PositionConfig.rope_dtype"
        )
    _rope(
        q, k, pos_ids, cos_sin_cache, rotary_dim, interleave, rope_scale,
        rope_theta, low_freq_factor, high_freq_factor, old_context_len,
    )


@torch.library.register_kernel(rope_apply_qk_inplace, "xpu")
def _rope_apply_qk_inplace_xpu(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int | None,
    interleave: bool,
    rope_scale: float,
    rope_theta: float,
    low_freq_factor: float | None = None,
    high_freq_factor: float | None = None,
    old_context_len: float | None = None,
) -> None:
    """Rotate q and k in place with the vllm XPU fused kernel."""
    if any(
        value is not None
        for value in (low_freq_factor, high_freq_factor, old_context_len)
    ):
        raise NotImplementedError(
            "Llama 3.1 RoPE scaling is not implemented for XPU"
        )
    if cos_sin_cache is None:
        raise RuntimeError("XPU RoPE requires a precomputed cos/sin cache")

    import vllm_xpu_kernels._C  # noqa: F401

    torch.ops._C.rotary_embedding(
        pos_ids,
        q,
        k,
        q.shape[-1],
        cos_sin_cache,
        not interleave,
    )


@rope_apply_qk_inplace.register_fake
def _rope_apply_qk_inplace_fake(
    q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    rotary_dim: int | None, interleave: bool,
    rope_scale: float, rope_theta: float,
    low_freq_factor: float | None = None,
    high_freq_factor: float | None = None,
    old_context_len: float | None = None,
) -> None:
    return None
