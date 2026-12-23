"""RMSNorm, AdaRMSNorm and a bias-free LayerNorm.

``RMSNorm`` supports both the standard Llama-style normalization
(``normed * weight``) and Gemma's variant (``normed * (1 + weight)``)
through the ``gemma_mode`` flag. Standard mode dispatches to a fused
accelerator kernel when available; Gemma mode uses an fp32 computation
that matches Hugging Face Gemma exactly.

``AdaRMSNorm`` adds adaRMS conditioning (scale / shift / gate from a
condition vector). Used by pi05's action expert flow-matching path; the
output is consumed by ``GatedDecoderLayer`` rather than a plain residual
add.

``BiasFreeLayerNorm`` is Cohere's LayerNorm (Command A+), with a fused
residual add + norm kernel for CUDA.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.resources.rms_norm import gemma_rms_norm, run_rms_norm


def rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float, gemma_mode: bool = False,
) -> torch.Tensor:
    """``RMSNorm``'s forward, for a norm whose weight lives elsewhere (e.g. a wrapped
    Hugging Face module's): ``mstar::rms_norm``, or Gemma's fp32 ``(1 + weight)``."""
    if gemma_mode:
        return gemma_rms_norm(hidden_states, weight, eps)
    # Fused kernels expect 2D input. Reshape/restore so callers can pass
    # arbitrary leading dims, such as [batch, sequence, hidden_size].
    orig_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, orig_shape[-1])
    return run_rms_norm(flat, weight, eps=eps).reshape(orig_shape)


def add_rms_norm(
    hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
    gemma_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``r = hidden_states + residual``; returns ``(rms_norm(r), r)``.

    In place (``mstar::fused_add_rms_norm``): ``residual += hidden_states``, then
    ``hidden_states = norm(residual)``, so both inputs are consumed. On CUDA in
    half precision that is one FlashInfer kernel: Inductor's own fusion of the
    pair is a reduction over a few rows that takes ~3x as long at decode batch
    sizes.
    """
    orig_shape = hidden_states.shape
    h = hidden_states.reshape(-1, orig_shape[-1])
    r = residual.reshape(-1, orig_shape[-1])
    torch.ops.mstar.fused_add_rms_norm(h, r, weight, eps, gemma_mode)
    return h.reshape(orig_shape), r.reshape(orig_shape)


def rms_norm_no_weight(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with no scale over the last dim: the variance in fp32, the
    product promoted to fp32, then back to the input dtype."""
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    """RMSNorm with optional Gemma-style ``(1 + weight)`` scaling.

    Args:
        hidden_size: feature dimension to normalize over.
        eps: variance epsilon.
        gemma_mode: if True, use ``(1 + weight)`` and a fp32 manual
            implementation (matches HF Gemma exactly; the loaded
            checkpoint weight is centered around zero, not one). If
            False, use ``weight`` and dispatch to the device-appropriate
            implementation.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, gemma_mode: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.gemma_mode = gemma_mode
        # the TP kernels scale by ``weight + weight_bias``
        self._weight_bias = 1.0 if gemma_mode else 0.0
        # Llama-style starts at 1; Gemma-style starts at 0 because the
        # checkpoint stores (weight - 1).
        init = torch.zeros(hidden_size) if gemma_mode else torch.ones(hidden_size)
        self.weight = nn.Parameter(init)

    def forward(self, hidden_states: torch.Tensor, comm_group=None) -> torch.Tensor:
        """With ``comm_group``, ``hidden_states`` is a row-parallel partial sum
        that the norm's kernel reduces over the group."""
        if comm_group is not None and comm_group.world_size > 1:
            normed = comm_group.allreduce_rmsnorm(
                hidden_states.reshape(-1, self.hidden_size), self.weight,
                self.variance_epsilon, self._weight_bias,
            )
            return normed.reshape(hidden_states.shape)
        return rms_norm(hidden_states, self.weight, self.variance_epsilon, self.gemma_mode)

    def forward_residual(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None,
        comm_group=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``r = hidden_states + residual``; returns ``(norm(r), r)``.

        ``residual`` None starts a residual stream at ``hidden_states``
        (``(norm(hidden_states), hidden_states)``), so a layer loop that defers
        each add into the next norm needs no first-layer branch. It must be a
        full tensor (e.g. the embeddings), not a TP partial sum, so the start
        reduces nothing. Later calls update the stream in place, so start it
        from a tensor the caller may overwrite (``run_layers`` starts it from
        a copy).

        Keeps add and norm together so inductor fuses them, rather than folding
        the add into the producing GEMM as an ``addmm`` (an extra copy of
        ``residual``). Under TP ``hidden_states`` is a row-parallel partial sum
        that ``comm_group`` reduces in the same fused kernel.
        """
        if residual is None:
            return self(hidden_states), hidden_states
        if comm_group is not None and comm_group.world_size > 1:
            orig_shape = hidden_states.shape
            normed, r = comm_group.allreduce_add_rmsnorm(
                hidden_states.reshape(-1, orig_shape[-1]),
                residual.reshape(-1, orig_shape[-1]),
                self.weight, self.variance_epsilon, self._weight_bias,
            )
            return normed.reshape(orig_shape), r.reshape(orig_shape)
        return add_rms_norm(hidden_states, residual, self.weight, self.variance_epsilon, self.gemma_mode)

    def extra_repr(self) -> str:
        return f"{self.hidden_size}, eps={self.variance_epsilon}, gemma_mode={self.gemma_mode}"


class RMSNormGated(nn.Module):
    """RMSNorm scaled by a SiLU gate, for the delta-net family.

    Normalizes first, then gates (order matters). The weight is ``[head_v_dim]``,
    so this runs per head over ``[tokens, num_v_heads, head_v_dim]``. Kept apart
    from ``RMSNorm`` because its casts follow HF's for parity, not FlashInfer's.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(
        self, hidden_states: torch.Tensor, gate: torch.Tensor,
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.variance_epsilon)
        # HF's casts, but the weight stays fp32 (a precision-policy island), so
        # this product is fp32 where HF's is model dtype: within a bf16 ulp,
        # and what vLLM's fused gated norm does.
        x = self.weight * x.to(input_dtype)
        x = x * F.silu(gate.to(torch.float32))
        return x.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{self.hidden_size}, eps={self.variance_epsilon}"


class MambaRMSNormGated(nn.Module):
    """Mamba-2 grouped gated RMSNorm (``norm_before_gate=False``).

    Unlike :class:`RMSNormGated` (which normalizes then gates per head for
    delta-net), Mamba-2 gates first (``y * silu(z)``) and then RMS-normalizes
    within each group of ``group_size`` channels before scaling by ``weight``.
    Uses the fused Triton ``rmsnorm_fn`` kernel on CUDA when available (resolved
    via :meth:`warmup_kernels` or on first CUDA call, never on CPU/meta build).
    """

    def __init__(self, dim: int, eps: float, group_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.group_size = group_size
        self.n_groups = dim // group_size
        self._triton_fn = None
        self._triton_resolved = False

    def warmup_kernels(self) -> None:
        """Resolve the fused Triton kernel ahead of the first CUDA step."""
        if not self._triton_resolved:
            from mstar.utils.mamba_ssm_kernels import resolve_gated_rmsnorm

            self._triton_fn = resolve_gated_rmsnorm()
            self._triton_resolved = True

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if y.device.type == "cuda":
            if not self._triton_resolved:
                self.warmup_kernels()
            if self._triton_fn is not None:
                from mstar.utils.mamba_ssm_kernels import run_triton_gated_rmsnorm

                return run_triton_gated_rmsnorm(
                    self._triton_fn, y, self.weight, z, self.eps, self.group_size,
                )
        dtype = y.dtype
        yf = y.float() * F.silu(z.float())
        shape = yf.shape
        yf = yf.reshape(*shape[:-1], self.n_groups, self.group_size)
        yf = yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + self.eps)
        yf = yf.reshape(shape)
        return (yf * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"{self.weight.numel()}, eps={self.eps}, group_size={self.group_size}"


class AdaRMSNorm(nn.Module):
    """RMSNorm with adaRMS conditioning.

    A per-norm ``nn.Linear(cond_dim, hidden_size*3)`` maps a shared
    condition vector to the modulation ``(scale, shift, gate)``. The
    normalization is ``rmsnorm(x) * (1 + scale) + shift`` and the gate is
    returned for the enclosing decoder layer to apply at the residual. The
    caller applies ``dense``, so a condition known ahead of a step can be
    mapped once for every norm.

    The ``dense.weight`` and ``dense.bias`` are zero-initialized so the
    norm starts as the identity (matches HF Gemma / lerobot openpi).
    """

    def __init__(self, hidden_size: int, cond_dim: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.cond_dim = cond_dim
        self.variance_epsilon = eps
        self.dense = nn.Linear(cond_dim, hidden_size * 3, bias=True)
        nn.init.zeros_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(
        self, x: torch.Tensor, modulation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``modulation`` is ``dense(cond)``, ``[BS, 3 * hidden_size]`` for ``x`` of
        ``[BS * rows, hidden_size]``."""
        # Lazy import keeps the Triton dependency narrow (only AdaRMSNorm
        # imports it).
        from mstar.utils.adarms_norm import adarms_norm_fused

        H = self.hidden_size
        return adarms_norm_fused(
            x, modulation[:, :H], modulation[:, H:2 * H], modulation[:, 2 * H:], self.variance_epsilon,
        )


class BiasFreeLayerNorm(nn.Module):
    """LayerNorm with FP32 statistics, a learned scale and no bias."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(variance + self.eps)
        return (self.weight.float() * normalized).to(input_dtype)

    def add_forward(
        self, residual: torch.Tensor, delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(h, self(h))`` for ``h = residual + delta`` in the input dtype, or
        ``h = residual`` when ``delta`` is None; one Triton kernel on CUDA."""
        if not residual.is_cuda:
            h = residual if delta is None else residual + delta
            return h, self(h)
        from mstar.utils.add_layernorm import add_layernorm

        return add_layernorm(residual, delta, self.weight, self.eps)
