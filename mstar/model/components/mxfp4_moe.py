"""Routed experts stored as MXFP4, with per-expert biases and gpt-oss's clamped SwiGLU.

The checkpoint's blocks, scales and biases load as they are stored (`mstar.utils.fused_moe.mxfp4`); `finalize`
then lays them out for the kernel the device runs: FlashInfer's SM90 MXFP4 MoE on Hopper, otherwise bf16 weights
under the Triton fused MoE. One rank holds every expert whole (no tensor or expert parallelism yet).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from mstar.utils.fused_moe import mxfp4

logger = logging.getLogger(__name__)

FLASHINFER_SM90 = "flashinfer_sm90"
BF16 = "bf16"
BACKENDS = (FLASHINFER_SM90, BF16)


def _uint8(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.uint8), requires_grad=False)


class Mxfp4Experts(nn.Module):
    """``E`` experts, ``down(swiglu(gate_up(x) + b1)) + b2``, gate and up rows interleaved as gpt-oss stores them.

    ``swiglu(g, u) = (clamp(u, -limit, limit) + 1) * g' * sigmoid(alpha * g')`` with ``g' = min(g, limit)``.
    ``forward`` takes each token's top-k expert ids and weights and returns the weighted sum, biases included.
    """

    def __init__(
        self, *, num_experts: int, hidden_size: int, intermediate_size: int, swiglu_alpha: float,
        swiglu_limit: float,
    ) -> None:
        super().__init__()
        for name, size in (("hidden_size", hidden_size), ("intermediate_size", intermediate_size)):
            if size % mxfp4.MX_BLOCK:
                raise ValueError(f"MXFP4 experts need {name} a multiple of {mxfp4.MX_BLOCK}, got {size}")
        self.num_experts, self.hidden_size, self.intermediate_size = num_experts, hidden_size, intermediate_size
        self.swiglu_alpha, self.swiglu_limit = swiglu_alpha, swiglu_limit
        half = mxfp4.MX_BLOCK // 2
        self.gate_up_proj_blocks = _uint8(num_experts, 2 * intermediate_size, hidden_size // mxfp4.MX_BLOCK, half)
        self.gate_up_proj_scales = _uint8(num_experts, 2 * intermediate_size, hidden_size // mxfp4.MX_BLOCK)
        self.gate_up_proj_bias = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size))
        self.down_proj_blocks = _uint8(num_experts, hidden_size, intermediate_size // mxfp4.MX_BLOCK, half)
        self.down_proj_scales = _uint8(num_experts, hidden_size, intermediate_size // mxfp4.MX_BLOCK)
        self.down_proj_bias = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.backend: str | None = None
        self._flashinfer: mxfp4.FlashInferMxfp4 | None = None
        self._max_tokens = 0

    @torch.no_grad()
    def finalize(self, backend: str | None = None, *, max_tokens: int | None = None) -> str:
        """Lay the loaded weights out for ``backend`` (default: ``flashinfer_sm90`` where it applies, else ``bf16``),
        and drop the checkpoint's copies. Once, after loading. ``max_tokens`` is the largest step the node runs: the
        range FlashInfer's tactics are tuned for (`autotune`) and looked up in, which ``flashinfer_sm90`` needs.
        Returns the backend."""
        if self.backend is not None:
            raise RuntimeError(f"experts already finalized for {self.backend!r}")
        device = self.gate_up_proj_blocks.device
        if backend is None:
            backend = FLASHINFER_SM90 if mxfp4.flashinfer_sm90_applies(device) else BF16
        if backend not in BACKENDS:
            raise ValueError(f"MXFP4 experts run on one of {BACKENDS}, not {backend!r}")
        if backend == FLASHINFER_SM90:
            if not mxfp4.flashinfer_sm90_applies(device):
                raise ValueError(f"the {FLASHINFER_SM90} experts run on an NVIDIA Hopper GPU, not {device}")
            if max_tokens is None or max_tokens < 1:
                raise ValueError(f"the {FLASHINFER_SM90} experts need the node's largest step, got {max_tokens}")
            self._max_tokens = max_tokens
            # A plain attribute, not buffers, so the engine's cast of the node to its dtype leaves the fp32
            # swiglu tensors FlashInfer requires as they are; the layout is built on the device it runs on.
            self._flashinfer = mxfp4.flashinfer_sm90_layout(
                self.gate_up_proj_blocks, self.gate_up_proj_scales, self.gate_up_proj_bias,
                self.down_proj_blocks, self.down_proj_scales, self.down_proj_bias,
                alpha=self.swiglu_alpha, beta=1.0, limit=self.swiglu_limit,
            )
        else:
            if self.swiglu_alpha != 1.702:
                # the Triton kernels' swigluoai has gpt-oss's alpha built in
                raise ValueError(f"the {BF16} experts run swiglu alpha 1.702, not {self.swiglu_alpha}")
            gate, up = mxfp4.split_interleaved(
                mxfp4.dequantize_mxfp4(self.gate_up_proj_blocks, self.gate_up_proj_scales, self.gate_up_proj_bias.dtype)
            )
            gate_b, up_b = mxfp4.split_interleaved(self.gate_up_proj_bias)
            # the Triton kernels' layout: gate rows, then up rows
            self.register_buffer("w1", torch.cat((gate, up), dim=1).contiguous(), persistent=False)
            self.register_buffer("b1", torch.cat((gate_b, up_b), dim=1).contiguous(), persistent=False)
            self.register_buffer(
                "w2", mxfp4.dequantize_mxfp4(self.down_proj_blocks, self.down_proj_scales, self.down_proj_bias.dtype),
                persistent=False,
            )
            self.register_buffer("b2", self.down_proj_bias.detach().clone(), persistent=False)
        for name in ("gate_up_proj_blocks", "gate_up_proj_scales", "gate_up_proj_bias",
                     "down_proj_blocks", "down_proj_scales", "down_proj_bias"):
            delattr(self, name)
        self.backend = backend
        if device.type != "cpu":
            # Hand this layer's checkpoint copies and layout temporaries back whole before the next layer lays out:
            # a later layer's tensors carved out of them would pin their segments, 16 GiB of the 120b's otherwise.
            torch.accelerator.empty_cache()
        return backend

    def autotune(self, top_k: int, dtype: torch.dtype) -> None:
        """Tune FlashInfer's MoE for this layer's shape, ``top_k`` experts a token and ``dtype`` activations, up to
        the node's largest step (`mxfp4.autotune_flashinfer_sm90`). The tactics are process-wide, so one layer
        tunes every layer of its shape. Nothing to tune for the bf16 layout."""
        if self.backend == FLASHINFER_SM90:
            mxfp4.autotune_flashinfer_sm90(self._flashinfer, top_k, dtype, self._max_tokens)

    def forward(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.backend == FLASHINFER_SM90:
            return mxfp4.flashinfer_sm90_experts(x, self._flashinfer, topk_weights, topk_ids, self._max_tokens)
        if self.backend != BF16:
            raise RuntimeError("Mxfp4Experts.finalize has not run")
        if not x.is_cuda:
            return self._reference(x, topk_weights, topk_ids)
        from mstar.utils.fused_moe import fused_experts

        return fused_experts(
            x.contiguous(), self.w1, self.w2, topk_weights.to(x.dtype), topk_ids, activation="swigluoai",
            swiglu_limit=self.swiglu_limit, w1_bias=self.b1, w2_bias=self.b2,
        )

    def _reference(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """The bf16 layout's math in torch, expert by expert, for a device without the Triton kernels."""
        inter, limit = self.intermediate_size, self.swiglu_limit
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in topk_ids.unique().tolist():
            tok, slot = torch.where(topk_ids == e)
            gu = (x[tok] @ self.w1[e].T + self.b1[e]).float()
            gate, up = gu[:, :inter].clamp(max=limit), gu[:, inter:].clamp(-limit, limit)
            act = ((up + 1) * gate * torch.sigmoid(self.swiglu_alpha * gate)).to(x.dtype)
            y = (act @ self.w2[e].T + self.b2[e]).float()
            out.index_add_(0, tok, y * topk_weights[tok, slot, None].float())
        return out.to(x.dtype)
